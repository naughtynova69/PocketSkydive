"""
Verify .pkrdx v2 C++ Runtime Forward vs NumPy Reference (Agent 7)
=================================================================
Parses the exact PKR2 binary fixture, replicates the C++ runtime forward math
(FP16 embeddings/norms/biases, split-half W4A16 Q8 GEMV with zero-point
factoring, FP32 router, MoE SwiGLU, DeltaNet, RoPE/GQA, tied LM head), and
compares logits against build/v2_runtime_logits.json produced by
build/test_pkrdx_v2_runtime.exe.

Usage:
  uv run python prep/verify_v2_runtime_parity.py --fixture prep/fixtures/mini_hybrid_v2.pkrdx --logits build/v2_runtime_logits.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys

import numpy as np

NUM_SECTIONS = 10
HDR_FMT = "<4sIIIIIIIIIIIIIIIffIIIIII" + "Q" * NUM_SECTIONS + "64s16s"


def parse_header(b: bytes) -> dict:
    v = struct.unpack(HDR_FMT, b[:256])
    h = {
        "flags": v[3], "num_layers": v[4], "hidden_dim": v[5], "num_q_heads": v[6],
        "num_kv_heads": v[7], "head_dim": v[8], "intermediate_dim": v[9],
        "vocab_size": v[10], "num_experts": v[11], "top_k_experts": v[12],
        "quant_mode": v[13], "group_size": v[14], "max_seq_len": v[15],
        "rope_theta": v[16], "rms_norm_eps": v[17], "steering_rank": v[22],
        "section_offsets": list(v[24:24 + NUM_SECTIONS]),
        "layer_types": list(v[24 + NUM_SECTIONS]),
    }
    return h


def section_size(offsets, sid, fsz):
    start = offsets[sid]
    if start == 0 or start >= fsz:
        return 0
    end = fsz
    for j in range(sid + 1, NUM_SECTIONS):
        o = offsets[j]
        if start < o < end:
            end = o
    return end - start


def f16(blob, off, count):
    return np.frombuffer(blob, dtype=np.float16, count=count, offset=off).astype(np.float32)


class Qt2:
    def __init__(self, blob, off):
        magic, out_d, in_d, layout, gs, plen, slen, zlen, blen, _pad = struct.unpack_from(
            "<4sIIIIQQQQ12s", blob, off)
        assert magic == b"QT2\x00", f"bad QT2 magic at {off}: {magic!r}"
        self.out_dim = out_d; self.in_dim = in_d; self.layout = layout
        self.group_size = gs if gs else 32
        self.n_groups = in_d // self.group_size
        p = off + 64
        self.packed = blob[p:p + plen]
        p += plen
        self.scales = np.frombuffer(blob, dtype=np.float16, count=slen // 2, offset=p).astype(np.float32) if slen else None
        p += slen
        self.zeros = np.frombuffer(blob, dtype=np.float16, count=zlen // 2, offset=p).astype(np.float32) if zlen else None
        p += zlen
        self.bias = np.frombuffer(blob, dtype=np.float16, count=blen // 2, offset=p).astype(np.float32) if blen else None
        self.rec_bytes = (64 + plen + slen + zlen + blen + 63) & ~63


def q8_quantize(x, group_size):
    n = len(x)
    ng = n // group_size
    xg = x.reshape(ng, group_size)
    mx = np.max(np.abs(xg), axis=-1)
    sx = np.where(mx > 1e-12, mx / 127.0, 0.0).astype(np.float32)
    inv = np.where(sx > 0, 1.0 / np.maximum(sx, 1e-30), 0.0).astype(np.float32)
    v = xg * inv[:, None]
    # C++ std::lround: round half away from zero
    xq = np.sign(v) * np.floor(np.abs(v) + 0.5)
    xq = np.clip(xq, -127, 127).astype(np.int32)
    xq = np.where(sx[:, None] > 0, xq, 0).astype(np.int32)
    return xq, sx, xq.sum(axis=-1)


def unpack_q4_split_half(packed: np.ndarray, out_d: int, in_d: int, gs: int):
    # packed bytes: [out_d, in_d/2], each 32-block split-half: byte i = lo(i) | hi(i+16)
    blocks = packed.reshape(out_d, in_d // 32, 16)
    lo = blocks & 0x0F
    hi = (blocks >> 4) & 0x0F
    q = np.empty((out_d, in_d // 32, 32), dtype=np.uint8)
    q[:, :, :16] = lo
    q[:, :, 16:] = hi
    return q.reshape(out_d, in_d).astype(np.int32)


def gemv(qt: Qt2, x: np.ndarray) -> np.ndarray:
    out_d, in_d = qt.out_dim, qt.in_dim
    if qt.layout == 0:
        w = np.frombuffer(qt.packed, dtype=np.float32, count=out_d * in_d).reshape(out_d, in_d)
        y = (w @ x.astype(np.float32)).astype(np.float32)
    elif qt.layout == 5:
        raw = np.frombuffer(qt.packed, dtype=np.uint8).reshape(out_d, in_d // 4)
        # base-3 decode LUT
        lut = np.zeros((256, 4), dtype=np.int32)
        for b in range(256):
            v = b
            for k in range(4):
                lut[b, k] = (v % 3) - 1
                v //= 3
        trits = lut[raw]  # [out, G, 4]
        y = np.zeros(out_d, dtype=np.float32)
        for r in range(out_d):
            acc = 0.0
            t = trits[r]
            for g in range(in_d // 4):
                acc += float(t[g, 0]) * float(x[4 * g]) + float(t[g, 1]) * float(x[4 * g + 1]) + float(t[g, 2]) * float(x[4 * g + 2]) + float(t[g, 3]) * float(x[4 * g + 3])
            y[r] = np.float32(acc * (float(qt.scales[r]) if qt.scales is not None else 1.0))
    else:
        gs = qt.group_size
        packed = np.frombuffer(qt.packed, dtype=np.uint8).reshape(out_d, in_d // 2)
        q = unpack_q4_split_half(packed, out_d, in_d, gs).reshape(out_d, qt.n_groups, gs)
        xq, sx, sum_x = q8_quantize(x.astype(np.float32), gs)
        # integer dot per group
        dot = np.einsum("rgk,gk->rg", q.astype(np.int32), xq.astype(np.int32)).astype(np.float64)
        sw = qt.scales.reshape(out_d, qt.n_groups).astype(np.float32)
        zw = qt.zeros.reshape(out_d, qt.n_groups).astype(np.float32)
        acc = sw * sx[None, :] * dot.astype(np.float32) + zw * sx[None, :] * sum_x[None, :].astype(np.float32)
        y = acc.sum(axis=1, dtype=np.float32).astype(np.float32)
    if qt.bias is not None:
        y = y + qt.bias[:out_d]
    return y.astype(np.float32)


def rmsnorm(x, gamma, eps):
    d = len(x)
    ss = np.float32(0.0)
    for v in x:
        ss = np.float32(ss + np.float32(v * v))
    inv = np.float32(1.0 / math.sqrt(float(ss) / d + eps))
    return (x * inv * gamma).astype(np.float32)


def rope(vec, n_heads, hd, pos, theta):
    half = hd // 2
    out = vec.astype(np.float32).copy()
    for h in range(n_heads):
        base = h * hd
        for m in range(half):
            freq = 1.0 / (theta ** (m / half))
            angle = pos * freq
            c = np.float32(math.cos(angle)); s = np.float32(math.sin(angle))
            x1 = np.float32(out[base + m]); x2 = np.float32(out[base + m + half])
            out[base + m] = np.float32(x1 * c - x2 * s)
            out[base + m + half] = np.float32(x1 * s + x2 * c)
    return out


class RefRuntime:
    def __init__(self, path):
        self.blob = open(path, "rb").read()
        self.h = parse_header(self.blob)
        h = self.h
        self.fsz = len(self.blob)
        self.lb = h["section_offsets"][6]
        offs = h["section_offsets"]
        self.d = h["hidden_dim"]
        self.n_qh = h["num_q_heads"]; self.n_kvh = h["num_kv_heads"]; self.hd = h["head_dim"]
        self.eps = h["rms_norm_eps"]; self.theta = h["rope_theta"]
        emb_off = offs[4]
        self.embed = f16(self.blob, emb_off, h["vocab_size"] * self.d).reshape(h["vocab_size"], self.d)
        fn_off = offs[7]
        self.final_norm = f16(self.blob, fn_off, self.d)
        self.tied = bool(h["flags"] & 2)
        self.lm_head = None if self.tied else Qt2(self.blob, offs[8])
        lt_off = offs[5]
        self.layers = []
        for l in range(h["num_layers"]):
            ent = struct.unpack_from("<12Q", self.blob, lt_off + l * 96)
            L = {"type": h["layer_types"][l]}
            L["in_ln"] = f16(self.blob, self.lb + ent[0], self.d)
            L["post_ln"] = f16(self.blob, self.lb + ent[1], self.d)
            L["q"] = Qt2(self.blob, self.lb + ent[2])
            L["k"] = Qt2(self.blob, self.lb + ent[3])
            L["v"] = Qt2(self.blob, self.lb + ent[4])
            L["o"] = Qt2(self.blob, self.lb + ent[5])
            has_bias = bool(h["flags"] & 1) and ent[6] != 0 and ent[7] != 0 and ent[8] != 0
            L["has_bias"] = has_bias
            if has_bias:
                L["q_bias"] = f16(self.blob, self.lb + ent[6], L["q"].out_dim)
                L["k_bias"] = f16(self.blob, self.lb + ent[7], L["k"].out_dim)
                L["v_bias"] = f16(self.blob, self.lb + ent[8], L["v"].out_dim)
            n_exp = h["num_experts"]
            L["gate"] = []; L["up"] = []; L["down"] = []
            if n_exp > 1:
                L["router"] = Qt2(self.blob, self.lb + ent[9])
                cur = ent[10]
                for e in range(n_exp):
                    g = Qt2(self.blob, self.lb + cur); cur += g.rec_bytes
                    u = Qt2(self.blob, self.lb + cur); cur += u.rec_bytes
                    dwn = Qt2(self.blob, self.lb + cur); cur += dwn.rec_bytes
                    L["gate"].append(g); L["up"].append(u); L["down"].append(dwn)
            else:
                cur = ent[10]
                g = Qt2(self.blob, self.lb + cur); cur += g.rec_bytes
                u = Qt2(self.blob, self.lb + cur); cur += u.rec_bytes
                dwn = Qt2(self.blob, self.lb + cur); cur += dwn.rec_bytes
                L["gate"].append(g); L["up"].append(u); L["down"].append(dwn)
            self.layers.append(L)
        self.reset_state()

    def reset_state(self):
        for L in self.layers:
            if L["type"] == 0:
                L["k_cache"] = np.zeros((self.h["max_seq_len"], self.n_kvh * self.hd), dtype=np.float32)
                L["v_cache"] = np.zeros((self.h["max_seq_len"], self.n_kvh * self.hd), dtype=np.float32)
            else:
                L["S"] = np.zeros((self.n_kvh, self.hd, self.hd), dtype=np.float32)

    def forward_token(self, token_id, pos):
        d = self.d
        x = self.embed[token_id].copy()
        for L in self.layers:
            xn = rmsnorm(x, L["in_ln"], self.eps)
            if L["type"] == 0:
                attn = self._gqa(L, xn, pos)
            else:
                attn = self._deltanet(L, xn)
            x = (x + attn).astype(np.float32)
            xn2 = rmsnorm(x, L["post_ln"], self.eps)
            x = (x + self._ffn(L, xn2)).astype(np.float32)
        h = rmsnorm(x, self.final_norm, self.eps)
        if self.tied:
            logits = (self.embed @ h).astype(np.float32)
        else:
            logits = gemv(self.lm_head, h)
        return logits

    def _gqa(self, L, xn, pos):
        q = gemv(L["q"], xn); k = gemv(L["k"], xn); v = gemv(L["v"], xn)
        if L["has_bias"]:
            q = q + L["q_bias"]; k = k + L["k_bias"]; v = v + L["v_bias"]
        q = rope(q, self.n_qh, self.hd, pos, self.theta)
        k = rope(k, self.n_kvh, self.hd, pos, self.theta)
        kv_dim = self.n_kvh * self.hd
        L["k_cache"][pos] = k
        L["v_cache"][pos] = v
        q_dim = self.n_qh * self.hd
        attn_out = np.zeros(q_dim, dtype=np.float32)
        ratio = max(1, self.n_qh // max(1, self.n_kvh))
        scale = np.float32(1.0 / math.sqrt(self.hd))
        for qh in range(self.n_qh):
            kvh = qh // ratio
            qp = q[qh * self.hd:(qh + 1) * self.hd]
            scores = np.empty(pos + 1, dtype=np.float32)
            for t in range(pos + 1):
                kp = L["k_cache"][t, kvh * self.hd:(kvh + 1) * self.hd]
                dot = np.float32(0.0)
                for i in range(self.hd):
                    dot = np.float32(dot + np.float32(qp[i] * kp[i]))
                scores[t] = np.float32(dot * scale)
            mx = np.max(scores)
            ex = np.exp((scores - mx).astype(np.float32))
            sm = np.sum(ex, dtype=np.float32)
            probs = (ex / sm).astype(np.float32)
            op = attn_out[qh * self.hd:(qh + 1) * self.hd]
            for t in range(pos + 1):
                vp = L["v_cache"][t, kvh * self.hd:(kvh + 1) * self.hd]
                op += probs[t] * vp
            attn_out[qh * self.hd:(qh + 1) * self.hd] = op
        return gemv(L["o"], attn_out)

    def _deltanet(self, L, xn):
        kv_dim = self.n_kvh * self.hd
        q = gemv(L["q"], xn); k = gemv(L["k"], xn); v = gemv(L["v"], xn)
        if L["has_bias"]:
            q = q + L["q_bias"]; k = k + L["k_bias"]; v = v + L["v_bias"]
        attn_out = np.zeros(kv_dim, dtype=np.float32)
        alpha = np.float32(0.9); beta = np.float32(0.5)
        hd = self.hd
        for h in range(self.n_kvh):
            qh = q[h * hd:(h + 1) * hd].copy()
            kh = k[h * hd:(h + 1) * hd].copy()
            vh = v[h * hd:(h + 1) * hd]
            S = L["S"][h]
            qn = np.float32(1e-6); kn = np.float32(1e-6)
            for i in range(hd):
                qn = np.float32(qn + np.float32(qh[i] * qh[i]))
                kn = np.float32(kn + np.float32(kh[i] * kh[i]))
            qn = np.float32(1.0 / math.sqrt(float(qn)))
            kn = np.float32(1.0 / math.sqrt(float(kn)))
            qh = qh * qn; kh = kh * kn
            sk = np.zeros(hd, dtype=np.float32)
            for j in range(hd):
                acc = np.float32(0.0)
                for i in range(hd):
                    acc = np.float32(acc + np.float32(S[i, j] * kh[i]))
                sk[j] = acc
            for i in range(hd):
                for j in range(hd):
                    S[i, j] = np.float32(alpha * S[i, j] + beta * kh[i] * np.float32(vh[j] - sk[j]))
            oh = np.zeros(hd, dtype=np.float32)
            for j in range(hd):
                acc = np.float32(0.0)
                for i in range(hd):
                    acc = np.float32(acc + np.float32(S[i, j] * qh[i]))
                oh[j] = acc
            attn_out[h * hd:(h + 1) * hd] = oh
        return gemv(L["o"], attn_out)

    def _ffn(self, L, xn):
        d = self.d
        n_exp = self.h["num_experts"]
        out = np.zeros(d, dtype=np.float32)

        def expert(e):
            g = gemv(L["gate"][e], xn)
            u = gemv(L["up"][e], xn)
            gv = g
            silu = (gv / (1.0 + np.exp(-gv))).astype(np.float32)
            h = (silu * u).astype(np.float32)
            return gemv(L["down"][e], h)

        if n_exp == 1:
            return expert(0)
        rl = gemv(L["router"], xn)
        kk = min(self.h["top_k_experts"], n_exp)
        idx = sorted(range(n_exp), key=lambda i: -float(rl[i]))[:kk]
        mx = rl[idx[0]]
        ex = [math.exp(float(rl[i] - mx)) for i in idx]
        sm = sum(ex)
        w = [np.float32(v / sm) for v in ex]
        for k, e in enumerate(idx):
            out += w[k] * expert(e)
        return out.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default="prep/fixtures/mini_hybrid_v2.pkrdx")
    ap.add_argument("--logits", default="build/v2_runtime_logits.json")
    ap.add_argument("--out-json", default="results/v2_runtime_parity.json")
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()
    rt = RefRuntime(args.fixture)
    cpp = json.load(open(args.logits, "r", encoding="utf-8"))
    rt.reset_state()
    r0 = rt.forward_token(0, 0)
    r1 = rt.forward_token(1, 1)
    c0 = np.array(cpp["token0_pos0"], dtype=np.float32)
    c1 = np.array(cpp["token1_pos1"], dtype=np.float32)
    d0 = float(np.max(np.abs(r0 - c0)))
    d1 = float(np.max(np.abs(r1 - c1)))
    scale0 = max(1.0, float(np.max(np.abs(r0))))
    scale1 = max(1.0, float(np.max(np.abs(r1))))
    rel0 = d0 / scale0
    rel1 = d1 / scale1
    passed = rel0 < args.tol and rel1 < args.tol
    report = {
        "measurement_type": "cpu_dryrun",
        "fixture": args.fixture,
        "max_abs_diff_token0_pos0": d0,
        "max_rel_diff_token0_pos0": rel0,
        "max_abs_diff_token1_pos1": d1,
        "max_rel_diff_token1_pos1": rel1,
        "tolerance_rel": args.tol,
        "passed": passed,
    }
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    json.dump(report, open(args.out_json, "w", encoding="utf-8"), indent=2)
    print(json.dumps(report, indent=2))
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
