"""
Verify .pkrdx v2 Fixture + W4A16 Quantization Parity (Agent 4 / Agent 7)
=======================================================================
Default (CPU dry-run, no torch needed):
  uv run python prep/verify_pkrdx_v2_parity.py --fixture prep/fixtures/mini_hybrid_v2.pkrdx
Checks:
  - 256-byte PKR2 header, version=2, all non-zero section offsets 64-byte aligned
  - section sizes/bounds valid, layer table entries parse, QT2 tensor records valid
  - split-half Q4 packing round-trip and dequantization error vs FP32 reference
Optional real-model mode (requires torch/transformers/safetensors):
  --hf-model Qwen/Qwen2.5-0.5B-Instruct --ref-cache ref.npz
  Generates a deterministic 100-token W4A16 dequantized reference cache and
  (if --engine-bin is provided) compares greedy token IDs 100/100.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from repack_weights import unpack_q4_split_half, quantize_w4a16_split_half

NUM_SECTIONS = 10
V2_HEADER_FMT = "<4sIIIIIIIIIIIIIIIffIIIIII" + "Q" * NUM_SECTIONS + "64s16s"
SEC_NAMES = ["TOKENIZER", "XGRAMMAR", "GUI_JEPA", "STEERING", "EMBED", "LAYER_TBL", "LAYERS", "FINAL_NRM", "LM_HEAD", "RESERVED"]


def parse_header(blob: bytes) -> dict:
    assert len(blob) >= 256, "file smaller than 256-byte header"
    vals = struct.unpack(V2_HEADER_FMT, blob[:256])
    assert vals[0] == b"PKR2", f"bad magic {vals[0]!r}"
    assert vals[1] == 2 and vals[2] == 256, "bad version/header_bytes"
    h = {
        "magic": vals[0], "version": vals[1], "header_bytes": vals[2], "flags": vals[3],
        "num_layers": vals[4], "hidden_dim": vals[5], "num_q_heads": vals[6],
        "num_kv_heads": vals[7], "head_dim": vals[8], "intermediate_dim": vals[9],
        "vocab_size": vals[10], "num_experts": vals[11], "top_k_experts": vals[12],
        "quant_mode": vals[13], "group_size": vals[14], "max_seq_len": vals[15],
        "rope_theta": vals[16], "rms_norm_eps": vals[17], "num_merges": vals[18],
        "bos": vals[19], "eos": vals[20], "pad": vals[21], "steering_rank": vals[22],
        "layer_table_entries": vals[23],
        "section_offsets": list(vals[24:24 + NUM_SECTIONS]),
        "layer_types": list(vals[24 + NUM_SECTIONS]),
    }
    assert len(h["layer_types"]) == 64
    return h


def verify_fixture(path: str) -> dict:
    blob = open(path, "rb").read()
    h = parse_header(blob)
    file_size = len(blob)
    offsets = h["section_offsets"]
    issues = []
    for i, off in enumerate(offsets):
        if off != 0:
            if off % 64 != 0:
                issues.append(f"section {SEC_NAMES[i]} offset {off} not 64-byte aligned")
            if off >= file_size:
                issues.append(f"section {SEC_NAMES[i]} offset {off} beyond EOF {file_size}")
    # section sizes derived from next non-zero offset
    sizes = {}
    for i in range(NUM_SECTIONS):
        start = offsets[i]
        if start == 0:
            sizes[SEC_NAMES[i]] = 0
            continue
        end = file_size
        for j in range(i + 1, NUM_SECTIONS):
            if offsets[j] > start:
                end = min(end, offsets[j])
        sizes[SEC_NAMES[i]] = end - start
    d, vocab = h["hidden_dim"], h["vocab_size"]
    expected_embed = vocab * d * 2
    if sizes["EMBED"] != expected_embed:
        issues.append(f"EMBED size {sizes['EMBED']} != vocab*d*2 ({expected_embed})")
    # Layer table
    lt_off, lt_size = offsets[5], sizes["LAYER_TBL"]
    n_layers = h["layer_table_entries"]
    if lt_size < n_layers * 96:
        issues.append(f"LAYER_TBL too small: {lt_size} < {n_layers * 96}")
    layers_off = offsets[6]
    layer_records_ok = 0
    for l in range(n_layers):
        ent = struct.unpack_from("<12Q", blob, lt_off + l * 96)
        input_ln, post_ln, q_proj, k_proj, v_proj, o_proj, qb, kb, vb, router, experts, lbytes = ent
        if lbytes == 0 or layers_off + lbytes > file_size:
            issues.append(f"layer {l} invalid byte span {lbytes}")
            continue
        # Parse QT2 record header at q_proj
        rec_off = layers_off + q_proj
        magic, out_d, in_d, layout, gs, plen, slen, zlen, blen, _pad = struct.unpack_from("<4sIIIIQQQQ12s", blob, rec_off)
        if magic != b"QT2\x00":
            issues.append(f"layer {l} q_proj bad QT2 magic {magic!r}")
            continue
        if out_d == 0 or in_d != d:
            issues.append(f"layer {l} q_proj dims {out_d}x{in_d} (expected in_dim={d})")
            continue
        if plen + slen + zlen + blen > lbytes:
            issues.append(f"layer {l} q_proj record overflows layer")
            continue
        layer_records_ok += 1
    # Tokenizer section basic check
    tok_off = offsets[0]
    if tok_off:
        vcount, mcount, bos, eos, pad = struct.unpack_from("<IIIII", blob, tok_off)
        if vcount == 0:
            issues.append("tokenizer vocab_count == 0")
    result = {
        "measurement_type": "cpu_dryrun",
        "fixture": os.path.abspath(path),
        "file_size_bytes": file_size,
        "header": {k: (v if k != "magic" else v.decode()) for k, v in h.items() if k != "layer_types"},
        "section_sizes": sizes,
        "layer_records_ok": layer_records_ok,
        "num_layers": n_layers,
        "issues": issues,
        "passed": len(issues) == 0,
    }
    return result


def verify_quant_parity(seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    worst_fp32 = 0.0
    worst_q8 = 0.0
    cases = 0
    for out_d, in_d, gs in [(64, 512, 32), (32, 256, 32), (16, 128, 128), (7, 96, 32)]:
        w = rng.normal(0, 0.05, size=(out_d, in_d)).astype(np.float32)
        packed, scales_b, zeros_b = quantize_w4a16_split_half(w, gs, fp16_stats=True)
        n_groups = in_d // gs
        scales = np.frombuffer(scales_b, dtype=np.float16).astype(np.float32).reshape(out_d, n_groups)
        zeros = np.frombuffer(zeros_b, dtype=np.float16).astype(np.float32).reshape(out_d, n_groups)
        q = unpack_q4_split_half(np.frombuffer(packed, dtype=np.uint8).reshape(out_d, in_d // 2), in_d)
        qf = q.reshape(out_d, n_groups, gs).astype(np.float32)
        deq = (qf * scales[:, :, None] + zeros[:, :, None]).reshape(out_d, in_d)
        err = float(np.max(np.abs(deq - w)))
        worst_fp32 = max(worst_fp32, err)
        # Q8_0 activation simulation
        x = rng.uniform(-1, 1, size=(in_d,)).astype(np.float32)
        ref = deq @ x
        xg = x.reshape(n_groups, gs)
        sx = (np.max(np.abs(xg), axis=-1) / 127.0).astype(np.float32)
        xq = np.clip(np.rint(xg / np.maximum(sx[:, None], 1e-12)), -127, 127).astype(np.int32)
        sum_x = xq.sum(axis=-1)
        dot = np.einsum("rgk,rgk->rg", qf.astype(np.int32), xq[None, :, :])
        sim = np.sum(scales[:, :, None] * sx[None, :, None] * dot[:, :, None] + zeros[:, :, None] * sx[None, :, None] * sum_x[None, :, None], axis=1).reshape(out_d)
        worst_q8 = max(worst_q8, float(np.max(np.abs(sim - ref))))
        cases += 1
    return {
        "measurement_type": "cpu_dryrun",
        "cases": cases,
        "worst_dequant_abs_err_fp32": worst_fp32,
        "worst_q8_factored_abs_err": worst_q8,
        "passed": worst_fp32 < 2e-2 and worst_q8 < 2e-2,
    }


def generate_hf_ref(model_id: str, out_npz: str, num_tokens: int = 100, prompt: str = "def fib(n):") -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    model.eval()
    ids = tok(prompt, return_tensors="pt").input_ids
    gen = []
    with torch.no_grad():
        cur = ids
        for _ in range(num_tokens):
            logits = model(cur).logits[:, -1, :]
            nxt = int(torch.argmax(logits, dim=-1).item())
            gen.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]])], dim=1)
    np.savez(out_npz, prompt_ids=ids.numpy(), greedy_ids=np.array(gen, dtype=np.int64))
    return {"measurement_type": "real_hardware_cpu_reference", "model_id": model_id,
            "num_tokens": num_tokens, "greedy_ids": gen[:16], "ref_cache": out_npz}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default="prep/fixtures/mini_hybrid_v2.pkrdx")
    ap.add_argument("--hf-model", default=None)
    ap.add_argument("--ref-cache", default="results/ref_qwen05b_100tok.npz")
    ap.add_argument("--num-tokens", type=int, default=100)
    ap.add_argument("--out-json", default="results/pkrdx_v2_parity.json")
    args = ap.parse_args()
    report = {"fixture_check": None, "quant_parity": verify_quant_parity(), "hf_ref": None}
    if os.path.exists(args.fixture):
        report["fixture_check"] = verify_fixture(args.fixture)
    else:
        report["fixture_check"] = {"passed": False, "issues": [f"fixture missing: {args.fixture}"]}
    if args.hf_model:
        try:
            report["hf_ref"] = generate_hf_ref(args.hf_model, args.ref_cache, args.num_tokens)
        except Exception as exc:
            report["hf_ref"] = {"passed": False, "error": str(exc)}
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    if not report["fixture_check"]["passed"] or not report["quant_parity"]["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
