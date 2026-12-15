"""
PocketRadix .pkrdx Binary Model Exporter (v1)
=============================================
Exports either:
  1) A deterministic synthetic hybrid (Gated DeltaNet + GQA + MoE) .pkrdx checkpoint for C++17 testing, OR
  2) Real HuggingFace Qwen2.5 / Qwen3 model weights quantized to W4A16 or 1.58-bit Ternary RegLUT.

Usage:
  uv run python prep/export_pkrdx.py --synthetic --out prep/fixtures/mini_hybrid.pkrdx
  uv run python prep/export_pkrdx.py --hf-model Qwen/Qwen2.5-1.5B-Instruct --quant w4a16 --max-layers 2 --out model.pkrdx
"""

from __future__ import annotations

import argparse
import os
import struct
from typing import BinaryIO

import numpy as np


def _pack_w4a16(w: np.ndarray, group_size: int = 32) -> tuple[bytes, bytes, bytes]:
    out_d, in_d = w.shape
    gs = min(group_size, in_d)
    n_groups = in_d // gs
    w_g = w.reshape(out_d, n_groups, gs)
    mn = w_g.min(axis=-1)
    mx = w_g.max(axis=-1)
    span = mx - mn
    scales = np.where(span > 1e-8, span / 15.0, 1.0).astype(np.float32)
    zeros = mn.astype(np.float32)
    q = np.clip(np.rint((w_g - zeros[..., None]) / scales[..., None]), 0, 15).astype(np.uint8)
    q = q.reshape(out_d, in_d)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    return packed.tobytes(), scales.tobytes(), zeros.tobytes()


def _pack_ternary(w: np.ndarray) -> tuple[bytes, bytes]:
    out_d, in_d = w.shape
    mean_abs = np.maximum(np.mean(np.abs(w), axis=-1), 1e-6).astype(np.float32)
    normed = w / mean_abs[:, None]
    t = np.where(normed > 0.5, 1, np.where(normed < -0.5, -1, 0)).astype(np.int16)
    t4 = t.reshape(out_d, in_d // 4, 4) + 1
    packed = (t4[:, :, 0] + 3 * t4[:, :, 1] + 9 * t4[:, :, 2] + 27 * t4[:, :, 3]).astype(np.uint8)
    return packed.tobytes(), mean_abs.tobytes()


def _write_vec(f: BinaryIO, raw: bytes, elem_size: int) -> None:
    count = len(raw) // elem_size
    f.write(struct.pack("<Q", count))
    if raw:
        f.write(raw)


def write_quant_linear(f: BinaryIO, w: np.ndarray, quant_mode: int, group_size: int = 32) -> None:
    out_d, in_d = w.shape
    gs = min(group_size, in_d)
    f.write(struct.pack("<IIII", out_d, in_d, quant_mode, gs))
    if quant_mode == 0:  # FP32
        _write_vec(f, w.astype(np.float32).tobytes(), 4)
        _write_vec(f, b"", 1)
        _write_vec(f, b"", 4)
        _write_vec(f, b"", 4)
    elif quant_mode == 1:  # W4A16_ASYM
        packed, scales, zeros = _pack_w4a16(w.astype(np.float32), gs)
        _write_vec(f, b"", 4)
        _write_vec(f, packed, 1)
        _write_vec(f, scales, 4)
        _write_vec(f, zeros, 4)
    else:  # TERNARY_REGLUT_158
        packed, scales = _pack_ternary(w.astype(np.float32))
        _write_vec(f, b"", 4)
        _write_vec(f, packed, 1)
        _write_vec(f, scales, 4)
        _write_vec(f, b"", 4)


def export_synthetic(out_path: str, quant_mode: int = 1) -> None:
    rng = np.random.default_rng(2026)
    num_layers, d, n_qh, n_kvh, hd, inter, vocab, n_exp, top_k = 2, 32, 4, 2, 8, 64, 32, 4, 2
    kv_d = n_kvh * hd
    layer_types = bytearray(64)
    layer_types[0] = 1  # GATED_DELTANET_LINEAR
    layer_types[1] = 0  # FULL_GQA_ATTN

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        hdr = struct.pack(
            "<4sIIIIIIIIIIIIff64s",
            b"PKRD", 1, num_layers, d, n_qh, n_kvh, hd, inter, vocab,
            n_exp, top_k, quant_mode, 512, 1000000.0, 1e-6, bytes(layer_types),
        )
        f.write(hdr)
        f.write(rng.normal(0, 0.5, size=(vocab, d)).astype(np.float32).tobytes())
        for l in range(num_layers):
            f.write(np.ones(d, dtype=np.float32).tobytes())
            f.write(np.ones(d, dtype=np.float32).tobytes())
            if layer_types[l] == 0:
                write_quant_linear(f, rng.normal(0, 0.2, (d, d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (kv_d, d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (kv_d, d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (d, d)), quant_mode)
            else:
                write_quant_linear(f, rng.normal(0, 0.2, (kv_d, d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (kv_d, d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (kv_d, d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (d, kv_d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (n_kvh, d)), 0)
                write_quant_linear(f, rng.normal(0, 0.2, (n_kvh, d)), 0)
            if n_exp > 1:
                write_quant_linear(f, rng.normal(0, 0.2, (n_exp, d)), 0)
            for _ in range(n_exp):
                write_quant_linear(f, rng.normal(0, 0.2, (inter, d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (inter, d)), quant_mode)
                write_quant_linear(f, rng.normal(0, 0.2, (d, inter)), quant_mode)
        f.write(np.ones(d, dtype=np.float32).tobytes())
        write_quant_linear(f, rng.normal(0, 0.2, (vocab, d)), quant_mode)
    print(f"[OK] Exported synthetic .pkrdx ({os.path.getsize(out_path):,} bytes) -> {out_path}")


def export_hf_model(model_id: str, out_path: str, quant_mode: int = 1, max_layers: int = 2) -> None:
    """Export real HuggingFace Qwen2.5 / Qwen3 / Qwen3.5 / LFM2 dense weights into .pkrdx v1."""
    import torch
    from transformers import AutoModelForCausalLM

    print(f"[INFO] Loading {model_id} on CPU (max_layers={max_layers}, quant_mode={quant_mode})...")
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    cfg = model.config
    num_layers = min(max_layers, int(cfg.num_hidden_layers))
    d = int(cfg.hidden_size)
    n_qh = int(cfg.num_attention_heads)
    n_kvh = int(getattr(cfg, "num_key_value_heads", n_qh))
    hd = d // n_qh
    inter = int(cfg.intermediate_size)
    vocab = int(cfg.vocab_size)
    rope_theta = float(getattr(cfg, "rope_theta", 1000000.0))
    eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
    layer_types = bytearray(64)  # 0 = FULL_GQA_ATTN

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        hdr = struct.pack(
            "<4sIIIIIIIIIIIIff64s",
            b"PKRD", 1, num_layers, d, n_qh, n_kvh, hd, inter, vocab,
            1, 1, quant_mode, 2048, rope_theta, eps, bytes(layer_types),
        )
        f.write(hdr)
        f.write(model.model.embed_tokens.weight.detach().float().numpy().tobytes())
        for l in range(num_layers):
            lyr = model.model.layers[l]
            f.write(lyr.input_layernorm.weight.detach().float().numpy().tobytes())
            f.write(lyr.post_attention_layernorm.weight.detach().float().numpy().tobytes())
            write_quant_linear(f, lyr.self_attn.q_proj.weight.detach().float().numpy(), quant_mode)
            write_quant_linear(f, lyr.self_attn.k_proj.weight.detach().float().numpy(), quant_mode)
            write_quant_linear(f, lyr.self_attn.v_proj.weight.detach().float().numpy(), quant_mode)
            write_quant_linear(f, lyr.self_attn.o_proj.weight.detach().float().numpy(), quant_mode)
            write_quant_linear(f, lyr.mlp.gate_proj.weight.detach().float().numpy(), quant_mode)
            write_quant_linear(f, lyr.mlp.up_proj.weight.detach().float().numpy(), quant_mode)
            write_quant_linear(f, lyr.mlp.down_proj.weight.detach().float().numpy(), quant_mode)
        f.write(model.model.norm.weight.detach().float().numpy().tobytes())
        lm_w = model.lm_head.weight.detach().float().numpy() if hasattr(model, "lm_head") else model.model.embed_tokens.weight.detach().float().numpy()
        write_quant_linear(f, lm_w, quant_mode)
    print(f"[OK] Exported real HF model {model_id} ({num_layers} layers, {os.path.getsize(out_path):,} bytes) -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--hf-model", default=None, help="HuggingFace model ID (e.g. Qwen/Qwen2.5-0.5B-Instruct)")
    ap.add_argument("--max-layers", type=int, default=2)
    ap.add_argument("--quant", choices=["fp32", "w4a16", "ternary"], default="w4a16")
    ap.add_argument("--out", default="prep/fixtures/mini_hybrid.pkrdx")
    args = ap.parse_args()
    qmap = {"fp32": 0, "w4a16": 1, "ternary": 2}
    if args.synthetic:
        export_synthetic(args.out, qmap[args.quant])
    elif args.hf_model:
        export_hf_model(args.hf_model, args.out, qmap[args.quant], args.max_layers)
    else:
        raise SystemExit("Pass --synthetic or --hf-model <repo_id>.")


if __name__ == "__main__":
    main()
