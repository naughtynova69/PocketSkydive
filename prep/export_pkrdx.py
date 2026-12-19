"""
PocketRadix / OpenSky .pkrdx Binary Model Exporter (v1 + v2)
===========================================================
Exports either:
  1) A deterministic synthetic hybrid (Gated DeltaNet + GQA + MoE) checkpoint, OR
  2) Real HuggingFace Qwen2.5 / Qwen3 dense weights quantized to W4A16 (split-half
     SIMD layout, FP16 scales/zeros) or 1.58-bit Ternary RegLUT.

v2 format (default): 256-byte header "PKR2", 64-byte aligned sections,
zero-copy mmap / MapViewOfFile friendly, FP16 embeddings/scales/zeros, QKV biases,
tied lm_head, embedded BPE tokenizer, XGrammar-2 masks, optional INT8 GUI-JEPA,
and RQ2 steering tables.

Usage:
  uv run python prep/export_pkrdx.py --synthetic --format v2 --out prep/fixtures/mini_hybrid_v2.pkrdx
  uv run python prep/export_pkrdx.py --synthetic --format v1 --out prep/fixtures/mini_hybrid.pkrdx
  uv run python prep/export_pkrdx.py --hf-model Qwen/Qwen2.5-0.5B-Instruct --format v2 --out qwen05b.pkrdx
"""

from __future__ import annotations

import argparse
import io
import json
import os
import struct
import tempfile
from typing import BinaryIO, Optional

import numpy as np

from repack_weights import quantize_w4a16_split_half, pack_q4_split_half

# ---------------------------------------------------------------------------
# v1 helpers (kept for backward compatibility with existing fixtures)
# ---------------------------------------------------------------------------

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
    if quant_mode == 0:
        _write_vec(f, w.astype(np.float32).tobytes(), 4)
        _write_vec(f, b"", 1)
        _write_vec(f, b"", 4)
        _write_vec(f, b"", 4)
    elif quant_mode == 1:
        packed, scales, zeros = _pack_w4a16(w.astype(np.float32), gs)
        _write_vec(f, b"", 4)
        _write_vec(f, packed, 1)
        _write_vec(f, scales, 4)
        _write_vec(f, zeros, 4)
    else:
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
    layer_types[0] = 1
    layer_types[1] = 0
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
    print(f"[OK] Exported synthetic .pkrdx v1 ({os.path.getsize(out_path):,} bytes) -> {out_path}")


# ---------------------------------------------------------------------------
# v2 format constants & writers
# ---------------------------------------------------------------------------
V2_MAGIC = b"PKR2"
V2_VERSION = 2
V2_HEADER_BYTES = 256
V2_ALIGN = 64

FLAG_HAS_QKV_BIAS = 1 << 0
FLAG_TIED_LM_HEAD = 1 << 1
FLAG_HAS_STEERING = 1 << 2
FLAG_HAS_GUI_JEPA = 1 << 3
FLAG_HAS_BPE = 1 << 4
FLAG_HAS_XGRAMMAR = 1 << 5
FLAG_EMBED_INT8 = 1 << 6
FLAG_WEIGHTS_REPACK = 1 << 7

SEC_TOKENIZER = 0
SEC_XGRAMMAR = 1
SEC_GUI_JEPA = 2
SEC_STEERING = 3
SEC_EMBED = 4
SEC_LAYER_TBL = 5
SEC_LAYERS = 6
SEC_FINAL_NRM = 7
SEC_LM_HEAD = 8
SEC_RESERVED = 9
NUM_SECTIONS = 10

LAYOUT_FP32 = 0
LAYOUT_W4A16_G32 = 1
LAYOUT_W4A16_G128 = 2
LAYOUT_Q4_NEON_REPACKED = 3
LAYOUT_Q4_AVX2_REPACKED = 4
LAYOUT_TERNARY_REGLUT = 5
LAYOUT_Q4_VULKAN_REPACKED = 6


def align_up(v: int, a: int = V2_ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def _pack_header(h: dict) -> bytes:
    offsets = h["section_offsets"] + [0] * (NUM_SECTIONS - len(h["section_offsets"]))
    layer_types = bytearray(64)
    lt = h.get("layer_types", [])
    for i, v in enumerate(lt[:64]):
        layer_types[i] = v & 0xFF
    blob = struct.pack(
        "<4sIIIIIIIIIIIIIIIffIIIIII" + "Q" * NUM_SECTIONS + "64s16s",
        V2_MAGIC,
        V2_VERSION,
        V2_HEADER_BYTES,
        h["flags"],
        h["num_layers"],
        h["hidden_dim"],
        h["num_q_heads"],
        h["num_kv_heads"],
        h["head_dim"],
        h["intermediate_dim"],
        h["vocab_size"],
        h["num_experts"],
        h["top_k_experts"],
        h["quant_mode"],
        h["group_size"],
        h["max_seq_len"],
        h["rope_theta"],
        h["rms_norm_eps"],
        h["num_merges"],
        h["bos_token_id"],
        h["eos_token_id"],
        h["pad_token_id"],
        h["steering_rank"],
        h["layer_table_entries"],
        *offsets,
        bytes(layer_types),
        b"\x00" * 16,
    )
    assert len(blob) == V2_HEADER_BYTES, f"bad v2 header size {len(blob)}"
    return blob


def write_quant_linear_v2(f: BinaryIO, w: np.ndarray, layout: int, group_size: int = 32,
                          bias: Optional[np.ndarray] = None) -> int:
    """Write a 64-byte aligned v2 QT2 tensor record; returns total bytes written."""
    w = np.asarray(w, dtype=np.float32)
    out_d, in_d = w.shape
    if layout == LAYOUT_FP32:
        packed = w.astype(np.float32).tobytes()
        scales = b""
        zeros = b""
    elif layout == LAYOUT_TERNARY_REGLUT:
        packed, scales = _pack_ternary(w)
        scales = np.frombuffer(scales, dtype=np.float32).astype(np.float16).tobytes()
        zeros = b""
    else:
        gs = group_size
        packed, scales, zeros = quantize_w4a16_split_half(w, gs, fp16_stats=True)
    bias_bytes = bias.astype(np.float16).tobytes() if bias is not None else b""
    rec = struct.pack(
        "<4sIIIIQQQQ12s",
        b"QT2\x00", out_d, in_d, layout, group_size,
        len(packed), len(scales), len(zeros), len(bias_bytes), b"\x00" * 12,
    )
    assert len(rec) == 64
    f.write(rec)
    f.write(packed)
    f.write(scales)
    f.write(zeros)
    f.write(bias_bytes)
    total = len(rec) + len(packed) + len(scales) + len(zeros) + len(bias_bytes)
    # pad to 64-byte alignment
    pad = align_up(total) - total
    if pad:
        f.write(b"\x00" * pad)
    return total + pad


def build_tokenizer_section(vocab: Optional[list[str]] = None,
                            merges: Optional[list[tuple[int, int, int]]] = None,
                            bos: int = 1, eos: int = 2, pad: int = 0) -> bytes:
    if vocab is None:
        vocab = ["<unk>", "<s>", "</s>"] + [chr(b) if 32 <= b < 127 else f"<0x{b:02X}>" for b in range(256)]
    if merges is None:
        merges = []
    out = bytearray()
    out += struct.pack("<IIIII", len(vocab), len(merges), bos, eos, pad)
    for tok in vocab:
        raw = tok.encode("utf-8")
        ln = min(len(raw), 65535)
        out += struct.pack("<H", ln) + raw[:ln]
    for l, r, m in merges:
        out += struct.pack("<III", l, r, m)
    return bytes(out)


def build_xgrammar_section(vocab: Optional[list[str]] = None, num_states: int = 4) -> bytes:
    """Precomputed allowed-token bitsets for OpenSky action grammar states.
    States: 0=CLICK(idx), 1=TYPE(idx,text), 2=SCROLL(dir), 3=BACK/DONE."""
    if vocab is None:
        vocab = ["<unk>", "<s>", "</s>"] + [chr(b) if 32 <= b < 127 else "" for b in range(256)]
    n = len(vocab)
    mask_bytes = (n + 7) // 8
    states = [bytearray(mask_bytes) for _ in range(num_states)]

    def allow(state: int, idx: int):
        if 0 <= idx < n:
            states[state][idx // 8] |= 1 << (idx % 8)

    for i, tok in enumerate(vocab):
        tl = tok.lower()
        if tl.startswith("act:click") or tl in ("click", "tap") or tl.isdigit():
            allow(0, i)
        if tl.startswith("act:type") or tl == "type":
            allow(1, i)
        if tl.startswith("act:scroll") or tl in ("scroll", "up", "down", "left", "right"):
            allow(2, i)
        if tl.startswith("act:back") or tl.startswith("act:done") or tl in ("back", "done", "cancel"):
            allow(3, i)
    out = bytearray()
    out += struct.pack("<II", num_states, mask_bytes)
    for st in states:
        out += bytes(st)
    return bytes(out)


def build_steering_section(num_layers: int, rank_k: int, hidden_dim: int,
                           subspace_path: Optional[str] = None) -> bytes:
    if subspace_path and os.path.exists(subspace_path):
        data = np.load(subspace_path)
        U = data["U"].astype(np.float16) if "U" in data else np.zeros((num_layers, rank_k, hidden_dim), dtype=np.float16)
        tau = data["tau"].astype(np.float32) if "tau" in data else np.zeros((num_layers, 4), dtype=np.float32)
        gain = data["layer_gain"].astype(np.float32) if "layer_gain" in data else np.zeros((num_layers, 4), dtype=np.float32)
        return tau.tobytes() + gain.tobytes() + U.tobytes()
    tau = np.zeros((num_layers, 4), dtype=np.float32)
    gain = np.zeros((num_layers, 4), dtype=np.float32)
    U = np.zeros((num_layers, rank_k, hidden_dim), dtype=np.float16)
    return tau.tobytes() + gain.tobytes() + U.tobytes()


def export_synthetic_v2(out_path: str, layout: int = LAYOUT_W4A16_G32, group_size: int = 32,
                        gui_jepa_path: Optional[str] = None) -> None:
    rng = np.random.default_rng(2026)
    num_layers, d, n_qh, n_kvh, hd, inter, vocab_size, n_exp, top_k = 2, 64, 4, 2, 16, 128, 64, 4, 2
    kv_d = n_kvh * hd
    layer_types = [1, 0]  # DeltaNet, GQA
    flags = FLAG_HAS_QKV_BIAS | FLAG_TIED_LM_HEAD | FLAG_HAS_BPE | FLAG_HAS_XGRAMMAR | FLAG_WEIGHTS_REPACK
    flags |= FLAG_HAS_STEERING
    gui_blob = b""
    if gui_jepa_path and os.path.exists(gui_jepa_path):
        with open(gui_jepa_path, "rb") as gf:
            gui_blob = gf.read()
        flags |= FLAG_HAS_GUI_JEPA
    else:
        # Minimal zero-weight INT8 GUI-JEPA blob matching C++ deserialize format
        hid, acts = 16, 8
        blob = bytearray()
        blob += struct.pack("<IIII", 0x4A50524B, 1, hid, acts)
        blob += struct.pack("<ffff", 0.05, 0.05, 0.85, 1.0)
        blob += np.zeros((hid, 128), dtype=np.int8).tobytes()
        blob += np.full(hid, 1.0 / 127.0, dtype=np.float32).tobytes()
        blob += np.zeros(hid, dtype=np.float32).tobytes()
        blob += np.zeros((acts, hid), dtype=np.int8).tobytes()
        blob += np.full(acts, 1.0 / 127.0, dtype=np.float32).tobytes()
        blob += np.zeros(acts, dtype=np.float32).tobytes()
        gui_blob = bytes(blob)
        flags |= FLAG_HAS_GUI_JEPA

    # Build layers into an in-memory buffer while recording LayerTableEntry offsets.
    layer_buf = io.BytesIO()
    layer_entries = []
    for l in range(num_layers):
        start = layer_buf.tell()
        in_ln = np.ones(d, dtype=np.float16)
        post_ln = np.ones(d, dtype=np.float16)
        entry = {"input_ln_off": start, "post_attn_ln_off": start + in_ln.nbytes}
        layer_buf.write(in_ln.tobytes())
        layer_buf.write(post_ln.tobytes())

        def put_linear(w, bias=None):
            return write_quant_linear_v2(layer_buf, w, layout, group_size, bias)

        if layer_types[l] == 0:
            q_w = rng.normal(0, 0.2, (d, d)); k_w = rng.normal(0, 0.2, (kv_d, d)); v_w = rng.normal(0, 0.2, (kv_d, d)); o_w = rng.normal(0, 0.2, (d, d))
        else:
            q_w = rng.normal(0, 0.2, (kv_d, d)); k_w = rng.normal(0, 0.2, (kv_d, d)); v_w = rng.normal(0, 0.2, (kv_d, d)); o_w = rng.normal(0, 0.2, (d, kv_d))
        q_bias = rng.normal(0, 0.02, (q_w.shape[0],)).astype(np.float16)
        k_bias = rng.normal(0, 0.02, (k_w.shape[0],)).astype(np.float16)
        v_bias = rng.normal(0, 0.02, (v_w.shape[0],)).astype(np.float16)
        entry["q_proj_off"] = layer_buf.tell(); put_linear(q_w)
        entry["k_proj_off"] = layer_buf.tell(); put_linear(k_w)
        entry["v_proj_off"] = layer_buf.tell(); put_linear(v_w)
        entry["o_proj_off"] = layer_buf.tell(); put_linear(o_w)
        entry["q_bias_off"] = layer_buf.tell(); layer_buf.write(q_bias.tobytes())
        entry["k_bias_off"] = layer_buf.tell(); layer_buf.write(k_bias.tobytes())
        entry["v_bias_off"] = layer_buf.tell(); layer_buf.write(v_bias.tobytes())
        entry["router_off"] = layer_buf.tell()
        write_quant_linear_v2(layer_buf, rng.normal(0, 0.2, (n_exp, d)), LAYOUT_FP32, 32)
        entry["experts_off"] = layer_buf.tell()
        for _ in range(n_exp):
            put_linear(rng.normal(0, 0.2, (inter, d)))
            put_linear(rng.normal(0, 0.2, (inter, d)))
            put_linear(rng.normal(0, 0.2, (d, inter)))
        entry["layer_bytes"] = layer_buf.tell() - start
        layer_entries.append(entry)

    layer_table = bytearray()
    for e in layer_entries:
        layer_table += struct.pack(
            "<12Q",
            e["input_ln_off"], e["post_attn_ln_off"], e["q_proj_off"], e["k_proj_off"],
            e["v_proj_off"], e["o_proj_off"], e["q_bias_off"], e["k_bias_off"],
            e["v_bias_off"], e["router_off"], e["experts_off"], e["layer_bytes"],
        )

    embed = rng.normal(0, 0.5, size=(vocab_size, d)).astype(np.float16).tobytes()
    final_norm = np.ones(d, dtype=np.float16).tobytes()
    tokenizer = build_tokenizer_section()
    xgrammar = build_xgrammar_section()
    steering = build_steering_section(num_layers, 4, d)

    header = {
        "flags": flags,
        "num_layers": num_layers, "hidden_dim": d, "num_q_heads": n_qh, "num_kv_heads": n_kvh,
        "head_dim": hd, "intermediate_dim": inter, "vocab_size": vocab_size,
        "num_experts": n_exp, "top_k_experts": top_k, "quant_mode": layout, "group_size": group_size,
        "max_seq_len": 512, "rope_theta": 1000000.0, "rms_norm_eps": 1e-6,
        "num_merges": 0, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
        "steering_rank": 4, "layer_table_entries": num_layers, "layer_types": layer_types,
        "section_offsets": [],
    }
    sections = [
        (SEC_TOKENIZER, tokenizer),
        (SEC_XGRAMMAR, xgrammar),
        (SEC_GUI_JEPA, gui_blob),
        (SEC_STEERING, steering),
        (SEC_EMBED, embed),
        (SEC_LAYER_TBL, bytes(layer_table)),
        (SEC_LAYERS, layer_buf.getvalue()),
        (SEC_FINAL_NRM, final_norm),
        (SEC_LM_HEAD, b""),  # omitted because TIED_LM_HEAD
        (SEC_RESERVED, b""),
    ]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    offsets = [0] * NUM_SECTIONS
    with open(out_path, "wb") as f:
        f.write(b"\x00" * V2_HEADER_BYTES)
        for sid, data in sections:
            if not data:
                offsets[sid] = 0
                continue
            pos = f.tell()
            pad = align_up(pos) - pos
            if pad:
                f.write(b"\x00" * pad)
            offsets[sid] = f.tell()
            f.write(data)
        header["section_offsets"] = offsets
        f.seek(0)
        f.write(_pack_header(header))
    print(f"[OK] Exported synthetic .pkrdx v2 ({os.path.getsize(out_path):,} bytes) -> {out_path}")


# ---------------------------------------------------------------------------
# Real HuggingFace streaming exporter (v2)
# ---------------------------------------------------------------------------
def _read_tokenizer_json(model_dir: str, vocab_size: int):
    vocab = None
    merges = None
    tok_path = os.path.join(model_dir, "tokenizer.json")
    if os.path.exists(tok_path):
        with open(tok_path, "r", encoding="utf-8") as f:
            tj = json.load(f)
        model = tj.get("model", {})
        raw_vocab = model.get("vocab", {})
        if raw_vocab:
            inv = [""] * vocab_size
            for tok, idx in raw_vocab.items():
                if 0 <= idx < vocab_size:
                    inv[idx] = tok
            vocab = inv
        raw_merges = model.get("merges", [])
        if raw_merges and raw_vocab:
            merges = []
            for m in raw_merges[:200000]:
                if isinstance(m, str):
                    parts = m.split(" ")
                    if len(parts) == 2:
                        l = raw_vocab.get(parts[0]); r = raw_vocab.get(parts[1])
                        if l is not None and r is not None:
                            merged = raw_vocab.get(parts[0] + parts[1])
                            if merged is not None:
                                merges.append((l, r, merged))
    return vocab, merges or []


def export_hf_model_v2(model_id: str, out_path: str, layout: int = LAYOUT_W4A16_G32,
                       group_size: int = 32, max_layers: Optional[int] = None,
                       gui_jepa_path: Optional[str] = None, subspace_path: Optional[str] = None,
                       tied_lm_head: Optional[bool] = None) -> None:
    """Streaming shard-by-shard exporter for dense Qwen2.5/Qwen3 checkpoints."""
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig

    from huggingface_hub import snapshot_download

    cfg = AutoConfig.from_pretrained(model_id)
    num_layers = int(cfg.num_hidden_layers)
    if max_layers is not None:
        num_layers = min(num_layers, max_layers)
    d = int(cfg.hidden_size)
    n_qh = int(cfg.num_attention_heads)
    n_kvh = int(getattr(cfg, "num_key_value_heads", n_qh))
    hd = d // n_qh
    inter = int(cfg.intermediate_size)
    vocab_size = int(cfg.vocab_size)
    rope_theta = float(getattr(cfg, "rope_theta", 1000000.0))
    eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
    n_exp = int(getattr(cfg, "num_experts", getattr(cfg, "num_local_experts", 1)) or 1)
    top_k = int(getattr(cfg, "num_experts_per_tok", 1) or 1)
    tie = bool(getattr(cfg, "tie_word_embeddings", False)) if tied_lm_head is None else tied_lm_head

    local_dir = snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors", "*.safetensors.index.json", "*.txt"])
    shard_files = sorted(f for f in os.listdir(local_dir) if f.endswith(".safetensors"))
    if not shard_files:
        raise RuntimeError(f"No safetensors shards found in {local_dir}")
    # Build tensor -> shard map via index if available, else linear scan headers.
    tensor_to_shard = {}
    idx_path = os.path.join(local_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            idx = json.load(f)
        for tname, shard in idx.get("weight_map", {}).items():
            tensor_to_shard[tname] = os.path.join(local_dir, shard)
    else:
        for sf in shard_files:
            p = os.path.join(local_dir, sf)
            with safe_open(p, framework="pt", device="cpu") as f:
                for k in f.keys():
                    tensor_to_shard[k] = p

    def get_tensor(name: str) -> np.ndarray:
        path = tensor_to_shard.get(name)
        if path is None:
            raise KeyError(f"Tensor not found: {name}")
        with safe_open(path, framework="pt", device="cpu") as f:
            return f.get_tensor(name).float().numpy()

    vocab, merges = _read_tokenizer_json(local_dir, vocab_size)
    tokenizer = build_tokenizer_section(vocab, merges)
    xgrammar = build_xgrammar_section(vocab)
    gui_blob = b""
    if gui_jepa_path and os.path.exists(gui_jepa_path):
        with open(gui_jepa_path, "rb") as gf:
            gui_blob = gf.read()
    steering = build_steering_section(num_layers, 4, d, subspace_path)

    tmp_embed = tempfile.TemporaryFile()
    emb = get_tensor("model.embed_tokens.weight")
    tmp_embed.write(emb.astype(np.float16).tobytes())
    del emb

    layer_tmp = tempfile.TemporaryFile()
    layer_entries = []
    has_qkv_bias = False
    for l in range(num_layers):
        start = layer_tmp.tell()
        prefix = f"model.layers.{l}."
        in_ln = get_tensor(prefix + "input_layernorm.weight").astype(np.float16)
        post_ln = get_tensor(prefix + "post_attention_layernorm.weight").astype(np.float16)
        entry = {"input_ln_off": start, "post_attn_ln_off": start + in_ln.nbytes}
        layer_tmp.write(in_ln.tobytes())
        layer_tmp.write(post_ln.tobytes())
        q_w = get_tensor(prefix + "self_attn.q_proj.weight")
        k_w = get_tensor(prefix + "self_attn.k_proj.weight")
        v_w = get_tensor(prefix + "self_attn.v_proj.weight")
        o_w = get_tensor(prefix + "self_attn.o_proj.weight")
        try:
            q_b = get_tensor(prefix + "self_attn.q_proj.bias").astype(np.float16); has_qkv_bias = True
        except KeyError:
            q_b = None
        try:
            k_b = get_tensor(prefix + "self_attn.k_proj.bias").astype(np.float16); has_qkv_bias = True
        except KeyError:
            k_b = None
        try:
            v_b = get_tensor(prefix + "self_attn.v_proj.bias").astype(np.float16); has_qkv_bias = True
        except KeyError:
            v_b = None
        entry["q_proj_off"] = layer_tmp.tell(); write_quant_linear_v2(layer_tmp, q_w, layout, group_size)
        entry["k_proj_off"] = layer_tmp.tell(); write_quant_linear_v2(layer_tmp, k_w, layout, group_size)
        entry["v_proj_off"] = layer_tmp.tell(); write_quant_linear_v2(layer_tmp, v_w, layout, group_size)
        entry["o_proj_off"] = layer_tmp.tell(); write_quant_linear_v2(layer_tmp, o_w, layout, group_size)
        entry["q_bias_off"] = layer_tmp.tell()
        if q_b is not None: layer_tmp.write(q_b.tobytes())
        entry["k_bias_off"] = layer_tmp.tell()
        if k_b is not None: layer_tmp.write(k_b.tobytes())
        entry["v_bias_off"] = layer_tmp.tell()
        if v_b is not None: layer_tmp.write(v_b.tobytes())
        # Dense MLP (gate/up/down) or MoE experts (not fully streamed for exotic layouts)
        entry["router_off"] = layer_tmp.tell()
        try:
            gate_w = get_tensor(prefix + "mlp.gate_proj.weight")
            up_w = get_tensor(prefix + "mlp.up_proj.weight")
            down_w = get_tensor(prefix + "mlp.down_proj.weight")
            entry["experts_off"] = layer_tmp.tell()
            write_quant_linear_v2(layer_tmp, gate_w, layout, group_size)
            write_quant_linear_v2(layer_tmp, up_w, layout, group_size)
            write_quant_linear_v2(layer_tmp, down_w, layout, group_size)
        except KeyError:
            # MoE checkpoint: router + experts.* tensors
            router_w = get_tensor(prefix + "mlp.gate.weight")
            write_quant_linear_v2(layer_tmp, router_w, LAYOUT_FP32, 32)
            entry["experts_off"] = layer_tmp.tell()
            for e in range(n_exp):
                ep = prefix + f"mlp.experts.{e}."
                write_quant_linear_v2(layer_tmp, get_tensor(ep + "gate_proj.weight"), layout, group_size)
                write_quant_linear_v2(layer_tmp, get_tensor(ep + "up_proj.weight"), layout, group_size)
                write_quant_linear_v2(layer_tmp, get_tensor(ep + "down_proj.weight"), layout, group_size)
        entry["layer_bytes"] = layer_tmp.tell() - start
        layer_entries.append(entry)
        print(f"[export v2] layer {l + 1}/{num_layers} done")

    layer_table = bytearray()
    for e in layer_entries:
        layer_table += struct.pack(
            "<12Q",
            e["input_ln_off"], e["post_attn_ln_off"], e["q_proj_off"], e["k_proj_off"],
            e["v_proj_off"], e["o_proj_off"], e["q_bias_off"], e["k_bias_off"],
            e["v_bias_off"], e["router_off"], e["experts_off"], e["layer_bytes"],
        )
    final_norm = get_tensor("model.norm.weight").astype(np.float16).tobytes()

    lm_tmp = None
    if not tie:
        lm_tmp = tempfile.TemporaryFile()
        lm_w = get_tensor("lm_head.weight")
        write_quant_linear_v2(lm_tmp, lm_w, layout, group_size)
        lm_tmp.seek(0)

    flags = FLAG_HAS_BPE | FLAG_HAS_XGRAMMAR | FLAG_WEIGHTS_REPACK
    if has_qkv_bias: flags |= FLAG_HAS_QKV_BIAS
    if tie: flags |= FLAG_TIED_LM_HEAD
    if gui_blob: flags |= FLAG_HAS_GUI_JEPA
    flags |= FLAG_HAS_STEERING

    header = {
        "flags": flags,
        "num_layers": num_layers, "hidden_dim": d, "num_q_heads": n_qh, "num_kv_heads": n_kvh,
        "head_dim": hd, "intermediate_dim": inter, "vocab_size": vocab_size,
        "num_experts": n_exp, "top_k_experts": top_k, "quant_mode": layout, "group_size": group_size,
        "max_seq_len": int(getattr(cfg, "max_position_embeddings", 4096)),
        "rope_theta": rope_theta, "rms_norm_eps": eps, "num_merges": len(merges),
        "bos_token_id": int(getattr(cfg, "bos_token_id", 1) or 1),
        "eos_token_id": int(getattr(cfg, "eos_token_id", 2) or 2),
        "pad_token_id": int(getattr(cfg, "pad_token_id", 0) or 0),
        "steering_rank": 4, "layer_table_entries": num_layers,
        "layer_types": [0] * num_layers, "section_offsets": [],
    }

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    offsets = [0] * NUM_SECTIONS
    with open(out_path, "wb") as f:
        f.write(b"\x00" * V2_HEADER_BYTES)

        def write_section(sid: int, data: bytes):
            if not data:
                offsets[sid] = 0
                return
            pos = f.tell()
            pad = align_up(pos) - pos
            if pad: f.write(b"\x00" * pad)
            offsets[sid] = f.tell()
            f.write(data)

        write_section(SEC_TOKENIZER, tokenizer)
        write_section(SEC_XGRAMMAR, xgrammar)
        write_section(SEC_GUI_JEPA, gui_blob)
        write_section(SEC_STEERING, steering)
        # Embed section streamed from temp file
        pos = f.tell(); pad = align_up(pos) - pos
        if pad: f.write(b"\x00" * pad)
        offsets[SEC_EMBED] = f.tell()
        tmp_embed.seek(0)
        while True:
            chunk = tmp_embed.read(8 * 1024 * 1024)
            if not chunk: break
            f.write(chunk)
        tmp_embed.close()
        write_section(SEC_LAYER_TBL, bytes(layer_table))
        pos = f.tell(); pad = align_up(pos) - pos
        if pad: f.write(b"\x00" * pad)
        offsets[SEC_LAYERS] = f.tell()
        layer_tmp.seek(0)
        while True:
            chunk = layer_tmp.read(8 * 1024 * 1024)
            if not chunk: break
            f.write(chunk)
        layer_tmp.close()
        write_section(SEC_FINAL_NRM, final_norm)
        if lm_tmp is not None:
            pos = f.tell(); pad = align_up(pos) - pos
            if pad: f.write(b"\x00" * pad)
            offsets[SEC_LM_HEAD] = f.tell()
            while True:
                chunk = lm_tmp.read(8 * 1024 * 1024)
                if not chunk: break
                f.write(chunk)
            lm_tmp.close()
        offsets[SEC_RESERVED] = 0
        header["section_offsets"] = offsets
        f.seek(0)
        f.write(_pack_header(header))
    print(f"[OK] Exported HF model {model_id} as .pkrdx v2 ({os.path.getsize(out_path):,} bytes, "
          f"{num_layers} layers, tied_lm_head={tie}) -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--hf-model", default=None, help="HuggingFace model ID (e.g. Qwen/Qwen2.5-0.5B-Instruct)")
    ap.add_argument("--max-layers", type=int, default=None)
    ap.add_argument("--quant", choices=["fp32", "w4a16", "ternary"], default="w4a16")
    ap.add_argument("--format", choices=["v1", "v2"], default="v2")
    ap.add_argument("--layout", choices=["generic", "neon", "avx2", "vulkan"], default="avx2")
    ap.add_argument("--group-size", type=int, default=32)
    ap.add_argument("--gui-jepa", default=None)
    ap.add_argument("--subspace", default=None)
    ap.add_argument("--tied-lm-head", action="store_true")
    ap.add_argument("--out", default="prep/fixtures/mini_hybrid_v2.pkrdx")
    args = ap.parse_args()
    qmap = {"fp32": 0, "w4a16": 1, "ternary": 2}
    layout_map = {"generic": LAYOUT_W4A16_G32, "neon": LAYOUT_Q4_NEON_REPACKED,
                  "avx2": LAYOUT_Q4_AVX2_REPACKED, "vulkan": LAYOUT_Q4_VULKAN_REPACKED}
    if args.quant == "fp32":
        layout = LAYOUT_FP32
    elif args.quant == "ternary":
        layout = LAYOUT_TERNARY_REGLUT
    else:
        layout = layout_map[args.layout]
        if args.group_size == 128 and args.layout == "generic":
            layout = LAYOUT_W4A16_G128
    if args.synthetic:
        if args.format == "v1":
            export_synthetic(args.out, qmap[args.quant])
        else:
            export_synthetic_v2(args.out, layout=layout, group_size=args.group_size, gui_jepa_path=args.gui_jepa)
    elif args.hf_model:
        if args.format == "v1":
            raise SystemExit("HF v1 export removed from this path; use --format v2")
        export_hf_model_v2(args.hf_model, args.out, layout=layout, group_size=args.group_size,
                           max_layers=args.max_layers, gui_jepa_path=args.gui_jepa,
                           subspace_path=args.subspace,
                           tied_lm_head=True if args.tied_lm_head else None)
    else:
        raise SystemExit("Pass --synthetic or --hf-model <repo_id>.")


if __name__ == "__main__":
    main()
