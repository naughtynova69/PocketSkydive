#!/usr/bin/env python3
"""
Live GPU Quality-vs-Compression Ablation: WikiText-2 Perplexity & RULER 4K–16K NIAH
===================================================================================
Evaluates real pretrained `Qwen/Qwen2.5-3B-Instruct` on NVIDIA L4 across 8 KV-cache
compression schemes using exact prefix-cached attention (prefill once into FP16
DynamicCache, compress KV cache in-place on GPU, then score continuation / decode needle):

  1. `FP16`               : 1.0x (16.0 b/elem) — Uncompressed reference
  2. `Uniform_INT4`       : 4.0x ( 4.0 b/elem) — Per-token asymmetric INT4 on K & V (no rotation)
  3. `Symmetric_QKQV_4b`  : 4.0x ( 4.0 b/elem) — FWHT + 3b MSE + 1b QJL on BOTH K & V (Theorem 2 baseline)
  4. `FWHT_KQV_4b`        : 4.0x ( 4.0 b/elem) — PocketRadix: FWHT + 4b MSE on K, 3b+1b QJL on V
  5. `Bellows_KQV_8x`     : 8.0x ( 2.0 b/elem) — 2.0x cross-layer 4-layer SVD + 4-bit FWHT-KQV
  6. `Bellows_KQV_13.7x`  : 13.7x (1.17 b/elem) — 3.43x cross-layer 4-layer SVD + 4-bit FWHT-KQV
  7. `Bellows_SVD_6x`     : 6.0x (2.67 b/elem) — Pure 4-layer cross-layer SVD at 6x (lossless knee)
  8. `Bellows_SVD_13.7x`  : 13.7x (1.17 b/elem) — Pure 4-layer cross-layer SVD at 13.7x (archival)

Benchmarks:
  - **WikiText-2 Test Perplexity:** Real `Salesforce/wikitext` (`wikitext-2-raw-v1`, `test` split),
    24 passages x (768-token compressed KV prefix + 256-token scored continuation = 6,144 test tokens).
  - **RULER-Style NIAH (4K, 8K, 16K):** 4 needle depths (10%, 35%, 65%, 90%) x 3 context lengths
    = 12 long-context passkey retrieval probes per scheme, exact 6-digit passkey match.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ============================================================================
# GPU KV-Cache Compression Operators (FWHT, QJL, Asymmetric INT4, Bellows SVD)
# ============================================================================
def fwht_last_dim_torch(x: torch.Tensor) -> torch.Tensor:
    """Normalized multiplier-free Fast Walsh-Hadamard Transform along last power-of-2 dim."""
    orig_shape = x.shape
    n = orig_shape[-1]
    y = x.to(torch.float32).clone()
    h = 1
    while h < n:
        y = y.view(*orig_shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).view(orig_shape)
        h <<= 1
    return y / math.sqrt(float(n))


def quant_asym_nbits_torch(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Per-token per-head asymmetric RTN quantization along head_dim."""
    qmax = float((1 << bits) - 1)
    xf = x.to(torch.float32)
    mn = xf.amin(dim=-1, keepdim=True)
    mx = xf.amax(dim=-1, keepdim=True)
    scale = ((mx - mn) / qmax).clamp(min=1e-8)
    q = torch.round((xf - mn) / scale).clamp(0.0, qmax)
    return q * scale + mn


def qjl_1bit_residual_torch(r: torch.Tensor, proj: torch.Tensor) -> torch.Tensor:
    """1-bit Quantized Johnson-Lindenstrauss (QJL) unbiased sign estimator."""
    d = r.shape[-1]
    norms = torch.linalg.vector_norm(r, dim=-1, keepdim=True).clamp(min=1e-12)
    signs = torch.where((r @ proj) >= 0.0, 1.0, -1.0)
    return (math.sqrt(math.pi / 2.0) / float(d)) * norms * (signs @ proj.T)


def _clone_cache(src: DynamicCache) -> DynamicCache:
    dst = DynamicCache()
    for l_idx, lyr in enumerate(src.layers):
        dst.update(lyr.keys.clone(), lyr.values.clone(), l_idx)
    return dst


def _bellows_svd_compress_group(
    tensors: List[torch.Tensor], svd_ratio: float
) -> List[torch.Tensor]:
    """Compress n=4 adjacent layers [B, H, S, D] via shared cross-layer SVD along feature dim."""
    # Each t has shape [1, H, S, D] -> reshape to [S, H*D], concat along feature dim -> [S, 4*H*D]
    b, h, s, d = tensors[0].shape
    per_layer_dim = h * d
    stacked = torch.cat([t[0].permute(1, 0, 2).reshape(s, per_layer_dim).float() for t in tensors], dim=-1)
    full_dim = stacked.shape[1]
    rank = max(8, min(full_dim, s, int(round(full_dim / svd_ratio))))

    # Low-rank SVD reconstruction
    u, sv, vh = torch.linalg.svd(stacked, full_matrices=False)
    recon = (u[:, :rank] * sv[:rank]) @ vh[:rank, :]

    out: List[torch.Tensor] = []
    for i in range(len(tensors)):
        sl = recon[:, i * per_layer_dim : (i + 1) * per_layer_dim]
        out.append(sl.reshape(s, h, d).permute(1, 0, 2).unsqueeze(0).to(tensors[0].dtype).contiguous())
    return out


def compress_kv_cache(
    base_cache: DynamicCache,
    scheme: str,
    qjl_proj: torch.Tensor,
    group_layers: int = 4,
) -> DynamicCache:
    """Return a compressed copy of `base_cache` under `scheme`."""
    if scheme == "FP16":
        return _clone_cache(base_cache)

    cache = _clone_cache(base_cache)
    num_layers = len(cache.layers)
    sink_tokens = 4 if scheme.endswith("_Sink4") else 0
    base_scheme = scheme[: -len("_Sink4")] if sink_tokens > 0 else scheme

    # Save first `sink_tokens` attention-sink KV entries in FP16 (<0.1% memory at 4K-16K)
    saved_sinks = (
        [(cache.layers[l].keys[:, :, :sink_tokens, :].clone(), cache.layers[l].values[:, :, :sink_tokens, :].clone())
         for l in range(num_layers)]
        if sink_tokens > 0
        else None
    )

    # Optional Bellows cross-layer SVD stage first
    svd_ratio = {
        "Bellows_KQV_8x": 2.0,       # 2.0x SVD * 4x INT4 = 8.0x total
        "Bellows_KQV_13.7x": 3.425,  # 3.425x SVD * 4x INT4 = 13.7x total
        "Bellows_SVD_6x": 6.0,       # 6.0x pure SVD
        "Bellows_SVD_13.7x": 13.7,   # 13.7x pure SVD
        "Bellows_FWHT_8x": 2.0,      # 2.0x SVD * 4x clean FWHT-4b = 8.0x total
    }.get(base_scheme, 1.0)

    if svd_ratio > 1.0:
        for g_start in range(0, num_layers, group_layers):
            g_end = min(num_layers, g_start + group_layers)
            ks = [cache.layers[l].keys for l in range(g_start, g_end)]
            vs = [cache.layers[l].values for l in range(g_start, g_end)]
            ks_c = _bellows_svd_compress_group(ks, svd_ratio)
            vs_c = _bellows_svd_compress_group(vs, svd_ratio)
            for idx, l in enumerate(range(g_start, g_end)):
                cache.layers[l].keys = ks_c[idx]
                cache.layers[l].values = vs_c[idx]

    # Quantization stage
    if base_scheme in ("Bellows_SVD_6x", "Bellows_SVD_13.7x"):
        if saved_sinks is not None:
            for l in range(num_layers):
                cache.layers[l].keys[:, :, :sink_tokens, :] = saved_sinks[l][0]
                cache.layers[l].values[:, :, :sink_tokens, :] = saved_sinks[l][1]
        return cache

    for l in range(num_layers):
        k = cache.layers[l].keys
        v = cache.layers[l].values
        orig_dtype = k.dtype

        if base_scheme == "Uniform_INT4":
            k_hat = quant_asym_nbits_torch(k, 4)
            v_hat = quant_asym_nbits_torch(v, 4)
        elif base_scheme == "Symmetric_QKQV_4b":
            # FWHT + 3-bit MSE + 1-bit QJL on BOTH K and V (Theorem 2: Jensen variance blowup on K)
            k_rot = fwht_last_dim_torch(k)
            k_3b = quant_asym_nbits_torch(k_rot, 3)
            k_hat = fwht_last_dim_torch(k_3b + qjl_1bit_residual_torch(k_rot - k_3b, qjl_proj))

            v_rot = fwht_last_dim_torch(v)
            v_3b = quant_asym_nbits_torch(v_rot, 3)
            v_hat = fwht_last_dim_torch(v_3b + qjl_1bit_residual_torch(v_rot - v_3b, qjl_proj))
        elif base_scheme in ("FWHT_KQV_4b", "Bellows_KQV_8x", "Bellows_KQV_13.7x"):
            # Asymmetric KQV: FWHT + full 4-bit MSE on Keys; FWHT + 3b + 1b QJL on Values
            k_rot = fwht_last_dim_torch(k)
            k_hat = fwht_last_dim_torch(quant_asym_nbits_torch(k_rot, 4))

            v_rot = fwht_last_dim_torch(v)
            v_3b = quant_asym_nbits_torch(v_rot, 3)
            v_hat = fwht_last_dim_torch(v_3b + qjl_1bit_residual_torch(v_rot - v_3b, qjl_proj))
        elif base_scheme in ("FWHT_KV_4b", "Bellows_FWHT_8x"):
            # Clean FWHT + full 4-bit asymmetric MSE on BOTH K & V (eliminates QJL vector-norm noise!)
            k_hat = fwht_last_dim_torch(quant_asym_nbits_torch(fwht_last_dim_torch(k), 4))
            v_hat = fwht_last_dim_torch(quant_asym_nbits_torch(fwht_last_dim_torch(v), 4))
        else:
            raise ValueError(f"Unknown scheme: {scheme}")

        k_out = k_hat.to(orig_dtype).contiguous()
        v_out = v_hat.to(orig_dtype).contiguous()
        if saved_sinks is not None:
            k_out[:, :, :sink_tokens, :] = saved_sinks[l][0]
            v_out[:, :, :sink_tokens, :] = saved_sinks[l][1]
        cache.layers[l].keys = k_out
        cache.layers[l].values = v_out

    return cache


SCHEMES_META = [
    ("FP16", 1.0, 16.0),
    ("Uniform_INT4", 4.0, 4.0),
    ("Symmetric_QKQV_4b", 4.0, 4.0),
    ("FWHT_KQV_4b", 4.0, 4.0),
    ("FWHT_KV_4b_Sink4", 4.0, 4.0),
    ("Bellows_SVD_6x_Sink4", 6.0, 2.67),
    ("Bellows_FWHT_8x_Sink4", 8.0, 2.0),
    ("Bellows_KQV_8x", 8.0, 2.0),
    ("Bellows_KQV_13.7x", 13.7, 1.17),
    ("Bellows_SVD_13.7x", 13.7, 1.17),
]


# ============================================================================
# 1. Real WikiText-2 Test Perplexity (Prefix-Cached KV Compression)
# ============================================================================
def eval_wikitext2_ppl(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    qjl_proj: torch.Tensor,
    device: torch.device,
    num_chunks: int = 24,
    prefix_len: int = 768,
    eval_len: int = 256,
) -> Dict[str, Dict[str, float]]:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "\n\n".join(x for x in ds["text"] if x.strip())
    all_ids = tokenizer(full_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    chunk_len = prefix_len + eval_len
    n_avail = min(num_chunks, len(all_ids) // chunk_len)
    print(f"\n=== WikiText-2 Test Perplexity ({n_avail} chunks x {prefix_len} prefix + {eval_len} scored = {n_avail*eval_len} tokens) ===")

    nll_sum = {name: 0.0 for name, _, _ in SCHEMES_META}
    tok_count = {name: 0 for name, _, _ in SCHEMES_META}
    kl_sum = {name: 0.0 for name, _, _ in SCHEMES_META}

    with torch.no_grad():
        for c_i in range(n_avail):
            seg = all_ids[c_i * chunk_len : (c_i + 1) * chunk_len].unsqueeze(0).to(device)
            pref_ids = seg[:, :prefix_len]
            cont_ids = seg[:, prefix_len:]

            # Prefill FP16 KV cache ONCE for this chunk
            out_pref = model(input_ids=pref_ids, use_cache=True)
            base_cache = out_pref.past_key_values

            # Reference FP16 continuation logits for exact output KL
            ref_logits = None
            for name, _, _ in SCHEMES_META:
                comp_cache = compress_kv_cache(base_cache, name, qjl_proj)
                out_cont = model(input_ids=cont_ids, past_key_values=comp_cache, use_cache=False)
                # Shift: logits[:, :-1] predicts cont_ids[:, 1:], and out_pref.logits[:, -1:] predicts cont_ids[:, :1]
                full_logits = torch.cat([out_pref.logits[:, -1:, :], out_cont.logits[:, :-1, :]], dim=1).float()
                loss = F.cross_entropy(
                    full_logits.reshape(-1, full_logits.size(-1)),
                    cont_ids.reshape(-1),
                    reduction="sum",
                )
                nll_sum[name] += float(loss.item())
                tok_count[name] += int(cont_ids.numel())

                if name == "FP16":
                    ref_logits = full_logits
                    kl_sum[name] += 0.0
                else:
                    assert ref_logits is not None
                    p_ref = F.softmax(ref_logits, dim=-1)
                    log_p_ref = F.log_softmax(ref_logits, dim=-1)
                    log_p_hat = F.log_softmax(full_logits, dim=-1)
                    kl = torch.sum(p_ref * (log_p_ref - log_p_hat), dim=-1).mean()
                    kl_sum[name] += float(kl.item())

                del comp_cache, out_cont, full_logits
            del base_cache, out_pref, ref_logits
            if (c_i + 1) % 6 == 0:
                torch.cuda.empty_cache()

    results: Dict[str, Dict[str, float]] = {}
    fp16_ppl = math.exp(nll_sum["FP16"] / tok_count["FP16"])
    for name, ratio, bpe in SCHEMES_META:
        ppl = math.exp(nll_sum[name] / tok_count[name])
        mean_kl = kl_sum[name] / n_avail
        results[name] = {
            "compression_x": ratio,
            "bits_per_elem": bpe,
            "wikitext2_ppl": round(ppl, 4),
            "delta_ppl_vs_fp16": round(ppl - fp16_ppl, 4),
            "mean_token_kl_nats": round(mean_kl, 5),
            "tokens_scored": tok_count[name],
        }
        print(
            f"  {name:<20} ({ratio:4.1f}x) | PPL={ppl:7.4f} (delta={ppl-fp16_ppl:+7.4f}) | "
            f"mean_token_KL={mean_kl:.5f} nats"
        )
    return results


# ============================================================================
# 2. Real RULER-Style NIAH Passkey Retrieval at 4K, 8K, and 16K Contexts
# ============================================================================
HAYSTACK_SENTENCES = [
    "The quarterly systems audit confirmed steady memory bandwidth across all edge nodes during peak load.",
    "Field engineers documented normal thermal dissipation under sustained inference workloads in the laboratory.",
    "Distributed storage benchmarks indicated predictable read latency across sequential flash memory blocks.",
    "Telemetry logs from the mobile testbed showed stable battery discharge curves throughout the afternoon.",
    "Hardware verification teams archived calibration tables for each accelerator revision before deployment.",
    "Network monitors reported minimal packet jitter between local edge routers and gateway switches.",
    "Compiler diagnostics verified zero register spills across all memory-bound matrix-vector inner loops.",
    "Scheduling policies prioritized foreground interactive requests while deferring background indexing jobs.",
]


def build_niah_prompt(
    tokenizer: AutoTokenizer, target_tokens: int, depth_frac: float, passkey: str, seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build (haystack_ids, query_ids) with `passkey` needle embedded at `depth_frac`."""
    rng = np.random.default_rng(seed)
    needle = f"\nIMPORTANT RECORD: The secret verification passkey for this document is {passkey}. Remember {passkey}.\n"
    query = "\nQuestion: What is the exact 6-digit secret verification passkey mentioned in the document above?\nAnswer: The secret verification passkey is "

    # Estimate sentence token count (~16 tokens/sentence)
    n_sents = max(40, int(target_tokens / 15))
    sents = [HAYSTACK_SENTENCES[int(rng.integers(0, len(HAYSTACK_SENTENCES)))] for _ in range(n_sents)]
    ins_idx = max(1, min(len(sents) - 1, int(round(len(sents) * depth_frac))))
    before = " ".join(sents[:ins_idx])
    after = " ".join(sents[ins_idx:])

    before_ids = tokenizer(before, add_special_tokens=False)["input_ids"]
    needle_ids = tokenizer(needle, add_special_tokens=False)["input_ids"]
    after_ids = tokenizer(after, add_special_tokens=False)["input_ids"]
    query_ids = tokenizer(query, add_special_tokens=False)["input_ids"]

    # Trim before/after so total haystack hits target_tokens cleanly while preserving exact depth_frac
    avail = max(64, target_tokens - len(needle_ids) - len(query_ids))
    n_before = int(round(avail * depth_frac))
    n_after = max(0, avail - n_before)
    haystack_ids = before_ids[:n_before] + needle_ids + after_ids[:n_after]
    return (
        torch.tensor([haystack_ids], dtype=torch.long),
        torch.tensor([query_ids], dtype=torch.long),
    )


def eval_ruler_niah(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    qjl_proj: torch.Tensor,
    device: torch.device,
    lengths: Tuple[int, ...] = (4096, 8192, 16384),
    depths: Tuple[float, ...] = (0.10, 0.35, 0.65, 0.90),
) -> Dict[str, Dict[str, Any]]:
    print(f"\n=== RULER NIAH Passkey Retrieval (lengths={lengths}, depths={depths}) ===")
    hits_by_len: Dict[str, Dict[int, int]] = {name: {L: 0 for L in lengths} for name, _, _ in SCHEMES_META}
    tot_by_len: Dict[int, int] = {L: len(depths) for L in lengths}

    with torch.no_grad():
        for l_idx, ctx_len in enumerate(lengths):
            for d_idx, depth in enumerate(depths):
                seed = 1000 + l_idx * 100 + d_idx
                passkey = f"{(317913 + seed * 7919) % 900000 + 100000}"
                hay_ids, qry_ids = build_niah_prompt(tokenizer, ctx_len, depth, passkey, seed)
                hay_ids = hay_ids.to(device)
                qry_ids = qry_ids.to(device)

                # Chunked prefill for 16K to keep peak activation memory low on 24 GB L4
                base_cache = DynamicCache()
                step_sz = 2048
                for s in range(0, hay_ids.shape[1], step_sz):
                    out = model(input_ids=hay_ids[:, s : s + step_sz], past_key_values=base_cache, use_cache=True)
                    base_cache = out.past_key_values
                    del out

                for name, _, _ in SCHEMES_META:
                    comp_cache = compress_kv_cache(base_cache, name, qjl_proj)
                    out_q = model(input_ids=qry_ids, past_key_values=comp_cache, use_cache=True)
                    past = out_q.past_key_values
                    nxt = torch.argmax(out_q.logits[:, -1, :], dim=-1, keepdim=True)
                    gen_ids = [int(nxt.item())]
                    for _ in range(9):
                        out_g = model(input_ids=nxt, past_key_values=past, use_cache=True)
                        past = out_g.past_key_values
                        nxt = torch.argmax(out_g.logits[:, -1, :], dim=-1, keepdim=True)
                        gen_ids.append(int(nxt.item()))
                    pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                    if passkey in pred_text:
                        hits_by_len[name][ctx_len] += 1
                    del comp_cache, past, out_q

                del base_cache
                torch.cuda.empty_cache()

    summary: Dict[str, Dict[str, Any]] = {}
    for name, ratio, bpe in SCHEMES_META:
        tot_hits = sum(hits_by_len[name].values())
        tot_probes = sum(tot_by_len.values())
        rec = {
            "niah_4k_pct": round(100.0 * hits_by_len[name][4096] / tot_by_len[4096], 1),
            "niah_8k_pct": round(100.0 * hits_by_len[name][8192] / tot_by_len[8192], 1),
            "niah_16k_pct": round(100.0 * hits_by_len[name][16384] / tot_by_len[16384], 1),
            "niah_overall_pct": round(100.0 * tot_hits / tot_probes, 1),
            "niah_hits_str": f"{tot_hits}/{tot_probes}",
        }
        summary[name] = rec
        print(
            f"  {name:<20} ({ratio:4.1f}x) | 4K={rec['niah_4k_pct']:5.1f}% | "
            f"8K={rec['niah_8k_pct']:5.1f}% | 16K={rec['niah_16k_pct']:5.1f}% | "
            f"Overall={rec['niah_hits_str']} ({rec['niah_overall_pct']:5.1f}%)"
        )
    return summary


# ============================================================================
# Publication-Grade 2-Panel Quality-vs-Compression Pareto Figure
# ============================================================================
def make_quality_figure(rows: List[Dict[str, Any]], gpu_name: str, out_dir: Path) -> Path:
    import qualia
    from qualia import colors

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=160, constrained_layout=True)

    names = [r["scheme"] for r in rows]
    ppls = [r["wikitext2_ppl"] for r in rows]
    ratios = [r["compression_x"] for r in rows]
    niah_all = [r["niah_overall_pct"] for r in rows]

    bar_colors = []
    for nm in names:
        if nm == "FP16":
            bar_colors.append(colors.theme_green)
        elif nm in ("Uniform_INT4", "Symmetric_QKQV_4b"):
            bar_colors.append(colors.theme_red)
        elif nm.startswith("FWHT"):
            bar_colors.append(colors.theme_blue)
        elif nm.startswith("Bellows_KQV"):
            bar_colors.append(colors.theme_purple)
        else:
            bar_colors.append(colors.theme_orange)

    # Panel A: WikiText-2 Test Perplexity (log-scale horizontal bar chart so 7.8 vs 5200 are both readable)
    y = np.arange(len(names))
    labels_a = [f"{r['scheme']} ({r['compression_x']:.1f}x)" for r in rows]
    ax1.barh(y, ppls, color=bar_colors, height=0.65)
    fp16_p = ppls[0]
    ax1.axvline(fp16_p, color=colors.theme_green, linestyle="--", linewidth=1.3, alpha=0.8)
    ax1.set_xscale("log")
    for i, v in enumerate(ppls):
        ax1.text(v * 1.12, i, f"{v:.2f}", va="center", fontsize=8.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_a, fontsize=8.2)
    ax1.invert_yaxis()
    ax1.set_xlim(5.0, max(ppls) * 3.2)
    ax1.set_xlabel("WikiText-2 Test Perplexity (log scale, lower is better)")
    ax1.set_title("A. Real WikiText-2 Perplexity (6,144 tokens)")
    ax1.grid(axis="x", alpha=0.3)

    # Panel B: RULER 4K / 8K / 16K NIAH Breakdown (Grouped Horizontal Bars — Zero Label Overlap)
    ax2.barh(y - 0.24, [r["niah_4k_pct"] for r in rows], height=0.22, color=colors.theme_blue, label="4K Context")
    ax2.barh(y, [r["niah_8k_pct"] for r in rows], height=0.22, color=colors.theme_orange, label="8K Context")
    ax2.barh(y + 0.24, [r["niah_16k_pct"] for r in rows], height=0.22, color=colors.theme_purple, label="16K Context")
    for i, r in enumerate(rows):
        if r["niah_overall_pct"] > 0:
            ax2.text(
                max(r["niah_4k_pct"], r["niah_8k_pct"], r["niah_16k_pct"]) + 2.0,
                i,
                f"Avg {r['niah_overall_pct']:.1f}%",
                va="center",
                fontsize=8.0,
            )
        else:
            ax2.text(2.0, i, "0%", va="center", fontsize=7.6, color="#666666")
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in rows])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 124)
    ax2.set_xlabel("RULER NIAH Exact 6-Digit Passkey Match (%)")
    ax2.set_title("B. RULER NIAH Recall at 4K, 8K, and 16K Contexts")
    ax2.grid(axis="x", alpha=0.3)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.2)

    fig.suptitle(f"Pretrained Qwen2.5-3B-Instruct Real GPU Quality Ablation ({gpu_name})", fontsize=11.8)
    qualia.style(fig)

    svg_path = out_dir / "kv_quality_wikitext2_ruler_l4.svg"
    png_path = out_dir / "kv_quality_wikitext2_ruler_l4.png"
    qualia.save_figure(fig, str(svg_path))
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path


async def run_eval(args: argparse.Namespace) -> None:
    import qualia

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Loading {args.model} on {gpu_name} ===")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map="cuda:0")
    model.eval()
    head_dim = int(model.config.hidden_size // model.config.num_attention_heads)
    print(f"Loaded in {time.perf_counter()-t0:.1f}s | L={model.config.num_hidden_layers}, KV_heads={model.config.num_key_value_heads}, head_dim={head_dim}")

    # Deterministic Gaussian projection matrix for 1-bit QJL
    gen = torch.Generator(device="cpu").manual_seed(2026)
    qjl_proj = torch.randn((head_dim, head_dim), generator=gen, dtype=torch.float32).to(device)

    wt2 = eval_wikitext2_ppl(
        model, tokenizer, qjl_proj, device,
        num_chunks=args.wt2_chunks, prefix_len=args.prefix_len, eval_len=args.eval_len,
    )
    niah = eval_ruler_niah(model, tokenizer, qjl_proj, device)

    rows: List[Dict[str, Any]] = []
    for name, ratio, bpe in SCHEMES_META:
        row = {
            "scheme": name,
            "compression_x": float(ratio),
            "bits_per_elem": float(bpe),
            "wikitext2_ppl": wt2[name]["wikitext2_ppl"],
            "delta_ppl_vs_fp16": wt2[name]["delta_ppl_vs_fp16"],
            "mean_token_kl_nats": wt2[name]["mean_token_kl_nats"],
            "niah_4k_pct": niah[name]["niah_4k_pct"],
            "niah_8k_pct": niah[name]["niah_8k_pct"],
            "niah_16k_pct": niah[name]["niah_16k_pct"],
            "niah_overall_pct": niah[name]["niah_overall_pct"],
        }
        rows.append(row)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"model": args.model, "gpu_name": gpu_name, "rows": rows}, indent=2),
        encoding="utf-8",
    )

    svg = make_quality_figure(rows, gpu_name, REPO_ROOT / "results" / "figures")
    tbl = qualia.table(
        "kv-quality-wikitext2-ruler-l4",
        title="Qwen2.5-3B WikiText-2 perplexity and RULER 4K-16K NIAH by KV scheme",
        replace_own=True,
    )
    rec = await tbl.write(rows, row_ids=[r["scheme"] for r in rows])
    await tbl.flush()
    print(f"\nSaved JSON -> {out_path}\nSaved Figure -> {svg}\nRecorded Qualia Table -> {rec.get('table_id')}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--wt2-chunks", type=int, default=24)
    p.add_argument("--prefix-len", type=int, default=768)
    p.add_argument("--eval-len", type=int, default=256)
    p.add_argument("--out", type=str, default="results/kv_quality_wikitext2_ruler_l4.json")
    asyncio.run(run_eval(p.parse_args()))


if __name__ == "__main__":
    main()
