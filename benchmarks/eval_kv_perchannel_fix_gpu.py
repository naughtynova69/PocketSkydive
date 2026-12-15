#!/usr/bin/env python3
"""
Live GPU Diagnostic & Fix: Per-Channel Key Quantization (KIVI-Style) & Group-32 FWHT
====================================================================================
Directly tests the hypothesis raised by `eval_kv_quality_gpu.py` on `Qwen/Qwen2.5-3B-Instruct`:
does switching Keys from per-token (`head_dim`) 4-bit quantization to **per-channel**
(along sequence blocks of 64 tokens, `KIVI`-style) or **fine-grained group-32 FWHT** eliminate
the WikiText-2 PPL gap (`12.06 -> ~7.8`) and restore RULER 4K–16K NIAH exact 6-digit recall
(`0%–16.7% -> 100%`) at both **4x** and **8x (`Bellows + KIVI`)** compression?

Uses the EXACT same model, WikiText-2 test split (24 chunks x 768 prefix + 256 scored = 6,144 tokens),
and RULER 4K/8K/16K NIAH seeds (12 probes) as `eval_kv_quality_gpu.py` for 1:1 comparability.
"""

from __future__ import annotations

import argparse
import asyncio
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
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from eval_kv_quality_gpu import (
    _bellows_svd_compress_group,
    _clone_cache,
    build_niah_prompt,
    fwht_last_dim_torch,
    quant_asym_nbits_torch,
)


def quant_per_channel_seq_blocks(x: torch.Tensor, bits: int = 4, seq_block: int = 64) -> torch.Tensor:
    """KIVI-style per-channel asymmetric INT4 quantization along sequence dimension in blocks of `seq_block`.

    Input shape: [B, H, S, D]. Quantizes each channel d independently over every `seq_block` tokens,
    preserving persistent channel-wise Key outliers (Qwen2.5 / Llama-3 regime) with zero calibration.
    """
    b, h, s, d = x.shape
    qmax = float((1 << bits) - 1)
    xf = x.to(torch.float32)

    pad = (seq_block - (s % seq_block)) % seq_block
    if pad > 0:
        xf_pad = F.pad(xf, (0, 0, 0, pad), mode="replicate")
    else:
        xf_pad = xf

    s_pad = xf_pad.shape[2]
    # [B, H, num_blocks, seq_block, D] -> reduce along dim=3 (seq_block)
    blk = xf_pad.view(b, h, s_pad // seq_block, seq_block, d)
    mn = blk.amin(dim=3, keepdim=True)
    mx = blk.amax(dim=3, keepdim=True)
    scale = ((mx - mn) / qmax).clamp(min=1e-8)
    q = torch.round((blk - mn) / scale).clamp(0.0, qmax)
    recon = (q * scale + mn).view(b, h, s_pad, d)
    return recon[:, :, :s, :]


def quant_group_last_dim(x: torch.Tensor, bits: int = 4, group_size: int = 32) -> torch.Tensor:
    """Fine-grained group-wise asymmetric INT4 quantization along head_dim."""
    orig = x.shape
    d = orig[-1]
    qmax = float((1 << bits) - 1)
    xf = x.to(torch.float32).view(*orig[:-1], d // group_size, group_size)
    mn = xf.amin(dim=-1, keepdim=True)
    mx = xf.amax(dim=-1, keepdim=True)
    scale = ((mx - mn) / qmax).clamp(min=1e-8)
    q = torch.round((xf - mn) / scale).clamp(0.0, qmax)
    return (q * scale + mn).view(orig)


SCHEMES = [
    ("FP16", 1.0, 16.0),
    ("FWHT_PerTok_4b_Sink4", 4.0, 4.0),
    ("FWHT_Group32_4b_Sink4", 3.6, 4.5),
    ("KIVI_PerChanK_4b_Sink4", 4.0, 4.0),
    ("KIVI_K_FWHT_V_4b_Sink4", 4.0, 4.0),
    ("Bellows_SVD_6x_Sink4", 6.0, 2.67),
    ("Bellows2x_KIVI_8x_Sink4", 8.0, 2.0),
    ("Bellows3x_KIVI_12x_Sink4", 12.0, 1.33),
]


def compress_cache_v2(base_cache: DynamicCache, scheme: str, sink_tokens: int = 4) -> DynamicCache:
    if scheme == "FP16":
        return _clone_cache(base_cache)

    cache = _clone_cache(base_cache)
    num_layers = len(cache.layers)
    saved_sinks = [
        (cache.layers[l].keys[:, :, :sink_tokens, :].clone(), cache.layers[l].values[:, :, :sink_tokens, :].clone())
        for l in range(num_layers)
    ]

    svd_ratio = {
        "Bellows_SVD_6x_Sink4": 6.0,
        "Bellows2x_KIVI_8x_Sink4": 2.0,
        "Bellows3x_KIVI_12x_Sink4": 3.0,
    }.get(scheme, 1.0)

    if svd_ratio > 1.0:
        for g_start in range(0, num_layers, 4):
            g_end = min(num_layers, g_start + 4)
            ks = _bellows_svd_compress_group([cache.layers[l].keys for l in range(g_start, g_end)], svd_ratio)
            vs = _bellows_svd_compress_group([cache.layers[l].values for l in range(g_start, g_end)], svd_ratio)
            for idx, l in enumerate(range(g_start, g_end)):
                cache.layers[l].keys = ks[idx]
                cache.layers[l].values = vs[idx]

    if scheme == "Bellows_SVD_6x_Sink4":
        for l in range(num_layers):
            cache.layers[l].keys[:, :, :sink_tokens, :] = saved_sinks[l][0]
            cache.layers[l].values[:, :, :sink_tokens, :] = saved_sinks[l][1]
        return cache

    for l in range(num_layers):
        k = cache.layers[l].keys
        v = cache.layers[l].values
        orig_dtype = k.dtype

        if scheme == "FWHT_PerTok_4b_Sink4":
            k_hat = fwht_last_dim_torch(quant_asym_nbits_torch(fwht_last_dim_torch(k), 4))
            v_hat = fwht_last_dim_torch(quant_asym_nbits_torch(fwht_last_dim_torch(v), 4))
        elif scheme == "FWHT_Group32_4b_Sink4":
            k_hat = fwht_last_dim_torch(quant_group_last_dim(fwht_last_dim_torch(k), 4, group_size=32))
            v_hat = fwht_last_dim_torch(quant_group_last_dim(fwht_last_dim_torch(v), 4, group_size=32))
        elif scheme == "KIVI_PerChanK_4b_Sink4":
            k_hat = quant_per_channel_seq_blocks(k, bits=4, seq_block=64)
            v_hat = quant_asym_nbits_torch(v, bits=4)
        elif scheme in ("KIVI_K_FWHT_V_4b_Sink4", "Bellows2x_KIVI_8x_Sink4", "Bellows3x_KIVI_12x_Sink4"):
            # Hybrid PocketRadix v2: Per-channel 4-bit Keys (preserves channel outliers!) + FWHT 4-bit Values
            k_hat = quant_per_channel_seq_blocks(k, bits=4, seq_block=64)
            v_hat = fwht_last_dim_torch(quant_asym_nbits_torch(fwht_last_dim_torch(v), 4))
        else:
            raise ValueError(f"Unknown scheme: {scheme}")

        k_out = k_hat.to(orig_dtype).contiguous()
        v_out = v_hat.to(orig_dtype).contiguous()
        k_out[:, :, :sink_tokens, :] = saved_sinks[l][0]
        v_out[:, :, :sink_tokens, :] = saved_sinks[l][1]
        cache.layers[l].keys = k_out
        cache.layers[l].values = v_out

    return cache


def make_comparison_figure(rows: List[Dict[str, Any]], gpu_name: str, out_dir: Path) -> Path:
    import qualia
    from qualia import colors

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), dpi=160, constrained_layout=True)

    y = np.arange(len(rows))
    labels = [f"{r['scheme']} ({r['compression_x']:.1f}x)" for r in rows]
    ppls = [r["wikitext2_ppl"] for r in rows]

    bar_cols = []
    for r in rows:
        nm = r["scheme"]
        if nm == "FP16":
            bar_cols.append(colors.theme_green)
        elif "PerTok" in nm or "Group32" in nm:
            bar_cols.append(colors.theme_red)
        elif nm.startswith("KIVI"):
            bar_cols.append(colors.theme_blue)
        elif nm.startswith("Bellows_SVD"):
            bar_cols.append(colors.theme_orange)
        else:
            bar_cols.append(colors.theme_purple)

    ax1.barh(y, ppls, color=bar_cols, height=0.62)
    ax1.axvline(ppls[0], color=colors.theme_green, linestyle="--", linewidth=1.3, alpha=0.85)
    for i, v in enumerate(ppls):
        ax1.text(v + max(ppls) * 0.015, i, f"{v:.2f}", va="center", fontsize=8.2)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(ppls) * 1.18)
    ax1.set_xlabel("WikiText-2 Test Perplexity (lower is better)")
    ax1.set_title("A. WikiText-2 Perplexity (6,144 tokens)")
    ax1.grid(axis="x", alpha=0.3)

    ax2.barh(y - 0.24, [r["niah_4k_pct"] for r in rows], height=0.22, color=colors.theme_blue, label="4K Context")
    ax2.barh(y, [r["niah_8k_pct"] for r in rows], height=0.22, color=colors.theme_orange, label="8K Context")
    ax2.barh(y + 0.24, [r["niah_16k_pct"] for r in rows], height=0.22, color=colors.theme_purple, label="16K Context")
    for i, r in enumerate(rows):
        mx = max(r["niah_4k_pct"], r["niah_8k_pct"], r["niah_16k_pct"])
        ax2.text(mx + 2.0, i, f"Avg {r['niah_overall_pct']:.1f}%", va="center", fontsize=8.0)
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in rows])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 132)
    ax2.set_xlabel("RULER NIAH Exact 6-Digit Passkey Match (%)")
    ax2.set_title("B. RULER 4K–16K NIAH Passkey Recall")
    ax2.grid(axis="x", alpha=0.3)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=True, fontsize=8.4)

    fig.suptitle(f"PocketRadix KV Fix: Per-Channel Keys + Bellows SVD on Qwen2.5-3B ({gpu_name})", fontsize=11.8)
    qualia.style(fig)

    svg = out_dir / "kv_perchannel_fix_l4.svg"
    png = out_dir / "kv_perchannel_fix_l4.png"
    qualia.save_figure(fig, str(svg))
    fig.savefig(png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg


async def main() -> None:
    import qualia
    from datasets import load_dataset

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    model_id = "Qwen/Qwen2.5-3B-Instruct"
    print(f"=== Loading {model_id} on {gpu_name} ===")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="cuda:0")
    model.eval()

    # 1. WikiText-2 (identical 24 chunks x 768 prefix + 256 scored = 6,144 tokens)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "\n\n".join(x for x in ds["text"] if x.strip())
    all_ids = tokenizer(full_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    prefix_len, eval_len, num_chunks = 768, 256, 24
    chunk_len = prefix_len + eval_len

    nll = {nm: 0.0 for nm, _, _ in SCHEMES}
    cnt = {nm: 0 for nm, _, _ in SCHEMES}
    kls = {nm: 0.0 for nm, _, _ in SCHEMES}

    with torch.no_grad():
        for c_i in range(num_chunks):
            seg = all_ids[c_i * chunk_len : (c_i + 1) * chunk_len].unsqueeze(0).to(device)
            pref_ids, cont_ids = seg[:, :prefix_len], seg[:, prefix_len:]
            out_pref = model(input_ids=pref_ids, use_cache=True)
            base_cache = out_pref.past_key_values
            ref_logits = None
            for nm, _, _ in SCHEMES:
                cc = compress_cache_v2(base_cache, nm)
                out_c = model(input_ids=cont_ids, past_key_values=cc, use_cache=False)
                fl = torch.cat([out_pref.logits[:, -1:, :], out_c.logits[:, :-1, :]], dim=1).float()
                nll[nm] += float(F.cross_entropy(fl.reshape(-1, fl.size(-1)), cont_ids.reshape(-1), reduction="sum").item())
                cnt[nm] += int(cont_ids.numel())
                if nm == "FP16":
                    ref_logits = fl
                else:
                    assert ref_logits is not None
                    p_r = F.softmax(ref_logits, dim=-1)
                    kls[nm] += float(torch.sum(p_r * (F.log_softmax(ref_logits, dim=-1) - F.log_softmax(fl, dim=-1)), dim=-1).mean().item())
                del cc, out_c, fl
            del base_cache, out_pref, ref_logits
            if (c_i + 1) % 6 == 0:
                torch.cuda.empty_cache()

    # 2. RULER 4K, 8K, 16K NIAH (identical 12 probes)
    lengths = (4096, 8192, 16384)
    depths = (0.10, 0.35, 0.65, 0.90)
    hits = {nm: {L: 0 for L in lengths} for nm, _, _ in SCHEMES}

    with torch.no_grad():
        for l_idx, ctx_len in enumerate(lengths):
            for d_idx, depth in enumerate(depths):
                seed = 1000 + l_idx * 100 + d_idx
                passkey = f"{(317913 + seed * 7919) % 900000 + 100000}"
                hay_ids, qry_ids = build_niah_prompt(tokenizer, ctx_len, depth, passkey, seed)
                hay_ids, qry_ids = hay_ids.to(device), qry_ids.to(device)

                base_cache = DynamicCache()
                for s in range(0, hay_ids.shape[1], 2048):
                    out = model(input_ids=hay_ids[:, s : s + 2048], past_key_values=base_cache, use_cache=True)
                    base_cache = out.past_key_values
                    del out

                for nm, _, _ in SCHEMES:
                    cc = compress_cache_v2(base_cache, nm)
                    out_q = model(input_ids=qry_ids, past_key_values=cc, use_cache=True)
                    past = out_q.past_key_values
                    nxt = torch.argmax(out_q.logits[:, -1, :], dim=-1, keepdim=True)
                    gids = [int(nxt.item())]
                    for _ in range(9):
                        og = model(input_ids=nxt, past_key_values=past, use_cache=True)
                        past = og.past_key_values
                        nxt = torch.argmax(og.logits[:, -1, :], dim=-1, keepdim=True)
                        gids.append(int(nxt.item()))
                    if passkey in tokenizer.decode(gids, skip_special_tokens=True):
                        hits[nm][ctx_len] += 1
                    del cc, past, out_q
                del base_cache
                torch.cuda.empty_cache()

    fp16_ppl = math.exp(nll["FP16"] / cnt["FP16"])
    rows: List[Dict[str, Any]] = []
    print("\n=== Per-Channel Key Fix Results (Qwen2.5-3B-Instruct, NVIDIA L4) ===")
    for nm, ratio, bpe in SCHEMES:
        ppl = math.exp(nll[nm] / cnt[nm])
        mkl = kls[nm] / num_chunks
        tot_h = sum(hits[nm].values())
        row = {
            "scheme": nm,
            "compression_x": float(ratio),
            "bits_per_elem": float(bpe),
            "wikitext2_ppl": round(ppl, 4),
            "delta_ppl_vs_fp16": round(ppl - fp16_ppl, 4),
            "mean_token_kl_nats": round(mkl, 5),
            "niah_4k_pct": round(100.0 * hits[nm][4096] / 4, 1),
            "niah_8k_pct": round(100.0 * hits[nm][8192] / 4, 1),
            "niah_16k_pct": round(100.0 * hits[nm][16384] / 4, 1),
            "niah_overall_pct": round(100.0 * tot_h / 12, 1),
        }
        rows.append(row)
        print(
            f"  {nm:<25} ({ratio:4.1f}x) | PPL={ppl:6.3f} (d={ppl-fp16_ppl:+6.3f}) | KL={mkl:.4f} | "
            f"4K={row['niah_4k_pct']:5.1f}% 8K={row['niah_8k_pct']:5.1f}% 16K={row['niah_16k_pct']:5.1f}% "
            f"({tot_h}/12 = {row['niah_overall_pct']:5.1f}%)"
        )

    out_path = REPO_ROOT / "results" / "kv_perchannel_fix_l4.json"
    out_path.write_text(json.dumps({"model": model_id, "gpu_name": gpu_name, "rows": rows}, indent=2), encoding="utf-8")
    svg = make_comparison_figure(rows, gpu_name, REPO_ROOT / "results" / "figures")

    tbl = qualia.table(
        "kv-perchannel-fix-l4",
        title="Per-channel Key quantization + Bellows SVD on Qwen2.5-3B",
        replace_own=True,
    )
    rec = await tbl.write(rows, row_ids=[r["scheme"] for r in rows])
    await tbl.flush()
    print(f"\nSaved JSON -> {out_path}\nSaved Figure -> {svg}\nRecorded Qualia Table -> {rec.get('table_id')}")


if __name__ == "__main__":
    asyncio.run(main())
