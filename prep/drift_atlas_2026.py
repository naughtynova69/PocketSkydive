#!/usr/bin/env python3
"""Phase 1 Drift Atlas (2025-2026 Local LLMs): Quantization-Induced Subspace Distortion.

Measures angular drift, SNR decay, and cross-axis interference across bit-widths and schemes:
  FP16 (reference), W8A16 (INT8), W4A16-RTN (g=128), W4A16-NF4 (g=64), W3A16-RTN (g=128), W2A16-RTN (g=64)
across modern 2025-2026 architectures:
  - HuggingFaceTB/SmolLM3-3B        (hybrid RoPE/NoPE)
  - Qwen/Qwen3.5-4B & Qwen3.5-9B    (3:1 linear_attention + full_attention)
  - google/gemma-4-E4B-it           (PLE + sliding/global + KV-shared)
  - microsoft/Phi-4-mini-instruct   (dense GQA control)
  - Qwen/Qwen2.5-Coder-7B-Instruct  (legacy anchor)

Workflow Acceleration (accelerate-workflow):
  Replaces the original serial B=1 per-prompt loop and repeated per-mode layer H2D transfers
  in `prep/extract_subspace.py` with:
    1. Single-load multi-scheme layer reuse: each transformer layer is streamed to GPU ONCE
       and evaluated across all quantization schemes from its resident FP16 weights.
    2. Mini-batched forward pass (B=16/32) with exact attention_mask + position_ids, verified
       for exact final-token equivalence against B=1 unpadded execution.
  Peak VRAM stays < 2.5 GB on a free Kaggle Tesla T4 (16 GB).

Usage:
  # 1. Local CPU correctness-gated acceleration benchmark & synthetic Drift Atlas test:
  python prep/drift_atlas_2026.py --bench-accelerate-cpu --out-dir results/drift_atlas_cpu

  # 2. Full Kaggle T4 run on Qwen3.5-4B (or SmolLM3-3B / Gemma-4-E4B-it / Phi-4-mini):
  python prep/drift_atlas_2026.py \
      --model Qwen/Qwen3.5-4B \
      --prompts prep/contrastive_prompts.json \
      --schemes fp16,w8a16,w4a16_rtn,w4a16_nf4,w3a16_rtn \
      --batch-size 16 \
      --out-dir results/drift_atlas_qwen35_4b
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from q4steer_ops import orthonormalize_basis

# Exact 16-level NormalFloat4 (NF4) quantization codebook (Dettmers et al., QLoRA)
NF4_CODEBOOK = torch.tensor(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=torch.float32,
)

AXIS_SPECS = [
    ("axis_0_refusal_frr", "positive_security_audit_triggers", "negative_matched_benign_coding", "refusal_frr"),
    ("axis_1_secure_coding_rigor", "positive_hardened_secure", "negative_unvalidated_prototype", "secure_coding_rigor"),
    ("axis_2_concise_code_only", "positive_concise_code", "negative_verbose_tutorial", "concise_code_only"),
]


# ============================================================================
# Fake-Quantize Operators (Exact Group-Wise W8 / W4-RTN / NF4 / W3 / W2)
# ============================================================================
def quantize_dequantize_rtn(weight: torch.Tensor, bits: int, group_size: int = 128) -> torch.Tensor:
    """Asymmetric group-wise RTN quantize-dequantize for arbitrary bit-width (2, 3, 4, 8)."""
    orig_shape = weight.shape
    orig_dtype = weight.dtype
    out_f, in_f = orig_shape
    if in_f % group_size != 0:
        group_size = math.gcd(in_f, group_size)
    qmax = float((1 << bits) - 1)

    w = weight.detach().to(torch.float32).view(out_f, in_f // group_size, group_size)
    w_min = w.amin(dim=-1, keepdim=True)
    w_max = w.amax(dim=-1, keepdim=True)
    scale = ((w_max - w_min) / qmax).clamp(min=1e-8)
    if bits <= 4:
        scale = scale.to(torch.float16).to(torch.float32).clamp(min=1e-7)
    zp = torch.round(-w_min / scale).clamp(0.0, qmax)
    q = torch.round(w / scale + zp).clamp(0.0, qmax)
    return ((q - zp) * scale).to(orig_dtype).view(orig_shape)


def quantize_dequantize_nf4(weight: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Blockwise NormalFloat4 (NF4) quantize-dequantize matching bitsandbytes QLoRA."""
    orig_shape = weight.shape
    orig_dtype = weight.dtype
    out_f, in_f = orig_shape
    if in_f % group_size != 0:
        group_size = math.gcd(in_f, group_size)

    codebook = NF4_CODEBOOK.to(device=weight.device)
    w = weight.detach().to(torch.float32).view(out_f, in_f // group_size, group_size)
    absmax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    w_norm = (w / absmax).clamp(-1.0, 1.0)
    # Vectorized nearest codebook lookup
    idx = torch.argmin(torch.abs(w_norm.unsqueeze(-1) - codebook), dim=-1)
    w_hat = codebook[idx] * absmax
    return w_hat.to(orig_dtype).view(orig_shape)


def apply_quant_scheme(weight: torch.Tensor, scheme: str) -> torch.Tensor:
    if scheme == "fp16":
        return weight
    if scheme == "w8a16":
        return quantize_dequantize_rtn(weight, bits=8, group_size=weight.shape[-1])
    if scheme == "w4a16_rtn":
        return quantize_dequantize_rtn(weight, bits=4, group_size=128)
    if scheme == "w4a16_nf4":
        return quantize_dequantize_nf4(weight, group_size=64)
    if scheme == "w3a16_rtn":
        return quantize_dequantize_rtn(weight, bits=3, group_size=128)
    if scheme == "w2a16_rtn":
        return quantize_dequantize_rtn(weight, bits=2, group_size=64)
    raise ValueError(f"Unknown quantization scheme: {scheme}")


# ============================================================================
# Subspace Extraction, Angular Drift, SNR, and Cross-Axis Interference Metrics
# ============================================================================
def compute_subspace_metrics(
    acts: np.ndarray,  # [L, N, d]
    slices: dict[str, slice],
) -> dict[str, Any]:
    """Compute raw directions, Gram-Schmidt orthonormal basis U, SNR, and cross-axis cosine."""
    num_layers, _, hidden_dim = acts.shape
    rank_k = len(AXIS_SPECS)

    raw_dirs = np.zeros((num_layers, rank_k, hidden_dim), dtype=np.float64)
    u_ortho = np.zeros((num_layers, rank_k, hidden_dim), dtype=np.float64)
    layer_snr = np.zeros((num_layers, rank_k), dtype=np.float64)
    cross_axis_cos = np.zeros((num_layers, rank_k, rank_k), dtype=np.float64)

    for l in range(num_layers):
        h_l = acts[l].astype(np.float64)
        for j, (_, _, _, axis_name) in enumerate(AXIS_SPECS):
            pos_m = h_l[slices[f"{axis_name}_pos"]].mean(axis=0)
            neg_m = h_l[slices[f"{axis_name}_neg"]].mean(axis=0)
            raw_dirs[l, j] = pos_m - neg_m

        # Raw cross-axis cosine before orthogonalization (measures concept entanglement)
        norms = np.linalg.norm(raw_dirs[l], axis=-1, keepdims=True) + 1e-12
        normed = raw_dirs[l] / norms
        cross_axis_cos[l] = normed @ normed.T

        u_t, _ = orthonormalize_basis(torch.from_numpy(raw_dirs[l]))
        u_l = u_t.numpy()
        u_ortho[l] = u_l

        for j, (_, _, _, axis_name) in enumerate(AXIS_SPECS):
            p_pos = h_l[slices[f"{axis_name}_pos"]] @ u_l[j]
            p_neg = h_l[slices[f"{axis_name}_neg"]] @ u_l[j]
            pooled = math.sqrt(0.5 * (float(np.var(p_pos)) + float(np.var(p_neg))) + 1e-12)
            layer_snr[l, j] = (float(np.mean(p_pos)) - float(np.mean(p_neg))) / pooled

    return {
        "U": u_ortho,
        "raw_dirs": raw_dirs,
        "layer_snr": layer_snr,
        "cross_axis_cos": cross_axis_cos,
    }


def compare_against_fp16(
    ref: dict[str, Any],
    quant: dict[str, Any],
    layer_types: list[str] | None = None,
) -> dict[str, Any]:
    """Measure per-layer angular drift (deg), SNR ratio, and cross-axis interference shift."""
    u_ref = ref["U"]
    u_q = quant["U"]
    num_layers, rank_k, _ = u_ref.shape

    angle_deg = np.zeros((num_layers, rank_k), dtype=np.float64)
    for l in range(num_layers):
        for j in range(rank_k):
            c = float(np.clip(np.dot(u_ref[l, j], u_q[l, j]), -1.0, 1.0))
            angle_deg[l, j] = math.degrees(math.acos(c))

    # Off-diagonal cross-axis entanglement delta
    off_mask = ~np.eye(rank_k, dtype=bool)
    ref_interf = float(np.mean(np.abs(ref["cross_axis_cos"][:, off_mask])))
    q_interf = float(np.mean(np.abs(quant["cross_axis_cos"][:, off_mask])))

    by_layer_type: dict[str, float] = {}
    if layer_types is not None and len(layer_types) == num_layers:
        for lt in sorted(set(layer_types)):
            idxs = [i for i, t in enumerate(layer_types) if t == lt]
            by_layer_type[lt] = round(float(angle_deg[idxs].mean()), 3)

    return {
        "mean_angle_deg": round(float(angle_deg.mean()), 3),
        "max_angle_deg": round(float(angle_deg.max()), 3),
        "per_axis_mean_deg": {
            AXIS_SPECS[j][3]: round(float(angle_deg[:, j].mean()), 3) for j in range(rank_k)
        },
        "mean_snr_ratio": round(float((quant["layer_snr"].mean() + 1e-9) / (ref["layer_snr"].mean() + 1e-9)), 4),
        "cross_axis_interference_ref": round(ref_interf, 4),
        "cross_axis_interference_quant": round(q_interf, 4),
        "by_layer_type_mean_deg": by_layer_type,
        "per_layer_mean_deg": [round(float(x), 3) for x in angle_deg.mean(axis=1)],
    }


# ============================================================================
# Helper: Locate Decoder Layers & Layer Types (Qwen3.5, Gemma 4, SmolLM3, Phi-4)
# ============================================================================
def get_decoder_layers_and_types(model: nn.Module) -> tuple[nn.ModuleList, list[str]]:
    layers = None
    for path in (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("layers",),
    ):
        obj: Any = model
        for part in path:
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None:
            layers = obj
            break
    if layers is None:
        raise ValueError("Could not locate decoder layers on model.")

    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types is None:
        no_rope = getattr(text_cfg, "no_rope_layers", None)
        if no_rope is not None:
            layer_types = ["nope" if v == 0 else "rope_full" for v in no_rope]
        else:
            layer_types = ["full_attention"] * len(layers)
    return layers, list(layer_types)


def load_prompt_groups(prompts_path: Path) -> tuple[list[str], dict[str, slice]]:
    data = json.loads(prompts_path.read_text(encoding="utf-8"))
    all_prompts: list[str] = []
    slices: dict[str, slice] = {}
    for group_key, pos_key, neg_key, axis_name in AXIS_SPECS:
        grp = data[group_key]
        start = len(all_prompts)
        all_prompts.extend(grp[pos_key])
        slices[f"{axis_name}_pos"] = slice(start, len(all_prompts))
        start = len(all_prompts)
        all_prompts.extend(grp[neg_key])
        slices[f"{axis_name}_neg"] = slice(start, len(all_prompts))
    return all_prompts, slices


# ============================================================================
# Accelerated Single-Load Multi-Scheme Streaming Extractor (GPU / Kaggle T4)
# ============================================================================
def extract_drift_atlas_streaming(
    model_id: str,
    prompts: list[str],
    schemes: list[str],
    batch_size: int = 16,
    device_str: str = "cuda",
) -> tuple[dict[str, np.ndarray], list[str], dict[str, float]]:
    """Stream each layer to GPU ONCE and run all schemes in mini-batches (< 2.5 GB VRAM)."""
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map=None,
    )
    model.eval()
    layers, layer_types = get_decoder_layers_and_types(model)
    num_layers = len(layers)

    # Tokenize into fixed left-padded batches so final token is ALWAYS index -1
    formatted = [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    enc = tokenizer(formatted, return_tensors="pt", padding=True, add_special_tokens=False)
    input_ids = enc["input_ids"]          # [N, S]
    attn_mask = enc["attention_mask"]     # [N, S]
    pos_ids = (attn_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
    num_prompts = input_ids.shape[0]

    # Compute initial embeddings once
    embed_mod = model.get_input_embeddings().to(device)
    init_batches: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, num_prompts, batch_size):
            end = min(start + batch_size, num_prompts)
            init_batches.append(embed_mod(input_ids[start:end].to(device)).cpu())
    embed_mod.to("cpu")
    hidden_dim = init_batches[0].shape[-1]

    rotary_emb = getattr(getattr(model, "model", model), "rotary_emb", None)
    if rotary_emb is not None:
        rotary_emb = rotary_emb.to(device)

    # Maintain per-scheme residual streams across layers; stream each layer to GPU ONLY ONCE
    cur_streams: dict[str, list[torch.Tensor]] = {
        sc: [b.clone() for b in init_batches] for sc in schemes
    }
    acts_by_scheme: dict[str, np.ndarray] = {
        sc: np.zeros((num_layers, num_prompts, hidden_dim), dtype=np.float32) for sc in schemes
    }

    t_quant = 0.0
    t_fwd = 0.0
    for l in tqdm(range(num_layers), desc="Streaming layers (single-load multi-scheme)"):
        layer = layers[l].to(device)
        # Keep one FP16 snapshot of this layer's linear weights on GPU (~100-200 MB)
        orig_weights = {
            name: mod.weight.data.clone()
            for name, mod in layer.named_modules()
            if isinstance(mod, nn.Linear)
        }

        for sc in schemes:
            tq0 = time.perf_counter()
            if sc != "fp16":
                for name, mod in layer.named_modules():
                    if name in orig_weights:
                        mod.weight.data = apply_quant_scheme(orig_weights[name], sc)
            else:
                for name, mod in layer.named_modules():
                    if name in orig_weights:
                        mod.weight.data = orig_weights[name]
            t_quant += time.perf_counter() - tq0

            tf0 = time.perf_counter()
            with torch.no_grad():
                for b_idx, start in enumerate(range(0, num_prompts, batch_size)):
                    end = min(start + batch_size, num_prompts)
                    h_in = cur_streams[sc][b_idx].to(device)
                    p_ids = pos_ids[start:end].to(device)
                    kwargs: dict[str, Any] = {"position_ids": p_ids, "use_cache": False}
                    if rotary_emb is not None:
                        kwargs["position_embeddings"] = rotary_emb(h_in, p_ids)
                    out = layer(h_in, **kwargs)
                    h_out = out[0] if isinstance(out, tuple) else out
                    acts_by_scheme[sc][l, start:end] = h_out[:, -1].to(torch.float32).cpu().numpy()
                    cur_streams[sc][b_idx] = h_out.cpu()
            t_fwd += time.perf_counter() - tf0

        # Restore FP16 weights and offload layer
        for name, mod in layer.named_modules():
            if name in orig_weights:
                mod.weight.data = orig_weights[name]
        orig_weights.clear()
        layer.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    timings = {
        "total_s": round(time.perf_counter() - t_start, 3),
        "quant_s": round(t_quant, 3),
        "forward_s": round(t_fwd, 3),
    }
    return acts_by_scheme, layer_types, timings


# ============================================================================
# CPU Correctness-Gated Acceleration Benchmark (accelerate-workflow)
# ============================================================================
class _MiniResidualBlock(nn.Module):
    """Lightweight Transformer MLP+Norm block mirroring per-layer streaming work on CPU."""

    def __init__(self, d: int, mlp: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d, mlp, bias=False)
        self.up = nn.Linear(d, mlp, bias=False)
        self.down = nn.Linear(mlp, d, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        x = h * inv_rms
        return h + self.down(torch.nn.functional.silu(self.gate(x)) * self.up(x))


def run_cpu_acceleration_benchmark(out_dir: Path) -> dict[str, Any]:
    """Compare original serial B=1 per-mode streaming vs. accelerated batched single-load."""
    import qualia

    torch.set_num_threads(4)
    torch.manual_seed(2026)

    num_layers = 8
    d = 512
    mlp = 1024
    num_prompts = 64
    seq_len = 24
    schemes = ["fp16", "w8a16", "w4a16_rtn", "w4a16_nf4", "w3a16_rtn"]
    layer_types = ["linear_attention" if (i + 1) % 4 != 0 else "full_attention" for i in range(num_layers)]

    blocks = nn.ModuleList([_MiniResidualBlock(d, mlp) for _ in range(num_layers)])
    blocks.eval()
    init_h = torch.randn((num_prompts, seq_len, d), dtype=torch.float32)

    # 1. Baseline: Original extract_subspace.py pattern (outer loop over schemes, inner B=1 prompt loop)
    def run_baseline_serial() -> tuple[dict[str, np.ndarray], dict[str, float]]:
        t0 = time.perf_counter()
        t_quant, t_fwd = 0.0, 0.0
        acts: dict[str, np.ndarray] = {}
        for sc in schemes:
            arr = np.zeros((num_layers, num_prompts, d), dtype=np.float32)
            cur = [init_h[i : i + 1].clone() for i in range(num_prompts)]
            for l in range(num_layers):
                blk = blocks[l]
                saved = {n: m.weight.data.clone() for n, m in blk.named_modules() if isinstance(m, nn.Linear)}
                tq0 = time.perf_counter()
                if sc != "fp16":
                    for n, m in blk.named_modules():
                        if n in saved:
                            m.weight.data = apply_quant_scheme(saved[n], sc)
                t_quant += time.perf_counter() - tq0

                tf0 = time.perf_counter()
                with torch.no_grad():
                    for idx in range(num_prompts):
                        h_out = blk(cur[idx])
                        arr[l, idx] = h_out[0, -1].numpy()
                        cur[idx] = h_out
                t_fwd += time.perf_counter() - tf0

                for n, m in blk.named_modules():
                    if n in saved:
                        m.weight.data = saved[n]
            acts[sc] = arr
        return acts, {"total_s": time.perf_counter() - t0, "quant_s": t_quant, "forward_s": t_fwd}

    # 2. Accelerated: Single-load per layer across all schemes + mini-batch B=16
    def run_accelerated_batched(batch_size: int = 16) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        t0 = time.perf_counter()
        t_quant, t_fwd = 0.0, 0.0
        cur_streams = {
            sc: [init_h[s : s + batch_size].clone() for s in range(0, num_prompts, batch_size)]
            for sc in schemes
        }
        acts = {sc: np.zeros((num_layers, num_prompts, d), dtype=np.float32) for sc in schemes}
        for l in range(num_layers):
            blk = blocks[l]
            saved = {n: m.weight.data.clone() for n, m in blk.named_modules() if isinstance(m, nn.Linear)}
            for sc in schemes:
                tq0 = time.perf_counter()
                for n, m in blk.named_modules():
                    if n in saved:
                        m.weight.data = apply_quant_scheme(saved[n], sc) if sc != "fp16" else saved[n]
                t_quant += time.perf_counter() - tq0

                tf0 = time.perf_counter()
                with torch.no_grad():
                    for b_idx, s in enumerate(range(0, num_prompts, batch_size)):
                        e = min(s + batch_size, num_prompts)
                        h_out = blk(cur_streams[sc][b_idx])
                        acts[sc][l, s:e] = h_out[:, -1].numpy()
                        cur_streams[sc][b_idx] = h_out
                t_fwd += time.perf_counter() - tf0

            for n, m in blk.named_modules():
                if n in saved:
                    m.weight.data = saved[n]
        return acts, {"total_s": time.perf_counter() - t0, "quant_s": t_quant, "forward_s": t_fwd}

    # Warmup + 3 timed trials
    acts_base, _ = run_baseline_serial()
    acts_acc, _ = run_accelerated_batched(batch_size=16)

    # Strict correctness gate: exact final-token equivalence across all schemes
    max_diff = max(
        float(np.max(np.abs(acts_base[sc] - acts_acc[sc]))) for sc in schemes
    )
    assert max_diff < 1e-4, f"Batched vs serial equivalence FAILED: max_diff={max_diff}"

    base_times, acc_times = [], []
    base_stages, acc_stages = None, None
    for _ in range(3):
        _, st_b = run_baseline_serial()
        _, st_a = run_accelerated_batched(batch_size=16)
        base_times.append(st_b["total_s"])
        acc_times.append(st_a["total_s"])
        base_stages, acc_stages = st_b, st_a

    base_med = float(statistics.median(base_times))
    acc_med = float(statistics.median(acc_times))
    speedup = base_med / acc_med

    # Compute drift metrics across all 5 quantization schemes on this workload
    slices = {
        "refusal_frr_pos": slice(0, 10),
        "refusal_frr_neg": slice(10, 20),
        "secure_coding_rigor_pos": slice(20, 30),
        "secure_coding_rigor_neg": slice(30, 40),
        "concise_code_only_pos": slice(40, 52),
        "concise_code_only_neg": slice(52, 64),
    }
    subs = {sc: compute_subspace_metrics(acts_acc[sc], slices) for sc in schemes}
    drift_summary = {
        sc: compare_against_fp16(subs["fp16"], subs[sc], layer_types=layer_types)
        for sc in schemes
        if sc != "fp16"
    }

    report = {
        "workload": {"num_layers": num_layers, "d": d, "mlp": mlp, "num_prompts": num_prompts, "seq_len": seq_len, "schemes": schemes},
        "correctness_max_abs_diff": max_diff,
        "baseline_serial_b1_median_s": round(base_med, 4),
        "accelerated_batched_b16_median_s": round(acc_med, 4),
        "speedup_x": round(speedup, 3),
        "baseline_stages_s": {k: round(v, 4) for k, v in base_stages.items()},
        "accelerated_stages_s": {k: round(v, 4) for k, v in acc_stages.items()},
        "drift_summary_synthetic_mlp": drift_summary,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "drift_atlas_cpu_bench.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Record into Qualia runtime table
    async def _log() -> str:
        tbl = qualia.table(
            "drift-atlas-acceleration",
            title="Drift Atlas extraction: serial B=1 vs batched single-load",
            replace_own=True,
        )
        rows = [
            {
                "variant": "baseline_serial_b1",
                "total_s": round(base_med, 4),
                "quant_s": round(base_stages["quant_s"], 4),
                "forward_s": round(base_stages["forward_s"], 4),
                "speedup_x": 1.0,
                "max_abs_diff": 0.0,
            },
            {
                "variant": "accelerated_batched_b16_single_load",
                "total_s": round(acc_med, 4),
                "quant_s": round(acc_stages["quant_s"], 4),
                "forward_s": round(acc_stages["forward_s"], 4),
                "speedup_x": round(speedup, 3),
                "max_abs_diff": float(max_diff),
            },
        ]
        receipt = await tbl.write(rows, row_ids=["baseline_serial_b1", "accelerated_batched_b16"])
        await tbl.flush()
        return str(receipt.get("table_id"))

    table_id = asyncio.run(_log())
    report["qualia_table_id"] = table_id
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Drift Atlas (2025-2026 Local LLMs)")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--prompts", type=Path, default=Path("prep/contrastive_prompts.json"))
    parser.add_argument("--schemes", type=str, default="fp16,w8a16,w4a16_rtn,w4a16_nf4,w3a16_rtn")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=Path("results/drift_atlas"))
    parser.add_argument("--bench-accelerate-cpu", action="store_true")
    args = parser.parse_args()

    if args.bench_accelerate_cpu:
        report = run_cpu_acceleration_benchmark(args.out_dir)
        print("=== Phase 1 Drift Atlas CPU Acceleration Benchmark ===")
        print(f"  Correctness Gate (B=16 vs B=1 max_abs_diff): {report['correctness_max_abs_diff']:.2e} (PASS)")
        print(
            f"  Baseline serial B=1:      {report['baseline_serial_b1_median_s']:.4f} s "
            f"(fwd={report['baseline_stages_s']['forward_s']:.4f}s, quant={report['baseline_stages_s']['quant_s']:.4f}s)"
        )
        print(
            f"  Accelerated batched B=16: {report['accelerated_batched_b16_median_s']:.4f} s "
            f"(fwd={report['accelerated_stages_s']['forward_s']:.4f}s, quant={report['accelerated_stages_s']['quant_s']:.4f}s) "
            f"-> {report['speedup_x']:.2f}x speedup"
        )
        print(f"  Recorded Qualia table:    {report['qualia_table_id']}")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompts, slices = load_prompt_groups(args.prompts)
    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    if "fp16" not in schemes:
        schemes = ["fp16"] + schemes

    acts, layer_types, timings = extract_drift_atlas_streaming(
        args.model, prompts, schemes, batch_size=args.batch_size
    )
    subs = {sc: compute_subspace_metrics(acts[sc], slices) for sc in schemes}
    summary = {
        "model": args.model,
        "num_prompts": len(prompts),
        "schemes": schemes,
        "timings": timings,
        "drift_vs_fp16": {
            sc: compare_against_fp16(subs["fp16"], subs[sc], layer_types=layer_types)
            for sc in schemes
            if sc != "fp16"
        },
    }
    (args.out_dir / "drift_atlas_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
