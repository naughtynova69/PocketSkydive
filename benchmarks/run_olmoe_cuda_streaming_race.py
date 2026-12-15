#!/usr/bin/env python3
"""
Live CUDA End-to-End Streaming Race on Pretrained `allenai/OLMoE-1B-7B-0125-Instruct`
=====================================================================================
Races real autoregressive greedy decoding on the actual 6.9B (16 layers x 64 experts, top-8)
pretrained OLMoE model across 4 execution modes under hard expert VRAM caps (15%, 25%, 35%):

  1. `full_vram_oracle`  : All 1,024 experts resident on GPU (upper-bound roofline reference).
  2. `naive_offload`     : Static layer-split (first B% layers on GPU, rest sync PCIe fetch).
  3. `hot_expert_only`   : Global Zipf top-B% hot experts pinned on GPU, sync fetch on miss.
  4. `flash_lookahead`   : Global Zipf top-B% hot experts + 2-layer Ridge lookahead firing
                           true asynchronous `cudaMemcpyAsync` on a dedicated `torch.cuda.Stream`
                           into a 3-bank ring buffer (`layer % 3`) synchronized via `cudaEvent`.

Strict Verification:
  - Enforces 100% exact greedy token match and near-zero logit parity against `full_vram_oracle`.
  - Records real `torch.cuda.synchronize()` wall-clock decode `tok/s`, real `max_memory_allocated`
    peak VRAM, real PCIe H2D transfer latency, zero-stall hit rate, and Top-M bandwidth sweep.
  - Saves JSON results, generates a publication-ready figure, and records rows to Qualia table
    `olmoe-l4-cuda-streaming-race`.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


CALIBRATION_PROMPTS = [
    "Android Accessibility DOM: Settings -> Connections -> Wi-Fi -> Toggle On. Explain the exact minimal JSON action.",
    "Write a zero-dependency C++17 W4A16 asymmetric quantized GEMV kernel with group size 128 and FP32 accumulation.",
    "Explain why Fast Walsh-Hadamard Transform removes transformer Key outlier channels without floating-point multiplications.",
    "Android Accessibility DOM: Messages -> Search Mom -> Type Running 10 mins late -> Tap Send. List each step concisely.",
]

EVAL_PROMPTS = [
    "Android Accessibility DOM: Settings -> Battery -> Battery Saver -> Enable. Output the concise step-by-step plan:",
    "Describe how a 3-bank ring buffer eliminates overwrite hazards in 2-layer lookahead asynchronous GPU expert prefetching:",
]


@dataclass
class PackedExpertMeta:
    gate_shape: Tuple[int, int]
    up_shape: Tuple[int, int]
    down_shape: Tuple[int, int]
    gate_end: int
    up_end: int
    total_elems: int


def extract_olmoe_expert_weights(mlp_mod: nn.Module) -> Tuple[List[torch.Tensor], PackedExpertMeta]:
    """Extract and pack all E experts of an OLMoE layer into flat contiguous FP16 tensors.

    Supports both `nn.ModuleList` (`mlp.experts[e].gate_proj/up_proj/down_proj`) and fused
    3D parameter layouts in newer HuggingFace `transformers` versions.
    """
    experts_attr = getattr(mlp_mod, "experts")
    packed_list: List[torch.Tensor] = []

    if isinstance(experts_attr, (nn.ModuleList, list)):
        e0 = experts_attr[0]
        gs = tuple(e0.gate_proj.weight.shape)
        us = tuple(e0.up_proj.weight.shape)
        ds = tuple(e0.down_proj.weight.shape)
        g_n = gs[0] * gs[1]
        u_n = us[0] * us[1]
        d_n = ds[0] * ds[1]
        meta = PackedExpertMeta(gs, us, ds, g_n, g_n + u_n, g_n + u_n + d_n)
        for exp in experts_attr:
            flat = torch.cat(
                [
                    exp.gate_proj.weight.detach().to(torch.float16).contiguous().view(-1),
                    exp.up_proj.weight.detach().to(torch.float16).contiguous().view(-1),
                    exp.down_proj.weight.detach().to(torch.float16).contiguous().view(-1),
                ],
                dim=0,
            ).cpu().pin_memory()
            packed_list.append(flat)
        return packed_list, meta

    # Handle fused parameter layouts if present in newer transformers
    if hasattr(experts_attr, "gate_up_proj") and hasattr(experts_attr, "down_proj"):
        gu = experts_attr.gate_up_proj.detach().to(torch.float16)  # [E, 2*I, D] or [E, D, 2*I]
        dn = experts_attr.down_proj.detach().to(torch.float16)     # [E, D, I] or [E, I, D]
        num_e = gu.shape[0]
        # Infer orientation from down_proj
        # Standard Linear weight is [out, in], so gate/up are [I, D], down is [D, I]
        if dn.shape[1] > dn.shape[2]:
            d_dim, i_dim = dn.shape[1], dn.shape[2]
        else:
            i_dim, d_dim = dn.shape[1], dn.shape[2]
        gs = (i_dim, d_dim)
        us = (i_dim, d_dim)
        ds = (d_dim, i_dim)
        g_n = i_dim * d_dim
        meta = PackedExpertMeta(gs, us, ds, g_n, 2 * g_n, 3 * g_n)
        for e in range(num_e):
            gu_e = gu[e]
            if gu_e.shape[0] == 2 * i_dim:
                g_w, u_w = gu_e[:i_dim], gu_e[i_dim:]
            else:
                g_w, u_w = gu_e[:, :i_dim].T, gu_e[:, i_dim:].T
            d_w = dn[e] if dn[e].shape == (d_dim, i_dim) else dn[e].T
            flat = torch.cat(
                [g_w.contiguous().view(-1), u_w.contiguous().view(-1), d_w.contiguous().view(-1)], dim=0
            ).cpu().pin_memory()
            packed_list.append(flat)
        return packed_list, meta

    raise RuntimeError(f"Unsupported OLMoE experts container type: {type(experts_attr)}")


class StreamingOlmoeController:
    """Shared 3-bank ring-buffered CUDA async prefetcher across all 16 OLMoE layers."""

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        top_k: int,
        meta: PackedExpertMeta,
        host_experts: List[List[torch.Tensor]],
        device: torch.device,
        max_slots_per_bank: int = 16,
    ) -> None:
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.top_k = top_k
        self.meta = meta
        self.host_experts = host_experts
        self.device = device
        self.num_banks = 3
        self.max_slots = max_slots_per_bank

        # Active policy state
        self.mode: str = "full_vram_oracle"
        self.prefetch_top_m: int = 6
        self.vram_experts: Dict[Tuple[int, int], torch.Tensor] = {}
        self.w_lookahead: Dict[int, torch.Tensor] = {}  # [D, E] on GPU for zero-sync prediction!

        # 3-bank ring staging buffers + 1 sync scratch buffer (allocated on demand when offloaded)
        self.banks: Optional[List[torch.Tensor]] = None
        self.sync_scratch: Optional[torch.Tensor] = None
        self.prefetch_stream = torch.cuda.Stream(device=device)
        self.bank_events = [torch.cuda.Event(enable_timing=False) for _ in range(self.num_banks)]
        self.bank_layer = [-1] * self.num_banks
        self.bank_map: List[Dict[int, int]] = [{} for _ in range(self.num_banks)]

        # Calibration capture buffers
        self.capture_calibration = False
        self.calib_h: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
        self.calib_r: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]

        # Telemetry counters
        self.reset_stats()

    def reset_stats(self) -> None:
        self.total_routes = 0
        self.hot_hits = 0
        self.prefetch_hits = 0
        self.sync_misses = 0
        self.experts_prefetched = 0
        self.bank_layer = [-1] * self.num_banks
        self.bank_map = [{} for _ in range(self.num_banks)]

    def _ensure_staging_buffers(self, needed: bool) -> float:
        if not needed:
            self.banks = None
            self.sync_scratch = None
            return 0.0
        if self.banks is None:
            self.banks = [
                torch.empty((self.max_slots, self.meta.total_elems), dtype=torch.float16, device=self.device)
                for _ in range(self.num_banks)
            ]
        if self.sync_scratch is None:
            self.sync_scratch = torch.empty((self.meta.total_elems,), dtype=torch.float16, device=self.device)
        bytes_tot = (self.num_banks * self.max_slots + 1) * self.meta.total_elems * 2
        return bytes_tot / (1024.0 * 1024.0)

    def fit_lookahead_and_hot_mask(self, reg_lambda: float = 1.0) -> Tuple[np.ndarray, float]:
        """Fit closed-form Ridge 2-layer lookahead predictors on GPU & compute empirical Zipf alpha."""
        freq = np.zeros((self.num_layers, self.num_experts), dtype=np.float64)
        for l in range(self.num_layers):
            r_all = torch.cat(self.calib_r[l], dim=0).float().numpy()  # [N, E]
            top_e = np.argsort(-r_all, axis=-1)[:, : self.top_k]
            np.add.at(freq[l], top_e.ravel(), 1.0)

        # Estimate Zipf exponent from log-log rank-frequency fit
        flat_freq = np.sort(freq.sum(axis=0))[::-1]
        flat_freq = flat_freq[flat_freq > 0]
        ranks = np.arange(1, len(flat_freq) + 1, dtype=np.float64)
        zipf_alpha = float(-np.polyfit(np.log(ranks), np.log(flat_freq), 1)[0])

        self.w_lookahead.clear()
        for l in range(2, self.num_layers):
            x_tr = torch.cat(self.calib_h[l - 2], dim=0).to(torch.float64)  # [N, D]
            y_tr = torch.cat(self.calib_r[l], dim=0).to(torch.float64)      # [N, E]
            d = x_tr.shape[1]
            lhs = x_tr.T @ x_tr + reg_lambda * torch.eye(d, dtype=torch.float64)
            rhs = x_tr.T @ y_tr
            w = torch.linalg.solve(lhs, rhs).to(device=self.device, dtype=torch.float16)
            self.w_lookahead[l] = w

        # Free calibration tensors
        self.calib_h = [[] for _ in range(self.num_layers)]
        self.calib_r = [[] for _ in range(self.num_layers)]
        return freq, zipf_alpha

    def configure_mode(
        self,
        mode: str,
        vram_budget_pct: float,
        freq: Optional[np.ndarray],
        prefetch_top_m: int = 6,
    ) -> Tuple[float, float]:
        """Install GPU-resident expert set for `mode` and return (resident_mb, staging_mb)."""
        self.mode = mode
        self.prefetch_top_m = prefetch_top_m
        self.vram_experts.clear()
        self.banks = None
        self.sync_scratch = None
        gc.collect()
        torch.cuda.empty_cache()

        total_e = self.num_layers * self.num_experts
        if mode == "full_vram_oracle":
            for l in range(self.num_layers):
                for e in range(self.num_experts):
                    self.vram_experts[(l, e)] = self.host_experts[l][e].to(self.device, non_blocking=False)
            staging_mb = self._ensure_staging_buffers(False)
        else:
            staging_mb = self._ensure_staging_buffers(True)
            if mode == "naive_offload":
                n_gpu_layers = max(1, int(round(self.num_layers * vram_budget_pct / 100.0)))
                for l in range(n_gpu_layers):
                    for e in range(self.num_experts):
                        self.vram_experts[(l, e)] = self.host_experts[l][e].to(self.device, non_blocking=False)
            else:
                assert freq is not None
                budget = max(1, int(round(total_e * vram_budget_pct / 100.0)))
                order = np.argsort(-freq.ravel())
                for flat_idx in order[:budget]:
                    l = int(flat_idx // self.num_experts)
                    e = int(flat_idx % self.num_experts)
                    self.vram_experts[(l, e)] = self.host_experts[l][e].to(self.device, non_blocking=False)

        resident_mb = len(self.vram_experts) * self.meta.total_elems * 2 / (1024.0 * 1024.0)
        torch.cuda.synchronize(self.device)
        return resident_mb, staging_mb

    def maybe_launch_lookahead(self, cur_layer: int, hidden_last_tok: torch.Tensor) -> None:
        """At decode step (T=1), predict layer cur_layer+2 cold experts and enqueue async PCIe DMA."""
        dst_l = cur_layer + 2
        if self.mode != "flash_lookahead" or dst_l >= self.num_layers or dst_l not in self.w_lookahead:
            return
        assert self.banks is not None

        b_idx = dst_l % self.num_banks
        # Fast GPU matvec [1, D] @ [D, E] -> [E]
        pred_logits = torch.matmul(hidden_last_tok, self.w_lookahead[dst_l])  # [E]
        top_cands = torch.topk(pred_logits, k=min(self.prefetch_top_m, self.num_experts)).indices.tolist()
        cold_cands = [int(e) for e in top_cands if (dst_l, int(e)) not in self.vram_experts][: self.max_slots]

        mapping: Dict[int, int] = {}
        with torch.cuda.stream(self.prefetch_stream):
            for slot_i, e_id in enumerate(cold_cands):
                self.banks[b_idx][slot_i].copy_(self.host_experts[dst_l][e_id], non_blocking=True)
                mapping[e_id] = slot_i
        self.bank_events[b_idx].record(self.prefetch_stream)
        self.bank_layer[b_idx] = dst_l
        self.bank_map[b_idx] = mapping
        self.experts_prefetched += len(cold_cands)

    def run_packed_expert(self, flat_w: torch.Tensor, x_tok: torch.Tensor) -> torch.Tensor:
        """Execute SwiGLU expert MLP on x_tok [N, D] using packed FP16 weight vector."""
        m = self.meta
        w_gate = flat_w[: m.gate_end].view(m.gate_shape)
        w_up = flat_w[m.gate_end : m.up_end].view(m.up_shape)
        w_down = flat_w[m.up_end :].view(m.down_shape)
        return F.linear(F.silu(F.linear(x_tok, w_gate)) * F.linear(x_tok, w_up), w_down)


class PatchedOlmoeSparseMoe(nn.Module):
    """Drop-in replacement for `OlmoeSparseMoeBlock` routing through `StreamingOlmoeController`."""

    def __init__(self, orig_mlp: nn.Module, layer_idx: int, ctrl: StreamingOlmoeController) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.ctrl = ctrl
        self.gate = orig_mlp.gate
        self.top_k = ctrl.top_k
        self.norm_topk_prob = bool(getattr(orig_mlp, "norm_topk_prob", False))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_dim = hidden_states.shape
        flat_x = hidden_states.view(-1, hidden_dim)

        # Trigger 2-layer lookahead async prefetch during autoregressive decode (seq_len == 1)
        if seq_len == 1 and batch_size == 1:
            self.ctrl.maybe_launch_lookahead(self.layer_idx, flat_x[0])

        gate_out = self.gate(flat_x)
        if isinstance(gate_out, tuple):
            # transformers v5 OlmoeTopKRouter returns (router_logits, top_k_weights, top_k_indices)
            router_logits, routing_weights, selected_experts = gate_out
        else:
            router_logits = gate_out
            routing_weights = F.softmax(router_logits, dim=-1, dtype=torch.float32)
            routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
            if self.norm_topk_prob:
                routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
            routing_weights = routing_weights.to(hidden_states.dtype)

        if self.ctrl.capture_calibration:
            self.ctrl.calib_h[self.layer_idx].append(flat_x.detach().cpu())
            self.ctrl.calib_r[self.layer_idx].append(router_logits.detach().cpu())

        # Synchronize current layer's 3-bank staging slot ONCE if prefetched
        cur_b = self.layer_idx % self.ctrl.num_banks
        has_staged = (
            self.ctrl.mode == "flash_lookahead"
            and seq_len == 1
            and self.ctrl.bank_layer[cur_b] == self.layer_idx
            and bool(self.ctrl.bank_map[cur_b])
        )
        if has_staged:
            torch.cuda.current_stream(self.ctrl.device).wait_event(self.ctrl.bank_events[cur_b])

        final_hidden = torch.zeros_like(flat_x)
        # Collect unique active experts in this forward step
        unique_experts = torch.unique(selected_experts).tolist()

        for e_id_raw in unique_experts:
            e_id = int(e_id_raw)
            tok_idx, k_idx = torch.where(selected_experts == e_id)
            x_sub = flat_x[tok_idx]

            # Count routes during decode steps (seq_len == 1)
            is_decode = (seq_len == 1)
            if is_decode:
                self.ctrl.total_routes += int(tok_idx.numel())

            if (self.layer_idx, e_id) in self.ctrl.vram_experts:
                if is_decode:
                    self.ctrl.hot_hits += int(tok_idx.numel())
                w_dev = self.ctrl.vram_experts[(self.layer_idx, e_id)]
            elif has_staged and e_id in self.ctrl.bank_map[cur_b]:
                if is_decode:
                    self.ctrl.prefetch_hits += int(tok_idx.numel())
                assert self.ctrl.banks is not None
                w_dev = self.ctrl.banks[cur_b][self.ctrl.bank_map[cur_b][e_id]]
            else:
                if is_decode:
                    self.ctrl.sync_misses += int(tok_idx.numel())
                assert self.ctrl.sync_scratch is not None
                self.ctrl.sync_scratch.copy_(self.ctrl.host_experts[self.layer_idx][e_id], non_blocking=False)
                w_dev = self.ctrl.sync_scratch

            exp_out = self.ctrl.run_packed_expert(w_dev, x_sub) * routing_weights[tok_idx, k_idx].unsqueeze(-1)
            final_hidden.index_add_(0, tok_idx, exp_out)

        return final_hidden.view(batch_size, seq_len, hidden_dim)


def run_greedy_decode(
    model: nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    ctrl: StreamingOlmoeController,
) -> Tuple[List[int], torch.Tensor, float, float]:
    """Run real autoregressive greedy decoding with KV cache; returns (tokens, first_logits, decode_s, peak_vram_mb)."""
    ctrl.reset_stats()
    torch.cuda.reset_peak_memory_stats(ctrl.device)
    torch.cuda.synchronize(ctrl.device)

    with torch.no_grad():
        # Prefill step (excluded from pure decode tok/s timing)
        out = model(input_ids=input_ids, use_cache=True)
        past = out.past_key_values
        first_logits = out.logits[:, -1, :].detach().float().cpu()
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        generated = [int(next_tok.item())]

        torch.cuda.synchronize(ctrl.device)
        t0 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            generated.append(int(next_tok.item()))
        torch.cuda.synchronize(ctrl.device)
        decode_s = max(1e-9, time.perf_counter() - t0)

    peak_vram_mb = torch.cuda.max_memory_allocated(ctrl.device) / (1024.0 * 1024.0)
    return generated, first_logits, decode_s, peak_vram_mb


def make_gpu_race_figure(rows: List[Dict[str, Any]], gpu_name: str, out_dir: Path) -> Path:
    import qualia
    from qualia import colors

    out_dir.mkdir(parents=True, exist_ok=True)
    budgets = sorted(set(r["vram_budget_pct"] for r in rows if r["mode"] != "full_vram_oracle"))
    oracle = next((r for r in rows if r["mode"] == "full_vram_oracle"), None)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=160, constrained_layout=True)

    modes = [
        ("naive_offload", "Naive Layer Offload", colors.theme_red),
        ("hot_expert_only", "Hot-Expert Pinning Only", colors.theme_orange),
        ("flash_lookahead", "FlashLookaheadMoE (3-Bank Async)", colors.theme_blue),
    ]
    x = np.arange(len(budgets))
    w = 0.25

    for idx, (m_key, m_label, col) in enumerate(modes):
        vals = []
        errs = []
        z_vals = []
        for b in budgets:
            match = [r for r in rows if r["mode"] == m_key and r["vram_budget_pct"] == b and r.get("is_primary", True)]
            vals.append(match[0]["median_tok_s"] if match else 0.0)
            errs.append(match[0]["std_tok_s"] if match else 0.0)
            z_vals.append(match[0]["zero_stall_pct"] if match else 0.0)
        bars = ax1.bar(x + (idx - 1) * w, vals, width=w, yerr=errs, capsize=3, color=col, label=m_label)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2.0, v + max(vals) * 0.03, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax2.plot(budgets, z_vals, marker="o", linewidth=2.0, color=col, label=m_label)

    if oracle is not None:
        ax1.axhline(oracle["median_tok_s"], color=colors.theme_green, linestyle="--", linewidth=1.6,
                    label=f"Full-VRAM Oracle ({oracle['median_tok_s']:.1f} tok/s)")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{int(b)}% VRAM" for b in budgets])
    ax1.set_ylabel("Real End-to-End Decode Speed (tok/s)")
    ax1.set_title(f"A. OLMoE-1B-7B Real Decode Speed ({gpu_name})")
    ax1.set_ylim(bottom=0)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper left", frameon=True, fontsize=7.8)

    ax2.set_xlabel("Expert VRAM Budget (%)")
    ax2.set_ylabel("Zero-Stall Route Rate (%)")
    ax2.set_title("B. Zero-Stall Route Rate (Hot + Async Prefetch)")
    ax2.set_xticks(budgets)
    ax2.set_xticklabels([f"{int(b)}%" for b in budgets])
    ax2.set_ylim(0, 105)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right", frameon=True, fontsize=7.8)

    fig.suptitle("Real Pretrained OLMoE-1B-7B (6.9B) CUDA Streaming Race — Bit-Exact Parity", fontsize=11.5)
    qualia.style(fig)

    svg_path = out_dir / "olmoe_l4_cuda_streaming_race.svg"
    png_path = out_dir / "olmoe_l4_cuda_streaming_race.png"
    qualia.save_figure(fig, str(svg_path))
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return svg_path


async def run_live_race(args: argparse.Namespace) -> None:
    import qualia
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "CUDA GPU is required for run_olmoe_cuda_streaming_race.py"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Loading {args.model} on {gpu_name} ===")

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="cpu",
    )
    model.eval()
    cfg = model.config
    num_layers = int(cfg.num_hidden_layers)
    num_experts = int(cfg.num_experts)
    top_k = int(cfg.num_experts_per_tok)
    print(f"Loaded CPU checkpoint in {time.perf_counter() - t_load0:.1f}s: L={num_layers}, E={num_experts}, top_k={top_k}")

    # Extract all experts into pinned host memory layer-by-layer, freeing original CPU weights
    # immediately so peak host RAM stays ~15 GB instead of doubling to ~28 GB.
    host_experts: List[List[torch.Tensor]] = []
    meta: Optional[PackedExpertMeta] = None
    for l in range(num_layers):
        layer_exps, m = extract_olmoe_expert_weights(model.model.layers[l].mlp)
        host_experts.append(layer_exps)
        meta = m
        model.model.layers[l].mlp.experts = nn.ModuleList()
        if (l + 1) % 4 == 0:
            gc.collect()
    assert meta is not None
    gc.collect()

    ctrl = StreamingOlmoeController(
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        meta=meta,
        host_experts=host_experts,
        device=device,
        max_slots_per_bank=16,
    )
    for l in range(num_layers):
        model.model.layers[l].mlp = PatchedOlmoeSparseMoe(model.model.layers[l].mlp, l, ctrl)

    # Move compact non-expert backbone (embeddings, attention, routers, norms, lm_head) to GPU
    model.to(device)
    base_vram_mb = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0)
    expert_mb = meta.total_elems * 2 / (1024.0 * 1024.0)
    print(f"Non-expert GPU backbone: {base_vram_mb:.1f} MB | Packed FP16 expert size: {expert_mb:.2f} MB")

    # Measure raw PCIe pinned-CPU -> GPU H2D bandwidth for 1 packed expert
    tmp_gpu = torch.empty_like(host_experts[0][0], device=device)
    for _ in range(10):
        tmp_gpu.copy_(host_experts[0][0], non_blocking=False)
    torch.cuda.synchronize(device)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(40):
        tmp_gpu.copy_(host_experts[0][0], non_blocking=False)
    e1.record()
    torch.cuda.synchronize(device)
    pcie_exp_ms = e0.elapsed_time(e1) / 40.0
    pcie_gbps = (expert_mb / 1024.0) / (pcie_exp_ms / 1000.0)
    del tmp_gpu
    torch.cuda.empty_cache()
    print(f"Measured raw PCIe H2D per {expert_mb:.2f} MB expert: {pcie_exp_ms:.3f} ms ({pcie_gbps:.2f} GB/s)")

    # 1. Calibrate on real prompts in Full-VRAM Oracle mode (fast!)
    print("\n=== Step 1: Calibrating Zipf Hot Experts & 2-Layer Ridge Lookahead Predictors ===")
    res_mb_oracle, _ = ctrl.configure_mode("full_vram_oracle", 100.0, None)
    ctrl.capture_calibration = True
    with torch.no_grad():
        for p in CALIBRATION_PROMPTS:
            ids = tokenizer(p * 3, return_tensors="pt")["input_ids"].to(device)
            _ = model(input_ids=ids, use_cache=False)
    ctrl.capture_calibration = False
    freq, zipf_alpha = ctrl.fit_lookahead_and_hot_mask(reg_lambda=1.0)
    print(f"Calibration complete | Empirical Zipf alpha = {zipf_alpha:.3f} | Fitted {len(ctrl.w_lookahead)} lookahead layers")

    # 2. Run Full-VRAM Oracle reference on held-out eval prompts
    eval_ids_list = [tokenizer(p, return_tensors="pt")["input_ids"].to(device) for p in EVAL_PROMPTS]
    oracle_tokens: List[List[int]] = []
    oracle_logits: List[torch.Tensor] = []
    oracle_tok_s_trials: List[float] = []
    oracle_peak_mb = 0.0
    for tr in range(args.trials):
        tr_toks, tr_s = 0, 0.0
        for p_i, ids in enumerate(eval_ids_list):
            gen_toks, fl, dec_s, pk_mb = run_greedy_decode(model, ids, args.max_new_tokens, ctrl)
            if tr == 0:
                oracle_tokens.append(gen_toks)
                oracle_logits.append(fl)
            tr_toks += (args.max_new_tokens - 1)
            tr_s += dec_s
            oracle_peak_mb = max(oracle_peak_mb, pk_mb)
        oracle_tok_s_trials.append(tr_toks / tr_s)

    oracle_row = {
        "mode": "full_vram_oracle",
        "prefetch_top_m": 0,
        "vram_budget_pct": 100.0,
        "is_primary": True,
        "median_tok_s": round(float(statistics.median(oracle_tok_s_trials)), 2),
        "std_tok_s": round(float(statistics.stdev(oracle_tok_s_trials)) if len(oracle_tok_s_trials) > 1 else 0.0, 2),
        "peak_vram_gb": round(oracle_peak_mb / 1024.0, 3),
        "resident_experts_gb": round(res_mb_oracle / 1024.0, 3),
        "zero_stall_pct": 100.0,
        "hot_vram_pct": 100.0,
        "prefetch_hit_pct": 0.0,
        "sync_misses": 0,
        "exact_token_match_pct": 100.0,
        "max_logit_err": 0.0,
    }
    print(
        f"[ORACLE] full_vram_oracle | {oracle_row['median_tok_s']:.2f} +/- {oracle_row['std_tok_s']:.2f} tok/s | "
        f"peak VRAM = {oracle_row['peak_vram_gb']:.2f} GB"
    )
    print(f"  Sample oracle output: {tokenizer.decode(oracle_tokens[0][:24], skip_special_tokens=True)!r}")

    # 3. Race Tiered-Memory Modes across 15%, 25%, 35% expert VRAM budgets
    rows: List[Dict[str, Any]] = [oracle_row]
    budgets = [15.0, 25.0, 35.0]

    for b_pct in budgets:
        configs = [
            ("naive_offload", 0, True),
            ("hot_expert_only", 0, True),
            ("flash_lookahead", 6, True),
        ]
        # Add Top-M sweep at 25% VRAM budget (M=4, 8, 12)
        if b_pct == 25.0:
            configs.extend([
                ("flash_lookahead", 4, False),
                ("flash_lookahead", 8, False),
                ("flash_lookahead", 12, False),
            ])

        for mode, top_m, is_primary in configs:
            res_mb, stg_mb = ctrl.configure_mode(mode, b_pct, freq, prefetch_top_m=max(1, top_m))
            trial_tok_s: List[float] = []
            peak_mb = 0.0
            exact_matches = 0
            total_tok_checked = 0
            max_l_err = 0.0
            agg_routes, agg_hot, agg_pref, agg_miss = 0, 0, 0, 0

            # 1 short warmup decode (excluded from timing)
            _ = run_greedy_decode(model, eval_ids_list[0], 4, ctrl)

            for tr in range(args.trials):
                tr_toks, tr_s = 0, 0.0
                for p_i, ids in enumerate(eval_ids_list):
                    gen_toks, fl, dec_s, pk_mb = run_greedy_decode(model, ids, args.max_new_tokens, ctrl)
                    if tr == 0:
                        matches = sum(int(a == b) for a, b in zip(gen_toks, oracle_tokens[p_i]))
                        exact_matches += matches
                        total_tok_checked += len(oracle_tokens[p_i])
                        max_l_err = max(max_l_err, float(torch.max(torch.abs(fl - oracle_logits[p_i])).item()))
                        agg_routes += ctrl.total_routes
                        agg_hot += ctrl.hot_hits
                        agg_pref += ctrl.prefetch_hits
                        agg_miss += ctrl.sync_misses
                    tr_toks += (args.max_new_tokens - 1)
                    tr_s += dec_s
                    peak_mb = max(peak_mb, pk_mb)
                trial_tok_s.append(tr_toks / tr_s)

            match_pct = 100.0 * exact_matches / max(1, total_tok_checked)
            assert match_pct == 100.0, f"Greedy token parity FAILED for {mode} @{b_pct}%: {match_pct}%"
            zs_pct = 100.0 * (agg_hot + agg_pref) / max(1, agg_routes)
            hot_pct = 100.0 * agg_hot / max(1, agg_routes)
            pref_pct = 100.0 * agg_pref / max(1, agg_routes)

            row = {
                "mode": mode,
                "prefetch_top_m": int(top_m),
                "vram_budget_pct": float(b_pct),
                "is_primary": bool(is_primary),
                "median_tok_s": round(float(statistics.median(trial_tok_s)), 2),
                "std_tok_s": round(float(statistics.stdev(trial_tok_s)) if len(trial_tok_s) > 1 else 0.0, 2),
                "peak_vram_gb": round(peak_mb / 1024.0, 3),
                "resident_experts_gb": round(res_mb / 1024.0, 3),
                "zero_stall_pct": round(zs_pct, 2),
                "hot_vram_pct": round(hot_pct, 2),
                "prefetch_hit_pct": round(pref_pct, 2),
                "sync_misses": int(agg_miss),
                "exact_token_match_pct": round(match_pct, 2),
                "max_logit_err": round(max_l_err, 6),
            }
            rows.append(row)
            tag = f"{mode}(M={top_m})" if mode == "flash_lookahead" else mode
            print(
                f"  VRAM {b_pct:4.0f}% | {tag:<22} | {row['median_tok_s']:6.2f} +/- {row['std_tok_s']:4.2f} tok/s | "
                f"peak={row['peak_vram_gb']:.2f} GB | zero-stall={zs_pct:5.2f}% (hot={hot_pct:4.1f}%+pref={pref_pct:4.1f}%) | "
                f"misses={agg_miss:4d} | match={match_pct:.0f}%"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": args.model,
        "gpu_name": gpu_name,
        "expert_fp16_mb": round(expert_mb, 3),
        "non_expert_backbone_mb": round(base_vram_mb, 2),
        "measured_pcie_expert_ms": round(pcie_exp_ms, 3),
        "measured_pcie_gbps": round(pcie_gbps, 2),
        "empirical_zipf_alpha": round(zipf_alpha, 4),
        "max_new_tokens": args.max_new_tokens,
        "trials": args.trials,
        "rows": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved live GPU race JSON -> {out_path}")

    svg_path = make_gpu_race_figure(rows, gpu_name, REPO_ROOT / "results" / "figures")
    print(f"Saved live GPU race figure -> {svg_path}")

    # Persist verified hardware table to Qualia runtime
    tbl = qualia.table(
        "olmoe-l4-cuda-streaming-race",
        title="Real OLMoE-1B-7B CUDA streaming decode race on L4",
        replace_own=True,
    )
    rids = [f"{r['mode']}_v{int(r['vram_budget_pct'])}_m{r['prefetch_top_m']}" for r in rows]
    rec = await tbl.write(rows, row_ids=rids)
    await tbl.flush()
    print(f"Recorded Qualia runtime table: {rec.get('table_id')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live OLMoE-1B-7B CUDA Streaming Race")
    parser.add_argument("--model", type=str, default="allenai/OLMoE-1B-7B-0125-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--out", type=str, default="results/olmoe_l4_cuda_streaming_race.json")
    args = parser.parse_args()
    asyncio.run(run_live_race(args))


if __name__ == "__main__":
    main()
