#!/usr/bin/env python3
"""Correctness-gated benchmark & scaling profile for q4steer_ops across 2025-2026 local LLMs.

Follows the accelerate-workflow protocol:
  1. Freezes representative workloads matching verified HuggingFace config.json geometries:
     SmolLM3-3B (d=2048, L=36), Qwen3.5-4B (d=2560, L=32), Gemma-4-E4B-it (d=2560, L=42, +1 norm),
     Phi-4-mini-instruct (d=3072, L=32), Qwen2.5-Coder-7B (d=3584, L=28), Qwen3.5-9B (d=4096, L=32).
  2. Runs strict numerical equivalence checks against the FP32 two-pass reference oracle,
     plus patch_model_rmsnorm & ClosedLoopTelemetryController unit gates.
  3. Measures warm steady-state latency (median +/- std over repeated trials) with monotonic
     timers, stage breakdown, and token/rank scaling curves.
  4. Persists verified records to the Qualia runtime table `q4steer-ops-benchmark` and saves
     publication-quality SVG/PNG figures for visual inspection and capture.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import qualia
    from qualia import colors
    HAS_QUALIA = True
except Exception:
    qualia = None
    HAS_QUALIA = False

    class _FallbackColors:
        theme_red = "#d62728"
        theme_blue = "#1f77b4"

    colors = _FallbackColors()

from q4steer_ops import (
    ClosedLoopTelemetryController,
    MODEL_ARCHITECTURES_2026,
    SteerAxisMode,
    SteerConfig,
    TelemetryRingBuffer,
    fused_steer_rmsnorm,
    orthonormalize_basis,
    patch_model_rmsnorm,
    single_pass_steer_rmsnorm_torch,
    unfused_steer_rmsnorm_ref,
    unfused_steer_rmsnorm_torch,
)


def make_test_inputs(
    n_tokens: int,
    d: int,
    rank_k: int,
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, SteerConfig]:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((n_tokens, d), generator=gen, dtype=dtype)
    dx = torch.randn((n_tokens, d), generator=gen, dtype=dtype) * 0.25
    gamma = torch.ones(d, dtype=dtype) + 0.1 * torch.randn(d, generator=gen, dtype=dtype)
    raw_u = torch.randn((rank_k, d), generator=gen, dtype=torch.float64)
    u_ortho, ortho_err = orthonormalize_basis(raw_u)
    assert ortho_err < 1e-12, f"Orthonormality failed: {ortho_err}"
    u = u_ortho.to(dtype)

    modes = [int(SteerAxisMode.CLAMPED_SUPPRESS)] + [int(SteerAxisMode.AMPLIFY)] * (rank_k - 1)
    alpha = [1.0] + [0.35] * (rank_k - 1)
    tau = [0.1] + [0.0] * (rank_k - 1)
    gain = [1.0] * rank_k
    cfg = SteerConfig.make(alpha=alpha, modes=modes, tau=tau, layer_gain=gain)
    return x, dx, gamma, u, cfg


class _MockGemma4RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d))
        self.eps = eps


class _MockStandardRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.variance_epsilon = eps


class _MockDecoderLayer(nn.Module):
    def __init__(self, d: int, gemma: bool = False) -> None:
        super().__init__()
        cls = _MockGemma4RMSNorm if gemma else _MockStandardRMSNorm
        self.input_layernorm = cls(d)
        self.post_attention_layernorm = cls(d)
        # Per-head QK-Norm that must NEVER be touched by residual-stream patching
        self.q_norm = cls(128)
        self.k_norm = cls(128)


class _MockMultimodalModel(nn.Module):
    """Mirrors Qwen3_5ForConditionalGeneration / Gemma4ForConditionalGeneration."""

    def __init__(self, num_layers: int, d: int, gemma: bool = False) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(
            [_MockDecoderLayer(d, gemma=gemma) for _ in range(num_layers)]
        )


def run_correctness_gate() -> dict[str, Any]:
    """Verify exact equivalence across all 2026 architectures, dtypes, and controller logic."""
    gate_results: dict[str, Any] = {"all_passed": True, "checks": []}

    for key, spec in MODEL_ARCHITECTURES_2026.items():
        for dtype_name, dtype, tol in (("fp32", torch.float32, 1e-5), ("fp16", torch.float16, 3e-3)):
            x, dx, gamma, u, cfg = make_test_inputs(n_tokens=16, d=spec.hidden_size, rank_k=4, dtype=dtype, seed=101)
            h_ref, n_ref, p_ref = unfused_steer_rmsnorm_ref(
                x, dx, gamma, u, cfg, eps=spec.rms_norm_eps, gemma_norm_offset=spec.gemma_norm_offset
            )
            tel = TelemetryRingBuffer(capacity=32, num_layers=spec.num_layers, rank_k=4)
            h_sp, n_sp, p_sp = fused_steer_rmsnorm(
                x,
                dx,
                gamma,
                u,
                cfg,
                eps=spec.rms_norm_eps,
                gemma_norm_offset=spec.gemma_norm_offset,
                telemetry=tel,
                layer_idx=0,
                token_offset=0,
            )

            h_err = float(torch.max(torch.abs(h_sp.float() - h_ref.float())).item())
            n_err = float(torch.max(torch.abs(n_sp.float() - n_ref.float())).item())
            p_err = float(torch.max(torch.abs(p_sp.float() - p_ref.float())).item())
            tel_err = float(torch.max(torch.abs(tel.buffer[:16, 0, :] - p_ref.float())).item())
            passed = (h_err <= tol) and (n_err <= tol) and (p_err <= tol) and (tel_err <= tol)
            if not passed:
                gate_results["all_passed"] = False
            gate_results["checks"].append(
                {
                    "model": spec.name,
                    "dtype": dtype_name,
                    "d": spec.hidden_size,
                    "gemma_offset": spec.gemma_norm_offset,
                    "h_max_err": h_err,
                    "norm_max_err": n_err,
                    "tel_max_err": tel_err,
                    "passed": passed,
                }
            )

    # Verify multimodal patching (Qwen3.5 & Gemma 4) preserves per-head QK-Norms untouched
    for is_gemma, label in ((False, "Qwen3.5-Multimodal"), (True, "Gemma-4-Multimodal")):
        mock_model = _MockMultimodalModel(num_layers=4, d=2560, gemma=is_gemma)
        u_all = torch.stack([orthonormalize_basis(torch.randn(4, 2560, dtype=torch.float64))[0].float() for _ in range(4)])
        tau_all = torch.zeros(4, 4)
        gain_all = torch.ones(4, 4)
        tel = TelemetryRingBuffer(capacity=16, num_layers=4, rank_k=4)
        ctrl = ClosedLoopTelemetryController(
            rank_k=4,
            base_alpha=[1.0, 0.5, 0.25, 0.0],
            min_alpha=[0.0, 0.0, 0.0, 0.0],
            max_alpha=[2.0, 1.0, 1.0, 0.0],
            trigger_hi=[0.8, 0.8, 0.8, 10.0],
            trigger_lo=[0.3, 0.3, 0.3, 5.0],
        )
        patched = patch_model_rmsnorm(
            mock_model,
            u_all,
            tau_all,
            gain_all,
            alpha=[1.0, 0.5, 0.25, 0.0],
            modes=[1, 2, 2, 0],
            telemetry=tel,
            controller=ctrl,
        )
        layer0 = mock_model.model.language_model.layers[0]
        # Verify q_norm & k_norm were NOT replaced
        qk_untouched = not isinstance(layer0.q_norm, type(patched[0])) and not isinstance(layer0.k_norm, type(patched[0]))
        gemma_flag_ok = all(m.gemma_norm_offset == is_gemma for m in patched)
        # Run a forward pass through layer 0 input_layernorm
        out = layer0.input_layernorm(torch.randn(1, 4, 2560))
        ok = (len(patched) == 4) and qk_untouched and gemma_flag_ok and (out.shape == (1, 4, 2560))
        if not ok:
            gate_results["all_passed"] = False
        gate_results["checks"].append({"model": label, "patch_verified": ok, "qk_norm_untouched": qk_untouched})

    # Verify ClosedLoopTelemetryController hysteresis activation and decay
    ctrl = ClosedLoopTelemetryController(
        rank_k=2,
        base_alpha=[0.8, 0.5],
        min_alpha=[0.0, 0.0],
        max_alpha=[1.5, 1.0],
        trigger_hi=[1.0, 1.0],
        trigger_lo=[0.4, 0.4],
        ema_decay=0.5,
        kp=0.5,
    )
    a0 = ctrl.step(torch.tensor([0.2, 0.2]))
    a1 = ctrl.step(torch.tensor([2.5, 0.2]))
    a2 = ctrl.step(torch.tensor([2.5, 0.2]))
    ctrl_ok = (a0[0] == 0.0) and (a2[0] > 0.8) and (a2[1] == 0.0)
    if not ctrl_ok:
        gate_results["all_passed"] = False
    gate_results["controller_verified"] = ctrl_ok

    return gate_results


def time_fn_ms(fn, warmup: int = 10, iters: int = 80, trials: int = 5) -> tuple[float, float, float]:
    """Return (median_ms_per_call, std_ms_per_call, peak_kb) using monotonic timers."""
    for _ in range(warmup):
        fn()

    trial_ms: list[float] = []
    for _ in range(trials):
        t0 = time.perf_counter_ns()
        for _ in range(iters):
            fn()
        t1 = time.perf_counter_ns()
        trial_ms.append((t1 - t0) / 1e6 / iters)

    tracemalloc.start()
    fn()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return (
        float(statistics.median(trial_ms)),
        float(statistics.stdev(trial_ms)) if len(trial_ms) > 1 else 0.0,
        float(peak_bytes) / 1024.0,
    )


def run_benchmarks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Benchmark unfused 2-pass vs single-pass orthonormal across all 2026 models & scaling shapes."""
    # Single-thread eliminates OpenMP barrier jitter on small-batch CPU benchmarks
    torch.set_num_threads(1)
    arch_rows: list[dict[str, Any]] = []

    for key, spec in MODEL_ARCHITECTURES_2026.items():
        for regime, n_tokens, iters in (("decode_T1", 1, 200), ("prefill_T256", 256, 30)):
            x, dx, gamma, u, cfg = make_test_inputs(n_tokens=n_tokens, d=spec.hidden_size, rank_k=4, dtype=torch.float32)

            unfused_ms, unfused_std, unfused_kb = time_fn_ms(
                lambda: unfused_steer_rmsnorm_torch(
                    x, dx, gamma, u, cfg, eps=spec.rms_norm_eps, gemma_norm_offset=spec.gemma_norm_offset
                ),
                warmup=10,
                iters=iters,
                trials=5,
            )
            single_ms, single_std, single_kb = time_fn_ms(
                lambda: single_pass_steer_rmsnorm_torch(
                    x, dx, gamma, u, cfg, eps=spec.rms_norm_eps, gemma_norm_offset=spec.gemma_norm_offset
                ),
                warmup=10,
                iters=iters,
                trials=5,
            )
            speedup = unfused_ms / single_ms if single_ms > 0 else 0.0

            arch_rows.append(
                {
                    "benchmark_type": "architecture_sweep",
                    "model": spec.name,
                    "regime": regime,
                    "hidden_size": int(spec.hidden_size),
                    "num_layers": int(spec.num_layers),
                    "tokens": int(n_tokens),
                    "rank_k": 4,
                    "unfused_layer_ms": round(unfused_ms, 5),
                    "unfused_layer_std_ms": round(unfused_std, 5),
                    "single_pass_layer_ms": round(single_ms, 5),
                    "single_pass_layer_std_ms": round(single_std, 5),
                    "full_model_unfused_ms": round(unfused_ms * spec.num_layers, 4),
                    "full_model_single_pass_ms": round(single_ms * spec.num_layers, 4),
                    "speedup_x": round(speedup, 4),
                    "unfused_peak_kb": round(unfused_kb, 2),
                    "single_pass_peak_kb": round(single_kb, 2),
                }
            )

    # Scaling curve over token count T for Qwen3.5-4B (d=2560) and Qwen3.5-9B (d=4096)
    scaling_rows: list[dict[str, Any]] = []
    for model_name, d, layers in (("Qwen3.5-4B", 2560, 32), ("Qwen3.5-9B", 4096, 32)):
        for n_tokens in (1, 8, 32, 128, 256, 512):
            iters = 150 if n_tokens <= 32 else (40 if n_tokens <= 256 else 20)
            x, dx, gamma, u, cfg = make_test_inputs(n_tokens=n_tokens, d=d, rank_k=4, dtype=torch.float32)
            unfused_ms, unfused_std, _ = time_fn_ms(
                lambda: unfused_steer_rmsnorm_torch(x, dx, gamma, u, cfg), warmup=8, iters=iters, trials=5
            )
            single_ms, single_std, _ = time_fn_ms(
                lambda: single_pass_steer_rmsnorm_torch(x, dx, gamma, u, cfg), warmup=8, iters=iters, trials=5
            )
            scaling_rows.append(
                {
                    "benchmark_type": "token_scaling",
                    "model": model_name,
                    "regime": f"T{n_tokens}",
                    "hidden_size": int(d),
                    "num_layers": int(layers),
                    "tokens": int(n_tokens),
                    "rank_k": 4,
                    "unfused_layer_ms": round(unfused_ms, 5),
                    "unfused_layer_std_ms": round(unfused_std, 5),
                    "single_pass_layer_ms": round(single_ms, 5),
                    "single_pass_layer_std_ms": round(single_std, 5),
                    "full_model_unfused_ms": round(unfused_ms * layers, 4),
                    "full_model_single_pass_ms": round(single_ms * layers, 4),
                    "speedup_x": round(unfused_ms / single_ms, 4),
                    "unfused_peak_kb": 0.0,
                    "single_pass_peak_kb": 0.0,
                }
            )

    return arch_rows, scaling_rows


def make_plots(arch_rows: list[dict[str, Any]], scaling_rows: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Full-model prefill (T=256, K=4) latency across 2025-2026 local models
    prefill = [r for r in arch_rows if r["regime"] == "prefill_T256"]
    models = [f"{r['model']}\n(d={r['hidden_size']}, L={r['num_layers']})" for r in prefill]
    unfused_vals = [r["full_model_unfused_ms"] for r in prefill]
    single_vals = [r["full_model_single_pass_ms"] for r in prefill]
    unfused_err = [r["unfused_layer_std_ms"] * r["num_layers"] for r in prefill]
    single_err = [r["single_pass_layer_std_ms"] * r["num_layers"] for r in prefill]

    fig1, ax1 = plt.subplots(figsize=(9.0, 4.6), dpi=160, constrained_layout=True)
    y = np.arange(len(models))
    h = 0.35
    ax1.barh(
        y + h / 2,
        unfused_vals,
        height=h,
        xerr=unfused_err,
        color=colors.theme_red,
        label="Unfused 2-Pass PyTorch Hook",
        capsize=3,
    )
    ax1.barh(
        y - h / 2,
        single_vals,
        height=h,
        xerr=single_err,
        color=colors.theme_blue,
        label="Single-Pass Orthonormal (q4steer_ops)",
        capsize=3,
    )
    for idx, (u_v, s_v, s_e) in enumerate(zip(unfused_vals, single_vals, single_err)):
        ax1.text(
            s_v + s_e + max(unfused_vals) * 0.02,
            idx - h / 2,
            f"{s_v:.1f} ms ({u_v/s_v:.2f}x)",
            va="center",
            fontsize=8.5,
        )
    ax1.set_yticks(y)
    ax1.set_yticklabels(models, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(left=0, right=max(u + e for u, e in zip(unfused_vals, unfused_err)) * 1.32)
    ax1.set_xlabel("Full-Model Steering + RMSNorm Latency (ms, T=256 tokens, K=4, 1-Thread CPU FP32)")
    ax1.set_title("Steering + RMSNorm Latency Across 2025–2026 Local LLM Architectures")
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(loc="upper right", frameon=True, fontsize=9)
    if HAS_QUALIA:
        qualia.style(fig1)

    fig1_svg = out_dir / "q4steer_ops_arch_latency.svg"
    fig1_png = out_dir / "q4steer_ops_arch_latency.png"
    if HAS_QUALIA:
        qualia.save_figure(fig1, str(fig1_svg))
    else:
        fig1.savefig(str(fig1_svg), bbox_inches="tight")
    fig1.savefig(fig1_png, dpi=160, bbox_inches="tight")
    plt.close(fig1)

    # Figure 2: Token scaling curve (T=1..512) for Qwen3.5-4B vs Qwen3.5-9B (shared y-axis)
    y_max = max(max(r["unfused_layer_ms"], r["single_pass_layer_ms"]) for r in scaling_rows) * 1.12
    fig2, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.6, 4.2), dpi=160, sharey=True, constrained_layout=True)
    for ax, model_name in ((ax_l, "Qwen3.5-4B"), (ax_r, "Qwen3.5-9B")):
        sub = [r for r in scaling_rows if r["model"] == model_name]
        ts = [r["tokens"] for r in sub]
        u_ms = [r["unfused_layer_ms"] for r in sub]
        s_ms = [r["single_pass_layer_ms"] for r in sub]
        ax.plot(ts, u_ms, marker="s", linewidth=2.0, color=colors.theme_red, label="Unfused 2-Pass")
        ax.plot(ts, s_ms, marker="o", linewidth=2.0, color=colors.theme_blue, label="Single-Pass Orthonormal")
        ax.set_title(f"{model_name} (d={sub[0]['hidden_size']})")
        ax.set_xlabel("Batch / Sequence Tokens (T)")
        ax.set_ylim(0, y_max)
        ax.set_xlim(left=0)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax_l.set_ylabel("Per-Layer Latency (ms)")
    fig2.suptitle("Per-Layer Steering + RMSNorm Scaling vs. Token Count (K=4, 1-Thread CPU FP32)", fontsize=11)
    if HAS_QUALIA:
        qualia.style(fig2)

    fig2_svg = out_dir / "q4steer_ops_token_scaling.svg"
    fig2_png = out_dir / "q4steer_ops_token_scaling.png"
    if HAS_QUALIA:
        qualia.save_figure(fig2, str(fig2_svg))
    else:
        fig2.savefig(str(fig2_svg), bbox_inches="tight")
    fig2.savefig(fig2_png, dpi=160, bbox_inches="tight")
    plt.close(fig2)

    return fig1_svg, fig2_svg


async def main() -> None:
    print("=== Step 1: Running Strict Correctness Gate ===")
    gate = run_correctness_gate()
    assert gate["all_passed"], f"Correctness gate FAILED: {json.dumps(gate, indent=2)}"
    max_fp32_err = max(c["norm_max_err"] for c in gate["checks"] if c.get("dtype") == "fp32")
    max_fp16_err = max(c["norm_max_err"] for c in gate["checks"] if c.get("dtype") == "fp16")
    print(f"Correctness gate PASSED across all 6 architectures + multimodal patching + controller.")
    print(f"  Max FP32 norm error: {max_fp32_err:.2e} | Max FP16 norm error: {max_fp16_err:.2e}")

    print("\n=== Step 2: Running Warm Steady-State Benchmarks (5 trials each) ===")
    arch_rows, scaling_rows = run_benchmarks()
    all_rows = arch_rows + scaling_rows

    out_dir = REPO_ROOT / "results" / "q4steer_ops"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "bench_q4steer_ops_cpu.json"
    summary_path.write_text(
        json.dumps({"correctness_gate": gate, "arch_rows": arch_rows, "scaling_rows": scaling_rows}, indent=2),
        encoding="utf-8",
    )

    if HAS_QUALIA:
        # Persist verified rows to Qualia runtime table
        tbl = qualia.table(
            "q4steer-ops-benchmark",
            title="Fused vs unfused steering RMSNorm across 2026 local models",
            replace_own=True,
        )
        row_ids = [f"{r['benchmark_type']}:{r['model']}:{r['regime']}" for r in all_rows]
        receipt = await tbl.write(all_rows, row_ids=row_ids)
        await tbl.flush()
        print(f"Recorded {len(all_rows)} verified benchmark rows -> table_id={receipt.get('table_id')}")

        # Record headline correctness errors as runtime evidence
        r_fp32 = await qualia.add_evidence(
            "max_fp32_err", description="Maximum FP32 norm error across all 6 2025-2026 model architectures"
        )
        r_fp16 = await qualia.add_evidence(
            "max_fp16_err", description="Maximum FP16 norm error across all 6 2025-2026 model architectures"
        )
        print(f"Recorded correctness evidence: fp32={r_fp32.get('claim_id')}, fp16={r_fp16.get('claim_id')}")
    else:
        print("Qualia runtime not installed; skipped runtime table/evidence persistence (JSON + figures still written).")

    fig1_svg, fig2_svg = make_plots(arch_rows, scaling_rows, out_dir / "figures")
    print(f"Saved figures: {fig1_svg}, {fig2_svg}")

    print("\n=== Architecture Sweep Summary (Prefill T=256, K=4, Full Model) ===")
    for r in arch_rows:
        if r["regime"] == "prefill_T256":
            print(
                f"  {r['model']:<20} (d={r['hidden_size']}, L={r['num_layers']}): "
                f"unfused={r['full_model_unfused_ms']:6.2f} ms -> single-pass={r['full_model_single_pass_ms']:6.2f} ms "
                f"({r['speedup_x']:.2f}x)"
            )


if __name__ == "__main__":
    asyncio.run(main())
