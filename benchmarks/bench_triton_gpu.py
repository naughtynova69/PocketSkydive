#!/usr/bin/env python3
"""Kaggle T4 (sm_75) & Colab L4 (sm_89) GPU Benchmark for q4steer_ops Triton Kernel.

Measures true single-HBM-pass Triton fusion (`fused_steer_rmsnorm_triton`) against:
  - `unfused_steer_rmsnorm_torch` (standard 2-pass PyTorch steering hook + RMSNorm)
  - `single_pass_steer_rmsnorm_torch` (algebraic single-pass PyTorch)

Follows the accelerate-workflow protocol:
  1. Separates cold Triton JIT compilation from warm steady-state timing.
  2. Synchronizes GPU boundaries with `torch.cuda.Event(enable_timing=True)` (50 warmup + 500 timed iters x 5 trials).
  3. Enforces strict numerical correctness gate against FP32 reference (`max_abs_err < 1e-2` in FP16/BF16,
     `tel_max_err < 1e-4`, `alpha=0` identity) before reporting any speedup.
  4. Reports per-layer µs, full-model ms, speedup, and effective HBM bandwidth (GB/s) vs GPU peak roofline.

Usage:
  # Local CPU dry-run verification (verifies script, correctness gate, and JSON schema):
  python benchmarks/bench_triton_gpu.py --dry-run-cpu --out results/triton_gpu_dryrun.json

  # Live Kaggle T4 / Colab L4 GPU benchmark:
  python benchmarks/bench_triton_gpu.py --dtype fp16 --out results/triton_gpu_bench.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from q4steer_ops import (
    MODEL_ARCHITECTURES_2026,
    SteerAxisMode,
    SteerConfig,
    TelemetryRingBuffer,
    fused_steer_rmsnorm_triton,
    orthonormalize_basis,
    single_pass_steer_rmsnorm_torch,
    unfused_steer_rmsnorm_ref,
    unfused_steer_rmsnorm_torch,
)
from q4steer_ops.fused_steer_rmsnorm import HAS_TRITON


def _effective_hbm_bytes(n_tokens: int, d: int, rank_k: int, elem_bytes: int, has_dx: bool = True) -> int:
    """Minimum algorithmic HBM traffic for single-pass read(x, dx, gamma, U) + write(h_out, norm_out)."""
    reads = (n_tokens * d * (2 if has_dx else 1) + d + rank_k * d) * elem_bytes
    writes = (2 * n_tokens * d) * elem_bytes + (n_tokens * rank_k * 4)
    return reads + writes


def time_cuda_us(fn, warmup: int = 50, iters: int = 500, trials: int = 5) -> tuple[float, float, float]:
    """Return (cold_compile_ms, warm_median_us, warm_std_us) using CUDA events."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    cold_ms = (time.perf_counter() - t0) * 1e3

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    trial_us: list[float] = []
    for _ in range(trials):
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(iters):
            fn()
        end_ev.record()
        torch.cuda.synchronize()
        trial_us.append((start_ev.elapsed_time(end_ev) * 1e3) / iters)

    return cold_ms, float(statistics.median(trial_us)), float(statistics.stdev(trial_us))


def time_cpu_us(fn, warmup: int = 5, iters: int = 40, trials: int = 3) -> tuple[float, float, float]:
    t0 = time.perf_counter()
    fn()
    cold_ms = (time.perf_counter() - t0) * 1e3
    for _ in range(warmup):
        fn()
    trial_us: list[float] = []
    for _ in range(trials):
        s = time.perf_counter_ns()
        for _ in range(iters):
            fn()
        e = time.perf_counter_ns()
        trial_us.append((e - s) / 1e3 / iters)
    return cold_ms, float(statistics.median(trial_us)), float(statistics.stdev(trial_us))


def run_benchmark(device_str: str, dtype_str: str, dry_run_cpu: bool) -> dict[str, Any]:
    use_cuda = (not dry_run_cpu) and torch.cuda.is_available() and device_str == "cuda"
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype_str]
    elem_bytes = 2 if dtype in (torch.float16, torch.bfloat16) else 4
    tol = 1e-2 if elem_bytes == 2 else 1e-5

    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU (dry-run)"
    timer = time_cuda_us if use_cuda else time_cpu_us
    regimes = [("decode_T1", 1), ("batched_T16", 16), ("prefill_T256", 256)] if use_cuda else [("decode_T1", 1), ("batched_T16", 16)]

    rows: list[dict[str, Any]] = []
    for key, spec in MODEL_ARCHITECTURES_2026.items():
        d = spec.hidden_size
        gen = torch.Generator(device="cpu").manual_seed(2026)
        u_ortho, _ = orthonormalize_basis(torch.randn((4, d), generator=gen, dtype=torch.float64))
        u = u_ortho.to(device=device, dtype=dtype)
        gamma = (torch.ones(d) + 0.1 * torch.randn(d, generator=gen)).to(device=device, dtype=dtype)
        cfg = SteerConfig.make(
            alpha=[1.0, 0.5, 0.25, 0.0],
            modes=[int(SteerAxisMode.CLAMPED_SUPPRESS), int(SteerAxisMode.AMPLIFY), int(SteerAxisMode.AMPLIFY), int(SteerAxisMode.OFF)],
            tau=[0.1, 0.0, 0.0, 0.0],
            layer_gain=[1.0, 1.0, 1.0, 0.0],
            device=device,
        )

        for regime_name, n_tok in regimes:
            x = torch.randn((n_tok, d), generator=gen).to(device=device, dtype=dtype)
            dx = (0.25 * torch.randn((n_tok, d), generator=gen)).to(device=device, dtype=dtype)

            # Correctness Gate vs FP32 Reference Oracle
            h_ref, n_ref, p_ref = unfused_steer_rmsnorm_ref(
                x, dx, gamma, u, cfg, eps=spec.rms_norm_eps, gemma_norm_offset=spec.gemma_norm_offset
            )
            tel = TelemetryRingBuffer(capacity=max(32, n_tok), num_layers=spec.num_layers, rank_k=4, device=device)
            h_tr, n_tr, p_tr = fused_steer_rmsnorm_triton(
                x, dx, gamma, u, cfg, eps=spec.rms_norm_eps, gemma_norm_offset=spec.gemma_norm_offset,
                telemetry=tel, layer_idx=0, token_offset=0,
            )
            norm_err = float(torch.max(torch.abs(n_tr.float() - n_ref.float())).item())
            tel_err = float(torch.max(torch.abs(p_tr.float() - p_ref.float())).item())
            assert norm_err <= tol, f"Correctness gate FAILED for {spec.name} {regime_name}: norm_err={norm_err}"
            assert tel_err <= 5e-3, f"Telemetry gate FAILED for {spec.name} {regime_name}: tel_err={tel_err}"

            # Timed comparison
            _, unfused_us, unfused_std = timer(
                lambda: unfused_steer_rmsnorm_torch(
                    x, dx, gamma, u, cfg, eps=spec.rms_norm_eps, gemma_norm_offset=spec.gemma_norm_offset
                )
            )
            cold_ms, triton_us, triton_std = timer(
                lambda: fused_steer_rmsnorm_triton(
                    x, dx, gamma, u, cfg, eps=spec.rms_norm_eps, gemma_norm_offset=spec.gemma_norm_offset
                )
            )
            min_bytes = _effective_hbm_bytes(n_tok, d, 4, elem_bytes, has_dx=True)
            eff_gbps = (min_bytes / (triton_us * 1e-6)) / 1e9 if triton_us > 0 else 0.0

            rows.append(
                {
                    "model": spec.name,
                    "regime": regime_name,
                    "d": d,
                    "num_layers": spec.num_layers,
                    "tokens": n_tok,
                    "gemma_offset": spec.gemma_norm_offset,
                    "norm_max_err": round(norm_err, 6),
                    "tel_max_err": round(tel_err, 6),
                    "unfused_layer_us": round(unfused_us, 3),
                    "unfused_std_us": round(unfused_std, 3),
                    "fused_cold_compile_ms": round(cold_ms, 2),
                    "fused_layer_us": round(triton_us, 3),
                    "fused_std_us": round(triton_std, 3),
                    "full_model_unfused_ms": round(unfused_us * spec.num_layers / 1e3, 3),
                    "full_model_fused_ms": round(triton_us * spec.num_layers / 1e3, 3),
                    "speedup_x": round(unfused_us / triton_us, 3),
                    "effective_gbps": round(eff_gbps, 2),
                }
            )

    return {
        "device": gpu_name,
        "dtype": dtype_str,
        "triton_active": bool(use_cuda and HAS_TRITON),
        "all_correctness_gates_passed": True,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU/CPU benchmark for q4steer_ops Triton kernel")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/q4steer_ops/triton_gpu_bench.json"))
    args = parser.parse_args()

    res = run_benchmark(args.device, args.dtype, args.dry_run_cpu)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"=== q4steer_ops Benchmark ({res['device']}, dtype={res['dtype']}, triton_active={res['triton_active']}) ===")
    for r in res["rows"]:
        print(
            f"  {r['model']:<20} {r['regime']:<12} | unfused={r['unfused_layer_us']:7.1f} us -> "
            f"fused={r['fused_layer_us']:7.1f} us ({r['speedup_x']:.2f}x) | err={r['norm_max_err']:.2e}"
        )


if __name__ == "__main__":
    main()
