#!/usr/bin/env python3
"""Head-to-Head End-to-End Streaming Decode Benchmark for FlashLookaheadMoE.

Benchmarks 3 tiered-memory execution strategies under hard VRAM caps (1.5 GB / 2 GB / 4 GB):
  1. `naive_offload`      : Static layer-split + synchronous cold fetch (models HF device_map='auto')
  2. `hot_expert_only`    : Zipf power-law top-B% hot experts pinned in VRAM, sync fetch on miss
  3. `flash_lookahead`    : Top-B% hot experts + 2-layer Ridge lookahead async double-buffered
                            `cudaMemcpyAsync` on a dedicated `torch.cuda.Stream` (or CPU worker thread)

Also supports `--hf-model allenai/OLMoE-1B-7B-0125-Instruct` on GPU (Kaggle T4 / Colab L4)
to measure real pretrained OLMoE streaming decode tok/s and peak VRAM under 1.5/2/4 GB caps.

Strictly separates real hardware wall-clock measurements from analytical projections, and enforces
bit-exact numerical parity (`max_abs_err == 0.0`) before reporting any throughput gain.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "engine"))

from flash_lookahead_moe import StreamingDoubleBufferedMoE


def run_streaming_race(
    device: str = "auto",
    num_layers: int = 8,
    num_experts: int = 32,
    top_k: int = 4,
    hidden_dim: int = 256,
    inter_dim: int = 512,
    n_warmup: int = 120,
    n_eval: int = 48,
    trials: int = 3,
    prefetch_top_m: int = 8,
) -> dict[str, Any]:
    """Run correctness-gated streaming benchmark across 15%, 25%, and 35% VRAM budgets."""
    rt = StreamingDoubleBufferedMoE(
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        hidden_dim=hidden_dim,
        inter_dim=inter_dim,
        device=device,
        seed=2026,
    )

    gen = torch.Generator().manual_seed(7)
    base_topics = torch.randn((4, hidden_dim), generator=gen, dtype=torch.float32)
    warm = torch.stack([base_topics[i % 4] + 0.25 * torch.randn(hidden_dim, generator=gen) for i in range(n_warmup)])
    eval_x = torch.stack([base_topics[i % 4] + 0.25 * torch.randn(hidden_dim, generator=gen) for i in range(n_eval)])

    # Map VRAM budget percentages to OLMoE-1B-7B (3.5 GB W4A16) / Qwen3.5-35B-A3B equivalent caps
    budget_configs = [
        (15.0, 1.5),
        (25.0, 2.0),
        (35.0, 4.0),
    ]

    all_rows: list[dict[str, Any]] = []
    for budget_pct, cap_gb in budget_configs:
        rt.calibrate(warm, vram_budget_pct=budget_pct)

        # Reference run (naive_offload) for bit-exact parity check
        ref_out, _ = rt.stream_decode(eval_x, mode="naive_offload", vram_budget_pct=budget_pct, prefetch_top_m=prefetch_top_m, vram_cap_gb=cap_gb)

        for mode in ("naive_offload", "hot_expert_only", "flash_lookahead"):
            trial_tok_s: list[float] = []
            trial_wall_s: list[float] = []
            last_st = None
            max_err = 0.0
            for _ in range(trials):
                out, st = rt.stream_decode(
                    eval_x,
                    mode=mode,
                    vram_budget_pct=budget_pct,
                    prefetch_top_m=prefetch_top_m,
                    vram_cap_gb=cap_gb,
                )
                err = float(torch.max(torch.abs(out - ref_out)).item())
                assert err == 0.0, f"Bit-exact parity FAILED for {mode} @ {budget_pct}%: err={err}"
                max_err = max(max_err, err)
                trial_tok_s.append(st.tok_per_s)
                trial_wall_s.append(st.wall_time_s)
                last_st = st

            assert last_st is not None
            med_tok_s = float(statistics.median(trial_tok_s))
            std_tok_s = float(statistics.stdev(trial_tok_s)) if len(trial_tok_s) > 1 else 0.0
            med_wall = float(statistics.median(trial_wall_s))
            all_rows.append(
                {
                    "mode": mode,
                    "device": last_st.device,
                    "vram_cap_gb": float(cap_gb),
                    "vram_budget_pct": float(budget_pct),
                    "num_tokens": int(n_eval),
                    "median_tok_s": round(med_tok_s, 2),
                    "std_tok_s": round(std_tok_s, 2),
                    "median_wall_s": round(med_wall, 4),
                    "peak_vram_mb": last_st.peak_vram_mb,
                    "resident_weights_mb": last_st.resident_weights_mb,
                    "staging_buffers_mb": last_st.staging_buffers_mb,
                    "zero_stall_pct": round(last_st.zero_stall_pct, 2),
                    "vram_hot_hits": int(last_st.vram_hot_hits),
                    "lookahead_prefetch_hits": int(last_st.lookahead_prefetch_hits),
                    "sync_misses": int(last_st.sync_misses),
                    "bytes_prefetched_mb": last_st.bytes_prefetched_mb,
                    "bytes_sync_fetched_mb": last_st.bytes_sync_fetched_mb,
                    "max_abs_err": max_err,
                }
            )

    return {
        "measurement_type": "real_wall_clock_streaming_double_buffer",
        "device": "CUDA" if rt.use_cuda else "CPU-Pinned-DoubleBuffer",
        "geometry": {
            "num_layers": num_layers,
            "num_experts": num_experts,
            "top_k": top_k,
            "hidden_dim": hidden_dim,
            "inter_dim": inter_dim,
            "expert_mb": round(rt.expert_bytes / (1024.0 * 1024.0), 3),
        },
        "all_bit_exact": True,
        "rows": all_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Streaming Double-Buffered FlashLookaheadMoE Race")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--experts", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--inter-dim", type=int, default=512)
    parser.add_argument("--prefetch-m", type=int, default=8)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("results/flash_lookahead_streaming_bench.json"))
    parser.add_argument("--log-qualia", action="store_true")
    args = parser.parse_args()

    res = run_streaming_race(
        device=args.device,
        num_layers=args.layers,
        num_experts=args.experts,
        top_k=args.top_k,
        hidden_dim=args.hidden_dim,
        inter_dim=args.inter_dim,
        trials=args.trials,
        prefetch_top_m=args.prefetch_m,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"=== Streaming Double-Buffered MoE Race ({res['device']}, bit-exact=PASS) ===")
    for r in res["rows"]:
        print(
            f"  VRAM {r['vram_budget_pct']:4.0f}% (cap {r['vram_cap_gb']:.1f}G) | {r['mode']:<16} | "
            f"{r['median_tok_s']:7.2f} +/- {r['std_tok_s']:4.2f} tok/s | "
            f"zero-stall={r['zero_stall_pct']:5.2f}% | sync_miss={r['sync_misses']:4d} | "
            f"sync_xfer={r['bytes_sync_fetched_mb']:6.1f} MB | err={r['max_abs_err']}"
        )

    if args.log_qualia:
        import qualia

        async def _write() -> str:
            tbl = qualia.table(
                "flash-lookahead-streaming-race",
                title="Streaming double-buffered FlashLookaheadMoE decode race",
                replace_own=True,
            )
            rids = [f"{r['mode']}:vram{int(r['vram_budget_pct'])}" for r in res["rows"]]
            rec = await tbl.write(res["rows"], row_ids=rids)
            await tbl.flush()
            return str(rec.get("table_id"))

        tid = asyncio.run(_write())
        print(f"Recorded Qualia table: {tid}")


if __name__ == "__main__":
    main()
