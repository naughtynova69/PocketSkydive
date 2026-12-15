"""
Automated verification & head-to-head parity test for PocketRadix FlashLookaheadMoE.
Verifies:
  1. Bit-exact numerical parity (max_abs_err == 0.0) across BaselineNaiveOffload,
     HotExpertOnly, and PocketRadixFlashLookahead under a 25% VRAM budget.
  2. Strictly higher zero-stall hit rate and lower PCIe transfer stall time for
     PocketRadixFlashLookahead vs. both baselines.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from flash_lookahead_moe import FlashLookaheadMoERuntime


def main() -> None:
    rng = np.random.default_rng(7)
    rt = FlashLookaheadMoERuntime(
        num_layers=6, num_experts=32, top_k=4, hidden_dim=32, inter_dim=64, seed=2026
    )

    # Generate correlated agentic token sequence (warmup=160, eval=80)
    base_topics = rng.normal(0.0, 1.0, size=(4, 32)).astype(np.float32)
    warm = np.stack([base_topics[i % 4] + 0.25 * rng.normal(size=32).astype(np.float32) for i in range(160)])
    eval_x = np.stack([base_topics[i % 4] + 0.25 * rng.normal(size=32).astype(np.float32) for i in range(80)])

    rt.calibrate(warm, vram_budget_pct=25.0)

    out_naive, st_naive = rt.forward_sequence(eval_x, mode="naive_offload", vram_budget_pct=25.0)
    out_hot, st_hot = rt.forward_sequence(eval_x, mode="hot_expert_only", vram_budget_pct=25.0)
    out_flash, st_flash = rt.forward_sequence(eval_x, mode="flash_lookahead", vram_budget_pct=25.0, prefetch_top_m=8)

    err_hot = float(np.max(np.abs(out_naive - out_hot)))
    err_flash = float(np.max(np.abs(out_naive - out_flash)))
    assert err_hot == 0.0, f"HotExpertOnly parity mismatch: {err_hot}"
    assert err_flash == 0.0, f"FlashLookahead parity mismatch: {err_flash}"

    assert st_hot.effective_zero_stall_pct > st_naive.effective_zero_stall_pct
    assert st_flash.effective_zero_stall_pct > st_hot.effective_zero_stall_pct
    assert st_flash.simulated_pcie_stall_ms < st_hot.simulated_pcie_stall_ms < st_naive.simulated_pcie_stall_ms

    stall_speedup = st_naive.simulated_pcie_stall_ms / max(st_flash.simulated_pcie_stall_ms, 1e-6)
    print(f"[PASS] Bit-exact parity: err_hot={err_hot}, err_flash={err_flash}")
    print(f"  1) BaselineNaiveOffload    : zero-stall={st_naive.effective_zero_stall_pct:5.2f}% | PCIe stall={st_naive.simulated_pcie_stall_ms:6.2f} ms")
    print(f"  2) HotExpertOnly (25% VRAM): zero-stall={st_hot.effective_zero_stall_pct:5.2f}% | PCIe stall={st_hot.simulated_pcie_stall_ms:6.2f} ms")
    print(f"  3) FlashLookaheadMoE (Ours): zero-stall={st_flash.effective_zero_stall_pct:5.2f}% (hot={st_flash.hot_vram_hit_pct:.1f}% + prefetch={st_flash.effective_zero_stall_pct - st_flash.hot_vram_hit_pct:.1f}%) | PCIe stall={st_flash.simulated_pcie_stall_ms:6.2f} ms ({stall_speedup:.2f}x stall reduction!)")
    print("ALL FLASH-LOOKAHEAD-MOE TESTS PASSED!")


if __name__ == "__main__":
    main()
