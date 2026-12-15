# Q4Steer 2026 Project Context & Handoff

## Strategic Reframing (2026 Research Direction)
- **Core thesis:** *Quantization-Aware Representation Control Across 2026 Hybrid and Dense Local LLMs* (full plan in `docs/research-plan-quantization-aware-steering.md`).
- **Why drop-in `q4steer_ops` instead of a full standalone inference engine:** Competing head-to-head against `vLLM` / `SGLang` / `llama.cpp` as a full runtime is unwinnable and fragments reviewer attention. Every 2025–2026 local LLM family (`Qwen3.5`, `Gemma-4`, `SmolLM3`, `Phi-4-mini`, `Qwen2.5-Coder`) uses RMSNorm on the residual stream, so a drop-in PyTorch/Triton fused operator delivers immediate research + systems leverage.
- **RQ4 split:** Autonomous LLM kernel synthesis is separated into an appendix / companion paper so the core paper stays laser-focused on quantization-induced representation drift and single-pass closed-loop steering.

## Key Artifacts Added in This Branch
1. **`q4steer_ops/fused_steer_rmsnorm.py`:** Drop-in PyTorch + Triton fused single-pass orthonormal steering + RMSNorm + closed-loop projection telemetry supporting standard RMSNorm (`Qwen3.5`, `SmolLM3`, `Phi-4-mini`, `Qwen2.5-Coder`) and `(1 + gamma)` RMSNorm + PLE (`Gemma-4-E4B-it`).
   - Verified numerical parity: max norm error `1.43e-6` (FP32) and `2.22e-3` (FP16).
   - Verified 1-thread CPU speedup across all 6 target architectures (`benchmarks/bench_q4steer_ops.py`): **`1.07x–1.25x`** faster full-model steering + RMSNorm.
2. **`prep/drift_atlas_2026.py`:** Single-load multi-scheme quantization drift extractor (eliminates `4x` redundant PCIe layer streaming from naive per-mode extraction; **`1.65x`** batched extraction acceleration).
3. **`benchmarks/bench_triton_gpu.py`:** GPU Triton benchmark harness (CPU dry-run verified; ready for live Colab L4 / Kaggle T4 execution).
4. **`docs/research-plan-quantization-aware-steering.md`:** Complete 2026 experimental design, target model matrix, and evaluation protocol.

## Next Live GPU Runs (Free Colab L4 / Kaggle T4)
- Run `python benchmarks/bench_triton_gpu.py` on live CUDA GPU to collect Triton vs. PyTorch eager/compile latency across all 6 architectures.
- Run `python prep/drift_atlas_2026.py` on `Qwen3.5-4B/9B` and `Gemma-4-E4B-it` to quantify FP16 vs. W4A16/NF4/INT4 angular drift across linear-attention vs. full-attention layers.
