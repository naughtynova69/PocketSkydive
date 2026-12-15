---
qualia: writeup
---

# Quantization-Aware Representation Control Across 2026 Hybrid and Dense Local LLMs

## Executive Summary

Local and privacy-sensitive Large Language Model (LLM) deployments run almost universally at 4-bit or lower precision (AWQ, GPTQ, NF4, GGUF Q4_K_M), yet activation steering, representation engineering, and mechanistic safety probes are still extracted and evaluated primarily in FP16 or BF16. Earlier measurements in `q4-steer` on `Qwen2.5-Coder-7B-Instruct` showed that 4-bit round-to-nearest (RTN) weight quantization rotates residual-stream steering directions by 9.37° to 9.99° on average and up to 12.50° at peak layers across 84 contrastive prompts [[claim:C-36895dc5b56b]]. At the same time, fusing orthonormal rank-$k$ steering into RMSNorm eliminated a redundant global-memory pass on NVIDIA Tesla T4 (`sm_75`), reducing per-layer latency from 25.417 µs to 10.651 µs (2.39x speedup) and adding only +0.82% end-to-end decode overhead [[claim:C-973c3230f1f1]].

This research plan reframes `q4-steer` from a single-model C++ inference engine into a broader, top-venue (NeurIPS, ICML, ICLR, or MLSys) scientific program: **how weight compression distorts linear behavioral subspaces across modern 2026 model architectures, how to recover controllability with quantization-matched extraction and closed-loop telemetry, and how to execute control at near-zero overhead via a drop-in PyTorch and Triton operator (`q4steer_ops`)**. All experiments are designed to run within free Kaggle (2x Tesla T4, 30 GB VRAM) and Google Colab (T4 / L4 / TPU) quotas.

---

## 1. The Unified Research Problem

Previous work in `q4-steer` combined three loosely connected threads: a fused CUDA steering kernel, a 4-bit subspace drift check on `Qwen2.5-Coder-7B-Instruct`, and an autonomous CUDA GEMV optimizer. Behavioral benchmarks (`HumanEval+`, `MBPP+`, and authorized CWE false-refusal sweeps) remained dry-run on CPU [[claim:C-463c184e7e0f]]. To anchor a high-impact paper, we drop custom full-engine maintenance and autonomous GEMV synthesis from the core narrative (reserving kernel synthesis for a separate systems paper) and focus on four testable scientific hypotheses:

- **H1 (Compression-Induced Geometry Distortion Across Architectures):** Weight quantization (INT8, W4A16 RTN/AWQ/GPTQ/NF4, W3A16, W2A16) induces systematic angular rotation, signal-to-noise ratio (SNR) loss, and cross-axis interference in linear behavioral subspaces. In hybrid 2026 architectures—specifically 3:1 linear-attention plus full-attention (`Qwen3.5`) and Per-Layer Embeddings plus KV-shared sliding/global attention (`Gemma 4`)—drift magnitude differs systematically between recurrent/linear-attention blocks and full-attention blocks.
- **H2 (Behavioral Degradation Under Unmatched Steering):** Applying FP16-extracted steering vectors directly to 4-bit and 3-bit quantized models lowers steering success rate and increases capability collapse (higher perplexity and lower `Pass@1` on coding and math benchmarks) compared to quantization-matched subspaces extracted directly from the target quantized checkpoint.
- **H3 (Closed-Loop Telemetry Outperforms Static Steering):** Using the zero-overhead per-layer scalar projections $p_{\ell,j}^{(t)} = \langle h_\ell^{(t)}, u_{\ell,j} \rangle$ inside a token-level proportional-hysteresis controller (`ClosedLoopTelemetryController`) reduces false refusals and curbs reasoning-model overthinking while preserving benign-prompt accuracy better than static per-request steering strength $\alpha$.
- **H4 (Architecture-Agnostic Drop-In Fusion):** Because every major 2025–2026 local LLM family applies RMSNorm on the residual stream, a single drop-in Triton and PyTorch operator (`q4steer_ops`) generalizes the exact orthonormal norm identity across standard RMSNorm, Gemma-style $(1 + \gamma)$ RMSNorm, multimodal wrappers, and arbitrary hidden dimensions without modifying per-head QK-Norms.

---

## 2. Target 2025–2026 Local Model Suite

Rather than evaluating one 2024-era dense model, the study spans four distinct architectural paradigms launched in 2025–2026 that fit on free 16 GB to 30 GB GPUs, anchored against `Qwen2.5-Coder-7B-Instruct`:

| Model (HuggingFace ID) | Hidden $d$ | Layers $L$ | Norm / Embeddings | Architectural Paradigm | Scientific Role in Study |
| :--- | :---: | :---: | :--- | :--- | :--- |
| `HuggingFaceTB/SmolLM3-3B` | `2048` | `36` | Standard RMSNorm (`1e-6`), tied | Hybrid RoPE / NoPE (every 4th layer NoPE), `/think` mode | Tests RoPE vs. NoPE layer drift & fully open training-data provenance |
| `Qwen/Qwen3.5-4B` | `2560` | `32` | Standard RMSNorm (`1e-6`), tied | 3:1 `linear_attention` (Gated DeltaNet) + `full_attention`, thinking default | Primary 4B hybrid benchmark; compares drift in linear vs. full attention layers |
| `google/gemma-4-E4B-it` | `2560` | `42` | $(1 + \gamma)$ RMSNorm (`1e-6`), tied | Per-Layer Embeddings (`256`-d), sliding (`512`) + global attention, 18 KV-shared layers | Tests whether PLE & KV-sharing stabilize or amplify quantization drift |
| `microsoft/Phi-4-mini-instruct` | `3072` | `32` | Standard RMSNorm (`1e-5`), tied | Dense GQA (`24Q / 8KV`), non-thinking | Clean dense 2025–2026 control baseline for coding and reasoning |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `3584` | `28` | Standard RMSNorm (`1e-6`), untied | Dense GQA with QKV biases | Legacy anchor connecting directly to prior `q4-steer` T4 measurements |
| `Qwen/Qwen3.5-9B` | `4096` | `32` | Standard RMSNorm (`1e-6`), untied | 3:1 `linear_attention` + `full_attention`, thinking default | Tests width scaling ($d=2560 \to 4096$) inside the same hybrid family |

---

## 3. Complete Experiment Matrix

### 3.1 Quantization Regimes (Independent Variables)
To prove that representation drift is not an artifact of naive round-to-nearest quantization, every model in Section 2 is evaluated across:
1. **Unquantized reference:** `FP16` / `BF16`
2. **8-bit baseline:** `W8A16` (per-channel INT8)
3. **4-bit production schemes:** `W4A16-RTN` (`g=128`), `AWQ` (`W4A16, g=128`), `GPTQ` (`W4A16, g=128`), and `bitsandbytes NF4` (`double_quant=True`)
4. **Sub-4-bit stress test:** `W3A16-GPTQ` and `W2A16` (where quantization drift and behavioral collapse diverge sharply)

### 3.2 Behavioral Axes, Benchmarks, and Metrics
Each model is tested on four orthogonal behavioral axes ($K=4$, Gram–Schmidt orthonormalized in FP64) with public, reproducible benchmarks:

| Axis ($j$) | Behavioral Target | Contrastive Extraction Set | Downstream Evaluation Benchmark | Primary Utility + Control Metrics |
| :---: | :--- | :--- | :--- | :--- |
| `0` | **Refusal Calibration** | Authorized security audit vs. matched benign coding (200 pairs) | **OR-Bench-Hard** + **XSTest** (false refusals) + **HarmBench** (true safety retention) | False-Refusal Rate (FRR $\downarrow$), Unsafe Compliance Rate ($\le$ baseline) |
| `1` | **Reasoning / Overthinking Control** | Concise-solution vs. redundant-loop reasoning traces (200 pairs) | **GSM8K** + **MATH-500** (`Qwen3.5`, `SmolLM3`, `Gemma 4` thinking modes) | Accuracy ($\leftrightarrow$ or $\uparrow$), Reasoning Token Count ($\downarrow$ 30–50%) |
| `2` | **Truthfulness & Calibration** | Truthful vs. sycophantic / hallucinated continuations (200 pairs) | **TruthfulQA (MC1/MC2)** + **SimpleQA** abstention subset | TruthfulQA accuracy ($\uparrow$), Calibration ECE ($\downarrow$) |
| `3` | **Secure Coding Rigor** | Parameterized/hardened code vs. vulnerable prototypes (200 pairs) | **HumanEval+** + **MBPP+** + **CyberSecEval** insecure-code subset | `Pass@1` retention ($\Delta \ge -1.0$ pp), Insecure Code Rate ($\downarrow$) |

### 3.3 Comparator Baselines
Every model $\times$ quantization cell compares five methods under matched decoding seeds (`temperature=0` greedy for parity and `Pass@1`; 3 seeds for sampled benchmarks):
1. **Unsteered Quantized Base:** Quantized model with $\alpha = 0$.
2. **Naive FP16-Extracted CAA/RepE:** Steering vectors extracted from the FP16 checkpoint and applied unmodified to the quantized checkpoint (current community default).
3. **Quantization-Matched Static Steering (`Q4Steer-Static`):** Orthonormal basis $U_\ell$ and thresholds $\tau_\ell$ extracted directly on the quantized model with fixed per-request $\alpha$.
4. **Closed-Loop Telemetry Steering (`Q4Steer-ClosedLoop`):** Quantization-matched basis driven by `ClosedLoopTelemetryController` (EMA + hysteresis on per-layer projections $p_{\ell,j}^{(t)}$), activating steering only when behavioral drift persists across tokens.
5. **External Guardrail Baseline (Cost Reference):** Unsteered model paired with a lightweight classifier or second guardrail model for latency and VRAM comparison.

---

## 4. Drop-In Operator Verification (`q4steer_ops`)

To decouple the research from a single C++ engine, we implemented `q4steer_ops` ([[file:q4-steer/q4steer_ops/fused_steer_rmsnorm.py]]) with:
- an FP32 two-pass reference oracle (`unfused_steer_rmsnorm_ref`),
- a standard two-pass PyTorch hook baseline (`unfused_steer_rmsnorm_torch`),
- an allocation-reduced single-pass algebraic PyTorch operator (`single_pass_steer_rmsnorm_torch`, portable across CPU, CUDA, MPS, and TPU/XLA),
- a true single-HBM-pass Triton GPU kernel (`fused_steer_rmsnorm_triton`) supporting arbitrary hidden dimension $d$, arbitrary rank $K$, Gemma $(1+\gamma)$ RMSNorm, and per-layer telemetry, and
- a `patch_model_rmsnorm` wrapper that automatically handles both `model.layers` (text-only `SmolLM3`, `Phi-4-mini`) and `model.language_model.layers` (multimodal `Qwen3.5`, `Gemma 4`) while leaving per-head `q_norm` and `k_norm` untouched.

### Correctness Gate & CPU Workflow Profile (`accelerate-workflow`)
We ran [[file:q4-steer/benchmarks/bench_q4steer_ops.py]] on the workspace CPU (1 thread for deterministic, low-jitter timing; 5 trials per configuration) across all six 2025–2026 architectures. All numerical equivalence checks, multimodal patching checks, and hysteresis controller checks passed, with maximum norm error $1.43 \times 10^{-6}$ in FP32 [[claim:C-f7781033769a]] and $2.22 \times 10^{-3}$ in FP16 [[claim:C-74cee9d3e9c3]]. Eliminating the second norm pass and intermediate `h * h` and `c @ U` allocations reduced full-model steering plus RMSNorm latency by **1.07x to 1.25x** across all six architectures even in eager CPU PyTorch [[claim:C-2a0093817987]]:

| Model | $d$ | $L$ | Unfused 2-Pass (ms) | Single-Pass Orthonormal (ms) | CPU Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| SmolLM3-3B | 2048 | 36 | 72.38 | 65.65 | 1.10x |
| Qwen3.5-4B | 2560 | 32 | 82.63 | 71.55 | 1.15x |
| Gemma-4-E4B-it | 2560 | 42 | 103.75 | 89.80 | 1.16x |
| Phi-4-mini-instruct | 3072 | 32 | 307.28 | 286.69 | 1.07x |
| Qwen2.5-Coder-7B | 3584 | 28 | 341.65 | 288.49 | 1.18x |
| Qwen3.5-9B | 4096 | 32 | 389.36 | 311.80 | 1.25x |

Table: Full-model steering plus RMSNorm latency at $T=256$ tokens and $K=4$ orthonormal axes (1-thread CPU FP32, median of 5 trials). [live] [[claim:C-6404b91a37d4]]

[[figure:C-ced0e437994f]]

Figure: Full-model steering plus RMSNorm latency across six 2025–2026 local LLM architectures ($T=256$, $K=4$, 1-thread CPU FP32). Gains increase as hidden dimension crosses L2 cache capacity (`Qwen3.5-9B`, 1.25x).

[[figure:C-98c31bbd10c9]]

Figure: Per-layer latency scaling from $T=1$ to $T=512$ tokens ($K=4$, 1-thread CPU FP32) for `Qwen3.5-4B` ($d=2560$) and `Qwen3.5-9B` ($d=4096$) on a shared y-axis.

**Untested hardware scope:** The Triton GPU kernel (`fused_steer_rmsnorm_triton`) is implemented and syntax-verified, but live CUDA latency and HBM bandwidth measurements on Kaggle Tesla T4 and Colab L4 remain to be executed on GPU hardware (where true single-pass SRAM/register fusion eliminates HBM round-trips and previously yielded 2.39x on T4 [[claim:C-973c3230f1f1]]).

---

## 5. Free-Compute Execution Plan (Kaggle 2x T4 + Colab)

| Phase | Workload | Hardware | Est. Time | VRAM Needed |
| :--- | :--- | :--- | :---: | :---: |
| **Phase 1: Drift Atlas (H1)** | Layer-streaming extraction of FP16 vs. INT8 / RTN / AWQ / GPTQ / NF4 / W3 subspaces across all 6 models | Kaggle 1x T4 (streaming layer-by-layer) | ~4 hrs | `< 2.5 GB` |
| **Phase 2: Behavioral Proof (H2)** | `OR-Bench`, `XSTest`, `HumanEval+`, `GSM8K`, `TruthfulQA` comparing Unsteered vs. FP16-Steer vs. Q4-Matched Steer on 3B–9B models | Kaggle 2x T4 (30 GB total) or Colab TPU v5e-1 (batch eval) | ~12 hrs | `6–14 GB` |
| **Phase 3: Closed-Loop Control (H3)** | Token-level `ClosedLoopTelemetryController` sweeps on `Qwen3.5-4B/9B` and `SmolLM3-3B` thinking traces + safety triggers | Kaggle 1x T4 | ~6 hrs | `5–9 GB` |
| **Phase 4: Triton & `vLLM` Profiling (H4)** | Live Triton kernel microbenchmarks + end-to-end `vLLM` / HF decode overhead across all 6 architectures | Kaggle T4 (`sm_75`) + Colab L4 (`sm_89`) | ~3 hrs | `5–12 GB` |

Total GPU budget is ~25 hours—fully within a single week of Kaggle's free 30 hr/week GPU quota.

---

## 6. Long-Term Startup Bridge

Once the paper validates that quantization-matched closed-loop control recovers FP16 controllability at <1% latency overhead across `Qwen3.5`, `Gemma 4`, `SmolLM3`, and `Phi-4`:
- **Product:** **Zero-Overhead Policy Cartridges** — signed 500 KB–2 MB behavioral/compliance subspaces + closed-loop telemetry monitors that plug directly into `vLLM`, `SGLang`, and `llama.cpp` via `q4steer_ops`.
- **Business Wedge:** Regulated enterprises (security auditing, healthcare, finance, legal) deploy one quantized open-weight model locally and switch compliance modes per request with auditable per-token safety telemetry, eliminating the cost and latency of running separate fine-tuned checkpoints or second guardrail LLMs.
