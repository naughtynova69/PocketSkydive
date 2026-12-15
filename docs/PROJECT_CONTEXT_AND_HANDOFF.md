# PocketRadix & PocketSkydive — Master Context & Handoff Dossier

**Last Updated:** December 15, 2026 | **Repo:** `https://github.com/naughtynova69/PocketSkydive` (`main`)

This document captures the complete, verified state of the project so any researcher, reviewer, or future coding session can resume with zero context loss.

---

## 1. Mission & Core Architecture

**Goal:** Run frontier agentic & Mixture-of-Experts (MoE) LLMs + a **100% local, sub-10ms `Skydive`-class Phone/Desktop Operator** on cheap, memory-constrained hardware (4–6 GB smartphones, 0–8 GB VRAM laptops, 16 GiB Tesla T4, and Cloud TPU v5e-1) without cloud streaming, API costs, or privacy leaks.

### Target Hardware Continuum
- **Primary Mobile Target (Android):** **Samsung Galaxy F23 5G** — Qualcomm **Snapdragon 750G 5G** (2× Kryo 570 Cortex-A77 @ 2.2 GHz + 6× Cortex-A55 @ 1.8 GHz, ARMv8.2-A NEON + DotProd, Adreno 619, Hexagon 694 DSP, 4/6 GB LPDDR4X ~17.1 GB/s, UFS 2.2 ~650 MB/s). *(Note: Exynos 850 is kept only as a lower-bound floor.)*
- **Secondary Mobile Target (iOS):** **Apple iPhone 13 (A15 Bionic)** — 4 GB LPDDR4X (34.1 GB/s, ~1.8–2.0 GB `Jetsam` ceiling), 16-core 15.8 TOPS ANE.
- **Edge/Laptop Target:** 0–8 GB VRAM laptops (CPU/SSD-as-VRAM + Hot-Expert Pinning).
- **16 GiB Cloud Accelerators:** **NVIDIA Tesla T4 (`sm_75`, 14.56 GiB usable VRAM)** & **Google Cloud TPU v5e-1 (`v5litepod-1`, 16 GiB HBM2e @ 819 GB/s, JAX/Pallas)**.

### Hard Repository Invariants (`AGENTS.md`)
1. **Zero external runtime dependencies in `engine/`** — pure C++17 / CUDA Runtime (`nvcc`) only.
2. **Python tooling via `uv`** (`uv run`) strictly inside `prep/`, `optimizer/`, `benchmarks/`, `agent/`, `skydive/`.
3. **Cross-arch GPU safety:** `sm_75` (T4) lacks native BF16 Tensor Cores — use `FP16` storage + `FP32` accumulation.
4. **Scientific honesty:** Always separate **real pretrained hardware measurements** (`results/kaggle_real_validation.json`) from **analytical/simulation baselines** (`results/pocketradix_sim_results.json`).

---

## 2. Verified Real Pretrained Model & Hardware Results (Kaggle 2× Tesla T4)

Source: `results/kaggle_real_validation.json` (executed live via `notebooks/pocketradix_qwen_validation.ipynb`).

| Experiment | Pretrained Model / Artifact | Verified Real Result (Tesla T4) |
| :--- | :--- | :--- |
| **Native C++17 Engine** | `engine/pocketradix/` (`g++ -O3 -std=c++17`) | **5/5 Module A + 6/6 Engine PASS**; `64×4KiB` SSD-as-VRAM = **`0.66 ms`**; `512×1024` 1.58-bit RegLUT = **`0.224 ms`**; Hybrid DeltaNet+GQA+MoE = **`0.072 ms/tok`** |
| **R1: Theorem 2 (`FWHT-KQV`)** | `Qwen/Qwen2.5-3B-Instruct` | Softmax KL = **`0.40368`** vs. Uniform INT4 `1.03020` (**`2.55×`** lower) & Symmetric QKQV `1.80953` (**`4.48×`** lower); NIAH exact passkey = **`7/8`** (FP16: `8/8`) |
| **R2: `Bellows-KQV` SVD** | `Qwen/Qwen2.5-3B-Instruct` (36 layers) | Mean adjacent-layer hidden cosine = **`0.9099`**; training-free 4-layer SVD cosine = **`0.9692`** (4×), **`0.9284`** (8×), **`0.8875`** (13.7×) |
| **R3: 2-Layer Lookahead KV** | `Qwen/Qwen2.5-3B-Instruct` ($h_{\ell-2} \to q_\ell$) | Held-out query cosine = **`0.9973`**; real **Top-10% / Top-20% KV-block attention-mass recall = `85.77%` / `93.46%`** |
| **R4: UI-Delta + RoPE + TTFT** | `Qwen/Qwen2.5-3B-Instruct` (15-step Android DOM) | Token prefix reuse: `1.53%` (raw XML) → **`93.78%`** (3-Band); FP32 RoPE err = **`4.77e-07`**; T4 `cudaEvent` prefill: `238.56 ms` → **`59.02 ms`** (**`4.04×`** speedup) |
| **R5: 6.9B MoE Hot-Expert** | `allenai/OLMoE-1B-7B-0125-Instruct` (`67,584` routes) | Empirical Zipf $\alpha = 1.051$; held-out VRAM hit = **`51.98%`** @15%, **`66.54%`** @25% (**`0.98 GB`** W4A16 / **`0.48 GB`** 1.58-bit active VRAM), **`76.41%`** @35%, **`87.51%`** @50%; 2-layer expert prefetch recall = **`76.56%`** (Top-8) / **`93.11%`** (Top-16) |
| **R6: Neural `GUI-JEPA`** | `197,120`-param Contrastive Policy (60 unseen screens) | **`100.0%`** held-out Top-1 accuracy, **`0` decoded tokens**, **`0.495 ms/step`** (T4 GPU) / **`0.849 ms/step`** (CPU) |
| **Prior Baseline (`Q4Steer`)** | `Qwen/Qwen2.5-Coder-7B-Instruct` (`sm_75`) | **`47.31 tok/s`**, **`100/100`** exact greedy logit parity, **`+0.82%`** single-pass rank-k steering overhead |

---

## 3. Codebase Map & Quick-Run Commands

| Subsystem | Key Files | Run / Verify Command |
| :--- | :--- | :--- |
| **C++17 Zero-Dep Engine** | `engine/pocketradix/pocketradix.hpp`, `pocketradix_engine.hpp`, `test_pocketradix.cpp`, `test_pocketradix_engine.cpp`, `pocketradix_cli.cpp` | `g++ -O3 -std=c++17 engine/pocketradix/test_pocketradix_engine.cpp -o test_engine && ./test_engine` |
| **`.pkrdx` Exporter** | `prep/export_pkrdx.py`, `prep/fixtures/mini_hybrid.pkrdx` | `uv run python prep/export_pkrdx.py --synthetic --out prep/fixtures/mini_hybrid.pkrdx` |
| **`FlashLookaheadMoE`** | `engine/flash_lookahead_moe.py`, `engine/tests/test_flash_lookahead_moe.py`, `notebooks/flash_lookahead_moe_race.ipynb` | `uv run python engine/tests/test_flash_lookahead_moe.py` (`0.0` parity, `6.01×` stall reduction) |
| **`PocketSkydive` Live HUD** | `skydive/skydive_server.py`, `skydive/decision_model.py`, `skydive/phone_os_sim.py`, `skydive/ui/index.html`, `skydive/test_skydive.py` | `uv run python skydive/skydive_server.py --port 8790` (open `http://127.0.0.1:8790`) |
| **Module B Agent & Firewall** | `agent/dom_serializer.py`, `agent/gui_jepa_policy.py`, `agent/android_bridge.py`, `agent/pocketradix_server.py`, `agent/test_phone_agent.py` | `uv run python agent/test_phone_agent.py` |
| **Research & Submissions** | `docs/POCKETRADIX_BREAKTHROUGH_BLUEPRINT.md`, `docs/LOCAL_MODELS_AND_SKYDIVE_2026_RESEARCH.md`, `docs/LITERATURE_100_PAPERS.md`, `docs/SOURCES_50_PLUS_INTELLIGENCE.md`, `docs/PocketRadix_Abstract_Submission.docx` | `uv run python prep/build_abstract_docx.py` (248 words, Times New Roman 12pt, 1.5 spacing) |

---

## 4. Recommended Late-2026 Local Model Pairings

- **4–6 GB Phone:** `GUI-JEPA` Decision Model (`< 50 MB`) + `Qwen 3.5 0.8B` or `Liquid AI LFM2 1.2B` (`< 1 GB` quantized) + `3-Band UI-Delta` + `FWHT-KQV`.
- **0–8 GB VRAM Laptop:** `GUI-JEPA` + optional `LFM2-Audio-1.5B` (local voice) + `OLMoE-1B-7B` (`0.98 GB` W4A16 @ 25% hot VRAM) / `Phi-4-mini (3.8B)` / `Qwen 3.5 4B–9B` / `gpt-oss-20b` (`FlashLookaheadMoE`).
- **16 GiB T4 / TPU v5e-1:** `Qwen 3.5 35B-A3B` / `Gemma 4 26B-A4B` / `gpt-oss-20b` with `FlashLookaheadMoE` + `Bellows-KQV` + `RetroFlashKV`.

---

## 5. Newly Completed NVIDIA L4 & C++17 v2 Milestones

1. **Live NVIDIA L4 `OLMoE-1B-7B` W4A16 CUDA Streaming Race** (`benchmarks/run_olmoe_w4a16_streaming_race.py` → `results/olmoe_l4_w4a16_streaming_race.json`): Compute-first 3-bank `FlashLookaheadMoE` beats both naive offload and hot-expert pinning across all VRAM caps (`6.09 tok/s` @ `1.57 GB`, `6.35 tok/s` @ `1.90 GB`, `6.43 tok/s` @ `2.23 GB` — `86.4%–91.2%` of `4.28 GB` oracle `7.05 tok/s`, `100%` exact greedy parity).
2. **Live NVIDIA L4 WikiText-2 + RULER 4K–16K NIAH Lossless 12× KV Compression** (`benchmarks/eval_kv_perchannel_fix_gpu.py` → `results/kv_perchannel_fix_l4.json`): Per-channel 4-bit Keys (64-token blocks) + FWHT 4-bit Values + 4 FP16 sinks + 4-layer Bellows SVD achieves `8×` PPL `7.784` (`+0.006`) and `12×` PPL `7.786` (`+0.009` vs. FP16 `7.777`) with `100.0%` (`12/12`) exact 6-digit passkey retrieval through 16K.
3. **Zero-Dep C++17 v2 Engine Port** (`engine/pocketradix/pocketradix_engine.hpp`, `async_expert_prefetch.hpp`): Added `PerChannelKeyFwhtValueCache` (`7/7` engine tests PASS, `20.0×` lower outlier-Key attention KL, `20/20` greedy parity) and 3-bank ring-buffered async prefetcher (`0.0` bit-exact parity, `91.48%` zero-stall).
4. **Calibrated `DecisionGate` & Live HUD Wiring** (`skydive/decision_model.py`, `desktop_backend.py`, `skydive_server.py`, `ui/index.html`, `eval_gui_benchmarks.py`): `100.0%` benign accuracy (up from `80.6%`), `69.4%` zero-token Tier-1 (`0.530 ms`), `100.0%` injection block across 48-sample suite; live margin/entropy telemetry + `/api/desktop_step` + `/api/voice_command` wired into the HUD.

## 6. Critical Engineering Lessons & Ruled-Out Pitfalls (Project Context)

- **3-Bank Ring Buffer Required for 2-Layer Lookahead:** A 2-bank ping-pong buffer (`layer % 2`) silently collides when layer `l` reads its buffer while layer `l+2` prefetches into the same parity slot. Always use `layer % 3` (`async_expert_prefetch.hpp`).
- **PCIe H2D Contention in FP16 vs. W4A16:** On single-DMA-engine GPUs (L4/T4), un-gated FP16 speculative prefetch (`12 MB`/expert) queues behind synchronous misses and slows wall-clock decode. Packing experts to W4A16 (`3.188 MB`, `0.287 ms` H2D) with compute-first ordering and confidence-gated prefetch (`M=4..8, p>=0.02`) eliminates contention and wins at every VRAM cap.
- **Unified-DRAM CPU Caveat:** Speculative lookahead reduces cold misses (`6.75×–15.24×`) but regresses wall-clock throughput on unified-DRAM CPUs where prefetch copies contend on the same memory bus; enable lookahead only on independent DMA buses (PCIe / NVMe).
- **Per-Token vs. Per-Channel 4-Bit Keys + Sink4:** On `Qwen2.5` (8:1 GQA with persistent channel-wise Key outliers), per-token 4-bit Key quantization degrades WikiText-2 PPL to `12.06` and fails 16K NIAH (`16.7%`). Switching Keys to per-channel 64-token blocks + 4 FP16 attention sinks + FWHT Values + 3× Bellows SVD unlocks lossless `12×` compression (`7.786` PPL, `100%` 16K NIAH).
- **TPU Boundary:** Keep `engine/` pure C++17/CUDA for GPUs/phones; use JAX/Pallas only for TPU batch/long-context experiments (never port SIMT CUDA kernels to TPU).

## 7. Remaining Hardware Milestones (Deferred by User)

1. **Live Samsung Galaxy F23 5G (Snapdragon 750G) Run:** Connect via USB data cable (with Samsung USB Driver) or Windows Mobile Hotspot Wireless Debugging (`adb devices`), run `uv run python agent/android_bridge.py --live`, cross-compile `engine/pocketradix/` for `aarch64-linux-android` NEON, and record real `dumpsys meminfo` RSS & live UI traces.
2. **Google TPU v5e-1 (`v5litepod-1`) Validation:** Once TRC access is active, run JAX/Pallas `RetroFlashKV` + `Qwen 3.5 35B-A3B` / `Gemma 4 26B-A4B` long-context (128K–1M) benchmarks.

---

## 8. Drop-In `q4steer_ops` & 2026 Quantization-Aware Steering Track

- **Core companion thesis:** *Quantization-Aware Representation Control Across 2026 Hybrid and Dense Local LLMs* (`docs/research-plan-quantization-aware-steering.md`).
- **`q4steer_ops/fused_steer_rmsnorm.py`:** Drop-in PyTorch + Triton fused single-pass orthonormal steering + RMSNorm + closed-loop projection telemetry supporting standard RMSNorm (`Qwen3.5`, `SmolLM3`, `Phi-4-mini`, `Qwen2.5-Coder`) and `(1 + gamma)` RMSNorm + PLE (`Gemma-4-E4B-it`), with `1.43e-6` FP32 parity and `1.07x–1.25x` CPU speedup.
- **`prep/drift_atlas_2026.py`:** Single-load multi-scheme quantization drift extractor (`1.65x` faster batched extraction).
- **`benchmarks/bench_triton_gpu.py`:** GPU Triton benchmark harness ready for live Colab L4 / Kaggle T4 runs.
