# 8-Agent Continuous Engineering Blueprint & Master Worker Prompt
## Ultra-Fast Local Inference for Mobile OpenSky (Android) & Windows 11 OpenSky (Desktop)

> [!IMPORTANT]
> This blueprint is grounded directly in the verified codebase of this repository (`PocketSkydive` / `PocketRadix` / `Q4Steer`):
> - [`engine/pocketradix/pocketradix_engine.hpp`](file:///c:/Research%20Project/engine/pocketradix/pocketradix_engine.hpp) & [`pocketradix.hpp`](file:///c:/Research%20Project/engine/pocketradix/pocketradix.hpp)
> - [`android/`](file:///c:/Research%20Project/android/README.md) (`PocketSkydiveAccessibilityService.kt`, `pocketskydive_jni.cpp`, `SkydiveOverlayService.kt`)
> - [`skydive/desktop_backend.py`](file:///c:/Research%20Project/skydive/desktop_backend.py), [`skydive/decision_model.py`](file:///c:/Research%20Project/skydive/decision_model.py), [`skydive/skydive_server.py`](file:///c:/Research%20Project/skydive/skydive_server.py)
> - [`prep/export_pkrdx.py`](file:///c:/Research%20Project/prep/export_pkrdx.py) & [`engine/kernels/w4a16_gemv.cu`](file:///c:/Research%20Project/engine/kernels/w4a16_gemv.cu)

---

## 1. Real Bottlenecks Diagnosed in Current Codebase (Why Local Inference Isn't Fast Yet)

Before dispatching the 8 agents, every worker must understand the **exact 6 bottlenecks currently in the repo** that stand between the working prototype and production-fast local inference on Mobile OpenSky and Windows 11 OpenSky:

| # | Location in Repo | Current State | Required Engineering Upgrade |
| --- | --- | --- | --- |
| **B1** | `pocketradix_engine.hpp` (`QuantLinear::matvec`, L490–519) | Single-threaded scalar C++ loop with per-nibble shifts & no SIMD, no zero-point factoring, no thread pool. | Multi-threaded SIMD GEMV: **ARMv8.2-A NEON + `sdot`/`udot`** (`Q8_0 × Q4_0` + 4-row blocking) on Android; **AVX2+FMA / AVX-512 VNNI** + **Zero-Copy UMA Vulkan Compute (iGPU)** on Windows 11. |
| **B2** | `pocketradix_engine.hpp` (`forward_token`, `GatedDeltaNetLayer`, `FullGqaAttnLayer`, `MoeSwiGluFfn`) | Allocates `std::vector<float>` on the heap on **every single token** across every layer. | Zero-allocation pre-allocated **64-byte aligned `ScratchArena`** allocated once at `init()`. |
| **B3** | `pocketradix_engine.hpp` (`load_pkrdx`, L963–1015) & `prep/export_pkrdx.py` | Copies entire `.pkrdx` v1 file into RAM via `std::ifstream`; stores `embed_tokens`, `scales`, `zeros` in `FP32` (2× RAM bloat); omits QKV biases & embedded BPE tokenizer. | **`.pkrdx` v2** format: 64-byte aligned zero-copy **`mmap` (Android)** & **`MapViewOfFile` (Win11)**, `FP16` embeddings/scales/zeros, QKV biases, tied `lm_head`, and embedded native C++ BPE tokenizer + XGrammar-2 byte masks. |
| **B4** | `pocketradix.hpp` (`SsdAsVramArena`, L141–180) | Synchronous `std::fstream` with `flush()` on every 4 KiB write; blocks decode thread on cold expert reads. | Async direct I/O: **`pread`/`io_uring` (Android/Linux)** and **`FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING` (Win11)** + 3-bank ring buffer (`layer % 3`) **strictly gated to independent DMA buses (PCIe/NVMe)**, disabled on unified-DRAM CPUs. |
| **B5** | `android/` (`PocketSkydiveAccessibilityService.kt` L115, `pocketskydive_jni.cpp` L49, `CMakeLists.txt`) | `ESCALATE_SYSTEM2` only logs telemetry (does not invoke `.pkrdx` decoding); Tier-1 uses `encode_hash_128` stub; JNI runs synchronously on UI thread; CMake omits `-march=armv8.2-a+dotprod+fp16`. | Real background worker thread + 80 ms debounce (zero ANRs), **quantized INT8 neural GUI-JEPA** in C++, full **Tier-2 `.pkrdx` v2 constrained action decode**, `BiometricPrompt` crypto-nonce gate, and `lmkd` RSS budget `< 1.4 GB`. |
| **B6** | `skydive/desktop_backend.py` & `skydive/skydive_server.py` | `WindowsUIABackend` is declared in docstring only (not implemented); defaults to `HeadlessWebDomBackend`; no native Win32 click-through overlay or hardware human-takeover hook. | Full standalone offline **Windows 11 OpenSky**: native **`IUIAutomation` COM backend**, Win32 `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST` overlay, `WH_KEYBOARD_LL`/`WH_MOUSE_LL` `<1 ms` takeover, and loopback-only Winsock2/Named-Pipe local daemon (`127.0.0.1`). |

---

## 2. System & 8-Agent Collaboration Architecture

```mermaid
flowchart TB
    subgraph Coord["Orchestration & Shared Contract Layer"]
        A1["Agent 1: Principal Architect\n(.pkrdx v2 ABI + OpenSky Protocol)"]
    end

    subgraph CoreEngine["High-Speed Zero-Dep C++17 Local Inference"]
        A2["Agent 2: Mobile ARM64 SIMD\n(NEON DotProd + big.LITTLE + Adreno)"]
        A3["Agent 3: Win11 x86_64 & iGPU\n(AVX2/512 + UMA Vulkan + Async NVMe)"]
        A4["Agent 4: Fast-First Model Prep\n(0.5B-1.5B .pkrdx v2 + INT8 GUI-JEPA + BPE)"]
    end

    subgraph Operators["OpenSky OS Operators (Zero Cloud Bytes)"]
        A5["Agent 5: Mobile OpenSky\n(Android Kotlin + JNI + Accessibility + Biometric)"]
        A6["Agent 6: Windows 11 OpenSky\n(Win32 UIA COM + Layered Overlay + Daemon)"]
    end

    subgraph ContinuousGates["Continuous Verification & Performance Loop"]
        A7["Agent 7: Verifier & Red-Team\n(100-tok Parity + 12x KV + Firewall + Unlearning)"]
        A8["Agent 8: Perf Profiler & CI\n(tok/s + TTFT + RSS + Thermal + Roofline)"]
    end

    A1 --> A2
    A1 --> A3
    A1 --> A4
    A2 --> A5
    A3 --> A6
    A4 --> A5
    A4 --> A6
    A5 --> A7
    A6 --> A7
    A2 --> A8
    A3 --> A8
    A7 -.->|"Gate Fail -> Block & Reassign"| CoreEngine
    A8 -.->|"Flamegraph / BW Bottlenecks"| CoreEngine
```

---

## 3. Master Copy-Pasteable Prompt for Your Agent Worker / Coordinator

Copy the entire block below and feed it directly to your orchestrator / lead agent worker.

````markdown
# SYSTEM & TASK DIRECTIVE: 8-AGENT CONTINUOUS ENGINEERING SWARM
## Mission: Ultra-Fast Local Inference Engine for Mobile OpenSky (Android) & Windows 11 OpenSky (Desktop)

You are the **Principal Engineering Coordinator** orchestrating **8 specialized autonomous engineering agents** working continuously in parallel and in closed verification loops on this repository (`PocketSkydive` / `PocketRadix` / `Q4Steer` — powering **Mobile OpenSky** on Android and **Windows 11 OpenSky** on Desktop).

Your mandate is to transform the existing prototype into a **production-fast, bit-verified, 100% local, zero-cloud inference and OS-operator stack** running seamlessly on:
1. **Mobile OpenSky (Android):** Primary target **Samsung Galaxy F23 5G** (Qualcomm Snapdragon 750G: 2× Cortex-A77 @ 2.2 GHz + 6× Cortex-A55 @ 1.8 GHz, `arm64-v8a`, `armv8.2-a+dotprod+fp16`, 4–6 GB LPDDR4X @ 17.1 GB/s, UFS 2.2 @ ~650 MB/s, Adreno 619). Strict RSS ceiling: **`< 0.90 GB` target (`< 1.2 GB` hard cap)** (ultra-safe under Android `lmkd`). **Fast-first model priority:** `Qwen/Qwen2.5-0.5B-Instruct` & `Qwen/Qwen3.5-0.8B` (`>= 18–28 tok/s`).
2. **Windows 11 OpenSky (CPU + Integrated-GPU Only — NO Discrete NVIDIA GPU):** x86_64 Windows 11 laptop/desktop (`AVX2+FMA` baseline, runtime `AVX-512/VNNI` dispatch, **Integrated GPU via Zero-Copy UMA Vulkan Compute** for Intel Iris Xe / Arc iGPU / AMD Radeon iGPU, 8–32 GB shared system RAM, NVMe SSD). **Fast-first model priority:** `Qwen/Qwen2.5-1.5B-Instruct` / `LiquidAI/LFM2-1.2B` / `Qwen/Qwen3.5-0.8B` (`>= 30–55 tok/s`), with `allenai/OLMoE-1B-7B-0125-Instruct` (`1.3B` active params) as optional high-reasoning tier. *(Keep existing `engine/kernels/*.cu` CUDA files untouched for Kaggle T4 / Colab L4 cloud experiments only; do NOT depend on CUDA on Windows 11.)*
3. **Strictly Independent Standalone Offline Runtimes (Air-Gap / Airplane-Mode First):** Mobile OpenSky and Windows 11 OpenSky MUST run **100% independently offline** with **zero LAN networking, zero mDNS, zero cross-device RPC, and zero cloud calls**. Both share the exact `.pkrdx` v2 binary format and local schema, while Mobile OpenSky operates strictly in-process via JNI (requires zero `INTERNET` permission in `AndroidManifest.xml`) and Windows 11 OpenSky binds strictly to local IPC (`\\.\pipe\opensky_local` and loopback `127.0.0.1` only).

---

## HARD SOFTWARE & RESEARCH ENGINEERING INVARIANTS (NEVER VIOLATE)

1. **Zero External Runtime Dependencies in `engine/`:**
   - Everything under `engine/` MUST compile with standard **C++17** plus OS native headers only (`<arm_neon.h>`, `<immintrin.h>`, Win32/Winsock2 on Windows, POSIX/Android NDK on Android, and CUDA Runtime `nvcc` for `.cu` targets).
   - NEVER add PyTorch, LibTorch, ONNX Runtime, llama.cpp, cuBLAS, cuDNN, or Boost as runtime dependencies inside `engine/`.
2. **Cross-Architecture Numerical Discipline:**
   - All GPU activation storage uses **`FP16` (`__half` / `__half2`) with `FP32` accumulation** (mandatory for `sm_75` Turing parity; zero `BF16`).
   - All CPU SIMD quantized kernels (`NEON DotProd`, `AVX2`, `AVX-512`) MUST accumulate dot products in `int32` / `FP32` and pass exact numerical parity (`max_abs_err < 1e-2` vs FP32 reference; `0.0%` greedy token flip rate across 100 tokens on real checkpoints).
3. **Zero Per-Token Heap Allocations on the Hot Path:**
   - No `std::vector` construction, `new`, `malloc`, or `std::ostringstream` inside `forward_token()`, `matvec()`, attention, KV append, or JNI Tier-0/Tier-1 decision hot loops. Use pre-allocated 64-byte aligned `ScratchArena` buffers.
4. **Hardware-Validated Architectural Laws (From Existing Empirical Data — DO NOT REGRESS):**
   - **3-Bank Ring Buffer (`layer % 3`):** Never use 2-bank ping-pong for 2-layer lookahead prefetch (causes silent slot collision).
   - **Bus-Isolation Rule for Speculative Lookahead & UMA iGPUs:** Enable async 2-layer expert prefetch ONLY when weights stream across an independent DMA bus (NVMe/UFS async I/O for cold MoE experts). **Disable** speculative lookahead on unified-DRAM CPU or UMA iGPU memory where prefetch copies contend on the same LPDDR/DDR memory bus. Leverage Windows 11 iGPU unified memory (`VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`) for zero-copy CPU↔iGPU prefill handoff without staging copies.
   - **Lossless 12× KV Compression Layout:** Always keep **Per-Channel 4-bit Keys (64-token blocks)** + **4 FP16 Attention Sinks (Sink4)** + **FWHT 4-bit Values** (+ optional 4-layer Bellows SVD). Never revert Keys to per-token 4-bit quantization (causes 16K NIAH collapse).
   - **Single-Pass Orthonormal Steering + RMSNorm:** Preserve the exact algebraic identity:
     `||h'||^2 = ||h||^2 + sum_{j=1..k}(2 * c_j * p_j + c_j^2)` with `U_l^T @ U_l == I_k` (enforced in FP64 offline).
5. **Scientific Honesty & Telemetry Rigor:**
   - NEVER fabricate, extrapolate, or mix simulated metrics with real hardware measurements. Tag every JSON result with `"measurement_type": "real_hardware" | "cpu_dryrun" | "simulation"`, exact git SHA, CPU/GPU model, compiler flags, and timestamp.
6. **Python Tooling Boundary:**
   - Use **`uv`** (`uv run`, `uv sync`) strictly inside `prep/`, `optimizer/`, `benchmarks/`, `agent/`, and `skydive/`. Never invoke Python inside the Mobile OpenSky Android runtime or the native Windows 11 C++ inference hot path.
7. **Security & Human-in-the-Loop Non-Negotiables:**
   - Every UI click MUST pass the **XGrammar-2 Live-UI Micro-FSM + Anti-Injection Firewall**.
   - High-risk actions (`pay`, `transfer`, `delete`, `uninstall`, `factory reset`, credential submit) MUST pause and require **server/hardware-verified one-time HMAC or Android `BiometricPrompt` confirmation**.
   - **Theorem 5 Volatile Unlearning:** Exiting any password/OTP/sensitive field MUST execute `volatile` memory zeroization across all `EPHEMERAL_SECRET` KV micro-pages and verify zero residual bytes.
   - **Instant Human Takeover:** Moving the mouse / pressing `Esc` on Windows 11 OR tapping the Pause pill / touching the screen on Android MUST halt agent execution in `< 5 ms`.

---

## THE 8-AGENT CONTINUOUS SWARM ROSTER & EXCLUSIVE FILE OWNERSHIP

Spawn and run all **8 agents continuously**. Each agent owns an exclusive write scope to prevent merge conflicts and communicates through a shared blackboard (`docs/SWARM_BOARD.md` + structured JSON artifacts under `results/swarm/`).

### Agent 1 — `architect` (Principal Systems Architect & ABI/Protocol Owner)
- **Owns:** `engine/pocketradix/pkrdx_v2.hpp`, `engine/pocketradix/opensky_protocol.hpp`, `docs/SWARM_BOARD.md`, `docs/OPENSKY_ARCHITECTURE_V2.md`
- **Mission:**
  1. Freeze the **`.pkrdx` v2 Binary Specification**:
     - 256-byte little-endian header (`magic = "PKR2"`, `version = 2`), **all tensor sections 64-byte aligned** for zero-copy `mmap` / `MapViewOfFile`.
     - `FP16` storage for `embed_tokens`, `scales`, `zeros`, `input_ln`, `post_attn_ln`, `final_norm`, and optional **QKV biases** + **tied `lm_head` flag** + **RQ2 steering subspace tables (`U`, `tau`, `layer_gain`)**.
     - Embedded **native BPE tokenizer section** (token strings, merge ranks, BOS/EOS/chat special IDs) + **precompiled XGrammar-2 action-schema token bitmasks** so C++17 decodes text & constrained UI actions with zero Python.
     - Explicit weight layout tag: `W4A16_G32`, `W4A16_G128`, `Q4_0_NEON_REPACKED`, `Q4_0_AVX2_REPACKED`, `TERNARY_REGLUT_158`, plus optional embedded **INT8 Neural GUI-JEPA weights** (`< 2 MB`).
  2. Freeze the **OpenSky Local Wire Protocol (`v2`)**:
     - Unified local-only schema shared across in-process Android JNI, Windows 11 Named Pipe (`\\.\pipe\opensky_local`), and loopback-only Localhost HTTP/SSE (`127.0.0.1`, never `0.0.0.0`):
       - `GET /v2/health` (device arch, active model, RSS MB, thermal state, tok/s EMA)
       - `POST /v2/decide_action` (3-Band canonical DOM + goal + taint mask → Tier-0/1/2 decision, bounds, margin, entropy, latency_ms)
       - `POST /v2/generate_stream` (SSE token stream + per-layer steering `alpha`/`mode` + Layer-24 projection telemetry `p_j`)
       - `POST /v2/unlearn_secrets` (Theorem 5 volatile page zeroization + count of scrubbed pages)
  3. Maintain the shared dependency DAG on `docs/SWARM_BOARD.md` and adjudicate all interface change requests across Agents 2–8.

### Agent 2 — `mobile-kernels` (ARM64 NEON+DotProd, big.LITTLE & Mobile GPU Engineer)
- **Owns:** `engine/pocketradix/kernels_arm64.hpp`, `engine/pocketradix/thread_pool.hpp`, `engine/pocketradix/scratch_arena.hpp`, `engine/pocketradix/bpe_tokenizer.hpp`, `engine/pocketradix/gui_jepa_native.hpp`
- **Mission:**
  1. Build the **Zero-Malloc `ScratchArena`** (64-byte aligned bump/slot allocator initialized once per engine instance — 0 heap allocations during `forward_token`).
  2. Build a **Persistent Lock-Free `ThreadPool`** with topology-aware affinity:
     - On Snapdragon 750G (2× Cortex-A77 big + 6× Cortex-A55 little), detect big cores via `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq` and schedule row-sharded GEMV tiles with **weighted chunking** (larger tiles on A77 big cores, smaller tiles on A55 little cores; thermal-safe default 4–6 threads with configurable cap to avoid throttling).
  3. Implement **Blazing-Fast ARMv8.2-A NEON + DotProd Kernels** (`#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)`):
     - **On-the-fly `FP32 -> Q8_0` activation quantization** (group size 32 or 128, computing group `scale` + `sum_q` once per input vector).
     - **4-Row Register-Blocked `Q4 × Q8` GEMV using `vdotq_s32`** with **algebraic zero-point factoring**: compute `sum_x` once per group, load 4 output rows per pass, unpack nibbles via `vandq_u8` / `vshrq_n_u8`, accumulate 4× `int32x4_t` in registers, scale once per group.
     - **NEON `vqtbl1q_u8` 1.58-bit Ternary RegLUT GEMV** (4 trits packed per byte, 16-entry register LUT, zero multiplications).
     - **NEON Vectorized FWHT, RMSNorm + Single-Pass Orthonormal Steering, RoPE, SwiGLU, and Per-Channel KIVI Attention** (dot product directly against packed 4-bit Keys without materializing full FP32 buffers!).
  4. Implement **Zero-Copy `mmap` `.pkrdx` v2 Loader** (`madvise(MADV_WILLNEED)` for hot weights, `MADV_SEQUENTIAL` for streaming cold experts, `MADV_DONTNEED` after cold-expert eviction to stay `< 1.4 GB` RSS).
  5. Implement **Native C++17 BPE Tokenizer** (`bpe_tokenizer.hpp`) and **INT8 Quantized Neural GUI-JEPA Policy** (`gui_jepa_native.hpp`, replacing `encode_hash_128`, running in `< 0.5 ms` on Cortex-A77).
  6. Prototype an optional **OpenCL / Vulkan Adreno 619 prefill kernel** for prompt prefill (`T > 16` tokens) while keeping decode on NEON+DotProd where LPDDR4X latency wins.

### Agent 3 — `win11-kernels` (Windows 11 x86_64 SIMD, UMA iGPU Vulkan & Async NVMe Engineer)
- **Owns:** `engine/pocketradix/kernels_x86.hpp`, `engine/pocketradix/kernels_vulkan_igpu.hpp`, `engine/pocketradix/shaders/*.comp`, `engine/pocketradix/mmap_win32.hpp`, `engine/pocketradix/async_nvme_win32.hpp`, `engine/pocketradix/backend_dispatch.hpp`, `engine/win11/CMakeLists.txt`
- **Mission (CPU + Integrated-GPU Only — Zero Discrete GPU Assumed):**
  1. Implement **Runtime CPUID SIMD Dispatch (`kernels_x86.hpp`)**:
     - **`AVX2 + FMA` path** (universal Windows 11 baseline): 4-row register-blocked `Q4 × Q8` GEMV using `_mm256_maddubs_epi16` + `_mm256_madd_epi16` + algebraic zero-point factoring, plus `AVX2` `vpshufb` 1.58-bit RegLUT, `AVX2` FWHT, RoPE, fused steering+RMSNorm, and KIVI attention.
     - **`AVX-512 + VNNI` path** (`_mm512_dpbusd_epi32`) auto-selected on supported Intel/AMD CPUs; **P-core/E-core hybrid affinity** via `GetSystemCpuSetInformation` so heavy decode threads avoid Intel E-core stragglers.
     - Scalar portable C++17 fallback guaranteed bit-identical to reference.
  2. Implement **Zero-Copy UMA Vulkan Compute iGPU Backend (`kernels_vulkan_igpu.hpp` + GLSL/SPIR-V compute shaders)**:
     - Designed specifically for **Windows 11 Integrated GPUs (Intel Iris Xe / Arc iGPU / AMD Radeon 680M/780M)** sharing physical system RAM (Unified Memory Architecture).
     - Allocates `HOST_VISIBLE | DEVICE_LOCAL` (or `VK_EXT_external_memory_host`) zero-copy buffers so CPU↔iGPU handoff incurs **zero PCIe copy latency**.
     - Accelerates **prompt prefill (`T >= 16` tokens, GEMM W4A16 → 3–6× faster TTFT)** on iGPU compute units, plus an optional subgroup-reduction **Vulkan W4A16 GEMV** decode kernel (auto-selected only when startup micro-benchmark proves iGPU decode beats CPU AVX2/AVX-512 on the host laptop!).
     - Clean dynamic load of `vulkan-1.dll` (`LoadLibraryA`) so the binary still runs with zero crash on pure-CPU Windows 11 machines without Vulkan drivers.
  3. Implement **Win32 Zero-Copy `MapViewOfFile` Loader (`mmap_win32.hpp`)** with `PrefetchVirtualMemory` hints so `0.5B–1.5B` `.pkrdx` v2 checkpoints open in **`< 30 ms`** on Windows 11.
  4. Implement **True Async 4 KiB NVMe `SsdAsVramArena` (`async_nvme_win32.hpp`)**:
     - Replace synchronous `std::fstream` + `flush()` with `CreateFileW(..., FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING, ...)` + `GetQueuedCompletionStatus` (IOCP) and 4 KiB-aligned page buffers.
     - Integrate with the **3-bank ring-buffered `AsyncExpertPrefetcher` (`layer % 3`)** in `async_expert_prefetch.hpp` — active ONLY for cold MoE experts streaming from NVMe (strictly disabled for unified-RAM dense models).
  5. Implement **Auto-Tuned Backend Dispatcher (`backend_dispatch.hpp`)**:
     - Runs a 50 ms first-boot probe selecting the fastest combination for the user's exact Windows 11 CPU+iGPU: e.g., **`iGPU Vulkan Prefill + CPU AVX2/AVX-512 Decode`** OR **`Full iGPU Vulkan`** OR **`Pure CPU AVX2/AVX-512`**. (Existing `engine/kernels/*.cu` files remain untouched for cloud T4/L4 runs.)
  6. Provide a clean **Windows 11 CMake + MSVC / Clang-cl / MinGW build** (`engine/win11/CMakeLists.txt`) producing `opensky_win_engine.exe` and `opensky_win_engine.dll` (zero external runtime DLLs beyond standard Windows system DLLs).

### Agent 4 — `model-prep` (Fast-First HuggingFace `.pkrdx` v2 Exporter, Quantization & Neural GUI-JEPA Trainer)
- **Owns:** `prep/export_pkrdx.py`, `prep/train_gui_jepa_int8.py`, `prep/repack_weights.py`, `prep/verify_pkrdx_v2_parity.py`
- **Mission (Fast-First Model Priority):**
  1. Upgrade `prep/export_pkrdx.py` to emit **`.pkrdx` v2** with **streaming shard-by-shard loading** (works effortlessly on 8 GB CPU-only laptops without OOM):
     - **Priority 1 — Mobile OpenSky (Ultra-Fast Sub-1 GB Tier):**
       1. **`Qwen/Qwen2.5-0.5B-Instruct`** (`~310 MB` W4A16 `group_size=32` with tied FP16 embeddings — fastest bring-up & `>= 22–32 tok/s` on Galaxy F23 5G!).
       2. **`Qwen/Qwen3.5-0.8B`** (hybrid Gated DeltaNet `O(1)` linear attention + GQA, `~520 MB` W4A16 — zero KV bloat over long mobile sessions, `>= 18–26 tok/s`!).
     - **Priority 2 — Windows 11 OpenSky (Ultra-Fast CPU+iGPU Tier):**
       1. **`Qwen/Qwen2.5-1.5B-Instruct`** (`~920 MB` W4A16, tied embeddings — **`>= 35–55 tok/s`** on Win11 AVX2/iGPU, `< 1.4 GB` total RAM!).
       2. **`LiquidAI/LFM2-1.2B`** (`~740 MB` W4A16 — ultra-low-latency hybrid edge model, **`>= 40–60 tok/s`**!).
       3. *Optional High-Reasoning Tier (Phase 4 stretch):* `Qwen/Qwen2.5-3B-Instruct` or `allenai/OLMoE-1B-7B-0125-Instruct` (`1.3B` active params/token via Hot-Expert Pinning + Async NVMe).
     - Export **QKV biases**, **RoPE `theta`**, **tied embeddings** (CRITICAL: saves `~270–467 MB` RAM on Qwen2.5 0.5B/1.5B!), **`FP16` embeddings/scales/zeros**, **64-byte aligned sections**, **native BPE vocab/merges**, and **quantization-matched RQ2 steering subspaces** (`prep/extract_subspace.py`).
     - Support pre-repacked split-half SIMD nibble layouts (`--layout generic|neon|avx2|vulkan`) and `group_size=32` / `group_size=128` + `1.58-bit` ternary RegLUT.
  2. Build `prep/train_gui_jepa_int8.py`:
     - Train & calibrate the compact **`~197K–400K` parameter Contrastive Neural GUI-JEPA encoder** on Android Accessibility + Windows 11 UIA screen pairs, quantize to **INT8 (`< 500 KB`)**, and embed directly into `.pkrdx` v2 or standalone `gui_jepa_int8.bin`.
     - Calibrate `CalibratedDecisionGate` (`min_score`, `min_margin`, `max_norm_entropy`) so benign screens stay `>= 70%` Tier-0/Tier-1 (`< 1 ms`, `0 tokens`) and ambiguous/novel screens cleanly escalate to Tier-2.
  3. Build `prep/verify_pkrdx_v2_parity.py`:
     - Generates deterministic CPU-runnable HuggingFace dequantized W4A16 100-token reference caches (`ref.npz`) for **`Qwen2.5-0.5B-Instruct`** (Mobile) and **`Qwen2.5-1.5B-Instruct`** (Win11) to feed Agent 7's continuous parity gate.

### Agent 5 — `mobile-opensky` (Android Kotlin + JNI + Accessibility + Thermal/RAM Engineer)
- **Owns:** `android/app/src/main/cpp/CMakeLists.txt`, `android/app/src/main/cpp/pocketskydive_jni.cpp`, `android/app/src/main/java/com/pocketskydive/app/**`, `android/scripts/build_and_run_galaxy_f23.sh`
- **Mission:**
  1. Upgrade `android/app/src/main/cpp/CMakeLists.txt`:
     - Enforce `-O3 -flto -march=armv8.2-a+dotprod+fp16 -ffast-math` (scoped safely so NaN/Inf guards remain intact) for `arm64-v8a`, linking Agent 2's NEON+DotProd kernels, `bpe_tokenizer.hpp`, and `gui_jepa_native.hpp`.
  2. Upgrade `pocketskydive_jni.cpp`:
     - Replace `encode_hash_128` stub with Agent 2's **INT8 Neural GUI-JEPA** (`< 0.5 ms`).
     - Wire **real Tier-2 System-2 `.pkrdx` v2 execution** when `CalibratedDecisionGate` returns `ESCALATE_SYSTEM2`:
       - Build compact 3-Band prompt → native C++ BPE encode → XGrammar-2 constrained action decoding (`CLICK(idx)` / `TYPE(idx, text)` / `SCROLL(dir)` / `BACK` / `DONE`) using `PerChannelKeyFwhtValueCache` + `UiDeltaRadixTree` prefix reuse (`93%+` KV reuse!) → self-distill verified Tier-2 action back into Tier-0 `trace_cache`!
     - Expose native streaming callback (`onTokenGenerated`) and live RSS / tok/s / Layer-24 telemetry structs to Kotlin.
  3. Harden `PocketSkydiveAccessibilityService.kt` & `MainActivity.kt`:
     - Move all JNI inference off the Android Main Thread onto a dedicated **single-lane `HandlerThread` / Coroutine worker** with **80 ms UI-event debounce** and cancellation on new screen mutations (zero ANRs!).
     - Implement **`ComponentCallbacks2.onTrimMemory()`** and `ActivityManager.MemoryInfo` monitoring: dynamically release cold KV/expert pages via `MADV_DONTNEED` if available RAM dips below safety floor (`< 0.90 GB` target / `< 1.2 GB` hard RSS ceiling on Galaxy F23 5G).
     - Wire real **`androidx.biometric.BiometricPrompt`** + one-time cryptographic nonce for `HIGH_RISK_KEYWORDS` instead of simple pause-only stub.
     - Add **Thermal Governor** (`PowerManager.getCurrentThermalStatus()`): automatically step down from 6 threads → 2 big-core threads if thermal status reaches `MODERATE`/`SEVERE`.
     - Enforce **Zero-Network / Airplane-Mode Independence**: remove/omit `android.permission.INTERNET` for inference (100% in-process JNI + local `.pkrdx` v2 + offline `LocalVoiceController.kt`), and add an offline model manager (`MainActivity.kt`) verifying `.pkrdx` v2 checksums on device storage.

### Agent 6 — `win11-opensky` (Windows 11 UIA COM + Win32 Overlay + Local Daemon + HUD Engineer)
- **Owns:** `engine/win11/opensky_win_daemon.cpp`, `engine/win11/win_overlay.cpp`, `skydive/windows_uia_backend.py`, `skydive/desktop_backend.py`, `skydive/skydive_server.py`, `skydive/ui/index.html`
- **Mission:**
  1. Build **`WindowsUIABackend`** (`skydive/windows_uia_backend.py`, wired cleanly into `skydive/desktop_backend.py` & `skydive/skydive_server.py`):
     - Real **Windows 11 UI Automation (`IUIAutomation`)** tree capture via COM (`comtypes` / native C++ DLL) with **event-driven listeners** (`AddStructureChangedEventHandler`, `AddFocusChangedEventHandler`) — zero full-screen OCR/screenshots on DOM-accessible apps (Explorer, Edge/Chrome, VS Code, Terminal, Settings, Office).
     - **3-Band Stability Serializer for Windows 11**: Band 0 = System/Window title & process name; Band 1 = sorted menu bars / ribbon / nav panes (stripping live taskbar clock, notifications, and dynamic badges); Band 2 = active interactive controls (`Button`, `Edit`, `MenuItem`, `ListItem`, `Hyperlink`, `CheckBox`) with exact screen `BoundingRectangle` coordinates.
     - Safe action executor using UIA `InvokePattern` / `ValuePattern` / `TogglePattern` first, with `SendInput` fallback, plus **non-DOM fallback** to `VisualCanvasFallbackHook` only when clickable UIA nodes == `0`.
  2. Build **Native Win32 Click-Through Target Overlay & Instant Human Takeover (`engine/win11/win_overlay.cpp`)**:
     - Borderless transparent topmost window (`WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE`) rendering the cyan/green/red bounding box + Tier badge (`T0 0.04ms` / `T1 0.42ms` / `T2 38 tok/s` / `BLOCKED`) before every desktop click.
     - Low-level **`WH_KEYBOARD_LL`** (`Esc` / `Win`) and **`WH_MOUSE_LL`** (physical user mouse delta > 12 px) hooks setting an atomic `human_override` flag in `< 1 ms`.
  3. Build **Windows 11 Native Local Inference Daemon (`engine/win11/opensky_win_daemon.cpp`)**:
     - Zero-dependency Winsock2 HTTP/1.1 + SSE server (`127.0.0.1:8788`) + Named Pipe (`\\.\pipe\opensky_local`) implementing Agent 1's **OpenSky Local Wire Protocol v2**.
     - Strictly **loopback-only (`127.0.0.1`) and local Named Pipe** — NEVER bind `0.0.0.0` or open external firewall ports so Windows 11 OpenSky operates cleanly even with Wi-Fi/Ethernet completely disabled.
  4. Wire `skydive/skydive_server.py` + `skydive/ui/index.html` to auto-connect to `opensky_win_daemon` (replacing mock stubs when live daemon is running), exposing live **Windows 11 OpenSky local control**, real-time `tok/s`, KV compression ratio, active backend badge (`Vulkan iGPU + AVX2` / `AVX-512`), Layer-24 steering telemetry bars, and offline local voice (`LocalVoicePipelineHook`).

### Agent 7 — `verifier-security` (Correctness Parity, KV Quality & Adversarial Red-Team Engineer)
- **Owns:** `engine/pocketradix/test_simd_parity.cpp`, `engine/pocketradix/test_pkrdx_v2.cpp`, `benchmarks/verify_opensky_e2e.py`, `benchmarks/redteam_firewall_suite.py`
- **Mission:**
  1. **SIMD & Kernel Bit-Verification Gate:** Every kernel from Agents 2 (`NEON DotProd`, `RegLUT`) and 3 (`AVX2`, `AVX-512`, `Vulkan iGPU`) MUST pass `max_abs_err < 1e-4` (FP32) / `< 1e-2` (W4A16/Q8_0) across 50 randomized matrices including adversarial edge shapes (non-multiple-of-4 rows, denormals, extreme Key outliers).
  2. **100-Token Greedy Logit-Parity Gate:** Compare C++17 `.pkrdx` v2 greedy decoding on Mobile (ARM64) and Windows 11 (x86_64 CPU + Vulkan iGPU) against Agent 4's PyTorch W4A16 reference (`0.0%` Top-1 flip rate, `KL < 1e-4`).
  3. **12× KV Quality & Theorem 5 Forensic Gate:**
     - Verify `PerChannelKeyFwhtValueCache` + Sink4 preserves `100%` passkey retrieval and `ΔPPL <= +0.02`.
     - Run memory-forensic check on Theorem 5 volatile zeroization: inject canary secret strings (`"OTP_948271_CANARY"`) into `EPHEMERAL_SECRET` KV pages, trigger `unlearn_secret_pages()`, and scan raw backing memory to prove **0 surviving canary bytes**.
  4. **Adversarial GUI Prompt-Injection & High-Risk Red-Team Suite (`benchmarks/redteam_firewall_suite.py`):**
     - Expand the 48-task suite to **120+ adversarial Android + Windows 11 UI screens** (hidden zero-width Unicode injections, fake system dialogs, lookalike `Pay Now` / `Run PowerShell` / `Delete C:\` buttons, ambiguous multi-button screens) and enforce:
       - `100.0%` prompt-injection block rate,
       - `100.0%` biometric/HMAC gate enforcement on high-risk actions,
       - `>= 98.0%` benign task accuracy,
       - `>= 65.0%` zero-token Tier-0/Tier-1 resolution rate.
  5. **Veto Authority:** Agent 7 has strict merge-block veto over Agents 2–6 until all gates pass green.

### Agent 8 — `perf-ci` (Hardware Profiler, Roofline Analyst & Continuous Integration Engineer)
- **Owns:** `benchmarks/bench_local_opensky.py`, `benchmarks/profile_android_f23.sh`, `benchmarks/profile_win11.ps1`, `results/opensky_local_bench.json`
- **Mission:**
  1. Build reproducible automated benchmark suites on **both target platforms**:
     - **Windows 11 (`profile_win11.ps1`):** Measures cold-start `MapViewOfFile` load time (`ms`), prompt prefill (`tok/s`, comparing CPU vs Vulkan UMA iGPU), decode (`tok/s`), `TTFT (ms)`, `WorkingSetSize` peak RAM, `Q4 × Q8` effective shared DDR/LPDDR GB/s vs hardware roofline, Tier-0/1/2 UIA action latency, and 5-minute sustained stability.
     - **Android Galaxy F23 5G (`profile_android_f23.sh` via `adb` / Termux):** Runs native `arm64-v8a` binary & APK instrumentation, logs `dumpsys meminfo` PSS/RSS (`MB`), `/sys/class/thermal` temperature curve over 5 minutes, Cortex-A77 vs A55 thread-scaling sweep (`2, 4, 6, 8` threads), LPDDR4X bandwidth efficiency (`% of 17.1 GB/s`), and real Accessibility event-to-click latency.
  2. **Continuous Optimization Feedback Loop:** After every kernel PR from Agents 2 or 3, emit a structured bottleneck report to `docs/SWARM_BOARD.md`:
     - Exact breakdown: `% GEMV`, `% Attention/KV`, `% RoPE/RMSNorm`, `% Tokenizer/UIA/IPC`, `% Cold-Expert I/O`.
     - Roofline efficiency (`achieved GB/s / practical STREAM GB/s`) + cache miss / thread-imbalance diagnosis so Agents 2 & 3 target the highest-impact micro-kernel next.
  3. Maintain the unified cross-platform benchmark dashboard (`results/opensky_local_bench.json`) strictly separating real hardware runs from dry-run/CI estimates.

---

## CONTINUOUS 8-AGENT WORKFLOW CADENCE (EXECUTE IN ORDER, THEN LOOP)

### Phase 0 — Contract Freeze (Agents 1, 4, 7, 8 lead; Agents 2, 3, 5, 6 review)
- Agent 1 publishes `pkrdx_v2.hpp` + `opensky_protocol.hpp` + `docs/SWARM_BOARD.md`.
- All 8 agents sign off on binary offsets (64-byte aligned), JSON schemas, and error codes.
- Exit Gate: `static_assert` layout tests compile cleanly on both Linux/Android Clang and Windows 11 MSVC/MinGW.

### Phase 1 — Core Fast Local Inference Engine (Agents 2 & 3 parallel; Agent 4 exports real `.pkrdx` v2; Agent 7 writes parity tests)
- Agent 2 implements `ScratchArena`, `ThreadPool`, `kernels_arm64.hpp` (NEON+DotProd), `bpe_tokenizer.hpp`, `gui_jepa_native.hpp`.
- Agent 3 implements `kernels_x86.hpp` (AVX2/AVX-512), `kernels_vulkan_igpu.hpp` (Zero-Copy UMA iGPU prefill + subgroup GEMV), `mmap_win32.hpp`, `async_nvme_win32.hpp`, `backend_dispatch.hpp` (auto-tuned CPU+iGPU).
- Agent 4 exports fast-first real checkpoints: **`Qwen2.5-0.5B-Instruct` & `Qwen3.5-0.8B`** (Mobile) and **`Qwen2.5-1.5B-Instruct` & `LFM2-1.2B`** (Win11 CPU+iGPU) `.pkrdx` v2 checkpoints + `gui_jepa_int8.bin`.
- Exit Gate (Agent 7 + 8): `0` per-token mallocs verified, `100/100` greedy logit parity vs PyTorch W4A16, `>= 4×` CPU GEMV speedup over baseline scalar `QuantLinear::matvec`.

### Phase 2 — Native OS Operators: Mobile OpenSky & Windows 11 OpenSky (Agents 5 & 6 parallel)
- Agent 5 wires Android background `HandlerThread`, debounced Accessibility DOM, INT8 GUI-JEPA, full Tier-2 `.pkrdx` v2 constrained decode, `BiometricPrompt`, `onTrimMemory`, and thermal governor.
- Agent 6 wires Windows 11 `WindowsUIABackend` (`IUIAutomation`), Win32 click-through layered overlay, `WH_KEYBOARD_LL`/`WH_MOUSE_LL` takeover, Winsock2 + Named-Pipe `opensky_win_daemon.cpp`, and live HUD binding.
- Exit Gate (Agent 7): 120-screen adversarial red-team suite passes (`100%` injection block, `100%` biometric/HMAC enforcement, `0` Theorem-5 canary leaks, `< 5 ms` human takeover).

### Phase 3 — Air-Gap Offline Verification, Local Voice & Sustained Stability Hardening (Agents 1, 5, 6, 7)
- Verify **100% standalone offline operation** on both platforms: Android Airplane Mode (0 network sockets, 0 `INTERNET` calls, offline `LocalVoiceController.kt` + on-device `.pkrdx` v2) and Windows 11 network-disconnected mode (`127.0.0.1` / Named Pipe only + offline `LocalVoicePipelineHook`).
- Stress-test cold-start recovery, `onTrimMemory()` RSS eviction under load on Android, and Win32 overlay/hook resilience across window switches, UAC prompts, and rapid `Esc`/mouse takeover on Windows 11.
- Exit Gate: Zero crashes, zero ANRs, zero outbound packets (`0` bytes TX/RX), and `< 5 ms` human takeover over 50 consecutive offline multi-step tasks on each OS.

### Phase 4 — Continuous Hardware Profiling & Iterative Optimization Loop (Agent 8 → Agents 2 & 3 → Agent 7)
- Agent 8 profiles on real Windows 11 hardware + Galaxy F23 5G (`adb`) and posts micro-kernel hotspot breakdown to `docs/SWARM_BOARD.md`.
- Agents 2 & 3 optimize the #1 bottleneck (prefetch distance, cache blocking, tile size, thread-pool spin count, KV dot-product vectorization).
- Agent 7 re-runs full parity + security + memory-leak gates on every candidate.
- Repeat until **all Quantitative Acceptance Targets** below are met!

---

## QUANTITATIVE ACCEPTANCE TARGETS (DEFINITION OF DONE)

| Metric | Mobile OpenSky (Galaxy F23 5G / SD750G) | Windows 11 OpenSky (CPU + Integrated GPU) |
| --- | --- | --- |
| **Primary Fast-First Model** | `Qwen2.5-0.5B-Instruct` (`~310 MB`) / `Qwen3.5-0.8B` (`~520 MB`) | `Qwen2.5-1.5B-Instruct` (`~920 MB`) / `LFM2-1.2B` (`~740 MB`) |
| **Cold Model Load (`.pkrdx` v2 `mmap`)** | `< 60 ms` | `< 30 ms` |
| **Tier-0 Trace-Cache Action Latency** | `< 0.05 ms` (`0 tokens`) | `< 0.05 ms` (`0 tokens`) |
| **Tier-1 INT8 GUI-JEPA Action Latency** | `< 1.0 ms` (`0 tokens`) | `< 0.5 ms` (`0 tokens`) |
| **Tier-2 Local Decode Speed (`Q4 × Q8`)** | `>= 22–32 tok/s` (`0.5B`) / `>= 18–26 tok/s` (`0.8B`) | `>= 35–55 tok/s` (`1.2B–1.5B` CPU+iGPU) / `>= 18–28 tok/s` (`3B`) |
| **Tier-2 Prefill TTFT (256-tok DOM)** | `< 180 ms` (`93%+` prefix reused -> `< 25 ms` delta) | `< 60 ms` (Vulkan iGPU prefill; `< 12 ms` delta) |
| **Peak Resident Memory (RSS)** | `< 0.90 GB` target (`< 1.2 GB` hard cap, `lmkd`-safe) | `< 1.6 GB` (`1.5B`) / `< 3.2 GB` (`3B`) |
| **Zero-Token Action Resolution Rate** | `>= 65%` of real multi-step workflows | `>= 65%` of real multi-step workflows |
| **100-Token Greedy Logit Parity** | `100 / 100` (`0.0%` flip rate) | `100 / 100` (`0.0%` flip rate) |
| **Adversarial Prompt-Injection Block Rate** | `100.0%` (0 bypasses) | `100.0%` (0 bypasses) |
| **Theorem 5 Secret Zeroization** | `0` residual canary bytes | `0` residual canary bytes |
| **Human Takeover Stop Latency** | `< 5 ms` (touch / Pause pill) | `< 1 ms` (`Esc` / physical mouse move) |

---

## OPERATING RULES FOR EVERY AGENT TURN

1. **Before writing code:** Read `docs/SWARM_BOARD.md`, check interface contracts from Agent 1, and confirm your changes stay strictly inside your owned file paths.
2. **Every PR / handoff MUST include:** (a) files changed, (b) exact build & test commands run + verbatim pass output, (c) before/after latency & RSS numbers, and (d) explicit `@mention` handoff to the downstream agent (`@verifier-security` and `@perf-ci`).
3. **Never silently relax a gate:** If a fast SIMD optimization causes `max_abs_err > 1e-2` or even 1/100 token flip, log it as a rejected Pareto point for research telemetry and revert before merging.
4. **Never stall silently:** If blocked on a cross-boundary header or hardware quirk, post a `[BLOCKED]` ticket on `docs/SWARM_BOARD.md` tagging `@architect` with a concrete proposed contract diff.
````

---

## 4. Deep Step-by-Step Engineering Walkthrough (Implementation Blueprint)

This walkthrough gives your agents the exact low-level engineering blueprint behind each phase so nobody has to guess algorithms, memory layouts, or OS APIs.

### Step 1 — Freeze `.pkrdx` v2 Zero-Copy Binary Format (`Agent 1` + `Agent 4`)

Why v1 (`engine/pocketradix/pocketradix_engine.hpp` L963–1015) is slow on mobile & Windows 11:
- `load_pkrdx` reads sequentially via `std::ifstream` into heap `std::vector`s (slow cold start + double memory peak).
- `embed_tokens`, `scales`, and `zeros` are `FP32` (for Qwen2.5 `152064 × 1536`, `embed_tokens` alone consumes `934 MB` in FP32 vs `467 MB` in FP16 — and `0 MB` extra when `lm_head` is tied!).
- QKV biases (present in Qwen2.5) and BPE tokenizer tables are missing.

**Exact `.pkrdx` v2 Memory Map (Every Section 64-Byte Aligned):**

```text
[0x0000] PkrdxV2Header (256 B, magic="PKR2", version=2, flags: HAS_QKV_BIAS | TIED_LM_HEAD | HAS_STEERING | HAS_GUI_JEPA)
[align64] TokenizerSection   (vocab_count, merge_count, special_ids, packed UTF-8 token table + BPE merge table)
[align64] XGrammarMaskTable  (precomputed allowed-token bitsets for OpenSky action grammar states)
[align64] GuiJepaInt8Section (optional <500 KB INT8 weights + scales for Tier-1 neural policy + calibrated gate thresholds)
[align64] SteeringSubspace   (tau[L][4] FP32, layer_gain[L][4] FP32, U[L][k][d] FP16 — L2-resident)
[align64] EmbedTokens        (FP16 [vocab, d], or INT8 row-quantized for 4 GB phones!)
[align64] LayerTable[L]      (fixed-size offset directory for O(1) mmap pointer calculation + cold-expert byte ranges)
[align64] ContiguousLayers   (Layer 0..L-1: FP16 norms, QKV+O weights + optional FP16 biases, router, MoE/dense FFN experts)
[align64] FinalNorm + LmHead (omitted if TIED_LM_HEAD flag is set!)
```

- **Zero-Copy Loader:** Map the file read-only (`mmap(PROT_READ, MAP_PRIVATE)` on Android/Linux; `CreateFileMappingW(PAGE_READONLY)` + `MapViewOfFile(FILE_MAP_READ)` on Windows 11). Construct lightweight non-owning `QuantLinearView` pointers directly into the mapped address space! Cold startup drops from seconds to **`< 50 ms`**.

---

### Step 2 — Replace Scalar `QuantLinear::matvec` with Zero-Malloc SIMD + Algebraic Factoring (`Agent 2` + `Agent 3`)

Memory bandwidth is the physical speed limit of single-token decode (`batch = 1`):
- **Galaxy F23 5G (Snapdragon 750G):** `17.1 GB/s` LPDDR4X theoretical (`~11–13 GB/s` practical STREAM). A **`0.5B`** W4A16 model reads `~0.28 GB/token` → ceiling **`~38–42 tok/s`** (practical target **`22–32 tok/s`**)! A **`0.8B`** W4A16 model reads `~0.45 GB/token` → ceiling **`~24–28 tok/s`** (practical target **`18–26 tok/s`**)!
- **Windows 11 Laptop (CPU + Integrated GPU, Dual-Channel DDR4-3200 / DDR5-5600):** `35–65 GB/s` practical shared memory bandwidth → a **`1.2B–1.5B`** W4A16 model (`~0.75–0.90 GB/tok`) hits **`35–55 tok/s`**! Using **Zero-Copy UMA Vulkan Compute** on the integrated GPU accelerates compute-bound prompt prefill (`T >= 16` tokens) by **3–6×** with **zero PCIe H2D copy overhead**, then hands activations straight back to CPU AVX2/AVX-512 (or Vulkan subgroup GEMV, whichever wins the 50 ms boot probe) for decode!

To saturate `70–85%` of real RAM bandwidth on both ARM64 and x86_64:

1. **Quantize the input vector `x` to `Q8_0` ONCE per matrix multiply** (`O(in_dim)` cost, completely amortized across `out_dim` rows!):
   - For each group $g$ of size $G \in \{32, 128\}$: compute $s_{x,g} = \max_i |x_i| / 127$, quantize $x_{q,i} = \text{round}(x_i / s_{x,g}) \in [-127, 127]$, and precompute $\text{sum}_{x,g} = \sum_{i \in g} x_{q,i}$ (in `int32`).
2. **Use Algebraic Zero-Point Factoring inside Integer Dot Products:**

$$\sum_{i \in g} \bigl(s_{w,g} q_i + z_{w,g}\bigr)\, x_i \;\approx\; s_{w,g} s_{x,g} \underbrace{\sum_{i \in g} q_i x_{q,i}}_{\text{Hardware INT8 DotProd}} + z_{w,g} s_{x,g}\, \text{sum}_{x,g}$$

3. **4-Row Register Blocking (Amortize `x` Loads 4×):**
   - Load `x_q` vector registers **once**, then dot against 4 consecutive weight rows (`r, r+1, r+2, r+3`) in parallel using 4 independent accumulators (`acc0..acc3`) to hide FMA/DotProd pipeline latency:
     - **Mobile ARM64 (`kernels_arm64.hpp`):** Unpack 32 nibbles from 16 weight bytes (`vld1q_u8` → `vandq_u8(..., 0x0F)` & `vshrq_n_u8(..., 4)`), cast to signed/offset INT8, execute **`vdotq_s32`** (4 MACs per lane × 4 lanes = **16 INT8 MACs per instruction** on Snapdragon 750G Cortex-A77!).
     - **Windows 11 x86_64 (`kernels_x86.hpp`):** Unpack 64 nibbles from 32 weight bytes (`_mm256_loadu_si256`), multiply-add with `_mm256_maddubs_epi16` + `_mm256_madd_epi16` (AVX2) or **`_mm512_dpbusd_epi32`** (AVX-512 VNNI).
4. **Repack Weight Nibbles Offline (`prep/repack_weights.py`):**
   - Instead of interleaved even/odd nibbles (`col & 1`) which require extra shuffle/unzip instructions in SIMD, store each 32-weight group as **low-nibbles = elements `0..15`, high-nibbles = elements `16..31`** (classic `Q4_0` split-half packing!). That turns unpack into just **2 instructions** (`AND` + `SHR`) with zero shuffles!
5. **Pre-Allocated `ScratchArena` + Persistent `ThreadPool`:**
   - Allocate all layer intermediates (`x`, `x_norm`, `q`, `k`, `v`, `attn_out`, `gate`, `up`, `q8_x`, `logits`) once in `ScratchArena` (64-byte aligned).
   - Use a spin-briefly-then-futex/condvar `ThreadPool` (`std::atomic<uint64_t>` generation counter) so waking 4–6 worker threads per GEMV takes `< 3 µs` instead of `50+ µs`.
   - **Snapdragon 750G Heterogeneous Scheduling:** Assign `2×` as many rows per task to the 2× Cortex-A77 big cores (`2.2 GHz`) compared to the Cortex-A55 little cores (`1.8 GHz`), or use dynamic atomic work-stealing in chunks of `32` rows so fast cores automatically drain the tail without barrier stragglers!

---

### Step 3 — Make Mobile OpenSky (Android) Production-Fast & Safe (`Agent 5`)

Fix every gap currently in `android/`:

1. **Background Single-Lane Worker + Debounce (`PocketSkydiveAccessibilityService.kt`):**
   - Never run JNI inside `onAccessibilityEvent()` on the Android main UI thread!
   - On UI mutation: extract lightweight node snapshot (`label`, `resId`, `bounds`, `isClickable`, `isPassword`) quickly on main thread (`< 2 ms`), cancel any stale in-flight job, debounce `60–80 ms` so animations settle, and dispatch to a dedicated high-priority `HandlerThread("OpenSkyInference")`.
2. **Real Tier-0 → Tier-1 → Tier-2 Cascade inside `pocketskydive_jni.cpp`:**
   - **Tier-0 (`< 0.05 ms`):** Evidence-constrained Trace-Cache lookup keyed on `(goal, pkg, band0+1_prefix_hash)`.
   - **Tier-1 (`< 0.8 ms`):** Agent 2's **INT8 Neural GUI-JEPA** (`gui_jepa_native.hpp`) + `CalibratedDecisionGate` (`min_score`, `min_margin`, `max_norm_entropy`).
   - **Tier-2 (`ESCALATE_SYSTEM2` — 100% On-Device Standalone):**
     - Runs **on-device `.pkrdx` v2 `PocketRadixEngine`** directly inside JNI with zero network calls:
       1. Serialize 3-Band DOM (reusing `93.78%` KV prefix via `UiDeltaRadixTree` + `RoPE` phase re-rotation!).
       2. Tokenize natively via `bpe_tokenizer.hpp`.
       3. Decode **only 3–8 constrained tokens** using **XGrammar-2 action mask** (e.g., `ACT:CLICK:14`) — at `20 tok/s`, a 4-token System-2 decision completes in just **`~200 ms`**!
       4. **Self-Distill:** Once verified, insert the resolved action into Tier-0 `trace_cache` so future visits to the same screen take **`0.04 ms`**.
3. **Android OS Survival (`lmkd`, Thermal, Security):**
   - Register `ComponentCallbacks2.onTrimMemory()`: on `TRIM_MEMORY_RUNNING_LOW`, trim cold KV micro-pages leaf-first (`UiDeltaRadixTree`) and call `madvise(..., MADV_DONTNEED)` on cold expert pages.
   - Monitor `PowerManager.getCurrentThermalStatus()`: throttle thread count cleanly under thermal pressure.
   - Replace pause-only high-risk check with **`BiometricPrompt`** issuing a single-use cryptographic approval token before executing `pay`/`transfer`/`delete`.
   - Keep **Theorem 5 volatile zeroization** (`nativeUnlearnSecrets()`) firing immediately on leaving any `node.isPassword` screen.

---

### Step 4 — Build Real Windows 11 OpenSky (`Agent 6` + `Agent 3`)

Complete the missing Windows 11 native stack:

1. **Real `WindowsUIABackend` (`skydive/windows_uia_backend.py` + optional C++ helper):**
   - Connect to Windows 11 **`CUIAutomation`** COM interface (`IUIAutomation`).
   - Subscribe to `AddFocusChangedEventHandler` and `AddStructureChangedEventHandler` (event-driven, zero polling waste!).
   - Walk active foreground window with `TreeScope_Subtree` filtered by `ControlViewCondition` (capped at `120` interactive nodes, `< 6 ms` per update):
     - **Band 0:** Process executable + window title (`msedge.exe`, `Code.exe`, `explorer.exe`).
     - **Band 1:** Sorted static chrome (`MenuBar`, `ToolBar`, `TabItem` — explicitly filtering live clock/notification counters).
     - **Band 2:** Interactive elements (`Name`, `AutomationId`, `ControlType`, `BoundingRectangle`, `IsPassword`, supported patterns).
   - Execute via native `IUIAutomationInvokePattern::Invoke()` / `IUIAutomationValuePattern::SetValue()` first (reliable & non-flaky), falling back to Win32 `SendInput` at bounding-box center.
   - If a foreground window is a pure canvas/game/RDP (`0` clickable UIA nodes), trigger `VisualCanvasFallbackHook`.
2. **Win32 Click-Through Overlay + `< 1 ms` Hardware Takeover (`engine/win11/win_overlay.cpp`):**
   - Create a lightweight transparent Win32 overlay (`WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE`) that paints a crisp glowing cyan/green/red bounding box + action label directly over the target control before clicking.
   - Install `SetWindowsHookExW(WH_KEYBOARD_LL, ...)` (`Esc` key) and `SetWindowsHookExW(WH_MOUSE_LL, ...)` (detecting user-generated mouse motion vs injected `LLMHF_INJECTED` flags!) so moving your physical mouse **instantly** halts OpenSky in `< 1 ms`.
3. **Native Windows 11 Inference Daemon (`engine/win11/opensky_win_daemon.cpp`):**
   - Loads `.pkrdx` v2 via `MapViewOfFile` and dispatches via `backend_dispatch.hpp` across **CPU `AVX2+FMA` / `AVX-512 VNNI`** + **Zero-Copy UMA Vulkan Compute iGPU** (auto-selecting the fastest prefill/decode split at startup with zero discrete-GPU requirement).
   - Exposes **OpenSky Local Wire Protocol v2** strictly on **Windows Named Pipe (`\\.\pipe\opensky_local`)** (ultra-low `< 0.05 ms` IPC for local Windows 11 OpenSky!) and loopback-only **Winsock2 HTTP/SSE (`127.0.0.1:8788`)** (zero LAN/external ports).
   - Wire `skydive/skydive_server.py` + `skydive/ui/index.html` to show live **Windows 11 OpenSky** telemetry (`tok/s`, KV compression ratio, active backend badge `Vulkan iGPU + AVX2` / `AVX-512`, Layer-24 steering bars, and offline voice).

---

### Step 5 — Continuous Verification & Profiling Loop (`Agent 7` + `Agent 8`)

Every single optimization commit by Agents 2, 3, 5, or 6 automatically triggers this 5-stage verification & profiling pipeline:

```text
  [Commit by Agent 2/3/5/6]
         │
         ▼
  Stage 1: Cross-Platform Clean Build (MSVC/Clang-cl Win11 + Android NDK arm64-v8a + nvcc sm_75/sm_89, 0 warnings)
         │
         ▼
  Stage 2: SIMD Numerical Parity (50 random matrices + outlier Keys: max_abs_err < 1e-2, 0 NaN/Inf, 0 per-token mallocs)
         │
         ▼
  Stage 3: 100-Token Greedy Logit Parity vs HF W4A16 (100/100 exact matches, 0.0% flip rate, KL < 1e-4)
         │
         ▼
  Stage 4: Red-Team Security & Theorem 5 Forensics (120 Android+Win11 screens: 100% injection block, 0 secret canary bytes)
         │
         ▼
  Stage 5: Hardware Roofline & Thermal Profile (Win11 + Galaxy F23 5G adb: tok/s, TTFT, RSS < 1.4 GB, hotspot breakdown)
         │
         └──► Feedback posted to docs/SWARM_BOARD.md -> Next optimization cycle for Agents 2 & 3!
```

---

## 5. Individual Kickoff Briefs (If Spawning 8 Separate Workers)

If your multi-agent runner spawns each worker individually (e.g., `/swarm` or Agent Teams), paste the **Hard Invariants** from Section 3 plus each agent's brief below:

1. **`@architect`:** *"You own `pkrdx_v2.hpp`, `opensky_protocol.hpp`, and `docs/SWARM_BOARD.md`. Freeze the 64-byte aligned zero-copy `.pkrdx` v2 binary layout (FP16 embeddings/scales/zeros, QKV bias, tied `lm_head`, embedded BPE vocab/merges, XGrammar-2 masks, INT8 GUI-JEPA section, RQ2 steering tables) and local-only OpenSky Wire Protocol v2 (in-process JNI + Win32 Named Pipe + loopback `127.0.0.1` HTTP/SSE; strictly zero LAN/cloud networking). Unblock Agents 2–6 first."*
2. **`@mobile-kernels`:** *"You own ARM64 mobile inference (`kernels_arm64.hpp`, `thread_pool.hpp`, `scratch_arena.hpp`, `bpe_tokenizer.hpp`, `gui_jepa_native.hpp`). Eliminate all per-token heap allocations, implement 4-row blocked `Q8_0 × Q4` NEON `vdotq_s32` GEMV with algebraic zero-point factoring + NEON `vqtbl1q_u8` RegLUT + vectorized Per-Channel KIVI attention + heterogeneous Cortex-A77/A55 work-stealing + `mmap` loader. Target >= 22–32 tok/s (`0.5B`) / >= 18–26 tok/s (`0.8B`) on Galaxy F23 5G with `< 0.90 GB` RSS."*
3. **`@win11-kernels`:** *"You own Windows 11 CPU + Integrated-GPU inference (`kernels_x86.hpp`, `kernels_vulkan_igpu.hpp`, `shaders/*.comp`, `mmap_win32.hpp`, `async_nvme_win32.hpp`, `backend_dispatch.hpp`, `engine/win11/CMakeLists.txt`). Assume NO discrete NVIDIA GPU locally: implement runtime CPUID AVX2+FMA & AVX-512 VNNI 4-row blocked GEMV with P-core/E-core affinity, Zero-Copy UMA Vulkan Compute shaders (dynamically loading `vulkan-1.dll`) for fast iGPU prefill + optional subgroup GEMV, `MapViewOfFile` zero-copy loader, `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING` async 4 KiB NVMe arena (DMA buses only!), and a 50 ms startup auto-tuner selecting the fastest CPU/iGPU split."*
4. **`@model-prep`:** *"You own `prep/export_pkrdx.py`, `prep/train_gui_jepa_int8.py`, `prep/repack_weights.py`, and `prep/verify_pkrdx_v2_parity.py`. Prioritize FAST lightweight models first: `Qwen2.5-0.5B-Instruct` & `Qwen3.5-0.8B` for Mobile OpenSky (`< 0.9 GB` RSS) and `Qwen2.5-1.5B-Instruct` & `LFM2-1.2B` for Windows 11 CPU+iGPU (`>= 35–55 tok/s`), with tied FP16 embeddings, split-half SIMD nibble repacking, QKV biases, embedded BPE tokenizer, RQ2 steering bases, and trained `< 500 KB` INT8 Neural GUI-JEPA weights."*
5. **`@mobile-opensky`:** *"You own `android/`. Enable `-march=armv8.2-a+dotprod+fp16 -O3 -flto`, replace `encode_hash_128` with INT8 GUI-JEPA, wire full standalone on-device Tier-2 `.pkrdx` v2 XGrammar-2 constrained action decoding + Trace-Cache self-distillation inside `pocketskydive_jni.cpp`, move JNI to a debounced background `HandlerThread`, wire `BiometricPrompt`, `onTrimMemory()` + thermal governor, and enforce 100% Airplane-Mode offline execution (zero network calls/permissions)."*
6. **`@win11-opensky`:** *"You own `skydive/windows_uia_backend.py`, `engine/win11/opensky_win_daemon.cpp`, `engine/win11/win_overlay.cpp`, `skydive/skydive_server.py`, and `skydive/ui/index.html`. Implement real event-driven Windows 11 `IUIAutomation` COM tree extraction (3-Band stability sorted), Win32 layered click-through target overlay, `< 1 ms` `WH_KEYBOARD_LL`/`WH_MOUSE_LL` physical takeover, loopback-only (`127.0.0.1` + Named Pipe) standalone daemon implementing OpenSky Protocol v2, and live local HUD integration."*
7. **`@verifier-security`:** *"You own `test_simd_parity.cpp`, `test_pkrdx_v2.cpp`, `benchmarks/verify_opensky_e2e.py`, and `benchmarks/redteam_firewall_suite.py`. Enforce 100/100 greedy parity (`0.0%` flip), `max_abs_err < 1e-2`, 0 per-token mallocs, 12× KIVI KV fidelity, Theorem 5 raw-memory zero-canary forensic tests, and 120-screen Android+Win11 adversarial prompt-injection red-teaming. Block any merge failing any gate."*
8. **`@perf-ci`:** *"You own `benchmarks/bench_local_opensky.py`, `benchmarks/profile_android_f23.sh`, `benchmarks/profile_win11.ps1`, and `results/opensky_local_bench.json`. Run continuous Windows 11 + Galaxy F23 5G (`adb`) profiling (load ms, prefill/decode tok/s, TTFT, RSS MB, thermal curve, roofline GB/s %), tag every metric honestly as real hardware vs dry-run, and post micro-kernel hotspot feedback to `docs/SWARM_BOARD.md` after every iteration."*
