# Master Swarm Board — OpenSky 8-Agent Continuous Engineering
> Updated by coordinator. Source of truth for handoffs, gates, and remaining work.
> Blueprint: `opensky_8agent_blueprint_prompt.md`

## Agent Status

| Agent | Scope | Status | Gate Evidence |
| --- | --- | --- | --- |
| @architect | `.pkrdx` v2 ABI + OpenSky Protocol v2 | DONE (Phase 0) | `pkrdx_v2.hpp` 256B static_assert + `opensky_protocol.hpp`; fixture passes `prep/verify_pkrdx_v2_parity.py` |
| @mobile-kernels | ARM64 NEON+DotProd, ScratchArena, ThreadPool, BPE, GUI-JEPA | DONE (source + portable gate) | `kernels_arm64.hpp`, `scratch_arena.hpp`, `thread_pool.hpp`, `bpe_tokenizer.hpp`, `gui_jepa_native.hpp`; 1000-iter zero-malloc gate PASS |
| @win11-kernels | AVX2/AVX-512, UMA Vulkan iGPU, mmap Win32, async NVMe, dispatch | DONE (CPU + probe) | `kernels_x86.hpp` AVX2 10/10 parity, 3.76–3.89x speedup; Vulkan probe detected AMD Radeon iGPU; `MapViewOfFile` + 4KiB NVMe I/O PASS |
| @model-prep | `.pkrdx` v2 exporter, repack, INT8 GUI-JEPA trainer, parity refs | DONE (dry-run) | `mini_hybrid_v2.pkrdx` (161,920 B) valid, `gui_jepa_int8.bin` 9,284 B, quant parity PASS |
| @mobile-opensky | Android Kotlin+JNI background worker, BiometricPrompt, thermal | DONE (source; device pending) | `CMakeLists.txt` ARMv8.2+dotprod+fp16+LTO, JNI v2/tokenizer/GUI-JEPA/Tier-2, HandlerThread+80ms debounce, BiometricPrompt, onTrimMemory, thermal governor, offline model loader |
| @win11-opensky | Windows UIA COM, overlay, daemon, HUD wiring | DONE (live loopback tested) | `windows_uia_backend.py` (COM + Win32 fallback, real Edge window captured), `opensky_win_daemon.exe` live /v2/health + /v2/decide_action + firewall 403, `win_overlay.exe` hooks PASS, HUD badge wired |
| @verifier-security | SIMD parity, 100-tok parity, Theorem 5, 120-screen red-team | DONE (local gates) | `test_simd_parity.exe` PASS, `test_pkrdx_v2.exe` PASS, 130-screen red-team: 100% injection block, 100% biometric enforcement, 100% benign, 100% zero-token |
| @perf-ci | Bench suites + profile scripts + results JSON | DONE (host bench + scripts) | `results/opensky_local_bench.json` real_hardware AVX2+FMA; `profile_android_f23.sh`, `profile_win11.ps1` delivered |

## Phase Exit Gates

- **Phase 0:** `static_assert(sizeof(PkrdxV2Header)==256)` + 64-byte alignment compile clean — **PASS**.
- **Phase 1:** 0 per-token mallocs (ScratchArena constant 3584 B over 1000 iters), `max_abs_err` SIMD vs Q8 ref 3.6e-7 / vs FP32 ref 7.5e-3, real hardware AVX2 3.76–3.89x scalar speedup — **PASS on host**. 100/100 greedy parity on real HF checkpoints requires model download/GPU quota — **PENDING EXTERNAL**.
- **Phase 2:** 130-screen adversarial suite passes (42/42 injection block, 28/28 biometric gate enforcement, 60/60 benign, 0 bypasses); Theorem 5 canary 0 surviving bytes; Win32 overlay hooks PASS — **PASS (cpu_dryrun)**. Live Android device test pending.
- **Phase 3:** Air-gap verification on live Galaxy F23 + Windows 11 offline — **PENDING HARDWARE**. Daemon verified loopback-only 127.0.0.1 + named pipe; Android manifest has no INTERNET permission.
- **Phase 4:** Host bench + scripts delivered; 5-min sustained thermal profile requires live devices — **PENDING HARDWARE**.

## Verified Commands
```bash
g++ -std=c++17 -O2 -mavx2 -mfma engine/pocketradix/test_simd_parity.cpp -o build/test_simd_parity.exe
g++ -std=c++17 -O2 -mavx2 -mfma engine/pocketradix/test_pkrdx_v2.cpp -o build/test_pkrdx_v2.exe
g++ -std=c++17 -O2 -Iengine/pocketradix engine/win11/opensky_win_daemon.cpp -o build/opensky_win_daemon.exe -lws2_32 -lpsapi
g++ -std=c++17 -O2 engine/win11/win_overlay.cpp -o build/win_overlay.exe -lgdi32 -luser32
uv run python benchmarks/verify_opensky_e2e.py   # E2E: PASS
uv run python benchmarks/bench_local_opensky.py  # results/opensky_local_bench.json
```

## Remaining / Hardware-Required Tickets

- **[HW] Live Samsung Galaxy F23 5G adb run:** requires USB/Wireless ADB + Android NDK/Gradle toolchain. Run `benchmarks/profile_android_f23.sh`.
- **[HW] Real HF checkpoints:** `Qwen2.5-0.5B-Instruct`, `Qwen3.5-0.8B`, `Qwen2.5-1.5B-Instruct`, `LFM2-1.2B` require model download / `transformers` + `safetensors`; exporter `prep/export_pkrdx.py --hf-model ... --format v2` is implemented but not executed here.
- **[ENV] MSVC/Clang-cl/NDK/CMake:** host has MinGW GCC 6.3.0 (32-bit, win32 thread model, no std::thread). Headers compile with serial ThreadPool fallback; AVX-512 VNNI path activates only when built with a compiler defining `__AVX512VNNI__`; Android/iOS cross-compiles not executed here.
- **[ENV] Vulkan UMA iGPU compute:** dynamic probe + zero-copy API + GLSL shaders delivered; SPIR-V compilation needs `glslc` (CMake auto-builds shaders when found). Host has no glslc, so prefill stays on CPU while probe reports the real AMD Radeon iGPU.
- **[DONE] .pkrdx v2 weight forward runtime:** `engine/pocketradix/pkrdx_v2_runtime.hpp` loads PKR2 via mmap, parses LayerTableEntry + QT2 records (FP16 scales/zeros, split-half W4A16 Q8 GEMV, FP32 router, ternary), runs FP16 embeddings, RMSNorm, RoPE/GQA, DeltaNet, MoE SwiGLU, tied/untied LM head. Verified vs NumPy reference: max abs diff 3.8e-6 / rel 3.0e-7; `pkrdx_v2_cli` greedy generation works. Kaggle notebook now runs 100-token greedy parity vs HF W4A16 reference.
- **[CODE] WindowsUIA COM path:** comtypes IUIAutomation path is implemented but not exercised (comtypes not installed on host); Win32 ctypes fallback verified against a live Edge window.
