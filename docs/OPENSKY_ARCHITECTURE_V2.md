# OpenSky Architecture v2 — Ultra-Fast Local Inference (Mobile + Windows 11)

## 1. Contract (frozen)
- **Binary:** `.pkrdx` v2, 256-byte header `PKR2`, all sections 64-byte aligned, zero-copy `mmap` / `MapViewOfFile`.
- **Wire protocol:** OpenSky Local Protocol v2, strictly local-only:
  - in-process Android JNI (no `INTERNET` permission),
  - Windows Named Pipe `\\.\pipe\opensky_local`,
  - loopback HTTP/SSE `127.0.0.1:8788` (`/v2/health`, `/v2/decide_action`, `/v2/generate_stream`, `/v2/unlearn_secrets`).
- **No external runtime deps in `engine/`:** C++17 + OS native headers only.

## 2. Engine Modules
| File | Role |
| --- | --- |
| `engine/pocketradix/pkrdx_v2.hpp` | v2 header, section IDs, layout tags, split-half repack helper |
| `engine/pocketradix/opensky_protocol.hpp` | Protocol v2 endpoints, errors, JSON helpers |
| `engine/pocketradix/scratch_arena.hpp` | 64-byte aligned zero-malloc scratch arena |
| `engine/pocketradix/thread_pool.hpp` | Persistent work-stealing pool, big.LITTLE aware |
| `engine/pocketradix/kernels_arm64.hpp` | NEON DotProd Q4xQ8 GEMV (4-row blocked), RegLUT, FWHT/RMSNorm/RoPE/SwiGLU, scalar fallback |
| `engine/pocketradix/kernels_x86.hpp` | CPUID dispatch: AVX2+FMA / AVX-512 VNNI, 4-row GEMV, zero-point factoring |
| `engine/pocketradix/kernels_vulkan_igpu.hpp` | Dynamic `vulkan-1.dll` UMA zero-copy iGPU prefill/GEMV probe + dispatch |
| `engine/pocketradix/mmap_win32.hpp` | `MapViewOfFile` zero-copy loader + `PrefetchVirtualMemory` |
| `engine/pocketradix/async_nvme_win32.hpp` | IOCP overlapped 4 KiB NVMe arena (DMA-bus only) |
| `engine/pocketradix/backend_dispatch.hpp` | 50 ms startup probe choosing CPU/iGPU split |
| `engine/pocketradix/bpe_tokenizer.hpp` | Native C++17 BPE tokenizer |
| `engine/pocketradix/gui_jepa_native.hpp` | INT8 neural GUI-JEPA + calibrated gate |

## 3. Operators
- **Android (`android/`):** JNI inference on dedicated `HandlerThread` with 80 ms debounce, `BiometricPrompt` one-time nonce, `onTrimMemory` `MADV_DONTNEED`, thermal governor, zero network permission.
- **Windows 11 (`engine/win11/` + `skydive/`):** `WindowsUIABackend` (IUIAutomation COM + fallback), Win32 layered click-through overlay + low-level hooks (<1 ms takeover), loopback-only daemon `opensky_win_daemon.exe`, HUD telemetry.

## 4. Honesty Tagging
All benchmark JSON includes `measurement_type` (`real_hardware` | `cpu_dryrun` | `simulation`), git SHA, CPU model, compiler flags, timestamp.
