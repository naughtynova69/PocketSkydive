#pragma once
// Auto-Tuned Backend Dispatcher (Agent 3: win11-kernels)
// Runs a short first-boot micro-probe and picks the fastest CPU/iGPU split.
// On Windows 11: CPU AVX2/AVX-512 decode + optional Vulkan UMA iGPU prefill.

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "kernels_x86.hpp"
#include "kernels_arm64.hpp"
#include "mmap_win32.hpp"
#include "kernels_vulkan_igpu.hpp"

namespace pocketradix {

enum class DecodeBackend {
    SCALAR,
    ARM_NEON_DOTPROD,
    X86_AVX2,
    X86_AVX512_VNNI
};

enum class PrefillBackend {
    CPU,
    VULKAN_UMA_IGPU
};

struct DispatchDecision {
    DecodeBackend decode = DecodeBackend::SCALAR;
    PrefillBackend prefill = PrefillBackend::CPU;
    std::string decode_name = "SCALAR";
    std::string prefill_name = "CPU";
    std::string vulkan_status = "not probed";
    double probe_ms = 0.0;
    double scalar_probe_ms = 0.0;
    double simd_probe_ms = 0.0;
};

inline DispatchDecision select_backend(bool run_probe = true) {
    DispatchDecision d;
    using Clock = std::chrono::high_resolution_clock;

    // Vulkan probe (safe dynamic load; never throws/crashes on CPU-only hosts).
    vulkan_igpu::VulkanIgpuBackend igpu;
    bool igpu_ok = igpu.init();
    d.vulkan_status = igpu.status();

    if (!run_probe) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        x86::X86Backend xb = x86::select_x86_backend();
        if (xb == x86::X86Backend::AVX512_VNNI) { d.decode = DecodeBackend::X86_AVX512_VNNI; d.decode_name = "AVX-512+VNNI"; }
        else if (xb == x86::X86Backend::AVX2) { d.decode = DecodeBackend::X86_AVX2; d.decode_name = "AVX2+FMA"; }
#elif defined(__aarch64__) || defined(__ARM_NEON)
        d.decode = DecodeBackend::ARM_NEON_DOTPROD;
        d.decode_name = arm64::backend_name();
#endif
        if (igpu_ok && igpu.prefill_gemm_supported()) {
            d.prefill = PrefillBackend::VULKAN_UMA_IGPU;
            d.prefill_name = "Vulkan UMA iGPU";
        }
        return d;
    }

    // Synthetic probe matrix: 64 rows x 512 cols, group_size 32.
    const int out_dim = 64, in_dim = 512, gs = 32;
    const int n_groups = in_dim / gs;
    std::vector<uint8_t> packed(static_cast<size_t>(out_dim) * (in_dim / 2));
    std::vector<float> scales(static_cast<size_t>(out_dim) * n_groups, 0.02f);
    std::vector<float> zeros(static_cast<size_t>(out_dim) * n_groups, -0.1f);
    for (size_t i = 0; i < packed.size(); ++i) packed[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
    std::vector<float> x(static_cast<size_t>(in_dim)), y(static_cast<size_t>(out_dim));
    for (int i = 0; i < in_dim; ++i) x[i] = std::sin(static_cast<float>(i) * 0.017f);
    volatile double sink = 0.0;
    const int iters = 40;
    auto t0 = Clock::now();
    for (int iter = 0; iter < iters; ++iter) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        x86::Q4MatrixView mv{out_dim, in_dim, gs, n_groups, packed.data(), scales.data(), zeros.data()};
        x86::gemv_w4a16_scalar(mv, x.data(), y.data());
#else
        arm64::Q4MatrixView mv{out_dim, in_dim, gs, n_groups, packed.data(), scales.data(), zeros.data()};
        arm64::gemv_w4a16_scalar(mv, x.data(), y.data());
#endif
        sink += y[iter % out_dim];
    }
    auto t1 = Clock::now();
    for (int iter = 0; iter < iters; ++iter) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        x86::Q4MatrixView mv{out_dim, in_dim, gs, n_groups, packed.data(), scales.data(), zeros.data()};
        x86::gemv_w4a16(mv, x.data(), y.data());
#else
        arm64::Q4MatrixView mv{out_dim, in_dim, gs, n_groups, packed.data(), scales.data(), zeros.data()};
        arm64::gemv_w4a16(mv, x.data(), y.data());
#endif
        sink += y[iter % out_dim];
    }
    (void)sink;
    auto t2 = Clock::now();
    d.scalar_probe_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    d.simd_probe_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    d.probe_ms = d.scalar_probe_ms + d.simd_probe_ms;

    DispatchDecision base = select_backend(false);
    // Choose SIMD unless it is unexpectedly slower than scalar by > 1.5x.
    if (d.simd_probe_ms <= d.scalar_probe_ms * 1.5) {
        d.decode = base.decode;
        d.decode_name = base.decode_name;
    } else {
        d.decode = DecodeBackend::SCALAR;
        d.decode_name = "SCALAR";
    }
    d.prefill = base.prefill;
    d.prefill_name = base.prefill_name;
    return d;
}

inline std::string dispatch_summary_json(const DispatchDecision& d) {
    std::string o = "{";
    o += "\"decode_backend\":\"" + d.decode_name + "\"";
    o += ",\"prefill_backend\":\"" + d.prefill_name + "\"";
    o += ",\"vulkan_status\":\"" + d.vulkan_status + "\"";
    o += ",\"probe_ms\":" + std::to_string(d.probe_ms);
    o += ",\"scalar_probe_ms\":" + std::to_string(d.scalar_probe_ms);
    o += ",\"simd_probe_ms\":" + std::to_string(d.simd_probe_ms);
    o += "}";
    return o;
}

} // namespace pocketradix
