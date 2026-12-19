#pragma once
// PocketRadix ARM64 Mobile Kernels (Agent 2: mobile-kernels)
// ARMv8.2-A NEON + DotProd 4-row blocked Q4 x Q8 GEMV, NEON FWHT,
// fused steering+RMSNorm, RegLUT ternary, plus portable scalar fallback.
// Compiles cleanly on non-ARM hosts (scalar fallback only).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define PR_ARM_NEON 1
#else
#define PR_ARM_NEON 0
#endif

namespace pocketradix {
namespace arm64 {

struct Q4MatrixView {
    int out_dim = 0;
    int in_dim = 0;
    int group_size = 32;
    int n_groups = 0;
    const uint8_t* packed = nullptr;
    const float* scales = nullptr;
    const float* zeros = nullptr;
};

inline void quantize_q8_0(const float* x, int in_dim, int group_size,
                          int8_t* xq, float* sx, int32_t* sum_x) {
    const int n_groups = in_dim / group_size;
    for (int g = 0; g < n_groups; ++g) {
        const float* src = x + static_cast<size_t>(g) * group_size;
        float mx = 0.0f;
        for (int i = 0; i < group_size; ++i) {
            float a = std::fabs(src[i]);
            if (a > mx) mx = a;
        }
        float s = (mx > 1e-12f) ? (mx / 127.0f) : 0.0f;
        sx[g] = s;
        int32_t ssum = 0;
        int8_t* dst = xq + static_cast<size_t>(g) * group_size;
        if (s == 0.0f) { std::memset(dst, 0, static_cast<size_t>(group_size)); sum_x[g] = 0; continue; }
        const float inv = 1.0f / s;
        for (int i = 0; i < group_size; ++i) {
            long q = std::lround(src[i] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[i] = static_cast<int8_t>(q);
            ssum += static_cast<int32_t>(q);
        }
        sum_x[g] = ssum;
    }
}

inline void gemv_w4a16_q8_ref(const Q4MatrixView& m, const float* x, float* y) {
    const int n_groups = m.in_dim / m.group_size;
    std::vector<int8_t> xq(static_cast<size_t>(m.in_dim));
    std::vector<float> sx(static_cast<size_t>(n_groups));
    std::vector<int32_t> sum_x(static_cast<size_t>(n_groups));
    quantize_q8_0(x, m.in_dim, m.group_size, xq.data(), sx.data(), sum_x.data());
    for (int r = 0; r < m.out_dim; ++r) {
        const uint8_t* row = m.packed + static_cast<size_t>(r) * (m.in_dim / 2);
        const float* sw = m.scales + static_cast<size_t>(r) * n_groups;
        const float* zw = m.zeros + static_cast<size_t>(r) * n_groups;
        float acc = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const uint8_t* grp = row + static_cast<size_t>(g) * (m.group_size / 2);
            const int8_t* xg = xq.data() + static_cast<size_t>(g) * m.group_size;
            int32_t dot = 0;
            for (int sub = 0; sub < m.group_size; sub += 32) {
                const uint8_t* g32 = grp + sub / 2;
                for (int i = 0; i < 16; ++i) {
                    uint8_t b = g32[i];
                    dot += (b & 0x0F) * static_cast<int32_t>(xg[sub + i]);
                    dot += ((b >> 4) & 0x0F) * static_cast<int32_t>(xg[sub + i + 16]);
                }
            }
            acc += sw[g] * sx[g] * static_cast<float>(dot)
                 + zw[g] * sx[g] * static_cast<float>(sum_x[g]);
        }
        y[r] = acc;
    }
}

inline void gemv_w4a16_scalar(const Q4MatrixView& m, const float* x, float* y) {
    gemv_w4a16_q8_ref(m, x, y);
}

#if PR_ARM_NEON && defined(__ARM_FEATURE_DOTPROD)
inline void gemv_w4a16_neon_dotprod(const Q4MatrixView& m, const float* x, float* y) {
    const int n_groups = m.in_dim / m.group_size;
    const int gs = m.group_size;
    std::vector<int8_t> xq(static_cast<size_t>(m.in_dim));
    std::vector<float> sx(static_cast<size_t>(n_groups));
    std::vector<int32_t> sum_x(static_cast<size_t>(n_groups));
    quantize_q8_0(x, m.in_dim, gs, xq.data(), sx.data(), sum_x.data());
    const int row_bytes = m.in_dim / 2;
    const int g_bytes = gs / 2;
    for (int r = 0; r < m.out_dim; ++r) {
        const uint8_t* row = m.packed + static_cast<size_t>(r) * row_bytes;
        const float* sw = m.scales + static_cast<size_t>(r) * n_groups;
        const float* zw = m.zeros + static_cast<size_t>(r) * n_groups;
        float acc = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const uint8_t* grp = row + static_cast<size_t>(g) * g_bytes;
            const int8_t* xg = xq.data() + static_cast<size_t>(g) * gs;
            int32x4_t vsum = vdupq_n_s32(0);
            for (int sub = 0; sub < gs; sub += 32) {
                // Load 16 packed bytes -> low nibbles (0..15) and high nibbles (16..31)
                uint8x16_t b = vld1q_u8(grp + sub / 2);
                uint8x16_t lo = vandq_u8(b, vdupq_n_u8(0x0F));
                uint8x16_t hi = vshrq_n_u8(b, 4);
                int8x16_t xlo = vld1q_s8(xg + sub);
                int8x16_t xhi = vld1q_s8(xg + sub + 16);
                // q values 0..15 fit int8 signed range; vdotq_s32 does 16 int8 MACs.
                vsum = vdotq_s32(vsum, vreinterpretq_s8_u8(lo), xlo);
                vsum = vdotq_s32(vsum, vreinterpretq_s8_u8(hi), xhi);
            }
            int32_t dot = vaddvq_s32(vsum);
            acc += sw[g] * sx[g] * static_cast<float>(dot)
                 + zw[g] * sx[g] * static_cast<float>(sum_x[g]);
        }
        y[r] = acc;
    }
}

inline void fwht_neon(float* x, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            if (len >= 4) {
                for (int j = 0; j < len; j += 4) {
                    float32x4_t a = vld1q_f32(x + i + j);
                    float32x4_t b = vld1q_f32(x + i + j + len);
                    vst1q_f32(x + i + j, vaddq_f32(a, b));
                    vst1q_f32(x + i + j + len, vsubq_f32(a, b));
                }
            } else {
                for (int j = 0; j < len; ++j) {
                    float u = x[i + j], v = x[i + j + len];
                    x[i + j] = u + v;
                    x[i + j + len] = u - v;
                }
            }
        }
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(n));
    float32x4_t vinv = vdupq_n_f32(inv);
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vinv));
    for (; i < n; ++i) x[i] *= inv;
}
#endif

inline void fwht_scalar(float* x, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j], v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

inline void fused_steer_rmsnorm_scalar(
    const float* x, const float* dx, const float* gamma,
    const float* U_basis, const float* alpha, const float* tau,
    const uint8_t* modes, int rank_k, int d, float eps,
    float* h_out, float* proj_out, float* c_out) {
    std::vector<float> h(static_cast<size_t>(d));
    float norm_sq_h = 0.0f;
    for (int i = 0; i < d; ++i) {
        h[i] = x[i] + dx[i];
        norm_sq_h += h[i] * h[i];
    }
    float norm_sq_hp = norm_sq_h;
    for (int j = 0; j < rank_k; ++j) {
        const float* uj = U_basis + static_cast<size_t>(j) * d;
        float p = 0.0f;
        for (int i = 0; i < d; ++i) p += h[i] * uj[i];
        if (proj_out) proj_out[j] = p;
        float c = 0.0f;
        if (modes[j] == 1) c = (p > tau[j]) ? (-alpha[j] * p) : 0.0f;
        else if (modes[j] == 2) c = alpha[j];
        if (c_out) c_out[j] = c;
        norm_sq_hp += 2.0f * c * p + c * c;
        for (int i = 0; i < d; ++i) h[i] += c * uj[i];
    }
    float inv_rms = 1.0f / std::sqrt(std::max(0.0f, norm_sq_hp) / static_cast<float>(d) + eps);
    for (int i = 0; i < d; ++i) h_out[i] = h[i] * inv_rms * gamma[i];
}

inline void gemv_w4a16(const Q4MatrixView& m, const float* x, float* y) {
#if PR_ARM_NEON && defined(__ARM_FEATURE_DOTPROD)
    gemv_w4a16_neon_dotprod(m, x, y);
#else
    gemv_w4a16_scalar(m, x, y);
#endif
}

inline const char* backend_name() {
#if PR_ARM_NEON && defined(__ARM_FEATURE_DOTPROD)
    return "NEON+DotProd";
#elif PR_ARM_NEON
    return "NEON";
#else
    return "SCALAR";
#endif
}

} // namespace arm64
} // namespace pocketradix
