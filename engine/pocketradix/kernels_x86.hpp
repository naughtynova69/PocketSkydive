#pragma once
// PocketRadix x86_64 SIMD Kernels (Agent 3: win11-kernels)
// Runtime CPUID dispatch: AVX2+FMA baseline, optional AVX-512+VNNI path.
// Split-half Q4_0 packing: byte i = (w[i] & 0xF) | ((w[i+16] & 0xF) << 4).
// Algebraic zero-point factoring:
//   sum_g (s_w*q + z_w) * x  ~=  s_w*s_x*sum(q*x_q) + z_w*s_x*sum(x_q)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define PR_X86 1
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#else
#define PR_X86 0
#endif

namespace pocketradix {
namespace x86 {

struct CpuFeatures {
    bool sse2 = false;
    bool avx = false;
    bool avx2 = false;
    bool fma = false;
    bool avx512f = false;
    bool avx512vnni = false;
    bool f16c = false;
};

inline void cpuid_raw(unsigned leaf, unsigned subleaf,
                       unsigned& eax, unsigned& ebx, unsigned& ecx, unsigned& edx) {
#if PR_X86 && (defined(__GNUC__) || defined(__clang__))
    unsigned a = leaf, b = 0, c = subleaf, d = 0;
    __asm__ __volatile__("cpuid" : "+a"(a), "=b"(b), "+c"(c), "=d"(d));
    eax = a; ebx = b; ecx = c; edx = d;
#elif PR_X86 && defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    eax = static_cast<unsigned>(regs[0]);
    ebx = static_cast<unsigned>(regs[1]);
    ecx = static_cast<unsigned>(regs[2]);
    edx = static_cast<unsigned>(regs[3]);
#else
    eax = ebx = ecx = edx = 0;
#endif
}

inline CpuFeatures detect_cpu_features() {
    CpuFeatures f;
#if PR_X86
    unsigned max_leaf = 0, b0 = 0, c0 = 0, d0 = 0;
    cpuid_raw(0, 0, max_leaf, b0, c0, d0);
    if (max_leaf >= 1) {
        unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
        cpuid_raw(1, 0, eax, ebx, ecx, edx);
        f.sse2 = (edx & (1u << 26)) != 0;
        f.avx = (ecx & (1u << 28)) != 0;
        f.fma = (ecx & (1u << 12)) != 0;
        f.f16c = (ecx & (1u << 29)) != 0;
        bool osxsave = (ecx & (1u << 27)) != 0;
        bool os_avx = false;
        if (f.avx && osxsave) {
#if defined(__GNUC__) || defined(__clang__)
            unsigned lo = 0, hi = 0;
            __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
            unsigned long long xcr0 = (static_cast<unsigned long long>(hi) << 32) | lo;
            os_avx = (xcr0 & 0x6) == 0x6;
#else
            os_avx = true;
#endif
        }
        if (f.avx && os_avx && max_leaf >= 7) {
            unsigned a7 = 0, b7 = 0, c7 = 0, d7 = 0;
            cpuid_raw(7, 0, a7, b7, c7, d7);
            f.avx2 = (b7 & (1u << 5)) != 0;
            f.avx512f = (b7 & (1u << 16)) != 0;
            f.avx512vnni = (c7 & (1u << 11)) != 0;
        }
    }
#endif
    return f;
}

inline const CpuFeatures& cpu_features() {
    static CpuFeatures f = detect_cpu_features();
    return f;
}

// ---------------------------------------------------------------------------
// Split-half Q4_0 reference implementations (scalar, portable, bit-exact)
// ---------------------------------------------------------------------------
struct Q4MatrixView {
    int out_dim = 0;
    int in_dim = 0;
    int group_size = 32;
    int n_groups = 0;
    const uint8_t* packed = nullptr; // [out_dim * in_dim/2]
    const float* scales = nullptr;   // [out_dim * n_groups]
    const float* zeros = nullptr;    // [out_dim * n_groups]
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
        if (s == 0.0f) {
            std::memset(dst, 0, static_cast<size_t>(group_size));
            sum_x[g] = 0;
            continue;
        }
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

// Reference: dequantize full precision and multiply by original x (true accuracy ref).
inline void gemv_w4a16_fp32_ref(const Q4MatrixView& m, const float* x, float* y) {
    const int n_groups = m.in_dim / m.group_size;
    for (int r = 0; r < m.out_dim; ++r) {
        const uint8_t* row = m.packed + static_cast<size_t>(r) * (m.in_dim / 2);
        const float* sw = m.scales + static_cast<size_t>(r) * n_groups;
        const float* zw = m.zeros + static_cast<size_t>(r) * n_groups;
        float acc = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const uint8_t* grp = row + static_cast<size_t>(g) * (m.group_size / 2);
            const float* xg = x + static_cast<size_t>(g) * m.group_size;
            float s = sw[g], z = zw[g];
            for (int sub = 0; sub < m.group_size; sub += 32) {
                const uint8_t* g32 = grp + sub / 2;
                for (int i = 0; i < 16; ++i) {
                    uint8_t b = g32[i];
                    int qlo = b & 0x0F;
                    int qhi = (b >> 4) & 0x0F;
                    acc += (s * qlo + z) * xg[sub + i];
                    acc += (s * qhi + z) * xg[sub + i + 16];
                }
            }
        }
        y[r] = acc;
    }
}

// Reference: same Q8_0 activation quantization + algebraic factoring as SIMD.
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
                    int qlo = b & 0x0F;
                    int qhi = (b >> 4) & 0x0F;
                    dot += qlo * static_cast<int32_t>(xg[sub + i]);
                    dot += qhi * static_cast<int32_t>(xg[sub + i + 16]);
                }
            }
            acc += sw[g] * sx[g] * static_cast<float>(dot)
                 + zw[g] * sx[g] * static_cast<float>(sum_x[g]);
        }
        y[r] = acc;
    }
}

// Portable scalar implementation (guaranteed bit-identical to q8_ref).
inline void gemv_w4a16_scalar(const Q4MatrixView& m, const float* x, float* y) {
    gemv_w4a16_q8_ref(m, x, y);
}

// ---------------------------------------------------------------------------
// AVX2 + FMA path (4-row register-blocked Q4 x Q8 GEMV)
// ---------------------------------------------------------------------------
#if PR_X86 && (defined(__GNUC__) || defined(__clang__))
#define PR_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define PR_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
#else
#define PR_TARGET_AVX2
#define PR_TARGET_AVX512
#endif

#if PR_X86 && (defined(__GNUC__) || defined(__clang__))

PR_TARGET_AVX2 inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

// Accumulate one 32-element group dot product for one row into int32.
PR_TARGET_AVX2 inline int32_t dot_group_avx2(const uint8_t* grp16, const int8_t* xq32) {
    __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(grp16));
    __m128i mask = _mm_set1_epi8(0x0F);
    __m128i lo = _mm_and_si128(b, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), mask);
    __m256i w = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq32));
    __m256i prod = _mm256_maddubs_epi16(w, xv);
    __m256i ones = _mm256_set1_epi16(1);
    __m256i sums = _mm256_madd_epi16(prod, ones);
    return hsum_epi32_avx2(sums);
}

PR_TARGET_AVX2 inline void gemv_w4a16_avx2(const Q4MatrixView& m, const float* x, float* y) {
    const int n_groups = m.in_dim / m.group_size;
    const int gs = m.group_size;
    // Stack-buffered for typical dims; heap fallback for large.
    const int in_dim = m.in_dim;
    std::vector<int8_t> xq_buf;
    std::vector<float> sx_buf;
    std::vector<int32_t> sumx_buf;
    int8_t* xq = nullptr; float* sx = nullptr; int32_t* sum_x = nullptr;
    int8_t xq_stack[4096];
    float sx_stack[256];
    int32_t sumx_stack[256];
    if (in_dim <= 4096 && n_groups <= 256) {
        xq = xq_stack; sx = sx_stack; sum_x = sumx_stack;
    } else {
        xq_buf.resize(static_cast<size_t>(in_dim));
        sx_buf.resize(static_cast<size_t>(n_groups));
        sumx_buf.resize(static_cast<size_t>(n_groups));
        xq = xq_buf.data(); sx = sx_buf.data(); sum_x = sumx_buf.data();
    }
    quantize_q8_0(x, in_dim, gs, xq, sx, sum_x);

    const int row_bytes = in_dim / 2;
    const int g_bytes = gs / 2;
    int r = 0;
    for (; r + 3 < m.out_dim; r += 4) {
        const uint8_t* r0 = m.packed + static_cast<size_t>(r + 0) * row_bytes;
        const uint8_t* r1 = m.packed + static_cast<size_t>(r + 1) * row_bytes;
        const uint8_t* r2 = m.packed + static_cast<size_t>(r + 2) * row_bytes;
        const uint8_t* r3 = m.packed + static_cast<size_t>(r + 3) * row_bytes;
        const float* s0 = m.scales + static_cast<size_t>(r + 0) * n_groups;
        const float* s1 = m.scales + static_cast<size_t>(r + 1) * n_groups;
        const float* s2 = m.scales + static_cast<size_t>(r + 2) * n_groups;
        const float* s3 = m.scales + static_cast<size_t>(r + 3) * n_groups;
        const float* z0 = m.zeros + static_cast<size_t>(r + 0) * n_groups;
        const float* z1 = m.zeros + static_cast<size_t>(r + 1) * n_groups;
        const float* z2 = m.zeros + static_cast<size_t>(r + 2) * n_groups;
        const float* z3 = m.zeros + static_cast<size_t>(r + 3) * n_groups;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int g = 0; g < n_groups; ++g) {
            const int8_t* xg = xq + static_cast<size_t>(g) * gs;
            const float sxg = sx[g];
            const int32_t sumxg = sum_x[g];
            const size_t goff = static_cast<size_t>(g) * g_bytes;
            if (gs == 32) {
                int32_t d0 = dot_group_avx2(r0 + goff, xg);
                int32_t d1 = dot_group_avx2(r1 + goff, xg);
                int32_t d2 = dot_group_avx2(r2 + goff, xg);
                int32_t d3 = dot_group_avx2(r3 + goff, xg);
                a0 += s0[g] * sxg * static_cast<float>(d0) + z0[g] * sxg * static_cast<float>(sumxg);
                a1 += s1[g] * sxg * static_cast<float>(d1) + z1[g] * sxg * static_cast<float>(sumxg);
                a2 += s2[g] * sxg * static_cast<float>(d2) + z2[g] * sxg * static_cast<float>(sumxg);
                a3 += s3[g] * sxg * static_cast<float>(d3) + z3[g] * sxg * static_cast<float>(sumxg);
            } else {
                // Generic group size (e.g. 128): sum 32-element sub-blocks.
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                for (int sub = 0; sub < gs; sub += 32) {
                    const uint8_t* p0 = r0 + goff + sub / 2;
                    const uint8_t* p1 = r1 + goff + sub / 2;
                    const uint8_t* p2 = r2 + goff + sub / 2;
                    const uint8_t* p3 = r3 + goff + sub / 2;
                    d0 += dot_group_avx2(p0, xg + sub);
                    d1 += dot_group_avx2(p1, xg + sub);
                    d2 += dot_group_avx2(p2, xg + sub);
                    d3 += dot_group_avx2(p3, xg + sub);
                }
                a0 += s0[g] * sxg * static_cast<float>(d0) + z0[g] * sxg * static_cast<float>(sumxg);
                a1 += s1[g] * sxg * static_cast<float>(d1) + z1[g] * sxg * static_cast<float>(sumxg);
                a2 += s2[g] * sxg * static_cast<float>(d2) + z2[g] * sxg * static_cast<float>(sumxg);
                a3 += s3[g] * sxg * static_cast<float>(d3) + z3[g] * sxg * static_cast<float>(sumxg);
            }
        }
        y[r + 0] = a0; y[r + 1] = a1; y[r + 2] = a2; y[r + 3] = a3;
    }
    for (; r < m.out_dim; ++r) {
        const uint8_t* row = m.packed + static_cast<size_t>(r) * row_bytes;
        const float* sw = m.scales + static_cast<size_t>(r) * n_groups;
        const float* zw = m.zeros + static_cast<size_t>(r) * n_groups;
        float acc = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const int8_t* xg = xq + static_cast<size_t>(g) * gs;
            int32_t dot = 0;
            for (int sub = 0; sub < gs; sub += 32) {
                dot += dot_group_avx2(row + static_cast<size_t>(g) * g_bytes + sub / 2, xg + sub);
            }
            acc += sw[g] * sx[g] * static_cast<float>(dot)
                 + zw[g] * sx[g] * static_cast<float>(sum_x[g]);
        }
        y[r] = acc;
    }
}

// AVX-512 VNNI path (only compiled when toolchain supports it).
#if defined(__AVX512VNNI__) || defined(__AVX512VNNI__)
#if defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__AVX512BW__)
PR_TARGET_AVX512 inline int32_t hsum_epi32_avx512(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

PR_TARGET_AVX512 inline int32_t dot_group_avx512_vnni(const uint8_t* grp16, const int8_t* xq32) {
    __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(grp16));
    __m128i mask = _mm_set1_epi8(0x0F);
    __m128i lo = _mm_and_si128(b, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), mask);
    __m256i w = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq32));
    __m256i acc = _mm256_setzero_si256();
    acc = _mm256_dpbusd_epi32(acc, w, xv);
    return hsum_epi32_avx512(acc);
}

PR_TARGET_AVX512 inline void gemv_w4a16_avx512_vnni(const Q4MatrixView& m, const float* x, float* y) {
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
            const int8_t* xg = xq.data() + static_cast<size_t>(g) * gs;
            int32_t dot = 0;
            for (int sub = 0; sub < gs; sub += 32) {
                dot += dot_group_avx512_vnni(row + static_cast<size_t>(g) * g_bytes + sub / 2, xg + sub);
            }
            acc += sw[g] * sx[g] * static_cast<float>(dot)
                 + zw[g] * sx[g] * static_cast<float>(sum_x[g]);
        }
        y[r] = acc;
    }
}
#endif
#endif

// ---------------------------------------------------------------------------
// Vectorized primitives: FWHT, fused steering+RMSNorm, SwiGLU, RoPE
// ---------------------------------------------------------------------------
PR_TARGET_AVX2 inline void fwht_avx2(float* x, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            if (len >= 8) {
                for (int j = 0; j < len; j += 8) {
                    __m256 a = _mm256_loadu_ps(x + i + j);
                    __m256 b = _mm256_loadu_ps(x + i + j + len);
                    _mm256_storeu_ps(x + i + j, _mm256_add_ps(a, b));
                    _mm256_storeu_ps(x + i + j + len, _mm256_sub_ps(a, b));
                }
            } else {
                for (int j = 0; j < len; ++j) {
                    float u = x[i + j];
                    float v = x[i + j + len];
                    x[i + j] = u + v;
                    x[i + j + len] = u - v;
                }
            }
        }
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(n));
    __m256 vinv = _mm256_set1_ps(inv);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(x + i, _mm256_mul_ps(v, vinv));
    }
    for (; i < n; ++i) x[i] *= inv;
}

PR_TARGET_AVX2 inline void fused_steer_rmsnorm_avx2(
    const float* x, const float* dx, const float* gamma,
    const float* U_basis, const float* alpha, const float* tau,
    const uint8_t* modes, int rank_k, int d, float eps,
    float* h_out, float* proj_out, float* c_out) {
    // h = x + dx
    std::vector<float> h(static_cast<size_t>(d));
    __m256 veps = _mm256_set1_ps(eps);
    for (int i = 0; i < d; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vd = _mm256_loadu_ps(dx + i);
        _mm256_storeu_ps(h.data() + i, _mm256_add_ps(vx, vd));
    }
    float norm_sq_h = 0.0f;
    for (int i = 0; i < d; i += 8) {
        __m256 v = _mm256_loadu_ps(h.data() + i);
        __m256 sq = _mm256_mul_ps(v, v);
        __m128 lo = _mm256_castps256_ps128(sq);
        __m128 hi = _mm256_extractf128_ps(sq, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
        norm_sq_h += _mm_cvtss_f32(s);
    }
    float norm_sq_hp = norm_sq_h;
    for (int j = 0; j < rank_k; ++j) {
        const float* uj = U_basis + static_cast<size_t>(j) * d;
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < d; i += 8) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(h.data() + i), _mm256_loadu_ps(uj + i), acc);
        }
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
        float p = _mm_cvtss_f32(s);
        if (proj_out) proj_out[j] = p;
        float c = 0.0f;
        if (modes[j] == 1) { c = (p > tau[j]) ? (-alpha[j] * p) : 0.0f; }
        else if (modes[j] == 2) { c = alpha[j]; }
        if (c_out) c_out[j] = c;
        norm_sq_hp += 2.0f * c * p + c * c;
        __m256 vc = _mm256_set1_ps(c);
        for (int i = 0; i < d; i += 8) {
            __m256 vh = _mm256_loadu_ps(h.data() + i);
            __m256 vu = _mm256_loadu_ps(uj + i);
            _mm256_storeu_ps(h.data() + i, _mm256_fmadd_ps(vc, vu, vh));
        }
    }
    float inv_rms = 1.0f / std::sqrt(std::max(0.0f, norm_sq_hp) / static_cast<float>(d) + eps);
    __m256 vscale = _mm256_set1_ps(inv_rms);
    for (int i = 0; i < d; i += 8) {
        __m256 vh = _mm256_loadu_ps(h.data() + i);
        __m256 vg = _mm256_loadu_ps(gamma + i);
        _mm256_storeu_ps(h_out + i, _mm256_mul_ps(_mm256_mul_ps(vh, vscale), vg));
    }
}

PR_TARGET_AVX2 inline void swiglu_avx2(const float* gate, const float* up, float* out, int n) {
    for (int i = 0; i < n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        // silu(g) = g / (1 + exp(-g))
        __m256 ng = _mm256_sub_ps(_mm256_setzero_ps(), g);
        __m256 ex = _mm256_min_ps(_mm256_max_ps(ng, _mm256_set1_ps(-80.0f)), _mm256_set1_ps(80.0f));
        // scalar exp fallback per lane for portability
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, ex);
        for (int k = 0; k < 8; ++k) tmp[k] = 1.0f / (1.0f + std::exp(tmp[k]));
        __m256 sig = _mm256_load_ps(tmp);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(g, sig), u));
    }
}

PR_TARGET_AVX2 inline void rope_avx2(float* vec, int head_dim, int pos, float theta) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        float freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
        float ang = static_cast<float>(pos) * freq;
        float c = std::cos(ang), s = std::sin(ang);
        float a = vec[i], b = vec[i + half];
        vec[i] = a * c - b * s;
        vec[i + half] = a * s + b * c;
    }
}
#endif // x86 intrinsics

// ---------------------------------------------------------------------------
// Dispatcher
// ---------------------------------------------------------------------------
enum class X86Backend { SCALAR, AVX2, AVX512_VNNI };

inline X86Backend select_x86_backend() {
    const CpuFeatures& f = cpu_features();
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512F__)
    if (f.avx512f && f.avx512vnni) return X86Backend::AVX512_VNNI;
#endif
    if (f.avx2) return X86Backend::AVX2;
    return X86Backend::SCALAR;
}

inline const char* backend_name(X86Backend b) {
    switch (b) {
        case X86Backend::AVX512_VNNI: return "AVX-512+VNNI";
        case X86Backend::AVX2: return "AVX2+FMA";
        default: return "SCALAR";
    }
}

inline void gemv_w4a16(const Q4MatrixView& m, const float* x, float* y) {
    X86Backend b = select_x86_backend();
#if PR_X86 && (defined(__GNUC__) || defined(__clang__))
    if (b == X86Backend::AVX2) { gemv_w4a16_avx2(m, x, y); return; }
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512F__)
    if (b == X86Backend::AVX512_VNNI) { gemv_w4a16_avx512_vnni(m, x, y); return; }
#endif
#endif
    gemv_w4a16_scalar(m, x, y);
}

// Ternary 1.58-bit RegLUT (4 trits per byte, base-3 packed 0/1/2 -> -1/0/+1)
inline void build_ternary_lut(int8_t lut[256][4]) {
    for (int b = 0; b < 256; ++b) {
        int v = b;
        for (int k = 0; k < 4; ++k) {
            int d = v % 3;
            v /= 3;
            lut[b][k] = static_cast<int8_t>(d - 1);
        }
    }
}

inline void gemv_ternary_scalar(int out_dim, int in_dim, const uint8_t* packed,
                                const float* row_scales, const float* x, float* y) {
    static int8_t lut[256][4];
    static bool init = false;
    if (!init) { build_ternary_lut(lut); init = true; }
    const int G = in_dim / 4;
    for (int r = 0; r < out_dim; ++r) {
        const uint8_t* row = packed + static_cast<size_t>(r) * G;
        float acc = 0.0f;
        for (int g = 0; g < G; ++g) {
            const int8_t* t = lut[row[g]];
            acc += t[0] * x[4 * g + 0] + t[1] * x[4 * g + 1]
                 + t[2] * x[4 * g + 2] + t[3] * x[4 * g + 3];
        }
        y[r] = acc * row_scales[r];
    }
}

// ---------------------------------------------------------------------------
// FP16-stats variants for .pkrdx v2 runtime (scales/zeros stored as FP16)
// ---------------------------------------------------------------------------
inline float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            f = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

struct Q4MatrixViewF16 {
    int out_dim = 0;
    int in_dim = 0;
    int group_size = 32;
    int n_groups = 0;
    const uint8_t* packed = nullptr;
    const uint16_t* scales = nullptr;
    const uint16_t* zeros = nullptr;
};

inline void gemv_w4a16_f16_scalar(const Q4MatrixViewF16& m, const float* x, float* y) {
    const int n_groups = m.in_dim / m.group_size;
    std::vector<int8_t> xq(static_cast<size_t>(m.in_dim));
    std::vector<float> sx(static_cast<size_t>(n_groups));
    std::vector<int32_t> sum_x(static_cast<size_t>(n_groups));
    quantize_q8_0(x, m.in_dim, m.group_size, xq.data(), sx.data(), sum_x.data());
    const int row_bytes = m.in_dim / 2;
    const int g_bytes = m.group_size / 2;
    for (int r = 0; r < m.out_dim; ++r) {
        const uint8_t* row = m.packed + static_cast<size_t>(r) * row_bytes;
        float acc = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const uint8_t* grp = row + static_cast<size_t>(g) * g_bytes;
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
            const size_t sidx = static_cast<size_t>(r) * n_groups + g;
            float sw = f16_to_f32(m.scales[sidx]);
            float zw = f16_to_f32(m.zeros[sidx]);
            acc += sw * sx[g] * static_cast<float>(dot) + zw * sx[g] * static_cast<float>(sum_x[g]);
        }
        y[r] = acc;
    }
}

#if PR_X86 && (defined(__GNUC__) || defined(__clang__))
#define PR_TARGET_F16C __attribute__((target("avx2,fma,f16c")))
PR_TARGET_AVX2 inline void gemv_w4a16_f16_avx2_unused() {}

PR_TARGET_AVX2 inline void gemv_w4a16_f16_avx2(const Q4MatrixViewF16& m, const float* x, float* y) {
    const int n_groups = m.in_dim / m.group_size;
    const int gs = m.group_size;
    std::vector<int8_t> xq(static_cast<size_t>(m.in_dim));
    std::vector<float> sx(static_cast<size_t>(n_groups));
    std::vector<int32_t> sum_x(static_cast<size_t>(n_groups));
    quantize_q8_0(x, m.in_dim, gs, xq.data(), sx.data(), sum_x.data());
    const int row_bytes = m.in_dim / 2;
    const int g_bytes = gs / 2;
    int r = 0;
    for (; r + 3 < m.out_dim; r += 4) {
        const uint8_t* rows[4];
        for (int k = 0; k < 4; ++k) rows[k] = m.packed + static_cast<size_t>(r + k) * row_bytes;
        float a[4] = {0.f, 0.f, 0.f, 0.f};
        for (int g = 0; g < n_groups; ++g) {
            const int8_t* xg = xq.data() + static_cast<size_t>(g) * gs;
            const float sxg = sx[g];
            const int32_t sumxg = sum_x[g];
            const size_t goff = static_cast<size_t>(g) * g_bytes;
            for (int k = 0; k < 4; ++k) {
                int32_t d = 0;
                for (int sub = 0; sub < gs; sub += 32) {
                    d += dot_group_avx2(rows[k] + goff + sub / 2, xg + sub);
                }
                const size_t sidx = static_cast<size_t>(r + k) * n_groups + g;
                float sw = f16_to_f32(m.scales[sidx]);
                float zw = f16_to_f32(m.zeros[sidx]);
                a[k] += sw * sxg * static_cast<float>(d) + zw * sxg * static_cast<float>(sumxg);
            }
        }
        for (int k = 0; k < 4; ++k) y[r + k] = a[k];
    }
    for (; r < m.out_dim; ++r) {
        const uint8_t* row = m.packed + static_cast<size_t>(r) * row_bytes;
        float acc = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const int8_t* xg = xq.data() + static_cast<size_t>(g) * gs;
            int32_t dot = 0;
            for (int sub = 0; sub < gs; sub += 32) {
                dot += dot_group_avx2(row + static_cast<size_t>(g) * g_bytes + sub / 2, xg + sub);
            }
            const size_t sidx = static_cast<size_t>(r) * n_groups + g;
            float sw = f16_to_f32(m.scales[sidx]);
            float zw = f16_to_f32(m.zeros[sidx]);
            acc += sw * sx[g] * static_cast<float>(dot) + zw * sx[g] * static_cast<float>(sum_x[g]);
        }
        y[r] = acc;
    }
}

PR_TARGET_F16C inline float dot_f32_f16_avx2(const float* x, const uint16_t* row, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i));
        __m256 w = _mm256_cvtph_ps(h);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), w, acc);
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, acc);
    float sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; i < n; ++i) sum += x[i] * f16_to_f32(row[i]);
    return sum;
}
#endif

inline void gemv_w4a16_rows_scalar(
    const Q4MatrixView& m,
    const int8_t* xq, const float* sx, const int32_t* sum_x,
    float* y, int r_start, int r_end) {
    const int n_groups = m.in_dim / m.group_size;
    const int row_bytes = m.in_dim / 2;
    const int g_bytes = m.group_size / 2;
    for (int r = r_start; r < r_end; ++r) {
        const uint8_t* row = m.packed + static_cast<size_t>(r) * row_bytes;
        const float* sw = m.scales + static_cast<size_t>(r) * n_groups;
        const float* zw = m.zeros + static_cast<size_t>(r) * n_groups;
        float acc = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const uint8_t* grp = row + static_cast<size_t>(g) * g_bytes;
            const int8_t* xg = xq + static_cast<size_t>(g) * m.group_size;
            int32_t dot = 0;
            for (int sub = 0; sub < m.group_size; sub += 32) {
                const uint8_t* g32 = grp + sub / 2;
                for (int i = 0; i < 16; ++i) {
                    uint8_t b = g32[i];
                    dot += (b & 0x0F) * static_cast<int32_t>(xg[sub + i]);
                    dot += ((b >> 4) & 0x0F) * static_cast<int32_t>(xg[sub + i + 16]);
                }
            }
            acc += sw[g] * sx[g] * static_cast<float>(dot) + zw[g] * sx[g] * static_cast<float>(sum_x[g]);
        }
        y[r] = acc;
    }
}

#if PR_X86 && (defined(__GNUC__) || defined(__clang__))
PR_TARGET_AVX2 inline void gemv_w4a16_rows_avx2(
    const Q4MatrixView& m,
    const int8_t* xq, const float* sx, const int32_t* sum_x,
    float* y, int r_start, int r_end) {
    const int n_groups = m.in_dim / m.group_size;
    const int gs = m.group_size;
    const int row_bytes = m.in_dim / 2;
    const int g_bytes = gs / 2;
    int r = r_start;
    for (; r + 3 < r_end; r += 4) {
        const uint8_t* r0 = m.packed + static_cast<size_t>(r + 0) * row_bytes;
        const uint8_t* r1 = m.packed + static_cast<size_t>(r + 1) * row_bytes;
        const uint8_t* r2 = m.packed + static_cast<size_t>(r + 2) * row_bytes;
        const uint8_t* r3 = m.packed + static_cast<size_t>(r + 3) * row_bytes;
        const float* s0 = m.scales + static_cast<size_t>(r + 0) * n_groups;
        const float* s1 = m.scales + static_cast<size_t>(r + 1) * n_groups;
        const float* s2 = m.scales + static_cast<size_t>(r + 2) * n_groups;
        const float* s3 = m.scales + static_cast<size_t>(r + 3) * n_groups;
        const float* z0 = m.zeros + static_cast<size_t>(r + 0) * n_groups;
        const float* z1 = m.zeros + static_cast<size_t>(r + 1) * n_groups;
        const float* z2 = m.zeros + static_cast<size_t>(r + 2) * n_groups;
        const float* z3 = m.zeros + static_cast<size_t>(r + 3) * n_groups;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int g = 0; g < n_groups; ++g) {
            const int8_t* xg = xq + static_cast<size_t>(g) * gs;
            const float sxg = sx[g];
            const int32_t sumxg = sum_x[g];
            const size_t goff = static_cast<size_t>(g) * g_bytes;
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            for (int sub = 0; sub < gs; sub += 32) {
                d0 += dot_group_avx2(r0 + goff + sub / 2, xg + sub);
                d1 += dot_group_avx2(r1 + goff + sub / 2, xg + sub);
                d2 += dot_group_avx2(r2 + goff + sub / 2, xg + sub);
                d3 += dot_group_avx2(r3 + goff + sub / 2, xg + sub);
            }
            a0 += s0[g] * sxg * static_cast<float>(d0) + z0[g] * sxg * static_cast<float>(sumxg);
            a1 += s1[g] * sxg * static_cast<float>(d1) + z1[g] * sxg * static_cast<float>(sumxg);
            a2 += s2[g] * sxg * static_cast<float>(d2) + z2[g] * sxg * static_cast<float>(sumxg);
            a3 += s3[g] * sxg * static_cast<float>(d3) + z3[g] * sxg * static_cast<float>(sumxg);
        }
        y[r + 0] = a0; y[r + 1] = a1; y[r + 2] = a2; y[r + 3] = a3;
    }
    for (; r < r_end; ++r) {
        const uint8_t* row = m.packed + static_cast<size_t>(r) * row_bytes;
        const float* sw = m.scales + static_cast<size_t>(r) * n_groups;
        const float* zw = m.zeros + static_cast<size_t>(r) * n_groups;
        float acc = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const int8_t* xg = xq + static_cast<size_t>(g) * gs;
            int32_t dot = 0;
            for (int sub = 0; sub < gs; sub += 32) {
                dot += dot_group_avx2(row + static_cast<size_t>(g) * g_bytes + sub / 2, xg + sub);
            }
            acc += sw[g] * sx[g] * static_cast<float>(dot) + zw[g] * sx[g] * static_cast<float>(sum_x[g]);
        }
        y[r] = acc;
    }
}
#endif

inline void gemv_w4a16_rows(
    const Q4MatrixView& m,
    const int8_t* xq, const float* sx, const int32_t* sum_x,
    float* y, int r_start, int r_end) {
#if PR_X86 && (defined(__GNUC__) || defined(__clang__))
    if (cpu_features().avx2) { gemv_w4a16_rows_avx2(m, xq, sx, sum_x, y, r_start, r_end); return; }
#endif
    gemv_w4a16_rows_scalar(m, xq, sx, sum_x, y, r_start, r_end);
}

inline void gemv_w4a16_f16_rows_scalar(
    const Q4MatrixViewF16& m,
    const int8_t* xq, const float* sx, const int32_t* sum_x,
    float* y, int r_start, int r_end) {
    const int n_groups = m.in_dim / m.group_size;
    const int row_bytes = m.in_dim / 2;
    const int g_bytes = m.group_size / 2;
    for (int r = r_start; r < r_end; ++r) {
        const uint8_t* row = m.packed + static_cast<size_t>(r) * row_bytes;
        float acc = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const uint8_t* grp = row + static_cast<size_t>(g) * g_bytes;
            const int8_t* xg = xq + static_cast<size_t>(g) * m.group_size;
            int32_t dot = 0;
            for (int sub = 0; sub < m.group_size; sub += 32) {
                const uint8_t* g32 = grp + sub / 2;
                for (int i = 0; i < 16; ++i) {
                    uint8_t b = g32[i];
                    dot += (b & 0x0F) * static_cast<int32_t>(xg[sub + i]);
                    dot += ((b >> 4) & 0x0F) * static_cast<int32_t>(xg[sub + i + 16]);
                }
            }
            const size_t sidx = static_cast<size_t>(r) * n_groups + g;
            float sw = f16_to_f32(m.scales[sidx]);
            float zw = f16_to_f32(m.zeros[sidx]);
            acc += sw * sx[g] * static_cast<float>(dot) + zw * sx[g] * static_cast<float>(sum_x[g]);
        }
        y[r] = acc;
    }
}

#if PR_X86 && (defined(__GNUC__) || defined(__clang__))
PR_TARGET_AVX2 inline void gemv_w4a16_f16_rows_avx2(
    const Q4MatrixViewF16& m,
    const int8_t* xq, const float* sx, const int32_t* sum_x,
    float* y, int r_start, int r_end) {
    const int n_groups = m.in_dim / m.group_size;
    const int gs = m.group_size;
    const int row_bytes = m.in_dim / 2;
    const int g_bytes = gs / 2;
    int r = r_start;
    for (; r + 3 < r_end; r += 4) {
        const uint8_t* rows[4];
        for (int k = 0; k < 4; ++k) rows[k] = m.packed + static_cast<size_t>(r + k) * row_bytes;
        float a[4] = {0.f, 0.f, 0.f, 0.f};
        for (int g = 0; g < n_groups; ++g) {
            const int8_t* xg = xq + static_cast<size_t>(g) * gs;
            const float sxg = sx[g];
            const int32_t sumxg = sum_x[g];
            const size_t goff = static_cast<size_t>(g) * g_bytes;
            for (int k = 0; k < 4; ++k) {
                int32_t d = 0;
                for (int sub = 0; sub < gs; sub += 32) {
                    d += dot_group_avx2(rows[k] + goff + sub / 2, xg + sub);
                }
                const size_t sidx = static_cast<size_t>(r + k) * n_groups + g;
                float sw = f16_to_f32(m.scales[sidx]);
                float zw = f16_to_f32(m.zeros[sidx]);
                a[k] += sw * sxg * static_cast<float>(d) + zw * sxg * static_cast<float>(sumxg);
            }
        }
        for (int k = 0; k < 4; ++k) y[r + k] = a[k];
    }
    for (; r < r_end; ++r) {
        const uint8_t* row = m.packed + static_cast<size_t>(r) * row_bytes;
        float acc = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const int8_t* xg = xq + static_cast<size_t>(g) * gs;
            int32_t dot = 0;
            for (int sub = 0; sub < gs; sub += 32) {
                dot += dot_group_avx2(row + static_cast<size_t>(g) * g_bytes + sub / 2, xg + sub);
            }
            const size_t sidx = static_cast<size_t>(r) * n_groups + g;
            float sw = f16_to_f32(m.scales[sidx]);
            float zw = f16_to_f32(m.zeros[sidx]);
            acc += sw * sx[g] * static_cast<float>(dot) + zw * sx[g] * static_cast<float>(sum_x[g]);
        }
        y[r] = acc;
    }
}
#endif

inline void gemv_w4a16_f16_rows(
    const Q4MatrixViewF16& m,
    const int8_t* xq, const float* sx, const int32_t* sum_x,
    float* y, int r_start, int r_end) {
#if PR_X86 && (defined(__GNUC__) || defined(__clang__))
    if (cpu_features().avx2) { gemv_w4a16_f16_rows_avx2(m, xq, sx, sum_x, y, r_start, r_end); return; }
#endif
    gemv_w4a16_f16_rows_scalar(m, xq, sx, sum_x, y, r_start, r_end);
}

// FP32-activation dequant GEMV (no Q8 activation quantization) for exact HF parity.
inline void gemv_w4a16_f16_f32act_scalar(const Q4MatrixViewF16& m, const float* x, float* y) {
    const int n_groups = m.in_dim / m.group_size;
    const int row_bytes = m.in_dim / 2;
    const int g_bytes = m.group_size / 2;
    for (int r = 0; r < m.out_dim; ++r) {
        const uint8_t* row = m.packed + static_cast<size_t>(r) * row_bytes;
        float acc = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const uint8_t* grp = row + static_cast<size_t>(g) * g_bytes;
            const float* xg = x + static_cast<size_t>(g) * m.group_size;
            const size_t sidx = static_cast<size_t>(r) * n_groups + g;
            const float sw = f16_to_f32(m.scales[sidx]);
            const float zw = f16_to_f32(m.zeros[sidx]);
            for (int sub = 0; sub < m.group_size; sub += 32) {
                const uint8_t* g32 = grp + sub / 2;
                for (int i = 0; i < 16; ++i) {
                    uint8_t b = g32[i];
                    acc += (sw * static_cast<float>(b & 0x0F) + zw) * xg[sub + i];
                    acc += (sw * static_cast<float>((b >> 4) & 0x0F) + zw) * xg[sub + i + 16];
                }
            }
        }
        y[r] = acc;
    }
}

#if PR_X86 && (defined(__GNUC__) || defined(__clang__))
PR_TARGET_AVX2 inline float hsum_ps_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

PR_TARGET_AVX2 inline void gemv_w4a16_f16_f32act_avx2(const Q4MatrixViewF16& m, const float* x, float* y) {
    const int n_groups = m.in_dim / m.group_size;
    const int gs = m.group_size;
    const int row_bytes = m.in_dim / 2;
    const int g_bytes = gs / 2;
    const __m128i nibmask = _mm_set1_epi8(0x0F);
    for (int r = 0; r < m.out_dim; ++r) {
        const uint8_t* row = m.packed + static_cast<size_t>(r) * row_bytes;
        float acc = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const uint8_t* grp = row + static_cast<size_t>(g) * g_bytes;
            const float* xg = x + static_cast<size_t>(g) * gs;
            const size_t sidx = static_cast<size_t>(r) * n_groups + g;
            const float swv = f16_to_f32(m.scales[sidx]);
            const float zwv = f16_to_f32(m.zeros[sidx]);
            __m256 accv = _mm256_setzero_ps();
            __m256 accx = _mm256_setzero_ps();
            for (int sub = 0; sub < gs; sub += 32) {
                const uint8_t* g32 = grp + sub / 2;
                // elements 0..15 (low nibbles) and 16..31 (high nibbles)
                __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g32));
                __m128i lo = _mm_and_si128(b, nibmask);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), nibmask);
                for (int part = 0; part < 2; ++part) {
                    __m128i half = part == 0 ? lo : hi;
                    __m256i w0 = _mm256_cvtepu8_epi32(half);                            // bytes 0..7 -> 8 int32
                    __m256i w1 = _mm256_cvtepu8_epi32(_mm_srli_si128(half, 8));         // bytes 8..15 -> 8 int32
                    __m256 wf0 = _mm256_cvtepi32_ps(w0);
                    __m256 wf1 = _mm256_cvtepi32_ps(w1);
                    __m256 xv0 = _mm256_loadu_ps(xg + sub + part * 16);
                    __m256 xv1 = _mm256_loadu_ps(xg + sub + part * 16 + 8);
                    accv = _mm256_fmadd_ps(wf0, xv0, accv);
                    accv = _mm256_fmadd_ps(wf1, xv1, accv);
                    accx = _mm256_add_ps(accx, xv0);
                    accx = _mm256_add_ps(accx, xv1);
                }
            }
            acc += swv * hsum_ps_avx2(accv) + zwv * hsum_ps_avx2(accx);
        }
        y[r] = acc;
    }
}
#endif

inline void gemv_w4a16_f16_f32act(const Q4MatrixViewF16& m, const float* x, float* y) {
#if PR_X86 && (defined(__GNUC__) || defined(__clang__))
    const char* force_scalar = std::getenv("PR_FORCE_SCALAR");
    if (!force_scalar && cpu_features().avx2) { gemv_w4a16_f16_f32act_avx2(m, x, y); return; }
#endif
    gemv_w4a16_f16_f32act_scalar(m, x, y);
}

inline void gemv_w4a16_f16(const Q4MatrixViewF16& m, const float* x, float* y) {
#if PR_X86 && (defined(__GNUC__) || defined(__clang__))
    if (cpu_features().avx2) { gemv_w4a16_f16_avx2(m, x, y); return; }
#endif
    gemv_w4a16_f16_scalar(m, x, y);
}

inline float dot_f32_f16(const float* x, const uint16_t* row, int n) {
#if PR_X86 && (defined(__GNUC__) || defined(__clang__))
    if (cpu_features().avx2 && cpu_features().f16c) return dot_f32_f16_avx2(x, row, n);
#endif
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += x[i] * f16_to_f32(row[i]);
    return sum;
}

} // namespace x86
} // namespace pocketradix
