// Agent 7: verifier-security — SIMD & Kernel Bit-Verification Gate
// Build: g++ -std=c++17 -O2 -mavx2 -mfma -pthread engine/pocketradix/test_simd_parity.cpp -o build/test_simd_parity
#include "kernels_x86.hpp"
#include "scratch_arena.hpp"
#include "thread_pool.hpp"
#include "backend_dispatch.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace pocketradix;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("[FAIL] %s\n", msg); ++g_fail; } } while (0)

struct Q4Data {
    int out_dim, in_dim, gs, n_groups;
    std::vector<uint8_t> packed;
    std::vector<float> scales, zeros;
};

static Q4Data make_random_q4(int out_dim, int in_dim, int gs, uint32_t seed) {
    Q4Data d;
    d.out_dim = out_dim; d.in_dim = in_dim; d.gs = gs; d.n_groups = in_dim / gs;
    d.packed.assign(static_cast<size_t>(out_dim) * (in_dim / 2), 0);
    d.scales.assign(static_cast<size_t>(out_dim) * d.n_groups, 0.0f);
    d.zeros.assign(static_cast<size_t>(out_dim) * d.n_groups, 0.0f);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qd(0, 15);
    std::uniform_real_distribution<float> sd(0.004f, 0.012f);
    std::uniform_real_distribution<float> zd(-0.075f, -0.02f);
    for (int r = 0; r < out_dim; ++r) {
        for (int g = 0; g < d.n_groups; ++g) {
            d.scales[static_cast<size_t>(r) * d.n_groups + g] = sd(rng);
            d.zeros[static_cast<size_t>(r) * d.n_groups + g] = zd(rng);
            uint8_t* grp = d.packed.data() + static_cast<size_t>(r) * (in_dim / 2) + static_cast<size_t>(g) * (gs / 2);
            for (int i = 0; i < gs / 2; ++i) {
                uint8_t lo = static_cast<uint8_t>(qd(rng));
                uint8_t hi = static_cast<uint8_t>(qd(rng));
                grp[i] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
    return d;
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static void test_gemv_parity() {
    const int dims[][3] = {
        {1, 32, 32}, {3, 64, 32}, {5, 128, 32}, {7, 256, 32},
        {17, 512, 32}, {33, 512, 32}, {64, 1024, 32}, {13, 128, 128},
        {21, 512, 128}, {9, 256, 64}
    };
    const int n_cases = static_cast<int>(sizeof(dims) / sizeof(dims[0]));
    int passed = 0;
    float worst_q8 = 0.0f, worst_fp32 = 0.0f;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    for (int tc = 0; tc < n_cases; ++tc) {
        int out_dim = dims[tc][0], in_dim = dims[tc][1], gs = dims[tc][2];
        Q4Data d = make_random_q4(out_dim, in_dim, gs, static_cast<uint32_t>(1000 + tc));
        std::vector<float> x(static_cast<size_t>(in_dim));
        for (int i = 0; i < in_dim; ++i) x[i] = xd(rng);
        x86::Q4MatrixView mv{out_dim, in_dim, gs, in_dim / gs, d.packed.data(), d.scales.data(), d.zeros.data()};
        std::vector<float> y_fp(static_cast<size_t>(out_dim), 0.0f);
        std::vector<float> y_q8(static_cast<size_t>(out_dim), 0.0f);
        std::vector<float> y_simd(static_cast<size_t>(out_dim), 0.0f);
        x86::gemv_w4a16_fp32_ref(mv, x.data(), y_fp.data());
        x86::gemv_w4a16_q8_ref(mv, x.data(), y_q8.data());
        x86::gemv_w4a16(mv, x.data(), y_simd.data());
        float e_q8 = max_abs_diff(y_q8, y_simd);
        float e_fp = max_abs_diff(y_fp, y_simd);
        if (e_q8 > worst_q8) worst_q8 = e_q8;
        if (e_fp > worst_fp32) worst_fp32 = e_fp;
        bool ok = (e_q8 < 1e-4f) && (e_fp < 1e-2f);
        for (int r = 0; r < out_dim; ++r) if (!std::isfinite(y_simd[r])) ok = false;
        if (ok) ++passed;
        else std::printf("[FAIL] GEMV case %d (%dx%d gs=%d): q8_err=%g fp32_err=%g\n", tc, out_dim, in_dim, gs, e_q8, e_fp);
    }
    std::printf("[%s] GEMV parity: %d/%d cases, worst q8_err=%.3e, worst fp32_err=%.3e (backend=%s)\n",
                passed == n_cases ? "PASS" : "FAIL", passed, n_cases, worst_q8, worst_fp32,
                x86::backend_name(x86::select_x86_backend()));
    if (passed != n_cases) ++g_fail;
}

static void test_fwht_parity() {
    const int sizes[] = {32, 64, 128, 256, 512};
    int passed = 0, total = 0;
    float worst = 0.0f;
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    for (int n : sizes) {
        for (int trial = 0; trial < 5; ++trial) {
            ++total;
            std::vector<float> a(static_cast<size_t>(n)), b(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) a[i] = b[i] = d(rng);
            arm64::fwht_scalar(a.data(), n);
            if (x86::cpu_features().avx2) x86::fwht_avx2(b.data(), n);
            else b = a;
            float e = max_abs_diff(a, b);
            if (e > worst) worst = e;
            if (e < 1e-4f) ++passed;
        }
    }
    std::printf("[%s] FWHT parity: %d/%d, max_err=%.3e\n", passed == total ? "PASS" : "FAIL", passed, total, worst);
    if (passed != total) ++g_fail;
}

static void test_steer_rmsnorm() {
    const int d = 256, k = 4;
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> fd(-1.0f, 1.0f);
    std::vector<float> x(d), dx(d), gamma(d), U(static_cast<size_t>(k) * d);
    for (int i = 0; i < d; ++i) { x[i] = fd(rng); dx[i] = 0.1f * fd(rng); gamma[i] = 1.0f + 0.1f * fd(rng); }
    for (size_t i = 0; i < U.size(); ++i) U[i] = fd(rng);
    // Gram-Schmidt to orthonormalize rows (enforce invariant)
    for (int j = 0; j < k; ++j) {
        float* uj = U.data() + static_cast<size_t>(j) * d;
        for (int p = 0; p < j; ++p) {
            const float* up = U.data() + static_cast<size_t>(p) * d;
            float dot = 0.0f;
            for (int i = 0; i < d; ++i) dot += uj[i] * up[i];
            for (int i = 0; i < d; ++i) uj[i] -= dot * up[i];
        }
        float nrm = 0.0f;
        for (int i = 0; i < d; ++i) nrm += uj[i] * uj[i];
        nrm = std::sqrt(nrm) + 1e-8f;
        for (int i = 0; i < d; ++i) uj[i] /= nrm;
    }
    float alpha[k] = {0.8f, 1.2f, 0.5f, 1.0f};
    float tau[k] = {0.05f, 0.02f, 0.10f, 0.0f};
    uint8_t modes[k] = {1, 1, 2, 0};
    std::vector<float> out_ref(d), out_avx(d), out_zero_ref(d), out_zero_avx(d), out_plain(d);
    float proj_ref[k], proj_avx[k], c_ref[k], c_avx[k];
    arm64::fused_steer_rmsnorm_scalar(x.data(), dx.data(), gamma.data(), U.data(), alpha, tau, modes, k, d, 1e-6f,
                                      out_ref.data(), proj_ref, c_ref);
    if (x86::cpu_features().avx2) {
        x86::fused_steer_rmsnorm_avx2(x.data(), dx.data(), gamma.data(), U.data(), alpha, tau, modes, k, d, 1e-6f,
                                      out_avx.data(), proj_avx, c_avx);
    } else {
        out_avx = out_ref;
        for (int j = 0; j < k; ++j) { proj_avx[j] = proj_ref[j]; c_avx[j] = c_ref[j]; }
    }
    float e = max_abs_diff(out_ref, out_avx);
    std::printf("[%s] Fused steer+RMSNorm parity: max_err=%.3e\n", e < 1e-4f ? "PASS" : "FAIL", e);
    if (e >= 1e-4f) ++g_fail;

    // alpha = 0 must match plain residual-add + RMSNorm
    float alpha0[k] = {0, 0, 0, 0};
    arm64::fused_steer_rmsnorm_scalar(x.data(), dx.data(), gamma.data(), U.data(), alpha0, tau, modes, k, d, 1e-6f,
                                      out_zero_ref.data(), nullptr, nullptr);
    if (x86::cpu_features().avx2) {
        x86::fused_steer_rmsnorm_avx2(x.data(), dx.data(), gamma.data(), U.data(), alpha0, tau, modes, k, d, 1e-6f,
                                      out_zero_avx.data(), nullptr, nullptr);
    } else out_zero_avx = out_zero_ref;
    // plain reference
    std::vector<float> h(d);
    float ns = 0.0f;
    for (int i = 0; i < d; ++i) { h[i] = x[i] + dx[i]; ns += h[i] * h[i]; }
    float inv = 1.0f / std::sqrt(ns / d + 1e-6f);
    for (int i = 0; i < d; ++i) out_plain[i] = h[i] * inv * gamma[i];
    float e0 = max_abs_diff(out_zero_avx, out_plain);
    std::printf("[%s] alpha=0 identity matches plain RMSNorm: max_err=%.3e\n", e0 < 1e-4f ? "PASS" : "FAIL", e0);
    if (e0 >= 1e-4f) ++g_fail;
}

static void test_zero_malloc_and_threadpool() {
    ScratchArena arena(4u * 1024u * 1024u);
    size_t peak0 = 0, used0 = 0;
    for (int iter = 0; iter < 1000; ++iter) {
        arena.reset();
        float* a = arena.alloc_array<float>(512, true);
        float* b = arena.alloc_array<float>(256, true);
        int8_t* c = arena.alloc_array<int8_t>(512, true);
        if ((reinterpret_cast<uintptr_t>(a) % 64) != 0 || (reinterpret_cast<uintptr_t>(b) % 64) != 0 ||
            (reinterpret_cast<uintptr_t>(c) % 64) != 0) {
            std::printf("[FAIL] ScratchArena alignment\n");
            ++g_fail;
            return;
        }
        if (iter == 0) { peak0 = arena.peak(); used0 = arena.used(); }
        else if (arena.used() != used0 || arena.peak() != peak0) {
            std::printf("[FAIL] ScratchArena grew on iteration %d\n", iter);
            ++g_fail;
            return;
        }
    }
    std::printf("[PASS] ScratchArena zero-malloc: 1000 iterations, used=%zu peak=%zu bytes constant\n", used0, peak0);

    // ThreadPool parallel_rows GEMV parity vs sequential
    const int out_dim = 256, in_dim = 512, gs = 32;
    Q4Data d = make_random_q4(out_dim, in_dim, gs, 4242);
    std::vector<float> x(static_cast<size_t>(in_dim)), y_seq(out_dim), y_par(out_dim);
    for (int i = 0; i < in_dim; ++i) x[i] = std::sin(0.01f * i);
    x86::Q4MatrixView mv{out_dim, in_dim, gs, in_dim / gs, d.packed.data(), d.scales.data(), d.zeros.data()};
    x86::gemv_w4a16(mv, x.data(), y_seq.data());
    ThreadPool pool(4);
    pool.parallel_rows(out_dim, [&](int r0, int r1) {
        x86::Q4MatrixView sub{r1 - r0, in_dim, gs, in_dim / gs,
                              d.packed.data() + static_cast<size_t>(r0) * (in_dim / 2),
                              d.scales.data() + static_cast<size_t>(r0) * (in_dim / gs),
                              d.zeros.data() + static_cast<size_t>(r0) * (in_dim / gs)};
        x86::gemv_w4a16(sub, x.data(), y_par.data() + r0);
    });
    float e = max_abs_diff(y_seq, y_par);
    std::printf("[%s] ThreadPool parallel_rows GEMV parity: max_err=%.3e (threads=%d, big_cores=%d)\n",
                e < 1e-5f ? "PASS" : "FAIL", e, pool.num_threads(), pool.big_cores());
    if (e >= 1e-5f) ++g_fail;

    // ThreadPool parallel_for correctness
    const int n = 4096;
    std::vector<int> arr(n, 0);
    std::function<void(int, int)> fill = [&](int a, int b) { for (int i = a; i < b; ++i) arr[i] = i * 2; };
    pool.parallel_for(n, 64, fill);
    bool ok = true;
    for (int i = 0; i < n; ++i) if (arr[i] != i * 2) ok = false;
    std::printf("[%s] ThreadPool parallel_for correctness (n=%d)\n", ok ? "PASS" : "FAIL", n);
    if (!ok) ++g_fail;
}

static void test_ternary_and_dispatch() {
    const int out_dim = 4, in_dim = 16;
    std::vector<uint8_t> packed(out_dim * (in_dim / 4), 0);
    std::vector<float> scales(out_dim, 1.0f);
    std::vector<float> x(in_dim, 1.0f);
    for (int r = 0; r < out_dim; ++r)
        for (int g = 0; g < in_dim / 4; ++g) packed[static_cast<size_t>(r) * (in_dim / 4) + g] = 80; // all +1 trits
    std::vector<float> y(out_dim, 0.0f);
    x86::gemv_ternary_scalar(out_dim, in_dim, packed.data(), scales.data(), x.data(), y.data());
    bool ok = true;
    for (int r = 0; r < out_dim; ++r) {
        float expect = static_cast<float>(in_dim);
        if (std::fabs(y[r] - expect) > 1e-5f) ok = false;
    }
    std::printf("[%s] Ternary RegLUT scalar sanity\n", ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;

    DispatchDecision d = select_backend(true);
    std::printf("[INFO] Dispatch: %s\n", dispatch_summary_json(d).c_str());
    CHECK(!d.decode_name.empty(), "dispatch decode backend selected");
}

int main() {
    std::printf("=== OpenSky SIMD & Kernel Parity Gate (Agent 7) ===\n");
    test_gemv_parity();
    test_fwht_parity();
    test_steer_rmsnorm();
    test_zero_malloc_and_threadpool();
    test_ternary_and_dispatch();
    if (g_fail == 0) {
        std::printf("ALL SIMD PARITY GATES PASSED!\n");
        return 0;
    }
    std::printf("%d GATE(S) FAILED\n", g_fail);
    return 1;
}
