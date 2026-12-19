#include "async_expert_prefetch.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

using namespace pocketradix;

int main() {
    const int L = 8;
    const int E = 32;
    const int K = 4;
    const int D = 64;
    const int I = 128;
    const size_t expert_floats = static_cast<size_t>(D) * I;
    const size_t expert_bytes = expert_floats * sizeof(float);

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.1f);

    // Backing host expert weights [L][E][D*I]
    std::vector<std::vector<std::vector<float>>> weights(
        L, std::vector<std::vector<float>>(E, std::vector<float>(expert_floats)));
    for (int l = 0; l < L; ++l) {
        for (int e = 0; e < E; ++e) {
            for (float& w : weights[l][e]) w = nd(rng);
        }
    }

    // Deterministic route schedule with Zipf bias
    std::vector<double> probs(E);
    for (int e = 0; e < E; ++e) probs[e] = 1.0 / std::pow(static_cast<double>(e + 1), 1.15);
    std::discrete_distribution<int> rdist(probs.begin(), probs.end());

    const int N_TOK = 40;
    std::vector<std::vector<std::vector<int>>> routes(
        N_TOK, std::vector<std::vector<int>>(L, std::vector<int>(K)));
    for (int t = 0; t < N_TOK; ++t) {
        for (int l = 0; l < L; ++l) {
            std::vector<int> picked;
            while (static_cast<int>(picked.size()) < K) {
                int e = rdist(rng);
                if (std::find(picked.begin(), picked.end(), e) == picked.end()) picked.push_back(e);
            }
            routes[t][l] = picked;
        }
    }

    // Pin top 25% experts (0..7)
    const int hot_cutoff = E / 4;
    std::vector<float> x_init(D, 0.5f);

    auto run_expert_dot = [&](const float* w_ptr, const float* x_in) -> float {
        float acc = 0.0f;
        for (int i = 0; i < I; ++i) {
            float s = 0.0f;
            for (int d = 0; d < D; ++d) s += x_in[d] * w_ptr[static_cast<size_t>(d) * I + i];
            acc += s / (1.0f + std::exp(-s));
        }
        return acc;
    };

    // 1. Synchronous reference
    std::vector<float> ref_out(N_TOK, 0.0f);
    for (int t = 0; t < N_TOK; ++t) {
        for (int l = 0; l < L; ++l) {
            float layer_sum = 0.0f;
            for (int e : routes[t][l]) {
                layer_sum += run_expert_dot(weights[l][e].data(), x_init.data());
            }
            ref_out[t] += layer_sum;
        }
    }

    // 2. Async Double-Buffered Prefetcher (2-layer lookahead)
    DoubleBufferedExpertPrefetcher prefetcher(expert_bytes, /*max_slots_per_bank=*/8);
    AsyncPrefetchTelemetry tel{};
    std::vector<float> async_out(N_TOK, 0.0f);

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int t = 0; t < N_TOK; ++t) {
        // Prime layers 0 & 1 before loop
        for (int l = 0; l < L; ++l) {
            if (l + 2 < L) {
                // Simulate 80% accurate 2-layer lookahead prediction of cold experts for l+2
                std::vector<std::pair<int, const uint8_t*>> to_fetch;
                for (int e : routes[t][l + 2]) {
                    if (e >= hot_cutoff) {
                        to_fetch.emplace_back(e, reinterpret_cast<const uint8_t*>(weights[l + 2][e].data()));
                        tel.bytes_prefetched += expert_bytes;
                    }
                }
                if (!to_fetch.empty()) {
                    prefetcher.enqueue_prefetch(l + 2, to_fetch);
                }
            }

            float layer_sum = 0.0f;
            for (int e : routes[t][l]) {
                tel.total_routes++;
                const float* w_ptr = nullptr;
                if (e < hot_cutoff) {
                    tel.vram_hot_hits++;
                    w_ptr = weights[l][e].data();
                } else {
                    const uint8_t* staged = prefetcher.get_staged_expert(l, e);
                    if (staged != nullptr) {
                        tel.prefetch_hits++;
                        w_ptr = reinterpret_cast<const float*>(staged);
                    } else {
                        tel.sync_misses++;
                        tel.bytes_sync_fetched += expert_bytes;
                        w_ptr = weights[l][e].data();
                    }
                }
                layer_sum += run_expert_dot(w_ptr, x_init.data());
            }
            async_out[t] += layer_sum;
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    float max_err = 0.0f;
    for (int t = 0; t < N_TOK; ++t) {
        max_err = std::max(max_err, std::fabs(ref_out[t] - async_out[t]));
    }
    assert(max_err == 0.0f);
    assert(tel.zero_stall_pct() > 85.0);

    // Negative layer guards must be safe no-ops / nullptr
    prefetcher.enqueue_prefetch(-1, {});
    prefetcher.wait_bank(-1);
    assert(prefetcher.get_staged_expert(-1, 0) == nullptr);
    assert(!prefetcher.acquire_bank(-1));
    prefetcher.release_bank(-1);

    // Explicit MinGW / async thread telemetry check
    if (DoubleBufferedExpertPrefetcher::is_async_enabled()) {
        assert(prefetcher.sync_fallback_enqueues() == 0);
    } else {
        assert(prefetcher.sync_fallback_enqueues() > 0);
    }

    // Reader-lease acquire_bank / release_bank prevents same-bank overwrite while leased
    std::vector<std::pair<int, const uint8_t*>> lease_items = {
        {hot_cutoff, reinterpret_cast<const uint8_t*>(weights[0][hot_cutoff].data())}
    };
    prefetcher.enqueue_prefetch(0, lease_items);
    assert(prefetcher.acquire_bank(0));
    assert(prefetcher.get_staged_expert(0, hot_cutoff) != nullptr);
#if POCKETRADIX_HAS_STD_THREAD
    std::atomic<bool> enqueued_same_bank{false};
    std::vector<std::pair<int, const uint8_t*>> overwrite_items = {
        {hot_cutoff + 1, reinterpret_cast<const uint8_t*>(weights[3][hot_cutoff + 1].data())}
    };
    std::thread writer([&]() {
        prefetcher.enqueue_prefetch(3, overwrite_items);
        enqueued_same_bank.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    assert(!enqueued_same_bank.load(std::memory_order_acquire));
    prefetcher.release_bank(0);
    writer.join();
    assert(enqueued_same_bank.load(std::memory_order_acquire));
    assert(prefetcher.get_staged_expert(3, hot_cutoff + 1) != nullptr);
#else
    prefetcher.release_bank(0);
#endif

    std::cout << "[PASS] test_async_expert_prefetch (bit-exact max_err=" << max_err
              << ", zero_stall=" << tel.zero_stall_pct() << "%, hot=" << tel.vram_hot_hits
              << ", prefetch=" << tel.prefetch_hits << ", sync_miss=" << tel.sync_misses
              << ", wall=" << ms << " ms)\n";
    return 0;
}
