#pragma once
// PocketRadix Zero-Dependency C++17 / CUDA Asynchronous Double-Buffered MoE Prefetcher
// Complies with AGENTS.md invariants:
//   - 100% pure C++17 (and optional CUDA Runtime <cuda_runtime.h> when compiled with nvcc)
//   - Zero PyTorch, cuBLAS, cuDNN, or Boost dependencies
//   - Bit-exact numerical parity against synchronous cold-expert loading
//
// Architecture:
//   - Three ring-buffered staging banks (bank = layer % 3), each holding up to `max_prefetch_m`
//     expert weight blobs. Because 2-layer lookahead prefetches layer `l + 2` while consuming
//     layer `l`, 3 banks guarantee zero overwrite hazard (`l % 3 != (l+1) % 3 != (l+2) % 3`).
//   - At layer l, launches non-blocking prefetch of top-M predicted cold experts for layer l + 2
//     into bank[(l + 2) % 3]:
//       * CUDA build (__CUDACC__): cudaMemcpyAsync on a dedicated non-blocking cudaStream_t
//         synchronized with per-bank cudaEvent_t (cudaStreamWaitEvent on compute stream).
//       * CPU/Mobile build: single dedicated std::thread worker copying from SsdAsVramArena /
//         host backing store into aligned staging memory with mutex/condition_variable fence.

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace pocketradix {

struct PrefetchSlotKey {
    int layer = -1;
    int expert = -1;
    bool operator==(const PrefetchSlotKey& o) const {
        return layer == o.layer && expert == o.expert;
    }
};

struct AsyncPrefetchTelemetry {
    uint64_t total_routes = 0;
    uint64_t vram_hot_hits = 0;
    uint64_t prefetch_hits = 0;
    uint64_t sync_misses = 0;
    uint64_t bytes_prefetched = 0;
    uint64_t bytes_sync_fetched = 0;
    double   wait_fence_ms = 0.0;
    double   sync_miss_ms = 0.0;

    double zero_stall_pct() const {
        return total_routes == 0 ? 0.0
            : 100.0 * static_cast<double>(vram_hot_hits + prefetch_hits) / static_cast<double>(total_routes);
    }
};

#if !defined(__MINGW32__) || defined(_GLIBCXX_HAS_GTHREADS)
#define POCKETRADIX_HAS_STD_THREAD 1
#else
#define POCKETRADIX_HAS_STD_THREAD 0
#endif

// ---------------------------------------------------------------------------
// Portable Zero-Dep C++17 Double-Buffered Async Expert Prefetcher
// ---------------------------------------------------------------------------
class DoubleBufferedExpertPrefetcher {
public:
    static constexpr int kNumBanks = 3; // 3-bank ring prevents l vs l+2 parity hazard

    DoubleBufferedExpertPrefetcher(size_t expert_bytes, int max_slots_per_bank)
        : expert_bytes_(expert_bytes), max_slots_per_bank_(max_slots_per_bank) {
        for (int b = 0; b < kNumBanks; ++b) {
            banks_[b].storage.resize(static_cast<size_t>(max_slots_per_bank_) * expert_bytes_);
            banks_[b].keys.assign(static_cast<size_t>(max_slots_per_bank_), PrefetchSlotKey{-1, -1});
            banks_[b].ready.store(true, std::memory_order_release);
        }
#if POCKETRADIX_HAS_STD_THREAD
        worker_ = std::thread([this]() { this->worker_loop(); });
#endif
    }

    ~DoubleBufferedExpertPrefetcher() {
#if POCKETRADIX_HAS_STD_THREAD
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_req_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
#endif
    }

    DoubleBufferedExpertPrefetcher(const DoubleBufferedExpertPrefetcher&) = delete;
    DoubleBufferedExpertPrefetcher& operator=(const DoubleBufferedExpertPrefetcher&) = delete;

    // Enqueue non-blocking prefetch of (layer, expert_ids) from host/mmap source pointers into bank[layer % 3].
    void enqueue_prefetch(int target_layer, const std::vector<std::pair<int, const uint8_t*>>& items) {
        const int bank_idx = target_layer % kNumBanks;
        wait_bank(target_layer);
#if POCKETRADIX_HAS_STD_THREAD
        {
            std::lock_guard<std::mutex> lk(mu_);
            banks_[bank_idx].ready.store(false, std::memory_order_release);
            banks_[bank_idx].target_layer = target_layer;
            Job job;
            job.bank_idx = bank_idx;
            job.target_layer = target_layer;
            job.items = items;
            queue_.push_back(std::move(job));
        }
        cv_req_.notify_one();
#else
        Bank& bank = banks_[bank_idx];
        bank.target_layer = target_layer;
        const int count = std::min(static_cast<int>(items.size()), max_slots_per_bank_);
        for (int s = 0; s < count; ++s) {
            bank.keys[static_cast<size_t>(s)] = PrefetchSlotKey{target_layer, items[static_cast<size_t>(s)].first};
            std::memcpy(bank.storage.data() + static_cast<size_t>(s) * expert_bytes_,
                        items[static_cast<size_t>(s)].second, expert_bytes_);
        }
        bank.active_count = count;
        bank.ready.store(true, std::memory_order_release);
#endif
    }

    // Synchronize only if an async prefetch targeting `layer` is still in flight.
    void wait_bank(int layer) {
#if POCKETRADIX_HAS_STD_THREAD
        const int bank_idx = layer % kNumBanks;
        if (banks_[bank_idx].ready.load(std::memory_order_acquire)) {
            return;
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return banks_[bank_idx].ready.load(std::memory_order_acquire); });
#else
        (void)layer;
#endif
    }

    // Lookup prefetched expert pointer in bank[layer % 3]; returns nullptr on miss.
    const uint8_t* get_staged_expert(int layer, int expert_id) {
        wait_bank(layer);
        const int bank_idx = layer % kNumBanks;
        const auto& bank = banks_[bank_idx];
        for (int s = 0; s < bank.active_count; ++s) {
            if (bank.keys[static_cast<size_t>(s)].layer == layer &&
                bank.keys[static_cast<size_t>(s)].expert == expert_id) {
                return bank.storage.data() + static_cast<size_t>(s) * expert_bytes_;
            }
        }
        return nullptr;
    }

    size_t expert_bytes() const { return expert_bytes_; }

private:
    struct Bank {
        std::vector<uint8_t> storage;
        std::vector<PrefetchSlotKey> keys;
        int target_layer = -1;
        int active_count = 0;
        std::atomic<bool> ready{true};
    };

    struct Job {
        int bank_idx = 0;
        int target_layer = -1;
        std::vector<std::pair<int, const uint8_t*>> items;
    };

#if POCKETRADIX_HAS_STD_THREAD
    void worker_loop() {
        while (true) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_req_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) return;
                job = std::move(queue_.front());
                queue_.pop_front();
            }

            Bank& bank = banks_[job.bank_idx];
            const int count = std::min(static_cast<int>(job.items.size()), max_slots_per_bank_);
            for (int s = 0; s < count; ++s) {
                bank.keys[static_cast<size_t>(s)] = PrefetchSlotKey{job.target_layer, job.items[static_cast<size_t>(s)].first};
                uint8_t* dst = bank.storage.data() + static_cast<size_t>(s) * expert_bytes_;
                const uint8_t* src = job.items[static_cast<size_t>(s)].second;
                std::memcpy(dst, src, expert_bytes_);
            }
            bank.active_count = count;
            {
                std::lock_guard<std::mutex> lk(mu_);
                bank.ready.store(true, std::memory_order_release);
            }
            cv_done_.notify_all();
        }
    }
#endif

    size_t expert_bytes_;
    int max_slots_per_bank_;
    Bank banks_[kNumBanks];
#if POCKETRADIX_HAS_STD_THREAD
    std::mutex mu_;
    std::condition_variable cv_req_;
    std::condition_variable cv_done_;
    std::deque<Job> queue_;
    bool stop_ = false;
    std::thread worker_;
#endif
};

#ifdef __CUDACC__
// ---------------------------------------------------------------------------
// Native CUDA Runtime 3-Bank Ring Async Expert Prefetcher (sm_75 & sm_89)
// Uses dedicated non-blocking cudaStream_t + cudaEvent_t per bank.
// ---------------------------------------------------------------------------
class CudaDoubleBufferedExpertPrefetcher {
public:
    static constexpr int kNumBanks = 3;

    CudaDoubleBufferedExpertPrefetcher(size_t expert_bytes, int max_slots_per_bank)
        : expert_bytes_(expert_bytes), max_slots_per_bank_(max_slots_per_bank) {
        cudaStreamCreateWithFlags(&prefetch_stream_, cudaStreamNonBlocking);
        for (int b = 0; b < kNumBanks; ++b) {
            cudaMalloc(&d_banks_[b], static_cast<size_t>(max_slots_per_bank_) * expert_bytes_);
            cudaEventCreateWithFlags(&events_[b], cudaEventDisableTiming);
            keys_[b].assign(static_cast<size_t>(max_slots_per_bank_), PrefetchSlotKey{-1, -1});
            active_count_[b] = 0;
        }
    }

    ~CudaDoubleBufferedExpertPrefetcher() {
        for (int b = 0; b < kNumBanks; ++b) {
            if (d_banks_[b]) cudaFree(d_banks_[b]);
            cudaEventDestroy(events_[b]);
        }
        cudaStreamDestroy(prefetch_stream_);
    }

    void enqueue_prefetch_async(int target_layer, const std::vector<std::pair<int, const void*>>& pinned_host_items) {
        const int b = target_layer % kNumBanks;
        const int count = std::min(static_cast<int>(pinned_host_items.size()), max_slots_per_bank_);
        for (int s = 0; s < count; ++s) {
            keys_[b][static_cast<size_t>(s)] = PrefetchSlotKey{target_layer, pinned_host_items[static_cast<size_t>(s)].first};
            uint8_t* dst = d_banks_[b] + static_cast<size_t>(s) * expert_bytes_;
            cudaMemcpyAsync(dst, pinned_host_items[static_cast<size_t>(s)].second, expert_bytes_,
                            cudaMemcpyHostToDevice, prefetch_stream_);
        }
        active_count_[b] = count;
        cudaEventRecord(events_[b], prefetch_stream_);
    }

    void sync_compute_stream_to_bank(int layer, cudaStream_t compute_stream) {
        cudaStreamWaitEvent(compute_stream, events_[layer % kNumBanks], 0);
    }

    const uint8_t* get_device_expert_ptr(int layer, int expert_id) const {
        const int b = layer % kNumBanks;
        for (int s = 0; s < active_count_[b]; ++s) {
            if (keys_[b][static_cast<size_t>(s)].layer == layer &&
                keys_[b][static_cast<size_t>(s)].expert == expert_id) {
                return d_banks_[b] + static_cast<size_t>(s) * expert_bytes_;
            }
        }
        return nullptr;
    }

private:
    size_t expert_bytes_;
    int max_slots_per_bank_;
    cudaStream_t prefetch_stream_ = nullptr;
    uint8_t* d_banks_[kNumBanks] = {nullptr, nullptr, nullptr};
    cudaEvent_t events_[kNumBanks] = {nullptr, nullptr, nullptr};
    std::vector<PrefetchSlotKey> keys_[kNumBanks];
    int active_count_[kNumBanks] = {0, 0, 0};
};
#endif

} // namespace pocketradix
