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

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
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
            std::unique_lock<std::mutex> lk(mu_);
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

    static constexpr bool is_async_enabled() {
        return POCKETRADIX_HAS_STD_THREAD != 0;
    }

    uint64_t sync_fallback_enqueues() const {
        return sync_fallback_enqueues_.load(std::memory_order_relaxed);
    }

    // Acquire a reader lease on bank[layer % 3] after ensuring any in-flight prefetch has completed.
    bool acquire_bank(int layer) {
        if (layer < 0) return false;
        const int bank_idx = layer % kNumBanks;
#if POCKETRADIX_HAS_STD_THREAD
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return banks_[bank_idx].ready.load(std::memory_order_acquire); });
        banks_[bank_idx].active_readers++;
#else
        banks_[bank_idx].active_readers++;
#endif
        return true;
    }

    // Release a previously acquired reader lease on bank[layer % 3].
    void release_bank(int layer) {
        if (layer < 0) return;
        const int bank_idx = layer % kNumBanks;
#if POCKETRADIX_HAS_STD_THREAD
        bool notify = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (banks_[bank_idx].active_readers > 0) {
                banks_[bank_idx].active_readers--;
                notify = (banks_[bank_idx].active_readers == 0);
            }
        }
        if (notify) {
            cv_done_.notify_all();
        }
#else
        if (banks_[bank_idx].active_readers > 0) {
            banks_[bank_idx].active_readers--;
        }
#endif
    }

    // Enqueue non-blocking prefetch of (layer, expert_ids) from host/mmap source pointers into bank[layer % 3].
    void enqueue_prefetch(int target_layer, const std::vector<std::pair<int, const uint8_t*>>& items) {
        if (target_layer < 0) return;
        const int bank_idx = target_layer % kNumBanks;
        // Wait for bank readiness and active_readers == 0 atomically under mu_ below.
#if POCKETRADIX_HAS_STD_THREAD
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() {
                return banks_[bank_idx].ready.load(std::memory_order_acquire) &&
                       banks_[bank_idx].active_readers == 0;
            });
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
        sync_fallback_enqueues_.fetch_add(1, std::memory_order_relaxed);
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
        if (layer < 0) return;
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
        if (layer < 0) return nullptr;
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
        int active_readers = 0;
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
                std::unique_lock<std::mutex> lk(mu_);
                bank.ready.store(true, std::memory_order_release);
            }
            cv_done_.notify_all();
        }
    }
#endif

    size_t expert_bytes_;
    int max_slots_per_bank_;
    Bank banks_[kNumBanks];
    std::atomic<uint64_t> sync_fallback_enqueues_{0};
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
        if (cudaError_t err = cudaStreamCreateWithFlags(&prefetch_stream_, cudaStreamNonBlocking); err != cudaSuccess) {
            cleanup_resources();
            throw std::runtime_error(std::string("CUDA error in cudaStreamCreateWithFlags: ") + cudaGetErrorString(err));
        }
        for (int b = 0; b < kNumBanks; ++b) {
            if (cudaError_t err = cudaMalloc(&d_banks_[b], static_cast<size_t>(max_slots_per_bank_) * expert_bytes_); err != cudaSuccess) {
                cleanup_resources();
                throw std::runtime_error(std::string("CUDA error in cudaMalloc: ") + cudaGetErrorString(err));
            }
            if (cudaError_t err = cudaEventCreateWithFlags(&events_[b], cudaEventDisableTiming); err != cudaSuccess) {
                cleanup_resources();
                throw std::runtime_error(std::string("CUDA error in cudaEventCreateWithFlags(ready): ") + cudaGetErrorString(err));
            }
            if (cudaError_t err = cudaEventCreateWithFlags(&compute_done_events_[b], cudaEventDisableTiming); err != cudaSuccess) {
                cleanup_resources();
                throw std::runtime_error(std::string("CUDA error in cudaEventCreateWithFlags(compute_done): ") + cudaGetErrorString(err));
            }
            keys_[b].assign(static_cast<size_t>(max_slots_per_bank_), PrefetchSlotKey{-1, -1});
            active_count_[b] = 0;
        }
    }

    ~CudaDoubleBufferedExpertPrefetcher() {
        for (int b = 0; b < kNumBanks; ++b) {
            if (d_banks_[b]) { cudaFree(d_banks_[b]); d_banks_[b] = nullptr; }
            if (events_[b]) { cudaEventDestroy(events_[b]); events_[b] = nullptr; }
            if (compute_done_events_[b]) { cudaEventDestroy(compute_done_events_[b]); compute_done_events_[b] = nullptr; }
        }
        if (prefetch_stream_) { cudaStreamDestroy(prefetch_stream_); prefetch_stream_ = nullptr; }
    }

    CudaDoubleBufferedExpertPrefetcher(const CudaDoubleBufferedExpertPrefetcher&) = delete;
    CudaDoubleBufferedExpertPrefetcher& operator=(const CudaDoubleBufferedExpertPrefetcher&) = delete;

    void enqueue_prefetch_async(int target_layer, const std::vector<std::pair<int, const void*>>& pinned_host_items) {
        if (target_layer < 0) return;
        const int b = target_layer % kNumBanks;
        check_cuda(cudaStreamWaitEvent(prefetch_stream_, compute_done_events_[b], 0), "cudaStreamWaitEvent(compute_done)");
        const int count = std::min(static_cast<int>(pinned_host_items.size()), max_slots_per_bank_);
        for (int s = 0; s < count; ++s) {
            keys_[b][static_cast<size_t>(s)] = PrefetchSlotKey{target_layer, pinned_host_items[static_cast<size_t>(s)].first};
            uint8_t* dst = d_banks_[b] + static_cast<size_t>(s) * expert_bytes_;
            check_cuda(cudaMemcpyAsync(dst, pinned_host_items[static_cast<size_t>(s)].second, expert_bytes_,
                            cudaMemcpyHostToDevice, prefetch_stream_), "cudaMemcpyAsync");
        }
        active_count_[b] = count;
        check_cuda(cudaEventRecord(events_[b], prefetch_stream_), "cudaEventRecord(ready)");
    }

    void sync_compute_stream_to_bank(int layer, cudaStream_t compute_stream) {
        if (layer < 0) return;
        check_cuda(cudaStreamWaitEvent(compute_stream, events_[layer % kNumBanks], 0), "cudaStreamWaitEvent(ready)");
    }

    void record_compute_done(int layer, cudaStream_t compute_stream) {
        if (layer < 0) return;
        check_cuda(cudaEventRecord(compute_done_events_[layer % kNumBanks], compute_stream), "cudaEventRecord(compute_done)");
    }

    const uint8_t* get_device_expert_ptr(int layer, int expert_id) const {
        if (layer < 0) return nullptr;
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
    static void check_cuda(cudaError_t err, const char* op) {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("CUDA error in ") + op + ": " + cudaGetErrorString(err));
        }
    }

    void cleanup_resources() noexcept {
        for (int b = 0; b < kNumBanks; ++b) {
            if (d_banks_[b]) { cudaFree(d_banks_[b]); d_banks_[b] = nullptr; }
            if (events_[b]) { cudaEventDestroy(events_[b]); events_[b] = nullptr; }
            if (compute_done_events_[b]) { cudaEventDestroy(compute_done_events_[b]); compute_done_events_[b] = nullptr; }
        }
        if (prefetch_stream_) { cudaStreamDestroy(prefetch_stream_); prefetch_stream_ = nullptr; }
    }

    cudaStream_t prefetch_stream_ = nullptr;
    uint8_t* d_banks_[kNumBanks] = {nullptr, nullptr, nullptr};
    cudaEvent_t events_[kNumBanks] = {nullptr, nullptr, nullptr};
    cudaEvent_t compute_done_events_[kNumBanks] = {nullptr, nullptr, nullptr};
    std::vector<PrefetchSlotKey> keys_[kNumBanks];
    int active_count_[kNumBanks] = {0, 0, 0};
};
#endif

} // namespace pocketradix
