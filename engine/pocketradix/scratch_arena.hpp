#pragma once
// Zero-malloc 64-byte aligned ScratchArena (Agent 2: mobile-kernels)
// Allocated once at engine init(); reset() is O(1) and performs zero heap work.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace pocketradix {

// Portable aligned allocation (works on MinGW win32-thread, MSVC, Android, Linux).
inline void* aligned_alloc_64(size_t bytes, size_t alignment = 64) {
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
    void* raw = std::malloc(bytes + alignment + sizeof(void*));
    if (!raw) return nullptr;
    uintptr_t addr = reinterpret_cast<uintptr_t>(raw) + sizeof(void*);
    uintptr_t aligned = (addr + alignment - 1) & ~(alignment - 1);
    void** slot = reinterpret_cast<void**>(aligned);
    slot[-1] = raw;
    return reinterpret_cast<void*>(aligned);
}

inline void aligned_free_64(void* p) {
    if (!p) return;
    void** slot = reinterpret_cast<void**>(p);
    std::free(slot[-1]);
}

class ScratchArena {
public:
    explicit ScratchArena(size_t capacity_bytes = 32u * 1024u * 1024u)
        : capacity_(capacity_bytes) {
        base_ = static_cast<uint8_t*>(aligned_alloc_64(capacity_, 64));
        if (!base_) throw std::runtime_error("ScratchArena allocation failed");
        std::memset(base_, 0, capacity_);
        cursor_ = 0;
    }

    ~ScratchArena() { aligned_free_64(base_); }

    ScratchArena(const ScratchArena&) = delete;
    ScratchArena& operator=(const ScratchArena&) = delete;

    ScratchArena(ScratchArena&& o) noexcept
        : base_(o.base_), capacity_(o.capacity_), cursor_(o.cursor_), peak_(o.peak_) {
        o.base_ = nullptr; o.capacity_ = 0; o.cursor_ = 0; o.peak_ = 0;
    }

    ScratchArena& operator=(ScratchArena&& o) noexcept {
        if (this != &o) {
            aligned_free_64(base_);
            base_ = o.base_; capacity_ = o.capacity_; cursor_ = o.cursor_; peak_ = o.peak_;
            o.base_ = nullptr; o.capacity_ = 0; o.cursor_ = 0; o.peak_ = 0;
        }
        return *this;
    }

    void reset() { cursor_ = 0; }

    void* alloc(size_t bytes, size_t alignment = 64) {
        if (alignment < 16) alignment = 16;
        size_t aligned = (cursor_ + alignment - 1) & ~(alignment - 1);
        size_t next = aligned + bytes;
        if (next > capacity_) {
            throw std::runtime_error("ScratchArena out of memory");
        }
        cursor_ = next;
        if (cursor_ > peak_) peak_ = cursor_;
        return base_ + aligned;
    }

    template <typename T>
    T* alloc_array(size_t count, bool zero = false) {
        void* p = alloc(count * sizeof(T), 64);
        if (zero) std::memset(p, 0, count * sizeof(T));
        return static_cast<T*>(p);
    }

    size_t capacity() const { return capacity_; }
    size_t used() const { return cursor_; }
    size_t peak() const { return peak_; }
    bool owns(const void* p) const {
        return p >= base_ && p < base_ + capacity_;
    }

private:
    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t cursor_ = 0;
    size_t peak_ = 0;
};

} // namespace pocketradix
