#pragma once
// Async 4 KiB NVMe SsdAsVramArena (Agent 3: win11-kernels)
// Windows: CreateFileW(FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING) + IOCP.
// Linux/Android: pread fallback. Strictly enabled ONLY on independent DMA buses.

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0602
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace pocketradix {

class AsyncNvmeArena {
public:
    static constexpr size_t PAGE_BYTES = 4096;

    AsyncNvmeArena() = default;
    ~AsyncNvmeArena() { close(); }
    AsyncNvmeArena(const AsyncNvmeArena&) = delete;
    AsyncNvmeArena& operator=(const AsyncNvmeArena&) = delete;

    bool open(const std::string& path, bool dma_bus_enabled) {
        close();
        dma_enabled_ = dma_bus_enabled;
#if defined(_WIN32)
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::wstring wpath(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], wlen);
        file_ = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                            OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING,
                            nullptr);
        if (file_ == INVALID_HANDLE_VALUE) { file_ = nullptr; return false; }
        iocp_ = CreateIoCompletionPort(file_, nullptr, 0, 1);
        if (!iocp_) { close(); return false; }
        return true;
#else
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT, 0644);
        return fd_ >= 0;
#endif
    }

    void close() {
#if defined(_WIN32)
        if (iocp_) { CloseHandle(iocp_); iocp_ = nullptr; }
        if (file_) { CloseHandle(file_); file_ = nullptr; }
#else
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
    }

    // Allocate a 4 KiB-aligned page buffer (required for unbuffered I/O).
    uint8_t* alloc_aligned_page() {
#if defined(_WIN32)
        return static_cast<uint8_t*>(VirtualAlloc(nullptr, PAGE_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
#else
        void* p = nullptr;
        if (posix_memalign(&p, PAGE_BYTES, PAGE_BYTES) != 0) return nullptr;
        std::memset(p, 0, PAGE_BYTES);
        return static_cast<uint8_t*>(p);
#endif
    }

    void free_aligned_page(uint8_t* p) {
        if (!p) return;
#if defined(_WIN32)
        VirtualFree(p, 0, MEM_RELEASE);
#else
        std::free(p);
#endif
    }

    // Async read submission; completion polled via poll_completion().
    bool submit_read(uint64_t byte_offset, uint8_t* aligned_buf) {
        if (!aligned_buf) return false;
        if (!dma_enabled_) {
            // Unified-DRAM fallback: synchronous pread, no async contention.
            bool ok = read_sync(byte_offset, aligned_buf);
            if (ok) bytes_read_.fetch_add(PAGE_BYTES);
            return ok;
        }
#if defined(_WIN32)
        if (!file_) return false;
        PendingRead* pr = new PendingRead();
        std::memset(&pr->ov, 0, sizeof(OVERLAPPED));
        pr->ov.Offset = static_cast<DWORD>(byte_offset & 0xFFFFFFFFull);
        pr->ov.OffsetHigh = static_cast<DWORD>(byte_offset >> 32);
        pr->buf = aligned_buf;
        DWORD got = 0;
        BOOL ok = ReadFile(file_, aligned_buf, static_cast<DWORD>(PAGE_BYTES), &got, &pr->ov);
        if (!ok && GetLastError() != ERROR_IO_PENDING) {
            delete pr;
            return false;
        }
        pending_submitted_.fetch_add(1);
        return true;
#else
        bool ok = read_sync(byte_offset, aligned_buf);
        if (ok) bytes_read_.fetch_add(PAGE_BYTES);
        return ok;
#endif
    }

#if defined(_WIN32)
    // Poll one completion (returns true and sets out_buf on success).
    bool poll_completion(uint8_t** out_buf, uint64_t timeout_ms) {
        if (!iocp_) return false;
        DWORD bytes = 0;
        ULONG_PTR key = 0;
        OVERLAPPED* ov = nullptr;
        BOOL ok = GetQueuedCompletionStatus(iocp_, &bytes, &key, &ov,
                                            static_cast<DWORD>(timeout_ms));
        if (!ov) return false;
        PendingRead* pr = reinterpret_cast<PendingRead*>(ov);
        if (out_buf) *out_buf = pr->buf;
        bool success = (ok != 0) && bytes == PAGE_BYTES;
        if (success) bytes_read_.fetch_add(bytes);
        pending_submitted_.fetch_sub(1);
        delete pr;
        return success;
    }
#else
    bool poll_completion(uint8_t** out_buf, uint64_t /*timeout_ms*/) {
        (void)out_buf;
        return false;
    }
#endif

    bool read_sync(uint64_t byte_offset, uint8_t* buf) {
#if defined(_WIN32)
        if (!file_) return false;
        OVERLAPPED ov;
        std::memset(&ov, 0, sizeof(ov));
        // Use an explicit event so GetOverlappedResult works even when the
        // handle is associated with an I/O completion port.
        HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ov.hEvent = ev;
        ov.Offset = static_cast<DWORD>(byte_offset & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(byte_offset >> 32);
        DWORD got = 0;
        BOOL ok = ReadFile(file_, buf, static_cast<DWORD>(PAGE_BYTES), &got, &ov);
        if (!ok) {
            DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                if (ev) CloseHandle(ev);
                return false;
            }
            ok = GetOverlappedResult(file_, &ov, &got, TRUE);
        }
        if (ev) CloseHandle(ev);
        return ok && got == PAGE_BYTES;
#else
        if (fd_ < 0) return false;
        ssize_t got = ::pread(fd_, buf, PAGE_BYTES, static_cast<off_t>(byte_offset));
        return got == static_cast<ssize_t>(PAGE_BYTES);
#endif
    }

    bool dma_enabled() const { return dma_enabled_; }
    uint64_t bytes_read() const { return bytes_read_.load(); }

private:
#if defined(_WIN32)
    struct PendingRead {
        OVERLAPPED ov;
        uint8_t* buf;
    };
#endif
    bool dma_enabled_ = false;
    std::atomic<uint64_t> bytes_read_{0};
    std::atomic<int> pending_submitted_{0};
#if defined(_WIN32)
    HANDLE file_ = nullptr;
    HANDLE iocp_ = nullptr;
#else
    int fd_ = -1;
#endif
};

} // namespace pocketradix
