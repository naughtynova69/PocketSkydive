#pragma once
// Zero-copy Windows 11 MapViewOfFile loader (Agent 3: win11-kernels)
// Also provides POSIX mmap fallback for Android/Linux builds.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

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
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace pocketradix {

class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile() { close(); }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    bool open(const std::string& path) {
        close();
#if defined(_WIN32)
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::wstring wpath(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], wlen);
        file_ = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) { file_ = nullptr; return false; }
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(file_, &sz)) { close(); return false; }
        size_ = static_cast<size_t>(sz.QuadPart);
        mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping_) { close(); return false; }
        data_ = static_cast<const uint8_t*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
        if (!data_) { close(); return false; }
        // PrefetchVirtualMemory is available on Windows 8+; resolve dynamically for old MinGW headers.
        struct PRMemoryRangeEntry { void* VirtualAddress; size_t NumberOfBytes; };
        using PrefetchFn = BOOL (WINAPI*)(HANDLE, ULONG_PTR, PRMemoryRangeEntry*, ULONG);
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        if (k32) {
            PrefetchFn pf = reinterpret_cast<PrefetchFn>(GetProcAddress(k32, "PrefetchVirtualMemory"));
            if (pf) {
                PRMemoryRangeEntry entry;
                entry.VirtualAddress = const_cast<void*>(static_cast<const void*>(data_));
                entry.NumberOfBytes = size_;
                pf(GetCurrentProcess(), 1, &entry, 0);
            }
        }
        return true;
#else
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) return false;
        struct stat st;
        if (fstat(fd_, &st) != 0) { close(); return false; }
        size_ = static_cast<size_t>(st.st_size);
        if (size_ == 0) { close(); return false; }
        void* p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) { close(); return false; }
        data_ = static_cast<const uint8_t*>(p);
        return true;
#endif
    }

    void close() {
#if defined(_WIN32)
        if (data_) { UnmapViewOfFile(data_); data_ = nullptr; }
        if (mapping_) { CloseHandle(mapping_); mapping_ = nullptr; }
        if (file_) { CloseHandle(file_); file_ = nullptr; }
#else
        if (data_) { munmap(const_cast<uint8_t*>(data_), size_); data_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        size_ = 0;
    }

    void advise_willneed() const {
#if defined(_WIN32)
        // Prefetch already requested on open; no-op here.
#else
        if (data_ && size_) madvise(const_cast<uint8_t*>(data_), size_, MADV_WILLNEED);
#endif
    }

    void advise_sequential() const {
#if !defined(_WIN32)
        if (data_ && size_) madvise(const_cast<uint8_t*>(data_), size_, MADV_SEQUENTIAL);
#endif
    }

    void evict_cold_pages() const {
#if !defined(_WIN32)
        if (data_ && size_) madvise(const_cast<uint8_t*>(data_), size_, MADV_DONTNEED);
#endif
    }

    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }
    bool is_open() const { return data_ != nullptr && size_ > 0; }

private:
#if defined(_WIN32)
    HANDLE file_ = nullptr;
    HANDLE mapping_ = nullptr;
#else
    int fd_ = -1;
#endif
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
};

} // namespace pocketradix
