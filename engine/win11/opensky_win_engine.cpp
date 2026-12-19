// OpenSky Win11 Engine DLL wrapper (Agent 3: win11-kernels)
// Zero external runtime DLLs beyond standard Windows system DLLs.
#include "backend_dispatch.hpp"
#include "pkrdx_v2.hpp"
#include "kernels_x86.hpp"

extern "C" {

__declspec(dllexport) int opensky_engine_version() { return 200; }

__declspec(dllexport) int opensky_engine_probe(char* buf, int buf_len) {
    pocketradix::DispatchDecision d = pocketradix::select_backend(true);
    std::string s = pocketradix::dispatch_summary_json(d);
    if (buf && buf_len > 0) {
        int n = static_cast<int>(s.size());
        if (n >= buf_len) n = buf_len - 1;
        std::memcpy(buf, s.data(), static_cast<size_t>(n));
        buf[n] = 0;
    }
    return 0;
}

__declspec(dllexport) int opensky_engine_gemv_w4a16(
    int out_dim, int in_dim, int group_size,
    const unsigned char* packed, const float* scales, const float* zeros,
    const float* x, float* y) {
    pocketradix::x86::Q4MatrixView mv{out_dim, in_dim, group_size, in_dim / group_size, packed, scales, zeros};
    pocketradix::x86::gemv_w4a16(mv, x, y);
    return 0;
}

}
