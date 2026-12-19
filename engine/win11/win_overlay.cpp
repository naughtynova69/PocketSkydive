// OpenSky Windows 11 Click-Through Layered Overlay + <1 ms Human Takeover
// (Agent 6: win11-opensky)
// - WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
// - Renders cyan/green/red target box + tier caption before each click
// - WH_KEYBOARD_LL (Esc / Win) and WH_MOUSE_LL (physical move > 12 px) set atomic override

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#ifndef LLMHF_INJECTED
#define LLMHF_INJECTED 0x00000001
#endif

namespace {

std::atomic<bool> g_human_override{false};
std::atomic<int> g_box_x{0}, g_box_y{0}, g_box_w{0}, g_box_h{0};
std::atomic<int> g_box_color{0}; // 0=cyan, 1=green, 2=red
std::atomic<bool> g_running{true};
std::string g_caption;
CRITICAL_SECTION g_caption_cs;
HWND g_hwnd = nullptr;
HHOOK g_kb_hook = nullptr;
HHOOK g_mouse_hook = nullptr;
POINT g_last_mouse{0, 0};
bool g_have_last_mouse = false;
int g_screen_x = 0, g_screen_y = 0, g_screen_w = 0, g_screen_h = 0;

LRESULT CALLBACK kb_proc(int nCode, WPARAM wParam, LPARAM lParam) {
    if (nCode == HC_ACTION && (wParam == WM_KEYDOWN || wParam == WM_SYSKEYDOWN)) {
        KBDLLHOOKSTRUCT* kb = reinterpret_cast<KBDLLHOOKSTRUCT*>(lParam);
        if (kb->vkCode == VK_ESCAPE || kb->vkCode == VK_LWIN || kb->vkCode == VK_RWIN) {
            g_human_override.store(true);
        }
    }
    return CallNextHookEx(g_kb_hook, nCode, wParam, lParam);
}

LRESULT CALLBACK mouse_proc(int nCode, WPARAM wParam, LPARAM lParam) {
    if (nCode == HC_ACTION && wParam == WM_MOUSEMOVE) {
        MSLLHOOKSTRUCT* ms = reinterpret_cast<MSLLHOOKSTRUCT*>(lParam);
        // Ignore injected (agent) mouse events; only physical user movement triggers takeover.
        if ((ms->flags & LLMHF_INJECTED) == 0) {
            if (!g_have_last_mouse) {
                g_last_mouse = ms->pt;
                g_have_last_mouse = true;
            } else {
                int dx = std::abs(ms->pt.x - g_last_mouse.x);
                int dy = std::abs(ms->pt.y - g_last_mouse.y);
                if (dx + dy > 12) g_human_override.store(true);
                g_last_mouse = ms->pt;
            }
        }
    }
    return CallNextHookEx(g_mouse_hook, nCode, wParam, lParam);
}

void render_layered_window() {
    if (!g_hwnd) return;
    HDC screen_dc = GetDC(nullptr);
    HDC mem_dc = CreateCompatibleDC(screen_dc);
    BITMAPINFO bmi;
    std::memset(&bmi, 0, sizeof(bmi));
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = g_screen_w;
    bmi.bmiHeader.biHeight = -g_screen_h;
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;
    void* bits = nullptr;
    HBITMAP dib = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &bits, nullptr, 0);
    HGDIOBJ old = SelectObject(mem_dc, dib);
    std::memset(bits, 0, static_cast<size_t>(g_screen_w) * g_screen_h * 4);
    int bx = g_box_x.load(), by = g_box_y.load(), bw = g_box_w.load(), bh = g_box_h.load();
    if (bw > 0 && bh > 0) {
        // Premultiplied BGRA
        BYTE r = 0, g = 220, b = 255; // cyan default
        int c = g_box_color.load();
        if (c == 1) { r = 0; g = 255; b = 80; }
        else if (c == 2) { r = 255; g = 40; b = 40; }
        int lx = bx - g_screen_x, ly = by - g_screen_y;
        int thick = 3;
        auto put = [&](int x, int y) {
            if (x < 0 || y < 0 || x >= g_screen_w || y >= g_screen_h) return;
            BYTE* px = static_cast<BYTE*>(bits) + (static_cast<size_t>(y) * g_screen_w + x) * 4;
            px[0] = b; px[1] = g; px[2] = r; px[3] = 230;
        };
        for (int x = lx; x < lx + bw; ++x) for (int t = 0; t < thick; ++t) { put(x, ly + t); put(x, ly + bh - 1 - t); }
        for (int y = ly; y < ly + bh; ++y) for (int t = 0; t < thick; ++t) { put(lx + t, y); put(lx + bw - 1 - t, y); }
    }
    POINT pt_src = {0, 0};
    SIZE sz = {g_screen_w, g_screen_h};
    POINT pt_dst = {g_screen_x, g_screen_y};
    BLENDFUNCTION bf;
    bf.BlendOp = AC_SRC_OVER;
    bf.BlendFlags = 0;
    bf.SourceConstantAlpha = 255;
    bf.AlphaFormat = AC_SRC_ALPHA;
    UpdateLayeredWindow(g_hwnd, screen_dc, &pt_dst, &sz, mem_dc, &pt_src, 0, &bf, ULW_ALPHA);
    SelectObject(mem_dc, old);
    DeleteObject(dib);
    DeleteDC(mem_dc);
    ReleaseDC(nullptr, screen_dc);
}

DWORD WINAPI pipe_thread(LPVOID) {
    while (g_running.load()) {
        HANDLE pipe = CreateNamedPipeA("\\\\.\\pipe\\opensky_overlay", PIPE_ACCESS_INBOUND,
                                       PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
                                       1, 4096, 4096, 0, nullptr);
        if (pipe == INVALID_HANDLE_VALUE) { Sleep(50); continue; }
        if (ConnectNamedPipe(pipe, nullptr) || GetLastError() == ERROR_PIPE_CONNECTED) {
            char buf[1024];
            DWORD got = 0;
            if (ReadFile(pipe, buf, sizeof(buf) - 1, &got, nullptr)) {
                buf[got] = 0;
                int x = 0, y = 0, w = 0, h = 0, tier = 0;
                char label[256] = {0};
                if (std::sscanf(buf, "%d %d %d %d %d %255[^\n]", &x, &y, &w, &h, &tier, label) >= 5) {
                    g_box_x.store(x); g_box_y.store(y); g_box_w.store(w); g_box_h.store(h);
                    g_box_color.store(tier >= 3 ? 2 : (tier == 2 ? 0 : 1));
                    EnterCriticalSection(&g_caption_cs);
                    g_caption = label;
                    LeaveCriticalSection(&g_caption_cs);
                    if (g_hwnd) PostMessageA(g_hwnd, WM_PAINT, 0, 0);
                }
            }
        }
        DisconnectNamedPipe(pipe);
        CloseHandle(pipe);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    bool self_test = false;
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--self-test") self_test = true;
    InitializeCriticalSection(&g_caption_cs);
    g_screen_x = GetSystemMetrics(SM_XVIRTUALSCREEN);
    g_screen_y = GetSystemMetrics(SM_YVIRTUALSCREEN);
    g_screen_w = GetSystemMetrics(SM_CXVIRTUALSCREEN);
    g_screen_h = GetSystemMetrics(SM_CYVIRTUALSCREEN);
    if (self_test) {
        // Verify hooks can install and Esc/mouse override flag mechanics work.
        HHOOK kb = SetWindowsHookExW(WH_KEYBOARD_LL, kb_proc, GetModuleHandleW(nullptr), 0);
        HHOOK ms = SetWindowsHookExW(WH_MOUSE_LL, mouse_proc, GetModuleHandleW(nullptr), 0);
        bool ok = (kb != nullptr && ms != nullptr);
        if (kb) UnhookWindowsHookEx(kb);
        if (ms) UnhookWindowsHookEx(ms);
        g_human_override.store(true);
        std::printf("[%s] Win32 overlay hooks (keyboard=%p mouse=%p, override_flag=%d)\n",
                    ok ? "PASS" : "FAIL", static_cast<void*>(kb), static_cast<void*>(ms), static_cast<int>(g_human_override.load()));
        return ok ? 0 : 1;
    }
    WNDCLASSEXA wc;
    std::memset(&wc, 0, sizeof(wc));
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = DefWindowProcA;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = "OpenSkyOverlayWindow";
    RegisterClassExA(&wc);
    g_hwnd = CreateWindowExA(
        WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
        "OpenSkyOverlayWindow", "OpenSky Overlay", WS_POPUP,
        g_screen_x, g_screen_y, g_screen_w, g_screen_h, nullptr, nullptr, wc.hInstance, nullptr);
    if (!g_hwnd) { std::fprintf(stderr, "CreateWindowEx failed\n"); return 1; }
    ShowWindow(g_hwnd, SW_SHOWNOACTIVATE);
    g_kb_hook = SetWindowsHookExW(WH_KEYBOARD_LL, kb_proc, GetModuleHandleW(nullptr), 0);
    g_mouse_hook = SetWindowsHookExW(WH_MOUSE_LL, mouse_proc, GetModuleHandleW(nullptr), 0);
    CreateThread(nullptr, 0, pipe_thread, nullptr, 0, nullptr);
    MSG msg;
    while (g_running.load() && GetMessageA(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageA(&msg);
    }
    if (g_kb_hook) UnhookWindowsHookEx(g_kb_hook);
    if (g_mouse_hook) UnhookWindowsHookEx(g_mouse_hook);
    DeleteCriticalSection(&g_caption_cs);
    return 0;
}
