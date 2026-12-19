// Agent 7: verifier-security — .pkrdx v2 ABI, tokenizer, GUI-JEPA, mmap, NVMe, Theorem 5
// Build: g++ -std=c++17 -O2 -mavx2 -mfma engine/pocketradix/test_pkrdx_v2.cpp -o build/test_pkrdx_v2
#include "pkrdx_v2.hpp"
#include "opensky_protocol.hpp"
#include "bpe_tokenizer.hpp"
#include "gui_jepa_native.hpp"
#include "mmap_win32.hpp"
#include "async_nvme_win32.hpp"
#include "pocketradix.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace pocketradix;
static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("[FAIL] %s\n", msg); ++g_fail; } } while (0)

static void test_header_layout() {
    v2::PkrdxV2Header h;
    v2::header_init(h);
    CHECK(!v2::header_valid(h), "v2 header invalid before dims set");
    h.num_layers = 28; h.hidden_dim = 1536; h.vocab_size = 151936;
    CHECK(v2::header_valid(h), "v2 header valid with Qwen2.5-0.5B dims");
    CHECK(v2::align_up(1) == 64, "align_up(1)==64");
    CHECK(v2::align_up(64) == 64, "align_up(64)==64");
    CHECK(v2::align_up(65) == 128, "align_up(65)==128");
    h.section_offsets[v2::SEC_TOKENIZER] = 256;
    h.section_offsets[v2::SEC_XGRAMMAR] = 512;
    CHECK(v2::section_size(h, v2::SEC_TOKENIZER, 4096) == 256, "section_size derives next offset");
    CHECK(sizeof(v2::LayerTableEntry) == 96, "LayerTableEntry is 96 bytes");

    // Split-half repack: interleaved -> split-half (per 32 block)
    uint8_t interleaved[16], split[16], back[16];
    for (int i = 0; i < 16; ++i) interleaved[i] = static_cast<uint8_t>(((2 * i + 1) & 0xF) << 4 | ((2 * i) & 0xF));
    v2::repack_split_half_32(interleaved, split);
    bool ok = true;
    for (int i = 0; i < 16; ++i) {
        uint8_t expect = static_cast<uint8_t>((i & 0xF) | (((i + 16) & 0xF) << 4));
        if (split[i] != expect) ok = false;
    }
    std::printf("[%s] .pkrdx v2 header + split-half repack\n", ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
    (void)back;
}

static void test_protocol() {
    std::string js = "{\"goal\":\"Open Settings\",\"tier\":2,\"margin\":0.25}";
    std::string s; double n = 0;
    CHECK(opensky::proto::json_find_string(js, "goal", s) && s == "Open Settings", "json_find_string");
    CHECK(opensky::proto::json_find_number(js, "margin", n) && std::fabs(n - 0.25) < 1e-9, "json_find_number");
    opensky::proto::DecideActionResponse r;
    r.tier = opensky::proto::TIER_1_GUI_JEPA;
    r.action = "CLICK"; r.target_index = 3; r.target_label = "Wi\"Fi";
    r.bounds[0] = 10; r.bounds[1] = 20; r.bounds[2] = 110; r.bounds[3] = 60;
    r.margin = 0.42; r.entropy = 0.13; r.latency_ms = 0.51;
    std::string out = opensky::proto::decide_action_to_json(r);
    std::string act;
    CHECK(opensky::proto::json_find_string(out, "action", act) && act == "CLICK", "decide_action_to_json action");
    CHECK(out.find("\"action\":\"CLICK\"") != std::string::npos, "protocol json action field");
    std::printf("[PASS] OpenSky Protocol v2 JSON helpers\n");
}

static void test_bpe() {
    BPETokenizer t = BPETokenizer::byte_level();
    std::vector<uint32_t> ids = t.encode("Open Settings", false, false);
    std::string back = t.decode(ids);
    CHECK(back == "Open Settings", "BPE byte-level encode/decode roundtrip");
    std::vector<uint32_t> ids_special = t.encode("Open Settings", true, true);
    CHECK(ids_special.size() == ids.size() + 2 && ids_special.front() == 1 && ids_special.back() == 2, "BPE BOS/EOS");
    std::vector<uint8_t> blob = t.serialize();
    BPETokenizer t2;
    CHECK(t2.load_binary(blob.data(), blob.size()), "BPE binary load");
    CHECK(t2.decode(t2.encode("Settings")) == "Settings", "BPE deserialized encode/decode");

    // Greedy longest-match with custom multi-char tokens
    BPETokenizer c;
    c.add_token(0, "<unk>"); c.add_token(1, "<s>"); c.add_token(2, "</s>");
    c.add_token(3, "Open"); c.add_token(4, "Settings"); c.add_token(5, "O"); c.add_token(6, "p"); c.add_token(7, "e"); c.add_token(8, "n");
    c.add_token(9, "S"); c.add_token(10, "t"); c.add_token(11, "i"); c.add_token(12, "g"); c.add_token(13, "s");
    c.bos_id = 1; c.eos_id = 2; c.finalize();
    auto ids2 = c.encode("OpenSettings");
    CHECK(ids2.size() == 2 && ids2[0] == 3 && ids2[1] == 4, "BPE greedy longest-match");
    std::printf("[PASS] Native C++17 BPE tokenizer\n");
}

static void test_gui_jepa() {
    Int8GuiJepaPolicy p;
    p.init_zero(32, 16);
    p.gate.min_score = 0.05f; p.gate.min_margin = 0.05f; p.gate.max_norm_entropy = 0.85f;
    auto d1 = p.decide("Enable Wi-Fi", {"Wi-Fi", "Bluetooth", "Battery", "Display"});
    CHECK(d1.best_index == 0, "GUI-JEPA picks matching label");
    CHECK(d1.probs.size() == 4 && d1.norm_entropy >= 0.0f && d1.norm_entropy <= 1.0f, "GUI-JEPA entropy range");
    auto blob = p.serialize();
    Int8GuiJepaPolicy p2;
    CHECK(p2.deserialize(blob.data(), blob.size()), "GUI-JEPA INT8 deserialize");
    auto d2 = p2.decide("Enable Wi-Fi", {"Wi-Fi", "Bluetooth", "Battery", "Display"});
    CHECK(d1.best_index == d2.best_index, "GUI-JEPA roundtrip decision identical");
    CHECK(blob.size() < 500 * 1024, "GUI-JEPA INT8 blob < 500 KB");
    std::printf("[PASS] Native INT8 GUI-JEPA policy (blob=%zu bytes, best_score=%.3f, H=%.3f)\n",
                blob.size(), d1.best_score, d1.norm_entropy);
}

static void test_mmap_and_nvme() {
    const std::string path = "build/_pkrdx_v2_mmap_test.bin";
    std::vector<uint8_t> payload(16384);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>((i * 13 + 7) & 0xFF);
    {
        std::ofstream os(path.c_str(), std::ios::binary | std::ios::trunc);
        os.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }
    MappedFile mf;
    bool ok = mf.open(path);
    CHECK(ok && mf.size() == payload.size(), "MappedFile open + size");
    CHECK(ok && std::memcmp(mf.data(), payload.data(), payload.size()) == 0, "MappedFile zero-copy bytes match");
    mf.advise_willneed();
    mf.advise_sequential();
    mf.evict_cold_pages();
    mf.close();
    std::printf("[%s] Win32 MapViewOfFile zero-copy loader (%zu bytes)\n", ok ? "PASS" : "FAIL", payload.size());
    if (!ok) ++g_fail;

    // Async NVMe arena: write 4K aligned page then read back (sync path always tested).
    const std::string npath = "build/_opensky_nvme_page.bin";
    uint8_t page[4096];
    for (int i = 0; i < 4096; ++i) page[i] = static_cast<uint8_t>((i * 5 + 3) & 0xFF);
    {
        std::ofstream os(npath.c_str(), std::ios::binary | std::ios::trunc);
        os.write(reinterpret_cast<const char*>(page), 4096);
    }
    AsyncNvmeArena arena;
    bool aok = arena.open(npath, false);
    CHECK(aok, "AsyncNvmeArena open (unified-DRAM sync fallback)");
    if (aok) {
        uint8_t* buf = arena.alloc_aligned_page();
        CHECK((reinterpret_cast<uintptr_t>(buf) % 4096) == 0, "NVMe page 4KiB aligned");
        CHECK(arena.submit_read(0, buf), "NVMe submit_read sync fallback");
        CHECK(std::memcmp(buf, page, 4096) == 0, "NVMe page bytes match");
        arena.free_aligned_page(buf);
        arena.close();
    }
    std::printf("[PASS] AsyncNvmeArena 4KiB aligned page I/O\n");
}

static void test_theorem5_canary() {
    UiDeltaRadixTree tree;
    const std::string canary = "OTP_948271_CANARY_SECRET";
    std::vector<uint8_t> secret(canary.begin(), canary.end());
    std::vector<uint8_t> public_page = {'p', 'u', 'b', 'l', 'i', 'c'};
    uint32_t pid_secret = tree.insert_page(0xDEADBEEF, 1, 0, TaintPrivilege::EPHEMERAL_SECRET, secret);
    uint32_t pid_pub = tree.insert_page(0xCAFEBABE, 1, 0, TaintPrivilege::USER, public_page);
    int cleared = tree.unlearn_secret_pages();
    CHECK(cleared == 1, "Theorem 5 cleared exactly 1 secret page");
    const MicroPageSlot& slot = tree.get_page(pid_secret);
    int surviving = 0;
    for (uint8_t b : slot.payload) if (b != 0) ++surviving;
    CHECK(surviving == 0, "Theorem 5 zero residual canary bytes");
    uint32_t tmp = 0;
    CHECK(!tree.lookup(0xDEADBEEF, tmp), "Theorem 5 secret page unhashed");
    const MicroPageSlot& pub = tree.get_page(pid_pub);
    CHECK(pub.payload == public_page, "Theorem 5 non-secret page preserved");
    std::printf("[%s] Theorem 5 volatile zeroization (cleared=%d, surviving=%d)\n",
                (surviving == 0 && cleared == 1) ? "PASS" : "FAIL", cleared, surviving);
}

int main() {
    std::printf("=== OpenSky .pkrdx v2 ABI / Operator Gate (Agent 7) ===\n");
    test_header_layout();
    test_protocol();
    test_bpe();
    test_gui_jepa();
    test_mmap_and_nvme();
    test_theorem5_canary();
    if (g_fail == 0) { std::printf("ALL PKRDX V2 / OPERATOR GATES PASSED!\n"); return 0; }
    std::printf("%d GATE(S) FAILED\n", g_fail);
    return 1;
}
