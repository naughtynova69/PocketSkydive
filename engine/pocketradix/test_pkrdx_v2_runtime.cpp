// Agent 7: verifier-security — .pkrdx v2 Runtime Forward Gate
#include "pkrdx_v2_runtime.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace pocketradix;

int main(int argc, char** argv) {
    std::string model_path = "prep/fixtures/mini_hybrid_v2.pkrdx";
    std::string dump_path = "build/v2_runtime_logits.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--dump" && i + 1 < argc) dump_path = argv[++i];
    }
    PkrdxV2Runtime rt;
    if (!rt.load(model_path)) {
        std::printf("[FAIL] load %s\n", model_path.c_str());
        return 1;
    }
    const auto& h = rt.header();
    std::printf("[PASS] loaded .pkrdx v2: layers=%u d=%u vocab=%u experts=%u tied_lm_head=%s\n",
                h.num_layers, h.hidden_dim, h.vocab_size, h.num_experts,
                (h.flags & v2::FLAG_TIED_LM_HEAD) ? "true" : "false");
    int fail = 0;
    auto logits0 = rt.forward_token(0, 0);
    if (static_cast<uint32_t>(logits0.size()) != h.vocab_size) {
        std::printf("[FAIL] logits size %zu != vocab %u\n", logits0.size(), h.vocab_size);
        ++fail;
    }
    bool finite = true;
    for (float v : logits0) if (!std::isfinite(v)) finite = false;
    if (!finite) { std::printf("[FAIL] non-finite logits\n"); ++fail; }
    else std::printf("[PASS] forward_token(0,0) finite logits (%zu)\n", logits0.size());

    rt.reset_state();
    auto logits0b = rt.forward_token(0, 0);
    float max_diff = 0.0f;
    for (size_t i = 0; i < logits0.size(); ++i) {
        float d = std::fabs(logits0[i] - logits0b[i]);
        if (d > max_diff) max_diff = d;
    }
    if (max_diff > 1e-6f) { std::printf("[FAIL] non-deterministic forward max_diff=%g\n", max_diff); ++fail; }
    else std::printf("[PASS] deterministic reset/replay (max_diff=%.3e)\n", max_diff);

    rt.reset_state();
    auto a0 = rt.forward_token(0, 0);
    auto a1 = rt.forward_token(1, 1);
    auto a2 = rt.forward_token(2, 2);
    rt.reset_state();
    auto b0 = rt.forward_token(1, 0);
    float diff_tok = 0.0f;
    for (size_t i = 0; i < a0.size(); ++i) diff_tok = std::max(diff_tok, std::fabs(a0[i] - b0[i]));
    bool seq_finite = true;
    for (float v : a1) if (!std::isfinite(v)) seq_finite = false;
    for (float v : a2) if (!std::isfinite(v)) seq_finite = false;
    if (!seq_finite || diff_tok < 1e-6f) {
        std::printf("[FAIL] sequence/token sensitivity (finite=%d diff=%g)\n", seq_finite ? 1 : 0, diff_tok);
        ++fail;
    } else {
        std::printf("[PASS] multi-token sequence + token sensitivity (diff=%.4f)\n", diff_tok);
    }

    rt.reset_state();
    auto ref0 = rt.forward_token(0, 0);
    auto ref1 = rt.forward_token(1, 1);
    std::ofstream os(dump_path.c_str(), std::ios::trunc);
    if (os.is_open()) {
        os.precision(9);
        os << "{\"vocab\":" << h.vocab_size << ",\"token0_pos0\":[";
        for (size_t i = 0; i < ref0.size(); ++i) { if (i) os << ","; os << ref0[i]; }
        os << "],\"token1_pos1\":[";
        for (size_t i = 0; i < ref1.size(); ++i) { if (i) os << ","; os << ref1[i]; }
        os << "]}\n";
        std::printf("[INFO] dumped logits -> %s\n", dump_path.c_str());
    }
    if (fail == 0) {
        std::printf("ALL PKRDX V2 RUNTIME GATES PASSED!\n");
        return 0;
    }
    std::printf("%d GATE(S) FAILED\n", fail);
    return 1;
}
