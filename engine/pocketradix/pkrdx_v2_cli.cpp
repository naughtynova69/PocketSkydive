// OpenSky .pkrdx v2 Greedy CLI (Agent 4/7 handoff)
// Build: g++ -std=c++17 -O2 -mavx2 -mfma -Iengine/pocketradix engine/pocketradix/pkrdx_v2_cli.cpp -o build/pkrdx_v2_cli
// Usage:
//   pkrdx_v2_cli --model model.pkrdx --prompt-ids "1,2,3" --max-tokens 100 --ignore-eos --out tokens.json
//   pkrdx_v2_cli --model model.pkrdx --prompt "def fib(n):" --max-tokens 64
#include "pkrdx_v2_runtime.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace pocketradix;

static std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> ids;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        ids.push_back(std::atoi(item.c_str()));
    }
    return ids;
}

int main(int argc, char** argv) {
    std::string model_path, prompt_ids_str, prompt_text, out_path;
    int max_tokens = 64;
    bool ignore_eos = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--prompt-ids" && i + 1 < argc) prompt_ids_str = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt_text = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--ignore-eos") ignore_eos = true;
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: pkrdx_v2_cli --model <pkrdx> [--prompt-ids ids | --prompt text] --max-tokens N [--ignore-eos] [--out file]\n");
        return 2;
    }
    PkrdxV2Runtime rt;
    if (!rt.load(model_path)) {
        std::fprintf(stderr, "Failed to load .pkrdx v2: %s\n", model_path.c_str());
        return 1;
    }
    std::vector<int> prompt_ids;
    if (!prompt_ids_str.empty()) {
        prompt_ids = parse_ids(prompt_ids_str);
    } else {
        BPETokenizer byte_tok;
        const BPETokenizer* tok = rt.tokenizer().ready() ? &rt.tokenizer() : &byte_tok;
        if (!rt.tokenizer().ready()) byte_tok = BPETokenizer::byte_level();
        if (!prompt_text.empty()) {
            std::vector<uint32_t> enc = tok->encode(prompt_text, true, false);
            prompt_ids.assign(enc.begin(), enc.end());
        }
        if (prompt_ids.empty()) prompt_ids.push_back(static_cast<int>(tok->bos_id));
    }
    rt.reset_state();
    int pos = 0;
    std::vector<float> logits;
    for (int id : prompt_ids) {
        logits = rt.forward_token(id, pos++);
    }
    if (logits.empty()) { std::fprintf(stderr, "Empty logits\n"); return 1; }
    std::vector<int> generated;
    int eos = rt.tokenizer().ready() ? static_cast<int>(rt.tokenizer().eos_id) : -1;
    for (int step = 0; step < max_tokens; ++step) {
        int best = 0;
        float best_v = logits[0];
        for (size_t i = 1; i < logits.size(); ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = static_cast<int>(i); }
        }
        generated.push_back(best);
        if (!ignore_eos && best == eos) break;
        logits = rt.forward_token(best, pos++);
    }
    std::ostringstream os;
    os << "{\"model\":\"" << model_path << "\",\"prompt_ids\":[";
    for (size_t i = 0; i < prompt_ids.size(); ++i) { if (i) os << ","; os << prompt_ids[i]; }
    os << "],\"tokens\":[";
    for (size_t i = 0; i < generated.size(); ++i) { if (i) os << ","; os << generated[i]; }
    os << "],\"num_tokens\":" << generated.size() << "}\n";
    if (!out_path.empty()) {
        std::ofstream of(out_path.c_str(), std::ios::trunc);
        of << os.str();
    } else {
        std::cout << os.str();
    }
    return 0;
}
