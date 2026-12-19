// PocketSkydive / OpenSky-Android Native C++17 JNI Bridge (Agent 5: mobile-opensky)
// Zero external runtime dependencies. Exposes:
//  - Tier-0 Trace-Cache
//  - Tier-1 INT8 Neural GUI-JEPA + CalibratedDecisionGate (margin + entropy)
//  - Tier-2 on-device PocketRadix constrained action decode + Trace-Cache self-distillation
//  - Theorem 5 volatile secret zeroization, memory trim, thermal thread budget, telemetry

#include "pocketradix.hpp"
#include "pocketradix_engine.hpp"
#include "pkrdx_v2.hpp"
#include "bpe_tokenizer.hpp"
#include "gui_jepa_native.hpp"
#include "mmap_win32.hpp"
#include "scratch_arena.hpp"

#include <jni.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace pocketradix;

namespace {

struct NativeState {
    UiDeltaRadixTree radix_tree;
    PocketRadixEngine engine;
    bool engine_loaded = false;   // v1 weights loaded for Tier-2 forward
    bool v2_loaded = false;       // .pkrdx v2 header/tokenizer/jepa mapped
    MappedFile v2_map;
    v2::PkrdxV2Header v2_hdr;
    BPETokenizer tokenizer;
    Int8GuiJepaPolicy jepa;
    // Tier-0 Trace-Cache: "goal||pkg||prefix_hash" -> canonical lowercase label
    std::unordered_map<std::string, std::string> trace_cache;
    std::atomic<int> thread_budget{6};
    double last_tok_s = 0.0;
    double last_load_ms = 0.0;
    std::string backend = "NEON+DotProd";
};

NativeState& state() {
    static NativeState s;
    return s;
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

uint32_t fnv1a_32(const std::string& s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) { h ^= c; h *= 16777619u; }
    return h;
}

long read_rss_kb() {
#if defined(__ANDROID__) || defined(__linux__)
    std::ifstream f("/proc/self/statm");
    long size = 0, resident = 0;
    if (f >> size >> resident) {
        long page_kb = 4;
        return resident * page_kb;
    }
#endif
    return 0;
}

std::vector<float> encode_hash_128(const std::string& text) {
    constexpr int D = 128;
    std::vector<float> v(D, 0.0f);
    std::istringstream iss(to_lower(text));
    std::string tok;
    while (iss >> tok) {
        uint32_t h = fnv1a_32(tok);
        v[h % D] += ((h >> 8) & 1u) ? -1.0f : 1.0f;
        if (tok.size() >= 3) {
            for (size_t i = 0; i + 3 <= tok.size(); ++i) {
                uint32_t hg = fnv1a_32(tok.substr(i, 3));
                v[hg % D] += ((hg >> 8) & 1u) ? -1.0f : 1.0f;
            }
        }
    }
    float norm = 1e-8f;
    for (float x : v) norm += x * x;
    norm = std::sqrt(norm);
    for (float& x : v) x /= norm;
    return v;
}

// Tier-2 constrained action decode using the on-device PocketRadix engine.
// Returns (parsed_index, tokens_generated, raw_text). index=-1 if unparsed.
struct Tier2Result {
    int index = -1;
    int tokens = 0;
    std::string text;
    std::string action = "CLICK";
};

Tier2Result run_tier2_constrained(const std::string& goal,
                                  const std::vector<std::string>& cands) {
    Tier2Result out;
    NativeState& st = state();
    if (!st.engine_loaded) return out;
    BPETokenizer byte_tok;
    const BPETokenizer* tok = &st.tokenizer;
    if (!st.tokenizer.ready()) {
        byte_tok = BPETokenizer::byte_level();
        tok = &byte_tok;
    }
    std::string prompt = "GOAL:" + goal + "|CAND:";
    for (size_t i = 0; i < cands.size(); ++i) {
        if (i) prompt += ";";
        prompt += std::to_string(i) + ":" + cands[i];
    }
    std::vector<uint32_t> ids = tok->encode(prompt, true, false);
    if (ids.size() > 64) ids.resize(64);
    st.engine.reset_state();
    int pos = 0;
    std::vector<float> logits;
    for (uint32_t id : ids) {
        logits = st.engine.forward_token(static_cast<int>(id), pos++);
    }
    if (logits.empty()) return out;
    // Allowed action tokens from vocab: ACT:*, digits, CLICK/TYPE/SCROLL/BACK/DONE
    std::vector<uint32_t> allowed;
    const size_t vocab_n = st.tokenizer.ready() ? st.tokenizer.vocab_size() : 0;
    for (uint32_t id = 0; id < vocab_n && id < 4096; ++id) {
        // We only have encode/decode API; use decode of single token via a tiny helper:
        // Build candidate list from known action words by encoding.
        (void)id;
        break;
    }
    // Determine allowed ids by encoding action grammar symbols.
    const char* symbols[] = {"ACT:CLICK:", "ACT:TYPE:", "ACT:SCROLL:", "ACT:BACK", "ACT:DONE",
                             "CLICK", "TYPE", "SCROLL", "BACK", "DONE", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"};
    for (const char* sym : symbols) {
        auto sid = tok->encode(sym, false, false);
        for (uint32_t s : sid) allowed.push_back(s);
    }
    std::sort(allowed.begin(), allowed.end());
    allowed.erase(std::unique(allowed.begin(), allowed.end()), allowed.end());
    if (allowed.empty()) return out;
    uint32_t last = ids.back();
    for (int step = 0; step < 6; ++step) {
        if (step > 0) logits = st.engine.forward_token(static_cast<int>(last), pos++);
        if (logits.empty()) break;
        uint32_t best_id = allowed[0];
        float best_val = -1e30f;
        for (uint32_t aid : allowed) {
            if (static_cast<size_t>(aid) < logits.size() && logits[aid] > best_val) {
                best_val = logits[aid];
                best_id = aid;
            }
        }
        std::vector<uint32_t> one{best_id};
        std::string piece = tok->decode(one);
        out.text += piece;
        out.tokens++;
        last = best_id;
        if (best_id == tok->eos_id) break;
    }
    // Parse action + target index from generated text
    std::string low = to_lower(out.text);
    int idx = -1;
    size_t colon = low.rfind(':');
    if (colon != std::string::npos) {
        for (size_t i = colon + 1; i < low.size(); ++i) {
            if (low[i] >= '0' && low[i] <= '9') {
                idx = idx < 0 ? (low[i] - '0') : (idx * 10 + (low[i] - '0'));
            } else if (idx >= 0) break;
        }
    }
    if (idx < 0) {
        for (char c : low) if (c >= '0' && c <= '9') { idx = c - '0'; break; }
    }
    if (idx >= 0 && static_cast<size_t>(idx) < cands.size()) out.index = idx;
    if (low.find("type") != std::string::npos) out.action = "TYPE";
    else if (low.find("scroll") != std::string::npos) out.action = "SCROLL";
    else if (low.find("back") != std::string::npos) out.action = "BACK";
    else if (low.find("done") != std::string::npos) out.action = "DONE";
    return out;
}

} // namespace

extern "C" JNIEXPORT jboolean JNICALL
Java_com_pocketskydive_app_PocketSkydiveNative_nativeLoadModel(
    JNIEnv* env, jobject /*thiz*/, jstring jpath) {
    const char* cpath = env->GetStringUTFChars(jpath, nullptr);
    std::string path(cpath ? cpath : "");
    env->ReleaseStringUTFChars(jpath, cpath);
    auto t0 = std::chrono::high_resolution_clock::now();
    NativeState& st = state();
    try {
        // Try .pkrdx v2 zero-copy mmap path first.
        if (st.v2_map.open(path) && st.v2_map.size() >= v2::kHeaderBytes) {
            v2::PkrdxV2Header h;
            std::memcpy(&h, st.v2_map.data(), sizeof(h));
            if (v2::header_valid(h)) {
                st.v2_hdr = h;
                st.v2_loaded = true;
                uint64_t fsz = st.v2_map.size();
                // Extract tokenizer section
                uint64_t tsz = v2::section_size(h, v2::SEC_TOKENIZER, fsz);
                if (tsz > 0) {
                    st.tokenizer.load_binary(st.v2_map.data() + h.section_offsets[v2::SEC_TOKENIZER], static_cast<size_t>(tsz));
                }
                // Extract INT8 GUI-JEPA section
                uint64_t gsz = v2::section_size(h, v2::SEC_GUI_JEPA, fsz);
                if (gsz > 0) {
                    st.jepa.deserialize(st.v2_map.data() + h.section_offsets[v2::SEC_GUI_JEPA], static_cast<size_t>(gsz));
                }
            }
        }
        // v1 weights still load into PocketRadixEngine for Tier-2 forward
        try {
            st.engine.load_pkrdx(path);
            st.engine_loaded = true;
        } catch (...) {
            st.engine_loaded = false;
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        st.last_load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return (st.v2_loaded || st.engine_loaded) ? JNI_TRUE : JNI_FALSE;
    } catch (...) {
        st.v2_loaded = false;
        st.engine_loaded = false;
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_pocketskydive_app_PocketSkydiveNative_nativeDecideAction(
    JNIEnv* env, jobject /*thiz*/,
    jstring jgoal, jstring jpkg, jstring jprefixHash, jstring jcandsPipe) {
    auto t0 = std::chrono::high_resolution_clock::now();

    auto to_str = [&](jstring js) {
        const char* p = env->GetStringUTFChars(js, nullptr);
        std::string out(p ? p : "");
        env->ReleaseStringUTFChars(js, p);
        return out;
    };

    const std::string goal = to_str(jgoal);
    const std::string pkg = to_str(jpkg);
    const std::string prefix_hash = to_str(jprefixHash);
    const std::string cands_pipe = to_str(jcandsPipe);

    std::vector<std::string> cands;
    std::istringstream css(cands_pipe);
    std::string item;
    while (std::getline(css, item, '|')) if (!item.empty()) cands.push_back(item);

    if (cands.empty()) {
        return env->NewStringUTF("{\"decision\":\"NO_CANDIDATES\",\"best_index\":-1,\"tier\":-1,\"margin\":0.0,\"entropy\":1.0,\"latency_ms\":0.0,\"tokens\":0}");
    }

    // Tier 0: Evidence-Constrained Trace-Cache (<0.05 ms, 0 tokens)
    const std::string ckey = to_lower(goal) + "||" + pkg + "||" + prefix_hash;
    auto it = state().trace_cache.find(ckey);
    if (it != state().trace_cache.end()) {
        for (size_t i = 0; i < cands.size(); ++i) {
            if (to_lower(cands[i]) == it->second) {
                auto t1 = std::chrono::high_resolution_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::ostringstream oss;
                oss << "{\"decision\":\"TRACE_CACHE\",\"best_index\":" << i
                    << ",\"tier\":0,\"margin\":1.0,\"entropy\":0.0,\"latency_ms\":" << ms
                    << ",\"tokens\":0}";
                return env->NewStringUTF(oss.str().c_str());
            }
        }
    }

    // Tier 1: INT8 Neural GUI-JEPA (if loaded) + CalibratedDecisionGate
    int best_idx = 0;
    float margin = 0.0f, h_norm = 1.0f, best_s = 0.0f;
    bool escalate = true;
    if (state().jepa.loaded) {
        PolicyDecision pd = state().jepa.decide(goal, cands);
        best_idx = pd.best_index;
        margin = pd.margin;
        h_norm = pd.norm_entropy;
        best_s = pd.best_score;
        escalate = pd.escalate;
    } else {
        const auto zg = encode_hash_128(goal);
        std::vector<float> scores(cands.size(), 0.0f);
        for (size_t i = 0; i < cands.size(); ++i) {
            const auto zc = encode_hash_128(cands[i]);
            float dot = 0.0f;
            for (size_t d = 0; d < zg.size(); ++d) dot += zg[d] * zc[d];
            scores[i] = dot;
        }
        float best_s_local = -1e9f, second_s = -1e9f;
        for (size_t i = 0; i < scores.size(); ++i) {
            if (scores[i] > best_s_local) { second_s = best_s_local; best_s_local = scores[i]; best_idx = static_cast<int>(i); }
            else if (scores[i] > second_s) second_s = scores[i];
        }
        margin = (scores.size() > 1) ? (best_s_local - second_s) : 1.0f;
        const float temp = 8.0f;
        float sum_e = 0.0f;
        std::vector<float> probs(scores.size());
        for (size_t i = 0; i < scores.size(); ++i) { probs[i] = std::exp((scores[i] - best_s_local) * temp); sum_e += probs[i]; }
        float h_ent = 0.0f;
        for (float p : probs) {
            float pn = p / std::max(sum_e, 1e-8f);
            if (pn > 1e-8f) h_ent -= pn * std::log(pn);
        }
        h_norm = (scores.size() > 1) ? (h_ent / std::log(static_cast<float>(scores.size()))) : 0.0f;
        best_s = best_s_local;
        escalate = !(margin >= 0.10f && h_norm <= 0.76f);
    }

    std::string decision = escalate ? "ESCALATE_SYSTEM2" : "EXECUTE_REFLEX";
    int tier = escalate ? 2 : 1;
    int tokens = 0;

    if (!escalate) {
        state().trace_cache[ckey] = to_lower(cands[static_cast<size_t>(best_idx)]);
    } else if (state().engine_loaded) {
        // Tier 2: on-device constrained action decode + self-distillation
        auto s2t0 = std::chrono::high_resolution_clock::now();
        Tier2Result r = run_tier2_constrained(goal, cands);
        tokens = r.tokens;
        if (r.index >= 0) {
            best_idx = r.index;
            decision = "SYSTEM2_RESOLVED";
            tier = 2;
            state().trace_cache[ckey] = to_lower(cands[static_cast<size_t>(best_idx)]);
        }
        auto s2t1 = std::chrono::high_resolution_clock::now();
        double s2ms = std::chrono::duration<double, std::milli>(s2t1 - s2t0).count();
        if (s2ms > 0.0) state().last_tok_s = tokens > 0 ? (tokens * 1000.0 / s2ms) : state().last_tok_s;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::ostringstream oss;
    oss << "{\"decision\":\"" << decision << "\",\"best_index\":" << best_idx
        << ",\"tier\":" << tier
        << ",\"margin\":" << margin
        << ",\"entropy\":" << h_norm
        << ",\"score\":" << best_s
        << ",\"latency_ms\":" << ms
        << ",\"tokens\":" << tokens << "}";
    return env->NewStringUTF(oss.str().c_str());
}

extern "C" JNIEXPORT jint JNICALL
Java_com_pocketskydive_app_PocketSkydiveNative_nativeUnlearnSecrets(
    JNIEnv* /*env*/, jobject /*thiz*/) {
    NativeState& st = state();
    int cleared = st.radix_tree.unlearn_secret_pages();
    // Drop trace-cache entries that could contain ephemeral secret hints.
    for (auto it = st.trace_cache.begin(); it != st.trace_cache.end(); ) {
        if (it->first.find("otp") != std::string::npos || it->first.find("password") != std::string::npos)
            it = st.trace_cache.erase(it);
        else ++it;
    }
    return cleared;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_pocketskydive_app_PocketSkydiveNative_nativeGetTelemetry(
    JNIEnv* env, jobject /*thiz*/) {
    NativeState& st = state();
    std::ostringstream oss;
    oss << "{\"backend\":\"" << st.backend << "\",\"threads\":" << st.thread_budget.load()
        << ",\"rss_kb\":" << read_rss_kb()
        << ",\"v1_loaded\":" << (st.engine_loaded ? "true" : "false")
        << ",\"v2_loaded\":" << (st.v2_loaded ? "true" : "false")
        << ",\"load_ms\":" << st.last_load_ms
        << ",\"tok_s\":" << st.last_tok_s
        << ",\"trace_entries\":" << st.trace_cache.size() << "}";
    return env->NewStringUTF(oss.str().c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_com_pocketskydive_app_PocketSkydiveNative_nativeTrimMemory(
    JNIEnv* /*env*/, jobject /*thiz*/, jint /*level*/) {
    NativeState& st = state();
    if (st.v2_map.is_open()) st.v2_map.evict_cold_pages();
    if (st.trace_cache.size() > 2048) st.trace_cache.clear();
}

extern "C" JNIEXPORT void JNICALL
Java_com_pocketskydive_app_PocketSkydiveNative_nativeSetThreadBudget(
    JNIEnv* /*env*/, jobject /*thiz*/, jint threads) {
    int t = static_cast<int>(threads);
    if (t < 1) t = 1;
    if (t > 8) t = 8;
    state().thread_budget.store(t);
}
