#pragma once
// OpenSky .pkrdx v2 Zero-Copy Runtime
// Loads PKR2 via mmap/MapViewOfFile, parses 64-byte aligned QT2 tensor records
// (FP16 scales/zeros, split-half W4A16, FP32, ternary), and runs a full
// token-by-token forward pass: FP16 embeddings, RMSNorm, RoPE/GQA attention,
// DeltaNet-style linear attention, MoE SwiGLU FFN, tied/untied LM head.
// Zero external runtime dependencies (C++17 + OS headers + kernels_x86 scalar/AVX2).

#include "pkrdx_v2.hpp"
#include "mmap_win32.hpp"
#include "kernels_x86.hpp"
#include "kernels_arm64.hpp"
#include "thread_pool.hpp"
#include "scratch_arena.hpp"
#include "bpe_tokenizer.hpp"
#include "gui_jepa_native.hpp"
#include "pocketradix_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace pocketradix {

class PkrdxV2Runtime {
public:
    struct Qt2Tensor {
        int out_dim = 0;
        int in_dim = 0;
        int layout = 0;
        int group_size = 32;
        int n_groups = 0;
        const uint8_t* packed = nullptr;
        const uint16_t* scales = nullptr;
        const uint16_t* zeros = nullptr;
        const uint16_t* bias = nullptr;
        uint64_t rec_bytes = 0;
        bool valid = false;
    };

    PkrdxV2Runtime() = default;
    ~PkrdxV2Runtime() = default;
    PkrdxV2Runtime(const PkrdxV2Runtime&) = delete;
    PkrdxV2Runtime& operator=(const PkrdxV2Runtime&) = delete;

    bool load(const std::string& path) {
        loaded_ = false;
        layers_.clear();
        if (!map_.open(path)) return false;
        if (map_.size() < v2::kHeaderBytes) return false;
        std::memcpy(&hdr_, map_.data(), sizeof(hdr_));
        if (!v2::header_valid(hdr_)) return false;
        const uint64_t fsz = map_.size();
        const uint8_t* base = map_.data();
        layers_base_off_ = hdr_.section_offsets[v2::SEC_LAYERS];
        if (layers_base_off_ == 0 || layers_base_off_ >= fsz) return false;

        uint64_t emb_off = hdr_.section_offsets[v2::SEC_EMBED];
        uint64_t emb_size = v2::section_size(hdr_, v2::SEC_EMBED, fsz);
        uint64_t need_emb = static_cast<uint64_t>(hdr_.vocab_size) * hdr_.hidden_dim * 2u;
        if (emb_off == 0 || emb_size < need_emb) return false;
        embed_ = reinterpret_cast<const uint16_t*>(base + emb_off);

        uint64_t fn_off = hdr_.section_offsets[v2::SEC_FINAL_NRM];
        uint64_t fn_size = v2::section_size(hdr_, v2::SEC_FINAL_NRM, fsz);
        if (fn_off == 0 || fn_size < static_cast<uint64_t>(hdr_.hidden_dim) * 2u) return false;
        const uint16_t* fn_ptr = reinterpret_cast<const uint16_t*>(base + fn_off);
        final_norm_.resize(hdr_.hidden_dim);
        for (uint32_t i = 0; i < hdr_.hidden_dim; ++i) final_norm_[i] = x86::f16_to_f32(fn_ptr[i]);

        uint64_t tok_off = hdr_.section_offsets[v2::SEC_TOKENIZER];
        uint64_t tok_size = v2::section_size(hdr_, v2::SEC_TOKENIZER, fsz);
        if (tok_off != 0 && tok_size > 0) {
            tokenizer_.load_binary(base + tok_off, static_cast<size_t>(tok_size));
        }

        // Parse optional XGrammar-2 precomputed allowed-token bitmasks
        xgrammar_states_.clear();
        xgrammar_mask_bytes_ = 0;
        uint64_t xg_off = hdr_.section_offsets[v2::SEC_XGRAMMAR];
        uint64_t xg_size = v2::section_size(hdr_, v2::SEC_XGRAMMAR, fsz);
        if (xg_off != 0 && xg_size >= 8u) {
            uint32_t n_states = 0, m_bytes = 0;
            std::memcpy(&n_states, base + xg_off, 4);
            std::memcpy(&m_bytes, base + xg_off + 4, 4);
            if (n_states > 0 && n_states <= 64 && m_bytes > 0 &&
                8u + static_cast<uint64_t>(n_states) * m_bytes <= xg_size) {
                xgrammar_mask_bytes_ = static_cast<size_t>(m_bytes);
                xgrammar_states_.resize(n_states);
                const uint8_t* ptr = base + xg_off + 8u;
                for (uint32_t s = 0; s < n_states; ++s) {
                    xgrammar_states_[s].assign(ptr + static_cast<size_t>(s) * m_bytes,
                                               ptr + static_cast<size_t>(s + 1) * m_bytes);
                }
            }
        }

        // Parse optional INT8 Neural GUI-JEPA section
        jepa_ = Int8GuiJepaPolicy{};
        uint64_t gj_off = hdr_.section_offsets[v2::SEC_GUI_JEPA];
        uint64_t gj_size = v2::section_size(hdr_, v2::SEC_GUI_JEPA, fsz);
        if (gj_off != 0 && gj_size > 0) {
            jepa_.deserialize(base + gj_off, static_cast<size_t>(gj_size));
        }

        // Parse optional RQ2 steering subspace tables: tau[L][4], layer_gain[L][4], U[L][k][d] FP16
        has_steering_ = false;
        steer_tau_ptr_ = nullptr;
        steer_gain_ptr_ = nullptr;
        steer_u_ptr_ = nullptr;
        steer_rank_ = static_cast<int>(hdr_.steering_rank);
        if (steer_rank_ > 4) steer_rank_ = 4;
        uint64_t st_off = hdr_.section_offsets[v2::SEC_STEERING];
        uint64_t st_size = v2::section_size(hdr_, v2::SEC_STEERING, fsz);
        if (st_off != 0 && steer_rank_ > 0) {
            const uint64_t meta_bytes = static_cast<uint64_t>(hdr_.num_layers) * 4u * sizeof(float);
            const uint64_t u_bytes = static_cast<uint64_t>(hdr_.num_layers) *
                                     static_cast<uint64_t>(steer_rank_) *
                                     static_cast<uint64_t>(hdr_.hidden_dim) * sizeof(uint16_t);
            if (st_size >= 2u * meta_bytes + u_bytes) {
                steer_tau_ptr_ = reinterpret_cast<const float*>(base + st_off);
                steer_gain_ptr_ = reinterpret_cast<const float*>(base + st_off + meta_bytes);
                steer_u_ptr_ = reinterpret_cast<const uint16_t*>(base + st_off + 2u * meta_bytes);
                has_steering_ = true;
            }
        }
        peak_steer_layer_ = (hdr_.num_layers > 24) ? 24 : (static_cast<int>(hdr_.num_layers) - 1);
        for (int j = 0; j < 4; ++j) layer24_proj_[j] = 0.0f;

        tied_lm_head_ = (hdr_.flags & v2::FLAG_TIED_LM_HEAD) != 0;
        lm_head_.valid = false;
        if (!tied_lm_head_) {
            uint64_t lm_off = hdr_.section_offsets[v2::SEC_LM_HEAD];
            if (lm_off == 0) return false;
            lm_head_ = parse_qt2_abs(lm_off);
            if (!lm_head_.valid) return false;
        }

        uint64_t lt_off = hdr_.section_offsets[v2::SEC_LAYER_TBL];
        uint64_t lt_size = v2::section_size(hdr_, v2::SEC_LAYER_TBL, fsz);
        const uint32_t n_layers = hdr_.num_layers;
        if (lt_off == 0 || lt_size < static_cast<uint64_t>(n_layers) * sizeof(v2::LayerTableEntry)) return false;

        layers_.resize(n_layers);
        const int d = static_cast<int>(hdr_.hidden_dim);
        const int n_kvh = static_cast<int>(hdr_.num_kv_heads);
        const int hd = static_cast<int>(hdr_.head_dim);
        const int kv_dim = n_kvh * hd;

        for (uint32_t l = 0; l < n_layers; ++l) {
            v2::LayerTableEntry ent;
            std::memcpy(&ent, base + lt_off + static_cast<uint64_t>(l) * sizeof(ent), sizeof(ent));
            Layer& L = layers_[l];
            L.type = hdr_.layer_types[l];
            if (!read_f16_vec(ent.input_ln_off, d, L.input_ln)) return false;
            if (!read_f16_vec(ent.post_attn_ln_off, d, L.post_attn_ln)) return false;
            L.q = parse_qt2_rel(ent.q_proj_off);
            L.k = parse_qt2_rel(ent.k_proj_off);
            L.v = parse_qt2_rel(ent.v_proj_off);
            L.o = parse_qt2_rel(ent.o_proj_off);
            if (!L.q.valid || !L.k.valid || !L.v.valid || !L.o.valid) return false;
            L.has_bias = (hdr_.flags & v2::FLAG_HAS_QKV_BIAS) != 0 &&
                         ent.q_bias_off != 0 && ent.k_bias_off != 0 && ent.v_bias_off != 0;
            if (L.has_bias) {
                if (!read_f16_vec(ent.q_bias_off, L.q.out_dim, L.q_bias)) return false;
                if (!read_f16_vec(ent.k_bias_off, L.k.out_dim, L.k_bias)) return false;
                if (!read_f16_vec(ent.v_bias_off, L.v.out_dim, L.v_bias)) return false;
            }
            const int n_exp = static_cast<int>(hdr_.num_experts);
            L.gate.resize(n_exp); L.up.resize(n_exp); L.down.resize(n_exp);
            if (n_exp > 1) {
                L.router = parse_qt2_rel(ent.router_off);
                if (!L.router.valid) return false;
                uint64_t cur = ent.experts_off;
                for (int e = 0; e < n_exp; ++e) {
                    L.gate[e] = parse_qt2_rel(cur); if (!L.gate[e].valid) return false; cur += L.gate[e].rec_bytes;
                    L.up[e] = parse_qt2_rel(cur); if (!L.up[e].valid) return false; cur += L.up[e].rec_bytes;
                    L.down[e] = parse_qt2_rel(cur); if (!L.down[e].valid) return false; cur += L.down[e].rec_bytes;
                }
            } else {
                uint64_t cur = ent.experts_off;
                L.gate[0] = parse_qt2_rel(cur); if (!L.gate[0].valid) return false; cur += L.gate[0].rec_bytes;
                L.up[0] = parse_qt2_rel(cur); if (!L.up[0].valid) return false; cur += L.up[0].rec_bytes;
                L.down[0] = parse_qt2_rel(cur); if (!L.down[0].valid) return false; cur += L.down[0].rec_bytes;
            }
            int cap = static_cast<int>(hdr_.max_seq_len);
            if (cap < 64) cap = 64;
            if (cap > 2048) cap = 2048;
            L.kv_cap = cap;
            if (L.type == 0) {
                L.k_cache.assign(static_cast<size_t>(cap) * kv_dim, 0.0f);
                L.v_cache.assign(static_cast<size_t>(cap) * kv_dim, 0.0f);
                L.kv_kivi = PerChannelKeyFwhtValueCache(n_kvh, hd, 64, 4, true);
            } else {
                L.delta_state.assign(static_cast<size_t>(n_kvh) * hd * hd, 0.0f);
            }
            L.cached_len = 0;
        }

        size_t need = static_cast<size_t>(hdr_.vocab_size) * 4u + 64u * 1024u;
        int max_dim = std::max<int>(d * 8, static_cast<int>(hdr_.intermediate_dim) * 4);
        max_dim = std::max<int>(max_dim, static_cast<int>(hdr_.num_experts) * 8);
        size_t layer_need = static_cast<size_t>(max_dim) * 4u;
        if (layer_need > need) need = layer_need;
        if (need < 8u * 1024u * 1024u) need = 8u * 1024u * 1024u;
        arena_ = ScratchArena(need);
        loaded_ = true;
        return true;
    }

    bool loaded() const { return loaded_; }
    const v2::PkrdxV2Header& header() const { return hdr_; }
    int vocab_size() const { return static_cast<int>(hdr_.vocab_size); }
    const BPETokenizer& tokenizer() const { return tokenizer_; }

    // Q8_0 activation quantization is faster but introduces ~1e-2 GEMV error that can
    // flip greedy tokens vs the HF FP32-activation reference. Default: off (exact path).
    void set_q8_activations(bool enabled) { q8_activations_ = enabled; }
    bool q8_activations() const { return q8_activations_; }
    const Int8GuiJepaPolicy& jepa() const { return jepa_; }
    bool has_steering() const { return has_steering_; }
    const float* last_layer24_proj() const { return layer24_proj_; }
    int num_threads() const { return pool_.num_threads(); }
    void set_num_threads(int n) { pool_.set_num_threads(n); }
    bool use_kivi_kv() const { return use_kivi_kv_; }
    void set_use_kivi_kv(bool enabled) {
        if (use_kivi_kv_ != enabled) {
            use_kivi_kv_ = enabled;
            reset_state();
        }
    }

    void set_steering(const float alpha[4], const uint8_t modes[4]) {
        steer_active_ = false;
        for (int j = 0; j < 4; ++j) {
            steer_alpha_[j] = alpha ? alpha[j] : 0.0f;
            steer_mode_[j] = modes ? modes[j] : 0u;
            if (steer_alpha_[j] != 0.0f && steer_mode_[j] != 0u) steer_active_ = true;
        }
    }

    int xgrammar_num_states() const { return static_cast<int>(xgrammar_states_.size()); }
    const std::vector<uint8_t>* xgrammar_state_mask(int state) const {
        if (state < 0 || static_cast<size_t>(state) >= xgrammar_states_.size()) return nullptr;
        return &xgrammar_states_[static_cast<size_t>(state)];
    }
    bool xgrammar_allows(int state, int tok_id) const {
        if (tok_id < 0 || state < 0 || static_cast<size_t>(state) >= xgrammar_states_.size()) return false;
        const auto& m = xgrammar_states_[static_cast<size_t>(state)];
        const size_t bi = static_cast<size_t>(tok_id >> 3);
        if (bi >= m.size()) return false;
        return (m[bi] & (1u << (tok_id & 7))) != 0;
    }

    // Theorem 5: volatile zeroization across all KV caches & DeltaNet states
    int scrub_kv_volatile() {
        int scrubbed = 0;
        auto zero_vec = [](std::vector<float>& v) {
            if (v.empty()) return false;
            volatile uint8_t* p = reinterpret_cast<volatile uint8_t*>(v.data());
            const size_t nbytes = v.size() * sizeof(float);
            for (size_t i = 0; i < nbytes; ++i) p[i] = 0u;
            return true;
        };
        for (auto& L : layers_) {
            if (zero_vec(L.k_cache)) ++scrubbed;
            if (zero_vec(L.v_cache)) ++scrubbed;
            if (zero_vec(L.delta_state)) ++scrubbed;
            L.kv_kivi.reset();
            L.cached_len = 0;
        }
        for (int j = 0; j < 4; ++j) layer24_proj_[j] = 0.0f;
        return scrubbed;
    }

    void reset_state() {
        for (auto& L : layers_) {
            L.cached_len = 0;
            if (L.type == 0) {
                std::fill(L.k_cache.begin(), L.k_cache.end(), 0.0f);
                std::fill(L.v_cache.begin(), L.v_cache.end(), 0.0f);
                L.kv_kivi.reset();
            } else {
                std::fill(L.delta_state.begin(), L.delta_state.end(), 0.0f);
            }
        }
        for (int j = 0; j < 4; ++j) layer24_proj_[j] = 0.0f;
    }

    std::vector<float> forward_token(int token_id, int pos) {
        if (!loaded_) throw std::runtime_error("PkrdxV2Runtime not loaded");
        if (token_id < 0 || token_id >= static_cast<int>(hdr_.vocab_size)) {
            throw std::runtime_error("token_id out of range");
        }
        const int d = static_cast<int>(hdr_.hidden_dim);
        arena_.reset();
        float* x = arena_.alloc_array<float>(d, false);
        const uint16_t* emb_row = embed_ + static_cast<size_t>(token_id) * d;
        for (int i = 0; i < d; ++i) x[i] = x86::f16_to_f32(emb_row[i]);

        // Keep normalized buffer outside layer loop to support single-pass steering+RMSNorm
        float* x_norm = arena_.alloc_array<float>(d, false);
        float* attn_out = arena_.alloc_array<float>(d, false);
        float* x_norm2 = arena_.alloc_array<float>(d, false);
        float* ffn_out = arena_.alloc_array<float>(d, false);

        const size_t n_layers = layers_.size();
        for (size_t l = 0; l < n_layers; ++l) {
            const size_t layer_mark = arena_.used();
            Layer& L = layers_[l];
            if (l == 0 || !steer_active_ || !has_steering_) {
                rmsnorm(x, L.input_ln.data(), d, hdr_.rms_norm_eps, x_norm);
            }
            if (L.type == 0) run_gqa(L, x_norm, pos, attn_out);
            else run_deltanet(L, x_norm, attn_out);
            for (int i = 0; i < d; ++i) x[i] += attn_out[i];

            rmsnorm(x, L.post_attn_ln.data(), d, hdr_.rms_norm_eps, x_norm2);
            run_ffn(L, x_norm2, ffn_out);
            if (steer_active_ && has_steering_) {
                const float* next_gamma = (l + 1 < n_layers)
                    ? layers_[l + 1].input_ln.data()
                    : final_norm_.data();
                fused_steer_rmsnorm(static_cast<int>(l), x, ffn_out, next_gamma, d, hdr_.rms_norm_eps, x, x_norm);
            } else {
                for (int i = 0; i < d; ++i) x[i] += ffn_out[i];
            }
            arena_.rewind(layer_mark);
        }

        float* h = x_norm;
        if (!steer_active_ || !has_steering_) {
            h = arena_.alloc_array<float>(d, false);
            rmsnorm(x, final_norm_.data(), d, hdr_.rms_norm_eps, h);
        }
        std::vector<float> logits(static_cast<size_t>(hdr_.vocab_size), 0.0f);
        if (tied_lm_head_) {
            const int V = static_cast<int>(hdr_.vocab_size);
            float* logits_ptr = logits.data();
            const uint16_t* emb_base = embed_;
            pool_.parallel_rows(V, [&](int r0, int r1) {
                for (int v = r0; v < r1; ++v) {
                    logits_ptr[v] = dot_f16_row(h, emb_base + static_cast<size_t>(v) * d, d);
                }
            });
        } else {
            gemv_qt2(lm_head_, h, logits.data());
        }
        return logits;
    }

private:
    struct Layer {
        int type = 0;
        std::vector<float> input_ln, post_attn_ln;
        Qt2Tensor q, k, v, o;
        bool has_bias = false;
        std::vector<float> q_bias, k_bias, v_bias;
        Qt2Tensor router;
        std::vector<Qt2Tensor> gate, up, down;
        std::vector<float> k_cache, v_cache;
        PerChannelKeyFwhtValueCache kv_kivi;
        std::vector<float> delta_state;
        int kv_cap = 0;
        int cached_len = 0;
    };

    static float dot_f16_row(const float* x, const uint16_t* row, int n) {
#if defined(__ARM_NEON) || defined(__aarch64__)
        return arm64::dot_f32_f16(x, row, n);
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        return x86::dot_f32_f16(x, row, n);
#else
        float s = 0.0f;
        for (int i = 0; i < n; ++i) s += x[i] * x86::f16_to_f32(row[i]);
        return s;
#endif
    }

    bool read_f16_vec(uint64_t rel_off, int count, std::vector<float>& out) const {
        uint64_t abs_off = layers_base_off_ + rel_off;
        if (abs_off + static_cast<uint64_t>(count) * 2u > map_.size()) return false;
        const uint16_t* p = reinterpret_cast<const uint16_t*>(map_.data() + abs_off);
        out.resize(count);
        for (int i = 0; i < count; ++i) out[i] = x86::f16_to_f32(p[i]);
        return true;
    }

    Qt2Tensor parse_qt2_rel(uint64_t rel_off) const {
        if (rel_off == 0) return Qt2Tensor{};
        return parse_qt2_abs(layers_base_off_ + rel_off);
    }

    Qt2Tensor parse_qt2_abs(uint64_t abs_off) const {
        Qt2Tensor t;
        if (abs_off + 64u > map_.size()) return t;
        const uint8_t* p = map_.data() + abs_off;
        if (std::memcmp(p, "QT2\0", 4) != 0) return t;
        uint32_t out_d = 0, in_d = 0, layout = 0, gs = 0;
        uint64_t plen = 0, slen = 0, zlen = 0, blen = 0;
        std::memcpy(&out_d, p + 4, 4);
        std::memcpy(&in_d, p + 8, 4);
        std::memcpy(&layout, p + 12, 4);
        std::memcpy(&gs, p + 16, 4);
        std::memcpy(&plen, p + 20, 8);
        std::memcpy(&slen, p + 28, 8);
        std::memcpy(&zlen, p + 36, 8);
        std::memcpy(&blen, p + 44, 8);
        uint64_t total = 64u + plen + slen + zlen + blen;
        if (abs_off + total > map_.size()) return t;
        t.out_dim = static_cast<int>(out_d);
        t.in_dim = static_cast<int>(in_d);
        t.layout = static_cast<int>(layout);
        t.group_size = gs > 0 ? static_cast<int>(gs) : 32;
        t.n_groups = t.in_dim / t.group_size;
        t.packed = p + 64;
        const uint8_t* sp = t.packed + plen;
        const uint8_t* zp = sp + slen;
        const uint8_t* bp = zp + zlen;
        t.scales = slen > 0 ? reinterpret_cast<const uint16_t*>(sp) : nullptr;
        t.zeros = zlen > 0 ? reinterpret_cast<const uint16_t*>(zp) : nullptr;
        t.bias = blen > 0 ? reinterpret_cast<const uint16_t*>(bp) : nullptr;
        t.rec_bytes = v2::align_up(total, 64u);
        t.valid = true;
        return t;
    }

    // Single-pass Rank-k orthonormal steering + Residual-Add + RMSNorm + telemetry:
    //   ||h'||^2 = ||h||^2 + sum_j (2 * c_j * p_j + c_j^2)
    void fused_steer_rmsnorm(int layer_idx, const float* x, const float* dx,
                             const float* gamma, int d, float eps,
                             float* h_out, float* norm_out) {
        const int k = steer_rank_;
        const uint16_t* u_layer = steer_u_ptr_ + static_cast<size_t>(layer_idx) * k * d;
        const float* tau_l = steer_tau_ptr_ + static_cast<size_t>(layer_idx) * 4;
        const float* gain_l = steer_gain_ptr_ + static_cast<size_t>(layer_idx) * 4;

        float norm_sq_h = 0.0f;
        float p[4] = {0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < d; ++i) {
            float hi = x[i] + (dx ? dx[i] : 0.0f);
            h_out[i] = hi;
            norm_sq_h += hi * hi;
            for (int j = 0; j < k; ++j) {
                p[j] += hi * x86::f16_to_f32(u_layer[static_cast<size_t>(j) * d + i]);
            }
        }
        if (layer_idx == peak_steer_layer_) {
            for (int j = 0; j < 4; ++j) layer24_proj_[j] = (j < k) ? p[j] : 0.0f;
        }
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        float norm_sq_hp = norm_sq_h;
        for (int j = 0; j < k; ++j) {
            const float eff_a = steer_alpha_[j] * gain_l[j];
            const uint8_t m = steer_mode_[j];
            if (m == 1) c[j] = (p[j] > tau_l[j]) ? (-eff_a * p[j]) : 0.0f;
            else if (m == 2) c[j] = eff_a;
            else if (m == 3) c[j] = (p[j] < tau_l[j]) ? eff_a : 0.0f;
            norm_sq_hp += 2.0f * c[j] * p[j] + c[j] * c[j];
        }
        const float inv_rms = 1.0f / std::sqrt(std::max(0.0f, norm_sq_hp) / static_cast<float>(d) + eps);
        for (int i = 0; i < d; ++i) {
            float hp = h_out[i];
            for (int j = 0; j < k; ++j) {
                if (c[j] != 0.0f) hp += c[j] * x86::f16_to_f32(u_layer[static_cast<size_t>(j) * d + i]);
            }
            h_out[i] = hp;
            norm_out[i] = hp * inv_rms * gamma[i];
        }
    }

    void rmsnorm(const float* x, const float* gamma, int d, float eps, float* out) const {
        float ss = 0.0f;
        for (int i = 0; i < d; ++i) ss += x[i] * x[i];
        float inv = 1.0f / std::sqrt(ss / static_cast<float>(d) + eps);
        for (int i = 0; i < d; ++i) out[i] = x[i] * inv * gamma[i];
    }

    void add_bias(const std::vector<float>& bias, float* y, int n) const {
        if (static_cast<int>(bias.size()) < n) return;
        for (int i = 0; i < n; ++i) y[i] += bias[static_cast<size_t>(i)];
    }

    void gemv_qt2(const Qt2Tensor& t, const float* x, float* y) {
        const int out_d = t.out_dim, in_d = t.in_dim;
        if (t.layout == 0) {
            const float* w = reinterpret_cast<const float*>(t.packed);
            pool_.parallel_rows(out_d, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    const float* row = w + static_cast<size_t>(r) * in_d;
                    float acc = 0.0f;
                    int i = 0;
                    for (; i + 4 <= in_d; i += 4) {
                        acc += row[i] * x[i] + row[i + 1] * x[i + 1] + row[i + 2] * x[i + 2] + row[i + 3] * x[i + 3];
                    }
                    for (; i < in_d; ++i) acc += row[i] * x[i];
                    y[r] = acc;
                }
            });
        } else if (t.layout == 5) {
            static int8_t lut[256][4];
            static bool lut_init = false;
            if (!lut_init) { x86::build_ternary_lut(lut); lut_init = true; }
            const int G = in_d / 4;
            pool_.parallel_rows(out_d, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    const uint8_t* row = t.packed + static_cast<size_t>(r) * G;
                    float acc = 0.0f;
                    for (int g = 0; g < G; ++g) {
                        const int8_t* tr = lut[row[g]];
                        acc += tr[0] * x[4 * g] + tr[1] * x[4 * g + 1] + tr[2] * x[4 * g + 2] + tr[3] * x[4 * g + 3];
                    }
                    float s = t.scales ? x86::f16_to_f32(t.scales[r]) : 1.0f;
                    y[r] = acc * s;
                }
            });
        } else if (!q8_activations_) {
            // FP32-activation dequant GEMV (exact HF-parity path; AVX2 on x86, scalar on ARM)
            x86::Q4MatrixViewF16 mv{out_d, in_d, t.group_size, t.n_groups, t.packed, t.scales, t.zeros};
            x86::gemv_w4a16_f16_f32act(mv, x, y);
        } else {
            // Optional fast path: quantize activations to Q8_0 once into pre-allocated scratch
            const int gs = t.group_size;
            const int n_groups = t.n_groups;
            const size_t saved = arena_.used();
            int8_t* xq = arena_.alloc_array<int8_t>(in_d, false);
            float* sx = arena_.alloc_array<float>(n_groups, false);
            int32_t* sum_x = arena_.alloc_array<int32_t>(n_groups, false);
#if defined(__ARM_NEON) || defined(__aarch64__)
            arm64::quantize_q8_0(x, in_d, gs, xq, sx, sum_x);
            arm64::Q4MatrixViewF16 mv{out_d, in_d, gs, n_groups, t.packed, t.scales, t.zeros};
            pool_.parallel_rows(out_d, [&](int r0, int r1) {
                arm64::gemv_w4a16_f16_rows(mv, xq, sx, sum_x, y, r0, r1);
            });
#else
            x86::quantize_q8_0(x, in_d, gs, xq, sx, sum_x);
            x86::Q4MatrixViewF16 mv{out_d, in_d, gs, n_groups, t.packed, t.scales, t.zeros};
            pool_.parallel_rows(out_d, [&](int r0, int r1) {
                x86::gemv_w4a16_f16_rows(mv, xq, sx, sum_x, y, r0, r1);
            });
#endif
            arena_.rewind(saved);
        }
        if (t.bias) {
            for (int r = 0; r < out_d; ++r) y[r] += x86::f16_to_f32(t.bias[r]);
        }
    }

    void apply_rope(float* vec, int n_heads, int head_dim, int pos) const {
        const int half = head_dim / 2;
        const double theta = static_cast<double>(hdr_.rope_theta);
        for (int h = 0; h < n_heads; ++h) {
            float* row = vec + static_cast<size_t>(h) * head_dim;
            for (int m = 0; m < half; ++m) {
                double freq = 1.0 / std::pow(theta, static_cast<double>(m) / static_cast<double>(half));
                double angle = static_cast<double>(pos) * freq;
                float c = static_cast<float>(std::cos(angle));
                float s = static_cast<float>(std::sin(angle));
                float x1 = row[m], x2 = row[m + half];
                row[m] = x1 * c - x2 * s;
                row[m + half] = x1 * s + x2 * c;
            }
        }
    }

    void run_gqa(Layer& L, const float* x_norm, int pos, float* out) {
        const int n_qh = static_cast<int>(hdr_.num_q_heads);
        const int n_kvh = static_cast<int>(hdr_.num_kv_heads);
        const int hd = static_cast<int>(hdr_.head_dim);
        const int q_dim = n_qh * hd;
        const int kv_dim = n_kvh * hd;
        float* q = arena_.alloc_array<float>(q_dim, false);
        float* k = arena_.alloc_array<float>(kv_dim, false);
        float* v = arena_.alloc_array<float>(kv_dim, false);
        gemv_qt2(L.q, x_norm, q);
        gemv_qt2(L.k, x_norm, k);
        gemv_qt2(L.v, x_norm, v);
        if (L.has_bias) {
            add_bias(L.q_bias, q, q_dim);
            add_bias(L.k_bias, k, kv_dim);
            add_bias(L.v_bias, v, kv_dim);
        }
        apply_rope(q, n_qh, hd, pos);
        apply_rope(k, n_kvh, hd, pos);
        if (use_kivi_kv_) {
            L.kv_kivi.append(k, v);
        } else {
            if (pos >= L.kv_cap) {
                int new_cap = L.kv_cap > 0 ? L.kv_cap * 2 : 64;
                while (new_cap <= pos) new_cap *= 2;
                L.k_cache.resize(static_cast<size_t>(new_cap) * kv_dim, 0.0f);
                L.v_cache.resize(static_cast<size_t>(new_cap) * kv_dim, 0.0f);
                L.kv_cap = new_cap;
            }
            std::memcpy(L.k_cache.data() + static_cast<size_t>(pos) * kv_dim, k, sizeof(float) * kv_dim);
            std::memcpy(L.v_cache.data() + static_cast<size_t>(pos) * kv_dim, v, sizeof(float) * kv_dim);
        }
        L.cached_len = pos + 1;

        float* attn_out = arena_.alloc_array<float>(q_dim, false);
        float* scores = arena_.alloc_array<float>(pos + 1, false);
        float* k_tmp = use_kivi_kv_ ? arena_.alloc_array<float>(hd, false) : nullptr;
        float* v_tmp = use_kivi_kv_ ? arena_.alloc_array<float>(hd, false) : nullptr;
        const int gqa_ratio = std::max(1, n_qh / std::max(1, n_kvh));
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        for (int qh = 0; qh < n_qh; ++qh) {
            const int kvh = qh / gqa_ratio;
            const float* q_ptr = q + static_cast<size_t>(qh) * hd;
            float max_s = -1e30f;
            for (int t = 0; t <= pos; ++t) {
                const float* k_ptr = nullptr;
                if (use_kivi_kv_) {
                    L.kv_kivi.get_k(t, kvh, k_tmp);
                    k_ptr = k_tmp;
                } else {
                    k_ptr = L.k_cache.data() + (static_cast<size_t>(t) * n_kvh + kvh) * hd;
                }
                float dot = 0.0f;
                for (int i = 0; i < hd; ++i) dot += q_ptr[i] * k_ptr[i];
                scores[t] = dot * scale;
                if (scores[t] > max_s) max_s = scores[t];
            }
            float sum_e = 0.0f;
            for (int t = 0; t <= pos; ++t) { scores[t] = std::exp(scores[t] - max_s); sum_e += scores[t]; }
            float* o_ptr = attn_out + static_cast<size_t>(qh) * hd;
            for (int i = 0; i < hd; ++i) o_ptr[i] = 0.0f;
            for (int t = 0; t <= pos; ++t) {
                float w = scores[t] / sum_e;
                const float* v_ptr = nullptr;
                if (use_kivi_kv_) {
                    L.kv_kivi.get_v(t, kvh, v_tmp);
                    v_ptr = v_tmp;
                } else {
                    v_ptr = L.v_cache.data() + (static_cast<size_t>(t) * n_kvh + kvh) * hd;
                }
                for (int i = 0; i < hd; ++i) o_ptr[i] += w * v_ptr[i];
            }
        }
        gemv_qt2(L.o, attn_out, out);
    }

    void run_deltanet(Layer& L, const float* x_norm, float* out) {
        const int n_kvh = static_cast<int>(hdr_.num_kv_heads);
        const int hd = static_cast<int>(hdr_.head_dim);
        const int kv_dim = n_kvh * hd;
        float* q = arena_.alloc_array<float>(kv_dim, false);
        float* k = arena_.alloc_array<float>(kv_dim, false);
        float* v = arena_.alloc_array<float>(kv_dim, false);
        gemv_qt2(L.q, x_norm, q);
        gemv_qt2(L.k, x_norm, k);
        gemv_qt2(L.v, x_norm, v);
        if (L.has_bias) {
            add_bias(L.q_bias, q, kv_dim);
            add_bias(L.k_bias, k, kv_dim);
            add_bias(L.v_bias, v, kv_dim);
        }
        float* attn_out = arena_.alloc_array<float>(kv_dim, false);
        float* sk = arena_.alloc_array<float>(hd, false);
        const float alpha = 0.9f, beta = 0.5f;
        for (int h = 0; h < n_kvh; ++h) {
            float* qh = q + static_cast<size_t>(h) * hd;
            float* kh = k + static_cast<size_t>(h) * hd;
            const float* vh = v + static_cast<size_t>(h) * hd;
            float* oh = attn_out + static_cast<size_t>(h) * hd;
            float* S = L.delta_state.data() + static_cast<size_t>(h) * hd * hd;
            float qn = 1e-6f, kn = 1e-6f;
            for (int i = 0; i < hd; ++i) { qn += qh[i] * qh[i]; kn += kh[i] * kh[i]; }
            qn = 1.0f / std::sqrt(qn);
            kn = 1.0f / std::sqrt(kn);
            for (int i = 0; i < hd; ++i) { qh[i] *= qn; kh[i] *= kn; }
            for (int j = 0; j < hd; ++j) {
                float acc = 0.0f;
                for (int i = 0; i < hd; ++i) acc += S[static_cast<size_t>(i) * hd + j] * kh[i];
                sk[j] = acc;
            }
            for (int i = 0; i < hd; ++i) {
                for (int j = 0; j < hd; ++j) {
                    S[static_cast<size_t>(i) * hd + j] =
                        alpha * S[static_cast<size_t>(i) * hd + j] + beta * kh[i] * (vh[j] - sk[j]);
                }
            }
            for (int j = 0; j < hd; ++j) {
                float acc = 0.0f;
                for (int i = 0; i < hd; ++i) acc += S[static_cast<size_t>(i) * hd + j] * qh[i];
                oh[j] = acc;
            }
        }
        gemv_qt2(L.o, attn_out, out);
    }

    void run_ffn(Layer& L, const float* x_norm, float* out) {
        const int d = static_cast<int>(hdr_.hidden_dim);
        const int n_exp = static_cast<int>(hdr_.num_experts);
        const int top_k = std::max(1, static_cast<int>(hdr_.top_k_experts));
        for (int i = 0; i < d; ++i) out[i] = 0.0f;
        auto run_expert = [&](int e, const float* in, float* dst) {
            const int inter = L.gate[static_cast<size_t>(e)].out_dim;
            float* g = arena_.alloc_array<float>(inter, false);
            float* u = arena_.alloc_array<float>(inter, false);
            gemv_qt2(L.gate[static_cast<size_t>(e)], in, g);
            gemv_qt2(L.up[static_cast<size_t>(e)], in, u);
            for (int i = 0; i < inter; ++i) {
                float gv = g[i];
                float silu = gv / (1.0f + std::exp(-gv));
                g[i] = silu * u[i];
            }
            gemv_qt2(L.down[static_cast<size_t>(e)], g, dst);
        };
        if (n_exp == 1) {
            run_expert(0, x_norm, out);
            return;
        }
        float* rlogits = arena_.alloc_array<float>(n_exp, false);
        gemv_qt2(L.router, x_norm, rlogits);
        std::vector<int> idx(static_cast<size_t>(n_exp));
        std::iota(idx.begin(), idx.end(), 0);
        int kk = std::min(top_k, n_exp);
        std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) {
            return rlogits[a] > rlogits[b];
        });
        float max_l = rlogits[idx[0]];
        float sum_w = 0.0f;
        std::vector<float> w(static_cast<size_t>(kk));
        for (int k = 0; k < kk; ++k) { w[k] = std::exp(rlogits[idx[k]] - max_l); sum_w += w[k]; }
        for (int k = 0; k < kk; ++k) w[k] /= sum_w;
        float* e_out = arena_.alloc_array<float>(d, false);
        for (int k = 0; k < kk; ++k) {
            int e = idx[static_cast<size_t>(k)];
            run_expert(e, x_norm, e_out);
            for (int i = 0; i < d; ++i) out[i] += w[k] * e_out[i];
        }
    }

    MappedFile map_;
    v2::PkrdxV2Header hdr_{};
    bool loaded_ = false;
    bool tied_lm_head_ = false;
    uint64_t layers_base_off_ = 0;
    const uint16_t* embed_ = nullptr;
    std::vector<float> final_norm_;
    Qt2Tensor lm_head_;
    std::vector<Layer> layers_;
    BPETokenizer tokenizer_;
    bool q8_activations_ = false;
    Int8GuiJepaPolicy jepa_;
    std::vector<std::vector<uint8_t>> xgrammar_states_;
    size_t xgrammar_mask_bytes_ = 0;
    bool has_steering_ = false;
    bool steer_active_ = false;
    bool use_kivi_kv_ = false;
    int steer_rank_ = 0;
    int peak_steer_layer_ = 0;
    const float* steer_tau_ptr_ = nullptr;
    const float* steer_gain_ptr_ = nullptr;
    const uint16_t* steer_u_ptr_ = nullptr;
    float steer_alpha_[4] = {0.f, 0.f, 0.f, 0.f};
    uint8_t steer_mode_[4] = {0, 0, 0, 0};
    float layer24_proj_[4] = {0.f, 0.f, 0.f, 0.f};
    ThreadPool pool_;
    ScratchArena arena_{8u * 1024u * 1024u};
};

} // namespace pocketradix
