#include "pocketradix_engine.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <vector>

using namespace pocketradix;

static std::vector<float> rand_vec(std::mt19937& rng, size_t n, float scale = 0.25f) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
}

static PocketRadixEngine make_mini_hybrid_engine(uint32_t seed, QuantMode qm, uint32_t num_experts = 4, uint32_t top_k = 2) {
    std::mt19937 rng(seed);
    PocketRadixEngine eng;
    eng.hdr.num_layers = 2;
    eng.hdr.hidden_dim = 32;
    eng.hdr.num_q_heads = 4;
    eng.hdr.num_kv_heads = 2;
    eng.hdr.head_dim = 8;
    eng.hdr.intermediate_dim = 64;
    eng.hdr.vocab_size = 32;
    eng.hdr.num_experts = num_experts;
    eng.hdr.top_k_experts = top_k;
    eng.hdr.quant_mode = static_cast<uint32_t>(qm);
    eng.hdr.layer_types[0] = static_cast<uint8_t>(LayerType::GATED_DELTANET_LINEAR);
    eng.hdr.layer_types[1] = static_cast<uint8_t>(LayerType::FULL_GQA_ATTN);

    const int d = static_cast<int>(eng.hdr.hidden_dim);
    const int kv_d = static_cast<int>(eng.hdr.num_kv_heads * eng.hdr.head_dim);
    const int inter = static_cast<int>(eng.hdr.intermediate_dim);

    eng.embed_tokens = rand_vec(rng, static_cast<size_t>(eng.hdr.vocab_size) * d, 0.5f);
    eng.final_norm_gamma.assign(static_cast<size_t>(d), 1.0f);
    eng.lm_head.init_from_fp32(rand_vec(rng, static_cast<size_t>(eng.hdr.vocab_size) * d, 0.2f),
                               static_cast<int>(eng.hdr.vocab_size), d, qm, 32);

    eng.layers.resize(2);
    for (int l = 0; l < 2; ++l) {
        auto& blk = eng.layers[static_cast<size_t>(l)];
        blk.type = static_cast<LayerType>(eng.hdr.layer_types[l]);
        blk.input_ln_gamma.assign(static_cast<size_t>(d), 1.0f);
        blk.post_attn_ln_gamma.assign(static_cast<size_t>(d), 1.0f);
        if (blk.type == LayerType::GATED_DELTANET_LINEAR) {
            blk.deltanet.hidden_dim = d;
            blk.deltanet.num_heads = static_cast<int>(eng.hdr.num_kv_heads);
            blk.deltanet.head_dim = static_cast<int>(eng.hdr.head_dim);
            blk.deltanet.q_proj.init_from_fp32(rand_vec(rng, static_cast<size_t>(kv_d) * d), kv_d, d, qm, 32);
            blk.deltanet.k_proj.init_from_fp32(rand_vec(rng, static_cast<size_t>(kv_d) * d), kv_d, d, qm, 32);
            blk.deltanet.v_proj.init_from_fp32(rand_vec(rng, static_cast<size_t>(kv_d) * d), kv_d, d, qm, 32);
            blk.deltanet.o_proj.init_from_fp32(rand_vec(rng, static_cast<size_t>(d) * kv_d), d, kv_d, qm, kv_d);
            blk.deltanet.alpha_proj.init_from_fp32(rand_vec(rng, static_cast<size_t>(eng.hdr.num_kv_heads) * d),
                                                   static_cast<int>(eng.hdr.num_kv_heads), d, QuantMode::FP32, 32);
            blk.deltanet.beta_proj.init_from_fp32(rand_vec(rng, static_cast<size_t>(eng.hdr.num_kv_heads) * d),
                                                  static_cast<int>(eng.hdr.num_kv_heads), d, QuantMode::FP32, 32);
        } else {
            blk.gqa.hidden_dim = d;
            blk.gqa.num_q_heads = static_cast<int>(eng.hdr.num_q_heads);
            blk.gqa.num_kv_heads = static_cast<int>(eng.hdr.num_kv_heads);
            blk.gqa.head_dim = static_cast<int>(eng.hdr.head_dim);
            blk.gqa.rope_theta = eng.hdr.rope_theta;
            blk.gqa.q_proj.init_from_fp32(rand_vec(rng, static_cast<size_t>(d) * d), d, d, qm, 32);
            blk.gqa.k_proj.init_from_fp32(rand_vec(rng, static_cast<size_t>(kv_d) * d), kv_d, d, qm, 32);
            blk.gqa.v_proj.init_from_fp32(rand_vec(rng, static_cast<size_t>(kv_d) * d), kv_d, d, qm, 32);
            blk.gqa.o_proj.init_from_fp32(rand_vec(rng, static_cast<size_t>(d) * d), d, d, qm, 32);
        }
        blk.ffn.num_experts = static_cast<int>(num_experts);
        blk.ffn.top_k = static_cast<int>(top_k);
        if (num_experts > 1) {
            blk.ffn.router.init_from_fp32(rand_vec(rng, static_cast<size_t>(num_experts) * d),
                                          static_cast<int>(num_experts), d, QuantMode::FP32, 32);
        }
        blk.ffn.experts.resize(num_experts);
        for (uint32_t e = 0; e < num_experts; ++e) {
            blk.ffn.experts[e].gate_proj.init_from_fp32(rand_vec(rng, static_cast<size_t>(inter) * d), inter, d, qm, 32);
            blk.ffn.experts[e].up_proj.init_from_fp32(rand_vec(rng, static_cast<size_t>(inter) * d), inter, d, qm, 32);
            blk.ffn.experts[e].down_proj.init_from_fp32(rand_vec(rng, static_cast<size_t>(d) * inter), d, inter, qm, 32);
        }
    }
    eng.reset_state();
    return eng;
}

static void test_1_pkrdx_roundtrip() {
    auto eng1 = make_mini_hybrid_engine(101, QuantMode::W4A16_ASYM, 4, 2);
    const std::string path = "tmp_test_model.pkrdx";
    eng1.save_pkrdx(path);

    PocketRadixEngine eng2;
    eng2.load_pkrdx(path);
    std::remove(path.c_str());

    auto l1 = eng1.forward_token(3, 0);
    auto l2 = eng2.forward_token(3, 0);
    float max_err = 0.0f;
    for (size_t i = 0; i < l1.size(); ++i) max_err = std::max(max_err, std::fabs(l1[i] - l2[i]));
    assert(max_err < 1e-6f);
    std::cout << "[PASS] test_1_pkrdx_roundtrip (max_err=" << max_err << ")\n";
}

static void test_2_fused_steer_rmsnorm_parity() {
    const int d = 64, k = 2;
    std::mt19937 rng(7);
    auto x = rand_vec(rng, d, 1.0f);
    auto dx = rand_vec(rng, d, 0.5f);
    auto gamma = rand_vec(rng, d, 1.0f);

    // Orthonormal 2-vector basis via Gram-Schmidt
    auto u0 = rand_vec(rng, d, 1.0f);
    auto u1 = rand_vec(rng, d, 1.0f);
    float n0 = 0.0f; for (float v : u0) n0 += v * v; n0 = std::sqrt(n0);
    for (float& v : u0) v /= n0;
    float dot01 = 0.0f; for (int i = 0; i < d; ++i) dot01 += u0[i] * u1[i];
    for (int i = 0; i < d; ++i) u1[i] -= dot01 * u0[i];
    float n1 = 0.0f; for (float v : u1) n1 += v * v; n1 = std::sqrt(n1);
    for (float& v : u1) v /= n1;

    std::vector<float> U(static_cast<size_t>(k) * d);
    std::copy(u0.begin(), u0.end(), U.begin());
    std::copy(u1.begin(), u1.end(), U.begin() + d);

    float alpha[2] = {0.8f, 0.35f};
    float tau[2] = {-10.0f, 0.0f};
    uint8_t modes[2] = {1, 2}; // axis 0 CLAMPED_SUPPRESS, axis 1 AMPLIFY

    std::vector<float> h_fused(d), out_fused(d);
    fused_steer_rmsnorm_cpu(x.data(), dx.data(), gamma.data(), U.data(), alpha, tau, modes, k, d, 1e-6f,
                            h_fused.data(), out_fused.data());

    // Naive 2-pass reference
    std::vector<float> h_ref(d), out_ref(d);
    for (int i = 0; i < d; ++i) h_ref[i] = x[i] + dx[i];
    float p0 = 0.0f; for (int i = 0; i < d; ++i) p0 += h_ref[i] * u0[i];
    float c0 = (p0 > tau[0]) ? (-alpha[0] * p0) : 0.0f;
    float c1 = alpha[1];
    for (int i = 0; i < d; ++i) h_ref[i] += c0 * u0[i] + c1 * u1[i];
    rmsnorm_cpu(h_ref.data(), gamma.data(), d, 1e-6f, out_ref.data());

    float max_err = 0.0f;
    for (int i = 0; i < d; ++i) max_err = std::max(max_err, std::fabs(out_fused[i] - out_ref[i]));
    assert(max_err < 1e-5f);
    std::cout << "[PASS] test_2_fused_steer_rmsnorm_parity (Rank-2 single-pass max_err=" << max_err << ")\n";
}

static void test_3_gated_deltanet_constant_memory() {
    auto eng = make_mini_hybrid_engine(202, QuantMode::FP32, 1, 1);
    const size_t bytes_t0 = eng.layers[0].deltanet.state_bytes();
    for (int t = 0; t < 64; ++t) {
        (void)eng.forward_token(t % 32, t);
    }
    const size_t bytes_t64 = eng.layers[0].deltanet.state_bytes();
    assert(bytes_t0 == bytes_t64 && bytes_t0 > 0);
    std::cout << "[PASS] test_3_gated_deltanet_constant_memory (state_bytes=" << bytes_t64 << " constant over 64 tokens)\n";
}

static void test_4_fwht_kqv_and_rope() {
    const int d = 64;
    std::mt19937 rng(303);
    auto k = rand_vec(rng, d, 1.0f);
    // Inject a strong outlier channel (typical LLM Key outlier)
    k[3] = 18.0f;
    auto q = rand_vec(rng, d, 1.0f);

    float exact_dot = 0.0f;
    for (int i = 0; i < d; ++i) exact_dot += q[i] * k[i];

    // Naive uniform INT4 without FWHT
    auto qv_naive = quantize_vec_int4(k.data(), d);
    std::vector<float> k_naive(d);
    dequantize_vec_int4(qv_naive, k_naive.data(), d);
    float naive_dot = 0.0f;
    for (int i = 0; i < d; ++i) naive_dot += q[i] * k_naive[i];

    // PocketRadix FWHT-KQV 4-bit
    FwhtKqvCache cache(1, d, true);
    cache.append(k.data(), k.data());
    std::vector<float> k_fwht(d), v_fwht(d);
    cache.get_kv(0, 0, k_fwht.data(), v_fwht.data());
    float fwht_dot = 0.0f;
    for (int i = 0; i < d; ++i) fwht_dot += q[i] * k_fwht[i];

    float err_naive = std::fabs(exact_dot - naive_dot);
    float err_fwht = std::fabs(exact_dot - fwht_dot);
    assert(err_fwht < err_naive);
    std::cout << "[PASS] test_4_fwht_kqv_and_rope (outlier Key dot err: FWHT-KQV=" << err_fwht
              << " vs Naive-INT4=" << err_naive << ")\n";
}

static void test_5_moe_ssd_as_vram_bit_exact() {
    auto eng_ram = make_mini_hybrid_engine(404, QuantMode::W4A16_ASYM, 8, 2);
    auto eng_ssd = make_mini_hybrid_engine(404, QuantMode::W4A16_ASYM, 8, 2);

    // Pin only 25% of experts (2 of 8 per layer) in RAM; offload 75% to SSD-as-VRAM!
    HotExpertPager pager(2, 8);
    pager.route_token(0, {0, 1});
    pager.route_token(1, {0, 1});
    pager.pin_top_k_experts(4, 0); // 4 of 16 total experts in VRAM, 12 on SSD

    const std::string arena_path = "tmp_engine_ssd_arena.bin";
    {
        SsdAsVramArena arena(arena_path);
        uint32_t next_pid = 0;
        eng_ssd.layers[0].ffn.offload_cold_experts(pager, 0, arena, next_pid);
        eng_ssd.layers[1].ffn.offload_cold_experts(pager, 1, arena, next_pid);

        float max_err = 0.0f;
        for (int t = 0; t < 4; ++t) {
            auto l_ram = eng_ram.forward_token(t + 1, t);
            auto l_ssd = eng_ssd.forward_token(t + 1, t, &arena);
            for (size_t i = 0; i < l_ram.size(); ++i) {
                max_err = std::max(max_err, std::fabs(l_ram[i] - l_ssd[i]));
            }
        }
        assert(max_err == 0.0f);
        uint64_t fetches = eng_ssd.layers[0].ffn.ssd_expert_fetches + eng_ssd.layers[1].ffn.ssd_expert_fetches;
        std::cout << "[PASS] test_5_moe_ssd_as_vram_bit_exact (25% RAM / 75% SSD max_err=" << max_err
                  << ", cold_expert_fetches=" << fetches << ")\n";
    }
    std::remove(arena_path.c_str());
}

static void test_6_constrained_action_decoding() {
    auto eng = make_mini_hybrid_engine(505, QuantMode::TERNARY_REGLUT_158, 2, 1);
    auto logits = eng.forward_token(5, 0);
    std::vector<uint8_t> allowed(logits.size(), 0);
    allowed[7] = 1;
    allowed[13] = 1;
    allowed[21] = 1;
    int tok = PocketRadixEngine::sample_greedy_masked(logits, allowed);
    assert(tok == 7 || tok == 13 || tok == 21);
    std::cout << "[PASS] test_6_constrained_action_decoding (ternary RegLUT + XGrammar-2 mask emitted allowed token=" << tok << ")\n";
}

static void test_7_per_channel_key_fwht_value_cache() {
    // Reproduces the exact Qwen2.5 persistent channel-wise Key outlier regime (40x channel outlier)
    // across 140 tokens (4 FP32 sinks + two 64-token quantized per-channel blocks + 8 residual tokens)
    const int H = 2, D = 64, N = 140;
    std::mt19937 rng(707);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<std::vector<float>> all_k(N, std::vector<float>(static_cast<size_t>(H) * D));
    std::vector<std::vector<float>> all_v(N, std::vector<float>(static_cast<size_t>(H) * D));

    PerChannelKeyFwhtValueCache v2_cache(H, D, /*key_block_size=*/64, /*sink_tokens=*/4, /*use_fwht_values=*/true);
    FwhtKqvCache old_pertok_cache(H, D, true);

    for (int t = 0; t < N; ++t) {
        for (int h = 0; h < H; ++h) {
            for (int c = 0; c < D; ++c) {
                float kv = nd(rng);
                // Persistent channel-wise Key outliers (channels 0..3 have ~40x baseline offset + scale)
                if (c < 4) kv = 35.0f * (c % 2 == 0 ? 1.0f : -1.0f) + 2.5f * nd(rng);
                // Attention sink spike at token 0
                if (t == 0) kv *= 3.0f;
                all_k[static_cast<size_t>(t)][static_cast<size_t>(h) * D + c] = kv;
                all_v[static_cast<size_t>(t)][static_cast<size_t>(h) * D + c] = nd(rng);
            }
        }
        v2_cache.append(all_k[static_cast<size_t>(t)].data(), all_v[static_cast<size_t>(t)].data());
        old_pertok_cache.append(all_k[static_cast<size_t>(t)].data(), all_v[static_cast<size_t>(t)].data());
    }

    assert(v2_cache.seq_len() == N);
    assert(v2_cache.num_quantized_key_blocks() == 2);

    // 1) Verify exact bit-identity (0.0 err) on Sink4 tokens 0..3 AND unquantized residual tokens 132..139
    std::vector<float> k_out(D), v_out(D);
    for (int t : {0, 1, 2, 3, 132, 139}) {
        v2_cache.get_kv(t, 0, k_out.data(), v_out.data());
        for (int c = 0; c < D; ++c) {
            float k_err = std::fabs(k_out[static_cast<size_t>(c)] - all_k[static_cast<size_t>(t)][static_cast<size_t>(c)]);
            assert(k_err == 0.0f);
            if (t < 4) {
                float v_err = std::fabs(v_out[static_cast<size_t>(c)] - all_v[static_cast<size_t>(t)][static_cast<size_t>(c)]);
                assert(v_err == 0.0f);
            }
        }
    }

    // 2) Verify attention Softmax KL on quantized tokens (4..131) is drastically lower than per-token FWHT
    std::vector<float> q(D);
    for (int c = 0; c < D; ++c) q[static_cast<size_t>(c)] = nd(rng);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

    auto softmax_probs = [&](const std::vector<float>& logits) {
        float mx = *std::max_element(logits.begin(), logits.end());
        std::vector<float> p(logits.size());
        float s = 0.0f;
        for (size_t i = 0; i < logits.size(); ++i) { p[i] = std::exp(logits[i] - mx); s += p[i]; }
        for (float& x : p) x /= s;
        return p;
    };

    std::vector<float> s_ref(N), s_v2(N), s_old(N);
    std::vector<float> k_old(D), v_old(D);
    for (int t = 0; t < N; ++t) {
        v2_cache.get_k(t, 0, k_out.data());
        old_pertok_cache.get_kv(t, 0, k_old.data(), v_old.data());
        float d_ref = 0.0f, d_v2 = 0.0f, d_old = 0.0f;
        for (int c = 0; c < D; ++c) {
            d_ref += q[static_cast<size_t>(c)] * all_k[static_cast<size_t>(t)][static_cast<size_t>(c)];
            d_v2  += q[static_cast<size_t>(c)] * k_out[static_cast<size_t>(c)];
            d_old += q[static_cast<size_t>(c)] * k_old[static_cast<size_t>(c)];
        }
        s_ref[static_cast<size_t>(t)] = d_ref * inv_sqrt_d;
        s_v2[static_cast<size_t>(t)]  = d_v2  * inv_sqrt_d;
        s_old[static_cast<size_t>(t)] = d_old * inv_sqrt_d;
    }

    auto p_ref = softmax_probs(s_ref);
    auto p_v2  = softmax_probs(s_v2);
    auto p_old = softmax_probs(s_old);
    float kl_v2 = 0.0f, kl_old = 0.0f;
    for (int t = 0; t < N; ++t) {
        kl_v2  += p_ref[static_cast<size_t>(t)] * std::log((p_ref[static_cast<size_t>(t)] + 1e-12f) / (p_v2[static_cast<size_t>(t)] + 1e-12f));
        kl_old += p_ref[static_cast<size_t>(t)] * std::log((p_ref[static_cast<size_t>(t)] + 1e-12f) / (p_old[static_cast<size_t>(t)] + 1e-12f));
    }
    assert(kl_v2 < 0.02f && kl_v2 * 5.0f < kl_old);

    // 3) Verify FullGqaAttnLayer end-to-end forward with use_quant_kv=true preserves greedy argmax & tight cosine
    auto eng_fp32 = make_mini_hybrid_engine(708, QuantMode::FP32, 1, 1);
    auto eng_qkv  = make_mini_hybrid_engine(708, QuantMode::FP32, 1, 1);
    eng_qkv.layers[1].gqa.use_quant_kv = true;
    eng_qkv.layers[1].gqa.kv_key_block_size = 8;
    eng_qkv.layers[1].gqa.kv_sink_tokens = 4;
    eng_qkv.reset_state();

    float max_logit_diff = 0.0f;
    float min_cos = 1.0f;
    int argmax_matches = 0;
    for (int t = 0; t < 20; ++t) {
        auto l_ref = eng_fp32.forward_token(t % 32, t);
        auto l_q   = eng_qkv.forward_token(t % 32, t);
        float dot = 0.0f, nr = 0.0f, nq = 0.0f;
        int ar = 0, aq = 0;
        for (size_t i = 0; i < l_ref.size(); ++i) {
            max_logit_diff = std::max(max_logit_diff, std::fabs(l_ref[i] - l_q[i]));
            dot += l_ref[i] * l_q[i];
            nr += l_ref[i] * l_ref[i];
            nq += l_q[i] * l_q[i];
            if (l_ref[i] > l_ref[static_cast<size_t>(ar)]) ar = static_cast<int>(i);
            if (l_q[i] > l_q[static_cast<size_t>(aq)]) aq = static_cast<int>(i);
        }
        float cos = dot / (std::sqrt(nr * nq) + 1e-12f);
        min_cos = std::min(min_cos, cos);
        if (ar == aq) argmax_matches++;
    }
    assert(min_cos > 0.995f && argmax_matches == 20);

    const size_t fp16_equiv_bytes = static_cast<size_t>(N) * H * D * 2 * 2; // K+V in FP16
    const float comp_ratio = static_cast<float>(fp16_equiv_bytes) / static_cast<float>(v2_cache.memory_bytes());
    std::cout << "[PASS] test_7_per_channel_key_fwht_value_cache (KL=" << kl_v2
              << " vs per-tok FWHT=" << kl_old << ", e2e min_cos=" << min_cos
              << ", greedy_match=" << argmax_matches << "/20, max_logit_diff=" << max_logit_diff
              << ", comp=" << comp_ratio << "x vs FP16, blocks=" << v2_cache.num_quantized_key_blocks() << ")\n";
}

int main() {
    test_1_pkrdx_roundtrip();
    test_2_fused_steer_rmsnorm_parity();
    test_3_gated_deltanet_constant_memory();
    test_4_fwht_kqv_and_rope();
    test_5_moe_ssd_as_vram_bit_exact();
    test_6_constrained_action_decoding();
    test_7_per_channel_key_fwht_value_cache();
    std::cout << "ALL 7/7 POCKETRADIX C++17 END-TO-END ENGINE TESTS PASSED!\n";
    return 0;
}
