#pragma once
// OpenSky / PocketRadix .pkrdx v2 Binary Format (Agent 1: architect)
// 256-byte little-endian header, every section 64-byte aligned for zero-copy
// mmap (Android/Linux) and MapViewOfFile (Windows 11). Zero external deps.
// Layout:
//   [0x0000] PkrdxV2Header        (256 B, magic="PKR2", version=2)
//   [align64] TokenizerSection    (vocab, merges, special ids, UTF-8 tables)
//   [align64] XGrammarMaskTable   (precomputed action-grammar token bitmasks)
//   [align64] GuiJepaInt8Section  (<500 KB INT8 GUI-JEPA + gate thresholds)
//   [align64] SteeringSubspace    (tau[L][4], layer_gain[L][4], U[L][k][d] FP16)
//   [align64] EmbedTokens         (FP16 [vocab,d] or INT8 row-quantized)
//   [align64] LayerTable[L]       (fixed-size offset directory)
//   [align64] ContiguousLayers    (norms, QKV/O + biases, router, experts)
//   [align64] FinalNorm           (FP16/FP32 norm gamma)
//   [align64] LmHead              (omitted if TIED_LM_HEAD flag is set)

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace pocketradix {
namespace v2 {

static constexpr char     kMagic[4]      = {'P', 'K', 'R', '2'};
static constexpr uint32_t kVersion       = 2;
static constexpr uint32_t kHeaderBytes   = 256;
static constexpr uint32_t kSectionAlign  = 64;
static constexpr uint32_t kMaxLayers     = 64;
static constexpr uint32_t kMaxSections   = 10;

enum SectionId : uint32_t {
    SEC_TOKENIZER = 0,
    SEC_XGRAMMAR  = 1,
    SEC_GUI_JEPA  = 2,
    SEC_STEERING  = 3,
    SEC_EMBED     = 4,
    SEC_LAYER_TBL = 5,
    SEC_LAYERS    = 6,
    SEC_FINAL_NRM = 7,
    SEC_LM_HEAD   = 8,
    SEC_RESERVED  = 9
};

enum HeaderFlags : uint32_t {
    FLAG_HAS_QKV_BIAS   = 1u << 0,
    FLAG_TIED_LM_HEAD   = 1u << 1,
    FLAG_HAS_STEERING   = 1u << 2,
    FLAG_HAS_GUI_JEPA   = 1u << 3,
    FLAG_HAS_BPE        = 1u << 4,
    FLAG_HAS_XGRAMMAR   = 1u << 5,
    FLAG_EMBED_INT8     = 1u << 6,
    FLAG_WEIGHTS_REPACK = 1u << 7
};

enum class WeightLayout : uint32_t {
    FP32                 = 0,
    W4A16_G32            = 1,
    W4A16_G128           = 2,
    Q4_0_NEON_REPACKED   = 3,
    Q4_0_AVX2_REPACKED   = 4,
    TERNARY_REGLUT_158   = 5,
    Q4_0_VULKAN_REPACKED = 6
};

struct PkrdxV2Header {
    char     magic[4];               //   0  "PKR2"
    uint32_t version;                //   4  2
    uint32_t header_bytes;           //   8  256
    uint32_t flags;                  //  12  HeaderFlags
    uint32_t num_layers;             //  16
    uint32_t hidden_dim;             //  20
    uint32_t num_q_heads;            //  24
    uint32_t num_kv_heads;           //  28
    uint32_t head_dim;               //  32
    uint32_t intermediate_dim;       //  36
    uint32_t vocab_size;             //  40
    uint32_t num_experts;            //  44
    uint32_t top_k_experts;          //  48
    uint32_t quant_mode;             //  52  WeightLayout
    uint32_t group_size;             //  56
    uint32_t max_seq_len;            //  60
    float    rope_theta;             //  64
    float    rms_norm_eps;           //  68
    uint32_t num_merges;             //  72
    uint32_t bos_token_id;           //  76
    uint32_t eos_token_id;           //  80
    uint32_t pad_token_id;           //  84
    uint32_t steering_rank;          //  88
    uint32_t layer_table_entries;    //  92
    uint64_t section_offsets[kMaxSections]; //  96 .. 175
    uint8_t  layer_types[kMaxLayers];       // 176 .. 239 (0=GQA, 1=DeltaNet)
    uint8_t  reserved[16];                  // 240 .. 255
};

static_assert(sizeof(PkrdxV2Header) == kHeaderBytes, "PkrdxV2Header must be 256 bytes");
static_assert(offsetof(PkrdxV2Header, section_offsets) == 96, "section_offsets offset");
static_assert(offsetof(PkrdxV2Header, layer_types) == 176, "layer_types offset");
static_assert(kHeaderBytes % kSectionAlign == 0, "header must be 64-byte aligned");

inline uint64_t align_up(uint64_t v, uint64_t a = kSectionAlign) {
    return (v + a - 1) & ~(a - 1);
}

inline bool header_valid(const PkrdxV2Header& h) {
    return std::memcmp(h.magic, kMagic, 4) == 0 &&
           h.version == kVersion &&
           h.header_bytes == kHeaderBytes &&
           h.num_layers > 0 && h.num_layers <= kMaxLayers &&
           h.hidden_dim > 0 && h.vocab_size > 0;
}

inline void header_init(PkrdxV2Header& h) {
    std::memset(&h, 0, sizeof(h));
    std::memcpy(h.magic, kMagic, 4);
    h.version = kVersion;
    h.header_bytes = kHeaderBytes;
    h.rope_theta = 1000000.0f;
    h.rms_norm_eps = 1e-6f;
    h.group_size = 32;
    h.max_seq_len = 512;
    h.num_experts = 1;
    h.top_k_experts = 1;
}

inline uint64_t section_size(const PkrdxV2Header& h, uint32_t sid, uint64_t file_size) {
    if (sid >= kMaxSections) return 0;
    uint64_t start = h.section_offsets[sid];
    if (start == 0 || start >= file_size) return 0;
    uint64_t end = file_size;
    for (uint32_t j = sid + 1; j < kMaxSections; ++j) {
        uint64_t o = h.section_offsets[j];
        if (o > start && o < end) end = o;
    }
    return end > start ? end - start : 0;
}

// Fixed-size per-layer directory entry (all offsets relative to SEC_LAYERS).
struct LayerTableEntry {
    uint64_t input_ln_off;
    uint64_t post_attn_ln_off;
    uint64_t q_proj_off;
    uint64_t k_proj_off;
    uint64_t v_proj_off;
    uint64_t o_proj_off;
    uint64_t q_bias_off;   // 0 if absent
    uint64_t k_bias_off;
    uint64_t v_bias_off;
    uint64_t router_off;
    uint64_t experts_off;
    uint64_t layer_bytes;
};
static_assert(sizeof(LayerTableEntry) == 96, "LayerTableEntry 96 bytes");

// Split-half Q4_0 nibble packing: low nibbles = elements 0..15,
// high nibbles = elements 16..31 within each 32-weight block.
inline void repack_split_half_32(const uint8_t* interleaved16, uint8_t* split16) {
    // input:  byte i holds w[2i] (low) and w[2i+1] (high)
    // output: byte i holds w[i]  (low) and w[i+16] (high)
    auto get = [&](int idx) -> uint8_t {
        uint8_t b = interleaved16[idx >> 1];
        return static_cast<uint8_t>((idx & 1) ? ((b >> 4) & 0x0Fu) : (b & 0x0Fu));
    };
    for (int i = 0; i < 16; ++i) {
        uint8_t lo = get(i);
        uint8_t hi = get(i + 16);
        split16[i] = static_cast<uint8_t>(lo | (hi << 4));
    }
}

} // namespace v2
} // namespace pocketradix
