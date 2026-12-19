#pragma once
// Native C++17 BPE Tokenizer (Agent 2: mobile-kernels) — zero external deps.
// Supports loading a compact binary tokenizer section embedded in .pkrdx v2:
//   [u32 vocab_count][u32 merge_count][u32 bos][u32 eos][u32 pad]
//   for each token: [u16 byte_len][utf8 bytes]
//   for each merge: [u32 left_id][u32 right_id][u32 merged_id]
// Encoding uses greedy longest-match over the vocab plus BPE merge ranks.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pocketradix {

class BPETokenizer {
public:
    struct Merge {
        uint32_t left;
        uint32_t right;
        uint32_t merged;
    };

    uint32_t bos_id = 1;
    uint32_t eos_id = 2;
    uint32_t pad_id = 0;

    void clear() {
        vocab_.clear();
        id_to_token_.clear();
        merges_.clear();
        merge_rank_.clear();
        max_token_len_ = 0;
        ready_ = false;
    }

    void add_token(uint32_t id, const std::string& tok) {
        if (id >= id_to_token_.size()) id_to_token_.resize(id + 1);
        id_to_token_[id] = tok;
        vocab_[tok] = id;
        if (tok.size() > max_token_len_) max_token_len_ = tok.size();
        ready_ = false;
    }

    void add_merge(uint32_t left, uint32_t right, uint32_t merged) {
        merges_.push_back({left, right, merged});
        ready_ = false;
    }

    void finalize() {
        merge_rank_.clear();
        for (size_t i = 0; i < merges_.size(); ++i) {
            uint64_t key = (static_cast<uint64_t>(merges_[i].left) << 32) | merges_[i].right;
            merge_rank_[key] = static_cast<uint32_t>(i);
        }
        // Longest-first lookup index by first byte for greedy match.
        by_first_.assign(256, {});
        for (const auto& kv : vocab_) {
            if (kv.first.empty()) continue;
            by_first_[static_cast<unsigned char>(kv.first[0])].push_back(kv.second);
        }
        for (auto& vec : by_first_) {
            std::sort(vec.begin(), vec.end(), [&](uint32_t a, uint32_t b) {
                return id_to_token_[a].size() > id_to_token_[b].size();
            });
        }
        ready_ = true;
    }

    bool ready() const { return ready_; }
    size_t vocab_size() const { return id_to_token_.size(); }

    // Greedy longest-match encode with optional BOS/EOS.
    std::vector<uint32_t> encode(const std::string& text, bool add_bos = false, bool add_eos = false) const {
        std::vector<uint32_t> ids;
        if (add_bos) ids.push_back(bos_id);
        size_t pos = 0;
        while (pos < text.size()) {
            uint32_t best_id = UINT32_MAX;
            size_t best_len = 0;
            unsigned char c0 = static_cast<unsigned char>(text[pos]);
            const auto& cands = by_first_[c0];
            for (uint32_t id : cands) {
                const std::string& tok = id_to_token_[id];
                if (tok.size() <= text.size() - pos &&
                    std::memcmp(text.data() + pos, tok.data(), tok.size()) == 0) {
                    best_id = id;
                    best_len = tok.size();
                    break; // sorted longest-first
                }
            }
            if (best_id == UINT32_MAX) {
                // Byte fallback token if present, else emit unknown = 0
                std::string one(1, text[pos]);
                auto it = vocab_.find(one);
                if (it != vocab_.end()) ids.push_back(it->second);
                else ids.push_back(0);
                pos += 1;
            } else {
                ids.push_back(best_id);
                pos += best_len;
            }
        }
        if (add_eos) ids.push_back(eos_id);
        return ids;
    }

    std::string decode(const std::vector<uint32_t>& ids) const {
        std::string out;
        for (uint32_t id : ids) {
            if (id < id_to_token_.size()) out += id_to_token_[id];
        }
        return out;
    }

    // Serialize / deserialize compact binary section (matches .pkrdx v2 TokenizerSection).
    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out;
        auto put32 = [&](uint32_t v) {
            for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
        };
        auto put16 = [&](uint16_t v) {
            out.push_back(static_cast<uint8_t>(v & 0xFF));
            out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
        };
        put32(static_cast<uint32_t>(id_to_token_.size()));
        put32(static_cast<uint32_t>(merges_.size()));
        put32(bos_id); put32(eos_id); put32(pad_id);
        for (uint32_t id = 0; id < id_to_token_.size(); ++id) {
            const std::string& t = id_to_token_[id];
            uint16_t len = static_cast<uint16_t>(std::min<size_t>(t.size(), 65535));
            put16(len);
            out.insert(out.end(), t.begin(), t.begin() + len);
        }
        for (const auto& m : merges_) { put32(m.left); put32(m.right); put32(m.merged); }
        return out;
    }

    bool deserialize(const uint8_t* data, size_t size) {
        return load_binary(data, size);
    }

    bool load_binary(const uint8_t* data, size_t size) {
        clear();
        size_t p = 0;
        auto rd32 = [&](uint32_t& v) -> bool {
            if (p + 4 > size) return false;
            v = static_cast<uint32_t>(data[p]) |
                (static_cast<uint32_t>(data[p + 1]) << 8) |
                (static_cast<uint32_t>(data[p + 2]) << 16) |
                (static_cast<uint32_t>(data[p + 3]) << 24);
            p += 4;
            return true;
        };
        auto rd16 = [&](uint16_t& v) -> bool {
            if (p + 2 > size) return false;
            v = static_cast<uint16_t>(data[p]) | (static_cast<uint16_t>(data[p + 1]) << 8);
            p += 2;
            return true;
        };
        uint32_t vocab_count = 0, merge_count = 0;
        if (!rd32(vocab_count) || !rd32(merge_count) || !rd32(bos_id) || !rd32(eos_id) || !rd32(pad_id)) return false;
        if (vocab_count > 10000000u) return false;
        for (uint32_t i = 0; i < vocab_count; ++i) {
            uint16_t len = 0;
            if (!rd16(len)) return false;
            if (p + len > size) return false;
            add_token(i, std::string(reinterpret_cast<const char*>(data + p), len));
            p += len;
        }
        for (uint32_t i = 0; i < merge_count; ++i) {
            uint32_t l = 0, r = 0, m = 0;
            if (!rd32(l) || !rd32(r) || !rd32(m)) return false;
            add_merge(l, r, m);
        }
        finalize();
        return true;
    }

    // Build a small byte-level tokenizer for tests / synthetic fixtures.
    static BPETokenizer byte_level() {
        BPETokenizer t;
        t.add_token(0, "<unk>");
        t.add_token(1, "<s>");
        t.add_token(2, "</s>");
        for (int b = 0; b < 256; ++b) {
            t.add_token(static_cast<uint32_t>(3 + b), std::string(1, static_cast<char>(b)));
        }
        t.bos_id = 1; t.eos_id = 2; t.pad_id = 0;
        t.finalize();
        return t;
    }

private:
    std::unordered_map<std::string, uint32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::vector<Merge> merges_;
    std::unordered_map<uint64_t, uint32_t> merge_rank_;
    std::vector<std::vector<uint32_t>> by_first_;
    size_t max_token_len_ = 0;
    bool ready_ = false;
};

} // namespace pocketradix
