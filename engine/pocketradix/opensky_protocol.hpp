#pragma once
// OpenSky Local Wire Protocol v2 (Agent 1: architect)
// Shared across in-process Android JNI, Windows Named Pipe (\\.\pipe\opensky_local)
// and loopback-only HTTP/SSE (127.0.0.1). Strictly local-only: never bind 0.0.0.0.

#include <cstdint>
#include <string>

namespace opensky {
namespace proto {

static constexpr const char* kPipeName   = "\\\\.\\pipe\\opensky_local";
static constexpr const char* kLoopbackIp = "127.0.0.1";
static constexpr uint16_t    kWinPort    = 8788;
static constexpr uint16_t    kHudPort    = 8790;
static constexpr const char* kVersion    = "2.0";

static constexpr const char* kPathHealth         = "/v2/health";
static constexpr const char* kPathDecideAction   = "/v2/decide_action";
static constexpr const char* kPathGenerateStream = "/v2/generate_stream";
static constexpr const char* kPathUnlearnSecrets = "/v2/unlearn_secrets";

enum ErrorCode : uint32_t {
    ERR_OK                 = 0,
    ERR_BAD_JSON           = 1,
    ERR_BAD_REQUEST        = 2,
    ERR_MODEL_NOT_LOADED   = 3,
    ERR_FIREWALL_BLOCK     = 4,
    ERR_BIOMETRIC_REQUIRED = 5,
    ERR_INTERNAL           = 6,
    ERR_PAYLOAD_TOO_LARGE  = 7
};

enum Tier : uint32_t {
    TIER_0_TRACE = 0,
    TIER_1_GUI_JEPA = 1,
    TIER_2_SYSTEM2 = 2,
    TIER_VISUAL_FALLBACK = 3
};

static constexpr uint32_t kMaxBodyBytes = 65536;
static constexpr uint32_t kMaxNodes     = 120;

// Minimal dependency-free JSON field extraction for the local protocol.
inline bool json_find_string(const std::string& json, const std::string& key, std::string& out) {
    std::string pat = "\"" + key + "\"";
    size_t k = json.find(pat);
    if (k == std::string::npos) return false;
    size_t c = json.find(':', k + pat.size());
    if (c == std::string::npos) return false;
    size_t q1 = json.find('"', c + 1);
    if (q1 == std::string::npos) return false;
    size_t q2 = q1 + 1;
    std::string val;
    while (q2 < json.size()) {
        char ch = json[q2];
        if (ch == '\\' && q2 + 1 < json.size()) {
            val.push_back(json[q2 + 1]);
            q2 += 2;
            continue;
        }
        if (ch == '"') break;
        val.push_back(ch);
        ++q2;
    }
    if (q2 >= json.size()) return false;
    out = val;
    return true;
}

inline bool json_find_number(const std::string& json, const std::string& key, double& out) {
    std::string pat = "\"" + key + "\"";
    size_t k = json.find(pat);
    if (k == std::string::npos) return false;
    size_t c = json.find(':', k + pat.size());
    if (c == std::string::npos) return false;
    size_t p = c + 1;
    while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\n' || json[p] == '\r')) ++p;
    char* end = nullptr;
    double v = std::strtod(json.c_str() + p, &end);
    if (end == json.c_str() + p) return false;
    out = v;
    return true;
}

inline std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) o.push_back(' ');
                else o.push_back(c);
        }
    }
    return o;
}

struct DecideActionResponse {
    uint32_t error_code = ERR_OK;
    uint32_t tier = TIER_0_TRACE;
    std::string action;        // CLICK / TYPE / SCROLL / BACK / DONE / BLOCK_FIREWALL
    int32_t target_index = -1;
    std::string target_label;
    int32_t bounds[4] = {0, 0, 0, 0};
    double margin = 0.0;
    double entropy = 0.0;
    double latency_ms = 0.0;
    bool requires_biometric = false;
    std::string reason;
};

inline std::string decide_action_to_json(const DecideActionResponse& r) {
    std::string o = "{";
    o += "\"error_code\":" + std::to_string(r.error_code);
    o += ",\"tier\":" + std::to_string(r.tier);
    o += ",\"action\":\"" + json_escape(r.action) + "\"";
    o += ",\"target_index\":" + std::to_string(r.target_index);
    o += ",\"target_label\":\"" + json_escape(r.target_label) + "\"";
    o += ",\"bounds\":[" + std::to_string(r.bounds[0]) + "," + std::to_string(r.bounds[1]) +
         "," + std::to_string(r.bounds[2]) + "," + std::to_string(r.bounds[3]) + "]";
    o += ",\"margin\":" + std::to_string(r.margin);
    o += ",\"entropy\":" + std::to_string(r.entropy);
    o += ",\"latency_ms\":" + std::to_string(r.latency_ms);
    o += ",\"requires_biometric\":";
    o += r.requires_biometric ? "true" : "false";
    o += ",\"reason\":\"" + json_escape(r.reason) + "\"}";
    return o;
}

} // namespace proto
} // namespace opensky
