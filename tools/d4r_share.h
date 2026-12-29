#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <string>
#include <vector>

// "Share my DLSS times" (d4r_nvngx_shim_share.cpp), the part without any I/O: when a model is measured, what is sent,
// and the address of a person's report. The site is web/performance; its lib.js holds the same rules.
namespace d4r_share
{
struct Key
{
    std::string preset; // K, M, L, E, F, RR_D, RR_E, RR_F
    bool fast = false; // what ran, not the setting: many cards have one version of a model
    uint32_t rw = 0, rh = 0, ow = 0, oh = 0;
    auto operator<=>(const Key&) const = default;
};
struct Result
{
    Key key;
    uint32_t frames = 0;
    double median = 0, worst = 0; // ms; the worst: 99 % of the frames took at most this
};
struct System
{
    std::string id, build, os, gpu, driver;
};

// One press of "Share my DLSS times": the models that run now are measured once, for `window` seconds each. Nothing is timed
// before or after that. Times are seconds.
class Sampler
{
public:
    double window = 10, patience = 60;
    static constexpr size_t kFrames = 200;

    void press(double now)
    {
        pressed_ = now;
        armed_ = true;
        measured_ = 0;
        for (auto& [preset, state] : states_)
        {
            state.times.clear();
            state.done = false;
        }
    }
    void cancel() { armed_ = false; }
    bool measuring(double now) const { return armed_ && now - pressed_ <= patience; }
    // The press ran out before any model had enough frames. True once.
    bool gave_up(double now)
    {
        if (!armed_ || now - pressed_ <= patience) return false;
        armed_ = false;
        return measured_ == 0;
    }
    // Called for every frame of a model: whether its GPU time is wanted.
    bool wants(const std::string& preset, double now)
    {
        return measuring(now) && !states_[preset].done;
    }
    std::optional<Result> add(const Key& key, double ms, double now)
    {
        State& state = states_[key.preset];
        if (!measuring(now) || state.done || !(ms > 0)) return std::nullopt;
        if (!(state.key == key)) // a new resolution begins again
        {
            state.key = key;
            state.times.clear();
        }
        if (state.times.empty()) state.opened = now;
        state.times.push_back(ms);
        if (now - state.opened < window || state.times.size() < kFrames) return std::nullopt;
        Result result{key, static_cast<uint32_t>(state.times.size())};
        std::sort(state.times.begin(), state.times.end());
        const size_t n = state.times.size();
        result.median = (state.times[(n - 1) / 2] + state.times[n / 2]) / 2;
        result.worst = state.times[(n * 99 + 99) / 100 - 1];
        state.times.clear();
        state.done = true;
        ++measured_;
        armed_ = std::any_of(states_.begin(), states_.end(), [](const auto& other) { return !other.second.times.empty(); });
        return result;
    }

private:
    struct State
    {
        Key key;
        double opened = 0;
        std::vector<double> times;
        bool done = false;
    };
    std::map<std::string, State> states_;
    double pressed_ = 0;
    bool armed_ = false;
    int measured_ = 0;
};

// The report's address from SHA-256("d4r-report:" + the private ID).
inline std::string code_of(const uint8_t (&digest)[32])
{
    static constexpr char kLetters[] = "23456789abcdefghjkmnpqrstuvwxyz";
    std::string code;
    for (int i = 0; i < 18; ++i)
    {
        if (i == 5 || i == 9 || i == 13) code += '-';
        code += kLetters[digest[i] % 31];
    }
    return code;
}
inline std::string uuid_of(uint8_t (&bytes)[16]) // random bytes to a version 4 UUID
{
    bytes[6] = static_cast<uint8_t>((bytes[6] & 0x0f) | 0x40);
    bytes[8] = static_cast<uint8_t>((bytes[8] & 0x3f) | 0x80);
    std::string text;
    char hex[3];
    for (int i = 0; i < 16; ++i)
    {
        if (i == 4 || i == 6 || i == 8 || i == 10) text += '-';
        std::snprintf(hex, sizeof(hex), "%02x", bytes[i]);
        text += hex;
    }
    return text;
}
inline bool is_id(const std::string& id)
{
    if (id.size() != 36 || id[14] != '4' || (id[19] != '8' && id[19] != '9' && id[19] != 'a' && id[19] != 'b')) return false;
    for (size_t i = 0; i < id.size(); ++i)
        if (i == 8 || i == 13 || i == 18 || i == 23 ? id[i] != '-' : !((id[i] >= '0' && id[i] <= '9') || (id[i] >= 'a' && id[i] <= 'f')))
            return false;
    return true;
}
// "Mesa 26.3.2" from the driver's own text ("Mesa 26.3.2-arch1.1 (git-0123456789)"): one word, plain characters
inline std::string driver_word(const std::string& prefix, std::string text)
{
    if (text.rfind(prefix + " ", 0) == 0) text.erase(0, prefix.size() + 1);
    std::string word;
    for (const char c : text)
    {
        if (word.size() == 32 || !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '.' || c == '+' ||
                                   c == '~' || c == '_' || c == '-'))
            break;
        word += c;
    }
    return !word.empty() && word[0] >= '0' && word[0] <= '9' ? prefix + " " + word : std::string();
}
inline std::string milliseconds(double value)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%.3f", value);
    for (char& c : text)
        if (c == ',') c = '.'; // a game may set its own locale
    return text;
}
// The one-time ticket in the site's answer {"ticket":"..."}, or nothing.
inline std::string ticket_of(const std::string& answer)
{
    static constexpr char kName[] = "\"ticket\":\"";
    const size_t at = answer.find(kName);
    if (at == std::string::npos) return {};
    std::string ticket;
    for (size_t i = at + sizeof(kName) - 1; i < answer.size(); ++i)
    {
        const char c = answer[i];
        if (c == '"') return ticket.size() >= 20 && ticket.size() <= 80 ? ticket : std::string();
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '.' || c == '_' || c == '-')) break;
        ticket += c;
    }
    return {};
}
// Every field is a number or was checked against plain characters, so nothing needs escaping.
inline std::string json_of(const System& system, const Result& result, const std::string& ticket)
{
    const Key& key = result.key;
    return "{\"v\":2,\"ticket\":\"" + ticket + "\",\"id\":\"" + system.id + "\",\"build\":\"" + system.build + "\",\"os\":\"" + system.os + "\",\"gpu\":\"" + system.gpu +
           "\",\"driver\":\"" + system.driver + "\",\"preset\":\"" + key.preset + "\",\"speed\":\"" + (key.fast ? "fast" : "exact") +
           "\",\"render\":[" + std::to_string(key.rw) + "," + std::to_string(key.rh) + "],\"output\":[" + std::to_string(key.ow) + "," +
           std::to_string(key.oh) + "],\"frames\":" + std::to_string(result.frames) +
           ",\"median\":" + milliseconds(result.median) + ",\"worst\":" + milliseconds(result.worst) + "}";
}
} // namespace d4r_share
