#include "Cryptomatte.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>

#include "../core/Engine.h"
#include "LayerRoute.h"
#include "nlohmann/json.hpp"

namespace strata::crypto {

uint32_t murmur3(const std::string& s, uint32_t seed) {
    const uint8_t* data = (const uint8_t*)s.data();
    const int len = (int)s.size(), nblocks = len / 4;
    uint32_t h = seed;
    const uint32_t c1 = 0xcc9e2d51, c2 = 0x1b873593;
    auto rotl = [](uint32_t x, int r) { return (x << r) | (x >> (32 - r)); };
    for (int i = 0; i < nblocks; ++i) {
        uint32_t k;
        std::memcpy(&k, data + i * 4, 4);  // little-endian, as the reference
        k *= c1;
        k = rotl(k, 15);
        k *= c2;
        h ^= k;
        h = rotl(h, 13);
        h = h * 5 + 0xe6546b64;
    }
    const uint8_t* tail = data + nblocks * 4;
    uint32_t k1 = 0;
    switch (len & 3) {
        case 3: k1 ^= tail[2] << 16; [[fallthrough]];
        case 2: k1 ^= tail[1] << 8; [[fallthrough]];
        case 1:
            k1 ^= tail[0];
            k1 *= c1;
            k1 = rotl(k1, 15);
            k1 *= c2;
            h ^= k1;
    }
    h ^= (uint32_t)len;
    h ^= h >> 16;
    h *= 0x85ebca6b;
    h ^= h >> 13;
    h *= 0xc2b2ae35;
    h ^= h >> 16;
    return h;
}

float idOf(const std::string& name) {
    uint32_t h = murmur3(name);
    uint32_t exp = (h >> 23) & 255;
    if (exp == 0 || exp == 255) h ^= 1u << 23;  // no denormals, infinities or NaNs
    float f;
    std::memcpy(&f, &h, 4);
    return f;
}

uint32_t bitsOf(float id) {
    uint32_t b;
    std::memcpy(&b, &id, 4);
    return b;
}

std::string hexOf(float id) {
    char b[16];
    std::snprintf(b, sizeof b, "%08x", bitsOf(id));
    return b;
}

static std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\n\r"), b = s.find_last_not_of(" \t\n\r");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

std::vector<std::string> splitList(const std::string& list) {
    // comma separated; names may be quoted ("a, b") to hold commas
    std::vector<std::string> out;
    std::string cur;
    bool q = false;
    for (char c : list) {
        if (c == '"') { q = !q; continue; }
        if (c == ',' && !q) {
            if (!trim(cur).empty()) out.push_back(trim(cur));
            cur.clear();
        } else
            cur += c;
    }
    if (!trim(cur).empty()) out.push_back(trim(cur));
    return out;
}

std::string joinList(const std::vector<std::string>& items) {
    std::string s;
    for (auto& i : items) {
        if (!s.empty()) s += ", ";
        s += i.find(',') != std::string::npos ? "\"" + i + "\"" : i;
    }
    return s;
}

bool entryId(const std::string& e, float& id) {
    if (e.size() == 10 && e.front() == '<' && e.back() == '>') {
        uint32_t b = (uint32_t)std::strtoul(e.substr(1, 8).c_str(), nullptr, 16);
        std::memcpy(&id, &b, 4);
        return true;
    }
    if (e.empty()) return false;
    id = idOf(e);
    return true;
}

namespace {
std::mutex gM;
std::map<uint32_t, std::pair<std::string, std::string>> gNames;  // id bits -> (name, layer)
}  // namespace

void registerMetadata(const std::map<std::string, std::string>& md) {
    // cryptomatte/<key>/name = layer name; cryptomatte/<key>/manifest = {"name": "hex", ...}
    std::map<std::string, std::string> layerOf;
    for (auto& [k, v] : md)
        if (k.rfind("cryptomatte/", 0) == 0 && k.size() > 5 && k.compare(k.size() - 5, 5, "/name") == 0)
            layerOf[k.substr(12, k.size() - 17)] = v;
    for (auto& [k, v] : md) {
        if (k.rfind("cryptomatte/", 0) != 0 || k.size() < 9 || k.compare(k.size() - 9, 9, "/manifest") != 0) continue;
        std::string key = k.substr(12, k.size() - 21);
        std::string layer = layerOf.count(key) ? layerOf[key] : "";
        try {
            auto j = nlohmann::json::parse(v);
            std::lock_guard<std::mutex> l(gM);
            for (auto& [name, hex] : j.items()) {
                if (!hex.is_string()) continue;
                uint32_t b = (uint32_t)std::strtoul(hex.get<std::string>().c_str(), nullptr, 16);
                gNames[b] = {name, layer};
            }
        } catch (...) {
        }
    }
}

std::string nameFor(float id) {
    std::lock_guard<std::mutex> l(gM);
    auto it = gNames.find(bitsOf(id));
    return it != gNames.end() ? it->second.first : "<" + hexOf(id) + ">";
}

std::vector<std::pair<std::string, float>> knownNames(const std::string& layer) {
    std::vector<std::pair<std::string, float>> out;
    std::lock_guard<std::mutex> l(gM);
    for (auto& [b, nl] : gNames) {
        if (!layer.empty() && !nl.second.empty()) {
            std::string a = nl.second, c = layer;
            for (auto& ch : a) ch = (char)std::tolower((unsigned char)ch);
            for (auto& ch : c) ch = (char)std::tolower((unsigned char)ch);
            a.erase(std::remove(a.begin(), a.end(), '_'), a.end());
            c.erase(std::remove(c.begin(), c.end(), '_'), c.end());
            if (a.find(c) == std::string::npos && c.find(a) == std::string::npos) continue;
        }
        float f;
        std::memcpy(&f, &b, 4);
        out.emplace_back(nl.first, f);
    }
    std::sort(out.begin(), out.end());
    return out;
}

namespace {
std::string normName(std::string s) {  // case and '_' blind: crypto_object == CryptoObject == cryptoobject
    for (auto& ch : s) ch = (char)std::tolower((unsigned char)ch);
    s.erase(std::remove(s.begin(), s.end(), '_'), s.end());
    return s;
}

Layer layerAt(const ChannelSet& cs, const std::string& prefix) {  // prefix: the channel name before "00."
    Layer L;
    for (int i = 0; i < 32; ++i) {
        char base[160];
        std::snprintf(base, sizeof base, "%s%02d.", prefix.c_str(), i);
        std::string b = base;
        auto at = [&](const char* up, const char* lo) {
            int k = channelIndex(cs, b + up);
            return k >= 0 ? k : channelIndex(cs, b + lo);
        };
        int r = at("R", "r"), g = at("G", "g"), bl = at("B", "b"), a = at("A", "a");
        if (r < 0 || g < 0) break;
        L.id.push_back(r);
        L.cov.push_back(g);
        if (bl >= 0 && a >= 0) {
            L.id.push_back(bl);
            L.cov.push_back(a);
        }
    }
    return L;
}

std::string tailOf(const std::string& s) { return s.substr(s.rfind('.') == std::string::npos ? 0 : s.rfind('.') + 1); }
std::string viewOf(const std::string& s) { return s.rfind('.') == std::string::npos ? "" : s.substr(0, s.rfind('.')); }
bool anyView(const std::string& view) { return view.empty() || view == "any"; }

// The names before "00." of the cryptomattes in `cs`, in full.
std::vector<std::string> cryptoPrefixes(const ChannelSet& cs) {
    // <layer>00.R with its G: named crypto-something (any renderer's own name for it, such as
    // Redshift's cryptoMesh, #120), or with a second rank (<layer>01.R) as cryptomattes have
    std::vector<std::string> full;
    for (auto& c : cs) {
        if (c.size() < 5) continue;
        const std::string end = c.substr(c.size() - 4);
        if (end != "00.R" && end != "00.r") continue;
        const std::string pre = c.substr(0, c.size() - 4), tail = tailOf(pre);
        if (tail.empty() || layerAt(cs, pre).id.empty()) continue;
        if (normName(tail).find("crypto") == std::string::npos && layerAt(cs, pre).id.size() < 3) continue;
        full.push_back(pre);
    }
    return full;
}
}  // namespace

Layer findLayer(const ChannelSet& cs, const std::string& layer, const std::string& view) {
    if (!anyView(view)) {
        const std::string want = normName(tailOf(layer));
        for (auto& f : cryptoPrefixes(cs))
            if (viewOf(f) == view && normName(tailOf(f)) == want) return layerAt(cs, f);
        return Layer();
    }
    // Exact name first (Blender, Welder's own renders: cryptoobject00.R), then the
    // spellings other renderers write: Arnold crypto_object00.R, V-Ray / Redshift
    // CryptoObject00.R, and multi-layer paths such as ViewLayer.CryptoObject00.R.
    Layer L = layerAt(cs, layer);
    if (!L.id.empty()) return L;
    const std::string want = normName(layer);
    for (auto& c : cs) {
        auto dot = c.rfind('.');
        if (dot == std::string::npos || dot < 2) continue;
        std::string pre = c.substr(0, dot);
        if (pre.compare(pre.size() - 2, 2, "00") != 0) continue;
        pre.resize(pre.size() - 2);
        std::string n = normName(pre), tail = n.substr(n.rfind('.') == std::string::npos ? 0 : n.rfind('.') + 1);
        if (tail != want) continue;
        L = layerAt(cs, pre);
        if (!L.id.empty()) return L;
    }
    return L;
}

std::vector<Layer> layersFor(const ChannelSet& cs, const std::string& layer, const std::string& view) {
    std::vector<Layer> r;
    if (layer != "all") {
        r.push_back(findLayer(cs, layer, view));
        if (r[0].id.empty()) r.clear();
        return r;
    }
    for (auto& l : layerNames(cs, view)) r.push_back(findLayer(cs, l, view));
    return r;
}

std::vector<std::pair<std::string, std::string>> matteChannels(const Params& p) {
    std::vector<std::pair<std::string, std::string>> r;
    std::string base = layerroute::usableName(layerroute::cleanName(p.str("matte_name", "matte")));
    if (base.empty() || base == "rgba") base = "matte";
    const std::string mode = p.str("output", "alpha");
    if (mode == "matte channel") r.emplace_back(base + ".A", "");
    if (mode == "a channel each") {
        auto add = [&](const std::string& c, const std::string& e) {
            std::string n = c;
            auto taken = [&] { return std::any_of(r.begin(), r.end(), [&](auto& x) { return x.first == base + "." + n; }); };
            for (int k = 2; taken(); ++k) n = c + "_" + std::to_string(k);
            r.emplace_back(base + "." + n, e);
        };
        for (auto& e : splitList(p.str("matte_list", "")))
            if (float id; entryId(e, id)) add(layerroute::cleanName(e), e);
        if (!r.empty()) {  // and all of them in one: the first, so a viewer showing the layer starts with it (#245)
            add("Combined", "");  // (named last: a matte of that name keeps it)
            std::rotate(r.begin(), r.end() - 1, r.end());
        }
    }
    return r;
}

std::vector<std::string> viewLayers(const ChannelSet& cs) {
    std::vector<std::string> out;
    for (auto& f : cryptoPrefixes(cs))
        if (const std::string v = viewOf(f); !v.empty() && std::find(out.begin(), out.end(), v) == out.end()) out.push_back(v);
    return out;
}

std::string pictureLayer(const ChannelSet& cs, const Params& p) {
    auto has = [&](const std::string& l) {
        return channelIndex(cs, l + ".R") >= 0 && channelIndex(cs, l + ".G") >= 0 && channelIndex(cs, l + ".B") >= 0;
    };
    const std::string pick = p.str("picture", "auto"), view = p.str("view_layer", "any");
    if (pick == "rgba") return "";
    if (!pick.empty() && pick != "auto") return has(pick) ? pick : "";
    return !anyView(view) && has(view + ".Combined") ? view + ".Combined" : "";
}

std::vector<std::string> layerNames(const ChannelSet& cs, const std::string& view) {
    std::vector<std::string> out, full = cryptoPrefixes(cs);
    if (!anyView(view)) std::erase_if(full, [&](const std::string& f) { return viewOf(f) != view; });
    // the short name, unless two view layers have one each (#245): then both in full
    for (auto& f : full) {
        const bool twice = std::any_of(full.begin(), full.end(), [&](const std::string& o) { return o != f && normName(tailOf(o)) == normName(tailOf(f)); });
        out.push_back(twice ? f : tailOf(f));
    }
    return out;
}

bool topId(const float* px, const Layer& L, float& id) {
    float best = 0;
    bool any = false;
    for (size_t r = 0; r < L.id.size(); ++r)
        if (px[L.cov[r]] > best) {
            best = px[L.cov[r]];
            id = px[L.id[r]];
            any = true;
        }
    return any;
}

// ------------------------------------------------------------------ the keyer
namespace {

class CryptomatteNode : public Node {
public:
    LayerNeed layersNeeded(const LayerNeed& out) const override {
        LayerNeed n = out;  // (the view layer's name would keep everything in it)
        n.crypto = true;
        n.add(params.str("layer", "cryptoobject"));
        if (params.str("output", "alpha") == "premultiplied rgba") {  // and the picture it cuts out
            const std::string pick = params.str("picture", "auto"), view = params.str("view_layer", "any");
            if (pick != "auto") n.add(pick);
            else if (!anyView(view)) n.add(view + ".Combined");
        }
        return n;
    }
    int maxInputs() const override { return 1; }
    ChannelSet channels(Engine& e, double f) override {
        ChannelSet c = input(0) ? e.channels(input(0), f) : rgbaChannels();
        c = unionChannels(c, rgbaChannels());
        ChannelSet own;
        for (auto& m : matteChannels(params)) own.push_back(m.first);
        c = unionChannels(c, own);
        return c;
    }
    void render(RenderArgs& a, Image& out) override {
        std::fill(out.data.begin(), out.data.end(), 0.0f);
        if (!input(0)) return;
        ImagePtr src = a.fetch(input(0), a.region);
        out.copyFrom(*src);
        const std::string layer = params.str("layer", "cryptoobject"), view = params.str("view_layer", "any");
        const std::vector<Layer> Ls = layersFor(src->channels, layer, view);
        if (Ls.empty())
        {
            std::string seen;  // name the cryptomatte-looking layers the input does have
            for (auto& c : src->channels) {
                auto p = c.find("00.");
                if (p == std::string::npos || normName(c).find("crypto") == std::string::npos) continue;
                std::string l = c.substr(0, p);
                if (seen.find(l) == std::string::npos) seen += (seen.empty() ? "" : ", ") + l;
            }
            throw RenderError(name + ": the input has no " + (layer == "all" ? "cryptomatte" : layer + "00") + " channels" + (anyView(view) ? "" : " in the view layer " + view) +
                              (seen.empty() ? std::string(" (enable cryptomatte on the render, and pick its layer)")
                                            : " (it has: " + seen + "; pick it in the layer menu)"));
        }
        std::vector<uint32_t> ids;
        for (auto& e : splitList(params.str("matte_list", ""))) {
            float id;
            if (entryId(e, id)) ids.push_back(bitsOf(id));
        }
        std::sort(ids.begin(), ids.end());
        const bool inv = params.flag("invert", false), preview = params.flag("preview", false);
        const std::string mode = params.str("output", "alpha");
        const int A = out.ch("A"), R = out.ch("R"), G = out.ch("G"), B = out.ch("B");
        int from[3] = {-1, -1, -1};  // premultiplied: the picture that is cut out, when it isn't the main one (#245)
        if (mode == "premultiplied rgba") {
            const std::string pick = params.str("picture", "auto"), l = pictureLayer(src->channels, params);
            if (l.empty() && !pick.empty() && pick != "auto" && pick != "rgba")
                throw RenderError(name + ": the input has no layer " + pick + " to cut out (pick another as the picture)");
            if (!l.empty()) from[0] = src->ch(l + ".R"), from[1] = src->ch(l + ".G"), from[2] = src->ch(l + ".B");
        }
        struct Own {
            int ch;
            uint32_t id;
            bool all;
        };
        std::vector<Own> own;
        const bool each = mode == "a channel each";
        for (auto& [ch, e] : matteChannels(params)) {
            float id = 0;
            if (!e.empty()) entryId(e, id);
            own.push_back({out.ch(ch), bitsOf(id), e.empty()});
        }
        for (int y = a.region.y1; y < a.region.y2; ++y)
            for (int x = a.region.x1; x < a.region.x2; ++x) {
                const float* s = src->px(x, y);
                float* o = out.px(x, y);
                float m = 0;
                float col[3] = {0, 0, 0};
                if (each)
                    for (auto& w : own) {
                        if (w.all) continue;
                        float best = 0;
                        for (auto& L : Ls) {
                            float t = 0;
                            for (size_t r = 0; r < L.id.size(); ++r)
                                if (bitsOf(s[L.id[r]]) == w.id) t += std::max(0.0f, s[L.cov[r]]);
                            best = std::max(best, t);
                        }
                        best = std::min(best, 1.0f);
                        if (w.ch >= 0) o[w.ch] = inv ? 1 - best : best;
                    }
                // the layers cut up the same picture (by object, by material): what several hold isn't added twice
                for (size_t q = 0; q < Ls.size(); ++q) {
                    const Layer& L = Ls[q];
                    float lm = 0;
                    for (size_t r = 0; r < L.id.size(); ++r) {
                        float cov = s[L.cov[r]];
                        if (cov <= 0) continue;
                        uint32_t b = bitsOf(s[L.id[r]]);
                        bool hit = std::binary_search(ids.begin(), ids.end(), b);
                        if (hit) lm += cov;
                        if (preview && q == 0) {  // a colour per id, from its bits
                            float k = hit ? 1.0f : 0.35f;
                            col[0] += cov * k * ((b & 0xff) / 255.0f);
                            col[1] += cov * k * (((b >> 8) & 0xff) / 255.0f);
                            col[2] += cov * k * (((b >> 16) & 0xff) / 255.0f);
                        }
                    }
                    m = std::max(m, lm);
                }
                m = std::clamp(m, 0.0f, 1.0f);
                if (inv) m = 1 - m;
                if (each) {
                    for (auto& w : own)
                        if (w.all && w.ch >= 0) o[w.ch] = m;
                } else if (mode == "matte channel") {
                    if (!own.empty() && own[0].ch >= 0) o[own[0].ch] = m;
                } else if (mode == "premultiplied rgba") {  // the matte as alpha, colour cut out by it
                    const int to[3] = {R, G, B};
                    for (int c = 0; c < 3; ++c)
                        if (to[c] >= 0) o[to[c]] = (from[c] >= 0 ? s[from[c]] : o[to[c]]) * m;
                    if (A >= 0) o[A] = m;
                } else if (A >= 0)
                    o[A] = m;
                if (preview && R >= 0 && G >= 0 && B >= 0) {
                    float base = 0.2126f * o[R] + 0.7152f * o[G] + 0.0722f * o[B];
                    o[R] = 0.5f * base + col[0] * 0.8f + (m > 0 ? 0.3f * m : 0);
                    o[G] = 0.5f * base + col[1] * 0.8f + (m > 0 ? 0.3f * m : 0);
                    o[B] = 0.5f * base + col[2] * 0.8f;
                }
            }
    }
};

}  // namespace

}  // namespace strata::crypto

namespace strata {
void registerCryptomatteNode() {
    NodeRegistry::instance().add("Cryptomatte", [] { return std::make_unique<crypto::CryptomatteNode>(); });
}
}  // namespace strata
