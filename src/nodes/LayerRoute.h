#pragma once
// The LayerRouter's table: what the node renders and what its panel edits (params "layers", "drop",
// "others"). Apart from both, so the engine tests can check the edits too.
//
//   layers  [{"name": "beauty", "channels": [["red", "2:R"], ["alpha", "white"]]}, ...]
//           a source is "<input>:<channel>" with the inputs counted from 1, "black" or "white".
//           The layer "rgba" is the plain R G B A.
//   others  "keep" (the rest of input 1's layers pass through) or "drop"
//   drop    ["diffuse", ...]: layers of input 1 that don't pass through
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "core/Node.h"
#include "nodes/ShuffleMap.h"

namespace strata::layerroute {

struct Layer {
    std::string name;
    std::vector<std::pair<std::string, std::string>> channels;  // (channel, source)
    bool operator==(const Layer& o) const { return name == o.name && channels == o.channels; }
};

struct Table {
    std::vector<Layer> layers;
    std::vector<std::string> drop;
    bool keepOthers = true;
    // "ViewLayer" covers "ViewLayer.Depth": before 0.3.9 all of a Blender render was that one layer.
    static bool covers(const std::string& old, const std::string& l) {
        return old.find('.') == std::string::npos && l.rfind(old + ".", 0) == 0;
    }
    bool dropped(const std::string& l) const {
        return std::any_of(drop.begin(), drop.end(), [&](const std::string& d) { return d == l || covers(d, l); });
    }
    // `l` of input 1 passes again; the rest of what an old entry covered (`in1`'s layers) stays dropped.
    void undrop(const std::string& l, const std::vector<std::string>& in1) {
        const std::vector<std::string> was = drop;
        drop.clear();
        for (auto& d : was) {
            if (d == l) continue;
            if (!covers(d, l)) drop.push_back(d);
            else
                for (auto& o : in1)
                    if (o != l && covers(d, o)) drop.push_back(o);
        }
    }
    // Whether a row stands in for layer `l` of input 1.
    bool replaces(const std::string& l) const {
        return std::any_of(layers.begin(), layers.end(), [&](const Layer& x) {
            return x.name == l || (covers(x.name, l) && std::any_of(x.channels.begin(), x.channels.end(),
                                                                    [](const auto& c) { return c.first.find('.') != std::string::npos; }));
        });
    }
    const Layer* find(const std::string& l) const {
        for (auto& x : layers)
            if (x.name == l) return &x;
        return nullptr;
    }
};

struct Source {
    int input = -1;  // from 0; -1: a constant
    std::string channel;
    float constant = 0;
};

inline Source parseSource(const std::string& s) {
    if (s == "white" || s == "1") return {-1, "", 1.0f};
    const size_t c = s.find(':');
    if (c == std::string::npos || c == 0) return {};
    const int i = std::atoi(s.substr(0, c).c_str());
    if (i < 1) return {};
    return {i - 1, s.substr(c + 1), 0};
}
inline std::string sourceOf(int input, const std::string& ch) { return std::to_string(input + 1) + ":" + ch; }

// 0-3 for red, green, blue, alpha however it's written (R, red, depth.X ...: X Y Z aren't colours), else 4.
inline int rank(const std::string& ch) { return strata::layers::colourRank(ch); }

// The full channel name of channel `ch` of layer `layer`.
inline std::string fullName(const std::string& layer, const std::string& ch) {
    if (layer != "rgba") return layer + "." + ch;
    const int k = rank(ch);
    return k < 4 ? std::string(1, "RGBA"[k]) : ch;
}

// A name as typed, made safe for a layer or channel: a dot or a space would split it.
// Names the channel pickers give a meaning of their own ("rgb", "all", ...; a single letter is a channel):
// a layer called that couldn't be picked, so it gets "_layer" on the end (#241). "rgba" is the main picture.
inline std::string usableName(const std::string& s) {
    static const char* taken[] = {"rgb", "alpha", "all", "none", "auto", "luminance", "luma", "lum", "in"};
    std::string l = s;
    std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    const bool clash = l.size() == 1 || std::any_of(std::begin(taken), std::end(taken), [&](const char* t) { return l == t; });
    return clash ? s + "_layer" : s;
}

inline std::string cleanName(std::string s) {
    s.erase(0, std::min(s.size(), s.find_first_not_of(" \t")));
    s.erase(s.find_last_not_of(" \t") + 1);
    for (char& c : s)
        if (c == '.' || c == ':' || c == ',' || std::isspace((unsigned char)c)) c = '_';
    return s;
}

inline Table read(const Params& p) {
    Table t;
    t.keepOthers = p.str("others", "keep") != "drop";
    if (p.has("drop") && p.data["drop"].is_array())
        for (auto& d : p.data["drop"])
            if (d.is_string()) t.drop.push_back(d.get<std::string>());
    if (!p.has("layers") || !p.data["layers"].is_array()) return t;
    for (auto& l : p.data["layers"]) {
        if (!l.is_object() || !l.contains("name") || !l["name"].is_string()) continue;
        Layer x{l["name"].get<std::string>(), {}};
        if (l.contains("channels") && l["channels"].is_array())
            for (auto& c : l["channels"])
                if (c.is_array() && c.size() == 2 && c[0].is_string() && c[1].is_string())
                    x.channels.emplace_back(c[0].get<std::string>(), c[1].get<std::string>());
        if (l.contains("channels") && l["channels"].is_object()) {  // {"red": "2:R", ...}, as a script may write it
            for (auto& [c, src] : l["channels"].items())
                if (src.is_string()) x.channels.emplace_back(c, src.get<std::string>());
            std::stable_sort(x.channels.begin(), x.channels.end(), [](auto& a, auto& b) { return rank(a.first) < rank(b.first); });
        }
        if (!x.name.empty()) t.layers.push_back(std::move(x));
    }
    return t;
}

inline void write(Params& p, const Table& t) {
    json ls = json::array();
    for (auto& l : t.layers) {
        json cs = json::array();
        for (auto& [c, s] : l.channels) cs.push_back(json::array({c, s}));
        ls.push_back({{"name", l.name}, {"channels", cs}});
    }
    p.data["layers"] = ls;
    p.data["others"] = t.keepOthers ? "keep" : "drop";
    p.data["drop"] = t.drop;
}

// What comes out: input 1's layers that pass, then the table's. A table layer replaces an incoming
// one of its name whole.
inline ChannelSet outputs(const Table& t, const ChannelSet& in1) {
    ChannelSet r;
    if (t.keepOthers)
        for (auto& c : in1) {
            const std::string l = shuffle::layerOf(c);
            if (!t.dropped(l) && !t.replaces(l)) r.push_back(c);
        }
    for (auto& l : t.layers)
        for (auto& [c, s] : l.channels) {
            const std::string f = fullName(l.name, c);
            if (std::find(r.begin(), r.end(), f) == r.end()) r.push_back(f);
        }
    return r;
}

// The layers of a channel list in order, rgba first when it's there.
inline std::vector<std::string> layersIn(const ChannelSet& cs) {
    std::vector<std::string> r;
    for (auto& c : cs) {
        const std::string l = shuffle::layerOf(c);
        if (std::find(r.begin(), r.end(), l) != r.end()) continue;
        if (l == "rgba") r.insert(r.begin(), l);
        else r.push_back(l);
    }
    return r;
}

// Layer `layer` of input `input` as table channels, in red green blue alpha order.
inline std::vector<std::pair<std::string, std::string>> channelsFrom(int input, const std::string& layer, const ChannelSet& cs) {
    std::vector<std::pair<std::string, std::string>> r;
    static const char* names[] = {"red", "green", "blue", "alpha"};
    ChannelSet part = strata::layers::channelsIn(cs, layer);
    strata::layers::sortChannels(part);
    for (auto& c : part)
        r.emplace_back(layer == "rgba" && rank(c) < 4 ? names[rank(c)] : layer == "rgba" ? c : c.substr(layer.size() + 1), sourceOf(input, c));
    return r;
}

// `l` reads layer `layer` of an input. Its channels become that layer's, except rgba, which stays
// four channels: one channel (depth.Z) goes to red, green and blue, and an alpha the layer hasn't
// got comes from input 1.
inline void setSource(Layer& l, int input, const std::string& layer, const ChannelSet& cs) {
    auto from = channelsFrom(input, layer, cs);
    if (l.name != "rgba") {
        l.channels = from;
        return;
    }
    l.channels.clear();
    static const char* names[] = {"red", "green", "blue", "alpha"};
    const bool colour = std::any_of(from.begin(), from.end(), [](const auto& c) { return rank(c.first) < 3; });
    for (int k = 0; k < 4; ++k) {
        std::string s = k == 3 ? "1:A" : "black";
        if (k < 3 && !colour && !from.empty()) s = from[from.size() >= 3 ? k : 0].second;  // X Y Z in turn, or one matte / depth
        for (auto& [c, src] : from)
            if (rank(c) == k) s = src;
        l.channels.emplace_back(names[k], s);
    }
}

// A name no table layer has: "name", "name_2", ...
inline std::string freeName(const Table& t, const std::string& name) {
    if (!t.find(name)) return name;
    for (int i = 2;; ++i)
        if (const std::string n = name + "_" + std::to_string(i); !t.find(n)) return n;
}

// Row `i` is renamed. When it stood for a layer coming in on input 1 (it reads that layer, under that
// name), that layer was what the user renamed: the old name goes, or it would pass through as well.
inline bool rename(Table& t, size_t i, const std::string& to) {
    const std::string n = usableName(cleanName(to));
    if (i >= t.layers.size() || n.empty() || n == t.layers[i].name || t.find(n)) return false;
    Layer& l = t.layers[i];
    const bool same = !l.channels.empty() && std::all_of(l.channels.begin(), l.channels.end(), [&](const auto& c) {
        const Source s = parseSource(c.second);
        return s.input == 0 && shuffle::layerOf(s.channel) == l.name;
    });
    if (same && !t.dropped(l.name)) t.drop.push_back(l.name);
    l.name = n;
    return true;
}

}  // namespace strata::layerroute
