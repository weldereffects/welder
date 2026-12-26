#pragma once
// A Shuffle's mapping ([[out channel, source], ...]) as its panel edits it. Apart from the panel, so
// the engine tests can check it.
#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "core/Image.h"

namespace strata::shuffle {

using Mapping = std::vector<std::pair<std::string, std::string>>;

inline std::string layerOf(const std::string& ch) {
    const auto dot = ch.find('.');
    return dot == std::string::npos ? "rgba" : ch.substr(0, dot);
}

inline bool shows(const std::string out[2], const std::string& layer) { return out[0] == layer || out[1] == layer; }

// The output rows change from `was` to `now`: a layer no longer shown that comes in on B (`upstream`)
// passes through again. Its wires stayed behind, out of sight, and wrote over it: with a Shuffle
// copied down a chain, or a layer picked in passing, every earlier layer ended up as the newest
// one (#241). A layer only this Shuffle makes keeps its wires: one Shuffle can make several.
inline Mapping leaveLayers(Mapping m, const std::string was[2], const std::string now[2], const ChannelSet& upstream) {
    auto left = [&](const std::string& ch) {
        const std::string l = layerOf(ch);
        if (!shows(was, l) || shows(now, l)) return false;
        return l == "rgba" || std::any_of(upstream.begin(), upstream.end(), [&](const std::string& c) { return layerOf(c) == l; });
    };
    m.erase(std::remove_if(m.begin(), m.end(), [&](const auto& e) { return left(e.first); }), m.end());
    return m;
}

// The layers `m` writes that neither output row shows, in order. A channel wired to itself doesn't count.
inline std::vector<std::string> hiddenLayers(const Mapping& m, const std::string out[2]) {
    std::vector<std::string> r;
    for (auto& [o, s] : m) {
        const std::string l = layerOf(o);
        if (o != s && !shows(out, l) && std::find(r.begin(), r.end(), l) == r.end()) r.push_back(l);
    }
    return r;
}

}  // namespace strata::shuffle
