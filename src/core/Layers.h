// How channel names split into layers, in one place: "<layer>.<channel>", cut at the last dot. A
// renderer's own layer names can hold dots: Blender writes "ViewLayer.Diffuse Direct.R", where the
// view layer is "ViewLayer", the layer "ViewLayer.Diffuse Direct" and the channel "R".
#pragma once

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

#include "Image.h"

namespace strata::layers {

// The layer of a channel; "rgba" for a plain one.
inline std::string layerOf(const std::string& ch) {
    const size_t dot = ch.rfind('.');
    return dot == std::string::npos ? "rgba" : ch.substr(0, dot);
}
// The channel without its layer.
inline std::string channelOf(const std::string& ch) {
    const size_t dot = ch.rfind('.');
    return dot == std::string::npos ? ch : ch.substr(dot + 1);
}
// What a layer sits in ("ViewLayer" for "ViewLayer.Depth"; empty for most), and its name in there.
inline std::string groupOf(const std::string& layer) {
    const size_t dot = layer.rfind('.');
    return dot == std::string::npos ? "" : layer.substr(0, dot);
}
inline std::string shortName(const std::string& layer) {
    const size_t dot = layer.rfind('.');
    return dot == std::string::npos ? layer : layer.substr(dot + 1);
}

// The layers of a channel list in order, without the plain channels.
inline std::vector<std::string> layersIn(const ChannelSet& cs) {
    std::vector<std::string> r;
    for (auto& c : cs)
        if (c.find('.') != std::string::npos)
            if (const std::string l = layerOf(c); std::find(r.begin(), r.end(), l) == r.end()) r.push_back(l);
    return r;
}

// The channels of a layer, by full name. A name that is no layer but holds some ("ViewLayer", as
// comps saved before layers could hold dots call all of a Blender render) gives all of theirs.
inline ChannelSet channelsIn(const ChannelSet& cs, const std::string& layer) {
    ChannelSet r;
    for (auto& c : cs)
        if (layer == "rgba" ? c.find('.') == std::string::npos : c.find('.') != std::string::npos && layerOf(c) == layer) r.push_back(c);
    if (r.empty())
        for (auto& c : cs)
            if (c.rfind(layer + ".", 0) == 0) r.push_back(c);
    return r;
}

// 0-3 for red green blue alpha however it's written, else 4.
inline int colourRank(const std::string& ch) {
    std::string s = channelOf(ch);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return s == "r" || s == "red" ? 0 : s == "g" || s == "green" ? 1 : s == "b" || s == "blue" ? 2 : s == "a" || s == "alpha" ? 3 : 4;
}
// The same for X Y Z W, else 4.
inline int axisRank(const std::string& ch) {
    const std::string s = channelOf(ch);
    const size_t k = s.size() == 1 ? std::string("xyzw").find((char)std::tolower((unsigned char)s[0])) : std::string::npos;
    return k == std::string::npos ? 4 : (int)k;
}
// Red green blue alpha, or X Y Z W, in that order (files list them by the alphabet).
inline void sortChannels(ChannelSet& cs) {
    auto at = [](const std::string& c) { return std::min(colourRank(c), axisRank(c)); };
    std::stable_sort(cs.begin(), cs.end(), [&](const std::string& a, const std::string& b) { return at(a) < at(b); });
}

// One level of a Cryptomatte ("ViewLayer.CryptoObject00"): encoded ids, not a picture to look at.
inline bool isCryptoLevel(const std::string& layer) {
    std::string s = shortName(layer);
    if (s.size() < 3 || !std::isdigit((unsigned char)s[s.size() - 1]) || !std::isdigit((unsigned char)s[s.size() - 2])) return false;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return s.find("crypto") != std::string::npos;
}

// A layer's name for a label: without the view layer, unless another of `all` would read the same.
inline std::string label(const std::string& layer, const std::vector<std::string>& all) {
    const std::string s = shortName(layer);
    if (s == layer || s == "rgba" || s == "rgb" || s == "alpha" || s == "all" || s == "none") return layer;
    for (auto& o : all)
        if (o != layer && shortName(o) == s) return layer;
    return s;
}

// The layer that is the finished picture in a file with no plain R G B: Blender's multilayer files
// ("Composite.Combined" when its compositor ran, else the first view layer's "Combined"). Empty: none.
inline std::string beautyLayer(const ChannelSet& cs) {
    std::string best;
    for (auto& l : layersIn(cs)) {
        std::string s = shortName(l);
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
        if (s != "combined" && s != "beauty" && s != "rgba") continue;
        bool rgb[3] = {};
        for (auto& c : channelsIn(cs, l))
            if (const int k = colourRank(c); k < 3) rgb[k] = true;
        if (!rgb[0] || !rgb[1] || !rgb[2]) continue;
        if (groupOf(l) == "Composite") return l;
        if (best.empty()) best = l;
    }
    return best;
}

}  // namespace strata::layers
