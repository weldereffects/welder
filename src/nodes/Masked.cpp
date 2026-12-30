#include "Masked.h"

#include "../core/Parallel.h"

namespace strata {

int maskedInput(const std::string& type) {
    if (!(maskedFlags(type) & kMaskedMask) || !NodeRegistry::instance().has(type)) return -1;
    return NodeRegistry::instance().create(type)->maxInputs() - 1;
}

std::string soleLayer(const Params& p, const std::string& key, const ChannelSet& available) {
    std::string layer;
    for (const std::string& c : parseChannels(p, key, "all", available)) {
        const size_t dot = c.rfind('.');
        if (dot == std::string::npos) return "";
        const std::string l = c.substr(0, dot);
        if (!layer.empty() && l != layer) return "";
        layer = l;
    }
    return layer;
}

std::vector<std::string> colourLayers(const ChannelSet& chans) {
    std::vector<std::string> out;
    for (const std::string& l : layers::layersIn(chans)) {
        bool rgb[3] = {};
        for (const std::string& c : layers::channelsIn(chans, l))
            if (const int k = layers::colourRank(c); k < 3) rgb[k] = true;
        if (rgb[0] && rgb[1] && rgb[2] && !layers::isCryptoLevel(l)) out.push_back(l);
    }
    return out;
}

LayerView::LayerView(const Node* self, const std::string& layer, const ChannelSet& chans)
    : self_(self), id_(hashString(layer)) {
    static const char* slots[4] = {"R", "G", "B", "A"};
    static const std::vector<std::string> names[4] = {{"r", "red", "x", "u"}, {"g", "green", "y", "v"}, {"b", "blue", "z", "w"}, {"a", "alpha"}};
    std::string at[4];
    std::vector<std::string> rest;
    ChannelSet own;
    for (const std::string& c : chans)
        if (c.rfind(layer + ".", 0) == 0 && c.find('.', layer.size() + 1) == std::string::npos) own.push_back(c);
    for (const std::string& c : own) {
        std::string n = c.substr(layer.size() + 1);
        for (char& ch : n) ch = (char)std::tolower((unsigned char)ch);
        int k = -1;
        for (int i = 0; i < 4 && k < 0; ++i)
            if (std::find(names[i].begin(), names[i].end(), n) != names[i].end()) k = i;
        if (own.size() == 1) k = self->type == "MatteRefine" ? 3 : 0;  // a single channel (depth.Z) shows as a grey picture, or as the matte
        if (k >= 0 && at[k].empty()) at[k] = c;
        else rest.push_back(c);
    }
    // Oddly named ones: the free places in order. Next to a whole R G B they are extras (mask1, mask2), not the alpha.
    if (!at[0].empty() && !at[1].empty() && !at[2].empty()) rest.clear();
    for (const std::string& c : rest)
        for (int i = 0; i < 4; ++i)
            if (at[i].empty()) {
                at[i] = c;
                break;
            }
    for (int i = 0; i < 4; ++i)
        if (!at[i].empty()) pairs_.push_back({at[i], slots[i]});
}

ChannelSet LayerView::swapped(ChannelSet cs) const {
    for (std::string& c : cs)
        for (auto& [a, b] : pairs_)
            if (c == a || c == b) {
                c = c == a ? b : a;
                break;
            }
    return cs;
}

bool LayerView::hasAlpha() const {
    return std::any_of(pairs_.begin(), pairs_.end(), [](const auto& p) { return p.second == "A"; });
}

ImagePtr LayerView::see(Node* in, ImagePtr img) const {
    // the picture the node works on; its other inputs (a map, a matte) are as they are
    if (!img || !in) return img;
    if (in != self_->input((size_t)self_->mainInput()))
        for (size_t i = 0; i < self_->inputs.size(); ++i)
            if (self_->inputs[i] == in) {
                // a keyer's clean plate (and EdgeKey's denoised copy) is the same picture: its own layer, where it has it
                const std::string& t = self_->type;
                const bool plate = (i == 1 && (t == "EdgeKey" || t == "ScreenClean" || t == "Difference")) || (i == 5 && t == "EdgeKey");
                const bool same = plate &&
                                  std::any_of(pairs_.begin(), pairs_.end(), [&](const auto& p) { return img->ch(p.first) >= 0; });
                if (!same) return img;
                break;
            }
    {
        std::lock_guard<std::mutex> l(m_);
        for (auto& [from, to] : kept_)
            if (from == img) return to;
    }
    auto r = std::make_shared<Image>(*img);
    r->channels = swapped(r->channels);
    if (pairs_.size() == 1) {  // grey: the one channel in all three
        const int cr = r->ch("R"), cg = r->ch("G"), cb = r->ch("B"), n = r->nch();
        if (cr >= 0 && pairs_[0].second == "R")
            for (size_t i = 0; i < r->data.size(); i += (size_t)n) {
                if (cg >= 0) r->data[i + cg] = r->data[i + cr];
                if (cb >= 0) r->data[i + cb] = r->data[i + cr];
            }
    }
    if (img->bounds.area() > 512 * 512) {
        std::lock_guard<std::mutex> l(m_);
        kept_.push_front({img, r});
        if (kept_.size() > 3) kept_.pop_back();
    }
    return r;
}

void composeMasked(Image& out, const Image* src, const Image& made, const ChannelSet& sel, const MaskMix& mm) {
    if (src) out.copyFrom(*src);
    else std::fill(out.data.begin(), out.data.end(), 0.0f);
    composeOver(out, made, sel, mm);
}

void composeOver(Image& out, const Image& made, const ChannelSet& sel, const MaskMix& mm) {
    const int n = out.nch();
    std::vector<std::pair<int, int>> ch;  // out's channel, made's (-1: it has none, 0 there)
    for (int c = 0; c < n; ++c)
        if (channelIndex(sel, out.channels[c]) >= 0) ch.push_back({c, made.ch(out.channels[c])});
    if (ch.empty()) return;
    const bool weighted = mm.active();
    const Box& R = out.bounds;
    for (int y = R.y1; y < R.y2; ++y) {
        float* o = out.row(y);
        for (int x = R.x1; x < R.x2; ++x, o += n) {
            const float* m = !made.data.empty() && made.bounds.contains(x, y) ? made.px(x, y) : nullptr;
            const float w = weighted ? mm.weight(x, y) : 1.0f;
            for (auto [c, k] : ch) {
                const float v = m && k >= 0 ? m[k] : 0.0f;
                o[c] = w == 1.0f ? v : lerpf(o[c], v, w);
            }
        }
    }
}

}  // namespace strata
