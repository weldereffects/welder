// The common "channels" picker, mask input and mix, for nodes that don't have their own (#245).
//
// Masked<T> is the node T with them added around it: T renders as it always did, and what it made is
// kept only in the chosen channels, where the mask is on; everywhere else the main input comes through
// untouched. With nothing chosen and no mask, T runs directly and nothing changes.
//
// - channels: "all" (the default), "rgb", "alpha", ..., or one layer. For a layer T is shown that layer
//   as its RGBA (LayerView), so a node that works on RGB works on the layer. The keyers (kMaskedEachLayer)
//   do that for every colour layer in turn on "all"; without the knob in the file they work on rgba.
// - mask: a mask input after T's own inputs, or a channel of the main input ("in:mask.a": nodeMatte).
//
// Which types have what is the table in maskedFlags(); the panels (core/Schema.cpp) read it too.
#pragma once

#include <algorithm>
#include <list>
#include <map>
#include <memory>
#include <mutex>

#include "../core/Layers.h"
#include "NodeUtils.h"

namespace strata {

enum MaskedFlags {
    kMaskedMask = 1,      // adds the mask input, its knobs, and mix
    kMaskedChannels = 2,  // adds the channels knob
    kMaskedOwnMix = 4,    // the node has a mix of its own: no second one
    kMaskedAllCh = 8,     // it treats every channel alike already: a layer needs no showing as RGBA
    kMaskedKeyer = 16,    // it makes a matte: on a layer with no alpha of its own that goes to the main alpha
    kMaskedEachLayer = 32,  // "all": the main picture, then every colour layer as a picture of its own
};

inline int maskedFlags(const std::string& type) {
    static const std::map<std::string, int> t = [] {
        std::map<std::string, int> m;
        auto put = [&](int f, std::initializer_list<const char*> types) {
            for (const char* n : types) m[n] = f;
        };
        const int M = kMaskedMask, C = kMaskedChannels, X = kMaskedOwnMix, A = kMaskedAllCh, K = kMaskedKeyer, E = kMaskedEachLayer;
        put(M | C, {"Log2Lin", "LensFlare", "Rain", "DropShadow", "EdgeExtend", "ZSlice",
                    "Bars", "BoxGrid", "CodeRain", "FlowLines", "NoisePattern", "PatternGrid", "Radar", "Scatter", "Shape",
                    "Waveform", "Ramp", "ChromaSpiral", "Flux", "Folded", "Puddle", "LightLeak", "Plasma",
                    "Vignette", "Zap",                     "ChromaticAberration",                     });
        put(M | C | A, {"Stutter", "FrameBlend", "TemporalMedian", "TimeBlur", "TimeEcho", "CameraShake", "Displace", "FlowMap", "IDistort", "Kaleidoscope", "LensDistortion", "Mirror", "Polar", "STMap", "Tile", "Twirl", "InfiniteZoom", "Repeat"});
        put(M | C | A, {"Denoise"});  // (it goes through the chosen layers itself)
        put(M | C | E, {"Despill", "PlateExtend"});
        put(C | K | E, {"EdgeKey", "ScreenKeyer", "ChromaKeyer", "Keyer", "HueKeyer", "Difference", "MatteRefine"});  // (garbage and core are their masks)
        put(C | E, {"ScreenClean"});
        put(C | A, {"GridWarp", "SplineWarp", "TransformMasked", "Transform", "Position", "Reformat", "MatchSize", "Crop", "FourPoint",
                    "CardTransform", "Plane3D", "SphericalTransform", "SmartUpscale", "MotionBlur2D", "WarpStabilize",
                    "ReferenceLink"});
        put(M | C | X, {"OCIOCDLTransform", "OCIOColorSpace", "OCIODisplay", "OCIOFileTransform", "OCIOLogConvert",
                        "OCIOLookTransform", "Noise", "ChromaWarp", "Distort", "DistortRGB", "EdgeDetect", "Emboss", "Glass",
                        "DepthMix"});
        put(M, {"Dither", "MarkerRemoval", "Dilate", "Inpaint", "NaNKiller"});  // (these have channels)
        put(C, {"DeHaze", "GradientMap", "HighlightSuppress", "HueShift", "Flare", "Glint", "Grain", "Grid", "Rectangle",
                "Sparkles", "Text", "ChromaBlur", "DegrainBlue", "DegrainSimple", "Diffusion", "ExpoGlow", "Glow", "Halation",
                "Defocus", "EdgeClean", "SpillSuppress", "LightWrap", "BitCrush", "Bulge", "CRT", "GlitchBlocks", "Hologram",
                "LCDScreen", "PixelSort", "RGBSplit", "SignalLoss", "SliceShift", "Tear", "VHS", "WaveWarp", "Dust", "FilmBurn",
                "HeatWave", "LensDroplets", "PrismLens"});
        return m;
    }();
    auto it = t.find(type);
    return it == t.end() ? 0 : it->second;
}

// The index of the mask input Masked<T> adds to a type (-1: none).
int maskedInput(const std::string& type);

// One layer shown as RGBA: its channels and R, G, B, A trade names in what the node fetches and makes.
class LayerView : public FetchView {
public:
    LayerView(const Node* self, const std::string& layer, const ChannelSet& chans);
    uint64_t id() const override { return id_; }
    ImagePtr see(Node* in, ImagePtr img) const override;
    ChannelSet swapped(ChannelSet cs) const;  // (twice: as it was)
    bool hasAlpha() const;                    // one of the layer's channels stands in for A

private:
    const Node* self_;
    uint64_t id_;
    std::vector<std::pair<std::string, std::string>> pairs_;  // layer channel <-> R / G / B / A
    // a big picture every tile asks for is renamed once
    mutable std::mutex m_;
    mutable std::list<std::pair<ImagePtr, ImagePtr>> kept_;
};

// The layer a channel selection names on its own ("diffuse"), or "" (rgb, alpha, a list across layers).
std::string soleLayer(const Params& p, const std::string& key, const ChannelSet& available);

// The layers that are colour pictures (they have a red, a green and a blue).
std::vector<std::string> colourLayers(const ChannelSet& chans);

// `made` (the node's own picture, over its own bbox) into `out` in the channels `sel`, by the weights;
// `src` (the main input over out's bounds, may be null: black) everywhere else.
void composeMasked(Image& out, const Image* src, const Image& made, const ChannelSet& sel, const MaskMix& mm);
// The same into an `out` that holds the rest already.
void composeOver(Image& out, const Image& made, const ChannelSet& sel, const MaskMix& mm);

template <class T>
class Masked : public T {
public:
    explicit Masked(const std::string& type) : flags_(maskedFlags(type)) {}

    // (with something chosen it puts the input's channels back itself)
    typename T::LayerDrop layerDrop() const override { return configured() ? T::LayerDrop::No : T::layerDrop(); }
    int maxInputs() const override { return T::maxInputs() + (hasMask() ? 1 : 0); }
    std::string inputLabel(int i) const override { return isMask(i) ? "mask" : T::inputLabel(i); }
    double inputTime(int i, double f) override { return isMask(i) ? f : T::inputTime(i, f); }

    ChannelSet channels(Engine& e, double f) override {
        const ChannelSet c = T::channels(e, f);
        Node* in = main();
        return in && configured(e, f) ? unionChannels(c, e.channels(in, f)) : c;
    }
    Box dod(Engine& e, double f) override {
        const Box b = T::dod(e, f);
        Node* in = main();
        return in && configured(e, f) ? b.unite(e.dod(in, f)) : b;
    }
    Box roi(Engine& e, int i, const Box& req, double f) override {
        if (isMask(i)) return req;
        const Box b = T::roi(e, i, req, f);
        return i == this->mainInput() && configured(e, f) ? b.unite(req) : b;
    }
    // A pass-through of this frame's main input stays one; any other (another frame) still goes by the mask.
    int identityInput(double f) override {
        const int id = T::identityInput(f);
        return id >= 0 && configured() && (id != this->mainInput() || T::inputTime(id, f) != f) ? -1 : id;
    }
    uint64_t pastHash(Engine& e, double f) override {
        uint64_t h = T::pastHash(e, f);
        // (a node that reads its input at another time: the untouched parts are this frame's)
        if (Node* in = main(); in && configured(e, f) && T::inputTime(this->mainInput(), f) != f)
            h = hashCombine(h ? h : 0x3a5cedULL, e.hash(in, f));
        return h;
    }
    // A transform folds the ones above it into itself, which would skip their mask.
    bool concatenates() const {
        if constexpr (requires(const T& t) { t.concatenates(); }) return !configured() && T::concatenates();
        return false;
    }

    void render(RenderArgs& a, Image& out) override {
        if (!configured(a.engine, a.frame)) return T::render(a, out);
        Node* in = main();
        const ImagePtr src = in ? a.fetch(in, a.region) : nullptr;
        ChannelSet sel = (flags_ & kMaskedChannels) ? parseChannels(this->params, "channels", "all", out.channels) : out.channels;
        MaskMix mm;
        if (hasMask()) {
            mm = MaskMix::setup(a, this, T::maxInputs());
            if (flags_ & kMaskedOwnMix) mm.mix = 1;
        }
        if (const int id = T::identityInput(a.frame); id >= 0) {
            Node* from = this->input((size_t)id);
            const ImagePtr same = from ? a.fetch(from, a.region, T::inputTime(id, a.frame)) : std::make_shared<Image>(a.region, out.channels);
            return composeMasked(out, src.get(), *same, sel, mm);
        }
        if (eachLayer()) {
            part(a, out, src.get(), "", {"R", "G", "B", "A"}, mm, true);
            for (const std::string& l : colourLayers(out.channels)) {
                Engine::cancelPoint();
                part(a, out, src.get(), l, layers::channelsIn(out.channels, l), mm, false);
            }
            return;
        }
        std::string layer;
        if ((flags_ & kMaskedChannels) && !(flags_ & kMaskedAllCh)) layer = soleLayer(this->params, "channels", out.channels);
        if (!layer.empty() && (flags_ & kMaskedKeyer) && !view(layer, out.channels, a)->hasAlpha()) sel.push_back("A");
        part(a, out, src.get(), layer, sel, mm, true);
    }

private:
    // T's picture of one layer ("": the main one) into out's channels `sel`. `first`: the rest of out comes from src.
    void part(RenderArgs& a, Image& out, const Image* src, const std::string& layer, const ChannelSet& sel, const MaskMix& mm, bool first) {
        const std::shared_ptr<LayerView> lv = layer.empty() ? nullptr : view(layer, out.channels, a);
        if (!first && static_cast<const Node&>(*this).type == "MatteRefine" && !lv->hasAlpha()) return;  // (no matte there to refine)
        Image made;
        made.bounds = a.region.intersect(T::dod(a.engine, a.frame));
        made.channels = T::channels(a.engine, a.frame);
        if (lv) made.channels = lv->swapped(made.channels);
        if (!made.bounds.empty() && !sel.empty()) {
            made.data.assign((size_t)made.bounds.area() * made.channels.size(), 0.0f);
            RenderArgs ta{a.engine, a.frame, made.bounds, lv.get()};
            T::render(ta, made);
            if (made.resident) imageToHost(made);
        }
        if (lv) made.channels = lv->swapped(made.channels);
        if (first) composeMasked(out, src, made, sel, mm);
        else composeOver(out, made, sel, mm);
    }

    const int flags_;
    std::mutex viewM_;
    uint64_t viewHash_ = 0;
    std::map<std::string, std::shared_ptr<LayerView>> views_;

    // "all" picked on a node that does the layers one by one. (Not written in the file: rgba, as before there was a choice.)
    bool eachLayer() const { return (flags_ & kMaskedEachLayer) && this->params.has("channels") && this->params.data["channels"] == "all"; }

    bool hasMask() const { return flags_ & kMaskedMask; }
    bool isMask(int i) const { return hasMask() && i == T::maxInputs(); }
    Node* main() const { return this->input((size_t)this->mainInput()); }
    // A mask or a mix is in use (whatever the frame: an animated mix counts).
    bool maskOn() const {
        const Params& p = this->params;
        if (!hasMask()) return false;
        if (this->input((size_t)T::maxInputs()) || matteFromStream(maskSetting(this))) return true;
        return !(flags_ & kMaskedOwnMix) && p.has("mix") && !(p.data["mix"].is_number() && p.data["mix"].template get<double>() >= 1);
    }
    // Something is chosen.
    bool configured() const {
        const Params& p = this->params;
        return maskOn() || ((flags_ & kMaskedChannels) && p.has("channels") && (p.data["channels"] != "all" || eachLayer()));
    }
    // ... and it leaves something out: "rgba" on a pipe that carries nothing else is every channel, and T runs directly.
    bool configured(Engine& e, double f) {
        if (!configured()) return false;
        if (maskOn()) return true;
        Node* in = main();
        if (eachLayer()) return in && !colourLayers(e.channels(in, f)).empty();
        const ChannelSet own = T::channels(e, f), all = in ? unionChannels(own, e.channels(in, f)) : own;
        const ChannelSet sel = parseChannels(this->params, "channels", "all", all);
        return std::any_of(all.begin(), all.end(), [&](const std::string& c) { return channelIndex(sel, c) < 0; });
    }
    // Every tile of a render shares one (it keeps the renamed pictures).
    std::shared_ptr<LayerView> view(const std::string& layer, const ChannelSet& chans, RenderArgs& a) {
        const uint64_t h = a.engine.hash(this, a.frame);
        std::lock_guard<std::mutex> l(viewM_);
        if (viewHash_ != h) views_.clear(), viewHash_ = h;
        auto& v = views_[layer];
        if (!v) v = std::make_shared<LayerView>(this, layer, chans);
        return v;
    }
};

template <class T>
std::unique_ptr<Node> masked(const std::string& type) {
    return std::make_unique<Masked<T>>(type);
}

}  // namespace strata
