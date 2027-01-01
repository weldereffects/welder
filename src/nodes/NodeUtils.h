// Helpers shared by built-in nodes.
#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../core/Comp.h"
#include "../core/Engine.h"

namespace strata {

inline Format nodeFormat(Engine& e, Node* self, Node* n, double frame) {
    if (n) return n->format(e, frame);
    return self->comp ? self->comp->format : Format();
}

// `base` (full resolution) with a node's format knob over it: `format` [w, h] and `pixel_aspect` (the
// base's when unset).
inline Format formatKnob(const Params& p, double frame, Format base) {
    if (p.has("format")) {
        const auto wh = p.vec<2>("format", frame, {(double)base.width, (double)base.height});
        base.width = std::max(1, (int)wh[0]);
        base.height = std::max(1, (int)wh[1]);
    }
    if (const double par = p.num("pixel_aspect", frame, 0); par > 0.01 && par < 100) base.pixelAspect = par;
    return base;
}

// The pixel aspect of a node's picture (input 0, else the project's): a pixel is shown this many times
// wider than high. Sizes and angles are meant on the picture as shown, so a distance across is divided
// by it (#255).
inline double pixelAspect(Engine& e, const Node* self, double frame) {
    const double p = nodeFormat(e, const_cast<Node*>(self), self->input(0), frame).pixelAspect;
    return p > 0.01 && p < 100 ? p : 1.0;
}
// The same of a generator's own format.
inline double squareAspect(const Format& f) { return f.pixelAspect > 0.01 && f.pixelAspect < 100 ? f.pixelAspect : 1.0; }
// How much further than its size something reaches in pixels (pixels narrower than high).
inline double aspectReach(double par) { return std::max(1.0, 1.0 / par); }

// Parse a channel selection: "rgb", "rgba", "alpha", "all", "none", a layer
// name like "depth", or an explicit list ["R","G","depth.Z"]. "all" resolves
// against `available`.
ChannelSet parseChannels(const Params& p, const std::string& key, const std::string& def,
                         const ChannelSet& available);

// A channel name as typed ("rgba.red", "red", "alpha", "depth", "mask.a") -> Welder's ("R", "A",
// "depth.Z", "mask.a"); and a list of channels to create ("rgba", "depth", "diffuse", "a.b c.d").
std::string resolveChannelName(const std::string& in);
ChannelSet channelsToCreate(const std::string& text);

// One frame of a CurveTool analysis over its region of interest (nodes/DrawExtraNodes.cpp):
// {"intensity": [r, g, b, a], "crop": [x1, y1, x2, y2], "max": [x, y, r, g, b], "min": [...]}.
json curveToolFrame(Engine& e, Node* curveTool, double frame);

// Which channel of a mask input's image drives the mask, by the node's mask_channel knob.
// "auto" (the default; an unset knob means it too) falls back in order: the image's alpha (A);
// a luminance channel it has (Y / luminance / luma); Rec.709 luminance of its R, G and B; R; its
// first channel. It goes by which channels the image has, never by their values, so a matte that
// is black on some frames keeps its channel. Anything else is that channel, as typed ("A",
// "rgba.red", "mask.a"), or "luminance" (Rec.709 of R G B, a missing one counting as 0).
struct MaskChannel {
    int ch = -1;         // the image's channel (-1: none, or luminance)
    bool luma = false;   // Rec.709 luminance of R G B
    std::string name;    // what it resolved to: "A", "luminance", "R", "mask.a", ... ("" none)
};
MaskChannel resolveMaskChannel(const ChannelSet& chans, const std::string& setting);
// The mask as an image and the channel to read: the image itself for a plain channel, a new
// one-channel image of the luminance for luma (on the GPU for large regions: mask_luma.comp, the
// same numbers as the CPU). ch -1: no channel (the mask reads 0).
struct MaskPlane {
    ImagePtr img;
    int ch = -1;
};
MaskPlane maskPlane(const ImagePtr& m, const std::string& setting, bool allowGpu = true);
// A matte's channel can also come from the picture going through the node instead of from a mask
// input: the setting "in:mask.a" is channel mask.a (or "in:luminance", ...) of the main input (#245).
inline bool matteFromStream(const std::string& setting) { return setting.rfind("in:", 0) == 0; }
// The matte over R by its setting: from the main input's channels, else from input `matteInput`. No
// image when there is neither.
MaskPlane nodeMatte(const RenderArgs& a, Node* self, int matteInput, const std::string& setting, const Box& R);
// The mask knob's value on a node ("auto" when unset).
inline std::string maskSetting(const Node* n) { return n->params.str("mask_channel", "auto"); }

// Mix/mask: blend `out` back towards `src` by (1 - mix * mask) per pixel for
// the channels in `affected`. Mask input is optional.
struct MaskMix {
    double mix = 1.0;
    ImagePtr mask;     // may be null
    int maskCh = -1;
    bool invert = false;
    bool fringe = false;  // the classic fringe: only the mask's soft edge (4 m (1 - m))

    static MaskMix setup(RenderArgs& a, Node* self, int maskInput);
    bool active() const { return mix < 1.0 || mask; }
    float weight(int x, int y) const {
        float m = 1.0f;
        if (mask) {
            m = mask->at(x, y, maskCh);
            if (invert) m = 1.0f - m;
            if (fringe) m = 4.0f * m * (1.0f - m);
        }
        return (float)mix * m;
    }
};

// Copy matching channels from src into out for the full region (used as the
// starting point for nodes that modify only some channels).
inline void copyChannels(const Image& src, Image& out) { out.copyFrom(src); }

inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }

// Box-filter `src` down to render scale `s` (s = 1/2, 1/4, ...). Pixel (x, y)
// of the result averages the full-res pixels [x/s, (x+1)/s) x [y/s, (y+1)/s).
std::shared_ptr<Image> downsample(const Image& src, double s);

// out[idx] = the sum of w * a gaussian blur of `src` (classic sizes sx, sy: full width at half
// maximum) on the channels idx (indices into out's channels; src's are matched by name), over
// out.bounds, black outside src. Blurs bigger than `quality` px run on box-reduced copies (like
// Blur's quality knob). For glows: several blurs of one source at once.
struct BlurTerm {
    double sx = 0, sy = 0, w = 1;
};
void blurSum(const Image& src, Image& out, const std::vector<BlurTerm>& terms, const std::vector<int>& idx, double quality = 15);
// A gaussian as wide as high on the picture as shown.
inline BlurTerm roundBlur(double size, double par, double w = 1) { return {size / par, size, w}; }

// A spatial parameter (in full-resolution pixels) at the engine's render scale.
inline double atScale(Engine& e, double v) { return v * e.scale(); }

// Pattern expansion for image sequences: "####" or "%04d".
std::string expandFramePattern(const std::string& pattern, int frame);

// Whether a file exists and when it was written, remembered for a moment: a
// render asks about the same file many times, and on a network share every
// question is a round trip. forgetFileStats() drops what was remembered (reload).
struct FileStat {
    bool exists = false;
    long long mtime = 0;
};
FileStat fileStat(const std::string& path);
void forgetFileStats();

// First and last frame on disk of a sequence pattern ("####" / "%04d", path
// already resolved). False when the path isn't a pattern or no frame exists.
bool sequenceRange(const std::string& pattern, int& first, int& last);

// "shot.1001.exr" -> "shot.####.exr" when other frames of the same sequence
// exist next to it (what a file browser pick of one frame means). Otherwise
// the path is returned unchanged.
std::string sequencePatternFor(const std::string& file);
// The same pattern from the name alone, without looking at the disk ("" when the name has no
// frame number), and the frame number itself (INT_MIN when none).
std::string framePatternOf(const std::string& file);
int frameNumberOf(const std::string& file);

// Read nodes: set "first"/"last" from the frames found on disk, as is standard
// when a file is picked. Returns true when a range was found and set.
bool updateReadRange(Node* n);

// The frames a node's output covers, from the Read nodes upstream (shifted by
// time nodes); nothing for nodes that aren't fed by a sequence.
std::optional<std::pair<double, double>> nodeFrameRange(Node* n);


// The matte an edge node works from (matte_channel, matte_invert): the matte input's channel, a channel of
// the main input ("in:..."), or with neither the main input's alpha. ch -1: no such channel.
struct EdgeMatte {
    ImagePtr img;
    int ch = -1;
    bool invert = false;
    static EdgeMatte of(const RenderArgs& a, Node* self, int matteInput, const Box& R);
    float at(int x, int y) const { return invert ? 1.0f - img->at(x, y, ch) : img->at(x, y, ch); }
};

// One of a node's named mattes ("garbage", "core", "holdout") over R, 0..1: knobs <name>_channel ("auto":
// the input's alpha, else its red; a channel; "in:<channel>": the main input's own) and <name>_invert.
// Empty when there is no such matte.
std::vector<float> namedMatte(const RenderArgs& a, Node* self, int matteInput, const std::string& name, const Box& R);

// A keyer's garbage and core (holdout) mattes (#164) over a region. apply(): the core forces the matte
// to 1, the garbage takes it to 0 (garbage wins).
struct HoldMattes {
    std::vector<float> g, c;
    Box R;
    static HoldMattes of(const RenderArgs& a, Node* self, int garbage, int core, const Box& R) {
        return {namedMatte(a, self, garbage, "garbage", R), namedMatte(a, self, core, "core", R), R};
    }
    bool any() const { return !g.empty() || !c.empty(); }
    float apply(float al, int x, int y) const {
        const size_t i = (size_t)(y - R.y1) * R.width() + (x - R.x1);
        if (!c.empty()) al = std::max(al, std::clamp(c[i], 0.0f, 1.0f));
        if (!g.empty()) al *= 1.0f - std::clamp(g[i], 0.0f, 1.0f);
        return al;
    }
};


}  // namespace strata
