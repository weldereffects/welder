#include "Schema.h"
#include "nodes/Masked.h"
#include "nodes/NoiseLib.h"
#include "Studio.h"

#include <atomic>
#include <algorithm>
#include <map>

#include "nodes/Rife.h"

namespace strata::ui {

namespace {

KnobDef F(const char* n, const char* l, double def, double lo, double hi, const char* tip = "") {
    return {n, l, Knob::Float, def, lo, hi, {}, tip};
}
KnobDef I(const char* n, const char* l, int def, double lo, double hi) { return {n, l, Knob::Int, def, lo, hi, {}, ""}; }
KnobDef B(const char* n, const char* l, bool def, const char* tip = "") { return {n, l, Knob::Bool, def, 0, 1, {}, tip}; }
KnobDef C(const char* n, const char* l, const char* def, std::vector<std::string> opts) {
    return {n, l, Knob::Choice, def, 0, 1, std::move(opts), ""};
}
KnobDef S(const char* n, const char* l, const char* def) { return {n, l, Knob::String, def, 0, 1, {}, ""}; }
KnobDef Grad(const char* n, const char* l) {
    return {n, l, Knob::Gradient, json::array({json::array({0, 0, 0, 0, 1}), json::array({1, 1, 1, 1, 1})}), 0, 1, {}, ""};
}
KnobDef GradDef(const char* n, const char* l, const char* stops) {
    return {n, l, Knob::Gradient, json::parse(stops), 0, 1, {}, ""};
}
KnobDef Txt(const char* n, const char* l, const char* tip) { return {n, l, Knob::Text, "", 0, 1, {}, tip}; }
KnobDef File(const char* n, const char* l) { return {n, l, Knob::File, "", 0, 1, {}, ""}; }
KnobDef XY(const char* n, const char* l, json def, double lo, double hi) { return {n, l, Knob::XY, def, lo, hi, {}, ""}; }
KnobDef XYZ(const char* n, const char* l, json def, double lo, double hi) { return {n, l, Knob::XYZ, def, lo, hi, {}, ""}; }
KnobDef Col(const char* n, const char* l, double v, double lo = 0, double hi = 4) {
    return {n, l, Knob::Color, json::array({v, v, v, v}), lo, hi, {}, ""};
}
KnobDef Col4(const char* n, const char* l, json v) { return {n, l, Knob::Color, v, 0, 1, {}, ""}; }
KnobDef Pick(const char* n, const char* l, json v, const char* tip) {
    KnobDef d{n, l, Knob::Color, v, 0, 1, {}, tip};
    d.pickInput = true;
    return d;
}
KnobDef Ch(const char* n, const char* l, const char* def) { return {n, l, Knob::Channels, def, 0, 1, {}, ""}; }
KnobDef J(const char* n, const char* l, json def, const char* tip) { return {n, l, Knob::Json, def, 0, 1, {}, tip}; }
KnobDef Div(const char* l) { return {"", l, Knob::Divider, nullptr, 0, 1, {}, ""}; }
KnobDef CS(const char* n, const char* l, const char* def, std::vector<std::string> extra = {}) {
    return {n, l, Knob::ColorSpace, def, 0, 1, std::move(extra), ""};
}
KnobDef Ocio(const char* n, const char* l, Knob t) { return {n, l, t, "", 0, 1, {}, ""}; }

constexpr int kImageGenMinSize = 256;

KnobDef When(KnobDef k, const char* cond) {
    k.when = cond;
    return k;
}
// layout modifiers (the classic panels)
KnobDef OnTab(KnobDef k, const char* tab) {
    k.tab = tab;
    return k;
}
KnobDef Same(KnobDef k, bool hideLabel = false) {
    k.sameLine = true;
    k.hideLabel = hideLabel;
    return k;
}
[[maybe_unused]] KnobDef NoLabel(KnobDef k) {
    k.hideLabel = true;
    return k;
}
[[maybe_unused]] KnobDef Comps(KnobDef k, std::vector<std::string> c) {
    k.comps = std::move(c);
    return k;
}
KnobDef Split(KnobDef k) {
    k.splittable = true;
    k.logSlider = true;
    return k;
}
KnobDef Log(KnobDef k) {
    k.logSlider = true;
    return k;
}
KnobDef Field(KnobDef k, float width = 70) {  // no slider, no keyframe button
    k.noSlider = true;
    k.noAnim = true;
    k.width = width;
    return k;
}
KnobDef Half(KnobDef k) {
    k.half = true;
    return k;
}
KnobDef PickXY(KnobDef k, const char* button = "") {
    k.pickXY = true;
    k.button = button;
    return k;
}
KnobDef Width(KnobDef k, float w) {
    k.width = w;
    return k;
}
KnobDef EnableIf(KnobDef k, const char* cond) {
    k.enableWhen = cond;
    return k;
}
KnobDef Tip(KnobDef k, const char* tip) {
    k.tip = tip;
    return k;
}
KnobDef Fmt(const char* n, const char* l) { return {n, l, Knob::Format, nullptr, 1, 16384, {}, ""}; }
KnobDef Par(const char* tip = "How many times wider than high a pixel is shown. 0: the project's. Picking a format sets it.") {
    return Tip(Field(F("pixel_aspect", "pixel aspect", 0, 0, 4), 70), tip);
}
KnobDef Btn(const char* action, const char* label, const char* tip = "") {
    KnobDef k{action, label, Knob::Button, nullptr, 0, 1, {}, tip};
    return k;
}
KnobDef InfoRow(const char* info, const char* label) {
    KnobDef k{"", label, Knob::Info, nullptr, 0, 1, {}, ""};
    k.info = info;
    return k;
}

// FlowRetime and RIFE share timing, shutter and resampling; the motion knobs differ.
std::vector<KnobDef> retimeKnobs(bool rife) {
    std::vector<KnobDef> k = {
        Ch("channels", "channels", "all"),
        C("method", "method", "motion", {"motion", "blend", "frame"}),
        C("timing", "timing", "output speed", {"output speed", "input speed", "frame"}),
        When(F("speed", "output speed", 0.5, -4, 4, "Below 1 slows the clip down (0.5 = half speed); negative plays it backwards."),
             "timing=output speed"),
        When(F("input_speed", "input speed", 0.5, 0, 4, "Speed keyed against input frames."), "timing=input speed"),
        When(F("frame", "frame", 1, 0, 10000, "The input frame shown at each output frame (animate it)."), "timing=frame"),
    };
    k.push_back(Div(rife ? "RIFE" : "Motion estimation"));
    if (rife) {
        std::vector<std::string> models = rife::models();
        std::string def = rife::defaultModel();
        if (models.empty()) models = {"(no models found)"};
        k.push_back(When(C("model", "model", def.c_str(), models), "method=motion"));
        k.push_back(When(C("resolution", "resolution", "auto", {"auto", "full", "half", "quarter"}), "method=motion"));
        k.push_back(When(B("use_gpu", "use GPU if available", true), "method=motion"));
    } else {
        k.push_back(When(F("vector_detail", "vector detail", 0.2, 0.05, 1,
                           "Resolution of the motion vectors relative to the image. Higher finds finer motion, slower."),
                         "method=motion"));
        k.push_back(When(F("smoothness", "smoothness", 0.5, 0, 1,
                           "High: smoother vectors, misses small detail. Low: follows detail, can be noisy."),
                         "method=motion"));
        k.push_back(When(B("flicker", "flicker compensation", false), "method=motion"));
    }
    k.push_back(When(C("filter", "resampling", "bilinear", {"bilinear", "cubic"}), "method=motion"));
    k.push_back(Div("Shutter"));
    k.push_back(I("shutter_samples", "shutter samples", 1, 1, 32));
    k.push_back(F("shutter_time", "shutter time", 0, 0, 2, "Motion blur, in output frames (0.5 = 180 degrees)."));
    k.push_back(B("auto_shutter", "automatic shutter time", false));
    if (!rife) {
        k.push_back(Div("Luminance weights"));
        k.push_back(When(F("weight_red", "weight red", 0.3, 0, 1), "method=motion"));
        k.push_back(When(F("weight_green", "weight green", 0.6, 0, 1), "method=motion"));
        k.push_back(When(F("weight_blue", "weight blue", 0.1, 0, 1), "method=motion"));
    }
    return k;
}

std::vector<KnobDef> maskKnobs() {
    // the classic bottom rows: mask [channel] invert, (un)premult by [channel] invert, mix
    return {Div(""), Width(S("mask_channel", "mask", "auto"), 110), Same(B("invert_mask", "invert", false)),
            Same(B("fringe", "fringe", false)), F("mix", "mix", 1.0, 0, 1)};
}
// colour nodes also have "(un)premult by"
std::vector<KnobDef> colorMask(std::vector<KnobDef> k) {
    k.push_back(Div(""));
    k.push_back(Width(C("unpremult", "(un)premult by", "none", {"none", "A"}), 110));
    k.push_back(Same(B("invert_unpremult", "invert", false)));
    k.push_back(Width(S("mask_channel", "mask", "auto"), 110));
    k.push_back(Same(B("invert_mask", "invert", false)));
    k.push_back(Same(B("fringe", "fringe", false)));
    k.push_back(F("mix", "mix", 1.0, 0, 1));
    return k;
}

// a node's own matte: its channel (the input's, or one of the picture's) and invert
std::vector<KnobDef> matteRow(const char* prefix, const char* label, const char* def) {
    const std::string p = prefix;
    KnobDef c = Width(S("", label, def), 110), i = Same(B("", "invert", false));
    c.name = p + "_channel";
    i.name = p + "_invert";
    return {c, i};
}
std::vector<KnobDef> withHolds(std::vector<KnobDef> k) {
    k.push_back(Div("mattes"));
    for (auto [n, l] : {std::pair{"garbage", "garbage"}, {"core", "core"}})
        for (KnobDef& d : matteRow(n, l, "auto")) k.push_back(d);
    return k;
}

std::vector<KnobDef> withMask(std::vector<KnobDef> k) {
    auto m = maskKnobs();
    k.insert(k.end(), m.begin(), m.end());
    return k;
}

std::vector<KnobDef> ccRange(const std::string& pre) {
    auto k = [&](const char* n) { return pre.empty() ? std::string(n) : pre + "." + n; };
    std::vector<KnobDef> r;
    r.push_back(Div(pre.empty() ? "master" : pre.c_str()));
    for (auto [n, def, hi] : std::vector<std::tuple<const char*, double, double>>{
             {"saturation", 1, 4}, {"contrast", 1, 4}, {"gamma", 1, 4}, {"gain", 1, 4}, {"offset", 0, 1}}) {
        KnobDef d = Col(n, n, def, n == std::string("offset") ? -1 : 0, hi);
        d.name = k(n);
        r.push_back(d);
    }
    return r;
}

const std::vector<std::string> kMergeOps = {  // alphabetical, as the menu shows them (#232)
    "atop", "average", "conjoint-over", "copy", "difference", "disjoint-over", "divide", "from", "geometric",
    "hard-light", "hypot", "in", "mask", "max", "min", "minus", "multiply", "out", "over", "overlay", "plus",
    "screen", "stencil", "under", "xor"};

std::vector<NodeDef> build() {
    std::vector<NodeDef> d;
    // ---------------------------------------------------------------- Image
    d.push_back({"Read", "Image",
                 {File("file", "File"),
                  InfoRow("read_format", "Format"),
                  File("proxy", "Proxy"),
                  InfoRow("proxy_format", "Proxy Format"),
                  Field(I("first", "Frame Range", 1, -100000, 100000), 64),
                  Same(Width(C("before", "", "hold", {"hold", "loop", "bounce", "black", "error"}), 74), true),
                  Same(Field(I("last", "", 1, -100000, 100000), 64), true),
                  Same(Width(C("after", "", "hold", {"hold", "loop", "bounce", "black", "error"}), 74), true),
                  Width(C("frame_mode", "Frame", "expression", {"expression", "start at", "offset"}), 110),
                  Same(Tip(Width(S("frame", "", ""), 0), "expression: the file frame for each frame (empty = the same frame); "
                                                         "start at: the frame the clip starts at; offset: frames to shift by"), true),
                  Field(I("origfirst", "Original Range", 1, -100000, 100000), 64),
                  Same(Field(I("origlast", "", 1, -100000, 100000), 64), true),
                  Width(C("missing_frames", "Missing Frames", "error", {"error", "black", "checkerboard", "nearest frame"}), 130),
                  Same(Btn("read_reload", "reload", "read the files again"), true),
                  Width(CS("colorspace", "Input Transform", "default", {"default", "working"}), 200),
                  Same(B("premultiplied", "Premultiplied", false)),
                  Same(B("raw", "Raw Data", false)),
                  Same(B("auto_alpha", "Auto Alpha", false)),
                  Tip(Field(F("pixel_aspect", "Pixel Aspect", 0, 0, 4), 70),
                      "How many times wider than high a pixel is shown (2 for 2:1 anamorphic). 0: as the file says, which is 1 for\n"
                      "files that don't."),
                  OnTab(InfoRow("metadata", ""), "Metadata")},
                 ""});
    d.push_back({"BlenderRead", "Image", {},
                 "Reads a Blender multilayer EXR as a group: the render, and inside it every light pass put back together into the "
                 "same picture, ready to be graded pass by pass."});
    d.push_back({"Write", "Image",
                 {Ch("channels", "channels", "all"), File("file", "file"),
                  Width(C("file_type", "file type", "exr", {"exr", "dpx", "tiff", "png", "jpeg", "targa", "bmp", "hdr", "mov", "mxf", "mkv", "avi", "mp4"}), 90),
                  Width(CS("colorspace", "Output Transform", "default", {"default", "working"}), 200),
                  Same(B("raw", "raw data", false)),
                  Div("@ext Options"),
                  When(B("deep", "deep", false,
                         "Writes the input's deep samples (DeepRead, DeepMerge, SceneRender ...) as a deep scanline EXR: "
                         "the data window is the input's bbox, depths are always float, compression none, rle or zips "
                         "(the others write zips). A flat input goes as one sample a pixel at its depth.Z."), "@ext=exr"),
                  When(Width(C("datatype", "datatype", "half", {"half", "float"}), 90), "@ext=exr"),
                  When(Width(C("compression", "compression", "zip", {"none", "rle", "zips", "zip", "piz", "pxr24", "b44", "b44a", "dwaa", "dwab"}), 90), "@ext=exr"),
                  When(F("dwa_level", "dw compression level", 45, 0, 200), "@ext=exr & deep=false"),
                  When(Width(C("data_window", "data window", "format", {"format", "bbox"}), 90), "@ext=exr & deep=false"),
                  When(Tip(Width(C("metadata", "metadata", "all", {"all", "timecode only"}), 110),
                           "all: the input's metadata goes into the EXR header (exr/<name> as <name>; not the input/... "
                           "facts about the file read). timecode only: just the timecode and frame rate"), "@ext=exr & deep=false"),
                  When(Width(C("bit_depth", "datatype", "default", {"default", "8", "10", "12", "16", "32 float"}), 90), "@ext=dpx|tif|tiff|png"),
                  When(Width(C("tiff_compression", "compression", "zip", {"none", "lzw", "zip", "packbits"}), 90), "@ext=tif|tiff"),
                  When(Width(C("codec", "codec", "prores 422 hq", {"prores 4444", "prores 4444 xq", "prores 422 hq", "prores 422",
                    "prores 422 lt", "prores 422 proxy", "dnxhr 444", "dnxhr hqx", "dnxhr hq", "dnxhr sq", "dnxhr lb",
                    "mjpeg", "mpeg4", "ffv1", "png", "h.264", "h.265"}), 160), "@ext=mov|mxf|mkv|avi|mp4"),
                  When(Tip(Width(C("encoder", "encoder", "auto", {"auto", "nvenc", "amf", "media foundation", "vulkan"}), 140),
                           "H.264 / H.265 use the GPU's own encoder. auto: the first that works here - NVIDIA NVENC, "
                           "AMD AMF, then (Windows) Media Foundation, which also covers Intel, then Vulkan Video"),
                       "@ext=mov|mkv|mp4 & codec=h.264|h.265"),
                  When(Tip(Width(C("rate_control", "rate control", "quality", {"quality", "bitrate"}), 90),
                           "quality: constant quality, the size follows the picture; bitrate: an average rate (for delivery specs)"),
                       "@ext=mov|mkv|mp4 & codec=h.264|h.265"),
                  When(Tip(I("quality", "quality", 90, 1, 100), "mjpeg / mpeg4 / h.264 / h.265: higher is better and bigger "
                         "(h.264 / h.265: 90 is about QP 18, visually clean)"),
                       "@ext=mov|mxf|mkv|avi|mp4 & rate_control=quality"),
                  When(F("bitrate", "bitrate (Mbit/s)", 20, 1, 200), "@ext=mov|mkv|mp4 & codec=h.264|h.265 & rate_control=bitrate"),
                  When(Width(C("h264_profile", "profile", "high", {"high", "main", "baseline"}), 90), "@ext=mov|mkv|mp4 & codec=h.264"),
                  When(Tip(Width(C("h265_profile", "profile", "main", {"main", "main 10"}), 90),
                           "main 10: 10-bit, less banding in gradients (NVENC, AMF and Vulkan; not Media Foundation)"),
                       "@ext=mov|mkv|mp4 & codec=h.265 & hdr=off"),
                  When(Tip(Width(C("hdr", "HDR", "off", {"off", "hdr10 (pq)", "hlg"}), 110),
                           "An HDR movie for TVs and media players: 10-bit, Rec.2020, tagged PQ (HDR10) or HLG. With Output "
                           "Transform on default Welder encodes the picture; pick another one, or raw data after an "
                           "OCIODisplay set to a Rec.2100 display, to send in pixels that are PQ / HLG already. "
                           "Not with Media Foundation (8-bit only)"),
                       "@ext=mov|mkv|mp4 & codec=h.265"),
                  When(F("hdr_white", "white (nits)", 203, 50, 1000, "How bright 1.0 is shown. 203 is the usual reference white for HDR; "
                         "values over 1 go brighter"), "@ext=mov|mkv|mp4 & codec=h.265 & hdr=hdr10 (pq)|hlg"),
                  When(F("hdr_peak", "peak (nits)", 1000, 100, 10000, "Brighter than this clips; also written into the file as the "
                         "mastering display's peak. HLG is always 1000"), "@ext=mov|mkv|mp4 & codec=h.265 & hdr=hdr10 (pq)"),
                  When(Tip(Width(C("encoder_speed", "speed", "balanced", {"quality", "balanced", "fast"}), 90),
                           "the encoder's preset: slower presets look better at the same size"),
                       "@ext=mov|mkv|mp4 & codec=h.264|h.265"),
                  When(Tip(I("keyframes", "keyframe every", 0, 0, 600), "frames from one keyframe to the next; 0: about two seconds. "
                         "Smaller scrubs faster in editors, larger is smaller"), "@ext=mov|mkv|mp4 & codec=h.264|h.265"),
                  Div(""),
                  B("use_limit", "limit to range", false),
                  Same(EnableIf(Field(I("first", "", 1, -100000, 100000), 64), "use_limit=true"), true),
                  Same(EnableIf(Field(I("last", "", 100, -100000, 100000), 64), "use_limit=true"), true),
                  Btn("write_render", "Render", "Render this Write over the project range (or its limit)")},
                 "Writes its input: EXR, DPX, TIFF, PNG, JPEG, TGA, BMP, HDR image sequences (#### or %04d in the name), or a movie (.mov .mp4 .mkv .avi .mxf; H.264 / H.265 through the GPU's encoder). A new Write's file starts as the saved comp's name. Render with Render > Render All Writes."});
    // ---------------------------------------------------------------- Value (numbers that drive exposed knobs)
    d.push_back({"Value", "Value", {InfoRow("signal", "signal"), F("value", "value", 0, 0, 1, "Any number (type past the slider's range); animate it like any knob")},
                 "A number for exposed knobs (right-click a knob > Expose as input)."});
    d.push_back({"Time", "Value",
                 {InfoRow("signal", "signal"), C("unit", "unit", "frame", {"frame", "seconds"}), F("speed", "speed", 1, -4, 4), F("offset", "offset", 0, -100, 100)},
                 "The current frame (or seconds) x speed + offset: feed it to Math sine for a wave."});
    d.push_back({"Math", "Value",
                 {InfoRow("signal", "signal"), C("operation", "operation", "add",
                    {"add", "subtract", "multiply", "divide", "multiply add", "power", "logarithm", "square root", "inverse square root",
                     "absolute", "exponent", "minimum", "maximum", "less than", "greater than", "sign", "compare", "smooth minimum",
                     "smooth maximum", "round", "floor", "ceil", "truncate", "fraction", "truncated modulo", "floored modulo", "wrap",
                     "snap", "ping-pong", "sine", "cosine", "tangent", "arcsine", "arccosine", "arctangent", "arctan2", "to radians",
                     "to degrees"}),
                  F("a", "A", 0.5, -10, 10, "Used when nothing is connected to input A"),
                  When(F("b", "B", 0.5, -10, 10), "operation=add|subtract|multiply|divide|multiply add|power|logarithm|minimum|maximum|less than|greater than|compare|smooth minimum|smooth maximum|truncated modulo|floored modulo|wrap|snap|ping-pong|arctan2"),
                  When(F("c", "C", 0, -10, 10, "multiply add: added; compare: tolerance; wrap: the low end; smooth min / max: distance"),
                       "operation=multiply add|compare|smooth minimum|smooth maximum|wrap"),
                  B("clamp", "clamp result to 0 - 1", false)},
                 "Math on values, like Blender's Math node (angles in radians)."});
    d.push_back({"MapRange", "Value",
                 {InfoRow("signal", "signal"), F("value", "value", 0.5, 0, 1, "Used when nothing is connected"), F("from_min", "from min", 0, -10, 10),
                  F("from_max", "from max", 1, -10, 10), F("to_min", "to min", 0, -10, 10), F("to_max", "to max", 1, -10, 10),
                  C("interpolation", "interpolation", "linear", {"linear", "stepped", "smoothstep", "smootherstep"}),
                  When(F("steps", "steps", 4, 1, 32), "interpolation=stepped"), B("clamp", "clamp", true)},
                 "Remaps a value from one range to another: e.g. from 0 - 1 (black - white) to 2 - 4."});
    d.push_back({"CombineXYZ", "Value", {InfoRow("signal", "signal"), F("x", "X", 0, -10, 10), F("y", "Y", 0, -10, 10), F("z", "Z", 0, -10, 10)},
                 "A value per component, for an exposed XY / XYZ knob (translate, center ...)."});
    d.push_back({"Sample", "Value",
                 {InfoRow("signal", "signal"), C("mode", "mode", "point", {"point", "area", "whole frame"}),
                  When(PickXY(XY("position", "position", "$center", 0, 4096)), "mode=point|area"),
                  When(F("radius", "radius", 8, 0.5, 500), "mode=area"),
                  C("channel", "channel", "luminance", {"luminance", "r", "g", "b", "a"})},
                 "Turns an image into a value: at a point (a noise moves under it), averaged over an area, or over the whole "
                 "frame (footage brightness / flicker). An image plugged straight into an exposed knob reads luminance at the centre."});
    // EmberGen-style modulators: an X, Y and Z signal at once, in seconds of the project's fps
    {
        auto xyz = [](const char* n, const char* l, double v, double lo, double hi, const char* tip) {
            KnobDef k = Comps(XYZ(n, l, json::array({v, v, v}), lo, hi), {"X", "Y", "Z"});
            k.tip = tip;
            return k;
        };
        const std::vector<std::string> waves = {"sine", "triangle", "square", "sawtooth", "inverse sawtooth", "noise"};
        d.push_back({"Oscillator", "Value",
                     {InfoRow("signal", "signal"), Div("Main"), C("waveform_x", "waveform X", "sine", waves),
                      C("waveform_y", "waveform Y", "sine", waves), C("waveform_z", "waveform Z", "sine", waves),
                      xyz("base", "base (%)", 0, -100, 100, "The middle of the swing, in percent (100 = 1)"),
                      xyz("frequency", "frequency (Hz)", 1, 0, 10, "Cycles per second"),
                      xyz("phase", "phase (deg)", 0, -180, 180, "Where in the cycle it starts"),
                      xyz("amount", "amount (%)", 100, 0, 200, "How far it swings either side of base (100% = 1)"),
                      F("attenuation", "attenuation (%)", 100, 0, 100, "Scales every amount at once"),
                      When(I("seed", "seed", 0, 0, 100), "waveform_x=noise")},
                     "A modulator (like EmberGen's): base + amount x a sine / triangle / square / saw / noise wave, for X, Y and "
                     "Z. Expose a knob (right-click > Expose as input) and connect it; a whole XY / XYZ knob takes X, Y, Z."});
        d.push_back({"Audio", "Value",
                     {InfoRow("signal", "signal"), File("file", "file"),
                      Tip(I("start", "start frame", 1, -100000, 100000), "The frame the sound starts on"),
                      F("gain", "gain (dB)", 0, -60, 24, "How loud it plays"),
                      B("play", "play with the timeline", true, "It gets a lane under the timeline, and is heard while the viewer plays forwards"),
                      B("mute", "mute", false, "Silent; its output goes on"),
                      Div("Output"),
                      Tip(C("measure", "measure", "volume", {"volume", "bass", "mids", "highs", "bass / mids / highs"}),
                          "What the node gives out: how loud the sound is at each frame, all of it or one band (bass: below 250 Hz, highs: "
                          "above 4 kHz). bass / mids / highs: all three, as X, Y and Z"),
                      B("normalize", "loudest is 1", true, "1 at the sound's loudest moment, however quiet the file. Off: its real level (1: full scale), with the gain"),
                      F("amount", "amount", 1, 0, 10, "Times this"),
                      F("smooth", "smooth (frames)", 1, 1, 30, "Averaged over this many frames"),
                      F("fall", "fall (frames)", 0, 0, 60, "How long it takes to drop after a peak. 0: at once")},
                     "A sound file (WAV, FLAC, MP3) on the timeline whose loudness drives other knobs: expose a knob (right-click > "
                     "Expose as input) and connect this to it. A MapRange between them sets how far the knob moves."});
        const std::vector<std::string> modes = {"normal", "reverse", "ping-pong"};
        d.push_back({"Cycle", "Value",
                     {InfoRow("signal", "signal"), Div("Main"), C("mode_x", "mode X", "normal", modes),
                      C("mode_y", "mode Y", "normal", modes), C("mode_z", "mode Z", "normal", modes),
                      xyz("frequency", "frequency (Hz)", 1, 0, 10, "Ramps per second"),
                      xyz("phase", "phase (deg)", 180, -180, 360, "Where in the ramp it starts")},
                     "A modulator ramping 0 -> 1 over and over (reverse: 1 -> 0, ping-pong: there and back), for X, Y and Z."});
        d.push_back({"Combine", "Value",
                     {InfoRow("signal", "signal"), Div("Main"),
                      C("mode", "mode", "add", {"add", "subtract", "multiply", "divide", "minimum", "maximum", "average", "mix"}),
                      When(F("mix", "mix (%)", 50, 0, 100, "0% = signal A, 100% = signal B"), "mode=mix")},
                     "Combines two signals (modulators, values) component by component."});
    }
    d.push_back({"Constant", "Image", {Fmt("format", "format"), Par(), Col4("color", "color", json::array({0, 0, 0, 0}))}, ""});
    d.push_back({"ColorBars", "Image", {Fmt("format", "format"), Par(), F("barintensity", "bar intensity", 0.75, 0, 1)},
                 "SMPTE colour bars."});
    d.push_back({"ColorWheel", "Image",
                 {Fmt("format", "format"), Par(), F("rotate", "rotate", 0, -180, 180), F("value", "value", 1, 0, 2), F("gamma", "saturation gamma", 1, 0.1, 4)},
                 "Every hue around a circle, saturated at the rim."});
    d.push_back({"CurveTool", "Image",
                 {C("operation", "operation", "Avg Intensities", {"Avg Intensities", "Auto Crop", "Exposure Difference", "Max Luma Pixel"}),
                  {"ROI", "region of interest", Knob::Box, "$box", 0, 4096, {}, ""}, F("autocrop_threshold", "auto crop threshold", 0, 0, 1),
                  B("use_range", "frame range", false), Same(EnableIf(Field(I("first", "", 1, -100000, 100000), 64), "use_range=true"), true),
                  Same(EnableIf(Field(I("last", "", 100, -100000, 100000), 64), "use_range=true"), true),
                  Btn("curvetool_go", "Go!", "Analyse every frame (again to stop); the results land in the curves below"),
                  OnTab(Col("intensitydata", "intensity", 0), "Results"), OnTab({"autocropdata", "auto crop", Knob::Box, json::array({0, 0, 0, 0}), 0, 4096, {}, ""}, "Results"),
                  OnTab(Col("exposure", "exposure difference (stops)", 0, -4, 4), "Results"),
                  OnTab(XY("maxlumapixdata", "brightest pixel", json::array({0, 0}), 0, 4096), "Results"),
                  OnTab(XYZ("maxlumapixvalue", "its value", json::array({0, 0, 0}), 0, 4), "Results"),
                  OnTab(XY("minlumapixdata", "darkest pixel", json::array({0, 0}), 0, 4096), "Results"),
                  OnTab(XYZ("minlumapixvalue", "its value", json::array({0, 0, 0}), 0, 4), "Results")},
                 "Analyses its input over a frame range (press Go!): average intensity (flicker), the auto-crop box, the exposure "
                 "difference to the first frame, the brightest and darkest pixel. Link other knobs to the curves it makes."});
    d.push_back({"Text", "Draw",
                 withMask({Txt("message", "message", "[frame], [date], [time], [value Node.knob] and [metadata key] (the input's metadata) are filled in"), File("font", "font"),
                           F("size", "size", 100, 1, 1000), F("tracking", "tracking", 0, -0.5, 1), F("leading", "leading", 0, -1, 2),
                           Width(C("xjustify", "justify", "left", {"left", "center", "right"}), 90),
                           Same(Width(C("yjustify", "", "top", {"top", "center", "bottom", "baseline"}), 90), true),
                           {"box", "box", Knob::Box, "$margin", 0, 4096, {}, "The text wraps inside it"}, B("wrap", "wrap lines", true),
                           Col4("color", "color", json::array({1, 1, 1, 1})), F("opacity", "opacity", 1, 0, 1),
                           Div("Transform"), XY("translate", "translate", json::array({0, 0}), -1000, 1000), F("rotate", "rotate", 0, -180, 180),
                           XY("scale", "scale", json::array({1, 1}), 0.1, 10), PickXY(XY("center", "center", "$center", 0, 4096)),
                           Div("Outline"), F("outline", "outline width", 0, 0, 50, "Pixels around the letters (0: none)"),
                           Col4("outline_color", "outline color", json::array({0, 0, 0, 1})),
                           Div("Drop shadow"), B("shadow", "drop shadow", false), XY("shadow_offset", "offset", json::array({6, -6}), -100, 100),
                           F("shadow_softness", "softness", 4, 0, 100), Col4("shadow_color", "shadow color", json::array({0, 0, 0, 0.6})),
                           Div("Box"), B("box_bg", "box behind the text", false), F("box_margin", "margin", 12, 0, 200),
                           Col4("box_color", "box color", json::array({0, 0, 0, 0.5})),
                           Div("Output"), C("operation", "operation", "over", {"over", "under", "plus", "screen", "multiply", "replace"}),
                           B("text_only", "text only (no background)", false, "Just the text, outline, shadow and box on transparent black, for compositing later")}),
                 "Text over the background input (any TrueType font, Arial by default), with an outline, a drop shadow and a box behind it."});
    d.push_back({"Markup", "Draw",
                 {F("opacity", "opacity", 1, 0, 1)},
                 "Review notes over the picture: paint strokes, boxes, circles and text, drawn in the viewer while its panel is "
                 "open. Every item's colour, size and position can be changed afterwards. Save image writes what the node shows "
                 "at full, half or quarter resolution."});
    d.push_back({"Rectangle", "Draw",
                 withMask({{"area", "area", Knob::Box, "$inner", 0, 4096, {}, ""}, F("softness", "softness", 0, 0, 200),
                           Col4("color", "color", json::array({1, 1, 1, 1})), B("invert", "invert", false),
                           C("operation", "operation", "over", {"over", "plus", "replace"}), Fmt("format", "format (no input)"), Par()}),
                 "A (soft-edged) rectangle over the background input."});
    d.push_back({"Grid", "Draw",
                 withMask({XY("number", "lines (x, y)", json::array({10, 10}), 1, 200), F("size", "thickness", 1, 0, 50),
                           XY("translate", "translate", json::array({0, 0}), -1000, 1000), Col4("color", "color", json::array({1, 1, 1, 1})),
                           C("operation", "operation", "over", {"over", "plus", "replace"})}),
                 "A grid of lines over the background input."});
    d.push_back({"Flare", "Draw",
                 withMask({PickXY(XY("position", "position", "$center", 0, 4096)), XYZ("radius", "radius (core, halo, ring)", json::array({20, 150, 300}), 0, 2000),
                           F("ring_width", "ring width", 20, 1, 500), F("brightness", "brightness", 1, 0, 10),
                           Col4("color", "color", json::array({1, 0.85, 0.6, 1})), Col4("ring_color", "ring color", json::array({0.3, 0.5, 1, 1}))}),
                 "A lens flare (core, halo and ring) added over the background."});
    d.push_back({"Sparkles", "Draw",
                 withMask({PickXY(XY("position", "position", "$center", 0, 4096)), I("rays", "rays", 4, 1, 32), F("size", "size", 100, 1, 2000),
                           F("ray_width", "ray width", 1.5, 0.2, 20), F("rotation", "rotation", 0, -180, 180), F("glow", "glow", 0.3, 0, 2),
                           F("brightness", "brightness", 1, 0, 10), Col4("color", "color", json::array({1, 1, 1, 1}))}),
                 "A star-shaped sparkle added over the background."});
    d.push_back({"Glint", "Draw",
                 withMask({F("tolerance", "highlights above", 0.9, 0, 4), I("no_of_rays", "rays", 4, 1, 16), F("length", "length", 30, 1, 500),
                           F("odd_ray_length", "odd ray length", 1, 0, 2), F("rotation", "rotation", 0, -180, 180), I("steps", "steps", 12, 2, 64),
                           F("gain", "gain", 1, 0, 10)}),
                 "Star streaks from the image's highlights."});
    d.push_back({"Grain", "Draw",
                 withMask({Comps(XYZ("size", "size", json::array({3.3, 3.5, 6}), 0.3, 50), {"R", "G", "B"}),
                           Comps(XYZ("irregularity", "irregularity", json::array({0.6, 0.6, 0.6}), 0, 1), {"R", "G", "B"}),
                           Comps(XYZ("intensity", "intensity", json::array({0.1, 0.1, 0.18}), 0, 1), {"R", "G", "B"}),
                           F("black", "black", 0, 0, 1), F("minimum", "minimum", 0, 0, 1), I("seed", "seed", 134, 0, 10000),
                           B("static", "static (the same every frame)", false)}),
                 "Synthetic film grain per channel, strongest in the mid tones."});
    d.push_back({"ScannedGrain", "Draw",
                 withMask({Comps(XYZ("amount", "amount", json::array({1, 1, 1}), 0, 4), {"R", "G", "B"}), F("response", "follow brightness", 0.5, 0, 1)}),
                 "Adds real grain from a scanned grain plate (connect it to the grain input; its average is removed)."});
    d.push_back({"Dither", "Draw", {Ch("channels", "channels", "rgb"), F("amount", "amount", 1.0 / 255, 0, 0.05), I("seed", "seed", 0, 0, 1000),
                                    B("static", "static", false)},
                 "A little noise to break banding before writing 8 / 10 bit files."});
    d.push_back({"MarkerRemoval", "Draw", {Ch("channels", "channels", "rgba"), {"area", "area", Knob::Box, "$small", 0, 4096, {}, "The marker"}},
                 "Paints out what's inside the rectangle (a tracking marker) from the pixels around it."});

    {
        KnobDef thumb = F("thumb_frame", "thumbnail frame", 1, -100000, 100000, "The frame of the input shown on the slate");
        thumb.def = "$first";
        KnobDef bg = File("background", "slate art");
        bg.def = studio::str("slate", "background");
        bg.tip = "The slate's background (logo, bars...), read raw; a plain stand-in when there's none. "
                 "The default comes from studio.json.";
        KnobDef font = File("font", "font");
        font.def = "C:/Windows/Fonts/arial.ttf";
        d.push_back({"Slate", "Image",
                     {OnTab(Txt("notes", "Notes", "The notes line (wraps)"), "Slate Text"), OnTab(S("mattes", "Mattes", "N/A"), "Slate Text"),
                      OnTab(XY("image_location", "image location", json::array({-1450, 64}), -4000, 4000), "Slate Image"),
                      OnTab(F("image_scale", "image scale", 0.37, 0, 1), "Slate Image"), OnTab(thumb, "Slate Image"),
                      OnTab(Btn("slate_thumb_here", "Use the current frame", "Hold the thumbnail on the frame you're looking at"), "Slate Image"),
                      OnTab(S("vendor", "Vendor", studio::str("slate", "vendor").c_str()), "Variables"), OnTab(S("show", "Show Name", studio::str("slate", "show").c_str()), "Variables"),
                      OnTab(S("artist", "Artist", studio::str("slate", "artist").c_str()), "Variables"), OnTab(Div("automatic (empty = automatic)"), "Variables"),
                      OnTab(InfoRow("slate_auto", ""), "Variables"), OnTab(S("filename", "filename", ""), "Variables"),
                      OnTab(S("version", "version", ""), "Variables"), OnTab(S("length", "length", ""), "Variables"),
                      OnTab(Tip(B("count_slate", "count the slate frame", true), "length: frames + 1, as the gizmo counts"), "Variables"),
                      OnTab(S("date", "date", ""), "Variables"),
                      OnTab(bg, "Look"), OnTab(font, "Look"), OnTab(F("font_size", "font size", 36, 1, 100), "Look"),
                      OnTab(F("kerning", "kerning", 0.08, -0.2, 0.5), "Look"), OnTab(F("text_value", "text colour", 0.6, 0, 1), "Look"),
                      OnTab(F("tag_darker", "labels darker by", 0.35, 0, 1), "Look")},
                     "A delivery slate over a held frame of the shot (laid out like a studio slate-generator gizmo): the slate art, the "
                     "script's name and version, the length, vendor, notes, mattes, artist and date, and a thumbnail, fitted to "
                     "the input's resolution."});
    }
    d.push_back({"CheckerBoard", "Image",
                 {F("size", "box size", 64, 1, 512), Col4("color0", "color 0", json::array({0.1, 0.1, 0.1, 1})),
                  Col4("color1", "color 1", json::array({0.5, 0.5, 0.5, 1})), Fmt("format", "format"), Par()},
                 ""});
    d.push_back({"Radial", "Image",
                 {XY("center", "center", "$center", 0, 4096), F("radius", "radius", 270, 0, 4096),
                  F("softness", "softness", 1, 0, 1), Col4("color", "color", json::array({1, 1, 1, 1})),
                  Fmt("format", "format"), Par()},
                 ""});
    // ---------------------------------------------------------------- Creative
    {
        std::vector<std::string> types;
        for (auto& t : noise::types()) types.push_back(t.name);
        d.push_back({"Noise", "Image",
                     {C("type", "type", "perlin", types), I("seed", "seed", 0, 0, 1000),
                      Div("Fractal"), F("octaves", "octaves", 4, 1, 12), F("lacunarity", "lacunarity", 2, 1.1, 4),
                      F("gain", "gain (roughness)", 0.5, 0, 1), B("nyquist", "limit to resolution", true),
                      F("distortion", "distortion", 0, 0, 4, "domain warp, in noise sizes"),
                      F("distortion_scale", "distortion scale", 1, 0.05, 8),
                      When(F("jitter", "jitter", 1, 0, 1), "type=cells f1|cells f2|cell edges|voronoi|crackle|dents|dots|bubbles|puffy|bumpy"),
                      When(C("metric", "distance", "euclidean", {"euclidean", "manhattan", "chebyshev"}),
                           "type=cells f1|cells f2|cell edges|voronoi|crackle|dents|bubbles|puffy|bumpy"),
                      When(F("sharpness", "sharpness", 8, 1, 32), "type=electro|blistered|crackle"),
                      When(F("waves", "waves", 1, 0.1, 16), "type=wavy|plasma"),
                      When(F("density", "density", 0.5, 0, 1), "type=dots"),
                      Div("Transform"), F("size", "size", 350, 1, 2000, "feature size in pixels"),
                      XY("scale", "relative scale", json::array({1, 1}), 0.05, 8), F("rotate", "rotate", 0, -180, 180),
                      XY("translate", "translate", json::array({0, 0}), -2000, 2000), XY("center", "center", "$center", 0, 4096),
                      Div("Animation"), F("zoffset", "evolution", 0, -10, 10, "moves through the noise's third dimension"),
                      F("speed", "evolution speed", 0, -0.5, 0.5, "evolution per frame"),
                      XY("drift", "drift (px / frame)", json::array({0, 0}), -50, 50),
                      I("loop", "loop (frames)", 0, 0, 1000),
                      Div("Output"), F("low", "low clip", 0, -1, 1), F("high", "high clip", 1, 0, 2), B("clip", "clamp", true),
                      F("brightness", "brightness", 0, -1, 1), F("contrast", "contrast", 1, 0, 4), F("gamma", "gamma", 1, 0.1, 4),
                      B("invert", "invert", false), C("color_mode", "colour", "grey", {"grey", "rgb"}),
                      Col4("color0", "low colour", json::array({0, 0, 0, 1})), Col4("color1", "high colour", json::array({1, 1, 1, 1})),
                      Tip(C("alpha", "alpha", "luminance", {"luminance", "1", "noise", "colour", "0"}), "luminance: the alpha is how bright the noise is (the colours as they come out); noise: the raw noise, with the colours premultiplied by it; colour: from color0 / color1's alpha"), F("mix", "mix", 1, 0, 1),
                      Fmt("format", "format"), Par()},
                     "Procedural noise: perlin, value, turbulence, ridged, gas, wavy, electro, plasma, cells, crackle, dents, dots, bubbles ... "
                     "Fractal, distortable, animated (evolution, drift) and loopable (loop: frames per cycle, with a speed)."});
    }
    d.push_back({"Ramp", "Image",
                 {XY("p0", "point 0", json::array({0, 540}), 0, 4096), XY("p1", "point 1", json::array({1920, 540}), 0, 4096),
                  Col4("color0", "colour at point 0", json::array({0, 0, 0, 0})), Col4("color", "colour at point 1", json::array({1, 1, 1, 1})),
                  C("type", "type", "linear", {"linear", "smooth0", "smooth1", "smooth"}),
                  C("shape", "shape", "linear", {"linear", "radial", "angular", "diamond"}),
                  C("repeat", "repeat", "none", {"none", "repeat", "mirror"}), Fmt("format", "format"), Par()},
                 "A ramp from point 0 to point 1: linear, radial, angular or diamond, optionally repeating."});
    d.push_back({"GradientMap", "Color",
                 {Grad("gradient", "gradient"), C("source", "source", "luminance", {"luminance", "R", "G", "B", "A", "max"}),
                  F("cycles", "cycles", 1, 0, 16), F("offset", "offset", 0, -1, 1, "animate it to cycle the colours"),
                  C("repeat", "repeat", "clamp", {"clamp", "repeat", "mirror"}),
                  C("interpolation", "interpolation", "linear", {"linear", "smooth", "constant"}),
                  C("alpha", "alpha", "keep", {"keep", "gradient"}), B("unpremult", "unpremult", true), F("mix", "mix", 1, 0, 1)},
                 "Maps luminance (or a channel) through a colour gradient. Cycles + repeat + an animated offset make colour cycling."});
    d.push_back({"HueShift", "Color",
                 {F("hue_rotation", "hue rotation", 0, -180, 180), F("saturation", "saturation", 1, 0, 4),
                  F("brightness", "brightness", 1, 0, 4), F("mix", "mix", 1, 0, 1)},
                 "Rotates hue around the grey axis, keeping luminance."});
    d.push_back({"WarpStabilize", "Transform",
                 {Btn("stabilize_analyse", "Analyse", "Measure the camera's motion through the input's frame range (click again to stop)"),
                  InfoRow("stabilize", ""),
                  C("result", "result", "smooth motion", {"smooth motion", "no motion"}),
                  When(F("smoothness", "smoothness (frames)", 20, 0.5, 200, "How much of the camera's motion is kept: more frames, smoother"),
                       "result=smooth motion"),
                  When(F("reference_frame", "lock to frame", 1, -10000, 100000), "result=no motion"),
                  C("method", "method", "position, scale, rotation", {"position", "position, scale, rotation"}),
                  C("framing", "framing", "stabilize, crop, auto-scale", {"stabilize only", "stabilize, crop, auto-scale"}),
                  F("max_scale", "maximum scale", 1.5, 1, 4), F("additional_scale", "additional scale", 1, 0.5, 2),
                  I("features", "features", 400, 30, 3000),
                  C("filter", "filter", "cubic", {"impulse", "cubic", "keys", "simon", "rifman", "mitchell", "parzen", "notch", "lanczos4", "lanczos6", "sinc4", "bilinear"}),
                  B("black_outside", "black outside", true)},
                 "Steadies a shot: Analyse measures the camera's motion (features tracked, objects moving on their own ignored), "
                 "then it's smoothed or removed, zoomed in just enough that no edge shows."});
    d.push_back({"Twirl", "Transform",
                 {XY("center", "center", "$center", 0, 4096), F("radius", "radius", 300, 0, 2000), F("angle", "angle", 180, -1080, 1080),
                  C("edges", "edges", "mirror", {"black", "clamp", "mirror", "repeat"}), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"})},
                 "Swirls the image around a centre, strongest in the middle."});
    d.push_back({"Kaleidoscope", "Transform",
                 {XY("center", "center", "$center", 0, 4096), I("segments", "segments", 6, 1, 64), B("mirror", "mirror", true),
                  F("angle", "source angle", 0, -180, 180), XY("source_center", "source center", "$center", 0, 4096),
                  F("rotate", "rotate", 0, -180, 180), F("zoom", "zoom", 1, 0.05, 8), C("edges", "edges", "mirror", {"black", "clamp", "mirror", "repeat"}), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"})},
                 "Folds the image into mirrored wedges around a centre."});
    d.push_back({"Polar", "Transform",
                 {C("mode", "mode", "rect to polar", {"rect to polar", "polar to rect"}), XY("center", "center", "$center", 0, 4096),
                  F("radius", "radius", 0, 0, 4096, "0 = half the height"), F("rotate", "rotate", 0, -180, 180),
                  C("edges", "edges", "mirror", {"black", "clamp", "mirror", "repeat"}), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"})},
                 "Wraps the image into a disc (rect to polar), or unwraps a disc into a strip."});
    d.push_back({"Mirror", "Transform",
                 {C("mode", "mode", "flop", {"flop", "flip", "both", "left to right", "right to left", "bottom to top", "top to bottom", "quad"}),
                  XY("center", "axis", "$center", 0, 4096), C("edges", "edges", "black", {"black", "clamp", "mirror", "repeat"}), C("filter", "filter", "impulse", {"impulse", "bilinear", "cubic"})},
                 "Flips (vertical), flops (horizontal), or mirrors one half (or quarter) onto the rest."});
    d.push_back({"IDistort", "Transform",
                 {S("uv", "uv channels", "R,G"), XY("uv_scale", "uv scale", json::array({1, 1}), -10, 10),
                  C("edges", "edges", "black", {"black", "clamp", "mirror", "repeat"}), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"})},
                 "Moves each pixel by a vector (in pixels) from the uv input's channels, or the image's own."});
    d.push_back({"Displace", "Transform",
                 {C("mode", "mode", "luminance", {"luminance", "xy", "gradient"}), XY("amount", "amount (px)", json::array({20, 20}), -500, 500),
                  F("midpoint", "midpoint", 0.5, 0, 1), When(S("x_channel", "x channel", "R"), "mode=xy"),
                  When(S("y_channel", "y channel", "G"), "mode=xy"), C("edges", "edges", "black", {"black", "clamp", "mirror", "repeat"}), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"})},
                 "Moves pixels by a map: its luminance, two channels (xy), or along its gradient (glass / refraction). Feed it a Noise."});
    d.push_back({"ChromaticAberration", "Transform",
                 {XY("center", "center", "$center", 0, 4096), F("amount", "amount (px at the corners)", 6, -100, 100),
                  F("green", "green", 0, -1, 1), C("edges", "edges", "black", {"black", "clamp", "mirror", "repeat"}), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"})},
                 "Separates red and blue radially, more towards the corners."});
    d.push_back({"CADGrain", "Filter",
                 {Tip(C("output", "output", "comp", {"comp", "grain", "normalized grain", "replace mask", "check"}),
                      "comp: regrained. grain: the grain added. normalized grain: the plate's grain with its brightness response "
                      "taken out. replace mask: where new grain is used. check: |result - plate| x10, black where the comp is "
                      "the plate (shows a bad degrain or analysis)."),
                  F("amount", "amount", 1, 0, 2, "Strength of the grain"),
                  Tip(XYZ("multiply", "per channel", json::array({1, 1, 1}), 0, 2), "Strength per channel (r, g, b)"),
                  Tip(B("adapt", "adapt to comp brightness", true),
                      "The grain follows the comp's brightness the way the plate's grain follows the plate's. Off: the plate's "
                      "grain as it is, wherever the plate's grain is used."),
                  F("mix", "mix", 1, 0, 1),
                  Div("analysis"),
                  Tip(S("analysis_frames", "analysis frames", ""),
                      "Frames to measure the grain on, e.g. 1001-1100x10 (steadier). Empty: the current frame."),
                  F("edge_threshold", "edge threshold", 0.15, 0.01, 1,
                    "Pixels where the degrained plate changes more than this (relative) are left out of the analysis: "
                    "a degrain takes detail there too"),
                  I("sample_step", "sample every", 2, 1, 8),
                  Div("new grain"),
                  Tip(S("mask_channel", "mask channel", "auto"), "The mask input's channel: where the plate's own grain must not be used"),
                  Same(B("invert_mask", "invert", false)),
                  Tip(B("replace_changed", "also where the comp changed", false),
                      "New grain wherever the comp differs from the degrained plate (removed objects, moved elements)."),
                  When(F("change_threshold", "change threshold", 0.05, 0.005, 0.5, "How different (relative) counts as changed"),
                       "replace_changed=true"),
                  F("cell_size", "cell size", 48, 8, 256, "Size (px) of the patches new grain is made of"),
                  I("seed", "seed", 0, 0, 1000)},
                 "Regrains a degrained comp with the plate's own grain (after DasGrain). Inputs: comp (the degrained comp), "
                 "plate (the original, grainy plate), degrain (the plate after the degrain the comp was made from), mask "
                 "(optional: where new grain is made from the plate's, e.g. over a removed object). The grain is measured "
                 "against brightness on the plate, then applied to the comp at the comp's brightness."});
    d.push_back({"Denoise", "Filter",
                 {Tip(Ch("channels", "channels", "rgb"), "The channels it cleans. A layer's red, green and blue are cleaned as one picture, every other channel on its\n"
                                                         "own with the noise measured there. all: every layer in the pipe, each taking its own time"),
                  C("output", "output", "denoised", {"denoised", "noise"}), F("amount", "amount", 1, 0, 1),
                  Div("spatial"), F("luma", "luma", 1, 0, 4, "Strength on brightness detail (x the measured noise)"),
                  F("chroma", "chroma", 1.5, 0, 6, "Strength on colour noise (usually the worst part)"),
                  F("spatial_size", "search size (px)", 4, 0, 12, "How far it looks for similar patches: larger is smoother and slower"),
                  F("detail", "keep detail", 0.2, 0, 1, "Gives back part of the finest texture"),
                  F("low_frequency", "low frequency", 1, 0, 3,
                    "Strength on large, blotchy noise (often in the blue channel), cleaned at 1/2, 1/4 and 1/8 size; 0 cleans at full size only"),
                  Tip(I("scales", "scales", 3, 0, 5), "How many smaller sizes are cleaned: each one reaches noise twice as large"),
                  Div("temporal"), I("temporal_frames", "frames each side", 2, 0, 4),
                  F("temporal", "temporal strength", 1, 0.05, 4, "How different a neighbouring frame may be and still be averaged in"),
                  B("motion_compensated", "motion compensated", true), When(F("vector_detail", "vector detail", 0.25, 0.05, 1), "motion_compensated=true"),
                  Div("noise level"), C("noise_level", "noise level", "auto", {"auto", "sample box", "manual"}),
                  When(KnobDef{"sample_box", "sample box", Knob::Box, json::array({0, 0, 0, 0}), 0, 4096, {},
                               "Drag a box over a flat, featureless area (sky, a wall): the noise is measured there"}, "noise_level=sample box"),
                  When(F("noise_luma", "luma noise", 0.02, 0, 0.5), "noise_level=manual"),
                  When(F("noise_chroma", "chroma noise", 0.02, 0, 0.5), "noise_level=manual"),
                  Div("detail sizes (how much noise to remove)"), F("fine", "fine", 1, 0, 2), F("medium", "medium", 1, 0, 2),
                  F("coarse", "coarse", 1, 0, 2, "Coarse, blotchy noise; lower keeps more of it (and more texture)"),
                  Div("sharpen"), F("sharpen", "sharpen", 0, 0, 3), F("sharpen_size", "size", 1.5, 0.3, 20)},
                 "Noise reduction: neighbouring frames lined up with optical flow and averaged where they match, then "
                 "similar patches averaged in the frame, at several sizes so blotchy low-frequency noise goes too. The noise level is measured from the image (or from a sample box you drag over a flat area). "
                 "Fine / medium / coarse set how much noise of each size is removed; sharpen restores crispness. Output noise: what it "
                 "removed (a clean plate for CADGrain's degrain input, or a grain sample)."});
    d.push_back({"MotionVectors", "Time",
                 {F("vector_detail", "vector detail", 0.3, 0.05, 1, "Resolution of the flow (1 = every pixel; lower is faster and smoother)"),
                  F("smoothness", "smoothness", 0.5, 0, 1), Tip(B("flicker", "flicker / lighting changes", false), "Match on gradients, not brightness: for flickering or changing light"),
                  Tip(C("directions", "directions", "auto", {"auto", "both", "forward", "backward"}),
                      "Which vectors to solve (each direction is a full optical flow).\nauto: only backward when everything it feeds "
                      "reads only backward (FlowBreath's vectors), else both")},
                 "Motion vectors from optical flow, in the standard channels: forward.u / .v (where each pixel goes on the next frame) and "
                 "backward.u / .v (the previous frame), in pixels per frame. For VectorBlur, IDistort, FlowMap (advect) or export in an EXR."});
    d.push_back({"FlowField", "Draw",
                 {C("base", "flow", "noise", {"none", "noise", "direction", "vortex", "image contours", "image slope"}),
                  When(F("size", "size", 300, 5, 4000, "Size of the swirls (px)"), "base=noise"), When(I("detail", "detail", 3, 1, 8), "base=noise"),
                  When(F("evolution", "evolution", 0.02, 0, 1, "How fast the swirls change, per frame"), "base=noise"),
                  When(I("seed", "seed", 0, 0, 1000), "base=noise"),
                  When(F("angle", "angle", 0, -360, 360), "base=direction"),
                  When(XY("center", "center", "$center", 0, 4096), "base=vortex"), When(F("swirl", "swirl", 1, -1, 1), "base=vortex"),
                  When(F("pull", "pull (in +, out -)", 0, -1, 1), "base=vortex"), When(F("core", "core radius", 40, 1, 2000), "base=vortex"),
                  When(F("smoothing", "smoothing (px)", 12, 0, 500, "Blur the guide input first"), "base=image contours|image slope"),
                  Div("paint"), Btn("flow_paint_clear", "Clear strokes"), InfoRow("flowpaint", ""),
                  F("brush_size", "brush size", 60, 2, 2000), F("brush_strength", "brush strength", 1, 0.05, 2),
                  When(Tip(B("spread", "spread strokes over the frame", true), "With flow: none, fill everywhere between the strokes"), "base=none"),
                  Div("output"), F("speed", "speed (px / frame)", 4, 0, 200, "forward.u / .v at full strength"),
                  C("view", "view", "RG flowmap", {"RG flowmap", "direction colours"}),
                  Tip(B("flip_g", "flip green", false), "For engines whose flowmaps have y pointing down (most game engines, UV space)")},
                 "Makes a flow map: swirls, a direction, a vortex, along an image's contours, or painted (open the panel and drag in the viewer). "
                 "Out: an RG flowmap in rgba (0.5 = still) and forward.u / .v. Feed it to FlowMap, or write it out for Houdini / a game engine."});
    d.push_back({"FlowMap", "Transform",
                 {C("mode", "mode", "loop", {"loop", "advect"}),
                  When(F("cycle", "cycle (frames)", 40, 2, 1000, "How far each copy travels before it fades out: longer = more travel, more stretch"), "mode=loop"),
                  When(F("phase_noise", "phase noise", 0.6, 0, 1, "Each area fades at its own time, so the loop doesn't pulse"), "mode=loop"),
                  When(F("noise_size", "noise size", 150, 5, 4000), "mode=loop"), When(I("seed", "seed", 0, 0, 1000), "mode=loop"),
                  When(F("time_offset", "time offset", 0, -10000, 10000), "mode=loop"),
                  When(F("start", "start frame", 1, -100000, 100000, "The src frame that is carried along"), "mode=advect"),
                  Div("flow"), C("flow_channels", "flow from", "auto", {"auto", "forward.u / .v", "RG flowmap", "angle"}),
                  When(F("angle", "angle", 0, -360, 360, "The direction it flows (0 = right, 90 = up): no flow input needed"), "flow_channels=angle"),
                  When(F("rotate", "rotate flow", 0, -180, 180, "Turns the flow input's direction everywhere by this many degrees"), "flow_channels=auto|forward.u / .v|RG flowmap"),
                  F("speed", "speed", 1, -10, 10, "Multiplies the flow"), F("rg_speed", "px / frame", 4, 0, 200, "How fast it flows: at the angle, or at full strength of an RG flowmap"),
                  B("flip_g", "flip green (RG flowmap)", false),
                  Div("sampling"), C("edges", "edges", "clamp", {"clamp", "repeat", "mirror", "black"}), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"})},
                 "Moves src along a flow map. loop: two copies half a cycle apart, each pushed along the flow and cross-faded as it stretches "
                 "- an endless flow (water, lava, clouds). advect: carries the start frame along the flow frame by frame (follow a plate's "
                 "motion with MotionVectors). The flow input: forward.u / .v (FlowField, MotionVectors, CG) or an RG flowmap image."});
    d.push_back({"DepthMix", "Merge",
                 {S("channel", "depth / matte channel", "depth.Z"),
                  C("depth_math", "it holds", "1/z", {"1/z", "z", "0 near - 1 far", "1 near - 0 far"}),
                  Tip(B("auto_range", "near / far from the frame", true), "The nearest and farthest 2% of the frame set the range"),
                  EnableIf(F("near", "near", 1, 0, 1000), "auto_range=false"), EnableIf(F("far", "far", 100, 0, 10000), "auto_range=false"),
                  Div("strength"), F("amount_near", "near", 0.15, 0, 1, "How much of A up close (the actor: keep it low to stay grounded)"),
                  F("amount_far", "far", 1, 0, 1, "How much of A in the distance"),
                  F("curve", "curve", 1, 0.1, 5, "Above 1: A stays gentle further back, then rises"),
                  B("empty_is_far", "nothing there counts as far", true), F("soften", "soften (px)", 0, 0, 50),
                  C("output", "view", "result", {"result", "weight"}), F("mix", "mix", 1, 0, 1)},
                 "Mixes A (an effect) over B (the plate) by depth: strong in the background, gentle on the actor. Depth from the depth "
                 "input, else B or A: SceneRender's depth.Z (geometry from the CameraTracker), an EXR's depth, a depth map. A matte "
                 "works too (channel A, '1 near - 0 far': a person matte keeps the effect off the person)."});
    d.push_back({"SurfaceLock", "Transform",
                 {[] {
                      KnobDef k = F("reference", "reference frame", 1, -100000, 100000,
                                    "The frame the effect is designed on: there it is untouched, elsewhere it follows the plate");
                      k.def = "$first";
                      return k;
                  }(),
                  C("evolve", "effect", "animated", {"animated", "hold reference"}),
                  Tip(C("output", "output", "effect", {"effect", "ST map", "stabilise ST map"}),
                      "effect: the effect input, stuck to the plate.\nST map: the warp itself (R, G = where each pixel was on the reference "
                      "frame, over width / height). Feed it to STMap to warp anything the same way, or write it out once and reuse it.\n"
                      "stabilise ST map: the inverse (where each pixel of the reference frame is now). Through STMap it holds the plate "
                      "still on the reference frame: paint, roto or comp there, then an STMap with the \"ST map\" output puts the work "
                      "back on the moving plate."),
                  When(Tip(B("stmap_layers", "ST map layers", false),
                           "Also put both ST maps in the stream as layers: stmap.u / .v (as the \"ST map\" output) and\n"
                           "stabilise.u / .v (as \"stabilise ST map\"). An STMap downstream picks one in its uv channels menu:\n"
                           "stabilise the plate, paint or clone on it, then put the work back, all from this one SurfaceLock."),
                       "output=effect"),
                  Div("vectors"), C("flow_channels", "vectors from", "auto", {"auto", "forward.u / .v", "RG flowmap"}),
                  F("speed", "speed", 1, -10, 10, "Multiplies the vectors"), F("rg_speed", "RG flowmap speed (px / frame)", 4, 0, 200),
                  B("flip_g", "flip green (RG flowmap)", false),
                  Div("sampling"), C("edges", "edges", "clamp", {"clamp", "repeat", "mirror", "black"}), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"})},
                 "Sticks an effect to the plate's surfaces: design it on the reference frame (a pattern, paint, a noise) and it moves "
                 "with what it covers as the camera moves, before and after that frame. Vectors: MotionVectors on the plate "
                 "(forward.u / .v), or vectors written to an EXR earlier and read back (much faster on long shots). 'animated' keeps the effect's "
                 "own animation; 'hold reference' carries the reference frame's. This is the smart vector workflow: paint a fix on one frame, "
                 "carry it through the shot."});
    d.push_back({"MorphDissolve", "Merge",
                 {C("timing", "timing", "frames", {"frames", "mix"}), When(F("start", "start frame", 1, -10000, 100000), "timing=frames"),
                  When(F("length", "length (frames)", 10, 1, 1000), "timing=frames"), When(B("ease", "ease in / out", true), "timing=frames"),
                  When(C("sources", "sources", "live", {"live", "hold ends"}), "timing=frames"),
                  When(F("mix", "mix", 0.5, 0, 1, "Animate it from 0 (A) to 1 (B)"), "timing=mix"),
                  F("dissolve_bias", "dissolve bias", 0, -1, 1, "Colour change earlier (-) or later (+) than the shape change"),
                  Tip(B("align", "align framing first", true), "Match position, rotation and scale between the clips first (tracked features), then morph what is left: needed when the framing differs a lot"),
                  F("vector_detail", "vector detail", 0.25, 0.05, 1), F("smoothness", "smoothness", 0.6, 0, 1),
                  C("filter", "filter", "cubic", {"bilinear", "cubic"})},
                 "A transition that morphs A into B: both warp towards each other along the optical flow as they dissolve. "
                 "Hold ends: morphs between the frames either side of a jump cut (a morph cut)."});
    // ---------------------------------------------------------------- Stylize    // ---------------------------------------------------------------- Stylize
    d.push_back({"Distort", "Stylize",
                 {F("amount", "amount", 20, -200, 200, "How far pixels move (px per unit of brightness change)"),
                  F("smoothness", "smoothness", 10, 0, 100, "Blur of the brightness before its slope is taken (px)"),
                  C("direction", "push", "gradient", {"gradient", "angle"}), When(F("angle", "angle", 0, -180, 180), "direction=angle"),
                  C("source", "from", "luminance", {"luminance", "R", "G", "B", "A"}), C("edges", "edges", "mirror", {"black", "clamp", "mirror", "repeat"}), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"}), F("mix", "mix", 1, 0, 1)},
                 "Pushes pixels along the slope of the image's own brightness (or the map input's): a liquid, refracted look."});
    d.push_back({"DistortRGB", "Stylize",
                 {XYZ("amount", "amount (r g b)", json::array({25, 0, -25}), -200, 200),
                  XYZ("rotate", "direction (r g b)", json::array({0, 0, 0}), -180, 180),
                  F("smoothness", "smoothness", 10, 0, 100), C("source", "from", "luminance", {"luminance", "R", "G", "B", "A"}), C("edges", "edges", "mirror", {"black", "clamp", "mirror", "repeat"}), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"}),
                  F("mix", "mix", 1, 0, 1)},
                 "Distort with a different strength and direction per channel: the colours split apart along the image's contours."});
    d.push_back({"ChromaWarp", "Stylize",
                 {C("mode", "mode", "gradient", {"gradient", "radial"}), F("amount", "amount", 20, -200, 200),
                  F("shift", "shift", 0, -1, 1, "Moves the whole spectrum one way"), I("samples", "samples", 12, 2, 64),
                  When(F("smoothness", "smoothness", 8, 0, 100), "mode=gradient"), When(XY("center", "center", "$center", 0, 4096), "mode=radial"),
                  C("source", "from", "luminance", {"luminance", "R", "G", "B", "A"}), C("edges", "edges", "mirror", {"black", "clamp", "mirror", "repeat"}), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"}), F("mix", "mix", 1, 0, 1)},
                 "A warp spread across the spectrum: edges break into rainbow fringes (along the brightness slope, or out from a centre)."});
    d.push_back({"Emboss", "Stylize",
                 {C("mode", "mode", "grey", {"grey", "colour"}), F("height", "height", 4, 0, 50), F("softness", "softness", 1.5, 0, 30),
                  F("light_angle", "light angle", 135, -180, 180), F("elevation", "light elevation", 45, 1, 89),
                  F("brightness", "contrast", 1, 0, 4), C("source", "from", "luminance", {"luminance", "R", "G", "B", "A"}), F("mix", "mix", 1, 0, 1)},
                 "Relief lit from one side: grey like a metal stamp, or shading the image's own colours. Input 2 (height) can drive it."});
    d.push_back({"Glass", "Stylize",
                 {F("refraction", "refraction", 15, -200, 200, "How far the image bends through the bumps (px)"),
                  F("height", "bump height", 6, 0, 50), F("softness", "softness", 6, 0, 60),
                  F("light_angle", "light angle", 135, -180, 180), F("elevation", "light elevation", 50, 1, 89),
                  F("shininess", "shininess", 30, 1, 200), F("highlights", "highlights", 0.8, 0, 4), F("shadows", "shadows", 0.4, 0, 1),
                  Col("highlight_color", "highlight colour", 1), Col("tint", "tint", 1), C("source", "from", "luminance", {"luminance", "R", "G", "B", "A"}),
                  C("edges", "edges", "mirror", {"black", "clamp", "mirror", "repeat"}), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"}), F("mix", "mix", 1, 0, 1)},
                 "Embossed glass: the image seen through bumpy glass (its own brightness, or the height input), with lit highlights."});
    d.push_back({"EdgeDetect", "Stylize",
                 {C("detect", "detect on", "luminance", {"luminance", "colour"}), F("gain", "gain", 4, 0, 50), F("softness", "softness", 1, 0, 20),
                  F("threshold", "threshold", 0.05, 0, 1), F("threshold_softness", "threshold softness", 0.05, 0.001, 1),
                  Col("color", "colour", 1), C("combine", "combine", "edges only", {"edges only", "add", "darken", "multiply"}),
                  B("invert", "invert", false), F("mix", "mix", 1, 0, 1)},
                 "Edges (Sobel) as lines: on black (alpha too), added as glowing lines, or darkening the image like ink."});
    d.push_back({"Vignette", "Stylize",
                 {XY("center", "center", "$center", 0, 4096), F("size", "size", 1, 0.05, 4), F("inner", "inner", 0.45, 0, 2),
                  F("outer", "outer", 1.25, 0, 4), F("roundness", "roundness", 2, 1, 16, "2: oval; higher: a rounded rectangle"),
                  B("fit_to_frame", "oval like the frame", true), Col("color", "colour", 0), F("amount", "amount", 1, 0, 1),
                  B("affect_alpha", "fade alpha too", false)},
                 "Darkens (or tints) towards the edges, from inner to outer (in half-frames from the centre)."});
    d.push_back({"InfiniteZoom", "Stylize",
                 {XY("center", "center", "$center", 0, 4096), F("zoom_factor", "zoom per copy", 2, 1.05, 10),
                  F("speed", "speed", 0.02, -1, 1, "Copies zoomed through per frame (negative: zoom out)"), F("offset", "offset", 0, -10, 10),
                  F("frame_size", "copy size", 1, 0.1, 2), F("rotate", "rotate per copy", 0, -180, 180),
                  C("shape", "shape", "frame", {"frame", "round"}), F("blend", "blend", 0.15, 0, 0.9), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"})},
                 "The image nested inside itself, copy within copy, zooming endlessly (loops every 1 / speed frames)."});
    d.push_back({"Repeat", "Stylize",
                 {XY("center", "center", "$center", 0, 4096), XY("scale", "tile size", json::array({0.33, 0.33}), 0.01, 4),
                  F("rotate", "rotate", 0, -180, 180), XY("offset", "offset (px)", json::array({0, 0}), -4096, 4096),
                  F("brick", "brick offset", 0, -1, 1, "Every other row shifted by this many tiles"), F("spacing", "spacing (px)", 0, 0, 500),
                  C("mirror", "mirror", "none", {"none", "x", "y", "both"}), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"})},
                 "The image tiled: scaled, rotated, mirrored every other tile, in bricks, with gaps."});
    d.push_back({"Puddle", "Stylize",
                 {C("mode", "mode", "centre", {"centre", "rain"}), XY("center", "center", "$center", 0, 4096),
                  F("size", "size (px)", 0, 0, 8000, "The puddle's radius: the ripples stay inside it (0: no edge, over the whole image)"),
                  F("feather", "feather (px)", 0, 0, 4000, "How far in from the edge the ripples fade out"),
                  F("aspect", "aspect", 1, 0.05, 20, "Height / width: below 1 for a puddle seen at an angle (the rings flatten too)"),
                  F("rotate", "rotate", 0, -180, 180),
                  F("wavelength", "wavelength", 40, 2, 500), F("amplitude", "amplitude", 6, -100, 100), F("speed", "speed (px / frame)", 4, -50, 50),
                  F("decay", "decay distance", 600, 10, 10000), F("shading", "shading", 0.3, 0, 2),
                  When(I("drops", "drops", 6, 1, 64), "mode=rain"), When(F("drop_life", "drop life (frames)", 60, 2, 1000), "mode=rain"),
                  When(I("seed", "seed", 0, 0, 1000), "mode=rain"), C("edges", "edges", "mirror", {"black", "clamp", "mirror", "repeat"}), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"})},
                 "Water ripples over the image: rings spreading from a centre, or raindrops landing all over."});
    d.push_back({"Plasma", "Stylize",
                 {GradDef("gradient", "colours", "[[0,0.02,0.02,0.15,1],[0.25,0.25,0.02,0.45,1],[0.5,0.9,0.15,0.35,1],[0.72,1,0.6,0.1,1],[0.88,1,0.95,0.6,1]]"),
                  F("size", "size", 300, 5, 4000), F("speed", "speed", 0.05, -2, 2), I("complexity", "complexity", 4, 1, 12),
                  F("cycles", "colour cycles", 1, 0, 16), F("offset", "colour offset", 0, -1, 1), I("seed", "seed", 0, 0, 1000),
                  F("time_offset", "time offset", 0, -100, 100), XY("center", "center", "$center", 0, 4096), Div("output"), C("combine", "over the input", "replace", {"replace", "over", "add", "screen", "multiply"}), F("opacity", "opacity", 1, 0, 1)},
                 "Moving sine-wave plasma through a colour gradient (a looping colour cycle: animate the colour offset)."});
    d.push_back({"ChromaSpiral", "Stylize",
                 {XY("center", "center", "$center", 0, 4096), F("arms", "arms", 3, -24, 24), F("twist", "twist", 1.5, -20, 20),
                  F("size", "size", 200, 1, 4000), F("speed", "speed", 0.02, -1, 1), F("offset", "offset", 0, -1, 1),
                  F("frequency", "frequency", 1, 0.05, 20), F("saturation", "saturation", 1, 0, 1), F("brightness", "brightness", 1, 0, 4),
                  F("bands", "bands", 0, 0, 1, "0: a smooth rainbow; 1: hard colour bands"), Div("output"), C("combine", "over the input", "replace", {"replace", "over", "add", "screen", "multiply"}), F("opacity", "opacity", 1, 0, 1)},
                 "Rainbow spiral arms turning around a centre."});
    d.push_back({"Flux", "Stylize",
                 {GradDef("gradient", "colours", "[[0,0.0,0.03,0.06,1],[0.3,0.0,0.25,0.35,1],[0.55,0.1,0.75,0.85,1],[0.75,0.85,1,1,1],[0.9,0.45,0.2,0.75,1]]"),
                  F("size", "size", 400, 5, 4000), F("speed", "speed", 0.01, -1, 1), F("flow", "flow", 4, 0, 12),
                  F("ribbons", "ribbons", 6, 0, 40), I("detail", "detail", 4, 1, 8), F("cycles", "colour cycles", 1, 0, 16),
                  F("offset", "colour offset", 0, -1, 1), I("seed", "seed", 0, 0, 1000), F("time_offset", "time offset", 0, -100, 100),
                  XY("center", "center", "$center", 0, 4096), Div("output"), C("combine", "over the input", "replace", {"replace", "over", "add", "screen", "multiply"}), F("opacity", "opacity", 1, 0, 1)},
                 "Flowing, folding noise ribbons (domain-warped noise), slowly evolving."});
    d.push_back({"Folded", "Stylize",
                 {GradDef("gradient", "colours", "[[0,0,0,0,1],[0.25,0.12,0.04,0.35,1],[0.5,0.05,0.55,0.75,1],[0.75,0.9,0.95,1,1],[0.9,1,0.75,0.25,1]]"),
                  F("size", "size", 600, 5, 8000), XY("fold", "fold", json::array({0.55, 0.62}), 0, 1.5), I("iterations", "iterations", 12, 1, 40),
                  F("rotate", "rotate", 0, -180, 180), F("speed", "speed", 0.003, -0.2, 0.2), F("contrast", "contrast", 1, 0.1, 4),
                  F("cycles", "colour cycles", 1, 0, 16), F("offset", "colour offset", 0, -1, 1), XY("center", "center", "$center", 0, 4096), Div("output"), C("combine", "over the input", "replace", {"replace", "over", "add", "screen", "multiply"}), F("opacity", "opacity", 1, 0, 1)},
                 "Folded-space fractal patterns: crystalline, organic detail that shifts as the fold animates."});
    d.push_back({"Zap", "Stylize",
                 {XY("start", "start", "$midleft", -4000, 8000), XY("end", "end", "$midright", -4000, 8000),
                  F("jaggedness", "jaggedness", 0.35, 0, 1.5), I("detail", "detail", 7, 1, 12), I("branches", "branches", 4, 0, 32),
                  F("branch_length", "branch length", 0.35, 0, 1), F("core_width", "core width", 2, 0.1, 50), F("glow_width", "glow width", 18, 0.1, 300),
                  F("glow", "glow", 1, 0, 8), Col("core_color", "core colour", 1), Pick("glow_color", "glow colour", json::array({0.45, 0.65, 1, 1}), ""),
                  F("frames_per_strike", "frames per strike", 2, 1, 100, "A new bolt every this many frames"),
                  F("flicker", "flicker", 0.3, 0, 1), I("seed", "seed", 0, 0, 1000), XY("center", "center", "$center", 0, 4096),
                  Div("output"), C("combine", "over the input", "add", {"replace", "over", "add", "screen", "multiply"}), F("opacity", "opacity", 1, 0, 1)},
                 "Lightning between two points: jagged, branching, glowing, striking anew every few frames."});
    d.push_back({"ExpoGlow", "Filter",
                 {F("size", "size", 10, 0, 100, "The size of the glow: ten blurs, each twice the last, the smallest size / 10"),
                  F("intensity", "intensity", 1, 0, 10), F("falloff", "falloff", 0.75, 0, 1,
                  "How far the light carries: higher gives the big blurs more weight - a longer tail, a bigger glow"),
                  Div("highlights"),
                  Comps({"range", "range", Knob::Box, json::array({0, 0, 1, 1}), 0, 4, {},
                         "The luminance key picking what glows: 0 below A, rising to 1 at B, 1 up to C, falling to 0 at D (C = D: no fall)"},
                        {"A", "B", "C", "D"}),
                  Div("glow colors"), F("saturation", "color from img", 1, 0, 1, "0: a white glow; 1: the plate's colours"),
                  Col4("core_color", "core re-color", json::array({1, 1, 1, 1})), Col4("falloff_color", "falloff re-color", json::array({1, 1, 1, 1})),
                  F("threshold", "core threshold", 1, 0, 4, "Glow above this is the core, below it the falloff (for the re-colours)"),
                  Div("options"), Split(XY("aspect", "aspect ratio", json::array({1, 1}), 0, 4)),
                  B("glow_only", "glow only", false), B("crop", "crop to format", true),
                  EnableIf(F("overscan", "overscan (%)", 10, 0, 100), "crop"), F("mix", "mix", 1, 0, 1)},
                 "An exponential glow (after SPIN VFX's Glow_Exponential): the highlights blurred ten times, each blur twice "
                 "the size of the last and weaker by the falloff - a hot core with a long, smooth tail. The core and the falloff "
                 "can be re-coloured. The mask input limits where the highlights come from."});
    d.push_back({"Welder", "Filter",
                 {C("influence", "influence", "flat", {"flat", "keyed"}),
                  F("amount", "amount", 18.4, 0, 60, "The size of the plate's glow around A"),
                  F("size", "extra blur", 100, 0, 500), F("extra_mix", "extra blur mix", 0.1, 0, 1),
                  Div(""), C("operation", "operation", "plus", {"over", "plus"}), F("mix", "mix", 0.12, 0, 1),
                  Same(C("bbox", "bbox", "union", {"A", "B", "union"})),
                  Div("keyer"),
                  When(Comps({"range", "range", Knob::Box, json::array({0.00715583, 0.55234983, 1, 1}), 0, 1, {},
                              "influence keyed: the plate's brights, a luminance key on its log values"},
                             {"A", "B", "C", "D"}),
                       "influence=keyed"),
                  C("output", "output", "output", {"output", "keyed", "key+blur", "wrap only"})},
                 "Welds a foreground (A) into its plate (B): the plate's light spills over A's edges and into it - a light wrap "
                 "from an exponential glow of the plate around A. Influence flat uses the whole plate, keyed only its brights. "
                 "The mask limits where it applies; output shows the steps."});
    d.push_back({"Glow", "Filter",
                 {F("tolerance", "tolerance", 0.8, 0, 4), Col("brightness", "brightness", 1, 0, 8), F("saturation", "saturation", 1, 0, 4),
                  F("size", "size", 20, 0, 500), B("effect_only", "effect only", false), B("crop", "crop to format", true), F("mix", "mix", 1, 0, 1)},
                 "Blooms the parts brighter than the tolerance and adds them back."});
    {
        KnobDef start = F("start", "start frame", 1, -100000, 100000,
                          "The feedback starts here (just src on this frame); every later frame is built from the one before, so "
                          "jumping far past it renders all the frames in between once");
        start.def = "$first";
        d.push_back({"Feedback", "Time",
                     withMask({C("mode", "mode", "mix", {"mix", "add", "max", "screen", "under"}),
                               F("feedback", "feedback", 0.75, 0, 1.5,
                                 "How much of the previous result is fed back: mix = how long the trails last; add / max / screen = their brightness"),
                               start, Div("each frame the trail is"),
                               F("zoom", "zoomed", 1.02, 0.8, 1.25, "Above 1: trails stream outward (a tunnel); below 1: they fall inward"),
                               F("rotate", "rotated", 0, -45, 45), XY("translate", "moved (px)", json::array({0, 0}), -100, 100),
                               XY("center", "around", "$center", 0, 4096),
                               F("flow_amount", "flow push", 1, -4, 4,
                                 "With vectors on the flow input (MotionVectors, FlowField): trails follow the motion"),
                               F("hue_shift", "hue shift", 0, -180, 180), F("saturation", "saturation", 1, 0, 2),
                               F("blur", "blurred (px)", 0, 0, 20), C("edges", "outside the frame", "black", {"black", "clamp", "mirror"})}),
                     "Video feedback: each frame is the source mixed with the previous result, zoomed, turned, moved, pushed along the "
                     "plate's motion, hue-shifted and blurred a little more every frame - tracers, trails, tunnels. Every knob can be "
                     "driven by modulators. The mask input limits where the result shows (a person matte: trails only around the actor)."});
        d.push_back({"PixelMosh", "Time",
                     withMask({Tip(start, "The cut: from here on the picture is not refreshed (the frame before is the last clean one)"),
                               I("length", "length (frames, 0: to the end)", 0, 0, 100000),
                               F("block_size", "block size (px)", 16, 2, 256), F("search", "search (px)", 16, 1, 128,
                                 "How far block matching looks for motion (with nothing on the flow input)"),
                               F("motion_gain", "motion gain", 1, -4, 4, "Above 1: the smear runs ahead of the motion"),
                               F("residual", "residual", 0.3, 0, 1, "How much of each new frame's change seeps through"),
                               F("freeze", "frozen blocks", 0, 0, 1, "The chance a block skips a frame"), I("seed", "seed", 0, 0, 1000)}),
                     "Datamosh: from the cut on, the last clean picture is dragged block by block along the new shot's motion (from "
                     "the flow input's vectors, or found by block matching), melting into it."});
    }
    d.push_back({"TimeEcho", "Time",
                 {I("frames", "frames", 5, 1, 100), F("step", "frame step", 1, 0.1, 10), F("falloff", "falloff", 0.7, 0, 1),
                  C("method", "method", "max", {"max", "plus", "average", "screen"})},
                 "Earlier frames trail behind the current one, each weaker by the falloff."});
    // ---------------------------------------------------------------- Draw
    d.push_back({"Roto", "Draw", {}, "Bezier, B-spline, ellipse, rectangle and open-spline shapes, drawn in the viewer; layers, keys, feathers, motion blur."});
    d.push_back({"SplineWarp", "Transform",
                 {F("mix", "mix", 1, 0, 1, "0: no warp, 1: the A curves all the way onto the B curves"),
                  B("invert", "invert (B onto A)", false),
                  Width(C("boundary", "boundary", "pin edges", {"pin edges", "free"}), 110),
                  Width(C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic", "lanczos4"}), 110)},
                 "Bends the image so source curves (A) land on destination curves (B). Draw curves with the roto tools; "
                 "switch the panel between A and B to shape each. mask (optional): white warps, black stays put, soft "
                 "edges warp part way."});
    d.push_back({"PowerRoto", "Draw", {},
                 "Roto with a fuller shape toolset: X-splines (smooth, corner or B-spline at each point), freehand and magnetic "
                 "freehand drawing that snaps to edges in the picture, magnetic and brush reshaping, snap points to edges, point "
                 "groups, tween / reverse / distribute / split / join / extract; per shape: grow / shrink, an edge blur (centred, "
                 "inner or outer), add / subtract / multiply / difference / max blends and a channel to render into."});
    d.push_back({"RotoPaint", "Draw", {}, "Shapes plus paint strokes: brush, eraser, clone, reveal, repair (dust-bust), blur, sharpen, smear, dodge, burn; tracked and grain-matched paint."});
    // ---------------------------------------------------------------- Keyer
    const char* pickTip = "Press pick, then click (or drag a box) over the screen in the viewer: samples this node's input.";
    d.push_back({"ScreenKeyer", "Keyer",
                 withHolds({Pick("screen_color", "screen colour", json::array({0, 0, 0, 1}), pickTip),
                  F("screen_gain", "screen gain", 1.05, 0, 2, "How strongly the screen colour is removed"),
                  F("screen_balance", "screen balance", 0.5, 0, 1, "Weighting of the two non-screen channels"),
                  Div("screen matte"), F("clip_black", "clip black", 0, 0, 1), F("clip_white", "clip white", 1, 0, 1),
                  F("screen_preblur", "screen pre-blur", 0, 0, 20, "Blur the source before keying (px)"),
                  F("shrink_grow", "shrink / grow", 0, -20, 20, "Erode (negative) or dilate the matte (px)"),
                  F("softness", "softness", 0, 0, 20, "Blur the matte (px)"),
                  [] { KnobDef k = B("hdr_highlights", "HDR highlights", true); k.tip =
                    "Measure pixels brighter than the screen relative to their brightness, so bright (over 1.0) "
                    "highlights with a slight screen tint are not keyed out. Off: the classic colour difference"; return k; }(),
                  Div("despill"), B("despill", "despill", true),
                  C("despill_limit", "limit", "balance", {"balance", "average", "max", "min"}),
                  B("restore_luminance", "restore luminance", false),
                  Div("output"), C("output", "view", "final", {"final", "intermediate", "matte", "status"})}),
                 "Colour-difference screen keyer. Inputs: source, garbage matte, core matte. "
                 "final = despilled and premultiplied; intermediate = despilled, unpremultiplied; status: black / grey / white."});
    d.push_back({"PlateExtend", "Keyer",
                 {C("screen_type", "screen type", "green", {"green", "blue"}),
                  Tip(C("method", "method", "threshold", {"adaptive", "threshold"}),
                      "adaptive: a pixel is screen when it matches the screen around it, so half-transparent hair, motion\n"
                      "blur and glass stay out of the plate, while uneven light and shadows are followed.\n"
                      "threshold: how it worked before, for comps already set up that way"),
                  When(F("size", "size", 10, 2, 100, "How finely the plate follows the screen's light (px). Smaller gets closer into hair, larger is smoother"), "method=adaptive"),
                  When(F("tolerance", "tolerance", 0.06, 0, 0.5, "How far a pixel may be from the screen around it and still be screen. Raised by itself to cover the footage's grain"), "method=adaptive"),
                  When(F("shadows", "shadows", 0.5, 0, 1, "How deep a soft shadow on the screen may be and still be removed with it. 0 keeps shadows in the matte"), "method=adaptive"),
                  When(Tip(Col("darks", "darks", 0, -0.5, 0.5), "Added before looking for the screen. Lower the screen's channel (green on a green screen)\n"
                                                                "until foreground colours leave the plate"), "method=adaptive"),
                  When(Tip(Col("lights", "lights", 1, 0, 8), "Multiplies before looking for the screen. Raise red or blue when bright foreground colours stay in the plate;\ngrainy footage can need 5 or so"), "method=adaptive"),
                  When(F("threshold", "threshold", 0.05, 0, 0.5, "How much the screen channel must exceed the others to count as screen"), "method=threshold"),
                  F("erode", "erode", 2, 0, 20, "Stay this far (px) from the edges of the foreground"),
                  F("level", "level", 1, 0.5, 1.5, "Multiplies the plate. A little over 1 calms noise in the matte"),
                  matteRow("core", "core", "auto")[0], matteRow("core", "core", "auto")[1]},
                 "Builds a clean plate of the screen (alpha: where the screen was found). Feed it to EdgeKey's c input. "
                 "Inputs: the plate (denoised, if it is grainy) and a core matte, which is never screen."});
    const char* biasTip = "A colour in the picture that should count as neutral. Grey changes nothing; pick skin or hair that\n"
                          "goes see-through, or a colour cast";
    const std::vector<std::string> replaces = {"none", "source", "hard colour", "soft colour"};
    const char* replaceTip = "What fills in for the screen colour taken out where the matte is made more solid.\n"
                             "source: the plate as it was, with its spill. hard colour: the colour below.\n"
                             "soft colour: that colour, as bright as the screen was there";
    d.push_back({"EdgeKey", "Keyer",
                 withHolds({C("screen_type", "screen type", "green", {"green", "blue"}),
                  Pick("screen_color", "screen colour (no c input)", json::array({0, 1, 0, 1}), pickTip),
                  B("no_key", "no key", false, "Keep the fg input's own alpha, and only take the spill out"),
                  Div("matte"),
                  F("red_weight", "red weight", 0.5, 0, 1, "How much red counts against the screen. Lower it if hair or skin edges are too solid, raise it if they are see-through"),
                  F("blue_green_weight", "blue/green weight", 0.5, 0, 1, "The same for blue (green screen) or green (blue screen)"),
                  Tip(Pick("alpha_bias", "alpha bias", json::array({0.5, 0.5, 0.5, 1}), pickTip), biasTip),
                  F("clip_black", "clip black", 0, 0, 1, "Matte at or below this becomes 0"),
                  F("clip_white", "clip white", 1, 0, 1, "Matte at or above this becomes 1"),
                  [] { KnobDef k = B("hdr", "HDR", false); k.tip =
                    "Measure pixels brighter than the screen relative to their brightness, so bright (over 1.0) highlights\n"
                    "with a slight screen tint are not keyed out. Off: the classic difference"; return k; }(),
                  When(F("hdr_above", "HDR above", 0, 0, 4, "Only pixels brighter than this are measured that way, so white veils and blonde hair keep their transparency. 0: anything brighter than the screen"), "hdr=true"),
                  Div("colour"),
                  B("screen_subtraction", "screen subtraction", true, "Take the screen's colour out of the picture, which also removes spill"),
                  B("clamp_negative", "no negative colours", false, "Stop the subtraction at black, so edges don't get dark coloured fringes"),
                  B("link_bias", "despill with alpha bias", true),
                  When(Tip(Pick("despill_bias", "despill bias", json::array({0.5, 0.5, 0.5, 1}), pickTip), biasTip), "link_bias=false"),
                  Tip(C("screen_replace", "clip white replace", "source", replaces), replaceTip),
                  Col("screen_replace_color", "its colour", 0.5),
                  Tip(C("inside_replace", "core replace", "source", replaces), replaceTip),
                  Col("inside_replace_color", "its colour", 0.5),
                  B("use_bkg_luminance", "use bkg luminance", false, "See-through edges take the brightness of the bg input"),
                  B("use_bkg_chroma", "use bkg chroma", false, "See-through edges take the hue of the bg input"),
                  Div("output"), C("output", "view", "premultiplied", {"premultiplied", "unpremultiplied", "matte", "status"})}),
                 "Image-based keyer, good for fine detail such as hair. Inputs: fg, c (clean plate, e.g. from PlateExtend), "
                 "bg (for the bkg options), garbage and core mattes, and key: a denoised copy of fg to pull the matte from. "
                 "status: black / grey / white."});
    d.push_back({"ChromaKeyer", "Keyer",
                 withHolds({Pick("screen_color", "screen colour", json::array({0, 0, 0, 1}), pickTip),
                  F("tolerance", "tolerance", 0.15, 0, 1, "Colours this close to the screen are fully keyed"),
                  F("softness", "softness", 0.35, 0, 2), F("dark_threshold", "dark threshold", 0.02, 0, 0.5, "Darker pixels are kept"),
                  B("despill", "despill", true), C("output", "output", "premultiplied", {"premultiplied", "unpremultiplied", "matte"})}),
                 "Keys by chromaticity distance from the screen colour."});
    d.push_back({"Cryptomatte", "Keyer",
                 {Tip(C("view_layer", "view layer", "any", {"any"}),
                      "Whose ids it picks by, where the pipe carries several view layers. any: the first that has them"),
                  Tip(C("layer", "layer", "cryptoobject", {"cryptoobject", "cryptomaterial", "cryptoasset", "all"}),
                      "What the matte list picks by. all: objects, materials and assets together (a name that several of them have picks each)"),
                  When(Tip(C("pick_by", "pick by", "cryptoobject", {"cryptoobject", "cryptomaterial", "cryptoasset"}),
                           "What a click in the viewer adds, with the layer on all"), "layer=all"),
                  S("matte_list", "matte list", ""), B("invert", "invert", false),
                  Tip(C("output", "output", "alpha", {"alpha", "premultiplied rgba", "matte channel", "a channel each"}),
                      "matte channel: into a layer of its own, the picture and its alpha as they were. a channel each: one channel "
                      "of that layer for every name in the list, and Combined with all of them together"),
                  When(Tip(C("picture", "picture", "auto", {"auto", "rgba"}),
                           "The layer that is cut out. auto: the Combined of the view layer picked above, or the main picture with any"),
                       "output=premultiplied rgba"),
                  When(Tip(S("matte_name", "matte name", "matte"), "The layer the matte goes in. Give each Cryptomatte its own, or the last one replaces the others"),
                       "output=matte channel|a channel each"),
                  B("preview", "preview colours", false)},
                 "Mattes from Cryptomatte ids (Blender, Arnold, V-Ray, Redshift... renders; Arnold's crypto_object reads as cryptoobject). "
                 "Pick objects in the viewer, "
                 "or type names (comma separated; <hex> for unnamed ids)."});
    d.push_back({"Keyer", "Keyer",
                 withHolds({C("operation", "operation", "luminance key",
                    {"luminance key", "red keyer", "green keyer", "blue keyer", "alpha keyer", "saturation key", "min keyer",
                     "max keyer", "greenscreen keyer", "bluescreen keyer"}),
                  InfoRow("keyer_range", ""),
                  Comps({"range", "range", Knob::Box, json::array({0, 1, 1, 1}), 0, 1, {}, "0 below A, rising to 1 at B, 1 up to C, falling to 0 at D"},
                        {"A", "B", "C", "D"}),
                  B("invert", "invert", false)}),
                 "Pulls a key from luminance, a channel, saturation or screen dominance into alpha."});
    d.push_back({"HueKeyer", "Keyer",
                 withHolds({F("hue", "hue", 120, 0, 360), F("width", "width", 40, 0, 180), F("softness", "softness", 30, 0, 180),
                  F("sat_threshold", "saturation threshold", 0.1, 0, 1), B("invert", "invert", false)}),
                 "Alpha from hue: 1 within width/2 degrees of the hue, falling off over the softness."});
    d.push_back({"Difference", "Keyer", {F("offset", "offset", 0, 0, 1), F("gain", "gain", 1, 0, 10)},
                 "Alpha = (|A - B| - offset) * gain. Inputs: B (clean plate or reference), A."});
    d.push_back({"Viewer", "Other",
                 {I("a_pipe", "A input", 1, 0, 9), I("b_pipe", "B input (-1: none)", -1, -1, 9),
                  C("compare", "compare", "off", {"off", "wipe", "over", "under", "minus", "difference", "side by side", "above / below"}),
                  When(PickXY(XY("wipe_center", "wipe centre", "$center", 0, 4096)), "compare=wipe"),
                  When(F("wipe_angle", "wipe angle", 0, -180, 180), "compare=wipe"),
                  When(F("wipe_mix", "wipe mix", 1, 0, 1, "How much of B shows on its side of the wipe"), "compare=wipe")},
                 "What a viewer panel looks through. Its pipes are numbered 1-9 and 0 like the number keys: select a node and "
                 "press a number to connect that pipe and view it; Shift+number sets the B buffer to compare against (wipe, over, "
                 "under, minus, difference, side by side). Ctrl+I makes another viewer with its own panel."});
    // ---------------------------------------------------------------- finishing tools (flares, keying, everyday 2D)
    {
        d.push_back({"LensFlare", "Draw",
                     {Tip(C("style", "style", "classic", {"classic", "anamorphic", "sun", "sci-fi", "spotlight", "subtle", "blue streak", "warm sunset",
                                                          "vintage zoom", "rainbow ghosts", "sparkle", "sunburst", "cool anamorphic", "red planet",
                                                          "neon", "soft haze", "headlight", "dusty lens"}),
                           "A finished look to start from; every element knob below scales it"),
                      PickXY(XY("position", "light position", "$center", 0, 4096)),
                      PickXY(XY("axis_center", "lens centre", "$center", 0, 4096)),
                      F("brightness", "brightness", 1, 0, 10), F("scale", "scale", 1, 0.05, 5), Col4("color", "tint", json::array({1, 1, 1, 1})),
                      Div("elements (x the style)"), F("glow", "glow", 1, 0, 4), Same(F("glow_size", "size", 1, 0.05, 5)),
                      F("halo", "halo ring", 1, 0, 4), Same(F("halo_size", "size", 1, 0.05, 5)), F("rainbow", "rainbow ring", 1, 0, 4),
                      F("rays", "starburst rays", 1, 0, 4), I("ray_count", "ray count (0: style)", 0, 0, 64), F("ray_length", "ray length", 1, 0.05, 5),
                      F("ray_randomness", "ray randomness", 0.5, 0, 1), F("rotation", "ray rotation", 0, -180, 180),
                      F("streak", "anamorphic streak", 1, 0, 4), F("streak_length", "streak length", 1, 0.05, 5),
                      F("streak_thickness", "streak thickness", 1, 0.05, 5), F("streak_angle", "streak angle", 0, -180, 180),
                      Div("ghosts"), F("ghosts", "ghosts", 1, 0, 4), I("ghost_count", "count (0: style)", 0, 0, 40),
                      C("ghost_shape", "iris shape", "style", {"style", "circle", "pentagon", "hexagon", "octagon"}),
                      F("ghost_size", "size", 1, 0.05, 5), F("ghost_spread", "spread", 1, 0, 3), F("ghost_squeeze", "squeeze", 1, 0.05, 2),
                      F("iris_rotation", "iris rotation", 0, -180, 180), F("chromatic", "chromatic edges", 0.3, 0, 1), I("seed", "seed", 0, 0, 1000),
                      Div("occlusion & life"),
                      F("occlusion_radius", "occlusion sample radius", 12, 1, 200, "How big the light is: the occluder's alpha over this disc dims the flare"),
                      F("occlusion_softness", "occlusion softness", 0.5, 0, 1, "1: dims in proportion to the cover; 0: any cover kills it fast"),
                      F("edge_fade", "off-screen fade (px)", 200, 1, 4000), F("flicker", "flicker", 0, 0, 1), F("flicker_speed", "flicker speed", 8, 0, 60),
                      Div(""), Width(C("combine", "over bg", "over", {"add", "screen", "over"}), 100), F("opacity", "opacity", 1, 0, 1),
                      I("antialias", "antialias (samples per axis)", 1, 1, 4)},
                     "A lens flare designer: glow, halo, rainbow ring, starburst, anamorphic streak and a chain of iris-shaped ghosts "
                     "through the lens centre. Pick a style, then scale each element. Connect an occluder (its alpha) and the flare dims as "
                     "something passes in front of the light; it fades as the light leaves frame and can flicker."});
        d.push_back({"SpillSuppress", "Keyer",
                     withMask({C("screen", "screen", "green", {"green", "blue"}),
                               C("method", "method", "average", {"average", "double average", "max", "min", "weighted"}),
                               When(F("balance", "balance (red / other)", 0.5, 0, 1), "method=weighted"),
                               F("amount", "amount", 1, 0, 2), F("limit_gain", "limit gain", 1, 0, 2, "Above 1 leaves more of the screen colour; below takes more"),
                               F("hue_shift", "hue shift", 0, -60, 60, "Rotate the colours before despilling (and back after): moves where the cut falls"),
                               Div("protect"), B("protect", "protect a colour", false), EnableIf(Pick("protect_color", "colour", json::array({0.8, 0.55, 0.45, 1}),
                               "Pick a colour (skin) to keep from being despilled"), "protect"),
                               EnableIf(F("protect_tolerance", "tolerance", 0.15, 0.01, 1), "protect"),
                               Div("respill"), C("respill", "replace spill with", "none", {"none", "luminance", "color", "background"}),
                               F("respill_amount", "amount", 1, 0, 2), When(Col4("respill_color", "colour", json::array({1, 0.9, 0.8, 1})), "respill=color"),
                               When(F("bg_blur", "bg blur", 40, 0, 500), "respill=background"),
                               Div(""), C("output", "output", "despilled", {"despilled", "spill matte", "removed spill"}),
                               B("spill_to_alpha", "write the spill matte to alpha", false)}),
                     "Advanced spill suppression: the screen channel limited by one of several mixes of the other two, with a hue shift "
                     "to move the cut, a protected colour (skin), and the removed light put back as neutral luminance, a colour, or the "
                     "blurred background's colour (bg input). Output the spill matte to see what it takes."});
        d.push_back({"ScreenClean", "Keyer",
                     withMask({C("screen", "screen", "green", {"green", "blue"}), C("method", "method", "subtract", {"subtract", "divide"}),
                               F("amount", "amount", 1, 0, 2),
                               Pick("target_color", "target colour", json::array({0, 0, 0, 0}),
                                    "The flat screen colour to even out to (black: the clean plate's average)"),
                               B("limit_to_screen", "only on the screen", false),
                               Div("automatic clean plate (no clean plate input)"),
                               F("key_threshold", "screen key threshold", 0.05, 0, 1), F("key_softness", "key softness", 0.1, 0.001, 1),
                               F("smoothness", "smoothness (px)", 20, 0, 400),
                               Div(""), C("output", "output", "result", {"result", "clean plate", "screen key"})}),
                     "Evens out an uneven blue / green screen before keying: the difference between a clean plate and one flat screen "
                     "colour is subtracted (or divided) out, so creases, hot spots and falloff disappear. With no clean plate it builds one: "
                     "the screen keyed, the foreground holes filled from the screen around them, smoothed. The holdout input keeps areas out."});
        d.push_back({"LightWrap", "Merge",
                     withMask({C("operation", "operation", "over", {"over", "plus", "screen"}),
                               F("wrap_size", "wrap size (bg blur)", 30, 0, 500), F("wrap_width", "wrap width (into A)", 10, 0, 300),
                               F("intensity", "intensity", 1, 0, 10), F("saturation", "saturation", 1, 0, 2),
                               F("highlights", "highlights only above", 0, 0, 4, "0: all of the background wraps; higher: only its brights"),
                               C("wrap_mode", "wrap mode", "add", {"add", "screen"}), B("ignore_behind_a", "ignore bg behind A", true),
                               C("output", "output", "comp", {"comp", "wrap only"})}),
                     "A over B with the background's light wrapped around A's edges - the blurred plate laid into a band just inside A, "
                     "so a keyed element sits in its scene."});
        d.push_back({"Bandpass", "Filter",
                     withMask({Ch("channels", "channels", "rgb"), F("small", "small", 2, 0, 200), F("large", "large", 20, 0.5, 1000),
                               F("gain", "gain", 1, 0, 20), F("offset", "offset", 0.5, -1, 1), B("luminance", "luminance only", false)}),
                     "The detail between two sizes: blur(small) - blur(large), around a grey. For grain and texture work, "
                     "frequency separation and edge keys."});
        d.push_back({"ChromaBlur", "Filter",
                     withMask({F("size", "chroma blur", 4, 0, 100), F("luma_size", "luma blur", 0, 0, 100)}),
                     "Blurs the colour but not the brightness (YCbCr): cleans compressed / subsampled footage before keying."});
        d.push_back({"ErodeFine", "Filter",
                     withMask({Ch("channels", "channels", "alpha"), F("size", "size", -1, -50, 50, "Negative shrinks, positive grows (sub-pixel)"),
                               F("softness", "softness", 0, 0, 50), B("premultiplied", "rescale premultiplied colour", false)}),
                     "A sub-pixel erode / dilate: the matte blurred and re-thresholded where its edge would sit size pixels in or out."});
        d.push_back({"MatteRefine", "Keyer",
                     withMask({F("core_shrink", "core shrink", 2, 0, 50), F("grow", "grow / shrink all", 0, -50, 50),
                               F("edge_softness", "edge softness", 6, 0, 200), F("edge_gamma", "edge gamma", 1, 0.05, 5),
                               F("chew", "chew", 0, 0, 1, "Noise eats into the soft edge: hair, fur, organic outlines"),
                               F("chew_size", "chew size", 3, 0.5, 50), I("seed", "seed", 0, 0, 1000),
                               B("premultiply", "premultiply rgb", false), C("output", "output", "refined", {"refined", "core", "edge"})}),
                     "Builds a natural matte edge from a hard one: a solid core (the matte shrunk) and a soft edge (blurred, shaped by "
                     "a gamma), combined; chew roughens the soft part with noise."});
        d.push_back({"SplineFlow", "Transform",
                     {C("mapping", "mapping", "x along path", {"x along path", "y along path"}),
                      C("fit", "fit", "stretch", {"stretch", "tile"}),
                      When(F("repeat", "repeat", 1, 0.01, 50, "How many times the image fits along the path"), "fit=stretch"),
                      When(F("tile_scale", "tile scale", 1, 0.01, 20), "fit=tile"),
                      F("width", "width", 80, 0.5, 2000), F("edge_softness", "edge softness", 2, 0.3, 200),
                      F("taper_start", "taper start", 0.15, 0, 1), F("taper_end", "taper end", 0.15, 0, 1), F("fade_ends", "fade ends", 0, 0, 1),
                      Div("flow"), F("speed", "speed (lengths / sec)", 0.25, -10, 10), F("offset", "offset", 0, -10, 10),
                      B("reverse", "reverse direction", false), B("flip", "flip across", false), B("closed_path", "closed path", false),
                      Div(""), F("gain", "gain", 1, 0, 10), Width(C("combine", "over bg", "over", {"over", "add", "screen"}), 100),
                      F("opacity", "opacity", 1, 0, 1)},
                     "Lays an image along drawn paths like a ribbon and flows it - energy, magic trails, smoke, light streams. Draw paths "
                     "with the roto tools (they are used open); src's x (or y) runs along each path, the other axis across the width; "
                     "speed slides it along over time. A lighter alternative to warping the whole frame."});
        d.push_back({"Halation", "Filter",
                     withMask({Tip(C("footage", "footage is", "display", {"display", "scene linear"}),
                                   "display: Rec.709 / sRGB pictures; scene linear: the threshold reads brightness as a display would, so highlights above 1 key sensibly"),
                               F("threshold", "threshold", 0.8, 0, 10), F("knee", "knee", 0.4, 0.01, 4), F("size", "size", 30, 0.1, 500),
                               F("spread", "spread", 4, 1, 20), F("intensity", "intensity", 0.6, 0, 10),
                               Col4("color", "colour", json::array({1, 0.28, 0.08, 1})),
                               B("two_colour", "two colours (core and outer)", false),
                               When(Col4("outer_color", "outer colour", json::array({1, 0.55, 0.15, 1})), "two_colour=true"),
                               F("color_from_image", "colour from image", 0.2, 0, 1),
                               B("effect_only", "effect only", false), B("crop", "crop to format", true)}),
                     "Film halation: light from the highlights scattered back through the film base - a warm red-orange glow hugging bright edges."});
        d.push_back({"Diffusion", "Filter",
                     withMask({F("amount", "amount", 0.4, 0, 4), F("size", "size", 25, 0.5, 500), F("threshold", "threshold", 0.5, 0, 10),
                               F("haze", "haze (lifts blacks)", 0.1, 0, 1), Col4("color", "colour", json::array({1, 1, 1, 1})),
                               B("crop", "crop to format", true)}),
                     "A diffusion / mist filter: highlights bloom at three sizes, blacks lift a little into a haze, contrast softens."});
        d.push_back({"HighlightSuppress", "Color",
                     withMask({F("threshold", "threshold", 0.8, 0, 10), F("strength", "strength", 1, 0, 20), F("desaturate", "desaturate", 0.3, 0, 1),
                               C("detect", "detect by", "luminance", {"luminance", "max channel"})}),
                     "Rolls off highlights above a threshold, keeping their hue, and takes some saturation out of them."});
        d.push_back({"DeHaze", "Color",
                     withMask({F("amount", "amount", 0.9, 0, 1), F("patch", "patch size", 15, 1, 200), F("refine", "refine (px)", 30, 0, 400),
                               F("min_transmission", "min transmission", 0.15, 0.01, 1),
                               C("haze_color_mode", "haze colour", "auto", {"auto", "manual"}),
                               When(Pick("haze_color", "colour", json::array({0.8, 0.85, 0.9, 1}), "Pick the haze (sky near the horizon)"), "haze_color_mode=manual"),
                               C("output", "output", "result", {"result", "transmission", "haze"})}),
                     "Takes atmospheric haze out (dark-channel method): how much of the scene comes through is estimated from each "
                     "patch's darkest channel; the haze is then subtracted and the scene restored."});
        d.push_back({"NaNKiller", "Filter",
                     {Ch("channels", "channels", "all"), B("fix_nan", "NaN", true), Same(B("fix_inf", "infinite", true)),
                      Same(B("fix_negative", "negative", false)),
                      C("replace_with", "replace with", "neighbours", {"neighbours", "value", "clamp"}), F("value", "value", 0, -10, 10),
                      When(F("max", "infinity becomes", 100, 0, 100000), "replace_with=clamp"),
                      C("output", "output", "fixed", {"fixed", "bad pixels"})},
                     "Finds NaN, infinite (and optionally negative) pixel values and replaces them - before they spread through blurs."});
        d.push_back({"MirrorBorder", "Transform",
                     {C("mode", "mode", "mirror", {"mirror", "repeat", "clamp"}), F("border", "border (px)", 200, 0, 8000),
                      C("source", "source", "format", {"format", "bbox"})},
                     "Fills the overscan around the frame by mirroring, repeating or stretching the edges - room for shake, "
                     "distortion and blur without black borders."});
        d.push_back({"Deflicker", "Time",
                     withMask({C("mode", "mode", "local", {"local", "global"}), I("frames", "frames each side", 3, 1, 12),
                               When(F("size", "region size (px)", 100, 1, 2000, "Brightness is matched over areas this big"), "mode=local"),
                               F("amount", "amount", 1, 0, 1), B("per_channel", "per channel (colour flicker)", false)}),
                     "Takes out frame-to-frame brightness flicker: each frame's local (or overall) brightness is matched to the "
                     "average of its neighbours, so slow light changes stay and the pumping goes."});
        d.push_back({"HeatWave", "Stylize",
                     withMask({F("amplitude", "amplitude (px)", 6, 0, 200), F("size", "size", 60, 1, 2000), F("stretch", "stretch", 2, 0.1, 10),
                               F("speed", "rise speed (px / frame)", 2, -100, 100), F("direction", "direction", 90, -180, 180),
                               F("evolution", "evolution (per sec)", 1, 0, 20), I("detail", "detail", 2, 1, 5), I("seed", "seed", 0, 0, 1000)}),
                     "Rising heat shimmer: the image pushed around by a smooth noise that drifts and evolves. The mask says where the heat is."});
        d.push_back({"Rain", "Draw",
                     {F("density", "density", 1, 0.01, 20), I("layers", "depth layers", 3, 1, 6), F("angle", "angle", -10, -80, 80),
                      F("speed", "speed (px / frame)", 40, -400, 400), F("length", "length", 60, 1, 1000), F("width", "width", 1.2, 0.2, 20),
                      F("variation", "variation", 0.5, 0, 1), F("depth_falloff", "depth falloff", 0.5, 0, 0.95),
                      F("brightness", "brightness", 0.5, 0, 4), Col4("color", "colour", json::array({0.85, 0.9, 1, 1})), I("seed", "seed", 0, 0, 1000),
                      Div(""), Width(C("combine", "over bg", "over", {"over", "add", "screen", "under"}), 100), F("opacity", "opacity", 1, 0, 1),
                      I("antialias", "antialias (samples per axis)", 2, 1, 4)},
                     "Falling rain streaks in depth layers: near drops bigger, faster and brighter, far ones finer."});
        d.push_back({"LensDroplets", "Stylize",
                     withMask({F("density", "density", 0.5, 0.01, 4), F("size", "size", 30, 1, 500), F("size_variance", "size variance", 0.6, 0, 1),
                               F("refraction", "refraction", 1, -4, 4), F("shadow", "rim shadow", 0.35, 0, 1), F("highlight", "highlight", 0.5, 0, 4),
                               F("slide", "slide (px / frame)", 0, -50, 50), I("seed", "seed", 0, 0, 1000)}),
                     "Water drops on the lens: each shows a small flipped, magnified view of the scene, with a dark rim and a highlight."});
    }
    // ---------------------------------------------------------------- MoGraph (screen graphics, glitches, transitions)
    {
        auto seedRate = [](std::vector<KnobDef> k, double rate) {
            k.push_back(F("rate", "changes per second", rate, 0, 60, "How often the random choices change (0: never)"));
            k.push_back(I("seed", "seed", 0, 0, 1000));
            return k;
        };
        auto gen = [](std::vector<KnobDef> k) {  // drawn over the bg input
            k.push_back(Div(""));
            k.push_back(Width(C("combine", "over bg", "over", {"over", "add", "screen", "under"}), 100));
            k.push_back(F("opacity", "opacity", 1, 0, 1));
            k.push_back(I("antialias", "antialias (samples per axis)", 1, 1, 4));
            return k;
        };
        auto trans = [](std::vector<KnobDef> k) {
            std::vector<KnobDef> r = {C("timing", "timing", "frames", {"frames", "progress"}),
                                      When(Field(I("start", "start frame", 1, -100000, 100000), 70), "timing=frames"),
                                      When(Same(Field(I("length", "length", 24, 1, 10000), 60)), "timing=frames"),
                                      When(F("progress", "progress", 0.5, 0, 1, "0 = A, 1 = B: animate it"), "timing=progress"),
                                      C("ease", "ease", "smooth", {"linear", "smooth", "ease in", "ease out"}), Div("")};
            r.insert(r.end(), k.begin(), k.end());
            return r;
        };
        auto box = [](const char* n, const char* l, json def, const char* tip) {
            KnobDef k{n, l, Knob::Box, def, 0, 4096, {}, tip};
            return k;
        };
        // glitches
        d.push_back({"GlitchBlocks", "MoGraph", withMask(seedRate({F("amount", "amount", 0.3, 0, 1, "How many blocks are hit"),
            XY("block_size", "block size", json::array({80, 24}), 2, 400), F("size_variance", "size variance", 0.6, 0, 1),
            F("shift", "shift (px)", 60, 0, 500), F("rgb_split", "rgb split (px)", 6, 0, 100), F("invert_chance", "invert chance", 0, 0, 1)}, 8)),
            "Blocks of the picture knocked sideways with their colours split, re-chosen several times a second."});
        d.push_back({"Tear", "MoGraph", withMask(seedRate({F("amount", "amount", 0.25, 0, 1), F("band_height", "band height", 12, 1, 200),
            F("shift", "shift (px)", 40, 0, 500), F("wobble", "wobble (px)", 3, 0, 50), F("wobble_length", "wobble length", 80, 1, 1000),
            C("edges", "edges", "black", {"black", "extend"})}, 12)),
            "Bands of rows torn sideways, over a gentle wobble: a bad sync."});
        d.push_back({"RGBSplit", "MoGraph", withMask(seedRate({C("mode", "mode", "linear", {"linear", "radial"}),
            When(XY("red", "red offset", json::array({6, 0}), -100, 100), "mode=linear"), When(XY("blue", "blue offset", json::array({-6, 0}), -100, 100), "mode=linear"),
            When(F("amount", "amount at the edge (px)", 8, 0, 100), "mode=radial"), When(PickXY(XY("center", "center", "$center", 0, 4096)), "mode=radial"),
            F("jitter", "jitter (px)", 0, 0, 50, "A random extra offset, re-chosen at the rate below")}, 12)),
            "Red and blue moved apart from green: by fixed offsets, or out from a centre."});
        d.push_back({"PixelSort", "MoGraph", withMask({C("direction", "direction", "horizontal", {"horizontal", "vertical"}),
            F("low", "low", 0.25, 0, 1, "Pixels darker than this break the runs"), F("high", "high", 0.85, 0, 1, "Pixels brighter than this break the runs"),
            C("order", "order", "ascending", {"ascending", "descending"}), F("max_span", "longest run (px, 0 = any)", 0, 0, 2000)}),
            "Runs of pixels between the low and high brightness, sorted by brightness: streaky melt."});
        d.push_back({"CRT", "MoGraph", withMask({F("curvature", "curvature", 0.12, 0, 1), F("scanlines", "scanlines", 0.5, 0, 1),
            F("line_count", "lines", 270, 20, 2000), C("mask", "phosphor mask", "aperture grille", {"aperture grille", "shadow mask", "slot mask", "none"}),
            F("mask_strength", "mask strength", 0.35, 0, 1), F("mask_size", "mask size (px)", 3, 1, 30), F("bloom", "bloom", 0.25, 0, 2),
            F("bloom_size", "bloom size", 6, 0, 50), F("vignette", "vignette", 0.35, 0, 1), F("brightness", "brightness", 1.25, 0, 4),
            F("flicker", "flicker", 0.03, 0, 0.5), F("roll", "rolling bar", 0.08, 0, 1), F("roll_speed", "roll speed", 0.3, -4, 4), I("seed", "seed", 0, 0, 1000)}),
            "An old tube monitor: curved glass, scanlines, a phosphor mask, bloom, vignette, flicker and a rolling bar."});
        d.push_back({"VHS", "MoGraph", withMask({
            Div("colour"), B("colour_on", "on", true), EnableIf(F("chroma_bleed", "chroma bleed (px)", 4, 0, 40), "colour_on=true"),
            EnableIf(F("chroma_shift", "chroma shift (px)", 3, -40, 40), "colour_on=true"), EnableIf(F("saturation", "saturation", 0.85, 0, 2), "colour_on=true"),
            B("colour_under", "colour-under (chroma on half the lines)", false),
            Div("picture"), B("soft_on", "on", true), EnableIf(F("luma_blur", "luma softness (px)", 1, 0, 10), "soft_on=true"),
            F("ringing", "edge ringing", 0, 0, 2, "Edges overshoot with a faint echo to the right"),
            Div("tape noise"), B("noise_on", "on", true), EnableIf(F("noise", "tape noise", 0.06, 0, 1), "noise_on=true"),
            F("dropouts", "dropouts per frame", 0, 0, 100, "Bright streaks where the tape lost its oxide"),
            Div("tracking"), B("tracking_on", "on", true), EnableIf(F("tracking", "tracking error", 0.5, 0, 2), "tracking_on=true"),
            EnableIf(F("tracking_height", "tracking band height", 0.08, 0.01, 0.5), "tracking_on=true"),
            EnableIf(F("tracking_speed", "tracking band speed", 0.25, -4, 4), "tracking_on=true"),
            Div("transport"), B("head_on", "head switching", true), EnableIf(Same(F("head_switch", "(px)", 8, 0, 60)), "head_on=true"),
            B("wobble_on", "wobble", true), EnableIf(Same(F("wobble", "(px)", 1, 0, 20)), "wobble_on=true"),
            F("crease", "tape crease", 0, 0, 1, "Now and then a band of folded tape tears across the picture"),
            Div(""), I("seed", "seed", 0, 0, 1000)}),
            "Videotape, in modules you can switch off: colour bleeding sideways (and colour-under), soft picture and edge ringing, tape noise and "
            "dropouts, a rolling tracking band, head-switching noise, wobble and tape creases."});
        d.push_back({"Hologram", "MoGraph", withMask({Col4("color", "colour", json::array({0.3, 0.85, 1, 1})), F("keep_colour", "keep the picture's colour", 0.2, 0, 1),
            F("opacity", "opacity", 0.85, 0, 1), F("scan_spacing", "scan line spacing", 4, 1, 50), F("scan_strength", "scan lines", 0.5, 0, 1),
            F("scan_speed", "scan speed (px/s)", 20, -500, 500), F("flicker", "flicker", 0.15, 0, 1), F("jitter", "row jitter", 0.15, 0, 1),
            F("jitter_shift", "jitter shift (px)", 8, 0, 100), F("edge_glow", "edge glow", 1, 0, 4), F("edge_size", "edge size (px)", 3, 0.5, 30), I("seed", "seed", 0, 0, 1000)}),
            "A projected hologram: the picture as tinted light with scan lines, flicker, jittering rows and glowing edges."});
        d.push_back({"BitCrush", "MoGraph", withMask({F("pixel_size", "pixel size", 4, 1, 100), I("levels", "levels per channel", 8, 2, 256),
            C("dither", "dither", "ordered", {"ordered", "noise", "none"}), F("dither_amount", "dither amount", 1, 0, 2)}),
            "Fewer, bigger pixels and fewer colours, with an ordered or noise dither: retro and low-fi."});
        d.push_back({"SignalLoss", "MoGraph", withMask(seedRate({F("amount", "amount", 0.5, 0, 1), F("snow", "snow", 0.3, 0, 1),
            F("dropouts", "line dropouts", 0.08, 0, 1), F("blocks", "noise blocks", 0.06, 0, 1), B("colour_noise", "colour noise", true)}, 24)),
            "A failing signal: snow, dropped lines and blocks of noise."});
        d.push_back({"Stutter", "MoGraph", {F("chance", "chance", 0.25, 0, 1, "How often a stretch of frames sticks"), I("hold", "frames per stretch", 4, 1, 100),
            C("mode", "mode", "hold", {"hold", "repeat", "jump back"}), Field(I("start", "start frame", 1, -100000, 100000), 70), I("seed", "seed", 0, 0, 1000)},
            "Frames that stick: now and then a stretch of the clip holds a frame, repeats, or jumps back."});
        // transitions
        d.push_back({"WipeTransition", "MoGraph", trans({C("type", "type", "linear", {"linear", "iris", "clock", "diamond", "blinds", "checker"}),
            F("angle", "angle", 0, -180, 180), PickXY(XY("center", "center", "$center", 0, 4096)), F("softness", "softness (px)", 40, 0, 1000),
            When(I("count", "blinds", 8, 1, 100), "type=blinds"), When(F("cell_size", "cell size", 120, 4, 1000), "type=checker"),
            F("glow", "edge glow", 0, 0, 4), Col4("glow_color", "glow colour", json::array({1, 0.6, 0.2, 1}))}),
            "A wipe from A to B: linear, iris, clock, diamond, blinds or checkerboard, with a soft and optionally glowing edge."});
        d.push_back({"WarpTransition", "MoGraph", trans({F("amount", "amount (px)", 80, 0, 1000), F("size", "noise size", 160, 4, 2000), I("seed", "seed", 0, 0, 1000)}),
            "A to B through a noise warp that's strongest halfway, while they dissolve."});
        d.push_back({"GlitchTransition", "MoGraph", trans(seedRate({F("shift", "shift (px)", 120, 0, 1000), F("rgb_split", "rgb split (px)", 12, 0, 200),
            XY("block_size", "block size", json::array({120, 30}), 2, 1000)}, 24)),
            "A cut hidden in a burst of glitch blocks and colour splits that peaks at the cut."});
        d.push_back({"PixelTransition", "MoGraph", trans({F("max_size", "biggest pixel (px)", 64, 2, 1000)}),
            "The picture breaks into bigger and bigger pixels, switches to B, and sharpens again."});
        d.push_back({"ZoomTransition", "MoGraph", trans({F("strength", "strength", 1.5, 0, 10), PickXY(XY("center", "center", "$center", 0, 4096)),
            I("samples", "blur samples", 12, 1, 64), F("flash", "flash", 0.3, 0, 2)}),
            "A rushes into the screen with a zoom blur, and B arrives zoomed in and settles."});
        d.push_back({"PushTransition", "MoGraph", trans({C("direction", "B comes from", "right", {"left", "right", "up", "down"}), B("push", "push A out", true),
            I("samples", "motion blur samples", 8, 1, 32), F("shutter", "shutter", 0.5, 0, 2)}),
            "B slides in from a side, pushing A out, with motion blur."});
        // distortions
        d.push_back({"WaveWarp", "MoGraph", withMask({C("type", "wave", "sine", {"sine", "square", "triangle", "sawtooth", "noise"}),
            F("direction", "direction", 0, -180, 180), F("amplitude", "amplitude (px)", 20, 0, 500), F("wavelength", "wavelength (px)", 120, 1, 4000),
            F("speed", "speed (waves/s)", 1, -10, 10), F("phase", "phase", 0, -360, 360), C("edges", "edges", "extend", {"extend", "black"}), I("seed", "seed", 0, 0, 1000)}),
            "Waves running across the picture, pushing it sideways: sine, square, triangle, sawtooth or noise."});
        d.push_back({"Bulge", "MoGraph", withMask({PickXY(XY("center", "center", "$center", 0, 4096)), F("radius", "radius", 300, 1, 4000),
            F("amount", "amount", 0.5, -1, 1, "Positive bulges the middle out, negative pinches it in")}),
            "Bulges (or pinches) the picture within a circle."});
        d.push_back({"SliceShift", "MoGraph", withMask({I("slices", "slices", 12, 1, 400), F("angle", "angle", 0, -180, 180), F("shift", "shift (px)", 60, 0, 2000),
            C("pattern", "pattern", "alternate", {"alternate", "random"}), F("speed", "speed", 0.5, 0, 10, "0: a fixed offset"), F("gap", "gap (px)", 0, 0, 200),
            C("edges", "edges", "black", {"black", "extend"}), I("seed", "seed", 0, 0, 1000)}),
            "Cuts the picture into strips that slide against each other."});
        // shapes and HUD elements
        d.push_back({"Shape", "MoGraph", gen({C("type", "shape", "rectangle", {"rectangle", "ellipse", "polygon", "triangle", "star", "ring", "arc", "cross", "line"}),
            PickXY(XY("center", "center", "$center", 0, 4096)), XY("size", "size", json::array({300, 300}), 0, 4096), F("rotate", "rotate", 0, -360, 360),
            When(F("roundness", "corner radius", 0, 0, 500), "type=rectangle"), When(I("sides", "sides / points", 6, 3, 64), "type=polygon|star"),
            When(F("inner", "inner radius", 0.5, 0.05, 0.95), "type=star"), When(F("thickness", "thickness", 24, 0.5, 500), "type=ring|arc|cross|line"),
            When(F("arc_start", "arc start", 0, -360, 720), "type=arc"), When(F("arc_end", "arc end", 270, -360, 720), "type=arc"),
            When(PickXY(XY("from", "from", json::array({576, 540}), 0, 4096)), "type=line"), When(PickXY(XY("to", "to", json::array({1344, 540}), 0, 4096)), "type=line"),
            Div("Look"), B("fill", "fill", true), Col4("fill_color", "fill colour", json::array({1, 1, 1, 1})),
            F("stroke_width", "stroke width", 0, 0, 200), Col4("stroke_color", "stroke colour", json::array({1, 0.6, 0.15, 1})), F("softness", "edge softness", 1, 0.3, 200),
            Div("Trim"), F("trim_start", "start", 0, 0, 1), F("trim_end", "end", 1, 0, 1, "Animate to draw the shape on, clockwise from 12 o'clock"), F("trim_offset", "offset", 0, -1, 1)}),
            "A crisp vector shape: rectangle (rounded), ellipse, polygon, star, ring, arc, cross or line, filled and / or stroked, with trim to draw it on."});
        d.push_back({"Bars", "MoGraph", gen({box("area", "area", json::array({192, 108, 1728, 486}), "Where the bars stand"), I("count", "bars", 32, 1, 512),
            F("gap", "gap", 0.3, 0, 0.95), C("orientation", "orientation", "vertical", {"vertical", "horizontal"}), B("mirror", "mirror (grow both ways)", false),
            C("motion", "motion", "noise", {"noise", "random", "sine"}), F("speed", "speed", 1, 0, 20), F("smoothness", "neighbour likeness", 0.15, 0.01, 2),
            F("minimum", "minimum", 0.05, 0, 1), F("maximum", "maximum", 1, 0, 1), B("peaks", "peak markers", true),
            Col4("color_low", "colour at the bottom", json::array({0.1, 0.7, 1, 1})), Col4("color_high", "colour at the top", json::array({1, 0.35, 0.6, 1})), I("seed", "seed", 0, 0, 1000)}),
            "Animated bars: an equaliser or a data readout, driven by noise, random jumps or a sine."});
        d.push_back({"BoxGrid", "MoGraph", gen(seedRate({box("area", "area", json::array({1056, 594, 1824, 972}), "Where the grid sits"), I("columns", "columns", 12, 1, 200),
            I("rows", "rows", 8, 1, 200), F("gap", "gap (px)", 6, 0, 100), F("corner", "corner radius", 2, 0, 50), F("line_width", "outline width", 1.5, 0.3, 20),
            F("fill_chance", "filled", 0.35, 0, 1), F("outline_chance", "outlined", 0.35, 0, 1), F("accent_chance", "accent", 0.06, 0, 1),
            Col4("color", "colour", json::array({0.35, 0.8, 1, 0.85})), Col4("accent_color", "accent colour", json::array({1, 0.45, 0.2, 1}))}, 4)),
            "A grid of HUD cells that flicker between filled, outlined, accented and empty."});
        d.push_back({"Scatter", "MoGraph", {box("area", "area", "$box", "Where the copies are scattered"), I("count", "count", 60, 0, 20000),
            XY("scale", "scale min / max", json::array({0.2, 0.6}), 0, 10), XY("rotation", "rotation min / max", json::array({-180, 180}), -360, 360),
            XY("opacity", "opacity min / max", json::array({0.5, 1}), 0, 1), XY("drift", "drift (px/s)", json::array({0, 40}), -2000, 2000),
            F("spin", "spin (deg/s)", 20, -720, 720), Div("Without a sprite"), F("dot_size", "dot size", 12, 0.5, 500), Col4("color", "dot colour", json::array({1, 1, 1, 1})),
            I("seed", "seed", 0, 0, 1000)},
            "Copies of the sprite input (or soft dots) scattered over an area, each with its own size, angle and opacity, drifting and spinning."});
        d.push_back({"Radar", "MoGraph", gen({PickXY(XY("center", "center", "$center", 0, 4096)), F("radius", "radius", 300, 4, 4000), I("rings", "rings", 4, 0, 50),
            F("line_width", "line width", 1.5, 0.3, 20), I("ticks", "ticks", 72, 0, 720), I("major_every", "long tick every", 6, 1, 100), F("tick_length", "tick length", 10, 0, 200),
            B("crosshair", "crosshair", true), B("sweep", "sweep", true), F("sweep_speed", "sweep speed (turns/s)", 0.4, -10, 10), F("sweep_trail", "sweep trail (deg)", 70, 1, 360),
            I("blips", "contacts", 6, 0, 100), Col4("color", "colour", json::array({0.3, 1, 0.6, 1})), F("glow", "glow", 0.4, 0, 4), I("seed", "seed", 0, 0, 1000)}),
            "A radar or targeting HUD: rings, tick marks, a crosshair, a rotating sweep and contacts that light up as it passes."});
        d.push_back({"Waveform", "MoGraph", gen({box("area", "area", json::array({192, 378, 1728, 702}), "Where the trace runs"),
            C("type", "signal", "sine", {"sine", "noise", "square", "heartbeat"}), I("lines", "lines", 1, 1, 16), F("amplitude", "amplitude", 0.35, 0, 1),
            F("frequency", "cycles across", 3, 0.1, 100), F("speed", "speed", 1, -20, 20), F("line_offset", "offset between lines", 0.08, -1, 1),
            F("thickness", "thickness", 2, 0.3, 50), F("glow", "glow", 0.5, 0, 4), Col4("color", "colour", json::array({0.3, 1, 0.8, 1})), I("seed", "seed", 0, 0, 1000)}),
            "An oscilloscope trace: sine, noise, square or a heartbeat, scrolling, with glow and echo lines."});
        d.push_back({"FlowLines", "MoGraph", gen({F("angle", "direction", 0, -180, 180), F("spacing", "lane spacing", 14, 1, 400), F("width", "line width", 2, 0.3, 100),
            F("dash_length", "streak length", 160, 1, 4000), F("gap", "gap", 220, 0, 4000), F("speed", "speed (px/s)", 300, -5000, 5000),
            F("speed_variance", "speed variance", 0.5, 0, 1), F("wobble", "wobble (px)", 6, 0, 200), F("wobble_length", "wobble length", 300, 1, 4000),
            F("density", "density", 0.6, 0, 1), Col4("head_color", "head colour", json::array({1, 1, 1, 1})), Col4("tail_color", "tail colour", json::array({0.1, 0.5, 1, 1})),
            I("seed", "seed", 0, 0, 1000)}),
            "Streaks of light flowing in lanes: data streams, warp lines, sci-fi flow patterns."});
        d.push_back({"PatternGrid", "MoGraph", gen({C("type", "pattern", "hex", {"hex", "grid", "squares", "dots", "crosses", "lines", "triangles", "checker"}),
            F("cell_size", "cell size", 48, 4, 1000), F("line_width", "line width", 1.5, 0.3, 50), F("base", "resting brightness", 0.15, 0, 1),
            F("reveal", "reveal threshold", 0.5, 0, 1), F("reveal_size", "reveal size (cells)", 6, 1, 100), F("reveal_speed", "reveal speed", 0.5, -10, 10),
            F("accent_chance", "accent", 0.04, 0, 1), Col4("color", "colour", json::array({0.35, 0.85, 1, 1})), Col4("accent_color", "accent colour", json::array({1, 0.5, 0.2, 1})),
            I("seed", "seed", 0, 0, 1000)}),
            "A tiled HUD pattern (hexes, grid, squares, dots, crosses, lines, triangles, checker) whose cells light up as a noise drifts over them."});
        d.push_back({"NoisePattern", "MoGraph", gen({C("type", "type", "digital", {"digital", "static", "interference", "scan", "cells", "waves", "electric", "smoke"}),
            F("size", "size", 80, 1, 2000), F("speed", "speed", 1, -20, 20), F("contrast", "contrast", 1, 0, 10), F("brightness", "brightness", 0, -1, 1),
            F("color_split", "colour split (px)", 0, 0, 200, "Red, green and blue from noise offset along the split angle"), F("split_angle", "split angle", 0, -180, 180),
            Col4("color_low", "low colour", json::array({0, 0, 0, 1})), Col4("color_high", "high colour", json::array({0.3, 0.9, 1, 1})),
            B("alpha_from_luminance", "alpha from brightness", false), I("seed", "seed", 0, 0, 1000)}),
            "Stylised noise for screens and overlays: digital blocks, static, interference, scan noise, cells, waves, electric, smoke, with colour splitting."});
        d.push_back({"CodeRain", "MoGraph", gen({F("column_width", "column width", 18, 4, 200), F("glyph_size", "glyph size", 18, 4, 200),
            C("characters", "characters", "hex", {"hex", "binary", "digits", "letters", "symbols", "custom"}), When(S("custom", "custom characters", "01"), "characters=custom"),
            F("speed", "speed (px/s)", 220, 0, 5000), F("speed_variance", "speed variance", 0.6, 0, 1), I("trail", "trail (glyphs)", 18, 1, 200),
            F("density", "density", 0.7, 0, 1), F("flip_rate", "glyph changes per second", 6, 0, 60),
            Col4("head_color", "head colour", json::array({0.85, 1, 0.9, 1})), Col4("trail_color", "trail colour", json::array({0.1, 0.9, 0.35, 1})),
            File("font", "font"), I("seed", "seed", 0, 0, 1000)}),
            "Columns of characters raining down the screen, bright at the head and fading behind."});
        // film looks
        auto burnLook = [](std::vector<KnobDef> k) {
            std::vector<KnobDef> r = {I("sites", "burn sites", 3, 1, 32), I("seed", "seed", 0, 0, 1000),
                                      F("scale", "noise size (px)", 200, 4, 4000), F("roughness", "roughness", 0.6, 0, 2, "How ragged the burn front is"),
                                      F("evolve", "evolve", 0.5, 0, 5, "How fast the front crawls on its own"),
                                      Div("edge"), F("edge_width", "glowing edge (px)", 30, 0, 500), F("edge_brightness", "edge brightness", 1.5, 0, 10),
                                      Col4("hot_color", "hot colour", json::array({1, 0.9, 0.6, 1})), Col4("burn_color", "burn colour", json::array({1, 0.42, 0.08, 1})),
                                      F("char_width", "scorch (px)", 60, 0, 1000), Col4("char_color", "scorch colour", json::array({0.1, 0.04, 0.015, 1})),
                                      F("glow", "glow", 1, 0, 10), Same(F("glow_size", "size (px)", 80, 1, 2000)), F("flicker", "flicker", 0.2, 0, 1)};
            r.insert(r.begin(), k.begin(), k.end());
            return r;
        };
        d.push_back({"FilmBurn", "Stylize",
            withMask(burnLook({F("progress", "progress", 0.5, 0, 1, "0: untouched, 1: burned right through. Animate it"),
                               C("hole", "burned through to", "white", {"white", "black", "transparent"}),
                               When(F("hole_brightness", "brightness", 1, 0, 10), "hole=white")})),
            "Film burning in the gate: holes start at a few spots and spread with progress, with a glowing edge, scorch and flicker."});
        // Psychic Rendering: motion-coupled looks that grow out of the plate
        d.push_back({"FlowBreath", "Stylize",
            withMask({F("strength", "displacement (px)", 6, 0, 100, "How far surfaces are pushed around"),
                      F("flow_scale", "flow scale (px)", 180, 4, 4000, "Size of the swirls"),
                      F("flow_speed", "flow speed", 0.3, 0, 5, "How fast the swirls evolve (per second)"),
                      F("octaves", "detail octaves", 2, 1, 6, "Finer swirls layered on top"), I("seed", "seed", 0, 0, 1000),
                      Div("detail lock"),
                      F("detail_lock", "detail lock", 0.7, 0, 1, "1: only textured areas (foliage, bark, fabric) breathe; flat ones (sky) hold still"),
                      F("detail_size", "detail size (px)", 4, 1, 50, "The window texture is measured over"),
                      F("detail_gain", "detail gain", 12, 0.5, 100, "How little texture counts as textured"),
                      Div("flow adhesion"),
                      F("adhesion", "flow adhesion", 1, 0, 1, "With vectors (MotionVectors) on the vectors input: 1 = the swirls ride on moving surfaces, 0 = they stay on the screen"),
                      I("reference", "reference frame", 1, -100000, 100000), I("reanchor", "re-anchor every (frames)", 48, 0, 10000),
                      C("view", "view", "result", {"result", "displacement", "detail mask"}),
                      Width(C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic", "keys", "lanczos4"}), 110)}),
            "Surfaces breathe: the plate is gently pushed around by curl noise that rides along with the plate's motion (connect "
            "MotionVectors to the vectors input), strongest where there is texture, so foliage and fabric ripple while the sky holds."});
        d.push_back({"FractalFold", "Stylize",
            withMask({I("symmetry", "symmetry (N)", 6, 1, 64), F("tile_size", "tile size (px)", 0, 0, 4000, "0: one kaleidoscope around the centre; above 0: a grid of them"),
                      F("rotation", "rotation", 0, -360, 360), PickXY(XY("center", "center", "$center", 0, 4096)),
                      I("iterations", "iterations", 3, 1, 12), F("fold_scale", "fold scale", 1.6, 1, 4, "How much each fold grows the pattern"),
                      F("fold_offset", "fold offset", 0.3, -2, 2), F("zoom", "zoom", 1, 0.05, 20),
                      Div("where it shows"),
                      C("drive", "driven by", "detail", {"detail", "luminance", "everywhere"}),
                      F("detail_threshold", "threshold", 0.3, 0, 1), F("softness", "softness", 0.25, 0, 1),
                      F("detail_size", "detail size (px)", 4, 1, 50),
                      C("view", "view", "result", {"result", "weight"}),
                      Width(C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic", "keys", "lanczos4"}), 110)}),
            "Kaleidoscopic geometry folded out of the plate's own texture: recursive polar folds around a centre or on a grid of "
            "tiles, mixed back in where the plate has detail (or brightness), so patterns emerge from the surfaces."});
        d.push_back({"SpectralPhase", "Stylize",
            withMask({F("chromatic_split", "chromatic split (px)", 4, 0, 50, "How far red and blue are pulled apart, along swirling noise"),
                      F("split_scale", "split scale (px)", 240, 4, 4000, "Size of the swirls the split follows"),
                      F("flow_speed", "split evolve", 0.2, 0, 5), I("seed", "seed", 0, 0, 1000),
                      Div("phase (OKLCH: lightness is kept)"),
                      F("hue_shift", "hue swing (deg)", 60, 0, 180), F("phase_frequency", "phase frequency", 2, 0, 20, "Hue bands across the lightness range"),
                      F("phase_speed", "phase speed", 0.25, -5, 5, "Cycles per second"),
                      F("chroma_boost", "chroma boost", 1.3, 0, 4), F("luma_coupling", "luma coupling", 0.7, 0, 1, "1: the phase follows lightness; 0: the whole frame turns together")}),
            "Organic chromatic dispersion: red and blue drift apart along swirling noise, then hue and chroma swing in OKLCH with a "
            "phase that follows the plate's lightness and time, keeping lightness itself. Assumes a linear Rec.709 working space."});
        d.push_back({"TemporalTracer", "Time",
            withMask({I("trail_length", "trail length (frames)", 8, 1, 24), F("decay", "decay", 0.75, 0, 1, "Each frame back is this much weaker (exponential); the trail is normalised so it never adds more than intensity x one copy"),
                      C("decay_curve", "decay curve", "exponential", {"exponential", "linear"}),
                      F("velocity_threshold", "velocity threshold (px/frame)", 1.5, 0, 50, "With vectors (MotionVectors): only pixels moving faster than this leave trails"),
                      F("velocity_softness", "softness (px/frame)", 1, 0, 50),
                      Col4("trail_tint", "trail tint", json::array({1, 1, 1, 1})), F("phase_shift", "phase shift (deg / frame)", 20, -180, 180, "Hue turn per frame back"),
                      F("intensity", "intensity", 1, 0, 4), C("blend", "blend", "add", {"add", "screen", "max"})}),
            "Luminous trails behind moving things only: earlier frames weighted by decay and by how fast each pixel was moving "
            "(connect MotionVectors to the vectors input), so a still background stays sharp. Each step back can turn in hue."});
        d.push_back({"FilmBurnTransition", "MoGraph", trans(burnLook({})),
            "A burns away to reveal B: the cut is hidden in a spreading film burn."});
        auto leak = [](std::vector<KnobDef> k) {
            std::vector<KnobDef> r = {I("count", "leaks", 4, 1, 24), I("seed", "seed", 0, 0, 1000),
                                      C("from", "from", "left", {"anywhere", "left", "right", "top", "bottom", "corners"}),
                                      F("size", "size (x height)", 0.6, 0.01, 4), F("stretch", "stretch", 1.8, 0.05, 10), F("angle", "angle", 20, -180, 180),
                                      F("intensity", "intensity", 0.6, 0, 10), F("speed", "speed", 0.3, 0, 10), F("drift", "drift", 0.25, 0, 2),
                                      F("breathe", "breathe", 0.5, 0, 1, "How much each leak brightens and fades over time"),
                                      Col4("color1", "colours", json::array({1, 0.45, 0.1, 1})), Same(Col4("color2", "", json::array({1, 0.12, 0.08, 1})), true),
                                      Same(Col4("color3", "", json::array({1, 0.8, 0.35, 1})), true)};
            r.insert(r.end(), k.begin(), k.end());
            return r;
        };
        {
            d.push_back({"LightLeak", "Stylize", gen(leak({})), "Soft warm light spilling onto the frame from one side, drifting and breathing. Goes over the bg (or screens, or adds)."});
        }
        d.push_back({"LightLeakDissolve", "MoGraph",
            trans(leak({Div("dissolve"), F("dissolve_width", "dissolve width", 0.4, 0.01, 1), F("flash", "flash", 0.15, 0, 4),
                        C("blend", "light blend", "screen", {"screen", "add"})})),
            "A dissolve hidden under a flare of leaked light that peaks at the middle."});
        d.push_back({"Dust", "Stylize",
            withMask({F("specks", "specks per frame", 20, 0, 2000), F("size", "speck size (px)", 3, 0.3, 100), F("size_variance", "size variance", 0.7, 0, 1),
                      F("hairs", "hairs per frame", 3, 0, 200), F("hair_length", "hair length (px)", 40, 2, 1000), F("hair_width", "hair width (px)", 1, 0.1, 20),
                      I("scratches", "scratches", 1, 0, 20), F("scratch_width", "scratch width (px)", 1.5, 0.1, 20),
                      F("scratch_opacity", "scratch opacity", 0.5, 0, 1), I("scratch_life", "scratch life (frames)", 48, 1, 10000),
                      Div(""), C("polarity", "dirt is", "dark", {"dark", "light", "mixed"}), F("opacity", "opacity", 0.9, 0, 1),
                      F("softness", "softness (px)", 0.7, 0.05, 20), I("hold", "hold (frames)", 1, 1, 100), I("seed", "seed", 0, 0, 1000),
                      F("weave", "gate weave (px)", 0, 0, 20, "The whole picture drifts a little, like film in a projector gate")}),
            "Dust, hairs and scratches on the print, new every frame (dark: dirt on the print, light: dirt on the negative)."});
        d.push_back({"WhipTransition", "MoGraph",
            trans({F("angle", "angle", 0, -180, 180, "The whip's direction (animate or link it to a Tracker with an expression)"),
                   F("distance", "distance (frames across)", 1, 0.1, 10), F("overshoot", "overshoot", 0.3, 0, 2, "B swings past and settles back"),
                   F("shutter", "shutter", 0.5, 0, 4), I("samples", "blur samples", 24, 1, 128), F("crossfade", "crossfade", 0.06, 0, 0.5),
                   C("edges", "edges", "repeat", {"repeat", "mirror", "clamp", "black"})}),
            "A whip pan: A flies off along the angle, B flies in from the other side with motion blur, overshoots and settles."});
        d.push_back({"PrismLens", "Stylize",
            withMask({I("facets", "facets", 3, 1, 12), F("spread", "spread (px)", 120, 0, 2000), F("angle", "angle", 90, -180, 180),
                      PickXY(XY("center", "centre", "$center", 0, 4096)), F("copy_scale", "copy magnification", 1.03, 0.5, 2),
                      F("dispersion", "dispersion", 0.15, 0, 1, "Red, green and blue of each copy shifted by different amounts"),
                      F("copy_opacity", "copy opacity", 0.6, 0, 1), F("centre", "centre image", 1, 0, 1),
                      C("blend", "blend", "average", {"average", "add"})}),
            "Shooting through a faceted prism: the picture with refracted, colour-split copies around it."});
        d.push_back({"LCDScreen", "MoGraph", withMask({F("pixel_size", "screen pixel size", 6, 1, 100, "The screen's pixel pitch in output pixels"),
            C("layout", "subpixels", "RGB stripes", {"RGB stripes", "BGR stripes", "dots", "none"}), F("gap", "gap", 0.15, 0, 0.45),
            F("grid_darkness", "gap darkness", 0.6, 0, 1), F("subpixel_strength", "subpixel strength", 1, 0, 1), F("brightness", "brightness", 3, 0, 8),
            B("pixelate", "pixelate to the screen's pixels", true)}),
            "The picture as a screen shows it close up: pixels made of red, green and blue subpixels with dark gaps; fades to an even tone when too small to resolve (no moire)."});
    }
    d.push_back({"EdgeClean", "Keyer",
                 withMask({C("remove", "remove", "light outline", {"light outline", "dark outline", "both"}),
                           F("size", "size", 4, 0.5, 50, "How far the clean colour from inside the edge is spread outward (px)"),
                           F("erode", "erode", 1, 0, 20, "How far inside the edge the clean colour is taken from (px)"),
                           F("core_threshold", "core threshold", 0.95, 0.1, 1, "Matte values above this count as solid core"),
                           Tip(C("method", "method", "per channel", {"per channel", "luminance"}), "per channel: each channel held to the inside colour (the rim takes the subject's colour); luminance: only brightness, so the edge keeps its own hue (coloured hair detail)"),
                           F("tolerance", "tolerance", 0, 0, 0.5, "How much brighter (or darker) than the inside an edge pixel may stay"),
                           F("amount", "amount", 1, 0, 1), B("premultiplied", "premultiplied", true),
                           Width(S("matte_channel", "matte channel", "A"), 110), Same(B("matte_invert", "invert", false)),
                           C("output", "output", "result", {"result", "edge band", "fix"})}),
                 "Takes out the light (or dark) outline a key leaves around its edge: in the edge band each pixel is held to the "
                 "colour just inside the matte. Input: the keyed image (premultiplied); matte: an optional matte to use instead of "
                 "its alpha. output > edge band shows where it works, fix shows what changed (x10)."});
    d.push_back({"Despill", "Keyer",
                 {C("screen", "screen", "green", {"green", "blue"}), C("limit", "limit", "average", {"average", "max", "min"}),
                  F("amount", "amount", 1, 0, 2), B("restore_luminance", "restore luminance", false),
                  B("spill_to_alpha", "write the spill to alpha", false)},
                 "Limits the screen channel to the other two."});
    // ---------------------------------------------------------------- Time
    d.push_back({"FrameHold", "Time", {I("first_frame", "first frame", 1, 0, 10000), I("increment", "increment", 0, 0, 100)}, ""});
    d.push_back({"TimeOffset", "Time", {I("offset", "time offset (frames)", 0, -1000, 1000)}, ""});
    d.push_back({"AddTimeCode", "Time",
                 {S("startcode", "start code", "01:00:00:00"), F("fps", "fps", 0, 0, 120, "frames per second of the timecode (0: the project's)"),
                  B("use_frame", "start frame", false), I("frame", "frame", 1, -100000, 100000)},
                 "Stamps a timecode on the frames: the start code on the project's first frame (or the given frame), "
                 "counting up from there. Write puts it in the header of EXR files."});
    d.push_back({"SetMetadata", "Time",
                 {Txt("set", "set", "One \"key = value\" a line, e.g. shot = sh010 or exr/lens = 35. A value that reads as JSON "
                                    "(a number, [1, 2], \"text\") keeps its type; anything else is text"),
                  Txt("remove", "remove", "One key a line; a trailing * removes every key starting with what comes before it")},
                 "Sets or removes metadata on the frames passing through: one key = value a line (the viewer's Metadata "
                 "window copies rows in that form: right-click or Ctrl+C). Write puts it in EXR headers "
                 "(exr/<name> as <name>); the viewer's Metadata window lists it."});
    d.push_back({"CopyMetadata", "Time",
                 {C("mode", "mode", "merge, meta wins", {"merge, meta wins", "merge, keep image's", "replace", "remove all"})},
                 "The image input's pixels, with metadata from the meta input (e.g. the original plate's, just before a Write): "
                 "merged (the meta input or the image winning where both have a key), replacing it, or all removed."});
    {
        const std::vector<std::string> edge = {"hold", "loop", "bounce", "black"};
        d.push_back({"Retime", "Time",
                     {Field(F("input.first", "input range", 1, -100000, 100000), 70), Same(Field(F("input.last", "", 100, -100000, 100000), 70), true),
                      Field(F("output.first", "output range", 1, -100000, 100000), 70), Same(Field(F("output.last", "", 100, -100000, 100000), 70), true),
                      F("speed", "speed", 1, -4, 4, "Used when there's no output end"), B("reverse", "reverse", false),
                      C("filter", "filter", "box", {"none", "box"}), Width(C("before", "before", "hold", edge), 90),
                      Same(Width(C("after", "after", "hold", edge), 90))},
                     "Stretches the input range over the output range (or plays it at a speed); between frames: nearest or blended."});
        d.push_back({"TimeWarp", "Time",
                     {F("lookup", "input frame", 1, -100000, 100000, "Animate it: the input frame shown at each frame"), C("filter", "filter", "none", {"none", "box"})},
                     "Shows the input frame given by the (animated) lookup at each frame: speed ramps, freezes, reverses."});
        d.push_back({"FrameRange", "Time",
                     {Field(I("first_frame", "frame range", 1, -100000, 100000), 70), Same(Field(I("last_frame", "", 100, -100000, 100000), 70), true),
                      C("outside", "outside", "pass through", {"pass through", "black"})},
                     "Sets the clip's frame range (timeline, Writes, AppendClip)."});
        d.push_back({"TimeClip", "Time",
                     {Field(I("first", "clip range", 1, -100000, 100000), 70), Same(Field(I("last", "", 100, -100000, 100000), 70), true),
                      Field(I("frame", "start at", 1, -100000, 100000), 70), Width(C("before", "before", "hold", edge), 90),
                      Same(Width(C("after", "after", "hold", edge), 90)), I("fadeIn", "fade in", 0, 0, 100), I("fadeOut", "fade out", 0, 0, 100),
                      B("reverse", "reverse", false)},
                     "Trims the clip to a range and places it at a start frame, with fades."});
        d.push_back({"AppendClip", "Time",
                     {Field(I("firstFrame", "first frame", 1, -100000, 100000), 70), I("fadeIn", "fade in", 0, 0, 100), I("fadeOut", "fade out", 0, 0, 100),
                      I("dissolve", "cross dissolve", 0, 0, 100), Width(C("before", "before", "black", {"black", "hold"}), 90),
                      Same(Width(C("after", "after", "black", {"black", "hold"}), 90))},
                     "Plays its inputs one after another, each over its own frame range."});
        d.push_back({"FrameBlend", "Time",
                     {I("numframes", "frames", 5, 1, 64), B("userange", "use a fixed range", false),
                      When(Field(I("startframe", "from", 1, -100000, 100000), 70), "userange=true"),
                      When(Same(Field(I("endframe", "to", 10, -100000, 100000), 70)), "userange=true")},
                     "Averages neighbouring frames (or a fixed range): smooths noise on still shots, clean plates."});
        d.push_back({"TimeBlur", "Time",
                     {I("divisions", "divisions", 8, 1, 128), F("shutter", "shutter", 0.5, 0, 2),
                      Width(C("shutteroffset", "shutter offset", "start", {"centred", "start", "end", "custom"}), 100),
                      Same(EnableIf(F("shuttercustomoffset", "", 0, -1, 1), "shutteroffset=custom"), true)},
                     "Motion blur for anything animated upstream: the tree rendered at several moments across the shutter."});
        d.push_back({"TemporalMedian", "Time", {I("radius", "frames each side", 1, 1, 5), F("core", "keep differences below", 0, 0, 1)},
                     "The median of the frames around each frame: removes flashes, dust and specks that last a frame."});
        d.push_back({"NoTimeBlur", "Time", {C("rounding", "rounding", "floor", {"floor", "round", "ceil"})},
                     "Whole frames only: the input at the frame rounded (sub-frame renders from motion blur upstream)."});
        d.push_back({"Add32Pulldown", "Time",
                     {Field(I("start_frame", "start frame", 1, -100000, 100000), 70), I("phase", "phase", 0, 0, 4),
                      C("field_order", "field order", "upper first", {"upper first", "lower first"})},
                     "24 to 30 fps: every 4 frames become 5, two of them made of fields."});
        d.push_back({"Remove32Pulldown", "Time",
                     {Field(I("start_frame", "start frame", 1, -100000, 100000), 70), I("phase", "phase", 0, 0, 3),
                      C("field_order", "field order", "upper first", {"upper first", "lower first"})},
                     "30 to 24 fps: the 3:2 pulldown taken out, the split frame rebuilt from its fields."});
    }
    d.push_back({"FlowRetime", "Time", retimeKnobs(false),
                 "Retimes with optical flow: slow motion, speed ramps, frame-rate changes, motion blur."});
    d.push_back({"RIFE", "Time", retimeKnobs(true),
                 "Retimes with the RIFE neural network: cleaner in-betweens than FlowRetime on hard motion. Uses the GPU when there is one."});
    // ---------------------------------------------------------------- Channel
    d.push_back({"Shuffle", "Channel",
                 {J("mapping", "mapping", json::array(),
                    "[[\"out\", \"src\"], ...]  src: a channel, in2:<channel>, 0 or 1")},
                 "Rearranges channels. Unmapped channels pass through."});
    d.push_back({"LayerRouter", "Channel",
                 {J("layers", "layers", json::array(),
                    "[{\"name\": \"beauty\", \"channels\": [[\"red\", \"2:R\"], ...]}, ...]  source: <input>:<channel> (inputs from 1), black or white"),
                  C("others", "other layers of 1", "keep", {"keep", "drop"}), J("drop", "dropped", json::array(), "layers of input 1 that don't pass")},
                 "Rewires, renames and combines layers and channels from any number of inputs."});
    d.push_back({"PassRemainder", "Channel", {Tip(C("view_layer", "view layer", "", {}), "Whose passes and Combined: the input's view layers that have light passes")},
                 "What a CG render's light passes leave out of its Combined pass (what denoising changed, light that has no pass). "
                 "BlenderRead adds it last, so the passes come to exactly the render."});
    d.push_back({"Copy", "Channel",
                 withMask({InfoRow("copy_rows", "Copy channel"), Ch("layer_copy", "channels", "none"),
                           Width(C("bbox", "set bbox to", "B", {"B", "A", "union", "intersection"}), 110)}),
                 "Copies channels from A into B: up to four channel rows, and whole layers with 'channels'."});
    d.push_back({"AddChannels", "Channel",
                 {S("channels", "channels", "mask"), S("channels2", "and", ""), S("channels3", "and", ""), S("channels4", "and", ""),
                  F("color", "fill value", 0, 0, 1)},
                 "Adds channels (filled with the value): rgba, depth, mask, motion, a layer name (diffuse -> diffuse.R G B A) or full names."});
    d.push_back({"ChannelMerge", "Channel",
                 withMask({S("A", "A channel", "A"),
                           C("operation", "operation", "union", {"union", "plus", "minus", "from", "absminus", "multiply", "intersect", "in",
                                                                  "divide", "out", "stencil", "max", "min", "xor", "screen", "average"}),
                           S("B", "B channel", "A"), S("output", "output", "A")}),
                 "Combines one channel of A with one of B (union, intersect, stencil...) into the output channel."});
    d.push_back({"Remove", "Channel", {C("operation", "operation", "remove", {"remove", "keep"}), Ch("channels", "channels", "none")}, ""});
    // ---------------------------------------------------------------- Color
    d.push_back({"Grade", "Color",
                 colorMask({Ch("channels", "channels", "rgb"), Col("blackpoint", "blackpoint", 0, -1, 1),
                            Col("whitepoint", "whitepoint", 1), Col("lift", "lift", 0, -1, 1), Col("gain", "gain", 1),
                            Col("multiply", "multiply", 1), Col("offset", "offset", 0, -1, 1), Col("gamma", "gamma", 1, 0.2, 5),
                            Width(Tip(C("order", "lift / gain", "together", {"together", "lift, then gain"}),
                                      "together: lift is where black lands and gain where white lands, so a gain below the lift turns\n"
                                      "the picture over. lift, then gain: the picture is lifted first and the result multiplied by gain."),
                                  120),
                            B("reverse", "reverse", false), B("black_clamp", "black clamp", true),
                            Same(B("white_clamp", "white clamp", false))}),
                 ""});
    {
        std::vector<KnobDef> k = ccRange("");
        for (const char* r : {"shadows", "midtones", "highlights"}) {
            auto rr = ccRange(r);
            k.insert(k.end(), rr.begin(), rr.end());
        }
        k.insert(k.begin(), Ch("channels", "channels", "rgb"));
        d.push_back({"ColorCorrect", "Color", colorMask(k), ""});
    }
    d.push_back({"Saturation", "Color",
                 colorMask({Ch("channels", "channels", "rgb"), F("saturation", "saturation", 1, 0, 4),
                            Width(C("mode", "luminance math", "Rec 709", {"Rec 709", "CCIR 601", "Average", "Maximum"}), 120)}),
                 ""});
    d.push_back({"Multiply", "Color", colorMask({Ch("channels", "channels", "rgb"), Col("value", "value", 1)}), ""});
    d.push_back({"Add", "Color", colorMask({Ch("channels", "channels", "rgb"), Col("value", "value", 0, -1, 1)}), ""});
    d.push_back({"Gamma", "Color", colorMask({Ch("channels", "channels", "rgb"), Col("value", "value", 1, 0.2, 5)}), ""});
    d.push_back({"Invert", "Color", colorMask({Ch("channels", "channels", "rgb")}), ""});
    d.push_back({"Clamp", "Color", colorMask({Ch("channels", "channels", "rgba"), Col("minimum", "minimum", 0, -1, 1), Col("maximum", "maximum", 1)}), ""});
    d.push_back({"Exposure", "Color",
                 colorMask({Ch("channels", "channels", "rgb"), C("mode", "adjust in", "stops", {"stops", "densities", "cineon"}),
                            Col("value", "exposure", 0, -4, 4)}),
                 "Brightens or darkens in photographic stops (or printing densities / Cineon code values): x 2^stops."});
    d.push_back({"ColorLookup", "Color",
                 colorMask({Ch("channels", "channels", "rgba"),
                            {"lut", "curves", Knob::Curves,
                             json::object({{"master", json::array({json::array({0, 0}), json::array({1, 1})})}, {"red", json::array({json::array({0, 0}), json::array({1, 1})})}, {"green", json::array({json::array({0, 0}), json::array({1, 1})})}, {"blue", json::array({json::array({0, 0}), json::array({1, 1})})}, {"alpha", json::array({json::array({0, 0}), json::array({1, 1})})}}),
                             0, 1, {"master", "red", "green", "blue", "alpha"}, ""}}),
                 "Curves: each channel through its curve, after the master curve."});
    d.push_back({"HueCorrect", "Color",
                 colorMask({Ch("channels", "channels", "rgb"),
                            {"hue", "hue curves", Knob::Curves,
                             json::object({{"sat", json::array({json::array({0, 1}), json::array({1, 1}), json::array({2, 1}), json::array({3, 1}), json::array({4, 1}), json::array({5, 1})})}, {"lum", json::array({json::array({0, 1}), json::array({1, 1}), json::array({2, 1}), json::array({3, 1}), json::array({4, 1}), json::array({5, 1})})}, {"red", json::array({json::array({0, 1}), json::array({1, 1}), json::array({2, 1}), json::array({3, 1}), json::array({4, 1}), json::array({5, 1})})}, {"green", json::array({json::array({0, 1}), json::array({1, 1}), json::array({2, 1}), json::array({3, 1}), json::array({4, 1}), json::array({5, 1})})}, {"blue", json::array({json::array({0, 1}), json::array({1, 1}), json::array({2, 1}), json::array({3, 1}), json::array({4, 1}), json::array({5, 1})})},
                                           {"r_sup", json::array({json::array({0, 1}), json::array({1, 1}), json::array({2, 1}), json::array({3, 1}), json::array({4, 1}), json::array({5, 1})})}, {"g_sup", json::array({json::array({0, 1}), json::array({1, 1}), json::array({2, 1}), json::array({3, 1}), json::array({4, 1}), json::array({5, 1})})}, {"b_sup", json::array({json::array({0, 1}), json::array({1, 1}), json::array({2, 1}), json::array({3, 1}), json::array({4, 1}), json::array({5, 1})})}, {"sat_thrsh", json::array({json::array({0, 0}), json::array({1, 0}), json::array({2, 0}), json::array({3, 0}), json::array({4, 0}), json::array({5, 0})})}}),
                             0, 6, {"sat", "lum", "red", "green", "blue", "r_sup", "g_sup", "b_sup", "sat_thrsh"},
                             "Along the bottom: the hue (red 0, yellow 1, green 2, cyan 3, blue 4, magenta 5)"}}),
                 "Changes saturation, brightness and each channel by hue; the _sup curves suppress a channel (spill) at "
                 "chosen hues; sat_thrsh leaves pixels below that saturation alone."});
    d.push_back({"HSVTool", "Color",
                 colorMask({Ch("channels", "channels", "rgb"), Div("Hue"), F("hue_rotation", "rotation", 0, -180, 180),
                            XY("hue_range", "range", json::array({0, 360}), 0, 360), F("hue_range_rolloff", "range rolloff", 0, 0, 180),
                            Div("Saturation"), F("saturation_adjust", "adjust", 1, 0, 4), XY("saturation_range", "range", json::array({0, 1}), 0, 1),
                            F("saturation_range_rolloff", "range rolloff", 0, 0, 1), Div("Brightness"), F("brightness_adjust", "adjust", 1, 0, 4),
                            XY("brightness_range", "range", json::array({0, 1}), 0, 4), F("brightness_range_rolloff", "range rolloff", 0, 0, 1)}),
                 "Rotates hue and scales saturation / brightness, only for pixels inside the hue, saturation and brightness ranges."});
    d.push_back({"SoftClip", "Color",
                 colorMask({Ch("channels", "channels", "rgb"), C("conversion", "conversion", "per channel", {"per channel", "preserve hue"}),
                            F("softclip_min", "softclip min", 0.5, 0, 2), F("softclip_max", "softclip max", 1, 0, 4)}),
                 "Rolls the highlights off above softclip min so nothing passes softclip max."});
    d.push_back({"ColorMatrix", "Color",
                 colorMask({Ch("channels", "channels", "rgb"), Comps(XYZ("matrix_r", "red", json::array({1, 0, 0}), -2, 2), {"R", "G", "B"}),
                            Comps(XYZ("matrix_g", "green", json::array({0, 1, 0}), -2, 2), {"R", "G", "B"}),
                            Comps(XYZ("matrix_b", "blue", json::array({0, 0, 1}), -2, 2), {"R", "G", "B"}), B("invert", "invert", false)}),
                 "Each output channel is a mix of the input's red, green and blue (a 3 x 3 matrix)."});
    d.push_back({"Posterize", "Color", colorMask({Ch("channels", "channels", "rgb"), F("Colors", "colors", 10, 2, 64)}),
                 "Reduces each channel to that many levels."});
    d.push_back({"MultiTone", "Color",
                 colorMask({Ch("channels", "channels", "rgb"), C("blend", "blend", "replace", {"replace", "keep luminance", "overlay"}),
                            Tip(C("axis", "positions are", "perceptual", {"perceptual", "linear"}),
                                "perceptual: 0.5 is a mid grey (about 0.22 linear); linear: positions are linear light"),
                            F("range_low", "brightness range", 0, -1, 4, "This brightness and below gets the first tone"),
                            Same(F("range_high", "to", 1, 0, 100)),
                            Div("shadows"), B("shadows_on", "on", true), Same(Col4("shadows_color", "colour", json::array({0.05, 0.08, 0.25, 1}))),
                            F("shadows_pos", "position", 0, 0, 1),
                            Div("midtones"), B("midtones_on", "on", true), Same(Col4("midtones_color", "colour", json::array({0.62, 0.36, 0.3, 1}))),
                            F("midtones_pos", "position", 0.5, 0, 1),
                            Div("highlights"), B("highlights_on", "on", true), Same(Col4("highlights_color", "colour", json::array({1, 0.95, 0.8, 1}))),
                            F("highlights_pos", "position", 1, 0, 1),
                            Div("extra"), B("extra_on", "on", false), Same(Col4("extra_color", "colour", json::array({0.3, 0.8, 0.7, 1}))),
                            F("extra_pos", "position", 0.75, 0, 1)}),
                 "Colours for shadows, midtones, highlights and an extra tone, each switchable, placed on the brightness axis."});
    d.push_back({"Toe", "Color", colorMask({Ch("channels", "channels", "rgb"), F("lift", "lift", 0, -0.5, 0.5)}),
                 "Lifts (or crushes) the blacks with a soft toe, leaving white where it is."});
    d.push_back({"RollOffContrast", "Color",
                 colorMask({Ch("channels", "channels", "rgb"), F("contrast", "contrast", 1, 0, 4), F("center", "center", 0.18, 0, 1),
                            F("soft_clip", "soft clip", 0, 0, 1, "How far below 1 the highlights start rolling off into 1"),
                            B("soft_lo", "keep blacks positive", true)}),
                 "Contrast about a centre (mid grey) with the highlights rolled off softly instead of clipping."});
    d.push_back({"CrossTalk", "Color",
                 colorMask({Ch("channels", "channels", "rgb"),
                            {"curves", "cross talk", Knob::Curves,
                             json::object({{"r_to_g", json::array({json::array({0, 0}), json::array({1, 0})})}, {"r_to_b", json::array({json::array({0, 0}), json::array({1, 0})})}, {"g_to_r", json::array({json::array({0, 0}), json::array({1, 0})})}, {"g_to_b", json::array({json::array({0, 0}), json::array({1, 0})})}, {"b_to_r", json::array({json::array({0, 0}), json::array({1, 0})})}, {"b_to_g", json::array({json::array({0, 0}), json::array({1, 0})})}}),
                             0, 1, {"r_to_g", "r_to_b", "g_to_r", "g_to_b", "b_to_r", "b_to_g"}, ""}}),
                 "Adds curves of each channel to the others (r += g_to_r(g) + b_to_r(b) ...): film-style channel cross talk."});
    d.push_back({"Histogram", "Color",
                 colorMask({Ch("channels", "channels", "rgb"), XY("input_range", "input range", json::array({0, 1}), 0, 1),
                            F("gamma", "gamma", 1, 0.2, 5), XY("output_range", "output range", json::array({0, 1}), 0, 1)}),
                 "Levels: the input range is stretched to the output range, with a gamma between."});
    d.push_back({"ClipTest", "Color",
                 colorMask({Ch("channels", "channels", "rgb"), F("lower", "lower", 0, -1, 1), F("upper", "upper", 1, 0, 4),
                            F("zebra_size", "stripe width", 8, 1, 50), B("animate", "animate the stripes", true)}),
                 "Zebra stripes where any channel is above upper (dark) or below lower (light)."});
    d.push_back({"PLogLin", "Color",
                 colorMask({Ch("channels", "channels", "rgb"), C("operation", "operation", "log2lin", {"log2lin", "lin2log"}),
                            F("linref", "linear reference", 0.18, 0, 1), F("logref", "log reference", 445, 0, 1023),
                            F("negativegamma", "negative gamma", 0.6, 0.1, 2), F("density", "density per code value", 0.002, 0.0001, 0.01)}),
                 "Josh Pines' log / linear conversion (mid grey 0.18 at code value 445)."});
    d.push_back({"OCIOLogConvert", "Color",
                 {C("operation", "operation", "lin to log", {"lin to log", "log to lin"}), CS("log_space", "log space", "compositing_log"),
                  B("unpremult", "unpremult", false), F("mix", "mix", 1, 0, 1)},
                 "Working space to the config's compositing log space (the compositing_log role) or back."});
    {
        std::vector<KnobDef> m = {Ch("channels", "channels", "rgb"), B("per_frame", "analyse every frame", false),
                                  When(Field(I("analysis_frame", "analysis frame", 1, -100000, 100000), 70), "per_frame=false"),
                                  When(Field(I("target_frame", "target frame", 1, -100000, 100000), 70), "per_frame=false")};
        auto mg = m;
        mg.push_back(C("method", "method", "histogram", {"histogram", "mean / deviation"}));
        d.push_back({"MatchGrade", "Color", colorMask(mg),
                     "Grades Source to match Target: each channel's histogram mapped onto the target's (the Reference input, "
                     "when connected, is analysed instead of Source)."});
        auto ct = m;
        ct.push_back(F("amount", "amount", 1, 0, 1));
        d.push_back({"ColorTransfer", "Color", colorMask(ct),
                     "Transfers Target's colour statistics (mean and spread in a perceptual space) onto Source."});
    }
    {
        std::vector<KnobDef> k = {
            C("direction", "direction", "match A to B", {"match A to B", "match B to A"}),
            C("mode", "match", "one grade", {"one grade", "shadows, mids, highlights"}),
            Div("how much of the match"),
            F("exposure", "exposure", 1, 0, 1, "1 matches the brightness, 0 leaves it"),
            F("contrast", "contrast", 1, 0, 1, "1 matches the spread from shadows to highlights, 0 leaves it"),
            F("colour", "colour", 1, 0, 1, "1 matches the colour cast (white balance), 0 leaves it"),
            F("saturation", "saturation", 1, 0, 1, "1 matches the saturation, 0 leaves it"),
            F("blacks", "blacks", 1, 0, 1, "1 matches the black level (haze, lifted blacks), 0 leaves it"),
            F("sharpness", "sharpness", 1, 0, 1, "1 softens or sharpens until the edges are as wide as the other's, 0 leaves them"),
            F("grain", "grain", 1, 0, 1, "1 adds grain like the other's (strength by brightness, size, colour), 0 adds none. Grain is never taken out"),
            Field(I("seed", "grain seed", 0, 0, 100000), 70),
            InfoRow("automatch", ""), InfoRow("automatch_colour", ""), InfoRow("automatch_detail", ""),
            Div("what is measured"),
            C("analyse", "analyse", "one frame", {"one frame", "whole shot", "every frame"}),
            When(Field(I("frame_a", "frame of A", 1, -100000, 100000), 70), "analyse=one frame"),
            When(Same(Field(I("frame_b", "frame of B", 1, -100000, 100000), 70)), "analyse=one frame"),
            When(Btn("automatch_here", "use the current frame"), "analyse=one frame"),
            B("use_alpha", "leave out transparent areas", true),
            B("use_area_a", "only an area of A", false),
            When(KnobDef{"area_a", "area of A", Knob::Box, "$inner", 0, 4096, {}, "Only this part of A is measured (all of it is graded)"}, "use_area_a=true"),
            B("use_area_b", "only an area of B", false),
            When(KnobDef{"area_b", "area of B", Knob::Box, "$inner", 0, 4096, {}, "Only this part of B is measured (all of it is graded)"}, "use_area_b=true")};
        for (auto& x : k) {
            if (x.name == "mode") x.tip = "One grade for the whole picture, or also matched tone by tone (a stronger match, for shots with split tones)";
            if (x.name == "analyse") x.tip = "One frame gives a steady grade; whole shot measures 7 frames spread over each clip; every frame follows changing light (and can flicker)";
            if (x.name == "frame_a" || x.name == "frame_b") x.def = "$first";
            if (x.name == "use_alpha") x.tip = "The alpha says what is measured, and the picture is taken as premultiplied by it";
        }
        d.push_back({"AutoMatch", "Color", withMask(k),
                     "Grades A to look like B, or B to look like A: exposure, contrast, colour, saturation, black level, "
                     "sharpness and grain, found automatically. Works on linear pictures; the sliders say how much of each is applied."});
    }
    d.push_back({"MatchMin", "Color",
                 colorMask({Ch("channels", "channels", "rgb"), C("mode", "mode", "offset", {"offset", "scale"}), Col("target", "target", 0, -1, 1),
                            B("per_frame", "analyse every frame", true),
                            When(Field(I("analysis_frame", "analysis frame", 1, -100000, 100000), 70), "per_frame=false")}),
                 "Moves the darkest value of each channel in the frame onto the target (black level)."});
    d.push_back({"HistEQ", "Color",
                 colorMask({Ch("channels", "channels", "rgb"), C("mode", "mode", "luminance", {"luminance", "per channel"}),
                            F("amount", "amount", 1, 0, 1), B("per_frame", "analyse every frame", true),
                            When(Field(I("analysis_frame", "analysis frame", 1, -100000, 100000), 70), "per_frame=false")}),
                 "Histogram equalisation: spreads the frame's values evenly over 0 - 1."});
    d.push_back({"CMSTestPattern", "Color", {I("rgbcubesize", "cube size", 17, 2, 64), I("patch_size", "patch size", 8, 1, 64)},
                 "Every colour of an RGB cube as patches, for building and checking LUTs."});
    // ---------------------------------------------------------------- Filter
    {
        auto bokeh = [&](std::vector<KnobDef> k) {
            k.push_back(Div("Bokeh"));
            k.push_back(C("filter_type", "shape", "disc", {"disc", "bladed", "gaussian", "image"}));
            k.push_back(When(I("blades", "blades", 6, 3, 16), "filter_type=bladed"));
            k.push_back(When(F("rotation", "blade rotation", 0, -180, 180), "filter_type=bladed"));
            k.push_back(F("aspect", "aspect (anamorphic)", 1, 0.2, 5));
            k.push_back(F("highlight_threshold", "highlight threshold", 0, 0, 10, "brighter than this blooms into bokeh (0: off)"));
            k.push_back(F("highlight_gain", "highlight gain", 2, 0, 20));
            k.push_back(I("quality", "quality", 12, 2, 64));
            k.push_back(Div("Lens imperfections (disc and bladed)"));
            k.push_back(When(F("cat_eye", "cat-eye", 0, 0, 1, "Bokeh toward the frame edges clipped into cat's-eye shapes"), "filter_type=disc|bladed"));
            k.push_back(When(F("swirl", "swirl", 0, 0, 1, "Turns the cat-eyes from pointing at the centre to running around it"), "filter_type=disc|bladed"));
            k.push_back(When(F("onion_rings", "onion rings", 0, 0, 1, "Concentric rings inside each bokeh disc"), "filter_type=disc|bladed"));
            k.push_back(When(Same(F("ring_count", "count", 6, 1, 30)), "filter_type=disc|bladed"));
            k.push_back(When(F("rim", "rim", 0, -1, 1, "+: bright-edged (soap bubble) bokeh, -: soft, centre-weighted"), "filter_type=disc|bladed"));
            k.push_back(When(F("fringe", "colour fringe", 0, 0, 0.5, "Red's disc a little bigger than green's, blue's a little smaller"), "filter_type=disc|bladed"));
            return k;
        };
        d.push_back({"DepthDefocus", "Filter",
                     bokeh({S("depth", "depth channel", "depth.Z"), C("math", "depth math", "1/z", {"1/z", "z", "direct"}),
                            F("focus_plane", "focus plane (distance)", 5, 0, 1000), B("use_focus_point", "focus on a point", false),
                            When(XY("focus_point", "focus point", "$center", 0, 4096), "use_focus_point=true"),
                            F("depth_of_field", "depth of field", 0, 0, 100), F("size", "size", 20, 0, 200),
                            F("maximum", "maximum", 40, 0, 500), I("layers", "layers", 16, 2, 64),
                            C("output", "output", "result", {"result", "focal plane setup", "coc"}),
                            B("use_deep", "use deep samples", true,
                              "With a deep input (DeepRead, SceneRender ...): every sample is blurred at its own depth, so what's "
                              "behind an out-of-focus edge shows through its blur. Off: the flattened image and its depth.Z."),
                            F("mix", "mix", 1, 0, 1)}),
                     "Depth of field from a depth channel (depth.Z from SceneRender / BlenderRender is 1 / distance), or from "
                     "a deep input's samples. Blur = size x |1 - focus / distance|, up to maximum; 'pick focus' sets the focus plane from the viewer."});
        d.push_back({"Defocus", "Filter",
                     bokeh({F("defocus", "defocus (px)", 10, 0, 500), F("mix", "mix", 1, 0, 1)}),
                     "A lens blur: every pixel spread over the bokeh shape."});
        d.push_back({"VectorBlur", "Filter",
                     {S("uv", "vector channels", "forward.u,forward.v"), F("shutter", "shutter (frames)", 0.5, 0, 4),
                      C("offset", "shutter offset", "centred", {"centred", "start", "end"}), I("samples", "samples", 16, 2, 128),
                      F("max_length", "max length (px)", 100, 1, 1000), S("depth", "depth channel (optional)", "depth.Z"),
                      C("depth_math", "depth math", "1/z", {"1/z", "z"}), B("invert", "invert vectors", false),
                      Ch("channels", "channels", "rgba"), F("mix", "mix", 1, 0, 1)},
                     "Motion blur from motion vectors (pixels per frame, e.g. forward.u / forward.v from BlenderRender or "
                     "SceneRender). Objects smear over a still background; with depth, foreground edges stay correct."});
    }
    d.push_back({"Median", "Filter", withMask({Ch("channels", "channels", "rgba"), F("size", "size", 3, 0, 25, "Radius in pixels (with a pixel aspect: pixels up and down, as far across on the picture as shown)")}),
                 "Each pixel becomes the median of its neighbourhood: removes specks and dust, keeps edges."});
    d.push_back({"DirBlur", "Filter",
                 withMask({Ch("channels", "channels", "all"), C("BlurType", "type", "linear", {"linear", "zoom", "radial"}),
                           PickXY(XY("BlurCenter", "center", "$center", 0, 4096)), F("BlurLength", "length", 20, 0, 500, "Pixels (linear, zoom) or degrees (radial)"),
                           When(F("BlurAngle", "angle", 0, -180, 180), "BlurType=linear"), I("BlurQuality", "samples", 32, 2, 256)}),
                 "Directional blur: along an angle, zooming towards a centre, or spinning around it."});
    d.push_back({"MotionBlur", "Filter",
                 withMask({Ch("channels", "channels", "all"), F("shutter", "shutter (frames)", 0.5, 0, 4), I("shutter_samples", "samples", 12, 2, 128),
                           F("vector_detail", "vector detail", 0.3, 0.05, 1), F("max_length", "max length (px)", 100, 1, 1000)}),
                 "Motion blur from the footage's own motion (optical flow to the frames before and after)."});
    d.push_back({"Convolve", "Filter",
                 {Ch("channels", "channels", "rgba"), S("filter_channel", "filter channel", "A"), B("normalize", "normalize", true),
                  F("mix", "mix", 1, 0, 1)},
                 "Convolves the image with the filter input's picture (its bbox is the kernel): custom bokeh, streaks."});
    d.push_back({"Matrix", "Filter",
                 withMask({Ch("channels", "channels", "rgba"),
                           J("matrix", "matrix", json::array({json::array({0, -1, 0}), json::array({-1, 5, -1}), json::array({0, -1, 0})}),
                             "Rows of the kernel, top row first: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]"),
                           B("normalize", "normalize", false)}),
                 "Convolves with a small typed kernel (3 x 3, 5 x 5 ...): sharpen, emboss, edge filters."});
    d.push_back({"EdgeExtend", "Filter",
                 {Width(S("matte_channel", "matte channel", "A"), 110), Same(B("matte_invert", "invert", false)), B("premultiplied", "input is premultiplied", true),
                  [] { KnobDef k = C("mode", "mode", "smooth fill", {"edge colours", "smooth fill"}); k.tip =
                    "edge colours: each pixel outside takes the colour of the nearest pixel inside, the edge's own colours carried\n"
                    "straight out; smooth fill: the colours around spread out and blend (softer, averaged further out)"; return k; }(),
                  F("size", "size", 50, 1, 500),
                  F("erode", "erode", 0, 0, 50, "Take the colours this far inside the matte (px): a bright or spilled edge is replaced\n"
                    "by the clean colours further in"),
                  When(F("smooth", "smooth", 0, 0, 50, "Soften the carried colours (px), keeping the inside as it is"), "mode=edge colours"),
                  B("premultiply_output", "premultiply the result", false)},
                 "Carries the colour at a matte's edge outwards into the transparent area (clean edges for defocus, blur, despill)."});
    d.push_back({"Inpaint", "Filter",
                 {Ch("channels", "channels", "rgba"), Width(S("matte_channel", "matte channel", "A"), 110), Same(B("matte_invert", "invert", false)), F("search", "reach", 64, 4, 500)},
                 "Fills the holes (the matte input's alpha, or the input's transparency) from the pixels around them."});
    d.push_back({"DropShadow", "Filter",
                 {Col4("color", "color", json::array({0, 0, 0, 1})), F("opacity", "opacity", 0.75, 0, 1), F("angle", "angle", -45, -180, 180),
                  F("distance", "distance", 10, 0, 200), F("size", "softness", 10, 0, 200), B("shadow_only", "shadow only", false)},
                 "A soft shadow of the alpha, offset, under the image."});
    d.push_back({"Soften", "Filter",
                 withMask({Ch("channels", "channels", "rgb"), F("size", "size", 10, 0, 100), F("amount", "amount", 0.5, 0, 1),
                           F("minimum", "luminance from", 0, 0, 1), F("maximum", "luminance to", 1, 0, 2)}),
                 "Mixes a blur into the image, more in the brights: a diffusion / pro-mist softening."});
    d.push_back({"Laplacian", "Filter", withMask({Ch("channels", "channels", "rgb"), F("size", "size", 3, 0.5, 50)}),
                 "The image minus its blur: the edges and fine detail (a high pass)."});
    d.push_back({"Bilateral", "Filter",
                 withMask({Ch("channels", "channels", "rgb"), F("size", "size", 5, 1, 20), F("colour_tolerance", "colour tolerance", 0.1, 0.001, 1),
                           B("use_luminance", "compare luminance", false)}),
                 "An edge-preserving blur: smooths only between pixels of similar colour."});
    d.push_back({"DegrainSimple", "Filter",
                 withMask({F("red_blur", "red", 2, 0, 15), F("green_blur", "green", 2, 0, 15), F("blue_blur", "blue", 4, 0, 15),
                           F("tolerance", "tolerance", 0.05, 0.001, 0.5)}),
                 "Smooths the grain of each channel by its own amount, keeping edges."});
    d.push_back({"DegrainBlue", "Filter", withMask({F("size", "size", 3, 0, 15), F("tolerance", "tolerance", 0.05, 0.001, 0.5)}),
                 "Smooths the (noisiest) blue channel, keeping edges."});
    for (const char* rays : {"GodRays", "VolumeRays"}) {
        const bool vol = std::string(rays) == "VolumeRays";
        std::vector<KnobDef> k = {Ch("channels", "channels", "rgba"), PickXY(XY("center", "center", "$center", 0, 4096)),
                                  F("scale", "length (scale)", vol ? 1.5 : 1.2, 0.2, 4), I("steps", "steps", 32, 2, 256),
                                  F("decay", "decay", 1, 0.8, 1), F("intensity", "intensity", 1, 0, 10),
                                  Col4("from_color", "from color", json::array({1, 1, 1, 1})), Col4("to_color", "to color", json::array({1, 1, 1, 1})),
                                  B("add_to_input", "add to the input", vol)};
        if (vol) k.insert(k.begin() + 2, F("threshold", "threshold", 0.8, 0, 4));
        d.push_back({rays, "Filter", withMask(k),
                     vol ? "Light streaks from the bright parts of the image, out from a centre." : "Streaks of the image towards or away from a centre (a zoom smear)."});
    }
    d.push_back({"BumpLight", "Filter",
                 withMask({Ch("channels", "channels", "rgb"), F("depth", "depth", 5, 0, 50), F("light_angle", "light angle", 135, -180, 180),
                           F("light_elevation", "light elevation", 45, 0, 90), F("ambient", "ambient", 0.3, 0, 1)}),
                 "Lights the image as if its brightness (or the bump input's) were a relief."});
    d.push_back({"ZSlice", "Filter",
                 {S("depth", "depth channel", "depth.Z"), C("math", "depth math", "1/z", {"1/z", "z"}), F("center", "centre (distance)", 5, 0, 1000),
                  F("field_width", "width", 2, 0, 1000), F("softness", "softness", 0.5, 0, 100), C("output", "output", "multiply", {"multiply", "alpha"})},
                 "Keeps only what lies within a range of distances (from a depth channel)."});
    d.push_back({"Blur", "Filter",
                 withMask({Ch("channels", "channels", "all"), Split(XY("size", "size", json::array({0, 0}), 0, 100)),
                           Width(C("filter", "filter", "gaussian", {"box", "triangle", "quadratic", "gaussian"}), 100),
                           F("quality", "quality", 15, 0, 100, "Blurs larger than this many pixels are computed at reduced resolution (faster). 0 = always full resolution."),
                           Width(Tip(C("edges", "frame edges", "extend", {"extend", "black"}),
                                     "extend: the edge pixels carry on past the frame, so the picture's border doesn't darken "
                                     "(with crop to format on). black: outside the frame counts as black."),
                                 100),
                           B("crop", "crop to format", true)}),
                 ""});
    d.push_back({"Sharpen", "Filter",
                 withMask({Ch("channels", "channels", "rgb"), F("amount", "amount", 1, 0, 5), XY("size", "size", json::array({3, 3}), 0, 50)}),
                 ""});
    d.push_back({"Dilate", "Filter", {Ch("channels", "channels", "all"), I("size", "size", 0, -50, 50)}, "Positive grows, negative erodes."});
    d.push_back({"Erode", "Filter",
                 withMask({Ch("channels", "channels", "alpha"),
                           F("size", "size", 1, -50, 50, "Pixels to shrink the matte by (fractions work); negative grows it"),
                           Width(C("shape", "shape", "circle", {"circle", "square"}), 100),
                           F("blur", "blur", 0, 0, 50, "Softens the result (px)")}),
                 "Erode / dilate: shrinks (positive size) or grows (negative) the chosen channels, smoothly by fractions of a pixel."});
    d.push_back({"EdgeBlur", "Filter",
                 withMask({Ch("channels", "channels", "all"), F("size", "size", 3, 0, 100, "The blur along the edges (px)"),
                           F("edge_mult", "edge mult", 2, 0, 10, "How wide the band around the edges is, in sizes"),
                           Width(S("edge_matte", "edge matte", "A"), 110)}),
                 "Blurs only along a matte's edges (the image's alpha, or the matte input's), softening a hard outline."});
    // ---------------------------------------------------------------- Merge
    d.push_back({"Merge", "Merge",
                 {Width(C("operation", "operation", "over", kMergeOps), 140),
                  Same(B("video_colorspace", "Video colorspace", false)), Same(B("alpha_masking", "alpha masking", false)),
                  Width(C("bbox", "set bbox to", "union", {"union", "B", "A", "intersection"}), 110),
                  Same(Width(C("metadata_from", "metadata from", "B", {"B", "A"}), 56)),
                  Same(Width(C("range_from", "range from", "B", {"B", "A"}), 56)),
                  Div("@card"), Ch("Achannels", "A channels", "rgba"), Ch("Bchannels", "B channels", "rgba"),
                  Ch("channels", "output", "rgba"), Ch("also_merge", "also merge", "none"),
                  Div(""), Width(S("mask_channel", "mask", "auto"), 110), Same(B("inject", "inject", false)),
                  Same(B("invert_mask", "invert", false)), Same(B("fringe", "fringe", false)), F("mix", "mix", 1.0, 0, 1)},
                 "Inputs: B (main), A (merged on top), mask. Connecting A adds an A2 input."});
    d.push_back({"Premult", "Merge", withMask({Ch("channels", "channels", "rgb"), S("alpha", "by", "A")}), ""});
    d.push_back({"Unpremult", "Merge", withMask({Ch("channels", "channels", "rgb"), S("alpha", "by", "A")}), ""});
    d.push_back({"Switch", "Merge", {I("which", "which", 0, 0, 10)}, ""});
    d.push_back({"Dissolve", "Merge", {F("which", "which", 0, 0, 1)}, ""});
    d.push_back({"KeyMix", "Merge",
                 {Ch("channels", "channels", "all"), Width(S("mask_channel", "mask channel", "auto"), 110),
                  Same(B("invert_mask", "invert", false)), Width(C("bbox", "set bbox to", "union", {"union", "B", "A", "intersection"}), 110),
                  F("mix", "mix", 1, 0, 1)},
                 "A over B through the mask input's channel: B where the mask is 0, A where it is 1."});
    d.push_back({"AddMix", "Merge",
                 withMask({Ch("channels", "channels", "rgba"), B("premultiplied", "A is premultiplied", true),
                           {"curves", "alpha curves", Knob::Curves, json::object({{"A", json::array({json::array({0, 1}), json::array({1, 1})})},
                                                                                 {"B", json::array({json::array({0, 1}), json::array({1, 0})})}}),
                            0, 1, {"A", "B"}, "A x curve A(alpha) + B x curve B(alpha): the defaults give an over"}}),
                 "Adds A to B with A's alpha remapped by two curves (a softer or harder over)."});
    {
        std::vector<KnobDef> k = {Div("Temporaries")};
        for (int i = 0; i < 4; ++i) {
            std::string n = std::to_string(i);
            KnobDef tn = S(("temp_name" + n).c_str(), "", "");
            tn.name = "temp_name" + n;
            tn.label = "temp " + n;
            tn.width = 70;
            KnobDef te = S(("temp_expr" + n).c_str(), "", "");
            te.name = "temp_expr" + n;
            te.label = "=";
            te.sameLine = true;
            k.push_back(tn);
            k.push_back(te);
        }
        k.push_back(Div("Expressions"));
        const char* defs[4] = {"R", "G", "B", "A"};
        for (int i = 0; i < 4; ++i) {
            std::string n = std::to_string(i);
            KnobDef ch = Ch("", "", defs[i]);
            ch.name = "channel" + n;
            ch.label = "channels " + n;
            KnobDef ex = S("", "", "");
            ex.name = "expr" + n;
            ex.label = "= ";
            k.push_back(ch);
            k.push_back(ex);
        }
        std::vector<KnobDef> me = k;
        me.insert(me.begin(), InfoRow("", "Variables: Ar Ag Ab Aa, Br Bg Bb Ba, x y (pixel), cx cy (-1..1), frame, Node.knob"));
        d.push_back({"MergeExpression", "Merge", withMask(me),
                     "Per-pixel expressions over A and B: each row writes its expression into its channels "
                     "(e.g. Ar * Ba). Functions: sin cos pow clamp lerp smoothstep noise random ..."});
        std::vector<KnobDef> ce = k;
        ce.insert(ce.begin(), InfoRow("", "Variables: r g b a, z (depth), x y (pixel), cx cy (-1..1), u v (0..1), frame, Node.knob"));
        d.push_back({"Expression", "Color", withMask(ce),
                     "Per-pixel expressions: each row writes its expression into its channels (e.g. r * 2, or "
                     "a > 0.5 ? 1 : 0). Functions: sin cos pow clamp lerp smoothstep noise random ..."});
    }
    d.push_back({"CopyBBox", "Merge", {}, "B's picture with A's bounding box."});
    d.push_back({"CopyRectangle", "Merge",
                 withMask({Ch("channels", "channels", "rgba"), {"area", "area", Knob::Box, "$box", 0, 4096, {}, "The rectangle copied from A"},
                           F("softness", "softness", 0, 0, 100)}),
                 "Copies a rectangle of A into B, with a soft edge."});
    d.push_back({"Blend", "Merge",
                 {J("weights", "weights", json::array({1, 1}), "A weight per input: [1, 1, 0.5]"), B("normalize", "normalize (divide by the sum)", true)},
                 "The weighted average of its inputs."});
    d.push_back({"TimeDissolve", "Merge",
                 {Field(I("in", "in", 1, -100000, 100000), 70), Same(Field(I("out", "out", 10, -100000, 100000), 70)),
                  C("curve", "curve", "smooth", {"linear", "smooth", "ease in", "ease out"})},
                 "Dissolves from input 1 to input 2 between the in and out frames."});
    d.push_back({"ContactSheet", "Merge",
                 {XY("size", "resolution", json::array({1920, 1080}), 1, 8192), I("rows", "rows", 3, 1, 32), I("columns", "columns", 3, 1, 32),
                  F("gap", "gap", 0, 0, 100), C("roworder", "row order", "TopBottom", {"TopBottom", "BottomTop"}),
                  C("colorder", "column order", "LeftRight", {"LeftRight", "RightLeft"}), B("center", "keep aspect (centre in cells)", true),
                  Div("Split input"), B("splitinputs", "frames of input 1 instead of the inputs", false),
                  When(Field(I("startframe", "start frame", 1, -100000, 100000), 70), "splitinputs=true"),
                  When(Same(Field(I("endframe", "end frame", 10, -100000, 100000), 70)), "splitinputs=true"),
                  When(I("frame_step", "every n frames", 1, 1, 100), "splitinputs=true")},
                 "Lays its inputs (or the frames of one) out in a grid."});
    d.push_back({"LayerContactSheet", "Merge",
                 {I("rows", "rows (0 = auto)", 0, 0, 16), I("columns", "columns (0 = auto)", 0, 0, 16), F("gap", "gap", 0, 0, 100),
                  B("showLayerNames", "show layer names", true), File("font", "font")},
                 "Every layer of the input side by side, with its name."});
    // ---------------------------------------------------------------- OCIO (Color group)
    d.push_back({"Log2Lin", "Color",
                 {C("operation", "operation", "log2lin", {"log2lin", "lin2log"}), F("blackpoint", "black point", 95, 0, 1023),
                  F("whitepoint", "white point", 685, 0, 1023), F("gamma", "gamma", 0.6, 0.01, 2)},
                 "Cineon log <-> linear (Kodak printing density), for log DPX scans read with colorspace raw."});
    d.push_back({"OCIOColorSpace", "Color",
                 {CS("in_colorspace", "in", "working", {"working"}), CS("out_colorspace", "out", "working", {"working"}),
                  B("unpremult", "unpremult", false), F("mix", "mix", 1, 0, 1)},
                 "Converts between two OCIO colour spaces of the project's config."});
    d.push_back({"OCIODisplay", "Color",
                 {CS("in_colorspace", "input", "working", {"working"}), Ocio("display", "display", Knob::OcioDisplay),
                  Ocio("view", "view", Knob::OcioView), B("invert", "invert", false), B("unpremult", "unpremult", false),
                  F("mix", "mix", 1, 0, 1)},
                 "Applies a display / view transform (bakes the viewer's look into the image)."});
    d.push_back({"OCIOLookTransform", "Color",
                 {Ocio("look", "look", Knob::OcioLook), CS("in_colorspace", "in", "working", {"working"}),
                  CS("out_colorspace", "out", "working", {"working"}), C("direction", "direction", "forward", {"forward", "inverse"}),
                  B("unpremult", "unpremult", false), F("mix", "mix", 1, 0, 1)},
                 "Applies OCIO looks."});
    d.push_back({"OCIOFileTransform", "Color",
                 {File("file", "file"), S("cccid", "cccid", ""), C("direction", "direction", "forward", {"forward", "inverse"}),
                  C("interpolation", "interpolation", "linear", {"nearest", "linear", "tetrahedral", "cubic", "best"}),
                  B("unpremult", "unpremult", false), F("mix", "mix", 1, 0, 1)},
                 "Applies a LUT or CDL file: .cube, .3dl, .csp, .spi1d/.spi3d, .cc/.ccc/.cdl, .clf, ..."});
    d.push_back({"OCIOCDLTransform", "Color",
                 {XYZ("slope", "slope", json::array({1, 1, 1}), 0, 4), XYZ("offset", "offset", json::array({0, 0, 0}), -1, 1),
                  XYZ("power", "power", json::array({1, 1, 1}), 0, 4), F("saturation", "saturation", 1, 0, 4),
                  C("direction", "direction", "forward", {"forward", "inverse"}), B("unpremult", "unpremult", false),
                  F("mix", "mix", 1, 0, 1)},
                 "ASC CDL: slope, offset, power and saturation."});
    // ---------------------------------------------------------------- Transform
    d.push_back({"Transform", "Transform",
                 {XY("translate", "translate", json::array({0, 0}), -1000, 1000), F("rotate", "rotate", 0, -180, 180),
                  Split(XY("scale", "scale", json::array({1, 1}), 0.1, 10)),
                  Div("Skew"), Half(F("skewX", "skew X", 0, -1, 1)), Same(F("skewY", "skew Y", 0, -1, 1)),
                  Width(C("skew_order", "skew order", "XY", {"XY", "YX"}), 70), Div("@end"),
                  PickXY(XY("center", "center", "$center", 0, 4096), "Center Image"),
                  Div(""),
                  Width(C("filter", "filter", "cubic", {"impulse", "cubic", "keys", "simon", "rifman", "mitchell", "parzen", "notch",
                                                         "lanczos4", "lanczos6", "sinc4", "bilinear"}), 110),
                  Same(B("invert", "invert", false)), Same(B("clamp", "clamp", false)), Same(B("black_outside", "black outside", true)),
                  Div(""),
                  Log(F("motionblur", "motionblur", 0, 0, 4)), F("shutter", "Shutter Length", 0.5, 0, 2),
                  Width(C("shutteroffset", "Shutter Offset", "start", {"centred", "start", "end", "custom"}), 100),
                  Same(EnableIf(F("shuttercustomoffset", "", 0, -1, 1), "shutteroffset=custom"), true)},
                 ""});
    {
        // TransformMasked: Transform's knobs plus the mask row
        const NodeDef* t = nullptr;
        for (auto& x : d)
            if (x.type == "Transform") t = &x;
        std::vector<KnobDef> k = t ? t->knobs : std::vector<KnobDef>{};
        k.push_back(Div(""));
        k.push_back(Width(S("mask_channel", "mask", "auto"), 110));
        k.push_back(Same(B("invert_mask", "invert", false)));
        d.push_back({"TransformMasked", "Transform", k, "A Transform applied only where the mask input is (mixed back over the input elsewhere)."});
    }
    d.push_back({"CameraShake", "Transform",
                 {F("amplitude", "amplitude (px)", 10, 0, 200), F("rotation", "rotation (deg)", 0, 0, 20), F("scale", "scale (%)", 0, 0, 20),
                  F("frequency", "frequency", 2, 0, 20, "Shakes per second"), I("octaves", "octaves", 3, 1, 8), I("seed", "seed", 0, 0, 1000),
                  Div(""), Width(C("filter", "filter", "cubic", {"impulse", "cubic", "keys", "simon", "rifman", "mitchell", "parzen", "notch",
                                                                 "lanczos4", "lanczos6", "sinc4", "bilinear"}), 110),
                  Same(B("black_outside", "black outside", true)), Log(F("motionblur", "motionblur", 0, 0, 4)), F("shutter", "shutter", 0.5, 0, 2),
                  Width(C("shutteroffset", "shutter offset", "centred", {"centred", "start", "end"}), 100)},
                 "Hand-held or impact camera shake: noise-driven movement, rotation and scale (with motion blur)."});
    d.push_back({"MotionBlur2D", "Transform",
                 {F("shutter", "shutter (frames)", 0.5, 0, 4), Width(C("shutteroffset", "shutter offset", "centred", {"centred", "start", "end"}), 100),
                  I("samples", "samples", 16, 2, 128), F("max_length", "max length (px)", 200, 1, 2000),
                  B("output_vectors", "output motion vectors (forward.u / v) instead", false)},
                 "Motion blur from a transform: connect the Transform (Tracker, FourPoint...) to the transform input."});
    d.push_back({"AdjustBBox", "Transform", {Split(XY("numpixels", "add pixels", json::array({25, 25}), -500, 500))},
                 "Grows (or with negative values, crops) the bounding box."});
    d.push_back({"BlackOutside", "Transform", {}, "A black pixel around the bounding box, so edges that extend show black."});
    d.push_back({"Tile", "Transform",
                 {I("rows", "rows", 2, 1, 64), Same(B("mirror_rows", "mirror", false)), I("columns", "columns", 2, 1, 64),
                  Same(B("mirror_columns", "mirror", false)),
                  Width(C("filter", "filter", "cubic", {"impulse", "cubic", "keys", "simon", "rifman", "mitchell", "parzen", "notch",
                                                         "lanczos4", "lanczos6", "sinc4", "bilinear"}), 110)},
                 "Repeats the image, shrunk, in a grid filling the frame."});
    {
        const std::vector<std::string> pr = {"latlong", "cube", "angular map", "mirror ball", "fisheye"};
        d.push_back({"SphericalTransform", "Transform",
                     {C("input_type", "input", "latlong", pr), C("output_type", "output", "latlong", pr), Fmt("format", "output format"), Par(),
                      XYZ("rotate", "rotate (tilt, pan, roll)", json::array({0, 0, 0}), -180, 180),
                      Width(C("filter", "filter", "cubic", {"impulse", "cubic", "keys", "lanczos4", "lanczos6", "bilinear"}), 110)},
                     "Converts between panoramic projections (latlong, cube cross, angular map, mirror ball, fisheye) and rotates the panorama."});
    }
    d.push_back({"SmartUpscale", "Transform", {C("scale", "scale", "2x", {"2x", "4x"}), F("detail", "detail", 0.3, 0, 1)},
                 "Upscales 2x or 4x with a sharp filter and some detail recovery."});
    {
        std::vector<KnobDef> k = {
            Comps(XY("grid_size", "grid size", json::array({5, 5}), 2, 32), {"columns", "rows"}),
            Tip(C("edit", "edit in the viewer", "destination", {"destination", "source"}), "The grid whose points and handles the viewer shows for dragging"),
            Same(Tip(C("handles", "", "points", {"points", "transform"}),
                     "points: drag the grid points and their tangents (Ctrl+drag a tangent breaks it: that side only). transform: move, turn and scale the whole grid"), true),
            B("autokey", "autokey", true, "Moving a point sets a key at the current frame. Off: only points that already have keys get one"),
            F("amount", "distortion", 1, 0, 1),
            Width(C("filter", "filter", "cubic", {"impulse", "cubic", "keys", "simon", "rifman", "mitchell", "lanczos4", "lanczos6", "bilinear"}), 110),
            Btn("gridwarp_smooth", "smooth points", "Automatic tangents again for the selected points (none selected: for the whole grid)"),
            Btn("gridwarp_reset", "reset grids", "Both grids back to a regular grid over the format"),
            Same(Btn("gridwarp_copy", "copy source to destination"))};
        k.push_back(OnTab(B("link_transforms", "link: the source's transform moves both grids", false), "Transform"));
        for (const std::string g : {"source", "destination"}) {
            auto row = [&](KnobDef x, const char* n) {
                x.name = g + n;
                if (g == "destination") x.enableWhen = "link_transforms=false";
                k.push_back(OnTab(x, "Transform"));
            };
            k.push_back(OnTab(Div(g.c_str()), "Transform"));
            row(XY("", "translate", json::array({0, 0}), -500, 500), "_translate");
            row(F("", "rotate", 0, -180, 180), "_rotate");
            row(Split(XY("", "scale", json::array({1, 1}), 0.1, 10)), "_scale");
            row(XY("", "center", "$center", 0, 4096), "_center");
        }
        k.push_back(J("source", "source points", json::array(), "Filled in by the viewer: [[x, y], ...] row by row"));
        k.push_back(J("destination", "destination points", json::array(), ""));
        d.push_back({"GridWarp", "Transform", withMask(k),
                     "Warps the picture so the source grid lands on the destination grid, smoothly through the points. In the viewer, "
                     "drag points of the grid chosen in 'edit in the viewer'; Shift+click or a dragged box selects several, and a "
                     "selected point's handles bend the grid lines through it."});
    }
    const std::vector<std::string> rotOrders = {"XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"};
    // ---------------------------------------------------------------- Deep
    d.push_back({"DeepRead", "Deep",
                 {File("file", "File"),
                  InfoRow("read_format", "Format"),
                  Field(I("first", "Frame Range", 1, -100000, 100000), 64),
                  Same(Width(C("before", "", "hold", {"hold", "loop", "bounce", "black", "error"}), 74), true),
                  Same(Field(I("last", "", 1, -100000, 100000), 64), true),
                  Same(Width(C("after", "", "hold", {"hold", "loop", "bounce", "black", "error"}), 74), true),
                  Width(C("frame_mode", "Frame", "expression", {"expression", "start at", "offset"}), 110),
                  Same(Tip(Width(S("frame", "", ""), 0), "expression: the file frame for each frame (empty = the same frame); "
                                                         "start at: the frame the clip starts at; offset: frames to shift by"), true),
                  Field(I("origfirst", "Original Range", 1, -100000, 100000), 64),
                  Same(Field(I("origlast", "", 1, -100000, 100000), 64), true),
                  Width(C("missing_frames", "Missing Frames", "error", {"error", "black", "nearest frame"}), 130),
                  Same(Btn("read_reload", "reload", "read the files again"), true),
                  Width(CS("colorspace", "Input Transform", "default", {"default", "working"}), 200),
                  Same(B("raw", "Raw Data", false)),
                  Tip(S("part", "Part", ""), "the deep part to read, by name (empty: the first deep part in the file)"),
                  OnTab(InfoRow("metadata", ""), "Metadata")},
                 "Reads deep EXR files (scanline or tiled) as samples: colour, alpha and depth per sample. "
                 "Deep nodes take them as they are; any other node sees them flattened."});
    d.push_back({"DeepToImage", "Deep",
                 {Tip(Width(C("depth", "depth", "1/z", {"1/z", "z", "none"}), 90),
                      "depth.Z of the nearest visible sample: 1/z (what SceneRender and DepthDefocus use), z (the distance) or none")},
                 "Flattens deep samples front to back into an ordinary image."});
    auto zlimit = [](std::vector<KnobDef> k) {
        k.push_back(Div("Depth range"));
        k.push_back(B("limit_z", "limit to depths", false));
        k.push_back(EnableIf(F("zmin", "near", 0, 0, 1000), "limit_z=true"));
        k.push_back(EnableIf(F("zmax", "far", 1000, 0, 1000), "limit_z=true"));
        k.push_back(F("mix", "mix", 1, 0, 1));
        return k;
    };
    d.push_back({"DeepMerge", "Deep",
                 {Tip(Width(C("operation", "operation", "combine", {"combine", "plus", "holdout"}), 100),
                      "combine: every input's samples by depth (overlapping volumes are split and mixed); plus: the same, but "
                      "samples at one depth add up; holdout: B's samples held out by the other inputs"),
                  Tip(B("drop_hidden", "drop hidden samples", false), "leave out samples behind the point where the result is opaque")},
                 "Combines deep inputs by depth: no mattes or ordering needed."});
    d.push_back({"DeepHoldout", "Deep",
                 {Tip(Width(C("depth", "depth", "1/z", {"1/z", "z", "none"}), 90), "depth.Z of the result, as DeepToImage")},
                 "Flattens the main input with the holdout input cutting it out by depth."});
    d.push_back({"DeepFromImage", "Deep",
                 {Tip(Width(C("z_from", "depth from", "depth.Z", {"depth.Z", "constant"}), 100),
                      "depth.Z: the input's depth.Z, read as 1/z (0 = infinitely far); constant: the depth below"),
                  EnableIf(F("z", "depth", 1, 0, 1000), "z_from=constant"),
                  Tip(F("volume", "volume", 0, 0, 100), "thickness of each sample (0: a hard surface)"),
                  B("keep_zero_alpha", "keep empty pixels", false)},
                 "Turns a flat image into deep samples, one a pixel."});
    d.push_back({"DeepRecolor", "Deep",
                 {Tip(B("target_alpha", "target input alpha", false), "also scale the samples' alphas so the result flattens to the colour input's alpha")},
                 "Puts a flat image's colour (graded, keyed, painted) back onto a deep image's samples."});
    d.push_back({"DeepGrade", "Deep",
                 zlimit({Col("blackpoint", "blackpoint", 0, -1, 1), Col("whitepoint", "whitepoint", 1), Col("lift", "lift", 0, -1, 1),
                         Col("gain", "gain", 1), Col("multiply", "multiply", 1), Col("offset", "offset", 0, -1, 1),
                         Col("gamma", "gamma", 1, 0.2, 5), B("black_clamp", "black clamp", true), Same(B("white_clamp", "white clamp", false))}),
                 "Grade on every sample's colour, optionally only within a depth range."});
    d.push_back({"DeepColorCorrect", "Deep",
                 zlimit({F("saturation", "saturation", 1, 0, 4), Col("contrast", "contrast", 1, 0, 4), Col("gamma", "gamma", 1, 0.2, 5),
                         Col("gain", "gain", 1), Col("offset", "offset", 0, -1, 1)}),
                 "Saturation, contrast, gamma, gain and offset on every sample, optionally only within a depth range."});
    d.push_back({"DeepTransform", "Deep",
                 {XY("translate", "translate", json::array({0, 0}), -2000, 2000), F("zscale", "z scale", 1, -10, 10),
                  F("ztranslate", "z translate", 0, -1000, 1000)},
                 "Moves deep samples by whole pixels and scales or shifts their depth."});
    d.push_back({"DeepCrop", "Deep",
                 {B("use_box", "crop to box", true), {"box", "box", Knob::Box, "$box", 0, 4096, {}, ""},
                  B("use_znear", "znear", false), Same(EnableIf(Field(F("znear", "", 0, 0, 100000), 70), "use_znear=true"), true),
                  B("use_zfar", "zfar", false), Same(EnableIf(Field(F("zfar", "", 1000, 0, 100000), 70), "use_zfar=true"), true),
                  Tip(B("outside", "keep outside the depth range", false), "keep the samples outside znear / zfar instead")},
                 "Removes deep samples outside a box and a depth range (volumes are cut at the edges)."});
    d.push_back({"DeepReformat", "Deep",
                 {Fmt("format", "output format"), Par(),
                  Width(C("resize", "resize type", "width", {"none", "width", "height", "fit", "fill", "distort"}), 90), B("center", "center", true)},
                 "Fits deep samples to another format (each pixel takes the samples under its centre)."});
    d.push_back({"DeepSample", "Deep",
                 {XY("pos", "position", json::array({0, 0}), 0, 4096), InfoRow("metadata", "")},
                 "Lists the deep samples of one pixel (depth, colour, alpha and how much of each shows)."});
    d.push_back({"DeepToPoints", "Deep",
                 {Tip(I("density", "every n pixels", 2, 1, 16), "1: a point for every sample of every pixel; 2: every other pixel..."),
                  F("alpha_threshold", "alpha threshold", 0.01, 0, 1), I("max_points", "max points", 500000, 1000, 5000000),
                  InfoRow("status", "")},
                 "Shows deep samples as a point cloud in the 3D viewer, placed through the camera input."});
    d.push_back({"Camera", "3D",
                 {XYZ("translate", "translate", json::array({0, 0, 0}), -100, 100), XYZ("rotate", "rotate", json::array({0, 0, 0}), -180, 180),
                  C("rot_order", "rotation order", "ZXY", rotOrders), Div("Projection"),
                  F("focal", "focal length", 50, 5, 300, "mm"), F("haperture", "horiz aperture", 24.576, 1, 50, "film back width, mm"),
                  F("vaperture", "vert aperture", 18.672, 1, 50, "film back height, mm"), F("near", "near", 0.1, 0.001, 10)},
                 "A 3D camera (looks down -Z, +Y up). Feed it to Plane3D; a solved CameraTracker can export one."});
    d.push_back({"Plane3D", "3D",
                 {XYZ("translate", "translate", json::array({0, 0, 0}), -100, 100), XYZ("rotate", "rotate", json::array({0, 0, 0}), -180, 180),
                  XYZ("scaling", "scale", json::array({1, 1, 1}), 0, 10), F("uniform_scale", "uniform scale", 1, 0, 10),
                  XYZ("pivot", "pivot", json::array({0, 0, 0}), -100, 100), C("rot_order", "rotation order", "ZXY", rotOrders),
                  Div("Lens in"), F("lens_in_focal", "lens-in focal", 50, 5, 300, "sizes the card: with the default camera the image is unchanged"),
                  F("lens_in_haperture", "lens-in h.aperture", 24.576, 1, 50),
                  C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"})},
                 "Puts the image on a card in 3D and renders it through the camera input (a Camera or a solved CameraTracker)."});
    d.push_back({"Scene3D", "3D",
                 {Width(C("camera_from", "camera", "auto", {"auto", "input", "imported"}), 100),
                  Same(Btn("scene3d_import", "import FBX / Alembic...", "Read a tracked camera and its points from an .fbx or .abc file into this node")),
                  Same(Btn("abc_export", "export Alembic...",
                           "Write the camera, the cards and the points (and any geometry feeding this node) to an .abc file, Y up, "
                           "for Maya, Houdini, Blender or other compositors")),
                  InfoRow("scene3d", "scene"), Div("Imported camera"),
                  XYZ("translate", "translate", json::array({0, 0, 0}), -100, 100), XYZ("rotate", "rotate", json::array({0, 0, 0}), -180, 180),
                  C("rot_order", "rotation order", "ZXY", rotOrders), F("focal", "focal length", 50, 5, 300, "mm"),
                  F("haperture", "horiz aperture", 24.576, 1, 50, "film back width, mm"),
                  F("vaperture", "vert aperture", 18.672, 1, 50, "film back height, mm"), F("near", "near", 0.1, 0.001, 10),
                  F("far", "far", 10000, 1, 1e6)},
                 "A tracked camera, its point cloud and named cards on the shot's surfaces. Connect a solved CameraTracker or a "
                 "Camera to 'cam', or import an FBX / Alembic camera. In the 3D viewer (Tab) select points (P), drag a card on "
                 "their plane (C), and move it with W / E / R (L toggles world / local). Feed it to CardTransform's 'scene' input. "
                 "export Alembic writes the camera, cards and points to an .abc file for other 3D apps."});
    d.push_back({"VanishingCamera", "3D",
                 {InfoRow("vanishcam", "camera"),
                  Div("Lines"),
                  Tip(C("draw_axis", "new lines along", "X", {"X", "Y", "Z"}),
                      "The axis a line dragged in the viewer goes on (keys 1 / 2 / 3). X and Z lie on the ground, Y is up"),
                  Btn("vcam_starter", "starter lines", "Two lines along X and two along Z to drag onto the edges of the shot"),
                  Same(Btn("vcam_clear", "clear lines")), InfoRow("vanishlines", ""),
                  Div("Lens"),
                  Tip(C("focal_mode", "focal length", "solve", {"solve", "known"}),
                      "solve: from two axes with two or more lines each. known: type it (then one axis with two lines and a single "
                      "line along a second axis are enough)"),
                  EnableIf(F("focal", "known focal length", 35, 5, 300, "mm"), "focal_mode=known"),
                  F("haperture", "film back width", 36, 1, 70, "mm (the solved focal length is in these millimetres)"),
                  Div("Placement"),
                  Tip(XY("origin", "origin", "$center", 0, 4096), "The world origin: a point on the ground (drag the cross in the viewer)"),
                  C("scale_by", "scale by", "distance", {"distance", "camera height", "reference length"}),
                  When(F("distance", "distance to origin", 10, 0.01, 1000, "scene units"), "scale_by=distance"),
                  When(F("camera_height", "camera height", 1.7, -100, 100, "above the ground at the origin, scene units"), "scale_by=camera height"),
                  When(C("ref_axis", "along", "X", {"X", "Y", "Z"}), "scale_by=reference length"),
                  When(Tip(XY("ref_point", "reference point", "$midright", 0, 4096), "The far end of the known length, along that axis from the origin"),
                       "scale_by=reference length"),
                  When(F("ref_length", "length", 1, 0.001, 1000, "scene units"), "scale_by=reference length"),
                  Tip(F("spin", "spin around up", 0, -180, 180, "degrees"), "Turns the world about +Y (which way X and Z point)"),
                  Tip(B("flip_up", "flip up", false), "The world upside down (the solve keeps +Y up the frame)"),
                  Div("Overlay"), B("show_grid", "ground grid", true), F("grid_size", "grid cell", 1, 0.01, 100, "scene units"),
                  Div("Export"),
                  Btn("vcam_camera", "Camera node", "A Camera node with this camera baked in (for export, or to animate from)"),
                  Same(Btn("vcam_scene3d", "Scene3D with a floor card", "A Scene3D on this camera with a card lying on the ground at the origin")),
                  Btn("abc_export", "Alembic (.abc)...",
                      "Write this camera, with the cards and points of every Scene3D built on it, to an .abc file (Y up) for Maya, "
                      "Houdini, Blender or other compositors")},
                 "A camera solved from lines drawn on a still along the scene's axes - floor edges, a building's corners. Drag lines in "
                 "the viewer (red X, green Y up, blue Z), drag the origin cross onto the ground, set the scale. Feed it to Scene3D's cam input, "
                 "Plane3D or SceneRender like a Camera."});
    auto xform = [&](std::vector<KnobDef> extra) {
        std::vector<KnobDef> k = {XYZ("translate", "translate", json::array({0, 0, 0}), -100, 100),
                                  XYZ("rotate", "rotate", json::array({0, 0, 0}), -180, 180),
                                  XYZ("scaling", "scale", json::array({1, 1, 1}), 0, 10),
                                  F("uniform_scale", "uniform scale", 1, 0, 10),
                                  XYZ("pivot", "pivot", json::array({0, 0, 0}), -100, 100),
                                  C("rot_order", "rotation order", "ZXY", rotOrders)};
        k.insert(k.end(), extra.begin(), extra.end());
        return k;
    };
    d.push_back({"Axis", "3D", xform({}), "A transform to parent cameras, geometry and other axes to (their axis input)."});
    d.push_back({"Card", "3D", xform({Div("Card"), I("rows", "rows", 4, 1, 64), I("columns", "columns", 4, 1, 64),
                                      B("image_aspect", "image aspect", true)}),
                 "A flat card, 1 unit wide, textured with its img input."});
    d.push_back({"Cube", "3D", xform({Div("Cube"), {"cube", "cube (x y z r t n)", Knob::Json, json::array({-0.5, -0.5, -0.5, 0.5, 0.5, 0.5}), 0, 1, {}, ""}}),
                 "A box, textured with its img input on each face."});
    d.push_back({"Sphere", "3D", xform({Div("Sphere"), F("radius", "radius", 1, 0, 10), I("rows", "rows", 15, 2, 128),
                                        I("columns", "columns", 30, 3, 256)}),
                 "A sphere (latitude / longitude texture mapping)."});
    d.push_back({"Cylinder", "3D", xform({Div("Cylinder"), F("radius", "radius", 1, 0, 10), F("height", "height", 2, 0, 20),
                                          I("rows", "rows", 1, 1, 64), I("columns", "columns", 30, 3, 256),
                                          B("close_top", "close top", false), B("close_bottom", "close bottom", false)}),
                 "A cylinder along Y."});
    d.push_back({"ReadGeo", "3D", xform({Div("File"), File("file", "file")}), "Reads an OBJ model (with its UVs), textured with its img input."});
    {
        // GeoGen: the generate settings first, then the transform (like other geometry)
        std::vector<KnobDef> k = {
            InfoRow("pointmesh", ""),
            Tip(C("quality", "quality", "High", {"Draft", "High", "Ultra"}),
                "Draft: 512 voxels, quick (fits 8-12 GB). High: 1024. Ultra: 1536, finest detail, slowest"),
            Tip(I("seed", "seed", 0, 0, 2147483647), "Another seed gives another take on the hidden sides"),
            Tip(I("triangles", "triangles", 200000, 1000, 2000000), "The mesh is simplified to about this many"),
            C("texture_size", "texture size", "2048", {"1024", "2048", "4096"}),
            Tip(C("vram", "GPU memory", "Auto", {"Auto", "Full", "Low"}),
                "Low moves each model to the GPU only while it runs (TRELLIS.2's low-VRAM mode): slower, fits 12-16 GB. "
                "Auto: Low below 24 GB"),
            Tip(I("steps", "steps", 0, 0, 100), "Sampling steps for each stage; 0: the model's own"),
            Tip(B("use_alpha", "use image alpha", true),
                "A picture with an alpha cut-out is used as it is; otherwise the object is cut out by BiRefNet (or by the mask input)"),
            Tip(C("mask_channel", "mask from", "alpha", {"alpha", "luminance"}), "Which channel of the mask input says what the object is"),
            Btn("geogen_save", "Save GLB + OBJ...",
                "The generated files: GLB (PBR material) and OBJ with its MTL and texture maps, as generated (without this node's transform)"),
            Btn("abc_export", "Alembic (.abc)...", "The mesh, placed by this node's transform, as Alembic")};
        auto t = xform({});
        k.push_back(Div("Transform"));
        k.insert(k.end(), t.begin(), t.end());
        d.push_back({"GeoGen", "AI", k,
                     "Image to 3D: TRELLIS.2 (Microsoft, MIT) makes a textured mesh of the object in the picture on the img input "
                     "(the frame shown when you press Generate 3D). Geometry like ReadGeo: view it in 3D, feed it to Scene or "
                     "SceneRender, export GLB / OBJ / Alembic. Its 2D output is the baked texture. The object is cut out by "
                     "the image's alpha, the mask input, or BiRefNet. Needs an NVIDIA GPU (24 GB for High at full speed; "
                     "Draft or GPU memory Low for 12-16 GB). Runs on the ML worker."});
    }
    {
        auto k = xform({});
        k.insert(k.begin(),
                 {InfoRow("pointmesh", ""), Btn("pointmesh_obj", "Export OBJ..."),
                  Btn("pointmesh_edit", "Make editable mesh", "An EditMesh with this mesh (it takes this node's place): merge, extrude, bridge, remesh, move points"),
                  C("reference", "reference view", "middle of the shot", {"middle of the shot", "frame"}),
                  When(F("reference_frame", "reference frame", 1, -100000, 100000), "reference=frame"),
                  F("max_error", "max point error (px)", 0, 0, 50, "Leave out points the solve placed badly (0 = 3x the solve's error)"),
                  Div("clean-up"),
                  F("depth_jump", "depth step (x local)", 4, 0, 20, "Cut where a point is off the surface around its neighbour by this many times the solve's typical noise: keeps foreground and background apart, while a floor seen at a low angle stays whole (lower: more cuts; 0 = off)"),
                  F("max_edge", "max edge (x local)", 3, 0, 20, "Cut edges this many times longer than the spacing around them: slivers along the outline (0 = off)"),
                  F("reach", "reach (x typical edge)", 3, 0, 20, "How far points connect: no edge longer (as seen from the reference view) than this many times the typical edge between neighbouring points. Lower: only close neighbours join (more gaps); higher: bridges wider gaps (0 = no limit). Triangles never overlap - they're laid out without crossing as seen from the reference view"),
                  F("max_angle", "max angle", 88, 0, 90, "No triangle seen closer than this to edge-on, degrees (0 = off)"),
                  F("outliers", "outliers (x noise)", 4, 0, 20, "Leave out stray points: a depth that none of the points around it share, this many times beyond the solve's local noise (they make spikes; 0 = keep them)"),
                  Tip(I("smooth", "smooth", 2, 0, 20), "Even out the solve's noise without rounding off corners or steps (points move along their view ray, so the projection still lines up)"),
                  Tip(I("subdivide", "subdivide", 1, 0, 3), "Split every triangle in four this many times, rounding the surface off between the points (the solved points stay put; each level is 4x the triangles)"),
                  Div("transform")});
        d.push_back({"PointsToMesh", "3D", k,
                     "Rough geometry from a solved CameraTracker's points (tracker input): triangulated as seen from the reference view, "
                     "without triangles across depth jumps. UVs are that view, so the plate on img projects onto it. Export OBJ for other apps."});
    }
    {
        auto k = xform({});
        k.insert(k.begin(),
                 {InfoRow("editmesh", ""),
                  InfoRow("editmesh_mode", "select"),
                  Btn("mesh_select_all", "Select all"), Same(Btn("mesh_select_none", "Select none"), true),
                  Same(Btn("mesh_select_invert", "Invert"), true),
                  Div("edit"), Btn("mesh_delete", "Delete", "Removes what is selected: points (and the faces using them), edges (the faces using them), or faces"),
                  Same(Btn("mesh_extrude", "Extrude", "Faces: out along their normal with walls round them. Edges: a strip of new faces. Points: the faces / edges they make up. The copy is selected - move it with W. UVs kept"), true),
                  Same(Btn("mesh_merge", "Merge at center", "The selected points become one, at their centre (UV averaged)"), true),
                  Same(Btn("mesh_bridge", "Bridge edges", "Join two selected open edges / holes with a strip of faces"), true),
                  F("extrude_distance", "extrude distance", 0.1, -10, 10, "How far Extrude pushes the copy (faces: along their normal; edges / points: along the surface normal). 0: in place, then move it with W"),
                  Div("remesh"),
                  F("remesh_edge", "edge size (x now)", 1, 0.1, 4, "Target edge length as a multiple of the current average: 1 evens the mesh out, 0.5 makes it about 4x denser"),
                  I("remesh_passes", "passes", 4, 1, 20),
                  Btn("mesh_remesh", "Remesh", "Even triangles over the same surface; the outline stays and UVs come from the surface"),
                  Div("transform")});
        d.push_back({"EditMesh", "3D", k,
                     "An editable mesh (make one from PointsToMesh). Pick points, edges or faces (1 / 2 / 3 over the 3D viewer) - click or "
                     "drag a box; Shift adds, Ctrl removes - and move / rotate / scale them with W / E / R; delete, extrude, merge, bridge "
                     "and remesh here. UVs are kept through every edit."});
    }
    d.push_back({"TransformGeo", "3D", xform({}), "Moves the geometry coming into it."});
    d.push_back({"Scene", "3D", {}, "Gathers geometry, cameras and axes for SceneRender and the 3D view."});
    d.push_back({"Project3D", "3D", {B("crop", "crop", true)},
                 "A material: projects its img through its cam input onto the geometry it feeds (camera projection)."});
    d.push_back({"SceneRender", "3D",
                 {C("antialiasing", "antialiasing", "medium", {"none", "low", "medium", "high"}),
                  C("filter", "texture filter", "trilinear", {"impulse", "bilinear", "trilinear"}),
                  B("z_channel", "depth.Z output", true), B("motion_vectors", "motion vectors (forward / backward)", false),
                  Div("Motion blur"), I("motionblur", "samples (0 = off)", 0, 0, 64), F("shutter", "shutter (frames)", 0.5, 0, 2),
                  C("shutter_offset", "shutter offset", "centred", {"centred", "start", "end"})},
                 "Renders the 3D scene (obj/scn) through the camera (cam) over the background (bg). Motion blur renders "
                 "several moments across the shutter; motion vectors feed VectorBlur."});
    d.push_back({"BlenderRender", "3D",
                 {File("blender", "blender executable"), File("file", ".blend file"),
                  C("engine", "engine", "cycles", {"cycles", "eevee", "workbench", "file"}),
                  C("device", "device", "auto", {"auto", "gpu", "cpu"}), I("samples", "samples", 64, 1, 4096),
                  B("denoise", "denoise", true), B("transparent", "transparent bg", true),
                  C("camera", "camera", "input", {"input", "file"}),
                  C("geometry", "Welder geometry", "visible", {"visible", "shadow catcher", "holdout"}),
                  C("shader", "geometry shader", "principled", {"principled", "emission"}),
                  Div("Passes"), B("pass_depth", "depth", true), B("pass_normal", "normal", false),
                  B("pass_vector", "motion vectors", false), B("pass_position", "position", false),
                  B("pass_mist", "mist", false), B("pass_diffuse", "diffuse", false),
                  B("pass_glossy", "glossy", false),
                  B("pass_transmission", "transmission", false), B("pass_emission", "emission", false),
                  B("pass_environment", "environment", false), B("pass_ao", "AO", false),
                  B("pass_shadow", "shadow catcher", false), B("pass_cryptomatte", "cryptomatte", false),
                  Div("Frames"), I("frame_offset", "frame offset", 0, -10000, 10000),
                  I("frames_ahead", "frames per launch", 8, 1, 1000),
                  Txt("python", "python",
                      "Runs inside Blender after the scene is set up: bpy, scene and job are defined.")},
                 "Renders with your Blender (Cycles / EEVEE) through the Welder camera (cam), with Welder geometry (scn) "
                 "as visible objects, shadow catchers or holdouts; a .blend is optional. Frames render in the background "
                 "and are cached; passes arrive as channels (depth.Z, N, P, forward/backward, diffdir, ...)."});
    d.push_back({"ReadSplat", "3D", xform({Div("File"), File("file", "file")}),
                 "Reads Gaussian splats (.ply from Welder, Postshot, nerfstudio, Polycam, ...) for SplatRender and the 3D view."});
    d.push_back({"SplatRender", "3D",
                 {C("colorspace", "splat colours", "sRGB", {"sRGB", "linear"}), B("antialiased", "antialiased", true),
                  B("z_channel", "depth.Z output", true)},
                 "Renders Gaussian splats (splat: a ReadSplat / GaussianSplat, or a Scene of them) through the camera (cam) over bg."});
    d.push_back({"CameraTracker", "3D", {},
                 "Tracks features through the shot and solves the 3D camera; exports a Camera, cards on tracked points and camera files."});
    {
        auto S_ = [](KnobDef k) { return OnTab(k, "Settings"); };
        auto X_ = [](KnobDef k) { return OnTab(k, "Transform"); };
        KnobDef ref = Field(F("reference_frame", "reference frame", 1, -100000, 100000, "The frame the transform leaves as it is"), 90);
        ref.def = "$first";
        KnobDef smooth = Comps(Field(XYZ("smooth", "smooth", json::array({0, 0, 0}), 0, 100), 60), {"t", "r", "s"});
        d.push_back({"Tracker", "Transform",
                     {InfoRow("tracker_panel", ""),  // the Tracker tab (drawn by the tracker's own panel)
                      // ---- Settings
                      S_(Div("General")),
                      S_(Width(C("channels", "track channels", "rgb", {"rgb", "rgba", "alpha"}), 110)),
                      S_(Same(B("track_red", "red", true))), S_(Same(B("track_green", "green", true))), S_(Same(B("track_blue", "blue", true))),
                      S_(Same(EnableIf(B("track_alpha", "alpha", true), "channels=rgba|alpha"))),
                      S_(Tip(Width(C("pretrack_filter", "pre-track filter", "adjust contrast", {"none", "adjust contrast", "median"}), 130),
                             "Applied to the patterns before they're compared: adjust contrast (recommended) stretches them, median takes out noise")),
                      S_(Tip(B("adjust_for_luminance_changes", "adjust for luminance changes", false),
                             "Allow for the feature getting brighter or darker. Slower, and less exact when the light doesn't change")),
                      S_(Tip(I("max_iter", "max iterations", 100, 1, 100), "Most refinement steps per frame")),
                      S_(Tip(Log(F("epsilon", "epsilon / resolution", 0.01, 0.001, 1)), "A match is accepted once a step moves the pattern less than this (px)")),
                      S_(Tip(Log(F("max_error", "max_error", 0.2, 0.01, 1)), "A track stops when its error goes above this")),
                      S_(Tip(B("clamp_footage", "clamp super-white, sub-zero footage", true), "Clamp the patterns to 0-1 before matching")),
                      S_(Tip(B("show_error_on_track_links", "show error on track paths", false), "Colour the track paths by error: green good, amber fair, red poor")),
                      S_(B("hide_progress_bar", "hide progress bar", false)),
                      S_(Tip(Width(C("snap_to_markers", "snap to markers", "off", {"off", "blob", "corner"}), 90),
                             "While a track is dragged, snap it to the blob (dot) or corner under it")),
                      S_(Width(C("zoom_window_behavior", "show zoom window", "always", {"always", "on track change", "when tracking", "when tracking or track change", "never"}), 200)),
                      S_(Width(C("zoom_window_size", "zoom size / mag.", "200px", {"100px", "200px", "300px", "400px"}), 80)),
                      S_(Same(Width(C("zoom_magnification_size", "", "x1", {"x1", "x2", "x4", "x8"}), 60), true)),
                      S_(Width(C("zoom_window_filter_behaviour", "zoom window filter", "on playback", {"always", "on playback", "never"}), 110)),
                      S_(Div("Auto-Tracking")),
                      S_(Tip(B("predict_track", "predict track", false), "Look for the feature where its motion so far says it will be")),
                      S_(Tip(Width(C("warp", "warp type", "Translate", {"Translate", "Translate/Rotate", "Translate/Scale", "Translate/Rotate/Scale", "Affine"}), 170),
                             "How the pattern may change while it's matched: Translate is fastest; the others follow features that turn or change size")),
                      S_(Tip(Width(C("grab_behavior", "pattern grab behavior", "if error above", {"on first frame", "every frame", "every n frames", "if error above", "if error below", "custom"}), 150),
                             "When to take a new reference pattern from the frame just tracked")),
                      S_(EnableIf(I("grab_interval", "every n frames", 0, 0, 100), "grab_behavior=every n frames|custom")),
                      S_(EnableIf(Log(F("grab_error_above", "when error >", 0.05, 0.001, 1)), "grab_behavior=if error above|custom")),
                      S_(EnableIf(Log(F("grab_error_below", "when error <", 0, 0.001, 1)), "grab_behavior=if error below|custom")),
                      S_(Tip(B("auto_regrab_pattern", "when tracking is stopped", false), "Take a new pattern where a track is when tracking stops")),
                      S_(Tip(B("regrab_when_offset", "when tracker is moved", true), "Take a new pattern when a track is moved by hand")),
                      S_(Div("Keyframe Tracking")),
                      S_(Tip(B("retrack_on_move", "retrack when keyframe is moved / created", true),
                             "Moving a track sets a keyframe and tracks again between it and the keyframes either side")),
                      S_(Tip(B("create_key_on_move", "create new key when track is moved", true), "Moving a track by hand makes a keyframe there")),
                      S_(Tip(B("auto_tracks_delete_keyframes", "auto-tracks delete keyframes", true),
                             "On: tracking forward / backward replaces the keyframes it runs over. Off: it keeps them and picks up from each")),
                      S_(Width(C("keyframe_display", "keyframe display", "scroll, single line only", {"all", "nearest, single line only", "scroll, single line only", "none"}), 200)),
                      S_(Field(I("keyframe_size", "keyframe size", 100, 40, 300), 70)),
                      S_(Tip(Field(I("max_number_of_keyframe_tracks_to_display", "on_screen key-track limit", 3, 0, 20), 70),
                             "Most tracks whose keyframe snapshots show in the viewer (0: the selected ones)")),
                      // ---- Transform
                      X_(Tip(Width(C("transform", "transform", "none", {"none", "stabilize", "stabilize 1pt", "match-move", "match-move 1pt", "remove jitter", "add jitter",
                                                                     "corner pin match-move", "corner pin stabilize"}), 170),
                             "corner pin: the perspective of a flat surface from its tracks (the enabled tracks with T on: 4 for a "
                             "corner pin, more to average out noise). Where some are lost it carries on with the rest (3: affine, "
                             "2: scale and rotation, 1: position). Smooth t averages the track positions")),
                      X_(ref), X_(Same(Btn("tracker_ref_here", "set to current frame", "Make the frame you're on the reference frame"), true)),
                      X_(Tip(F("jitter_period", "jitter period", 10, 1, 100), "Frames averaged to find the steady motion (remove / add jitter)")),
                      X_(Tip(smooth, "Frames averaged to smooth the translation, rotation and scale")),
                      X_(Tip(B("livelink_transform", "live-link transform", true), "The transform follows the tracks as they change (always on in Welder)")),
                      X_(InfoRow("tracker_xform", "")),
                      X_(Width(C("filter", "filter", "cubic", {"impulse", "cubic", "keys", "simon", "rifman", "mitchell", "parzen", "notch",
                                                           "lanczos4", "lanczos6", "sinc4", "bilinear"}), 110)),
                      X_(Same(B("clamp", "clamp", false))), X_(Same(B("black_outside", "black outside", true))),
                      X_(Log(F("motionblur", "motionblur", 0, 0, 4))), X_(F("shutter", "Shutter Length", 0.5, 0, 2)),
                      X_(Width(C("shutteroffset", "Shutter Offset", "start", {"centred", "start", "end", "custom"}), 100)),
                      X_(Same(EnableIf(F("shuttercustomoffset", "", 0, -1, 1), "shutteroffset=custom"), true))},
                     "2D point tracks: tracking, keyframe tracking and offsets in the viewer; Fill gaps for frames where a track lost its "
                     "feature; stabilize, match-move, jitter and a live corner pin on the Transform tab."});
    }
    d.push_back({"PlanarTracker", "Transform",
                 {InfoRow("planar_panel", ""),  // the PlanarTracker tab (drawn by its own panel)
                  OnTab(F("min_score", "min match", 0.75, 0, 1, "Tracking stops when the region matches worse than this (1 = perfect)"), "Settings"),
                  OnTab(Tip(Width(C("transform", "transform", "none", {"none", "match-move", "stabilize"}), 170),
                            "match-move: the reference frame warped onto each frame. stabilize: each frame warped back onto the reference"), "Transform"),
                  OnTab(Width(C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic", "keys", "simon", "rifman", "mitchell", "parzen", "notch",
                                                             "lanczos4", "lanczos6", "sinc4"}), 110), "Transform"),
                  OnTab(Same(B("clamp", "clamp", false)), "Transform"), OnTab(Same(B("black_outside", "black outside", true)), "Transform")},
                 "Tracks a flat surface (perspective, rotation, scale) from a region drawn in the viewer."});
    {
        KnobDef ref = F("reference_frame", "reference frame", 1, -100000, 100000,
                        "Where this node leaves the image as it is: the motion is measured from here");
        ref.def = "$first";
        d.push_back({"ReferenceLink", "Transform",
                     {ref, Same(Btn("reflink_this_frame", "this frame", "Make the frame you're on the reference frame"), true),
                      C("transform", "transform", "match-move", {"match-move", "stabilize"}), InfoRow("reflink", "link"),
                      Div(""), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"}), B("black_outside", "black outside", true),
                      F("motionblur", "motion blur", 0, 0, 4), F("shutter", "shutter", 0.5, 0, 2),
                      C("shutteroffset", "shutter offset", "centred", {"centred", "start", "end"})},
                     "Reference-linked tracking: applies the motion of the node on its link input (a Tracker, PlanarTracker, "
                     "FourPoint, Transform...) relative to this node's own reference frame. Copy it anywhere in the tree, each "
                     "with its own reference frame. Linked to another ReferenceLink with nothing on its image input (a hub), it "
                     "follows whatever that one links to - reconnect the hub to swap the tracking everywhere."});
    }
    {
        KnobDef ref = F("reference_frame", "reference frame", 1, -100000, 100000,
                        "Match Move / Stabilize: the frame where the image is left as it is");
        ref.def = "$first";
        d.push_back({"CardTransform", "Transform",
                     {Width(C("card", "card", "", {}), 160), Width(C("mode", "mode", "insert", {"insert", "match-move", "stabilize"}), 110),
                      ref, Same(Btn("reflink_this_frame", "this frame", "Make the frame you're on the reference frame"), true),
                      B("clip_to_card", "clip to card", false), Width(C("bbox", "bbox", "expand", {"expand", "format"}), 90),
                      Div(""),
                      Width(C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic", "keys", "simon", "rifman", "mitchell",
                                                            "lanczos4", "lanczos6", "sinc4"}), 110),
                      B("black_outside", "black outside", true), F("motionblur", "motion blur", 0, 0, 4),
                      F("shutter", "shutter", 0.5, 0, 2), C("shutteroffset", "shutter offset", "centred", {"centred", "start", "end"})},
                     "Moves the image with a card of the Scene3D on its 'scene' input, seen through the scene's camera. Insert pins "
                     "the whole image onto the card; Match Move makes something lined up with the plate at the reference frame "
                     "follow the card; Stabilize holds the card's surface still. Concatenates with other transforms."});
    }
    d.push_back({"FourPoint", "Transform",
                 {XY("to1", "to1", "$corner1", -4000, 8000), XY("to2", "to2", "$corner2", -4000, 8000),
                  XY("to3", "to3", "$corner3", -4000, 8000), XY("to4", "to4", "$corner4", -4000, 8000),
                  Div("from"), XY("from1", "from1", "$corner1", -4000, 8000), XY("from2", "from2", "$corner2", -4000, 8000),
                  XY("from3", "from3", "$corner3", -4000, 8000), XY("from4", "from4", "$corner4", -4000, 8000),
                  B("invert", "invert", false), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"}),
                  Div("reference link"), Btn("reflink_new", "ReferenceLink", "A ReferenceLink following this corner pin, referenced to the current frame"),
                  Same(Btn("reflink_new_stab", "ReferenceLink (stabilize)"), true)},
                 "Maps the four 'from' corners onto the four 'to' corners (bottom-left first, counter-clockwise)."});
    d.push_back({"Position", "Transform", {XY("translate", "translate", json::array({0, 0}), -1000, 1000)}, ""});
    d.push_back({"Reformat", "Transform",
                 {Width(C("type", "type", "to format", {"to format", "to box", "scale"}), 110),
                  When(Fmt("format", "output format"), "type=to format"),
                  When(Field(F("box_width", "width/height", 1920, 1, 16384), 70), "type=to box"),
                  When(Same(Field(F("box_height", "", 1080, 1, 16384), 70), true), "type=to box"),
                  When(Same(B("box_fixed", "force this shape", false)), "type=to box"),
                  When(Par("How many times wider than high a pixel of the result is shown. 0: the project's. Picking a format sets it.\n"
                           "The picture keeps its shape as shown: a 2:1 squeezed plate to a format with square pixels comes out unsqueezed."),
                       "type=to format|to box"),
                  When(Split(XY("scale", "scale", json::array({1, 1}), 0.1, 10)), "type=scale"),
                  Width(C("resize", "resize type", "width", {"none", "width", "height", "fit", "fill", "distort"}), 90),
                  B("center", "center", true), B("flip", "flip", false), Same(B("flop", "flop", false)),
                  Same(B("turn", "turn", false)), B("black_outside", "black outside", false),
                  B("pbb", "preserve bounding box", false),
                  Width(C("filter", "filter", "cubic", {"impulse", "cubic", "keys", "simon", "rifman", "mitchell", "parzen", "notch",
                                                         "lanczos4", "lanczos6", "sinc4", "bilinear"}), 110),
                  Same(B("clamp", "clamp", false))},
                 ""});
    d.push_back({"MatchSize", "Transform",
                 {Width(C("resize", "resize type", "width", {"none", "width", "height", "fit", "fill", "distort"}), 90),
                  B("center", "center", true), B("flip", "flip", false), Same(B("flop", "flop", false)),
                  Same(B("turn", "turn", false)), B("black_outside", "black outside", false),
                  B("pbb", "preserve bounding box", false),
                  Width(C("filter", "filter", "cubic", {"impulse", "cubic", "keys", "simon", "rifman", "mitchell", "parzen", "notch",
                                                         "lanczos4", "lanczos6", "sinc4", "bilinear"}), 110),
                  Same(B("clamp", "clamp", false))},
                 "Resizes the Source input to the size of the Target input: the Target sets the format, the Source is "
                 "scaled to match it, fitted by the resize type (as Reformat). Only the Target's size is used, not its picture."});
    d.push_back({"LensDistortion", "Transform",
                 {C("mode", "mode", "undistort", {"undistort", "redistort"}), C("output", "output", "image", {"image", "stmap"}),
                  F("k1", "k1", 0, -0.5, 0.5, "radial: negative = barrel, positive = pincushion"), F("k2", "k2", 0, -0.5, 0.5),
                  F("k3", "k3", 0, -0.5, 0.5), XY("center", "centre offset", json::array({0, 0}), -0.2, 0.2),
                  F("squeeze", "anamorphic squeeze", 1, 0.5, 2), C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"})},
                 "Removes (undistort) or adds back (redistort) lens distortion. Connect a solved CameraTracker to 'lens' "
                 "to use its lens. Output 'stmap' writes the mapping as an ST map for other programs."});
    d.push_back({"STMap", "Transform",
                 {Tip(C("uv", "uv channels", "R,G", {}),
                      "The stmap input's channels holding u and v: R, G, or a layer pair it carries (a SurfaceLock's\n"
                      "stmap.u, stmap.v or stabilise.u, stabilise.v, ...)"),
                  C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic"})},
                 "Moves src's pixels by an ST map: each pixel takes src at (u * width, v * height) of the stmap input."});
    d.push_back({"Crop", "Transform", {{"box", "box", Knob::Box, "$box", 0, 4096, {}, ""}, B("reformat", "reformat", false), F("softness", "softness", 0, 0, 100)}, ""});
    // ---------------------------------------------------------------- AI (ML worker)
    auto frames = [&](std::vector<KnobDef> k) {
        k.push_back(Div("Frames"));
        k.push_back(C("range", "frame range", "input", {"input", "custom"}));
        k.push_back(When(I("first", "first", 1, -10000, 100000), "range=custom"));
        k.push_back(When(I("last", "last", 100, -10000, 100000), "range=custom"));
        return k;
    };
    auto ltxMemory = [&](std::vector<KnobDef> k) {
        k.push_back(Div("Memory (24 GB cards: fp8 + cpu)"));
        k.push_back(C("quantization", "quantization", "fp8", {"fp8", "bf16"}));
        k.push_back(C("offload", "weights", "cpu", {"cpu", "disk", "none"}));
        k.push_back(I("max_size", "max size", 1280, 256, 1920));
        k.push_back(I("chunk_frames", "frames per pass", 97, 9, 145));
        k.push_back(I("overlap", "overlap", 8, 0, 24));
        k.push_back(C("colorspace", "input is", "sRGB", {"sRGB", "linear"}));
        return k;
    };
    d.push_back({"LTX", "AI",
                 frames(ltxMemory({C("preset", "IC-LoRA", "Pixel Upscaler x2",
                                     {"Pixel Upscaler x2", "Water Simulation", "Colorization", "Decompression", "Deblur",
                                      "Day to Night", "Union Control (depth)", "Union Control (edges)",
                                      "Union Control (as is)", "Union Control (pose)", "Motion Control", "Inpaint",
                                      "Outpaint", "Relight", "Layout to Render", "Clean Plate", "Ingredients",
                                      "Pixel Upscaler x4", "Instant Shave", "SDR to HDR", "Alpha Gen"}),
                                   S("prompt", "prompt", ""), F("lora_strength", "LoRA strength", 1, 0, 1.5),
                                   F("ref_strength", "reference strength", 1, 0, 1), I("seed", "seed", 1234, 0, 99999),
                                   Tip(C("stages", "stages", "preset", {"preset", "one", "two", "two + IC-LoRA"}),
                                     "preset: the preset's recipe (Layout to Render: two + IC-LoRA). two: LTX's 2x latent "
                                     "upscale pass; + IC-LoRA keeps the reference (and your LoRAs) on it too"),
                                   Div("Style"),
                                   F("style_strength", "style strength", 1, 0, 1,
                                     "how closely the first frame follows the style input (its frame at the start of the range)"),
                                   Tip(B("chain_windows", "chain windows", true),
                                     "long shots: each window starts from the frame the last one made, so the look holds"),
                                   Div("LoRAs"),
                                   J("loras", "LoRA stack", json::array(),
                                     "your LoRAs, applied with the preset's IC-LoRA: [{\"enabled\": true, \"file\": name, \"weight\": -2..2}, ...]"),
                                   Div("Control"),
                                   C("control", "reference", "preset", {"preset", "input", "depth", "canny", "pose", "inpaint", "outpaint", "relight"}),
                                   When(I("canny_low", "canny low", 92, 0, 255), "control=canny"),
                                   When(I("canny_high", "canny high", 200, 0, 255), "control=canny"),
                                   F("light_azimuth", "light azimuth", 45, -180, 180, "relight: 0 = from the right, 90 = from the camera"),
                                   F("light_elevation", "light elevation", 30, -90, 90, "relight"),
                                   I("mask_grow", "mask grow", 8, 0, 64)})),
                 "LTX-2.5 video-to-video with an IC-LoRA: the src clip guides the generation, the style input (an image) sets "
                 "the first frame's look, and a LoRA stack adds your LoRAs (runs on the ML worker)."});
    d.push_back({"AlphaGen", "AI",
                 frames(ltxMemory({B("premultiply", "premultiply", true), B("invert", "invert", false),
                                   I("seed", "seed", 1234, 0, 99999)})),
                 "LTX Alpha Gen: a matte for the clip without a green screen (white = foreground). Runs on the ML worker."});
    {
        // checkpoint, base and sampler list what's on this machine (ImageGenNode::knobChoices)
        auto Dyn = [](const char* n, const char* l, const char* def, const char* tip) {
            KnobDef k = C(n, l, def, {});
            k.tip = tip;
            return k;
        };
        auto Adv = [](KnobDef k) { return OnTab(k, "Advanced"); };
        auto Tip = [](KnobDef k, const char* tip) {
            k.tip = tip;
            return k;
        };
        d.push_back({"ImageGen", "AI",
                     {Div("Model"),
                      Dyn("checkpoint", "checkpoint", "", "Diffusers FLUX.2 / FLUX 3 folders and .safetensors from the checkpoints folder"),
                      Dyn("base", "base model", "auto", "what a transformer-only .safetensors runs on (auto: the matching FLUX.2 / FLUX 3 folder)"),
                      Dyn("text_encoder", "text encoder", "auto",
                          "ComfyUI split files: the text encoder a transformer-only .safetensors runs with (auto: the one that fits, from text_encoders/ or the checkpoints folder)"),
                      Dyn("vae", "VAE", "auto", "ComfyUI split files: the VAE a transformer-only .safetensors runs with (auto: the one that fits, from vae/ or the checkpoints folder)"),
                      Txt("positive_prompt", "prompt", "what to make"),
                      Txt("negative_prompt", "negative", "what to avoid ([klein] base models only: FLUX.2 [dev] and distilled models ignore it)"),
                      C("mode", "mode", "Auto", {"Auto", "Txt2Img", "Img2Img", "Inpaint"}),
                      F("denoise_strength", "denoise", 0.75, 0, 1, "Img2Img / Inpaint: 0 keeps the source, 1 replaces it"),
                      Div("LoRAs"),
                      J("loras", "LoRA stack", json::array(), "[{\"enabled\": true, \"file\": name, \"weight\": -2..2}, ...]"),
                      Div("Image"),
                      I("width", "width", 1024, kImageGenMinSize, 2048), I("height", "height", 1024, kImageGenMinSize, 2048),
                      Tip(I("steps", "steps", 28, 1, 100), "FLUX.2 about 28; FLUX 3 [klein] 4 to 16; FLUX 3 [klein] base about 50"),
                      F("guidance_scale", "guidance", 4.0, 0, 20, "FLUX.2 [dev]: embedded guidance; [klein] base: CFG (FLUX 3: about 3.5)"),
                      Dyn("sampler", "sampler", "euler", ""),
                      I("seed", "seed", 0, 0, 2147483647), C("seed_mode", "after a run", "Increment", {"Fixed", "Increment", "Randomize"}),
                      I("batch_count", "batch", 1, 1, 16), I("take", "take", 0, 0, 15),
                      Adv(Div("Source")), Adv(C("fit", "fit source", "crop", {"crop", "pad", "stretch"})),
                      Adv(B("use_reference", "source as reference", false)),
                      Adv(Div("FLUX 3")),
                      Adv(Tip(B("prompt_upsampler", "prompt upsampler", false),
                              "rewrite the prompt with BFL's 9B upsampler (flux-3-image-klein-pup, next to the model) "
                              "before generating; slow, and an 18 GB download")),
                      Adv(Div("Mask")), Adv(C("mask_channel", "mask from", "alpha", {"alpha", "luminance"})),
                      Adv(B("invert_mask", "invert mask", false)), Adv(I("mask_grow", "grow", 8, -64, 64)),
                      Adv(I("mask_feather", "feather", 8, 0, 64)),
                      Adv(Div("Memory")), Adv(C("dtype", "precision", "bf16", {"bf16", "fp16", "fp32"})),
                      Adv(C("offload", "offload", "auto", {"auto", "model", "group", "sequential", "none"})),
                      Adv(B("vae_tiling", "VAE tiling", false)),
                      Adv(Div("Preview")), Adv(I("preview_every", "every n steps", 1, 0, 10)),
                      Adv(I("preview_size", "size", 512, 64, 1024))},
                     "All-in-one AI image generation (FLUX.2 [dev] / [klein], FLUX 3 [klein]): checkpoint, prompts, a LoRA stack, "
                     "sampler and batch in one node; source / mask inputs for Img2Img and Inpaint. Runs on the ML worker."});
    }
    d.push_back({"GaussianSplat", "AI",
                 frames({C("init", "cameras from", "camera input", {"camera input", "MapAnything"}),
                         I("iterations", "iterations", 7000, 500, 60000), I("max_size", "max size", 1600, 256, 4096),
                         I("sh_degree", "SH degree", 3, 0, 3), B("refine_poses", "refine cameras", true),
                         B("refine_focal", "refine focal", false), B("antialiased", "antialiased", true),
                         B("densify", "densify", true), I("max_splats", "max splats", 3000000, 10000, 10000000),
                         I("frame_step", "every nth frame", 1, 1, 20),
                         C("mask_mode", "mask", "none", {"none", "exclude", "include"}),
                         C("view", "show", "source", {"source", "reconstruction"})}),
                 "Trains Gaussian splats from the plate (src) and its camera (cam), refining the camera as it goes. "
                 "Feed it to SplatRender; its camera output is the refined one."});
    d.push_back({"Depth", "AI",
                 frames({Tip(C("size", "model", "small", {"small", "base", "large"}),
                             "small: fast, Apache 2.0 - fine for client work. base / large: more detail, but their weights are "
                             "CC-BY-NC-4.0 (non-commercial use only)"),
                         Tip(C("kind", "depth", "relative", {"relative", "metric (metres)"}),
                             "relative: the scene's shape, no units (enough for DepthMix). metric: distance in metres "
                             "(depth.Z = 1 / metres, like SceneRender's), to line up with a 3D scene"),
                         Tip(I("max_size", "max size", 1280, 256, 4096), "The frames are made this small (long side) for the model; "
                                                                        "the depth is scaled back up to the plate"),
                         Tip(I("input_size", "detail", 518, 280, 1036), "The model's working size: higher = finer depth edges, slower, more GPU memory"),
                         Tip(B("split_cuts", "split at cuts", true), "Run each shot of a cut sequence on its own (depth carried across a cut goes wrong)"),
                         B("fp32", "full precision (slower)", false),
                         C("view", "view", "plate + depth.Z", {"plate + depth.Z", "depth (grey)"})}),
                 "Video Depth Anything: depth for the whole shot that holds steady from frame to frame (no flicker), as depth.Z. "
                 "Feed it to DepthMix's depth input, DepthDefocus, or anything that reads depth. Runs on the ML worker."});
    d.push_back({"CorridorKey", "AI",
                 frames({Tip(C("view", "view", "keyed", {"keyed", "plate + matte", "matte"}),
                             "keyed: CorridorKey's despilled foreground with its matte. plate + matte: your plate untouched, "
                             "only the alpha replaced (to despill your own way). matte: the alpha in RGB"),
                         Tip(B("premultiply", "premultiply", true), "keyed view: multiply the foreground by the matte"),
                         Tip(F("despill", "despill", 0.5, 0, 1), "How much green / blue spill CorridorKey takes out of the foreground"),
                         Div("hint"),
                         Tip(C("hint_frames", "use hint", "every frame", {"every frame", "first frame", "none"}),
                             "The hint input: a rough matte (white = keep), e.g. a quick ScreenKeyer or a garbage roto. "
                             "Without one, CorridorKey picks the subject itself"),
                         Tip(C("hint_channel", "hint from", "alpha", {"alpha", "luminance"}), "Which part of the hint input is the matte"),
                         Tip(F("hint_quality", "hint trust", 0.95, 0.05, 1),
                             "How much to trust the hint: 0.95 a good matte, 0.75 a rough automatic one, 0.5 or less a scribble"),
                         Tip(B("carry_hint", "carry the matte forward", true), "Feed each stretch of the clip the matte found so far"),
                         Div("memory"),
                         Tip(I("max_size", "max size", 0, 0, 8192),
                             "0: key at the plate's full size. Otherwise the frames are made this small (long side) first, "
                             "which is much quicker (half the size: a quarter of the pixels); the result is scaled back up"),
                         Tip(B("restore_detail", "full size detail", false),
                             "With a max size: the matte follows the full size plate's edges, and solid parts get the plate's own "
                             "detail back, instead of a soft scale up. Key again after changing it"),
                         Tip(I("window", "frames at once", 0, 0, 80),
                             "How many frames CorridorKey looks at together (more: steadier, more GPU memory). "
                             "0: the most that fit your GPU (24 GB: 48 at 1080p, 8 at 4K)"),
                         Tip(B("low_vram", "low VRAM", false), "With a set number of frames at once: slower, much less GPU memory, "
                                                                "same result (0 frames at once picks this by itself)"),
                         Div("key folder"),
                         InfoRow("corridorkey_folder", ""),
                         Tip(File("bake_path", "key folder"),
                             "A folder for the finished key (half-float EXRs and a manifest), e.g. on a network share: render "
                             "nodes and other artists who open this comp read the key from here, without keying again. "
                             "One folder per CorridorKey node. Relative paths start at the comp's folder"),
                         Tip(B("auto_save", "save when keyed", true), "Save each finished key to the key folder by itself"),
                         Btn("corridorkey_save", "Save Key to Folder",
                             "Copy the current key into the key folder now (frames already there are skipped)")}),
                 "CorridorKey 2.0 by Corridor Digital: AI green / blue screen keying that looks at the whole clip, for a steady matte "
                 "and real colour in hair, motion blur and glass. Optional hint input: a rough matte. Downloaded from Corridor Digital "
                 "under its own licence (CorridorKey is free to use on commercial work; not for resale). Needs a GPU: an NVIDIA RTX 30-series "
                 "or newer works best; AMD Radeon (DirectML on Windows, ROCm on Linux) and Intel Arc run it too. Runs on the ML worker."});
    // AITracker (nodes/ai_tracker): the points live in "points" (keyed x / y / vis curves), drawn and
    // edited in the viewer (ui TrackerOverlay). Tracking, AI Target (Florence-2) and Auto-Detect (RT-DETR) run there too.
    auto S_ = [](KnobDef k) { return OnTab(k, "Settings"); };
    auto X_ = [](KnobDef k) { return OnTab(k, "Transform"); };
    KnobDef aitRef = F("reference_frame", "reference frame", 1, -100000, 100000,
                       "MatchMove / Stabilize: the frame where the image is left as it is");
    aitRef.def = "$first";
    d.push_back({"AITracker", "AI",
                 {InfoRow("aitracker_points", ""),  // the points, tracking, reference frame and keys (ui TrackerOverlay)
                  Div("AI Targeting"),
                  Tip(S("ai_target", "AI Target", ""), "What to follow, in words (\"her nose\", \"the left shoe\"), found by Florence-2 (installed from the ML panel). "
                      "Enter, or Find on this frame, puts a point on it here; AI Guide finds it again while tracking"),
                  Same(Btn("ait_find_target", "Find on this frame", "Find the AI Target on this frame (Florence-2, loaded for this frame only) and put a point on it, ready to track"), true),
                  Tip(C("ai_guide", "AI Guide", "Off", {"Off", "Re-center at Cuts", "Find Start + Cuts"}),
                      "Off: the points as placed. Re-center at Cuts: start from the points as placed, find the AI Target again after each hard cut. "
                      "Find Start + Cuts: also find it on the frame you track from (a point is made for it if there is none). After a cut the "
                      "tracker starts afresh from the target; other points are keyed hidden. Florence-2 is loaded for those frames only"),
                  Tip(B("detect_cuts", "Detect Cuts", true), "Flag hard cuts while tracking (a big jump in the picture and its histogram from one frame to the next). They are listed when tracking ends; with AI Guide on, the target is found again there"),
                  Same(Width(Tip(F("cut_threshold", "threshold", 0.35, 0.05, 1), "How different two frames must be to count as a cut: lower catches softer cuts, higher ignores whip pans and flashes"), 120)),
                  Div("Auto-Detect"),
                  Btn("ait_auto_detect", "Auto-Detect Subjects", "Find the subjects on this frame (RT-DETR, installed from the ML panel; loaded for this frame only) and add a point on the centre of each"),
                  Tip(S("detect_classes", "classes", ""), "Only these kinds, comma separated (\"person, car, dog\"; the 80 COCO classes). Empty: any"),
                  Tip(F("detect_min_score", "min score", 0.5, 0.05, 1), "How sure the detector must be to add a point"),
                  Tip(I("detect_max", "max points", 10, 1, 50), "At most this many points (the surest first)"),
                  InfoRow("aitracker_export", ""),  // Empty and Export
                  S_(Tip(C("quality", "Quality", "Fast 256", {"Fast 256", "High 512"}),
                      "The size the model sees the frame at (TAPNext++, installed from the ML panel): 256 is about 4x quicker, 512 is steadier on small or fine detail")),
                  S_(Tip(C("when_hidden", "When Hidden", "Keep Tracking", {"Keep Tracking", "Pause"}),
                      "While a point is hidden (visibility under 50%): key where the model thinks it is, or key only its visibility so it holds where it was last seen")),
                  S_(Tip(B("neural_refine", "Neural Refine", true), "Where a point is clearly seen, polish the model's estimate on the full-resolution plate: its patch from the seed frame is matched round it to a fraction of a pixel (takes out the jitter of the model's 256 / 512 grid)")),
                  S_(Tip(B("track_scale", "Track Scale", false), "Also track 4 points in a tight square round each point and solve its rotation and scale every frame (keyed as the point's rotate / scale; the Transform tab uses them)")),
                  S_(F("smooth", "Smooth", 0, 0, 1, "After tracking, smooth the tracked keys (a local fit over up to 6 frames each way; the seed frame's keys stay): 0 keeps every wobble, 1 is the steadiest")),
                  X_(Tip(C("output", "transform", "None", {"None", "MatchMove", "Stabilize"}),
                      "What the node does to the image. None passes it through untouched; MatchMove moves it as the points move from the reference frame; Stabilize holds the points where they are on the reference frame. One point: position; a Track Scale point, or 2+ points: position, rotation and scale")),
                  X_(aitRef), X_(Same(Btn("ait_ref_here", "set to current frame", "Make the frame you're on the reference frame"), true)),
                  X_(Width(C("filter", "filter", "cubic", {"impulse", "bilinear", "cubic", "keys", "simon", "rifman", "mitchell", "parzen", "notch",
                                                       "lanczos4", "lanczos6", "sinc4"}), 110)),
                  X_(Same(B("black_outside", "black outside", true))),
                  X_(Log(F("motionblur", "motion blur", 0, 0, 4))), X_(F("shutter", "shutter", 0.5, 0, 2)),
                  X_(Width(C("shutteroffset", "shutter offset", "centred", {"centred", "start", "end"}), 100))},
                 "Tracks points with an image model (TAPNext++, installed from the ML panel; on the GPU with CUDA, else the CPU). "
                 "add point, then click in the viewer (or Ctrl+Alt+click); drag a point to key it on this frame. The track buttons "
                 "(or Z X C V) follow the points from this frame over the play range, keying x, y and visibility on every "
                 "frame (one undo step; Esc cancels and keeps what's done). The keys are ordinary curves in the Curve Editor. "
                 "Handles are green when seen, amber when partly hidden, red when hidden. Neural Refine polishes each point on "
                 "the full-resolution plate, Track Scale adds rotation and scale, Smooth smooths what was tracked. The Transform tab: None "
                 "passes the plate through untouched; MatchMove / Stabilize transform it (as Transform does) from the points. "
                 "AI Target + AI Guide find a subject from words (Florence-2) on the start frame and after hard cuts; "
                 "Auto-Detect Subjects puts a point on each subject it finds (RT-DETR). Both are loaded only for those frames."});
    d.push_back({"TrackMask", "AI",
                 frames({InfoRow("trackmask", ""),
                         Btn("trackmask_clear_frame", "Clear this frame", "Remove the active object's clicks and box on this frame"),
                         Same(Btn("trackmask_clear_all", "Clear object", "Remove every anchor of the active object")),
                         Tip(C("direction", "track", "both", {"both", "forward", "backward"}),
                             "Which frames Track runs: all of them, or from the frame you're on forwards / backwards. "
                             "Frames already tracked from the current anchors are skipped"),
                         Tip(C("model", "model", "large", {"large", "base_plus", "small", "tiny"}),
                             "SAM 2.1 (Apache 2.0). large: the best edges and tracking; tiny: the quickest"),
                         Tip(I("max_size", "max size", 1280, 256, 4096), "The frames are made this small (long side) for the model"),
                         Tip(F("min_confidence", "leak cleanup", 2, 0, 10),
                             "Parts of an object the model wasn't this sure of anywhere are dropped (SAM's faint leaks into the "
                             "background). 0: keep everything. Changing it tracks again"),
                         Div("text"),
                         Tip(S("text_query", "find", ""), "What to look for (\"person, dog\"): Find text objects makes an object of each "
                                                           "one OWLv2 finds on this frame"),
                         Tip(F("text_threshold", "find threshold", 0.2, 0.01, 0.9), "The least score a found box needs"),
                         Tip(B("refind", "Re-find Text Objects", false),
                             "While tracking, look for the text objects again every few frames and pick each one up again "
                             "where its track lost it (matched by position and look)"),
                         EnableIf(I("refind_every", "re-find every (frames)", 10, 1, 100), "refind=true"),
                         Div("mask input"),
                         Tip(C("mask_main", "Main (alpha)", "Off", {"Off", "Add", "Subtract", "Intersect", "Multiply"}),
                             "The mask input's alpha, blended onto the matte first. Then R, then G, then B, each with its own operator"),
                         C("mask_r", "R", "Off", {"Off", "Add", "Subtract", "Intersect", "Multiply"}),
                         C("mask_g", "G", "Off", {"Off", "Add", "Subtract", "Intersect", "Multiply"}),
                         C("mask_b", "B", "Off", {"Off", "Add", "Subtract", "Intersect", "Multiply"}),
                         Div("mask output"),
                         Tip(C("mask_output", "mask output", "Guided Smooth Mask",
                               {"RAW Mask", "Hard Mask", "Guided Smooth Mask", "SAM High-Res", "ViTMatte", "MEMatte"}),
                             "RAW: the model's matte as it comes. Hard: cut at a threshold. Guided Smooth: smoothed along the "
                             "plate's edges (GPU guided filter). SAM High-Res: SAM segments the tracked edge again in tiles at "
                             "the plate's own resolution (finer hair and profiles; the same weights, after Track by itself), then "
                             "Guided Smooth. ViTMatte / MEMatte: the edges worked out by a matting model (Refine edges; Guided "
                             "Smooth is shown wherever they haven't run or their weights aren't installed)"),
                         When(F("hard_threshold", "threshold", 0.5, 0.01, 0.99), "mask_output=Hard Mask"),
                         When(Tip(F("edge_width", "edge width (px)", 1, 0.5, 8),
                                  "How wide the tracked edge's antialiasing is, at the plate's size (the model's mask is cut "
                                  "there, sharp, not scaled up soft)"),
                              "mask_output=Hard Mask|Guided Smooth Mask|SAM High-Res|ViTMatte|MEMatte"),
                         When(Tip(I("smooth_radius", "radius (px)", 8, 1, 64), "How far the guided filter looks round each pixel"),
                              "mask_output=Guided Smooth Mask|SAM High-Res|ViTMatte|MEMatte"),
                         When(Tip(F("smooth_eps", "edge detail", 0.01, 0.0001, 0.1),
                                  "The guided filter's regulariser: smaller follows the plate's edges more closely, larger is smoother"),
                              "mask_output=Guided Smooth Mask|SAM High-Res|ViTMatte|MEMatte"),
                         When(Tip(C("hires_tile", "tile (plate px)", "1024", {"1024", "1536", "2048"}),
                                  "How much of the plate SAM sees at once along the edge: 1024 the finest (one mask step per 4 "
                                  "plate px; ~18 tracking a 4.6K plate whole), 2048 quicker"),
                              "mask_output=SAM High-Res"),
                         When(Tip(C("vitmatte_size", "ViTMatte model", "small", {"small", "base"}), "base: finer edges, slower"),
                              "mask_output=ViTMatte"),
                         When(Tip(I("trimap_erode", "trimap inside (px)", 8, 0, 100), "How far inside the edge the refiner works"),
                              "mask_output=ViTMatte|MEMatte"),
                         When(Tip(I("trimap_dilate", "trimap outside (px)", 8, 0, 100), "How far outside the edge the refiner works"),
                              "mask_output=ViTMatte|MEMatte"),
                         When(Tip(F("crop_padding", "crop padding (%)", 15, 0, 100),
                                  "The refiner sees the object's box with this much added round it, not the whole plate"),
                              "mask_output=ViTMatte|MEMatte"),
                         When(Tip(B("direct_refiner", "Direct Refiner", false),
                                  "Refine the mask input's alpha instead of the tracked objects (a roto or key from upstream)"),
                              "mask_output=SAM High-Res|ViTMatte|MEMatte"),
                         Div("matte"), B("binarize", "binarize", false),
                         EnableIf(F("binarize_threshold", "binarize threshold", 0.5, 0.01, 0.99), "binarize=true"),
                         F("grow", "grow / shrink (px)", 0, -50, 50),
                         Tip(F("edge_offset", "edge offset (px)", 0, -10, 10), "Moves the edge in or out by fractions of a pixel"),
                         F("softness", "softness (px)", 0, 0, 50),
                         F("levels_black", "levels black", 0, 0, 1), F("levels_white", "levels white", 1, 0, 1),
                         F("levels_gamma", "levels gamma", 1, 0.1, 5),
                         Tip(I("temporal_frames", "temporal smoothing (frames)", 0, 0, 4),
                             "Blend each edge pixel with the same pixel this many frames either side, so flicker settles "
                             "(real motion is left alone)"),
                         EnableIf(Tip(F("temporal_strength", "temporal tolerance", 0.15, 0.01, 1),
                                      "How big a change between frames still counts as flicker"),
                                  "temporal_frames=1|2|3|4"),
                         B("invert", "invert", false), C("output", "output", "alpha", {"alpha", "matte"}),
                         B("premultiply", "premultiply", false),
                         Div("splines"),
                         Tip(C("spline_objects", "convert", "active object", {"active object", "all objects"}),
                             "Which objects Convert to Splines makes shapes of"),
                         Tip(I("spline_key_step", "key every (frames)", 1, 1, 100), "A shape key every this many frames (and on the last)"),
                         Tip(I("spline_points", "points", 0, 0, 500), "Points per shape (0: as many as the most detailed frame needs)"),
                         Tip(F("spline_tolerance", "tolerance (px)", 1, 0.1, 10), "How closely the shapes follow the matte"),
                         Tip(F("spline_corner", "corner angle", 60, 10, 170), "Turns sharper than this are corners (cusp points)"),
                         Tip(C("spline_target", "to", "PowerRoto", {"PowerRoto", "Roto", "Clipboard"}),
                             "A new PowerRoto or Roto node next to this one, or the clipboard (paste in Welder or a .nk app)"),
                         Tip(I("spline_mb_samples", "motion blur samples", 0, 0, 64), "The roto node's motion blur (0: off)"),
                         Tip(F("spline_shutter_angle", "shutter angle", 180, 0, 720), "With motion blur on: 360 degrees = a whole frame"),
                         Btn("trackmask_to_splines", "Convert to Splines",
                             "The tracked mattes as animated Bezier shapes, keyed on the comp's frames"),
                         Div("bake"),
                         Tip(File("bake_path", "bake folder"),
                             "Where Bake Masks to Disk writes (empty: the ML folder's trackmask_bakes/<node name>)"),
                         Tip(B("use_baked", "use baked frames", true),
                             "Show frames from the bake where it was made from the same anchors, settings and inputs"),
                         Btn("trackmask_bake", "Bake Masks to Disk",
                             "Every frame's matte as a half-float EXR (Y + A), in the background. Frames already baked from "
                             "the same anchors, refinement and settings are skipped")}),
                 "Track and mask: up to 16 objects. Click an object in the viewer (Shift+click: not it, drag: a box), "
                 "or find objects from text, and SAM 2.1 masks each one and follows it through the shot (Track), forwards "
                 "and backwards from any frame. Where a track goes wrong, click again on that frame, or set a correction "
                 "keyframe on a frame that looks right; only the frames that change are tracked again. Each object goes "
                 "into its own channels (A by default); the optional mask input can give an object its mask on a frame. "
                 "M in the viewer shows the matte. Runs on the ML worker."});
    d.push_back({"Reconstruct", "AI",
                 frames({I("frame_step", "every nth frame", 1, 1, 20), I("max_frames", "max frames", 150, 2, 400),
                         B("depth", "depth.Z", true), I("max_points", "max points", 500000, 1000, 5000000),
                         F("haperture", "film back (mm)", 24.576, 1, 50)}),
                 "MapAnything: cameras, depth and a point cloud from the frames in one pass, no training "
                 "(a generalizable model). Use it as a camera, or to start GaussianSplat / NeRF."});
    d.push_back({"NeRF", "AI",
                 frames({C("init", "cameras from", "camera input", {"camera input", "MapAnything"}),
                         I("iterations", "iterations", 10000, 500, 100000), I("batch_rays", "rays per step", 4096, 256, 65536),
                         I("max_size", "max size", 1280, 128, 4096), B("refine_poses", "refine cameras", true),
                         B("refine_focal", "refine focal", false), F("coarse_to_fine", "coarse to fine", 0.3, 0, 1),
                         I("frame_step", "every nth frame", 1, 1, 20), C("mask_mode", "mask", "none", {"none", "exclude", "include"}),
                         F("render_scale", "render scale", 1, 0.1, 2),
                         C("view", "show", "render", {"render", "reconstruction", "source"})}),
                 "A NeRF of the shot with joint camera optimisation (BARF-style). Train, then Render through 'render cam' "
                 "(or the refined camera)."});
    // ---------------------------------------------------------------- Other
    d.push_back({"Dot", "Other", {}, ""});
    d.push_back({"Group", "Other", {},
                 "A group of nodes (Ctrl+G groups the selection, Ctrl+Enter opens it). Its own knobs, added below, "
                 "are read inside with expressions such as parent.size."});
    d.push_back({"Input", "Other", {I("number", "input number", 0, 0, 9)}, "Inside a group: the group's input."});
    d.push_back({"Output", "Other", {}, "Inside a group: what the group outputs."});
    d.push_back({"Backdrop", "Other",
                 {S("label", "label", ""), Col4("color", "colour", json::array({0.33, 0.33, 0.42, 1})),
                  F("note_font_size", "label size", 20, 8, 80), F("z_order", "z order", 0, -10, 10)},
                 "A frame behind nodes: drag its title to move it with the nodes on it, its corner to resize it."});
    d.push_back({"Precomp", "Other",
                 {S("label", "label", "Precomp"), InfoRow("precomp", "status"),
                  Btn("precomp_render", "Precomp", "Render what's wired to OUT over the frame range, once, into one path, copied to the other; "
                                                   "then read from disk"),
                  Same(Btn("precomp_clear", "Clear", "Work it out live again (the files stay on disk)"), true),
                  Same(Btn("precomp_sync", "Copy between paths", "Copy the frames one path has and the other doesn't"), true),
                  Div("where it lives"),
                  Tip(File("network_path", "network path"), "A folder (or a file pattern with ####) on the network: every render reads this copy"),
                  Tip(File("local_path", "local path"), "A folder (or a file pattern with ####) on this machine: the editor reads this copy, "
                                                        "and precomping writes here first"),
                  InfoRow("precomp_files", "files"),
                  Div("frames"), C("range", "frame range", "input", {"input", "project", "custom"}),
                  When(Field(F("first", "first / last", 1, -100000, 100000), 70), "range=custom"),
                  When(Same(Field(F("last", "", 100, -100000, 100000), 70), true), "range=custom"),
                  Div("files"), C("datatype", "data type", "half", {"half", "float"}),
                  C("compression", "compression", "zip", {"none", "zip", "zips", "piz", "dwaa", "dwab"}),
                  Div("look"), Col4("color", "colour", json::array({0.93, 0.86, 0.05, 1}))},
                 "Caches what's on it (and what's piped into its top) to an image sequence, like Houdini's File Cache: "
                 "Precomp renders it once and from then on the files are read instead, until Clear. The editor reads the "
                 "local copy when there is one; every render reads the network copy. Any backdrop can become one "
                 "(right-click > Convert backdrop to Precomp)."});
    d.push_back({"StickyNote", "Other", {Txt("label", "text", "the note")}, "A note in the node graph."});
    d.push_back({"NoOp", "Other", {}, ""});
    d.push_back({"Empty", "Transform",
                 {PickXY(XY("position", "position", "$center", 0, 4096)), Tip(S("follows", "follows", ""), "The track it was placed on")},
                 "A 2D null: a point to link other nodes to (Empty1.position). The image passes through unchanged. "
                 "A Tracker's \"empty\" button places one on a track point, following it."});
    d.push_back({"OFX", "OFX", {S("plugin", "plugin id", ""), J("values", "values", json::object(), "{\"param\": value, ...}")}, ""});
    return d;
}

}  // namespace

// The common knobs of nodes/Masked.h, on the types that have them there: channels at the top, the mask row
// and mix at the bottom.
static std::vector<NodeDef> withCommonKnobs(std::vector<NodeDef> defs) {
    for (NodeDef& d : defs) {
        const int f = maskedFlags(d.type);
        auto has = [&](const char* n) {
            return std::any_of(d.knobs.begin(), d.knobs.end(), [&](const KnobDef& k) { return k.name == n; });
        };
        if ((f & kMaskedChannels) && !has("channels"))
            d.knobs.insert(d.knobs.begin(),
                           (f & kMaskedEachLayer)
                               ? Tip(Ch("channels", "channels", "rgba"), "The picture this node works on; pick a layer to work on that layer. The rest passes through.\n"
                                                                         "all: the picture and every layer with a red, green and blue, each on its own")
                               : Tip(Ch("channels", "channels", "all"), "The channels this node changes; pick a layer to work on that layer. The rest passes through"));
        // (these read a mask, but had no way to say which channel of it)
        static const std::vector<std::string> unnamed = {"Defocus", "DepthDefocus", "GradientMap", "HueShift", "Glow", "ExpoGlow", "SplineWarp"};
        if (std::find(unnamed.begin(), unnamed.end(), d.type) != unnamed.end())
            for (const KnobDef& k : std::vector<KnobDef>{Div(""), Width(S("mask_channel", "mask", "auto"), 110), Same(B("invert_mask", "invert", false))}) d.knobs.push_back(k);
        if (f & kMaskedMask) {
            for (const KnobDef& k : maskKnobs())
                if (!has(k.name.c_str()) || k.name.empty()) d.knobs.push_back(k);
        }
    }
    return defs;
}

const std::vector<NodeDef>& nodeDefs() {
    static std::vector<NodeDef> d = withCommonKnobs(build());
    return d;
}

const NodeDef* nodeDef(const std::string& type) {
    for (auto& d : nodeDefs())
        if (d.type == type) return &d;
    return nullptr;
}

json newNodeParams(const std::string& type) {
    json p = json::object();
    if (type == "EdgeKey")  // (#164, #235)
        p = {{"hdr", true}, {"hdr_above", 1}, {"clamp_negative", true}, {"screen_replace", "soft colour"}, {"inside_replace", "soft colour"}};
    if (type == "PlateExtend") p = {{"method", "adaptive"}, {"erode", 0}};
    if (type == "EdgeExtend") p = {{"mode", "edge colours"}, {"erode", 1}, {"smooth", 1}};  // the edge's own colours (#164)
    // The picture, not every layer in the pipe (#235). Left on "all": what moves pixels or picks frames (depth and
    // mattes have to follow the picture), Write (it would drop layers), and NaNKiller (bad pixels are bad anywhere).
    if (const NodeDef* d = nodeDef(type); d && !(maskedFlags(type) & kMaskedAllCh) && type != "Write" && type != "NaNKiller" &&
                                          d->category != "Time" && d->category != "Transform" && d->category != "Deep")
        for (const KnobDef& k : d->knobs)
            if (k.name == "channels" && k.type == Knob::Channels && k.def == "all") p["channels"] = "rgba";
    return p;
}

std::vector<std::string> suggestedNodes(const std::string& type, int input, const std::string& label) {
    using L = std::vector<std::string>;
    const std::string cat = categoryOf(type);
    auto is = [&](std::initializer_list<const char*> types) { return std::find(types.begin(), types.end(), type) != types.end(); };
    const bool matteNode = is({"Roto", "PowerRoto", "TrackMask", "Cryptomatte", "AlphaGen"});
    if (input < 0) {  // what comes after it
        if (type == "PlateExtend") return {"EdgeKey", "ScreenClean", "Merge", "Blur", "RotoPaint"};
        if (matteNode) return {"Blur", "ErodeFine", "Dilate", "MatteRefine", "Copy", "Merge", "Invert"};
        if (cat == "Keyer") return {"MatteRefine", "SpillSuppress", "EdgeExtend", "Merge", "Copy", "Grade", "ErodeFine"};
        if (is({"MotionVectors"})) return {"VectorBlur", "FlowRetime", "SurfaceLock", "IDistort"};
        if (is({"Camera", "CameraTracker", "VanishingCamera"})) return {"SceneRender", "Scene3D", "Project3D", "Scene"};
        if (is({"Card", "Cube", "Sphere", "Cylinder", "ReadGeo", "PointsToMesh", "EditMesh", "TransformGeo", "Scene"}))
            return {"Scene", "TransformGeo", "SceneRender", "EditMesh"};
        if (type == "Axis") return {"Camera", "Card", "TransformGeo", "Axis"};
        if (cat == "Deep" && type != "DeepToImage") return {"DeepMerge", "DeepToImage", "DeepGrade", "DeepHoldout", "DeepTransform"};
        if (cat == "Value") return {"Math", "MapRange", "CombineXYZ"};
        return {"Write", "RotoPaint", "Blur", "Grade", "ColorCorrect", "Merge", "Transform"};
    }
    std::string l = label;
    for (char& c : l) c = (char)std::tolower((unsigned char)c);
    if (l == "mask" || l == "garbage" || l == "core" || l == "matte" || (l == "holdout" && cat != "Deep"))
        return {"PowerRoto", "Roto", "RotoPaint", "Keyer", "TrackMask", "Radial", "Ramp"};
    if ((type == "EdgeKey" && l == "c") || l == "clean plate") return {"PlateExtend", "Read", "FrameHold", "RotoPaint", "Blur"};
    if (type == "EdgeKey" && l == "key") return {"Denoise", "DegrainSimple", "Median", "Blur"};
    if (l == "vectors" || l == "flow") return {"MotionVectors", "Read"};
    if (l == "cam") return {"Camera", "CameraTracker", "VanishingCamera"};
    if (l == "axis") return {"Axis", "Camera"};
    if (l == "obj/scn" || l == "scn" || l == "scene" || l == "geo") return {"Scene", "Card", "ReadGeo", "Cube", "Sphere", "TransformGeo"};
    if (l == "stmap" || l == "uv") return {"Read", "LensDistortion", "Expression"};
    if (l == "depth") return {"Depth", "Read", "Shuffle", "Ramp"};
    if (l == "bg" || l == "bg1") return {"Read", "Grade", "Transform", "Reformat", "Blur", "Constant"};
    if (cat == "Deep") return {"DeepRead", "DeepFromImage", "DeepMerge", "DeepTransform", "DeepGrade"};
    if (cat == "Value") return {"Value", "Math", "Oscillator", "Time", "MapRange", "Audio"};
    if (cat == "3D" && !is({"SceneRender", "Scene3D", "CameraTracker", "VanishingCamera"})) return {"Read", "Card", "ReadGeo", "TransformGeo", "Axis"};
    if (cat == "Keyer") return {"Read", "Denoise", "Reformat", "Crop", "Grade"};
    if (type == "Write") return {"Reformat", "Grade", "ColorCorrect", "Merge", "Crop", "Read"};
    return {"Read", "Grade", "ColorCorrect", "Transform", "Blur", "Merge", "Shuffle"};
}

static std::atomic<bool> gHideAI{false};
void hideAITools(bool hide) { gHideAI = hide; }
bool aiHidden() { return gHideAI; }
bool usesAI(const std::string& type) { return type == "RIFE" || categoryOf(type) == "AI"; }

const std::vector<std::string>& categories() {
    static std::vector<std::string> c = {"Image", "Draw", "Time", "Channel", "Color", "Filter", "Keyer", "Merge", "Transform", "Stylize", "MoGraph", "3D", "Deep", "Value", "AI", "Other", "OFX"};
    static const std::vector<std::string> noAI = [] {
        std::vector<std::string> r = c;
        r.erase(std::remove(r.begin(), r.end(), "AI"), r.end());
        return r;
    }();
    return aiHidden() ? noAI : c;
}

std::string categoryOf(const std::string& type) {
    if (auto* d = nodeDef(type)) return d->category;
    return "";
}

namespace {
struct SectionDef {
    const char* category;
    const char* title;
    std::vector<const char*> types;
};
const std::vector<SectionDef>& sectionDefs() {
    static const std::vector<SectionDef> s = {
        {"Draw", "Shapes & Text", {"Text", "Rectangle", "Grid", "Markup"}},
        {"Draw", "Roto & Paint", {"Roto", "PowerRoto", "RotoPaint", "MarkerRemoval"}},
        {"Draw", "Lights", {"Flare", "LensFlare", "Sparkles", "Glint"}},
        {"Draw", "Texture", {"Grain", "ScannedGrain", "Dither", "Rain", "FlowField"}},

        {"Time", "Hold & Range", {"FrameHold", "TimeOffset", "FrameRange", "TimeClip", "AppendClip"}},
        {"Time", "Retime", {"Retime", "TimeWarp", "FlowRetime", "RIFE", "Add32Pulldown", "Remove32Pulldown"}},
        {"Time", "Blend & Clean", {"FrameBlend", "TimeBlur", "NoTimeBlur", "TemporalMedian", "TimeEcho", "Deflicker"}},
        {"Time", "Motion", {"MotionVectors", "TemporalTracer", "Feedback", "PixelMosh"}},
        {"Time", "Metadata", {"AddTimeCode", "SetMetadata", "CopyMetadata"}},

        {"Color", "Basic", {"Grade", "ColorCorrect", "Exposure", "Saturation", "Gamma", "Multiply", "Add", "Invert", "Clamp", "Expression"}},
        {"Color", "Hue & Tone", {"HueShift", "HueCorrect", "HSVTool", "GradientMap", "MultiTone", "Posterize", "ColorLookup", "ColorMatrix", "CrossTalk"}},
        {"Color", "Contrast & Range", {"SoftClip", "Toe", "RollOffContrast", "HighlightSuppress", "DeHaze", "HistEQ"}},
        {"Color", "Matching", {"AutoMatch", "MatchGrade", "ColorTransfer", "MatchMin"}},
        {"Color", "Colour Management", {"OCIOColorSpace", "OCIODisplay", "OCIOLookTransform", "OCIOFileTransform", "OCIOCDLTransform", "OCIOLogConvert", "Log2Lin", "PLogLin"}},
        {"Color", "Analysis", {"Histogram", "ClipTest", "CMSTestPattern"}},

        {"Filter", "Blur", {"Blur", "Soften", "DirBlur", "ChromaBlur", "EdgeBlur", "Bilateral", "Median"}},
        {"Filter", "Motion & Depth", {"MotionBlur", "VectorBlur", "Defocus", "DepthDefocus", "ZSlice"}},
        {"Filter", "Sharpen & Detail", {"Sharpen", "Laplacian", "Bandpass", "Convolve", "Matrix"}},
        {"Filter", "Glow & Light", {"Glow", "ExpoGlow", "Halation", "Diffusion", "GodRays", "VolumeRays", "BumpLight"}},
        {"Filter", "Grain & Noise", {"CADGrain", "Denoise", "DegrainSimple", "DegrainBlue"}},
        {"Filter", "Edges", {"Dilate", "Erode", "ErodeFine", "EdgeExtend", "DropShadow"}},
        {"Filter", "Repair", {"Inpaint", "NaNKiller", "Welder"}},

        {"Merge", "Merge", {"Merge", "Blend", "AddMix", "KeyMix", "MergeExpression", "DepthMix", "LightWrap"}},
        {"Merge", "Switch & Dissolve", {"Switch", "Dissolve", "TimeDissolve", "MorphDissolve"}},
        {"Merge", "Alpha & Bounds", {"Premult", "Unpremult", "CopyBBox", "CopyRectangle"}},
        {"Merge", "Contact Sheets", {"ContactSheet", "LayerContactSheet"}},

        {"Transform", "Basic", {"Transform", "TransformMasked", "Position", "Mirror", "FourPoint", "CardTransform", "Empty"}},
        {"Transform", "Format & Bounds", {"Crop", "Reformat", "MatchSize", "SmartUpscale", "AdjustBBox", "BlackOutside", "MirrorBorder", "Tile"}},
        {"Transform", "Warp & Distort", {"GridWarp", "SplineWarp", "SplineFlow", "IDistort", "Displace", "STMap", "FlowMap", "SurfaceLock", "Twirl", "Polar", "Kaleidoscope", "SphericalTransform"}},
        {"Transform", "Tracking", {"Tracker", "PlanarTracker", "WarpStabilize", "ReferenceLink"}},
        {"Transform", "Lens & Camera", {"LensDistortion", "ChromaticAberration", "CameraShake", "MotionBlur2D"}},

        {"Stylize", "Distort", {"Distort", "DistortRGB", "ChromaWarp", "Glass", "HeatWave", "LensDroplets", "Puddle", "PrismLens"}},
        {"Stylize", "Surface", {"Emboss", "EdgeDetect", "Vignette", "Dust"}},
        {"Stylize", "Light & Film", {"FilmBurn", "LightLeak", "Zap", "Flux"}},
        {"Stylize", "Pattern & Loop", {"InfiniteZoom", "Repeat", "Plasma", "ChromaSpiral", "Folded"}},
        {"Stylize", "Psychic", {"FlowBreath", "FractalFold", "SpectralPhase"}},

        {"MoGraph", "Glitch & Warp", {"GlitchBlocks", "Tear", "RGBSplit", "PixelSort", "BitCrush", "SignalLoss", "Stutter", "SliceShift", "WaveWarp", "Bulge"}},
        {"MoGraph", "Screens", {"CRT", "VHS", "Hologram", "LCDScreen"}},
        {"MoGraph", "Transitions", {"WipeTransition", "WarpTransition", "GlitchTransition", "PixelTransition", "ZoomTransition", "PushTransition", "WhipTransition", "FilmBurnTransition", "LightLeakDissolve"}},
        {"MoGraph", "Generators", {"Shape", "Bars", "BoxGrid", "Scatter", "Radar", "Waveform", "FlowLines", "PatternGrid", "NoisePattern", "CodeRain"}},

        {"3D", "Scene & Camera", {"Scene", "Scene3D", "Camera", "Axis", "CameraTracker", "VanishingCamera"}},
        {"3D", "Geometry", {"Card", "Plane3D", "Cube", "Sphere", "Cylinder", "ReadGeo", "TransformGeo", "EditMesh", "PointsToMesh"}},
        {"3D", "Render", {"SceneRender", "Project3D", "BlenderRender"}},
        {"3D", "Splats", {"ReadSplat", "SplatRender"}},
    };
    return s;
}
}  // namespace

std::vector<MenuSection> menuSections(const std::string& category) {
    std::vector<MenuSection> out;
    std::vector<std::string> listed;
    for (auto& sd : sectionDefs()) {
        if (category != sd.category) continue;
        MenuSection m{sd.title, {}};
        for (const char* t : sd.types)
            if (auto* d = nodeDef(t); d && d->category == category && nodeOffered(t)) {  // (a node since removed or moved is skipped)
                m.types.push_back(t);
                listed.push_back(t);
            }
        if (!m.types.empty()) out.push_back(std::move(m));
    }
    MenuSection rest{out.empty() ? "" : "More", {}};
    for (auto& d : nodeDefs())
        if (d.category == category && nodeOffered(d.type) && std::find(listed.begin(), listed.end(), d.type) == listed.end())
            rest.types.push_back(d.type);
    if (!rest.types.empty()) out.push_back(std::move(rest));
    return out;
}

std::string menuSectionOf(const std::string& type) {
    for (auto& sd : sectionDefs())
        for (const char* t : sd.types)
            if (type == t) return sd.title;
    return "";
}

// Original palette, readable on a dark graph. ImU32 is 0xAABBGGRR.
unsigned int categoryColor(const std::string& c) {
    static const std::map<std::string, unsigned int> m = {
        {"Image", 0xFF8C8C8C}, {"Draw", 0xFF7C8FD8}, {"Keyer", 0xFF62B35E}, {"Time", 0xFF7FB89C}, {"Channel", 0xFFB8A15E}, {"Color", 0xFF6FA88A},
        {"Filter", 0xFF5E8FC9}, {"Merge", 0xFFC98A4E}, {"Transform", 0xFFB97AA7}, {"3D", 0xFFC2B04A}, {"Deep", 0xFF5A7FB0}, {"AI", 0xFF8A6AD8}, {"Other", 0xFF9A9A9A},
        {"OFX", 0xFF4FA3C4}, {"Stylize", 0xFF5AB3D6}, {"Value", 0xFFE66E78}, {"MoGraph", 0xFFA86AE8}};
    auto it = m.find(c);
    return it == m.end() ? 0xFF4A4AB8 : it->second;  // unknown: red
}

}  // namespace strata::ui
