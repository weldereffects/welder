#include <sstream>
// Channel and time nodes: Shuffle, Remove, FrameHold, TimeOffset, Dot, NoOp.
#include "core/Expr.h"
#include "core/Comp.h"
#include "ValueNodes.h"
#include <cmath>
#include <cstdio>
#include <algorithm>

#include "LayerRoute.h"
#include "NodeUtils.h"
#include "Cam3D.h"
#include <map>
#include <optional>
#include <set>

namespace strata {

namespace {

// Shuffle: mapping [[out, src], ...] or {"out": "src", ...}. src is a channel of input 0, "in2:<ch>"
// for input 1, or "0" / "1". Channels not mentioned pass through.
class ShuffleNode : public Node {
public:
    LayerDrop layerDrop() const override { return LayerDrop::Named; }
    int maxInputs() const override { return 2; }
    std::string inputLabel(int i) const override { return i == 1 ? "A" : "B"; }
    std::vector<std::pair<std::string, std::string>> mapping() const {
        std::vector<std::pair<std::string, std::string>> m;
        if (!params.has("mapping")) return m;
        const json& v = params.data["mapping"];
        if (v.is_object()) {  // {"out": "src", ...}
            for (auto& [o, s] : v.items())
                if (s.is_string()) m.emplace_back(o, s.get<std::string>());
            return m;
        }
        for (auto& e : v)  // [["out", "src"], ...]
            if (e.is_array() && e.size() == 2) m.emplace_back(e[0].get<std::string>(), e[1].get<std::string>());
        return m;
    }
    ChannelSet channels(Engine& e, double frame) override {
        ChannelSet c = input(0) ? e.channels(input(0), frame) : rgbaChannels();
        for (auto& [o, s] : mapping())
            if (channelIndex(c, o) < 0) c.push_back(o);
        return c;
    }
    Box dod(Engine& e, double frame) override {
        Box b = e.dod(input(0), frame);
        for (auto& [o, s] : mapping()) {
            if (s.rfind("in2:", 0) == 0) b = b.unite(e.dod(input(1), frame));
            if (s == "1") b = b.unite(nodeFormat(e, this, input(0), frame).box());
        }
        return b;
    }
    void render(RenderArgs& a, Image& out) override {
        ImagePtr s0 = a.fetch(input(0), a.region);
        ImagePtr s1 = input(1) ? a.fetch(input(1), a.region) : nullptr;
        out.copyFrom(*s0);
        // One source per remapped output channel: (image, channel) or a constant.
        struct Src { int out; const Image* img; int ch; float constant; };
        std::vector<Src> srcs;
        for (auto& [o, sname] : mapping()) {
            int oi = out.ch(o);
            if (oi < 0) continue;
            Src sr{oi, nullptr, -1, 0.0f};
            if (sname == "0") sr.constant = 0;
            else if (sname == "1") sr.constant = 1;
            else {
                const Image* img = s0.get();
                std::string ch = sname;
                if (sname.rfind("in2:", 0) == 0) { img = s1.get(); ch = sname.substr(4); }
                sr.img = img;
                sr.ch = img ? img->ch(ch) : -1;
                if (sr.ch < 0) sr.img = nullptr;
            }
            srcs.push_back(sr);
        }
        if (srcs.empty()) return;
        // Read every source before writing, so swaps (R<->G) work.
        const int n = out.nch(), W = out.bounds.width();
        std::vector<float> vals(srcs.size());
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y) {
            float* o = out.row(y);
            std::vector<const float*> rows(srcs.size());
            for (size_t k = 0; k < srcs.size(); ++k) rows[k] = srcs[k].img ? srcs[k].img->px(out.bounds.x1, y) : nullptr;
            for (int x = 0; x < W; ++x, o += n) {
                for (size_t k = 0; k < srcs.size(); ++k)
                    vals[k] = rows[k] ? rows[k][(size_t)x * srcs[k].img->nch() + srcs[k].ch] : srcs[k].constant;
                for (size_t k = 0; k < srcs.size(); ++k) o[srcs[k].out] = vals[k];
            }
        }
    }
};

// LayerRouter: any number of output layers, each channel from any channel of any input (LayerRoute.h).
class LayerRouterNode : public Node {
public:
    LayerDrop layerDrop() const override { return LayerDrop::Named; }
    LayerNeed layersNeeded(const LayerNeed& out) const override {
        LayerNeed n = out;  // what passes through
        for (auto& l : layerroute::read(params).layers)
            for (auto& [c, s] : l.channels)
                if (out.wants(layers::layerOf(layerroute::fullName(l.name, c))))
                    if (const layerroute::Source src = layerroute::parseSource(s); src.input >= 0) n.add(src.channel);
        return n;
    }
    int maxInputs() const override { return std::max<int>(2, (int)inputs.size() + 1); }
    std::string inputLabel(int i) const override { return std::to_string(i + 1); }
    ChannelSet channels(Engine& e, double frame) override {
        return layerroute::outputs(layerroute::read(params), input(0) ? e.channels(input(0), frame) : rgbaChannels());
    }
    Box dod(Engine& e, double frame) override {
        const layerroute::Table t = layerroute::read(params);
        Box b;
        bool white = false;
        std::set<int> used;
        for (auto& l : t.layers)
            for (auto& [c, s] : l.channels) {
                const layerroute::Source src = layerroute::parseSource(s);
                if (src.input >= 0) used.insert(src.input);
                else white = white || src.constant != 0;
            }
        if (t.keepOthers) used.insert(0);
        for (int i : used)
            if (input((size_t)i)) b = b.empty() ? e.dod(input((size_t)i), frame) : b.unite(e.dod(input((size_t)i), frame));
        if (white) {
            const Box f = nodeFormat(e, this, input(0), frame).box();
            b = b.empty() ? f : b.unite(f);
        }
        return b;
    }
    void render(RenderArgs& a, Image& out) override {
        const layerroute::Table t = layerroute::read(params);
        std::map<int, ImagePtr> in;
        auto image = [&](int i) -> const Image* {
            auto it = in.find(i);
            if (it == in.end()) it = in.emplace(i, input((size_t)i) ? a.fetch(input((size_t)i), a.region) : nullptr).first;
            return it->second.get();
        };
        struct Src {
            int out;
            const Image* img;
            int ch;
            float constant;
        };
        std::vector<Src> srcs;
        std::vector<char> set(out.channels.size(), 0);
        auto add = [&](int oi, int input, const std::string& ch, float constant) {
            Src s{oi, nullptr, -1, constant};
            if (input >= 0) {
                s.constant = 0;
                if (const Image* img = image(input)) s.ch = img->ch(ch), s.img = s.ch >= 0 ? img : nullptr;
            }
            srcs.push_back(s);
            set[(size_t)oi] = 1;
        };
        for (auto& l : t.layers)
            for (auto& [c, s] : l.channels) {
                const int oi = out.ch(layerroute::fullName(l.name, c));
                if (oi < 0 || set[(size_t)oi]) continue;  // (a name twice: the first one)
                const layerroute::Source src = layerroute::parseSource(s);
                add(oi, src.input, src.channel, src.constant);
            }
        for (size_t i = 0; i < out.channels.size(); ++i)
            if (!set[i]) add((int)i, 0, out.channels[i], 0);
        const int n = out.nch(), W = out.bounds.width();
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y) {
            float* o = out.row(y);
            for (auto& s : srcs) {  // a channel at a time along the row: the row stays in the cache
                float* d = o + s.out;
                if (!s.img) {
                    for (int x = 0; x < W; ++x, d += n) *d = s.constant;
                    continue;
                }
                const int sn = s.img->nch();
                const float* p = s.img->px(out.bounds.x1, y) + s.ch;
                for (int x = 0; x < W; ++x, d += n, p += sn) *d = *p;
            }
        }
    }
};

// Remove: operation ("remove" | "keep"), channels.
class RemoveNode : public Node {
public:
    ChannelSet channels(Engine& e, double frame) override {
        ChannelSet in = e.channels(input(0), frame);
        ChannelSet sel = parseChannels(params, "channels", "none", in);
        bool keep = params.str("operation", "remove") == "keep";
        ChannelSet out;
        for (auto& c : in)
            if ((channelIndex(sel, c) >= 0) == keep) out.push_back(c);
        return out;
    }
    void render(RenderArgs& a, Image& out) override { out.copyFrom(*a.fetch(input(0), a.region)); }
};

// FrameHold: first_frame, increment (0 = hold forever; N = step every N frames).
// Time nodes and pass-throughs carry a camera too, so a FrameHold on a camera freezes it (the
// usual projection setup, issue #24) and a Dot or TimeOffset in a camera's pipe doesn't lose it.
class CameraThrough : public cam3d::CameraSource {
public:
    std::optional<cam3d::Camera> camera(double frame) override {
        Node* self = dynamic_cast<Node*>(this);
        if (!self || self->inputs.empty() || !self->inputs[0]) return std::nullopt;
        return cam3d::cameraAt(self->inputs[0], self->inputTime(0, frame));
    }
};

class FrameHoldNode : public Node, public CameraThrough {
public:
    double inputTime(int, double frame) override {
        double first = params.num("first_frame", frame, 1);
        double inc = params.num("increment", frame, 0);
        if (inc <= 0) return first;
        return first + std::floor((frame - first) / inc) * inc;
    }
    int identityInput(double) override { return 0; }
    void render(RenderArgs&, Image&) override {}
};

// TimeOffset: offset (frames). Input is evaluated at frame - offset.
class TimeOffsetNode : public Node, public CameraThrough {
public:
    double inputTime(int, double frame) override { return frame - params.num("offset", frame, 0); }
    int identityInput(double) override { return 0; }
    void render(RenderArgs&, Image&) override {}
};

// AddTimeCode: stamps a timecode on every frame (the classic node): startcode on frame `frame`
// (or the project's first frame), counting up at fps (0: the project's). Write puts it in the
// EXR header (TimeCode and FramesPerSecond attributes). Issue #13.
class AddTimeCodeNode : public Node, public CameraThrough {
public:
    int identityInput(double) override { return 0; }
    void render(RenderArgs&, Image&) override {}
    void init() override {
        long tc = 0;
        if (!parseTimecode(params.str("startcode", "01:00:00:00"), &tc))
            throw RenderError(name + ": startcode must look like HH:MM:SS:FF, e.g. 01:00:00:00");
    }
    static bool parseTimecode(const std::string& s, long* frames, int rate = 0) {
        int h = 0, m = 0, sec = 0, f = 0;
        char a, b, c;
        if (std::sscanf(s.c_str(), "%d%c%d%c%d%c%d", &h, &a, &m, &b, &sec, &c, &f) != 7) return false;
        if (h < 0 || m < 0 || m > 59 || sec < 0 || sec > 59 || f < 0) return false;
        if (rate > 0) *frames = ((long)h * 3600 + m * 60 + sec) * rate + f;
        else *frames = 0;
        return true;
    }
    int rate(double frame) const {
        double fps = params.num("fps", frame, 0);
        if (fps <= 0 && comp) fps = comp->fps;
        return std::max(1, (int)std::lround(fps > 0 ? fps : 24));
    }
    json metadata(double frame) override {
        json md = Node::metadata(frame);
        if (!md.is_object()) md = json::object();
        const int r = rate(frame);
        long start = 0;
        if (!parseTimecode(params.str("startcode", "01:00:00:00"), &start, r)) return md;
        const double first = params.flag("use_frame", false) ? params.num("frame", frame, 1) : (comp ? comp->firstFrame : 1);
        long t = start + (long)std::floor(frame - first + 0.5);
        const long day = 24L * 3600 * r;
        t = ((t % day) + day) % day;
        char buf[32];
        std::snprintf(buf, sizeof buf, "%02ld:%02ld:%02ld:%02ld", t / (3600L * r), (t / (60L * r)) % 60, (t / r) % 60, t % r);
        md["timecode"] = buf;
        md["fps"] = params.num("fps", frame, 0) > 0 ? params.num("fps", frame, 0) : (comp ? comp->fps : 24.0);
        return md;
    }
};

// SetMetadata (#99): sets or removes metadata keys on the frames passing through (the classic
// ModifyMetaData). "set": one "key = value" a line (a value that reads as JSON - a number, an array,
// "quoted text" - keeps its type, anything else is text); "remove": one key a line, a trailing *
// matching every key that starts with what's before it.
class SetMetadataNode : public Node, public CameraThrough {
public:
    int identityInput(double) override { return 0; }
    void render(RenderArgs&, Image&) override {}
    static std::string trim(std::string t) {
        t.erase(0, t.find_first_not_of(" \t\r"));
        t.erase(t.find_last_not_of(" \t\r") + 1);
        return t;
    }
    json metadata(double frame) override {
        json md = Node::metadata(frame);
        if (!md.is_object()) md = json::object();
        std::stringstream rm(params.str("remove", ""));
        for (std::string line; std::getline(rm, line);) {
            const std::string k = trim(line);
            if (k.empty()) continue;
            if (k.back() == '*') {
                const std::string pre = k.substr(0, k.size() - 1);
                for (auto it = md.begin(); it != md.end();)
                    it = it.key().rfind(pre, 0) == 0 ? md.erase(it) : std::next(it);
            } else md.erase(k);
        }
        std::stringstream set(params.str("set", ""));
        for (std::string line; std::getline(set, line);) {
            const size_t eq = line.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = trim(line.substr(0, eq)), v = trim(line.substr(eq + 1));
            if (k.empty()) continue;
            json val = json::parse(v, nullptr, false);
            md[k] = val.is_discarded() || val.is_object() || val.is_null() ? json(v) : val;
        }
        return md;
    }
};

// CopyMetadata (#99): the image input's pixels with metadata merged in from the meta input.
//   merge, meta wins     both inputs' keys; where both have one, the meta input's value
//   merge, keep image's  both inputs' keys; where both have one, the image input's value
//   replace              only the meta input's metadata
//   remove all           no metadata at all
class CopyMetadataNode : public Node, public CameraThrough {
public:
    int maxInputs() const override { return 2; }
    std::string inputLabel(int i) const override { return i == 0 ? "image" : "meta"; }
    int identityInput(double) override { return 0; }
    void render(RenderArgs&, Image&) override {}
    json metadata(double frame) override {
        const std::string mode = params.str("mode", "merge, meta wins");
        if (mode == "remove all") return json::object();
        json img = input(0) ? input(0)->metadata(frame) : json::object();
        json meta = input(1) ? input(1)->metadata(frame) : json::object();
        if (!img.is_object()) img = json::object();
        if (!meta.is_object()) meta = json::object();
        if (mode == "replace") return meta;
        json out = mode == "merge, keep image's" ? meta : img;
        for (auto& [k, v] : (mode == "merge, keep image's" ? img : meta).items()) out[k] = v;
        return out;
    }
};

class PassNode : public Node, public CameraThrough {
public:
    int identityInput(double) override { return 0; }
    void render(RenderArgs&, Image&) override {}
};

}  // namespace

void registerUtilityNodes() {
    auto& r = NodeRegistry::instance();
    r.add("Shuffle", [] { return std::make_unique<ShuffleNode>(); });
    r.add("LayerRouter", [] { return std::make_unique<LayerRouterNode>(); });
    r.add("Remove", [] { return std::make_unique<RemoveNode>(); });
    r.add("FrameHold", [] { return std::make_unique<FrameHoldNode>(); });
    r.add("TimeOffset", [] { return std::make_unique<TimeOffsetNode>(); });
    r.add("AddTimeCode", [] { return std::make_unique<AddTimeCodeNode>(); });
    r.add("SetMetadata", [] { return std::make_unique<SetMetadataNode>(); });
    r.add("CopyMetadata", [] { return std::make_unique<CopyMetadataNode>(); });
    r.add("Dot", [] { return std::make_unique<PassNode>(); });
    r.add("NoOp", [] { return std::make_unique<PassNode>(); });
    r.add("Empty", [] { return std::make_unique<PassNode>(); });  // a 2D null: a position to link to, the image passes through
}

void registerIONodes();
void registerRotoNodes();
void registerKeyerNodes();
void registerGrainNodes();
void registerStylizeNodes();
void registerRestoreNodes();
void registerFlowNodes();
void registerFeedbackNodes();
void registerSlateNodes();
void registerColorNodes();
void registerMergeNodes();
void registerTransformNodes();
void registerFilterNodes();
void registerGlowNodes();
void registerPrecompNode();
void registerSplineWarp();
void registerRetimeNodes();
void registerCameraTrackerNodes();
void registerScanlineRender();
void registerSplatNodes();
void registerMLNodes();
void registerColorMgmtNodes();
void registerMergeExtraNodes();
void registerKillOutline();
void registerMoGraphFx();
void registerMoGraphGen();
void registerFilmLookNodes();
void registerOpticsNodes();
void registerPsychicNodes();
void registerLensFlare();
void registerKeyingExtraNodes();
void registerSplineFlow();
void registerToolkitNodes();
void registerViewerNode();
void registerColorExtraNodes();
void registerAutoMatchNodes();
void registerFilterExtraNodes();
void registerTimeExtraNodes();
void registerDrawExtraNodes();
void registerMarkupNode();
void registerBlenderNodes();
void registerCreativeNodes();
void registerCGNodes();
void registerDeepNodes();
void registerGroupNodes();
void registerBlenderPassNodes();
void registerCryptomatteNode();
namespace geo {
void register3DNodes();
}
namespace scene3d {
void registerScene3DNode();
}
namespace vanish {
void registerNode();
}

void registerBuiltinNodes() {
    static bool done = false;
    if (done) return;
    done = true;
    expr::install();
    values::install();
    values::registerValueNodes();
    registerIONodes();
    registerColorNodes();
    registerMergeNodes();
    registerTransformNodes();
    registerFilterNodes();
    registerGlowNodes();
    registerPrecompNode();
    registerSplineWarp();
    registerUtilityNodes();
    registerRotoNodes();
    registerKeyerNodes();
    registerGrainNodes();
    registerStylizeNodes();
    registerRestoreNodes();
    registerFlowNodes();
    registerFeedbackNodes();
    registerSlateNodes();
    registerRetimeNodes();
    geo::register3DNodes();
    scene3d::registerScene3DNode();
    vanish::registerNode();
    registerScanlineRender();
    registerCameraTrackerNodes();
    registerSplatNodes();
    registerMLNodes();
    registerColorMgmtNodes();
    registerMergeExtraNodes();
    registerKillOutline();
    registerMoGraphFx();
    registerMoGraphGen();
    registerFilmLookNodes();
    registerOpticsNodes();
    registerPsychicNodes();
    registerLensFlare();
    registerKeyingExtraNodes();
    registerSplineFlow();
    registerToolkitNodes();
    registerViewerNode();
    registerColorExtraNodes();
    registerAutoMatchNodes();
    registerFilterExtraNodes();
    registerTimeExtraNodes();
    registerDrawExtraNodes();
    registerMarkupNode();
    registerBlenderNodes();
    registerCreativeNodes();
    registerCGNodes();
    registerDeepNodes();
    registerGroupNodes();
    registerBlenderPassNodes();
    registerCryptomatteNode();
}

}  // namespace strata
