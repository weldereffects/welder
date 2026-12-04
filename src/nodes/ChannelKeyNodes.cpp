// Qualifier and CurveKeyer (mattes from hue / saturation / luma ranges and curves) and ChannelOps
// (copy, swap, fill, add, multiply and remove channels, from this input or a second one, in one node).

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "Curves.h"
#include "NodeUtils.h"

namespace strata {

namespace {

inline float sstep(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * (3 - 2 * t);
}

// 1 inside [lo, hi], easing to 0 over `soft` outside it
inline float rangeWeight(float v, float lo, float hi, float soft) {
    if (lo > hi) std::swap(lo, hi);
    if (v >= lo && v <= hi) return 1.0f;
    if (soft <= 1e-6f) return 0.0f;
    const float d = v < lo ? lo - v : v - hi;
    return sstep(1.0f - d / soft);
}

// hue (degrees 0..360), saturation (0..1 of the brightest channel), luma (Rec.709)
inline void hsl(const float* c, float& h, float& s, float& l) {
    const float mx = std::max({c[0], c[1], c[2]}), mn = std::min({c[0], c[1], c[2]}), d = mx - mn;
    l = 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
    s = mx > 1e-6f ? std::clamp(d / mx, 0.0f, 1.0f) : 0.0f;
    h = 0;
    if (d <= 1e-8f) return;
    if (mx == c[0]) h = (c[1] - c[2]) / d;
    else if (mx == c[1]) h = 2 + (c[2] - c[0]) / d;
    else h = 4 + (c[0] - c[1]) / d;
    h *= 60;
    if (h < 0) h += 360;
}

ChannelSet plusRGBA(ChannelSet c) { return unionChannels(c, rgbaChannels()); }

// The matte written out: into alpha, shown as a grey matte, or the selection highlighted over a dim grey.
void writeMatte(float* o, const int* ch, float m, const std::string& mode) {
    if (ch[3] >= 0) o[ch[3]] = m;
    if (mode == "matte") {
        for (int k = 0; k < 3; ++k)
            if (ch[k] >= 0) o[ch[k]] = m;
    } else if (mode == "highlight") {
        float c[3];
        for (int k = 0; k < 3; ++k) c[k] = ch[k] >= 0 ? o[ch[k]] : 0.0f;
        const float g = 0.25f * (0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]);
        for (int k = 0; k < 3; ++k)
            if (ch[k] >= 0) o[ch[k]] = c[k] * m + g * (1 - m);
    }
}

// ------------------------------------------------------------------ Qualifier
// A matte from a hue window (centre, width, softness) and saturation and luma ranges, each with a soft
// edge; each part can be switched off. output: alpha (the picture kept), matte, or highlight.
class QualifierNode : public Node {
public:
    int maxInputs() const override { return 3; }
    std::string inputLabel(int i) const override { return i == 0 ? "" : i == 1 ? "garbage" : "core"; }
    ChannelSet channels(Engine& e, double f) override { return plusRGBA(e.channels(input(0), f)); }
    void render(RenderArgs& a, Image& out) override {
        const double f = a.frame;
        out.copyFrom(*a.fetch(input(0), a.region));
        const int ch[4] = {out.ch("R"), out.ch("G"), out.ch("B"), out.ch("A")};
        const bool useH = params.flag("use_hue", true), useS = params.flag("use_sat", true), useL = params.flag("use_luma", true);
        const float hc = (float)params.num("hue_center", f, 120), hw = (float)std::max(0.0, params.num("hue_width", f, 60));
        const float hs = (float)std::max(0.0, params.num("hue_soft", f, 30));
        const auto sr = params.vec<2>("sat_range", f, {0.2, 1});
        const float ss = (float)std::max(0.0, params.num("sat_soft", f, 0.1));
        const auto lr = params.vec<2>("luma_range", f, {0, 1});
        const float ls = (float)std::max(0.0, params.num("luma_soft", f, 0.1));
        const bool inv = params.flag("invert", false);
        const std::string mode = params.str("output", "alpha");
        const HoldMattes holds = HoldMattes::of(a, input(1), input(2), a.region);
        const int n = out.nch();
        for (int y = a.region.y1; y < a.region.y2; ++y) {
            float* o = out.px(a.region.x1, y);
            for (int x = a.region.x1; x < a.region.x2; ++x, o += n) {
                float c[3];
                for (int k = 0; k < 3; ++k) c[k] = ch[k] >= 0 ? o[ch[k]] : 0.0f;
                float h, s, l;
                hsl(c, h, s, l);
                float m = 1;
                if (useH) {
                    const float d = std::fabs(std::fmod(h - hc + 540.0f, 360.0f) - 180.0f);
                    m *= d <= hw / 2 ? 1.0f : hs > 1e-6f ? sstep(1 - (d - hw / 2) / hs) : 0.0f;
                    m *= sstep(s / 0.02f);  // greys have no hue
                }
                if (useS) m *= rangeWeight(s, (float)sr[0], (float)sr[1], ss);
                if (useL) m *= rangeWeight(l, (float)lr[0], (float)lr[1], ls);
                if (inv) m = 1 - m;
                if (holds.any()) m = holds.apply(m, x, y);
                writeMatte(o, ch, m, mode);
            }
        }
    }
};

// ------------------------------------------------------------------ CurveKeyer
// A matte as the product of three curves: over hue (0..6: red 0, yellow 1, green 2, cyan 3, blue 4,
// magenta 5), over saturation and over luma (0..1). Shape each curve to select.
class CurveKeyerNode : public Node {
public:
    int maxInputs() const override { return 3; }
    std::string inputLabel(int i) const override { return i == 0 ? "" : i == 1 ? "garbage" : "core"; }
    ChannelSet channels(Engine& e, double f) override { return plusRGBA(e.channels(input(0), f)); }
    void render(RenderArgs& a, Image& out) override {
        out.copyFrom(*a.fetch(input(0), a.region));
        const int ch[4] = {out.ch("R"), out.ch("G"), out.ch("B"), out.ch("A")};
        const json hv = params.has("hue_key") ? params.data["hue_key"] : json::object();
        const json rv = params.has("range_key") ? params.data["range_key"] : json::object();
        const LookupCurve hue = LookupCurve::fromJson(hv.contains("hue") ? hv["hue"] : json(), {{0, 0}, {1, 0}, {2, 1}, {3, 0}, {4, 0}, {5, 0}}, 6);
        const LookupCurve sat = LookupCurve::fromJson(rv.contains("sat") ? rv["sat"] : json(), {{0, 0}, {0.15, 0}, {0.3, 1}, {1, 1}});
        const LookupCurve lum = LookupCurve::fromJson(rv.contains("luma") ? rv["luma"] : json(), {{0, 1}, {1, 1}});
        const bool flatL = lum.constant(1);
        const bool inv = params.flag("invert", false);
        const std::string mode = params.str("output", "alpha");
        const HoldMattes holds = HoldMattes::of(a, input(1), input(2), a.region);
        const int n = out.nch();
        for (int y = a.region.y1; y < a.region.y2; ++y) {
            float* o = out.px(a.region.x1, y);
            for (int x = a.region.x1; x < a.region.x2; ++x, o += n) {
                float c[3];
                for (int k = 0; k < 3; ++k) c[k] = ch[k] >= 0 ? o[ch[k]] : 0.0f;
                float h, s, l;
                hsl(c, h, s, l);
                float m = std::clamp((float)hue.eval(h / 60.0f), 0.0f, 1.0f) * std::clamp((float)sat.eval(s), 0.0f, 1.0f);
                if (!flatL && m > 0) m *= std::clamp((float)lum.eval(std::clamp(l, 0.0f, 1.0f)), 0.0f, 1.0f);
                if (inv) m = 1 - m;
                if (holds.any()) m = holds.apply(m, x, y);
                writeMatte(o, ch, m, mode);
            }
        }
    }
};

// ------------------------------------------------------------------ ChannelOps
// Up to six rows, done in order: copy (to = from, through amount), swap, fill (to = amount, made if
// missing), add (to += from x amount), multiply (to *= from, through amount), remove (from).
// "A:<channel>" reads from the A input. Channel names: R G B A (r, g, b, a, red... work too),
// layer.channel, or a layer name for remove (all its channels).
constexpr int kOpRows = 6;

std::string normChannel(std::string c) {
    while (!c.empty() && c.front() == ' ') c.erase(c.begin());
    while (!c.empty() && c.back() == ' ') c.pop_back();
    std::string l = c;
    for (auto& k : l) k = (char)std::tolower((unsigned char)k);
    if (l == "r" || l == "red") return "R";
    if (l == "g" || l == "green") return "G";
    if (l == "b" || l == "blue") return "B";
    if (l == "a" || l == "alpha") return "A";
    if (l == "z" || l == "depth") return "depth.Z";
    return c;
}

struct OpRow {
    std::string op, from, to;
    bool fromA = false;
    float amount = 1;
};

class ChannelOpsNode : public Node {
public:
    int maxInputs() const override { return 2; }
    std::string inputLabel(int i) const override { return i == 1 ? "A" : "B"; }
    std::vector<OpRow> rows(double f) const {
        std::vector<OpRow> r;
        for (int i = 1; i <= kOpRows; ++i) {
            const std::string k = std::to_string(i);
            OpRow o;
            o.op = params.str("op" + k, "none");
            if (o.op == "none" || o.op.empty()) continue;
            std::string fr = params.str("from" + k, "");
            if (fr.size() > 2 && (fr[0] == 'A' || fr[0] == 'a') && fr[1] == ':') {
                o.fromA = true;
                fr = fr.substr(2);
            }
            o.from = normChannel(fr);
            o.to = normChannel(params.str("to" + k, ""));
            o.amount = (float)params.num("amount" + k, f, 1);
            r.push_back(o);
        }
        return r;
    }
    // channels removed by a "remove" row: the channel itself, or every channel of the layer
    static void removeFrom(ChannelSet& cs, const std::string& name) {
        cs.erase(std::remove_if(cs.begin(), cs.end(),
                                [&](const std::string& c) { return c == name || c.rfind(name + ".", 0) == 0; }),
                 cs.end());
    }
    ChannelSet channels(Engine& e, double f) override {
        ChannelSet cs = input(0) ? e.channels(input(0), f) : rgbaChannels();
        for (const OpRow& o : rows(f)) {
            if (o.op == "remove") removeFrom(cs, o.from);
            else if (!o.to.empty() && o.op != "swap" && channelIndex(cs, o.to) < 0) cs.push_back(o.to);
        }
        return cs;
    }
    void render(RenderArgs& a, Image& out) override {
        const double f = a.frame;
        const std::vector<OpRow> ops = rows(f);
        ImagePtr B = input(0) ? a.fetch(input(0), a.region) : nullptr;
        bool needA = false;
        for (auto& o : ops) needA = needA || o.fromA;
        ImagePtr A = needA && input(1) ? a.fetch(input(1), a.region) : nullptr;
        // the working set: B's channels, then each new one; rows read and write these per pixel
        ChannelSet work = B ? B->channels : ChannelSet{};
        for (auto& o : ops)
            if (!o.to.empty() && channelIndex(work, o.to) < 0) work.push_back(o.to);
        struct Step {
            int kind;  // 0 copy 1 swap 2 fill 3 add 4 mul
            int src = -1, dst = -1;
            bool fromA = false;
            float amount = 1;
        };
        std::vector<Step> steps;
        for (auto& o : ops) {
            Step s;
            if (o.op == "copy") s.kind = 0;
            else if (o.op == "swap") s.kind = 1;
            else if (o.op == "fill") s.kind = 2;
            else if (o.op == "add") s.kind = 3;
            else if (o.op == "multiply") s.kind = 4;
            else continue;  // remove: the output simply doesn't have it
            s.fromA = o.fromA;
            s.src = o.fromA ? (A ? A->ch(o.from) : -1) : channelIndex(work, o.from);
            s.dst = channelIndex(work, o.to);
            s.amount = o.amount;
            if (s.dst < 0 || (s.kind != 2 && s.src < 0 && !s.fromA)) continue;
            if (s.kind == 1 && s.fromA) continue;  // swap is within B
            steps.push_back(s);
        }
        std::vector<int> bIdx(work.size(), -1), outIdx(work.size(), -1);
        for (size_t c = 0; c < work.size(); ++c) {
            if (B) bIdx[c] = B->ch(work[c]);
            outIdx[c] = out.ch(work[c]);
        }
        std::vector<float> v(work.size());
        const int on = out.nch();
        for (int y = a.region.y1; y < a.region.y2; ++y) {
            float* o = out.px(a.region.x1, y);
            for (int x = a.region.x1; x < a.region.x2; ++x, o += on) {
                const float* bp = B && B->bounds.contains(x, y) ? B->px(x, y) : nullptr;
                const float* ap = A && A->bounds.contains(x, y) ? A->px(x, y) : nullptr;
                for (size_t c = 0; c < work.size(); ++c) v[c] = bp && bIdx[c] >= 0 ? bp[bIdx[c]] : 0.0f;
                for (const Step& s : steps) {
                    const float src = s.fromA ? (ap && s.src >= 0 ? ap[s.src] : 0.0f) : (s.src >= 0 ? v[s.src] : 0.0f);
                    float& d = v[s.dst];
                    switch (s.kind) {
                        case 0: d = d + (src - d) * s.amount; break;
                        case 1: std::swap(v[s.src], d); break;
                        case 2: d = s.amount; break;
                        case 3: d += src * s.amount; break;
                        case 4: d *= 1 + (src - 1) * s.amount; break;
                    }
                }
                for (size_t c = 0; c < work.size(); ++c)
                    if (outIdx[c] >= 0) o[outIdx[c]] = v[c];
            }
        }
    }
    Box dod(Engine& e, double f) override {
        Box b = input(0) ? e.dod(input(0), f) : Box();
        for (auto& o : rows(f))
            if (o.fromA && input(1)) b = b.unite(e.dod(input(1), f));
        return b;
    }
};

}  // namespace

void registerChannelKeyNodes() {
    auto& r = NodeRegistry::instance();
    r.add("Qualifier", [] { return std::make_unique<QualifierNode>(); });
    r.add("CurveKeyer", [] { return std::make_unique<CurveKeyerNode>(); });
    r.add("ChannelOps", [] { return std::make_unique<ChannelOpsNode>(); });
}

}  // namespace strata
