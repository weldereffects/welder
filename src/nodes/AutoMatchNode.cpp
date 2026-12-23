// AutoMatch: grades one input so it looks like the other. Inputs: A, B, mask. `direction` says
// which of the two is graded ("match A to B" or "match B to A"); the output is that one, in its own
// format, and the other is only looked at.
//
// The match is a grade of a few plain steps, found from both pictures and applied in linear light:
//   1. blacks       the picture's own black level taken off (the other's is put back at the end)
//   2. colour       a gain per channel (the cast), its luminance left alone
//   3. exposure     and contrast: the luminance moved and stretched, in stops
//   4. saturation   around the luminance
// Each step changes what the next one measures, so the fit goes round until the graded picture
// measures like the other one: a picture graded this way is taken back exactly. In "shadows, mids,
// highlights" the colour and the brightness are also matched tone by tone, on top of that grade.
//
// Steps 2 and 3 are tables over log2 luminance, so both modes run the same per-pixel code, on the
// CPU and on the GPU (gpu/shaders/automatch.comp).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>

#include "NodeUtils.h"
#include "Retime.h"
#include "gpu/Gpu.h"

namespace strata {

namespace {

using V3 = std::array<float, 3>;
using D3 = std::array<double, 3>;

constexpr int kZones = 7;         // tone by tone: this many zones, from the darkest to the brightest
constexpr int kLut = 97;          // the tables' entries: log2 luminance -16 .. 8, a quarter stop apart
constexpr float kLutLo = -16.0f, kLutPerStop = 4.0f;
constexpr double kTiny = 1.0 / 65536.0;
constexpr double kToe = 0.01;      // brightness is compared as log2(L + this): near black, a stop hardly shows

inline double lumOf(const V3& c) { return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; }
inline double lumOf(const D3& c) { return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; }

// What the fit found.
struct Match {
    bool valid = false;
    D3 blackS{}, blackT{};       // black levels: the graded input's, the other's
    D3 cast{};                   // stops per channel
    double exposure = 0;         // stops, at the pivot
    double contrast = 1, pivot = 0;
    double saturation = 1;
    double lo = -16, hi = 8;     // the graded input's darkest and brightest tones (log2): past them the gain stays put
    // tone by tone: extra stops at each zone's log2 luminance
    bool zones = false;
    std::array<double, kZones> at{}, tone{};
    std::array<D3, kZones> zcast{};
};

// How much of each step is applied.
struct Amounts {
    double exposure = 1, contrast = 1, colour = 1, saturation = 1, blacks = 1;
    bool none() const { return exposure == 0 && contrast == 0 && colour == 0 && saturation == 0 && blacks == 0; }
};

// The match at the given amounts, ready to run.
struct Kernel {
    std::array<float, 4 * kLut> lut{};  // per entry: the gain of R G B (over the input's luminance),
                                        // then of the brightness (over the luminance after that), in stops
    float blackS[3]{}, blackT[3]{};
    float sat = 1;

    void look(float L, int first, int n, float* out) const {
        const float t = std::clamp((std::log2(std::max(L, (float)kTiny)) - kLutLo) * kLutPerStop, 0.0f, (float)(kLut - 1));
        const int i = std::min((int)t, kLut - 2);
        const float f = t - (float)i;
        for (int c = 0; c < n; ++c) {
            const float a = lut[4 * i + first + c], b = lut[4 * i + 4 + first + c];
            out[c] = std::exp2(a + (b - a) * f);
        }
    }
    // rgb: unpremultiplied
    void run(float* c) const {
        float v[3] = {c[0] - blackS[0], c[1] - blackS[1], c[2] - blackS[2]}, g[3], t;
        look(0.2126f * v[0] + 0.7152f * v[1] + 0.0722f * v[2], 0, 3, g);
        for (int i = 0; i < 3; ++i) v[i] *= g[i];
        look(0.2126f * v[0] + 0.7152f * v[1] + 0.0722f * v[2], 3, 1, &t);
        for (int i = 0; i < 3; ++i) v[i] *= t;
        const float L = 0.2126f * v[0] + 0.7152f * v[1] + 0.0722f * v[2];
        for (int i = 0; i < 3; ++i) {
            const float o = L + (v[i] - L) * sat + blackT[i];
            c[i] = o < 0 && c[i] >= 0 ? 0.0f : o;  // (never a new negative)
        }
    }
};

double zoneAt(const Match& m, const std::array<double, kZones>& v, double l) {
    if (l <= m.at[0]) return v[0];
    for (int z = 1; z < kZones; ++z)
        if (l <= m.at[z]) {
            const double d = m.at[z] - m.at[z - 1];
            double t = d > 1e-9 ? (l - m.at[z - 1]) / d : 1;
            t = t * t * (3 - 2 * t);
            return v[z - 1] + (v[z] - v[z - 1]) * t;
        }
    return v[kZones - 1];
}

Kernel kernelOf(const Match& m, const Amounts& a) {
    Kernel k;
    std::array<std::array<double, kZones>, 3> zc{};
    for (int z = 0; z < kZones; ++z)
        for (int c = 0; c < 3; ++c) zc[c][z] = m.zcast[z][c];
    for (int i = 0; i < kLut; ++i) {
        const double l = kLutLo + i / (double)kLutPerStop;
        for (int c = 0; c < 3; ++c) k.lut[4 * i + c] = (float)(a.colour * (m.cast[c] + (m.zones ? zoneAt(m, zc[c], l) : 0.0)));
        const double lc = std::clamp(l, m.lo, m.hi);
        double t = a.exposure * m.exposure + a.contrast * (m.contrast - 1) * (lc - m.pivot);
        if (m.zones) t += a.contrast * zoneAt(m, m.tone, l);
        k.lut[4 * i + 3] = (float)std::clamp(t, -12.0, 12.0);
    }
    if (m.zones) {  // a brighter tone stays brighter: at least a quarter of the way up for each step up
        const float least = -0.75f / kLutPerStop;
        const int mid = std::clamp((int)std::lround((m.pivot - kLutLo) * kLutPerStop), 0, kLut - 1);
        for (int i = mid + 1; i < kLut; ++i) k.lut[4 * i + 3] = std::max(k.lut[4 * i + 3], k.lut[4 * i - 1] + least);
        for (int i = mid - 1; i >= 0; --i) k.lut[4 * i + 3] = std::min(k.lut[4 * i + 3], k.lut[4 * i + 7] - least);
    }
    for (int c = 0; c < 3; ++c) {
        k.blackS[c] = (float)(a.blacks * m.blackS[c]);
        k.blackT[c] = (float)(a.blacks * m.blackT[c]);
    }
    k.sat = (float)std::max(0.0, 1 + a.saturation * (m.saturation - 1));
    return k;
}

// ------------------------------------------------------------------ measuring
double percentile(std::vector<float>& v, double p) {  // (reorders v)
    if (v.empty()) return 0;
    const size_t i = (size_t)std::llround(p * (double)(v.size() - 1));
    std::nth_element(v.begin(), v.begin() + (long)i, v.end());
    return v[i];
}

D3 blackLevel(const std::vector<V3>& s) {
    std::vector<float> v(s.size());
    for (size_t i = 0; i < s.size(); ++i) v[i] = (float)lumOf(s[i]);
    // the darkest pixels of a picture with nothing dark in it aren't its black level: hence the limits
    const double cap = std::clamp(0.5 * percentile(v, 0.5), 0.0, 0.05);
    D3 b{};
    for (int c = 0; c < 3; ++c) {
        for (size_t i = 0; i < s.size(); ++i) v[i] = s[i][c];
        b[c] = std::clamp(percentile(v, 0.005), 0.0, cap);
    }
    return b;
}

struct Measure {
    D3 cast{0, 0, 0};          // log2 of each channel against the luminance, averaged
    double sat = 0;            // RMS distance of the channels from the luminance, over it
    double mean = 0, dev = 0;  // of the percentiles of log2(luminance + kToe)
    double mid = 0;            // log2 of the middle luminance
    double lo = 0, hi = 0;
};

// The mean ratio of each channel to the luminance, over idx[a..b).
D3 castOf(const std::vector<V3>& s, const std::vector<float>& L, const std::vector<uint32_t>* idx, size_t a, size_t b, double floorL) {
    D3 r{};
    double n = 0;
    for (size_t k = a; k < b; ++k) {
        const size_t i = idx ? (*idx)[k] : k;
        if (!(L[i] > floorL)) continue;
        for (int c = 0; c < 3; ++c) r[c] += std::max(s[i][c], 0.0f) / L[i];
        n += 1;
    }
    for (int c = 0; c < 3; ++c) r[c] = n > 0 ? std::log2(std::max(r[c] / n, 1e-3)) : 0;
    return r;
}

Measure measure(const std::vector<V3>& s) {
    Measure m;
    const size_t n = s.size();
    if (!n) return m;
    std::vector<float> L(n), q(n);
    for (size_t i = 0; i < n; ++i) L[i] = (float)lumOf(s[i]);
    q = L;
    std::sort(q.begin(), q.end());
    const double med = q[n / 2], floorL = std::max(med * 0.05, kTiny);
    m.cast = castOf(s, L, nullptr, 0, n, floorL);
    double sq = 0, cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!(L[i] > floorL)) continue;
        for (int c = 0; c < 3; ++c) {
            const double d = std::min(std::fabs((s[i][c] - L[i]) / L[i]), 3.0f);
            sq += d * d;
        }
        cnt += 3;
    }
    m.sat = cnt > 0 ? std::sqrt(sq / cnt) : 0;
    auto at = [&](double p) { return std::log2(std::max((double)q[(size_t)std::llround(p * (double)(n - 1))], kTiny)); };
    auto seen = [&](double p) { return std::log2(std::max((double)q[(size_t)std::llround(p * (double)(n - 1))], 0.0) + kToe); };
    constexpr int N = 25;
    double v[N];
    for (int k = 0; k < N; ++k) m.mean += (v[k] = seen(0.02 + 0.96 * k / (N - 1))) / N;
    for (int k = 0; k < N; ++k) m.dev += (v[k] - m.mean) * (v[k] - m.mean) / N;
    m.dev = std::sqrt(m.dev);
    m.mid = at(0.5);
    m.lo = at(0.005);
    m.hi = at(0.995);
    return m;
}

// Per zone (equal shares of the pixels, by luminance): its middle log2 luminance and its cast.
struct ZoneMeasure {
    std::array<double, kZones> l{};
    std::array<D3, kZones> cast{};
};
ZoneMeasure measureZones(const std::vector<V3>& s) {
    ZoneMeasure m;
    const size_t n = s.size();
    std::vector<float> L(n);
    std::vector<uint32_t> idx(n);
    for (size_t i = 0; i < n; ++i) L[i] = (float)lumOf(s[i]), idx[i] = (uint32_t)i;
    std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return L[a] < L[b] || (L[a] == L[b] && a < b); });
    for (int z = 0; z < kZones; ++z) {
        const size_t a = n * z / kZones, b = std::max(a + 1, n * (z + 1) / kZones);
        m.l[z] = std::log2(std::max((double)L[idx[std::min(n - 1, (a + b) / 2)]], kTiny));
        m.cast[z] = castOf(s, L, &idx, a, std::min(b, n), kTiny);
    }
    return m;
}

void normaliseCast(D3& g) {  // the same brightness on grey
    D3 lin;
    for (int c = 0; c < 3; ++c) lin[c] = std::exp2(g[c]);
    const double l = std::log2(std::max(lumOf(lin), 1e-6));
    for (int c = 0; c < 3; ++c) g[c] -= l;
}

// src graded to look like dst.
std::shared_ptr<const Match> fit(std::vector<V3> src, std::vector<V3> dst, bool blacks, bool zones) {
    auto out = std::make_shared<Match>();
    Match& m = *out;
    if (src.size() < 16 || dst.size() < 16) return out;
    if (blacks) {
        m.blackS = blackLevel(src);
        m.blackT = blackLevel(dst);
        for (auto& v : src)
            for (int c = 0; c < 3; ++c) v[c] -= (float)m.blackS[c];
        for (auto& v : dst)
            for (int c = 0; c < 3; ++c) v[c] -= (float)m.blackT[c];
    }
    Match w = m;  // (the samples have their blacks off already)
    w.blackS = w.blackT = D3{};
    const Measure t = measure(dst);
    std::vector<V3> g(src.size());
    auto graded = [&]() -> const std::vector<V3>& {
        const Kernel k = kernelOf(w, Amounts{});
        for (size_t i = 0; i < src.size(); ++i) {
            g[i] = src[i];
            k.run(g[i].data());
        }
        return g;
    };
    {
        const Measure s0 = measure(src);
        w.pivot = s0.mid;
        w.lo = s0.lo;
        w.hi = s0.hi + 1;
        if (s0.dev < 0.02 || t.dev < 0.02) w.lo = w.hi = w.pivot;  // a flat colour: no contrast to match
    }
    const bool flat = w.lo == w.hi;
    for (int it = 0; it < 40; ++it) {
        Measure s = measure(graded());
        double change = 0;
        D3 c0 = w.cast;
        for (int c = 0; c < 3; ++c) w.cast[c] = std::clamp(w.cast[c] + 0.8 * (t.cast[c] - s.cast[c]), -4.0, 4.0);
        normaliseCast(w.cast);
        for (int c = 0; c < 3; ++c) change = std::max(change, std::fabs(w.cast[c] - c0[c]));
        if (t.sat > 0.005 && s.sat > 0.005) {  // (greys have no saturation to bring up)
            s = measure(graded());
            const double k = w.saturation;
            w.saturation = std::clamp(k * std::pow(t.sat / std::max(s.sat, 1e-3), 0.8), 0.25, 3.0);
            change = std::max(change, std::fabs(w.saturation - k));
        }
        if (!flat) {
            s = measure(graded());
            const double k = w.contrast;
            w.contrast = std::clamp(k * t.dev / std::max(s.dev, 1e-3), 0.5, 2.0);
            change = std::max(change, std::fabs(w.contrast - k));
        }
        s = measure(graded());
        w.exposure = std::clamp(w.exposure + t.mean - s.mean, -10.0, 10.0);
        change = std::max(change, std::fabs(t.mean - s.mean));
        if (change < 0.002) break;
    }
    if (zones && !flat) {
        const ZoneMeasure zt = measureZones(dst);
        w.at = measureZones(src).l;
        // zones of nearly the same brightness (a big flat wall) are spread, or a tone's colour would jump
        constexpr double apart = 0.75;
        for (int z = kZones / 2 + 1; z < kZones; ++z) w.at[z] = std::max(w.at[z], w.at[z - 1] + apart);
        for (int z = kZones / 2 - 1; z >= 0; --z) w.at[z] = std::min(w.at[z], w.at[z + 1] - apart);
        w.zones = true;
        auto smooth = [](std::array<double, kZones> v) {
            auto r = v;
            for (int z = 0; z < kZones; ++z) r[z] = 0.25 * v[std::max(0, z - 1)] + 0.5 * v[z] + 0.25 * v[std::min(kZones - 1, z + 1)];
            return r;
        };
        for (int it = 0; it < 6; ++it) {
            const ZoneMeasure zs = measureZones(graded());
            std::array<double, kZones> dl{};
            std::array<std::array<double, kZones>, 3> dc{};
            for (int z = 0; z < kZones; ++z) {
                dl[z] = zt.l[z] - zs.l[z];
                for (int c = 0; c < 3; ++c) dc[c][z] = zt.cast[z][c] - zs.cast[z][c];
            }
            dl = smooth(dl);
            for (auto& d : dc) d = smooth(d);
            for (int z = 0; z < kZones; ++z) {
                w.tone[z] = std::clamp(w.tone[z] + 0.5 * dl[z], -0.75, 0.75);
                for (int c = 0; c < 3; ++c) w.zcast[z][c] = std::clamp(w.zcast[z][c] + 0.5 * dc[c][z], -0.4, 0.4);
            }
        }
    }
    w.blackS = m.blackS;
    w.blackT = m.blackT;
    w.valid = true;
    m = w;
    return out;
}

// ------------------------------------------------------------------ the node
class AutoMatchNode : public Node {
public:
    int maxInputs() const override { return 3; }
    std::string inputLabel(int i) const override { return i == 0 ? "A" : i == 1 ? "B" : "mask"; }
    // the input that's graded; the other one is only measured
    int mainInput() const override { return params.str("direction", "match A to B") == "match B to A" ? 1 : 0; }
    Node* source() const { return input((size_t)mainInput()); }
    Node* target() const { return input((size_t)(1 - mainInput())); }
    bool gpuTileCandidate() const override { return true; }

    Box dod(Engine& e, double f) override { return source() ? e.dod(source(), f) : Box(); }
    ChannelSet channels(Engine& e, double f) override { return source() ? e.channels(source(), f) : rgbaChannels(); }
    Format format(Engine& e, double f) override { return nodeFormatOr(e, f); }
    json metadata(double f) override { return source() ? source()->metadata(f) : json(); }
    Box roi(Engine&, int idx, const Box& req, double) override { return idx == 1 - mainInput() ? Box() : req; }
    int identityInput(double f) override {
        return !source() || !target() || params.num("mix", f, 1) <= 0 || amounts(f).none() ? mainInput() : -1;
    }
    // the frames measured, wherever the playhead is
    uint64_t pastHash(Engine& e, double f) override { return source() && target() ? sampleHash(e, f) : 0; }

    json info(Engine& e, double f) override {
        json j = json::object();
        if (!source() || !target()) {
            j["automatch"] = "connect A and B";
            return j;
        }
        auto m = match(e, f);
        if (!m->valid) {
            j["automatch"] = "nothing to measure (an empty or transparent area)";
            return j;
        }
        const Amounts a = amounts(f);
        char s[256];
        std::snprintf(s, sizeof s, "exposure %+.2f stops   contrast %.2f   saturation %.2f", a.exposure * m->exposure,
                      1 + a.contrast * (m->contrast - 1), std::max(0.0, 1 + a.saturation * (m->saturation - 1)));
        j["automatch"] = s;
        std::snprintf(s, sizeof s, "colour (stops)   R %+.2f   G %+.2f   B %+.2f", a.colour * m->cast[0], a.colour * m->cast[1],
                      a.colour * m->cast[2]);
        j["automatch_colour"] = s;
        return j;
    }

    void render(RenderArgs& a, Image& out) override {
        ImagePtr src = a.fetchResident(source(), a.region);
        const int ch[3] = {out.ch("R"), out.ch("G"), out.ch("B")};
        auto m = ch[0] >= 0 && ch[1] >= 0 && ch[2] >= 0 ? match(a.engine, a.frame) : nullptr;
        if (!m || !m->valid) {
            imageToHost(*src);
            out.copyFrom(*src);
            return;
        }
        const Kernel k = kernelOf(*m, amounts(a.frame));
        // the picture is premultiplied by its alpha: the blacks go up by as much as there is of it.
        const int ai = params.flag("use_alpha", true) ? out.ch("A") : -1;
        MaskMix mm = MaskMix::setup(a, this, 2);
        const bool onCard = src->resident && !src->resident->onHost();
        gpu::Routed rt("AutoMatch", onCard ? gpu::kOnCard : 0, (size_t)out.bounds.area() * 3);
        const bool keep = !mm.active() && gpu::residentEnabled();
        if (rt.gpu() && runGpu(out, *src, k, ch, ai, keep)) {
            rt.done(true);
        } else {
            imageToHost(*src);
            out.copyFrom(*src);
            const int n = out.nch();
            for (int y = out.bounds.y1; y < out.bounds.y2; ++y) {
                Engine::cancelPoint();
                float* p = out.row(y);
                for (int x = out.bounds.x1; x < out.bounds.x2; ++x, p += n) apply(k, p, ch, ai);
            }
            rt.done(false);
        }
        if (!mm.active()) return;
        imageToHost(*src);
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y)
            for (int x = out.bounds.x1; x < out.bounds.x2; ++x) {
                const float w = mm.weight(x, y);
                float* o = out.px(x, y);
                const float* s = src->px(x, y);
                for (int i : ch) o[i] = lerpf(s[i], o[i], w);
            }
    }

private:
    retime::SharedCache<Match> cache_{8};

    Format nodeFormatOr(Engine& e, double f) {
        return source() ? source()->format(e, f) : scaledFormat(comp ? comp->format : Format(), e.scale());
    }

    Amounts amounts(double f) const {
        auto v = [&](const char* k) { return std::clamp(params.num(k, f, 1), 0.0, 2.0); };
        return {v("exposure"), v("contrast"), v("colour"), v("saturation"), v("blacks")};
    }

    static void apply(const Kernel& k, float* p, const int ch[3], int ai) {
        float c[3] = {p[ch[0]], p[ch[1]], p[ch[2]]};
        const float al = ai >= 0 ? p[ai] : 1.0f;
        if (al > 1e-4f) {
            for (float& v : c) v /= al;
            k.run(c);
            for (int i = 0; i < 3; ++i) p[ch[i]] = c[i] * al;
        } else if (c[0] != 0 || c[1] != 0 || c[2] != 0) {  // light with no alpha (a glow): graded, its blacks left alone
            Kernel z;
            z.lut = k.lut;
            z.sat = k.sat;
            z.run(c);
            for (int i = 0; i < 3; ++i) p[ch[i]] = c[i];
        }
    }

    static bool runGpu(Image& out, const Image& src, const Kernel& k, const int ch[3], int ai, bool keep) {
        struct Push {
            int count, n, r, g, b, a;
            float sat, lo, perStop;
            int entries;
            float bs[3], bt[3];
        } pc{(int)out.bounds.area(), out.nch(), ch[0], ch[1], ch[2], ai, k.sat, kLutLo, kLutPerStop, kLut,
             {k.blackS[0], k.blackS[1], k.blackS[2]}, {k.blackT[0], k.blackT[1], k.blackT[2]}};
        if (pc.count <= 0) return true;
        const uint32_t groups = (uint32_t)((pc.count + 255) / 256);
        gpu::Dispatch d;
        static_assert(sizeof pc <= sizeof d.push);
        std::memcpy(d.push, &pc, sizeof pc);
        d.gx = std::min<uint32_t>(groups, 65535);
        d.gy = (groups + d.gx - 1) / d.gx;
        const bool direct = src.bounds == out.bounds && src.channels == out.channels;
        if (!direct) out.copyFrom(src);
        gpu::Buffer px{direct ? src.data.data() : out.data.data(), out.data.data(), out.data.size() * sizeof(float)};
        if (direct && src.resident) px.from = src.resident.get();
        if (keep) px.keep = &out.resident;
        return gpu::runSequence("automatch", {px, {k.lut.data(), nullptr, sizeof k.lut}}, {d});
    }

    // ---- measuring
    // The frames of input i (0 A, 1 B) that are measured.
    std::vector<double> frames(int i, double f) const {
        const std::string mode = params.str("analyse", "one frame");
        if (mode == "every frame") return {f};
        const double first = comp ? comp->firstFrame : 1, last = comp ? comp->lastFrame : 1;
        if (mode == "whole shot") {
            double a = first, b = last;
            if (auto r = nodeFrameRange(input((size_t)i))) a = r->first, b = r->second;
            std::vector<double> v;
            constexpr int N = 7;
            for (int k = 0; k < N; ++k) {
                const double x = std::round(a + (b - a) * k / (N - 1));
                if (v.empty() || x != v.back()) v.push_back(x);
            }
            return v;
        }
        return {params.num(i == 0 ? "frame_a" : "frame_b", f, first)};
    }
    uint64_t sampleHash(Engine& e, double f) {
        uint64_t h = 0xa070;
        for (int i = 0; i < 2; ++i)
            for (double t : frames(i, f)) h = hashCombine(h, e.hash(input((size_t)i), t));
        return h;
    }

    std::array<double, 4> area(const std::string& which, double f) const {  // (unset: the middle half, as the panel shows it)
        const Format c = comp ? comp->format : Format();
        return params.vec<4>("area_" + which, f, {c.width * 0.25, c.height * 0.25, c.width * 0.75, c.height * 0.75});
    }

    // Input i's colours (unpremultiplied), averaged over small cells so grain doesn't count as contrast.
    std::vector<V3> samples(Engine& e, int i, double f) {
        std::vector<V3> r;
        Node* n = input((size_t)i);
        const bool useA = params.flag("use_alpha", true);
        const std::string s = i == 0 ? "a" : "b";
        const std::vector<double> fr = frames(i, f);
        for (double t : fr) {
            Box b = n->format(e, t).box().intersect(e.dod(n, t));
            if (params.flag("use_area_" + s, false)) {
                const double sc = e.scale();
                const auto v = area(s, t);
                b = b.intersect(Box((int)std::floor(std::min(v[0], v[2]) * sc), (int)std::floor(std::min(v[1], v[3]) * sc),
                                    (int)std::ceil(std::max(v[0], v[2]) * sc), (int)std::ceil(std::max(v[1], v[3]) * sc)));
            }
            if (b.empty()) continue;
            ImagePtr img = e.renderRegion(n, t, b);
            imageToHost(*img);
            const int R = img->ch("R"), G = img->ch("G"), B = img->ch("B"), A = useA ? img->ch("A") : -1;
            if (R < 0 || G < 0 || B < 0) continue;
            const int step = std::max(1, (int)std::ceil(std::sqrt((double)b.area() * (double)fr.size() / 65536.0)));
            for (int y0 = b.y1; y0 < b.y2; y0 += step)
                for (int x0 = b.x1; x0 < b.x2; x0 += step) {
                    double c[3] = {0, 0, 0}, w = 0;
                    int cnt = 0;
                    for (int y = y0; y < std::min(y0 + step, b.y2); ++y)
                        for (int x = x0; x < std::min(x0 + step, b.x2); ++x) {
                            const float* p = img->px(x, y);
                            if (!std::isfinite(p[R]) || !std::isfinite(p[G]) || !std::isfinite(p[B])) continue;
                            c[0] += p[R], c[1] += p[G], c[2] += p[B];
                            w += A >= 0 ? p[A] : 1.0;
                            ++cnt;
                        }
                    if (cnt == 0 || !(w > 0.5 * cnt)) continue;  // (mostly transparent)
                    r.push_back({(float)(c[0] / w), (float)(c[1] / w), (float)(c[2] / w)});
                }
        }
        return r;
    }

    std::shared_ptr<const Match> match(Engine& e, double f) {
        const bool blacks = params.num("blacks", f, 1) > 0;
        const bool zones = params.str("mode", "one grade") != "one grade";
        const int from = mainInput();
        // the amounts aren't in the key: dragging them doesn't measure again
        uint64_t key = hashCombine(sampleHash(e, f), (uint64_t)from * 4 + (blacks ? 1 : 0) + (zones ? 2 : 0));
        key = hashCombine(key, params.flag("use_alpha", true) ? 1 : 0);
        for (int i = 0; i < 2; ++i) {
            const std::string s = i == 0 ? "a" : "b";
            if (!params.flag("use_area_" + s, false)) continue;
            for (double t : frames(i, f)) {
                const auto v = area(s, t);
                key = hashBytes(v.data(), sizeof(double) * 4, hashCombine(key, (uint64_t)i + 1));
            }
        }
        return cache_.get(key, [&] { return fit(samples(e, from, f), samples(e, 1 - from, f), blacks, zones); });
    }
};

}  // namespace

void registerAutoMatchNodes() {
    NodeRegistry::instance().add("AutoMatch", [] { return std::make_unique<AutoMatchNode>(); });
}

}  // namespace strata
