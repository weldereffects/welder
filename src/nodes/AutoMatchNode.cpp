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
// CPU and on the GPU (gpu/shaders/automatch.comp). Sharpness (a blur or an unsharp mask) and grain
// come after the grade (gpu/shaders/automatch_detail.comp).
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

// ------------------------------------------------------------------ sharpness and grain
// Measured on windows of full pixels (at the render's scale) spread over the picture, the graded
// input's after the grade. A blur (or an unsharp mask) then brings its edges to the other's width,
// and new grain makes up what's missing.
constexpr int kWin = 96;                          // a window's side
constexpr int kBlurMax = 18, kGrainMax = 8;       // kernel radii
constexpr int kBins = 12;                         // grain against brightness: a bin a stop, log2 luminance -9 .. 2
constexpr float kBinLo = -9.0f;

struct Windows {
    std::vector<std::array<std::vector<float>, 3>> w;  // R G B, kWin x kWin, unpremultiplied
};

struct Detail {
    float blur = 0;                               // soften by a gaussian of this sigma (px)
    float usm = 0, usmSigma = 1;                  // or sharpen: amount, and the mask's sigma
    bool grain = false, grainier = false;         // grain to add; or the graded one has more already
    std::array<std::array<float, 3>, kBins> add{};  // its RMS per channel
    float size = 0;                               // its sigma (px; 0: pixel by pixel)
    float mono = 0;                               // the share common to R G and B (0 .. 1)
    float level = 0;                              // the typical RMS, for the panel
};

int gaussHalf(float sigma, int most, float* w) {  // w[0 .. radius], summing to 1 over both sides
    const int r = sigma <= 0.05f ? 0 : std::min(most, (int)std::ceil(3 * sigma));
    float sum = 0;
    for (int i = 0; i <= r; ++i) {
        w[i] = r ? std::exp(-0.5f * (float)(i * i) / (sigma * sigma)) : 1.0f;
        sum += i ? 2 * w[i] : w[i];
    }
    for (int i = 0; i <= r; ++i) w[i] /= sum;
    return r;
}

std::vector<float> blurWin(const std::vector<float>& s, float sigma) {
    float w[kBlurMax + 1];
    const int r = gaussHalf(sigma, kBlurMax, w);
    if (r == 0) return s;
    std::vector<float> t(s.size()), o(s.size());
    auto at = [](int v) { return std::clamp(v, 0, kWin - 1); };
    for (int y = 0; y < kWin; ++y)
        for (int x = 0; x < kWin; ++x) {
            float v = w[0] * s[y * kWin + x];
            for (int i = 1; i <= r; ++i) v += w[i] * (s[y * kWin + at(x - i)] + s[y * kWin + at(x + i)]);
            t[y * kWin + x] = v;
        }
    for (int y = 0; y < kWin; ++y)
        for (int x = 0; x < kWin; ++x) {
            float v = w[0] * t[y * kWin + x];
            for (int i = 1; i <= r; ++i) v += w[i] * (t[at(y - i) * kWin + x] + t[at(y + i) * kWin + x]);
            o[y * kWin + x] = v;
        }
    return o;
}

std::vector<float> lumaWin(const std::array<std::vector<float>, 3>& w) {
    std::vector<float> l(kWin * kWin);
    for (size_t i = 0; i < l.size(); ++i) l[i] = 0.2126f * w[0][i] + 0.7152f * w[1][i] + 0.0722f * w[2][i];
    return l;
}

// How wide the picture's sharpest clear edges are: the variance of the blur a perfect step would need
// to look like them (below 0: crisper than a step, a sharpened picture). An edge's gradient falls by a known ratio when it's blurred a little more, which
// tells its width whatever its contrast is. Nothing when there are no clear edges.
std::optional<double> edgeWidth(const std::vector<std::vector<float>>& lum) {
    constexpr float p = 1.0f, q = 2.0f;
    struct E {
        float strength, var;
    };
    std::vector<E> edges;
    for (auto& l : lum) {
        const auto a = blurWin(l, p), b = blurWin(l, q);
        std::vector<float> g(l.size(), 0.0f);
        auto grad = [](const std::vector<float>& v, int i) { return std::hypot(v[i + 1] - v[i - 1], v[i + kWin] - v[i - kWin]); };
        for (int y = 7; y < kWin - 7; ++y)
            for (int x = 7; x < kWin - 7; ++x) g[y * kWin + x] = grad(a, y * kWin + x);
        for (int y = 8; y < kWin - 8; ++y)
            for (int x = 8; x < kWin - 8; ++x) {
                const int i = y * kWin + x;
                const float s = g[i] / (std::max(a[i], 0.0f) + 0.02f);
                if (s < 0.05f) continue;
                const int d = std::fabs(a[i + 1] - a[i - 1]) >= std::fabs(a[i + kWin] - a[i - kWin]) ? 1 : kWin;
                if (g[i] < g[i - d] || g[i] < g[i + d]) continue;  // the middle of the edge only
                const float r = g[i] / std::max(grad(b, i), 1e-9f), r2 = r * r;
                edges.push_back({s, r2 > 1.001f ? std::clamp((q * q - r2 * p * p) / (r2 - 1), -0.95f, 100.0f) : 100.0f});
            }
    }
    if (edges.size() < 40) return std::nullopt;
    const size_t keep = std::max<size_t>(40, edges.size() / 5);  // the strongest: grain and texture stay out
    std::nth_element(edges.begin(), edges.begin() + (long)keep - 1, edges.end(), [](const E& x, const E& y) { return x.strength > y.strength; });
    std::vector<float> v;
    for (size_t i = 0; i < keep; ++i) v.push_back(edges[i].var);
    return percentile(v, 0.3);
}

struct GrainStats {
    std::array<std::array<double, 3>, kBins> var{};
    std::array<bool, kBins> have{};
    double corr = 0, mono = 0;  // between neighbours, between channels
    bool any = false;
};

// Small blocks with their slope taken out: in the calmest ones what's left is grain.
GrainStats measureGrain(const std::vector<std::array<std::vector<float>, 3>>& wins) {
    constexpr int B = 8;
    struct Bl {
        double l, v[3], tot, lag, cross;
    };
    std::array<std::vector<Bl>, kBins> bins;
    for (auto& w : wins)
        for (int by = 0; by + B <= kWin; by += B)
            for (int bx = 0; bx + B <= kWin; bx += B) {
                float r[3][B * B];
                Bl b{};
                double mean[3];
                for (int c = 0; c < 3; ++c) {
                    double m = 0, sx = 0, sy = 0;
                    for (int y = 0; y < B; ++y)
                        for (int x = 0; x < B; ++x) {
                            const double v = w[c][(by + y) * kWin + bx + x];
                            m += v, sx += v * (x - 3.5), sy += v * (y - 3.5);
                        }
                    m /= B * B;
                    sx /= 336, sy /= 336;  // (the sum of (x - 3.5)^2 over the block)
                    mean[c] = m;
                    for (int y = 0; y < B; ++y)
                        for (int x = 0; x < B; ++x) {
                            const double v = w[c][(by + y) * kWin + bx + x] - m - sx * (x - 3.5) - sy * (y - 3.5);
                            r[c][y * B + x] = (float)v;
                            b.v[c] += v * v / (B * B - 3);
                        }
                    for (int y = 0; y < B; ++y)
                        for (int x = 0; x + 1 < B; ++x) b.lag += r[c][y * B + x] * r[c][y * B + x + 1] / (double)(B * (B - 1));
                    for (int y = 0; y + 1 < B; ++y)
                        for (int x = 0; x < B; ++x) b.lag += r[c][y * B + x] * r[c][y * B + x + B] / (double)(B * (B - 1));
                }
                b.lag /= 2;
                for (int i = 0; i < B * B; ++i) b.cross += (r[0][i] * r[1][i] + r[1][i] * r[2][i] + r[0][i] * r[2][i]) / (double)(B * B - 3);
                b.l = 0.2126 * mean[0] + 0.7152 * mean[1] + 0.0722 * mean[2];
                b.tot = b.v[0] + b.v[1] + b.v[2];
                if (!(b.l > 0) || (b.tot == 0 && b.l > 0.98)) continue;  // (clipped)
                bins[(size_t)std::clamp((int)std::lround(std::log2(b.l) - kBinLo), 0, kBins - 1)].push_back(b);
            }
    GrainStats g;
    double tot = 0, lag = 0, cross = 0, geo = 0;
    for (int k = 0; k < kBins; ++k) {
        auto& v = bins[k];
        if (v.size() < 12) continue;
        const size_t n = std::max<size_t>(6, v.size() / 8);
        std::nth_element(v.begin(), v.begin() + (long)n - 1, v.end(), [](const Bl& a, const Bl& b) { return a.tot < b.tot; });
        for (size_t i = 0; i < n; ++i) {
            for (int c = 0; c < 3; ++c) g.var[k][c] += v[i].v[c] / (double)n;
            tot += v[i].tot, lag += v[i].lag, cross += v[i].cross;
            geo += std::sqrt(v[i].v[0] * v[i].v[1]) + std::sqrt(v[i].v[1] * v[i].v[2]) + std::sqrt(v[i].v[0] * v[i].v[2]);
        }
        g.have[k] = g.any = true;
    }
    if (!g.any) return g;
    // Grain in linear light grows slowly with brightness; what grows faster, or is stronger in the darks, is
    // texture that no block of that tone was free of.
    const auto raw = g.var;
    for (int k = 0; k < kBins; ++k)
        for (int j = 0; j < kBins; ++j)
            if (g.have[k] && g.have[j])
                for (int c = 0; c < 3; ++c) g.var[k][c] = std::min(g.var[k][c], raw[j][c] * (j < k ? std::exp2(1.4 * (k - j)) : 1.2));
    for (int k = 0; k < kBins; ++k) {  // tones the picture hasn't got: as the nearest it has
        if (g.have[k]) continue;
        for (int d = 1; d < kBins; ++d) {
            const int j = k - d >= 0 && g.have[k - d] ? k - d : k + d < kBins && g.have[k + d] ? k + d : -1;
            if (j < 0) continue;
            g.var[k] = g.var[j];
            break;
        }
    }
    g.corr = tot > 0 ? lag / tot : 0;
    g.mono = geo > 0 ? std::clamp(cross / geo, 0.0, 1.0) : 0;
    return g;
}

void applySharp(std::array<std::vector<float>, 3>& w, const Detail& d) {
    for (auto& p : w) {
        if (d.blur > 0) p = blurWin(p, d.blur);
        else if (d.usm > 0) {
            const auto b = blurWin(p, d.usmSigma);
            for (size_t i = 0; i < p.size(); ++i) p[i] += d.usm * (p[i] - b[i]);
        }
    }
}

std::shared_ptr<const Detail> fitDetail(const Windows& src, const Windows& dst, const Kernel& k, double sharpness, double grain) {
    auto out = std::make_shared<Detail>();
    Detail& d = *out;
    if (src.w.empty() || dst.w.empty()) return out;
    auto s = src.w;
    for (auto& w : s)
        for (int i = 0; i < kWin * kWin; ++i) {
            float c[3] = {w[0][i], w[1][i], w[2][i]};
            k.run(c);
            for (int j = 0; j < 3; ++j) w[j][i] = c[j];
        }
    if (sharpness > 0) {
        std::vector<std::vector<float>> ls, lt;
        for (auto& w : s) ls.push_back(lumaWin(w));
        for (auto& w : dst.w) lt.push_back(lumaWin(w));
        const auto es = edgeWidth(ls), et = edgeWidth(lt);
        if (es && et) {
            const double diff = *et - *es;
            if (diff > 0.15) d.blur = (float)std::min(6.0, std::sqrt(diff) * sharpness);
            else if (diff < -0.3) {
                d.usmSigma = (float)std::clamp(std::sqrt(-diff), 0.7, 3.0);
                double lo = 0, hi = 1.5;
                for (int it = 0; it < 5; ++it) {  // the amount that makes its edges measure as the other's
                    const double m = (lo + hi) / 2;
                    auto t = ls;
                    for (auto& l : t) {
                        const auto b = blurWin(l, d.usmSigma);
                        for (size_t i = 0; i < l.size(); ++i) l[i] += (float)m * (l[i] - b[i]);
                    }
                    (edgeWidth(t).value_or(*et) > *et ? lo : hi) = m;
                }
                d.usm = (float)((lo + hi) / 2 * sharpness);
            }
        }
        for (auto& w : s) applySharp(w, d);
    }
    if (grain > 0) {
        const GrainStats gs = measureGrain(s), gt = measureGrain(dst.w);
        if (gs.any && gt.any) {
            // (the slope taken out of each block takes some of the grain's own size and strength with it)
            d.size = gt.corr > 0.15 ? (float)std::min(1.3 * 0.5 / std::sqrt(-std::log(std::min(gt.corr, 0.97))), kGrainMax / 3.0) : 0.0f;
            const double up = 1.1 + 0.2 * d.size;
            double vs = 0, vt = 0, va = 0;
            int n = 0;
            for (int b = 0; b < kBins; ++b)
                for (int c = 0; c < 3; ++c) {
                    const double a = std::max(0.0, gt.var[b][c] - gs.var[b][c]);
                    d.add[b][c] = (float)(std::sqrt(a) * grain * up);
                    if (gt.have[b]) vs += gs.var[b][c], vt += gt.var[b][c], va += a, ++n;
                }
            d.grain = va > 0.4 * vs && va > 1e-10 * std::max(n, 1);
            d.grainier = !d.grain && vs > 1.5 * vt;
            d.level = n ? (float)(std::sqrt(va / n) * grain * up) : 0.0f;
            d.mono = (float)gt.mono;
        }
    }
    return out;
}

// White noise at a pixel, unit variance, the same on the CPU and the GPU: the sum of a hash's four bytes.
uint32_t mixBits(uint32_t h) {
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}
float whiteNoise(int x, int y, uint32_t seed, int c) {
    const uint32_t h = mixBits((uint32_t)x * 0x9e3779b9u ^ mixBits((uint32_t)y * 0x85ebca6bu ^ mixBits(seed * 4u + (uint32_t)c)));
    return ((float)((h & 255u) + ((h >> 8) & 255u) + ((h >> 16) & 255u) + (h >> 24)) - 510.0f) * (1.0f / 147.8f);
}

// What the detail pass runs with (also the GPU's parameter buffer, as floats).
struct DetailRun {
    float blurW[kBlurMax + 1]{};   // [0]
    float grainW[kGrainMax + 1]{}; // [19] scaled to unit variance after both passes
    float mono = 0, own = 1;       // [28] the shared and own parts of the noise
    float add[kBins * 3]{};        // [30]
    int blurR = 0, grainR = 0;
    float usm = 0;
    bool sharp = false, grain = false;
};
DetailRun runOf(const Detail& d) {
    DetailRun r;
    r.sharp = d.blur > 0.05f || d.usm > 0.01f;
    r.usm = d.blur > 0.05f ? 0.0f : d.usm;
    if (r.sharp) r.blurR = gaussHalf(r.usm > 0 ? d.usmSigma : d.blur, kBlurMax, r.blurW);
    r.grain = d.grain;
    r.grainR = gaussHalf(d.size, kGrainMax, r.grainW);
    double sq = 0;
    for (int i = 0; i <= r.grainR; ++i) sq += (i ? 2.0 : 1.0) * r.grainW[i] * r.grainW[i];
    for (int i = 0; i <= r.grainR; ++i) r.grainW[i] /= (float)std::sqrt(sq);
    r.mono = std::sqrt(d.mono);
    r.own = std::sqrt(1 - d.mono);
    for (int b = 0; b < kBins; ++b)
        for (int c = 0; c < 3; ++c) r.add[b * 3 + c] = d.add[b][c];
    return r;
}

// out from g, the graded input around it (its edge pixels carry on past it).
void detailCpu(const Image& g, Image& out, const DetailRun& r, const int ch[3], int ai, uint32_t seed) {
    const Box o = out.bounds, gb = g.bounds;
    const int n = out.nch(), W = o.width(), H = o.height();
    out.copyFrom(g);
    auto cx = [&](int x) { return std::clamp(x, gb.x1, gb.x2 - 1); };
    auto cy = [&](int y) { return std::clamp(y, gb.y1, gb.y2 - 1); };
    if (r.sharp) {
        const int R = r.blurR;
        const int src[4] = {ch[0], ch[1], ch[2], ai};
        std::vector<float> t((size_t)W * (H + 2 * R) * 4, 0.0f);
        for (int y = -R; y < H + R; ++y) {
            Engine::cancelPoint();
            for (int x = 0; x < W; ++x) {
                float* q = &t[((size_t)(y + R) * W + x) * 4];
                for (int i = -R; i <= R; ++i) {
                    const float* p = g.px(cx(o.x1 + x + i), cy(o.y1 + y));
                    for (int c = 0; c < 4; ++c) q[c] += r.blurW[std::abs(i)] * (src[c] >= 0 ? p[src[c]] : 1.0f);
                }
            }
        }
        for (int y = 0; y < H; ++y) {
            Engine::cancelPoint();
            for (int x = 0; x < W; ++x) {
                float b[4] = {0, 0, 0, 0};
                for (int i = -R; i <= R; ++i)
                    for (int c = 0; c < 4; ++c) b[c] += r.blurW[std::abs(i)] * t[((size_t)(y + i + R) * W + x) * 4 + c];
                float* p = out.px(o.x1 + x, o.y1 + y);
                if (r.usm > 0) {
                    const float al = ai >= 0 ? p[ai] : 1.0f, k = b[3] > 1e-4f ? al / b[3] : 0.0f;
                    if (k > 0)
                        for (int c = 0; c < 3; ++c) {
                            const float v = p[ch[c]], s = v + r.usm * (v - b[c] * k);
                            p[ch[c]] = s < 0 && v >= 0 ? 0.0f : s;
                        }
                } else {
                    for (int c = 0; c < 3; ++c) p[ch[c]] = b[c];
                    if (ai >= 0) p[ai] = b[3];
                }
            }
        }
    }
    if (!r.grain) return;
    const int R = r.grainR;
    std::vector<float> white((size_t)(W + 2 * R) * 4), t((size_t)W * (H + 2 * R) * 4, 0.0f);
    for (int y = -R; y < H + R; ++y) {
        Engine::cancelPoint();
        for (int x = -R; x < W + R; ++x)
            for (int c = 0; c < 4; ++c) white[(size_t)(x + R) * 4 + c] = whiteNoise(o.x1 + x, o.y1 + y, seed, c);
        for (int x = 0; x < W; ++x)
            for (int i = -R; i <= R; ++i)
                for (int c = 0; c < 4; ++c) t[((size_t)(y + R) * W + x) * 4 + c] += r.grainW[std::abs(i)] * white[(size_t)(x + i + R) * 4 + c];
    }
    for (int y = 0; y < H; ++y) {
        Engine::cancelPoint();
        float* p = out.row(o.y1 + y);
        for (int x = 0; x < W; ++x, p += n) {
            const float al = ai >= 0 ? p[ai] : 1.0f;
            if (!(al > 1e-4f)) continue;
            float z[4] = {0, 0, 0, 0};
            for (int i = -R; i <= R; ++i)
                for (int c = 0; c < 4; ++c) z[c] += r.grainW[std::abs(i)] * t[((size_t)(y + i + R) * W + x) * 4 + c];
            const float L = (0.2126f * p[ch[0]] + 0.7152f * p[ch[1]] + 0.0722f * p[ch[2]]) / al;
            const float u = std::clamp(std::log2(std::max(L, (float)kTiny)) - kBinLo, 0.0f, (float)(kBins - 1));
            const int b = std::min((int)u, kBins - 2);
            const float f = u - (float)b;
            for (int c = 0; c < 3; ++c) {
                const float a = r.add[b * 3 + c] + (r.add[b * 3 + 3 + c] - r.add[b * 3 + c]) * f;
                p[ch[c]] += a * (r.mono * z[3] + r.own * z[c]) * al;
            }
        }
    }
}

bool detailGpu(const Image& g, Image& out, const DetailRun& r, const int ch[3], int ai, uint32_t seed, bool keep) {
    const Box o = out.bounds, gb = g.bounds;
    struct Push {
        int pass, n, W, H, gW, gH, dx, dy, r, g, b, a, blurR, grainR, x0, y0;
        uint32_t seed;
        float usm;
        int sharp;
    } pc{0, out.nch(), o.width(), o.height(), gb.width(), gb.height(), o.x1 - gb.x1, o.y1 - gb.y1, ch[0], ch[1], ch[2], ai,
         r.blurR, r.grainR, o.x1, o.y1, seed, r.usm, r.sharp ? 1 : 0};
    static_assert(sizeof pc <= sizeof(gpu::Dispatch::push));
    constexpr int kParams = 66;
    float prm[kParams];
    std::memcpy(prm, r.blurW, sizeof r.blurW);
    std::memcpy(prm + 19, r.grainW, sizeof r.grainW);
    prm[28] = r.mono, prm[29] = r.own;
    std::memcpy(prm + 30, r.add, sizeof r.add);
    std::vector<gpu::Dispatch> ds;
    auto pass = [&](int p, int h) {
        pc.pass = p;
        gpu::Dispatch d;
        std::memcpy(d.push, &pc, sizeof pc);
        d.gx = (uint32_t)(pc.W + 15) / 16;
        d.gy = (uint32_t)(h + 15) / 16;
        ds.push_back(d);
    };
    if (r.sharp) pass(0, pc.H + 2 * r.blurR);
    pass(1, pc.H);  // (a plain copy when there's no sharpening)
    if (r.grain) {
        pass(2, pc.H + 2 * r.grainR);
        pass(3, pc.H);
    }
    gpu::Buffer src{g.data.data(), nullptr, g.data.size() * sizeof(float)}, dst{nullptr, out.data.data(), out.data.size() * sizeof(float)};
    if (g.resident) src.from = g.resident.get();
    if (keep) dst.keep = &out.resident;
    const size_t tmp = (size_t)pc.W * (pc.H + 2 * std::max(r.sharp ? r.blurR : 0, r.grain ? r.grainR : 0)) * 4 * sizeof(float);
    return gpu::runSequence("automatch_detail", {src, dst, {nullptr, nullptr, tmp}, {prm, nullptr, sizeof prm}}, ds);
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
    bool timeDependent() const override { return params.num("grain", 0, 1) > 0 || Node::timeDependent(); }  // new grain on every frame
    int identityInput(double f) override {
        return !source() || !target() || params.num("mix", f, 1) <= 0 ||
                       (amounts(f).none() && detailAmount("sharpness", f) == 0 && detailAmount("grain", f) == 0)
                   ? mainInput()
                   : -1;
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
        const auto d = detail(e, f, kernelOf(*m, a));
        const char *me = mainInput() == 0 ? "A" : "B", *other = mainInput() == 0 ? "B" : "A";
        if (d->blur > 0) std::snprintf(s, sizeof s, "sharpness: softened by %.1f px", d->blur / e.scale());
        else if (d->usm > 0) std::snprintf(s, sizeof s, "sharpness: sharpened %.0f%%", d->usm * 100);
        else std::snprintf(s, sizeof s, "sharpness: left as it is");
        std::string t = s;
        if (d->grain) std::snprintf(s, sizeof s, "   grain: added %.4f, size %.1f px", d->level, std::max(1.0, d->size * 2.0 / e.scale()));
        else if (d->grainier) std::snprintf(s, sizeof s, "   grain: %s has more than %s (denoise %s first)", me, other, me);
        else std::snprintf(s, sizeof s, "   grain: none added");
        j["automatch_detail"] = t + s;
        return j;
    }

    void render(RenderArgs& a, Image& out) override {
        const int ch[3] = {out.ch("R"), out.ch("G"), out.ch("B")};
        auto m = ch[0] >= 0 && ch[1] >= 0 && ch[2] >= 0 ? match(a.engine, a.frame) : nullptr;
        if (!m || !m->valid) {
            out.copyFrom(*a.fetch(source(), a.region));
            return;
        }
        const Kernel k = kernelOf(*m, amounts(a.frame));
        const DetailRun dr = runOf(*detail(a.engine, a.frame, k));
        // the picture is premultiplied by its alpha: the blacks go up by as much as there is of it.
        const int ai = params.flag("use_alpha", true) ? out.ch("A") : -1;
        const bool more = dr.sharp || dr.grain;
        // sharpness reads around each pixel
        const int pad = dr.sharp ? dr.blurR : 0;
        const Box o = out.bounds;
        Box need = Box(o.x1 - pad, o.y1 - pad, o.x2 + pad, o.y2 + pad).intersect(a.engine.dod(source(), a.frame));
        if (need.intersect(o) != o) need = need.unite(o);
        ImagePtr src = a.fetchResident(source(), need);
        MaskMix mm = MaskMix::setup(a, this, 2);
        const bool onCard = src->resident && !src->resident->onHost();
        gpu::Routed rt("AutoMatch", (onCard ? gpu::kOnCard : 0) | (dr.sharp ? 1 : 0) | (dr.grain ? 2 : 0), (size_t)o.area() * 3);
        const bool keep = !mm.active() && gpu::residentEnabled();
        const uint32_t seed = (uint32_t)(int)std::floor(a.frame + 1e-6) + 7919u * (uint32_t)(int)params.num("seed", a.frame, 0);
        std::shared_ptr<Image> g;  // graded, with the surroundings
        if (more) g = std::make_shared<Image>(need, out.channels);
        Image& graded = more ? *g : out;
        if (rt.gpu() && runGpu(graded, *src, k, ch, ai, more ? gpu::residentEnabled() : keep) &&
            (!more || detailGpu(graded, out, dr, ch, ai, seed, keep))) {
            rt.done(true);
        } else {
            imageToHost(*src);
            if (more) g = std::make_shared<Image>(need, out.channels);
            Image& gr = more ? *g : out;
            gr.copyFrom(*src);
            const int n = gr.nch();
            for (int y = need.y1; y < need.y2; ++y) {
                Engine::cancelPoint();
                float* p = gr.row(y);
                for (int x = need.x1; x < need.x2; ++x, p += n) apply(k, p, ch, ai);
            }
            if (more) detailCpu(gr, out, dr, ch, ai, seed);
            rt.done(false);
        }
        if (!mm.active()) return;
        imageToHost(*src);
        for (int y = o.y1; y < o.y2; ++y)
            for (int x = o.x1; x < o.x2; ++x) {
                const float w = mm.weight(x, y);
                float* p = out.px(x, y);
                const float* s = src->px(x, y);
                for (int i : ch) p[i] = lerpf(s[i], p[i], w);
                if (ai >= 0 && dr.sharp) p[ai] = lerpf(s[ai], p[ai], w);
            }
    }

private:
    retime::SharedCache<Match> cache_{8};
    retime::SharedCache<std::pair<Windows, Windows>> windows_{2};  // (the graded input's, the other's)
    retime::SharedCache<Detail> details_{8};

    double detailAmount(const char* k, double f) const { return std::clamp(params.num(k, f, 1), 0.0, 2.0); }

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

    // The part of input i that's measured at frame t.
    Box measured(Engine& e, int i, double t) const {
        Node* n = input((size_t)i);
        const std::string s = i == 0 ? "a" : "b";
        Box b = n->format(e, t).box().intersect(e.dod(n, t));
        if (params.flag("use_area_" + s, false)) {
            const double sc = e.scale();
            const auto v = area(s, t);
            b = b.intersect(Box((int)std::floor(std::min(v[0], v[2]) * sc), (int)std::floor(std::min(v[1], v[3]) * sc),
                                (int)std::ceil(std::max(v[0], v[2]) * sc), (int)std::ceil(std::max(v[1], v[3]) * sc)));
        }
        return b;
    }

    // Windows of input i's pixels for sharpness and grain, spread over what's measured, on one of its frames.
    Windows windows(Engine& e, int i, double f) {
        Windows r;
        const std::vector<double> fr = frames(i, f);
        const double t = fr[fr.size() / 2];
        const Box b = measured(e, i, t);
        if (b.width() < kWin || b.height() < kWin) return r;
        ImagePtr img = e.renderRegion(input((size_t)i), t, b);
        imageToHost(*img);
        const int c[3] = {img->ch("R"), img->ch("G"), img->ch("B")}, A = params.flag("use_alpha", true) ? img->ch("A") : -1;
        if (c[0] < 0 || c[1] < 0 || c[2] < 0) return r;
        const int nx = std::min(8, b.width() / kWin), ny = std::min(8, b.height() / kWin);
        for (int wy = 0; wy < ny; ++wy)
            for (int wx = 0; wx < nx; ++wx) {
                const int x0 = b.x1 + (nx > 1 ? (b.width() - kWin) * wx / (nx - 1) : (b.width() - kWin) / 2);
                const int y0 = b.y1 + (ny > 1 ? (b.height() - kWin) * wy / (ny - 1) : (b.height() - kWin) / 2);
                std::array<std::vector<float>, 3> w;
                for (auto& p : w) p.resize(kWin * kWin);
                bool ok = true;
                for (int y = 0; y < kWin && ok; ++y)
                    for (int x = 0; x < kWin && ok; ++x) {
                        const float* p = img->px(x0 + x, y0 + y);
                        const float al = A >= 0 ? p[A] : 1.0f;
                        ok = al > 0.99f;  // (an element's own edge isn't a measure of its sharpness)
                        for (int k = 0; k < 3 && ok; ++k) {
                            w[k][y * kWin + x] = p[c[k]] / al;
                            ok = std::isfinite(p[c[k]]);
                        }
                    }
                if (ok) r.w.push_back(std::move(w));
            }
        return r;
    }

    std::shared_ptr<const Detail> detail(Engine& e, double f, const Kernel& k) {
        const double sharp = detailAmount("sharpness", f), grain = detailAmount("grain", f);
        if (sharp == 0 && grain == 0) return std::make_shared<Detail>();
        const uint64_t pix = matchKey(e, f);
        uint64_t key = hashBytes(k.lut.data(), sizeof k.lut, pix);
        for (float v : {k.blackS[0], k.blackS[1], k.blackS[2], k.blackT[0], k.blackT[1], k.blackT[2], k.sat, (float)sharp, (float)grain})
            key = hashBytes(&v, sizeof v, key);
        return details_.get(key, [&] {
            const int from = mainInput();
            auto w = windows_.get(pix, [&] {
                return std::make_shared<const std::pair<Windows, Windows>>(windows(e, from, f), windows(e, 1 - from, f));
            });
            return fitDetail(w->first, w->second, k, sharp, grain);
        });
    }

    // Input i's colours (unpremultiplied), averaged over small cells so grain doesn't count as contrast.
    std::vector<V3> samples(Engine& e, int i, double f) {
        std::vector<V3> r;
        Node* n = input((size_t)i);
        const bool useA = params.flag("use_alpha", true);
        const std::vector<double> fr = frames(i, f);
        for (double t : fr) {
            const Box b = measured(e, i, t);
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

    // Everything the measurements depend on; the amounts aren't in it: dragging them doesn't measure again.
    uint64_t matchKey(Engine& e, double f) {
        const bool blacks = params.num("blacks", f, 1) > 0;
        const bool zones = params.str("mode", "one grade") != "one grade";
        const int from = mainInput();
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
        return key;
    }
    std::shared_ptr<const Match> match(Engine& e, double f) {
        const int from = mainInput();
        return cache_.get(matchKey(e, f), [&] {
            return fit(samples(e, from, f), samples(e, 1 - from, f), params.num("blacks", f, 1) > 0,
                       params.str("mode", "one grade") != "one grade");
        });
    }
};

}  // namespace

void registerAutoMatchNodes() {
    NodeRegistry::instance().add("AutoMatch", [] { return std::make_unique<AutoMatchNode>(); });
}

}  // namespace strata
