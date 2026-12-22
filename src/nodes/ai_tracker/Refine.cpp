// Neural Refine's sub-pixel polish (see Refine.h).
#include "Refine.h"

#include <algorithm>
#include <cmath>

namespace strata::aitrack {

float Plane::sample(double x, double y) const {
    if (empty()) return 0;
    const double fx = x - 0.5, fy = y - 0.5;
    const int x0 = (int)std::floor(fx), y0 = (int)std::floor(fy);
    const float ax = (float)(fx - x0), ay = (float)(fy - y0);
    const float a = at(x0, y0), b = at(x0 + 1, y0), c = at(x0, y0 + 1), d = at(x0 + 1, y0 + 1);
    return (a * (1 - ax) + b * ax) * (1 - ay) + (c * (1 - ax) + d * ax) * ay;
}

std::vector<float> seedPatch(const Plane& seed, Vec2 at, int patch, double rotateDeg, double scale) {
    const int n = 2 * patch + 1;
    std::vector<float> t((size_t)n * n, 0.0f);
    // the current frame's pixel offset (i, j) from the point shows what the seed had at
    // R^-1 S^-1 (i, j) from it
    const double r = -rotateDeg * M_PI / 180.0, s = scale > 1e-6 ? 1.0 / scale : 1.0;
    const double ca = std::cos(r) * s, sa = std::sin(r) * s;
    for (int j = -patch; j <= patch; ++j)
        for (int i = -patch; i <= patch; ++i) {
            const double ox = ca * i - sa * j, oy = sa * i + ca * j;
            t[(size_t)(j + patch) * n + (i + patch)] = seed.sample(at.x + ox, at.y + oy);
        }
    return t;
}

int refineSearch(int S, double W, double H) {
    const double modelPx = std::max(W, H) / std::max(1, S);
    return std::clamp((int)std::ceil(1.5 * modelPx), 4, 48);
}

static double contrast(const std::vector<float>& t) {  // the standard deviation
    double m = 0, v = 0;
    for (float x : t) m += x;
    m /= (double)std::max<size_t>(1, t.size());
    for (float x : t) v += (x - m) * (x - m);
    return std::sqrt(v / (double)std::max<size_t>(1, t.size()));
}

RefineResult refinePoint(const std::vector<float>& tmpl, const Plane& cur, Vec2 guess, const RefineOptions& o) {
    RefineResult res;
    res.pos = guess;
    const int P = o.patch, R = o.search, n = 2 * P + 1;
    if (cur.empty() || tmpl.size() != (size_t)n * n) return res;
    // the template, zero mean / unit norm
    double tm = 0;
    for (float v : tmpl) tm += v;
    tm /= tmpl.size();
    std::vector<double> tz(tmpl.size());
    double tn = 0;
    for (size_t k = 0; k < tmpl.size(); ++k) tz[k] = tmpl[k] - tm, tn += tz[k] * tz[k];
    if (std::sqrt(tn / tmpl.size()) < o.minContrast) return res;
    tn = std::sqrt(tn);
    // the window: whole pixels round the guess, sampled so the template's centre lands on
    // guess + (dx, dy) for integer offsets (the guess's fraction kept)
    const int m = 2 * (P + R) + 1;
    std::vector<float> win((size_t)m * m);
    for (int j = 0; j < m; ++j)
        for (int i = 0; i < m; ++i) win[(size_t)j * m + i] = cur.sample(guess.x + (i - P - R), guess.y + (j - P - R));
    const int sN = 2 * R + 1;
    std::vector<double> score((size_t)sN * sN, -2.0);
    int best = -1;
    for (int dy = 0; dy < sN; ++dy)
        for (int dx = 0; dx < sN; ++dx) {
            double wm = 0;
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i) wm += win[(size_t)(dy + j) * m + dx + i];
            wm /= (double)n * n;
            double num = 0, wn = 0;
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i) {
                    const double w = win[(size_t)(dy + j) * m + dx + i] - wm;
                    num += w * tz[(size_t)j * n + i];
                    wn += w * w;
                }
            const double sc = wn > 1e-12 ? num / (std::sqrt(wn) * tn) : -2.0;
            score[(size_t)dy * sN + dx] = sc;
            if (best < 0 || sc > score[(size_t)best]) best = dy * sN + dx;
        }
    if (best < 0) return res;
    const int bx = best % sN, by = best / sN;
    res.score = score[(size_t)best];
    if (res.score < o.minScore) return res;
    if (bx == 0 || by == 0 || bx == sN - 1 || by == sN - 1) return res;  // on the edge: the real peak may be outside
    auto vertex = [](double l, double c, double r) {  // the parabola's peak through three scores
        const double d = l - 2 * c + r;
        return d < -1e-12 ? std::clamp(0.5 * (l - r) / d, -0.5, 0.5) : 0.0;
    };
    const double sx = vertex(score[(size_t)by * sN + bx - 1], score[(size_t)by * sN + bx], score[(size_t)by * sN + bx + 1]);
    const double sy = vertex(score[(size_t)(by - 1) * sN + bx], score[(size_t)by * sN + bx], score[(size_t)(by + 1) * sN + bx]);
    res.pos = {guess.x + (bx - R) + sx, guess.y + (by - R) + sy};
    res.ok = true;
    return res;
}

RefineResult refineFrom(const std::vector<float>& tmpl, const Plane& cur, const std::vector<Vec2>& guesses, const RefineOptions& o) {
    constexpr double kClearlyBetter = 0.05;
    RefineResult best;
    if (!guesses.empty()) best.pos = guesses.front();
    std::vector<Vec2> seen;  // guesses whose window held a match
    for (const Vec2& g : guesses) {
        bool near = false;
        for (const Vec2& s : seen) near = near || (std::fabs(g.x - s.x) <= o.search * 0.5 && std::fabs(g.y - s.y) <= o.search * 0.5);
        if (near) continue;
        const RefineResult r = refinePoint(tmpl, cur, g, o);
        if (!r.ok) continue;
        seen.push_back(g);
        if (!best.ok || r.score > best.score + kClearlyBetter) best = r;
    }
    return best;
}

int distinctPatch(const Plane& seed, Vec2 at, const std::vector<int>& sizes, int search) {
    constexpr double kDistinct = 0.7;
    for (const int P : sizes) {
        const std::vector<float> t = seedPatch(seed, at, P);
        if (contrast(t) < 3 * RefineOptions{}.minContrast) continue;  // nearly flat: nothing to hold on to
        // the best match away from the point itself: eight windows round it, the point's own peak left out
        const int away = std::max(3, P / 2), r = std::max(2, (search - away) / 2);
        RefineOptions o;
        o.patch = P, o.search = r, o.minScore = -1;
        double alike = -1;
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i)
                if (i || j) {
                    const RefineResult m = refinePoint(t, seed, {at.x + i * (away + r), at.y + j * (away + r)}, o);
                    alike = std::max(alike, m.score);
                }
        if (alike < kDistinct) return P;
    }
    return sizes.empty() ? 16 : sizes.back();
}

void fitSeedPatch(const Plane& seed, Vec2 at, const Plane& cur, const RefineOptions& o, SeedFit& fit) {
    RefineOptions near = o;
    near.search = 3, near.minScore = 0;
    fit.score = 0;
    auto tryAt = [&](double rot, double scl) {
        if (scl < 0.25 || scl > 4) return false;
        const RefineResult r = refinePoint(seedPatch(seed, at, o.patch, rot, scl), cur, fit.pos, near);
        if (!r.ok || r.score <= fit.score + 1e-4) return false;
        fit = {r.pos, rot, scl, r.score};
        return true;
    };
    tryAt(fit.rotate, fit.scale);
    double dr = 4, ds = 0.05;
    for (int i = 0; i < 12 && dr >= 0.5; ++i) {
        const double rot = fit.rotate, scl = fit.scale;
        bool better = false;
        for (const double k : {-1.0, 1.0}) better = tryAt(rot + k * dr, scl) || better;
        for (const double k : {-1.0, 1.0}) better = tryAt(fit.rotate, scl * (1 + k * ds)) || better;
        if (!better) dr /= 2, ds /= 2;
    }
}

}  // namespace strata::aitrack
