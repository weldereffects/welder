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

}  // namespace strata::aitrack
