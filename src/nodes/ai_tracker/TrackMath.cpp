#include "TrackMath.h"

#include <algorithm>
#include <cmath>

namespace strata::aitrack {

Vec2 pixelToNormalized(Vec2 px, double W, double H) {
    if (W <= 0 || H <= 0) return {0, 0};
    return {px.x / W, 1.0 - px.y / H};
}

Vec2 normalizedToPixel(Vec2 n, double W, double H) { return {n.x * W, (1.0 - n.y) * H}; }

bool insideNormalized(Vec2 n) { return n.x >= 0 && n.x <= 1 && n.y >= 0 && n.y <= 1; }

Vec2 clampNormalized(Vec2 n) { return {std::clamp(n.x, 0.0, 1.0), std::clamp(n.y, 0.0, 1.0)}; }

Vec2 ViewMap::toScreen(Vec2 img) const { return {centerX + (img.x - panX) * zoom * par, centerY - (img.y - panY) * zoom}; }

Vec2 ViewMap::toImage(Vec2 s) const {
    const double zx = zoom * par, zy = zoom;
    if (zx == 0 || zy == 0) return {panX, panY};
    return {panX + (s.x - centerX) / zx, panY - (s.y - centerY) / zy};
}

Vec2 screenToNormalized(const ViewMap& v, Vec2 screen, double W, double H) { return pixelToNormalized(v.toImage(screen), W, H); }

Vec2 normalizedToScreen(const ViewMap& v, Vec2 n, double W, double H) { return v.toScreen(normalizedToPixel(n, W, H)); }

int qualitySize(const std::string& quality) { return quality.find("512") != std::string::npos ? 512 : 256; }

Vec2 pixelToModel(Vec2 px, double W, double H) {
    const Vec2 n = pixelToNormalized(px, W, H);
    return {n.x * kModelSpace, n.y * kModelSpace};
}

Vec2 modelToPixel(Vec2 m, double W, double H) { return normalizedToPixel({m.x / kModelSpace, m.y / kModelSpace}, W, H); }

Vec2 inputPixelToSource(double i, double j, int S, double W, double H) {
    // the centre of input pixel (i, j) is normalized ((i + 0.5) / S, (j + 0.5) / S)
    return normalizedToPixel({(i + 0.5) / S, (j + 0.5) / S}, W, H);
}

double visibilityFromLogit(double logit) {
    if (logit >= 0) return 1.0 / (1.0 + std::exp(-logit));
    const double e = std::exp(logit);
    return e / (1.0 + e);
}

// ---------------------------------------------------------------- similarity
double Sim2::scale() const { return std::hypot(a, b); }
double Sim2::rotateDeg() const { return std::atan2(b, a) * 180.0 / M_PI; }

Sim2 Sim2::inverse() const {
    const double d = a * a + b * b;
    Sim2 r;
    if (d <= 0) return r;
    r.a = a / d, r.b = -b / d;
    r.tx = -(r.a * tx - r.b * ty);
    r.ty = -(r.b * tx + r.a * ty);
    return r;
}

Sim2 Sim2::operator*(const Sim2& o) const {
    Sim2 r;
    r.a = a * o.a - b * o.b;
    r.b = b * o.a + a * o.b;
    const Vec2 t = apply({o.tx, o.ty});
    r.tx = t.x, r.ty = t.y;
    return r;
}

void Sim2::matrix(double m[9]) const {
    m[0] = a, m[1] = -b, m[2] = tx;
    m[3] = b, m[4] = a, m[5] = ty;
    m[6] = 0, m[7] = 0, m[8] = 1;
}

Sim2 Sim2::about(Vec2 pivot, Vec2 to, double deg, double s) {
    const double r = deg * M_PI / 180.0;
    Sim2 m;
    m.a = s * std::cos(r), m.b = s * std::sin(r);
    const Vec2 q = m.apply(pivot);
    m.tx = to.x - q.x, m.ty = to.y - q.y;
    return m;
}

bool solveSimilarity(const std::vector<Vec2>& src, const std::vector<Vec2>& dst, const std::vector<double>& w, bool rotateScale,
                     Sim2& out) {
    out = Sim2();
    const size_t n = std::min(src.size(), dst.size());
    double W = 0, sx = 0, sy = 0, dx = 0, dy = 0;
    int used = 0;
    for (size_t i = 0; i < n; ++i) {
        const double wi = i < w.size() ? w[i] : 1.0;
        if (!(wi > 0)) continue;
        W += wi, ++used;
        sx += wi * src[i].x, sy += wi * src[i].y, dx += wi * dst[i].x, dy += wi * dst[i].y;
    }
    if (W <= 0) return false;
    sx /= W, sy /= W, dx /= W, dy /= W;  // the centroids
    double sab = 0, sa = 0, sb = 0;
    if (rotateScale && used >= 2) {  // Umeyama in 2D: [a -b; b a] minimising the weighted squared error
        for (size_t i = 0; i < n; ++i) {
            const double wi = i < w.size() ? w[i] : 1.0;
            if (!(wi > 0)) continue;
            const double px = src[i].x - sx, py = src[i].y - sy, qx = dst[i].x - dx, qy = dst[i].y - dy;
            sab += wi * (px * px + py * py);
            sa += wi * (px * qx + py * qy);
            sb += wi * (px * qy - py * qx);
        }
    }
    if (sab > 1e-12) out.a = sa / sab, out.b = sb / sab;
    out.tx = dx - (out.a * sx - out.b * sy);
    out.ty = dy - (out.b * sx + out.a * sy);
    return !rotateScale || sab > 1e-12;
}

double clusterRadius(double W, double H) { return std::max(8.0, 0.025 * std::max(W, H)); }

std::vector<Vec2> clusterAround(Vec2 c, double r) { return {{c.x + r, c.y}, {c.x, c.y + r}, {c.x - r, c.y}, {c.x, c.y - r}}; }

// ---------------------------------------------------------------- smoothing
std::vector<double> smoothSeries(const std::vector<double>& t, const std::vector<double>& v, const std::vector<double>& w, double sigma) {
    const size_t n = std::min(t.size(), v.size());
    std::vector<double> out(v.begin(), v.begin() + n);
    if (sigma <= 0 || n < 3) return out;
    const double reach = 3 * sigma;
    for (size_t i = 0; i < n; ++i) {
        // weighted least squares of v ~ c0 + c1 u + c2 u^2 with u = t - t_i: the value at u = 0 is c0
        double S[5] = {0, 0, 0, 0, 0}, R[3] = {0, 0, 0};
        int used = 0;
        for (size_t j = 0; j < n; ++j) {
            const double u = t[j] - t[i];
            if (std::fabs(u) > reach) continue;
            const double wj = (j < w.size() ? w[j] : 1.0) * std::exp(-0.5 * u * u / (sigma * sigma));
            if (!(wj > 0)) continue;
            ++used;
            double p = wj;
            for (int k = 0; k < 5; ++k) {
                S[k] += p;
                if (k < 3) R[k] += p * v[j];
                p *= u;
            }
        }
        if (used < 3) continue;  // too little round it: as it is
        // solve [S0 S1 S2; S1 S2 S3; S2 S3 S4] c = R (Cramer)
        const double A[3][3] = {{S[0], S[1], S[2]}, {S[1], S[2], S[3]}, {S[2], S[3], S[4]}};
        auto det3 = [](const double M[3][3]) {
            return M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
                   M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
        };
        const double d = det3(A);
        if (std::fabs(d) < 1e-12 * std::max(1.0, S[0] * S[2] * S[4])) {  // degenerate (e.g. two frames): the weighted mean
            if (S[0] > 0) out[i] = R[0] / S[0];
            continue;
        }
        double B[3][3] = {{R[0], S[1], S[2]}, {R[1], S[2], S[3]}, {R[2], S[3], S[4]}};
        out[i] = det3(B) / d;
    }
    return out;
}

std::vector<double> unwrapDegrees(std::vector<double> deg) {
    for (size_t i = 1; i < deg.size(); ++i) {
        double d = deg[i] - deg[i - 1];
        while (d > 180) deg[i] -= 360, d -= 360;
        while (d < -180) deg[i] += 360, d += 360;
    }
    return deg;
}

}  // namespace strata::aitrack
