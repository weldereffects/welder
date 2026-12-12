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

}  // namespace strata::aitrack
