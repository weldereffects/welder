#include "TrackMath.h"

#include <algorithm>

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

Letterbox letterbox(double W, double H, int size) {
    Letterbox lb;
    lb.size = size;
    if (W <= 0 || H <= 0 || size <= 0) return lb;
    lb.scale = std::min(size / W, size / H);
    lb.offX = (size - W * lb.scale) * 0.5;
    lb.offY = (size - H * lb.scale) * 0.5;
    return lb;
}

Vec2 pixelToModel(const Letterbox& lb, Vec2 px, double H) { return {lb.offX + px.x * lb.scale, lb.offY + (H - px.y) * lb.scale}; }

Vec2 modelToPixel(const Letterbox& lb, Vec2 m, double H) {
    if (lb.scale == 0) return {0, 0};
    return {(m.x - lb.offX) / lb.scale, H - (m.y - lb.offY) / lb.scale};
}

}  // namespace strata::aitrack
