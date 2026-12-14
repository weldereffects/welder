// AITracker coordinate helpers: Welder's keyframe space <-> normalized image space.
//
// Three spaces meet in the AI tracker:
//   - keyframe space: what the point curves hold and the Curve Editor shows. Full-resolution
//     pixels of the node's format, (0, 0) at the bottom-left corner, +y up: the same space as the
//     Tracker's track_x / track_y, Roto points and every XY knob, so values read the same
//     wherever they are shown and copied.
//   - viewport (screen) space: ImGui pixels in the viewer, +y down. The viewer maps image to
//     screen with a centre, a pan (the image point at the centre), a zoom and the viewer's pixel
//     aspect (ViewXf in ui/Panels.h); ViewMap below is the same mapping without ImGui, so the
//     node side can be tested headless.
//   - normalized image space: (u, v) in [0, 1] over the whole frame, (0, 0) at the TOP-left
//     corner and +v down, as image models take and return coordinates. u = x / W, v = 1 - y / H.
// And the tracking model's own space (below): the frame stretched to a square.
//
// Pixel convention: a coordinate is a position, not an index. Pixel i covers [i, i + 1), its
// centre is i + 0.5; normalized 0 and 1 are the frame's outer edges.
#pragma once

#include <algorithm>
#include <string>
#include <vector>

namespace strata::aitrack {

struct Vec2 {
    double x = 0, y = 0;
};

// keyframe space <-> normalized image space (W, H: the full-resolution format)
Vec2 pixelToNormalized(Vec2 px, double W, double H);
Vec2 normalizedToPixel(Vec2 n, double W, double H);
// Whether a normalized point is on the frame (edges included).
bool insideNormalized(Vec2 n);
Vec2 clampNormalized(Vec2 n);

// full-resolution pixels <-> pixels at a render / proxy scale (0.5 = half res)
inline Vec2 toRenderScale(Vec2 px, double scale) { return {px.x * scale, px.y * scale}; }
inline Vec2 fromRenderScale(Vec2 px, double scale) { return scale > 0 ? Vec2{px.x / scale, px.y / scale} : px; }

// The viewer's image <-> screen mapping (the same maths as ui::ViewXf).
struct ViewMap {
    double centerX = 0, centerY = 0;  // the viewport centre on screen
    double panX = 0, panY = 0;        // the image point shown at the centre (keyframe space)
    double zoom = 1;                  // screen pixels per image pixel, vertically
    double par = 1;                   // the viewer's pixel aspect: image x drawn par times wider
    Vec2 toScreen(Vec2 img) const;
    Vec2 toImage(Vec2 screen) const;
};
Vec2 screenToNormalized(const ViewMap& v, Vec2 screen, double W, double H);
Vec2 normalizedToScreen(const ViewMap& v, Vec2 n, double W, double H);

// ---- the tracking model (TAPNext++, models/TapNextTracker.h)
// The frame is stretched (not letterboxed: the model was trained on frames squashed to a square)
// to the model's input size S x S (256 for Fast, 512 for High). The model's coordinates are always
// in a 256 x 256 space ("model space") whatever S is: (0, 0) the top-left corner, (256, 256) the
// bottom-right, x right, y down.
inline constexpr double kModelSpace = 256;
// The input size for a Quality choice: "Fast 256" -> 256, "High 512" -> 512.
int qualitySize(const std::string& quality);
// keyframe space <-> model space
Vec2 pixelToModel(Vec2 px, double W, double H);
Vec2 modelToPixel(Vec2 m, double W, double H);
// The keyframe-space position that the centre of model input
// pixel (i, j) (row j from the top) samples, for an S x S input: the area-average resampler's map.
Vec2 inputPixelToSource(double i, double j, int S, double W, double H);
// The visibility the model's logit stands for (a logistic: 0 at -inf, 0.5 at 0, 1 at +inf).
double visibilityFromLogit(double logit);

// ---- scale and rotation (Track Scale)
// A 2D similarity in keyframe space: p' = [a -b; b a] p + t, i.e. scale s = |(a, b)|, rotation
// atan2(b, a) (degrees counter-clockwise, as Transform's rotate: y is up), then translation.
struct Sim2 {
    double a = 1, b = 0, tx = 0, ty = 0;
    Vec2 apply(Vec2 p) const { return {a * p.x - b * p.y + tx, b * p.x + a * p.y + ty}; }
    double scale() const;
    double rotateDeg() const;
    Sim2 inverse() const;
    Sim2 operator*(const Sim2& o) const;  // this after o
    // Row-major 3 x 3.
    void matrix(double m[9]) const;
    // Rotate by `deg` and scale by `s` about `pivot`, then move `pivot` to `to`.
    static Sim2 about(Vec2 pivot, Vec2 to, double deg, double s);
};
// The least-squares similarity taking src[i] to dst[i] (weights w: empty = all 1). With
// rotateScale false only the (weighted) translation is solved. False with fewer than 2 points of
// weight for rotation / scale (then the translation alone), or none at all.
bool solveSimilarity(const std::vector<Vec2>& src, const std::vector<Vec2>& dst, const std::vector<double>& w, bool rotateScale,
                     Sim2& out);
// The 4 satellites Track Scale tracks round a point: right, up, left, down, `radius` pixels away.
// The radius: a tight cluster that is still a few model pixels across at Fast 256.
double clusterRadius(double W, double H);
std::vector<Vec2> clusterAround(Vec2 center, double radius);

// ---- smoothing (Smooth)
// A Gaussian-weighted local quadratic fit at each sample (Savitzky-Golay's idea with a Gaussian
// window): steady paths flatten, real motion and the ends of the range aren't dragged in the way a
// plain average drags them. t: frames (increasing), v: values, w: weights (0: ignored, e.g. hidden
// frames). sigma in frames (<= 0: the values as they are).
std::vector<double> smoothSeries(const std::vector<double>& t, const std::vector<double>& v, const std::vector<double>& w, double sigma);
// The Smooth knob (0..1) as a sigma in frames: 0 off, 1 = 6 frames.
inline double smoothSigma(double smooth) { return smooth <= 0 ? 0 : 6.0 * std::min(smooth, 1.0); }
// Angles (degrees) made continuous (no jump of 360 between neighbours), for smoothing.
std::vector<double> unwrapDegrees(std::vector<double> deg);

}  // namespace strata::aitrack
