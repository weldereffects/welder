// Camera tracking, part 2: the camera solve (structure from motion).
//
// From 2D feature tracks: keyframes are picked through the shot; the pair with
// the best parallax starts the reconstruction (essential matrix, RANSAC); the
// other keyframes are added one by one (resection, triangulation) with
// bundle adjustment (Levenberg-Marquardt, Schur complement, Huber loss) along
// the way, refining the focal length unless it's known. Then every other frame
// is solved against the 3D points, and points are added for the remaining
// tracks. Finally the scene is put in a sensible place: the points around the
// origin, +Y up (from the cameras' up direction), the first camera looking down
// -Z, about 10 units from the points.
//
// In a CameraTracker node, "solve" is
//   {"id", "focal" (mm), "haperture", "vaperture", "width", "height", "rms",
//    "cameras": [[frame, tx, ty, tz, rx, ry, rz, error, keyframe], ...]  (rotation ZXY, degrees)
//    "points":  [[track_id, x, y, z, error], ...],
//    "lens": {"k1", "k2", "k3", "cx", "cy", "squeeze"}  (only when distorted, see Lens.h)}
#pragma once

#include <climits>
#include <functional>
#include <string>
#include <vector>

#include "Cam3D.h"
#include "CamTrack.h"
#include "Lens.h"

namespace strata::camsolve {

using cam3d::M3;
using cam3d::V3;

struct Options {
    std::string focalMode = "unknown";  // "known" | "approximate" | "unknown"
    double focal = 35;                  // mm (known / approximate)
    double haperture = 24.576, vaperture = 18.672;
    int minLength = 8;                  // frames a track needs to be used
    double threshold = 0;               // inlier reprojection error, px (0 = from the image size)
    // Lens distortion: "none", "known" (use `lens`), "k1" or "k1k2" (solved, alternating
    // with bundle adjustment; the tracks are in the distorted plate).
    std::string lensMode = "none";
    lens::Lens lens;
    int first = INT_MIN, last = INT_MAX;
    // Tracks that are one feature (it left the frame, or went behind something, and came back):
    // each group is solved as one 3D point; every track in it gets that point.
    std::vector<std::vector<int>> links;
    double guideFocal = 0;  // mm, from guides (focalFromGuides): tried first when the focal is unknown
    std::function<void(double, const std::string&)> progress;
    std::function<bool()> cancelled;
};

struct Cam {
    int frame = 0;
    M3 R;  // world-from-camera (camera looks down its -Z)
    V3 C;  // position
    double error = 0;
    bool key = false;
};
struct Point {
    int track = 0;
    V3 X;
    double error = 0;
};
struct Solution {
    bool ok = false;
    std::string message;
    double focal = 0, haperture = 24.576, vaperture = 18.672;  // mm
    int width = 0, height = 0;
    double rms = 0;
    lens::Lens lens;        // the plate's distortion (tracks are distorted; cameras are ideal pinholes)
    std::vector<Cam> cams;  // sorted by frame
    std::vector<Point> points;
    const Cam* at(int frame) const;
};

Solution solve(const std::vector<camtrack::Track>& tracks, int W, int H, const Options& o);

json toJson(const Solution& s);
Solution fromJson(const json& j);

// Re-measure every point's error (and the cameras' and the total) from the
// tracks, e.g. after tracks were deleted.
void measure(Solution& s, const std::vector<camtrack::Track>& tracks);

// ---- after the solve
// Linked tracks as one track each (the group's first id; NaN where none of them is seen).
std::vector<camtrack::Track> mergeLinked(const std::vector<camtrack::Track>& tracks, const std::vector<std::vector<int>>& links);
// A 3D point for a track from the solved cameras (custom tracks added after the solve). False when
// fewer than two solved frames see it or their rays are too close to parallel (a nodal pan).
bool triangulateTrack(const Solution& s, const camtrack::Track& t, Point& out);
// Points for the tracks that have none yet (custom tracks, tracks the solve left out), linked tracks
// triangulated together. Returns how many were added.
int addPoints(Solution& s, const std::vector<camtrack::Track>& tracks, const std::vector<std::vector<int>>& links = {});
std::vector<std::vector<int>> linksFromJson(const json& j);

// Guides: lines drawn on the plate along a world axis (0 x, 1 y, 2 z), from its negative end towards
// its positive end, on any frames. In a CameraTracker, "guides" is [[frame, axis, x0, y0, x1, y1], ...].
struct Guide {
    int frame = 0, axis = 1;
    double x0 = 0, y0 = 0, x1 = 0, y1 = 0;
};
std::vector<Guide> guidesFromJson(const json& j);
json guidesToJson(const std::vector<Guide>& g);
// The world direction of an axis from its guides and the solved cameras (needs two guides that aren't
// in one plane with the camera: two frames apart, or two lines on one frame). False when there's not enough.
bool guideAxis(const Solution& s, const std::vector<Guide>& g, int axis, V3& dir);
// The rotation turning the solve so its guided axes line up with x / y / z (y first). False with no axis.
bool orientFromGuides(const Solution& s, const std::vector<Guide>& g, M3& R);
// The focal length (mm) from vanishing points: two or more axes with two or more lines each on one
// frame. 0 when the guides don't give one.
double focalFromGuides(const std::vector<Guide>& g, int W, int H, double haperture);

// ---- small dense linear algebra (exposed for tests)
// Symmetric eigen-decomposition (Jacobi): A = V diag(w) V^T, eigenvalues ascending.
void eigenSym(int n, const double* A, double* w, double* V);
// A (n x n, symmetric positive definite) x = b in place; false if not PD.
bool choleskySolve(int n, std::vector<double>& A, std::vector<double>& b);

}  // namespace strata::camsolve
