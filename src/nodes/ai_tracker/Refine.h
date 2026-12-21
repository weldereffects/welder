// Neural Refine's sub-pixel polish: the model sees the frame at 256 or 512, so each of its
// positions is only good to a fraction of a model pixel (several plate pixels at 4K). A small window
// of the full-resolution plate round the model's estimate, and round where the point's own motion
// puts it, is matched against the point's patch from the seed frame (normalized cross-correlation,
// with a quadratic fit through the best score for the sub-pixel part), and a confident match
// replaces the estimate. The patch is turned and scaled as the feature is (Track Scale's solved
// similarity, or fitSeedPatch). Where the seed's patch no longer matches, TrackingWorker follows the
// last match's look instead, and goes back to the seed's as soon as it fits, which takes out the drift.
#pragma once

#include <vector>

#include "TrackMath.h"

namespace strata::aitrack {

// One channel of a frame at full resolution, keyframe space: row 0 is the bottom, pixel (i, j)
// covers [i, i + 1) x [j, j + 1).
struct Plane {
    int w = 0, h = 0;
    std::vector<float> v;
    bool empty() const { return w <= 0 || h <= 0; }
    float at(int x, int y) const {
        x = x < 0 ? 0 : x >= w ? w - 1 : x;
        y = y < 0 ? 0 : y >= h ? h - 1 : y;
        return v[(size_t)y * w + x];
    }
    // Bilinear at a keyframe-space position (pixel centres at i + 0.5).
    float sample(double x, double y) const;
};

struct RefineOptions {
    int patch = 16;         // half-size of the matched patch (a 33 x 33 template)
    int search = 12;        // half-size of the search: the window is (patch + search) * 2 + 1 across
    double minScore = 0.8;  // NCC under this: keep the model's estimate
    double minContrast = 0.004;  // a flat patch (standard deviation under this): nothing to match
};

struct RefineResult {
    bool ok = false;
    Vec2 pos;            // the polished position (keyframe space)
    double score = 0;    // the NCC at the best match
};

// The seed patch: (2 * patch + 1)^2 samples of `seed` round `at`, turned and scaled by `warp`'s
// rotation / scale (identity: as it is) so it looks as the point should on the current frame.
std::vector<float> seedPatch(const Plane& seed, Vec2 at, int patch, double rotateDeg = 0, double scale = 1);
// Match `tmpl` (from seedPatch) in `cur` round `guess`.
RefineResult refinePoint(const std::vector<float>& tmpl, const Plane& cur, Vec2 guess, const RefineOptions& o);
// The same from several guesses, the most trusted first (where the point's own motion puts it, then
// the model's estimate): each window is searched, and a later guess only wins with a clearly better
// match, so a look-alike near a stray estimate doesn't take the point away. A guess close to one
// that already matched is skipped (its window has been seen).
RefineResult refineFrom(const std::vector<float>& tmpl, const Plane& cur, const std::vector<Vec2>& guesses, const RefineOptions& o);
// How the seed patch lies on the current frame: turned, scaled and placed. fitSeedPatch starts from
// `fit` and climbs to the best match nearby (a few pixels, degrees and percent); score 0 when it
// matches nowhere there.
struct SeedFit {
    Vec2 pos;
    double rotate = 0, scale = 1;
    double score = 0;
};
void fitSeedPatch(const Plane& seed, Vec2 at, const Plane& cur, const RefineOptions& o, SeedFit& fit);
// The patch half-size to follow a point with: the smallest of `sizes` (ascending) that looks like
// nothing else within `search` pixels of itself on the seed frame. A big patch can be mostly what's
// round a small feature: a button on a strap matches all along the strap, so it takes a small one.
// If none stands out (a soft picture), the biggest.
int distinctPatch(const Plane& seed, Vec2 at, const std::vector<int>& sizes, int search);
// The search half-size for a model input of S on a W x H plate: a model pixel and a half each way
// (the estimate's quantisation and a bit), at least 4 pixels, at most 48.
int refineSearch(int S, double W, double H);

}  // namespace strata::aitrack
