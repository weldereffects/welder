// AITracker: point tracking for an image-model tracker (phase 1: the node, its points and their
// keyframes; no model yet). The image passes through untouched: the node only holds tracks.
//
// Params (besides the knobs in core/Schema.cpp):
//   "points": [{"name": "point 1", "enabled": true,
//               "x":   {"keys": [[frame, px], ...], "interp": "linear"},
//               "y":   {"keys": [[frame, px], ...], "interp": "linear"},
//               "vis": {"keys": [[frame, 0..1], ...], "interp": "linear"}}, ...]
// x / y are keyframe space (ai_tracker/TrackMath.h: full-resolution pixels, (0, 0) bottom-left,
// +y up, like the Tracker's track_x / track_y). vis is the point's visibility: 1 seen, 0 hidden
// (occluded or off frame); the model writes its confidence there in phase 2. Each one is an
// ordinary animated value (core/Params.h), so the Curve Editor and Dope Sheet show and edit them
// in place as "<point name> x / y / visibility", with every curve tool (keys, tangents, noise,
// fill gaps) working on them as on any knob. A value may also be a plain number (never keyed).
#pragma once

#include <string>
#include <vector>

#include "../../core/Params.h"

namespace strata::aitrack {

// The node's type name.
inline constexpr const char* kType = "AITracker";

// Visibility below these reads as partly hidden (amber) / hidden (red) in the viewer.
inline constexpr double kVisAmber = 0.66, kVisHidden = 0.33;

// A point at a frame: its curves evaluated there.
struct PointSample {
    bool ok = false;      // the point has a position
    double x = 0, y = 0;  // keyframe space
    double vis = 1;
    bool keyHere = false; // x or y has a key on this frame
};

// The "points" array of a node's params (an empty array when there is none).
const json& pointsOf(const json& params);
PointSample sampleAt(const json& point, double frame);

// A key at `frame` on an animated value (made animated, with `interp`, when it isn't yet; a plain
// number becomes its first key). Replaces a key already on that frame.
void setKey(json& value, double frame, double v, const char* interp = "linear");
bool hasKeyAt(const json& value, double frame);
// Remove the key on `frame` (the last key removed leaves the value it had).
void removeKey(json& value, double frame);
// Every frame that has a key on x, y or vis, in order.
std::vector<double> keyFrames(const json& point);

// Key the point's position (x and y) / its visibility at `frame`.
void keyPosition(json& point, double frame, double x, double y);
void keyVisibility(json& point, double frame, double vis);

// A new point "point N" (the first free N) keyed at (x, y) on `frame`, visible there.
json newPoint(const json& points, double frame, double x, double y);

// The Curve Editor's names for a point's curves: "x", "y", "visibility".
inline std::string curveLabel(const std::string& key) { return key == "vis" ? "visibility" : key; }

void registerNode();

}  // namespace strata::aitrack
