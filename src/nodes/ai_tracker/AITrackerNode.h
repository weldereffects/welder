// AITracker: point tracking with an image model (TAPNext++: TrackingWorker.h runs it, the editor
// keys its results here). The image passes through untouched: the node only holds tracks.
//
// Params (besides the knobs in core/Schema.cpp):
//   "points": [{"name": "point 1", "enabled": true,
//               "x":   {"keys": [[frame, px], ...], "interp": "linear"},
//               "y":   {"keys": [[frame, px], ...], "interp": "linear"},
//               "vis": {"keys": [[frame, 0..1], ...], "interp": "linear"}}, ...]
// x / y are keyframe space (ai_tracker/TrackMath.h: full-resolution pixels, (0, 0) bottom-left,
// +y up, like the Tracker's track_x / track_y). vis is the point's visibility: 1 seen, 0 hidden
// (occluded or off frame); tracking keys the model's confidence there. Each one is an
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
    bool rotScale = false; // has Track Scale's rotate / scale curves
    double rotate = 0, scale = 1;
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
// Remove the point's keys after (dir > 0) or before (dir < 0) `frame`, or (0) all of them: the point
// then keeps where it was on `frame`, keyed there.
void clearKeys(json& point, double frame, int dir);
// Every frame that has a key on x, y or vis, in order.
std::vector<double> keyFrames(const json& point);

// Key the point's position (x and y) / its visibility at `frame`.
void keyPosition(json& point, double frame, double x, double y);
void keyVisibility(json& point, double frame, double vis);
// Track Scale: the point's rotation (degrees, counter-clockwise) and scale at `frame`.
void keyRotateScale(json& point, double frame, double rotate, double scale);

// Smooth: a Gaussian-weighted local fit (TrackMath smoothSeries) over the point's keys on frames
// [first, last], weighted by visibility; `keep` frames (the seed) keep their keys. x / y, and
// rotate / scale when the point has them.
void smoothPoint(json& point, double first, double last, double sigma, const std::vector<double>& keep);

// MatchMove / Stabilize: the full-resolution 3 x 3 (row-major) the node applies at `frame`, from
// its enabled points between params "reference_frame" and `frame`:
//   a point with Track Scale curves: its own motion, rotation and scale (the first such point);
//   else 2+ points: the least-squares translation, rotation and scale between them (by visibility);
//   else 1 point: its translation.
// MatchMove moves the image as the points move from the reference frame; Stabilize undoes it.
// False (identity) when Output is None or nothing has a position. par: the picture's pixel aspect
// (rotation and scale are the ones on the picture as shown).
bool outputMatrix(const json& params, double frame, double m[9], double defaultRef = 1, double par = 1);

// A new point "point N" (the first free N) keyed at (x, y) on `frame`, visible there.
json newPoint(const json& points, double frame, double x, double y);

// A new point following the average position of points `which`, on the frames they all have.
json averagePoint(const json& points, const std::vector<int>& which);

// The points as a Tracker's tracks (nodes/Track.h), for what the two nodes share (exports, Empties):
// a key on every frame between a point's first and last key, none where it's hidden. T is on, and
// with two or more enabled points R and S as well.
json toTracks(const json& params);
// The same for a motion with rotation and scale from a Track Scale point (as outputMatrix takes it):
// that point, and a second one held to it at a fixed distance. toTracks when there is no such point.
json motionTracks(const json& params, double par = 1);

// The Curve Editor's names for a point's curves: "x", "y", "visibility", "rotate", "scale".
inline std::string curveLabel(const std::string& key) { return key == "vis" ? "visibility" : key; }

// The node's info (the points at `frame`).
json nodeInfo(const json& params, double frame, double defaultRef = 1, double par = 1);

}  // namespace strata::aitrack
