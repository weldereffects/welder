// The AITracker's tracking job: a background thread that runs the point model (TAPNext++) frame by
// frame from the seed frame forwards, backwards or both ways, with progress and cancel. The results
// are collected for the main thread, which keys them into the node (TrackerOverlay.cpp drains them
// each UI frame), so the comp is only ever changed on the main thread.
//
// Frames come from a FrameSource: the editor's renders the node's input on its own Engine, takes it
// through the comp's OCIO display transform (renderModelFrame below: image models expect
// display-referred pixels, never scene-linear or log floats) and resamples it to the model's input.
//
// Backward tracking starts the model afresh on the seed frame and feeds it t, t-1, t-2, ...; Both Ways
// does forward then backward, each from the seed. When Hidden: the model keeps running through
// hidden frames either way (its recurrent state needs every frame); "Pause" keys only the visibility
// there (so the point's position holds where it was last seen), "Keep Tracking" keys the model's
// estimate too.
//
// Cuts and AI Guide (phase 4): each frame's model input is shrunk to a 32 x 32 grey thumbnail and
// compared with the last one (cutScore: pixel and histogram difference); over the job's threshold it
// counts as a hard cut. With AI Guide on and an AI Target, the target is found again on the cut frame
// with the text grounder (Florence-2), which is opened for that frame only and released before the
// point model carries on (it never stays loaded through the frame loop), and the point model starts
// afresh there from the found point. "Find Start + Cuts" also finds the target on the seed frame.
#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "OnnxBackend.h"
#include "Refine.h"
#include "TrackMath.h"
#include "models/FlorenceGrounder.h"
#include "models/TapNextTracker.h"

namespace strata {
class Engine;
class Node;
}

namespace strata::aitrack {

enum class Guide { Off, RecenterAtCuts, FindStartAndCuts };
Guide guideFrom(const std::string& knob);  // the "ai_guide" choice

struct TrackJob {
    std::vector<int> points;   // indices into the node's "points"
    std::vector<Vec2> seedPx;  // each point on the seed frame, keyframe space
    double seed = 1, first = 1, last = 1;  // the frame range is [first, last]
    int direction = 1;         // 1 forward, -1 backward, 0 both ways
    double W = 1920, H = 1080; // the format (full resolution)
    double par = 1;            // its pixel aspect: Track Scale measures on the picture as shown
    bool pauseWhenHidden = false;
    double hiddenBelow = 0.5;  // visibility under this counts as hidden
    std::string modelPath;
    onnx::Device device = onnx::Device::Auto;
    bool releaseAfter = true;  // close the model (free its VRAM) when the job ends
    // Neural Refine: polish each clearly seen point on the full-resolution frame (Refine.h)
    bool refine = false;
    // Track Scale: also track 4 satellites round each point (clusterRadius) and solve its rotation
    // and scale from them each frame, starting from the point's own on the seed frame
    bool trackScale = false;
    std::vector<double> seedRotate, seedScale;  // per point (empty: 0 / 1)
    // Cuts: flag a hard cut where cutScore between a frame and the one before reaches the threshold
    bool detectCuts = false;
    double cutThreshold = 0.35;
    // AI Guide: find `target` with the text grounder (on the seed frame with FindStartAndCuts, after
    // every cut with either). It steers the job's first point; the others are hidden after a cut.
    Guide guide = Guide::Off;
    std::string target;
    std::string grounderDir;  // the Florence-2 folder (FlorenceGrounder::open)
};

struct TrackSample {
    int point = 0;          // index into the node's "points"
    double frame = 0;
    double x = 0, y = 0;    // keyframe space
    double vis = 1;
    bool position = true;   // key x / y too (false: hidden and When Hidden = Pause: visibility only)
    bool refined = false;   // Neural Refine moved it (a confident full-resolution match)
    bool rotScale = false;  // rotate / scale solved (Track Scale): key them too
    double rotate = 0, scale = 1;
    bool found = false;     // placed by the AI Target (on the seed frame or after a cut)
};

// One frame from the FrameSource: the model's input, and (when asked) the plate's display-referred
// luma at full resolution for Neural Refine / the seed patches.
struct FrameData {
    bool wantLuma = false;     // (set by the worker)
    std::vector<float> rgb;    // S * S * 3, RGB in [-1, 1], top row first
    Plane luma;
    // (set by the worker) also the frame for the text grounder: extraSize^2 * 3, RGB in [0, 1],
    // top row first (the whole frame stretched to the square, as the model's input is)
    int extraSize = 0;
    std::vector<float> extra;
};

using FrameSource = std::function<bool(double frame, int S, FrameData& out, std::string* err)>;
// Makes the model (tests swap in a stand-in); the default opens TapNextTracker on job.modelPath.
using ModelFactory = std::function<std::unique_ptr<PointModel>(const TrackJob& job, std::string* err)>;
// Makes the text grounder for one frame (tests swap in a stand-in); the default opens
// FlorenceGrounder on job.grounderDir. The worker releases and drops it right after it answers.
using GrounderFactory = std::function<std::unique_ptr<TextGrounder>(const TrackJob& job, std::string* err)>;

// Cut detection: the model input (S * S * 3 in [-1, 1]) as a 32 x 32 grey thumbnail in [0, 1], and
// how different two thumbnails are, 0 (same) .. 1: the geometric mean of the mean pixel difference
// (x4, capped at 1) and the histogram difference (half the L1 of two 16-bin histograms). A camera
// move changes pixels but hardly the histogram; a fade changes the histogram slowly; a cut changes both.
std::vector<float> cutThumb(const std::vector<float>& rgb, int S);
double cutScore(const std::vector<float>& a, const std::vector<float>& b);

class TrackingWorker {
public:
    struct Status {
        bool running = false, finished = false, cancelled = false;
        int done = 0, total = 0;
        double frame = 0;
        std::string stage;   // "loading the model", "tracking forward" ...
        std::string error;   // why it stopped (finished with an error)
        std::string device;  // "CUDA" / "CPU"
        std::string note;
        double msPerFrame = 0;
        double msFetch = 0, msModel = 0, msRefine = 0;  // where a frame's time went (per frame): the picture, the model, Neural Refine
        int refined = 0, refineTried = 0;  // Neural Refine: points polished / looked at
        std::vector<double> cuts;          // frames flagged as hard cuts
        int found = 0, missed = 0;         // AI Target found / not found (seed frame and cuts)
        std::string grounding;             // the last AI Target answer (for the log)
        std::string grounderDevice;
    };

    TrackingWorker() = default;
    ~TrackingWorker();
    TrackingWorker(const TrackingWorker&) = delete;
    TrackingWorker& operator=(const TrackingWorker&) = delete;

    // Starts the job on its own thread (false with `err` when one is running or the job is empty).
    bool start(const TrackJob& job, FrameSource source, ModelFactory model = {}, std::string* err = nullptr);
    // (before start) the text grounder's maker; unset: FlorenceGrounder
    void setGrounderFactory(GrounderFactory g) { grounder_ = std::move(g); }
    void cancel();
    void join();
    bool running() const { return running_; }
    Status status() const;
    // The samples tracked since the last call (the caller keys them).
    std::vector<TrackSample> take();

private:
    void run(TrackJob job, FrameSource source, ModelFactory model, GrounderFactory grounder);
    GrounderFactory grounder_;
    std::thread thread_;
    std::atomic<bool> running_{false}, cancel_{false};
    mutable std::mutex m_;
    Status status_;
    std::vector<TrackSample> results_;
};

// Frames tracked, in order, for one direction from the seed (the seed itself first).
std::vector<double> framesFrom(double seed, double first, double last, int dir);

// The node's input on `frame` for the model: rendered (full resolution) on `e`, through `display`
// (the comp's OCIO display / view; null: as it is, clamped), area-averaged down to S x S, RGB in
// [-1, 1], top row first. Call with the comp locked against edits.
// With `luma`: the same display-referred pixels' Rec.709 luma at full resolution too. With `extra`
// (extraSize > 0): the frame at extraSize x extraSize in [0, 1] as well (the grounder's / detector's
// input). S = 0 skips the model's input.
bool renderModelFrame(Engine& e, Node* src, double frame, int S, const std::string& config, const std::string& working,
                      const std::string& display, const std::string& view, std::vector<float>& out, std::string* err,
                      Plane* luma = nullptr, int extraSize = 0, std::vector<float>* extra = nullptr);
// Area-average resample of an RGB image (w x h, rows bottom first, `stride` floats a pixel) to
// S x S, top row first, values mapped from [0, 1] to [-1, 1] (clamped).
void resampleToModel(const float* rgb, int w, int h, int stride, int S, std::vector<float>& out);
// The same, values left in [0, 1] (clamped).
void resampleUnit(const float* rgb, int w, int h, int stride, int S, std::vector<float>& out);

}  // namespace strata::aitrack
