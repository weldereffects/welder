// TAPNext++ (Google DeepMind's online point tracker, Apache 2.0) through ONNX Runtime, frame by frame.
//
// The model is recurrent: each frame it reads the frame, the query points and the state the last
// frame left (state_in), and gives the points' positions, their visibility and the next state
// (state_out). The state is two tensors (every layer's RG-LRU state and causal-conv history) of
// N = (S / 8)^2 + Q tokens: the frame's patches plus one per point. The seed frame (where the points
// were placed) starts from zeros with first_step = 1; tracking backwards just feeds the frames in
// reverse order from the seed.
//
// The ONNX file is made by ml/strata_ml/tasks/tapnext_export.py (Google ships the model as a PyTorch
// checkpoint only). Its contract ("welder-tapnext-step-1" in the file's metadata):
//   inputs   frame [1, S, S, 3] float, RGB in [-1, 1], display-referred, top row first
//            query_points [1, Q, 3] float (t, y, x): t = seed step - this step; y / x in model space
//            first_step [1] float; lru_state_in [L, N, C]; conv_state_in [L, N, K, C]
//   outputs  tracks [1, Q, 2] (x, y) model space; visible_logits [1, Q];
//            lru_state_out [L, N, C]; conv_state_out [L, N, K, C]
// with L = 12 layers, C = 768, K = 3 (read from the metadata). S is 256 (Fast) or 512 (High: the
// checkpoint fine-tuned at 512); model space is 256 x 256 either way (TrackMath.h).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "../OnnxBackend.h"
#include "../TrackMath.h"

namespace strata::aitrack {

// A frame-by-frame point model (TapNextTracker, or a stand-in in the tests).
class PointModel {
public:
    virtual ~PointModel() = default;
    virtual int inputSize() const = 0;  // S: frames are S x S
    // Start a sequence on the seed frame with these points (model space).
    virtual void reset(const std::vector<Vec2>& queries) = 0;
    // The next frame: S * S * 3 floats, RGB in [-1, 1], top row first. Positions in model space,
    // visibility 0..1. False (with `err`) when the model couldn't run.
    virtual bool step(const std::vector<float>& frame, std::vector<Vec2>& xy, std::vector<double>& vis, std::string* err) = 0;
    virtual std::string device() const = 0;  // where it runs ("CUDA", "CPU")
    virtual std::string note() const { return ""; }
};

class TapNextTracker : public PointModel {
public:
    static constexpr const char* kContract = "welder-tapnext-step-1";
    // Opens (or reuses) the model's session. Null with `err` when it can't.
    static std::unique_ptr<TapNextTracker> open(const std::string& path, onnx::Device device, std::string* err);

    int inputSize() const override { return size_; }
    void reset(const std::vector<Vec2>& queries) override;
    bool step(const std::vector<float>& frame, std::vector<Vec2>& xy, std::vector<double>& vis, std::string* err) override;
    std::string device() const override { return session_ ? session_->provider : ""; }
    std::string note() const override { return session_ ? session_->note : ""; }
    // Bytes of state each frame carries (for the log).
    size_t stateBytes() const { return (lruA_.size() + convA_.size()) * sizeof(float); }

private:
    std::shared_ptr<onnx::Session> session_;
    int size_ = 256, layers_ = 12, width_ = 768, taps_ = 3;
    std::vector<Vec2> queries_;
    int stepIndex_ = 0;
    // the state, ping-ponged: A is fed in, B receives the next (then they swap)
    std::vector<float> lruA_, lruB_, convA_, convB_;
};

// Where the downloaded model for an input size is ("" when it isn't installed): the ML models
// folder's tapnextpp-256 / tapnextpp-512, or WELDER_TAPNEXT_DIR (a folder holding tapnextpp_<S>.onnx).
std::string tapNextModelPath(int size);
inline std::string tapNextModelId(int size) { return size >= 512 ? "tapnextpp-512" : "tapnextpp-256"; }

}  // namespace strata::aitrack
