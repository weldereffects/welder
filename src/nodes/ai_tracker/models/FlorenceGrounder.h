// Florence-2 (Microsoft, MIT) phrase grounding through ONNX Runtime: "her nose" on a frame -> the
// box round it. The AITracker's AI Target / AI Guide use it to place the point on the start frame
// and to find it again after a hard cut.
//
// The files are onnx-community/Florence-2-base-ft's ONNX export (models.json "florence2-base-ft",
// downloaded by the ML panel): vision_encoder.onnx, embed_tokens.onnx, encoder_model.onnx,
// decoder_model.onnx and tokenizer.json. The task is <CAPTION_TO_PHRASE_GROUNDING>, whose prompt
// is "Locate the phrases in the caption: <phrase>":
//   image 768 x 768 RGB, CLIP-normalized -> vision_encoder -> 577 image tokens
//   [image tokens, embedded prompt] -> encoder -> decoder, greedy, from </s> <s> until </s>
//   the answer: "<phrase><loc_x1><loc_y1><loc_x2><loc_y2>...", each loc a bin of 1000 across the
//   frame (x from the left, y from the top).
//
// VRAM: open() loads the four sessions; release() closes them. The tracker opens it only for the
// frames that need it (the start frame, a cut) and releases it before the point model carries on.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "../OnnxBackend.h"
#include "../TrackMath.h"
#include "BpeTokenizer.h"

namespace strata::aitrack {

// A box in normalized image space ((0, 0) top-left, (1, 1) bottom-right).
struct NormBox {
    double x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    Vec2 center() const { return {(x1 + x2) / 2, (y1 + y2) / 2}; }
    double area() const { return std::max(0.0, x2 - x1) * std::max(0.0, y2 - y1); }
};

struct Grounding {
    std::string phrase;  // the phrase the model wrote before the box
    NormBox box;
};

// A text grounder (FlorenceGrounder, or a stand-in in the tests).
class TextGrounder {
public:
    virtual ~TextGrounder() = default;
    virtual int inputSize() const = 0;  // the square the frame is given at
    // Boxes for `phrase` on `rgb` (S * S * 3 floats in [0, 1], display-referred, top row first).
    virtual bool ground(const std::vector<float>& rgb, const std::string& phrase, std::vector<Grounding>& out, std::string* err) = 0;
    virtual void release() {}  // free its sessions (VRAM)
    virtual std::string device() const { return ""; }
};

class FlorenceGrounder : public TextGrounder {
public:
    static constexpr int kSize = 768;
    // `dir`: the model's folder (the files are found by name in it or below it).
    static std::unique_ptr<FlorenceGrounder> open(const std::string& dir, onnx::Device device, std::string* err);
    ~FlorenceGrounder() override { release(); }
    int inputSize() const override { return kSize; }
    bool ground(const std::vector<float>& rgb, const std::string& phrase, std::vector<Grounding>& out, std::string* err) override;
    void release() override;
    std::string device() const override { return device_; }
    // The model's answer as text (for the log), from the last ground().
    const std::string& lastAnswer() const { return answer_; }
    int maxTokens = 64;

private:
    std::string paths_[4];  // vision, embed, encoder, decoder
    std::shared_ptr<onnx::Session> s_[4];
    BpeTokenizer tok_;
    onnx::Device dev_ = onnx::Device::Auto;
    std::string device_, answer_;
    bool reopen(std::string* err);
};

// The grounding answer's tokens -> phrases and boxes (the loc tokens are `locFirst` ..
// `locFirst` + 999). Text between boxes names the next box; a phrase with several boxes repeats.
std::vector<Grounding> parseGrounding(const std::vector<long long>& ids, long long locFirst, const BpeTokenizer& tok);
// Which grounding the tracker follows: the first box (the model writes the best match first).
bool pickGrounding(const std::vector<Grounding>& g, NormBox& box);

// The folder holding a model's files: WELDER_<ENV> when set, else the ML panel's install.
std::string florenceModelDir();
// A file found by name in `dir` or any folder under it ("" when none).
std::string findModelFile(const std::string& dir, const std::string& name);

}  // namespace strata::aitrack
