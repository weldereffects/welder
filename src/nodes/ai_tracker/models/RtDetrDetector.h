// RT-DETR R18 (Baidu / Peking University, Apache 2.0) object detection through ONNX Runtime: the
// AITracker's Auto-Detect Subjects places a point on each object it finds.
//
// The file is onnx-community/rtdetr_r18vd's ONNX export (models.json "rtdetr-r18": onnx/model.onnx
// and config.json for the COCO class names):
//   pixel_values [1, 3, 640, 640], RGB in [0, 1] (no mean / std), the frame stretched to the square
//   logits [1, 300, 80] (a sigmoid each: class scores), pred_boxes [1, 300, 4] (cx, cy, w, h, 0..1)
// No NMS is needed (the model gives one query per object); weaker duplicates fall under the score.
// VRAM: open() loads the session, release() frees it; the tracker holds it only for the one frame.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "../OnnxBackend.h"
#include "FlorenceGrounder.h"

namespace strata::aitrack {

struct Detection {
    int cls = -1;
    std::string label;
    double score = 0;
    NormBox box;
};

struct DetectOptions {
    double minScore = 0.5;
    int maxCount = 10;
    std::vector<std::string> classes;  // only these labels (empty: every class)
};

class RtDetrDetector {
public:
    static constexpr int kSize = 640;
    static std::unique_ptr<RtDetrDetector> open(const std::string& dir, onnx::Device device, std::string* err);
    ~RtDetrDetector() { release(); }
    // `rgb`: 640 * 640 * 3 floats in [0, 1], display-referred, top row first.
    bool detect(const std::vector<float>& rgb, const DetectOptions& o, std::vector<Detection>& out, std::string* err);
    void release();
    std::string device() const { return device_; }
    const std::vector<std::string>& labels() const { return labels_; }

private:
    std::string path_, device_;
    std::shared_ptr<onnx::Session> s_;
    std::vector<std::string> labels_;
};

// The model's outputs -> detections: per query the best class (sigmoid), kept over minScore and in
// `classes` (labels compared without case; plurals "people" / "cars" match too), best first, at most
// maxCount; the box converted to corners.
std::vector<Detection> decodeDetections(const float* logits, const float* boxes, int queries, int numClasses,
                                        const std::vector<std::string>& labels, const DetectOptions& o);
// "person, car" -> {"person", "car"} (trimmed, lower case).
std::vector<std::string> splitClasses(const std::string& s);
std::string rtDetrModelDir();

}  // namespace strata::aitrack
