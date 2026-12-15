// RT-DETR R18 object detection (see RtDetrDetector.h).
#include "RtDetrDetector.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>

#include "../../../core/Params.h"
#include "../../../ml/ML.h"

namespace strata::aitrack {

std::string rtDetrModelDir() {
    if (const char* e = std::getenv("WELDER_RTDETR_DIR"); e && *e) return e;
    return ml::modelLocation("rtdetr-r18");
}

std::unique_ptr<RtDetrDetector> RtDetrDetector::open(const std::string& dir, onnx::Device device, std::string* err) {
    if (dir.empty()) {
        if (err) *err = "RT-DETR isn't installed (download it in the ML panel's model list)";
        return nullptr;
    }
    std::unique_ptr<RtDetrDetector> d(new RtDetrDetector);
    d->path_ = findModelFile(dir, "model.onnx");
    if (d->path_.empty()) {
        if (err) *err = "RT-DETR: no model.onnx in " + dir;
        return nullptr;
    }
    // class names: config.json's id2label
    if (const std::string cj = findModelFile(dir, "config.json"); !cj.empty()) {
        try {
            std::ifstream f(ml::fsPath(cj), std::ios::binary);
            const json c = json::parse(f);
            if (c.contains("id2label"))
                for (auto it = c["id2label"].begin(); it != c["id2label"].end(); ++it) {
                    const int i = std::atoi(it.key().c_str());
                    if (i >= 0 && i < 1000) {
                        if ((int)d->labels_.size() <= i) d->labels_.resize(i + 1);
                        d->labels_[i] = it.value().get<std::string>();
                    }
                }
        } catch (const std::exception&) {
        }
    }
    d->s_ = onnx::Backend::instance().acquire(d->path_, device, err);
    if (!d->s_) return nullptr;
    d->device_ = d->s_->provider;
    return d;
}

void RtDetrDetector::release() {
    s_.reset();
    if (!path_.empty()) onnx::Backend::instance().release(path_);
}

std::vector<std::string> splitClasses(const std::string& s) {
    std::vector<std::string> v;
    std::string cur;
    auto push = [&] {
        const size_t a = cur.find_first_not_of(" \t"), b = cur.find_last_not_of(" \t");
        if (a != std::string::npos) {
            std::string t = cur.substr(a, b - a + 1);
            for (char& c : t) c = (char)std::tolower((unsigned char)c);
            v.push_back(t);
        }
        cur.clear();
    };
    for (char c : s) {
        if (c == ',' || c == ';') push();
        else cur += c;
    }
    push();
    return v;
}

namespace {
bool classWanted(const std::string& label, const std::vector<std::string>& want) {
    if (want.empty()) return true;
    std::string l = label;
    for (char& c : l) c = (char)std::tolower((unsigned char)c);
    for (const std::string& w : want) {
        if (w == l || w == l + "s" || w == l + "es") return true;
        if (l == "person" && (w == "people" || w == "persons")) return true;
    }
    return false;
}
}  // namespace

std::vector<Detection> decodeDetections(const float* logits, const float* boxes, int queries, int numClasses,
                                        const std::vector<std::string>& labels, const DetectOptions& o) {
    std::vector<Detection> out;
    for (int q = 0; q < queries; ++q) {
        int best = -1;
        float bl = -1e30f;
        for (int c = 0; c < numClasses; ++c) {
            const std::string& lab = c < (int)labels.size() && !labels[c].empty() ? labels[c] : std::to_string(c);
            if (!classWanted(lab, o.classes)) continue;
            const float v = logits[(size_t)q * numClasses + c];
            if (v > bl) bl = v, best = c;
        }
        if (best < 0) continue;
        const double score = 1.0 / (1.0 + std::exp(-(double)bl));
        if (score < o.minScore) continue;
        const float* b = boxes + (size_t)q * 4;
        Detection d;
        d.cls = best;
        d.label = best < (int)labels.size() && !labels[best].empty() ? labels[best] : std::to_string(best);
        d.score = score;
        d.box = {std::clamp(b[0] - b[2] / 2.0, 0.0, 1.0), std::clamp(b[1] - b[3] / 2.0, 0.0, 1.0),
                 std::clamp(b[0] + b[2] / 2.0, 0.0, 1.0), std::clamp(b[1] + b[3] / 2.0, 0.0, 1.0)};
        out.push_back(d);
    }
    std::sort(out.begin(), out.end(), [](const Detection& a, const Detection& b) { return a.score > b.score; });
    if ((int)out.size() > o.maxCount) out.resize(std::max(0, o.maxCount));
    return out;
}

bool RtDetrDetector::detect(const std::vector<float>& rgb, const DetectOptions& o, std::vector<Detection>& out, std::string* err) {
    out.clear();
    const int S = kSize;
    if (rgb.size() != (size_t)S * S * 3) {
        if (err) *err = "RT-DETR: the frame isn't 640 x 640";
        return false;
    }
    if (!s_) {
        s_ = onnx::Backend::instance().acquire(path_, onnx::Device::Auto, err);
        if (!s_) return false;
    }
    std::vector<float> px((size_t)3 * S * S);
    for (size_t p = 0; p < (size_t)S * S; ++p)
        for (int c = 0; c < 3; ++c) px[(size_t)c * S * S + p] = std::clamp(rgb[p * 3 + c], 0.0f, 1.0f);
    try {
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const int64_t shp[4] = {1, 3, S, S};
        Ort::Value in = Ort::Value::CreateTensor<float>(mem, px.data(), px.size(), shp, 4);
        const char* inName = "pixel_values";
        const char* outNames[2] = {"logits", "pred_boxes"};
        auto res = s_->session->Run(Ort::RunOptions{nullptr}, &inName, &in, 1, outNames, 2);
        const auto ls = res[0].GetTensorTypeAndShapeInfo().GetShape();
        if (ls.size() != 3) {
            if (err) *err = "RT-DETR: unexpected output shape";
            return false;
        }
        out = decodeDetections(res[0].GetTensorData<float>(), res[1].GetTensorData<float>(), (int)ls[1], (int)ls[2], labels_, o);
        return true;
    } catch (const std::exception& e) {
        if (err) *err = std::string("RT-DETR failed: ") + e.what();
        return false;
    }
}

}  // namespace strata::aitrack
