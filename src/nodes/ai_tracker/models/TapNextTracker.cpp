// TAPNext++ through ONNX Runtime (see TapNextTracker.h).
#include "TapNextTracker.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>

#include "../../../ml/ML.h"

namespace strata::aitrack {

namespace {
int metaInt(const onnx::Session& s, const char* key, int def) {
    const std::string v = s.metadata(key);
    if (v.empty()) return def;
    try {
        return std::stoi(v);
    } catch (...) {
        return def;
    }
}
bool has(const std::vector<std::string>& v, const char* name) { return std::find(v.begin(), v.end(), name) != v.end(); }
}  // namespace

std::string tapNextModelPath(int size) {
    const std::string file = size >= 512 ? "tapnextpp_512.onnx" : "tapnextpp_256.onnx";
    std::error_code ec;
    if (const char* d = std::getenv("WELDER_TAPNEXT_DIR"); d && *d) {
        const auto p = ml::fsPath(d) / file;
        if (std::filesystem::is_regular_file(p, ec)) return ml::pathString(p);
    }
    const std::string dir = ml::modelLocation(tapNextModelId(size));
    if (dir.empty()) return "";
    const auto p = ml::fsPath(dir) / file;
    return std::filesystem::is_regular_file(p, ec) ? ml::pathString(p) : "";
}

std::unique_ptr<TapNextTracker> TapNextTracker::open(const std::string& path, onnx::Device device, std::string* err) {
    auto s = onnx::Backend::instance().acquire(path, device, err);
    if (!s) return nullptr;
    for (const char* n : {"frame", "query_points", "first_step", "lru_state_in", "conv_state_in"})
        if (!has(s->inputs, n)) {
            if (err) *err = path + " isn't a Welder TAPNext model (no input '" + n + "'): download it again from the ML section";
            return nullptr;
        }
    for (const char* n : {"tracks", "visible_logits", "lru_state_out", "conv_state_out"})
        if (!has(s->outputs, n)) {
            if (err) *err = path + " isn't a Welder TAPNext model (no output '" + n + "')";
            return nullptr;
        }
    if (s->metadata("contract") != kContract) {
        if (err) *err = path + " was made for another version of Welder (contract '" + s->metadata("contract") + "'): download it again";
        return nullptr;
    }
    auto t = std::unique_ptr<TapNextTracker>(new TapNextTracker());
    t->session_ = s;
    t->size_ = metaInt(*s, "input_size", 256);
    t->layers_ = metaInt(*s, "layers", 12);
    t->width_ = metaInt(*s, "width", 768);
    t->taps_ = metaInt(*s, "conv_taps", 3);
    return t;
}

void TapNextTracker::reset(const std::vector<Vec2>& queries) {
    queries_ = queries;
    stepIndex_ = 0;
    const size_t n = (size_t)(size_ / 8) * (size_ / 8) + queries.size();
    const size_t lru = (size_t)layers_ * n * width_, conv = lru * taps_;
    lruA_.assign(lru, 0.0f);
    lruB_.assign(lru, 0.0f);
    convA_.assign(conv, 0.0f);
    convB_.assign(conv, 0.0f);
}

bool TapNextTracker::step(const std::vector<float>& frame, std::vector<Vec2>& xy, std::vector<double>& vis, std::string* err) {
    const int64_t S = size_, Q = (int64_t)queries_.size();
    if (!session_ || Q == 0) {
        if (err) *err = "no points to track";
        return false;
    }
    if ((int64_t)frame.size() != S * S * 3) {
        if (err) *err = "the frame isn't " + std::to_string(S) + " x " + std::to_string(S);
        return false;
    }
    const int64_t N = (S / 8) * (S / 8) + Q;
    std::vector<float> q((size_t)Q * 3);
    for (int64_t i = 0; i < Q; ++i) {
        q[i * 3 + 0] = (float)-stepIndex_;  // the points were placed this many frames ago
        q[i * 3 + 1] = (float)queries_[i].y;
        q[i * 3 + 2] = (float)queries_[i].x;
    }
    float first = stepIndex_ == 0 ? 1.0f : 0.0f;
    std::vector<float> tracks((size_t)Q * 2), logits((size_t)Q);
    try {
        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const std::array<int64_t, 4> fShape{1, S, S, 3};
        const std::array<int64_t, 3> qShape{1, Q, 3}, lShape{layers_, N, width_};
        const std::array<int64_t, 1> oneShape{1};
        const std::array<int64_t, 4> cShape{layers_, N, taps_, width_};
        const std::array<int64_t, 3> tShape{1, Q, 2};
        const std::array<int64_t, 2> vShape{1, Q};
        auto f = Ort::Value::CreateTensor<float>(mem, const_cast<float*>(frame.data()), frame.size(), fShape.data(), fShape.size());
        auto qv = Ort::Value::CreateTensor<float>(mem, q.data(), q.size(), qShape.data(), qShape.size());
        auto fs = Ort::Value::CreateTensor<float>(mem, &first, 1, oneShape.data(), oneShape.size());
        auto li = Ort::Value::CreateTensor<float>(mem, lruA_.data(), lruA_.size(), lShape.data(), lShape.size());
        auto ci = Ort::Value::CreateTensor<float>(mem, convA_.data(), convA_.size(), cShape.data(), cShape.size());
        auto to = Ort::Value::CreateTensor<float>(mem, tracks.data(), tracks.size(), tShape.data(), tShape.size());
        auto vo = Ort::Value::CreateTensor<float>(mem, logits.data(), logits.size(), vShape.data(), vShape.size());
        auto lo = Ort::Value::CreateTensor<float>(mem, lruB_.data(), lruB_.size(), lShape.data(), lShape.size());
        auto co = Ort::Value::CreateTensor<float>(mem, convB_.data(), convB_.size(), cShape.data(), cShape.size());
        const char* inNames[] = {"frame", "query_points", "first_step", "lru_state_in", "conv_state_in"};
        const char* outNames[] = {"tracks", "visible_logits", "lru_state_out", "conv_state_out"};
        Ort::Value ins[] = {std::move(f), std::move(qv), std::move(fs), std::move(li), std::move(ci)};
        Ort::Value outs[] = {std::move(to), std::move(vo), std::move(lo), std::move(co)};
        session_->session->Run(Ort::RunOptions{nullptr}, inNames, ins, 5, outNames, outs, 4);
    } catch (const std::exception& e) {
        if (err) *err = std::string("TAPNext++ failed: ") + e.what();
        return false;
    }
    std::swap(lruA_, lruB_);
    std::swap(convA_, convB_);
    ++stepIndex_;
    xy.resize((size_t)Q);
    vis.resize((size_t)Q);
    for (int64_t i = 0; i < Q; ++i) {
        xy[i] = {tracks[i * 2], tracks[i * 2 + 1]};
        vis[i] = visibilityFromLogit(logits[i]);
    }
    return true;
}

}  // namespace strata::aitrack
