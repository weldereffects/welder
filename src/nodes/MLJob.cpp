#include "MLJob.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <future>
#include <stdexcept>

#include "../color/Color.h"
#include "../core/Comp.h"
#include "../core/NetPath.h"
#include "../ml/ML.h"
#include "CameraTrackerNode.h"

namespace strata::mlnodes {

namespace {

std::string hex(uint64_t h) {
    char b[24];
    std::snprintf(b, sizeof(b), "%016llx", (unsigned long long)h);
    return b;
}

}  // namespace

void setJobSlot(Node* n, const std::string& slot, const char* field, const std::string& key) {
    json& m = n->params.data["ml"];
    if (!m.is_object()) m = json::object();
    if (!m.contains(slot) || !m[slot].is_object()) m[slot] = json::object();
    m[slot][field] = key;
}

JobPlan planJob(Comp& comp, MLNode& n, const std::string& slot, Engine& e) {
    JobPlan plan;
    JobSpec& spec = plan.spec;
    std::vector<int>& frames = plan.frames;
    json& cameras = plan.cameras;
    std::vector<float>& points = plan.points;
    e.clearMemo();
    e.setScale(1.0);
    spec = n.spec(slot, e);
    if (!spec.error.empty()) throw std::runtime_error(spec.error);
    std::string missing = n.models(spec);
    if (!missing.empty()) throw std::runtime_error("download the models first (" + missing + ")");
    for (int f = spec.first; f <= spec.last; ++f) frames.push_back(f);
    if (frames.empty()) throw std::runtime_error("empty frame range");
    if (frames.size() > 5000) throw std::runtime_error("the frame range is too long");
    const Format plate = n.input(0) ? n.input(0)->format(e, frames[0]) : comp.format;
    uint64_t h = hashString(spec.task + "|" + spec.params.dump());
    for (auto& in : spec.inputs) {
        Node* src = n.input(in.index);
        if (!src) {
            if (in.required) throw std::runtime_error("connect the " + in.name + " input");
            continue;
        }
        h = hashString(in.name, h);
        if (in.maxSize > 0) h = hashCombine(h, (uint64_t)in.maxSize);
        if (in.frame) h = hashCombine(h, e.hash(src, *in.frame));
        else if (!in.frames.empty())
            for (int f : in.frames) h = hashCombine(h, e.hash(src, f));
        else
            for (int f : frames) h = hashCombine(h, e.hash(src, f));
    }
    std::erase_if(spec.inputs, [&](const InputSpec& in) { return !n.input(in.index); });  // (nothing to write for them)
    if (spec.cameraInput != -1) {
        Node* cn = spec.cameraInput == -2 ? static_cast<Node*>(&n) : n.input(spec.cameraInput);
        for (int f : frames) {
            auto c = cam3d::cameraAt(cn, f);
            if (!c) {
                if (spec.camerasRequired)
                    throw std::runtime_error("no camera at frame " + std::to_string(f) +
                                             " (solve the CameraTracker, or check the cam input)");
                continue;
            }
            cameras.push_back(cameraJson(*c, f, plate.width, plate.height));
        }
        if (spec.pointsFromCamera && cn && cn->type == "CameraTracker")
            if (auto sol = camtracker::solutionOf(cn))
                for (auto& p : sol->points)
                    points.insert(points.end(), {(float)p.X.x, (float)p.X.y, (float)p.X.z, -1.f, -1.f, -1.f});
        h = hashString(cameras.dump(), h);
        h = hashCombine(h, points.size());
    }
    plan.key = spec.task + "-" + hex(h);
    return plan;
}

void writeJob(const JobPlan& plan, const std::string& name, Engine& e, const WithComp& withComp, const WriteProgress& progress,
              const std::string& framesDir) {
    const JobSpec& spec = plan.spec;
    const std::vector<int>& frames = plan.frames;
    const json& cameras = plan.cameras;
    const std::vector<float>& points = plan.points;
    const std::string& key = plan.key;
    ml::removeJob(key);
    std::string dir = ml::jobDir(key);
    std::error_code ec;
    std::filesystem::create_directories(ml::fsPath(dir + "/in"), ec);
    if (ec) throw std::runtime_error("can't create " + dir + ": " + ec.message());
    const std::string inDir = framesDir.empty() ? dir + "/in" : framesDir;
    std::string inPattern = framesDir.empty() ? "in" : "";  // as the worker gets it: a %-pattern, in the job's folder or a full path
    for (char c : framesDir) inPattern += c == '%' ? std::string("%%") : std::string(1, c);
    // Frames are written while the next one renders (a few at most: memory)
    std::deque<std::pair<std::string, std::future<bool>>> writing;
    auto written = [&](size_t left) {
        while (writing.size() > left) {
            auto [path, ok] = std::move(writing.front());
            writing.pop_front();
            if (!ok.get()) throw std::runtime_error("can't write " + path + " (is the disk full?)");
        }
    };
    json inputs = json::object();
    int total = 0;
    for (auto& in : spec.inputs) total += in.frame ? 1 : !in.frames.empty() ? (int)in.frames.size() : (int)frames.size();
    int done = 0;
    for (auto& in : spec.inputs) {
        json fl = json::array();
        int W = 0, H = 0, plateW = 0, plateH = 0;
        bool connected = true;
        const std::vector<int> inFrames = in.frame ? std::vector<int>{*in.frame} : !in.frames.empty() ? in.frames : frames;
        for (int f : inFrames) {
            progress(done++, total, "writing " + in.name + " frame " + std::to_string(f));
            std::vector<float> buf;
            withComp([&](Comp* comp) {
                Node* n = comp ? comp->find(name) : nullptr;
                Node* src = n ? n->input(in.index) : nullptr;
                if (!src) {
                    connected = false;
                    return;
                }
                e.clearMemo();
                e.setScale(1.0);
                Box fb = src->format(e, f).box();
                ImagePtr im0 = e.renderRegion(src, f, fb);
                // the worker expects linear Rec.709 (sRGB primaries)
                auto im = std::make_shared<Image>(*im0);
                std::string cerr;
                if (auto t = color::convert(color::configOf(comp), color::workingOf(comp),
                                            color::kLinearRec709, &cerr))
                    color::apply(*t, *im, false);
                W = fb.width();
                H = fb.height();
                buf.assign((size_t)W * H * 4, 0.0f);
                const char* names[4] = {"R", "G", "B", "A"};
                int ci[4];
                for (int k = 0; k < 4; ++k) ci[k] = im->ch(names[k]);
                for (int y = 0; y < H; ++y) {
                    int sy = fb.y1 + (H - 1 - y);  // npy rows: top first
                    for (int x = 0; x < W; ++x) {
                        int sx = fb.x1 + x;
                        float* o = &buf[((size_t)y * W + x) * 4];
                        bool inside = im->bounds.contains(sx, sy);
                        for (int k = 0; k < 4; ++k)
                            o[k] = inside && ci[k] >= 0 ? im->at(sx, sy, ci[k]) : (k == 3 && ci[3] < 0 && in.name == "src" ? 1.0f : 0.0f);
                    }
                }
            });
            if (!connected) break;
            plateW = W, plateH = H;
            if (in.maxSize > 0 && std::max(W, H) > in.maxSize) {  // smaller: an area average
                const double sc = (double)in.maxSize / std::max(W, H);
                const int w2 = std::max(1, (int)std::lround(W * sc)), h2 = std::max(1, (int)std::lround(H * sc));
                std::vector<float> small((size_t)w2 * h2 * 4, 0.0f);
                for (int y = 0; y < h2; ++y) {
                    const int y0 = (int)((long long)y * H / h2), y1 = std::max(y0 + 1, (int)((long long)(y + 1) * H / h2));
                    for (int x = 0; x < w2; ++x) {
                        const int x0 = (int)((long long)x * W / w2), x1 = std::max(x0 + 1, (int)((long long)(x + 1) * W / w2));
                        double acc[4] = {0, 0, 0, 0};
                        for (int yy = y0; yy < y1; ++yy)
                            for (int xx = x0; xx < x1; ++xx) {
                                const float* q = &buf[((size_t)yy * W + xx) * 4];
                                for (int k = 0; k < 4; ++k) acc[k] += q[k];
                            }
                        const double nPix = (double)(y1 - y0) * (x1 - x0);
                        float* o = &small[((size_t)y * w2 + x) * 4];
                        for (int k = 0; k < 4; ++k) o[k] = (float)(acc[k] / nPix);
                    }
                }
                buf.swap(small);
                W = w2, H = h2;
            }
            const std::string path = inDir + "/" + in.name + "." + std::to_string(f) + ".npy";
            written(2);
            writing.emplace_back(path, std::async(std::launch::async, [path, W, H, b = std::move(buf)] { return ml::writeNpy(path, b.data(), W, H, 4, true); }));
            fl.push_back(f);
        }
        if (!connected) continue;
        inputs[in.name] = {{"frames", fl}, {"pattern", inPattern + "/" + in.name + ".%d.npy"}, {"width", W}, {"height", H},
                           {"plate_width", plateW}, {"plate_height", plateH}, {"channels", {"R", "G", "B", "A"}}};
    }
    written(0);
    if (!points.empty() && !ml::writeNpy2D(dir + "/in/points.npy", points.data(), (int)(points.size() / 6), 6))
        throw std::runtime_error("can't write the points");
    json job = {{"task", spec.task}, {"params", spec.params}, {"inputs", inputs}, {"strata", STRATA_VERSION}};
    if (!cameras.empty()) job["cameras"] = cameras;
    if (!ml::writeFile(dir + "/job.json", job.dump(1))) throw std::runtime_error("can't write job.json");
}

std::string inputScratch(const JobPlan& plan, const MLNode& n, Engine& e) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const char* set = std::getenv("STRATA_ML_SCRATCH");
    const fs::path root = set && *set ? ml::fsPath(set) : fs::temp_directory_path(ec);
    if (ec || root.empty() || !netpath::onNetwork(ml::jobsDir()) || netpath::onNetwork(ml::pathString(root))) return "";
    double bytes = 0;
    for (auto& in : plan.spec.inputs) {
        Node* src = n.input(in.index);
        if (!src || plan.frames.empty()) continue;
        const Format f = src->format(e, plan.frames[0]);
        const double count = in.frame ? 1 : !in.frames.empty() ? (double)in.frames.size() : (double)plan.frames.size();
        bytes += count * f.width * f.height * 8;
    }
    fs::create_directories(root, ec);
    const fs::space_info sp = fs::space(root, ec);
    if (ec || (double)sp.available < bytes * 1.1 + 2e9) return "";
    const fs::path dir = root / ("welder-" + plan.key + "-in");
    fs::remove_all(dir, ec);
    return fs::create_directories(dir, ec) && !ec ? ml::pathString(dir) : "";
}

}  // namespace strata::mlnodes
