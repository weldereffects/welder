// The AITracker's background tracking (see TrackingWorker.h).
#include "TrackingWorker.h"

#include <algorithm>
#include <chrono>
#include <cmath>

#include "../../color/Color.h"
#include "AITrackerNode.h"
#include "../../core/Engine.h"
#include "../../core/Node.h"

namespace strata::aitrack {

namespace {

// One axis of the resampler: for each of the n outputs, the source samples and their weights.
// Shrinking: the source cells the output cell covers (area average). Enlarging: linear.
struct Tap {
    int i;
    float w;
};
std::vector<std::vector<Tap>> axisTaps(int src, int n) {
    std::vector<std::vector<Tap>> v((size_t)n);
    const double scale = (double)src / n;
    for (int o = 0; o < n; ++o) {
        auto& t = v[(size_t)o];
        if (scale >= 1) {
            const double a = o * scale, b = (o + 1) * scale;
            for (int i = (int)std::floor(a); i < (int)std::ceil(b) && i < src; ++i) {
                const double w = std::min(b, i + 1.0) - std::max(a, (double)i);
                if (w > 0) t.push_back({i, (float)(w / scale)});
            }
        } else {
            const double c = (o + 0.5) * scale - 0.5, fl = std::floor(c);
            if (fl < 0 || fl >= src - 1) {  // past the first / last centre: the edge pixel
                t.push_back({fl < 0 ? 0 : src - 1, 1.0f});
            } else {
                const float f = (float)(c - fl);
                t.push_back({(int)fl, 1 - f});
                t.push_back({(int)fl + 1, f});
            }
        }
    }
    return v;
}

}  // namespace

void resampleToModel(const float* rgb, int w, int h, int stride, int S, std::vector<float>& out) {
    out.assign((size_t)S * S * 3, -1.0f);
    if (!rgb || w <= 0 || h <= 0 || S <= 0) return;
    const auto tx = axisTaps(w, S), ty = axisTaps(h, S);
    std::vector<float> rows((size_t)h * S * 3, 0.0f);  // horizontal pass: h rows of S pixels
    for (int y = 0; y < h; ++y)
        for (int o = 0; o < S; ++o) {
            float r = 0, g = 0, b = 0;
            for (auto& t : tx[(size_t)o]) {
                const float* p = rgb + ((size_t)y * w + t.i) * stride;
                r += t.w * p[0], g += t.w * p[1], b += t.w * p[2];
            }
            float* d = &rows[((size_t)y * S + o) * 3];
            d[0] = r, d[1] = g, d[2] = b;
        }
    for (int j = 0; j < S; ++j) {  // vertical pass; output row j counts from the top, the source's rows from the bottom
        const auto& taps = ty[(size_t)j];
        for (int o = 0; o < S; ++o) {
            float acc[3] = {0, 0, 0};
            for (auto& t : taps) {
                const float* s = &rows[((size_t)(h - 1 - t.i) * S + o) * 3];
                acc[0] += t.w * s[0], acc[1] += t.w * s[1], acc[2] += t.w * s[2];
            }
            float* d = &out[((size_t)j * S + o) * 3];
            for (int c = 0; c < 3; ++c) d[c] = std::clamp(acc[c], 0.0f, 1.0f) * 2.0f - 1.0f;
        }
    }
}

bool renderModelFrame(Engine& e, Node* src, double frame, int S, const std::string& config, const std::string& working,
                      const std::string& display, const std::string& view, std::vector<float>& out, std::string* err,
                      Plane* luma) {
    if (!src) {
        if (err) *err = "nothing connected to the AITracker's input";
        return false;
    }
    try {
        e.clearMemo();
        e.setScale(1.0);
        const Format f = src->format(e, frame);
        ImagePtr im = e.renderRegion(src, frame, f.box());
        if (!im || im->bounds.empty()) {
            if (err) *err = "the input rendered nothing on frame " + std::to_string((int)frame);
            return false;
        }
        const int w = im->bounds.width(), h = im->bounds.height(), n = im->nch();
        const int cr = im->ch("R"), cg = im->ch("G"), cb = im->ch("B");
        std::vector<float> rgb((size_t)w * h * 3, 0.0f);
        for (size_t p = 0; p < (size_t)w * h; ++p) {
            const float* s = im->data.data() + p * n;
            rgb[p * 3 + 0] = cr >= 0 ? s[cr] : 0.0f;
            rgb[p * 3 + 1] = cg >= 0 ? s[cg] : (cr >= 0 ? s[cr] : 0.0f);
            rgb[p * 3 + 2] = cb >= 0 ? s[cb] : (cr >= 0 ? s[cr] : 0.0f);
        }
        // scene-linear / log -> what the viewer shows (display-referred, 0..1)
        bool shown = false;
        if (!display.empty()) {
            std::string terr;
            color::TransformPtr t = color::display(config, working, display, view, false, &terr);
            if (!t) t = color::convert(config, working, color::kSrgbTexture, &terr);
            if (t) {
                if (!t->identity) t->apply(rgb.data(), (long)w * h, 3);
                shown = true;
            }
        }
        if (!shown)  // no OCIO here: treat the working space as linear sRGB and encode it for display
            for (float& v : rgb) {
                const float c = std::max(v, 0.0f);
                v = c <= 0.0031308f ? 12.92f * c : 1.055f * std::pow(c, 1 / 2.4f) - 0.055f;
            }
        // the image's own box inside the format: pixels outside it are black
        const Box fb = f.box();
        auto makeLuma = [&](const float* px, int pw, int ph) {
            if (!luma) return;
            luma->w = pw, luma->h = ph;
            luma->v.resize((size_t)pw * ph);
            for (size_t p = 0; p < luma->v.size(); ++p) {
                const float* c = px + p * 3;
                luma->v[p] = std::clamp(0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2], 0.0f, 1.0f);
            }
        };
        if (im->bounds.x1 == fb.x1 && im->bounds.y1 == fb.y1 && w == fb.width() && h == fb.height()) {
            resampleToModel(rgb.data(), w, h, 3, S, out);
            makeLuma(rgb.data(), w, h);
        } else {
            std::vector<float> full((size_t)fb.width() * fb.height() * 3, 0.0f);
            for (int y = std::max(fb.y1, im->bounds.y1); y < std::min(fb.y2, im->bounds.y2); ++y)
                for (int x = std::max(fb.x1, im->bounds.x1); x < std::min(fb.x2, im->bounds.x2); ++x)
                    for (int c = 0; c < 3; ++c)
                        full[((size_t)(y - fb.y1) * fb.width() + (x - fb.x1)) * 3 + c] = rgb[((size_t)(y - im->bounds.y1) * w + (x - im->bounds.x1)) * 3 + c];
            resampleToModel(full.data(), fb.width(), fb.height(), 3, S, out);
            makeLuma(full.data(), fb.width(), fb.height());
        }
        return true;
    } catch (const std::exception& ex) {
        if (err) *err = std::string("the input failed to render: ") + ex.what();
        return false;
    }
}

std::vector<double> framesFrom(double seed, double first, double last, int dir) {
    std::vector<double> v;
    if (dir >= 0)
        for (double f = seed; f <= last + 1e-6; f += 1) v.push_back(f);
    else
        for (double f = seed; f >= first - 1e-6; f -= 1) v.push_back(f);
    return v;
}

TrackingWorker::~TrackingWorker() {
    cancel();
    join();
}

void TrackingWorker::cancel() { cancel_ = true; }

void TrackingWorker::join() {
    if (thread_.joinable()) thread_.join();
}

TrackingWorker::Status TrackingWorker::status() const {
    std::lock_guard<std::mutex> l(m_);
    return status_;
}

std::vector<TrackSample> TrackingWorker::take() {
    std::lock_guard<std::mutex> l(m_);
    std::vector<TrackSample> v;
    v.swap(results_);
    return v;
}

bool TrackingWorker::start(const TrackJob& job, FrameSource source, ModelFactory model, std::string* err) {
    if (running_) {
        if (err) *err = "a tracking job is running";
        return false;
    }
    if (job.points.empty() || job.points.size() != job.seedPx.size()) {
        if (err) *err = "no points to track";
        return false;
    }
    join();
    int total = 0;
    if (job.direction >= 0) total += (int)framesFrom(job.seed, job.first, job.last, 1).size() - 1;
    if (job.direction <= 0) total += (int)framesFrom(job.seed, job.first, job.last, -1).size() - 1;
    if (total <= 0) {
        if (err) *err = "already at the end of the frame range";
        return false;
    }
    {
        std::lock_guard<std::mutex> l(m_);
        status_ = Status();
        status_.running = true;
        status_.total = total;
        status_.frame = job.seed;
        status_.stage = "loading the model";
        results_.clear();
    }
    cancel_ = false;
    running_ = true;
    thread_ = std::thread([this, job, source, model] { run(job, source, model); });
    return true;
}

void TrackingWorker::run(TrackJob job, FrameSource source, ModelFactory makeModel) {
    auto finish = [&](const std::string& error) {
        std::lock_guard<std::mutex> l(m_);
        status_.running = false;
        status_.finished = true;
        status_.cancelled = cancel_;
        status_.error = error;
        status_.stage = error.empty() ? (cancel_ ? "stopped" : "done") : "failed";
    };
    std::string err;
    std::unique_ptr<PointModel> model;
    try {
        if (makeModel) model = makeModel(job, &err);
        else if (auto t = TapNextTracker::open(job.modelPath, job.device, &err)) model = std::move(t);
    } catch (const std::exception& e) {
        err = e.what();
    }
    if (!model) {
        finish(err.empty() ? "the model didn't load" : err);
        running_ = false;
        return;
    }
    {
        std::lock_guard<std::mutex> l(m_);
        status_.device = model->device();
        status_.note = model->note();
    }
    const int S = model->inputSize();
    // the queries: each point, then (Track Scale) its 4 satellites
    const size_t np = job.points.size();
    const int per = job.trackScale ? 5 : 1;
    const double cr = clusterRadius(job.W, job.H);
    std::vector<Vec2> seedPos;  // every query on the seed frame, keyframe space
    for (const Vec2& p : job.seedPx) {
        seedPos.push_back(p);
        if (job.trackScale)
            for (const Vec2& q : clusterAround(p, cr)) seedPos.push_back(q);
    }
    std::vector<Vec2> queries;
    for (const Vec2& p : seedPos) queries.push_back(pixelToModel(p, job.W, job.H));
    // Neural Refine: the seed frame's plate and its patches
    RefineOptions ro;
    ro.patch = std::clamp((int)std::lround(std::max(job.W, job.H) / 80.0), 12, 32);
    ro.search = refineSearch(S, job.W, job.H);
    Plane seedPlane;
    std::vector<std::vector<float>> seedPatches;
    auto seedRot = [&](size_t i) { return i < job.seedRotate.size() ? job.seedRotate[i] : 0.0; };
    auto seedScl = [&](size_t i) { return i < job.seedScale.size() && job.seedScale[i] > 0 ? job.seedScale[i] : 1.0; };

    std::vector<int> dirs;
    if (job.direction >= 0) dirs.push_back(1);
    if (job.direction <= 0) dirs.push_back(-1);
    std::string error;
    FrameData frame;
    frame.wantLuma = job.refine;
    std::vector<Vec2> xy;
    std::vector<double> vis;
    double msTotal = 0;
    int msCount = 0, refined = 0, tried = 0;
    for (int dir : dirs) {
        if (cancel_ || !error.empty()) break;
        model->reset(queries);
        {
            std::lock_guard<std::mutex> l(m_);
            status_.stage = dir > 0 ? "tracking forward" : "tracking backward";
        }
        const std::vector<double> frames = framesFrom(job.seed, job.first, job.last, dir);
        for (size_t k = 0; k < frames.size(); ++k) {
            if (cancel_) break;
            const double f = frames[k];
            const auto t0 = std::chrono::steady_clock::now();
            frame.luma = Plane();
            if (!source(f, S, frame, &err) || !model->step(frame.rgb, xy, vis, &err)) {
                error = err.empty() ? "tracking failed on frame " + std::to_string((int)f) : err;
                break;
            }
            if (xy.size() < seedPos.size() || vis.size() < seedPos.size()) {
                error = "the model gave " + std::to_string(xy.size()) + " points for " + std::to_string(seedPos.size());
                break;
            }
            if (k == 0) {  // the seed frame: the points are where they were placed (their keys stay)
                if (job.refine && seedPatches.empty() && !frame.luma.empty()) {
                    seedPlane = std::move(frame.luma);
                    for (const Vec2& p : seedPos) seedPatches.push_back(seedPatch(seedPlane, p, ro.patch));
                }
                continue;
            }
            // every query in keyframe space
            std::vector<Vec2> pos(seedPos.size());
            std::vector<double> w(seedPos.size());
            for (size_t q = 0; q < seedPos.size(); ++q) {
                pos[q] = modelToPixel(xy[q], job.W, job.H);
                w[q] = vis[q] >= job.hiddenBelow ? vis[q] : 0.0;
            }
            std::vector<bool> polished(seedPos.size(), false);
            auto solve = [&](size_t i, Sim2& sim) {
                std::vector<Vec2> a(seedPos.begin() + i * per, seedPos.begin() + (i + 1) * per);
                std::vector<Vec2> b(pos.begin() + i * per, pos.begin() + (i + 1) * per);
                std::vector<double> ww(w.begin() + i * per, w.begin() + (i + 1) * per);
                return solveSimilarity(a, b, ww, true, sim);
            };
            if (job.refine && !seedPatches.empty() && !frame.luma.empty()) {
                for (size_t i = 0; i < np; ++i) {
                    Sim2 sim;
                    const bool rs = job.trackScale && solve(i, sim);
                    for (int c = 0; c < per; ++c) {
                        const size_t q = i * per + c;
                        if (vis[q] < kVisAmber) continue;  // only where the point is clearly seen
                        ++tried;
                        const std::vector<float> tmpl = rs ? seedPatch(seedPlane, seedPos[q], ro.patch, sim.rotateDeg(), sim.scale())
                                                           : seedPatches[q];
                        const RefineResult r = refinePoint(tmpl, frame.luma, pos[q], ro);
                        if (r.ok) pos[q] = r.pos, polished[q] = true, ++refined;
                    }
                }
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            msTotal += ms, ++msCount;
            std::vector<TrackSample> out;
            for (size_t i = 0; i < np; ++i) {
                const size_t q = i * per;
                TrackSample s;
                s.point = job.points[i];
                s.frame = f;
                s.x = pos[q].x, s.y = pos[q].y;
                s.vis = vis[q];
                s.position = !(job.pauseWhenHidden && vis[q] < job.hiddenBelow);
                s.refined = polished[q];
                Sim2 sim;
                if (job.trackScale && solve(i, sim)) {
                    s.rotScale = s.position;
                    s.rotate = seedRot(i) + sim.rotateDeg();
                    s.scale = seedScl(i) * sim.scale();
                }
                out.push_back(s);
            }
            std::lock_guard<std::mutex> l(m_);
            results_.insert(results_.end(), out.begin(), out.end());
            status_.done += 1;
            status_.frame = f;
            status_.msPerFrame = msTotal / std::max(1, msCount);
            status_.refined = refined, status_.refineTried = tried;
        }
    }
    model.reset();
    if (job.releaseAfter && !job.modelPath.empty()) onnx::Backend::instance().release(job.modelPath);
    finish(error);
    running_ = false;
}

}  // namespace strata::aitrack
