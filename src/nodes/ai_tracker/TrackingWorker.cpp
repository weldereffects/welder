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

void resampleUnit(const float* rgb, int w, int h, int stride, int S, std::vector<float>& out) {
    resampleToModel(rgb, w, h, stride, S, out);
    for (float& v : out) v = (v + 1.0f) * 0.5f;
}

Guide guideFrom(const std::string& knob) {
    if (knob == "Re-center at Cuts") return Guide::RecenterAtCuts;
    if (knob == "Find Start + Cuts") return Guide::FindStartAndCuts;
    return Guide::Off;
}

std::vector<float> cutThumb(const std::vector<float>& rgb, int S) {
    constexpr int T = 32;
    std::vector<float> t;
    if (S <= 0 || rgb.size() < (size_t)S * S * 3) return t;
    t.assign((size_t)T * T, 0.0f);
    std::vector<int> count((size_t)T * T, 0);
    for (int y = 0; y < S; ++y)
        for (int x = 0; x < S; ++x) {
            const float* p = &rgb[((size_t)y * S + x) * 3];
            const float g = (0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2] + 1.0f) * 0.5f;
            const size_t c = (size_t)(y * T / S) * T + (size_t)(x * T / S);
            t[c] += g, ++count[c];
        }
    for (size_t i = 0; i < t.size(); ++i) t[i] = count[i] ? std::clamp(t[i] / count[i], 0.0f, 1.0f) : 0.0f;
    return t;
}

double cutScore(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || a.size() != b.size()) return 0;
    constexpr int B = 16;
    double diff = 0;
    double ha[B] = {}, hb[B] = {};
    for (size_t i = 0; i < a.size(); ++i) {
        diff += std::abs(a[i] - b[i]);
        ha[std::min(B - 1, (int)(a[i] * B))] += 1;
        hb[std::min(B - 1, (int)(b[i] * B))] += 1;
    }
    diff /= a.size();
    double hist = 0;
    for (int k = 0; k < B; ++k) hist += std::abs(ha[k] - hb[k]);
    hist /= 2.0 * a.size();
    return std::sqrt(std::min(1.0, diff * 4.0) * std::min(1.0, hist));
}

bool renderModelFrame(Engine& e, Node* src, double frame, int S, const std::string& config, const std::string& working,
                      const std::string& display, const std::string& view, std::vector<float>& out, std::string* err,
                      Plane* luma, int extraSize, std::vector<float>* extra) {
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
        auto resample = [&](const float* px, int pw, int ph) {
            if (S > 0) resampleToModel(px, pw, ph, 3, S, out);
            if (extra && extraSize > 0) resampleUnit(px, pw, ph, 3, extraSize, *extra);
        };
        if (im->bounds.x1 == fb.x1 && im->bounds.y1 == fb.y1 && w == fb.width() && h == fb.height()) {
            resample(rgb.data(), w, h);
            makeLuma(rgb.data(), w, h);
        } else {
            std::vector<float> full((size_t)fb.width() * fb.height() * 3, 0.0f);
            for (int y = std::max(fb.y1, im->bounds.y1); y < std::min(fb.y2, im->bounds.y2); ++y)
                for (int x = std::max(fb.x1, im->bounds.x1); x < std::min(fb.x2, im->bounds.x2); ++x)
                    for (int c = 0; c < 3; ++c)
                        full[((size_t)(y - fb.y1) * fb.width() + (x - fb.x1)) * 3 + c] = rgb[((size_t)(y - im->bounds.y1) * w + (x - im->bounds.x1)) * 3 + c];
            resample(full.data(), fb.width(), fb.height());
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
    GrounderFactory g = grounder_;
    thread_ = std::thread([this, job, source, model, g] { run(job, source, model, g); });
    return true;
}

void TrackingWorker::run(TrackJob job, FrameSource source, ModelFactory makeModel, GrounderFactory makeGrounder) {
    auto finish = [&](const std::string& error) {
        std::lock_guard<std::mutex> l(m_);
        status_.running = false;
        status_.finished = true;
        status_.cancelled = cancel_;
        status_.error = error;
        status_.stage = error.empty() ? (cancel_ ? "stopped" : "done") : "failed";
    };
    auto setStage = [&](const std::string& stage) {
        std::lock_guard<std::mutex> l(m_);
        status_.stage = stage;
    };
    const bool guided = job.guide != Guide::Off && !job.target.empty();
    // The AI Target on one frame: the grounder is opened for this frame only and released (its
    // sessions closed, so its VRAM is freed) before the point model carries on. False: not found
    // (`fatal` set when the grounder itself failed).
    auto findTarget = [&](double f, Vec2& at, std::string& fatal) -> bool {
        FrameData big;
        std::string e;
        std::unique_ptr<TextGrounder> g;
        try {
            if (makeGrounder) g = makeGrounder(job, &e);
            else if (auto fg = FlorenceGrounder::open(job.grounderDir, job.device, &e)) g = std::move(fg);
        } catch (const std::exception& ex) {
            e = ex.what();
        }
        if (!g) {
            fatal = "the AI Target model didn't load: " + (e.empty() ? std::string("unknown error") : e);
            return false;
        }
        big.extraSize = g->inputSize();
        big.wantLuma = false;
        std::vector<Grounding> got;
        bool ok = source(f, 0, big, &e) && big.extra.size() == (size_t)big.extraSize * big.extraSize * 3;
        if (!ok) fatal = e.empty() ? "frame " + std::to_string((int)f) + " didn't render for the AI Target" : e;
        else if (!g->ground(big.extra, job.target, got, &e)) fatal = e.empty() ? "the AI Target model failed" : e;
        const std::string dev = g->device();
        std::string answer;
        if (auto* fg = dynamic_cast<FlorenceGrounder*>(g.get())) answer = fg->lastAnswer();
        g->release();
        g.reset();
        NormBox box;
        const bool found = fatal.empty() && pickGrounding(got, box);
        if (found) at = {box.center().x * job.W, (1.0 - box.center().y) * job.H};  // top-first [0, 1] -> keyframe space
        std::lock_guard<std::mutex> l(m_);
        status_.grounderDevice = dev;
        status_.grounding = answer.empty() && !got.empty() ? got.front().phrase : answer;
        if (fatal.empty()) (found ? status_.found : status_.missed) += 1;
        return found;
    };

    std::string err;
    // Find Start: the target on the seed frame becomes the first point's seed (before the point
    // model loads, so the two models are never in memory together here)
    if (guided && job.guide == Guide::FindStartAndCuts && !job.points.empty()) {
        setStage("finding the AI Target");
        Vec2 at;
        std::string fatal;
        if (!findTarget(job.seed, at, fatal)) {
            finish(!fatal.empty() ? fatal : "couldn't find \"" + job.target + "\" on frame " + std::to_string((int)job.seed));
            running_ = false;
            return;
        }
        job.seedPx[0] = at;
        TrackSample s;
        s.point = job.points[0], s.frame = job.seed, s.x = at.x, s.y = at.y, s.vis = 1, s.found = true;
        if (job.trackScale) {
            s.rotScale = true;
            s.rotate = job.seedRotate.empty() ? 0.0 : job.seedRotate[0];
            s.scale = job.seedScale.empty() || job.seedScale[0] <= 0 ? 1.0 : job.seedScale[0];
        }
        std::lock_guard<std::mutex> l(m_);
        results_.push_back(s);
    }

    setStage("loading the model");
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
    auto withCluster = [&](const Vec2& p, std::vector<Vec2>& into) {
        into.push_back(p);
        if (job.trackScale)
            for (const Vec2& q : clusterAround(p, cr)) into.push_back(q);
    };
    std::vector<Vec2> seedPos0;  // every query on the seed frame, keyframe space
    for (const Vec2& p : job.seedPx) withCluster(p, seedPos0);
    // Neural Refine: the patches come from the frame the queries were placed on
    RefineOptions ro;
    ro.patch = std::clamp((int)std::lround(std::max(job.W, job.H) / 80.0), 12, 32);
    ro.search = refineSearch(S, job.W, job.H);
    // the patch sizes to choose from, per point (distinctPatch)
    std::vector<int> patches;
    for (const int k : {4, 3, 2, 1})
        if (const int P = std::max(6, ro.patch / k); patches.empty() || P > patches.back()) patches.push_back(P);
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
    double msTotal = 0, msFetch = 0, msModel = 0, msRefine = 0;
    int msCount = 0, refined = 0, tried = 0;
    auto since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    };
    for (int dir : dirs) {
        if (cancel_ || !error.empty()) break;
        // per direction: what the model was started from (the seed, or the last cut it re-found the target on)
        std::vector<Vec2> seedPos = seedPos0, lastPos = seedPos0;
        std::vector<double> baseRot(np), baseScl(np), lastRot(np), lastScl(np);
        for (size_t i = 0; i < np; ++i) baseRot[i] = lastRot[i] = seedRot(i), baseScl[i] = lastScl[i] = seedScl(i);
        std::vector<bool> lost(np, false);  // after a cut: no idea where it is (keyed hidden)
        Plane seedPlane;
        // Neural Refine's memory of each query: how far the model's estimate sits from the real point
        // (a small feature is a fraction of a model pixel, so the model is off by a steady few plate
        // pixels), and where the last match was and how it moved. A frame without a match keeps the
        // offset instead of falling back to the bare estimate, which made points jump away and back.
        std::vector<Vec2> offset(seedPos.size()), motion(seedPos.size()), matched = seedPos;
        std::vector<double> warpRot(seedPos.size(), 0.0), warpScl(seedPos.size(), 1.0);  // the feature since the seed frame
        std::vector<std::vector<RefineOptions>> fits(seedPos.size());                    // the patches it's matched with
        std::vector<std::vector<std::vector<float>>> recent(seedPos.size());             // its look at the last match, per size
        std::vector<bool> followed(seedPos.size(), false);  // matched on the last frame: matched + motion predicts this one
        const Vec2 modelPx{job.W / kModelSpace, job.H / kModelSpace};
        auto learnOffset = [&](size_t q, const Vec2& at, const Vec2& est) {
            const Vec2 d{at.x - est.x, at.y - est.y};
            if (std::fabs(d.x) <= 4 * modelPx.x && std::fabs(d.y) <= 4 * modelPx.y) offset[q] = d;  // (more: the model strayed)
        };
        auto takePatches = [&](Plane& plane) {
            seedPlane = Plane();
            if (!job.refine || plane.empty()) return;
            seedPlane = std::move(plane);
            for (size_t q = 0; q < seedPos.size(); ++q) {
                recent[q].clear();
                // the patch that tells this point from what's round it, then a smaller one, for when what's
                // behind the feature changes: fewer pixels ask for a surer match
                RefineOptions main = ro, small = ro;
                // (Track Scale's satellites sit on whatever is there: the whole patch holds best)
                if (q % per == 0) main.patch = distinctPatch(seedPlane, seedPos[q], patches, ro.search);
                small.patch = std::max(5, main.patch * 2 / 3), small.minScore = 0.85;
                fits[q] = {main};
                if (q % per == 0) fits[q].push_back(small);
                for (const RefineOptions& o : fits[q]) recent[q].push_back(seedPatch(seedPlane, seedPos[q], o.patch));
                warpRot[q] = 0, warpScl[q] = 1;
                offset[q] = motion[q] = Vec2{0, 0};
                matched[q] = seedPos[q], followed[q] = true;
                if (q < xy.size()) learnOffset(q, seedPos[q], modelToPixel(xy[q], job.W, job.H));
            }
        };
        auto queriesOf = [&](const std::vector<Vec2>& v) {
            std::vector<Vec2> q;
            for (const Vec2& p : v) q.push_back(pixelToModel(p, job.W, job.H));
            return q;
        };
        model->reset(queriesOf(seedPos));
        setStage(dir > 0 ? "tracking forward" : "tracking backward");
        std::vector<float> prevThumb;
        bool modelLive = true;  // false: every point is lost (nothing for the model to follow until a cut re-finds one)
        const std::vector<double> frames = framesFrom(job.seed, job.first, job.last, dir);
        for (size_t k = 0; k < frames.size(); ++k) {
            if (cancel_) break;
            const double f = frames[k];
            const auto t0 = std::chrono::steady_clock::now();
            frame.luma = Plane();
            if (!source(f, S, frame, &err)) {
                error = err.empty() ? "tracking failed on frame " + std::to_string((int)f) : err;
                break;
            }
            const double fetchMs = since(t0);
            // a hard cut between the last frame and this one?
            bool cut = false;
            if (job.detectCuts) {
                std::vector<float> thumb = cutThumb(frame.rgb, S);
                if (k > 0 && cutScore(prevThumb, thumb) >= job.cutThreshold) cut = true;
                prevThumb = std::move(thumb);
            }
            std::vector<TrackSample> out;
            auto keyLost = [&](size_t i) {
                TrackSample s;
                s.point = job.points[i], s.frame = f, s.x = lastPos[i * per].x, s.y = lastPos[i * per].y;
                s.vis = 0, s.position = false;
                out.push_back(s);
            };
            if (cut) {
                {
                    std::lock_guard<std::mutex> l(m_);
                    status_.cuts.push_back(f);
                }
                if (guided) {  // re-find the target here and start the model afresh from it
                    setStage("cut at frame " + std::to_string((int)f) + ": finding the AI Target");
                    Vec2 at;
                    std::string fatal;
                    const bool found = findTarget(f, at, fatal);
                    if (!fatal.empty()) {
                        error = fatal;
                        break;
                    }
                    std::fill(lost.begin(), lost.end(), true);
                    if (found) {
                        lost[0] = false;
                        std::vector<Vec2> c0;
                        withCluster(at, c0);
                        for (int c = 0; c < per; ++c) seedPos[c] = lastPos[c] = c0[(size_t)c];
                        for (size_t q = per; q < seedPos.size(); ++q) seedPos[q] = lastPos[q];
                        baseRot[0] = lastRot[0], baseScl[0] = lastScl[0];
                        model->reset(queriesOf(seedPos));
                        if (!model->step(frame.rgb, xy, vis, &err)) {
                            error = err.empty() ? "tracking failed on frame " + std::to_string((int)f) : err;
                            break;
                        }
                        modelLive = true;
                        takePatches(frame.luma);
                        TrackSample s;
                        s.point = job.points[0], s.frame = f, s.x = at.x, s.y = at.y, s.vis = 1, s.found = true;
                        if (job.trackScale) s.rotScale = true, s.rotate = lastRot[0], s.scale = lastScl[0];
                        out.push_back(s);
                    } else {
                        modelLive = false;
                        keyLost(0);
                    }
                    for (size_t i = 1; i < np; ++i) keyLost(i);
                    setStage(dir > 0 ? "tracking forward" : "tracking backward");
                    std::lock_guard<std::mutex> l(m_);
                    results_.insert(results_.end(), out.begin(), out.end());
                    status_.done += k > 0 ? 1 : 0;
                    status_.frame = f;
                    continue;
                }
            }
            if (!modelLive) {  // nothing to follow: hidden until a cut finds the target again
                for (size_t i = 0; i < np; ++i) keyLost(i);
                std::lock_guard<std::mutex> l(m_);
                results_.insert(results_.end(), out.begin(), out.end());
                status_.done += 1;
                status_.frame = f;
                continue;
            }
            const auto tModel = std::chrono::steady_clock::now();
            if (!model->step(frame.rgb, xy, vis, &err)) {
                error = err.empty() ? "tracking failed on frame " + std::to_string((int)f) : err;
                break;
            }
            const double modelMs = since(tModel);
            if (xy.size() < seedPos.size() || vis.size() < seedPos.size()) {
                error = "the model gave " + std::to_string(xy.size()) + " points for " + std::to_string(seedPos.size());
                break;
            }
            if (k == 0) {  // the seed frame: the points are where they were placed (their keys stay)
                takePatches(frame.luma);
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
            auto solve = [&](const std::vector<Vec2>& pos, size_t i, Sim2& sim, double par = 1) {
                std::vector<Vec2> a(seedPos.begin() + i * per, seedPos.begin() + (i + 1) * per);
                std::vector<Vec2> b(pos.begin() + i * per, pos.begin() + (i + 1) * per);
                std::vector<double> ww(w.begin() + i * per, w.begin() + (i + 1) * per);
                for (auto* v : {&a, &b})
                    for (Vec2& q : *v) q.x *= par;
                return solveSimilarity(a, b, ww, true, sim);
            };
            const auto tRefine = std::chrono::steady_clock::now();
            if (job.refine && !seedPlane.empty() && !frame.luma.empty()) {
                const std::vector<Vec2> est = pos;  // the model's own
                for (size_t q = 0; q < pos.size(); q += per) pos[q] = {est[q].x + offset[q].x, est[q].y + offset[q].y};
                for (size_t i = 0; i < np; ++i) {
                    if (lost[i]) continue;
                    Sim2 sim;
                    const bool rs = job.trackScale && solve(est, i, sim);  // (the model's own: a wrong match can't feed the next)
                    for (int c = 0; c < per; ++c) {
                        const size_t q = i * per + c;
                        const bool seen = vis[q] >= kVisAmber;
                        // (Track Scale's satellites: the seed's patch round the model's estimate, no following,
                        // as a drift in one would turn the point)
                        const bool predicted = followed[q] && c == 0;
                        const Vec2 before = matched[q];
                        followed[q] = false;
                        std::vector<Vec2> guesses;
                        if (predicted) guesses.push_back({before.x + motion[q].x, before.y + motion[q].y});
                        if (seen) guesses.push_back(pos[q]), guesses.push_back(est[q]);
                        if (guesses.empty()) continue;  // not clearly seen, and nothing to go on
                        if (seen) ++tried;
                        // against the seed's patch, then (it no longer looks alike) the last match's
                        RefineResult r;
                        const double rot = rs ? sim.rotateDeg() : warpRot[q], scl = rs ? sim.scale() : warpScl[q];
                        bool bySeed = false;
                        for (size_t z = 0; z < fits[q].size() && !r.ok; ++z) {
                            RefineOptions o = fits[q][z];
                            if (!seen) o.minScore = 0.92;  // the model doubts it's there: only a near-exact match says otherwise
                            r = refineFrom(seedPatch(seedPlane, seedPos[q], o.patch, rot, scl), frame.luma, guesses, o);
                            bySeed = r.ok;
                            if (!r.ok && predicted && seen) r = refineFrom(recent[q][z], frame.luma, guesses, o);
                        }
                        if (r.ok && !rs && (!bySeed || r.score < 0.97)) {
                            // the feature turned or changed size: the seed's patch turned and scaled to match,
                            // which also takes out what following frame to frame has drifted
                            SeedFit fit{r.pos, warpRot[q], warpScl[q], bySeed ? r.score : 0};
                            fitSeedPatch(seedPlane, seedPos[q], frame.luma, fits[q][0], fit);
                            if (fit.score >= fits[q][0].minScore) r.pos = fit.pos, warpRot[q] = fit.rotate, warpScl[q] = fit.scale;
                        }
                        if (!r.ok) continue;
                        pos[q] = r.pos, polished[q] = true, refined += seen ? 1 : 0;
                        learnOffset(q, r.pos, est[q]);
                        motion[q] = predicted ? Vec2{r.pos.x - before.x, r.pos.y - before.y} : Vec2{0, 0};
                        matched[q] = r.pos, followed[q] = true;
                        for (size_t z = 0; z < fits[q].size(); ++z) recent[q][z] = seedPatch(frame.luma, r.pos, fits[q][z].patch);
                    }
                }
            }
            const double ms = since(t0);
            msTotal += ms, ++msCount;
            msFetch += fetchMs, msModel += modelMs, msRefine += since(tRefine);
            for (size_t i = 0; i < np; ++i) {
                if (lost[i]) {
                    keyLost(i);
                    continue;
                }
                const size_t q = i * per;
                TrackSample s;
                s.point = job.points[i];
                s.frame = f;
                s.x = pos[q].x, s.y = pos[q].y;
                s.vis = vis[q];
                s.position = !(job.pauseWhenHidden && vis[q] < job.hiddenBelow);
                s.refined = polished[q];
                Sim2 sim;
                if (job.trackScale && solve(pos, i, sim, job.par)) {
                    s.rotScale = s.position;
                    s.rotate = baseRot[i] + sim.rotateDeg();
                    s.scale = baseScl[i] * sim.scale();
                    lastRot[i] = s.rotate, lastScl[i] = s.scale;
                }
                if (s.position)
                    for (int c = 0; c < per; ++c) lastPos[q + c] = pos[q + c];
                out.push_back(s);
            }
            std::lock_guard<std::mutex> l(m_);
            results_.insert(results_.end(), out.begin(), out.end());
            status_.done += 1;
            status_.frame = f;
            status_.msPerFrame = msTotal / std::max(1, msCount);
            status_.msFetch = msFetch / std::max(1, msCount);
            status_.msModel = msModel / std::max(1, msCount);
            status_.msRefine = msRefine / std::max(1, msCount);
            status_.refined = refined, status_.refineTried = tried;
        }
    }
    model.reset();
    if (job.releaseAfter && !job.modelPath.empty()) onnx::Backend::instance().release(job.modelPath);
    finish(error);
    running_ = false;
}

}  // namespace strata::aitrack
