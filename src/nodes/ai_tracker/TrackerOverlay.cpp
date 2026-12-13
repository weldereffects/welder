// The AITracker in the editor (see TrackerOverlay.h for the controls; the node and its point
// curves: AITrackerNode.h; the spaces: TrackMath.h).
#include "TrackerOverlay.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <set>

#include "AITrackerNode.h"
#include "TrackMath.h"
#include "TrackingWorker.h"
#include "color/Color.h"
#include "core/Engine.h"
#include "ui/Panels.h"

namespace strata::ui {

std::string trackingLine();

namespace {

const ImU32 kSeen = IM_COL32(90, 225, 110, 255);
const ImU32 kPartly = IM_COL32(255, 180, 55, 255);
const ImU32 kHidden = IM_COL32(245, 75, 65, 255);
const ImU32 kOff = IM_COL32(150, 150, 150, 200);
const ImU32 kSelRing = IM_COL32(255, 255, 255, 255);

ImU32 alpha(ImU32 c, int a) { return (c & 0x00FFFFFF) | ((ImU32)a << 24); }

ImU32 visColor(double vis) { return vis >= aitrack::kVisAmber ? kSeen : vis >= aitrack::kVisHidden ? kPartly : kHidden; }
ImVec4 visColorF(double vis) { return ImGui::ColorConvertU32ToFloat4(visColor(vis)); }

struct OverlayState {
    std::string node;
    std::set<int> sel;
    bool addArmed = false;
    bool dragging = false, changed = false;
    int hot = -1;            // the point under the mouse
    ImVec2 startScreen;
    aitrack::Vec2 startImg;
    json orig;               // the points as they were when the drag started
} gS;
ViewXf gLastXf;

// The tracking job (one at a time, whichever AITracker started it).
struct TrackRun {
    aitrack::TrackingWorker worker;
    std::string node;            // the AITracker it keys
    std::string label;           // "forward" / "backward" / "both ways"
    int keyed = 0;               // samples keyed so far
    bool reported = true;        // the end has been reported
    std::vector<int> points;     // the points it tracks
    double seed = 0, first = 0, last = 0;
    double smoothSigma = 0;      // Smooth: run over the tracked keys when the job ends
} gRun;
std::unique_ptr<Engine> gTrackEngine;  // the worker's own engine (only the worker thread renders on it)

double r3(double v) { return std::round(v * 1000) / 1000; }

aitrack::ViewMap viewMap(const ViewXf& xf) {
    aitrack::ViewMap m;
    m.centerX = xf.center.x, m.centerY = xf.center.y;
    m.panX = xf.pan.x, m.panY = xf.pan.y;
    m.zoom = xf.zoom, m.par = xf.par;
    return m;
}

// Rewrites the node's points (one undo step: the caller checkpoints first).
void editPoints(App& app, const std::string& name, std::function<void(json&)> fn) {
    app.edit([name, fn](Comp& c) {
        if (Node* x = c.find(name)) {
            json& pts = x->params.data["points"];
            if (!pts.is_array()) pts = json::array();
            fn(pts);
            x->paramsChanged();
        }
    });
}

void syncNode(Node* n) {
    if (gS.node != n->name) {
        gS = OverlayState();
        gS.node = n->name;
    }
    const int count = (int)aitrack::pointsOf(n->params.data).size();
    for (auto it = gS.sel.begin(); it != gS.sel.end();) it = *it >= count ? gS.sel.erase(it) : std::next(it);
}

void addPointAt(App& app, Node* n, double frame, double x, double y) {
    const int index = (int)aitrack::pointsOf(n->params.data).size();
    const double px = r3(x), py = r3(y);
    app.checkpoint();
    editPoints(app, n->name, [frame, px, py](json& pts) { pts.push_back(aitrack::newPoint(pts, frame, px, py)); });
    gS.sel = {index};
    gS.addArmed = false;
    char b[160];
    std::snprintf(b, sizeof(b), "%s: point %d at %.1f, %.1f, keyed on frame %g", n->name.c_str(), index + 1, px, py, frame);
    app.message(b);
}

void deleteSelected(App& app, Node* n) {
    if (gS.sel.empty()) return;
    const std::set<int> sel = gS.sel;
    app.checkpoint();
    editPoints(app, n->name, [sel](json& pts) {
        for (auto it = sel.rbegin(); it != sel.rend(); ++it)
            if (*it < (int)pts.size()) pts.erase(pts.begin() + *it);
    });
    gS.sel.clear();
}

}  // namespace

Node* activeAITracker(App& app) {
    Node* n = activeToolNode(app);
    return n && n->type == aitrack::kType ? n : nullptr;
}

bool aiTrackerAddArmed() { return gS.addArmed; }
ImVec2 aiTrackerTestScreen(double x, double y) { return gLastXf.toScreen(x, y); }

void drawAITrackerViewer(App& app, UiState&, ImDrawList* dl, ImVec2 p0, ImVec2 p1, const ViewXf& xf, bool hovered) {
    Node* n = activeAITracker(app);
    if (!n || n->disabled()) {
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) gS.dragging = false;
        gS.hot = -1;
        return;
    }
    gLastXf = xf;
    syncNode(n);
    ImGuiIO& io = ImGui::GetIO();
    const ImVec2 mouse = io.MousePos;
    const ImVec2 miV = xf.toImage(mouse);
    const aitrack::Vec2 mi{miV.x, miV.y};
    const double frame = app.frame;
    const Format fmt = nodeFormatUI(app, n, frame);
    const double W = fmt.width, H = fmt.height;
    const json& pts = aitrack::pointsOf(n->params.data);
    const bool inViewport = mouse.x >= p0.x && mouse.x < p1.x && mouse.y >= p0.y && mouse.y < p1.y;
    auto S = [&](double x, double y) { return xf.toScreen(x, y); };

    // ---- the point under the mouse (the nearest, within reach)
    gS.hot = -1;
    if (!gS.dragging && hovered && inViewport) {
        double best = 10;
        for (int i = 0; i < (int)pts.size(); ++i) {
            const aitrack::PointSample s = aitrack::sampleAt(pts[i], frame);
            if (!s.ok) continue;
            const ImVec2 P = S(s.x, s.y);
            const double d = std::hypot(mouse.x - P.x, mouse.y - P.y);
            if (d < best) best = d, gS.hot = i;
        }
    }

    // ---- paths (faint, through every frame between the first and last key), then the handles
    for (int i = 0; i < (int)pts.size(); ++i) {
        const json& p = pts[i];
        const std::vector<double> kf = aitrack::keyFrames(p);
        if (kf.size() < 2) continue;
        const bool sel = gS.sel.count(i) > 0;
        std::vector<ImVec2> line;
        const double a = kf.front(), b = kf.back(), step = std::max(1.0, std::ceil((b - a) / 2000));
        for (double f = a; f <= b + 1e-9; f += step) {
            const aitrack::PointSample s = aitrack::sampleAt(p, f);
            if (s.ok) line.push_back(S(s.x, s.y));
        }
        if (line.size() >= 2) dl->AddPolyline(line.data(), (int)line.size(), IM_COL32(255, 255, 255, sel ? 120 : 55), 0, 1.0f);
        for (double f : kf) {  // keys as small squares along the path
            const aitrack::PointSample s = aitrack::sampleAt(p, f);
            if (!s.ok) continue;
            const ImVec2 q = S(s.x, s.y);
            dl->AddRectFilled(ImVec2(q.x - 1.5f, q.y - 1.5f), ImVec2(q.x + 1.5f, q.y + 1.5f), IM_COL32(255, 255, 255, sel ? 170 : 90));
        }
    }
    for (int i = 0; i < (int)pts.size(); ++i) {
        const json& p = pts[i];
        const aitrack::PointSample s = aitrack::sampleAt(p, frame);
        if (!s.ok) continue;
        const bool sel = gS.sel.count(i) > 0, hot = gS.hot == i, on = p.value("enabled", true);
        const ImU32 c = on ? visColor(s.vis) : kOff;
        const ImVec2 P = S(s.x, s.y);
        const float r = hot ? 7.5f : 6.0f;
        if (sel) dl->AddCircle(P, r + 3.0f, kSelRing, 0, 2.0f);
        if (s.keyHere) dl->AddCircleFilled(P, r, alpha(c, 200));       // keyed on this frame
        dl->AddCircle(P, r, c, 0, 2.0f);                                 // between keys: a ring
        dl->AddLine(ImVec2(P.x - 3, P.y), ImVec2(P.x + 3, P.y), IM_COL32(0, 0, 0, 200), 1.0f);
        dl->AddLine(ImVec2(P.x, P.y - 3), ImVec2(P.x, P.y + 3), IM_COL32(0, 0, 0, 200), 1.0f);
        if (s.rotScale) {  // Track Scale: the cluster's square, turned and scaled as solved
            const double cr = aitrack::clusterRadius(W, H) * s.scale, ang = s.rotate * M_PI / 180.0;
            ImVec2 q[4];
            for (int k = 0; k < 4; ++k) {
                const double t = ang + k * M_PI / 2;
                q[k] = S(s.x + cr * std::cos(t), s.y + cr * std::sin(t));
            }
            dl->AddPolyline(q, 4, alpha(c, 150), ImDrawFlags_Closed, 1.0f);
            dl->AddLine(P, q[0], alpha(c, 220), 1.5f);  // which way is "0 degrees"
        }
        char label[160];
        if (s.rotScale)
            std::snprintf(label, sizeof(label), "%s  %d%%  %.1f deg  x%.3f", p.value("name", std::string("point")).c_str(),
                          (int)std::lround(s.vis * 100), s.rotate, s.scale);
        else
            std::snprintf(label, sizeof(label), "%s  %d%%", p.value("name", std::string("point")).c_str(), (int)std::lround(s.vis * 100));
        const ImVec2 at(P.x + r + 5, P.y - 7);
        dl->AddText(ImVec2(at.x + 1, at.y + 1), IM_COL32(0, 0, 0, 200), label);
        dl->AddText(at, sel || hot ? kSelRing : c, label);
    }

    // ---- status
    {
        char label[300];
        if (gS.addArmed) {  // where a click would land, in pixels and normalized (as the model will see it)
            const aitrack::Vec2 nv = aitrack::screenToNormalized(viewMap(xf), {mouse.x, mouse.y}, W, H);
            std::snprintf(label, sizeof(label), "%s  ADD POINT: click to place (Esc cancels)   x %.1f  y %.1f   (u %.4f  v %.4f)", n->name.c_str(),
                          mi.x, mi.y, nv.x, nv.y);
        } else
            std::snprintf(label, sizeof(label), "%s  %d point%s   Ctrl+Alt+click: add point   drag: move (keys frame %g)", n->name.c_str(),
                          (int)pts.size(), pts.size() == 1 ? "" : "s", frame);
        dl->AddText(ImVec2(p0.x + 10, p0.y + 8), gS.addArmed ? IM_COL32(255, 220, 90, 240) : IM_COL32(140, 200, 255, 230), label);
        if (gS.hot >= 0 && !gS.dragging) {  // where the point under the mouse is, normalized (as the model will see it)
            const aitrack::PointSample s = aitrack::sampleAt(pts[gS.hot], frame);
            const aitrack::Vec2 nv = aitrack::pixelToNormalized({s.x, s.y}, W, H);
            std::snprintf(label, sizeof(label), "%s  x %.1f  y %.1f   (u %.4f  v %.4f)   visibility %d%%",
                          pts[gS.hot].value("name", std::string()).c_str(), s.x, s.y, nv.x, nv.y, (int)std::lround(s.vis * 100));
            dl->AddText(ImVec2(p0.x + 10, p0.y + 24), IM_COL32(220, 220, 220, 220), label);
        }
        const std::string tl = trackingLine();
        if (!tl.empty()) dl->AddText(ImVec2(p0.x + 10, p0.y + 40), IM_COL32(255, 220, 90, 240), (tl + "   (Esc cancels)").c_str());
    }

    // ---- mouse
    if (hovered && inViewport && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !gS.dragging) {
        gS.changed = false;
        gS.startScreen = mouse;
        gS.startImg = mi;
        const bool addKeys = io.KeyCtrl && io.KeyAlt;
        if (gS.hot >= 0 && !addKeys) {
            if (io.KeyShift) {
                if (gS.sel.count(gS.hot)) gS.sel.erase(gS.hot);
                else gS.sel.insert(gS.hot);
            } else if (!gS.sel.count(gS.hot)) {
                gS.sel = {gS.hot};
            }
            if (gS.sel.count(gS.hot)) {
                gS.dragging = true;
                gS.orig = pts;
            }
        } else if (gS.addArmed || addKeys) {
            addPointAt(app, n, frame, mi.x, mi.y);
        } else if (!io.KeyShift && !io.KeyCtrl && !io.KeyAlt) {
            gS.sel.clear();
        }
    }
    if (gS.dragging && ImGui::IsMouseDown(ImGuiMouseButton_Left) && (io.MouseDelta.x != 0 || io.MouseDelta.y != 0) &&
        std::hypot(mouse.x - gS.startScreen.x, mouse.y - gS.startScreen.y) > 2) {
        if (!gS.changed) app.checkpoint();
        gS.changed = true;
        const double dx = mi.x - gS.startImg.x, dy = mi.y - gS.startImg.y;
        const json orig = gS.orig;
        const std::set<int> sel = gS.sel;
        editPoints(app, n->name, [orig, sel, dx, dy, frame](json& p) {
            for (int i : sel) {
                if (i >= (int)p.size() || i >= (int)orig.size()) continue;
                const aitrack::PointSample s = aitrack::sampleAt(orig[i], frame);
                if (!s.ok) continue;
                aitrack::keyPosition(p[i], frame, r3(s.x + dx), r3(s.y + dy));
            }
        });
    }
    if (gS.dragging && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        gS.dragging = false;
        gS.orig = json();
    }
}

bool aiTrackerHotkeys(App& app, UiState&) {
    Node* n = activeAITracker(app);
    if (!n || gS.node != n->name) return false;
    ImGuiIO& io = ImGui::GetIO();
    auto pressed = [&](ImGuiKey k) { return !io.KeyCtrl && !io.KeyShift && !io.KeyAlt && ImGui::IsKeyPressed(k, false); };
    if (pressed(ImGuiKey_Escape) && gRun.worker.running() && gRun.node == n->name) {
        gRun.worker.cancel();
        app.message(n->name + ": cancelling the track");
        return true;
    }
    if (pressed(ImGuiKey_Escape) && gS.addArmed) {
        gS.addArmed = false;
        return true;
    }
    if ((pressed(ImGuiKey_Delete) || pressed(ImGuiKey_Backspace)) && !gS.sel.empty() && !gS.dragging) {
        deleteSelected(app, n);
        return true;
    }
    return false;
}

bool aiTrackerInfo(App& app, Node* n, const std::string& info) {
    if (info != "aitracker_points") return false;
    syncNode(n);
    if (gRun.worker.running()) {
        const auto st = gRun.worker.status();
        const float f = st.total > 0 ? (float)st.done / st.total : 0.0f;
        char over[120];
        std::snprintf(over, sizeof(over), "%s %d / %d", st.stage.c_str(), st.done, st.total);
        ImGui::ProgressBar(f, ImVec2(-80, 0), over);
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) gRun.worker.cancel();
        if (!st.device.empty()) ImGui::TextDisabled("on %s%s%s", st.device.c_str(), st.note.empty() ? "" : ": ", st.note.c_str());
    }
    const double frame = app.frame;
    const json& pts = aitrack::pointsOf(n->params.data);
    if (pts.empty()) {
        ImGui::TextDisabled("Add Point, then click in the viewer (or Ctrl+Alt+click) to place a point.");
        return true;
    }
    const std::string name = n->name;
    for (int i = 0; i < (int)pts.size(); ++i) {
        const json& p = pts[i];
        const aitrack::PointSample s = aitrack::sampleAt(p, frame);
        ImGui::PushID(i);
        bool on = p.value("enabled", true);
        if (ImGui::Checkbox("##on", &on)) {
            app.checkpoint();
            editPoints(app, name, [i, on](json& q) {
                if (i < (int)q.size()) q[i]["enabled"] = on;
            });
        }
        ImGui::SameLine();
        char row[200];
        if (s.ok && s.rotScale)
            std::snprintf(row, sizeof(row), "%s   %.1f, %.1f   %d%%   %.1f deg  x%.3f%s", p.value("name", std::string()).c_str(), s.x, s.y,
                          (int)std::lround(s.vis * 100), s.rotate, s.scale, s.keyHere ? "   key" : "");
        else if (s.ok)
            std::snprintf(row, sizeof(row), "%s   %.1f, %.1f   %d%%%s", p.value("name", std::string()).c_str(), s.x, s.y,
                          (int)std::lround(s.vis * 100), s.keyHere ? "   key" : "");
        else std::snprintf(row, sizeof(row), "%s   (no position)", p.value("name", std::string()).c_str());
        ImGui::PushStyleColor(ImGuiCol_Text, on && s.ok ? visColorF(s.vis) : ImVec4(.6f, .6f, .6f, 1));
        if (ImGui::Selectable(row, gS.sel.count(i) > 0)) {
            if (ImGui::GetIO().KeyShift) {
                if (gS.sel.count(i)) gS.sel.erase(i);
                else gS.sel.insert(i);
            } else {
                gS.sel = {i};
            }
        }
        ImGui::PopStyleColor();
        ImGui::PopID();
    }
    const bool any = !gS.sel.empty();
    ImGui::BeginDisabled(!any);
    const std::set<int> sel = gS.sel;
    auto keyVis = [&](double v) {
        app.checkpoint();
        editPoints(app, name, [sel, frame, v](json& q) {
            for (int i : sel)
                if (i < (int)q.size()) aitrack::keyVisibility(q[i], frame, v);
        });
    };
    if (ImGui::Button("hidden here")) keyVis(0.0);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("Key the selected points' visibility to 0 on this frame");
    ImGui::SameLine();
    if (ImGui::Button("visible here")) keyVis(1.0);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("Key the selected points' visibility to 1 on this frame");
    ImGui::SameLine();
    if (ImGui::Button("delete key")) {
        app.checkpoint();
        editPoints(app, name, [sel, frame](json& q) {
            for (int i : sel)
                if (i < (int)q.size())
                    for (const char* c : {"x", "y", "vis", "rotate", "scale"})
                        if (q[i].contains(c)) aitrack::removeKey(q[i][c], frame);
        });
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("Remove the selected points' keys on this frame");
    ImGui::SameLine();
    if (ImGui::Button("delete point")) deleteSelected(app, n);
    ImGui::EndDisabled();
    return true;
}

bool aiTrackerTracking() { return gRun.worker.running(); }

bool startAITracking(App& app, Node* n, int dir) {
    syncNode(n);
    const std::string name = n->name;
    const char* label = dir > 0 ? "forward" : dir < 0 ? "backward" : "both ways";
    if (gRun.worker.running()) {
        app.message(name + ": tracking is already running (" + gRun.node + ", " + gRun.label + ") - Esc or Cancel stops it");
        return false;
    }
    if (!n->input(0)) {
        app.message(name + ": connect a plate to track");
        return false;
    }
    const double seed = app.frame;
    const json& pts = aitrack::pointsOf(n->params.data);
    std::vector<int> which;
    for (int i = 0; i < (int)pts.size(); ++i)
        if (pts[i].value("enabled", true) && (gS.sel.empty() || gS.sel.count(i))) which.push_back(i);
    aitrack::TrackJob job;
    for (int i : which) {
        const aitrack::PointSample s = aitrack::sampleAt(pts[i], seed);
        if (!s.ok) continue;
        job.points.push_back(i);
        job.seedPx.push_back({s.x, s.y});
    }
    if (job.points.empty()) {
        app.message(name + (pts.empty() ? ": add a point first (Add Point, then click in the viewer)"
                                        : ": no enabled point to track here (tick a point, or select the ones to track)"));
        return false;
    }
    const auto range = app.playRange();
    job.seed = seed, job.first = std::min(range.first, seed), job.last = std::max(range.second, seed);
    if ((dir > 0 && seed >= job.last) || (dir < 0 && seed <= job.first) || job.first >= job.last) {
        app.message(name + ": nothing to track " + label + " from this frame (the timeline's range ends here)");
        return false;
    }
    job.direction = dir;
    const Format fmt = nodeFormatUI(app, n, seed);
    job.W = fmt.width, job.H = fmt.height;
    const json& P = n->params.data;
    const int size = aitrack::qualitySize(P.value("quality", std::string("Fast 256")));
    job.pauseWhenHidden = P.value("when_hidden", std::string("Keep Tracking")) == "Pause";
    job.refine = P.value("neural_refine", true);
    job.trackScale = P.value("track_scale", false);
    for (int i : job.points) {
        const aitrack::PointSample s = aitrack::sampleAt(pts[i], seed);
        job.seedRotate.push_back(s.rotScale ? s.rotate : 0.0);
        job.seedScale.push_back(s.rotScale ? s.scale : 1.0);
    }
    job.modelPath = aitrack::tapNextModelPath(size);
    if (job.modelPath.empty()) {
        app.message(name + ": the tracking model (" + aitrack::tapNextModelId(size) +
                    ") isn't installed - download it in the ML panel's model list");
        return false;
    }
    // what the viewer shows: the comp's OCIO display and view (Raw counts as the default view: the
    // model needs display-referred pixels whatever the viewer is set to)
    std::string config, working, display, view;
    if (app.comp) {
        config = color::configOf(app.comp.get());
        working = color::workingOf(app.comp.get());
        if (color::haveOCIO()) {
            const auto& pr = app.comp->project;
            display = pr.viewerDisplay.empty() ? color::defaultDisplay(config) : pr.viewerDisplay;
            view = pr.viewerView.empty() || pr.viewerView == "Raw" ? color::defaultView(config, display) : pr.viewerView;
        }
    }
    // the seed frame keeps (or gets) its own key: the points as they are there
    app.checkpoint();
    {
        const std::vector<int> idx = job.points;
        const std::vector<aitrack::Vec2> at = job.seedPx;
        const std::vector<double> rot = job.seedRotate, scl = job.seedScale;
        const bool rs = job.trackScale;
        editPoints(app, name, [idx, at, seed, rot, scl, rs](json& q) {
            for (size_t k = 0; k < idx.size(); ++k) {
                if (idx[k] >= (int)q.size()) continue;
                json& p = q[idx[k]];
                if (!aitrack::hasKeyAt(p["x"], seed)) aitrack::keyPosition(p, seed, at[k].x, at[k].y);
                if (rs && !(p.contains("rotate") && aitrack::hasKeyAt(p["rotate"], seed))) aitrack::keyRotateScale(p, seed, rot[k], scl[k]);
            }
        });
    }
    App* ap = &app;
    auto source = [ap, name, config, working, display, view](double frame, int S, aitrack::FrameData& fd, std::string* err) {
        if (!gTrackEngine) {
            EngineOptions o;
            o.cacheBytes = size_t(512) << 20;
            gTrackEngine = std::make_unique<Engine>(o);
        }
        std::shared_lock<std::shared_timed_mutex> lock(ap->compM);
        Node* t = ap->comp ? ap->comp->find(name) : nullptr;
        Node* src = t ? t->input(0) : nullptr;
        if (!src) {
            if (err) *err = "the AITracker or its input went away";
            return false;
        }
        return aitrack::renderModelFrame(*gTrackEngine, src, frame, S, config, working, display, view, fd.rgb, err,
                                         fd.wantLuma ? &fd.luma : nullptr);
    };
    std::string err;
    if (!gRun.worker.start(job, source, {}, &err)) {
        app.message(name + ": " + err);
        return false;
    }
    gRun.node = name, gRun.label = label, gRun.keyed = 0, gRun.reported = false;
    gRun.points = job.points, gRun.seed = seed;
    gRun.first = dir > 0 ? seed : job.first, gRun.last = dir < 0 ? seed : job.last;
    gRun.smoothSigma = aitrack::smoothSigma(P.value("smooth", 0.0));
    app.message(name + ": tracking " + std::to_string(job.points.size()) + (job.points.size() == 1 ? " point " : " points ") + label +
                " from frame " + std::to_string((int)seed) + " (Esc cancels)");
    return true;
}

void aiTrackerPoll(App& app) {
    if (gRun.reported && !gRun.worker.running()) return;
    std::vector<aitrack::TrackSample> got = gRun.worker.take();
    if (!got.empty()) {  // keyed into the same undo step the Track button opened
        gRun.keyed += (int)got.size();
        editPoints(app, gRun.node, [got](json& q) {
            for (const auto& s : got) {
                if (s.point >= (int)q.size()) continue;
                json& p = q[s.point];
                if (s.position) aitrack::keyPosition(p, s.frame, r3(s.x), r3(s.y));
                aitrack::keyVisibility(p, s.frame, r3(s.vis));
                if (s.rotScale) aitrack::keyRotateScale(p, s.frame, r3(s.rotate), std::round(s.scale * 1e5) / 1e5);
            }
        });
    }
    const aitrack::TrackingWorker::Status st = gRun.worker.status();
    if (!st.running && !gRun.reported) {
        gRun.worker.join();
        gRun.reported = true;
        if (gRun.smoothSigma > 0 && gRun.keyed > 0) {  // Smooth: over what this job keyed (the seed's keys stay)
            const std::vector<int> idx = gRun.points;
            const double a = gRun.first, b = gRun.last, sg = gRun.smoothSigma, seed = gRun.seed;
            editPoints(app, gRun.node, [idx, a, b, sg, seed](json& q) {
                for (int i : idx)
                    if (i < (int)q.size()) aitrack::smoothPoint(q[i], a, b, sg, {seed});
            });
        }
        std::string m = gRun.node + ": ";
        if (!st.error.empty()) m += "tracking stopped: " + st.error;
        else if (st.cancelled) m += "tracking cancelled after " + std::to_string(st.done) + " frames (the keys so far stay)";
        else {
            char b[160];
            std::snprintf(b, sizeof(b), "tracked %s, %d frames on %s (%.0f ms a frame)", gRun.label.c_str(), st.done,
                          st.device.c_str(), st.msPerFrame);
            m += b;
            if (st.refineTried > 0) m += ", refined " + std::to_string(st.refined) + " of " + std::to_string(st.refineTried) + " point positions";
            if (gRun.smoothSigma > 0) m += ", smoothed";
        }
        if (!st.note.empty()) m += " - " + st.note;
        app.message(m);
    }
}

// The job's progress line ("" when none is running).
std::string trackingLine() {
    if (!gRun.worker.running()) return "";
    const auto st = gRun.worker.status();
    char b[200];
    std::snprintf(b, sizeof(b), "%s: %s %d / %d  frame %d%s%s", gRun.node.c_str(), st.stage.c_str(), st.done, st.total, (int)st.frame,
                  st.device.empty() ? "" : "  ", st.device.c_str());
    return b;
}

bool aiTrackerButton(App& app, Node* n, const std::string& action) {
    if (action.rfind("ait_", 0) != 0) return false;
    syncNode(n);
    const std::string name = n->name;
    if (action == "ait_add_point") {
        gS.addArmed = !gS.addArmed;
        app.message(gS.addArmed ? name + ": click in the viewer to place a point (Esc cancels)" : name + ": Add Point off");
        return true;
    }
    if (action == "ait_clear_points") {
        if (aitrack::pointsOf(n->params.data).empty()) return true;
        app.checkpoint();
        editPoints(app, name, [](json& pts) { pts = json::array(); });
        gS.sel.clear();
        app.message(name + ": points cleared (Ctrl+Z brings them back)");
        return true;
    }
    if (action == "ait_track_backward" || action == "ait_track_both" || action == "ait_track_forward") {
        const int dir = action == "ait_track_forward" ? 1 : action == "ait_track_backward" ? -1 : 0;
        startAITracking(app, n, dir);
        return true;
    }
    if (action == "ait_ref_here") {
        app.checkpoint();
        const double f = app.frame;
        app.edit([name, f](Comp& c) {
            if (Node* x = c.find(name)) {
                x->params.data["reference_frame"] = f;
                x->paramsChanged();
            }
        });
        return true;
    }
    if (action == "ait_cancel") {
        if (gRun.worker.running()) gRun.worker.cancel();
        return true;
    }
    return false;
}

}  // namespace strata::ui
