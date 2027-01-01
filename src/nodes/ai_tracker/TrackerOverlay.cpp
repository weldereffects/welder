// The AITracker in the editor (see TrackerOverlay.h for the controls; the node and its point
// curves: AITrackerNode.h; the spaces: TrackMath.h).
#include "TrackerOverlay.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <set>
#include <thread>

#include "AITrackerNode.h"
#include "TrackMath.h"
#include "TrackingWorker.h"
#include "models/FlorenceGrounder.h"
#include "models/RtDetrDetector.h"
#include "color/Color.h"
#include "core/Engine.h"
#include "core/Schema.h"
#include "ui/Keymap.h"
#include "ui/PanelKit.h"
#include "ui/Panels.h"
#include "ui/TrackControls.h"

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
    bool step = false;           // one frame: the timeline goes there when it's tracked
    double smoothSigma = 0;      // Smooth: run over the tracked keys when the job ends
} gRun;
std::unique_ptr<Engine> gTrackEngine;  // the worker's own engine (only the worker thread renders on it)

// Auto-Detect Subjects: RT-DETR on one frame, on its own thread (loaded for that frame, then released).
struct DetectRun {
    std::thread thread;
    std::atomic<bool> running{false};
    bool reported = true;
    std::string node, error, device;
    std::string target;  // Find on this frame: the AI Target looked for ("" for Auto-Detect)
    double frame = 0, W = 0, H = 0;
    std::chrono::steady_clock::time_point started;
    std::vector<aitrack::Detection> found;
    ~DetectRun() {
        if (thread.joinable()) thread.join();
    }
} gDetect;

// The comp's OCIO display / view (what the viewer shows): image models want display-referred pixels.
// Raw counts as the default view.
void displayOf(App& app, std::string& config, std::string& working, std::string& display, std::string& view) {
    if (!app.comp) return;
    config = color::configOf(app.comp.get());
    working = color::workingOf(app.comp.get());
    if (color::haveOCIO()) {
        const auto& pr = app.comp->project;
        display = pr.viewerDisplay.empty() ? color::defaultDisplay(config) : pr.viewerDisplay;
        view = pr.viewerView.empty() || pr.viewerView == "Raw" ? color::defaultView(config, display) : pr.viewerView;
    }
}

void ensureTrackEngine() {
    if (!gTrackEngine) {
        EngineOptions o;
        o.cacheBytes = size_t(512) << 20;
        gTrackEngine = std::make_unique<Engine>(o);
    }
}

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
    gS.sel = {index};  // (still placing: several points go down one after the other, as the Tracker's do)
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

// What Auto-Detect or Find is looking for, and for how long ("" when neither runs): on a slow machine
// loading the model alone takes long enough to look as if the button did nothing (#235).
std::string findingLine() {
    if (!gDetect.running) return "";
    const int s = (int)std::chrono::duration<double>(std::chrono::steady_clock::now() - gDetect.started).count();
    const std::string what = gDetect.target.empty() ? std::string("subjects") : "\"" + gDetect.target + "\"";
    return gDetect.node + ": finding " + what + " on frame " + std::to_string((int)gDetect.frame) + "...  " + std::to_string(s) + " s";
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
            std::snprintf(label, sizeof(label), "%s  ADD POINT: click to place (Esc: done)   x %.1f  y %.1f   (u %.4f  v %.4f)", n->name.c_str(),
                          mi.x, mi.y, nv.x, nv.y);
        } else
            std::snprintf(label, sizeof(label), "%s  %d point%s   Ctrl+Alt+click: add point   drag: move (keys frame %g)   Z X C V: track", n->name.c_str(),
                          (int)pts.size(), pts.size() == 1 ? "" : "s", frame);
        dl->AddText(ImVec2(p0.x + 10, p0.y + 8), gS.addArmed ? IM_COL32(255, 220, 90, 240) : IM_COL32(140, 200, 255, 230), label);
        if (gS.hot >= 0 && !gS.dragging) {  // where the point under the mouse is, normalized (as the model will see it)
            const aitrack::PointSample s = aitrack::sampleAt(pts[gS.hot], frame);
            const aitrack::Vec2 nv = aitrack::pixelToNormalized({s.x, s.y}, W, H);
            std::snprintf(label, sizeof(label), "%s  x %.1f  y %.1f   (u %.4f  v %.4f)   visibility %d%%",
                          pts[gS.hot].value("name", std::string()).c_str(), s.x, s.y, nv.x, nv.y, (int)std::lround(s.vis * 100));
            dl->AddText(ImVec2(p0.x + 10, p0.y + 24), IM_COL32(220, 220, 220, 220), label);
        }
        const std::string fl = findingLine();
        if (!fl.empty()) dl->AddText(ImVec2(p0.x + 10, p0.y + 40), IM_COL32(255, 220, 90, 240), fl.c_str());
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
    if (!gRun.worker.running()) {  // the Tracker's keys
        if (keymap::act("tracker.back_all")) { startAITracking(app, n, -1); return true; }
        if (keymap::act("tracker.back_one")) { startAITracking(app, n, -1, false); return true; }
        if (keymap::act("tracker.forward_one")) { startAITracking(app, n, 1, false); return true; }
        if (keymap::act("tracker.forward_all")) { startAITracking(app, n, 1); return true; }
    }
    if (keymap::act("tracker.select_all")) {
        gS.sel.clear();
        for (int i = 0; i < (int)aitrack::pointsOf(n->params.data).size(); ++i) gS.sel.insert(i);
        return true;
    }
    if ((pressed(ImGuiKey_Delete) || pressed(ImGuiKey_Backspace)) && !gS.sel.empty() && !gS.dragging) {
        deleteSelected(app, n);
        return true;
    }
    return false;
}

// The points as a table: the Tracker's, with visibility in place of its error.
static void pointsTable(App& app, UiState& ui, Node* n) {
    const std::string name = n->name;
    const double frame = app.frame;
    const json& pts = aitrack::pointsOf(n->params.data);
    bool turns = false;
    for (auto& p : pts) turns = turns || p.contains("rotate");
    const float tableH = std::max(120.0f, std::min(360.0f, 28.0f + 24.0f * (float)std::max<size_t>(4, pts.size())));
    const float curveW = 22;
    const ImGuiTableFlags tf = ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_BordersOuter | ImGuiTableFlags_ScrollY |
                               ImGuiTableFlags_ScrollX | ImGuiTableFlags_SizingFixedFit;
    if (ImGui::BeginTable("##points", turns ? 8 : 6, tf, ImVec2(ImGui::GetContentRegionAvail().x - curveW - 6, tableH))) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, 18);
        ImGui::TableSetupColumn("e", ImGuiTableColumnFlags_WidthFixed, 20);
        ImGui::TableSetupColumn("name", ImGuiTableColumnFlags_WidthFixed, 110);
        ImGui::TableSetupColumn("x", ImGuiTableColumnFlags_WidthFixed, 66);
        ImGui::TableSetupColumn("y", ImGuiTableColumnFlags_WidthFixed, 66);
        ImGui::TableSetupColumn("visible", ImGuiTableColumnFlags_WidthFixed, 58);
        if (turns) {
            ImGui::TableSetupColumn("rotate", ImGuiTableColumnFlags_WidthFixed, 58);
            ImGui::TableSetupColumn("scale", ImGuiTableColumnFlags_WidthFixed, 58);
        }
        ImGui::TableHeadersRow();
        for (int i = 0; i < (int)pts.size(); ++i) {
            const json& p = pts[i];
            const aitrack::PointSample s = aitrack::sampleAt(p, frame);
            const std::string label = p.value("name", std::string("point"));
            ImGui::PushID(i);
            ImGui::TableNextRow();
            if (gS.sel.count(i)) ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg0, IM_COL32(200, 120, 30, 200));
            ImGui::TableNextColumn();
            char num[16];
            std::snprintf(num, sizeof(num), "%d", i + 1);
            if (ImGui::Selectable(num, false, ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowOverlap)) {
                if (ImGui::GetIO().KeyShift || ImGui::GetIO().KeyCtrl) {
                    if (gS.sel.count(i)) gS.sel.erase(i);
                    else gS.sel.insert(i);
                } else {
                    gS.sel = {i};
                }
            }
            ImGui::TableNextColumn();
            bool on = p.value("enabled", true);
            if (kit::checkbox("##on", &on)) {
                app.checkpoint();
                editPoints(app, name, [i, on](json& q) {
                    if (i < (int)q.size()) q[i]["enabled"] = on;
                });
            }
            ImGui::PushStyleColor(ImGuiCol_FrameBg, IM_COL32(0, 0, 0, 0));
            ImGui::TableNextColumn();
            char buf[96];
            std::snprintf(buf, sizeof(buf), "%s", label.c_str());
            ImGui::SetNextItemWidth(-1);
            if (ImGui::InputText("##name", buf, sizeof(buf), ImGuiInputTextFlags_EnterReturnsTrue) || ImGui::IsItemDeactivatedAfterEdit()) {
                const std::string nm = buf;
                if (!nm.empty() && nm != label) {
                    app.checkpoint();
                    editPoints(app, name, [i, nm](json& q) {
                        if (i < (int)q.size()) q[i]["name"] = nm;
                    });
                }
            }
            for (int axis = 0; axis < 2; ++axis) {  // (typing a position keys it here)
                ImGui::TableNextColumn();
                if (!s.ok) {
                    ImGui::TextDisabled("-");
                    continue;
                }
                double v = axis ? s.y : s.x;
                ImGui::SetNextItemWidth(-1);
                ImGui::InputDouble(axis ? "##y" : "##x", &v, 0, 0, "%.3f");
                if (ImGui::IsItemDeactivatedAfterEdit() && v != (axis ? s.y : s.x)) {
                    const double x = axis ? s.x : v, y = axis ? v : s.y;
                    app.checkpoint();
                    editPoints(app, name, [i, frame, x, y](json& q) {
                        if (i < (int)q.size()) aitrack::keyPosition(q[i], frame, x, y);
                    });
                }
            }
            ImGui::PopStyleColor();
            ImGui::TableNextColumn();
            if (s.ok) ImGui::TextColored(on ? visColorF(s.vis) : ImVec4(.6f, .6f, .6f, 1), "%d%%%s", (int)std::lround(s.vis * 100), s.keyHere ? " key" : "");
            else ImGui::TextDisabled("-");
            if (turns) {
                ImGui::TableNextColumn();
                if (s.rotScale) ImGui::Text("%.2f", s.rotate);
                ImGui::TableNextColumn();
                if (s.rotScale) ImGui::Text("%.4f", s.scale);
            }
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    ImGui::SameLine();
    if (ImGui::Button("~##curves", ImVec2(curveW, tableH))) {
        app.selection = {name};
        ImGui::SetWindowFocus(ui.win("Curve Editor").c_str());
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("the points' curves in the Curve Editor");
    if (pts.empty()) ImGui::TextDisabled("add point, or Ctrl+Alt+click in the viewer, to place a point on what you want to follow.");
}

bool aiTrackerInfo(App& app, UiState& ui, Node* n, const std::string& info) {
    if (info != "aitracker_points" && info != "aitracker_export") return false;
    const PanelToolState own(app, n, gS);
    syncNode(n);
    const std::string name = n->name;
    const double frame = app.frame;
    const double first = app.comp ? app.comp->firstFrame : 1;
    const double ref = n->params.num("reference_frame", frame, first);
    if (info == "aitracker_export") {
        static std::map<std::string, int> choice;
        const json tracks = aitrack::toTracks(n->params.data);
        trackui::emptyRows(app, n, tracks, gS.sel);
        trackui::exportRows(app, n, tracks, gS.sel, ref, choice[name]);
        return true;
    }
    if (gDetect.running && gDetect.node == name) {
        ImGui::ProgressBar(-1.0f * (float)ImGui::GetTime(), ImVec2(-1, 0), "");
        ImGui::TextWrapped("%s", findingLine().c_str());
    }
    pointsTable(app, ui, n);

    const bool running = gRun.worker.running();
    const json& pts = aitrack::pointsOf(n->params.data);
    const std::set<int> sel = gS.sel;
    auto tip = [](const char* text) {
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", text);
    };
    ImGui::BeginDisabled(running);
    if (trackui::armButton("add point", gS.addArmed, "Click in the viewer to place points where you want them (Ctrl+Alt+click works any time). Esc, or this again: done"))
        aiTrackerButton(app, n, "ait_add_point");
    ImGui::SameLine();
    ImGui::BeginDisabled(sel.empty());
    if (ImGui::Button("delete points")) deleteSelected(app, n);
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("select all")) {
        gS.sel.clear();
        for (int i = 0; i < (int)pts.size(); ++i) gS.sel.insert(i);
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(sel.size() < 2);
    if (ImGui::Button("average points")) {
        const std::vector<int> which(sel.begin(), sel.end());
        const int index = (int)pts.size();
        app.checkpoint();
        editPoints(app, name, [which](json& q) { q.push_back(aitrack::averagePoint(q, which)); });
        gS.sel = {index};
    }
    tip("One new point following the average of the selected points (steadier for stabilizing)");
    ImGui::EndDisabled();
    ImGui::EndDisabled();

    // ---- tracking (the same rows on every tracker: ui/TrackControls.h)
    const auto st = gRun.worker.status();
    trackui::Transport t;
    t.running = running;
    t.what = "the selected points (all enabled ones, if none are selected)";
    if (running && gRun.node == name) t.done = st.done, t.total = st.total;
    t.track = [&](int dir, bool all) { startAITracking(app, n, dir, all); };
    t.range = [&](double a, double b) { startAITrackingRange(app, n, a, b); };
    t.stop = [&] { gRun.worker.cancel(); };
    trackui::transportRows(app, t);
    if (running && gRun.node == name) {
        kit::skipLabel();
        ImGui::TextDisabled("%s%s%s%s%s", st.stage.c_str(), st.device.empty() ? "" : " on ", st.device.c_str(), st.note.empty() ? "" : ": ", st.note.c_str());
    }
    trackui::referenceRow(app, ref, true, "The frame the Transform tab and the exports measure the motion from", [&](double f) {
        app.checkpoint();
        app.edit([name, f](Comp& c) {
            if (Node* x = c.find(name)) {
                x->params.data["reference_frame"] = f;
                x->paramsChanged();
            }
        });
    });
    auto each = [&](std::function<void(json&)> fn) {
        app.checkpoint();
        editPoints(app, name, [sel, fn](json& q) {
            for (int i : sel)
                if (i < (int)q.size()) fn(q[i]);
        });
    };
    trackui::KeyRow k;
    k.can = !running && !sel.empty();
    k.what = "the selected points";
    k.set = [&] {
        each([frame](json& p) {
            const aitrack::PointSample s = aitrack::sampleAt(p, frame);
            if (!s.ok) return;
            aitrack::keyPosition(p, frame, s.x, s.y);
            aitrack::keyVisibility(p, frame, s.vis);
            if (s.rotScale) aitrack::keyRotateScale(p, frame, s.rotate, s.scale);
        });
    };
    k.del = [&] {
        each([frame](json& p) {
            for (const char* c : {"x", "y", "vis", "rotate", "scale"})
                if (p.contains(c)) aitrack::removeKey(p[c], frame);
        });
    };
    k.clear = [&](int dir) { each([frame, dir](json& p) { aitrack::clearKeys(p, frame, dir); }); };
    trackui::keyRow(k);
    kit::rowLabel("visibility");
    ImGui::BeginDisabled(!k.can);
    if (ImGui::Button("hidden here")) each([frame](json& p) { aitrack::keyVisibility(p, frame, 0); });
    tip("Key the selected points' visibility to 0 on this frame");
    ImGui::SameLine();
    if (ImGui::Button("visible here")) each([frame](json& p) { aitrack::keyVisibility(p, frame, 1); });
    tip("Key the selected points' visibility to 1 on this frame");
    ImGui::EndDisabled();
    return true;
}

bool aiTrackerTracking() { return gRun.worker.running(); }

static bool trackFrom(App& app, Node* n, int dir, double seed, std::pair<double, double> range, bool step);

bool startAITracking(App& app, Node* n, int dir, bool all) {
    if (aiHidden()) {
        app.message(kAIHiddenNote);
        return false;
    }
    const double f = app.frame;
    return trackFrom(app, n, dir, f, all ? app.playRange() : std::make_pair(f - 1, f + 1), !all);
}

bool startAITrackingRange(App& app, Node* n, double from, double to) {
    if (aiHidden()) {
        app.message(kAIHiddenNote);
        return false;
    }
    return trackFrom(app, n, to < from ? -1 : 1, from, {std::min(from, to), std::max(from, to)}, false);
}

// Track from `seed` to the end(s) of `range` in direction dir. `step`: one frame, which the timeline follows.
static bool trackFrom(App& app, Node* n, int dir, double seed, std::pair<double, double> range, bool step) {
    syncNode(n);
    const std::string name = n->name;
    const char* label = dir > 0 ? "forward" : dir < 0 ? "backward" : "both ways";
    if (gRun.worker.running()) {
        app.message(name + ": tracking is already running (" + gRun.node + ", " + gRun.label + ") - Esc or stop ends it");
        return false;
    }
    if (!n->input(0)) {
        app.message(name + ": connect a plate to track");
        return false;
    }
    const json& pts = aitrack::pointsOf(n->params.data);
    std::vector<int> which;
    for (int i = 0; i < (int)pts.size(); ++i)
        if (pts[i].value("enabled", true) && (gS.sel.empty() || gS.sel.count(i))) which.push_back(i);
    const json& P = n->params.data;
    aitrack::TrackJob job;
    job.guide = aitrack::guideFrom(P.value("ai_guide", std::string("Off")));
    job.target = P.value("ai_target", std::string());
    while (!job.target.empty() && std::isspace((unsigned char)job.target.back())) job.target.pop_back();
    while (!job.target.empty() && std::isspace((unsigned char)job.target.front())) job.target.erase(job.target.begin());
    const bool guided = job.guide != aitrack::Guide::Off && !job.target.empty();
    if (job.guide != aitrack::Guide::Off && job.target.empty()) {
        app.message(name + ": AI Guide is on but AI Target is empty - type what to follow (\"her nose\")");
        return false;
    }
    if (guided) {
        job.grounderDir = aitrack::florenceModelDir();
        if (job.grounderDir.empty()) {
            app.message(name + ": AI Guide needs Florence-2 (florence2-base-ft) - download it in the ML panel's model list");
            return false;
        }
    }
    // Find Start with no point to steer: a point to put on the target (placed on the seed frame by the
    // job; made here at the frame's centre, the edit lands before the job's first keys)
    bool made = false;
    if (guided && job.guide == aitrack::Guide::FindStartAndCuts && which.empty() && pts.empty()) {
        const Format f0 = nodeFormatUI(app, n, seed);
        const double cx = r3(f0.width / 2.0), cy = r3(f0.height / 2.0);
        const std::string label = job.target;
        app.checkpoint();
        editPoints(app, name, [seed, cx, cy, label](json& q) {
            json p = aitrack::newPoint(q, seed, cx, cy);
            p["name"] = label;
            q.push_back(p);
        });
        made = true;
        job.points = {0};
        job.seedPx = {{cx, cy}};
    }
    for (int i : which) {
        const aitrack::PointSample s = aitrack::sampleAt(pts[i], seed);
        if (!s.ok) continue;
        job.points.push_back(i);
        job.seedPx.push_back({s.x, s.y});
    }
    if (job.points.empty()) {
        app.message(name + (pts.empty() ? ": add a point first (add point, then click in the viewer)"
                                        : ": no enabled point to track here (tick a point, or select the ones to track)"));
        return false;
    }
    job.seed = seed, job.first = std::min(range.first, seed), job.last = std::max(range.second, seed);
    if ((dir > 0 && seed >= job.last) || (dir < 0 && seed <= job.first) || job.first >= job.last) {
        app.message(name + ": nothing to track " + label + " from this frame (the timeline's range ends here)");
        return false;
    }
    job.direction = dir;
    const Format fmt = nodeFormatUI(app, n, seed);
    job.W = fmt.width, job.H = fmt.height;
    job.par = fmt.pixelAspect > 0.01 && fmt.pixelAspect < 100 ? fmt.pixelAspect : 1;
    const int size = aitrack::qualitySize(P.value("quality", std::string("Fast 256")));
    job.pauseWhenHidden = P.value("when_hidden", std::string("Keep Tracking")) == "Pause";
    job.refine = P.value("neural_refine", true);
    job.trackScale = P.value("track_scale", false);
    job.detectCuts = P.value("detect_cuts", true);
    job.cutThreshold = P.value("cut_threshold", 0.35);
    for (int i : job.points) {
        const aitrack::PointSample s = made ? aitrack::PointSample() : aitrack::sampleAt(pts[i], seed);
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
    displayOf(app, config, working, display, view);
    if (gDetect.running) {
        app.message(name + ": Auto-Detect is still running");
        return false;
    }
    // the seed frame keeps (or gets) its own key: the points as they are there
    if (!made) app.checkpoint();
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
        ensureTrackEngine();
        std::shared_lock<std::shared_timed_mutex> lock(ap->compM);
        Node* t = ap->comp ? ap->comp->find(name) : nullptr;
        Node* src = t ? t->input(0) : nullptr;
        if (!src) {
            if (err) *err = "the AITracker or its input went away";
            return false;
        }
        return aitrack::renderModelFrame(*gTrackEngine, src, frame, S, config, working, display, view, fd.rgb, err,
                                         fd.wantLuma ? &fd.luma : nullptr, fd.extraSize, &fd.extra);
    };
    std::string err;
    if (!gRun.worker.start(job, source, {}, &err)) {
        app.message(name + ": " + err);
        return false;
    }
    gRun.node = name, gRun.label = label, gRun.keyed = 0, gRun.reported = false;
    gRun.points = job.points, gRun.seed = seed, gRun.step = step;
    gRun.first = dir > 0 ? seed : job.first, gRun.last = dir < 0 ? seed : job.last;
    gRun.smoothSigma = aitrack::smoothSigma(P.value("smooth", 0.0));
    app.message(name + ": tracking " + std::to_string(job.points.size()) + (job.points.size() == 1 ? " point " : " points ") + label +
                " from frame " + std::to_string((int)seed) +
                (guided ? std::string(job.guide == aitrack::Guide::FindStartAndCuts ? ", finding \"" : ", re-finding \"") + job.target +
                              (job.guide == aitrack::Guide::FindStartAndCuts ? "\" first" : "\" after cuts")
                        : std::string()) +
                " (Esc cancels)");
    return true;
}

// Auto-Detect Subjects: render the frame, find the subjects, spawn a point on each (on the main thread).
bool startAutoDetect(App& app, Node* n) {
    if (aiHidden()) {
        app.message(kAIHiddenNote);
        return false;
    }
    const std::string name = n->name;
    if (gDetect.running) {
        app.message(name + ": Auto-Detect is already running");
        return false;
    }
    if (gRun.worker.running()) {
        app.message(name + ": wait for tracking to finish (or Esc) before Auto-Detect");
        return false;
    }
    if (!n->input(0)) {
        app.message(name + ": connect a plate to detect subjects on");
        return false;
    }
    const std::string dir = aitrack::rtDetrModelDir();
    if (dir.empty()) {
        app.message(name + ": Auto-Detect needs RT-DETR (rtdetr-r18) - download it in the ML panel's model list");
        return false;
    }
    if (gDetect.thread.joinable()) gDetect.thread.join();
    const json& P = n->params.data;
    aitrack::DetectOptions o;
    o.minScore = std::clamp(P.value("detect_min_score", 0.5), 0.01, 1.0);
    o.maxCount = std::clamp((int)std::lround(P.value("detect_max", 10.0)), 1, 100);
    o.classes = aitrack::splitClasses(P.value("detect_classes", std::string()));
    const double frame = app.frame;
    const Format fmt = nodeFormatUI(app, n, frame);
    std::string config, working, display, view;
    displayOf(app, config, working, display, view);
    gDetect.node = name, gDetect.frame = frame, gDetect.W = fmt.width, gDetect.H = fmt.height;
    gDetect.error.clear(), gDetect.found.clear(), gDetect.device.clear(), gDetect.target.clear();
    gDetect.reported = false;
    gDetect.started = std::chrono::steady_clock::now();
    gDetect.running = true;
    App* ap = &app;
    gDetect.thread = std::thread([ap, name, dir, o, frame, config, working, display, view] {
        std::string err;
        std::vector<float> rgb, unused;
        bool ok = false;
        {
            ensureTrackEngine();
            std::shared_lock<std::shared_timed_mutex> lock(ap->compM);
            Node* t = ap->comp ? ap->comp->find(name) : nullptr;
            Node* src = t ? t->input(0) : nullptr;
            if (!src) err = "the AITracker or its input went away";
            else ok = aitrack::renderModelFrame(*gTrackEngine, src, frame, 0, config, working, display, view, unused, &err, nullptr,
                                                aitrack::RtDetrDetector::kSize, &rgb);
        }
        std::vector<aitrack::Detection> found;
        std::string device;
        if (ok) {
            // loaded for this frame only: released (VRAM freed) as soon as it has answered
            auto det = aitrack::RtDetrDetector::open(dir, onnx::Device::Auto, &err);
            if (!det) ok = false;
            else {
                ok = det->detect(rgb, o, found, &err);
                device = det->device();
                det->release();
            }
        }
        gDetect.error = ok ? "" : (err.empty() ? "detection failed" : err);
        gDetect.found = std::move(found);
        gDetect.device = device;
        gDetect.running = false;
    });
    app.message(name + ": finding subjects on frame " + std::to_string((int)frame) + "...");
    return true;
}

// Find on this frame: the AI Target's words, found by Florence-2 on this frame, become a point there.
bool startFindTarget(App& app, Node* n, const std::string& typed) {
    if (aiHidden()) {
        app.message(kAIHiddenNote);
        return false;
    }
    const std::string name = n->name;
    std::string target = typed.empty() ? n->params.data.value("ai_target", std::string()) : typed;
    while (!target.empty() && std::isspace((unsigned char)target.back())) target.pop_back();
    while (!target.empty() && std::isspace((unsigned char)target.front())) target.erase(target.begin());
    if (target.empty()) {
        app.message(name + ": type what to find in AI Target first (\"her nose\", \"the table\")");
        return false;
    }
    if (gDetect.running) {
        app.message(name + ": still finding (" + (gDetect.target.empty() ? std::string("Auto-Detect") : "\"" + gDetect.target + "\"") + ")");
        return false;
    }
    if (gRun.worker.running()) {
        app.message(name + ": wait for tracking to finish (or Esc) before finding the AI Target");
        return false;
    }
    if (!n->input(0)) {
        app.message(name + ": connect a plate to find the AI Target on");
        return false;
    }
    const std::string dir = aitrack::florenceModelDir();
    if (dir.empty()) {
        app.message(name + ": AI Target needs Florence-2 (florence2-base-ft) - download it in this node's ML section");
        return false;
    }
    if (gDetect.thread.joinable()) gDetect.thread.join();
    const double frame = app.frame;
    const Format fmt = nodeFormatUI(app, n, frame);
    std::string config, working, display, view;
    displayOf(app, config, working, display, view);
    gDetect.node = name, gDetect.frame = frame, gDetect.W = fmt.width, gDetect.H = fmt.height;
    gDetect.error.clear(), gDetect.found.clear(), gDetect.device.clear();
    gDetect.target = target;
    gDetect.reported = false;
    gDetect.started = std::chrono::steady_clock::now();
    gDetect.running = true;
    App* ap = &app;
    gDetect.thread = std::thread([ap, name, dir, target, frame, config, working, display, view] {
        std::string err;
        std::vector<float> rgb, unused;
        bool ok = false;
        {
            ensureTrackEngine();
            std::shared_lock<std::shared_timed_mutex> lock(ap->compM);
            Node* t = ap->comp ? ap->comp->find(name) : nullptr;
            Node* src = t ? t->input(0) : nullptr;
            if (!src) err = "the AITracker or its input went away";
            else ok = aitrack::renderModelFrame(*gTrackEngine, src, frame, 0, config, working, display, view, unused, &err, nullptr,
                                                aitrack::FlorenceGrounder::kSize, &rgb);
        }
        std::vector<aitrack::Detection> found;
        std::string device;
        if (ok) {
            try {  // loaded for this frame only: released (VRAM freed) as soon as it has answered
                auto g = aitrack::FlorenceGrounder::open(dir, onnx::Device::Auto, &err);
                if (!g) ok = false;
                else {
                    std::vector<aitrack::Grounding> got;
                    ok = g->ground(rgb, target, got, &err);
                    device = g->device();
                    g->release();
                    aitrack::NormBox box;
                    if (ok && aitrack::pickGrounding(got, box)) {
                        aitrack::Detection d;
                        d.label = target, d.score = 1, d.box = box;
                        found.push_back(d);
                    }
                }
            } catch (const std::exception& ex) {
                ok = false;
                err = ex.what();
            }
        }
        gDetect.error = ok ? "" : (err.empty() ? "the AI Target model failed" : err);
        gDetect.found = std::move(found);
        gDetect.device = device;
        gDetect.running = false;
    });
    app.message(name + ": finding \"" + target + "\" on frame " + std::to_string((int)frame) + " (Florence-2)...");
    return true;
}

bool aiTrackerDetecting() { return gDetect.running; }

void aiTrackerPoll(App& app) {
    if (!gDetect.reported && !gDetect.running) {
        if (gDetect.thread.joinable()) gDetect.thread.join();
        gDetect.reported = true;
        const std::string name = gDetect.node;
        const std::string target = gDetect.target;
        if (!gDetect.error.empty())
            app.message(name + (target.empty() ? ": Auto-Detect failed: " : ": finding \"" + target + "\" failed: ") + gDetect.error);
        else if (gDetect.found.empty())
            app.message(target.empty() ? name + ": Auto-Detect found no subjects (try a lower min score or other classes)"
                                       : name + ": couldn't find \"" + target + "\" on frame " + std::to_string((int)gDetect.frame) +
                                             " (try other words: \"the wooden table\", \"the man's head\")");
        else {
            const auto found = gDetect.found;
            const double f = gDetect.frame, W = gDetect.W, H = gDetect.H;
            Node* tn = app.comp ? app.comp->find(name) : nullptr;
            const int first = tn ? (int)aitrack::pointsOf(tn->params.data).size() : 0;
            app.checkpoint();
            editPoints(app, name, [found, f, W, H](json& q) {
                std::map<std::string, int> count;
                for (auto& p : q)
                    if (p.is_object()) {
                        const std::string nm = p.value("name", std::string());
                        const auto sp = nm.rfind(' ');
                        if (sp != std::string::npos) {
                            const int k = std::atoi(nm.c_str() + sp + 1);
                            int& c = count[nm.substr(0, sp)];
                            c = std::max(c, k);
                        }
                    }
                for (const auto& d : found) {
                    const aitrack::Vec2 c = d.box.center();  // top-first [0, 1] -> keyframe space (y up)
                    json p = aitrack::newPoint(q, f, r3(c.x * W), r3((1.0 - c.y) * H));
                    p["name"] = d.label + " " + std::to_string(++count[d.label]);
                    q.push_back(p);
                }
            });
            gS.sel.clear();
            for (int i = 0; i < (int)found.size(); ++i) gS.sel.insert(first + i);
            std::string m = name + ": Auto-Detect added " + std::to_string(found.size()) + (found.size() == 1 ? " point:" : " points:");
            if (!target.empty())
                m = name + ": found \"" + target + "\" on frame " + std::to_string((int)f) +
                    " and put a point on it (selected: the track buttons follow it)";
            for (size_t i = 0; target.empty() && i < found.size() && i < 6; ++i) {
                char b[80];
                std::snprintf(b, sizeof(b), "%s %s %d%%", i ? "," : "", found[i].label.c_str(), (int)std::lround(found[i].score * 100));
                m += b;
            }
            if (found.size() > 6) m += ", ...";
            if (!gDetect.device.empty()) m += " (on " + gDetect.device + ")";
            app.message(m);
        }
    }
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
        if (gRun.step && gRun.keyed > 0 && st.error.empty() && !st.cancelled) {
            app.frame = gRun.label == "backward" ? gRun.first : gRun.last;
            app.requestView();
        }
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
            char b[256];
            // with where the time went, so a slow track says whether it was the pictures, the model or the polish
            std::snprintf(b, sizeof(b), "tracked %s, %d frames on %s (%.0f ms a frame: picture %.0f, model %.0f, refine %.0f)",
                          gRun.label.c_str(), st.done, st.device.c_str(), st.msPerFrame, st.msFetch, st.msModel, st.msRefine);
            m += b;
            if (st.refineTried > 0) m += ", refined " + std::to_string(st.refined) + " of " + std::to_string(st.refineTried) + " point positions";
            if (gRun.smoothSigma > 0) m += ", smoothed";
        }
        if (!st.cuts.empty()) {
            m += "; cuts at frame";
            for (size_t i = 0; i < st.cuts.size() && i < 8; ++i) m += (i ? ", " : " ") + std::to_string((int)st.cuts[i]);
            if (st.cuts.size() > 8) m += " ...";
        }
        if (st.found + st.missed > 0) {
            m += "; AI Target found " + std::to_string(st.found) + " of " + std::to_string(st.found + st.missed) + " times";
            if (!st.grounderDevice.empty()) m += " (on " + st.grounderDevice + ")";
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
        app.message(gS.addArmed ? name + ": click in the viewer to place points (Esc: done)" : name + ": add point off");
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
    if (action == "ait_auto_detect") {
        startAutoDetect(app, n);
        return true;
    }
    if (action == "ait_find_target") {
        startFindTarget(app, n);
        return true;
    }
    if (action == "ait_cancel") {
        if (gRun.worker.running()) gRun.worker.cancel();
        return true;
    }
    return false;
}

}  // namespace strata::ui
