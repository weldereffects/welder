// The controls the tracking nodes share in Properties (see TrackControls.h).
#include "TrackControls.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <map>

#include "PanelKit.h"
#include "Panels.h"
#include "imgui.h"
#include "nodes/Track.h"
#include "nodes/ai_tracker/AITrackerNode.h"

namespace strata::ui::trackui {

namespace {

std::map<std::string, ImVec2> gDrawn;  // (tests: buttonAt)

// The button (or menu row) just drawn is `label`.
void drawn(const char* label) {
    static const bool keep = std::getenv("STRATA_TEST_KEYS") != nullptr;
    if (!keep) return;
    const ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
    gDrawn[label] = ImVec2((a.x + b.x) / 2, (a.y + b.y) / 2);
}

void tip(const std::string& t) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", t.c_str());
}

// The next button on this row, or on a new one when it won't fit.
void next(const char* label) {
    ImGui::SameLine();
    if (ImGui::GetContentRegionAvail().x >= ImGui::CalcTextSize(label, nullptr, true).x + 2 * ImGui::GetStyle().FramePadding.x) return;
    ImGui::NewLine();
    kit::skipLabel();
}

// An AITracker's own MatchMove / Stabilize as a Transform's values, about its first point.
track::Solve aiSolve(json params, bool stabilize, double ref, double f, double par) {
    track::Solve s;
    params["output"] = stabilize ? "Stabilize" : "MatchMove";
    params["reference_frame"] = ref;
    double m[9];
    if (!aitrack::outputMatrix(params, f, m, ref, par)) return s;
    for (auto& p : aitrack::pointsOf(params)) {
        const aitrack::PointSample r = aitrack::sampleAt(p, ref);
        if (!r.ok || !p.value("enabled", true)) continue;
        s.ok = true;
        s.cx = r.x, s.cy = r.y;
        s.tx = m[0] * r.x + m[1] * r.y + m[2] - r.x;
        s.ty = m[3] * r.x + m[4] * r.y + m[5] - r.y;
        s.rotate = std::atan2(m[3] / par, m[0]) * 180.0 / M_PI;
        s.scale = std::hypot(m[0], m[3] / par);
        s.par = par;
        break;
    }
    return s;
}

}  // namespace

bool buttonAt(const std::string& label, float& x, float& y) {
    auto it = gDrawn.find(label);
    if (it == gDrawn.end()) return false;
    x = it->second.x, y = it->second.y;
    return true;
}

bool armButton(const char* label, bool armed, const char* text) {
    if (armed) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.85f, 0.55f, 0.2f, 1));
    const bool pressed = ImGui::Button(label);
    if (armed) ImGui::PopStyleColor();
    drawn(label);
    tip(text);
    return pressed;
}

void transportRows(App& app, const Transport& t) {
    ImGui::Spacing();
    ImGui::SeparatorText("Track");
    kit::rowLabel("track");
    const bool off = t.running || !t.can;
    auto go = [&](const char* label, int dir, bool all, const std::string& text) {
        ImGui::BeginDisabled(off);
        if (ImGui::Button(label)) t.track(dir, all);
        drawn(label);
        ImGui::EndDisabled();
        tip(text);
    };
    go("|<<", -1, true, "Track " + t.what + " backward to the start (Z)");
    next("<");
    go("<", -1, false, "Track one frame back (X)");
    next("stop");
    ImGui::BeginDisabled(!t.running);
    if (ImGui::Button("stop")) t.stop();
    ImGui::EndDisabled();
    tip("Stop tracking (Esc). The frames tracked so far stay");
    next(">");
    go(">", 1, false, "Track one frame forward (C)");
    next(">>|");
    go(">>|", 1, true, "Track " + t.what + " forward to the end (V)");
    next("both ways");
    go("both ways", 0, true, "Track " + t.what + " from this frame forward to the end, and backward to the start");
    next("range...");
    static int from = 1, to = 100;
    ImGui::BeginDisabled(off);
    if (ImGui::Button("range...")) {
        from = (int)std::lround(app.frame);
        to = (int)std::lround(app.visibleRange().second);
        ImGui::OpenPopup("##trackrange");
    }
    ImGui::EndDisabled();
    tip("Track from one frame to another");
    if (ImGui::BeginPopup("##trackrange")) {
        ImGui::SetNextItemWidth(80.0f * theme().uiScale);
        ImGui::InputInt("from", &from, 0, 0);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(80.0f * theme().uiScale);
        ImGui::InputInt("to", &to, 0, 0);
        ImGui::SameLine();
        if (ImGui::Button("track")) {
            app.frame = from;
            t.range(from, to);
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
    if (t.running && t.total > 0) {
        kit::skipLabel();
        ImGui::ProgressBar((float)t.done / t.total, ImVec2(220.0f * theme().uiScale, 0));
    }
}

void referenceRow(App& app, double ref, bool has, const char* text, const std::function<void(double)>& set) {
    kit::rowLabel("reference frame", text);
    ImGui::BeginDisabled(!has);
    double v = ref;
    ImGui::SetNextItemWidth(70.0f * theme().uiScale);
    ImGui::InputDouble("##ref", &v, 0, 0, "%g");
    if (ImGui::IsItemDeactivatedAfterEdit() && v != ref) set(v);
    tip(text);
    next("set to current frame");
    if (ImGui::Button("set to current frame")) set(std::round(app.frame));
    drawn("set to current frame");
    tip("Make the frame you're on the reference frame");
    next("go to");
    if (ImGui::Button("go to")) {
        app.frame = ref;
        app.requestView();
    }
    drawn("go to");
    tip("Go to the reference frame");
    ImGui::EndDisabled();
}

void keyRow(const KeyRow& k) {
    kit::rowLabel("keys");
    ImGui::BeginDisabled(!k.can);
    bool first = true;
    auto button = [&](const char* label, const std::string& text) {
        if (!first) next(label);
        first = false;
        const bool pressed = ImGui::Button(label);
        drawn(label);
        tip(text);
        return pressed;
    };
    if (k.set && button("set key", "Key " + k.what + " here, where they are on this frame")) k.set();
    if (k.del && button("delete key", "Delete the key " + k.what + " have on this frame")) k.del();
    if (button("clear all", "Clear every key of " + k.what)) k.clear(0);
    if (button("clear <", "Clear the keys before this frame")) k.clear(-1);
    if (button("clear >", "Clear the keys after this frame")) k.clear(1);
    ImGui::EndDisabled();
}

int exportMenu(const std::vector<const char*>& choices, int& choice, const char* text) {
    ImGui::Spacing();
    ImGui::SeparatorText("Export");
    choice = std::clamp(choice, 0, (int)choices.size() - 1);
    ImGui::SetNextItemWidth(300.0f * theme().uiScale);
    const bool open = kit::beginComboFlat("##export", choices[choice]);
    if (!open) drawn("export menu");
    if (open) {
        for (int k = 0; k < (int)choices.size(); ++k) {
            if (ImGui::Selectable(choices[k], choice == k)) choice = k;
            drawn(choices[k]);
        }
        ImGui::EndCombo();
    }
    ImGui::SameLine();
    const bool create = ImGui::Button("create", ImVec2(100 * theme().uiScale, 0));
    drawn("create");
    tip(text);
    return create ? choice : -1;
}

// An Empty on each of these tracks' points: a 2D null whose position follows the track point
// (pattern centre plus its offset) on every tracked frame, as keys. Something to link other
// nodes to (Empty1.position), parked beside the Tracker.
void addEmpties(App& app, Node* n, const json& tracks, const std::vector<int>& which) {
    if (!n) return;
    if (which.empty()) {
        app.message("select a point first: it gets the Empty");
        return;
    }
    struct Made { std::string base; json params; json ui; };
    std::vector<Made> made;
    int row = 0;
    for (int i : which) {
        if (i < 0 || i >= (int)tracks.size()) continue;
        const json& t = tracks[i];
        json kx = {{"keys", json::array()}, {"interp", "linear"}}, ky = kx;
        for (double f : track::trackedFrames(json::array({t}))) {
            auto k = track::sampleAt(t, f);
            if (!k) continue;
            auto [ox, oy] = track::offsetAt(t, f);
            kx["keys"].push_back({f, std::round((k->x + ox) * 1000) / 1000});
            ky["keys"].push_back({f, std::round((k->y + oy) * 1000) / 1000});
        }
        if (kx["keys"].empty()) continue;
        const std::string tn = t.value("name", "track " + std::to_string(i + 1));
        json params = {{"position", {kx, ky}}, {"follows", n->name + " / " + tn}};
        json uij = {{"x", n->ui.value("x", 0.0) + 140}, {"y", n->ui.value("y", 0.0) + 50.0 * row++}};
        made.push_back({"Empty", params, uij});
    }
    if (made.empty()) {
        app.message("Empty: the selected points have no tracked frames yet");
        return;
    }
    app.checkpoint();
    app.edit([&app, made](Comp& c) {
        std::set<std::string> names;
        for (auto& m : made)
            if (Node* e = c.addNode("Empty", "", m.params, m.ui)) names.insert(e->name);
        app.selection = names;
        app.message("placed " + std::to_string(names.size()) + " Empty node(s) on the selected point(s)");
    });
}

void emptyRows(App& app, Node* n, const json& tracks, const std::set<int>& sel) {
    ImGui::Spacing();
    ImGui::SeparatorText("Empty");
    ImGui::BeginDisabled(sel.empty());
    if (ImGui::Button("place on selected")) addEmpties(app, n, tracks, std::vector<int>(sel.begin(), sel.end()));
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("A 2D null on each selected point that follows it (baked keys), to link other nodes to");
    {  // no Empty needed: any knob can read a point straight from the node (live, follows re-tracking)
        std::string tn = n->type == aitrack::kType ? "point_1" : "track_1";
        const int first = sel.empty() ? 0 : *sel.begin();
        if (first >= 0 && first < (int)tracks.size()) {
            tn = tracks[first].value("name", "track " + std::to_string(first + 1));
            for (char& ch : tn)
                if (!std::isalnum((unsigned char)ch)) ch = '_';
        }
        ImGui::TextDisabled("or link a knob straight to one: %s.%s.x / .y", n->name.c_str(), tn.c_str());
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Any knob's expression can read a point from this node, live (it follows when you\n"
                              "track again): e.g. a Transform's translate x = %s.%s.x. Outside the tracked frames it holds\n"
                              "the first / last position.", n->name.c_str(), tn.c_str());
    }
}

void exportRows(App& app, Node* n, const json& tracks, const std::set<int>& sel, double ref, int& picked) {
    static const std::vector<const char*> kExports = {"FourPoint (use current frame)", "FourPoint (use transform ref frame)", "FourPoint (stabilize)",
                                     "Transform (stabilize)",           "Transform (match-move)",                "Transform (remove jitter)",
                                     "Transform (add jitter)",          "ReferenceLink (match-move, live)",      "ReferenceLink (stabilize, live)"};
    const int pick = exportMenu(kExports, picked,
                                "Make the chosen node beside this one. FourPoint uses four points: the selected ones, or the first four enabled.\n"
                                "The Transform and FourPoint exports are baked (keys on every frame); ReferenceLink follows this node live.");
    if (pick < 0) return;
    const double frame = app.frame;
    const std::string choice = kExports[pick];
    if (choice.rfind("ReferenceLink", 0) == 0) {
        addReferenceLink(app, n, choice.find("stabilize") != std::string::npos);
        return;
    }
    if (choice.rfind("Transform", 0) == 0) {
        const std::string mode = choice.find("stabilize") != std::string::npos ? "stabilize"
                                 : choice.find("remove") != std::string::npos  ? "remove jitter"
                                 : choice.find("add") != std::string::npos     ? "add jitter"
                                                                               : "match-move";
        const bool ai = n->type == aitrack::kType;
        const double par = nodeAspectUI(app, n, ref);
        const json moving = ai ? aitrack::motionTracks(n->params.data, par) : tracks;
        json p = n->params.data;
        p["tracks"] = moving;
        p["transform"] = mode;
        p["reference_frame"] = ref;
        auto frames = track::trackedFrames(moving);
        if (frames.empty()) {
            app.message("export: no tracked frames");
            return;
        }
        json tx = {{"keys", json::array()}, {"interp", "linear"}}, ty = tx, rot = tx, sc = tx;
        double cx = 0, cy = 0, turned = 0;
        int got = 0;
        for (double f : frames) {
            track::Solve sh;
            if (ai && (mode == "stabilize" || mode == "match-move")) sh = aiSolve(n->params.data, mode == "stabilize", ref, f, par);
            else track::trackerTransform(p, f, &sh, par);
            if (!sh.ok) continue;
            if (got) sh.rotate += 360 * std::round((turned - sh.rotate) / 360);  // on past 180 degrees, not back round
            turned = sh.rotate;
            if (!got) {
                cx = sh.cx;
                cy = sh.cy;
            }
            // about the first frame's pivot
            const double dxp = cx - sh.cx, dyp = cy - sh.cy;
            const double r = sh.rotate * M_PI / 180.0, c = std::cos(r) * sh.scale, s = std::sin(r) * sh.scale;
            const double ax = sh.cx + sh.tx + c * dxp - s * dyp / par - cx, ay = sh.cy + sh.ty + s * par * dxp + c * dyp - cy;
            tx["keys"].push_back({f, std::round(ax * 1000) / 1000});
            ty["keys"].push_back({f, std::round(ay * 1000) / 1000});
            rot["keys"].push_back({f, std::round(sh.rotate * 10000) / 10000});
            sc["keys"].push_back({f, std::round(sh.scale * 100000) / 100000});
            ++got;
        }
        if (!got) {
            app.message("export: nothing to solve (is anything enabled, with T, R or S on?)");
            return;
        }
        json params = {{"translate", {tx, ty}}, {"rotate", rot}, {"scale", sc}, {"center", {cx, cy}}};
        json uij = {{"x", n->ui.value("x", 0.0) + 140}, {"y", n->ui.value("y", 0.0)}};
        app.checkpoint();
        app.edit([&app, params, uij, mode](Comp& c) {
            Node* t = c.addNode("Transform", "Transform", params, uij);
            app.selection = {t->name};
            app.message("exported " + t->name + " (" + mode + ")");
        });
        return;
    }
    // FourPoint
    std::vector<int> use(sel.begin(), sel.end());
    if (use.size() != 4) {
        use.clear();
        for (int i = 0; i < (int)tracks.size() && use.size() < 4; ++i)
            if (tracks[i].value("enabled", true)) use.push_back(i);
    }
    if (use.size() != 4) {
        app.message("FourPoint export needs four points (select four, or have four enabled)");
        return;
    }
    const bool stabilize = choice.find("stabilize") != std::string::npos;
    const double fromFrame = choice.find("current frame") != std::string::npos ? frame : ref;
    json params = {{"invert", stabilize}};
    // The corners follow the corner pin solved from all the pin tracks (the four chosen ones, plus
    // any other enabled T tracks): frames where a corner was lost still get a corner, and extra
    // tracks on the surface steady it. Not on the surface? Turn their T off.
    std::vector<int> pins = track::pinTracks(tracks);
    for (int i : use)
        if (std::find(pins.begin(), pins.end(), i) == pins.end()) pins.push_back(i);
    std::array<std::pair<double, double>, 4> from;
    for (int k = 0; k < 4; ++k) {
        const json& t = tracks[use[k]];
        auto p = track::positionAt(t, fromFrame);
        if (!p) {
            app.message("FourPoint export: " + t.value("name", "track") + " has no position on frame " + std::to_string((int)fromFrame));
            return;
        }
        from[k] = *p;
        params["from" + std::to_string(k + 1)] = {p->first, p->second};
    }
    const double par = nodeAspectUI(app, n, fromFrame);
    std::array<json, 8> curves;
    for (auto& cv : curves) cv = {{"keys", json::array()}, {"interp", "linear"}};
    int lost = 0;
    for (double f : track::trackedFrames(tracks)) {
        track::Fit fit = track::pinSolve(tracks, fromFrame, f, &pins, 0, par);
        if (!fit.ok) continue;
        if (fit.model < 4) ++lost;
        for (int k = 0; k < 4; ++k) {
            double x, y;
            if (auto own = track::trackedAt(tracks[use[k]], f); own && pins.size() == 4) {  // exactly four: their own positions
                x = own->first;
                y = own->second;
            } else {
                fit.H.apply(from[k].first, from[k].second, x, y);
            }
            curves[2 * k]["keys"].push_back({f, std::round(x * 1000) / 1000});
            curves[2 * k + 1]["keys"].push_back({f, std::round(y * 1000) / 1000});
        }
    }
    for (int k = 0; k < 4; ++k) params["to" + std::to_string(k + 1)] = {curves[2 * k], curves[2 * k + 1]};
    json uij = {{"x", n->ui.value("x", 0.0) + 140}, {"y", n->ui.value("y", 0.0) + 40}};
    app.checkpoint();
    app.edit([&app, params, uij, lost](Comp& c) {
        Node* t = c.addNode("FourPoint", "FourPoint", params, uij);
        app.selection = {t->name};
        app.message("exported " + t->name +
                    (lost ? " (" + std::to_string(lost) + " frames had fewer than four points: solved from the rest)" : ""));
    });
}

}  // namespace strata::ui::trackui
