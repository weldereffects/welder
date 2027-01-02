// Audio on the timeline: the comp's audio tracks (Project > audio) and its Audio nodes (a sound file
// dropped on the node graph, #272) drawn as waveform lanes under the transport, and played in sync while the viewer plays
// forwards. The picture is the master: when frames take longer than real time the sound jumps to
// stay with them.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <optional>
#include <unordered_map>

#include "App.h"
#include "Panels.h"
#include "core/Audio.h"
#include "nodes/NodeUtils.h"
#include "imgui.h"
#include "imgui_internal.h"

namespace strata::ui {

namespace {

audio::Player& player() {
    static audio::Player p;
    return p;
}

double gainOf(double db) { return std::pow(10.0, db / 20.0); }

std::shared_ptr<const audio::Clip> clipFor(App& app, const Comp::Project::AudioTrack& t) {
    std::string err;
    auto c = audio::load(app.comp->resolvePath(t.path), &err);
    static std::string lastErr;
    if (!c && err != lastErr) app.message("Audio: " + err);
    if (!c) lastErr = err;
    return c;
}

// A file name cut to fit `w` pixels with "..." in the middle (#166: long names ran into the controls).
std::string fitName(const std::string& s, float w) {
    if (ImGui::CalcTextSize(s.c_str()).x <= w) return s;
    size_t keepL = s.size() / 2, keepR = s.size() - keepL;
    while (keepL + keepR > 2) {
        if (keepL >= keepR) --keepL;
        else --keepR;
        const std::string t = s.substr(0, keepL) + "..." + s.substr(s.size() - keepR);
        if (ImGui::CalcTextSize(t.c_str()).x <= w) return t;
    }
    return "...";
}

// What plays: the project's own tracks, then the Audio nodes that play with the timeline.
struct Lane {
    Comp::Project::AudioTrack t;
    size_t index = 0;  // of the project's track
    std::string node;  // or the node it is
};
std::vector<Lane> lanesOf(const Comp& c) {
    std::vector<Lane> r;
    for (size_t i = 0; i < c.project.audio.size(); ++i) r.push_back({c.project.audio[i], i, ""});
    for (const auto& n : c.nodes) {
        if (n->type != "Audio" || n->disabled() || !n->params.flag("play", true) || n->params.str("file", "").empty()) continue;
        Lane l;
        l.node = n->name;
        l.t.path = n->params.str("file", "");
        l.t.start = n->params.num("start", 0, 1);
        l.t.gainDb = n->params.num("gain", 0, 0);
        l.t.mute = n->params.flag("mute", false);
        r.push_back(l);
    }
    return r;
}
// Change a lane's start or mute, wherever it is kept.
void setLane(App& app, const Lane& l, std::optional<double> start, std::optional<bool> mute) {
    app.edit([l, start, mute](Comp& c) {
        if (l.node.empty()) {
            if (l.index >= c.project.audio.size()) return;
            if (start) c.project.audio[l.index].start = *start;
            if (mute) c.project.audio[l.index].mute = *mute;
        } else if (Node* n = c.find(l.node)) {
            if (start) n->params.data["start"] = *start;
            if (mute) n->params.data["mute"] = *mute;
            n->paramsChanged();
        }
    });
}

}  // namespace

void addAudioTrack(App& app, const std::string& path) {
    const double start = app.comp->firstFrame;
    app.checkpoint();
    app.edit([path, start](Comp& c) {
        Comp::Project::AudioTrack t;
        t.path = path;
        t.start = start;
        c.project.audio.push_back(std::move(t));
    });
}

void tickAudio(App& app, UiState& ui) {
    audio::Player& p = player();
    Comp& c = *app.comp;
    const double fps = std::max(1.0, c.fps);
    // what's audible: rebuilt when the tracks change
    static std::string builtFor;
    std::string key = std::to_string((uintptr_t)&c) + "|" + std::to_string(fps);
    const auto lanes = lanesOf(c);
    for (const auto& [t, i_, n_] : lanes)
        key += "|" + t.path + "@" + std::to_string(t.start) + "/" + std::to_string(t.gainDb) + (t.mute ? "m" : "");
    if (key != builtFor) {
        builtFor = key;
        std::vector<audio::Player::Source> src;
        for (const auto& [t, i_, n_] : lanes)
            if (!t.mute)
                if (auto clip = clipFor(app, t)) src.push_back({clip, t.start / fps, (float)gainOf(t.gainDb)});
        p.setSources(std::move(src));
    }
    bool want = app.playing && app.playDir > 0 && !ui.audioMute && std::any_of(lanes.begin(), lanes.end(), [](auto& l) { return !l.t.mute; });
    // Quiet while the picture can't keep up (the playback cache still filling, a heavy comp): the
    // sound would only stutter as it keeps lining up with the frames. It comes in once playback
    // runs at the fps, with a little slack each way so it doesn't flicker on and off (#166).
    static bool fullSpeed = false;
    if (!app.playing) fullSpeed = false;
    else {
        const double now = ImGui::GetTime();
        const bool stalled = ui.lastAdvance > 0 && now - ui.lastAdvance > 2.5 / fps;
        if (stalled || (ui.measuredFps > 0 && ui.measuredFps < fps * 0.85)) fullSpeed = false;
        else if (ui.measuredFps >= fps * 0.95) fullSpeed = true;
    }
    if (ui.audioFullSpeedOnly && !fullSpeed) want = false;
    if (!want) {
        if (p.playing()) p.stop();
        return;
    }
    const double t = app.frame / fps;
    // started, or the sound and the picture drifted more than two frames apart (slow frames, a loop): line up
    if (!p.playing() || std::fabs(p.time() - t) > 2.0 / fps) {
        static bool warned = false;
        if (!p.play(t) && !warned) {
            warned = true;
            app.message("Audio: " + p.error());
        }
    }
}

float audioLanesHeight(const App& app, const UiState& ui) {
    const size_t n = app.comp ? lanesOf(*app.comp).size() : 0;
    return n ? (float)n * (ui.audioLaneH + 2) + ImGui::GetStyle().ItemSpacing.y : 0.0f;
}

void drawAudioLanes(App& app, UiState& ui, ImVec2 labelPos, float labelW, float x0, float x1, float y, int first, int last,
                    float margin) {
    Comp& c = *app.comp;
    const auto lanes = lanesOf(c);
    if (lanes.empty()) return;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const double fps = std::max(1.0, c.fps);
    const float rw = x1 - x0;
    const float ppf = (float)((rw - 2 * margin) / std::max(1, last - first));
    auto xOf = [&](double fr) { return x0 + margin + (float)(fr - first) * ppf; };
    auto frameAt = [&](float x) { return first + (x - x0 - margin) / std::max(1e-6f, ppf); };
    const float H = ui.audioLaneH;
    static int sliding = -1;
    static double slideFrom = 0, slideStart = 0;
    for (size_t i = 0; i < lanes.size(); ++i) {
        const Lane& lane = lanes[i];
        const auto& t = lane.t;
        ImGui::PushID((int)i);
        const float ty = y + (float)i * (H + 2);
        // the label: the file's name; click it to mute
        const std::string name = std::filesystem::path(t.path).filename().string();
        ImGui::SetCursorScreenPos(ImVec2(labelPos.x, ty));
        ImGui::PushStyleColor(ImGuiCol_Text, t.mute ? IM_COL32(120, 120, 120, 255) : IM_COL32(200, 200, 200, 255));
        if (ImGui::Button((name + "##lbl").c_str(), ImVec2(labelW, std::min(H, ImGui::GetFrameHeight())))) {
            const bool m = !t.mute;
            app.checkpoint();
            setLane(app, lane, {}, m);
        }
        ImGui::PopStyleColor();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s\nclick to %s", t.path.c_str(), t.mute ? "unmute" : "mute");
        // the lane: the waveform where the sound sits on the timeline
        dl->AddRectFilled(ImVec2(x0, ty), ImVec2(x1, ty + H), IM_COL32(30, 34, 38, 255), 2);
        auto clip = clipFor(app, t);
        const ImU32 wave = t.mute ? IM_COL32(90, 100, 110, 255) : IM_COL32(90, 190, 160, 255);
        if (clip) {
            const double startFr = t.start, endFr = t.start + clip->seconds() * fps;
            const float a = std::max(x0, xOf(startFr)), b = std::min(x1, xOf(endFr));
            if (b > a) dl->AddRectFilled(ImVec2(a, ty), ImVec2(b, ty + H), IM_COL32(38, 46, 50, 255));
            const float mid = ty + H * 0.5f, g = (float)gainOf(t.gainDb);
            for (float px = std::floor(a); px < b; px += 1) {
                const double fr = frameAt(px), sec = (fr - t.start) / fps;
                const float pk = std::min(1.0f, audio::peak(*clip, sec, sec + 1.0 / (ppf * fps)) * g);
                const float h = std::max(0.5f, pk * (H * 0.5f - 1));
                dl->AddLine(ImVec2(px + 0.5f, mid - h), ImVec2(px + 0.5f, mid + h), wave);
            }
        } else
            dl->AddText(ImVec2(x0 + 6, ty + 2), IM_COL32(220, 120, 100, 255), "can't read this file");
        // the current frame through it
        const int f = (int)std::lround(app.frame);
        if (f >= first && f <= last) dl->AddLine(ImVec2(std::round(xOf(f)) + 0.5f, ty), ImVec2(std::round(xOf(f)) + 0.5f, ty + H), IM_COL32(255, 160, 40, 200), 1.5f);
        // click / drag: scrub; Shift+drag: slide the sound along the timeline; right-click: options
        ImGui::SetCursorScreenPos(ImVec2(x0, ty));
        ImGui::InvisibleButton("##lane", ImVec2(std::max(1.0f, rw), H - 3));
        const float mx = ImGui::GetIO().MousePos.x;
        if (ImGui::IsItemActivated() && ImGui::GetIO().KeyShift) {
            sliding = (int)i;
            slideFrom = frameAt(mx);
            slideStart = t.start;
            app.checkpoint();
        }
        if (ImGui::IsItemActive()) {
            if (sliding == (int)i) {
                const double ns = std::round(slideStart + frameAt(mx) - slideFrom);
                if (ns != t.start) setLane(app, lane, ns, {});
            } else {
                const int nf = std::clamp((int)std::lround(frameAt(mx)), first, last);
                if (nf != (int)app.frame) {
                    app.frame = nf;
                    app.requestView();
                }
            }
        }
        if (ImGui::IsItemDeactivated()) sliding = -1;
        if (ImGui::IsItemHovered() && sliding < 0)
            ImGui::SetTooltip("%s: starts at frame %g%s\nShift+drag to slide it, right-click for options", name.c_str(), t.start,
                              t.mute ? " (muted)" : "");
        if (ImGui::BeginPopupContextItem("##audiomenu")) {
            const double cur = std::round(app.frame);
            if (ImGui::MenuItem("Start at the current frame")) {
                app.checkpoint();
                setLane(app, lane, cur, {});
            }
            if (ImGui::MenuItem("Mute", nullptr, t.mute)) {
                const bool m = !t.mute;
                app.checkpoint();
                setLane(app, lane, {}, m);
            }
            if (!lane.node.empty()) {
                if (ImGui::MenuItem("Hide this lane (the node stays)")) {
                    app.checkpoint();
                    app.edit([name = lane.node](Comp& cc) {
                        if (Node* n = cc.find(name)) n->params.data["play"] = false, n->paramsChanged();
                    });
                }
            } else if (ImGui::MenuItem("Remove")) {
                app.checkpoint();
                app.edit([i = lane.index](Comp& cc) { if (i < cc.project.audio.size()) cc.project.audio.erase(cc.project.audio.begin() + (long)i); });
            }
            ImGui::EndPopup();
        }
        // the lane's bottom edge: drag to make every lane taller or shorter
        ImGui::SetCursorScreenPos(ImVec2(x0, ty + H - 3));
        ImGui::InvisibleButton("##edge", ImVec2(std::max(1.0f, rw), 5));
        if (ImGui::IsItemHovered() || ImGui::IsItemActive()) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
        if (ImGui::IsItemActive()) ui.audioLaneH = std::clamp(ui.audioLaneH + ImGui::GetIO().MouseDelta.y, 18.0f, 200.0f);
        ImGui::PopID();
    }
}

// A drag field over a value that lives in the comp, which only changes once the drag ends. While
// the field is being dragged it shows its own copy: re-reading the comp's value every frame threw
// each frame's movement away, so the field looked draggable but never changed (#166).
static std::unordered_map<ImGuiID, double> gHeldDrag;
template <class T>
static void heldValue(const char* label, T& v) {
    const ImGuiID id = ImGui::GetID(label);
    auto it = gHeldDrag.find(id);
    if (it == gHeldDrag.end()) return;
    if (ImGui::GetActiveID() == id) v = (T)it->second;
    else gHeldDrag.erase(it);
}
template <class T>
static void keepHeld(const char* label, T v) {
    if (ImGui::IsItemActive()) gHeldDrag[ImGui::GetID(label)] = (double)v;
    else gHeldDrag.erase(ImGui::GetID(label));
}

void drawAudioSection(App& app, UiState& ui) {
    Comp& c = *app.comp;
    for (size_t i = 0; i < c.project.audio.size(); ++i) {
        const auto& t = c.project.audio[i];
        ImGui::PushID((int)i);
        ImGui::AlignTextToFramePadding();
        const float nameW = ImGui::GetFontSize() * 10;
        ImGui::TextUnformatted(fitName(std::filesystem::path(t.path).filename().string(), nameW).c_str());
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", t.path.c_str());
        ImGui::SameLine(nameW + ImGui::GetStyle().ItemSpacing.x * 2);
        double st = t.start;
        ImGui::SetNextItemWidth(70.0f * theme().uiScale);
        const double lo = -1e6, hi = 1e6;
        heldValue("start##s", st);
        ImGui::DragScalar("start##s", ImGuiDataType_Double, &st, 0.25f, &lo, &hi, "%g");  // drag, or double-click to type
        keepHeld("start##s", st);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("The frame the sound starts on. Drag, or double-click to type.");
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            app.checkpoint();
            app.edit([i, st](Comp& cc) { if (i < cc.project.audio.size()) cc.project.audio[i].start = st; });
        }
        ImGui::SameLine();
        float g = (float)t.gainDb;
        ImGui::SetNextItemWidth(70.0f * theme().uiScale);
        heldValue("dB##g", g);
        ImGui::DragFloat("dB##g", &g, 0.1f, -60, 24, "%.1f");
        keepHeld("dB##g", g);
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            app.checkpoint();
            app.edit([i, g](Comp& cc) { if (i < cc.project.audio.size()) cc.project.audio[i].gainDb = g; });
        }
        ImGui::SameLine();
        bool m = t.mute;
        if (ImGui::Checkbox("mute", &m)) {
            app.checkpoint();
            app.edit([i, m](Comp& cc) { if (i < cc.project.audio.size()) cc.project.audio[i].mute = m; });
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("x")) {
            app.checkpoint();
            app.edit([i](Comp& cc) { if (i < cc.project.audio.size()) cc.project.audio.erase(cc.project.audio.begin() + (long)i); });
        }
        ImGui::PopID();
    }
    if (ImGui::SmallButton("+ audio file"))
        openFileDialog(ui, "Add audio", false, {".wav", ".flac", ".mp3"}, [&app](const std::string& p) { addAudioTrack(app, p); });
    ImGui::SameLine();
    ImGui::Checkbox("mute all", &ui.audioMute);
    ImGui::SameLine();
    ImGui::Checkbox("only at full speed", &ui.audioFullSpeedOnly);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Keep the sound off while playback runs slower than the fps, as when the playback cache is still\n"
                          "filling, and bring it in once frames play at full speed");
    ImGui::TextDisabled("Plays while the viewer plays forwards. A sound file dropped on the node graph becomes an Audio node,\n"
                        "which plays too and can drive knobs with its loudness.");
}

}  // namespace strata::ui
