// Audio on the timeline: the comp's audio tracks (Project > audio, or a sound file dropped on the
// window) drawn as waveform lanes under the transport, and played in sync while the viewer plays
// forwards. The picture is the master: when frames take longer than real time the sound jumps to
// stay with them.
#include <algorithm>
#include <cmath>
#include <filesystem>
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
    for (const auto& t : c.project.audio)
        key += "|" + t.path + "@" + std::to_string(t.start) + "/" + std::to_string(t.gainDb) + (t.mute ? "m" : "");
    if (key != builtFor) {
        builtFor = key;
        std::vector<audio::Player::Source> src;
        for (const auto& t : c.project.audio)
            if (!t.mute)
                if (auto clip = clipFor(app, t)) src.push_back({clip, t.start / fps, (float)gainOf(t.gainDb)});
        p.setSources(std::move(src));
    }
    bool want = app.playing && app.playDir > 0 && !ui.audioMute && std::any_of(c.project.audio.begin(), c.project.audio.end(), [](auto& t) { return !t.mute; });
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
    const size_t n = app.comp ? app.comp->project.audio.size() : 0;
    return n ? (float)n * (ui.audioLaneH + 2) + ImGui::GetStyle().ItemSpacing.y : 0.0f;
}

void drawAudioLanes(App& app, UiState& ui, ImVec2 labelPos, float labelW, float x0, float x1, float y, int first, int last,
                    float margin) {
    Comp& c = *app.comp;
    if (c.project.audio.empty()) return;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const double fps = std::max(1.0, c.fps);
    const float rw = x1 - x0;
    const float ppf = (float)((rw - 2 * margin) / std::max(1, last - first));
    auto xOf = [&](double fr) { return x0 + margin + (float)(fr - first) * ppf; };
    auto frameAt = [&](float x) { return first + (x - x0 - margin) / std::max(1e-6f, ppf); };
    const float H = ui.audioLaneH;
    static int sliding = -1;
    static double slideFrom = 0, slideStart = 0;
    for (size_t i = 0; i < c.project.audio.size(); ++i) {
        const auto& t = c.project.audio[i];
        ImGui::PushID((int)i);
        const float ty = y + (float)i * (H + 2);
        // the label: the file's name; click it to mute
        const std::string name = std::filesystem::path(t.path).filename().string();
        ImGui::SetCursorScreenPos(ImVec2(labelPos.x, ty));
        ImGui::PushStyleColor(ImGuiCol_Text, t.mute ? IM_COL32(120, 120, 120, 255) : IM_COL32(200, 200, 200, 255));
        if (ImGui::Button((name + "##lbl").c_str(), ImVec2(labelW, std::min(H, ImGui::GetFrameHeight())))) {
            const bool m = !t.mute;
            app.checkpoint();
            app.edit([i, m](Comp& cc) { if (i < cc.project.audio.size()) cc.project.audio[i].mute = m; });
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
                if (ns != t.start) app.edit([i, ns](Comp& cc) { if (i < cc.project.audio.size()) cc.project.audio[i].start = ns; });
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
                app.edit([i, cur](Comp& cc) { if (i < cc.project.audio.size()) cc.project.audio[i].start = cur; });
            }
            if (ImGui::MenuItem("Mute", nullptr, t.mute)) {
                const bool m = !t.mute;
                app.checkpoint();
                app.edit([i, m](Comp& cc) { if (i < cc.project.audio.size()) cc.project.audio[i].mute = m; });
            }
            if (ImGui::MenuItem("Remove")) {
                app.checkpoint();
                app.edit([i](Comp& cc) { if (i < cc.project.audio.size()) cc.project.audio.erase(cc.project.audio.begin() + (long)i); });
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
        ImGui::SetNextItemWidth(70);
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
        ImGui::SetNextItemWidth(70);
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
    ImGui::TextDisabled("Plays while the viewer plays forwards. Dropping a sound file on the window adds it too.");
}

// ---------------------------------------------------------------- edit mode
// The viewed shot (its play range) cut between the shots before and after it, as an AppendClip the
// viewer shows with the timeline on its range. Leaving takes those nodes out and puts the view back.
void toggleEditMode(App& app, UiState& ui) {
    Comp& c = *app.comp;
    if (ui.editMode) {
        ui.editMode = false;
        const std::string back = ui.editPrevViewed, range = ui.editPrevRange;
        const bool io = ui.editPrevInOut;
        app.checkpoint();
        app.edit([range, io](Comp& cc) {
            removeEditCut(cc);
            cc.project.timelineRange = range;
            cc.project.hasInOut = io;
        });
        if (!back.empty()) app.setViewed(back);
        app.message("Edit mode off");
        return;
    }
    if (c.project.editBefore.empty() && c.project.editAfter.empty()) {
        app.message("Edit mode: add the shots before and after this one in Project > edit mode first");
        return;
    }
    Node* cur = app.node(app.viewed);
    if (!cur) {
        app.message("Edit mode: view this shot's result first");
        return;
    }
    auto [a, b] = app.playRange();
    const std::string shot = app.viewed;
    const double x = cur->ui.value("x", 0.0) + 300, y = cur->ui.value("y", 0.0);
    ui.editPrevViewed = shot;
    ui.editPrevRange = c.project.timelineRange;
    ui.editPrevInOut = c.project.hasInOut;
    std::string cut;
    for (int k = 1; cut.empty(); ++k)
        if (!app.node("EditCut" + std::to_string(k))) cut = "EditCut" + std::to_string(k);
    const int defH = app.editHandlesDefault;
    app.checkpoint();
    app.edit([shot, a = a, b = b, x, y, cut, defH](Comp& cc) {
        removeEditCut(cc);
        if (!buildEditCut(cc, shot, a, b, x, y, cut, defH).empty()) {
            cc.project.timelineRange = "input";
            cc.project.hasInOut = false;
        }
    });
    ui.editMode = true;
    app.setViewed(cut);
    app.frame = 1;
    app.requestView();
    app.message("Edit mode: playing " + shot + " with the shots around it (Viewer > Edit Mode again to leave)");
}

void drawEditSection(App& app, UiState& ui) {
    Comp& c = *app.comp;
    const int defH = c.project.editHandles >= 0 ? c.project.editHandles : app.editHandlesDefault;
    // a frame count: drag it, double-click to type; set() gets the new value once the edit is done
    auto frames = [&](const char* id, int v, const char* tip, auto set) {
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 4);
        heldValue(id, v);
        ImGui::DragInt(id, &v, 0.2f, 0, 100000, v == 0 ? "all" : "%d");
        keepHeld(id, v);
        if (ImGui::IsItemHovered() && tip) ImGui::SetTooltip("%s", tip);
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            v = std::max(0, v);
            app.checkpoint();
            app.edit([set, v](Comp& cc) { set(cc, v); });
        }
    };
    for (int side = 0; side < 2; ++side) {
        const auto& list = side == 0 ? c.project.editBefore : c.project.editAfter;
        ImGui::PushID(side);
        for (size_t i = 0; i < list.size(); ++i) {
            ImGui::PushID((int)i);
            const std::string entry = list[i];
            ImGui::AlignTextToFramePadding();
            ImGui::TextDisabled(side == 0 ? "before" : "after");
            ImGui::SameLine(70);
            const float nameW = ImGui::GetFontSize() * 12;
            ImGui::TextUnformatted(fitName(std::filesystem::path(entry).filename().string(), nameW).c_str());
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", entry.c_str());
            ImGui::SameLine(70 + nameW + ImGui::GetStyle().ItemSpacing.x * 2);
            auto it = c.project.editShotHandles.find(entry);
            const bool own = it != c.project.editShotHandles.end();
            frames("frames##h", own ? it->second : defH,
                   side == 0 ? "How many of this shot's last frames play before the cut (0 = all of it)"
                             : "How many of this shot's first frames play after the cut (0 = all of it)",
                   [entry](Comp& cc, int v) { cc.project.editShotHandles[entry] = v; });
            if (own) {
                ImGui::SameLine();
                if (ImGui::SmallButton("default")) {
                    app.checkpoint();
                    app.edit([entry](Comp& cc) { cc.project.editShotHandles.erase(entry); });
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Use the frame count below for this shot too");
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("x")) {
                app.checkpoint();
                app.edit([side, i, entry](Comp& cc) {
                    auto& l = side == 0 ? cc.project.editBefore : cc.project.editAfter;
                    if (i < l.size()) l.erase(l.begin() + (long)i);
                    if (std::find(cc.project.editBefore.begin(), cc.project.editBefore.end(), entry) == cc.project.editBefore.end() &&
                        std::find(cc.project.editAfter.begin(), cc.project.editAfter.end(), entry) == cc.project.editAfter.end())
                        cc.project.editShotHandles.erase(entry);
                });
            }
            ImGui::PopID();
        }
        ImGui::PopID();
    }
    auto pick = [&](bool before) {
        openFileDialog(ui, before ? "Shot before this one" : "Shot after this one", false, {}, [&app, before](const std::string& p) {
            const std::string f = sequencePatternFor(p);
            app.checkpoint();
            app.edit([f, before](Comp& cc) { (before ? cc.project.editBefore : cc.project.editAfter).push_back(f); });
        });
    };
    if (ImGui::SmallButton("+ shot before")) pick(true);
    ImGui::SameLine();
    if (ImGui::SmallButton("+ shot after")) pick(false);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("frames of each shot");
    ImGui::SameLine();
    frames("##hall", defH,
           "How many frames of the shots around this one play next to the cuts (0 = all of them).\n"
           "A shot's own number, set on its row, wins over this. New comps start with Preferences > Edit mode handles.",
           [](Comp& cc, int v) { cc.project.editHandles = v; });
    ImGui::SameLine();
    ImGui::TextUnformatted("  this shot's handles");
    ImGui::SameLine();
    {
        int v = c.project.editOwnHandles;
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 4);
        heldValue("##own", v);
        ImGui::DragInt("##own", &v, 0.2f, 0, 100000, "%d");
        keepHeld("##own", v);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Frames of the viewed shot itself shown past each end of its play range (where it has them),\n"
                              "so the cut shows its handles too");
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            v = std::max(0, v);
            app.checkpoint();
            app.edit([v](Comp& cc) { cc.project.editOwnHandles = v; });
        }
    }
    if (ImGui::Button(ui.editMode ? "Leave edit mode" : "Play in edit mode")) toggleEditMode(app, ui);
    ImGui::SameLine();
    ImGui::TextDisabled("the viewed shot's play range, cut between these (Viewer > Edit Mode)");
    if (ui.editMode) ImGui::TextDisabled("Changes here show the next time edit mode starts.");
}

}  // namespace strata::ui
