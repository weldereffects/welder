// Audio on the timeline: the comp's audio tracks (Project > audio, or a sound file dropped on the
// window) drawn as waveform lanes under the transport, and played in sync while the viewer plays
// forwards. The picture is the master: when frames take longer than real time the sound jumps to
// stay with them.
#include <algorithm>
#include <cmath>
#include <filesystem>

#include "App.h"
#include "Panels.h"
#include "core/Audio.h"
#include "nodes/NodeUtils.h"
#include "imgui.h"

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
    const bool want = app.playing && app.playDir > 0 && !ui.audioMute && std::any_of(c.project.audio.begin(), c.project.audio.end(), [](auto& t) { return !t.mute; });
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

void drawAudioSection(App& app, UiState& ui) {
    Comp& c = *app.comp;
    for (size_t i = 0; i < c.project.audio.size(); ++i) {
        const auto& t = c.project.audio[i];
        ImGui::PushID((int)i);
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(std::filesystem::path(t.path).filename().string().c_str());
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", t.path.c_str());
        ImGui::SameLine(150);
        double st = t.start;
        ImGui::SetNextItemWidth(70);
        ImGui::InputDouble("start##s", &st, 0, 0, "%g");
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            app.checkpoint();
            app.edit([i, st](Comp& cc) { if (i < cc.project.audio.size()) cc.project.audio[i].start = st; });
        }
        ImGui::SameLine();
        float g = (float)t.gainDb;
        ImGui::SetNextItemWidth(70);
        ImGui::DragFloat("dB##g", &g, 0.1f, -60, 24, "%.1f");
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
    app.checkpoint();
    app.edit([shot, a = a, b = b, x, y, cut](Comp& cc) {
        removeEditCut(cc);
        if (!buildEditCut(cc, shot, a, b, x, y, cut).empty()) {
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
    for (int side = 0; side < 2; ++side) {
        const auto& list = side == 0 ? c.project.editBefore : c.project.editAfter;
        ImGui::PushID(side);
        for (size_t i = 0; i < list.size(); ++i) {
            ImGui::PushID((int)i);
            ImGui::AlignTextToFramePadding();
            ImGui::TextDisabled(side == 0 ? "before" : "after");
            ImGui::SameLine(70);
            ImGui::TextUnformatted(std::filesystem::path(list[i]).filename().string().c_str());
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", list[i].c_str());
            ImGui::SameLine();
            if (ImGui::SmallButton("x")) {
                app.checkpoint();
                app.edit([side, i](Comp& cc) {
                    auto& l = side == 0 ? cc.project.editBefore : cc.project.editAfter;
                    if (i < l.size()) l.erase(l.begin() + (long)i);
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
    ImGui::SameLine();
    int h = c.project.editHandles;
    ImGui::SetNextItemWidth(90);
    ImGui::InputInt("frames of each (0 = all)", &h);
    if (ImGui::IsItemDeactivatedAfterEdit() && h >= 0) {
        app.checkpoint();
        app.edit([h](Comp& cc) { cc.project.editHandles = h; });
    }
    if (ImGui::Button(ui.editMode ? "Leave edit mode" : "Play in edit mode")) toggleEditMode(app, ui);
    ImGui::SameLine();
    ImGui::TextDisabled("the viewed shot's play range, cut between these (Viewer > Edit Mode)");
}

}  // namespace strata::ui
