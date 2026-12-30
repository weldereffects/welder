// Project Settings panel (the classic Root node): frame range, fps, format, proxy,
// project directory. Opened with S over the node graph or Edit > Project Settings.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "Panels.h"
#include "color/Color.h"
#include "imgui_internal.h"

namespace strata::ui {

static int gFormatsVersion = 0;
static std::vector<NamedFormat>& userFormats() {  // made with "New format...", kept in settings.json
    static std::vector<NamedFormat> v;
    return v;
}

const std::vector<NamedFormat>& namedFormats() {
    // the classic standard format names, so imported scripts and muscle memory line up.
    static std::vector<NamedFormat> v;
    static int seen = -1;
    if (seen == gFormatsVersion) return v;
    seen = gFormatsVersion;
    v = {
        {"HD_1080", 1920, 1080, 1.0},        {"HD_720", 1280, 720, 1.0},
        {"UHD_4K", 3840, 2160, 1.0},         {"2K_DCP", 2048, 1080, 1.0},
        {"4K_DCP", 4096, 2160, 1.0},         {"2K_Super_35(full-ap)", 2048, 1556, 1.0},
        {"4K_Super_35(full-ap)", 4096, 3112, 1.0}, {"2K_Cinemascope", 2048, 858, 1.0},
        {"4K_Cinemascope", 4096, 1716, 1.0}, {"1K_Super_35(full-ap)", 1024, 778, 1.0},
        {"PAL", 720, 576, 1.09},             {"NTSC", 720, 486, 0.91},
        {"square_512", 512, 512, 1.0},       {"square_1K", 1024, 1024, 1.0},
        {"square_2K", 2048, 2048, 1.0},      {"PC_Video", 640, 480, 1.0},
        {"2K_Anamorphic_2x", 1828, 1556, 2.0},     {"4K_Anamorphic_2x", 3656, 3112, 2.0},
    };
    v.insert(v.end(), userFormats().begin(), userFormats().end());
    return v;
}

std::string formatLabel(const NamedFormat& f) {
    char t[160];
    std::snprintf(t, sizeof t, "%s  %dx%d", f.name.c_str(), f.w, f.h);
    std::string s = t;
    if (std::fabs(f.par - 1) > 1e-3) std::snprintf(t, sizeof t, "  (pixel aspect %.3g)", f.par), s += t;
    return s;
}

bool formatItems(App& app, const NamedFormat& now, NamedFormat& out) {
    bool picked = false;
    const std::vector<NamedFormat> all = namedFormats();  // (a copy: an item can remove one)
    const size_t builtIn = all.size() - userFormats().size();
    for (size_t i = 0; i < all.size(); ++i) {
        const NamedFormat& f = all[i];
        if (i == builtIn) ImGui::SeparatorText("your formats");
        ImGui::PushID((int)i);
        const bool on = f.w == now.w && f.h == now.h && std::fabs(f.par - now.par) < 1e-3;
        if (ImGui::Selectable(formatLabel(f).c_str(), on)) out = f, picked = true;
        if (i >= builtIn && ImGui::BeginPopupContextItem("##own")) {
            if (ImGui::MenuItem("Remove this format")) {
                userFormats().erase(userFormats().begin() + (long)(i - builtIn));
                ++gFormatsVersion;
                app.saveSettings();
            }
            ImGui::EndPopup();
        }
        if (i >= builtIn && ImGui::IsItemHovered()) ImGui::SetTooltip("Right-click to remove it from the list");
        ImGui::PopID();
    }
    ImGui::Separator();
    static NamedFormat made;
    static char name[64] = "";
    if (ImGui::BeginMenu("New format...")) {
        if (ImGui::IsWindowAppearing()) made = now, name[0] = 0;
        ImGui::SetNextItemWidth(180.0f * theme().uiScale);
        ImGui::InputTextWithHint("name", "name", name, sizeof name);
        int wh[2] = {made.w, made.h};
        ImGui::SetNextItemWidth(180.0f * theme().uiScale);
        if (ImGui::InputInt2("width, height", wh)) made.w = std::clamp(wh[0], 1, 65536), made.h = std::clamp(wh[1], 1, 65536);
        float par = (float)made.par;
        ImGui::SetNextItemWidth(180.0f * theme().uiScale);
        if (ImGui::InputFloat("pixel aspect", &par, 0, 0, "%.4g")) made.par = std::clamp((double)par, 0.05, 20.0);
        std::string nm = name;
        const bool taken = std::any_of(all.begin(), all.end(), [&](const NamedFormat& f) { return f.name == nm; });
        ImGui::BeginDisabled(nm.empty() || taken);
        if (ImGui::Button("Add and use")) {
            made.name = nm;
            userFormats().push_back(made);
            ++gFormatsVersion;
            app.saveSettings();
            out = made, picked = true;
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndDisabled();
        if (taken) ImGui::SameLine(), ImGui::TextDisabled("that name is taken");
        ImGui::EndMenu();
    }
    return picked;
}

json userFormatsJson() {
    json j = json::array();
    for (auto& f : userFormats()) j.push_back({{"name", f.name}, {"width", f.w}, {"height", f.h}, {"pixel_aspect", f.par}});
    return j;
}
void setUserFormats(const json& j) {
    userFormats().clear();
    if (j.is_array())
        for (auto& e : j) {
            if (!e.is_object()) continue;
            NamedFormat f{e.value("name", std::string()), e.value("width", 0), e.value("height", 0), e.value("pixel_aspect", 1.0)};
            if (!f.name.empty() && f.w > 0 && f.h > 0 && f.par > 0) userFormats().push_back(f);
        }
    ++gFormatsVersion;
}

namespace {

const double kFpsPresets[] = {23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60};

// Queue an edit of the project with an undo step.
void projectEdit(App& app, std::function<void(Comp&)> fn) {
    app.checkpoint();
    app.edit(std::move(fn));
}

void label(const char* text) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(text);
    ImGui::SameLine(150);
}

}  // namespace

void drawProjectPanel(App& app, UiState& ui, bool* keepOpen) {
    (void)ui;
    Comp& c = *app.comp;
    ImGui::PushID("project");
    ImGui::PushStyleColor(ImGuiCol_Header, ImVec4(0.32f, 0.32f, 0.36f, 1));
    bool open = ImGui::CollapsingHeader("Project Settings###hdr", keepOpen, ImGuiTreeNodeFlags_DefaultOpen);
    ImGui::PopStyleColor();
    if (!open) {
        ImGui::PopID();
        return;
    }
    ImGui::Indent(6);

    // ---- name
    {
        label("name");
        static std::string buf;
        if (ImGui::GetActiveID() != ImGui::GetID("##name")) buf = c.project.name;
        char tmp[256];
        std::strncpy(tmp, buf.c_str(), sizeof(tmp) - 1);
        tmp[sizeof(tmp) - 1] = 0;
        ImGui::SetNextItemWidth(260.0f * theme().uiScale);
        ImGui::InputText("##name", tmp, sizeof(tmp));
        buf = tmp;
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            std::string v = buf;
            projectEdit(app, [v](Comp& cc) { cc.project.name = v; });
        }
    }

    ImGui::SeparatorText("frame range");
    {
        label("frame range");
        int fr[2] = {(int)c.firstFrame, (int)c.lastFrame};
        ImGui::SetNextItemWidth(160.0f * theme().uiScale);
        ImGui::InputInt2("##range", fr);
        if (ImGui::IsItemDeactivatedAfterEdit() && fr[1] >= fr[0]) {
            projectEdit(app, [fr](Comp& cc) {
                cc.firstFrame = fr[0];
                cc.lastFrame = fr[1];
            });
        }
        ImGui::SameLine();
        bool lock = c.project.lockRange;
        if (ImGui::Checkbox("lock range", &lock)) projectEdit(app, [lock](Comp& cc) { cc.project.lockRange = lock; });
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Stop the timeline's range fields from changing the project frame range.");

        label("fps");
        float fps = (float)c.fps;
        ImGui::SetNextItemWidth(90.0f * theme().uiScale);
        ImGui::InputFloat("##fps", &fps, 0, 0, "%.3f");
        if (ImGui::IsItemDeactivatedAfterEdit() && fps > 0) projectEdit(app, [fps](Comp& cc) { cc.fps = fps; });
        ImGui::SameLine();
        ImGui::SetNextItemWidth(90.0f * theme().uiScale);
        if (ImGui::BeginCombo("##fpspreset", "presets")) {
            for (double p : kFpsPresets) {
                char t[16];
                std::snprintf(t, sizeof(t), "%g", p);
                if (ImGui::Selectable(t, std::fabs(c.fps - p) < 1e-3)) projectEdit(app, [p](Comp& cc) { cc.fps = p; });
            }
            ImGui::EndCombo();
        }

        label("in / out");
        if (c.project.hasInOut) {
            ImGui::Text("%g - %g", c.project.inPoint, c.project.outPoint);
            ImGui::SameLine();
            if (ImGui::SmallButton("clear")) projectEdit(app, [](Comp& cc) { cc.project.hasInOut = false; });
        } else {
            ImGui::TextDisabled("not set (I / O over the viewer)");
        }
    }

    ImGui::SeparatorText("format");
    {
        label("full size format");
        std::string cur = c.formatName;
        if (cur.empty())
            for (auto& f : namedFormats())
                if (f.w == c.format.width && f.h == c.format.height && std::fabs(f.par - c.format.pixelAspect) < 1e-3) cur = f.name;
        if (cur.empty()) cur = "custom";
        char cbuf[96];
        std::snprintf(cbuf, sizeof(cbuf), "%s  %dx%d", cur.c_str(), c.format.width, c.format.height);
        ImGui::SetNextItemWidth(260.0f * theme().uiScale);
        if (ImGui::BeginCombo("##format", cbuf)) {
            NamedFormat nf;
            if (formatItems(app, {"", c.format.width, c.format.height, c.format.pixelAspect}, nf))
                projectEdit(app, [nf](Comp& cc) {
                    cc.format.width = nf.w;
                    cc.format.height = nf.h;
                    cc.format.pixelAspect = nf.par;
                    cc.formatName = nf.name;
                });
            ImGui::EndCombo();
        }
        label("size");
        int wh[2] = {c.format.width, c.format.height};
        ImGui::SetNextItemWidth(160.0f * theme().uiScale);
        ImGui::InputInt2("##wh", wh);
        if (ImGui::IsItemDeactivatedAfterEdit() && wh[0] > 0 && wh[1] > 0) {
            projectEdit(app, [wh](Comp& cc) {
                cc.format.width = wh[0];
                cc.format.height = wh[1];
                cc.formatName.clear();
                for (auto& f : namedFormats())
                    if (f.w == wh[0] && f.h == wh[1] && f.par == cc.format.pixelAspect) cc.formatName = f.name;
            });
        }
        label("pixel aspect");
        float par = (float)c.format.pixelAspect;
        ImGui::SetNextItemWidth(90.0f * theme().uiScale);
        ImGui::InputFloat("##par", &par, 0, 0, "%.3f");
        if (ImGui::IsItemDeactivatedAfterEdit() && par > 0) projectEdit(app, [par](Comp& cc) { cc.format.pixelAspect = par; });
    }

    ImGui::SeparatorText("proxy");
    {
        label("proxy mode");
        bool pm = c.project.proxyMode;
        if (ImGui::Checkbox("##proxy", &pm)) projectEdit(app, [pm](Comp& cc) { cc.project.proxyMode = pm; });
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Ctrl+P. The viewer renders at the proxy scale; renders from Write nodes stay full size.");
        ImGui::SameLine(200);
        ImGui::TextUnformatted("proxy scale");
        ImGui::SameLine();
        const double scales[] = {0.5, 0.25, 0.125};
        const char* names[] = {"1/2", "1/4", "1/8"};
        int cur = 0;
        for (int i = 0; i < 3; ++i)
            if (std::fabs(c.project.proxyScale - scales[i]) < 1e-6) cur = i;
        ImGui::SetNextItemWidth(70.0f * theme().uiScale);
        if (ImGui::Combo("##pscale", &cur, names, 3)) {
            double s = scales[cur];
            projectEdit(app, [s](Comp& cc) { cc.project.proxyScale = s; });
        }
    }

    ImGui::SeparatorText("files");
    {
        label("project directory");
        static std::string buf;
        if (ImGui::GetActiveID() != ImGui::GetID("##pdir")) buf = c.project.projectDir;
        char tmp[1024];
        std::strncpy(tmp, buf.c_str(), sizeof(tmp) - 1);
        tmp[sizeof(tmp) - 1] = 0;
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - ImGui::GetFontSize() * 4.5f);
        ImGui::InputTextWithHint("##pdir", "(the comp's folder)", tmp, sizeof(tmp));
        buf = tmp;
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            std::string v = buf;
            projectEdit(app, [v](Comp& cc) { cc.project.projectDir = v; });
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Relative file paths in Read and Write nodes resolve against this folder.");
        ImGui::SameLine();
        if (ImGui::SmallButton("browse##pdir"))  // #166
            openFolderDialog(ui, "Project directory", [&app](const std::string& d) {
                projectEdit(app, [d](Comp& cc) { cc.project.projectDir = d; });
            });
    }

    ImGui::SeparatorText("audio");
    ImGui::PushID("audio");
    drawAudioSection(app, ui);
    ImGui::PopID();

    ImGui::SeparatorText("color (OpenColorIO)");
    {
        std::string cfg = color::configOf(&c);
        // config: built-in ones or a file
        label("OCIO config");
        static std::string cbuf;
        if (ImGui::GetActiveID() != ImGui::GetID("##ocfg")) cbuf = c.project.ocioConfig;
        char tmp[1024];
        std::strncpy(tmp, cbuf.c_str(), sizeof(tmp) - 1);
        tmp[sizeof(tmp) - 1] = 0;
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - 64);
        ImGui::InputTextWithHint("##ocfg", "ocio://studio-config-latest", tmp, sizeof(tmp));
        cbuf = tmp;
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            std::string v = cbuf;
            projectEdit(app, [v](Comp& cc) { cc.project.ocioConfig = v; });
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("An OCIO config: a .ocio file, or a built-in one:\n"
                              "ocio://studio-config-latest (ACES, cameras, displays)\n"
                              "ocio://cg-config-latest (ACES, for CG)");
        ImGui::SameLine();
        if (ImGui::SmallButton("built-in")) ImGui::OpenPopup("ocfgs");
        if (ImGui::BeginPopup("ocfgs")) {
            for (const char* o : {"ocio://studio-config-latest", "ocio://cg-config-latest"})
                if (ImGui::Selectable(o)) {
                    std::string v = o;
                    projectEdit(app, [v](Comp& cc) { cc.project.ocioConfig = v; });
                }
            ImGui::EndPopup();
        }
        std::string err = color::configError(cfg);
        if (!err.empty()) {
            label("");
            ImGui::PushTextWrapPos(0);
            ImGui::TextColored(ImVec4(1, 0.5f, 0.4f, 1), "%s", err.c_str());
            ImGui::PopTextWrapPos();
        }
        auto spaceCombo = [&](const char* lbl, const char* id, const std::string& cur, auto setter, const char* tip) {
            label(lbl);
            ImGui::SetNextItemWidth(std::min(280.0f, ImGui::GetContentRegionAvail().x));
            if (ImGui::BeginCombo(id, cur.c_str(), ImGuiComboFlags_HeightLarge)) {
                std::string fam = "\x01";
                for (auto& sp : color::spaces(cfg)) {
                    if (sp.family != fam) {
                        fam = sp.family;
                        ImGui::SeparatorText(fam.empty() ? "other" : fam.c_str());
                    }
                    if (ImGui::Selectable(sp.name.c_str(), sp.name == cur)) setter(sp.name);
                }
                ImGui::EndCombo();
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
        };
        spaceCombo("working space", "##work", c.project.workingSpace,
                   [&](const std::string& v) { projectEdit(app, [v](Comp& cc) { cc.project.workingSpace = v; }); },
                   "The scene-linear space nodes compute in (the OCIO scene_linear role). ACEScg is the usual choice.");
        spaceCombo("8/16-bit files", "##int", c.project.integerSpace,
                   [&](const std::string& v) { projectEdit(app, [v](Comp& cc) { cc.project.integerSpace = v; }); },
                   "Default colour space of PNG / JPEG / TGA / BMP files (Read and Write 'default'). "
                   "EXR / HDR files default to the working space.");
        label("viewer");
        std::string d = c.project.viewerDisplay.empty() ? color::defaultDisplay(cfg) : c.project.viewerDisplay;
        std::string v = c.project.viewerView.empty() ? color::defaultView(cfg, d) : c.project.viewerView;
        ImGui::TextUnformatted((v + "  (" + d + ")").c_str());
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Change it with the menu in the Viewer's toolbar.");
        if (!color::haveOCIO()) {
            label("");
            ImGui::TextDisabled("built without OpenColorIO: linear / sRGB only");
        }
    }
    ImGui::Unindent(6);
    ImGui::Spacing();
    ImGui::PopID();
}

}  // namespace strata::ui
