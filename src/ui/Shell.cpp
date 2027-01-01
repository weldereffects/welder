#include <fstream>
// Menu bar, node toolbar, timeline, messages, dialogs and global shortcuts.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <chrono>
#include <optional>
#include <atomic>
#include <mutex>
#include <thread>
#include <functional>
#include <future>
#include <set>
#include <sstream>

#include "Keymap.h"
#include "Panels.h"
#include "McpService.h"
#include "ScriptRunner.h"
#include "core/Mcp.h"
#include "core/NetPath.h"
#include "PanelKit.h"
#include "core/CacheDir.h"
#include "core/Brand.h"
#include "core/Crash.h"
#include "core/Memory.h"
#include "core/Platform.h"
#include "gpu/Gpu.h"
#include "core/FrameList.h"
#include "ml/ML.h"
#include "nodes/BlenderNode.h"
#include "nodes/GpuBench.h"
#include "nodes/NodeUtils.h"
#include "core/NkExport.h"
#include "core/Schema.h"
#include "imgui_internal.h"
#include "ofx/OfxHost.h"

namespace fs = std::filesystem;

namespace strata::ui {

bool typingInText() { return ImGui::GetIO().WantTextInput; }

// ------------------------------------------------------------------ file actions

static void doOpen(App& app, UiState& ui) {
    openFileDialog(ui, "Open comp", false, {".weld", ".strata"}, [&ui](const std::string& p) {
        ui.dropOpenComp = p;  // opened once unsaved changes are dealt with
    }, app.compPath.empty() ? "" : fs::path(app.compPath).parent_path().string());
}

static void doImport(App& app, UiState& ui) {
    openFileDialog(ui, "Import .nk script (.nk, .nkind, .nknc)", false, {".nk", ".nkind", ".nknc"}, [&app, &ui](const std::string& p) {
        std::string err;
        if (!app.importNk(p, &err)) app.message("error: " + err);
        ui.graph.needsFrame = true;
        ui.viewer.fitPending = true;
    });
}

static void doExportNk(App& app, UiState& ui) {
    openFileDialog(ui, "Export .nk script (.nk)", true, {".nk"}, [&app](const std::string& p) {
        std::string path = p;
        if (fs::path(path).extension() != ".nk") path += ".nk";
        nk::ExportResult r = nk::exportComp(*app.comp);
        std::ofstream f(path, std::ios::binary);
        if (!f) {
            app.message("error: can't write " + path);
            return;
        }
        f << r.text;
        app.message("exported " + std::to_string(r.nodes) + " nodes to " + path +
                    (r.placeholders ? " (" + std::to_string(r.placeholders) + " as NoOps: no .nk equivalent)" : ""));
        for (auto& w : r.warnings) app.message("  " + w);
    }, app.compPath.empty() ? "" : fs::path(app.compPath).parent_path().string());
}

static void doSaveAs(App& app, UiState& ui) {
    openFileDialog(ui, "Save comp as", true, {".weld"}, [&app](const std::string& p) {
        std::string err;
        if (!app.save(p, &err)) app.message("error: " + err);
    }, app.compPath.empty() ? "" : fs::path(app.compPath).parent_path().string());
}

// ---- versions: the last "v<digits>" in a script's name (shot_comp_v003.weld); its number and digits
struct Version {
    size_t pos = std::string::npos, len = 0;  // the digits, in the stem
    int number = 0;
};
static Version findVersion(const std::string& stem) {
    Version v;
    for (size_t i = 0; i + 1 < stem.size(); ++i)
        if ((stem[i] == 'v' || stem[i] == 'V') && std::isdigit((unsigned char)stem[i + 1]) &&
            (i == 0 || !std::isalpha((unsigned char)stem[i - 1]))) {  // (not the v inside a word)
            size_t j = i + 1;
            while (j < stem.size() && std::isdigit((unsigned char)stem[j])) ++j;
            v.pos = i + 1;
            v.len = j - i - 1;
        }
    if (v.pos != std::string::npos) v.number = std::atoi(stem.substr(v.pos, v.len).c_str());
    return v;
}

// The script's path at version `number`, keeping its padding (an unversioned name gets "_v###").
std::string versionPath(const std::string& path, int number) {
    const fs::path p(path);
    std::string stem = p.stem().string();
    const Version v = findVersion(stem);
    char digits[32];
    std::snprintf(digits, sizeof digits, "%0*d", v.pos == std::string::npos ? 3 : (int)v.len, number);
    if (v.pos == std::string::npos) stem += std::string("_v") + digits;
    else stem = stem.substr(0, v.pos) + digits + stem.substr(v.pos + v.len);
    return (p.parent_path() / (stem + p.extension().string())).string();
}

// The script's path with its version ("v001") replaced by `text` ("v002_tp"); an unversioned name
// gets "_<text>". Characters a file name can't hold are left out.
std::string customVersionPath(const std::string& path, std::string text) {
    std::string clean;
    for (char c : text)
        if (!std::strchr("\\/:*?\"<>|", c) && (unsigned char)c >= 32) clean += c;
    while (!clean.empty() && (clean.back() == ' ' || clean.back() == '.')) clean.pop_back();
    if (clean.size() > 5 && clean.substr(clean.size() - 5) == ".weld") clean.resize(clean.size() - 5);
    if (clean.empty()) return "";
    const fs::path p(path);
    std::string stem = p.stem().string();
    const Version v = findVersion(stem);
    if (v.pos == std::string::npos) stem += "_" + clean;
    else stem = stem.substr(0, v.pos - 1) + clean + stem.substr(v.pos + v.len);  // (from the "v")
    return (p.parent_path() / (stem + p.extension().string())).string();
}

// Save Incremental (Alt+Shift+S): the comp saved as the next version (v001 -> v002). When that
// one is already there, ask: overwrite it, or take the next free number.
static void doSaveIncremental(App& app, UiState& ui) {
    if (app.compPath.empty()) return doSaveAs(app, ui);
    const Version v = findVersion(fs::path(app.compPath).stem().string());
    const int cur = v.pos == std::string::npos ? 1 : v.number;
    const std::string next = versionPath(app.compPath, cur + 1);
    std::error_code ec;
    if (!fs::exists(next, ec)) {
        std::string err;
        if (!app.save(next, &err)) app.message("error: " + err);
        return;
    }
    int free = cur + 2;
    while (fs::exists(versionPath(app.compPath, free), ec) && free < cur + 10000) ++free;
    ui.versionClash = next;
    ui.versionFree = versionPath(app.compPath, free);
    // the typed option starts as the clashing version ("v002"), ready to add to
    const std::string ns = fs::path(next).stem().string();
    const Version nv = findVersion(ns);
    std::snprintf(ui.versionCustom, sizeof ui.versionCustom, "%s", nv.pos == std::string::npos ? "" : ns.substr(nv.pos - 1, nv.len + 1).c_str());
}

static void doSave(App& app, UiState& ui) {
    if (app.compPath.empty()) return doSaveAs(app, ui);
    std::string err;
    if (!app.save(app.compPath, &err)) app.message("error: " + err);
}



// ------------------------------------------------------------------ updates (#85)
namespace {

double nowSeconds() {
    return (double)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// The release the banner offers ("" version: none): newer than this build and than a skipped one.
const update::Release* offeredUpdate(const App& app) {
    const update::Release& f = app.updateFound;
    if (f.version.empty() || update::compareVersions(f.version, STRATA_VERSION) <= 0) return nullptr;
    if (!app.updateSkip.empty() && update::compareVersions(f.version, app.updateSkip) <= 0) return nullptr;
    return &f;
}

void startUpdateCheck(App& app) {
    app.updateChecker.start(STRATA_VERSION, cacheDir("tmp"));
}

// Each frame: the startup check (once, at most every 12 hours) and a finished check's result.
void tickUpdates(App& app, UiState& ui) {
    if (ui.updateAutoCheck) {
        ui.updateAutoCheck = false;
        if (app.checkUpdates && !update::disabledByEnv() && nowSeconds() - app.updateLastCheck >= 12 * 3600.0) startUpdateCheck(app);
    }
    const auto st = app.updateChecker.state();
    if (st == update::Checker::State::Done) {
        const auto rels = app.updateChecker.releases();
        app.updateChecker.reset();
        app.updateLastCheck = nowSeconds();
        app.updateFound = update::newestAfter(rels, STRATA_VERSION);
        app.saveSettings();
        if (ui.updateManual) {
            ui.updateManual = false;
            if (!app.updateFound.version.empty()) ui.showUpdate = true;  // asked: shown even if it was skipped
            else app.message(std::string("Welder ") + STRATA_VERSION + " is the newest version");
        } else if (offeredUpdate(app)) {
            app.message("Welder " + app.updateFound.version + " is available: click \"Update available\" at the top right");
        }
    } else if (st == update::Checker::State::Failed) {
        const std::string err = app.updateChecker.error();
        app.updateChecker.reset();
        if (ui.updateManual) {  // a startup check that fails (offline) says nothing; it tries again next start
            ui.updateManual = false;
            app.message("error: couldn't check for a newer Welder: " + err);
        }
    }
}

void drawUpdateDialog(App& app, UiState& ui) {
    if (ui.showUpdate) {
        ImGui::OpenPopup("Update available");
        ui.showUpdate = false;
    }
    ImGui::SetNextWindowSize(ImVec2(ImGui::GetFontSize() * 40, 0), ImGuiCond_Appearing);
    if (!ImGui::BeginPopupModal("Update available", nullptr)) return;
    const update::Release& r = app.updateFound;
    if (r.version.empty()) {
        ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        return;
    }
    ImGui::Text("Welder %s is available. You have %s.", r.version.c_str(), STRATA_VERSION);
    if (r.published.size() >= 10) ImGui::TextDisabled("Released %s", r.published.substr(0, 10).c_str());
    if (!r.notes.empty()) {
        ImGui::SeparatorText("What's new");
        // the release text is Markdown: headings without their #s, \r\n as \n
        std::string notes;
        std::stringstream in(r.notes);
        for (std::string line; std::getline(in, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            size_t h = 0;
            while (h < line.size() && line[h] == '#') ++h;
            if (h > 0 && h < line.size() && line[h] == ' ') line = line.substr(h + 1);
            notes += line + "\n";
        }
        while (!notes.empty() && (notes.back() == '\n' || notes.back() == ' ')) notes.pop_back();
        const ImGuiStyle& st = ImGui::GetStyle();
        const float textH = ImGui::CalcTextSize(notes.c_str(), nullptr, false, ImGui::GetContentRegionAvail().x - st.WindowPadding.x * 2).y;
        ImGui::BeginChild("##notes", ImVec2(0, std::min(textH + st.WindowPadding.y * 2, ImGui::GetFontSize() * 18)), ImGuiChildFlags_Borders);
        ImGui::PushTextWrapPos(0);
        ImGui::TextUnformatted(notes.c_str());
        ImGui::PopTextWrapPos();
        ImGui::EndChild();
    }
    ImGui::TextWrapped("Download the new zip from its release page and unzip it. Your settings and the ML setup aren't kept "
                       "in the Welder folder, so the new version picks them up. Models you put in the old folder's models\\ "
                       "by hand: move that folder across, or set a models folder in Preferences > ML models.");
    ImGui::Spacing();
    if (ImGui::Button("Open the release page")) {
        ml::openFolder(r.url.empty() ? update::kReleasesPage : r.url);
        ImGui::CloseCurrentPopup();
    }
    ImGui::SameLine();
    if (ImGui::Button("Skip this version")) {
        app.updateSkip = r.version;
        app.saveSettings();
        ImGui::CloseCurrentPopup();
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("No reminder until a newer version than %s comes out", r.version.c_str());
    ImGui::SameLine();
    if (ImGui::Button("Later") || ImGui::IsKeyPressed(ImGuiKey_Escape)) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
}

}  // namespace

// ---------------------------------------------------------------- saved workspaces (#103)
namespace {
fs::path workspaceFile(int slot) { return fs::path(brand::configDir()) / "workspaces" / ("workspace" + std::to_string(slot) + ".ini"); }

// The file starts with "; name: <name>" (ImGui skips ';' lines when it loads the layout).
bool readWorkspace(int slot, std::string* name, std::string* ini) {
    std::ifstream f(workspaceFile(slot), std::ios::binary);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    if (name) {
        name->clear();
        if (text.rfind("; name: ", 0) == 0) *name = text.substr(8, text.find_first_of("\r\n") - 8);
    }
    if (ini) *ini = text;
    return !text.empty();
}

bool writeWorkspace(int slot, const std::string& name, std::string* err) {
    std::error_code ec;
    fs::create_directories(workspaceFile(slot).parent_path(), ec);
    size_t n = 0;
    const char* ini = ImGui::SaveIniSettingsToMemory(&n);
    std::string clean = name;
    clean.erase(std::remove_if(clean.begin(), clean.end(), [](char c) { return c == '\n' || c == '\r'; }), clean.end());
    std::ofstream f(workspaceFile(slot), std::ios::binary | std::ios::trunc);
    f << "; name: " << clean << "\n";
    f.write(ini, (std::streamsize)n);
    if (!f) {
        if (err) *err = "can't write " + workspaceFile(slot).string();
        return false;
    }
    return true;
}

void drawSaveWorkspace(App& app, UiState& ui) {
    static char name[64] = "";
    static int slot = 1;
    if (ui.openSaveWorkspace) {
        ui.openSaveWorkspace = false;
        slot = 0;
        for (int i = 2; i <= kWorkspaceSlots && !slot; ++i)  // the first empty slot after Compositing
            if (!workspaceSaved(i)) slot = i;
        if (!slot) slot = 2;
        std::snprintf(name, sizeof(name), "%s", workspaceSaved(slot) ? workspaceName(slot).c_str() : ("Workspace " + std::to_string(slot)).c_str());
        ImGui::OpenPopup("Save Workspace");
    }
    if (!ImGui::BeginPopupModal("Save Workspace", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
    ImGui::TextDisabled("The panels' places and sizes, switched to with Shift+F1-F6");
    ImGui::SetNextItemWidth(160.0f * theme().uiScale);
    if (ImGui::BeginCombo("slot", ("Shift+F" + std::to_string(slot)).c_str())) {
        for (int i = 1; i <= kWorkspaceSlots; ++i) {
            const std::string label = "Shift+F" + std::to_string(i) + "   " + (workspaceSaved(i) ? workspaceName(i) : i == 1 ? std::string("Compositing (default)") : std::string("(empty)"));
            if (ImGui::Selectable(label.c_str(), i == slot)) {
                slot = i;
                const std::string def = i == 1 ? "Compositing" : "Workspace " + std::to_string(i);
                std::snprintf(name, sizeof(name), "%s", workspaceSaved(i) ? workspaceName(i).c_str() : def.c_str());
            }
        }
        ImGui::EndCombo();
    }
    ImGui::SetNextItemWidth(260.0f * theme().uiScale);
    if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
    const bool enter = ImGui::InputText("name", name, sizeof(name), ImGuiInputTextFlags_EnterReturnsTrue);
    if (workspaceSaved(slot)) ImGui::TextColored(ImVec4(1, 0.75f, 0.3f, 1), "Replaces \"%s\"", workspaceName(slot).c_str());
    kit::dialogButtons({"Save", "Cancel"});
    if (ImGui::Button("Save") || enter) {
        std::string err;
        const std::string nm = name[0] ? name : "Workspace " + std::to_string(slot);
        if (writeWorkspace(slot, nm, &err)) app.message("workspace \"" + nm + "\" saved (Shift+F" + std::to_string(slot) + ")");
        else app.message("error: " + err);
        ImGui::CloseCurrentPopup();
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape)) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
}
}  // namespace

std::string workspaceName(int slot) {
    std::string n;
    if (readWorkspace(slot, &n, nullptr) && !n.empty()) return n;
    return slot == 1 ? "Compositing" : workspaceSaved(slot) ? "Workspace " + std::to_string(slot) : "";
}

bool workspaceSaved(int slot) {
    std::error_code ec;
    return fs::is_regular_file(workspaceFile(slot), ec);
}

std::string workspaceLayout(int slot) {
    std::string ini;
    return readWorkspace(slot, nullptr, &ini) ? ini : "";
}

void drawMenuBar(App& app, UiState& ui) {
    drawSaveWorkspace(app, ui);
    tickUpdates(app, ui);
    // Actions requested by hotkeys that need the file dialog live here.
    if (!ui.menuAction.empty()) {
        std::string a = ui.menuAction;
        ui.menuAction.clear();
        if (a == "open") doOpen(app, ui);
        else if (a == "save") doSave(app, ui);
        else if (a == "saveas") doSaveAs(app, ui);
        else if (a == "saveinc") doSaveIncremental(app, ui);
    }
    if (!ImGui::BeginMainMenuBar()) return;
    if (ImGui::BeginMenu("File")) {
        if (ImGui::MenuItem("New", keymap::label("global.new"))) ui.dropOpenComp = kNewComp;  // (asks about unsaved changes)
        if (ImGui::MenuItem("Open...", keymap::label("global.open"))) doOpen(app, ui);
        if (ImGui::BeginMenu("Open Recent", !app.recentFiles.empty())) {
            const std::vector<std::string> recent = app.recentFiles;  // a pick changes the list
            for (size_t i = 0; i < recent.size(); ++i) {
                const fs::path rp(recent[i]);
                std::error_code ec;
                const bool there = fs::exists(rp, ec);  // a file that's gone (or a drive that isn't mapped) is greyed out
                char label[600];
                std::string shown = rp.filename().string();
                for (size_t j = 0; j < recent.size(); ++j)  // the same name in another folder: say which
                    if (j != i && fs::path(recent[j]).filename() == rp.filename()) {
                        shown += "   (" + rp.parent_path().filename().string() + ")";
                        break;
                    }
                std::snprintf(label, sizeof label, "%zu  %s##recent%zu", (i + 1) % 10, shown.c_str(), i);
                char key[24];
                std::snprintf(key, sizeof key, "Alt+Shift+%zu", (i + 1) % 10);
                if (ImGui::MenuItem(label, key, false, there)) ui.dropOpenComp = recent[i];  // asks about unsaved changes
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                    ImGui::SetTooltip("%s%s", recent[i].c_str(), there ? "" : "\n(not found)");
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Clear Recent")) app.clearRecent();
            ImGui::EndMenu();
        }
        if (ImGui::MenuItem("Import .nk Script...")) doImport(app, ui);
        if (ImGui::MenuItem("Convert network drive paths to UNC")) {
            app.checkpoint();
            app.edit([&app](Comp& c) {
                const int n = netpath::convertComp(c);
                app.message(n ? "converted " + std::to_string(n) + " path(s) to their network (UNC) form"
                              : "no paths on mapped network drives to convert");
            });
        }
        if (ImGui::MenuItem("Export .nk Script...")) doExportNk(app, ui);
        ImGui::Separator();
        if (ImGui::MenuItem("Save", keymap::label("global.save"))) doSave(app, ui);
        if (ImGui::MenuItem("Save As...", keymap::label("global.save_as"))) doSaveAs(app, ui);
        if (ImGui::MenuItem("Save Incremental", keymap::label("global.save_incremental"))) doSaveIncremental(app, ui);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Save as the next version: _v001 -> _v002 (asks if that one exists)");
        ImGui::Separator();
        if (ImGui::MenuItem("Close Comp", keymap::label("global.close"))) ui.dropOpenComp = kNewComp;
        if (ImGui::MenuItem("Quit", keymap::label("global.quit"))) ui.requestQuit = true;
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Edit")) {
        if (ImGui::MenuItem("Undo", keymap::label("global.undo"), false, app.canUndo())) app.undo();
        if (ImGui::MenuItem("Redo", keymap::label("global.redo"), false, app.canRedo())) app.redo();
        ImGui::Separator();
        if (ImGui::MenuItem("Cut", keymap::label("graph.cut"), false, !app.selection.empty())) graphCopy(app, true);
        if (ImGui::MenuItem("Copy", keymap::label("graph.copy"), false, !app.selection.empty())) graphCopy(app, false);
        if (ImGui::MenuItem("Paste", keymap::label("graph.paste"))) graphPaste(app, ui);
        if (ImGui::MenuItem("Duplicate", keymap::label("graph.duplicate"), false, !app.selection.empty())) graphDuplicate(app, false);
        if (ImGui::MenuItem("Delete", keymap::label("graph.delete"), false, !app.selection.empty())) graphDelete(app);
        ImGui::Separator();
        if (ImGui::MenuItem("Select All", keymap::label("graph.select_all")))
            for (auto& n : app.comp->nodes) app.selection.insert(n->name);
        ImGui::Separator();
        if (ImGui::MenuItem("Project Settings...", keymap::label("graph.project_settings"))) app.openPanel(App::kProjectPanel);
        if (ImGui::MenuItem("Preferences...", keymap::label("global.preferences"))) ui.showPrefs = true;
        if (ImGui::MenuItem("Keyboard Shortcuts...")) ui.showShortcuts = true;
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Render")) {
        if (ImGui::MenuItem("Render All...", keymap::label("global.render_all"))) openRenderDialog(app, ui, false);
        if (ImGui::MenuItem("Render Selected...", keymap::label("global.render_selected"))) openRenderDialog(app, ui, true);
        ImGui::Separator();
        bool pm = app.comp->project.proxyMode;
        if (ImGui::MenuItem("Proxy Mode", keymap::label("global.proxy"), pm)) app.edit([pm](Comp& c) { c.project.proxyMode = !pm; });
        if (ImGui::MenuItem("Clear Buffers", keymap::label("global.clear_caches"))) app.clearCaches();
        if (ImGui::BeginMenu("Disk Cache")) {
            DiskCache* dc = app.diskCache();
            if (dc) {
                char b[128];
                std::snprintf(b, sizeof b, "%.1f of %.0f GB used", dc->bytes() / 1073741824.0, dc->budget() / 1073741824.0);
                ImGui::TextDisabled("%s", b);
                ImGui::TextDisabled("%s", dc->dir().c_str());
            } else
                ImGui::TextDisabled("off");
            ImGui::Separator();
            const double sizes[] = {0, 5, 10, 20, 50, 100};
            for (double gb : sizes) {
                std::string label = gb == 0 ? std::string("Off") : std::to_string((int)gb) + " GB";
                if (ImGui::MenuItem(label.c_str(), nullptr, app.diskCacheGB == gb)) {
                    app.diskCacheGB = gb;
                    app.setDiskCacheGB(gb);
                    app.saveSettings();
                }
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Clear Disk Cache", nullptr, false, dc != nullptr)) {
                dc->clear();
                app.message("cleared the disk cache");
            }
            ImGui::EndMenu();
        }
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Viewer")) {
        const char* ch[] = {"RGBA", "Red", "Green", "Blue", "Alpha", "Luminance"};
        const char* keys[] = {"", "R", "G", "B", "A", "Y"};
        for (int i = 0; i < 6; ++i)
            if (ImGui::MenuItem(ch[i], keys[i], ui.viewer.channel == i)) ui.viewer.channel = i;
        ImGui::MenuItem("Matte Overlay", keymap::label("viewer.matte"), &ui.viewer.matte);
        ImGui::Separator();
        if (ImGui::MenuItem("Fit", keymap::label("viewer.fit"))) ui.viewer.fitPending = true;
        if (ImGui::MenuItem("Cinema Mode", keymap::label("global.cinema"))) ui.toggleCinema = true;  // (#145)
        ImGui::MenuItem("Overlays", keymap::label("viewer.overlays"), &ui.viewer.overlays);
        bool paused = app.viewPaused;
        if (ImGui::MenuItem("Pause", keymap::label("viewer.pause"), paused)) app.viewPaused = !paused;
        ImGui::Separator();
        if (ImGui::BeginMenu("Compare (A / B)")) {
            Node* vn = app.viewerNode();
            const std::string cur = vn ? vn->params.str("compare", "off") : "off";
            for (const char* m : {"off", "wipe", "over", "under", "minus", "difference", "side by side", "above / below"})
                if (ImGui::MenuItem(m, std::string(m) == "wipe" ? "W" : "", cur == m, vn != nullptr)) {
                    app.setViewerParam(vn->name, "compare", m);
                    if (std::string(m) != "off" && (int)vn->params.num("b_pipe", 0, -1) < 0) {
                        const int a = App::pipeIndex((int)vn->params.num("a_pipe", 0, 1));
                        for (int step = 1; step < 10; ++step)
                            if (vn->input((a + step) % 10)) { app.setViewerParam(vn->name, "b_pipe", ((a + step) % 10 + 1) % 10); break; }
                    }
                    ui.viewer.fitPending = std::string(m) == "side by side" || std::string(m) == "above / below";
                }
            ImGui::Separator();
            ImGui::TextDisabled("Shift+1-9, 0: set B");
            ImGui::EndMenu();
        }
        ImGui::Separator();
        if (ImGui::MenuItem("New Viewer", keymap::label("global.new_viewer"))) ui.newViewer = app.newViewer();
        auto viewers = app.viewerNodes();
        if (ImGui::MenuItem("Split Viewers Side by Side", nullptr, false, viewers.size() > 1)) ui.splitViewers = 1;
        if (ImGui::MenuItem("Split Viewers Stacked", nullptr, false, viewers.size() > 1)) ui.splitViewers = 2;
        if (viewers.size() > 1) {
            ImGui::SeparatorText("active viewer");
            for (Node* v : viewers)
                if (ImGui::MenuItem(v->name.c_str(), nullptr, v->name == app.activeViewer)) ui.activateNext = v->name;
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Go to Frame...", keymap::label("global.goto_frame"))) ui.openGotoFrame = true;
        if (ImGui::MenuItem("Metadata", nullptr, ui.showMetadata)) ui.showMetadata = !ui.showMetadata;
        if (ImGui::MenuItem("Performance", nullptr, ui.showPerf)) {
            ui.showPerf = !ui.showPerf;
            app.setProfiling(ui.showPerf);
        }
        if (ImGui::MenuItem("GPU Benchmark", nullptr, gpuBenchWindowOpen())) gpuBenchWindowOpen() = !gpuBenchWindowOpen();
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Workspace")) {
        for (int i = 1; i <= kWorkspaceSlots; ++i) {
            const bool saved = workspaceSaved(i);
            if (!saved && i > 1) continue;
            const std::string label = workspaceName(i) + (i == 1 && !saved ? " (default)" : "") + "##ws" + std::to_string(i);
            if (ImGui::MenuItem(label.c_str(), ("Shift+F" + std::to_string(i)).c_str())) ui.loadWorkspace = i;
        }
        if (ImGui::MenuItem("Save Workspace...")) ui.openSaveWorkspace = true;
        bool any = false;
        for (int i = 1; i <= kWorkspaceSlots; ++i) any = any || workspaceSaved(i);
        if (ImGui::BeginMenu("Delete Workspace", any)) {
            for (int i = 1; i <= kWorkspaceSlots; ++i)
                if (workspaceSaved(i) && ImGui::MenuItem((workspaceName(i) + (i == 1 ? " (back to the default)" : "") + "##del" + std::to_string(i)).c_str())) {
                    std::error_code ec;
                    fs::remove(fs::path(brand::configDir()) / "workspaces" / ("workspace" + std::to_string(i) + ".ini"), ec);
                }
            ImGui::EndMenu();
        }
        if (ImGui::MenuItem("Reset Workspace", keymap::label("global.reset_workspace"))) ui.resetWorkspace = true;
        ImGui::Separator();
        // bring a panel to the front (a tab hidden behind others, or a floating one)
        if (ImGui::MenuItem("Script Editor")) {
            ui.showScriptEditor = true;
            ImGui::SetWindowFocus("Script Editor");
        }
        // (a panel closed from its tab's right-click menu shows unticked: picking it opens it again, #105)
        for (const char* w : {"Viewer", "Node Graph", "Properties", "Curve Editor", "Dope Sheet", "Scopes", "Messages", "Timeline", "Nodes"})
            if (ImGui::MenuItem(w, nullptr, !app.panelClosed(w))) {
                if (!ui.maximized.empty() && ui.maximized != w) ui.maximized.clear();
                app.setPanelClosed(w, false);
                ImGui::SetWindowFocus(w);
            }
        ImGui::EndMenu();
    }
    drawScriptsMenu(app, ui);
    if (ImGui::BeginMenu("Help")) {
        if (ImGui::MenuItem("User Manual")) {
            // the manual next to the app (packages), inside a macOS app, or beside a dev build
            std::string found;
            const fs::path exe(app.exeDir);
            for (const fs::path& p : {exe / ".." / "Welder-Manual.html", exe / "Welder-Manual.html",
                                      exe / ".." / "Resources" / "Welder-Manual.html"}) {
                std::error_code ec;
                if (fs::exists(p, ec)) {
                    found = fs::weakly_canonical(p, ec).string();
                    break;
                }
            }
            if (found.empty()) app.message("Welder-Manual.html isn't next to Welder (build it with tools/build_manual.py)");
            else if (!ml::openFolder(found)) app.message("nothing found to open it with: the manual is " + found);
        }
        if (ImGui::MenuItem("Keyboard Shortcuts...")) ui.showShortcuts = true;
        ImGui::Separator();
        if (ImGui::MenuItem("Report a Bug...")) ml::openFolder("https://github.com/weldereffects/welder/issues/new/choose");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Opens Welder's issue page on GitHub (Welder %s)", STRATA_VERSION);
        if (ImGui::MenuItem("Open Crash Reports Folder")) {
            std::error_code ec;
            fs::create_directories(crash::dir(), ec);
            ml::openFolder(crash::dir());
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Attach the newest crash-<time>.txt to a bug report");
        ImGui::Separator();
        const bool checking = app.updateChecker.state() == update::Checker::State::Checking;
        if (ImGui::MenuItem(checking ? "Checking for Updates..." : "Check for Updates", nullptr, false, !checking)) {
            ui.updateManual = true;
            startUpdateCheck(app);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Asks GitHub whether there is a newer Welder than %s", STRATA_VERSION);
        if (ImGui::MenuItem("About Welder")) ui.showAbout = true;
        ImGui::EndMenu();
    }
    // Title / status on the right.
    std::string title = (app.compPath.empty() ? std::string("untitled") : fs::path(app.compPath).filename().string()) + (app.dirty ? " *" : "");
    float w = ImGui::CalcTextSize(title.c_str()).x;
    if (const update::Release* u = offeredUpdate(app)) {  // "Update available: 0.2.4", left of the title
        const std::string label = "Update available: " + u->version;
        const float lw = ImGui::CalcTextSize(label.c_str()).x + ImGui::GetStyle().ItemSpacing.x * 2;
        ImGui::SameLine(ImGui::GetWindowWidth() - w - 16 - lw - ImGui::GetFontSize());
        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::ColorConvertU32ToFloat4(themeAccent()));
        if (ImGui::MenuItem(label.c_str())) ui.showUpdate = true;
        ImGui::PopStyleColor();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("You have %s. Click for what's new and the download", STRATA_VERSION);
    }
    ImGui::SameLine(ImGui::GetWindowWidth() - w - 16);
    ImGui::TextDisabled("%s", title.c_str());
    ImGui::EndMainMenuBar();
}

// ------------------------------------------------------------------ toolbar

// A line icon for each node category (drawn, so it is sharp at any UI scale): one stroke
// weight, outlines only, centred on c, about 2s across, in col.
void categoryIcon(ImDrawList* dl, const std::string& cat, ImVec2 c, float s, ImU32 col) {
    const float t = std::max(1.25f, s * 0.11f);  // line weight
    const float rr = s * 0.14f;                  // corner radius
    auto P = [&](float x, float y) { return ImVec2(c.x + x * s, c.y + y * s); };
    auto poly = [&](std::initializer_list<ImVec2> q, bool closed) {
        dl->AddPolyline(q.begin(), (int)q.size(), col, closed ? ImDrawFlags_Closed : 0, t);
    };
    if (cat == "Image") {  // a picture: frame, mountains, sun
        dl->AddRect(P(-1, -0.8f), P(1, 0.8f), col, rr, 0, t);
        poly({P(-0.8f, 0.6f), P(-0.25f, -0.05f), P(0.12f, 0.35f), P(0.4f, 0.1f), P(0.8f, 0.6f)}, false);
        dl->AddCircle(P(0.45f, -0.35f), s * 0.17f, col, 0, t);
    } else if (cat == "Draw") {  // a pencil
        poly({P(-0.85f, 0.85f), P(-0.75f, 0.45f), P(0.45f, -0.75f), P(0.75f, -0.45f), P(-0.45f, 0.75f)}, true);
        dl->AddLine(P(0.25f, -0.55f), P(0.55f, -0.25f), col, t);
    } else if (cat == "Time") {  // a clock
        dl->AddCircle(c, s * 0.9f, col, 0, t);
        poly({P(0, -0.55f), c, P(0.4f, 0.25f)}, false);
    } else if (cat == "Channel") {  // three overlapping channels (R, G, B)
        const float r = s * 0.5f;
        dl->AddCircle(P(0, -0.36f), r, col, 0, t);
        dl->AddCircle(P(-0.38f, 0.3f), r, col, 0, t);
        dl->AddCircle(P(0.38f, 0.3f), r, col, 0, t);
    } else if (cat == "Color") {  // a paint drop
        const ImVec2 o = P(0, 0.28f);
        const float r = s * 0.62f;
        dl->PathArcTo(o, r, -0.35f, 3.14159f + 0.35f, 20);
        dl->PathLineTo(P(0, -0.98f));
        dl->PathStroke(col, ImDrawFlags_Closed, t);
        dl->PathArcTo(o, r * 0.55f, 0.35f, 1.25f, 8);
        dl->PathStroke(col, 0, t);
    } else if (cat == "Filter") {  // a blur: a sharp step softened into a bell curve
        ImVec2 pts[25];
        for (int i = 0; i < 25; ++i) {
            const float x = -1 + 2.0f * i / 24;
            pts[i] = P(x, 0.62f - 1.25f * std::exp(-x * x * 4.5f));
        }
        dl->AddPolyline(pts, 25, col, 0, t);
        dl->AddLine(P(-1, 0.8f), P(1, 0.8f), col, t);
    } else if (cat == "Keyer") {  // a key
        dl->AddCircle(P(-0.5f, 0), s * 0.38f, col, 0, t);
        dl->AddLine(P(-0.12f, 0), P(0.95f, 0), col, t);
        dl->AddLine(P(0.55f, 0), P(0.55f, 0.36f), col, t);
        dl->AddLine(P(0.85f, 0), P(0.85f, 0.3f), col, t);
    } else if (cat == "Merge") {  // two layers over each other
        dl->AddRect(P(-0.9f, -0.9f), P(0.35f, 0.35f), col, rr, 0, t);
        dl->AddRect(P(-0.35f, -0.35f), P(0.9f, 0.9f), col, rr, 0, t);
    } else if (cat == "Transform") {  // move: arrows in four directions
        dl->AddLine(P(-0.9f, 0), P(0.9f, 0), col, t);
        dl->AddLine(P(0, -0.9f), P(0, 0.9f), col, t);
        const float h = 0.28f, e = 0.92f, b = 0.62f;
        poly({P(-h, -b), P(0, -e), P(h, -b)}, false);
        poly({P(-h, b), P(0, e), P(h, b)}, false);
        poly({P(-b, -h), P(-e, 0), P(-b, h)}, false);
        poly({P(b, -h), P(e, 0), P(b, h)}, false);
    } else if (cat == "Stylize") {  // sparkles
        auto star = [&](float x, float y, float r) {
            const float k = 0.28f;
            poly({P(x, y - r), P(x + r * k, y - r * k), P(x + r, y), P(x + r * k, y + r * k), P(x, y + r), P(x - r * k, y + r * k),
                  P(x - r, y), P(x - r * k, y - r * k)},
                 true);
        };
        star(-0.2f, 0.15f, 0.8f);
        star(0.62f, -0.6f, 0.36f);
    } else if (cat == "3D") {  // a cube
        const ImVec2 top = P(0, -0.95f), l = P(-0.85f, -0.48f), r = P(0.85f, -0.48f), m = P(0, -0.02f);
        const ImVec2 bl = P(-0.85f, 0.5f), br = P(0.85f, 0.5f), b = P(0, 0.97f);
        poly({top, r, br, b, bl, l}, true);
        poly({l, m, r}, false);
        dl->AddLine(m, b, col, t);
    } else if (cat == "Deep") {  // samples stacked in depth: three offset cards
        for (int i = 2; i >= 0; --i) {
            const float o = -0.45f + i * 0.45f;
            dl->AddRect(P(-0.95f + o + 0.45f, -0.95f + 0.45f - o), P(0.05f + o + 0.45f, 0.05f + 0.45f - o), col, rr, 0, t);
        }
    } else if (cat == "Value") {  // a graph: axes and a wave
        poly({P(-0.9f, -0.9f), P(-0.9f, 0.9f), P(0.95f, 0.9f)}, false);
        ImVec2 pts[21];
        for (int i = 0; i < 21; ++i) {
            const float x = -0.75f + 1.6f * i / 20;
            pts[i] = P(x, 0.05f - 0.55f * std::sin((x + 0.75f) * 4.2f));
        }
        dl->AddPolyline(pts, 21, col, 0, t);
    } else if (cat == "AI") {  // a small neural network
        const ImVec2 in[3] = {P(-0.75f, -0.65f), P(-0.75f, 0), P(-0.75f, 0.65f)};
        const ImVec2 hid[2] = {P(0.05f, -0.35f), P(0.05f, 0.35f)};
        const ImVec2 out = P(0.8f, 0);
        const float r = s * 0.17f;
        auto edge = [&](ImVec2 a, ImVec2 b) {  // stop at the circles' rims
            const float dx = b.x - a.x, dy = b.y - a.y, d = std::sqrt(dx * dx + dy * dy);
            if (d > 2 * r) dl->AddLine(ImVec2(a.x + dx / d * r, a.y + dy / d * r), ImVec2(b.x - dx / d * r, b.y - dy / d * r), col, t * 0.8f);
        };
        for (auto& a : in)
            for (auto& h : hid) edge(a, h);
        for (auto& h : hid) edge(h, out);
        for (auto& a : in) dl->AddCircle(a, r, col, 0, t);
        for (auto& h : hid) dl->AddCircle(h, r, col, 0, t);
        dl->AddCircle(out, r, col, 0, t);
    } else if (cat == "Other") {  // a grid of tiles
        const float g = 0.16f;
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 2; ++i) {
                const float x0 = -0.85f + i * (0.85f + g), y0 = -0.85f + j * (0.85f + g);
                dl->AddRect(P(x0, y0), P(x0 + 0.85f - g, y0 + 0.85f - g), col, rr, 0, t);
            }
    } else if (cat == "MoGraph") {  // a screen with a waveform
        dl->AddRect(P(-1, -0.75f), P(1, 0.75f), col, rr, 0, t);
        ImVec2 w[7];
        for (int i = 0; i < 7; ++i) w[i] = P(-0.75f + i * 0.25f, ((i & 1) ? -0.3f : 0.3f));
        dl->AddPolyline(w, 7, col, 0, t);
    } else if (cat == "OFX") {  // a plug
        dl->AddRect(P(-0.55f, -0.3f), P(0.55f, 0.35f), col, rr, 0, t);
        dl->AddLine(P(-0.28f, -0.3f), P(-0.28f, -0.85f), col, t);
        dl->AddLine(P(0.28f, -0.3f), P(0.28f, -0.85f), col, t);
        dl->AddLine(P(0, 0.35f), P(0, 0.95f), col, t);
    } else {
        dl->AddCircle(c, s * 0.8f, col, 0, t);
    }
}

void drawToolbar(App& app, UiState& ui) {
    if (!ui.ofxScanned) {
        ui.ofxScanned = true;
        ui.ofxPlugins = listOfxPluginsForUi();
        if (auto blocked = ofxBlockedPlugins(); !blocked.empty())
            app.message(std::to_string(blocked.size()) + " OFX plugin" + (blocked.size() > 1 ? "s" : "") +
                        " skipped because it crashed Welder while loading (Edit > Preferences > OFX to retry): " +
                        fs::path(blocked.front()).filename().string() + (blocked.size() > 1 ? ", ..." : ""));
    }
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(4, 6));
    ImGui::Begin(ui.win("Nodes").c_str(), nullptr, ImGuiWindowFlags_NoScrollbar);  // floating, it keeps a title bar to move it by
    ui.noteHover("Nodes");
    ImGui::PopStyleVar();
    float w = ImGui::GetContentRegionAvail().x;
    for (auto& cat : categories()) {
        if (cat == "OFX" && ui.ofxPlugins.empty()) continue;
        // flat buttons: a line icon, a soft tile when hovered, an accent bar while its menu is open
        const std::string pop = "tb_" + cat;
        const bool open = ImGui::IsPopupOpen(pop.c_str());
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImGui::GetStyleColorVec4(ImGuiCol_FrameBgHovered));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImGui::GetStyleColorVec4(ImGuiCol_FrameBgActive));
        if (ImGui::Button(("##" + cat).c_str(), ImVec2(w, w))) ImGui::OpenPopup(pop.c_str());
        ImGui::PopStyleColor(3);
        {
            const bool hot = ImGui::IsItemHovered() || ImGui::IsItemActive();
            const ImVec2 mn = ImGui::GetItemRectMin(), mx = ImGui::GetItemRectMax();
            ImDrawList* dl = ImGui::GetWindowDrawList();
            if (open) {
                dl->AddRectFilled(mn, mx, ImGui::GetColorU32(ImGuiCol_FrameBgActive), ImGui::GetStyle().FrameRounding);
                const float bw = std::max(2.0f, theme().uiScale * 3.0f);
                dl->AddRectFilled(ImVec2(mn.x, mn.y + 4), ImVec2(mn.x + bw, mx.y - 4), themeAccent(), bw * 0.5f);
            }
            const ImU32 ic = open ? themeAccent() : hot ? theme().text : theme().icon;
            categoryIcon(dl, cat, ImVec2((mn.x + mx.x) * 0.5f, (mn.y + mx.y) * 0.5f), (mx.x - mn.x) * 0.27f, ic);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", cat.c_str());
        if (ImGui::BeginPopup(pop.c_str())) {
            ImGui::TextDisabled("%s", cat.c_str());
            ImGui::Separator();
            if (cat == "OFX") {
                for (auto& [pid, label] : ui.ofxPlugins)
                    if (ImGui::MenuItem(label.c_str(), pid.c_str())) createNode(app, ui, "OFX", {{"plugin", pid}});
            } else {
                if (std::string t = nodeCategoryMenuItems(cat); !t.empty()) createNode(app, ui, t);
            }
            ImGui::EndPopup();
        }
    }
    ImGui::End();
}

// Playback within in/out (or the frame range), looping, at most at the comp fps,
// advancing only once the current frame has been shown. Runs every frame, even
// when the timeline is hidden behind a maximized panel.
void tickPlayback(App& app, UiState& ui) {
    if (!app.playing) {
        ui.measuredFps = 0;
        ui.lastAdvance = 0;
        return;
    }
    Comp& c = *app.comp;
    auto [visA, visB] = app.visibleRange();
    const int first = (int)std::floor(visA), last = (int)std::ceil(visB), f = (int)std::lround(app.frame);
    auto [inD, outD] = app.playRange();
    const int inF = (int)inD, outF = (int)outD;
    double now = ImGui::GetTime();
    ViewResult r = app.result();
    bool shown = !app.rendering() && (r.frame == app.frame || app.viewed.empty());
    if (shown && now - ui.lastPlayTime >= 1.0 / std::max(1.0, c.fps)) {
        // the real rate, shown in the timeline's fps box, as is standard
        if (ui.lastAdvance > 0 && now > ui.lastAdvance) {
            double inst = 1.0 / (now - ui.lastAdvance);
            ui.measuredFps = ui.measuredFps > 0 ? ui.measuredFps * 0.85 + inst * 0.15 : inst;
        }
        ui.lastAdvance = now;
        // a little catch-up keeps the average on the fps instead of below it
        const double period = 1.0 / std::max(1.0, c.fps);
        ui.lastPlayTime += period;
        if (now - ui.lastPlayTime > period) ui.lastPlayTime = now;  // fell behind: don't rush to catch up
        int next = f + (app.playDir < 0 ? -1 : 1);
        if (ui.playMode == 1 && (next > outF || next < inF)) {  // bounce
            app.playDir = -app.playDir;
            next = f + (app.playDir < 0 ? -1 : 1);
        } else if (ui.playMode == 2 && (next > outF || next < inF)) {  // stop at the end
            app.playing = false;
            ui.measuredFps = 0;
            ui.lastAdvance = 0;
            return;
        }
        if (next > outF) next = inF;
        if (next < inF) next = outF;
        if (f < inF || f > outF) next = app.playDir < 0 ? outF : inF;
        next = std::clamp(next, first, last);
        if (next != f) {
            app.frame = next;
            app.requestView();
        }
    }
}

// ------------------------------------------------------------------ messages

void drawMessages(App& app, UiState& ui) {
    ImGui::Begin(ui.win("Messages").c_str());
    ui.noteHover("Messages");
    for (auto& m : app.log) {
        bool err = m.rfind("error", 0) == 0;
        bool warn = m.rfind("warning", 0) == 0 || m.rfind("  ", 0) == 0;
        if (err) ImGui::TextColored(ImVec4(1, .45f, .4f, 1), "%s", m.c_str());
        else if (warn) ImGui::TextColored(ImVec4(1, .8f, .4f, 1), "%s", m.c_str());
        else ImGui::TextUnformatted(m.c_str());
    }
    if (ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 5) ImGui::SetScrollHereY(1.0f);
    ImGui::End();
}

// ------------------------------------------------------------------ dialogs

// ------------------------------------------------------------------ preferences

namespace {

uintmax_t folderBytes(const fs::path& p) {
    uintmax_t n = 0;
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(p, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        std::error_code ec2;
        if (it->is_regular_file(ec2)) n += it->file_size(ec2);
    }
    return n;
}

std::string gbText(uintmax_t b) {
    char s[32];
    if (b < (uintmax_t)1 << 30) std::snprintf(s, sizeof s, "%.0f MB", b / 1048576.0);
    else std::snprintf(s, sizeof s, "%.1f GB", b / 1073741824.0);
    return s;
}

void emptyFolder(const fs::path& p) {
    std::error_code ec;
    for (auto& e : fs::directory_iterator(p, ec)) fs::remove_all(e.path(), ec);
}

}  // namespace

// ------------------------------------------------------------------ dev mode
// Preferences > Dev mode: a PR's or main's CI build swapped into this install (core/DevMode.h).
static void drawDevMode(App& app, UiState& ui) {
    ImGui::SeparatorText("Dev mode");
    ImGui::TextWrapped("Try a fix before it's released. GitHub builds every pull request and every change to main; dev mode "
                       "downloads that build, checks it against GitHub's SHA-256, and swaps in only the files that differ. "
                       "Revert puts this release's own files back.");
    if (devmode::artifactName().empty()) {
        ImGui::TextDisabled("(Windows and Linux only: GitHub builds the Mac version only for releases)");
        return;
    }
    if (app.devRoot.empty()) {
        ImGui::TextDisabled("(only for Welder unpacked from a release zip: this one runs from %s)", app.exeDir.c_str());
        return;
    }
    static devmode::Installed cur;
    static bool loaded = false, restartNeeded = false;
    static int tokenState = -1;  // -1 not looked at yet, 0 none, 1 saved
    static char tokBuf[256] = {}, srcBuf[256] = {};
    if (!loaded) {
        cur = devmode::loadInstalled(app.devRoot);
        loaded = true;
    }
    if (tokenState < 0) tokenState = devmode::loadToken().empty() ? 0 : 1;
    const ImVec4 warn(1.0f, 0.75f, 0.3f, 1.0f), bad(1.0f, 0.45f, 0.4f, 1.0f);
    auto restartButton = [&] {
        if (ImGui::Button("Restart Welder")) {
            app.restartAfterQuit = true;
            ui.requestQuit = true;  // (unsaved changes are asked about first)
            ImGui::CloseCurrentPopup();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Closes Welder (asking about unsaved changes) and opens it again with this comp");
    };

    // what's installed
    if (cur.active()) {
        ImGui::Text("Installed: %s", cur.label().c_str());
        if (!cur.title.empty()) ImGui::TextWrapped("%s", cur.title.c_str());
        ImGui::TextDisabled("on top of Welder %s, since %s (%d file%s)", cur.baseVersion.c_str(), cur.appliedAt.c_str(),
                            (int)cur.files.size(), cur.files.size() == 1 ? "" : "s");
        if (cur.requirementsChanged)
            ImGui::TextColored(warn, "The AI nodes' Python packages changed: run bin\\ml\\setup-ml.bat again (Machine Learning panel > Setup).");
        if (ImGui::Button(("Revert to Welder " + cur.baseVersion).c_str())) {
            std::string err;
            const bool program = std::any_of(cur.files.begin(), cur.files.end(),
                                             [](const devmode::Installed::File& x) { return !devmode::liveFile(x.path); });
            if (devmode::revert(app.devRoot, &err)) {
                app.message("Dev mode: the files of Welder " + cur.baseVersion + " are back" +
                            (program ? "; restart Welder to finish" : ""));
                ml::stopWorker();  // the next AI job starts the release's worker
                restartNeeded = program;
                if (!program) app.devLabel.clear();
            } else {
                app.message("error: dev mode revert: " + err + " (close Welder and run .dev\\revert.bat)");
            }
            cur = devmode::loadInstalled(app.devRoot);
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Puts back the files dev mode replaced. If Welder won't start after a dev build,\n"
                              "Welder-safe-mode.bat offers the same (or run .dev\\revert.bat in the Welder folder).");
        if (!cur.runUrl.empty()) {
            ImGui::SameLine();
            if (ImGui::Button("Open CI run")) ml::openFolder(cur.runUrl);
        }
    }
    if (restartNeeded) {
        ImGui::TextColored(warn, "Restart Welder to use the new files.");
        ImGui::SameLine();
        restartButton();
    }

    // the token
    kit::rowLabel("GitHub token");
    if (devmode::tokenFromEnv()) {
        ImGui::TextDisabled("from WELDER_GITHUB_TOKEN");
    } else if (tokenState == 1) {
        ImGui::TextUnformatted("saved");
        ImGui::SameLine();
        if (ImGui::SmallButton("Remove")) {
            devmode::saveToken("", nullptr);
            tokenState = -1;
        }
    } else {
        const float bw = ImGui::CalcTextSize("Get a token...").x + ImGui::GetStyle().FramePadding.x * 2;
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - bw * 2 - ImGui::GetStyle().ItemSpacing.x * 2);
        const bool enter = ImGui::InputTextWithHint("##devtok", "ghp_...", tokBuf, sizeof tokBuf,
                                                    ImGuiInputTextFlags_Password | ImGuiInputTextFlags_EnterReturnsTrue);
        ImGui::SameLine();
        if ((ImGui::Button("Save", ImVec2(bw, 0)) || enter) && tokBuf[0]) {
            std::string err;
            if (devmode::saveToken(tokBuf, &err)) app.message("Dev mode: token saved");
            else app.message("error: " + err);
            std::memset(tokBuf, 0, sizeof tokBuf);
            tokenState = -1;
        }
        ImGui::SameLine();
        if (ImGui::Button("Get a token...", ImVec2(bw, 0))) ml::openFolder(devmode::kNewTokenPage);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("GitHub asks for a token with Actions access to download builds, even from a public repository.\n"
                              "Opens GitHub's form for a fine-grained token: under Repository access pick Only select\n"
                              "repositories > weldereffects/welder, check Permissions > Actions is Read-only, then Generate.\n"
                              "(A classic token with the repo scope works too; one with no scopes is refused.)\n"
                              "Welder keeps it in its settings folder, encrypted for your Windows account.");
    }

    // what to install
    auto& f = app.devFetcher;
    const auto st = f.state();
    kit::rowLabel("build of");
    ImGui::BeginDisabled(st == devmode::Fetcher::State::Busy || st == devmode::Fetcher::State::Ready);
    const float fw = ImGui::CalcTextSize("Find build").x + ImGui::GetStyle().FramePadding.x * 2;
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - fw - ImGui::GetStyle().ItemSpacing.x);
    const bool go = ImGui::InputTextWithHint("##devsrc", "a PR (157), main, or a commit", srcBuf, sizeof srcBuf,
                                             ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::SameLine();
    const devmode::Source src = devmode::parseSource(srcBuf);
    ImGui::BeginDisabled(src.kind == devmode::Source::None);
    if (ImGui::Button("Find build", ImVec2(fw, 0)) || (go && src.kind != devmode::Source::None))
        f.start(src, app.devRoot, STRATA_VERSION);
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    if (srcBuf[0] && src.kind == devmode::Source::None) ImGui::TextDisabled("(a PR number or link, \"main\", or a commit)");

    if (st == devmode::Fetcher::State::Busy) {
        ImGui::TextUnformatted(f.step().c_str());
        const double p = f.progress();
        if (p >= 0) ImGui::ProgressBar((float)p, ImVec2(-1, 0));
        if (ImGui::Button("Cancel##dev")) f.cancel();
    } else if (st == devmode::Fetcher::State::Failed) {
        ImGui::PushTextWrapPos(0);
        ImGui::TextColored(bad, "%s", f.error().c_str());
        ImGui::PopTextWrapPos();
        if (ImGui::Button("OK##devfail")) {
            f.reset();
            devmode::cleanup(app.devRoot);
            tokenState = -1;
        }
    } else if (st == devmode::Fetcher::State::Ready) {
        const devmode::Installed info = f.info();
        const auto changes = f.changes();
        ImGui::Text("%s @ %s", info.source.c_str(), info.sha.substr(0, 7).c_str());
        if (!info.title.empty()) ImGui::TextWrapped("%s", info.title.c_str());
        if (!info.runUrl.empty()) {
            ImGui::SameLine();
            if (ImGui::SmallButton("CI run")) ml::openFolder(info.runUrl);
        }
        bool done = false;
        if (changes.empty()) {
            ImGui::TextDisabled("Every file is the same as this install's: nothing to swap.");
            done = ImGui::Button("OK##devsame");
        } else {
            ImGui::Text("%d file%s differ%s from this install:", (int)changes.size(), changes.size() == 1 ? "" : "s",
                        changes.size() == 1 ? "s" : "");
            const float h = ImGui::GetTextLineHeightWithSpacing() * std::min<float>(8.5f, (float)changes.size() + 0.5f);
            if (ImGui::BeginChild("##devfiles", ImVec2(0, h), ImGuiChildFlags_Borders)) {
                for (const auto& c : changes) ImGui::Text("%s %s", c.added ? "new " : "     ", c.path.c_str());
            }
            ImGui::EndChild();
            if (info.needsRestart) ImGui::TextDisabled("Program files change: Welder uses them after a restart.");
            else ImGui::TextDisabled("Only the AI worker / docs change: used from the next AI job, no restart.");
            if (ImGui::Button("Install")) {
                std::string err;
                if (devmode::apply(app.devRoot, f.newRoot(), changes, info, &err)) {
                    cur = devmode::loadInstalled(app.devRoot);
                    ml::stopWorker();  // the next AI job starts the new worker
                    if (cur.needsRestart) restartNeeded = true;
                    else app.devLabel = cur.label();
                    app.message("Dev mode: " + cur.label() + " installed" + (cur.needsRestart ? ": restart Welder to use it" : ""));
                } else {
                    app.message("error: dev mode: " + err);
                    cur = devmode::loadInstalled(app.devRoot);
                }
                done = true;
            }
            ImGui::SameLine();
            done |= ImGui::Button("Cancel##devready");
        }
        if (done) {
            f.reset();
            devmode::cleanup(app.devRoot);
        }
    }
}

// Preferences' pages, in the list down its left side, with the number UiState::prefsTab picks them by
// (1, the Colours page before it joined Appearance, opens Appearance).
static const struct {
    const char* name;
    int id;
} kPrefsPages[] = {{"Appearance", 0}, {"Keyboard and mouse", 2}, {"Roto", 3},       {"Node Graph", 5}, {"OFX", 6},
                   {"Autosave", 7},   {"Python", 8},             {"MCP server", 9}, {"Updates", 10},  {"Caches", 11},
                   {"ML models", kPrefsModelsPage}};

// A box with a title bar around a group of settings (Preferences). Boxes don't nest.
static ImDrawListSplitter gPrefsSplit;
static ImVec2 gPrefsBoxStart;
static float gPrefsBoxW = 0;
void prefsBox(const char* title) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    gPrefsBoxStart = ImGui::GetCursorScreenPos();
    gPrefsBoxW = ImGui::GetContentRegionAvail().x - 1;
    gPrefsSplit.Split(dl, 2);
    gPrefsSplit.SetCurrentChannel(dl, 1);
    const float h = ImGui::GetFrameHeight() + 2;
    ImFont* f = theme().medium ? theme().medium : ImGui::GetFont();
    dl->AddText(f, ImGui::GetFontSize(), ImVec2(gPrefsBoxStart.x + 8, gPrefsBoxStart.y + (h - ImGui::GetFontSize()) * 0.5f),
                theme().value, title);
    ImGui::Dummy(ImVec2(gPrefsBoxW, h + 2));
    ImGui::Indent(8);
    ImGui::PushItemWidth(-8);
}
void prefsBoxEnd() {
    ImGui::PopItemWidth();
    ImGui::Unindent(8);
    ImGui::Dummy(ImVec2(0, 2));
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 a = gPrefsBoxStart, b(a.x + gPrefsBoxW, ImGui::GetCursorScreenPos().y - ImGui::GetStyle().ItemSpacing.y + 4);
    const float h = ImGui::GetFrameHeight() + 2, r = 4 * theme().rounding;
    gPrefsSplit.SetCurrentChannel(dl, 0);
    dl->AddRectFilled(a, b, theme().card, r);
    ImVec4 cv = ImGui::ColorConvertU32ToFloat4(theme().card), fv = ImGui::ColorConvertU32ToFloat4(theme().frame);
    const ImU32 bar = ImGui::ColorConvertFloat4ToU32(ImVec4((cv.x + fv.x) * 0.5f, (cv.y + fv.y) * 0.5f, (cv.z + fv.z) * 0.5f, 1));
    dl->AddRectFilled(a, ImVec2(b.x, a.y + h), bar, r, ImDrawFlags_RoundCornersTop);
    dl->AddRect(a, b, theme().cardBorder, r);
    gPrefsSplit.Merge(dl);
    ImGui::Dummy(ImVec2(0, 6));
}

// Preferences > Colours: the look (Look.h). Any change applies before the next frame and is saved.
static ImU32 rgbU32(int v) { return IM_COL32((v >> 16) & 255, (v >> 8) & 255, v & 255, 255); }
static ImU32 greyU32(float v) {
    const int g = std::clamp((int)std::lround(v * 255), 0, 255);
    return IM_COL32(g, g, g, 255);
}

// Colours' preview: a small comp drawn the way the node graph will draw it with this look (canvas,
// grid, tile style and shape, node colours, names, pipes), Merge1 selected.
static void drawLookPreview(float w, float h) {
    const Look& l = look();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 o = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(w, h));
    dl->PushClipRect(o, ImVec2(o.x + w, o.y + h), true);
    dl->AddRectFilled(o, ImVec2(o.x + w, o.y + h), theme().canvas);
    if (l.gridDots)
        for (float y = o.y + 8; y < o.y + h; y += 16)
            for (float x = o.x + 8; x < o.x + w; x += 16) dl->AddRectFilled(ImVec2(x, y), ImVec2(x + 1.5f, y + 1.5f), theme().grid);
    const float fs = ImGui::GetFontSize();
    const float tw = std::min(fs * 5.6f, w * 0.3f), th = fs * 1.55f;
    struct N {
        const char *name, *type;
        float x, y;
    };
    const N ns[] = {{"Read1", "Read", 0.3f, 0.09f},       {"Roto1", "Roto", 0.3f, 0.27f},   {"Blur1", "Blur", 0.3f, 0.45f},
                    {"Grade1", "Grade", 0.3f, 0.63f},     {"Read2", "Read", 0.76f, 0.09f},  {"Transform1", "Transform", 0.76f, 0.27f},
                    {"Merge1", "Merge", 0.53f, 0.79f},    {"Write1", "Write", 0.53f, 0.94f}};
    auto centre = [&](int i) { return ImVec2(std::round(o.x + ns[i].x * w), std::round(o.y + ns[i].y * h)); };
    auto fillOf = [&](int i) { return (ImU32)lookNodeColor(ns[i].type, categoryOf(ns[i].type)); };
    // pipes first: down from the source, across, down into the input (a: its x offset on the tile)
    struct P {
        int from, to;
        float a;
        const char* label;
    };
    const P ps[] = {{0, 1, 0, nullptr}, {1, 2, 0, nullptr}, {2, 3, 0, nullptr}, {4, 5, 0, nullptr},
                    {3, 6, -0.25f, "A"}, {5, 6, 0.25f, "B"}, {6, 7, 0, nullptr}};
    for (auto& p : ps) {
        const ImVec2 s = centre(p.from), d = centre(p.to);
        const ImVec2 a(s.x, s.y + th * 0.5f), b(d.x + p.a * tw, d.y - th * 0.5f);
        const ImU32 col = l.tintPipes ? fillOf(p.from) : l.pipe >= 0 ? rgbU32(l.pipe) : IM_COL32(210, 210, 210, 255);
        const float my = std::round((a.y + b.y) * 0.5f);
        if (std::fabs(a.x - b.x) < 1) dl->AddLine(a, ImVec2(b.x, b.y - 5), col, 1.5f);
        else {
            dl->PathLineTo(a);
            dl->PathLineTo(ImVec2(a.x, my));
            dl->PathLineTo(ImVec2(b.x, my));
            dl->PathLineTo(ImVec2(b.x, b.y - 5));
            dl->PathStroke(col, 0, 1.5f);
        }
        dl->AddTriangleFilled(ImVec2(b.x - 4, b.y - 6), ImVec2(b.x + 4, b.y - 6), b, col);
        if (p.label) dl->AddText(ImVec2(b.x + 5, b.y - fs - 2), theme().muted, p.label);
    }
    const float rad = l.shape == "square" ? 0.0f : l.shape == "pill" ? th * 0.5f : 4.0f;
    const bool bevel = l.shape == "bevel";
    for (int i = 0; i < (int)(sizeof ns / sizeof ns[0]); ++i) {
        const ImVec2 c = centre(i), p0(c.x - tw * 0.5f, c.y - th * 0.5f), p1(c.x + tw * 0.5f, c.y + th * 0.5f);
        auto path = [&](float e) {
            const ImVec2 a(p0.x - e, p0.y - e), b(p1.x + e, p1.y + e);
            if (bevel) {
                const float k = th * 0.3f + e * 0.4f;
                const ImVec2 pts[8] = {{a.x + k, a.y}, {b.x - k, a.y}, {b.x, a.y + k}, {b.x, b.y - k},
                                       {b.x - k, b.y}, {a.x + k, b.y}, {a.x, b.y - k}, {a.x, a.y + k}};
                for (auto& q : pts) dl->PathLineTo(q);
            } else
                dl->PathRect(a, b, rad > 0 ? rad + e : 0);
        };
        const ImU32 col = fillOf(i);
        const bool sel = std::string(ns[i].name) == "Merge1";
        ImU32 text = theme().tileText;
        if (l.tiles == "solid") {
            path(0), dl->PathFillConvex(col);
            path(0), dl->PathStroke(IM_COL32(12, 12, 12, 255), ImDrawFlags_Closed, 1.0f);
            text = tileTextFor(col);
        } else if (l.tiles == "outline") {
            path(0), dl->PathFillConvex(theme().tile);
            path(0), dl->PathStroke(col, ImDrawFlags_Closed, 2.0f);
        } else {  // strip / underline: a quiet tile, the colour along its top or bottom
            path(0), dl->PathFillConvex(theme().tile);
            const bool under = l.tiles == "underline";
            dl->PushClipRect(ImVec2(p0.x - 1, under ? p1.y - 3.5f : p0.y - 1), ImVec2(p1.x + 1, under ? p1.y + 1 : p0.y + 3.5f), true);
            path(0), dl->PathFillConvex(col);
            dl->PopClipRect();
            path(0), dl->PathStroke(IM_COL32(12, 12, 12, 160), ImDrawFlags_Closed, 1.0f);
        }
        if (sel) path(2.5f), dl->PathStroke(theme().accent, ImDrawFlags_Closed, 2.0f);
        const ImVec2 ts = ImGui::CalcTextSize(ns[i].name);
        dl->AddText(ImVec2(std::round(c.x - ts.x * 0.5f), std::round(c.y - ts.y * 0.5f)), text, ns[i].name);
    }
    dl->PopClipRect();
}

static void drawLookPrefs(App& app, UiState& ui) {
    Look& l = look();
    static std::string current;  // the user preset it came from ("" = a built-in theme)
    static std::string err;
    static bool saveLater = false;
    bool changed = false;
    const float fs = ImGui::GetFontSize();
    auto rgbToVec = [](int v) { return ImVec4(((v >> 16) & 255) / 255.f, ((v >> 8) & 255) / 255.f, (v & 255) / 255.f, 1); };
    auto vecToRgb = [](const ImVec4& c) {
        return (std::clamp((int)std::lround(c.x * 255), 0, 255) << 16) | (std::clamp((int)std::lround(c.y * 255), 0, 255) << 8) |
               std::clamp((int)std::lround(c.z * 255), 0, 255);
    };
    // a colour swatch with a picker; v < 0 shows `shown` (the theme's own) until it's changed
    auto colorEdit = [&](const char* id, int& v, ImU32 shown) {
        const ImVec4 c = v >= 0 ? rgbToVec(v) : ImGui::ColorConvertU32ToFloat4(shown);
        float f[3] = {c.x, c.y, c.z};
        if (ImGui::ColorEdit3(id, f, ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_NoLabel | ImGuiColorEditFlags_DisplayHex)) {
            v = vecToRgb(ImVec4(f[0], f[1], f[2], 1));
            changed = true;
        }
    };
    auto resetButton = [&](const char* id, bool show, const std::function<void()>& reset) {
        if (!show) return;
        ImGui::SameLine(0, 4);
        if (ImGui::SmallButton(id)) {
            reset();
            changed = true;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Back to the theme's own");
    };
    auto radioB = [&](const char* label, bool& v, bool val) {
        if (ImGui::RadioButton(label, v == val)) v = val, changed = true;
    };
    auto radioS = [&](const char* label, std::string& v, const char* val) {
        if (ImGui::RadioButton(label, v == val)) v = val, changed = true;
    };
    auto also = [&](const char* label) {  // a second setting on the row, with its own quiet label
        ImGui::SameLine(0, fs * 1.2f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextDisabled("%s", label);
        ImGui::SameLine();
    };
    auto next = [] { ImGui::SameLine(0, 12); };

    const float leftW = std::floor(ImGui::GetContentRegionAvail().x * 0.6f);
    ImGui::BeginChild("##look_left", ImVec2(leftW, 0));

    // ---- Preset
    prefsBox("Preset");
    kit::rowLabel("theme");
    {
        const bool asBuilt = l == builtinLook(l.base);
        std::string preview = current.empty() ? themeLabel(l.base) : current;
        if (!asBuilt && current.empty()) preview += "  (changed)";
        ImGui::SetNextItemWidth(-1);
        if (ImGui::BeginCombo("##lookpreset", preview.c_str())) {
            ImGui::TextDisabled("Themes");
            for (auto& t : themeNames())
                if (ImGui::Selectable(themeLabel(t).c_str(), current.empty() && t == l.base && asBuilt)) {
                    l = builtinLook(t);
                    if (t == "linux") app.newNodeOnA = true;  // (its feel: the selected node into A)
                    if (l.curvedPipes) app.curvedPipes = true;  // (Pewter: curved pipes)
                    current.clear();
                    changed = true;
                }
            const auto names = lookPresetNames();
            if (!names.empty()) {
                ImGui::Separator();
                ImGui::TextDisabled("Your presets");
                for (auto& nm : names)
                    if (ImGui::Selectable(nm.c_str(), nm == current)) {
                        err.clear();
                        if (loadLookPreset(nm, &err)) current = nm, changed = true;
                    }
            }
            ImGui::EndCombo();
        }
    }
    kit::skipLabel();
    if (ImGui::Button("Save as...")) ImGui::OpenPopup("save_look");
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Save this look as a preset of your own");
    ImGui::SameLine();
    ImGui::BeginDisabled(current.empty());
    if (ImGui::Button("Rename...")) ImGui::OpenPopup("rename_look");
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip(current.empty() ? "Pick one of your presets to rename it" : "Rename the preset \"%s\"", current.c_str());
    ImGui::SameLine();
    if (ImGui::Button("Import...")) {
        ImGui::CloseCurrentPopup();  // the browser takes over; Preferences comes back after
        UiState* u = &ui;
        openFileDialog(ui, "Import a look", false, {".json"}, [&app, u](const std::string& p) {
            std::string e;
            const std::string nm = importLook(p, &e);
            if (nm.empty()) app.message("error: " + e);
            else {
                current = nm;
                app.message("look \"" + nm + "\" imported");
            }
            u->pendingLook = true;
            app.themeName = look().base;
            app.themeChosen = true;
            app.saveSettings();
            u->showPrefs = true;
            u->prefsTab = 1;
        });
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Use a look someone exported (.json); it's added to your presets");
    ImGui::SameLine();
    if (ImGui::Button("Export...")) {
        ImGui::CloseCurrentPopup();
        UiState* u = &ui;
        openFileDialog(ui, "Export this look", true, {".json"}, [&app, u](const std::string& p) {
            std::string e;
            if (exportLook(p, &e)) app.message("look saved to " + p);
            else app.message("error: " + e);
            u->showPrefs = true;
            u->prefsTab = 1;
        });
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Save this look to a .json file to share");
    ImGui::SameLine();
    if (ImGui::Button("Revert")) {
        if (current.empty() || !loadLookPreset(current, &err)) l = builtinLook(l.base), current.clear();
        changed = true;
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip(current.empty() ? "Back to the theme as it comes" : "Back to the preset as it was saved");
    if (!current.empty()) {
        ImGui::SameLine();
        if (ImGui::Button("Delete")) {
            deleteLookPreset(current);
            app.message("preset \"" + current + "\" deleted");
            current.clear();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Delete the preset \"%s\" (the look in use stays)", current.c_str());
    }
    {
        std::string built = "Built in: ";
        for (size_t i = 0; i < themeNames().size(); ++i) {
            const std::string t = themeLabel(themeNames()[i]);
            built += (i ? " \xC2\xB7 " : "") + t.substr(0, t.find(" ("));
        }
        built += ".";
        const auto names = lookPresetNames();
        if (!names.empty()) {
            built += " Your presets: ";
            for (size_t i = 0; i < names.size(); ++i) built += (i ? ", \"" : "\"") + names[i] + "\"";
            built += ".";
        }
        kit::skipLabel();
        ImGui::PushTextWrapPos(0);
        ImGui::TextDisabled("%s", built.c_str());
        ImGui::PopTextWrapPos();
    }
    auto namePopup = [&](const char* id, const char* okLabel, const std::string& start, const std::function<bool(const char*)>& ok) {
        if (!ImGui::BeginPopup(id)) return;
        static char name[96] = "";
        if (ImGui::IsWindowAppearing()) {
            std::snprintf(name, sizeof name, "%s", start.c_str());
            ImGui::SetKeyboardFocusHere();
        }
        const bool enter = ImGui::InputText("name", name, sizeof name, ImGuiInputTextFlags_EnterReturnsTrue);
        kit::dialogButtons({okLabel, "Cancel"});
        if (ImGui::Button(okLabel) || enter) {
            err.clear();
            if (ok(name)) ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape)) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    };
    namePopup("save_look", "Save",
              current.empty() ? "My " + themeLabel(l.base).substr(0, themeLabel(l.base).find(' ')) : current, [&](const char* nm) {
                  if (!saveLookPreset(nm, &err)) return false;
                  current = nm;
                  app.message(std::string("look saved as \"") + nm + "\"");
                  return true;
              });
    namePopup("rename_look", "Rename", current, [&](const char* nm) {
        if (current.empty() || nm == current) return true;
        // the preset as saved goes under the new name; the look in use (perhaps changed since) stays
        const Look inUse = l;
        if (!loadLookPreset(current, &err)) return false;
        const bool saved = saveLookPreset(nm, &err);
        l = inUse;
        if (!saved) return false;
        deleteLookPreset(current);
        app.message("preset \"" + current + "\" renamed \"" + nm + "\"");
        current = nm;
        return true;
    });
    if (!err.empty()) ImGui::TextColored(ImVec4(1, 0.5f, 0.4f, 1), "%s", err.c_str());
    prefsBoxEnd();

    // ---- Interface
    prefsBox("Interface");
    kit::rowLabel("UI brightness", "The panels' grey. Fields, title bars and buttons keep their distance from it.");
    {
        float b = l.brightness >= 0 ? l.brightness : paletteBrightness(l.base);
        ImGui::SetNextItemWidth(fs * 12);
        if (ImGui::SliderFloat("##bright", &b, 0.0f, 1.0f, "%.3f")) {
            l.brightness = b;
            changed = true;
        }
        // the greys it makes: panels, fields, title bars, buttons
        ImGui::SameLine();
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float sw = fs * 1.7f, sh = ImGui::GetFrameHeight();
        const ImGuiCol cols[] = {ImGuiCol_WindowBg, ImGuiCol_FrameBg, ImGuiCol_TitleBgActive, ImGuiCol_Button};
        const char* tips[] = {"panels", "fields", "title bars", "buttons"};
        for (int i = 0; i < 4; ++i) {
            const ImVec2 a(p.x + i * sw, p.y);
            ImGui::GetWindowDrawList()->AddRectFilled(a, ImVec2(a.x + sw, a.y + sh), ImGui::GetColorU32(cols[i]));
            ImGui::GetWindowDrawList()->AddRect(a, ImVec2(a.x + sw, a.y + sh), theme().cardBorder);
            if (ImGui::IsMouseHoveringRect(a, ImVec2(a.x + sw, a.y + sh))) ImGui::SetTooltip("%s", tips[i]);
        }
        ImGui::Dummy(ImVec2(sw * 4, sh));
        resetButton("theme's##b", l.brightness >= 0, [&] { l.brightness = -1; });
    }
    kit::rowLabel("contrast", "How far fields, bars and buttons sit from the panel grey (1: the theme's)");
    ImGui::SetNextItemWidth(fs * 12);
    if (ImGui::SliderFloat("##contrast", &l.contrast, 0.4f, 2.0f, "%.2f")) changed = true;
    resetButton("theme's##c", std::fabs(l.contrast - 1) > 1e-3f, [&] { l.contrast = 1; });
    ImGui::SameLine();
    ImGui::TextDisabled("spread between fields, panels and bars");
    kit::rowLabel("accent");
    colorEdit("##accent", l.accent, theme().accent);
    resetButton("theme's##a", l.accent >= 0, [&] { l.accent = -1; });
    also("text");
    colorEdit("##text", l.text, theme().text);
    resetButton("theme's##t", l.text >= 0, [&] { l.text = -1; });
    also("viewer surround");
    colorEdit("##viewerbg", l.viewerBg, theme().viewerBg);
    resetButton("theme's##v", l.viewerBg >= 0, [&] { l.viewerBg = -1; });
    kit::rowLabel("density", "Compact: tighter rows and padding, so more knobs fit without scrolling");
    radioB("compact", l.compact, true);
    next();
    radioB("comfortable", l.compact, false);
    also("corners");
    radioB("square", l.square, true);
    next();
    radioB("rounded", l.square, false);
    kit::rowLabel("knob labels");
    radioB("against their fields", l.labelsRight, true);
    next();
    radioB("on the left", l.labelsRight, false);
    kit::rowLabel("dialog buttons", "Where OK / Cancel sit in node windows, Render and the other dialogs");
    radioB("OK / Cancel on the right", l.buttonsRight, true);
    next();
    radioB("on the left##btn", l.buttonsRight, false);
    kit::rowLabel("frames", "Raised: fields and buttons with a light edge and a dark shadow, like an old desktop");
    radioB("flat", l.raised, false);
    next();
    radioB("raised 3D", l.raised, true);
    also("font");
    radioS("smooth##font", l.font, "default");
    next();
    radioS("pixel", l.font, "pixel");
    kit::rowLabel("viewer toolbar",
                  "Two rows: channels, display and what's viewed on the left, resolution, proxy and pause on the right;\n"
                  "then gain, gamma and saturation sliders and the view buttons.");
    radioB("two rows, with sliders", l.viewerRows, true);
    next();
    radioB("one row", l.viewerRows, false);
    kit::rowLabel("node windows");
    if (kit::checkbox("Open floating ones big enough for every knob", &l.fitPanels,
                      "Floating property windows (double-click a node) open wide and tall enough for every knob, so Grade,\n"
                      "Merge, Transform and the like need no scrolling"))
        changed = true;
    kit::rowLabel("UI scale", "Size of text, buttons and spacing. Automatic follows the display (HiDPI on Windows and Linux;\n"
                              "on macOS a Retina display is already sharp at 100%). Takes effect the next time Welder starts.");
    ImGui::SetNextItemWidth(fs * 12);
    {
        static const float kScales[] = {0, 0.75f, 0.85f, 1.0f, 1.25f, 1.5f, 1.75f, 2.0f, 2.5f};
        auto label = [](float v) { return v <= 0 ? std::string("Automatic") : std::to_string((int)std::lround(v * 100)) + "%"; };
        if (ImGui::BeginCombo("##uiscale", label(app.uiScaleSetting).c_str())) {
            for (float v : kScales)
                if (ImGui::Selectable(label(v).c_str(), std::fabs(v - app.uiScaleSetting) < 1e-3f)) {
                    app.uiScaleSetting = v;
                    app.saveSettings();
                    app.message("UI scale: " + label(v) + " (takes effect when Welder restarts)");
                }
            ImGui::EndCombo();
        }
    }
    prefsBoxEnd();

    // ---- Node graph
    prefsBox("Node graph");
    kit::rowLabel("canvas");
    colorEdit("##canvas", l.canvas, theme().canvas);
    resetButton("theme's##cv", l.canvas >= 0, [&] { l.canvas = -1; });
    ImGui::SameLine(0, 12);
    if (kit::checkbox("grid dots", &l.gridDots, "Dots on the node graph's background")) changed = true;
    kit::rowLabel("tile style", "Solid: the whole tile in the node's colour. Header strip / underline: a quiet tile with the colour\n"
                                "along its top / bottom. Outline: a plain tile with the colour on its edge.");
    radioS("solid", l.tiles, "solid");
    next();
    radioS("header strip", l.tiles, "strip");
    next();
    radioS("underline", l.tiles, "underline");
    next();
    radioS("outline", l.tiles, "outline");
    kit::rowLabel("shape", "The node tiles' shape (time nodes keep their hexagon)");
    radioS("rounded##shape", l.shape, "rounded");
    next();
    radioS("square##shape", l.shape, "square");
    next();
    radioS("pill", l.shape, "pill");
    next();
    radioS("bevelled", l.shape, "bevel");
    kit::rowLabel("pipes", "Tinted: each pipe in the colour of the node it comes from. Off: every pipe in one colour.");
    ImGui::BeginDisabled(l.tintPipes);
    colorEdit("##pipe", l.pipe, IM_COL32(210, 210, 210, 255));
    ImGui::EndDisabled();
    ImGui::SameLine(0, 12);
    if (kit::checkbox("tint by source node", &l.tintPipes)) changed = true;
    also("mask pipes");
    colorEdit("##maskpipe", l.maskPipe, IM_COL32(150, 150, 150, 255));
    kit::rowLabel("pipe shape", "The same as Node Graph > Curved pipes (Pewter turns it on)");
    if (ImGui::RadioButton("straight##pipes", !app.curvedPipes)) app.curvedPipes = false, app.saveSettings();
    next();
    if (ImGui::RadioButton("curved##pipes", app.curvedPipes)) app.curvedPipes = true, app.saveSettings();
    kit::rowLabel("node text", "The names' colour on solid tiles");
    radioS("auto (dark on light tiles)", l.nodeText, "auto");
    next();
    radioS("light", l.nodeText, "light");
    next();
    radioS("dark", l.nodeText, "dark");
    kit::rowLabel("new node input",
                  "Making a Merge (or another node with an A input) while a node is selected: the selected node is piped\n"
                  "into A, or into B (input 1). Shift+X swaps A and B afterwards. Picking the Linux theme sets A.");
    if (ImGui::RadioButton("selected node feeds A", app.newNodeOnA)) app.newNodeOnA = true, app.saveSettings();
    next();
    if (ImGui::RadioButton("selected node feeds B", !app.newNodeOnA)) app.newNodeOnA = false, app.saveSettings();
    prefsBoxEnd();

    // ---- Node colours
    prefsBox("Node colours");
    ImGui::TextDisabled("By category, or for one node type (a type's colour wins over its category's).");
    if (ImGui::BeginTable("##nodecolours", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, fs * 7);
        ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, fs * 2.2f);
        ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, fs * 5.2f);
        ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthStretch);
        std::vector<std::pair<std::string, bool>> rows;  // name, is a category
        for (auto& c : nodeCategories())
            if (c != "AI" || !aiHidden()) rows.push_back({c, true});
        for (auto& [k, v] : l.nodeColors)
            if (std::find(nodeCategories().begin(), nodeCategories().end(), k) == nodeCategories().end()) rows.push_back({k, false});
        std::string erase;
        for (auto& [name, isCat] : rows) {
            ImGui::PushID(name.c_str());
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(name.c_str());
            auto it = l.nodeColors.find(name);
            int v = it != l.nodeColors.end() ? it->second : -1;
            const ImU32 shown = isCat ? categoryColor(name) : lookNodeColor(name, categoryOf(name));
            ImGui::TableNextColumn();
            const bool was = changed;
            colorEdit("##c", v, shown);
            ImGui::TableNextColumn();
            {  // the colour as #RRGGBB, typed
                const int cur = v >= 0 ? v : vecToRgb(ImGui::ColorConvertU32ToFloat4(shown));
                char hex[8];
                std::snprintf(hex, sizeof hex, "%06X", cur);
                ImGui::AlignTextToFramePadding();
                ImGui::TextDisabled("#");
                ImGui::SameLine(0, 1);
                ImGui::SetNextItemWidth(-1);
                if (ImGui::InputText("##hex", hex, sizeof hex, ImGuiInputTextFlags_CharsHexadecimal | ImGuiInputTextFlags_CharsUppercase) &&
                    std::strlen(hex) == 6) {
                    v = (int)std::strtol(hex, nullptr, 16);
                    changed = true;
                }
            }
            if (changed && !was) l.nodeColors[name] = v;
            ImGui::TableNextColumn();
            std::string ex;
            int count = 0;
            for (auto& d : nodeDefs())
                if (isCat && d.category == name && nodeOffered(d.type)) {
                    if (count < 5) ex += (ex.empty() ? "" : ", ") + d.type;
                    ++count;
                }
            if (count > 5) ex += ", ...";
            if (!isCat) ex = "node type (" + categoryOf(name) + ")";
            if (it != l.nodeColors.end()) {
                if (ImGui::SmallButton(isCat ? "default" : "remove")) erase = name;
                ImGui::SameLine();
            }
            ImGui::AlignTextToFramePadding();
            ImGui::TextDisabled("%s", ex.c_str());
            ImGui::PopID();
        }
        if (!erase.empty()) {
            l.nodeColors.erase(erase);
            changed = true;
        }
        ImGui::EndTable();
    }
    {
        static char typeName[64] = "";
        ImGui::TextDisabled("+ override");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(fs * 9);
        const bool enter = ImGui::InputTextWithHint("##addtype", "node type, e.g. Shuffle", typeName, sizeof typeName,
                                                    ImGuiInputTextFlags_EnterReturnsTrue);
        ImGui::SameLine();
        if (ImGui::Button("Give it its own colour") || enter) {
            std::string t = typeName;
            bool known = false;
            for (auto& d : nodeDefs())
                if (d.type == t) known = true;
            if (known) {
                if (!l.nodeColors.count(t)) {
                    l.nodeColors[t] = vecToRgb(ImGui::ColorConvertU32ToFloat4(lookNodeColor(t, categoryOf(t))));
                    changed = true;
                }
                typeName[0] = 0;
                err.clear();
            } else
                err = "no node type called \"" + t + "\"";
        }
    }
    prefsBoxEnd();
    ImGui::EndChild();

    // ---- the preview, on the right
    ImGui::SameLine();
    ImGui::BeginChild("##look_right", ImVec2(0, 0));
    prefsBox("Preview");
    {
        const float w = ImGui::GetContentRegionAvail().x - 8;
        drawLookPreview(w, std::max(fs * 14, std::min(fs * 22, w * 0.95f)));
        // a node window's last knobs and buttons, in this look
        static float gain = 1, mix = 1;
        kit::rowLabel("gain");
        ImGui::SetNextItemWidth(-8);
        ImGui::SliderFloat("##pvgain", &gain, 0, 4, "%.3f");
        kit::rowLabel("mix");
        ImGui::SetNextItemWidth(-8);
        ImGui::SliderFloat("##pvmix", &mix, 0, 1, "%.2f");
        kit::dialogButtons({"OK", "Cancel"}, fs * 4.5f);
        ImGui::Button("OK##pv", ImVec2(fs * 4.5f, 0));
        ImGui::SameLine();
        ImGui::Button("Cancel##pv", ImVec2(fs * 4.5f, 0));
    }
    prefsBoxEnd();
    // UI brightness: the panel grey a step darker, as it is, and a step lighter; click one to use it
    prefsBox("UI brightness, three settings");
    {
        const float b = l.brightness >= 0 ? l.brightness : paletteBrightness(l.base);
        const float vals[3] = {std::max(0.0f, b - 0.08f), b, std::min(1.0f, b + 0.11f)};
        const float gap = ImGui::GetStyle().ItemSpacing.x, w = (ImGui::GetContentRegionAvail().x - 8 - gap * 2) / 3,
                    h = fs * 3.4f;
        ImDrawList* dl = ImGui::GetWindowDrawList();
        for (int i = 0; i < 3; ++i) {
            if (i) ImGui::SameLine(0, gap);
            const ImVec2 p = ImGui::GetCursorScreenPos();
            ImGui::PushID(i);
            if (ImGui::InvisibleButton("##bset", ImVec2(w, h)) && i != 1) {
                l.brightness = vals[i];
                changed = true;
            }
            const bool hot = ImGui::IsItemHovered();
            ImGui::PopID();
            const float v = vals[i];
            const ImU32 ink = v > 0.55f ? IM_COL32(20, 20, 20, 255) : IM_COL32(235, 235, 235, 255);
            dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), greyU32(v));
            dl->AddRectFilled(ImVec2(p.x + 6, p.y + 6), ImVec2(p.x + w - 6, p.y + 6 + fs * 0.5f), greyU32(v * 0.85f));
            const ImVec2 f0(p.x + 6, p.y + 6 + fs * 0.8f), f1(p.x + w - 6, p.y + 6 + fs * 2.0f);
            dl->AddRectFilled(f0, f1, greyU32(v * 0.55f));
            const ImVec2 ts = ImGui::CalcTextSize("1.000");
            dl->AddText(ImVec2(f1.x - ts.x - 4, f0.y + (f1.y - f0.y - ts.y) * 0.5f), ink, "1.000");
            char lab[48];
            std::snprintf(lab, sizeof lab, i == 1 ? "%.2f (now)" : "%.2f", v);
            dl->AddText(ImVec2(p.x + 6, p.y + h - fs - 3), ink, lab);
            dl->AddRect(p, ImVec2(p.x + w, p.y + h), i == 1 ? theme().accent : hot ? theme().text : theme().cardBorder, 0, 0,
                        i == 1 ? 2.0f : 1.0f);
            if (hot && i != 1) ImGui::SetTooltip("Use %.2f", v);
        }
    }
    prefsBoxEnd();
    ImGui::EndChild();

    if (changed) {
        ui.pendingLook = true;
        app.themeName = l.base;
        app.themeChosen = true;
        saveLater = true;
    }
    if (saveLater && !ImGui::IsAnyItemActive()) {  // (not on every frame of a drag)
        app.saveSettings();
        saveLater = false;
    }
}

static void drawPreferences(App& app, UiState& ui) {
    struct Sizes {
        std::string root;
        uintmax_t frames = 0, blender = 0, mljobs = 0, tmp = 0;
    };
    static std::future<Sizes> sizing;
    static Sizes sizes;
    static bool haveSizes = false;
    auto measure = [] {
        haveSizes = false;
        sizing = std::async(std::launch::async, [] {
            Sizes s;
            s.root = cacheRoot();
            fs::path r(s.root);
            s.frames = folderBytes(r / "frames");
            s.blender = folderBytes(r / "blender");
            s.mljobs = folderBytes(r / "ml-jobs");
            s.tmp = folderBytes(r / "tmp");
            return s;
        });
    };
    if (ui.showPrefs) {
        ImGui::OpenPopup("Preferences");
        ui.showPrefs = false;
        measure();
    }
    const float fsz = ImGui::GetFontSize();
    {
        const ImVec2 vs = ImGui::GetMainViewport()->WorkSize;
        ImGui::SetNextWindowSize(ImVec2(std::min(fsz * 76, vs.x * 0.95f), std::min(fsz * 46, vs.y * 0.92f)), ImGuiCond_Appearing);
    }
    if (!ImGui::BeginPopupModal("Preferences", nullptr)) {
        shortcutsStopRecording();
        return;
    }
    if (sizing.valid() && sizing.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        sizes = sizing.get();
        haveSizes = true;
    }
    // What Cancel puts back: the settings file and the look as they were when Preferences opened. (Kept while
    // a file browser has Preferences closed for a moment, so Cancel still goes back to before it opened.)
    static bool snapped = false;
    static std::string settingsSnap;
    static Look lookSnap;
    static std::string themeSnap;
    if (!snapped) {
        std::ifstream in(app.settingsPath, std::ios::binary);
        std::stringstream ss;
        if (in) ss << in.rdbuf();
        settingsSnap = ss.str();
        lookSnap = look();
        themeSnap = app.themeName;
        snapped = true;
    }
    static int page = 0;  // kPrefsPages
    if (ui.prefsTab >= 0) {
        page = ui.prefsTab == 1 ? 0 : ui.prefsTab == 4 ? 5 : std::min(ui.prefsTab, kPrefsModelsPage);  // (4: Edit mode, gone)
        ui.prefsTab = -1;
    }
    const float footH = ImGui::GetFrameHeight() + ImGui::GetStyle().ItemSpacing.y * 2 + 6;
    // the categories down the left (mockup 3): the one shown marked with the accent
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImGui::ColorConvertU32ToFloat4(theme().frame));
    ImGui::BeginChild("##prefs_nav", ImVec2(fsz * 10, -footH), ImGuiChildFlags_Borders);
    ImGui::PopStyleColor();
    auto offered = [](int id) { return !aiHidden() || (id != kPrefsModelsPage && id != 9); };  // (9: the MCP server, for AI clients)
    if (!offered(page)) page = 5;
    for (auto& pg : kPrefsPages) {
        if (!offered(pg.id)) continue;
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float w = ImGui::GetContentRegionAvail().x, h = ImGui::GetFrameHeight() + 4;
        if (ImGui::InvisibleButton(pg.name, ImVec2(w, h))) page = pg.id;
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const bool on = page == pg.id, hot = ImGui::IsItemHovered();
        if (on || hot) dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), on ? theme().card : (theme().card & 0x00FFFFFFu) | 0x80000000u);
        if (on) dl->AddRectFilled(p, ImVec2(p.x + 3, p.y + h), theme().accent);
        dl->AddText(ImVec2(p.x + 10, p.y + (h - fsz) * 0.5f), on ? theme().value : theme().text, pg.name);
    }
    ImGui::EndChild();
    ImGui::SameLine();
    ImGui::BeginChild("##prefs_page", ImVec2(0, -footH), ImGuiChildFlags_None, page == 0 || page == kPrefsKeysPage ? ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse : 0);
    if (page == 0) drawLookPrefs(app, ui);  // Appearance: the theme and every colour and style choice (Look.h)
    if (page != kPrefsKeysPage) shortcutsStopRecording();
    if (page == kPrefsKeysPage) drawShortcutsEditor(app, ui);
    if (page == 3) {
    prefsBox("Roto");
    {
        bool always = app.rotoShowPoints == 1;
        if (kit::checkbox("Always show points", &always,
                          "Show the points on every roto shape, not only on the selected one, the current one and the\n"
                          "one under the mouse (Roto, RotoPaint and Power Roto; also on the viewer's roto toolbar)")) {
            app.rotoShowPoints = always ? 1 : 0;
            app.saveSettings();
        }
    }
    prefsBoxEnd();
    }
    if (page == 5) {
    prefsBox("Node Graph");
    if (kit::checkbox("Curved pipes", &app.curvedPipes, "Pipes drawn as smooth curves (over right-angle pipes, when both are on)"))
        app.saveSettings();
    if (kit::checkbox("Channels on pipes", &app.pipeChannels,
                      "Each pipe names the channels flowing down it (rgba, rgb + depth, rgba + N + P ...), close up"))
        app.saveSettings();
    if (kit::checkbox("Right-angle pipes", &app.rightAnglePipes,
                      "Pipes run straight down and across with square corners, instead of in straight lines from node to node"))
        app.saveSettings();
    if (kit::checkbox("Graph runs left to right", &app.graphLeftToRight,
                      "The main pipe goes from left to right: into a node on its left, out on its right, with A and mask inputs\n"
                      "above and below. New nodes and auto-align (Alt+Shift+A) follow it. Off: top to bottom.\n"
                      "Nodes already in a comp stay where they are: auto-align lays them out the new way."))
        app.saveSettings();
    if (kit::checkbox("A and mask inputs on the side", &app.sidePorts,
                      "B stays on top of Merge-type nodes, so the B pipe runs straight down. A inputs (A2, A3...) and masks\n"
                      "come in on the left or right side, whichever faces the node they come from.\n"
                      "Unconnected, A waits on the left and a mask on the right. Off: A along the top, masks on the right."))
        app.saveSettings();
    if (kit::checkbox("New Merge-type nodes join on A", &app.newNodeOnA,
                      "Creating a Merge (or any node with an A input) with a node selected pipes the selected node into A.\n"
                      "Off: into B, the first input."))
        app.saveSettings();
    ImGui::TextUnformatted("A wire dropped in empty space lists first:");
    ImGui::Indent();
    if (kit::checkbox("nodes that fit it", &app.wireSuggestFit,
                      "The nodes usually connected there: a roto for a mask or a core matte, PlateExtend for EdgeKey's clean plate,\n"
                      "Write, RotoPaint, Blur and Grade after an output"))
        app.saveSettings();
    if (kit::checkbox("recent nodes", &app.wireSuggestRecent, "The node types you made last")) app.saveSettings();
    if (kit::checkbox("most used nodes", &app.wireSuggestUsed, "The node types you make most often")) app.saveSettings();
    ImGui::Unindent();
    {
        bool hide = aiHidden();
        if (kit::checkbox("Hide AI tools", &hide,
                          "For work where AI isn't allowed: the AI nodes and RIFE leave the menus, the toolbar, the node search and\n"
                          "the suggestions, their Run buttons are off, and the ML models and MCP server pages go (the server stops).\n"
                          "A comp that already has such nodes opens and renders as before, with a note in their panels."))
            app.setHideAI(hide);
    }
    if (kit::checkbox("Dropped images bring their sequence", &app.dropSequences,
                      "Dropping one frame of an image sequence on the node graph makes a Read for the whole sequence,\n"
                      "and dropping a folder makes one Read per sequence in it and its subfolders.\n"
                      "Off: every dropped image is a Read of its own (for folders of separate stills)."))
        app.saveSettings();
    ImGui::SetNextItemWidth(160.0f * theme().uiScale);
    ImGui::SliderFloat("Snap distance", &app.graphSnapPx, 0, 40, app.graphSnapPx <= 0 ? "off" : "%.0f px");
    if (ImGui::IsItemDeactivatedAfterEdit()) app.saveSettings();
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("A dragged node or Dot snaps into line with the ports it's piped to when it comes this near\n"
                          "(straight pipes, and square 90-degree corners at Dots). Hold Ctrl while dragging to place it freely.");
    if (kit::checkbox("Middle-drag zooms", &app.middleDragZooms,
                      "A middle-button drag zooms the node graph and the viewers (drag right or up to zoom in),\n"
                      "for tablet pens without a scroll wheel. Off: it pans, as before. Alt+middle-drag always zooms,\n"
                      "and so does holding the middle button and the left (a pen's button with its tip down) in the node graph.\n"
                      "Alt+left-drag still pans."))
        app.saveSettings();
    {
        static const char* navs[] = {"Maya style", "Blender style"};
        int cur = app.nav3d == "blender" ? 1 : 0;
        ImGui::SetNextItemWidth(160.0f * theme().uiScale);
        if (ImGui::Combo("3D viewer mouse", &cur, navs, 2)) {
            app.nav3d = cur == 1 ? "blender" : "maya";
            app.saveSettings();
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Maya style: Alt+left orbits, Alt+middle pans, Alt+right zooms; a plain middle drag pans.\n"
                              "Blender style: a middle drag orbits, Shift+middle pans, Ctrl+middle zooms (Alt+buttons still work).");
        static const char* ups[] = {"Y up", "Z up"};
        int up = app.up3d == "z" ? 1 : 0;
        ImGui::SetNextItemWidth(160.0f * theme().uiScale);
        if (ImGui::Combo("3D viewer up axis", &up, ups, 2)) {
            app.up3d = up == 1 ? "z" : "y";
            app.saveSettings();
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Z up: the 3D viewer orbits about Z, the grid lies on XY and top looks down Z (Blender, 3ds Max).\n"
                              "Only the viewer's own views turn: the scene, cameras and exports are unchanged.");
    }
    if (kit::checkbox("Alt+drag cuts pipes", &app.altDragCuts,
                      "Alt+drag a stroke across pipes in the node graph to disconnect every pipe it crosses (one undo step).\n"
                      "Off: Alt+drag pans the graph. The middle mouse button always pans."))
        app.saveSettings();
    if (kit::checkbox("Node properties float", &app.floatNewPanels,
                      "Nodes you open get floating properties windows of their own, just above the mouse,\n"
                      "instead of panels in the Properties bin. The same as the bin's \"float new panels\" lock.\n"
                      "Right-click the Properties tab > Close panel does this too and hides the bin (Window > Properties brings it back)."))
        app.saveSettings();
    prefsBoxEnd();
    }
    if (page == 6) {
    prefsBox("OFX");
    {
        static std::vector<std::string> blocked;
        static bool fetched = false;
        if (!fetched) { blocked = ofxBlockedPlugins(); fetched = true; }
        if (!blocked.empty()) {
            ImGui::TextWrapped("These plugins crashed Welder while it was loading them, so they are skipped:");
            for (auto& b : blocked) ImGui::BulletText("%s", b.c_str());
            if (ImGui::Button("Retry blocked plugins")) {
                ofxUnblockPlugins();
                blocked.clear();
                app.message("blocked OFX plugins will be tried again the next time Welder starts");
            }
        }
        else ImGui::TextDisabled("No plugin has crashed Welder while loading: every OFX plugin found is in use.");
    }
    prefsBoxEnd();
    }
    if (page == 7) {
    prefsBox("Autosave");
    kit::rowLabel("every", "A copy of the comp goes to the settings folder this often while it has unsaved changes.\n"
                           "After a crash, opening the script (or starting Welder, for an untitled comp) offers it back.\n0: off");
    ImGui::SetNextItemWidth(120.0f * theme().uiScale);
    int secs = (int)app.autosaveSecs;
    if (ImGui::InputInt("##autosave", &secs, 10, 60)) {
        app.autosaveSecs = std::clamp(secs, 0, 3600);
        app.saveSettings();
    }
    ImGui::SameLine();
    ImGui::TextDisabled(app.autosaveSecs > 0 ? "seconds" : "seconds (off)");
    prefsBoxEnd();
    }
    if (page == 7) {
    prefsBox("New scripts");
    if (kit::checkbox("Offer to match the project to the first Read", &app.askMatchProject,
                      "When a new script's first Read gets its media, ask whether to set the project's frame range and resolution to it"))
        app.saveSettings();
    prefsBoxEnd();
    }
    if (page == 7) {
    prefsBox("Network drives");
    if (kit::checkbox("Use the network path (\\\\server\\share) for mapped drives", &app.uncPaths,
                      "Files picked, dropped or typed on a mapped drive letter (S:\\...) are stored with the drive's real "
                      "network path (\\\\server\\share\\...), so the script works on the farm and other machines.\n"
                      "File > Convert network drive paths to UNC does it for a whole script.")) {
        netpath::enabled() = app.uncPaths;
        app.saveSettings();
    }
    prefsBoxEnd();
    }
    if (page == 8) {
    prefsBox("Python");
    {
        kit::rowLabel("interpreter", "The Python that runs scripts (the Script Editor, the Scripts menu, init.py): a path to\n"
                                     "python / python.exe, for instance a venv's. Empty: WELDER_PYTHON, else the Python that\n"
                                     "comes with Welder, else python3 from PATH. Any Python 3.8 or newer works.");
        static char buf[1024];
        if (ImGui::GetActiveID() != ImGui::GetID("##python")) std::snprintf(buf, sizeof buf, "%s", app.pythonInterpreter.c_str());
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 26);
        if (ImGui::InputTextWithHint("##python", "automatic", buf, sizeof buf, ImGuiInputTextFlags_EnterReturnsTrue) ||
            ImGui::IsItemDeactivatedAfterEdit()) {
            app.pythonInterpreter = buf;
            app.saveSettings();
        }
        ImGui::SameLine();
        if (ImGui::Button("Browse...##python"))
            openFileDialog(ui, "Python interpreter", false, {}, [&app](const std::string& p) {
                app.pythonInterpreter = p;
                std::snprintf(buf, sizeof buf, "%s", p.c_str());
                app.saveSettings();
            });
        const std::string found = ScriptRunner::interpreter(app);
        ImGui::TextDisabled("%s", found.empty() ? "no Python found" : ("uses: " + found).c_str());
        if (kit::checkbox("Run init.py at startup", &app.runInitScript,
                          ("Run " + (fs::path(brand::configDir()) / "init.py").string() + " when Welder starts, if it exists").c_str()))
            app.saveSettings();
    }
    prefsBoxEnd();
    }
    if (page == 9) {
    prefsBox("MCP server");
    {
        McpService& mcpS = McpService::instance();
        const bool byEnv = std::getenv("WELDER_MCP_PORT") && *std::getenv("WELDER_MCP_PORT");
        bool on = app.mcpEnabled || byEnv;
        ImGui::BeginDisabled(byEnv);
        if (kit::checkbox("Let AI clients drive Welder", &on,
                          "Runs an MCP (Model Context Protocol) server, so Claude or another AI client can build and change\n"
                          "the open comp: make and connect nodes, set knobs, render, and look at the result. Every change it\n"
                          "makes is one undo step. It answers on this computer only (127.0.0.1), to clients that have the token.")) {
            app.mcpEnabled = on;
            app.saveSettings();
            mcpS.apply(app);
        }
        ImGui::EndDisabled();
        if (byEnv) ImGui::TextDisabled("(on: WELDER_MCP_PORT is set)");
        ImGui::BeginDisabled(!on);
        kit::rowLabel("port", "The server's port on 127.0.0.1 (9471 unless something else uses it)");
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 7);
        int port = app.mcpPort;
        if (ImGui::InputInt("##mcpport", &port, 0, 0, ImGuiInputTextFlags_EnterReturnsTrue) && port > 0 && port < 65536 && port != app.mcpPort) {
            app.mcpPort = port;
            app.saveSettings();
            mcpS.apply(app);
        }
        if (kit::checkbox("Allow other computers", &app.mcpAllowRemote,
                          "Listen on every network interface, so a client on another machine can connect (with the token).\n"
                          "The connection is plain HTTP: use it on a network you trust only.")) {
            app.saveSettings();
            mcpS.apply(app);
        }
        if (mcpS.running())
            ImGui::TextDisabled("listening on http://127.0.0.1:%d/mcp  (%llu requests)", mcpS.port(), (unsigned long long)mcpS.requests());
        else if (!mcpS.error().empty())
            ImGui::TextColored(ImVec4(1, 0.45f, 0.4f, 1), "can't start: %s", mcpS.error().c_str());
        else
            ImGui::TextDisabled("off");
#ifdef _WIN32
        const std::string cli = (platform::executableDir() / "welder.exe").string();
#else
        const std::string cli = (platform::executableDir() / "welder").string();
#endif
        auto quoted = [](const std::string& s) { return "\"" + s + "\""; };
        if (ImGui::Button("Copy Claude Code command")) {
            ImGui::SetClipboardText(("claude mcp add welder -- " + quoted(cli) + " mcp").c_str());
            app.message("copied: paste it into a terminal");
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("claude mcp add welder -- \"%s\" mcp\n(welder mcp passes the client's calls on to this editor)", cli.c_str());
        ImGui::SameLine();
        if (ImGui::Button("Copy Claude Desktop config")) {
            json cfg = {{"mcpServers", {{"welder", {{"command", cli}, {"args", {"mcp"}}}}}}};
            ImGui::SetClipboardText(cfg.dump(2).c_str());
            app.message("copied: add it to claude_desktop_config.json (Claude > Settings > Developer > Edit Config)");
        }
        ImGui::SameLine();
        if (ImGui::Button("Copy HTTP address and token")) {
            const std::string url = "http://127.0.0.1:" + std::to_string(mcpS.running() ? mcpS.port() : app.mcpPort) + "/mcp";
            ImGui::SetClipboardText(("claude mcp add --transport http welder " + url + " --header \"Authorization: Bearer " +
                                     mcp::loadToken() + "\"").c_str());
            app.message("copied: the server's address and token (keep the token to yourself)");
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("For clients that connect over HTTP themselves: the address and the\n"
                              "\"Authorization: Bearer <token>\" header they must send");
        ImGui::SameLine();
        if (ImGui::Button("New token")) {
            mcp::renewToken();
            mcpS.restart(app);
            app.message("MCP server: a new token (HTTP clients set up with the old one must be given it)");
        }
        ImGui::EndDisabled();
    }
    prefsBoxEnd();
    }
    if (page == 10) {
    prefsBox("Your setup");
    {
        ImGui::TextWrapped("All of these preferences, your keys and their presets, and your saved workspaces in one .json file: "
                           "a backup, or the same setup on another machine. This machine's own things (recent files, "
                           "the cache folder and cache sizes, the Python path, the MCP server) aren't included.");
        UiState* u = &ui;
        if (ImGui::Button("Export settings...")) {
            ImGui::CloseCurrentPopup();
            openFileDialog(ui, "Export settings", true, {".json"}, [&app, u](std::string p) {
                if (fs::path(p).extension() != ".json") p += ".json";
                std::string err;
                if (keymap::exportSettings(app, p, &err)) app.message("settings exported to " + p);
                else app.message("error: can't write " + p + ": " + err);
                u->showPrefs = true;
            });
        }
        ImGui::SameLine();
        if (ImGui::Button("Import settings...")) {
            ImGui::CloseCurrentPopup();
            openFileDialog(ui, "Import settings", false, {".json"}, [&app, u](const std::string& p) {
                std::string err;
                if (keymap::importSettings(app, p, &err)) {
                    u->pendingTheme = app.themeName;
                    app.message("settings imported from " + p + " (UI scale applies when Welder restarts)");
                } else {
                    app.message("error: " + err);
                }
                u->showPrefs = true;
            });
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("A file from Export settings (or a keys file from Help > Keyboard Shortcuts > Export)");
    }
    prefsBoxEnd();
    }
    if (page == 10) {
    prefsBox("Updates");
    ImGui::BeginDisabled(update::disabledByEnv());
    if (kit::checkbox("Check for a newer Welder when it starts", &app.checkUpdates,
                      "At most every 12 hours Welder asks GitHub for its list of releases (one small request to api.github.com;\n"
                      "nothing about you or your work is sent) and shows \"Update available\" in the menu bar when there's a newer one.\n"
                      "Help > Check for Updates asks any time. WELDER_NO_UPDATE_CHECK=1 turns it off for a machine."))
        app.saveSettings();
    ImGui::EndDisabled();
    if (update::disabledByEnv()) ImGui::TextDisabled("(off: WELDER_NO_UPDATE_CHECK is set)");
    ImGui::Spacing();
    drawDevMode(app, ui);
    ImGui::Spacing();
    prefsBoxEnd();
    }
    if (page == kPrefsModelsPage) drawModelsPrefs(app, ui);
    if (page == 11) {
    prefsBox("Caches");
    ImGui::TextWrapped("One folder holds everything Welder caches: the disk cache of finished frames, BlenderRender's frames, "
                       "the AI nodes' job files and temporary files. Put it on a fast drive with room to spare.");
    ImGui::Spacing();
    kit::rowLabel("cache folder");
    const std::string root = cacheRoot();
    const bool envSet = std::getenv("STRATA_CACHE_DIR") && *std::getenv("STRATA_CACHE_DIR");
    {
        char buf[1024];
        std::snprintf(buf, sizeof buf, "%s", root.c_str());
        const float bw = ImGui::CalcTextSize("Browse...").x + ImGui::GetStyle().FramePadding.x * 2;
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - bw * 3 - ImGui::GetStyle().ItemSpacing.x * 3);
        ImGui::BeginDisabled(envSet);
        if (ImGui::InputText("##cachedir", buf, sizeof buf, ImGuiInputTextFlags_EnterReturnsTrue) && std::string(buf) != root) {
            std::error_code ec;
            fs::create_directories(buf, ec);
            if (ec) app.message(std::string("error: can't use ") + buf + ": " + ec.message());
            else {
                app.setCacheDir(buf);
                measure();
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Browse...")) {
            ImGui::CloseCurrentPopup();  // the browser takes over; Preferences comes back after
            UiState* u = &ui;
            openFolderDialog(ui, "Cache folder", [&app, u](const std::string& p) {
                app.setCacheDir(p);
                u->showPrefs = true;
            }, root);
        }
        ImGui::SameLine();
        if (ImGui::Button("Default", ImVec2(bw, 0))) {
            app.setCacheDir("");
            measure();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", defaultCacheRoot().c_str());
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button("Open", ImVec2(bw, 0))) ml::openFolder(root);
        if (envSet) ImGui::TextColored(ImVec4(1, .8f, .4f, 1), "STRATA_CACHE_DIR is set, so it decides (unset it to choose here).");
    }
    ImGui::Spacing();
    if (ImGui::BeginTable("##caches", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("what", ImGuiTableColumnFlags_WidthStretch, 1.4f);
        ImGui::TableSetupColumn("folder", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableSetupColumn("size", ImGuiTableColumnFlags_WidthStretch, 1.6f);
        ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * 4.5f);
        ImGui::TableHeadersRow();
        auto row = [&](const char* what, const char* sub, uintmax_t bytes, const char* tip, std::function<void()> clear,
                       std::function<void()> extra) {
            ImGui::PushID(sub);
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(what);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
            ImGui::TableNextColumn();
            ImGui::TextDisabled("%s", sub);
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(haveSizes && sizes.root == root ? gbText(bytes).c_str() : "...");
            if (extra) {
                ImGui::SameLine();
                extra();
            }
            ImGui::TableNextColumn();
            if (ImGui::SmallButton("Clear")) {
                clear();
                measure();
            }
            ImGui::PopID();
        };
        row("Disk cache (frames)", "frames", sizes.frames, "Finished frames that took a while to render, kept between sessions",
            [&app] {
                if (DiskCache* dc = app.diskCache()) dc->clear();
            },
            [&app] {
                char b[32];
                std::snprintf(b, sizeof b, app.diskCacheGB <= 0 ? "off" : "limit %.0f GB", app.diskCacheGB);
                ImGui::SetNextItemWidth(ImGui::GetFontSize() * 7.5f);
                if (kit::beginComboFlat("##limit", b)) {
                    for (double gb : {0.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0}) {
                        std::string l = gb == 0 ? std::string("off") : std::to_string((int)gb) + " GB";
                        if (ImGui::Selectable(l.c_str(), app.diskCacheGB == gb)) {
                            app.diskCacheGB = gb;
                            app.setDiskCacheGB(gb);
                            app.saveSettings();
                        }
                    }
                    ImGui::EndCombo();
                }
            });
        row("BlenderRender", "blender", sizes.blender, "Frames Blender rendered, and the scenes sent to it", [&app] {
            blender::clearCache();
            app.clearCaches();
        }, nullptr);
        if (!aiHidden()) row("AI job files", "ml-jobs", sizes.mljobs,
            "The AI nodes' inputs and results: clearing means running those nodes again",
            [] { emptyFolder(fs::path(cacheRoot()) / "ml-jobs"); }, nullptr);
        row("Temporary files", "tmp", sizes.tmp, "Pasted .nk nodes, importer logs", [] { emptyFolder(fs::path(cacheRoot()) / "tmp"); },
            nullptr);
        ImGui::EndTable();
    }
    ImGui::Spacing();
    ImGui::TextDisabled("Changing the folder leaves the old caches where they were (delete them there if you like).");
    ImGui::Spacing();
    if (ImGui::Button("Refresh sizes")) measure();
    prefsBoxEnd();
    }
    if (page == 11) {
    prefsBox("GPU and playback");
    {  // GPU processing (Vulkan): Transform & co. run on the graphics card when there is one
        bool on = gpu::enabled();
        ImGui::BeginDisabled(!gpu::built());  // a build without the GPU code (#46)
        const bool changed = ImGui::Checkbox("Use the GPU", &on);
        ImGui::EndDisabled();
        if (changed) {
            gpu::setEnabled(on);
            app.clearCaches();  // re-render with the change
            app.saveSettings();
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("Heavy nodes (Transform, FourPoint, Blur, Defocus, optical flow and others) run on the graphics\n"
                              "card through Vulkan. Grade, Merge and the other per-pixel colour nodes go to the card when it\n"
                              "times faster there than on the CPU (see Viewer > Performance). Results match the CPU's.\n"
                              "Off: everything on the CPU.");
        ImGui::SameLine();
        const bool ok = gpu::available();
        ImGui::TextColored(ok ? ImVec4(0.55f, 0.85f, 0.5f, 1) : ImVec4(0.75f, 0.75f, 0.75f, 1), "%s", gpu::status().c_str());
    }
    ImGui::Spacing();
    {  // the RAM playback cache (the classic playback cache): frames played or read ahead
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Playback cache (RAM)");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Viewer frames kept in memory for real-time playback, filled ahead of the playhead while playing.");
        ImGui::SameLine();
        char b[48];
        if (app.playbackCacheGB <= 0) std::snprintf(b, sizeof b, "automatic (%.0f GB)", app.cacheBudgetMB / 1024.0);
        else std::snprintf(b, sizeof b, "%.0f GB", app.playbackCacheGB);
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 10);
        if (kit::beginComboFlat("##ramcache", b)) {
            for (double gb : {0.0, 4.0, 8.0, 16.0, 32.0, 48.0, 64.0, 96.0}) {
                std::string l = gb == 0 ? std::string("automatic (a quarter of the RAM)") : std::to_string((int)gb) + " GB";
                if (ImGui::Selectable(l.c_str(), app.playbackCacheGB == gb)) {
                    app.setPlaybackCacheGB(gb);
                    app.saveSettings();
                }
            }
            ImGui::EndCombo();
        }
    }
    prefsBoxEnd();
    }
    ImGui::EndChild();
    // the footer: a hint on the left, OK / Cancel in the bottom-right corner
    ImGui::Separator();
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled("%s", page == 0 ? "Changes preview live. Presets are saved as small .json files you can share."
                       : page == kPrefsModelsPage
                           ? "Folders and models change at once and stay changed, also with Cancel."
                           : "Changes apply as you make them. Cancel puts every setting back as it was.");
    const float bw = fsz * 5.5f;
    ImGui::SameLine(ImGui::GetContentRegionMax().x - bw * 2 - ImGui::GetStyle().ItemSpacing.x);
    const bool ok = ImGui::Button("OK", ImVec2(bw, 0));
    ImGui::SameLine();
    bool cancel = ImGui::Button("Cancel", ImVec2(bw, 0));
    // Escape cancels, unless it's closing something on top (a colour picker, a menu) or leaving a field
    if (ImGui::IsKeyPressed(ImGuiKey_Escape) && ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) && !ImGui::IsAnyItemActive() &&
        !shortcutsTakingKeys())
        cancel = true;
    if (cancel) {
        if (!settingsSnap.empty()) {
            {
                std::ofstream out(app.settingsPath, std::ios::binary | std::ios::trunc);
                out << settingsSnap;
            }
            const std::string mlHome = app.mlHomeSetting;  // (folders on the ML models page stay changed)
            app.loadSettings();
            app.mlHomeSetting = mlHome;
            ml::setPreferredHome(mlHome);
            McpService::instance().apply(app);
        }
        look() = lookSnap;
        app.themeName = themeSnap;
        ui.pendingLook = true;
        app.saveSettings();
    } else if (ok)
        app.saveSettings();
    if (ok || cancel) {
        snapped = false;
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

// ------------------------------------------------------------------ render dialog

namespace {

std::vector<std::string> renderTargets(App& app, UiState& ui) {
    std::vector<std::string> names;
    for (auto& n : app.comp->nodes) {
        if (!n->isExecutable() || !n->rendersWithWrites()) continue;
        if (!ui.renderWrites.empty() && std::find(ui.renderWrites.begin(), ui.renderWrites.end(), n->name) == ui.renderWrites.end())
            continue;
        if (ui.renderWrites.empty() && ui.renderSelectedOnly && !app.selection.count(n->name)) continue;
        names.push_back(n->name);
    }
    return names;
}

// The frame range a menu entry stands for (nullopt: none, e.g. no input range).
std::optional<std::pair<double, double>> rangeFor(App& app, UiState& ui, int mode) {
    Comp& c = *app.comp;
    if (mode == 0) {  // input: the Writes' inputs' frames (their Reads, offsets, retimes)
        std::optional<std::pair<double, double>> r;
        for (auto& name : renderTargets(app, ui))
            if (auto q = nodeFrameRange(c.find(name)))
                r = r ? std::make_pair(std::min(r->first, q->first), std::max(r->second, q->second)) : *q;
        return r;
    }
    if (mode == 1) return std::make_pair(c.firstFrame, c.lastFrame);
    if (mode == 2) {
        if (!c.project.hasInOut) return std::nullopt;
        return std::make_pair(c.project.inPoint, c.project.outPoint);
    }
    if (mode == 3) return app.visibleRange();
    return std::nullopt;
}

std::string clockText(double secs) {
    long s = (long)std::lround(std::max(0.0, secs));
    char b[32];
    if (s >= 3600) std::snprintf(b, sizeof b, "%ld:%02ld:%02ld", s / 3600, (s / 60) % 60, s % 60);
    else std::snprintf(b, sizeof b, "%ld:%02ld", s / 60, s % 60);
    return b;
}

}  // namespace

void openRenderDialog(App& app, UiState& ui, bool selectedOnly, std::vector<std::string> writes) {
    if (app.batchStatus().running) {  // a render is going: show it
        ui.showRenderDialog = true;
        ui.renderStarted = true;
        return;
    }
    app.resetBatchStatus();
    ui.showRenderDialog = true;
    ui.renderStarted = false;
    ui.renderSelectedOnly = selectedOnly;
    ui.renderWrites = std::move(writes);
    // the classic dialog starts on the input range when the Writes have one
    ui.renderRangeMode = rangeFor(app, ui, 0) ? 0 : 1;
    auto r = rangeFor(app, ui, ui.renderRangeMode);
    ui.renderRange = r ? frameRangeText(r->first, r->second) : "1";
}

static void drawRenderDialog(App& app, UiState& ui) {
    if (ui.showRenderDialog) {
        ImGui::OpenPopup("Render###render");
        ui.showRenderDialog = false;
    }
    if (!ImGui::BeginPopupModal("Render###render", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
    const float fs = ImGui::GetFontSize();
    BatchStatus st = app.batchStatus();
    if (!ui.renderStarted) {
        // ---------------- the classic dialog: Frame range [menu] [text], options, OK / Cancel
        std::vector<std::string> names = renderTargets(app, ui);
        static const char* kModes[] = {"input", "global", "in-out", "visible", "custom"};
        kit::rowLabel("Frame range");
        ImGui::SetNextItemWidth(fs * 7);
        if (kit::beginComboFlat("##rmode", kModes[ui.renderRangeMode])) {
            for (int m = 0; m < 5; ++m) {
                auto r = rangeFor(app, ui, m);
                const bool usable = m == 4 || r.has_value();
                std::string label = kModes[m];
                if (r) label += "   " + frameRangeText(r->first, r->second);
                if (ImGui::Selectable(label.c_str(), ui.renderRangeMode == m, usable ? 0 : ImGuiSelectableFlags_Disabled)) {
                    ui.renderRangeMode = m;
                    if (r) ui.renderRange = frameRangeText(r->first, r->second);
                }
                if (!usable && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                    ImGui::SetTooltip(m == 0 ? "the Writes' inputs have no frame range (no Read upstream)" : "no in / out points set");
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        char buf[256];
        std::snprintf(buf, sizeof buf, "%s", ui.renderRange.c_str());
        ImGui::SetNextItemWidth(fs * 11);
        if (ImGui::InputText("##rtext", buf, sizeof buf)) {
            ui.renderRange = buf;
            ui.renderRangeMode = 4;  // typed: custom
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("1040-1105, 1-100x2 (every 2nd), 1,5,9 or 1-10 20-30");
        std::vector<double> frames;
        std::string perr;
        const bool rangeOk = parseFrameList(ui.renderRange, frames, &perr);
        kit::skipLabel();
        kit::checkbox("Use proxy", &ui.renderProxy, "render at the project's proxy scale");
        kit::skipLabel();
        kit::checkbox("Render using frame server", &ui.renderFrameServer,
                      "several background processes render at once, the frames split between them\n"
                      "(a movie Write gets a process of its own)");
        ImGui::Spacing();
        kit::skipLabel();
        kit::checkbox("Continue on error", &ui.renderContinue, "a frame that fails is listed and the render goes on");
        ImGui::Spacing();
        kit::skipLabel();
        ImGui::TextDisabled("%s", names.empty() ? "no enabled Write nodes" : "");
        if (!names.empty()) {
            std::string t;
            for (auto& n : names) t += (t.empty() ? "" : ", ") + n;
            ImGui::SameLine(0, 0);
            ImGui::TextDisabled("%s%s", t.c_str(), rangeOk ? ("   " + std::to_string(frames.size()) + " frames").c_str() : "");
        }
        if (!rangeOk) {
            kit::skipLabel();
            ImGui::TextColored(ImVec4(1, .5f, .4f, 1), "%s", perr.c_str());
        }
        kit::skipLabel();
        kit::dialogButtons({"OK", "Cancel"}, fs * 7);
        ImGui::BeginDisabled(names.empty() || !rangeOk);
        const bool ok = ImGui::Button("OK", ImVec2(fs * 7, 0)) || (ImGui::IsKeyPressed(ImGuiKey_Enter) && !ImGui::GetIO().WantTextInput);
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(fs * 7, 0)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) ImGui::CloseCurrentPopup();
        if (ok && !names.empty() && rangeOk) {
            RenderRequest rq;
            rq.frames = frames;
            rq.writes = names;
            rq.proxy = ui.renderProxy;
            rq.frameServer = ui.renderFrameServer;
            rq.continueOnError = ui.renderContinue;
            app.renderWrites(rq);
            ui.renderStarted = true;
        }
    } else {
        // ---------------- progress
        const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        const double elapsed = (st.running ? now : st.finished) - st.started;
        const float frac = st.total ? (float)st.done / st.total : 0;
        char buf[96];
        std::snprintf(buf, sizeof buf, "%d / %d", st.done, st.total);
        ImGui::ProgressBar(frac, ImVec2(fs * 26, 0), buf);
        if (st.running) {
            ImGui::Text("Frame %g  %s", st.current, st.currentNode.c_str());
            std::string eta = st.done > 0 ? clockText(elapsed / st.done * (st.total - st.done)) : "...";
            ImGui::TextDisabled("elapsed %s   remaining %s%s", clockText(elapsed).c_str(), eta.c_str(),
                                st.workers ? ("   " + std::to_string(st.workers) + " frame server processes").c_str() : "");
            if (st.failed) ImGui::TextColored(ImVec4(1, .5f, .4f, 1), "%d frame(s) failed so far", st.failed);
            ImGui::TextDisabled("Edits wait until the render finishes.");
            if (ImGui::Button("Cancel", ImVec2(fs * 7, 0))) app.cancelBatch();
        } else {
            if (st.error.empty() && !st.failed)
                ImGui::TextColored(ImVec4(.5f, 1, .5f, 1), "Finished: %d image(s) in %s", st.done, clockText(elapsed).c_str());
            else if (st.error.empty())
                ImGui::TextColored(ImVec4(1, .8f, .4f, 1), "Finished in %s, %d of %d failed:", clockText(elapsed).c_str(), st.failed,
                                   st.done);
            else
                ImGui::TextColored(ImVec4(1, .5f, .4f, 1), "%s", st.error.c_str());
            for (auto& r : st.report) {
                ImGui::PushTextWrapPos(fs * 34);
                ImGui::TextDisabled("%s", r.c_str());
                ImGui::PopTextWrapPos();
            }
            if (!st.errors.empty()) {
                ImGui::BeginChild("##errs", ImVec2(fs * 34, fs * 7), ImGuiChildFlags_Borders);
                for (auto& e : st.errors) ImGui::TextWrapped("%s", e.c_str());
                ImGui::EndChild();
            }
            if (ImGui::Button("Close", ImVec2(fs * 7, 0)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                app.message(st.error.empty() ? "render finished: " + std::to_string(st.done - st.failed) + " image(s)" +
                                                   (st.failed ? ", " + std::to_string(st.failed) + " failed" : "")
                                             : "render: " + st.error);
                for (auto& e : st.errors) app.message("  " + e);
                for (auto& r : st.report) app.message("  " + r);
                app.resetBatchStatus();
                ui.renderStarted = false;
                ImGui::CloseCurrentPopup();
            }
        }
    }
    ImGui::EndPopup();
}

// ------------------------------------------------------------------ first media
// The first Read in a new script: offer to set the project's frame range and
// resolution to the media's (once per script; Edit > Preferences turns it off).
static void drawMatchProject(App& app, UiState& ui) {
    struct Offer {
        std::string node, file;
        double first = 1, last = 1;
        Format fmt;
        bool range = false, res = false;     // differ from the project
        bool doRange = true, doRes = true;   // ticked
    };
    static Offer o;
    static bool open = false;
    if (app.matchArmed && app.comp) {
        Node* first = nullptr;
        for (auto& n : app.comp->nodes)
            if (n->type == "Read" && !n->params.str("file", "").empty()) {
                first = n.get();
                break;
            }
        // (once the viewer has finished: it has loaded the file by then, so its size is known
        // without the UI thread decoding a frame itself)
        if (first && !app.rendering() && !app.editsPending()) {
            app.matchArmed = false;  // only ever the first one
            if (app.askMatchProject) {
                Offer x;
                x.node = first->name;
                x.file = fs::path(first->params.str("file", "")).filename().string();
                auto fr = nodeFrameRange(first);
                if (fr) x.first = fr->first, x.last = fr->second;
                x.fmt = nodeFormatUI(app, first, fr ? fr->first : app.frame);
                const Comp& c = *app.comp;
                x.range = fr && (x.first != c.firstFrame || x.last != c.lastFrame);
                x.res = x.fmt.width != c.format.width || x.fmt.height != c.format.height ||
                        std::fabs(x.fmt.pixelAspect - c.format.pixelAspect) > 1e-3;
                x.doRange = x.range;
                x.doRes = x.res;
                if (x.range || x.res) {
                    o = x;
                    open = true;
                }
            }
        }
    }
    if (open) {
        ImGui::OpenPopup("Match the project to this media?");
        open = false;
    }
    if (!ImGui::BeginPopupModal("Match the project to this media?", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
    const Comp& c = *app.comp;
    auto fmtName = [](const Format& f) {
        for (auto& nf : namedFormats())
            if (nf.w == f.width && nf.h == f.height && std::fabs(nf.par - f.pixelAspect) < 1e-3) return nf.name;
        return std::string();
    };
    auto fmtText = [&](const Format& f) {
        std::string t = std::to_string(f.width) + " x " + std::to_string(f.height);
        const std::string nm = fmtName(f);
        if (!nm.empty()) t += "  " + nm;
        if (std::fabs(f.pixelAspect - 1) > 1e-3) {
            char b[32];
            std::snprintf(b, sizeof b, "  (pixel aspect %.3g)", f.pixelAspect);
            t += b;
        }
        return t;
    };
    ImGui::Text("The first media in this script:");
    ImGui::TextColored(ImVec4(0.95f, 0.8f, 0.45f, 1), "%s", o.file.c_str());
    ImGui::Spacing();
    ImGui::BeginDisabled(!o.range);
    char rb[160];
    std::snprintf(rb, sizeof rb, "frame range  %g - %g  (%g frames)", o.first, o.last, o.last - o.first + 1);
    ImGui::Checkbox(rb, &o.doRange);
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::TextDisabled(o.range ? "project: %g - %g" : "(the project's already)", c.firstFrame, c.lastFrame);
    ImGui::BeginDisabled(!o.res);
    const std::string rs = "resolution  " + fmtText(o.fmt);
    ImGui::Checkbox(rs.c_str(), &o.doRes);
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (o.res) ImGui::TextDisabled("project: %s", fmtText(c.format).c_str());
    else ImGui::TextDisabled("(the project's already)");
    ImGui::Spacing();
    const bool any = (o.range && o.doRange) || (o.res && o.doRes);
    ImGui::BeginDisabled(!any);
    bool match = ImGui::Button("Match", ImVec2(ImGui::GetFontSize() * 7, 0));
    ImGui::EndDisabled();
    ImGui::SameLine();
    bool keep = ImGui::Button("Keep the project settings");
    if (ImGui::IsWindowFocused() && ImGui::IsKeyPressed(ImGuiKey_Enter) && any) match = true;
    if (ImGui::IsWindowFocused() && ImGui::IsKeyPressed(ImGuiKey_Escape)) keep = true;
    ImGui::TextDisabled("Change these any time in Project Settings (S); Ctrl+Z undoes. Edit > Preferences turns this question off.");
    if (match) {
        const Offer x = o;
        const std::string nm = fmtName(x.fmt);
        app.checkpoint();
        app.edit([x, nm](Comp& cc) {
            if (x.range && x.doRange) {
                cc.firstFrame = x.first;
                cc.lastFrame = x.last;
            }
            if (x.res && x.doRes) {
                cc.format = x.fmt;
                cc.formatName = nm;
            }
        });
        if (x.range && x.doRange && (app.frame < x.first || app.frame > x.last)) app.frame = x.first;
        app.requestView();
        std::string what = x.range && x.doRange ? "frame range " + std::to_string((int)x.first) + "-" + std::to_string((int)x.last) : "";
        if (x.res && x.doRes) what += (what.empty() ? "" : ", ") + std::string("resolution ") + fmtText(x.fmt);
        app.message("project set to " + x.node + "'s " + what);
        ImGui::CloseCurrentPopup();
    } else if (keep)
        ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
}

// Viewer > GPU Benchmark: `welder gpu-bench` without a terminal. It runs on its own
// thread with its own engine and a synthetic plate (the comp isn't touched); rows appear as they finish.
namespace {
struct GpuBenchRun {
    std::thread th;
    std::atomic<bool> running{false}, stop{false};
    std::mutex m;
    std::string now;  // the node being timed
    int index = 0, count = 0;
    std::vector<GpuBenchRow> rows;
    std::optional<GpuBenchResult> result;
    int size = 1;  // 0 HD, 1 4K DCI, 2 4.6K
    bool show = false;  // its window
    ~GpuBenchRun() {
        stop = true;
        if (th.joinable()) th.join();
    }
    void start() {
        if (running) return;
        if (th.joinable()) th.join();
        static const int dims[3][2] = {{1920, 1080}, {4096, 2160}, {4608, 3164}};
        GpuBenchOptions o;
        o.width = dims[size][0];
        o.height = dims[size][1];
        o.engine.cacheBytes = (size_t)platform::renderCacheMB() << 20;
        {
            std::lock_guard<std::mutex> l(m);
            rows.clear();
            result.reset();
            now.clear();
            index = 0;
        }
        stop = false;
        running = true;
        th = std::thread([this, o]() mutable {
            o.progress = [this](int i, int n, const std::string& label) {
                std::lock_guard<std::mutex> l(m);
                index = i, count = n, now = label;
                return !stop.load();
            };
            o.onRow = [this](const GpuBenchRow& r) {
                std::lock_guard<std::mutex> l(m);
                rows.push_back(r);
            };
            GpuBenchResult r;
            try {
                r = runGpuBench(o);
            } catch (const std::exception& e) {
                r.header = std::string("GPU benchmark failed: ") + e.what();
            }
            {
                std::lock_guard<std::mutex> l(m);
                result = std::move(r);
            }
            running = false;
        });
    }
};
GpuBenchRun& gpuBench() {
    static GpuBenchRun r;
    return r;
}

void drawGpuBench() {
    GpuBenchRun& B = gpuBench();
    const bool running = B.running;
    ImGui::BeginDisabled(running);
    ImGui::SetNextItemWidth(130);
    const char* sizes[] = {"1920 x 1080", "4096 x 2160", "4608 x 3164"};
    ImGui::Combo("##benchsize", &B.size, sizes, 3);
    ImGui::SameLine();
    if (ImGui::Button("Run GPU benchmark")) B.start();
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("Times everyday nodes (Grade, Merge, Transform, Blur ...) on a synthetic plate: on the CPU,\n"
                          "forced onto the GPU, and as Welder chooses. About a minute at 4K; the viewer keeps\n"
                          "working but renders more slowly meanwhile, and its timings are best with playback stopped.");
    std::lock_guard<std::mutex> l(B.m);
    if (running) {
        ImGui::SameLine();
        if (ImGui::Button("Stop")) B.stop = true;
        ImGui::TextDisabled("%s (%d of %d)...", B.now.empty() ? "starting" : B.now.c_str(), B.index + 1, std::max(1, B.count));
    }
    const std::vector<GpuBenchRow>& rows = B.result ? B.result->rows : B.rows;
    const bool hadGpu = B.result ? B.result->hadGpu : gpu::available();
    if (B.result && B.result->rows.empty() && !B.result->cancelled) ImGui::TextWrapped("%s", B.result->header.c_str());
    if (!rows.empty() && ImGui::BeginTable("##gpubench", 5, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
        ImGui::TableSetupColumn("node", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("CPU ms", ImGuiTableColumnFlags_WidthFixed, 60);
        ImGui::TableSetupColumn("GPU ms", ImGuiTableColumnFlags_WidthFixed, 60);
        ImGui::TableSetupColumn("auto ms", ImGuiTableColumnFlags_WidthFixed, 60);
        ImGui::TableSetupColumn("GPU x", ImGuiTableColumnFlags_WidthFixed, 50);
        ImGui::TableHeadersRow();
        for (auto& r : rows) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(r.label.c_str());
            ImGui::TableNextColumn();
            ImGui::Text("%.1f", r.cpuMs);
            ImGui::TableNextColumn();
            if (hadGpu) ImGui::Text("%.1f", r.gpuMs); else ImGui::TextDisabled("-");
            ImGui::TableNextColumn();
            // auto should match the faster side: shown amber when it's 15% behind it
            const double bestMs = hadGpu ? std::min(r.cpuMs, r.gpuMs) : r.cpuMs;
            if (!hadGpu) ImGui::TextDisabled("-");
            else if (r.autoMs > bestMs * 1.15) ImGui::TextColored(ImVec4(0.94f, 0.6f, 0.24f, 1), "%.1f", r.autoMs);
            else ImGui::Text("%.1f", r.autoMs);
            ImGui::TableNextColumn();
            if (!hadGpu || r.gpuMs <= 0) ImGui::TextDisabled("-");
            else {
                const double x = r.cpuMs / r.gpuMs;
                ImGui::TextColored(x >= 1 ? ImVec4(0.47f, 0.78f, 0.47f, 1) : ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled), "%.1fx", x);
            }
        }
        ImGui::EndTable();
    }
    if (B.result && !B.result->rows.empty()) {
        if (B.result->cancelled) ImGui::TextDisabled("(stopped)");
        if (ImGui::Button("Copy results")) ImGui::SetClipboardText(B.result->text().c_str());
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("The table and the router's lines as text (the same as `welder gpu-bench`)");
    }
}
}  // namespace

bool& gpuBenchWindowOpen() { return gpuBench().show; }

// Viewer > GPU Benchmark (also from the Performance window)
static void drawGpuBenchWindow(UiState& ui) {
    if (!gpuBench().show) return;
    ImGui::SetNextWindowSize(ImVec2(560, 430), ImGuiCond_FirstUseEver);
    bool open = true;
    if (ImGui::Begin(ui.win("GPU Benchmark").c_str(), &open)) {
        ImGui::TextWrapped("Times everyday nodes on a synthetic plate: on the CPU, forced onto the GPU, and as Welder "
                           "chooses (auto). Auto should match the faster of the two; amber means it doesn't.");
        ImGui::Spacing();
        drawGpuBench();
    }
    ImGui::End();
    if (!open) gpuBench().show = false;
}

void startGpuBench(int size) {
    gpuBench().show = true;
    gpuBench().size = std::clamp(size, 0, 2);
    gpuBench().start();
}
bool gpuBenchRunning() { return gpuBench().running; }

// Viewer > Performance: where the time goes, on this machine. The editor's own frames (the work
// on the UI thread: anything slow here is felt as lag), the viewer's last full render and its
// slowest nodes, and the caches. "Copy report" puts it all on the clipboard as text.
static void drawPerformance(App& app, UiState& ui) {
    if (!ui.showPerf) return;
    ImGui::SetNextWindowSize(ImVec2(440, 540), ImGuiCond_FirstUseEver);
    bool open = true;
    if (!ImGui::Begin(ui.win("Performance").c_str(), &open)) {
        ImGui::End();
        if (!open) ui.showPerf = false, app.setProfiling(false);
        return;
    }
    char b[256];
    std::string report;
    auto line = [&](const char* label, const std::string& value, ImU32 col = 0) {
        kit::rowLabel(label);
        ImGui::SameLine(kit::labelWidth());
        ImGui::PushTextWrapPos(0.0f);  // long values (the GPU's status) wrap
        ImGui::PushStyleColor(ImGuiCol_Text, col ? ImGui::ColorConvertU32ToFloat4(col) : ImGui::GetStyleColorVec4(ImGuiCol_Text));
        ImGui::TextUnformatted(value.c_str());
        ImGui::PopStyleColor();
        ImGui::PopTextWrapPos();
        report += std::string(label) + ": " + value + "\n";
    };
    auto section = [&](const char* name) {
        ImGui::Spacing();
        ImGui::PushFont(theme().small, 0.0f);
        ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(theme().muted), "%s", name);
        ImGui::PopFont();
        report += std::string("\n[") + name + "]\n";
    };
    const ImU32 warn = IM_COL32(240, 150, 60, 255), bad = IM_COL32(240, 80, 70, 255), good = IM_COL32(120, 200, 120, 255);

    // ---- the editor (UI thread)
    section("EDITOR");
    const double now = ImGui::GetTime();
    float worst = 0, sum = 0;
    int n = 0;
    for (int i = 0; i < 240; ++i)
        if (ui.frameStamp[i] > 0 && now - ui.frameStamp[i] <= 2.0) {
            worst = std::max(worst, ui.frameMs[i]);
            sum += ui.frameMs[i];
            ++n;
        }
    std::snprintf(b, sizeof b, "%.1f ms average, %.1f ms slowest (last 2 s)", n ? sum / n : 0.0f, worst);
    line("frame work", b, worst > 100 ? bad : worst > 33 ? warn : good);
    {  // the last 240 frames, oldest first; the line is 16.7 ms (60 fps)
        float v[240];
        for (int i = 0; i < 240; ++i) v[i] = ui.frameMs[(ui.frameIdx + i) % 240];
        ImGui::PushStyleColor(ImGuiCol_PlotLines, ImGui::ColorConvertU32ToFloat4(themeAccent()));
        ImGui::PlotLines("##frames", v, 240, 0, nullptr, 0.0f, std::max(33.0f, worst * 1.1f), ImVec2(-1, 48));
        ImGui::PopStyleColor();
    }
    if (ui.slowFrame.ms > 0 && now - ui.slowFrame.when <= 2.0 && !ui.slowFrame.parts.empty()) {
        auto parts = ui.slowFrame.parts;
        std::sort(parts.begin(), parts.end(), [](auto& a, auto& b2) { return a.second > b2.second; });
        std::string t;
        for (size_t i = 0; i < parts.size() && i < 4; ++i) {
            std::snprintf(b, sizeof b, "%s%s %.0f ms", i ? ", " : "", parts[i].first.c_str(), parts[i].second);
            t += b;
        }
        line("slowest frame", t, ui.slowFrame.ms > 100 ? warn : 0);
    }
    std::snprintf(b, sizeof b, "%.0f MB of %.0f free", platform::availableRamGB() * 1024, platform::physicalRamGB() * 1024);
    line("memory", b);
    for (auto& r : memory::summary()) line("  memory", r);  // every cache against the one budget (core/Memory.h)
    line("GPU", gpu::status());
    if (const std::string g = gpu::memoryStatus(); !g.empty()) line("  GPU memory", g);
    for (auto& r : gpu::routeSummary()) line("  CPU or GPU", r);  // what the router has measured (Gpu.h)
    if (gpu::available()) line("  GPU transfers", gpu::transferSummary());
    line("disk cache", app.diskCache() ? "on" : "off");

    // ---- the viewer's last full render
    const App::PerfSnapshot p = app.perfSnapshot();
    section("VIEWER RENDER");
    if (p.serial == 0) {
        ImGui::TextDisabled("(waiting for the next render: change a frame or a knob)");
    } else {
        std::snprintf(b, sizeof b, "%.0f ms  %s, frame %g, scale %g", p.ms, p.node.c_str(), p.frame, p.scale);
        line("last render", b, p.ms > 1000 ? bad : p.ms > 200 ? warn : 0);
        std::snprintf(b, sizeof b, "up to %d at once, of %d", p.peakThreads, p.threads);
        line("threads", b);
        double total = 0;
        for (auto& t : p.nodes) total += t.ms;
        if (ImGui::BeginTable("##nodes", 3, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
            ImGui::TableSetupColumn("node", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("ms", ImGuiTableColumnFlags_WidthFixed, 70);
            ImGui::TableSetupColumn("share", ImGuiTableColumnFlags_WidthFixed, 110);
            report += "slowest nodes (their own time, all threads):\n";
            for (size_t i = 0; i < p.nodes.size() && i < 10; ++i) {
                const auto& t = p.nodes[i];
                const float share = total > 0 ? (float)(t.ms / total) : 0.0f;
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(t.node.c_str());
                ImGui::TableNextColumn();
                ImGui::Text("%.0f", t.ms);
                ImGui::TableNextColumn();
                ImGui::PushStyleColor(ImGuiCol_PlotHistogram, ImGui::ColorConvertU32ToFloat4(themeAccent()));
                std::snprintf(b, sizeof b, "%.0f%%", share * 100);
                ImGui::ProgressBar(share, ImVec2(-1, 0), b);
                ImGui::PopStyleColor();
                std::snprintf(b, sizeof b, "  %s  %.0f ms  %.0f%%  (%d tiles)\n", t.node.c_str(), t.ms, share * 100.0f, t.tiles);
                report += b;
            }
            ImGui::EndTable();
        }
    }
    section("TILE CACHE");
    const uint64_t asked = p.cache.hits + p.cache.misses;
    std::snprintf(b, sizeof b, "%.0f of %.0f MB, %zu tiles", p.cache.bytes / 1048576.0, p.cache.budget / 1048576.0, p.cache.entries);
    line("used", b);
    std::snprintf(b, sizeof b, "%.0f%% reused, %llu evicted", asked ? 100.0 * p.cache.hits / asked : 0.0, (unsigned long long)p.cache.evictions);
    line("reuse", b);

    ImGui::Spacing();
    if (ImGui::Button("GPU benchmark...")) gpuBenchWindowOpen() = true;
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Time everyday nodes on the CPU and the GPU, and check Welder picks the faster one");
    ImGui::SameLine();
    if (ImGui::Button("Copy report")) ImGui::SetClipboardText(("Welder performance\n" + report).c_str());
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("The numbers above as text, to paste into a message or bug report");
    ImGui::End();
    if (!open) {
        ui.showPerf = false;
        app.setProfiling(false);
    }
}

// Viewer > Metadata (#99): the metadata of the frame the active viewer shows (what Write puts in an
// EXR header), searchable; updates with the frame and the viewed node.
static void drawMetadata(App& app, UiState& ui) {
    if (!ui.showMetadata) return;
    ImGui::SetNextWindowSize(ImVec2(480, 420), ImGuiCond_FirstUseEver);
    bool open = true;
    if (!ImGui::Begin(ui.win("Metadata").c_str(), &open)) {
        ImGui::End();
        if (!open) ui.showMetadata = false;
        return;
    }
    if (!open) ui.showMetadata = false;
    static char filter[96] = "";
    ImGui::SetNextItemWidth(-1);
    ImGui::InputTextWithHint("##mdfilter", "search keys and values", filter, sizeof filter);
    if (app.viewed.empty()) {
        ImGui::TextDisabled("Nothing in the viewer");
        ImGui::End();
        return;
    }
    bool ready = true;
    const App::NodeInfo ni = app.nodeInfo(app.viewed, &ready);
    ImGui::TextDisabled("%s, frame %g%s", app.viewed.c_str(), app.frame, ready ? "" : "  (updating)");
    const json& md = ni.metadata;
    if (!ni.error.empty()) ImGui::TextColored(ImVec4(1, 0.5f, 0.4f, 1), "%s", ni.error.c_str());
    else if (!md.is_object() || md.empty()) ImGui::TextDisabled(ni.valid ? "no metadata" : "reading...");
    else if (ImGui::BeginTable("##md", 2, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_Resizable | ImGuiTableFlags_ScrollY)) {
        ImGui::TableSetupColumn("key", ImGuiTableColumnFlags_WidthStretch, 0.4f);
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch, 0.6f);
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableHeadersRow();
        std::string f = filter;
        std::transform(f.begin(), f.end(), f.begin(), [](unsigned char c) { return (char)std::tolower(c); });
        // Rows select (Ctrl / Shift for more) and copy as "key = value" lines, the way SetMetadata
        // reads them (#99): right-click, or Ctrl+C.
        static std::set<std::string> sel;
        static std::string anchor;
        std::vector<std::pair<std::string, std::string>> rows;
        for (auto& [k, v] : md.items()) {
            const std::string val = v.is_string() ? v.get<std::string>() : v.dump();
            if (!f.empty()) {
                std::string hay = k + " " + val;
                std::transform(hay.begin(), hay.end(), hay.begin(), [](unsigned char c) { return (char)std::tolower(c); });
                if (hay.find(f) == std::string::npos) continue;
            }
            rows.emplace_back(k, val);
        }
        auto lines = [&](bool onlySel) {
            std::string out;
            for (auto& [k, val] : rows)
                if (!onlySel || sel.count(k)) out += k + " = " + val + "\n";
            return out;
        };
        std::string rightOn;
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& [k, val] = rows[i];
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::PushID(k.c_str());
            if (ImGui::Selectable(k.c_str(), sel.count(k) > 0, ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowOverlap)) {
                ImGuiIO& io = ImGui::GetIO();
                if (io.KeyShift && !anchor.empty()) {
                    size_t a = i;
                    for (size_t j = 0; j < rows.size(); ++j)
                        if (rows[j].first == anchor) a = j;
                    if (!io.KeyCtrl) sel.clear();
                    for (size_t j = std::min(a, i); j <= std::max(a, i); ++j) sel.insert(rows[j].first);
                } else if (io.KeyCtrl) {
                    if (!sel.erase(k)) sel.insert(k);
                    anchor = k;
                } else {
                    sel = {k};
                    anchor = k;
                }
            }
            if (ImGui::IsItemHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
                if (!sel.count(k)) sel = {k};
                rightOn = k;
            }
            ImGui::PopID();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(val.size() > 300 ? (val.substr(0, 300) + "...").c_str() : val.c_str());
            if (ImGui::IsItemHovered() && val.size() > 60) ImGui::SetTooltip("%s", val.substr(0, 2000).c_str());
        }
        ImGui::EndTable();
        static std::string menuKey;
        if (!rightOn.empty()) {
            menuKey = rightOn;
            ImGui::OpenPopup("##mdmenu");
        }
        const bool focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);
        if (focused && !sel.empty() && ImGui::GetIO().KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_C, false) && !ImGui::GetIO().WantTextInput)
            ImGui::SetClipboardText(lines(true).c_str());
        if (ImGui::BeginPopup("##mdmenu")) {
            std::string val;
            for (auto& [k, v] : rows)
                if (k == menuKey) val = v;
            if (ImGui::MenuItem(sel.size() > 1 ? "Copy selected as key = value" : "Copy as key = value", "Ctrl+C"))
                ImGui::SetClipboardText(lines(true).c_str());
            if (ImGui::MenuItem("Copy key")) ImGui::SetClipboardText(menuKey.c_str());
            if (ImGui::MenuItem("Copy value")) ImGui::SetClipboardText(val.c_str());
            if (ImGui::MenuItem("Copy all shown")) ImGui::SetClipboardText(lines(false).c_str());
            // straight into a SetMetadata whose panel is open
            std::vector<std::string> targets;
            for (auto& n : app.comp->nodes)
                if (n->type == "SetMetadata" && app.panelShown(n->name)) targets.push_back(n->name);
            if (!targets.empty()) ImGui::Separator();
            for (auto& t : targets)
                if (ImGui::MenuItem(("Add to " + t).c_str())) {
                    const std::string add = lines(true), node = t;
                    app.checkpoint();
                    app.edit([node, add](Comp& c) {
                        if (Node* m = c.find(node)) {
                            std::string cur = m->params.str("set", "");
                            if (!cur.empty() && cur.back() != '\n') cur += "\n";
                            m->params.data["set"] = cur + add;
                            m->paramsChanged();
                        }
                    });
                }
            ImGui::EndPopup();
        }
    }
    ImGui::End();
}

void drawDialogs(App& app, UiState& ui) {
    drawMatchProject(app, ui);
    drawMetadata(app, ui);
    drawPerformance(app, ui);
    drawGpuBenchWindow(ui);
    drawScriptEditor(app, ui);
    drawPreferences(app, ui);
    drawUpdateDialog(app, ui);
    if (!ui.lastCrash.empty() && !ImGui::IsPopupOpen("Welder closed unexpectedly")) ImGui::OpenPopup("Welder closed unexpectedly");
    if (ImGui::BeginPopupModal("Welder closed unexpectedly", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextUnformatted("Welder crashed last time. It wrote a report of what happened:");
        ImGui::TextColored(ImVec4(0.9f, 0.75f, 0.4f, 1), "%s", ui.lastCrash.c_str());
        ImGui::TextDisabled("Sending the .txt report (and the .dmp next to it, if asked) helps fix it.");
        if (ImGui::Button("Open the folder")) ml::openFolder(crash::dir());
        ImGui::SameLine();
        if (ImGui::Button("Copy the report")) {
            std::ifstream f(ui.lastCrash);
            std::string t((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            ImGui::SetClipboardText(t.c_str());
        }
        ImGui::SameLine();
        if (ImGui::Button("OK") || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            ui.lastCrash.clear();
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
    // a .nk import that failed (from the menu, a drop or the command line)
    if (!app.importError.empty() && !ImGui::IsPopupOpen("Import failed")) ImGui::OpenPopup("Import failed");
    if (ImGui::BeginPopupModal("Import failed", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 36);
        ImGui::TextUnformatted(app.importError.c_str());
        ImGui::PopTextWrapPos();
        ImGui::Spacing();
        if (ImGui::Button("OK") || ImGui::IsKeyPressed(ImGuiKey_Enter) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            app.importError.clear();
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
    // Save Incremental: the next version is already there
    if (!ui.versionClash.empty() && !ImGui::IsPopupOpen("Version exists")) ImGui::OpenPopup("Version exists");
    if (ImGui::BeginPopupModal("Version exists", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        const std::string clash = fs::path(ui.versionClash).filename().string(), free = fs::path(ui.versionFree).filename().string();
        ImGui::Text("%s already exists.", clash.c_str());
        ImGui::TextDisabled("Overwrite it, or save as the next free version?");
        ImGui::Spacing();
        auto saveTo = [&](const std::string& p) {
            std::string err;
            if (!app.save(p, &err)) app.message("error: " + err);
            ui.versionClash.clear();
            ui.versionFree.clear();
            ImGui::CloseCurrentPopup();
        };
        if (ImGui::Button(("Save as " + free).c_str())) saveTo(ui.versionFree);
        ImGui::SetItemDefaultFocus();
        ImGui::SameLine();
        if (ImGui::Button(("Overwrite " + clash).c_str())) saveTo(ui.versionClash);
        ImGui::SameLine();
        if (ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            ui.versionClash.clear();
            ui.versionFree.clear();
            ImGui::CloseCurrentPopup();
        }
        // or a version of your own: "v002_tp"
        ImGui::Spacing();
        ImGui::Separator();
        ImGui::TextDisabled("Or type the version:");
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        ImGui::SetNextItemWidth(160.0f * theme().uiScale);
        const bool enter = ImGui::InputText("##customver", ui.versionCustom, sizeof ui.versionCustom, ImGuiInputTextFlags_EnterReturnsTrue);
        const std::string custom = customVersionPath(app.compPath, ui.versionCustom);
        std::error_code ec;
        const bool exists = !custom.empty() && fs::exists(custom, ec);
        ImGui::SameLine();
        if (custom.empty()) ImGui::BeginDisabled();
        const std::string cname = custom.empty() ? std::string("...") : fs::path(custom).filename().string();
        if ((ImGui::Button(((exists ? "Overwrite " : "Save as ") + cname + "##custom").c_str()) || (enter && !custom.empty())))
            saveTo(custom);
        if (custom.empty()) ImGui::EndDisabled();
        if (exists) ImGui::TextColored(ImVec4(0.95f, 0.65f, 0.3f, 1), "%s exists: saving replaces it", cname.c_str());
        ImGui::EndPopup();
    }

    // Opening a comp, or a new one: straight away, or asking first when there are unsaved changes.
    auto doIt = [&app, &ui](bool discarded) {
        const std::string what = ui.dropOpenComp;
        ui.dropOpenComp.clear();
        if (discarded) app.discardAutosave();  // the changes were thrown away: so is their autosave
        std::string err;
        if (what == kNewComp) app.newComp();
        else if (!app.open(what, &err)) app.message("error: " + err);
        ui.graph.needsFrame = true;
        ui.viewer.fitPending = true;
    };
    if (!ui.dropOpenComp.empty() && !ImGui::IsPopupOpen("Unsaved changes##switch")) {
        if (!app.dirty) doIt(false);
        else ImGui::OpenPopup("Unsaved changes##switch");
    }
    nextPopupAtMouse();
    if (ImGui::BeginPopupModal("Unsaved changes##switch", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        const bool isNew = ui.dropOpenComp == kNewComp;
        const std::string target = isNew ? "" : fs::path(ui.dropOpenComp).filename().string();
        ImGui::Text("%s has unsaved changes.", app.compPath.empty() ? "This comp" : fs::path(app.compPath).filename().string().c_str());
        ImGui::TextDisabled("%s", isNew ? "Save them before starting a new comp?" : ("Save them before opening " + target + "?").c_str());
        ImGui::Spacing();
        if (app.compPath.empty()) ImGui::BeginDisabled();
        if (ImGui::Button("Save")) {
            std::string err;
            if (app.save(app.compPath, &err)) doIt(false);
            else app.message("error: " + err), ui.dropOpenComp.clear();
            ImGui::CloseCurrentPopup();
        }
        if (app.compPath.empty()) {
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("Not saved yet: use File > Save As first");
        }
        ImGui::SameLine();
        if (ImGui::Button("Don't save")) {
            doIt(true);
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            ui.dropOpenComp.clear();
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }

    // An autosave newer than the script just opened (or an untitled one left from a crash).
    if (!app.recovery.autosave.empty() && !ImGui::IsPopupOpen("Recover autosave")) ImGui::OpenPopup("Recover autosave");
    if (ImGui::BeginPopupModal("Recover autosave", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        const auto& r = app.recovery;
        const double m = r.minutesOld;
        char age[64];
        if (m < 1) std::snprintf(age, sizeof age, "less than a minute ago");
        else if (m < 120) std::snprintf(age, sizeof age, "%.0f minute%s ago", m, m < 1.5 ? "" : "s");
        else if (m < 48 * 60) std::snprintf(age, sizeof age, "%.0f hours ago", m / 60);
        else std::snprintf(age, sizeof age, "%.0f days ago", m / 1440);
        if (r.original.empty()) ImGui::TextUnformatted("An untitled comp was autosaved but never saved.");
        else ImGui::Text("%s has an autosave newer than the saved script.", fs::path(r.original).filename().string().c_str());
        ImGui::TextDisabled("Autosaved %s. Welder may have closed before it was saved.", age);
        ImGui::Spacing();
        if (ImGui::Button("Recover")) {
            std::string err;
            if (!app.recoverAutosave(&err)) app.message("error: " + err);
            ui.graph.needsFrame = true;
            ui.viewer.fitPending = true;
            ImGui::CloseCurrentPopup();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Open the autosaved work (it stays unsaved until you save)");
        ImGui::SameLine();
        if (ImGui::Button("Discard")) {
            std::error_code ec;
            fs::remove(r.autosave, ec);
            app.recovery = {};
            ImGui::CloseCurrentPopup();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Delete the autosave and keep the saved script");
        ImGui::SameLine();
        if (ImGui::Button("Not now") || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            app.recovery = {};  // (kept: offered again next time)
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
    drawFileDialog(app, ui);

    drawRenderDialog(app, ui);

    drawShortcutsWindow(app, ui);

    // ---- Alt+G: go to frame
    if (ui.openGotoFrame) {
        ui.openGotoFrame = false;
        ui.gotoFrame = (int)app.frame;
        ImGui::OpenPopup("Go to frame");
    }
    if (ImGui::BeginPopup("Go to frame")) {
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        ImGui::SetNextItemWidth(100.0f * theme().uiScale);
        if (ImGui::InputInt("frame", &ui.gotoFrame, 0, 0, ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll)) {
            app.frame = ui.gotoFrame;  // the classic timeline lets you go outside the timeline range
            app.requestView();
            ImGui::CloseCurrentPopup();
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Escape)) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }

    if (ui.showAbout) {
        ImGui::OpenPopup("About Welder");
        ui.showAbout = false;
    }
    if (ImGui::BeginPopupModal("About Welder", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::Text("Welder %s", STRATA_VERSION);
        ImGui::TextDisabled("Open-source node-based compositor. 32-bit float, tiled, OpenFX.");
        if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
}

}  // namespace strata::ui
