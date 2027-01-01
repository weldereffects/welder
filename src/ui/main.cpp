// Welder editor.
//
//   welder_ui [comp.weld | script.nk] [--frame N] [--view Node] [--select Node]
//             [--props Node,Node] [--size 1600x900] [--screenshot out.png] [--ofx-path dir]
//             [--graph-level Group] [--run-script script.py [--quit-after-script]]
//
// --run-script runs a Python script on the comp once the editor is up (as Scripts > Run Script
// File would); --quit-after-script then undoes it (checking it was one undo step), reports on
// stdout and quits (tools/script_editor_test.sh).
// --screenshot renders the window once the viewer has finished rendering,
// writes a PNG and exits (used for automated checks).
// --idscan <px> instead sweeps the mouse over the window in <px> steps and
// lists ImGui ID conflicts (two widgets sharing an ID); exit code 3 if any.
#include <GLFW/glfw3.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <atomic>
#include <thread>

#include "core/Memory.h"
#include "core/Process.h"
#include "GL.h"
#include "Keymap.h"
#include "Panels.h"
#include "McpService.h"
#include "ScriptRunner.h"
#include "nodes/MLNodes.h"
#include "nodes/Scene3D.h"
#include "nodes/VanishCam.h"
#include "nodes/ai_tracker/AITrackerNode.h"
#include "nodes/ai_tracker/TrackerOverlay.h"
#include "TrackControls.h"
#include "Tablet.h"
#include "core/Crash.h"
#include "core/Watchdog.h"
#include "SmokeTest.h"
#include "core/FrameList.h"
#include "core/Layers.h"
#include "ViewerGL.h"
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "imgui_internal.h"
#include <cstring>
#include "ml/ML.h"
#include "ofx/OfxHost.h"
#include "stb_image_write.h"
#include "Splash.h"
#include "nodes/Track.h"
#include "core/Brand.h"
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;
using namespace strata;
using namespace strata::ui;

namespace {

struct Options {
    std::string file, view, select, props, screenshot, ofxPath, level, runScript, callbacksScript;
    bool quitAfterScript = false;
    double frame = -1;
    int width = 1600, height = 960;
    bool sizeGiven = false;  // --size: that size, not the window's last size and position
    bool resetWorkspace = false;  // --reset-workspace: start with the default layout (forgets the saved one)
    bool safeMode = false;  // --safe-mode: no splash, no floating panels, the default layout (see main)
    int idScan = 0;  // --idscan <step px>: sweep the mouse over the window and report ImGui ID conflicts
    bool smoke = false;  // --smoke [files...]: the startup / open / play / autosave check (SmokeTest.cpp)
    std::vector<std::string> smokeItems;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--frame") o.frame = std::atof(next().c_str());
        else if (a == "--view") o.view = next();
        else if (a == "--select") o.select = next();
        else if (a == "--props") o.props = next();
        else if (a == "--graph-level") o.level = next();
        else if (a == "--run-script") o.runScript = next();
        else if (a == "--quit-after-script") o.quitAfterScript = true;
        else if (a == "--callbacks-script") o.callbacksScript = next();  // (tests: in place of init.py)
        else if (a == "--screenshot") o.screenshot = next();
        else if (a == "--reset-workspace" || a == "--reset-layout") o.resetWorkspace = true;
        else if (a == "--safe-mode" || a == "--safe") o.safeMode = true;
        else if (a == "--ofx-path") o.ofxPath = next();
        else if (a == "--idscan") {
            o.idScan = std::max(2, std::atoi(next().c_str()));
            if (o.screenshot.empty()) o.screenshot = "-";  // runs like a screenshot (default layout), saves nothing
        }
        else if (a == "--size") {
            std::string s = next();
            std::sscanf(s.c_str(), "%dx%d", &o.width, &o.height);
            o.sizeGiven = true;
        } else if (a == "--smoke") o.smoke = true;
        else if (o.smoke) o.smokeItems.push_back(a);
        else o.file = a;
    }
    return o;
}

std::string configDir() { return brand::configDir(); }

// The main window's size, position and maximized state, kept between runs (#148) in <config>/window.json.
// No file yet (the first start): the window opens maximized.
struct WindowState {
    bool have = false, maximized = true;
    int x = 0, y = 0, w = 0, h = 0;
};
WindowState loadWindowState() {
    WindowState s;
    std::ifstream f(fs::path(configDir()) / "window.json");
    if (!f) return s;
    try {
        json j = json::parse(f);
        s.maximized = j.value("maximized", false);
        s.x = j.value("x", 0);
        s.y = j.value("y", 0);
        s.w = j.value("w", 0);
        s.h = j.value("h", 0);
        s.have = s.w >= 320 && s.h >= 240;
    } catch (...) {
    }
    return s;
}
void saveWindowState(GLFWwindow* win) {
    if (glfwGetWindowAttrib(win, GLFW_ICONIFIED)) return;  // a minimized window: keep the last state
    const bool maxed = glfwGetWindowAttrib(win, GLFW_MAXIMIZED) != 0;
    json j = {{"maximized", maxed}};
    if (maxed) {  // the size it restores to: what was saved before it was maximized
        WindowState old = loadWindowState();
        if (old.have) j.update({{"x", old.x}, {"y", old.y}, {"w", old.w}, {"h", old.h}});
    } else {
        int x = 0, y = 0, w = 0, h = 0;
        glfwGetWindowPos(win, &x, &y);
        glfwGetWindowSize(win, &w, &h);
        j.update({{"x", x}, {"y", y}, {"w", w}, {"h", h}});
    }
    std::error_code ec;
    fs::create_directories(configDir(), ec);
    std::ofstream(fs::path(configDir()) / "window.json") << j.dump(1);
}
// Cinema mode (#145): a borderless window over the whole monitor it is on, the viewer alone in it.
struct CinemaSaved {
    int x = 0, y = 0, w = 0, h = 0;
    bool maximized = false, overlays = true;
    std::string maximizedPanel;
};
CinemaSaved gCinema;
void setCinema(GLFWwindow* win, ui::UiState& ui, bool on) {
    if (on == ui.cinema) return;
    if (on) {
        gCinema.maximized = glfwGetWindowAttrib(win, GLFW_MAXIMIZED) != 0;
        if (gCinema.maximized) glfwRestoreWindow(win);
        glfwGetWindowPos(win, &gCinema.x, &gCinema.y);
        glfwGetWindowSize(win, &gCinema.w, &gCinema.h);
        // the monitor under the window's centre
        int n = 0;
        GLFWmonitor** mons = glfwGetMonitors(&n);
        GLFWmonitor* best = glfwGetPrimaryMonitor();
        const int cx = gCinema.x + gCinema.w / 2, cy = gCinema.y + gCinema.h / 2;
        for (int i = 0; i < n; ++i) {
            int mx = 0, my = 0;
            glfwGetMonitorPos(mons[i], &mx, &my);
            const GLFWvidmode* m = glfwGetVideoMode(mons[i]);
            if (m && cx >= mx && cx < mx + m->width && cy >= my && cy < my + m->height) best = mons[i];
        }
        int mx = 0, my = 0;
        glfwGetMonitorPos(best, &mx, &my);
        const GLFWvidmode* m = glfwGetVideoMode(best);
        if (!m) return;
        glfwSetWindowAttrib(win, GLFW_DECORATED, GLFW_FALSE);
        glfwSetWindowPos(win, mx, my);
#if defined(_WIN32)
        // One pixel taller than the monitor. A borderless OpenGL window that exactly covers it gets
        // promoted by Windows and the GPU driver to exclusive-style full screen (#210: flicker and
        // glitches on Windows 11 with an RTX 4070, other windows fighting for the screen); a window
        // that overhangs by a pixel stays a normal composited window, and the extra row is off screen.
        glfwSetWindowSize(win, m->width, m->height + 1);
#else
        glfwSetWindowSize(win, m->width, m->height);
#endif
        gCinema.maximizedPanel = ui.maximized;
        gCinema.overlays = ui.viewer.overlays;
        ui.maximized = "Viewer";
        ui.viewer.overlays = false;
    } else {
        glfwSetWindowAttrib(win, GLFW_DECORATED, GLFW_TRUE);
        glfwSetWindowPos(win, gCinema.x, gCinema.y);
        glfwSetWindowSize(win, gCinema.w, gCinema.h);
        if (gCinema.maximized) glfwMaximizeWindow(win);
        ui.maximized = gCinema.maximizedPanel;
        ui.viewer.overlays = gCinema.overlays;
    }
    ui.cinema = on;
    ui.viewer.fitPending = true;
    glfwPostEmptyEvent();
}
// The saved position, only when its title bar is on a monitor that is connected now.
bool positionOnScreen(int x, int y, int w) {
    int n = 0;
    GLFWmonitor** mons = glfwGetMonitors(&n);
    for (int i = 0; i < n; ++i) {
        int mx = 0, my = 0, mw = 0, mh = 0;
        glfwGetMonitorWorkarea(mons[i], &mx, &my, &mw, &mh);
        const int cx = x + std::min(w, 200) / 2;
        if (cx >= mx && cx < mx + mw && y + 10 >= my && y + 10 < my + mh) return true;
    }
    return false;
}

// classic default: viewer top-left with the timeline under it, node graph
// below, properties on the right, node toolbar on the far left.
void buildLayout(ImGuiID dock, ImVec2 size) {
    ImGui::DockBuilderRemoveNode(dock);
    ImGui::DockBuilderAddNode(dock, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodeSize(dock, size);
    ImGuiID left, main;
    ImGui::DockBuilderSplitNode(dock, ImGuiDir_Left, 46.0f / size.x, &left, &main);
    ImGuiID right, center;
    ImGui::DockBuilderSplitNode(main, ImGuiDir_Right, 0.30f, &right, &center);
    ImGuiID top, bottom;
    ImGui::DockBuilderSplitNode(center, ImGuiDir_Up, 0.60f, &top, &bottom);
    ImGuiID viewer, timeline;
    ImGui::DockBuilderSplitNode(top, ImGuiDir_Down, timelineHeight() / (size.y * 0.6f), &timeline, &viewer);
    ImGui::DockBuilderDockWindow("Nodes", left);
    ImGui::DockBuilderDockWindow("Viewer", viewer);
    ImGui::DockBuilderDockWindow("Timeline", timeline);
    ImGui::DockBuilderDockWindow("Messages", bottom);
    ImGui::DockBuilderDockWindow("Curve Editor", bottom);
    ImGui::DockBuilderDockWindow("Dope Sheet", bottom);
    ImGui::DockBuilderDockWindow("Scopes", bottom);
    ImGui::DockBuilderDockWindow("Node Graph", bottom);
    ImGui::DockBuilderDockWindow("Properties", right);
    for (ImGuiID id : {left, timeline}) {  // no tab bars; every edge can still be dragged
        if (ImGuiDockNode* n = ImGui::DockBuilderGetNode(id)) n->LocalFlags |= ImGuiDockNodeFlags_NoTabBar;
    }
    ImGui::DockBuilderFinish(dock);
}

const char* const kPanelNames[] = {"Nodes", "Viewer", "Timeline", "Node Graph", "Properties", "Messages", "Curve Editor", "Dope Sheet", "Scopes"};

// Right-click a panel's tab (or a floating panel's title bar): float it, or close it (#105). The
// viewer, node graph and timeline always stay; the Window menu brings a closed panel back.
void panelTabMenu(App& app, UiState& ui) {
    static std::string target;
    ImGui::PushOverrideID(ImHashStr("##panelTabMenu"));
    if (ui.maximized.empty() && ImGui::IsMouseReleased(ImGuiMouseButton_Right) && !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId)) {
        const ImVec2 m = ImGui::GetMousePos();
        for (const char* n : kPanelNames) {
            ImGuiWindow* w = ImGui::FindWindowByName(n);
            if (!w || !w->WasActive) continue;
            ImRect r;
            if (w->DockNode && w->DockNode->TabBar) {
                ImGuiTabBar* tb = w->DockNode->TabBar;
                const ImGuiTabItem* tab = ImGui::TabBarFindTabByID(tb, w->TabId);
                if (!tab || !w->DockNode->IsVisible) continue;
                r = ImRect(tb->BarRect.Min.x + tab->Offset, tb->BarRect.Min.y, tb->BarRect.Min.x + tab->Offset + tab->Width, tb->BarRect.Max.y);
            } else if (!w->DockIsActive && !(w->Flags & ImGuiWindowFlags_NoTitleBar)) r = w->TitleBarRect();
            else continue;
            if (r.Contains(m) && w->Viewport == GImGui->MouseViewport) {
                target = n;
                ImGui::OpenPopup("panel tab");
                break;
            }
        }
    }
    if (ImGui::BeginPopup("panel tab")) {
        ImGui::TextDisabled("%s", target.c_str());
        ImGui::Separator();
        ImGuiWindow* w = ImGui::FindWindowByName(target.c_str());
        const bool docked = w && w->DockIsActive;
        if (ImGui::MenuItem("Float panel", nullptr, false, docked)) {
            // undocked where it is now, as a window of its own
            ImGui::DockContextQueueUndockWindow(ImGui::GetCurrentContext(), w);
        }
        static const char* const kStay[] = {"Viewer", "Node Graph", "Timeline"};
        const bool canClose = std::find_if(std::begin(kStay), std::end(kStay), [](const char* s) { return target == s; }) == std::end(kStay);
        if (ImGui::MenuItem("Close panel", nullptr, false, canClose)) app.setPanelClosed(target, true);
        if (!canClose && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("The viewer, node graph and timeline always stay open");
        else if (target == "Properties" && ImGui::IsItemHovered())
            ImGui::SetTooltip("Nodes you open get floating windows of their own.\nWindow > Properties brings the panel back.");
        ImGui::EndPopup();
    }
    ImGui::PopID();
}

// Reset Workspace: forget every dock node (floating ones too) and where each panel was, then
// build the default layout.
void resetLayout(ImGuiID dock, ImVec2 size) {
    ImGuiContext& g = *GImGui;
    ImGui::DockContextClearNodes(&g, 0, true);  // every node, and the panels' references to them
    for (const char* w : kPanelNames) {
        for (std::string name : {std::string(w), std::string(w) + "###max"})
            if (ImGuiWindow* win = ImGui::FindWindowByName(name.c_str())) {
                win->Collapsed = false;
                win->Hidden = false;
            }
        if (ImGuiWindowSettings* ws = ImGui::FindWindowSettingsByID(ImHashStr(w))) ws->Collapsed = false;
    }
    buildLayout(dock, size);
}

bool g_activeMoving(ImGuiWindow* w) {
    ImGuiContext& g = *GImGui;
    return g.MovingWindow == w || (g.ActiveIdWindow == w && g.ActiveId != 0);
}

// Every frame, so a workspace can't get stuck:
//  - the toolbar and timeline areas take no other panels (a panel docked there before shows its
//    tab again so it can be dragged out);
//  - a floating panel stays on screen, big enough to grab and resize;
//  - every splitter can be dragged (keepDockResizable).
void guardLayout() {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    for (const char* w : {"Nodes", "Timeline"}) {
        ImGuiWindow* win = ImGui::FindWindowByName(w);
        if (!win || !win->DockNode) continue;
        ImGuiDockNode* n = win->DockNode;
        const bool alone = n->Windows.Size <= 1;
        ImGuiDockNodeFlags want = n->LocalFlags | ImGuiDockNodeFlags_NoDockingOverMe;
        if (alone) want |= ImGuiDockNodeFlags_NoTabBar;
        else want = (want & ~ImGuiDockNodeFlags_NoTabBar) & ~ImGuiDockNodeFlags_NoDockingOverMe;
        if (want != n->LocalFlags) {
            n->LocalFlags = want;
            n->UpdateMergedFlags();
        }
    }
    const float minW = 160, minH = 90;
    for (const char* w : kPanelNames) {
        ImGuiWindow* win = ImGui::FindWindowByName(w);
        if (!win || win->DockIsActive || win->DockNode || !win->WasActive) continue;
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left) && (g_activeMoving(win))) continue;  // while it's being moved or resized
        ImVec2 pos = win->Pos, size = win->Size;
        bool fix = false;
        if (size.x < minW || size.y < minH) {
            size = ImVec2(std::max(size.x, minW), std::max(size.y, minH));
            fix = true;
        }
        // The area it must stay in: the main window, or with floating panels (a second screen) the
        // monitor it's on (the nearest one when it's off every monitor).
        ImVec2 areaPos = vp->WorkPos, areaSize = vp->WorkSize;
        if (ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable) {
            const ImVec2 c(pos.x + size.x * 0.5f, pos.y + size.y * 0.5f);
            float best = 1e30f;
            for (const ImGuiPlatformMonitor& m : ImGui::GetPlatformIO().Monitors) {
                const float dx = std::max({m.WorkPos.x - c.x, 0.0f, c.x - (m.WorkPos.x + m.WorkSize.x)});
                const float dy = std::max({m.WorkPos.y - c.y, 0.0f, c.y - (m.WorkPos.y + m.WorkSize.y)});
                if (dx * dx + dy * dy < best) {
                    best = dx * dx + dy * dy;
                    areaPos = m.WorkPos;
                    areaSize = m.WorkSize;
                }
            }
        }
        size.x = std::min(size.x, areaSize.x);
        size.y = std::min(size.y, areaSize.y);
        // all of it on screen (so every edge can be grabbed)
        const float x = std::clamp(pos.x, areaPos.x, areaPos.x + areaSize.x - size.x);
        const float y = std::clamp(pos.y, areaPos.y, areaPos.y + areaSize.y - size.y);
        if (x != pos.x || y != pos.y) fix = true;
        if (fix) {
            ImGui::SetWindowPos(win, ImVec2(x, y), ImGuiCond_Always);
            ImGui::SetWindowSize(win, size, ImGuiCond_Always);
        }
    }
}

bool savePng(const std::string& path, int w, int h) {
    std::vector<unsigned char> px((size_t)w * h * 4), flipped((size_t)w * h * 4);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
    for (int y = 0; y < h; ++y) std::memcpy(&flipped[(size_t)y * w * 4], &px[(size_t)(h - 1 - y) * w * 4], (size_t)w * 4);
    return stbi_write_png(path.c_str(), w, h, 4, flipped.data(), w * 4) != 0;
}

std::string findFont(const std::string& exeDir) {
    for (fs::path p : {fs::path(exeDir) / "fonts", fs::path(exeDir) / ".." / "fonts", fs::path(exeDir) / ".." / "Resources" / "fonts",
                       fs::path(STRATA_SOURCE_DIR) / "third_party" / "fonts", fs::path(STRATA_SOURCE_DIR) / "third_party" / "imgui" / "fonts"}) {
        std::error_code ec;
        if (fs::exists(p / "Roboto-Medium.ttf", ec)) return (p / "Roboto-Medium.ttf").string();
    }
    return "";
}

bool envFlag(const char* name) {
    const char* v = std::getenv(name);
    return v && *v && std::string(v) != "0";
}

// GLFW's last complaint (why a window or context couldn't be made), for the messages below.
std::string gGlfwError;
void onGlfwError(int code, const char* what) {
    char m[512];
    std::snprintf(m, sizeof m, "GLFW error 0x%x: %s", code, what ? what : "");
    gGlfwError = m;
    crash::crumb(m);
    std::fprintf(stderr, "%s\n", m);
}

// A problem that stops Welder before its window is up. welder_ui.exe has no console on Windows,
// so stderr alone would leave the user with a window that flashes and vanishes: say it in a box.
void fatal(const std::string& msg) {
    crash::crumb("fatal: " + msg);
    std::fprintf(stderr, "error: %s\n", msg.c_str());
#if defined(_WIN32)
    const int n = MultiByteToWideChar(CP_UTF8, 0, msg.c_str(), -1, nullptr, 0);
    std::wstring w(n > 0 ? n : 1, L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, msg.c_str(), -1, w.data(), n);
    MessageBoxW(nullptr, w.c_str(), L"Welder could not start", MB_OK | MB_ICONERROR | MB_TOPMOST);
#endif
}

const char* kDriverHelp =
    "This usually means the graphics driver is missing or too old. Install the latest driver from "
    "your GPU maker's website (NVIDIA, AMD or Intel); the one Windows Update installs is often older. "
    "Welder needs OpenGL 3.3, which a virtual machine or a Remote Desktop session may not provide.";

}  // namespace

// Files dropped on the window (GLFW calls this during event polling).
std::vector<std::string> gDropped;
void onDrop(GLFWwindow*, int count, const char** paths) {
    for (int i = 0; i < count; ++i) gDropped.push_back(paths[i]);
}

int main(int argc, char** argv) {
    brand::aliasEnv();
    Options opt = parse(argc, argv);
    crash::install((fs::path(configDir()) / "crashes").string(), "Welder");
    if (const char* tc = std::getenv("STRATA_TEST_CRASH"); tc && *tc) {  // checks the crash report
        crash::crumb(std::string("test crash: ") + tc);
        if (std::string(tc) == "throw") std::thread([] { throw std::runtime_error("test exception from a worker thread"); }).join();
        volatile int* p = nullptr;
        *p = 1;
    }
    // Safe start. A marker file is written now and removed once the editor has drawn its first
    // frames (or quits normally). If it is still there, the last start never got that far (a crash or
    // a blank window the user had to close): this one starts the safe way, with no splash, no floating
    // panel windows and the default layout, and says so. --safe-mode / WELDER_SAFE_MODE=1 ask for it.
    const bool interactive = opt.screenshot.empty() && !opt.idScan && !opt.smoke;
    crash::showDialogOnCrash(interactive);
    const fs::path startupMarker = fs::path(configDir()) / "startup.pending";
    bool lastStartFailed = false;
    if (interactive) {
        std::error_code ec;
        lastStartFailed = fs::exists(startupMarker, ec);
        fs::create_directories(startupMarker.parent_path(), ec);
        std::ofstream(startupMarker) << "Welder is starting (this file is removed once the editor is up)\n";
    }
    auto startupDone = [&] {
        std::error_code ec;
        if (interactive) fs::remove(startupMarker, ec);
    };
    const bool safeMode = opt.safeMode || envFlag("WELDER_SAFE_MODE") || lastStartFailed;
    if (safeMode) {
        const char* why = lastStartFailed ? "safe mode: the last start did not finish" : "safe mode: asked for";
        crash::crumb(why);
        std::fprintf(stderr, "%s (no splash, no floating panel windows, default layout)\n", why);
        opt.resetWorkspace = true;
    }

    glfwSetErrorCallback(onGlfwError);
    if (!glfwInit()) {
        fatal("Welder cannot open a window: the window system did not start.\n\n" + gGlfwError);
        startupDone();
        return 1;
    }
    // The splash stays up while plug-ins are found and the file loads (not for scripted screenshots).
    const bool useSplash = opt.screenshot.empty() && !opt.idScan && !safeMode && !envFlag("WELDER_NO_SPLASH") &&
                           !envFlag("STRATA_NO_SPLASH");
    if (useSplash) splash::show();
    registerBuiltinNodes();
    registerOfxPlugins();
    if (!opt.ofxPath.empty()) addOfxSearchPath(opt.ofxPath);
    splash::pump();

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#if defined(__APPLE__)
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif
    if (useSplash) glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);  // shown once loading is done
    // An interactive start without --size reopens the window as it was left (maximized the first time).
    const bool restoreWindow = interactive && !opt.sizeGiven && !safeMode;
    const WindowState winState = restoreWindow ? loadWindowState() : WindowState{};
    if (restoreWindow && winState.have) {
        opt.width = winState.w;
        opt.height = winState.h;
    }
    const bool placeWindow = restoreWindow && winState.have && positionOnScreen(winState.x, winState.y, winState.w);
    if (placeWindow) {
        glfwWindowHint(GLFW_POSITION_X, winState.x);
        glfwWindowHint(GLFW_POSITION_Y, winState.y);
    }
    if (restoreWindow && winState.maximized) glfwWindowHint(GLFW_MAXIMIZED, GLFW_TRUE);
    GLFWwindow* win = glfwCreateWindow(opt.width, opt.height, "Welder", nullptr, nullptr);
    glfwWindowHint(GLFW_MAXIMIZED, GLFW_FALSE);  // hints stay set: the floating panels' windows are not maximized (#260)
    if (!win) {
        splash::close(nullptr, 0);
        fatal(std::string("Welder could not create its OpenGL 3.3 window.\n\n") + kDriverHelp +
              (gGlfwError.empty() ? "" : "\n\nDetails: " + gGlfwError));
        startupDone();  // nothing safe mode would change
        return 1;
    }
    splash::setWindowIcon(win);
    splash::pump();
    tablet::init(win);  // pen pressure for paint strokes
    glfwMakeContextCurrent(win);
    {  // which GPU and driver: in every crash report from here on
        auto str = [](GLenum e) {
            const GLubyte* v = glGetString(e);
            return v ? std::string((const char*)v) : std::string("?");
        };
        crash::crumb("OpenGL " + str(GL_VERSION) + " | " + str(GL_RENDERER) + " | " + str(GL_VENDOR));
    }
    glfwSetDropCallback(win, onDrop);
    glfwSwapInterval(opt.idScan ? 0 : 1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable | ImGuiConfigFlags_NavEnableKeyboard;
    // Panels dragged out of the main window become windows of their own (a second screen). Not for
    // scripted screenshots and tests (one window to capture), nor with WELDER_SINGLE_WINDOW=1.
    // (The GLFW backend turns it off under Wayland, which can't place windows.)
    // (WELDER_TEST_FLOATING: on for a scripted test too.)
    // Under a Wayland session Welder runs through XWayland, where a window can't learn where it is
    // on the desktop (its position always reads 0,0). Floating panels work in desktop coordinates,
    // so there clicks landed in the wrong place and dragged nodes and windows snapped back (issue
    // #9, Ubuntu 22.04). The backend only notices native Wayland, so XWayland is checked here;
    // WELDER_FLOATING_PANELS=1 turns floating panels on anyway.
    bool waylandSession = false;
#if defined(__linux__)
    {
        const char* st = std::getenv("XDG_SESSION_TYPE");
        const char* wd = std::getenv("WAYLAND_DISPLAY");
        waylandSession = (st && std::string(st) == "wayland") || (wd && *wd);
    }
#endif
    const bool floatingWanted = envFlag("WELDER_FLOATING_PANELS") || !waylandSession;
    if ((opt.screenshot.empty() && !opt.idScan && !safeMode && !envFlag("WELDER_SINGLE_WINDOW") && floatingWanted) ||
        envFlag("WELDER_TEST_FLOATING")) {
        io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;
    } else if (waylandSession && !floatingWanted) {
        crash::crumb("Wayland session: panels stay inside the main window (WELDER_FLOATING_PANELS=1 to float them)");
    }
    io.ConfigWindowsMoveFromTitleBarOnly = true;
    static std::string iniPath = (fs::path(configDir()) / "layout.ini").string();
    io.ConfigDragClickToInputText = true;  // a click on a number field types into it; a drag scrubs it (classic)
    io.IniFilename = opt.screenshot.empty() ? iniPath.c_str() : nullptr;  // screenshots use the default layout
    if (opt.resetWorkspace || envFlag("WELDER_RESET_WORKSPACE") || envFlag("STRATA_RESET_WORKSPACE")) {
        std::error_code ec;
        fs::rename(iniPath, iniPath + ".bak", ec);  // kept beside it, just in case
    }
    App app;
    app.exeDir = fs::path(absolutePath(argv[0])).parent_path().string();
#if defined(__APPLE__)
    setenv("PYTHONDONTWRITEBYTECODE", "1", 0);  // Python helpers run from inside the signed app: write nothing there
#endif
    // settings (the disk cache size); screenshots run without a disk cache
    app.settingsPath = (fs::path(configDir()) / "settings.json").string();
    if (opt.screenshot.empty()) app.loadSettings();
    // STRATA_TEST_PIPE_CHANNELS=1: Preferences > Channels on pipes on (settings are not read for screenshots)
    if (const char* pc = std::getenv("STRATA_TEST_PIPE_CHANNELS"); pc && *pc == '1') app.pipeChannels = true;
    // STRATA_TEST_CLOSED_PANELS=Properties,Scopes: those panels closed, as from their tab's menu (#105, screenshots)
    if (const char* cp = std::getenv("STRATA_TEST_CLOSED_PANELS"); cp && *cp) {
        std::stringstream ss(cp);
        for (std::string n; std::getline(ss, n, ',');)
            if (!n.empty()) app.closedPanels.push_back(n);
    }
    // the user's keyboard shortcuts (Help > Keyboard Shortcuts; tests: STRATA_TEST_KEYMAP=1 reads them too)
    if (opt.screenshot.empty() || std::getenv("STRATA_TEST_KEYMAP")) keymap::load();
    if (const char* u = std::getenv("STRATA_TEST_UP3D"); u && *u) app.up3d = u;  // screenshots: the 3D viewer's up axis
    if (const char* dc = std::getenv("STRATA_TEST_DISKCACHE"); dc && *dc && !opt.screenshot.empty()) {  // tests: a disk cache there
        app.setCacheDir(dc);
        app.setDiskCacheGB(1);
        app.diskCacheMinMs = 0;  // every frame goes to disk
    }
    ml::setAppDir(app.exeDir);
    // dev mode: this install, and the dev build on it (if any)
    app.devRoot = devmode::installRoot(app.exeDir);
    if (!app.devRoot.empty() && opt.screenshot.empty()) {
        devmode::cleanup(app.devRoot);  // what the last swap couldn't remove while it was in use
        const devmode::Installed dev = devmode::loadInstalled(app.devRoot);
        if (dev.active()) app.devLabel = dev.label();
    }
    if (const char* d = std::getenv("STRATA_TEST_DEVMODE_DIR"); d && *d) {  // tests: GitHub's answers from files
        devmode::Fetcher::setOfflineDir(d);
        if (const char* f = std::getenv("STRATA_TEST_DEVMODE_FIND"); f && *f && !app.devRoot.empty())
        {
            app.devFetcher.start(devmode::parseSource(f), app.devRoot, STRATA_VERSION);
            for (int i = 0; i < 1200 && app.devFetcher.state() == devmode::Fetcher::State::Busy; ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(50));  // (a screenshot shows the result)
        }
    }
    std::string font = findFont(app.exeDir);
    // UI scale. Windows / Linux report a HiDPI display through the content scale (window units are
    // pixels there), so text and spacing are scaled up by it. macOS works in points: a Retina
    // window is already the right size and the backend draws it at full pixel density (fonts are
    // rasterized for the framebuffer scale), so scaling by the content scale again made the whole
    // UI twice as big (issue #17). Preferences > Appearance > UI scale overrides either.
    float scale = 1.0f;
    {
        float xs = 1, ys = 1;
        glfwGetWindowContentScale(win, &xs, &ys);
#if !defined(__APPLE__)
        scale = std::max(1.0f, xs);
#endif
        if (app.uiScaleSetting > 0) scale = std::clamp(app.uiScaleSetting, 0.5f, 3.0f);
        else if (const char* e = std::getenv("WELDER_UI_SCALE"); e && std::atof(e) > 0) scale = std::clamp((float)std::atof(e), 0.5f, 3.0f);
    }
    // Roboto: Regular for labels and menus (the default font), Medium for values, names and
    // headers, a small Medium for the uppercase section headers
    if (!font.empty()) {
        const std::string regular = (fs::path(font).parent_path() / "Roboto-Regular.ttf").string();
        const bool haveRegular = fs::exists(regular);
        ImFontConfig cfg;
        cfg.OversampleH = 2;
        theme().regular = io.Fonts->AddFontFromFileTTF(haveRegular ? regular.c_str() : font.c_str(), 14.5f * scale, &cfg);
        theme().medium = io.Fonts->AddFontFromFileTTF(font.c_str(), 14.5f * scale, &cfg);
        theme().small = io.Fonts->AddFontFromFileTTF(font.c_str(), 11.5f * scale, &cfg);
    }
    {  // the pixel font some themes use (Hacker, Retro Desktop, Workstation): ImGui's own ProggyClean
        ImFontConfig px;
        px.SizePixels = std::round(13.0f * scale);
        px.PixelSnapH = true;
        theme().pixel = io.Fonts->AddFontDefaultBitmap(&px);
        if (!theme().regular) io.FontDefault = nullptr;  // (no Roboto: the first font stays the default)
    }
    theme().uiScale = scale;
    applyTheme(app.themeName);

    ImGui_ImplGlfw_InitForOpenGL(win, true);
    ImGui_ImplOpenGL3_Init("#version 330");
    if (!viewerGLInit()) std::fprintf(stderr, "warning: OpenGL 2.0 shader functions missing; viewer display transform disabled\n");
    // Finished renders wake the event loop immediately (it sleeps while idle).
    app.onResult = [] { glfwPostEmptyEvent(); };

    splash::pump();
    UiState ui;
    if (opt.screenshot.empty()) ui.lastCrash = crash::takePreviousReport();
    if (envFlag("STRATA_TEST_PERF")) {  // screenshots: the Performance panel open
        ui.showPerf = true;
        app.setProfiling(true);
    }

    // Open a file from the command line.
    if (!opt.file.empty()) {
        std::string err;
        const std::string fe = fs::path(opt.file).extension().string();
        bool ok = (fe == ".nk" || fe == ".nkind" || fe == ".nknc") ? app.importNk(opt.file, &err) : app.open(opt.file, &err);
        if (!ok) app.message("error: " + err);
    }
    app.applyEdits();
    if (opt.file.empty() && opt.screenshot.empty() && !opt.smoke) app.checkAutosave();  // an untitled comp left by a crash
    if (opt.smoke) smoke::start(opt.smokeItems);
    if (!opt.callbacksScript.empty()) ui::ScriptRunner::callbacks().restart(app, opt.callbacksScript);
    else if (interactive && !opt.smoke && opt.runScript.empty()) ui::ScriptRunner::callbacks().runStartup(app);  // <config>/init.py
    if ((opt.screenshot.empty() && !opt.smoke) || std::getenv("WELDER_MCP_PORT"))
        ui::McpService::instance().apply(app);  // (if Preferences turned it on)
    bool scriptStarted = false;  // --run-script
    ui.updateAutoCheck = interactive && !opt.smoke;  // (Shell.cpp: at most every 12 hours, if allowed)
    if (const char* tr = std::getenv("STRATA_TEST_RECOVERY"); tr && *tr && !opt.screenshot.empty())  // screenshots: the offer
        app.recovery = {tr, app.compPath, 7};
    if (opt.frame >= 0) app.frame = opt.frame;
    if (!opt.view.empty()) {  // through the viewer's pipe 1
        app.viewPipe(1, opt.view);
        app.applyEdits();
    }
    if (!opt.level.empty()) ui.graph.level = opt.level;  // the node graph inside this group
    if (!opt.select.empty()) app.selection = {opt.select};
    if (!opt.props.empty()) {
        std::stringstream ss(opt.props);
        std::string p;
        std::vector<std::string> list;
        while (std::getline(ss, p, ',')) list.push_back(p);
        for (auto it = list.rbegin(); it != list.rend(); ++it) app.openPanel(*it);
    }
    if (useSplash) {
        splash::close(win);
        glfwShowWindow(win);
        glfwFocusWindow(win);
    }
    ui.graph.needsFrame = true;
    app.requestView();
    const double editorShownAt = glfwGetTime();
    bool startupMarked = false;
    if (safeMode && interactive)
        app.message(lastStartFailed
                        ? "Welder didn't finish starting last time, so it started in safe mode: no splash screen, no "
                          "floating panel windows, and the default layout (the old one is kept as layout.ini.bak). "
                          "If this keeps happening, please report it at github.com/weldereffects/welder/issues"
                        : "Safe mode: no splash screen, no floating panel windows, the default layout");

    bool layoutBuilt = false, confirmQuit = false, focusGraph = true;
    const bool profileUi = std::getenv("STRATA_UI_PROFILE") != nullptr;
    double profT0 = 0, profMax = 0, profSum = 0, profBuildMax = 0;
    int profFrames = 0, profResults = 0;
    uint64_t profLastSerial = 0;
    int frameCount = 0, settled = 0;
    bool scanning = false;
    int scanIdx = 0, scanResult = 0;
    std::vector<ImGuiID> conflicts;
    std::string lastTitle;
    // a window that stops answering for 8 s leaves a freeze report (every thread's stack) next to the
    // crash reports (core/Watchdog.h); STRATA_WATCHDOG_SECONDS changes the time, 0 turns it off
    watchdog::start(crash::dir(), 8.0);
    while (true) {
        watchdog::beat();
        if (glfwWindowShouldClose(win) || ui.requestQuit) {
            ui.requestQuit = false;
            if (app.dirty && opt.screenshot.empty()) {
                glfwSetWindowShouldClose(win, GLFW_FALSE);
                confirmQuit = true;
            } else {
                break;
            }
        }
        // Sleep until input or a finished render (which posts an event); poll only
        // when something must advance every frame.
        // Keys pressed faster than frames are trickled in one per frame by ImGui; keep
        // polling while any are queued so a burst of hotkeys is never held back.
        if (app.playing || app.editsPending() || ui::ScriptRunner::instance().running() || ui::ScriptRunner::callbacks().needsFrames() || ui::McpService::instance().busy() || ui.graph.autoPanning || !opt.screenshot.empty() || smoke::active() || GImGui->InputEventsQueue.Size > 0)
            glfwPollEvents();
        else glfwWaitEventsTimeout(app.rendering() ? 0.05 : 0.5);
        strata::memory::check();  // (a few times a second at most) the caches within the RAM budget, even while idle
        watchdog::beat();  // (waiting for events is not a freeze)
        const auto frameWorkStart = std::chrono::steady_clock::now();  // (WELDER_DEBUG_FRAMES)
        // the parts of this frame (the Performance panel and --smoke say which part a slow frame spent its time in)
        auto lastMark = frameWorkStart;
        ui.curParts.clear();
        auto mark = [&](const std::string& part) {
            const auto t = std::chrono::steady_clock::now();
            const float ms = std::chrono::duration<float, std::milli>(t - lastMark).count();
            lastMark = t;
            if (ms >= 0.5f) ui.curParts.push_back({part, ms});
        };
        auto frameStart = std::chrono::steady_clock::now();

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        if (scanning) {  // the sweep: each position is held 3 frames (ImGui reports a conflict two frames on)
            const int cols = std::max(1, opt.width / opt.idScan), pos = scanIdx / 3;
            ImGui::GetIO().AddMousePosEvent((float)((pos % cols) * opt.idScan + opt.idScan / 2),
                                            (float)((pos / cols) * opt.idScan + opt.idScan / 2));
        }
        if (!ui.pendingTheme.empty()) {  // Preferences > Theme
            applyTheme(ui.pendingTheme);
            ui.pendingTheme.clear();
            ui.pendingLook = false;
        }
        if (ui.pendingLook) {  // Preferences > Colours
            applyLook();
            ui.pendingLook = false;
        }
        if (ui.loadWorkspace) {  // Workspace > a saved workspace (Shift+F1-F6): its layout, between frames (#103)
            const int slot = ui.loadWorkspace;
            ui.loadWorkspace = 0;
            const std::string ini = workspaceLayout(slot);
            if (!ini.empty()) {
                ui.maximized.clear();
                resetTimelineHeight();  // (the workspace's own timeline height, once its nodes are laid out)
                ImGui::LoadIniSettingsFromMemory(ini.data(), ini.size());
                ImGui::MarkIniSettingsDirty();
                focusGraph = true;
                app.message("workspace: " + workspaceName(slot));
            } else if (slot == 1) {
                ui.resetWorkspace = true;  // Compositing, never saved over: the default layout
            } else {
                app.message("nothing saved as workspace " + std::to_string(slot) + " yet: Workspace > Save Workspace...");
            }
        }
        ImGui::NewFrame();
        if (scanning && GImGui->DebugDrawIdConflictsId != 0) {
            ImGuiID id = GImGui->DebugDrawIdConflictsId;
            if (std::find(conflicts.begin(), conflicts.end(), id) == conflicts.end()) {
                conflicts.push_back(id);
                ImVec2 m = ImGui::GetIO().MousePos;
                ImGuiWindow* hw = GImGui->HoveredWindow;
                std::printf("ID conflict 0x%08x at (%.0f, %.0f) in window '%s'\n", id, m.x, m.y, hw ? hw->Name : "?");
                std::fflush(stdout);
            }
        }
        ui.hoverNext.clear();

        ImGuiID dock = ImGui::GetID("MainDock");
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        if (!layoutBuilt) {
            if (!ImGui::DockBuilderGetNode(dock) || !opt.screenshot.empty() || ImGui::DockBuilderGetNode(dock)->IsEmpty())
                buildLayout(dock, ImVec2(vp->WorkSize.x, vp->WorkSize.y));
            layoutBuilt = true;
        }
        if (ui.resetWorkspace) {  // Workspace > Reset Workspace: every panel back in its default place and size
            ui.resetWorkspace = false;
            ui.maximized.clear();
            resetTimelineHeight();
            resetLayout(dock, ImVec2(vp->WorkSize.x, vp->WorkSize.y));
            ImGui::MarkIniSettingsDirty();
            focusGraph = true;
            app.message("workspace reset to the default layout");
        }
        keepDockResizable();
        guardLayout();
        // While a panel is maximized the dockspace is only kept alive (not drawn): the
        // docked panels keep their places and come back untouched on restore.
        lockTimelineHeight();  // only the viewer and node graph resize; the timeline keeps its height
        // (#165) a panel maximized on another monitor's window leaves the main window's layout as it is
        static bool maxInMain = true;
        ImGui::DockSpaceOverViewport(dock, vp, ui.maximized.empty() || !maxInMain ? 0 : ImGuiDockNodeFlags_KeepAliveOnly);
        mark("frame setup");
        if (!ui.cinema) drawMenuBar(app, ui);
        mark("menu bar");
        {
            struct PanelFn { const char* name; void (*fn)(App&, UiState&); };
            static const PanelFn kPanels[] = {{"Nodes", drawToolbar},       {"Viewer", drawViewer},
                                              {"Timeline", drawTimeline},   {"Node Graph", drawNodeGraph},
                                              {"Properties", drawProperties}, {"Messages", drawMessages},
                                              {"Curve Editor", drawCurveEditor}, {"Dope Sheet", drawDopeSheet},
                                              {"Scopes", drawScopesPanel}};
            static std::string lastMax;
            static std::vector<std::string> shownTabs;  // the tab each dock area showed before maximizing
            static std::string focusedPanel;            // and the panel that had keyboard focus
            static std::string restored;
            static int reselect = 0;
            // Panels on other monitors (torn off into windows of their own) stay as they are while a
            // panel is maximized: a maximized viewer on the left screen kept the node graph on the right
            // one (#165). A panel maximized out there fills its own window's area, not the main one.
            static std::set<std::string> elsewhere;  // panels in other OS windows than the maximized one
            static ImVec2 maxPos, maxSize;           // where a panel maximized outside the main window goes
            const bool justMaximized = lastMax != ui.maximized;
            if (justMaximized && !ui.maximized.empty() && lastMax.empty()) {
                elsewhere.clear();
                ImGuiWindow* mw = ImGui::FindWindowByName(ui.maximized.c_str());
                const ImGuiViewport* host = mw && mw->Viewport && mw->WasActive ? mw->Viewport : vp;
                maxInMain = host == vp || ui.cinema;
                if (maxInMain) host = vp;
                maxPos = host->WorkPos;
                maxSize = host->WorkSize;
                for (const char* n : kPanelNames)
                    if (ImGuiWindow* w = ImGui::FindWindowByName(n); w && w->WasActive && w->Viewport && w->Viewport != host)
                        elsewhere.insert(n);
                shownTabs.clear();
                for (const char* n : kPanelNames)
                    if (ImGuiWindow* w = ImGui::FindWindowByName(n); w && w->DockNode && w->DockNode->TabBar &&
                                                                     w->DockNode->TabBar->SelectedTabId == w->TabId)
                        shownTabs.push_back(n);
                ImGuiWindow* nav = GImGui->NavWindow ? GImGui->NavWindow->RootWindow : nullptr;
                focusedPanel = nav ? nav->Name : "";
            }
            if (justMaximized && ui.maximized.empty() && !lastMax.empty()) {
                restored = lastMax;
                reselect = 2;  // once the hidden panels are back in their dock areas: their tabs and focus as they were
            }
            if (ui.maximized.empty()) {
                elsewhere.clear();
                maxInMain = true;
            }
            lastMax = ui.maximized;
            // the area the maximized panel fills: the main window's, or (maximized out on another
            // monitor) the window it was in when it was maximized
            const ImVec2 areaPos = maxInMain ? vp->WorkPos : maxPos, areaSize = maxInMain ? vp->WorkSize : maxSize;
            // a maximized viewer keeps the timeline under it (when the timeline was beside it)
            const bool viewerMax = ui.maximized == "Viewer" && !ui.cinema && !elsewhere.count("Timeline");  // (cinema: no timeline)
            const float tlH = viewerMax ? std::min(timelineHeight() + ImGui::GetFrameHeight(), areaSize.y * 0.5f) : 0.0f;  // (+ its title bar)
            for (auto& p : kPanels) {
                const bool timelineUnder = viewerMax && std::string(p.name) == "Timeline";
                const bool keep = elsewhere.count(p.name) > 0;  // on another monitor: drawn as usual
                if (!ui.maximized.empty() && ui.maximized != p.name && !timelineUnder && !keep) continue;
                if (app.panelClosed(p.name) && std::string(p.name) != "Properties") continue;  // (#105; the bin still draws its floats)
                if (timelineUnder) {
                    ImGui::SetNextWindowPos(ImVec2(areaPos.x, areaPos.y + areaSize.y - tlH), ImGuiCond_Always);
                    ImGui::SetNextWindowSize(ImVec2(areaSize.x, tlH), ImGuiCond_Always);
                } else if (!ui.maximized.empty() && ui.maximized == p.name) {
                    ImGui::SetNextWindowPos(areaPos, ImGuiCond_Always);
                    ImGui::SetNextWindowSize(ImVec2(areaSize.x, areaSize.y - tlH), ImGuiCond_Always);
                    if (justMaximized) ImGui::SetNextWindowFocus();
                }
                p.fn(app, ui);
                mark(p.name);
            }
            panelTabMenu(app, ui);
            if (reselect > 0) {
                // Panels coming back each take focus as they reappear, so the last one drawn
                // (the Dope Sheet) would win its dock area: focus the ones that were showing
                // instead, then the panel that had focus (or the restored one).
                --reselect;
                for (const std::string& n : shownTabs) ImGui::SetWindowFocus(n.c_str());
                const std::string& f = std::find(std::begin(kPanelNames), std::end(kPanelNames), focusedPanel) != std::end(kPanelNames)
                                           ? focusedPanel : restored;
                if (!f.empty()) ImGui::SetWindowFocus(f.c_str());
            }
        }
        if (focusGraph && frameCount > 0) {
            ImGui::SetWindowFocus("Node Graph");  // Node Graph is the active tab and has keyboard focus
            focusGraph = false;
        }
        // STRATA_TEST_BROWSER=<folder>[|<row to select>]: open the Read browser there (screenshots)
        if (static bool once = false; !once && frameCount == 3) {
            once = true;
            if (const char* tb = std::getenv("STRATA_TEST_BROWSER"); tb && *tb) {
                std::string v = tb, sel;
                if (auto bar = v.find('|'); bar != std::string::npos) {
                    sel = v.substr(bar + 1);
                    v = v.substr(0, bar);
                }
                createNode(app, ui, "Read", json::object(), false);
                ui.fileDialog.dir = v;
                if (!sel.empty()) testSelectInBrowser(sel);
            }
            if (const char* tp = std::getenv("STRATA_TEST_PREFS"); tp && *tp) ui.showPrefs = true;
            // STRATA_TEST_UPDATE=<version>: the "Update available" banner and dialog for that version (screenshots)
            if (const char* tu = std::getenv("STRATA_TEST_UPDATE"); tu && *tu) {
                app.updateFound = {tu, std::string("Welder ") + tu, update::kReleasesPage,
                                   "## What's new\n- One download for Windows: Python and the RIFE networks are in the zip\n"
                                   "- Welder says when a newer version is out (Help > Check for Updates)",
                                   "2026-11-21T10:00:00Z"};
                ui.showUpdate = true;
            }
            // STRATA_TEST_RECENT=<dir>: save 12 scripts there, reopen one, and check File > Open Recent's list
            // (10 kept, most recent first, no repeats, kept in the settings); also the Alt+Shift+N pick
            if (const char* td = std::getenv("STRATA_TEST_RECENT"); td && *td) {
                const fs::path d(td);
                fs::create_directories(d);
                app.settingsPath = (d / "settings.json").string();
                app.clearRecent();
                std::string err;
                for (int i = 1; i <= 12; ++i) app.save((d / ("shot" + std::to_string(i) + ".weld")).string(), &err);
                app.open((d / "shot5.weld").string(), &err);
                std::string list;
                for (auto& r : app.recentFiles) list += fs::path(r).stem().string() + " ";
                app.recentFiles.clear();
                app.loadSettings();
                std::string again;
                for (auto& r : app.recentFiles) again += fs::path(r).stem().string() + " ";
                std::fprintf(stderr, "RECENTTEST list: %s| after reload: %s| count %zu\n", list.c_str(), again.c_str(), app.recentFiles.size());
                ui.dropOpenComp = app.recentFiles.size() > 2 ? app.recentFiles[2] : "";  // as Alt+Shift+3 does
            }
            // STRATA_TEST_OPEN=<file>: Read from the browser's Open while a render holds the comp
            // (the edit is deferred), then report what's viewed.
            if (const char* to = std::getenv("STRATA_TEST_OPEN"); to && *to) {
                std::thread([&app] {
                    std::shared_lock<std::shared_timed_mutex> l(app.compM);
                    std::this_thread::sleep_for(std::chrono::milliseconds(400));
                }).detach();
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                createNode(app, ui, "Read", json::object(), false);
                if (ui.fileDialog.onOk) ui.fileDialog.onOk(to);
                ui.fileDialog.open = false;
                app.applyEdits();  // still held: stays queued
                std::fprintf(stderr, "OPENTEST queued, viewed now '%s'\n", app.viewed.c_str());
            }
            if (const char* tr = std::getenv("STRATA_TEST_RENDER"); tr && *tr) {  // "first-last": render the Writes as the menu does
                RenderRequest rq;
                parseFrameList(tr, rq.frames);
                rq.frameServer = std::getenv("STRATA_TEST_FRAMESERVER") != nullptr;
                app.renderWrites(rq);
            }
            if (const char* td = std::getenv("STRATA_TEST_RENDERDLG"); td && *td) {
                openRenderDialog(app, ui, false);
            }
        }
        if (!gDropped.empty()) {  // after the panels drew, so the graph's place on screen is known
            std::vector<std::string> paths;
            paths.swap(gDropped);
            graphDropFiles(app, ui, paths, ImGui::GetIO().MousePos);
        }
        if (const char* td = std::getenv("STRATA_TEST_DROP"); td && *td && frameCount == 6) {  // screenshots / tests
            std::vector<std::string> paths;
            std::string v = td;
            for (size_t a = 0; a <= v.size();) {
                size_t b = v.find('|', a);
                if (b == std::string::npos) b = v.size();
                if (b > a) paths.push_back(v.substr(a, b - a));
                a = b + 1;
            }
            ImVec2 c(ui.graph.canvasOrigin.x + ui.graph.canvasSize.x * 0.3f, ui.graph.canvasOrigin.y + ui.graph.canvasSize.y * 0.3f);
            graphDropFiles(app, ui, paths, c);
        }
        const bool pipeTest = graphTestPipe(app, ui, frameCount);
        // STRATA_TEST_STABILIZE=<node>: run its analysis, screenshot when it's in
        bool stabTest = false;
        if (const char* ts = std::getenv("STRATA_TEST_STABILIZE"); ts && *ts && !opt.screenshot.empty()) {
            static bool started = false;
            if (!started && frameCount == 5) {
                started = true;
                app.startStabilizing(ts);
            }
            const json* m = app.node(ts) && app.node(ts)->params.has("motion") ? &app.node(ts)->params.data["motion"] : nullptr;
            stabTest = frameCount < 6 || app.trackStatus().running || !m;
            if (frameCount > 3000) stabTest = false;
        }
        // STRATA_TEST_GPUBENCH=<0|1|2>: run the GPU benchmark (Viewer > Performance), screenshot when it's done
        bool benchTest = false;
        if (const char* tb = std::getenv("STRATA_TEST_GPUBENCH"); tb && *tb && !opt.screenshot.empty()) {
            if (frameCount == 5) startGpuBench(std::atoi(tb));
            benchTest = frameCount < 8 || (gpuBenchRunning() && frameCount < 100000);
        }
        // STRATA_TEST_ALTKEY=<knob>: Alt+click the knob's value box (properties panel), then print the knob
        bool altTest = false;
        if (const char* tk = std::getenv("STRATA_TEST_ALTKEY"); tk && *tk && !opt.screenshot.empty()) {

            ImGuiIO& tio = ImGui::GetIO();
            altTest = frameCount < 40;
            if (frameCount == 20 && gTestKnobPos.x >= 0) {
                tio.AddMousePosEvent(gTestKnobPos.x, gTestKnobPos.y);
                tio.AddKeyEvent(ImGuiMod_Alt, true);
                tio.AddKeyEvent(ImGuiKey_LeftAlt, true);
            } else if (frameCount == 22) tio.AddMouseButtonEvent(0, true);
            else if (frameCount == 24) tio.AddMouseButtonEvent(0, false);
            else if (frameCount == 26) {
                tio.AddKeyEvent(ImGuiMod_Alt, false);
                tio.AddKeyEvent(ImGuiKey_LeftAlt, false);
            } else if (frameCount == 36) {
                for (auto& n : app.comp->nodes)
                    if (n->type == "Transform") std::printf("ALTKEY %s.%s = %s (frame %g, box at %.0f,%.0f)\n", n->name.c_str(), tk,
                                                       n->params.data[tk].dump().c_str(), app.frame, gTestKnobPos.x, gTestKnobPos.y);
            }
        }
        // STRATA_TEST_VIEWERCLICK=<knob>: the viewer tools follow the panel being worked in. With panels
        // open for a Transform and, opened after it, other nodes (one with viewer handles, say a Crop),
        // and a colour picker left armed on another node (STRATA_TEST_VIEWERCLICK_PICK=<node>.<knob>):
        // click the Transform's <knob> value box (it turns into a text field), type 15, then, without
        // pressing Enter, drag the Transform's centre handle in the viewer. The typed value must stick,
        // the picker must be put down and the drag must move the Transform. (Before: the last opened
        // panel's node kept the viewer, and the armed picker took the drag.)
        bool vclickTest = false;
        if (const char* tk = std::getenv("STRATA_TEST_VIEWERCLICK"); tk && *tk && !opt.screenshot.empty()) {
            ImGuiIO& tio = ImGui::GetIO();
            vclickTest = frameCount < 60;
            static ImVec2 c0(-1, -1);
            if (const char* tp = std::getenv("STRATA_TEST_VIEWERCLICK_PICK"); tp && frameCount == 15) {
                const std::string nk = tp;
                const size_t dot = nk.find('.');
                ui.picker.active = true;
                ui.picker.node = nk.substr(0, dot);
                ui.picker.knob = dot == std::string::npos ? "" : nk.substr(dot + 1);
                ui.picker.mode = "color";
                ui.picker.comps = 4;
                ui.picker.fromInput = false;
                ui.picker.dragging = false;
            }
            if (frameCount == 20 && gTestKnobPos.x >= 0) tio.AddMousePosEvent(gTestKnobPos.x, gTestKnobPos.y);
            else if (frameCount == 22) tio.AddMouseButtonEvent(0, true);
            else if (frameCount == 24) tio.AddMouseButtonEvent(0, false);
            else if (frameCount == 26) {
                tio.AddInputCharacter('1');
                tio.AddInputCharacter('5');
            } else if (frameCount == 30) {
                Node* tn = activeToolNode(app);
                std::printf("VIEWERCLICK before the viewer click: typing %d, picker %s, viewer tool %s\n", (int)typingInText(),
                            ui.picker.active ? ui.picker.node.c_str() : "off", tn ? tn->name.c_str() : "none");
                c0 = gTestXformCentre;
                tio.AddMousePosEvent(c0.x, c0.y);
            } else if (frameCount == 32) tio.AddMouseButtonEvent(0, true);
            else if (frameCount > 32 && frameCount <= 40) tio.AddMousePosEvent(c0.x + (frameCount - 32) * 5.0f, c0.y);
            else if (frameCount == 42) tio.AddMouseButtonEvent(0, false);
            else if (frameCount == 50)
                for (auto& n : app.comp->nodes)
                    if (n->type == "Transform")
                        std::printf("VIEWERCLICK %s %s = %s translate = %s (typing: %d, picker: %s)\n", n->name.c_str(), tk,
                                    n->params.data[tk].dump().c_str(), n->params.data.value("translate", json()).dump().c_str(),
                                    (int)typingInText(), ui.picker.active ? ui.picker.node.c_str() : "off");
        }
        // STRATA_TEST_DEEPHOVER=<x>,<y>: rest the cursor on that pixel of the viewed (deep) node and
        // print the samples the viewer lists for it; the screenshot shows the list.
        bool deepHoverTest = false;
        if (const char* th = std::getenv("STRATA_TEST_DEEPHOVER"); th && *th && !opt.screenshot.empty()) {
            static int phase = 0, wait = 0;
            deepHoverTest = phase < 2 && frameCount < 600;
            if (phase == 0 && frameCount > 20 && !app.rendering() && gTestDeepHover.x >= 0) {
                ImGui::GetIO().AddMousePosEvent(gTestDeepHover.x, gTestDeepHover.y);
                if (ui.viewer.deepAsked && ++wait > 5) {
                    const DeepPtr& d = ui.viewer.deepAt;
                    const int n = d ? d->count(ui.viewer.deepX, ui.viewer.deepY) : -1;
                    std::printf("DEEPHOVER %d,%d: %d samples", ui.viewer.deepX, ui.viewer.deepY, n);
                    for (int k = 0; k < n; ++k) std::printf(" z=%g", d->sample(ui.viewer.deepX, ui.viewer.deepY)[k * d->nch() + d->zi]);
                    std::printf("\n");
                    std::fflush(stdout);
                    phase = 1;
                }
            } else if (phase == 1 && ++wait > 12) phase = 2;  // (a few frames for the tooltip in the screenshot)
        }
        // STRATA_TEST_VIEWERDRAG=<seconds>: drag the open Transform's centre handle steadily for that long
        // (a step every 16 ms, as a hand would), then let go; print how often the viewer got a new
        // image while dragging, at what scale, how stale each was, and how long the final one took.
        bool vdragTest = false;
        if (const char* td = std::getenv("STRATA_TEST_VIEWERDRAG"); td && *td && !opt.screenshot.empty()) {
            ImGuiIO& tio = ImGui::GetIO();
            static int phase = 0;  // 0 settle, 1 dragging, 2 released, 3 done
            static double t0 = 0, tUp = 0, lastMove = 0;
            static ImVec2 c0(-1, -1);
            static uint64_t lastSerial = 0;
            static int results = 0, fine = 0, steps = 0, frames = 0;
            static double lastResultT = 0, gapMax = 0, uiMax = 0, prevT = 0, minScale = 1;
            const double secs = std::max(0.5, std::atof(td)), now = glfwGetTime();
            vdragTest = phase < 3;
            ViewResult r = app.result();
            if (phase == 0 && frameCount > 20 && !app.rendering() && gTestXformCentre.x >= 0) {
                c0 = gTestXformCentre;
                tio.AddMousePosEvent(c0.x, c0.y);
                tio.AddMouseButtonEvent(0, true);
                phase = 1;
                t0 = lastMove = lastResultT = prevT = now;
                lastSerial = r.serial;
            } else if (phase == 1) {
                ++frames;
                uiMax = std::max(uiMax, now - prevT);
                if (now - lastMove >= 0.016) {
                    const float k = (float)((now - t0) / secs);
                    tio.AddMousePosEvent(c0.x + 160 * std::sin(k * 6.2832f), c0.y + 60 * std::sin(k * 12.566f));
                    lastMove = now;
                    ++steps;
                }
                if (now - t0 >= secs) {
                    tio.AddMouseButtonEvent(0, false);
                    phase = 2;
                    tUp = now;
                }
            } else if (phase == 2 && !app.rendering() && !app.editsPending() && now - tUp > 0.1) {
                std::printf("VIEWERDRAG %.1f s drag: %d steps, %d UI frames (longest %.0f ms), %d new images (%.1f / s, %d at full "
                            "viewer scale 1/%.0f, coarsest 1/%.0f), longest wait for a new image %.0f ms, last render %.0f ms, settled %.0f ms after "
                            "release\n",
                            secs, steps, frames, uiMax * 1000, results, results / secs, fine, 1 / app.viewScale(), 1 / minScale, gapMax * 1000,
                            app.lastRenderMs(),
                            (lastResultT - tUp) * 1000);
                std::fflush(stdout);
                phase = 3;
            }
            if (phase >= 1 && phase < 3 && r.serial != lastSerial) {
                lastSerial = r.serial;
                if (phase == 1) {
                    ++results;
                    gapMax = std::max(gapMax, now - lastResultT);
                    if (r.scale >= app.viewScale()) ++fine;
                    minScale = std::min(minScale, r.scale);
                }
                lastResultT = now;
            }
            prevT = now;
        }
        // STRATA_TEST_SCENE3D=<Scene3D node>: in the 3D viewer through its camera, box-select every point
        // with the Points tool, drag a card in the middle with the Card tool, print the cards
        // (STRATA_TEST_SCENE3D_QUAD: then show the quad view)
        bool sc3Test = false;
        if (const char* ts = std::getenv("STRATA_TEST_SCENE3D"); ts && *ts && !opt.screenshot.empty()) {
            ImGuiIO& tio = ImGui::GetIO();
            sc3Test = frameCount < 75;
            const ImVec2 o = gTest3DOrigin, sz = gTest3DSize;
            auto at = [&](float fx, float fy) { tio.AddMousePosEvent(o.x + sz.x * fx, o.y + sz.y * fy); };
            // STRATA_TEST_SCENE3D_PTS / _CARD = "x0,y0,x1,y1": the points box and the card drag (fractions
            // of the view); _CARD "click" clicks instead of dragging; _VIEW: the view (default: the scene's camera)
            auto box = [](const char* env, std::array<float, 4> def) {
                if (const char* e = std::getenv(env)) std::sscanf(e, "%f,%f,%f,%f", &def[0], &def[1], &def[2], &def[3]);
                return def;
            };
            const auto pb = box("STRATA_TEST_SCENE3D_PTS", {0.03f, 0.08f, 0.97f, 0.98f});
            auto cb = box("STRATA_TEST_SCENE3D_CARD", {0.38f, 0.38f, 0.62f, 0.62f});
            if (const char* e = std::getenv("STRATA_TEST_SCENE3D_CARD"); e && std::string(e) == "click") cb = {0.5f, 0.5f, 0.5f, 0.5f};
            if (frameCount == 8) {
                app.selection = {ts};
                app.openPanel(ts);
                ui.v3d.on = true;
                ui.v3d.force2D = false;
                const char* tv = std::getenv("STRATA_TEST_SCENE3D_VIEW");
                ui.v3d.view = tv && *tv ? tv : ts;
                ui.v3d.tool = View3DState::Tool::Points;
            } else if (frameCount == 16) at(pb[0], pb[1]);
            else if (frameCount == 18) tio.AddMouseButtonEvent(0, true);
            else if (frameCount > 18 && frameCount <= 26) at(pb[0] + (pb[2] - pb[0]) * (frameCount - 18) / 8, pb[1] + (pb[3] - pb[1]) * (frameCount - 18) / 8);
            else if (frameCount == 28) tio.AddMouseButtonEvent(0, false);
            else if (frameCount == 31 && std::getenv("STRATA_TEST_SCENE3D_KEYS")) tio.AddKeyEvent(ImGuiKey_C, true);
            else if (frameCount == 32 && std::getenv("STRATA_TEST_SCENE3D_KEYS")) tio.AddKeyEvent(ImGuiKey_C, false);
            else if (frameCount == 32) ui.v3d.tool = View3DState::Tool::Card;
            else if (frameCount == 34) at(cb[0], cb[1]);
            else if (frameCount == 36) tio.AddMouseButtonEvent(0, true);
            else if (frameCount > 36 && frameCount <= 44) at(cb[0] + (cb[2] - cb[0]) * (frameCount - 36) / 8, cb[1] + (cb[3] - cb[1]) * (frameCount - 36) / 8);
            else if (frameCount == 46) tio.AddMouseButtonEvent(0, false);
            else if (frameCount == 56) {
                if (Node* n = app.node(ts)) {
                    std::printf("SCENE3D points selected %zu, card %s, cards:", n->ui.value("pts", json::array()).size(),
                                n->ui.value("card", std::string()).c_str());
                    for (auto& c : scene3d::cardNames(n->params))
                        std::printf(" %s t=%s r=%s size=%s", c.c_str(), n->params.data[c + "/translate"].dump().c_str(),
                                    n->params.data[c + "/rotate"].dump().c_str(), n->params.data[c + "/size"].dump().c_str());
                    std::printf("\nSCENE3D status: %s\n", app.status.c_str());
                }
                if (std::getenv("STRATA_TEST_SCENE3D_QUAD")) ui.v3d.quad = true;
            }
        }
        // STRATA_TEST_EXPOSE=<knob>: right-click the knob's value box, pick the menu's first item
        // (Expose as input), then print the knob and the node's exposed inputs
        bool exposeTest = false;
        if (const char* tx = std::getenv("STRATA_TEST_EXPOSE"); tx && *tx && !opt.screenshot.empty()) {
            ImGuiIO& tio = ImGui::GetIO();
            exposeTest = frameCount < 50;
            if (frameCount == 20 && gTestKnobPos.x >= 0) tio.AddMousePosEvent(gTestKnobPos.x, gTestKnobPos.y);
            else if (frameCount == 22) tio.AddMouseButtonEvent(1, true);
            else if (frameCount == 24) tio.AddMouseButtonEvent(1, false);
            else if (frameCount == 28) tio.AddMousePosEvent(gTestKnobPos.x + 30, gTestKnobPos.y + 14);
            else if (frameCount == 30) tio.AddMouseButtonEvent(0, true);
            else if (frameCount == 32) tio.AddMouseButtonEvent(0, false);
            else if (frameCount == 40)
                for (auto& sn : app.selection)
                    if (Node* n = app.node(sn)) {
                        std::string ins;
                        for (auto& [k, in] : n->knobInputs) ins += k + (in ? "<-" + in->name : "") + " ";
                        std::printf("EXPOSE %s.%s = %s; inputs: %s\n", n->name.c_str(), tx, n->params.data[tx].dump().c_str(), ins.c_str());
                    }
        }
        // STRATA_TEST_MATCH=<second file>: press Enter on the first-media question, print the project,
        // then drop a second file (no question this time) and print again
        bool matchTest = false;
        if (const char* tm = std::getenv("STRATA_TEST_MATCH"); tm && !opt.screenshot.empty()) {
            ImGuiIO& tio = ImGui::GetIO();
            matchTest = frameCount < 70;
            if (frameCount == 25) {
                tio.AddKeyEvent(ImGuiKey_Enter, true);
            } else if (frameCount == 26)
                tio.AddKeyEvent(ImGuiKey_Enter, false);
            else if (frameCount == 35) {
                std::printf("MATCH project %dx%d frames %g-%g, popup open %d\n", app.comp->format.width, app.comp->format.height,
                            app.comp->firstFrame, app.comp->lastFrame, (int)ImGui::IsPopupOpen("Match the project to this media?"));
                ImVec2 c(ui.graph.canvasOrigin.x + ui.graph.canvasSize.x * 0.6f, ui.graph.canvasOrigin.y + ui.graph.canvasSize.y * 0.6f);
                if (*tm) graphDropFiles(app, ui, {tm}, c);
            } else if (frameCount == 60)
                std::printf("MATCH after a second Read: project %dx%d frames %g-%g, popup open %d, reads %d\n", app.comp->format.width,
                            app.comp->format.height, app.comp->firstFrame, app.comp->lastFrame,
                            (int)ImGui::IsPopupOpen("Match the project to this media?"), [&] {
                                int k = 0;
                                for (auto& n : app.comp->nodes) k += n->type == "Read";
                                return k;
                            }());
        }
        // STRATA_TEST_3D: open the viewer's 3D view
        if (std::getenv("STRATA_TEST_3D") && !opt.screenshot.empty() && frameCount == 2) {
            ui.v3d.on = true;
            ui.v3d.force2D = false;
        }
        // STRATA_TEST_CAMTRACK=<node>: track features on a CameraTracker (as its button does), then wait for it
        bool camTest = false;
        if (const char* tt = std::getenv("STRATA_TEST_CAMTRACK"); tt && *tt && !opt.screenshot.empty()) {
            static bool started = false;
            static int doneAt = -1;
            camTest = doneAt < 0 || frameCount < doneAt + 20;
            if (frameCount == 10 && !started) {
                app.startCameraTracking(tt);
                started = true;
            } else if (started && doneAt < 0 && frameCount > 12 && !app.trackStatus().running) {
                doneAt = frameCount;
                app.pollTracking();
                for (auto& m : app.log) std::printf("CAMTRACK log: %s\n", m.c_str());
            }
        }
        // STRATA_TEST_VIEWSWAP=<node>: zoom into the viewer, switch to <node>, report the view before and after
        bool swapTest = false;
        if (const char* tv = std::getenv("STRATA_TEST_VIEWSWAP"); tv && *tv && !opt.screenshot.empty()) {
            swapTest = frameCount < 60;
            if (frameCount == 25) {
                ui.viewer.zoom = 4.0f;
                ui.viewer.pan = ImVec2(300, 200);
                std::printf("VIEWSWAP before: %s zoom %.2f pan %.0f %.0f\n", app.viewed.c_str(), ui.viewer.zoom, ui.viewer.pan.x, ui.viewer.pan.y);
                app.setViewed(tv);
            } else if (frameCount == 55)
                std::printf("VIEWSWAP after: %s zoom %.2f pan %.0f %.0f\n", app.viewed.c_str(), ui.viewer.zoom, ui.viewer.pan.x, ui.viewer.pan.y);
        }
        // STRATA_TEST_TRACKMASK: click, Shift+click and drag a box in the viewer for the open TrackMask; print its clicks
        const bool tmTest = std::getenv("STRATA_TEST_TRACKMASK") && !opt.screenshot.empty() && frameCount < 110;
        if (tmTest) {
            ImGuiIO& tio = ImGui::GetIO();
            auto at = [&](float x, float y) { tio.AddMousePosEvent(x, y); };
            if (frameCount == 14) at(560, 300);
            if (frameCount == 16) tio.AddMouseButtonEvent(0, true);
            if (frameCount == 18) tio.AddMouseButtonEvent(0, false);
            if (frameCount == 22) {
                tio.AddKeyEvent(ImGuiMod_Shift, true);
                tio.AddKeyEvent(ImGuiKey_LeftShift, true);
                at(640, 300);
            }
            if (frameCount == 24) tio.AddMouseButtonEvent(0, true);
            if (frameCount == 26) tio.AddMouseButtonEvent(0, false);
            if (frameCount == 28) {
                tio.AddKeyEvent(ImGuiKey_LeftShift, false);
                tio.AddKeyEvent(ImGuiMod_Shift, false);
            }
            if (frameCount == 32) at(500, 250);
            if (frameCount == 34) tio.AddMouseButtonEvent(0, true);
            if (frameCount > 34 && frameCount < 44) at(500 + (frameCount - 34) * 12.0f, 250 + (frameCount - 34) * 8.0f);
            if (frameCount == 44) tio.AddMouseButtonEvent(0, false);
            if (frameCount == 60)
                if (Node* n = app.comp ? app.comp->find(std::getenv("STRATA_TEST_TRACKMASK")) : nullptr)
                    std::fprintf(stderr, "TMTEST scene %s preview_frame %g\n", n->params.data.value("scene", json::object()).dump().c_str(),
                                 n->params.num("preview_frame", 0, -1));
            // then the object manager over the viewer: hide object 1, put it into R too, make object 1 active
            auto clickAt = [&](const char* spot, int f0) {
                const ImVec2 p = ui::trackMaskHudSpot(spot);
                if (frameCount == f0) at(p.x, p.y);
                if (frameCount == f0 + 2) tio.AddMouseButtonEvent(0, true);
                if (frameCount == f0 + 4) tio.AddMouseButtonEvent(0, false);
            };
            clickAt("o1.eye", 64);
            clickAt("o1.R", 72);
            clickAt("o1.name", 80);
            if (frameCount == 100)
                if (Node* n = app.comp ? app.comp->find(std::getenv("STRATA_TEST_TRACKMASK")) : nullptr)
                    std::fprintf(stderr, "TMTEST hud %s\n", n->params.data.value("scene", json::object()).dump().c_str());
        }
        // STRATA_TEST_PRECOMP=<backdrop>[,<dir>]: make it a Precomp (local + network folders in <dir>), precomp it, report
        static int pcDone = -1;
        const bool pcTest = std::getenv("STRATA_TEST_PRECOMP") && !opt.screenshot.empty() && (pcDone < 0 || frameCount < pcDone + 25);
        if (const char* pc = std::getenv("STRATA_TEST_PRECOMP"); pc && !opt.screenshot.empty()) {
            std::string spec = pc, bd = spec.substr(0, spec.find(',')), dir = spec.find(',') == std::string::npos ? "" : spec.substr(spec.find(',') + 1);
            if (frameCount == 15) graphConvertBox(app, app.node(bd));
            if (frameCount == 20 && !dir.empty())
                app.edit([bd, dir](Comp& c) {
                    if (Node* n = c.find(bd)) {
                        n->params.data["local_path"] = dir + "/local";
                        n->params.data["network_path"] = dir + "/network";
                        n->paramsChanged();
                    }
                });
            if (frameCount == 25) precompAction(app, app.node(bd), "render");
            if (frameCount > 30 && pcDone < 0 && !app.batchStatus().running && !app.editsPending()) {
                pcDone = frameCount;
                Node* n = app.node(bd);
                const BatchStatus b = app.batchStatus();
                std::fprintf(stderr, "PRECOMP type=%s in0=%s in1=%s use_cache=%d done=%d failed=%d err=%s outputs=", n ? n->type.c_str() : "-",
                             n && n->input(0) ? n->input(0)->name.c_str() : "-", n && n->input(1) ? n->input(1)->name.c_str() : "-",
                             n ? (int)n->params.flag("use_cache", false) : -1, b.done, b.failed, b.error.c_str());
                if (n)
                    for (Node* o : app.comp->outputsOf(n)) std::fprintf(stderr, "%s ", o->name.c_str());
                std::fprintf(stderr, "\n");
            }
            if (pcDone > 0 && frameCount == pcDone + 5 && std::getenv("STRATA_TEST_PRECOMP_COLLAPSE")) graphToggleBackdrop(app, app.node(bd));
        }
        // STRATA_TEST_RUNNODE=<AI node>: press Run; print the result once it's attached
        static bool runDone = false;
        const bool runTest = std::getenv("STRATA_TEST_RUNNODE") && !opt.screenshot.empty() && !runDone;
        if (runTest) {
            const char* rn = std::getenv("STRATA_TEST_RUNNODE");
            if (frameCount == 15) app.startMLJob(rn, "main");
            auto* n = dynamic_cast<mlnodes::MLNode*>(app.node(rn));
            const MLExportStatus es = app.mlExportStatus();
            if (n && (!n->result("main").empty() || es.failed)) {
                runDone = true;
                std::fprintf(stderr, "RUNNODE result=%s %s\n", n->result("main").c_str(), es.label.c_str());
            }
        }
        // STRATA_TEST_ROTOEXPORT=<roto node>: its points -> a Tracker; print the tracks
        const bool reTest = std::getenv("STRATA_TEST_ROTOEXPORT") && !opt.screenshot.empty() && frameCount < 50;
        if (const char* re = std::getenv("STRATA_TEST_ROTOEXPORT"); re && !opt.screenshot.empty()) {
            if (frameCount == 20) rotoExportPoints(app, ui, app.comp ? app.comp->find(re) : nullptr);
            if (frameCount == 40 && app.comp)
                for (auto& n : app.comp->nodes)
                    if (n->type == "Tracker")
                        std::fprintf(stderr, "ROTOEXPORT %s input=%s tracks=%s\n", n->name.c_str(), n->input(0) ? n->input(0)->name.c_str() : "-",
                                     n->params.data.value("tracks", json::array()).dump().c_str());
        }
        // STRATA_TEST_MENU: open File > Open Recent with the mouse (for a screenshot of it)
        const bool menuTest = std::getenv("STRATA_TEST_MENU") && !opt.screenshot.empty() && frameCount < 45;
        if (menuTest) {
            ImGuiIO& tio = ImGui::GetIO();
            if (frameCount == 12) tio.AddMousePosEvent(20, 10);
            if (frameCount == 14) tio.AddMouseButtonEvent(0, true);
            if (frameCount == 16) tio.AddMouseButtonEvent(0, false);
            if (frameCount >= 20 && frameCount < 30) tio.AddMousePosEvent(60, 53 + (frameCount - 20) * 2.0f);
        }
        // STRATA_TEST_ALIGN: auto-align everything (as Alt+Shift+A with nothing selected), report overlaps
        const bool alignTest = std::getenv("STRATA_TEST_ALIGN") && !opt.screenshot.empty() && frameCount < 40;
        if (std::getenv("STRATA_TEST_ALIGN") && !opt.screenshot.empty() && frameCount == 15) {
            app.selection.clear();
            graphAutoAlign(app, ui);
            ui.graph.needsFrame = true;
        }
        if (std::getenv("STRATA_TEST_ALIGN") && !opt.screenshot.empty() && frameCount == 25) {
            int overlaps = 0;
            for (auto& a : app.comp->nodes)
                for (auto& b : app.comp->nodes) {
                    if (a.get() >= b.get() || a->type == "Backdrop" || b->type == "Backdrop") continue;
                    auto P = [](Node* n) { return ImVec2(n->ui.value("x", 0.0f), n->ui.value("y", 0.0f)); };
                    ImVec2 pa = P(a.get()), pb = P(b.get());
                    if (std::fabs(pa.x - pb.x) < 100 && std::fabs(pa.y - pb.y) < 30) ++overlaps;
                }
            std::printf("ALIGN overlaps (within a node's size): %d\n", overlaps);
            for (auto& n : app.comp->nodes) std::printf("ALIGN %s %.0f %.0f\n", n->name.c_str(), n->ui.value("x", 0.0f), n->ui.value("y", 0.0f));
        }
        // STRATA_TEST_TRACK=fwd|key|shot: the open Tracker's first track tracked forward from the current frame /
        // key-tracked between its keyframes; "shot" takes the screenshot while it's still tracking. The keys are printed.
        static int trackDone = -1;
        bool trackTest = false, forceShot = false;
        if (const char* tt = std::getenv("STRATA_TEST_TRACK"); tt && *tt && !opt.screenshot.empty()) {
            const std::string mode = tt;
            Node* tn = app.node(ui.tracker.node.empty() ? std::string("Tracker1") : ui.tracker.node);
            if (!tn) tn = app.node("Tracker1");
            const TrackStatus ts = app.trackStatus();
            if (frameCount == 10 && tn) {
                ui.tracker.sel = {0};
                if (mode == "key") app.startKeyTracking(tn->name, {0}, true);
                else app.startTracking(tn->name, {}, 1, true);
            }
            trackTest = frameCount <= 12 || (mode == "shot" ? !(ts.running && ts.done >= 8) : (ts.running || trackDone < 0 || frameCount < trackDone + 6));
            if (frameCount > 12 && !ts.running && trackDone < 0) trackDone = frameCount;
            forceShot = mode == "shot" && ts.running && ts.done >= 8;  // (a picture of it mid-track)
            if (mode != "shot" && trackDone > 0 && frameCount == trackDone + 4 && tn)
                for (auto& t : tn->params.data["tracks"])
                    for (auto& k : track::keysOf(t))
                        std::printf("TRACK %s %g %.3f %.3f err %.5f%s\n", t.value("name", "").c_str(), k.frame, k.x, k.y, track::errorOf(k), k.user ? " key" : "");
        }
        // STRATA_TEST_ROTOSEL: every point of the open roto's shapes selected (as Ctrl+A)
        if (std::getenv("STRATA_TEST_ROTOSEL") && !opt.screenshot.empty() && frameCount == 12)
            if (Node* rn = app.node(ui.roto.node); rn && rn->params.has("shapes"))
                for (int si = 0; si < (int)rn->params.data["shapes"].size(); ++si)
                    for (int pi = 0; pi < (int)rn->params.data["shapes"][si].value("points", json::array()).size(); ++pi) ui.roto.sel.insert({si, pi});
        // STRATA_TEST_MAXIMIZE=<panel>: that panel maximized (Space); STRATA_TEST_NO_OVERLAYS: Q pressed over the viewer
        if (const char* tm = std::getenv("STRATA_TEST_MAXIMIZE"); tm && *tm && !opt.screenshot.empty() && frameCount == 5) ui.maximized = tm;
        if (std::getenv("STRATA_TEST_NO_OVERLAYS") && !opt.screenshot.empty() && frameCount == 5) ui.viewer.overlays = false;
        // STRATA_TEST_COLLAPSE=<backdrop>: minimise it (as its corner button does)
        if (const char* tb = std::getenv("STRATA_TEST_COLLAPSE"); tb && *tb && !opt.screenshot.empty() && frameCount == 12)
            graphToggleBackdrop(app, app.node(tb));
        // STRATA_TEST_PANELDRAG=x0,y0,x1,y1[;...]: plain left-drags (panel splitters), one after another;
        // STRATA_TEST_RESET_AT=<frame>: Workspace > Reset Workspace then. Prints the panel sizes at the end.
        bool panelDragTest = false;
        if (const char* tp = std::getenv("STRATA_TEST_PANELDRAG"); tp && *tp && !opt.screenshot.empty()) {
            std::vector<std::array<float, 4>> drags;
            for (std::string part : [&] {
                     std::vector<std::string> v;
                     std::string t = tp, cur;
                     for (char ch : t) {
                         if (ch == ';') {
                             v.push_back(cur);
                             cur.clear();
                         } else
                             cur += ch;
                     }
                     v.push_back(cur);
                     return v;
                 }()) {
                std::array<float, 4> q{};
                if (std::sscanf(part.c_str(), "%f,%f,%f,%f", &q[0], &q[1], &q[2], &q[3]) == 4) drags.push_back(q);
            }
            ImGuiIO& tio = ImGui::GetIO();
            const int per = 30, start = 15, end = start + per * (int)drags.size();
            const int resetAt = std::getenv("STRATA_TEST_RESET_AT") ? std::atoi(std::getenv("STRATA_TEST_RESET_AT")) : -1;
            panelDragTest = frameCount < std::max(end, resetAt) + 20;
            if (frameCount >= start && frameCount < end) {
                const auto& q = drags[(frameCount - start) / per];
                const int k = (frameCount - start) % per;
                if (k == 0) tio.AddMousePosEvent(q[0], q[1]);
                else if (k == 2) tio.AddMouseButtonEvent(0, true);
                else if (k > 2 && k <= 22) {
                    const float t = (k - 2) / 20.0f;
                    tio.AddMousePosEvent(q[0] + (q[2] - q[0]) * t, q[1] + (q[3] - q[1]) * t);
                } else if (k == 24)
                    tio.AddMouseButtonEvent(0, false);
            }
            if (frameCount == resetAt) ui.resetWorkspace = true;
            if (frameCount == std::max(end, resetAt) + 18)
                for (const char* w : {"Nodes", "Viewer", "Timeline", "Node Graph", "Properties"})
                    if (ImGuiWindow* win = ImGui::FindWindowByName(w))
                        std::fprintf(stderr, "PANEL %s pos %.0f,%.0f size %.0fx%.0f docked %d own window %d\n", w, win->Pos.x, win->Pos.y,
                                     win->Size.x, win->Size.y, win->DockNode ? (int)win->DockIsActive : 0,
                                     win->Viewport && win->Viewport != ImGui::GetMainViewport() ? 1 : 0);
        }
        // STRATA_TEST_MESS=1: wreck the workspace (Properties dropped into the toolbar, Messages
        // floating tiny and off screen), then report; STRATA_TEST_RESET_AT resets it and reports again.
        bool messTest = false;
        if (envFlag("STRATA_TEST_MESS") && !opt.screenshot.empty()) {
            const int resetAt = std::getenv("STRATA_TEST_RESET_AT") ? std::atoi(std::getenv("STRATA_TEST_RESET_AT")) : -1;
            messTest = frameCount < std::max(40, resetAt + 12);
            auto report = [&](const char* when) {
                for (const char* w : {"Nodes", "Viewer", "Timeline", "Node Graph", "Properties", "Messages"})
                    if (ImGuiWindow* win = ImGui::FindWindowByName(w))
                        std::fprintf(stderr, "MESS %s %s docked %d pos %.0f,%.0f size %.0fx%.0f tabbar %d\n", when, w, win->DockNode ? 1 : 0,
                                     win->Pos.x, win->Pos.y, win->Size.x, win->Size.y,
                                     win->DockNode ? !(win->DockNode->MergedFlags & ImGuiDockNodeFlags_NoTabBar) : -1);
            };
            if (frameCount == 10) {
                ImGuiWindow* nodes = ImGui::FindWindowByName("Nodes");
                if (nodes && nodes->DockNode) ImGui::DockBuilderDockWindow("Properties", nodes->DockNode->ID);
                if (ImGuiWindow* m = ImGui::FindWindowByName("Messages")) ImGui::DockContextQueueUndockWindow(GImGui, m);
            }
            if (frameCount == 14)
                if (ImGuiWindow* m = ImGui::FindWindowByName("Messages")) {
                    ImGui::SetWindowPos(m, ImVec2(-3000, -3000), ImGuiCond_Always);
                    ImGui::SetWindowSize(m, ImVec2(10, 10), ImGuiCond_Always);
                }
            if (frameCount == 30) report("wrecked");
            if (resetAt > 0 && frameCount == resetAt) ui.resetWorkspace = true;
            if (resetAt > 0 && frameCount == resetAt + 10) report("reset");
        }
        // STRATA_TEST_ALTDRAG=x0,y0,x1,y1: Alt+drag between two window positions, then list the nodes
        bool altDragTest = false;
        if (const char* ta = std::getenv("STRATA_TEST_ALTDRAG"); ta && *ta && !opt.screenshot.empty()) {
            float q[4] = {0, 0, 0, 0};
            std::sscanf(ta, "%f,%f,%f,%f", &q[0], &q[1], &q[2], &q[3]);
            ImGuiIO& tio = ImGui::GetIO();
            altDragTest = frameCount < 60;
            if (frameCount == 18) {
                tio.AddMousePosEvent(q[0], q[1]);
                tio.AddKeyEvent(ImGuiMod_Alt, true);
                tio.AddKeyEvent(ImGuiKey_LeftAlt, true);
            } else if (frameCount == 20) tio.AddMouseButtonEvent(0, true);
            else if (frameCount > 20 && frameCount <= 35) {
                const float t = (frameCount - 20) / 15.0f;
                tio.AddMousePosEvent(q[0] + (q[2] - q[0]) * t, q[1] + (q[3] - q[1]) * t);
            } else if (frameCount == 37) tio.AddMouseButtonEvent(0, false);
            else if (frameCount == 39) {
                tio.AddKeyEvent(ImGuiMod_Alt, false);
                tio.AddKeyEvent(ImGuiKey_LeftAlt, false);
            } else if (frameCount == 50)
                for (auto& n : app.comp->nodes) {
                    std::string ins;
                    for (Node* in : n->inputs) ins += (in ? in->name : "-") + " ";
                    std::printf("ALTDRAG %s at %.0f %.0f <- %s\n", n->name.c_str(), n->ui.value("x", 0.0f), n->ui.value("y", 0.0f), ins.c_str());
                }
        }
        // STRATA_TEST_LAYERS=<layer>,cache,<layer>,...: shows each layer in the viewer in turn and prints
        // what was rendered for it ("cache": fills the playback cache for the layer shown)
        bool layersTest = false;
        if (const char* tl = std::getenv("STRATA_TEST_LAYERS"); tl && *tl && !opt.screenshot.empty()) {
            static std::vector<std::string> steps;
            static size_t at = 0;
            static int still = 0;
            static bool begun = false;
            static double t0 = 0;
            if (steps.empty()) {
                std::stringstream ss(tl);
                for (std::string t; std::getline(ss, t, ',');) steps.push_back(t);
            }
            const ViewResult r = app.result();
            const ViewResult& shown = ui.viewer.res;
            layersTest = at < steps.size();
            if (layersTest && frameCount > 8) {
                const std::string& step = steps[at];
                const bool cache = step == "cache";
                if (!begun) {
                    begun = true, still = 0, t0 = glfwGetTime();
                    if (cache) app.setPrecache(true);
                    else ui.viewer.layer = step, ui.viewer.dirtyTexture = true;
                }
                const auto [a, b] = app.playRange();
                const bool done = !app.rendering() && shown.image && shown.serial == r.serial && shown.shows(ui.viewer.layer) &&
                                  (!cache || (int)app.cachedFrames().size() >= (int)(b - a) + 1);
                still = done ? still + 1 : 0;
                if (still > 6 || glfwGetTime() - t0 > 60) {
                    double sum = 0;
                    int n = 0;
                    for (const std::string& ch : layers::channelsIn(shown.image ? shown.image->channels : ChannelSet{}, ui.viewer.layer)) {
                        const Image& im = *shown.image;
                        for (int y = im.bounds.y1; y < im.bounds.y2; ++y)
                            for (int x = im.bounds.x1; x < im.bounds.x2; ++x) sum += im.at(x, y, im.ch(ch)), ++n;
                    }
                    std::printf("LAYER %s: %s, channels %d, in the menu %d, mean %.5f, frames cached %d, render %.0f ms\n", step.c_str(), done ? "shown" : "TIMED OUT",
                                shown.image ? shown.image->nch() : 0, (int)ui.viewer.layers.size(), n ? sum / n : 0.0, (int)app.cachedFrames().size(), shown.ms);
                    ++at, begun = false;
                }
            }
        }
        // STRATA_TEST_ACTIONS=Node:action,Node:action,...: knob buttons, one every 10 frames from frame 12
        // (then prints the log); Node:sel=a-b selects an EditMesh's points a..b
        bool actionsTest = false;
        if (const char* ta = std::getenv("STRATA_TEST_ACTIONS"); ta && *ta && !opt.screenshot.empty()) {
            std::vector<std::string> acts;
            for (std::string t = ta; !t.empty();) {
                size_t c = t.find(',');
                acts.push_back(t.substr(0, c));
                t = c == std::string::npos ? "" : t.substr(c + 1);
            }
            actionsTest = frameCount < 12 + 10 * (int)acts.size() + 20;
            if (frameCount >= 12 && (frameCount - 12) % 10 == 0 && (size_t)(frameCount - 12) / 10 < acts.size()) {
                const std::string& a = acts[(frameCount - 12) / 10];
                const size_t colon = a.find(':');
                const std::string nn = a.substr(0, colon), act = colon == std::string::npos ? "" : a.substr(colon + 1);
                Node* n = app.node(nn);
                if (n && act.rfind("sel=", 0) == 0) {
                    int lo = 0, hi = 0;
                    std::sscanf(act.c_str() + 4, "%d-%d", &lo, &hi);
                    json sj = json::array();
                    for (int i = lo; i <= hi; ++i) sj.push_back(i);
                    n->ui["sel"] = sj;
                } else if (n && act == "select") {
                    app.selection = {nn};
                } else
                    runNodeButton(app, ui, n, act);
                std::printf("ACTION %s\n", a.c_str());
            }
            if (frameCount == 12 + 10 * (int)acts.size() + 15)
                for (auto& m : app.log) std::printf("ACTION log: %s\n", m.c_str());
        }
        // STRATA_TEST_KEYS=tok;tok;...: one step every 12 frames from frame 15, then the viewers' routing is
        // printed. Tokens: "at=x,y" (move the mouse), "sel=Node" (select it), "key=[ctrl+][alt+][shift+]K"
        // (K: a digit, a letter, "grave", f1-f12), "click=x,y", "dclick=x,y" (double), "ctrlclick=x,y", "shiftclick=x,y",
        // "rclick=x,y" (right), "drag=x0,y0,x1,y1", "circle=cx,cy,r" (a drag round a circle), "float=Node" (its floating
        // window), "prefs=N" (Preferences on page N), "look=name" (a theme's look), "lookjson={...}" (look values),
        // "trackbtn=label" (a tracking node's button), "viewer=fstop,gamma,saturation", "lookprint", "lookpreset=save|load|delete:name".
        bool keysTest = false;
        if (const char* tk = std::getenv("STRATA_TEST_KEYS"); tk && *tk && !opt.screenshot.empty()) {
            std::vector<std::string> toks;
            for (std::string t = tk; !t.empty();) {
                size_t c = t.find(';');
                toks.push_back(t.substr(0, c));
                t = c == std::string::npos ? "" : t.substr(c + 1);
            }
            const int per = 12, start = 15, end = start + per * (int)toks.size();
            keysTest = frameCount < end + 30;
            ImGuiIO& tio = ImGui::GetIO();
            static ImGuiKey held = ImGuiKey_None;
            static bool heldShift = false, heldCtrl = false, heldAlt = false;
            static float drag[4] = {0, 0, 0, 0};
            static std::vector<float> gstroke;  // gdrag / gstroke: the path (screen)
            static bool dragging = false;
            if (frameCount >= start && frameCount < end) {
                const int step = (frameCount - start) / per, k = (frameCount - start) % per;
                const std::string& t = toks[step];
                const size_t eq = t.find('=');
                std::string what = t.substr(0, eq), arg = eq == std::string::npos ? "" : t.substr(eq + 1);
                // gclick / gdclick / grclick / gctrlclick / gshiftclick=x,y: the same, at a node graph point
                if (what.size() > 1 && what[0] == 'g' && (what.substr(1) == "click" || what.substr(1) == "dclick" || what.substr(1) == "rclick" ||
                                                          what.substr(1) == "ctrlclick" || what.substr(1) == "shiftclick")) {
                    float gx = 0, gy = 0;
                    std::sscanf(arg.c_str(), "%f,%f", &gx, &gy);
                    const GraphState& g = ui.graph;
                    char sb[64];
                    std::snprintf(sb, sizeof sb, "%f,%f", g.canvasOrigin.x + (gx - g.pan.x) * g.zoom, g.canvasOrigin.y + (gy - g.pan.y) * g.zoom);
                    what = what.substr(1);
                    arg = sb;
                }
                if (what == "trackbtn") {  // trackbtn=label: a click on a tracking node's button (TrackControls.h)
                    float bx = 0, by = 0;
                    if (!trackui::buttonAt(arg, bx, by) && k == 0) std::printf("KEYS no button %s\n", arg.c_str());
                    char sb[64];
                    std::snprintf(sb, sizeof sb, "%f,%f", bx, by);
                    what = "click";
                    arg = sb;
                }
                if (k == 0) {
                    if (what == "at") {
                        float x = 0, y = 0;
                        std::sscanf(arg.c_str(), "%f,%f", &x, &y);
                        tio.AddMousePosEvent(x, y);
                    } else if (what == "sel") {
                        app.selection.clear();  // sel=A or sel=A,B,C
                        for (size_t q = 0; q <= arg.size();) {
                            const size_t e = std::min(arg.find(',', q), arg.size());
                            app.selection.insert(arg.substr(q, e - q));
                            q = e + 1;
                        }
                    } else if (what == "split") {
                        ui.splitViewers = std::atoi(arg.c_str());
                    } else if (what == "mode") {
                        if (Node* vn = app.viewerNode()) app.setViewerParam(vn->name, "compare", arg);
                    } else if (what == "fit") {
                        ui.viewer.fitPending = true;
                    } else if (what == "key") {
                        std::string kk = arg;
                        heldCtrl = kk.rfind("ctrl+", 0) == 0;
                        if (heldCtrl) kk = kk.substr(5);
                        heldAlt = kk.rfind("alt+", 0) == 0;  // (ctrl+ alt+ shift+, in that order)
                        if (heldAlt) kk = kk.substr(4);
                        heldShift = kk.rfind("shift+", 0) == 0;
                        if (heldShift) kk = kk.substr(6);
                        held = ImGuiKey_None;
                        if (kk.size() == 1 && kk[0] >= '0' && kk[0] <= '9') held = (ImGuiKey)(ImGuiKey_0 + (kk[0] - '0'));
                        else if (kk.size() == 1 && kk[0] >= 'a' && kk[0] <= 'z') held = (ImGuiKey)(ImGuiKey_A + (kk[0] - 'a'));
                        else if (kk == "grave") held = ImGuiKey_GraveAccent;
                        else if (kk == "backspace") held = ImGuiKey_Backspace;
                        else if (kk == "end") held = ImGuiKey_End;
                        else if (kk == "enter") held = ImGuiKey_Enter;
                        else if (kk == "delete") held = ImGuiKey_Delete;
                        else if (kk == "space") held = ImGuiKey_Space;
                        else if (kk == "tab") held = ImGuiKey_Tab;
                        else if (kk == "left") held = ImGuiKey_LeftArrow;
                        else if (kk == "right") held = ImGuiKey_RightArrow;
                        else if (kk == "home") held = ImGuiKey_Home;
                        else if (kk == "esc") held = ImGuiKey_Escape;
                        else if (kk.size() >= 2 && kk[0] == 'f' && std::atoi(kk.c_str() + 1) >= 1 && std::atoi(kk.c_str() + 1) <= 12)
                            held = (ImGuiKey)(ImGuiKey_F1 + std::atoi(kk.c_str() + 1) - 1);
                        if (heldCtrl) { tio.AddKeyEvent(ImGuiMod_Ctrl, true); tio.AddKeyEvent(ImGuiKey_LeftCtrl, true); }
                        if (heldShift) { tio.AddKeyEvent(ImGuiMod_Shift, true); tio.AddKeyEvent(ImGuiKey_LeftShift, true); }
                        if (heldAlt) { tio.AddKeyEvent(ImGuiMod_Alt, true); tio.AddKeyEvent(ImGuiKey_LeftAlt, true); }
                    } else if (what == "keymap") {  // keymap=action.id: its keys now, and the preset
                        std::printf("KEYS keymap %s: '%s' preset '%s'\n", arg.c_str(), keymap::label(arg.c_str()), keymap::presetName().c_str());
                    } else if (what == "keypreset") {  // keypreset=Blender style
                        std::string err;
                        if (!keymap::applyPreset(app, arg, &err)) std::printf("KEYS keypreset failed: %s\n", err.c_str());
                        std::printf("KEYS keypreset %s: nav %s up %s\n", arg.c_str(), app.nav3d.c_str(), app.up3d.c_str());
                    } else if (what == "keyset") {  // keyset=action.id:Keys (as the editor sets them)
                        const size_t c = arg.find(':');
                        keymap::set(arg.substr(0, c), keymap::parseKeys(c == std::string::npos ? "" : arg.substr(c + 1)));
                    } else if (what == "keyconflicts") {  // keyconflicts=action.id
                        std::string cs;
                        for (auto& x : keymap::conflicts(arg)) cs += x + "; ";
                        std::printf("KEYS conflicts %s: %s\n", arg.c_str(), cs.c_str());
                    } else if (what == "showkeys") {  // Help > Keyboard Shortcuts
                        ui.showShortcuts = true;
                    } else if (what == "exportsettings" || what == "importsettings") {  // =path
                        std::string err;
                        const bool ok = what == "exportsettings" ? keymap::exportSettings(app, arg, &err) : keymap::importSettings(app, arg, &err);
                        std::printf("KEYS %s %d %s\n", what.c_str(), (int)ok, err.c_str());
                    } else if (what == "click" || what == "dclick" || what == "rclick" || what == "ctrlclick" || what == "shiftclick") {
                        float x = 0, y = 0;
                        std::sscanf(arg.c_str(), "%f,%f", &x, &y);
                        tio.AddMousePosEvent(x, y);
                        if (what == "ctrlclick") { tio.AddKeyEvent(ImGuiMod_Ctrl, true); tio.AddKeyEvent(ImGuiKey_LeftCtrl, true); }
                        if (what == "shiftclick") { tio.AddKeyEvent(ImGuiMod_Shift, true); tio.AddKeyEvent(ImGuiKey_LeftShift, true); }
                    } else if (what == "circle") {  // circle=cx,cy,r: a drag once round a circle (freehand drawing)
                        std::sscanf(arg.c_str(), "%f,%f,%f", &drag[0], &drag[1], &drag[2]);
                        tio.AddMousePosEvent(drag[0] + drag[2], drag[1]);
                        dragging = true;
                    } else if (what == "shapejson") {  // a Roto's items, whole
                        if (Node* rn = app.node(arg)) std::printf("KEYS shapejson %s\n", rn->params.data.value("shapes", json::array()).dump().c_str());
                    } else if (what == "keysel") {  // the keys selected in the Curve Editor / the Dope Sheet
                        std::printf("KEYS keysel %zu %zu\n", ui.curves.sel.size(), ui.dope.sel.size());
                    } else if (what == "drag" || what == "hold") {  // hold: a drag that isn't let go (mid-stroke screenshots)
                        std::sscanf(arg.c_str(), "%f,%f,%f,%f", &drag[0], &drag[1], &drag[2], &drag[3]);
                        tio.AddMousePosEvent(drag[0], drag[1]);
                        dragging = true;
                    } else if (what == "vdrag") {  // vdrag=x0,y0,x1,y1: a drag between two image pixels in the viewer
                        std::sscanf(arg.c_str(), "%f,%f,%f,%f", &drag[0], &drag[1], &drag[2], &drag[3]);
                        const ViewerState& vs = ui.viewer;
                        for (int e = 0; e < 4; e += 2) {
                            drag[e] = std::round(vs.screenCentre.x + (drag[e] - vs.pan.x) * vs.zoom);
                            drag[e + 1] = std::round(vs.screenCentre.y - (drag[e + 1] - vs.pan.y) * vs.zoom);
                        }
                        tio.AddMousePosEvent(drag[0], drag[1]);
                        dragging = true;
                    } else if (what == "type") {  // text typed into the focused field
                        tio.AddInputCharactersUTF8(arg.c_str());
                    } else if (what == "shapes") {  // a Roto's items: name kind closed points (and flags)
                        if (Node* rn = app.node(arg))
                            for (auto& it : rn->params.data.value("shapes", json::array())) {
                                const size_t np = it.contains("points") ? it["points"].size() : it.contains("anim") && !it["anim"].empty() ? it["anim"][0][1].size() : 0;
                                std::printf("KEYS shape %s %s closed %d points %zu width %s locked %d parent %s\n", it.value("name", std::string("?")).c_str(),
                                            it.value("kind", std::string("?")).c_str(), (int)it.value("closed", true), np,
                                            it.contains("width") ? it["width"].dump().c_str() : "-", (int)it.value("locked", false),
                                            it.value("parent", std::string("-")).c_str());
                            }
                    } else if (what == "rotosel") {  // the roto selection: current shape, (item, point)s, a menu open
                        std::string sl;
                        for (auto& [si, pi] : ui.roto.sel) sl += " " + std::to_string(si) + "." + std::to_string(pi);
                        std::printf("KEYS rotosel cur %d popup %d sel%s\n", ui.roto.curShape, (int)ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId), sl.c_str());
                    } else if (what == "rotostate") {  // the roto tool picked and whether the overlays show
                        std::printf("KEYS rotostate %s, overlays %s\n", rotoToolName(ui).c_str(), ui.viewer.overlays ? "on" : "off");
                    } else if (what == "rototool") {  // the active Roto's tool, by its toolbar name
                        Node* rn = app.node(ui.roto.node);
                        if (!rn || !rotoSetToolByName(app, ui, rn, arg)) std::printf("KEYS no roto tool %s\n", arg.c_str());
                    } else if (what == "brush") {  // brush=size,effect[,range]: the paint toolbar's brush
                        float bs = 25, be = 1;
                        char rg[32] = "";
                        std::sscanf(arg.c_str(), "%f,%f,%31s", &bs, &be, rg);
                        ui.roto.brushSize = bs, ui.roto.brushEffect = be;
                        if (*rg) ui.roto.brushRange = rg;
                    } else if (what == "fullres") {  // the viewer's Full res toggle (1 on)
                        ui.viewer.fullRes = arg == "1";
                    } else if (what == "brushopacity") {  // the paint toolbar's brush opacity
                        ui.roto.brushOpacity = (float)std::atof(arg.c_str());
                    } else if (what == "cloneoffset") {  // the clone's source offset (image pixels), as if Ctrl+clicked
                        float dx = 0, dy = 0;
                        std::sscanf(arg.c_str(), "%f,%f", &dx, &dy);
                        ui.roto.cloneOffset = ImVec2(dx, dy);
                        ui.roto.cloneOffsetSet = true;
                    } else if (what == "params") {  // a node's knobs, as saved
                        if (Node* pn = app.node(arg)) std::printf("KEYS params %s: %s\n", arg.c_str(), pn->params.data.dump().c_str());
                    } else if (what == "follow") {  // follow=Tracker1[:point]: the viewer's Follow menu
                        const size_t c = arg.find(':');
                        followInViewer(app, ui.viewer, arg.substr(0, c), c == std::string::npos ? "" : arg.substr(c + 1));
                    } else if (what == "view") {  // where the viewer looks: its centre (image pixels) and zoom
                        std::printf("KEYS view %.2f %.2f zoom %.3f frame %g\n", ui.viewer.pan.x, ui.viewer.pan.y, ui.viewer.zoom, app.frame);
                    } else if (what == "wheel") {  // wheel=N: that many notches, where the mouse is
                        tio.AddMouseWheelEvent(0, (float)std::atof(arg.c_str()));
                    } else if (what == "clonesource") {  // where new clones take their pixels: fg, bg or bg1
                        ui.roto.cloneSourceInput = arg;
                    } else if (what == "ptrack") {  // tracked paint: the Tracker new strokes follow
                        ui.roto.paintTrack = arg;
                    } else if (what == "pressure") {  // a pen pressing this hard (negative: back to the mouse)
                        tablet::simulate((float)std::atof(arg.c_str()));
                    } else if (what == "alt") {  // Alt held (1) or let go (0)
                        tio.AddKeyEvent(ImGuiMod_Alt, arg == "1");
                        tio.AddKeyEvent(ImGuiKey_LeftAlt, arg == "1");
                    } else if (what == "rightangle") {  // Preferences: right-angle pipes on (1) / off (0)
                        app.rightAnglePipes = arg == "1";
                    } else if (what == "sideports") {  // Preferences: A and mask inputs on the side on (1) / off (0)
                        app.sidePorts = arg == "1";
                    } else if (what == "leftright") {  // Preferences: the graph runs left to right (1) / top to bottom (0)
                        app.graphLeftToRight = arg == "1";
                    } else if (what == "curved") {  // Preferences: curved pipes on (1) / off (0)
                        app.curvedPipes = arg == "1";
                    } else if (what == "gat") {  // gat=x,y: the mouse to that node graph point (then click / dclick / rclick)
                        float gx = 0, gy = 0;
                        std::sscanf(arg.c_str(), "%f,%f", &gx, &gy);
                        const GraphState& g = ui.graph;
                        tio.AddMousePosEvent(g.canvasOrigin.x + (gx - g.pan.x) * g.zoom, g.canvasOrigin.y + (gy - g.pan.y) * g.zoom);
                    } else if (what == "bdrop") {  // a backdrop's place and size
                        if (Node* n = app.node(arg))
                            std::printf("KEYS bdrop %s %g,%g %gx%g collapsed %d label '%s'\n", arg.c_str(), n->ui.value("x", 0.0), n->ui.value("y", 0.0),
                                        n->ui.value("w", 0.0), n->ui.value("h", 0.0), (int)n->ui.value("collapsed", false),
                                        n->params.str("label", "").c_str());
                    } else if (what == "ports") {  // where a node's inputs come in (side and graph position)
                        std::printf("KEYS ports %s: %s\n", arg.c_str(), graphPortsText(app, arg).c_str());
                    } else if (what == "gedge") {  // the mouse just inside the node graph's right edge (n > 1: n pixels past it)
                        const GraphState& g = ui.graph;
                        tio.AddMousePosEvent(g.canvasOrigin.x + g.lastSize.x + (std::atoi(arg.c_str()) > 1 ? std::atoi(arg.c_str()) : -6), g.canvasOrigin.y + g.lastSize.y * 0.5f);
                    } else if (what == "gpan") {  // where the node graph is scrolled to
                        std::printf("KEYS gpan %.0f,%.0f\n", ui.graph.pan.x, ui.graph.pan.y);
                    } else if (what == "suggest") {  // what a dropped wire's node search lists first
                        std::string s;
                        for (auto& [head, t] : ui.graph.wireSuggest) s += (head.empty() ? " " : " [" + head + "] ") + t;
                        std::printf("KEYS suggest%s\n", s.c_str());
                    } else if (what == "inputs") {  // a node's inputs, by name
                        if (Node* in = app.node(arg)) {
                            std::string s;
                            for (size_t k = 0; k < in->inputs.size(); ++k) s += " " + in->inputLabel((int)k) + "=" + (in->inputs[k] ? in->inputs[k]->name : "-");
                            std::printf("KEYS inputs %s:%s\n", arg.c_str(), s.c_str());
                        }
                    } else if (what == "tab") {  // a panel's tab clicked
                        ImGui::SetWindowFocus(arg.c_str());
                    } else if (what == "max") {  // Space over a panel: maximize it, or restore
                        ui.toggleMaximize = arg;
                    } else if (what == "docks") {  // each panel: docked or floating, its dock area, the tab shown there
                        for (const char* n : kPanelNames)
                            if (ImGuiWindow* w = ImGui::FindWindowByName(n))
                                std::printf("KEYS dock %s: %s node %08x shown %d y %.0f h %.0f\n", n, w->DockIsActive ? "docked" : "floating",
                                            w->DockNode ? w->DockNode->ID : 0u,
                                            (int)(w->DockNode && w->DockNode->TabBar ? w->DockNode->TabBar->SelectedTabId == w->TabId : w->Active),
                                            w->Pos.y, w->Size.y);
                    } else if (what == "menu") {  // a File menu action: open, save, saveas, saveinc
                        ui.menuAction = arg;
                    } else if (what == "script") {  // the script's path, and the version prompt
                        std::printf("KEYS script %s dirty %d clash '%s' free '%s'\n", app.compPath.c_str(), (int)app.dirty, ui.versionClash.c_str(),
                                    ui.versionFree.c_str());
                    } else if (what == "open") {  // a node's panel opened (as a double-click does)
                        app.openPanel(arg);
                    } else if (what == "float") {  // a node's floating property window
                        openFloatPanel(app, ui, arg);
                    } else if (what == "prefs") {  // Preferences, on a page (0 Appearance, 1 Colours, ... 11 Caches, 12 ML models)
                        ui.showPrefs = true;
                        ui.prefsTab = std::atoi(arg.c_str());
                    } else if (what == "look") {  // a built-in theme's look ("linux"), as Preferences picks it
                        look() = builtinLook(arg);
                        if (arg == "linux") app.newNodeOnA = true;
                        if (look().curvedPipes) app.curvedPipes = true;
                        ui.pendingLook = true;
                    } else if (what == "lookjson") {  // look values over the current ones ({"shape":"pill",...})
                        json j = lookToJson(look());
                        try {
                            j.update(json::parse(arg));
                        } catch (...) {
                        }
                        look() = lookFromJson(j);
                        ui.pendingLook = true;
                    } else if (what == "lookprint") {  // the look in use, as saved
                        std::printf("KEYS look %s\n", lookToJson(look()).dump().c_str());
                    } else if (what == "lookpreset") {  // save:name / load:name / delete:name (Preferences > Colours)
                        const std::string op = arg.substr(0, arg.find(':')), nm = arg.substr(arg.find(':') + 1);
                        std::string e;
                        const bool ok = op == "save" ? saveLookPreset(nm, &e) : op == "load" ? loadLookPreset(nm, &e) : deleteLookPreset(nm);
                        if (op == "load") ui.pendingLook = true;
                        std::printf("KEYS lookpreset %s %s %d %s\n", op.c_str(), nm.c_str(), (int)ok, e.c_str());
                    } else if (what == "viewer") {  // the viewer's gain / gamma / saturation: f,g,s
                        std::sscanf(arg.c_str(), "%f,%f,%f", &ui.viewer.fstop, &ui.viewer.gamma, &ui.viewer.saturation);
                    } else if (what == "frame") {  // go to a frame
                        app.frame = std::atof(arg.c_str());
                        app.requestView();
                    } else if (what == "io") {  // the in / out points, and where playback is
                        const auto& pr = app.comp->project;
                        const auto pr2 = app.playRange();
                        std::printf("KEYS io: has %d in %g out %g, play range %g-%g, frame %g, playing %d, visible %g-%g\n", (int)pr.hasInOut,
                                    pr.inPoint, pr.outPoint, pr2.first, pr2.second, app.frame, (int)app.playing, app.visibleRange().first,
                                    app.visibleRange().second);
                    } else if (what == "play" || what == "stop") {  // playback on / off
                        app.playDir = 1;
                        app.playing = what == "play";
                    } else if (what == "add") {  // a new node (as the Tab menu makes one)
                        createNode(app, ui, arg);
                        std::printf("KEYS add %s at frame %d (playing %d)\n", arg.c_str(), frameCount, (int)app.playing);
                    } else if (what == "pos") {  // where a node is, and how many nodes there are
                        Node* n = app.node(arg);
                        std::printf("KEYS pos %s %s, %zu nodes, frame %d, playing %d, comp frame %g, edits pending %d\n", arg.c_str(),
                                    n ? (std::to_string(n->ui.value("x", 0.0)) + "," + std::to_string(n->ui.value("y", 0.0))).c_str() : "(none)",
                                    app.comp->nodes.size(), frameCount, (int)app.playing, app.frame, (int)app.editsPending());
                        std::string sel;
                        for (auto& x : app.selection) sel += x + " ";
                        std::printf("KEYS   selected [%s] hover panel '%s' mouse %.0f,%.0f popup %d hoveredWin %s\n", sel.c_str(), ui.hoverPanel.c_str(), tio.MousePos.x, tio.MousePos.y, (int)ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId), GImGui->HoveredWindow ? GImGui->HoveredWindow->Name : "-");
                    } else if (what == "ctrl") {  // Ctrl held (1) or let go (0)
                        tio.AddKeyEvent(ImGuiMod_Ctrl, arg == "1");
                        tio.AddKeyEvent(ImGuiKey_LeftCtrl, arg == "1");
                    } else if (what == "gdrag" || what == "gstroke") {
                        // gdrag=x0,y0,x1,y1 in node graph units; gstroke=x0,y0,x1,y1,...: a drag through
                        // each point in turn (an Alt+drag cut's freehand path)
                        gstroke.clear();
                        for (size_t q = 0; q <= arg.size();) {
                            size_t e = arg.find(',', q);
                            if (e == std::string::npos) e = arg.size();
                            gstroke.push_back((float)std::atof(arg.substr(q, e - q).c_str()));
                            q = e + 1;
                        }
                        const GraphState& g = ui.graph;
                        for (size_t q = 0; q + 1 < gstroke.size(); q += 2) {
                            gstroke[q] = g.canvasOrigin.x + (gstroke[q] - g.pan.x) * g.zoom;
                            gstroke[q + 1] = g.canvasOrigin.y + (gstroke[q + 1] - g.pan.y) * g.zoom;
                        }
                        if (gstroke.size() >= 4) {
                            tio.AddMousePosEvent(gstroke[0], gstroke[1]);
                            dragging = true;
                        }
                    } else if (what == "dragnode") {  // dragnode=Node,dx,dy: drag a node by its middle, dx / dy in screen pixels
                        char nm[128] = {};
                        float dx = 0, dy = 0;
                        std::sscanf(arg.c_str(), "%127[^,],%f,%f", nm, &dx, &dy);
                        if (Node* n = app.node(nm)) {
                            const GraphState& g = ui.graph;
                            const float gx = n->ui.value("x", 0.0f) + 15, gy = n->ui.value("y", 0.0f) + 8;  // (its left end: the middle is its output port when zoomed out)
                            drag[0] = g.canvasOrigin.x + (gx - g.pan.x) * g.zoom;
                            drag[1] = g.canvasOrigin.y + (gy - g.pan.y) * g.zoom;
                            drag[2] = drag[0] + dx, drag[3] = drag[1] + dy;
                            tio.AddMousePosEvent(drag[0], drag[1]);
                            dragging = true;
                            std::printf("KEYS dragnode %s from %.0f,%.0f (zoom %.2f origin %.0f,%.0f pan %.0f,%.0f)\n", nm, drag[0], drag[1], g.zoom,
                                        g.canvasOrigin.x, g.canvasOrigin.y, g.pan.x, g.pan.y);
                        }
                    }
                } else if (k == 1 && what == "key" && held != ImGuiKey_None) {
                    tio.AddKeyEvent(held, true);
                } else if (k == 2 && what == "key") {
                    if (held != ImGuiKey_None) tio.AddKeyEvent(held, false);
                    if (heldCtrl) { tio.AddKeyEvent(ImGuiMod_Ctrl, false); tio.AddKeyEvent(ImGuiKey_LeftCtrl, false); }
                    if (heldShift) { tio.AddKeyEvent(ImGuiMod_Shift, false); tio.AddKeyEvent(ImGuiKey_LeftShift, false); }
                    if (heldAlt) { tio.AddKeyEvent(ImGuiMod_Alt, false); tio.AddKeyEvent(ImGuiKey_LeftAlt, false); }
                    held = ImGuiKey_None;
                } else if ((what == "click" || what == "ctrlclick" || what == "shiftclick") && k == 2) {
                    tio.AddMouseButtonEvent(0, true);
                } else if ((what == "click" || what == "ctrlclick" || what == "shiftclick") && k == 4) {
                    tio.AddMouseButtonEvent(0, false);
                } else if ((what == "ctrlclick" || what == "shiftclick") && k == 6) {
                    tio.AddKeyEvent(ImGuiMod_Ctrl, false);
                    tio.AddKeyEvent(ImGuiKey_LeftCtrl, false);
                    tio.AddKeyEvent(ImGuiMod_Shift, false);
                    tio.AddKeyEvent(ImGuiKey_LeftShift, false);
                } else if (what == "dclick" && (k == 2 || k == 4)) {  // two quick clicks
                    tio.AddMouseButtonEvent(0, true);
                } else if (what == "dclick" && (k == 3 || k == 5)) {
                    tio.AddMouseButtonEvent(0, false);
                } else if (what == "rclick" && k == 2) {
                    tio.AddMouseButtonEvent(1, true);
                } else if (what == "rclick" && k == 4) {
                    tio.AddMouseButtonEvent(1, false);
                } else if (what == "circle" && dragging) {
                    if (k == 1) tio.AddMouseButtonEvent(0, true);
                    else if (k >= 2 && k <= 10) {  // (the first and last positions meet)
                        const float a = (k - 1) / 9.0f * 6.2831853f;
                        tio.AddMousePosEvent(drag[0] + drag[2] * std::cos(a), drag[1] + drag[2] * std::sin(a));
                    } else if (k == 11) {
                        tio.AddMouseButtonEvent(0, false);
                        dragging = false;
                    }
                } else if ((what == "gdrag" || what == "gstroke") && dragging) {
                    const int pts = (int)gstroke.size() / 2;
                    if (k == 2) tio.AddMouseButtonEvent(0, true);
                    else if (k > 2 && k < 10) {  // along the path, through each point
                        const float u = (k - 2) / 7.0f * (pts - 1);
                        const int s0 = std::min(pts - 2, (int)u);
                        const float f = u - s0;
                        tio.AddMousePosEvent(gstroke[2 * s0] + (gstroke[2 * s0 + 2] - gstroke[2 * s0]) * f,
                                             gstroke[2 * s0 + 1] + (gstroke[2 * s0 + 3] - gstroke[2 * s0 + 1]) * f);
                    } else if (k == 10) {
                        tio.AddMouseButtonEvent(0, false);
                        dragging = false;
                    }
                } else if ((what == "drag" || what == "vdrag" || what == "dragnode" || what == "hold") && dragging) {
                    if (k == 2) tio.AddMouseButtonEvent(0, true);
                    else if (k > 2 && k < 10) {
                        const float u = (k - 2) / 7.0f;
                        tio.AddMousePosEvent(drag[0] + (drag[2] - drag[0]) * u, drag[1] + (drag[3] - drag[1]) * u);
                    } else if (k == 10 && what != "hold") {
                        tio.AddMouseButtonEvent(0, false);
                        dragging = false;
                    }
                }
            }
            if (frameCount == end + 25) {
                std::printf("VIEWERS active %s viewed %s compare %s\n", app.activeViewer.c_str(), app.viewed.c_str(), app.compareNode().c_str());
                for (Node* v : app.viewerNodes()) {
                    std::string ins;
                    for (int i = 0; i < 10; ++i)
                        if (v->input(i)) ins += std::to_string((i + 1) % 10) + ":" + v->input(i)->name + " ";
                    std::printf("VIEWER %s pipes [%s] params %s\n", v->name.c_str(), ins.c_str(), v->params.data.dump().c_str());
                }
                std::printf("VIEWERS dirty %d maximized '%s' inout %d %g %g\n", (int)app.dirty, ui.maximized.c_str(),
                            (int)app.comp->project.hasInOut, app.comp->project.inPoint, app.comp->project.outPoint);
            }
        }
        // STRATA_TEST_SHAKE=x,y: grab what's at a window position and shake it side to side, then
        // print every node's inputs
        bool shakeTest = false;
        if (const char* ts = std::getenv("STRATA_TEST_SHAKE"); ts && *ts && !opt.screenshot.empty()) {
            float q[3] = {0, 0, 45};  // x, y, how far each way (a gentle wiggle: small)
            std::sscanf(ts, "%f,%f,%f", &q[0], &q[1], &q[2]);
            ImGuiIO& tio = ImGui::GetIO();
            shakeTest = frameCount < 70;
            if (frameCount == 18) tio.AddMousePosEvent(q[0], q[1]);
            else if (frameCount == 20) tio.AddMouseButtonEvent(0, true);
            else if (frameCount > 20 && frameCount <= 40) tio.AddMousePosEvent(q[0] + ((frameCount / 2) % 2 ? q[2] : -q[2]), q[1] + 30);
            else if (frameCount == 42) tio.AddMouseButtonEvent(0, false);
            else if (frameCount == 60)
                for (auto& n : app.comp->nodes) {
                    std::string ins;
                    for (Node* in : n->inputs) ins += (in ? in->name : "-") + " ";
                    std::printf("SHAKE %s <- %s\n", n->name.c_str(), ins.c_str());
                }
        }
        // STRATA_TEST_DRAG=x0,y0,x1,y1: a left-button drag between two window positions, then print
        // every CameraTracker's scene and the translate of every Card / Camera
        bool dragTest = false;
        if (const char* tg = std::getenv("STRATA_TEST_DRAG"); tg && *tg && !opt.screenshot.empty()) {
            float q[4] = {0, 0, 0, 0};
            std::sscanf(tg, "%f,%f,%f,%f", &q[0], &q[1], &q[2], &q[3]);
            ImGuiIO& tio = ImGui::GetIO();
            // STRATA_TEST_DRAG_HOLD=<frames>: hold the button down that long at the end (the graph's edge scrolling)
            const int hold = std::getenv("STRATA_TEST_DRAG_HOLD") ? std::atoi(std::getenv("STRATA_TEST_DRAG_HOLD")) : 0;
            dragTest = frameCount < 70 + hold;
            const int a = 20, b = 40 + hold;
            if (std::getenv("STRATA_TEST_DRAG_CTRL")) {  // with Ctrl held (roto: a point's feather)
                if (frameCount == a - 3) {
                    tio.AddKeyEvent(ImGuiMod_Ctrl, true);
                    tio.AddKeyEvent(ImGuiKey_LeftCtrl, true);
                } else if (frameCount == b + 4) {
                    tio.AddKeyEvent(ImGuiMod_Ctrl, false);
                    tio.AddKeyEvent(ImGuiKey_LeftCtrl, false);
                }
            }
            if (frameCount == a - 2) tio.AddMousePosEvent(q[0], q[1]);
            else if (frameCount == a) tio.AddMouseButtonEvent(0, true);
            else if (frameCount > a && frameCount <= b) {
                const float t = std::min(1.0f, (float)(frameCount - a) / (b - hold - a));
                tio.AddMousePosEvent(q[0] + (q[2] - q[0]) * t, q[1] + (q[3] - q[1]) * t);
            } else if (frameCount == b + 2) tio.AddMouseButtonEvent(0, false);
            else if (frameCount == 60 + hold)
                for (auto& n : app.comp->nodes) {
                    if (n->ui.contains("x") && n->ui.contains("y") && std::getenv("STRATA_TEST_DRAG_HOLD"))
                        std::printf("DRAG node %s at %.0f %.0f\n", n->name.c_str(), n->ui["x"].get<double>(), n->ui["y"].get<double>());
                    if (n->type == "Tracker" && n->params.has("tracks"))
                        for (auto& t : n->params.data["tracks"])
                            for (auto& k : track::keysOf(t))
                                std::printf("DRAG track %s %g %.3f %.3f%s\n", t.value("name", "").c_str(), k.frame, k.x, k.y, k.user ? " key" : "");
                    if ((n->type == "Roto" || n->type == "PowerRoto" || n->type == "SplineWarp") && n->params.has("shapes"))
                        std::printf("DRAG %s shapes %s\n", n->name.c_str(), n->params.data["shapes"].dump().c_str());
                    if (n->type == "CameraTracker") std::printf("DRAG %s scene %s\n", n->name.c_str(), n->params.has("scene") ? n->params.data["scene"].dump().c_str() : "{}");
                    if (n->type == "EditMesh" && n->params.has("mesh")) {
                        const json& P = n->params.data["mesh"]["P"];
                        double ymax = -1e9;
                        int up = 0;
                        for (size_t i = 1; i < P.size(); i += 3) {
                            ymax = std::max(ymax, P[i].get<double>());
                            up += P[i].get<double>() > 1e-6;
                        }
                        std::printf("DRAG %s: %d points raised, highest y %.3f, %zu selected\n", n->name.c_str(), up, ymax, n->ui.value("sel", json::array()).size());
                    }
                    if (std::getenv("STRATA_TEST_DRAG_INPUTS")) {
                        std::string ins;
                        for (Node* in : n->inputs) ins += (in ? in->name : "-") + " ";
                        std::printf("DRAG %s at %.0f,%.0f <- %s %s\n", n->name.c_str(), n->ui.value("x", 0.0f), n->ui.value("y", 0.0f), ins.c_str(),
                                    n->type == "Keyer" ? n->params.data.value("range", json()).dump().c_str()
                                    : n->type == "CameraTracker" ? ("features " + n->params.str("features", "-") + " min_length " + n->params.str("min_length", "-")).c_str()
                                                                 : "");
                    }
                    if (n->type == "Card" || n->type == "Camera" || n->type == "Plane3D")
                        std::printf("DRAG %s translate %s\n", n->name.c_str(), n->params.has("translate") ? n->params.data["translate"].dump().substr(0, 120).c_str() : "-");
                }
        }
        // STRATA_TEST_PEN=x,y: a pen's moves at that window position (#104): side button (middle) drag,
        // then the tip (left) down too, then Ctrl held; prints the 2D and 3D viewers' view after each
        bool penTest = false;
        if (const char* tp = std::getenv("STRATA_TEST_PEN"); tp && *tp && !opt.screenshot.empty()) {
            float x = 0, y = 0;
            std::sscanf(tp, "%f,%f", &x, &y);
            ImGuiIO& tio = ImGui::GetIO();
            penTest = frameCount < 80;
            static float px = 0, py = 0;
            auto report = [&](const char* what) {
                const View3DState& d = ui.v3d;
                std::printf("PEN %s: 2D zoom %.3f pan %.1f %.1f | 3D dist %.3f yaw %.2f pitch %.2f coi %.3f %.3f %.3f\n", what, ui.viewer.zoom,
                            ui.viewer.pan.x, ui.viewer.pan.y, d.dist, d.yaw, d.pitch, d.coi[0], d.coi[1], d.coi[2]);
                std::fflush(stdout);
            };
            if (frameCount == 18) {
                px = x, py = y;
                tio.AddMousePosEvent(px, py);
                report("start");
            } else if (frameCount == 20) tio.AddMouseButtonEvent(2, true);
            else if (frameCount > 20 && frameCount <= 30) tio.AddMousePosEvent(px += 4, py);
            else if (frameCount == 31) report("middle drag");
            else if (frameCount == 32) tio.AddMouseButtonEvent(0, true);
            else if (frameCount > 32 && frameCount <= 42) tio.AddMousePosEvent(px, py -= 4);
            else if (frameCount == 43) {
                tio.AddMouseButtonEvent(0, false);
                report("middle + left");
            } else if (frameCount == 45) {
                tio.AddKeyEvent(ImGuiMod_Ctrl, true);
                tio.AddKeyEvent(ImGuiKey_LeftCtrl, true);
            } else if (frameCount > 46 && frameCount <= 56) tio.AddMousePosEvent(px += 4, py);
            else if (frameCount == 57) {
                tio.AddMouseButtonEvent(2, false);
                tio.AddKeyEvent(ImGuiMod_Ctrl, false);
                tio.AddKeyEvent(ImGuiKey_LeftCtrl, false);
                report("ctrl + middle");
            }
        }
        // STRATA_TEST_FLOWPAINT=x0,y0,x1,y1: drag a curved stroke between two window positions
        // (Ctrl held when x0 is negative: erase), then print the FlowField's strokes
        bool flowTest = false;
        if (const char* tf = std::getenv("STRATA_TEST_FLOWPAINT"); tf && *tf && !opt.screenshot.empty()) {
            float q[4] = {0, 0, 0, 0};
            std::sscanf(tf, "%f,%f,%f,%f", &q[0], &q[1], &q[2], &q[3]);
            ImGuiIO& tio = ImGui::GetIO();
            flowTest = frameCount < 80;
            const int a = 20, b = 50;
            if (frameCount >= a && frameCount <= b) {
                const float t = (float)(frameCount - a) / (b - a);
                const float x = q[0] + (q[2] - q[0]) * t, y = q[1] + (q[3] - q[1]) * t - std::sin(t * 3.14159f) * 0.25f * std::fabs(q[2] - q[0]);
                tio.AddMousePosEvent(x, y);
                if (frameCount == a + 1) tio.AddMouseButtonEvent(0, true);
            } else if (frameCount == b + 2) tio.AddMouseButtonEvent(0, false);
            else if (frameCount == 70)
                for (auto& n : app.comp->nodes)
                    if (n->type == "FlowField")
                        std::printf("FLOWPAINT %s: %zu strokes, first has %zu points\n", n->name.c_str(),
                                    n->params.has("strokes") ? n->params.data["strokes"].size() : (size_t)0,
                                    n->params.has("strokes") && !n->params.data["strokes"].empty() ? n->params.data["strokes"][0]["pts"].size() : (size_t)0);
        }
        // STRATA_TEST_AITRACKER="ax,ay,bx,by,f2,cx,cy": with an AITracker's panel open: Add Point, click at
        // image position a (a point keyed on this frame); go to frame f2 and drag the point from a to b (a key
        // there); Ctrl+Alt+click at c (a second point); then a third point and visibility keys set directly, so
        // the screenshot shows every handle colour. Prints the points (tools/ai_tracker_test.sh).
        bool aiTest = false;
        if (const char* ta = std::getenv("STRATA_TEST_AITRACKER"); ta && *ta && !opt.screenshot.empty()) {
            double a[7] = {0, 0, 0, 0, 0, 0, 0};
            std::sscanf(ta, "%lf,%lf,%lf,%lf,%lf,%lf,%lf", &a[0], &a[1], &a[2], &a[3], &a[4], &a[5], &a[6]);
            ImGuiIO& tio = ImGui::GetIO();
            Node* an = activeAITracker(app);
            auto at = [&](double x, double y) {
                ImVec2 p = aiTrackerTestScreen(x, y);
                tio.AddMousePosEvent(p.x, p.y);
            };
            aiTest = frameCount < 110;
            if (an) {
                auto dump = [&](const char* when) {
                    std::printf("AITRACK %s frame %g armed %d points %s\n", when, app.frame, aiTrackerAddArmed() ? 1 : 0,
                                an->params.data.value("points", json::array()).dump().c_str());
                    std::fflush(stdout);
                };
                if (frameCount == 20) aiTrackerButton(app, an, "ait_add_point");
                if (frameCount == 21) std::printf("AITRACK armed %d\n", aiTrackerAddArmed() ? 1 : 0);
                if (frameCount == 22) at(a[0], a[1]);
                if (frameCount == 24) tio.AddMouseButtonEvent(0, true);
                if (frameCount == 26) tio.AddMouseButtonEvent(0, false);
                if (frameCount == 30) dump("added");
                if (frameCount == 32) app.frame = a[4];
                if (frameCount == 36) at(a[0], a[1]);
                if (frameCount == 38) tio.AddMouseButtonEvent(0, true);
                if (frameCount > 38 && frameCount <= 46) {
                    const double t = (frameCount - 38) / 8.0;
                    at(a[0] + (a[2] - a[0]) * t, a[1] + (a[3] - a[1]) * t);
                }
                if (frameCount == 48) tio.AddMouseButtonEvent(0, false);
                if (frameCount == 52) dump("dragged");
                if (frameCount == 56) {
                    at(a[5], a[6]);
                    tio.AddKeyEvent(ImGuiMod_Ctrl, true);
                    tio.AddKeyEvent(ImGuiMod_Alt, true);
                }
                if (frameCount == 58) tio.AddMouseButtonEvent(0, true);
                if (frameCount == 60) tio.AddMouseButtonEvent(0, false);
                if (frameCount == 62) {
                    tio.AddKeyEvent(ImGuiMod_Ctrl, false);
                    tio.AddKeyEvent(ImGuiMod_Alt, false);
                    at(a[5] + 300, a[6] + 300);  // (off the handles)
                }
                if (frameCount == 66) dump("ctrl-alt");
                if (frameCount == 70) {  // partly hidden / hidden, for the colours
                    const double f = app.frame, x = (a[2] + a[5]) / 2, y = std::min(a[3], a[6]) - 120;
                    app.edit([an, f, x, y](Comp&) {
                        json& pts = an->params.data["points"];
                        if (pts.size() >= 2) aitrack::keyVisibility(pts[1], f, 0.5);
                        pts.push_back(aitrack::newPoint(pts, f, x, y));
                        aitrack::keyVisibility(pts.back(), f, 0.1);
                        an->paramsChanged();
                    });
                }
                if (frameCount == 76 && std::getenv("STRATA_TEST_AITRACKER_CURVES"))  // the screenshot shows the Curve Editor
                    ImGui::SetWindowFocus(ui.win("Curve Editor").c_str());
                if (frameCount == 74) {
                    dump("final");
                    for (auto& p : aitrack::pointsOf(an->params.data)) {
                        const auto s1 = aitrack::sampleAt(p, 1), s2 = aitrack::sampleAt(p, app.frame);
                        std::printf("AITRACK sample %s f1 %.3f %.3f vis %.2f key %d | f%g %.3f %.3f vis %.2f key %d\n", p.value("name", std::string()).c_str(),
                                    s1.x, s1.y, s1.vis, s1.keyHere ? 1 : 0, app.frame, s2.x, s2.y, s2.vis, s2.keyHere ? 1 : 0);
                    }
                    std::fflush(stdout);
                }
            }
        }
        // STRATA_TEST_AITRACKER_TRACK="x,y": with an AITracker's panel open: Add Point and click at image
        // position (x, y) on the current frame, Track Forward, wait for it, Track Backward, wait, print the
        // point's keys (tools/ai_tracker_model_test.sh: the real tracking model).
        if (const char* tt = std::getenv("STRATA_TEST_AITRACKER_TRACK"); tt && *tt && !opt.screenshot.empty()) {
            // "none": place no point (AI Guide Find Start + Cuts puts one on the AI Target); "detect":
            // Auto-Detect Subjects first and track what it found
            double a[2] = {0, 0};
            const std::string tmode = tt;
            const bool place = tmode != "none" && tmode != "detect";
            if (place) std::sscanf(tt, "%lf,%lf", &a[0], &a[1]);
            ImGuiIO& tio = ImGui::GetIO();
            Node* an = activeAITracker(app);
            static int stage = 0, waitFrom = 0;
            static double seed = 0;
            aiTest = stage < 9;
            if (an && !place) {
                if (frameCount == 20) {
                    seed = app.frame;
                    if (tmode == "detect") aiTrackerButton(app, an, "ait_auto_detect");
                }
                if (frameCount == 30 && stage == 0) stage = -1;
                if (stage == -1 && !aiTrackerDetecting()) stage = -2, waitFrom = frameCount;
                if (stage == -2 && frameCount > waitFrom + 3) {
                    std::printf("AITRACK placed %s\n", an->params.data.value("points", json::array()).dump().c_str());
                    stage = startAITracking(app, an, 1) ? 1 : 9;
                    if (stage == 9) {
                        for (auto& m : app.log) std::printf("AITRACK log: %s\n", m.c_str());
                        std::fflush(stdout);
                    }
                    waitFrom = frameCount;
                }
            }
            if (an && place) {
                if (frameCount == 20) {
                    seed = app.frame;
                    aiTrackerButton(app, an, "ait_add_point");
                }
                if (frameCount == 22) {
                    ImVec2 p = aiTrackerTestScreen(a[0], a[1]);
                    tio.AddMousePosEvent(p.x, p.y);
                }
                if (frameCount == 24) tio.AddMouseButtonEvent(0, true);
                if (frameCount == 26) tio.AddMouseButtonEvent(0, false);
                if (frameCount == 28) tio.AddMousePosEvent(5, 5);
            }
            if (an) {
                if (frameCount == 30 && stage == 0 && place) {
                    std::printf("AITRACK placed %s\n", an->params.data.value("points", json::array()).dump().c_str());
                    stage = startAITracking(app, an, 1) ? 1 : 9;
                    waitFrom = frameCount;
                }
                auto ended = [&] { return !aiTrackerTracking() && frameCount > waitFrom + 3; };
                if (stage == 1 && ended()) stage = 2, waitFrom = frameCount;
                if (stage == 2 && frameCount > waitFrom + 3) {  // (the last results keyed)
                    app.frame = seed;
                    std::printf("AITRACK forward %s\n", an->params.data.value("points", json::array()).dump().c_str());
                    stage = startAITracking(app, an, -1) ? 3 : 4;  // (4: nothing behind the seed: print what's there)
                    waitFrom = frameCount;
                }
                if (stage == 3 && ended()) stage = 4, waitFrom = frameCount;
                if (stage == 4 && frameCount > waitFrom + 3) {
                    std::printf("AITRACK both %s\n", an->params.data.value("points", json::array()).dump().c_str());
                    if (const char* sv = std::getenv("STRATA_TEST_AITRACKER_SAVE"); sv && *sv && app.comp) {  // the tracked comp
                        std::ofstream o(sv, std::ios::binary);
                        o << app.comp->toJson().dump(1);
                    }
                    for (auto& m : app.log) std::printf("AITRACK log: %s\n", m.c_str());
                    std::fflush(stdout);
                    stage = 9;
                }
                if (frameCount % 30 == 0 && stage < 9) std::fflush(stdout);
            }
        }
        // STRATA_TEST_VANISH="x:x1,y1,x2,y2;z:...;o:x,y": with a VanishingCamera's panel open, for each item
        // press 1 / 2 / 3 (x / y / z) over the viewer and drag a line between the two image positions,
        // or ("o") drag the origin cross to x, y; then print the lines and the solved camera
        // (tools/vanish_camera_test.sh)
        bool vanishTest = false;
        if (const char* tv = std::getenv("STRATA_TEST_VANISH"); tv && *tv && !opt.screenshot.empty()) {
            ImGuiIO& tio = ImGui::GetIO();
            struct Item {
                char kind;
                double a[4];
            };
            static std::vector<Item> items;
            static bool parsed = false;
            if (!parsed) {
                parsed = true;
                std::stringstream ss(tv);
                std::string it;
                while (std::getline(ss, it, ';')) {
                    Item x{it.empty() ? '?' : it[0], {0, 0, 0, 0}};
                    if (it.size() > 2) std::sscanf(it.c_str() + 2, "%lf,%lf,%lf,%lf", &x.a[0], &x.a[1], &x.a[2], &x.a[3]);
                    items.push_back(x);
                }
            }
            const int start = 20, per = 16;
            vanishTest = frameCount < start + per * (int)items.size() + 30;
            const int k = (frameCount - start) / per, step = (frameCount - start) % per;
            Node* vn = activeVanishCam(app);
            if (frameCount >= start && k < (int)items.size() && vn) {
                if (items[k].kind == 'o' && step == 0) {  // from where the origin is now to the given position
                    const Format f = nodeFormatUI(app, vn, app.frame);
                    auto o = vn->params.vec<2>("origin", app.frame, {f.width / 2.0, f.height / 2.0});
                    Item& m = items[k];
                    m.a[2] = m.a[0], m.a[3] = m.a[1], m.a[0] = o[0], m.a[1] = o[1];
                }
                const Item it = items[k];
                auto at = [&](double x, double y) {
                    ImVec2 p = vanishTestScreen(x, y);
                    tio.AddMousePosEvent(p.x, p.y);
                };
                const ImGuiKey key = it.kind == 'y' ? ImGuiKey_2 : it.kind == 'z' ? ImGuiKey_3 : ImGuiKey_1;
                if (step == 1) at(it.a[0], it.a[1]);
                else if (step == 2 && it.kind != 'o') tio.AddKeyEvent(key, true);
                else if (step == 3 && it.kind != 'o') tio.AddKeyEvent(key, false);
                else if (step == 5) tio.AddMouseButtonEvent(0, true);
                else if (step > 5 && step <= 12) {
                    const double t = (step - 5) / 7.0;
                    at(it.a[0] + (it.a[2] - it.a[0]) * t, it.a[1] + (it.a[3] - it.a[1]) * t);
                } else if (step == 14) tio.AddMouseButtonEvent(0, false);
            }
            if (frameCount == start + per * (int)items.size() + 10 && vn) {
                std::printf("VANISH lines %s origin %s\n", vn->params.data.value("lines", json()).dump().c_str(),
                            vn->params.data.value("origin", json()).dump().c_str());
                const Format f = nodeFormatUI(app, vn, app.frame);
                vanish::Setup st = vanish::setupFromParams(vn->params, app.frame, f.width, f.height);
                vanish::Result r = vanish::solve(st);
                if (r.ok) {
                    const cam3d::V3 e = cam3d::matrixToEuler(r.cam.R, "ZXY");
                    std::printf("VANISH solved focal %.3f translate %.4f %.4f %.4f rotate %.3f %.3f %.3f\n", r.cam.focal, r.cam.C.x, r.cam.C.y,
                                r.cam.C.z, e.x, e.y, e.z);
                } else {
                    std::printf("VANISH not solved: %s\n", r.error.c_str());
                }
                std::fflush(stdout);
                if (std::getenv("STRATA_TEST_VANISH_EXPORT")) {  // the panel's export buttons
                    vanishCamButton(app, vn, "vcam_camera");
                    vanishCamButton(app, vn, "vcam_scene3d");
                }
            }
            if (frameCount == start + per * (int)items.size() + 15) {  // STRATA_TEST_VANISH_ABC=<file>: the Alembic export
                if (const char* abc = std::getenv("STRATA_TEST_VANISH_ABC"); abc && *abc && vn) {
                    const bool ok = exportAlembicTo(app, vn, abc);
                    std::printf("VANISH abc %s %s\n", ok ? "wrote" : "failed", app.status.c_str());
                    std::fflush(stdout);
                }
            }
            if (frameCount == start + per * (int)items.size() + 20 && std::getenv("STRATA_TEST_VANISH_EXPORT"))
                for (auto& n : app.comp->nodes) {
                    if (n->type == "Camera") std::printf("VANISH export %s %s\n", n->name.c_str(), n->params.data.dump().c_str());
                    if (n->type == "Scene3D") {
                        auto* src = dynamic_cast<scene3d::SceneSource*>(n.get());
                        auto sn = src->scene(app.frame);
                        std::printf("VANISH export %s inputs %s %s, camera %s, cards %zu", n->name.c_str(), n->input(0) ? n->input(0)->name.c_str() : "-",
                                    n->input(1) ? n->input(1)->name.c_str() : "-", sn.camera ? "yes" : "no", sn.cards.size());
                        if (!sn.cards.empty())
                            std::printf(" normal %.3f %.3f %.3f size %.2f", sn.cards[0].normal().x, sn.cards[0].normal().y, sn.cards[0].normal().z, sn.cards[0].w);
                        std::printf("\n");
                    }
                }
        }
        // STRATA_TEST_MARKUP=<file>: with a Markup's panel open, paint a stroke, drag a box, move it
        // with Select, place and type a text, drag a circle and delete it with the Delete key, then
        // Save image at half resolution to <file> and print the items (tools/markup_test.sh)
        bool markupTest = false;
        if (const char* tm = std::getenv("STRATA_TEST_MARKUP"); tm && *tm && !opt.screenshot.empty()) {
            ImGuiIO& tio = ImGui::GetIO();
            markupTest = frameCount < 200;
            auto at = [&](double x, double y) {
                ImVec2 p = markupTestScreen(x, y);
                tio.AddMousePosEvent(p.x, p.y);
            };
            // a drag from image a to b over frames f0..f1 (pressed at a on f0 + 1, released on f1 + 2)
            auto drag = [&](int f0, int f1, double ax, double ay, double bx, double by) {
                if (frameCount == f0) at(ax, ay);
                else if (frameCount == f0 + 1) tio.AddMouseButtonEvent(0, true);  // pressed where it starts
                else if (frameCount > f0 + 1 && frameCount <= f1) {
                    const double t = (double)(frameCount - f0 - 1) / (f1 - f0 - 1);
                    at(ax + (bx - ax) * t, ay + (by - ay) * t);
                } else if (frameCount == f1 + 2)
                    tio.AddMouseButtonEvent(0, false);
            };
            if (frameCount == 20) markupTestTool("Paint");
            drag(22, 40, 300, 300, 700, 350);
            if (frameCount == 50) markupTestTool("Box");
            drag(52, 62, 900, 200, 1300, 500);
            if (frameCount == 70) markupTestTool("Select");
            drag(72, 82, 900, 350, 1000, 360);  // grab the box by its left edge, move it right 100, up 10
            if (frameCount == 90) markupTestTool("Text");
            if (frameCount == 91) at(400, 800);
            if (frameCount == 92) tio.AddMouseButtonEvent(0, true);
            if (frameCount == 93) tio.AddMouseButtonEvent(0, false);
            if (frameCount == 98) {
                tio.AddInputCharacter('H');
                tio.AddInputCharacter('i');
            }
            if (frameCount == 102) tio.AddKeyEvent(ImGuiKey_Enter, true);
            if (frameCount == 103) tio.AddKeyEvent(ImGuiKey_Enter, false);
            if (frameCount == 110) markupTestTool("Circle");
            drag(112, 122, 1400, 600, 1700, 900);
            if (frameCount == 130) markupTestTool("Select");
            if (frameCount == 131) at(1550, 900);  // the circle's top
            if (frameCount == 132) tio.AddMouseButtonEvent(0, true);
            if (frameCount == 133) tio.AddMouseButtonEvent(0, false);
            if (frameCount == 136) std::printf("MARKUP selected after clicking the circle: %d\n", markupTestSelected());
            if (frameCount == 138) tio.AddKeyEvent(ImGuiKey_Delete, true);
            if (frameCount == 139) tio.AddKeyEvent(ImGuiKey_Delete, false);
            if (frameCount == 150)
                for (auto& n : app.comp->nodes)
                    if (n->type == "Markup") {
                        std::string err;
                        const bool ok = markupSaveImage(app, n->name, 0.5, tm, &err);
                        std::printf("MARKUP save %s %s\n", ok ? "ok" : "failed", err.c_str());
                    }
            if (frameCount == 160)
                for (auto& n : app.comp->nodes)
                    if (n->type == "Markup" && n->params.has("items"))
                        for (const auto& it : n->params.data["items"]) {
                            std::string geo = it.contains("rect") ? it["rect"].dump() : it.contains("pos") ? it["pos"].dump()
                                              : it.contains("points") ? std::to_string(it["points"].size()) + " points" : "";
                            std::printf("MARKUP item %s %s %s %s\n", it.value("name", "").c_str(), it.value("kind", "").c_str(),
                                        geo.c_str(), it.value("text", "").c_str());
                        }
        }
        // STRATA_TEST_ROI=x1,y1,x2,y2: the viewer's region of interest (a screenshot shows only that rendered)
        if (const char* tr = std::getenv("STRATA_TEST_ROI"); tr && frameCount <= 3) {
            int x1, y1, x2, y2;
            if (std::sscanf(tr, "%d,%d,%d,%d", &x1, &y1, &x2, &y2) == 4) {
                ui.viewer.roi = Box(x1, y1, x2, y2);
                ui.viewer.roiOn = true;
                ui.viewer.reqRegion = Box();
            }
        }
        // STRATA_TEST_HOLD=<seconds> (with STRATA_TEST_ZOOM=<z>): sit on the frame at that zoom and
        // print each second whether the viewer is still rendering (#125: a viewer that never settles)
        bool holdTest = false;
        if (const char* th = std::getenv("STRATA_TEST_HOLD"); th && *th && !opt.screenshot.empty()) {
            static double h0 = -1;
            static int lastSec = -1, serials = 0;
            static uint64_t lastSerial = 0;
            if (const char* tz = std::getenv("STRATA_TEST_ZOOM"); tz && frameCount >= 5) {
                ui.viewer.zoom = (float)std::atof(tz);
                ui.viewer.fitPending = false;
                ui.viewer.checkOnScreen = false;
            }
            if (h0 < 0 && frameCount == 6) h0 = glfwGetTime();
            if (h0 >= 0) {
                const double el = glfwGetTime() - h0;
                const ViewResult r = app.result();
                if (r.serial != lastSerial) {
                    lastSerial = r.serial;
                    ++serials;
                }
                if ((int)el > lastSec) {
                    lastSec = (int)el;
                    std::printf("HOLD %ds: rendering %d, results so far %d, last %.0f ms, scale %g, zoom %.2f\n", lastSec, (int)app.rendering(), serials,
                                app.lastRenderMs(), r.scale, ui.viewer.zoom);
                    std::fflush(stdout);
                }
                holdTest = el < std::atof(th);
            } else {
                holdTest = true;
            }
        }
        // STRATA_TEST_PLAY=<seconds>: play from the first frame, then report the frames shown per second
        bool playTest = holdTest;
        if (const char* tp = std::getenv("STRATA_TEST_PLAY"); tp && *tp && !opt.screenshot.empty()) {
            static double t0 = -1, secs = std::atof(tp), last = -1e9;
            static int shown = 0, loops = 0;
            static double firstLoop = -1;
            static int prevFrame = INT_MIN;
            // STRATA_TEST_PLAY_ZOOM=<z>: view at that zoom; STRATA_TEST_PLAY_FULLRES=<on s>,<off s>: switch
            // full res on and off again during the run; each second's fps is printed (PLAYSEC)
            static const char* tz = std::getenv("STRATA_TEST_PLAY_ZOOM");
            if (tz && frameCount >= 9) {
                ui.viewer.zoom = (float)std::atof(tz);
                ui.viewer.fitPending = false;
                ui.viewer.checkOnScreen = false;
            }
            if (t0 < 0) playTest = true;  // (not done before it starts)
            // STRATA_TEST_PLAY_SHOWN: Play only once the first frame is on screen (as a person would, #46)
            static const bool waitShown = std::getenv("STRATA_TEST_PLAY_SHOWN") != nullptr;
            if (waitShown && t0 < 0) ui.viewer.fullRes = true;  // (that frame in Full res)
            if (t0 < 0 && (waitShown ? frameCount >= 10 && app.result().image && app.result().scale == 1 && !app.rendering() : frameCount == 10)) {
                t0 = glfwGetTime();
                app.frame = app.playRange().first;
                app.playing = true;
                app.requestView();
            }
            if (t0 >= 0) {
                ViewResult r = app.result();
                static double onAt = -1, offAt = -1;
                static int secShown = 0, sec = 0;
                if (const char* fr = std::getenv("STRATA_TEST_PLAY_FULLRES"); fr && onAt < 0) std::sscanf(fr, "%lf,%lf", &onAt, &offAt);
                const double el = glfwGetTime() - t0;
                if (onAt >= 0 && el >= onAt && el < offAt) ui.viewer.fullRes = true;
                if (offAt >= 0 && el >= offAt) ui.viewer.fullRes = false;
                if ((int)el > sec) {
                    std::printf("PLAYSEC %d: %d fps (full res %s, scale %g), frame %g, showing %g, rendering %d, edits pending %d\n", sec, secShown, ui.viewer.fullRes ? "on" : "off", ui.viewer.reqScale, app.frame, r.frame, (int)app.rendering(), (int)app.editsPending());
                    std::fflush(stdout);
                    sec = (int)el, secShown = 0;
                }
                // STRATA_TEST_PLAY_RECACHE=<s>: from then on, every 3 s, one of the changes that used to
                // re-render every cached frame (#137): zoom out, fps, the range menu, the viewer transform,
                // wipe on / off. Run with STRATA_DEBUG_AHEAD=1 and count the "store" lines after each ACT.
                if (const char* rc = std::getenv("STRATA_TEST_PLAY_RECACHE"); rc && *rc) {
                    static int step = 0;
                    const double at = std::atof(rc) + 3.0 * step;
                    if (el >= at && step < 6) {
                        const char* names[] = {"zoom out", "fps 25", "range input", "viewer transform", "wipe on", "wipe off"};
                        std::fprintf(stderr, "ACT %s (%zu frames cached)\n", names[step], app.cachedFrames().size());
                        std::fflush(stderr);
                        if (step == 0) ui.viewer.zoom *= 0.6f;
                        else if (step == 1) app.edit([](Comp& c) { c.fps = 25; });
                        else if (step == 2) app.edit([](Comp& c) { c.project.timelineRange = "input"; });
                        else if (step == 3) app.edit([](Comp& c) { c.project.viewerView = "Raw"; });
                        else if (step == 4) app.setViewerParam("Viewer1", "compare", "wipe");
                        else app.setViewerParam("Viewer1", "compare", "off");
                        ++step;
                    }
                }
                // STRATA_TEST_PLAY_STRESS=<every s>: while playing, every so often toggle full res, jump to a
                // frame, change the zoom or switch the viewer between its first two inputs; reports the
                // longest time no new frame was shown (a hang would show here, or the run would time out)
                static double lastNew = -1, stall = 0, nextAct = 1;
                static int acts = 0;
                static uint32_t rng = 12345;
                if (const char* st = std::getenv("STRATA_TEST_PLAY_STRESS"); st && el < secs) {
                    if (el >= nextAct) {
                        nextAct = el + std::atof(st);
                        rng = rng * 1664525u + 1013904223u;
                        const int what = (int)((rng >> 16) % 4);
                        Node* vn = app.comp->find("Viewer1");
                        if (what == 0) ui.viewer.fullRes = !ui.viewer.fullRes;
                        else if (what == 1) {
                            auto [a, b] = app.playRange();
                            app.frame = std::floor(a + ((rng >> 8) % 1000) / 1000.0 * (b - a));
                            app.requestView();
                        } else if (what == 2) {
                            if (!tz) ui.viewer.zoom = 0.2f + ((rng >> 8) % 100) / 100.0f;
                        } else if (vn && vn->input(1)) {
                            const int cur = vn->params.data.value("a_pipe", 1);
                            app.setViewerParam("Viewer1", "a_pipe", cur == 1 ? 2 : 1);
                        }
                        std::printf("STRESS %.1fs: %s\n", el, what == 0 ? (ui.viewer.fullRes ? "full res on" : "full res off") : what == 1 ? "jump" : what == 2 ? "zoom" : "switch input");
                        ++acts;
                    }
                    if (lastNew >= 0) stall = std::max(stall, el - lastNew);
                }
                if (std::getenv("STRATA_TEST_PLAY_STRESS") && el >= secs && last < 0)
                    std::printf("STRESS %d actions, longest without a new frame %.0f ms\n", acts, stall * 1000);
                if ((int)r.frame != prevFrame && r.image) lastNew = el;
                if ((int)r.frame != prevFrame && r.image) ++secShown;
                if ((int)r.frame != prevFrame && r.image) {
                    if (prevFrame != INT_MIN && (int)r.frame < prevFrame) {
                        ++loops;
                        if (firstLoop < 0) firstLoop = glfwGetTime() - t0;
                    }
                    prevFrame = (int)r.frame;
                    ++shown;
                }
                // STRATA_TEST_PLAYEDIT: knob edits while playing must still go through (read-ahead gives way)
                static int queued = 0;
                static std::atomic<int> applied{0};
                static const int editEvery = std::max(1, std::atoi(std::getenv("STRATA_TEST_PLAYEDIT_EVERY") ? std::getenv("STRATA_TEST_PLAYEDIT_EVERY") : "15"));
                if (std::getenv("STRATA_TEST_PLAYEDIT") && frameCount % editEvery == 0 && glfwGetTime() - t0 < secs - 1) {
                    ++queued;
                    static const char* knob = std::getenv("STRATA_TEST_PLAYEDIT_KNOB");  // <node>.<knob> (a number) instead
                    app.edit([](Comp& c) {
                        if (knob && *knob) {
                            const std::string nk = knob;
                            const size_t dot = nk.find('.');
                            if (Node* n = c.find(nk.substr(0, dot))) {
                                n->params.data[nk.substr(dot + 1)] = 2.0 + 0.01 * (applied + 1);
                                n->paramsChanged();
                            }
                        } else if (Node* g = c.find("Grade1"))
                            g->params.data["gain"] = {1.0 + 0.01 * (applied + 1), 1.1, 1.0, 1};
                        ++applied;
                    });
                }
                // STRATA_TEST_FLICKER: one edit (Grade1 multiply x2) a third of the way in; afterwards no frame
                // shown may be the old version (the read-ahead used to serve it from its stale memo)
                if (std::getenv("STRATA_TEST_FLICKER")) {
                    static std::atomic<int> editedAt{-1};
                    static int queuedEdit = 0, after = 0, stale = 0, fresh = 0;
                    static float oldV = -1;
                    if (!queuedEdit && glfwGetTime() - t0 > secs / 3) {
                        queuedEdit = 1;
                        if (r.image) oldV = pixelAt(r, (r.image->bounds.x1 + r.image->bounds.x2) / 2, (r.image->bounds.y1 + r.image->bounds.y2) / 2, 0);
                        const int fc = frameCount;
                        app.edit([fc](Comp& c) {
                            if (Node* g = c.find("Grade1")) g->params.data["multiply"] = 2.0;
                            editedAt = fc;
                        });
                    }
                    static uint64_t lastSerial = 0;
                    if (editedAt >= 0 && lastSerial == 0) lastSerial = r.serial;  // (what was on screen at the edit isn't a frame after it)
                    if (editedAt >= 0 && frameCount > editedAt + 3 && r.image && r.serial != lastSerial) {
                        lastSerial = r.serial;
                        const float v = pixelAt(r, (r.image->bounds.x1 + r.image->bounds.x2) / 2, (r.image->bounds.y1 + r.image->bounds.y2) / 2, 0);
                        ++after;
                        if (std::fabs(v - oldV) < std::fabs(v - 2 * oldV)) ++stale;  // nearer the old value than the doubled one
                        else ++fresh;
                    }
                    if (glfwGetTime() - t0 >= secs && last < 0)
                        std::printf("FLICKER old %.3f: after the edit %d frames shown, %d new, %d old\n", oldV, after, fresh, stale);
                }
                if (glfwGetTime() - t0 >= secs && last < 0 && std::getenv("STRATA_TEST_PLAYEDIT"))
                    std::printf("PLAYEDIT queued %d applied %d\n", queued, applied.load());
                if (glfwGetTime() - t0 < secs) playTest = true;
                else if (last < 0) {
                    last = 0;
                    app.playing = false;
                    double el = glfwGetTime() - t0;
                    std::printf("PLAYTEST %d frames in %.2fs = %.1f fps (loops %d, first loop %.2fs)\n", shown, el, shown / el,
                                loops, firstLoop);
                }
            }
        }
        mark("tools and tests");
        drawDialogs(app, ui);
        mark("dialogs");
        tickPlayback(app, ui);
        tickAudio(app, ui);
        handleHotkeys(app, ui);
        mark("playback and hotkeys");
        ui.hoverPanel = ui.hoverNext;
        // Hotkeys often set a flag acted on next frame (open a popup, maximize):
        // make sure that frame comes now instead of at the next idle timeout.
        for (int k = ImGuiKey_NamedKey_BEGIN; k < ImGuiKey_NamedKey_END; ++k)
            if (ImGui::IsKeyPressed((ImGuiKey)k, false) || ImGui::IsKeyReleased((ImGuiKey)k)) {
                glfwPostEmptyEvent();
                break;
            }
        if (ui.toggleCinema) {
            ui.toggleCinema = false;
            setCinema(win, ui, !ui.cinema);
            ui.toggleMaximize.clear();
        }
        if (!ui.toggleMaximize.empty() && ui.cinema) ui.toggleMaximize.clear();  // (cinema keeps the viewer alone)
        if (!ui.toggleMaximize.empty()) {
            ui.maximized = ui.maximized.empty() ? ui.toggleMaximize : std::string();
            ui.hoverPanel = ui.maximized;  // the mouse is over the maximized panel
            ui.toggleMaximize.clear();
        }

        if (confirmQuit) {
            ImGui::OpenPopup("Unsaved changes");
            confirmQuit = false;
        }
        nextPopupAtMouse();
        if (ImGui::BeginPopupModal("Unsaved changes", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::Text("Save changes before quitting?");
            if (ImGui::Button("Save", ImVec2(90 * theme().uiScale, 0))) {
                std::string err;
                if (!app.compPath.empty() && app.save(app.compPath, &err)) {
                    app.dirty = false;
                    ui.requestQuit = true;
                }
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            if (ImGui::Button("Don't save", ImVec2(90 * theme().uiScale, 0))) {
                app.discardAutosave();
                app.dirty = false;
                ui.requestQuit = true;
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            if (ImGui::Button("Cancel", ImVec2(90 * theme().uiScale, 0))) {
                app.restartAfterQuit = false;  // (a Restart from Preferences > Dev mode is called off too)
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }

        if (smoke::active()) {
            const int rc = smoke::tick(app, ui, ui.frameMs[(ui.frameIdx + 239) % 240]);
            if (rc >= 0) {
                scanResult = rc;
                break;
            }
        }
        if (opt.screenshot.empty())  // not mid-drag: the comp is changing under the mouse
            app.tickAutosave(ImGui::IsAnyItemActive() || ImGui::IsMouseDown(ImGuiMouseButton_Left) ||
                             ImGui::IsMouseDown(ImGuiMouseButton_Middle));
        mark("smoke test and autosave");
        ImGui::Render();
        mark("ImGui render");
        double buildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - frameStart).count();
        profBuildMax = std::max(profBuildMax, buildMs);
        app.pollTracking();
        app.pollML();
        aiTrackerPoll(app);
        mark("tracking and AI results");
        // a mouse button held (a handle, a knob or a pan being dragged): the viewer keeps up at a lower
        // resolution if it must; letting go renders full quality
        app.setGesture(ImGui::IsMouseDown(ImGuiMouseButton_Left) || ImGui::IsMouseDown(ImGuiMouseButton_Middle));
        app.applyEdits();
        ui::ScriptRunner::instance().pump(app);  // a Python script's requests (ScriptRunner.h)
        ui::McpService::instance().pump(app);    // an AI client's tool calls (McpService.h)
        ui::ScriptRunner::callbacks().pump(app, !ui::ScriptRunner::instance().running());  // init.py's callbacks
        // (--callbacks-script: the script runs once the callbacks are registered and waiting)
        const bool callbacksReady = opt.callbacksScript.empty() || !ui::ScriptRunner::callbacks().running() || ui::ScriptRunner::callbacks().idle();
        static bool buttonPressed = false;  // WELDER_TEST_PRESS_BUTTON=<node>:<label>, once the script is done
        if (!opt.runScript.empty() && !scriptStarted && callbacksReady) {
            scriptStarted = true;
            ui.showScriptEditor = true;
            if (!ui::ScriptRunner::instance().runFile(app, opt.runScript) && opt.quitAfterScript) {
                std::printf("SCRIPT could not start\n%s", ui::ScriptRunner::instance().output().c_str());
                ui.requestQuit = true;
            }
        } else if (scriptStarted && opt.quitAfterScript && ui::ScriptRunner::instance().running()) {
            // WELDER_TEST_SCRIPT_STOP=<s>: press Stop after s seconds (the test of a script that hangs)
            static const double stopAfter = std::getenv("WELDER_TEST_SCRIPT_STOP") ? std::atof(std::getenv("WELDER_TEST_SCRIPT_STOP")) : 0;
            static const auto t0 = std::chrono::steady_clock::now();
            if (stopAfter > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > stopAfter)
                ui::ScriptRunner::instance().stop();
        } else if (scriptStarted && opt.quitAfterScript && !ui::ScriptRunner::instance().running() && !ui.requestQuit &&
                   (!ui::ScriptRunner::callbacks().idle() || (ui::ScriptRunner::callbacks().running() && app.editsPending()))) {
            // the callbacks the script set off run first (its last edits must be in to set them off)
        } else if (scriptStarted && opt.quitAfterScript && !ui.requestQuit && !buttonPressed && std::getenv("WELDER_TEST_PRESS_BUTTON")) {
            buttonPressed = true;
            const std::string b = std::getenv("WELDER_TEST_PRESS_BUTTON");
            const size_t colon = b.find(':');
            if (!ui::runPythonButton(app, b.substr(0, colon), colon == std::string::npos ? "" : b.substr(colon + 1)))
                std::printf("BUTTON could not run\n");
        } else if (scriptStarted && opt.quitAfterScript && !ui::ScriptRunner::instance().running() && !ui.requestQuit) {
            const size_t before = app.comp ? app.comp->nodes.size() : 0;
            const bool couldUndo = app.canUndo();
            app.undo();
            for (int i = 0; i < 500 && app.editsPending(); ++i) {  // (a render may hold the comp for a moment)
                app.applyEdits();
                if (app.editsPending()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            std::printf("SCRIPT exit=%d nodes=%zu undo=%d after_undo_nodes=%zu dirty=%d\n", ui::ScriptRunner::instance().lastExitCode(),
                        before, (int)couldUndo, app.comp ? app.comp->nodes.size() : 0, (int)app.dirty);
            if (std::getenv("WELDER_TEST_DUMP_PARAMS") && app.comp)  // (the knobs after that undo)
                for (auto& n : app.comp->nodes)
                    if (n->type != "Viewer") std::printf("SCRIPT params %s %s\n", n->name.c_str(), n->params.data.dump().c_str());
            std::printf("SCRIPT output:\n%s\n", ui::ScriptRunner::instance().output().c_str());
            std::fflush(stdout);
            app.dirty = false;
            ui.requestQuit = true;
        }
        mark("applying edits");

        int fbw, fbh;
        glfwGetFramebufferSize(win, &fbw, &fbh);
        glViewport(0, 0, fbw, fbh);
        glClearColor(0.12f, 0.12f, 0.12f, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        if (!scanning) ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());  // the ID sweep needs no pixels
        if (!scanning && (ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable)) {
            // panels floating outside the main window: each draws (and swaps) its own window
            ImGui::UpdatePlatformWindows();
            ImGui::RenderPlatformWindowsDefault();
            glfwMakeContextCurrent(win);
            // Floating properties panels stay above Welder's other windows (the main one, a node graph
            // floated onto a second monitor...) while Welder is in front, and drop back when another
            // program is (#105).
            ImGuiPlatformIO& pio = ImGui::GetPlatformIO();
            bool appFocused = false;
            for (ImGuiViewport* v : pio.Viewports)
                if (auto* w = (GLFWwindow*)v->PlatformHandle; w && glfwGetWindowAttrib(w, GLFW_FOCUSED)) appFocused = true;
            for (ImGuiViewport* v : pio.Viewports) {
                auto* vp = (ImGuiViewportP*)v;
                auto* w = (GLFWwindow*)v->PlatformHandle;
                if (!w || w == win || !vp->Window || !std::strstr(vp->Window->Name, "###float_")) continue;
                if ((glfwGetWindowAttrib(w, GLFW_FLOATING) != 0) != appFocused) glfwSetWindowAttrib(w, GLFW_FLOATING, appFocused);
            }
        }
        mark("drawing (OpenGL)");
        if (frameCount % 60 == 0) {  // OpenGL errors (out of GPU memory...) go in the crash breadcrumbs
            for (int k = 0; k < 4; ++k) {
                const GLenum ge = glGetError();
                if (ge == GL_NO_ERROR) break;
                char m[64];
                std::snprintf(m, sizeof m, "OpenGL error 0x%x%s", ge, ge == 0x0505 ? " (out of GPU memory)" : "");
                crash::crumb(m);
            }
        }
        if (std::getenv("STRATA_GLDEBUG"))
            for (GLenum e = glGetError(); e != 0; e = glGetError()) std::fprintf(stderr, "GL error after the UI render 0x%x\n", e);

        ++frameCount;
        // The editor is up and drawing (a few frames, a few seconds: idle, it draws only ~2 a second):
        // this start worked.
        if (!startupMarked && frameCount >= 5 && glfwGetTime() - editorShownAt >= 3.0) {
            startupMarked = true;
            startupDone();
            crash::crumb("editor up");
        }
        if (static const char* tr = std::getenv("STRATA_TEST_RENDER"); tr && *tr && frameCount > 5) {
            static double lastPrint = 0;
            BatchStatus st = app.batchStatus();
            if (glfwGetTime() - lastPrint > 1.0 || !st.running) {
                lastPrint = glfwGetTime();
                std::printf("render: %d / %d  frame %g  %s  %s\n", st.done, st.total, st.current, st.currentNode.c_str(),
                            st.error.c_str());
                std::fflush(stdout);
            }
            if (!st.running) {
                for (auto& r : st.report) std::printf("report: %s\n", r.c_str());
                break;
            }
        }
        if (!opt.screenshot.empty()) {
            ViewResult r = app.result();
            bool done = !app.rendering() && !app.editsPending() && !app.texturesPending() && (app.viewed.empty() || r.serial > 0);
            settled = done ? settled + 1 : 0;
            if (opt.idScan && !keysTest && (scanning || (frameCount > 8 && settled > 4))) {  // (after any STRATA_TEST_KEYS steps)
                if (!scanning) {
                    scanning = true;
                    ImGui::GetIO().ConfigDebugHighlightIdConflicts = true;
                }
                const int cols = std::max(1, opt.width / opt.idScan), rows = std::max(1, opt.height / opt.idScan);
                if (std::getenv("STRATA_IDSCAN_TRACE") && scanIdx % 600 == 0)
                    std::fprintf(stderr, "idscan %d / %d (frame %d, %.1fs)\n", scanIdx, cols * rows * 3, frameCount, glfwGetTime());
                if (++scanIdx >= cols * rows * 3) {
                    std::printf("idscan: %zu ID conflict%s\n", conflicts.size(), conflicts.size() == 1 ? "" : "s");
                    scanResult = conflicts.empty() ? 0 : 3;
                    break;
                }
            } else if (frameCount > 8 && (settled > 4 || forceShot) && !pipeTest && !playTest && !altTest && !vclickTest && !deepHoverTest && !vdragTest && !sc3Test && !stabTest && !benchTest && !flowTest && !penTest && !markupTest && !vanishTest && !aiTest && !matchTest && !dragTest && !camTest && !swapTest && !exposeTest && !shakeTest && !alignTest && !altDragTest && !messTest && !panelDragTest && !actionsTest && !layersTest && !keysTest && !menuTest && !tmTest && !reTest && !pcTest && !runTest && !trackTest) {
                if (std::getenv("STRATA_TEST_OPEN")) std::fprintf(stderr, "OPENTEST viewed '%s'\n", app.viewed.c_str());
                bool ok = savePng(opt.screenshot, fbw, fbh);
                std::printf("%s %s (%dx%d)\n", ok ? "wrote" : "failed to write", opt.screenshot.c_str(), fbw, fbh);
                break;
            }
            if (frameCount > 2000 && !scanning && !holdTest && !benchTest && !aiTest && !aiTrackerTracking() && !aiTrackerDetecting()) {
                std::fprintf(stderr, "screenshot timed out\n");
                break;
            }
        }
        {  // the Performance panel's frame graph: this frame's own work
            mark("the rest");
            const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - frameWorkStart).count();
            const double nowS = ImGui::GetTime();
            if (frameCount > 3 && (ms >= ui.slowFrame.ms || nowS - ui.slowFrame.when > 2.0)) ui.slowFrame = {ms, nowS, ui.curParts};
            ui.frameMs[ui.frameIdx] = ms;
            ui.frameStamp[ui.frameIdx] = ImGui::GetTime();
            ui.frameIdx = (ui.frameIdx + 1) % 240;
        }
        if (!scanning) glfwSwapBuffers(win);
        // WELDER_DEBUG_FRAMES: the slowest UI frame each second (a stall shows as a long frame)
        if (static const bool dbgFrames = std::getenv("WELDER_DEBUG_FRAMES") != nullptr; dbgFrames) {
            using clk = std::chrono::steady_clock;
            static clk::time_point last = clk::now(), second = clk::now();
            static double worst = 0;
            static int frames = 0;
            const auto t = clk::now();
            static std::string worstParts;
            if (const double w = std::chrono::duration<double, std::milli>(t - frameWorkStart).count(); w > worst) {  // the frame's own work
                worst = w;
                worstParts.clear();
                for (auto& [part, ms] : ui.curParts) worstParts += " " + std::string(part) + " " + std::to_string(int(ms + 0.5f)) + ",";
            }
            last = t;
            ++frames;
            if (t - second > std::chrono::seconds(1)) {
                std::fprintf(stderr, "FRAMES %d/s, slowest frame's work %.0f ms (%s)\n", frames, worst, worstParts.c_str());
                second = t, worst = 0, frames = 0;
            }
        }
        if (profileUi) {  // STRATA_UI_PROFILE=1: UI-thread work per frame (excludes waiting for events)
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - frameStart).count();
            profMax = std::max(profMax, ms);
            profSum += ms;
            ++profFrames;
            uint64_t serial = app.result().serial;
            if (serial != profLastSerial) {
                ++profResults;
                profLastSerial = serial;
            }
            double now = glfwGetTime();
            if (now - profT0 >= 1.0) {
                std::fprintf(stderr,
                             "[ui] %d frames, avg %.1f ms, max %.1f ms (UI code max %.1f ms), %d viewer updates, last render %.0f ms\n",
                             profFrames, profSum / std::max(1, profFrames), profMax, profBuildMax, profResults,
                             app.lastRenderMs());
                profBuildMax = 0;
                profT0 = now;
                profMax = profSum = 0;
                profFrames = profResults = 0;
            }
        }

        std::string title = "Welder - " + (app.compPath.empty() ? std::string("untitled") : fs::path(app.compPath).filename().string()) +
                            (app.dirty ? " *" : "") + (app.devLabel.empty() ? "" : "  [dev: " + app.devLabel + "]");
        if (title != lastTitle) {
            glfwSetWindowTitle(win, title.c_str());
            lastTitle = title;
        }
    }

    watchdog::stop();  // (shutting down may take a while: not a freeze)
    setCinema(win, ui, false);  // the window as it was before cinema mode, to save
    if (restoreWindow) saveWindowState(win);
    startupDone();
    ui::ScriptRunner::instance().shutdown(app);  // a script still running is stopped
    ui::ScriptRunner::callbacks().shutdown(app);
    ui::McpService::instance().shutdown();
    ml::releaseWorker();  // the last Welder to quit stops the ML worker (it holds the models' memory)
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    tablet::shutdown();
    glfwDestroyWindow(win);
    glfwTerminate();
    if (app.restartAfterQuit) {  // Preferences > Dev mode > Restart: this program's (possibly new) file, the same comp
        std::vector<std::string> args{(fs::path(app.exeDir) / fs::path(argv[0]).filename()).string()};
#ifdef _WIN32
        if (fs::path(args[0]).extension().empty()) args[0] += ".exe";
#endif
        if (!app.compPath.empty()) args.push_back(app.compPath);
        std::string err;
        if (!Process::start(args, "", &err)) std::fprintf(stderr, "couldn't start Welder again: %s\n", err.c_str());
    }
    return scanResult;
}
