// Keyboard shortcuts, following the classic default hotkeys.
//
// As is standard, the panel under the mouse decides what a key does: B over the
// node graph inserts a Blur, B over the viewer shows the blue channel.
// shortcuts() is the reference table shown in Help > Keyboard Shortcuts; keys
// the .nk format has for features Welder doesn't have yet are listed as unavailable and
// say so in the status bar when pressed, instead of doing something else.
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <set>

#include "Keymap.h"
#include "Panels.h"
#include "core/Schema.h"
#include "imgui_internal.h"

namespace strata::ui {

// Rows with an id (the last field) are actions the user can give other keys (Keymap.h, Help >
// Keyboard Shortcuts): their keys here are the defaults. Rows without one are fixed (mouse
// gestures, the number-key families, keys a tool only takes while drawing).
const std::vector<Shortcut>& shortcuts() {
    static const std::vector<Shortcut> v = {
        // ---- Global
        {"Global", "Ctrl+N", "new comp", true, "global.new"},
        {"Global", "Ctrl+O", "open comp", true, "global.open"},
        {"Global", "Ctrl+S", "save", true, "global.save"},
        {"Global", "Ctrl+Shift+S", "save as", true, "global.save_as"},
        {"Global", "Alt+Shift+S", "save incremental: the next version (_v###), asking if it exists", true, "global.save_incremental"},
        {"Global", "Alt+Shift+1-9, 0", "open a recent script (File > Open Recent)", true},
        {"Global", "Ctrl+W", "close comp (new empty comp)", true, "global.close"},
        {"Global", "Ctrl+Q", "quit", true, "global.quit"},
        {"Global", "Ctrl+Z", "undo", true, "global.undo"},
        {"Global", "Ctrl+Y / Ctrl+Shift+Z", "redo", true, "global.redo"},
        {"Global", "Space", "maximize the panel under the mouse / restore", true, "global.maximize"},
        {"Global", "`", "cinema mode over the viewer: the image alone, full screen (again or Esc goes back); over another panel: maximize it", true, "global.cinema"},
        {"Global", "Alt+G", "go to frame", true, "global.goto_frame"},
        {"Global", "F5", "render all Write nodes", true, "global.render_all"},
        {"Global", "F7", "render selected Write nodes", true, "global.render_selected"},
        {"Global", "Ctrl+P", "toggle proxy mode", true, "global.proxy"},
        {"Global", "Ctrl+Shift+P", "toggle pixel aspect ratio", false},
        {"Global", "F12", "clear cached images (buffers)", true, "global.clear_caches"},
        {"Global", "Shift+F12", "reset the workspace (every panel back in its default place)", true, "global.reset_workspace"},
        {"Global", "Shift+F1-F6", "switch to a saved workspace (Workspace > Save Workspace; Shift+F1: Compositing)", true},
        {"Global", "Shift+S", "preferences", true, "global.preferences"},
        {"Global", "Ctrl+I", "a new viewer (its own Viewer node and panel)", true, "global.new_viewer"},
        {"Global", "Space (hold)", "right-click menu", false},
        // ---- Node Graph
        {"Node Graph", "Tab", "create a node by name", true, "graph.create"},
        {"Node Graph", "/ / Ctrl+F", "find a node by name", true, "graph.find"},
        {"Node Graph", "B", "insert Blur", true, "node.blur"},
        {"Node Graph", "C", "insert ColorCorrect", true, "node.colorcorrect"},
        {"Node Graph", "G", "insert Grade", true, "node.grade"},
        {"Node Graph", "M", "insert Merge", true, "node.merge"},
        {"Node Graph", "T", "insert Transform", true, "node.transform"},
        {"Node Graph", "W", "insert Write", true, "node.write"},
        {"Node Graph", "R", "insert Read", true, "node.read"},
        {"Node Graph", "K", "insert Copy", true, "node.copy"},
        {"Node Graph", "O", "insert Roto", true, "node.roto"},
        {"Node Graph", "P", "insert RotoPaint", true, "node.rotopaint"},
        {"Node Graph", ".", "insert a Dot", true, "node.dot"},
        {"Node Graph", "Shift+(node key)", "create the node in a new branch", true},
        {"Node Graph", "0-9", "view the selected node in that viewer input (nothing selected: switch input)", true},
        {"Node Graph", "Enter / NumEnter", "open properties of the selected nodes", true, "graph.properties"},
        {"Node Graph", "Delete / Backspace", "delete the selected nodes", true, "graph.delete"},
        {"Node Graph", "D", "disable / enable the selected nodes", true, "graph.disable"},
        {"Node Graph", "N", "rename the selected node", true, "graph.rename"},
        {"Node Graph", "Ctrl+G", "group the selected nodes", true, "graph.group"},
        {"Node Graph", "Ctrl+Alt+G", "expand the selected group", true, "graph.ungroup"},
        {"Node Graph", "Ctrl+Enter / Ctrl+NumEnter", "open the selected group (nothing selected: up a level)", true, "graph.enter_group"},
        {"Node Graph", "I", "info about the selected node", true, "graph.info"},
        {"Node Graph", "S", "project settings", true, "graph.project_settings"},
        {"Node Graph", "F", "fit selected nodes (or all) in the panel", true, "graph.fit"},
        {"Node Graph", "= / Shift+= / Num+", "zoom in", true, "graph.zoom_in"},
        {"Node Graph", "- / Num-", "zoom out", true, "graph.zoom_out"},
        {"Node Graph", "Ctrl+1-9, Ctrl+0", "zoom to 100%-900%, 1000%", true},
        {"Node Graph", "Alt+1-9, Alt+0", "zoom to 100%, 50%, 33% ... 10%", true},
        {"Node Graph", "Up", "select the upstream node", true, "graph.select_up"},
        {"Node Graph", "Down", "select the downstream node", true, "graph.select_down"},
        {"Node Graph", "Alt+Up", "version up the file of the selected Read/Write", true, "graph.version_up"},
        {"Node Graph", "Alt+Down", "version down the file of the selected Read/Write", true, "graph.version_down"},
        {"Node Graph", "Ctrl+A", "select all", true, "graph.select_all"},
        {"Node Graph", "Ctrl+C", "copy nodes", true, "graph.copy"},
        {"Node Graph", "Ctrl+X", "cut nodes", true, "graph.cut"},
        {"Node Graph", "Ctrl+V", "paste nodes (also nodes copied in another .nk app)", true, "graph.paste"},
        {"Node Graph", "Alt+C", "duplicate the selected nodes", true, "graph.duplicate"},
        {"Node Graph", "Alt+B", "duplicate and branch", true, "graph.duplicate_branch"},
        {"Node Graph", "Ctrl+D", "disconnect the selected nodes from their inputs", true, "graph.disconnect"},
        {"Node Graph", "Shift+X", "swap A and B inputs", true, "graph.swap_ab"},
        {"Node Graph", "Y", "connect the first selected node to the output of the second", true, "graph.connect"},
        {"Node Graph", "Shift+Y", "connect the second selected node to the output of the first", true, "graph.connect_reverse"},
        {"Node Graph", "\\", "snap all nodes to the grid", true, "graph.snap_all"},
        {"Node Graph", "Shift+\\", "snap the selected nodes to the grid", true, "graph.snap_selected"},
        {"Node Graph", "L / Alt+Shift+A", "tidy: lay out the selected nodes (or all) as a clean tree, in the graph's flow", true, "graph.tidy"},
        {"Node Graph", "Alt+T", "thumbnail on / off for the selected nodes (any node; the Node tab has it too)", true, "graph.thumbnails"},
        {"Node Graph", "drag a pipe into empty space", "the node search: the node made there is wired to the pipe", true},
        {"Node Graph", "click a port, click a node", "connect them (for nodes far apart; Esc cancels)", true},
        {"Node Graph", "Ctrl+right-click a pipe", "disconnect it", true},
        {"Node Graph", "Ctrl+click an output", "its layers: view one in the viewer, or add a ChannelOps that takes it out as RGBA (also right-click > Layers...)", true},
        {"Node Graph", "double-click a backdrop", "its body: collapse it; its title: title, label size, colour", true},
        {"Node Graph", "drop a node on a backdrop's edge", "the backdrop grows round it (Shift+Ctrl held: it doesn't)", true},
        {"Node Graph", "Middle-drag", "pan (Alt+drag too, when Preferences > Alt+drag cuts pipes is off)", true},
        {"Node Graph", "Alt+drag across pipes", "cut every pipe the stroke crosses (Preferences > Node Graph); Alt+drag a node: copies of the selection", true},
        {"Node Graph", "Ctrl while dragging a node", "no snapping into line with its pipes (a Dot made with Ctrl+drag snaps until Ctrl is pressed again)", true},
        {"Node Graph", "Shift+A", "insert AddMix", false},
        {"Node Graph", "Alt+K / Alt+Shift+K", "clone / declone", false},
        {"Node Graph", "U / Shift+U / Alt+U", "splay", false},
        {"Node Graph", "Ctrl+B", "toggle node buffer", false},
        // ---- Viewer
        {"Viewer", "R", "red (press again for RGB)", true, "viewer.red"},
        {"Viewer", "G", "green (press again for RGB)", true, "viewer.green"},
        {"Viewer", "B", "blue (press again for RGB)", true, "viewer.blue"},
        {"Viewer", "A", "alpha (press again for RGB)", true, "viewer.alpha"},
        {"Viewer", "Y / Shift+L", "luminance", true, "viewer.luminance"},
        {"Viewer", "M", "matte: alpha as a red overlay", true, "viewer.matte"},
        {"Viewer", "F", "fit image", true, "viewer.fit"},
        {"Viewer", "H", "fill viewer with image", true, "viewer.fill"},
        {"Viewer", "= / Shift+= / Num+", "zoom in", true, "viewer.zoom_in"},
        {"Viewer", "- / Num-", "zoom out", true, "viewer.zoom_out"},
        {"Viewer", "Ctrl+1-9, Ctrl+0 / Alt+1-9, Alt+0", "zoom presets", true},
        {"Viewer", ",", "gain down", true, "viewer.gain_down"},
        {"Viewer", ".", "gain up", true, "viewer.gain_up"},
        {"Viewer", "Q", "show / hide all overlays: roto shapes, transform handles, trackers, format and bbox", true, "viewer.overlays"},
        {"Viewer", "Shift+O", "overscan: show or hide the pixels outside the format box", true, "viewer.overscan"},
        {"Viewer", "D", "dual view: the image twice, side by side, then stacked, then off", true, "viewer.dual"},
        {"Viewer", "Shift+D", "dual view: cycle the second copy's channels (also B's when comparing side by side)", true, "viewer.dual_channels"},
        {"Viewer", "Shift+Ctrl+drag", "pixel analyzer region (with Analyze on in the toolbar)", true},
        {"Viewer", "Shift+rotate", "rotation handles snap to 5 degree steps", true},
        {"Viewer", "S", "viewer settings", true, "viewer.settings"},
        {"Viewer", "P", "pause updates", true, "viewer.pause"},
        {"Viewer", "U", "update once while paused", true, "viewer.update"},
        {"Viewer", "0-9", "connect the selected node to that viewer pipe and view it (nothing selected: switch to that pipe)", true},
        {"Viewer", "Shift+0-9", "the B buffer: compare against that pipe (the selected node goes into it)", true},
        {"Viewer", "W", "wipe on / off (A against B)", true, "viewer.wipe"},
        {"Viewer", "Backspace", "previous connected viewer pipe", true, "viewer.previous_pipe"},
        {"Viewer", "Alt+drag, middle-drag", "pan", true},
        {"Viewer", "Alt+W", "region of interest", false},
        {"Viewer", "Ctrl+click", "sample a pixel (the readout follows the mouse already)", false},
        // ---- Playback (over the viewer and the timeline)
        {"Playback", "Left", "previous frame", true, "playback.prev_frame"},
        {"Playback", "Right", "next frame", true, "playback.next_frame"},
        {"Playback", "Shift+Left", "back 10 frames (the timeline's increment)", true, "playback.back10"},
        {"Playback", "Shift+Right", "forward 10 frames (the timeline's increment)", true, "playback.forward10"},
        {"Playback", "Alt+Left", "previous keyframe", true, "playback.prev_key"},
        {"Playback", "Alt+Right", "next keyframe", true, "playback.next_key"},
        {"Playback", "Ctrl+Left", "halfway to the previous keyframe or the start", true, "playback.half_back"},
        {"Playback", "Ctrl+Right", "halfway to the next keyframe or the end", true, "playback.half_forward"},
        {"Playback", "Home", "in point (or first frame)", true, "playback.first"},
        {"Playback", "End", "out point (or last frame)", true, "playback.last"},
        {"Playback", "L", "play forward (again: stop)", true, "playback.forward"},
        {"Playback", "J", "play backward (again: stop)", true, "playback.backward"},
        {"Playback", "K", "stop", true, "playback.stop"},
        {"Playback", "I", "in point at this frame (again on the same frame: off)", true, "playback.in"},
        {"Playback", "O", "out point at this frame (again on the same frame: off)", true, "playback.out"},
        // ---- Roto (over the viewer while a Roto node's properties are open)
        {"Roto", "V", "draw tools: Bezier, B-spline, Ellipse, Rectangle ... (cycle)", true, "roto.draw_tools"},
        {"Roto", "N", "RotoPaint: brush / eraser", true, "roto.brush"},
        {"Roto", "C", "RotoPaint: clone / reveal / repair", true, "roto.clone"},
        {"Roto", "X", "RotoPaint: blur / sharpen / smear", true, "roto.blur"},
        {"Roto", "D", "RotoPaint: dodge / burn", true, "roto.dodge"},
        {"Roto", "drag, Shift+drag", "paint tools: paint / resize the brush", true},
        {"Roto", "Shift+X", "RotoPaint: swap the brush colour and the second colour", true, "roto.swap_colours"},
        {"Roto", "Ctrl+click", "clone: set the source", true},
        {"Roto", "drag the jack", "move the shape's transform (handle: rotate)", true},
        {"Roto", "click / click-drag", "Bezier: add a point / add a point and pull its tangents", true},
        {"Roto", "click the first point, Enter", "close the Bezier", true},
        {"Roto", "Backspace / Esc", "while drawing: remove the last point / cancel", true},
        {"Roto", "Shift+drag", "Ellipse / Rectangle: circle / square", true},
        {"Roto", "drag a point / tangent", "move it (Ctrl breaks the tangent)", true},
        {"Roto", "Ctrl+drag a point", "pull out that point's own feather", true},
        {"Roto", "click a curve or inside a shape", "select the shape (drag to move it)", true},
        {"Roto", "Ctrl+Alt+click on a curve", "insert a point", true},
        {"Roto", "Z", "smooth the selected points (Power Roto X-spline points: smooth)", true, "roto.smooth"},
        {"Roto", "Shift+Z", "cusp the selected points (Power Roto X-spline points: corner)", true, "roto.cusp"},
        {"Roto", "Shift+B", "Power Roto: the selected X-spline points become B-spline points", true, "roto.bspline_points"},
        {"Roto", "Delete", "delete the selected points", true},
        {"Roto", "Ctrl+A", "select all points", true, "roto.select_all"},
        {"Roto", "Ctrl+C", "copy the selected points", true, "roto.copy_points"},
        {"Roto", "Ctrl+V", "paste points onto the current shape at this frame", true, "roto.paste_points"},
        {"Roto", "E", "push the selected points' feather out", true, "roto.feather_out"},
        {"Roto", "Shift+E", "pull the selected points' feather in", true, "roto.feather_in"},
        {"Roto", "Alt+S", "Power Roto: snap the selected points to edges in the picture", true, "roto.snap_edges"},
        {"Roto", "Shift+drag", "Power Roto reshape tools: the radius", true},
        // ---- Tracker (over the viewer while a Tracker's properties are open; the PlanarTracker too)
        {"Tracker", "Ctrl+Alt+click (or add track + click)", "add a track", true},
        {"Tracker", "drag a track", "move it: a keyframe here, and keyframe tracking to the keyframes either side", true},
        {"Tracker", "Ctrl+drag a track", "offset it: the pattern moves onto another feature, the track point stays", true},
        {"Tracker", "drag a box corner", "resize the pattern or search box", true},
        {"Tracker", "Z", "track backward to the start", true, "tracker.back_all"},
        {"Tracker", "X", "track backward one frame", true, "tracker.back_one"},
        {"Tracker", "C", "track forward one frame", true, "tracker.forward_one"},
        {"Tracker", "V", "track forward to the end", true, "tracker.forward_all"},
        {"Tracker", "Shift+C", "key track between the keyframes around this frame", true, "tracker.key_between"},
        {"Tracker", "Shift+V", "key track all keyframes", true, "tracker.key_all"},
        {"Tracker", "Ctrl+A", "select all tracks", true, "tracker.select_all"},
        {"Tracker", "Delete", "delete the selected tracks", true},
        {"Tracker", "Esc", "stop tracking", true},
        {"VanishingCamera", "drag on the image", "draw a line along the current axis; drag its ends or middle to adjust", true},
        {"VanishingCamera", "1 / 2 / 3", "new lines along X / Y (up) / Z", true},
        {"VanishingCamera", "Delete / Backspace", "remove the line under the mouse", true},
        {"PlanarTracker", "Ctrl+Alt+click, then clicks", "draw the region (first point or Enter closes, Esc cancels)", true},
        {"PlanarTracker", "drag a region point / surface corner", "adjust it (any frame)", true},
        {"PlanarTracker", "Tracker keys", "track backward to the start / one frame / forward one frame / to the end (Z / X / C / V by default)", true},
        {"CameraTracker", "click / drag a box", "select tracks (Shift adds, Ctrl removes)", true},
        {"CameraTracker", "Delete", "delete the selected tracks", true},
        {"CameraTracker", "Esc", "stop tracking / solving", true},
        {"3D viewer", "Tab", "switch the Viewer between 2D and 3D", true, "v3d.toggle"},
        {"3D viewer", "Alt + left drag", "tumble (Blender style mouse: middle drag)", true},
        {"3D viewer", "Alt + middle drag", "track (Blender style mouse: Shift + middle drag)", true},
        {"3D viewer", "Alt + right drag / wheel", "dolly (Blender style mouse: Ctrl + middle drag)", true},
        {"3D viewer", "F", "frame the selection", true, "v3d.frame_selected"},
        {"3D viewer", "A", "frame everything", true, "v3d.frame_all"},
        {"3D viewer", "click / drag a box", "select (Shift toggles, Ctrl removes)", true},
        {"3D viewer", "Q", "select tool", true, "v3d.select"},
        {"3D viewer", "W", "move tool", true, "v3d.move"},
        {"3D viewer", "E", "rotate tool", true, "v3d.rotate"},
        {"3D viewer", "R", "scale tool", true, "v3d.scale"},
        {"3D viewer", "= / Shift+= / Num+", "manipulator bigger", true, "v3d.manip_bigger"},
        {"3D viewer", "- / Num-", "manipulator smaller", true, "v3d.manip_smaller"},
        {"3D viewer", "S", "key translate, rotate and scale of the selection", true, "v3d.key_all"},
        {"3D viewer", "Shift+W", "key translate", true, "v3d.key_translate"},
        {"3D viewer", "Shift+E", "key rotate", true, "v3d.key_rotate"},
        {"3D viewer", "Shift+R", "key scale", true, "v3d.key_scale"},
        {"3D viewer", "L", "move / rotate along world or local (the object's own) axes", true, "v3d.local"},
        {"3D viewer", "V", "quad view: top, persp, side and the camera", true, "v3d.quad"},
        {"3D viewer", "P", "Scene3D: select points (box or lasso; Shift adds, Ctrl removes, Esc clears)", true, "v3d.points"},
        {"3D viewer", "C", "Scene3D: drag a card on the plane of the selected points", true, "v3d.card"},
        {"3D viewer", "Delete", "Scene3D: delete the card being edited", true},
        {"3D viewer", "4", "wireframe", true, "v3d.wireframe"},
        {"3D viewer", "5", "shaded", true, "v3d.shaded"},
        {"3D viewer", "6", "textured", true, "v3d.textured"},
        // ---- Properties
        {"Properties", "Ctrl+Shift+A", "close all panels", true, "props.close_all"},
        {"Properties", "Ctrl+Enter / Ctrl+NumEnter", "close the top panel", true, "props.close_top"},
        {"Properties", "Tab / Shift+Tab", "next / previous field", true},
    };
    return v;
}

namespace {

bool mods(bool ctrl, bool shift, bool alt) {
    ImGuiIO& io = ImGui::GetIO();
    return io.KeyCtrl == ctrl && io.KeyShift == shift && io.KeyAlt == alt;
}
// Key pressed with exactly these modifiers.
bool key(ImGuiKey k, bool ctrl = false, bool shift = false, bool alt = false, bool repeat = false) {
    return mods(ctrl, shift, alt) && ImGui::IsKeyPressed(k, repeat);
}

void unavailable(App& app, const char* what) { app.message(std::string(what) + " isn't available in Welder yet"); }

// Keyframe times of the nodes whose panels are open (for Alt/Ctrl+arrows).
std::vector<double> keyTimes(App& app) {
    std::set<double> t;
    std::function<void(const json&)> collect = [&](const json& v) {
        if (params::isAnimated(v)) {
            for (auto& k : v["keys"]) t.insert(k[0].get<double>());
        } else if (v.is_object() && v.contains("anim") && v["anim"].is_array()) {  // roto shape keys
            for (auto& k : v["anim"])
                if (k.is_array() && !k.empty() && k[0].is_number()) t.insert(k[0].get<double>());
            for (auto& e : v) collect(e);
        } else if (v.is_array() || v.is_object()) {
            for (auto& e : v) collect(e);
        }
    };
    for (auto& p : app.panels)
        if (Node* n = app.node(p)) collect(n->params.data);
    return {t.begin(), t.end()};
}

void setFrame(App& app, double f) {
    auto [first, last] = app.visibleRange();
    f = std::clamp(std::round(f), first, last);
    if (f != app.frame) {
        app.frame = f;
        app.requestView();
    }
}

// Save, then save again as the next _v### version.
// Digit keys 0-9 (top row and keypad).
int digitPressed(bool ctrl, bool shift, bool alt) {
    for (int k = 0; k <= 9; ++k)
        if (key((ImGuiKey)(ImGuiKey_0 + k), ctrl, shift, alt) || key((ImGuiKey)(ImGuiKey_Keypad0 + k), ctrl, shift, alt)) return k;
    return -1;
}

float zoomPreset(int d, bool in) {
    if (in) return d == 0 ? 10.0f : (float)d;      // Ctrl: 100% .. 900%, 0 = 1000%
    return d == 0 ? 0.1f : d == 1 ? 1.0f : 1.0f / d;  // Alt: 100%, 50%, 33% .. 10%
}

// Number keys: the selected node goes into that pipe of the active viewer and is shown (A), or
// with Shift becomes the B buffer; with nothing selected, switch to what that pipe already has.
void viewSlot(App& app, int k, bool asB = false) {
    std::string sel;
    if (app.selection.size() == 1) {
        sel = *app.selection.begin();
        if (Node* n = app.node(sel); !n || n->type == "Viewer") sel.clear();
    }
    Node* v = app.viewerNode();
    if (sel.empty() && v && !v->input(App::pipeIndex(k))) {
        app.message("viewer pipe " + std::to_string(k) + " is empty: select a node and press " + (asB ? "Shift+" : "") + std::to_string(k));
        return;
    }
    if (asB && v && sel.empty() && (int)v->params.num("b_pipe", 0, -1) == k) {  // the same B again: compare off
        app.setViewerParam(v->name, "b_pipe", -1);
        return;
    }
    app.viewPipe(k, sel, asB);
}

void openRender(App& app, UiState& ui, bool selectedOnly) { openRenderDialog(app, ui, selectedOnly); }

}  // namespace

// I / O (and the timeline's I / O buttons): set the in / out point at this frame; on the frame
// that already is the in (out) point, take it off again (back to the start / end of the range).
void toggleInOut(App& app, bool in) {
    const double fr = std::round(app.frame);
    const auto vis = app.visibleRange();
    const auto& pr = app.comp->project;
    const bool clear = pr.hasInOut && (in ? pr.inPoint == fr && fr != vis.first : pr.outPoint == fr && fr != vis.second);
    app.edit([fr, in, vis, clear](Comp& c) {
        auto& p = c.project;
        if (!p.hasInOut) {
            p.inPoint = vis.first;
            p.outPoint = vis.second;
        }
        if (clear) {
            if (in) p.inPoint = vis.first;
            else p.outPoint = vis.second;
        } else if (in) {
            p.inPoint = fr;
            if (p.outPoint < fr) p.outPoint = vis.second;  // an in point after the out point: the out point goes
        } else {
            p.outPoint = fr;
            if (p.inPoint > fr) p.inPoint = vis.first;
        }
        // neither set any more: no in / out at all
        p.hasInOut = !(p.inPoint <= vis.first && p.outPoint >= vis.second);
    });
    app.message(std::string(in ? "in point " : "out point ") + (clear ? "off" : std::to_string((int)fr)));
}


void handleHotkeys(App& app, UiState& ui) {
    ImGuiIO& io = ImGui::GetIO();
    if (ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId)) return;
    const bool typing = io.WantTextInput;
    if (std::getenv("STRATA_KEYDEBUG"))
        for (int k = ImGuiKey_NamedKey_BEGIN; k < ImGuiKey_NamedKey_END; ++k)
            if (ImGui::IsKeyPressed((ImGuiKey)k, false))
                std::fprintf(stderr, "key %s ctrl=%d shift=%d alt=%d panel=%s typing=%d frame=%d\n", ImGui::GetKeyName((ImGuiKey)k),
                             io.KeyCtrl, io.KeyShift, io.KeyAlt, ui.hoverPanel.c_str(), typing, ImGui::GetFrameCount());
    const std::string& panel = ui.hoverPanel;

    // ---- global (file operations work even while typing in a field)
    if (keymap::act("global.new", false, true)) { ui.dropOpenComp = kNewComp; return; }  // (asks about unsaved changes)
    if (keymap::act("global.open", false, true)) { ui.menuAction = "open"; return; }
    if (keymap::act("global.save", false, true)) { ui.menuAction = "save"; return; }
    if (keymap::act("global.save_as", false, true)) { ui.menuAction = "saveas"; return; }
    if (keymap::act("global.quit", false, true)) { ui.requestQuit = true; return; }
    if (keymap::act("global.close", false, true)) { ui.dropOpenComp = kNewComp; return; }
    if (typing) return;  // everything else would steal keystrokes from text fields

    if (keymap::act("global.undo")) { app.undo(); return; }
    if (keymap::act("global.redo")) { app.redo(); return; }
    if (keymap::act("global.save_incremental")) { ui.menuAction = "saveinc"; return; }  // Save Incremental
    for (int i = 0; i < 10; ++i)  // Alt+Shift+1..9, 0: the recent scripts (the classic keys)
        if (key((ImGuiKey)(ImGuiKey_0 + (i + 1) % 10), false, true, true)) {
            if (i < (int)app.recentFiles.size()) ui.dropOpenComp = app.recentFiles[i];  // asks about unsaved changes
            return;
        }
    if (keymap::act("global.goto_frame")) { ui.openGotoFrame = true; return; }
    if (keymap::act("global.render_all")) { openRender(app, ui, false); return; }
    if (keymap::act("global.render_selected")) { openRender(app, ui, true); return; }
    if (keymap::act("global.proxy")) {
        bool pm = !app.comp->project.proxyMode;
        app.edit([pm](Comp& c) { c.project.proxyMode = pm; });
        app.message(pm ? "proxy mode on" : "proxy mode off");
        return;
    }
    if (keymap::act("global.reset_workspace")) { ui.resetWorkspace = true; return; }
    for (int i = 0; i < kWorkspaceSlots; ++i)  // Shift+F1-F6: the saved workspaces (#103)
        if (key((ImGuiKey)(ImGuiKey_F1 + i), false, true)) { ui.loadWorkspace = i + 1; return; }
    if (ui.cinema && key(ImGuiKey_Escape)) { ui.toggleCinema = true; return; }
    if (keymap::act("global.clear_caches")) { app.clearCaches(); return; }
    if (key(ImGuiKey_Space) && ImGui::GetFrameCount() - ui.imageGen.sheetHoverFrame <= 1) {  // ImageGen: 1:1 take
        ui.imageGen.spaceToggle = true;
        return;
    }
    if (keymap::act("global.maximize")) { ui.toggleMaximize = panel.empty() ? std::string("Viewer") : panel; return; }
    if (keymap::act("global.preferences")) { ui.showPrefs = true; return; }
    if (keymap::act("global.new_viewer")) { ui.newViewer = app.newViewer(); return; }
    // ` over the viewer: cinema mode, the image alone on the whole screen (#145); over another panel it maximizes it
    if (keymap::act("global.cinema") && (ui.cinema || panel == "Viewer" || panel.empty())) { ui.toggleCinema = true; return; }
    if (keymap::act("global.cinema") && panel != "Node Graph") { ui.toggleMaximize = panel.empty() ? std::string("Viewer") : panel; return; }

    // ---- frame navigation and playback (viewer and timeline)
    if (panel == "Viewer" || panel == "Timeline") {
        auto keys = keyTimes(app);
        double f = app.frame;
        auto [inF, outF] = app.playRange();
        if (keymap::act("playback.next_frame", true)) { setFrame(app, f + 1); return; }
        if (keymap::act("playback.prev_frame", true)) { setFrame(app, f - 1); return; }
        if (keymap::act("playback.forward10", true)) { setFrame(app, f + ui.frameIncrement); return; }
        if (keymap::act("playback.back10", true)) { setFrame(app, f - ui.frameIncrement); return; }
        if (keymap::act("playback.next_key", true)) {
            auto it = std::upper_bound(keys.begin(), keys.end(), f);
            if (it != keys.end()) setFrame(app, *it);
            return;
        }
        if (keymap::act("playback.prev_key", true)) {
            auto it = std::lower_bound(keys.begin(), keys.end(), f);
            if (it != keys.begin()) setFrame(app, *std::prev(it));
            return;
        }
        if (keymap::act("playback.half_forward", true)) {
            auto it = std::upper_bound(keys.begin(), keys.end(), f);
            double target = it != keys.end() ? *it : app.visibleRange().second;
            setFrame(app, std::ceil((f + target) / 2));
            return;
        }
        if (keymap::act("playback.half_back", true)) {
            auto it = std::lower_bound(keys.begin(), keys.end(), f);
            double target = it != keys.begin() ? *std::prev(it) : app.visibleRange().first;
            setFrame(app, std::floor((f + target) / 2));
            return;
        }
        if (keymap::act("playback.first")) { setFrame(app, inF); return; }
        if (keymap::act("playback.last")) { setFrame(app, outF); return; }
        // L / J play forwards / backwards; pressed again while playing that way, they stop (#149). K stops too.
        if (keymap::act("playback.forward")) {
            if (app.playing && app.playDir == 1) app.playing = false;
            else { app.playDir = 1; app.playing = true; }
            return;
        }
        if (keymap::act("playback.backward")) {
            if (app.playing && app.playDir == -1) app.playing = false;
            else { app.playDir = -1; app.playing = true; }
            return;
        }
        if (keymap::act("playback.stop")) { app.playing = false; return; }
        if (keymap::act("playback.in")) { toggleInOut(app, true); return; }
        if (keymap::act("playback.out")) { toggleInOut(app, false); return; }
    }

    // ---- viewer
    if (panel == "Viewer") {
        // keys over a viewer that isn't the active one act on it: it becomes active
        if (!ui.hoverViewer.empty() && ui.hoverViewer != app.activeViewer) activateViewer(app, ui, ui.hoverViewer);
        if (keymap::act("v3d.toggle")) {
            bool on = viewer3DActive(app, ui);
            ui.v3d.on = !on;
            ui.v3d.force2D = on;
            return;
        }
        if (viewer3DHotkeys(app, ui)) return;
        if (viewer3DActive(app, ui)) {
            // in 3D the 2D tools' keys don't apply; the rest (frame, playback) still do
        }
        if (trackerHotkeys(app, ui)) return;
        if (planarHotkeys(app, ui)) return;
        if (vanishCamHotkeys(app, ui)) return;  // 1 2 3 pick the axis, Delete removes the line under the mouse
        if (camTrackerHotkeys(app, ui)) return;  // same keys for the PlanarTracker  // Z X C V track, Esc stops, while a Tracker is open
        if (rotoHotkeys(app, ui)) return;
        if (markupHotkeys(app, ui)) return;  // Delete / Backspace remove the selected item, Esc drops it  // roto tools take V, Z, Delete, Enter... while a Roto is open (never Q: overlays)
        ViewerState& v = ui.viewer;
        auto toggle = [&](int ch) { v.channel = v.channel == ch ? 0 : ch; };
        if (keymap::act("viewer.red")) { toggle(1); return; }
        if (keymap::act("viewer.green")) { toggle(2); return; }
        if (keymap::act("viewer.blue")) { toggle(3); return; }
        if (keymap::act("viewer.alpha")) { toggle(4); return; }
        if (keymap::act("viewer.luminance")) { toggle(5); return; }
        if (keymap::act("viewer.matte")) { v.matte = !v.matte; return; }
        if (keymap::act("viewer.fit")) { v.fitPending = true; return; }
        if (keymap::act("viewer.fill")) {
            const Format& fmt = v.res.format;
            if (fmt.width > 0 && fmt.height > 0) {
                v.zoom = std::max(v.viewSize.x / fmt.width, v.viewSize.y / fmt.height);
                v.pan = ImVec2(fmt.width * 0.5f, fmt.height * 0.5f);
            }
            return;
        }
        if (keymap::act("viewer.zoom_in", true)) { v.zoom = std::min(64.0f, v.zoom * 2); return; }
        if (keymap::act("viewer.zoom_out", true)) {
            v.zoom = std::max(0.02f, v.zoom / 2);
            return;
        }
        int d;
        if ((d = digitPressed(true, false, false)) >= 0) { v.zoom = zoomPreset(d, true); return; }
        if ((d = digitPressed(false, false, true)) >= 0) { v.zoom = zoomPreset(d, false); return; }
        if (keymap::act("viewer.gain_down", true)) { v.fstop -= 0.5f; return; }
        if (keymap::act("viewer.gain_up", true)) { v.fstop += 0.5f; return; }
        if (keymap::act("viewer.overlays")) { v.overlays = !v.overlays; return; }
        if (keymap::act("viewer.overscan")) { v.overscan = !v.overscan; return; }
        if (keymap::act("viewer.dual")) { v.dual = (v.dual + 1) % 3; v.fitPending = true; return; }
        if (keymap::act("viewer.dual_channels")) { v.channelB = v.channelB >= 5 ? -1 : v.channelB + 1; return; }
        if (keymap::act("viewer.settings")) { v.openSettings = true; return; }
        if (keymap::act("viewer.pause")) { app.viewPaused = !app.viewPaused; if (!app.viewPaused) app.requestView(); return; }
        if (keymap::act("viewer.update")) { app.requestView(true); return; }
        if (keymap::act("viewer.previous_pipe")) {  // the previous connected pipe
            if (Node* vn = app.viewerNode()) {
                const int cur = App::pipeIndex((int)vn->params.num("a_pipe", 0, 1));
                for (int step = 1; step <= 10; ++step) {
                    const int i = (cur - step + 10) % 10;
                    if (vn->input(i)) { app.viewPipe((i + 1) % 10, ""); break; }
                }
            }
            return;
        }
        if ((d = digitPressed(false, false, false)) >= 0) { viewSlot(app, d); return; }
        if ((d = digitPressed(false, true, false)) >= 0) { viewSlot(app, d, true); return; }
        if (keymap::act("viewer.wipe")) {  // wipe on / off (B: the last one, else the next connected pipe)
            if (Node* vn = app.viewerNode()) {
                const bool on = vn->params.str("compare", "off") != "off";
                if (!on && (int)vn->params.num("b_pipe", 0, -1) < 0) {
                    const int a = App::pipeIndex((int)vn->params.num("a_pipe", 0, 1));
                    for (int step = 1; step < 10; ++step)
                        if (vn->input((a + step) % 10)) { app.setViewerParam(vn->name, "b_pipe", ((a + step) % 10 + 1) % 10); break; }
                }
                app.setViewerParam(vn->name, "compare", on ? "off" : "wipe");
            }
            return;
        }
        if (key(ImGuiKey_W, false, false, true)) { unavailable(app, "Region of interest"); return; }
        return;
    }

    if (panel == "Timeline") return;

    // ---- properties bin
    if (panel == "Properties") {
        if (keymap::act("props.close_all")) { app.panels.clear(); return; }
        if (keymap::act("props.close_top")) {
            if (!app.panels.empty()) app.panels.pop_front();
            return;
        }
        return;
    }

    // ---- node graph (also the default when the mouse is over the node toolbar)
    if (panel == "Node Graph" || panel == "Nodes") {
        GraphState& g = ui.graph;
        if (g.hovered) {
            g.createAt = g.mouseGraph;
            g.createAtValid = true;
        }
        if (keymap::act("graph.create")) { g.openTab = true; return; }
        if (keymap::act("graph.find")) { g.openFind = true; return; }  // (Ctrl+F too: issue #10)
        // Node hotkeys; Shift creates the node in a new branch.
        struct NK { const char* id; const char* type; };
        const NK nodeKeys[] = {{"node.blur", "Blur"},           {"node.colorcorrect", "ColorCorrect"}, {"node.grade", "Grade"},
                               {"node.merge", "Merge"},         {"node.transform", "Transform"},       {"node.write", "Write"},
                               {"node.read", "Read"},           {"node.copy", "Copy"},                 {"node.roto", "Roto"},
                               {"node.rotopaint", "RotoPaint"}};
        for (auto& nk : nodeKeys) {
            if (keymap::act(nk.id)) { createNode(app, ui, nk.type); return; }
            if (keymap::actShifted(nk.id)) { createNode(app, ui, nk.type, json::object(), true); return; }
        }
        if (keymap::act("node.dot")) { createNode(app, ui, "Dot"); return; }
        if (keymap::act("graph.tidy")) { graphAutoAlign(app, ui); return; }  // L: tidy (the selection, or everything)
        if (keymap::act("graph.thumbnails")) { graphToggleStamps(app); return; }  // Alt+T: thumbnails
        if (keymap::act("graph.properties")) {
            for (auto& s : app.selection) app.openPanel(s);
            return;
        }
        if (keymap::act("graph.enter_group")) { graphEnter(app, ui); return; }
        if (keymap::act("graph.delete")) { graphDelete(app); return; }
        if (keymap::act("graph.disable")) { graphToggleDisable(app); return; }
        if (keymap::act("graph.rename")) { g.openRename = true; return; }
        if (keymap::act("graph.info")) { g.openInfo = true; return; }
        if (keymap::act("graph.project_settings")) { app.openPanel(App::kProjectPanel); return; }
        if (keymap::act("graph.fit")) { graphFrame(app, ui); return; }
        if (keymap::act("graph.zoom_in", true)) { g.zoom = std::min(3.0f, g.zoom * 1.25f); return; }
        if (keymap::act("graph.zoom_out", true)) {
            g.zoom = std::max(0.15f, g.zoom / 1.25f);
            return;
        }
        int d;
        auto zoomGraph = [&](float z) {
            ImVec2 c(g.pan.x + g.lastSize.x / 2 / g.zoom, g.pan.y + g.lastSize.y / 2 / g.zoom);
            g.zoom = std::clamp(z, 0.15f, 3.0f);
            g.pan = ImVec2(c.x - g.lastSize.x / 2 / g.zoom, c.y - g.lastSize.y / 2 / g.zoom);
        };
        if ((d = digitPressed(true, false, false)) >= 0) { zoomGraph(zoomPreset(d, true)); return; }
        if ((d = digitPressed(false, false, true)) >= 0) { zoomGraph(zoomPreset(d, false)); return; }
        if (keymap::act("graph.version_up")) { graphVersion(app, +1); return; }
        if (keymap::act("graph.version_down")) { graphVersion(app, -1); return; }
        if (keymap::act("graph.select_up")) { graphSelectUpDown(app, true); return; }
        if (keymap::act("graph.select_down")) { graphSelectUpDown(app, false); return; }
        if (keymap::act("graph.select_all")) {
            for (auto& n : app.comp->nodes)
                if (n->group == g.level) app.selection.insert(n->name);
            return;
        }
        if (keymap::act("graph.copy")) { graphCopy(app, false); return; }
        if (keymap::act("graph.cut")) { graphCopy(app, true); return; }
        if (keymap::act("graph.paste")) { graphPaste(app, ui); return; }
        if (keymap::act("graph.duplicate")) { graphDuplicate(app, false); return; }
        if (keymap::act("graph.duplicate_branch")) { graphDuplicate(app, true); return; }
        if (keymap::act("graph.disconnect")) { graphDisconnect(app); return; }
        if (keymap::act("graph.swap_ab")) { graphSwapAB(app); return; }
        if (keymap::act("graph.connect")) { graphConnectSelected(app, ui, false); return; }
        if (keymap::act("graph.connect_reverse")) { graphConnectSelected(app, ui, true); return; }
        if (keymap::act("graph.snap_all")) { graphSnapToGrid(app, false); return; }
        if (keymap::act("graph.snap_selected")) { graphSnapToGrid(app, true); return; }
        if (keymap::act("graph.group")) { graphGroup(app, ui); return; }
        if (keymap::act("graph.ungroup")) { graphUngroup(app, ui); return; }
        if (key(ImGuiKey_K, false, false, true) || key(ImGuiKey_K, false, true, true)) { unavailable(app, "Clones"); return; }
        if (key(ImGuiKey_U) || key(ImGuiKey_U, false, true) || key(ImGuiKey_U, false, false, true)) { unavailable(app, "Splay"); return; }
        if (key(ImGuiKey_B, true)) { unavailable(app, "Node buffers"); return; }
        if (key(ImGuiKey_A, false, true)) { unavailable(app, "AddMix"); return; }
        if ((d = digitPressed(false, false, false)) >= 0) { viewSlot(app, d); return; }
        if ((d = digitPressed(false, true, false)) >= 0) { viewSlot(app, d, true); return; }
    }
}

}  // namespace strata::ui
