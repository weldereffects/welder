// The AITracker in the editor's viewer: point handles to add, select and drag, coloured by
// visibility, and the points list in its panel.
//
// This file is UI code (ImGui) kept beside the node so the AI tracker sits in one folder; it is
// built into welder_ui only (CMakeLists.txt), never into strata_core.
//
// Viewer (while an AITracker's properties are open):
//   add point (panel) + clicks, or Ctrl+Alt+click   a new point here, keyed on this frame
//   click a point / Shift+click                    select it / add it to (or take it from) the selection
//   drag a point                                   move the selected points: x / y keyed on this frame
//   click on the image                             select nothing; Esc: done adding points
//   Delete / Backspace                             delete the selected points
//   the track buttons (panel), or Z / X / C / V    track the selected (or all enabled) points from here,
//                                                  as the Tracker does; Ctrl+A selects every point
//   Esc while tracking                             cancel (the keys tracked so far stay)
// Handles: green when seen (visibility >= 66%), amber when partly hidden, red when hidden (< 33%);
// filled on frames with a key, a ring between keys. Each shows its name and visibility.
#pragma once

#include <string>

#include "imgui.h"

namespace strata {
class Node;
}

namespace strata::ui {

class App;
struct UiState;
struct ViewXf;

Node* activeAITracker(App& app);
void drawAITrackerViewer(App& app, UiState& ui, ImDrawList* dl, ImVec2 p0, ImVec2 p1, const ViewXf& xf, bool hovered);
bool aiTrackerHotkeys(App& app, UiState& ui);
bool aiTrackerInfo(App& app, UiState& ui, Node* n, const std::string& info);   // the panel's points and tracking rows, and its export
bool aiTrackerButton(App& app, Node* n, const std::string& action);  // the panel's ait_* buttons
// Track the selected points (none selected: every enabled point) from the current frame over the
// timeline's play range (all = false: one frame): dir 1 forward, -1 backward, 0 both ways. One undo
// step for the whole track.
bool startAITracking(App& app, Node* n, int dir, bool all = true);
bool startAITrackingRange(App& app, Node* n, double from, double to);
// Each UI frame: keys what the tracking job has tracked since the last call, reports when it ends.
void aiTrackerPoll(App& app);
bool aiTrackerTracking();
// Auto-Detect Subjects (the ait_auto_detect button): RT-DETR on the current frame on its own thread;
// aiTrackerPoll spawns a point on each subject it finds.
bool startAutoDetect(App& app, Node* n);
// Find on this frame (the ait_find_target button, or Enter in AI Target): Florence-2 finds the AI
// Target on the current frame and aiTrackerPoll puts a point on it, so the words do something
// without a tracking run (#225).
bool startFindTarget(App& app, Node* n, const std::string& typed = std::string());  // typed: the words just typed (the param lands a frame later)
bool aiTrackerDetecting();

// (UI tests) the screen position of an image position, as last drawn; whether add point is armed
ImVec2 aiTrackerTestScreen(double x, double y);
bool aiTrackerAddArmed();

}  // namespace strata::ui
