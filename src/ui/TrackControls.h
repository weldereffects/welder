// The controls every 2D tracking node has in Properties (Tracker, AITracker, PlanarTracker), drawn by
// the same code so they look the same and sit in the same order (#235):
//   what is tracked: a table of tracks / points, or the region, with a button that arms a click in
//                    the viewer to place one
//   track            |<<  <  stop  >  >>|  both ways  range...
//   reference frame  the value, set to current frame, go to
//   keys             set, delete, clear all, clear <, clear >
//   (what only this node has)
//   Export           a menu of nodes to make, and create
// Settings and the node's own transform are on the Settings and Transform tabs.
#pragma once

#include <functional>
#include <set>
#include <string>
#include <vector>

#include "core/Params.h"

namespace strata {
class Node;
}

namespace strata::ui {

class App;

namespace trackui {

// A button that stays lit while `armed` (clicks in the viewer place something). True when pressed.
bool armButton(const char* label, bool armed, const char* tip);

struct Transport {
    bool running = false;            // a tracking job runs (this node's or another's)
    bool can = true;                 // there is something to track
    std::string what;                // "the selected tracks ...", for the tips
    int done = 0, total = 0;         // this node's job (total 0: no progress bar)
    std::function<void(int dir, bool all)> track;    // dir 1 / -1, or 0: both ways
    std::function<void(double from, double to)> range;
    std::function<void()> stop;
};
void transportRows(App& app, const Transport& t);

// `has` false: there is none yet (a PlanarTracker without a region).
void referenceRow(App& app, double ref, bool has, const char* tip, const std::function<void(double)>& set);

struct KeyRow {
    bool can = true;
    std::string what;                // "the selected tracks"
    std::function<void()> set, del;  // unset: no such buttons
    std::function<void(int dir)> clear;  // 0 all, -1 before this frame, 1 after it
};
void keyRow(const KeyRow& k);

// Export: the menu and its create button. `tracks` in the Tracker's form (nodes/Track.h; an
// AITracker's points through aitrack::toTracks), `sel` the selected ones, `ref` the reference frame.
void exportRows(App& app, Node* n, const json& tracks, const std::set<int>& sel, double ref, int& choice);
// The same row with other choices: the one picked when create is pressed, else -1.
int exportMenu(const std::vector<const char*>& choices, int& choice, const char* tip);

// An Empty on each of `which` points, following it (baked keys), beside the node.
void addEmpties(App& app, Node* n, const json& tracks, const std::vector<int>& which);
// The Empty section: the button, and how to link a knob straight to a point.
void emptyRows(App& app, Node* n, const json& tracks, const std::set<int>& sel);

// Where one of these buttons was last drawn (screen), by its label. For scripted UI tests: kept only
// when STRATA_TEST_KEYS is set.
bool buttonAt(const std::string& label, float& x, float& y);

}  // namespace trackui
}  // namespace strata::ui
