// User keyboard shortcuts (issue #151): every rebindable key in the editor is an action with an
// id ("viewer.red", "graph.delete" ...). Its default keys are the shortcuts() table's (Hotkeys.cpp),
// so the classic keys stay the default; the user's changes live in keymap.json in the settings
// folder, only the keys that differ from the default. Presets (built in, and the user's own in
// keymaps/*.json) and exported files use the same JSON:
//
//   {"welder_keymap": 1, "name": "My keys",
//    "keys": {"viewer.play_forward": "L / Space", "node.merge": ""},     // "" = no key
//    "mouse": {"nav_3d": "blender", "up_3d": "z", "middle_drag_zooms": false, "alt_drag_cuts": true}}
//
// Key names: Ctrl+ Alt+ Shift+ then a key: A-Z 0-9 F1-F12 Space Enter Tab Esc Backspace Delete
// Insert Home End PageUp PageDown Left Right Up Down - = [ ] \ ; ' , . / ` Num0-Num9 Num. Num/
// Num* Num- Num+ NumEnter. Several keys for one action: separated by " / ".
#pragma once
#include <string>
#include <vector>

#include "core/Params.h"

namespace strata::ui {
class App;

namespace keymap {

struct Chord {
    int key = 0;  // ImGuiKey
    bool ctrl = false, shift = false, alt = false;
    bool operator==(const Chord& o) const { return key == o.key && ctrl == o.ctrl && shift == o.shift && alt == o.alt; }
};

std::string chordName(const Chord& c);
bool parseChord(const std::string& s, Chord& out);
std::vector<Chord> parseKeys(const std::string& s);  // "Ctrl+Y / Ctrl+Shift+Z"
std::string keysText(const std::vector<Chord>& v);

// The action was pressed this frame (exact modifiers). whileTyping: a file key like Ctrl+S that also
// works in a text field: then a plain letter binding is skipped while the user is typing.
bool act(const char* id, bool repeat = false, bool whileTyping = false);
// Its key with Shift added (the node keys: Shift+B makes the Blur in a new branch).
bool actShifted(const char* id);
// The action's keys now, for menus and hints ("" when it has none).
const char* label(const char* id);
const std::vector<Chord>& keys(const char* id);
const std::vector<Chord>& defaults(const char* id);
bool known(const std::string& id);

void set(const std::string& id, const std::vector<Chord>& keys);  // (saves keymap.json)
void reset(const std::string& id);
void resetAll();
bool isDefault(const std::string& id);
// Other actions that one of id's keys would clash with (same panel, or Global), as "what (Context)".
std::vector<std::string> conflicts(const std::string& id);

void load();  // keymap.json (at startup; also after an import)
// The preset in use ("Welder" for the defaults), as last applied, for the combo.
const std::string& presetName();
bool presetModified();  // keys changed since (shown as "Blender style (changed)")

struct Preset {
    std::string name;
    bool builtin = false;
    std::string path;  // the user's own: its file
};
std::vector<Preset> presets();
bool applyPreset(App& app, const std::string& name, std::string* err = nullptr);
bool savePreset(App& app, const std::string& name, std::string* err = nullptr);
bool deletePreset(const std::string& name);

json exportJson(App& app);  // the current keys (overrides) and mouse settings
bool exportFile(App& app, const std::string& path, std::string* err = nullptr);
bool importJson(App& app, const json& j, std::string* err = nullptr);
bool importFile(App& app, const std::string& path, std::string* err = nullptr);

// All of a user's setup in one file, for a backup or another machine (issue #151): the settings
// (minus this machine's own: recent files, cache folder, Python, update state), the keys and their
// presets, and the saved workspaces.
bool exportSettings(App& app, const std::string& path, std::string* err = nullptr);
bool importSettings(App& app, const std::string& path, std::string* err = nullptr);

}  // namespace keymap
}  // namespace strata::ui
