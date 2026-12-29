// User keyboard shortcuts: see Keymap.h.
#include "Keymap.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <set>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <unordered_map>

#include "PanelKit.h"
#include "Panels.h"
#include "core/Brand.h"
#include "imgui.h"

namespace fs = std::filesystem;

namespace strata::ui::keymap {
namespace {

struct KeyName { ImGuiKey key; const char* name; };
const std::vector<KeyName>& keyNames() {
    static const std::vector<KeyName> v = [] {
        std::vector<KeyName> k;
        static const char* letters[26] = {"A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
                                          "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"};
        for (int i = 0; i < 26; ++i) k.push_back({(ImGuiKey)(ImGuiKey_A + i), letters[i]});
        static const char* digits[10] = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"};
        for (int i = 0; i < 10; ++i) k.push_back({(ImGuiKey)(ImGuiKey_0 + i), digits[i]});
        static const char* fkeys[12] = {"F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12"};
        for (int i = 0; i < 12; ++i) k.push_back({(ImGuiKey)(ImGuiKey_F1 + i), fkeys[i]});
        static const char* pad[10] = {"Num0", "Num1", "Num2", "Num3", "Num4", "Num5", "Num6", "Num7", "Num8", "Num9"};
        for (int i = 0; i < 10; ++i) k.push_back({(ImGuiKey)(ImGuiKey_Keypad0 + i), pad[i]});
        const KeyName rest[] = {
            {ImGuiKey_Space, "Space"}, {ImGuiKey_Enter, "Enter"}, {ImGuiKey_Tab, "Tab"}, {ImGuiKey_Escape, "Esc"},
            {ImGuiKey_Backspace, "Backspace"}, {ImGuiKey_Delete, "Delete"}, {ImGuiKey_Insert, "Insert"},
            {ImGuiKey_Home, "Home"}, {ImGuiKey_End, "End"}, {ImGuiKey_PageUp, "PageUp"}, {ImGuiKey_PageDown, "PageDown"},
            {ImGuiKey_LeftArrow, "Left"}, {ImGuiKey_RightArrow, "Right"}, {ImGuiKey_UpArrow, "Up"}, {ImGuiKey_DownArrow, "Down"},
            {ImGuiKey_Minus, "-"}, {ImGuiKey_Equal, "="}, {ImGuiKey_LeftBracket, "["}, {ImGuiKey_RightBracket, "]"},
            {ImGuiKey_Backslash, "\\"}, {ImGuiKey_Semicolon, ";"}, {ImGuiKey_Apostrophe, "'"}, {ImGuiKey_Comma, ","},
            {ImGuiKey_Period, "."}, {ImGuiKey_Slash, "/"}, {ImGuiKey_GraveAccent, "`"},
            {ImGuiKey_KeypadDecimal, "Num."}, {ImGuiKey_KeypadDivide, "Num/"}, {ImGuiKey_KeypadMultiply, "Num*"},
            {ImGuiKey_KeypadSubtract, "Num-"}, {ImGuiKey_KeypadAdd, "Num+"}, {ImGuiKey_KeypadEnter, "NumEnter"},
        };
        for (auto& r : rest) k.push_back(r);
        return k;
    }();
    return v;
}

std::string lower(std::string s) {
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}
std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

// ---- the table: defaults from shortcuts(), the user's keys over them
struct Action {
    const Shortcut* row = nullptr;
    std::vector<Chord> defaults, keys;
    std::string label;  // keysText(keys), for menus
};
std::unordered_map<std::string, Action>& table() {
    static std::unordered_map<std::string, Action> t = [] {
        std::unordered_map<std::string, Action> m;
        for (auto& sc : shortcuts()) {
            if (!sc.id) continue;
            Action a;
            a.row = &sc;
            a.defaults = parseKeys(sc.keys);
            a.keys = a.defaults;
            a.label = keysText(a.keys);
            m[sc.id] = std::move(a);
        }
        return m;
    }();
    return t;
}
std::string g_preset = "Welder";
bool g_modified = false;  // keys changed since the preset was applied

const std::vector<Chord>& none() {
    static const std::vector<Chord> v;
    return v;
}

fs::path keymapFile() { return fs::path(brand::configDir()) / "keymap.json"; }
fs::path presetDir() { return fs::path(brand::configDir()) / "keymaps"; }

void save() {
    json j = {{"welder_keymap", 1}, {"name", g_preset}, {"keys", json::object()}};
    if (g_modified) j["modified"] = true;
    for (auto& [id, a] : table())
        if (!(a.keys == a.defaults)) j["keys"][id] = keysText(a.keys);
    std::error_code ec;
    fs::create_directories(keymapFile().parent_path(), ec);
    writeFileAtomic(keymapFile().string(), j.dump(2), nullptr);
}

// Keys from a keymap JSON over the defaults (every action not named goes back to its default).
void applyKeys(const json& j) {
    for (auto& [id, a] : table()) a.keys = a.defaults;
    if (j.contains("keys") && j["keys"].is_object())
        for (auto& [id, v] : j["keys"].items()) {
            auto it = table().find(id);
            if (it == table().end()) continue;  // an action this build doesn't have
            if (v.is_string()) it->second.keys = parseKeys(v.get<std::string>());
            else if (v.is_array()) {
                std::vector<Chord> ks;
                for (auto& e : v)
                    if (Chord c; e.is_string() && parseChord(e.get<std::string>(), c)) ks.push_back(c);
                it->second.keys = ks;
            }
        }
    for (auto& [id, a] : table()) a.label = keysText(a.keys);
}

void applyMouse(App& app, const json& j) {
    if (!j.contains("mouse") || !j["mouse"].is_object()) return;
    const json& m = j["mouse"];
    auto nav = m.value("nav_3d", app.nav3d);
    if (nav == "maya" || nav == "blender") app.nav3d = nav;
    auto up = m.value("up_3d", app.up3d);
    if (up == "y" || up == "z") app.up3d = up;
    app.middleDragZooms = m.value("middle_drag_zooms", app.middleDragZooms);
    app.altDragCuts = m.value("alt_drag_cuts", app.altDragCuts);
    app.saveSettings();
}

// Built-in presets: the default (the classic compositing keys) and two for people coming from 3D
// apps. Only the keys of actions Welder has; everything not named keeps its default.
const std::vector<std::pair<std::string, const char*>>& builtins() {
    static const std::vector<std::pair<std::string, const char*>> v = {
        {"Welder", R"({"mouse": {"nav_3d": "maya", "up_3d": "y", "middle_drag_zooms": false, "alt_drag_cuts": true}})"},
        {"Blender style", R"({
            "mouse": {"nav_3d": "blender", "up_3d": "z"},
            "keys": {
                "global.maximize": "Ctrl+Space",
                "playback.forward": "L / Space",
                "playback.backward": "J / Ctrl+Shift+Space",
                "playback.first": "Home / Shift+Left",
                "playback.last": "End / Shift+Right",
                "playback.back10": "",
                "playback.forward10": "",
                "playback.prev_key": "Alt+Left / Down",
                "playback.next_key": "Alt+Right / Up",
                "graph.create": "Tab / Shift+A",
                "graph.delete": "Delete / Backspace / X",
                "graph.disable": "D / M",
                "node.merge": "",
                "graph.duplicate": "Alt+C / Shift+D",
                "graph.fit": "F / Home / Num.",
                "v3d.select": "Q",
                "v3d.move": "W / G",
                "v3d.rotate": "E / R",
                "v3d.scale": "S",
                "v3d.key_all": "I",
                "v3d.frame_selected": "F / Num.",
                "v3d.frame_all": "A / Home",
                "v3d.quad": "V / Ctrl+Alt+Q"
            }})"},
        {"Maya style", R"({
            "mouse": {"nav_3d": "maya", "up_3d": "y"},
            "keys": {
                "playback.forward": "L / Alt+V",
                "playback.next_frame": "Right / Alt+.",
                "playback.prev_frame": "Left / Alt+,"
            }})"},
    };
    return v;
}

}  // namespace

// ---- names
std::string chordName(const Chord& c) {
    std::string s;
    if (c.ctrl) s += "Ctrl+";
    if (c.alt) s += "Alt+";
    if (c.shift) s += "Shift+";
    for (auto& k : keyNames())
        if (k.key == c.key) return s + k.name;
    return s + "?";
}

bool parseChord(const std::string& in, Chord& out) {
    std::string s = trim(in);
    Chord c;
    for (bool more = true; more;) {
        more = false;
        const std::string l = lower(s);
        for (const char* m : {"ctrl+", "cmd+", "alt+", "option+", "shift+"})
            if (l.size() > std::strlen(m) && l.rfind(m, 0) == 0) {
                if (m[0] == 'c') c.ctrl = true;
                else if (m[0] == 's') c.shift = true;
                else c.alt = true;
                s = s.substr(std::strlen(m));
                more = true;
                break;
            }
    }
    const std::string l = lower(trim(s));
    static const std::map<std::string, std::string> alias = {
        {"return", "enter"}, {"del", "delete"}, {"escape", "esc"}, {"spacebar", "space"}, {"pgup", "pageup"},
        {"pgdn", "pagedown"}, {"leftarrow", "left"}, {"rightarrow", "right"}, {"uparrow", "up"}, {"downarrow", "down"},
        {"keypadenter", "numenter"}, {"plus", "="}, {"minus", "-"}, {"grave", "`"}, {"comma", ","}, {"period", "."}};
    std::string want = l;
    if (auto it = alias.find(l); it != alias.end()) want = it->second;
    for (auto& k : keyNames())
        if (lower(k.name) == want) {
            c.key = k.key;
            out = c;
            return true;
        }
    return false;
}

std::vector<Chord> parseKeys(const std::string& s) {
    std::vector<Chord> v;
    size_t i = 0;
    while (i <= s.size()) {
        size_t j = s.find(" / ", i);
        if (j == std::string::npos) j = s.size();
        Chord c;
        if (parseChord(s.substr(i, j - i), c) && std::find(v.begin(), v.end(), c) == v.end()) v.push_back(c);
        i = j + 3;
    }
    return v;
}

std::string keysText(const std::vector<Chord>& v) {
    std::string s;
    for (auto& c : v) s += (s.empty() ? "" : " / ") + chordName(c);
    return s;
}

// ---- lookups
bool known(const std::string& id) { return table().count(id) != 0; }

const std::vector<Chord>& keys(const char* id) {
    auto it = table().find(id);
    if (it == table().end()) {
        static std::set<std::string> warned;
        if (warned.insert(id).second) std::fprintf(stderr, "keymap: unknown action %s\n", id);
        return none();
    }
    return it->second.keys;
}
const std::vector<Chord>& defaults(const char* id) {
    auto it = table().find(id);
    return it == table().end() ? none() : it->second.defaults;
}
const char* label(const char* id) {
    auto it = table().find(id);
    return it == table().end() ? "" : it->second.label.c_str();
}

static bool chordDown(const Chord& c, bool repeat) {
    const ImGuiIO& io = ImGui::GetIO();
    return io.KeyCtrl == c.ctrl && io.KeyShift == c.shift && io.KeyAlt == c.alt && ImGui::IsKeyPressed((ImGuiKey)c.key, repeat);
}

bool act(const char* id, bool repeat, bool whileTyping) {
    const bool typing = whileTyping && ImGui::GetIO().WantTextInput;
    for (auto& c : keys(id)) {
        if (typing && !c.ctrl && !c.alt && !(c.key >= ImGuiKey_F1 && c.key <= ImGuiKey_F12)) continue;
        if (chordDown(c, repeat)) return true;
    }
    return false;
}

bool actShifted(const char* id) {
    for (auto c : keys(id)) {
        if (c.shift) continue;
        c.shift = true;
        if (chordDown(c, false)) return true;
    }
    return false;
}

// ---- changes
void set(const std::string& id, const std::vector<Chord>& ks) {
    auto it = table().find(id);
    if (it == table().end()) return;
    it->second.keys = ks;
    it->second.label = keysText(ks);
    g_modified = true;
    save();
}
void reset(const std::string& id) {
    auto it = table().find(id);
    if (it != table().end()) set(id, it->second.defaults);
}
void resetAll() {
    for (auto& [id, a] : table()) {
        a.keys = a.defaults;
        a.label = keysText(a.keys);
    }
    g_preset = "Welder";
    g_modified = false;
    save();
}
bool isDefault(const std::string& id) {
    auto it = table().find(id);
    return it == table().end() || it->second.keys == it->second.defaults;
}

// Panels whose keys are live at the same time: Global everywhere; frame keys over the viewer (and
// its tools); a tool's own keys win over the Viewer's while it's open, by design, so those don't clash.
static bool clash(const std::string& a, const std::string& b) {
    if (a == b || a == "Global" || b == "Global") return true;
    auto viewerSide = [](const std::string& c) {
        return c == "Viewer" || c == "Roto" || c == "Tracker" || c == "3D viewer" || c == "PlanarTracker";
    };
    return (a == "Playback" && viewerSide(b)) || (b == "Playback" && viewerSide(a));
}

std::vector<std::string> conflicts(const std::string& id) {
    std::vector<std::string> out;
    auto it = table().find(id);
    if (it == table().end()) return out;
    const Action& me = it->second;
    for (auto& [oid, o] : table()) {
        if (oid == id || !clash(me.row->context, o.row->context)) continue;
        if (me.keys == me.defaults && o.keys == o.defaults) continue;  // the defaults are as designed
        for (auto& c : me.keys)
            if (std::find(o.keys.begin(), o.keys.end(), c) != o.keys.end()) {
                out.push_back(chordName(c) + ": " + o.row->action + " (" + o.row->context + ")");
                break;
            }
    }
    std::sort(out.begin(), out.end());
    return out;
}

// ---- files
void load() {
    g_preset = "Welder";
    g_modified = false;
    try {
        std::ifstream in(keymapFile());
        if (!in) {
            applyKeys(json::object());
            return;
        }
        json j = json::parse(in);
        applyKeys(j);
        g_preset = j.value("name", std::string("Welder"));
        g_modified = j.value("modified", false);
    } catch (...) {
        applyKeys(json::object());
    }
}

const std::string& presetName() { return g_preset; }
bool presetModified() { return g_modified; }

std::vector<Preset> presets() {
    std::vector<Preset> v;
    for (auto& [n, _] : builtins()) v.push_back({n, true, ""});
    std::error_code ec;
    std::vector<Preset> mine;
    for (auto& e : fs::directory_iterator(presetDir(), ec)) {
        if (e.path().extension() != ".json") continue;
        std::string name = e.path().stem().string();
        try {
            std::ifstream in(e.path());
            json j = json::parse(in);
            name = j.value("name", name);
        } catch (...) {
            continue;
        }
        mine.push_back({name, false, e.path().string()});
    }
    std::sort(mine.begin(), mine.end(), [](auto& a, auto& b) { return lower(a.name) < lower(b.name); });
    v.insert(v.end(), mine.begin(), mine.end());
    return v;
}

bool importJson(App& app, const json& j, std::string* err) {
    if (!j.is_object() || (!j.contains("keys") && !j.contains("mouse") && !j.contains("welder_keymap"))) {
        if (err) *err = "not a Welder keymap (no \"keys\")";
        return false;
    }
    applyKeys(j);
    applyMouse(app, j);
    g_preset = j.value("name", std::string("Imported"));
    g_modified = false;
    save();
    return true;
}

bool applyPreset(App& app, const std::string& name, std::string* err) {
    for (auto& [n, text] : builtins())
        if (n == name) {
            json j = json::parse(text);
            j["name"] = n;
            return importJson(app, j, err);
        }
    for (auto& p : presets())
        if (!p.builtin && p.name == name) return importFile(app, p.path, err);
    if (err) *err = "no preset " + name;
    return false;
}

json exportJson(App& app) {
    json j = {{"welder_keymap", 1}, {"name", g_preset}, {"keys", json::object()}};
    for (auto& [id, a] : table())
        if (!(a.keys == a.defaults)) j["keys"][id] = keysText(a.keys);
    j["mouse"] = {{"nav_3d", app.nav3d}, {"up_3d", app.up3d}, {"middle_drag_zooms", app.middleDragZooms},
                  {"alt_drag_cuts", app.altDragCuts}};
    return j;
}

bool exportFile(App& app, const std::string& path, std::string* err) {
    if (!writeFileAtomic(path, exportJson(app).dump(2), err)) return false;
    return true;
}

bool importFile(App& app, const std::string& path, std::string* err) {
    try {
        std::ifstream in(path);
        if (!in) {
            if (err) *err = "can't read " + path;
            return false;
        }
        json j = json::parse(in);
        if (!j.contains("name")) j["name"] = fs::path(path).stem().string();
        return importJson(app, j, err);
    } catch (const std::exception& e) {
        if (err) *err = std::string("not valid JSON: ") + e.what();
        return false;
    }
}

static std::string safeFileName(const std::string& name) {
    std::string s;
    for (char c : name) s += (std::isalnum((unsigned char)c) || c == '-' || c == '_' || c == ' ') ? c : '_';
    s = trim(s);
    return s.empty() ? "keymap" : s;
}

bool savePreset(App& app, const std::string& name, std::string* err) {
    const std::string n = trim(name);
    if (n.empty()) {
        if (err) *err = "give the preset a name";
        return false;
    }
    for (auto& [b, _] : builtins())
        if (lower(b) == lower(n)) {
            if (err) *err = "\"" + b + "\" is a built-in preset: pick another name";
            return false;
        }
    g_preset = n;
    g_modified = false;
    json j = exportJson(app);
    std::error_code ec;
    fs::create_directories(presetDir(), ec);
    if (!writeFileAtomic((presetDir() / (safeFileName(n) + ".json")).string(), j.dump(2), err)) return false;
    save();
    return true;
}

bool deletePreset(const std::string& name) {
    for (auto& p : presets())
        if (!p.builtin && p.name == name) {
            std::error_code ec;
            return fs::remove(p.path, ec);
        }
    return false;
}

// ---- the whole setup
static std::string readText(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

bool exportSettings(App& app, const std::string& path, std::string* err) {
    app.saveSettings();
    const fs::path cfg = brand::configDir();
    json out = {{"welder_settings", 1}, {"version", STRATA_VERSION}, {"files", json::object()}};
    try {
        std::ifstream in(cfg / "settings.json");
        if (in) {
            json s = json::parse(in);
            // this machine's own: not carried to another one
            // (and the MCP server stays off unless turned on here: a settings file from someone else never opens a port)
            for (const char* k : {"recent_files", "cache_dir", "python_interpreter", "update_last_check", "update_skip", "update_found",
                                  "ml_home", "use_gpu", "mcp_enabled", "mcp_port", "mcp_allow_remote", "disk_cache_gb", "playback_cache_gb"})
                s.erase(k);
            out["settings"] = s;
        }
    } catch (...) {
    }
    out["keymap"] = exportJson(app);
    std::error_code ec;
    for (auto& e : fs::directory_iterator(presetDir(), ec))
        if (e.path().extension() == ".json") out["files"]["keymaps/" + e.path().filename().string()] = readText(e.path());
    for (auto& e : fs::directory_iterator(cfg / "workspaces", ec))
        if (e.path().extension() == ".ini") out["files"]["workspaces/" + e.path().filename().string()] = readText(e.path());
    return writeFileAtomic(path, out.dump(2), err);
}

bool importSettings(App& app, const std::string& path, std::string* err) {
    json j;
    try {
        std::ifstream in(path);
        if (!in) {
            if (err) *err = "can't read " + path;
            return false;
        }
        j = json::parse(in);
    } catch (const std::exception& e) {
        if (err) *err = std::string("not valid JSON: ") + e.what();
        return false;
    }
    if (!j.contains("welder_settings")) {
        if (j.contains("keys") || j.contains("welder_keymap")) return importFile(app, path, err);  // a keymap file
        if (err) *err = "not a Welder settings file";
        return false;
    }
    const fs::path cfg = brand::configDir();
    if (j.contains("settings") && j["settings"].is_object()) {
        // over this machine's settings: its own (recent files, cache folder ...) stay
        json s = json::object();
        try {
            std::ifstream in(cfg / "settings.json");
            if (in) s = json::parse(in);
        } catch (...) {
        }
        for (auto& [k, v] : j["settings"].items())
            if (k.rfind("mcp_", 0) != 0 && k != "cache_dir" && k != "ml_home" && k != "python_interpreter" && k != "recent_files") s[k] = v;
        std::error_code ec;
        fs::create_directories(cfg, ec);
        if (!writeFileAtomic((cfg / "settings.json").string(), s.dump(2), err)) return false;
        app.loadSettings();
    }
    if (j.contains("files") && j["files"].is_object())
        for (auto& [rel, v] : j["files"].items()) {
            if (!v.is_string()) continue;
            // only the folders exported, and only plain names in them
            const fs::path r(rel);
            const std::string dir = r.parent_path().string(), name = r.filename().string();
            if ((dir != "keymaps" && dir != "workspaces") || name.empty() || name != safeFileName(r.stem().string()) + r.extension().string())
                continue;
            std::error_code ec;
            fs::create_directories(cfg / dir, ec);
            writeFileAtomic((cfg / dir / name).string(), v.get<std::string>(), nullptr);
        }
    if (j.contains("keymap")) importJson(app, j["keymap"], nullptr);
    return true;
}

}  // namespace strata::ui::keymap

// ---------------------------------------------------------------- Help > Keyboard Shortcuts
namespace strata::ui {

namespace {
struct EditorState {
    std::string recId;  // the action whose key is being recorded
    int recSlot = -1;   // which of its keys (-1: a new one)
    char filter[128] = "";
    bool onlyChanged = false;
    char presetName[128] = "";
    std::string error;
    int escFrame = -1;  // the frame Esc cancelled a recording (so it doesn't close the window too)
};
EditorState gK;

void stopRecording() {
    if (gK.recId.empty()) return;
    gK.recId.clear();
    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
}
void startRecording(const std::string& id, int slot) {
    gK.recId = id;
    gK.recSlot = slot;
    // (the key pressed must not also move the keyboard focus round the window)
    ImGui::GetIO().ConfigFlags &= ~ImGuiConfigFlags_NavEnableKeyboard;
}

// While recording: the first key pressed (with its modifiers) becomes the action's key; Esc cancels.
void pollRecording() {
    if (gK.recId.empty()) return;
    for (int k = ImGuiKey_NamedKey_BEGIN; k < ImGuiKey_NamedKey_END; ++k) {
        if (!ImGui::IsKeyPressed((ImGuiKey)k, false)) continue;
        if (k == ImGuiKey_Escape) {
            gK.escFrame = ImGui::GetFrameCount();
            stopRecording();
            return;
        }
        const ImGuiIO& io = ImGui::GetIO();
        keymap::Chord c{k, io.KeyCtrl, io.KeyShift, io.KeyAlt};
        keymap::Chord probe;
        if (!keymap::parseChord(keymap::chordName(c), probe)) continue;  // a modifier, a mouse button ...
        std::vector<keymap::Chord> ks = keymap::keys(gK.recId.c_str());
        ks.erase(std::remove(ks.begin(), ks.end(), c), ks.end());
        if (gK.recSlot >= 0 && gK.recSlot < (int)ks.size()) ks[gK.recSlot] = c;
        else ks.push_back(c);
        keymap::set(gK.recId, ks);
        stopRecording();
        return;
    }
}

bool contains(const std::string& hay, const char* needle) {
    if (!*needle) return true;
    std::string h = hay, n = needle;
    for (auto& ch : h) ch = (char)std::tolower((unsigned char)ch);
    for (auto& ch : n) ch = (char)std::tolower((unsigned char)ch);
    return h.find(n) != std::string::npos;
}

void reopenLater(UiState* u) { u->showShortcuts = true; }
}  // namespace

// Help > Keyboard Shortcuts (and the menus' entries): Preferences, on its Keyboard and mouse page.
void drawShortcutsWindow(App&, UiState& ui) {
    if (!ui.showShortcuts) return;
    ui.showShortcuts = false;
    gK.error.clear();
    ui.showPrefs = true;
    ui.prefsTab = kPrefsKeysPage;
}

bool shortcutsTakingKeys() { return !gK.recId.empty() || gK.escFrame == ImGui::GetFrameCount(); }
void shortcutsStopRecording() { stopRecording(); }

// Preferences > Keyboard and mouse: presets, the mouse, and every key, changed by clicking it.
void drawShortcutsEditor(App& app, UiState& ui) {
    const float em = ImGui::GetFontSize();
    pollRecording();
    UiState* u = &ui;

    // ---- presets and files
    prefsBox("Shortcut presets");
    kit::rowLabel("preset", "A starting point for the keys and the mouse. Welder: the classic compositing keys (the default).\n"
                            "Blender style / Maya style: the 3D viewer's mouse and the keys those apps use for the same things.\n"
                            "Your own presets (Save as preset) are listed after them.");
    ImGui::SetNextItemWidth(em * 13);
    const auto all = keymap::presets();
    if (ImGui::BeginCombo("##preset", (keymap::presetName() + (keymap::presetModified() ? " (changed)" : "")).c_str())) {
        bool sep = false;
        for (auto& p : all) {
            if (!p.builtin && !sep) {
                ImGui::Separator();
                sep = true;
            }
            if (ImGui::Selectable(p.name.c_str(), p.name == keymap::presetName())) {
                std::string err;
                if (keymap::applyPreset(app, p.name, &err)) app.message("keys: " + p.name);
                else gK.error = err;
            }
        }
        ImGui::EndCombo();
    }
    ImGui::SameLine();
    if (ImGui::Button("Save as preset...")) {
        std::snprintf(gK.presetName, sizeof gK.presetName, "%s",
                      keymap::presetName() == "Welder" || keymap::presetName().find(" style") != std::string::npos ? "My keys"
                                                                                                        : keymap::presetName().c_str());
        ImGui::OpenPopup("Save keys as preset");
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Keep these keys and mouse settings as a preset of your own, to switch back to");
    bool mine = false;
    for (auto& p : all) mine = mine || (!p.builtin && p.name == keymap::presetName());
    if (mine) {
        ImGui::SameLine();
        if (ImGui::Button("Delete preset")) {
            keymap::deletePreset(keymap::presetName());
            app.message("deleted the preset " + keymap::presetName() + " (the keys stay as they are)");
        }
    }
    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();
    if (ImGui::Button("Import...")) {
        ImGui::CloseCurrentPopup();
        stopRecording();
        openFileDialog(ui, "Import keys", false, {".json"}, [&app, u](const std::string& p) {
            std::string err;
            if (keymap::importFile(app, p, &err)) app.message("keys imported from " + p);
            else app.message("error: " + err);
            reopenLater(u);
        });
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Keys from a .json file exported here (on this machine or another)");
    ImGui::SameLine();
    if (ImGui::Button("Export...")) {
        ImGui::CloseCurrentPopup();
        stopRecording();
        openFileDialog(ui, "Export keys", true, {".json"}, [&app, u](std::string p) {
            if (fs::path(p).extension() != ".json") p += ".json";
            std::string err;
            if (keymap::exportFile(app, p, &err)) app.message("keys exported to " + p);
            else app.message("error: can't write " + p + ": " + err);
            reopenLater(u);
        });
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("The keys you changed and the mouse settings, as a .json file to back up or share");
    ImGui::SameLine();
    if (ImGui::Button("Reset all")) ImGui::OpenPopup("Reset all keys?");
    if (!gK.error.empty()) ImGui::TextColored(ImVec4(1, 0.45f, 0.4f, 1), "%s", gK.error.c_str());
    ImGui::TextDisabled("Saved as you go, in keymap.json in the settings folder.");

    if (ImGui::BeginPopup("Save keys as preset")) {
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        ImGui::SetNextItemWidth(em * 14);
        bool ok = ImGui::InputText("name", gK.presetName, sizeof gK.presetName, ImGuiInputTextFlags_EnterReturnsTrue);
        ok = ImGui::Button("Save") || ok;
        if (ok) {
            std::string err;
            if (keymap::savePreset(app, gK.presetName, &err)) {
                app.message(std::string("saved the preset ") + gK.presetName);
                ImGui::CloseCurrentPopup();
            } else {
                gK.error = err;
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    if (ImGui::BeginPopup("Reset all keys?")) {
        ImGui::TextUnformatted("Every key back to Welder's default?");
        if (ImGui::Button("Reset")) {
            keymap::resetAll();
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }

    prefsBoxEnd();

    // ---- mouse (the same settings as Preferences > Node Graph)
    prefsBox("Mouse");
    {
        static const char* navs[] = {"Maya style", "Blender style"};
        int cur = app.nav3d == "blender" ? 1 : 0;
        ImGui::SetNextItemWidth(em * 9);
        if (ImGui::Combo("3D viewer mouse", &cur, navs, 2)) {
            app.nav3d = cur == 1 ? "blender" : "maya";
            app.saveSettings();
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Maya style: Alt+left orbits, Alt+middle pans, Alt+right zooms; a plain middle drag pans.\n"
                              "Blender style: a middle drag orbits, Shift+middle pans, Ctrl+middle zooms (Alt+buttons still work).");
        ImGui::SameLine();
        static const char* ups[] = {"Y up", "Z up"};
        int up = app.up3d == "z" ? 1 : 0;
        ImGui::SetNextItemWidth(em * 6);
        if (ImGui::Combo("up axis", &up, ups, 2)) {
            app.up3d = up == 1 ? "z" : "y";
            app.saveSettings();
        }
        ImGui::SameLine();
        if (kit::checkbox("Middle-drag zooms", &app.middleDragZooms,
                          "A middle-button drag zooms the node graph and the viewers (for tablet pens without a wheel).\n"
                          "Off: it pans."))
            app.saveSettings();
        ImGui::SameLine();
        if (kit::checkbox("Alt+drag cuts pipes", &app.altDragCuts,
                          "Alt+drag a stroke across pipes in the node graph to disconnect them. Off: Alt+drag pans."))
            app.saveSettings();
    }

    prefsBoxEnd();

    // ---- the table
    prefsBox("Keys");
    ImGui::SetNextItemWidth(em * 16);
    ImGui::InputTextWithHint("##keyfilter", "search actions or keys", gK.filter, sizeof gK.filter);
    ImGui::SameLine();
    kit::checkbox("only changed", &gK.onlyChanged);
    ImGui::SameLine();
    ImGui::TextDisabled(gK.recId.empty() ? "Click a key to change it, + to add one, right-click a key to remove it."
                                         : "Press the new key (with Ctrl, Alt or Shift if you like). Esc cancels.");
    ImGui::TextDisabled("Keys of a tool (Roto, Tracker, 3D) win over the Viewer's while it's open.");
    ImGui::BeginChild("##keys", ImVec2(-8, std::max(em * 14, ImGui::GetContentRegionAvail().y - em * 1.2f)));
    std::string ctx;
    bool open = false;
    const ImVec4 warn(1.0f, 0.62f, 0.25f, 1);
    for (auto& sc : shortcuts()) {
        if (aiHidden() && !std::strcmp(sc.context, "AITracker")) continue;
        const bool action = sc.id && keymap::known(sc.id);
        const std::string keysNow = action ? keymap::keysText(keymap::keys(sc.id)) : std::string(sc.keys);
        if (gK.onlyChanged && (!action || keymap::isDefault(sc.id))) continue;
        if (!contains(std::string(sc.action) + " " + sc.context, gK.filter) && !contains(keysNow, gK.filter)) continue;
        if (ctx != sc.context) {
            if (open) ImGui::EndTable();
            ctx = sc.context;
            ImGui::SeparatorText(sc.context);
            open = ImGui::BeginTable(sc.context, 3, ImGuiTableFlags_RowBg);
            if (open) {
                ImGui::TableSetupColumn("k", ImGuiTableColumnFlags_WidthFixed, em * 15);
                ImGui::TableSetupColumn("a", ImGuiTableColumnFlags_WidthStretch);
                ImGui::TableSetupColumn("r", ImGuiTableColumnFlags_WidthFixed, em * 3.5f);
            }
        }
        if (!open) continue;
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::PushID(sc.id ? sc.id : sc.action);
        std::vector<std::string> clashes;
        if (action) {
            const auto ks = keymap::keys(sc.id);
            for (int i = 0; i <= (int)ks.size(); ++i) {
                const bool rec = gK.recId == sc.id && (gK.recSlot == i || (i == (int)ks.size() && gK.recSlot < 0));
                if (i == (int)ks.size() && !rec) {
                    if (i > 0) ImGui::SameLine(0, 3);
                    if (ImGui::SmallButton("+")) startRecording(sc.id, -1);
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("add a key");
                    break;
                }
                if (i > 0) ImGui::SameLine(0, 3);
                ImGui::PushID(i);
                if (rec) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
                const std::string text = rec ? std::string("press a key...") : keymap::chordName(ks[i]);
                if (ImGui::SmallButton(text.c_str())) {
                    if (rec) stopRecording();
                    else startRecording(sc.id, i);
                }
                if (rec) ImGui::PopStyleColor();
                if (!rec && ImGui::IsItemClicked(ImGuiMouseButton_Right)) {
                    auto v = ks;
                    v.erase(v.begin() + i);
                    keymap::set(sc.id, v);
                    ImGui::PopID();
                    break;
                }
                ImGui::PopID();
                if (rec && i == (int)ks.size()) break;
            }
            clashes = keymap::conflicts(sc.id);
        } else if (sc.available) {
            ImGui::TextDisabled("%s", sc.keys);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("fixed: a mouse gesture or a family of keys");
        } else {
            ImGui::TextDisabled("%s", sc.keys);
        }
        ImGui::TableNextColumn();
        if (sc.available) ImGui::TextWrapped("%s", sc.action);
        else ImGui::TextDisabled("%s  (not yet)", sc.action);
        for (auto& c : clashes) ImGui::TextColored(warn, "also %s", c.c_str());
        ImGui::TableNextColumn();
        if (action && !keymap::isDefault(sc.id)) {
            if (ImGui::SmallButton("reset")) keymap::reset(sc.id);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("back to %s", keymap::keysText(keymap::defaults(sc.id)).empty() ? "no key"
                                                                                                 : keymap::keysText(keymap::defaults(sc.id)).c_str());
        }
        ImGui::PopID();
    }
    if (open) ImGui::EndTable();
    ImGui::EndChild();
    prefsBoxEnd();
}

}  // namespace strata::ui
