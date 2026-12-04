// Themes: the ImGui style plus the colours Welder draws by hand (node graph canvas and tiles,
// viewer surround, cards, toolbar icons). Five palettes; Graphite is the default.
//   graphite  neutral greys, amber accent (the classic look, refined)
//   forge     warm charcoal, molten orange accent
//   midnight  cool blue-black, teal accent
//   neutral   true mid grey, quiet blue accent (colour-critical work)
//   linux     flat mid-dark grey, compact square panels, solid node tiles, black pipes (a classic
//             workstation compositor feel)
// Each one is a starting Look (Look.h): Preferences > Colours changes any of it.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>

#include "Look.h"
#include "Panels.h"
#include "core/Brand.h"
#include "imgui_internal.h"

namespace strata::ui {

ThemeColors& theme() {
    static ThemeColors t;
    return t;
}

void nextPopupAtMouse() {
    ImVec2 p = ImGui::GetMousePos();
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    if (!ImGui::IsMousePosValid(&p)) p = vp->GetCenter();
    // clamp so a popup about 360 x 140 stays on the monitor the mouse is on
    for (const ImGuiPlatformMonitor& m : ImGui::GetPlatformIO().Monitors) {
        if (p.x < m.MainPos.x || p.y < m.MainPos.y || p.x >= m.MainPos.x + m.MainSize.x || p.y >= m.MainPos.y + m.MainSize.y)
            continue;
        const float hw = 180 * theme().uiScale, hh = 70 * theme().uiScale;
        p.x = std::clamp(p.x, m.WorkPos.x + hw, std::max(m.WorkPos.x + hw, m.WorkPos.x + m.WorkSize.x - hw));
        p.y = std::clamp(p.y, m.WorkPos.y + hh, std::max(m.WorkPos.y + hh, m.WorkPos.y + m.WorkSize.y - hh));
        break;
    }
    ImGui::SetNextWindowPos(p, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
}

const std::vector<std::string>& themeNames() {
    static const std::vector<std::string> n = {"graphite", "forge", "midnight", "neutral", "linux"};
    return n;
}

std::string themeLabel(const std::string& name) {
    if (name == "forge") return "Forge (warm, orange)";
    if (name == "graphite") return "Graphite (grey, amber)";
    if (name == "midnight") return "Midnight (blue-black, teal)";
    if (name == "neutral") return "Neutral (mid grey, for grading)";
    if (name == "linux") return "Linux (flat grey, compact, solid nodes)";
    return name;
}

namespace {

struct RGB {
    int r, g, b;
};
ImVec4 v4(RGB c, float a = 1.0f) { return ImVec4(c.r / 255.f, c.g / 255.f, c.b / 255.f, a); }
unsigned int u32(RGB c, int a = 255) { return IM_COL32(c.r, c.g, c.b, a); }

struct Palette {
    RGB bg;         // title bars, menu bar, inactive tabs, popups
    RGB panel;      // window background
    RGB card;       // grouped knobs, toolbar segments
    RGB frame;      // input fields
    RGB frameHi;    // hovered / active fields
    RGB button, buttonHi;
    RGB border;
    RGB text, muted, value;
    RGB accent;
    RGB canvas, viewerBg, grid;
    RGB tile, tileText;  // node tile body and its name
    RGB icon;            // toolbar line icons
};

Palette palette(const std::string& name) {
    if (name == "linux")
        return {{47, 47, 47}, {59, 59, 59}, {59, 59, 59}, {38, 38, 38}, {48, 48, 48}, {74, 74, 74}, {90, 90, 90}, {24, 24, 24},
                {214, 214, 214}, {158, 158, 158}, {240, 240, 240}, {240, 165, 58}, {72, 72, 72}, {42, 42, 42}, {84, 84, 84},
                {96, 96, 96}, {236, 236, 236}, {205, 205, 205}};
    if (name == "graphite")
        return {{34, 34, 36}, {46, 46, 49}, {54, 54, 58}, {30, 30, 32}, {40, 40, 43}, {64, 64, 68}, {80, 80, 85}, {22, 22, 24},
                {214, 214, 216}, {146, 146, 152}, {236, 236, 238}, {240, 172, 60}, {27, 27, 29}, {20, 20, 21}, {44, 44, 48},
                {52, 52, 56}, {232, 232, 234}, {190, 190, 196}};
    if (name == "midnight")
        return {{17, 22, 32}, {26, 33, 47}, {33, 42, 60}, {15, 19, 28}, {28, 36, 52}, {40, 52, 74}, {54, 70, 98}, {9, 12, 18},
                {208, 220, 238}, {124, 140, 168}, {232, 240, 252}, {61, 219, 217}, {13, 18, 27}, {9, 12, 19}, {30, 38, 54},
                {34, 43, 61}, {226, 234, 246}, {170, 186, 212}};
    if (name == "neutral")
        return {{58, 58, 58}, {72, 72, 72}, {80, 80, 80}, {52, 52, 52}, {60, 60, 60}, {90, 90, 90}, {104, 104, 104}, {44, 44, 44},
                {226, 226, 226}, {160, 160, 160}, {244, 244, 244}, {110, 170, 230}, {56, 56, 56}, {64, 64, 64}, {70, 70, 70},
                {84, 84, 84}, {238, 238, 238}, {200, 200, 200}};
    // forge
    return {{27, 21, 18}, {42, 34, 28}, {52, 42, 35}, {24, 19, 16}, {38, 30, 25}, {66, 50, 38}, {92, 66, 46}, {12, 9, 8},
            {236, 226, 214}, {160, 142, 124}, {250, 242, 232}, {255, 122, 26}, {24, 19, 16}, {16, 12, 10}, {44, 36, 30},
            {50, 40, 33}, {244, 234, 222}, {206, 190, 172}};
}

RGB rgbOf(int hex) { return {(hex >> 16) & 255, (hex >> 8) & 255, hex & 255}; }
int clamp255(float v) { return (int)std::lround(std::clamp(v, 0.0f, 255.0f)); }
float lumOf(RGB c) { return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b; }
int lumOfHex(unsigned int abgr) {  // an ImU32's luma, 0-255
    return (int)lumOf({(int)(abgr & 255), (int)((abgr >> 8) & 255), (int)((abgr >> 16) & 255)});
}

// The palette with the look's brightness, contrast and colours applied.
Palette lookPalette(const Look& l) {
    Palette p = palette(l.base);
    if (l.brightness >= 0 || std::fabs(l.contrast - 1) > 1e-3f) {
        const float panelL = lumOf(p.panel);
        const float target = l.brightness >= 0 ? std::clamp(l.brightness, 0.0f, 1.0f) * 255 : panelL;
        const float shift = target - panelL, k = std::clamp(l.contrast, 0.2f, 3.0f);
        auto move = [&](RGB& c) {  // shifted with the panel, its distance from the panel scaled
            c = {clamp255(target + (c.r + shift - target) * k), clamp255(target + (c.g + shift - target) * k),
                 clamp255(target + (c.b + shift - target) * k)};
        };
        // (the panel itself moves too: contrast leaves it where brightness puts it)
        for (RGB* c : {&p.bg, &p.panel, &p.card, &p.frame, &p.frameHi, &p.button, &p.buttonHi, &p.border, &p.canvas, &p.viewerBg,
                       &p.grid, &p.tile})
            move(*c);
        if (target > 150 && l.text < 0) {  // a light interface: dark text
            p.text = {22, 22, 22};
            p.muted = {70, 70, 70};
            p.value = {0, 0, 0};
            p.icon = {40, 40, 40};
        }
    }
    if (l.accent >= 0) p.accent = rgbOf(l.accent);
    if (l.text >= 0) {
        p.text = rgbOf(l.text);
        const RGB t = p.text, pn = p.panel;  // muted: two thirds of the way from the panel to the text
        p.muted = {clamp255(pn.r + (t.r - pn.r) * 0.62f), clamp255(pn.g + (t.g - pn.g) * 0.62f), clamp255(pn.b + (t.b - pn.b) * 0.62f)};
        p.value = t;
    }
    if (l.canvas >= 0) p.canvas = rgbOf(l.canvas);
    if (l.viewerBg >= 0) p.viewerBg = rgbOf(l.viewerBg);
    return p;
}

}  // namespace

Look& look() {
    static Look l;
    return l;
}

bool Look::operator==(const Look& o) const { return lookToJson(*this) == lookToJson(o); }

Look builtinLook(const std::string& name) {
    Look l;
    bool known = false;
    for (auto& n : themeNames()) known = known || n == name;
    l.base = known ? name : "graphite";
    if (l.base == "linux") {
        l.compact = l.square = l.labelsRight = l.buttonsRight = true;
        l.gridDots = false;
        l.tiles = "solid";
        l.shape = "square";
        l.tintPipes = false;
        l.pipe = 0x000000;
        l.maskPipe = 0x2A2A2A;
        l.fitPanels = true;
        l.nodeColors = {{"Read", 0xA8A8A8}, {"Write", 0xD9C24A}, {"Image", 0xA8A8A8}, {"Merge", 0x4F7EC9}, {"Filter", 0xD9883A},
                        {"Draw", 0x5FAE5A},  {"Color", 0x9B82C9}, {"Transform", 0xB88AA6}, {"Keyer", 0x3FA39A},
                        {"Channel", 0xA67F5C}, {"Time", 0x8FB8A0}, {"Viewer", 0x6D6D6D}};
    }
    return l;
}

json lookToJson(const Look& l) {
    json j = {{"base", l.base},       {"brightness", l.brightness}, {"contrast", l.contrast},   {"accent", l.accent},
              {"text", l.text},       {"canvas", l.canvas},         {"viewer_bg", l.viewerBg},  {"compact", l.compact},
              {"square", l.square},   {"labels_right", l.labelsRight}, {"buttons_right", l.buttonsRight},
              {"grid_dots", l.gridDots}, {"tiles", l.tiles},        {"shape", l.shape},         {"node_text", l.nodeText},
              {"tint_pipes", l.tintPipes}, {"pipe", l.pipe},        {"mask_pipe", l.maskPipe},
              {"viewer_rows", l.viewerRows}, {"fit_panels", l.fitPanels}};
    json nc = json::object();
    for (auto& [k, v] : l.nodeColors) nc[k] = colorHex(v);
    j["node_colors"] = nc;
    return j;
}

namespace {
int hexValue(const json& v, int def) {  // 0xRRGGBB from "#RRGGBB", a number, or -1 / null
    if (v.is_number_integer()) return std::clamp(v.get<int>(), -1, 0xFFFFFF);
    if (v.is_string()) {
        std::string s = v.get<std::string>();
        if (!s.empty() && s[0] == '#') s = s.substr(1);
        if (s.size() == 6) try {
                return (int)std::stoul(s, nullptr, 16);
            } catch (...) {
            }
    }
    if (v.is_null()) return -1;
    return def;
}
}  // namespace

Look lookFromJson(const json& j) {
    Look l = builtinLook(j.is_object() ? j.value("base", std::string("graphite")) : std::string("graphite"));
    if (!j.is_object()) return l;
    auto num = [&](const char* k, float& v) {
        if (j.contains(k) && j[k].is_number()) v = j[k].get<float>();
    };
    auto flag = [&](const char* k, bool& v) {
        if (j.contains(k) && j[k].is_boolean()) v = j[k].get<bool>();
    };
    auto hex = [&](const char* k, int& v) {
        if (j.contains(k)) v = hexValue(j[k], v);
    };
    auto str = [&](const char* k, std::string& v, std::initializer_list<const char*> allowed) {
        if (!j.contains(k) || !j[k].is_string()) return;
        const std::string s = j[k].get<std::string>();
        for (const char* a : allowed)
            if (s == a) v = s;
    };
    num("brightness", l.brightness);
    num("contrast", l.contrast);
    hex("accent", l.accent);
    hex("text", l.text);
    hex("canvas", l.canvas);
    hex("viewer_bg", l.viewerBg);
    flag("compact", l.compact);
    flag("square", l.square);
    flag("labels_right", l.labelsRight);
    flag("buttons_right", l.buttonsRight);
    flag("grid_dots", l.gridDots);
    str("tiles", l.tiles, {"strip", "underline", "solid", "outline"});
    str("shape", l.shape, {"rounded", "square", "pill", "bevel"});
    str("node_text", l.nodeText, {"auto", "light", "dark"});
    flag("tint_pipes", l.tintPipes);
    hex("pipe", l.pipe);
    hex("mask_pipe", l.maskPipe);
    flag("viewer_rows", l.viewerRows);
    flag("fit_panels", l.fitPanels);
    if (j.contains("node_colors") && j["node_colors"].is_object()) {
        l.nodeColors.clear();
        for (auto& [k, v] : j["node_colors"].items()) {
            const int c = hexValue(v, -1);
            if (c >= 0) l.nodeColors[k] = c;
        }
    }
    return l;
}

std::string colorHex(int rgb) {
    char b[16];
    std::snprintf(b, sizeof b, "#%06X", std::clamp(rgb, 0, 0xFFFFFF));
    return b;
}

float paletteBrightness(const std::string& base) { return lumOf(palette(base).panel) / 255.0f; }

const std::vector<std::string>& nodeCategories() {
    static const std::vector<std::string> c = {"Image", "Merge", "Filter", "Draw",  "Color", "Transform", "Keyer",   "Channel", "Time",
                                               "3D",    "Deep",  "AI",     "Stylize", "MoGraph", "OFX",     "Value", "Other"};
    return c;
}

unsigned int lookNodeColor(const std::string& type, const std::string& category) {
    const auto& nc = look().nodeColors;
    auto it = nc.find(type);
    if (it == nc.end()) it = nc.find(category);
    if (it != nc.end()) {
        const RGB c = rgbOf(it->second);
        return u32(c);
    }
    return categoryColor(category);
}

unsigned int tileTextFor(unsigned int fill) {
    const std::string& m = look().nodeText;
    const bool dark = m == "dark" || (m == "auto" && lumOfHex(fill) > 118);
    return dark ? IM_COL32(16, 16, 16, 255) : IM_COL32(240, 240, 240, 255);
}

void applyTheme(const std::string& requested) {
    std::string name = requested;
    if (const char* pv = std::getenv("STRATA_PREVIEW_THEME"); pv && *pv) name = pv;  // look-development screenshots
    if (name != look().base) look() = builtinLook(name);  // another theme: its own look (the same: the user's changes stay)
    applyLook();
}

void applyLook() {
    const Look& l = look();
    const Palette p = lookPalette(l);
    theme().name = l.base;

    ImGuiStyle& s = ImGui::GetStyle();
    const float scale = theme().uiScale;
    ImGuiStyle fresh;  // sizes from scratch each time (a theme switch mustn't compound the DPI scale)
    for (int i = 0; i < ImGuiCol_COUNT; ++i) fresh.Colors[i] = s.Colors[i];
    s = fresh;
    const float rnd = l.square ? 0.0f : 1.0f;
    s.WindowRounding = 0;
    s.ChildRounding = 6 * rnd;
    s.FrameRounding = 4 * rnd;
    s.GrabRounding = 4 * rnd;
    s.TabRounding = 4 * rnd;
    s.PopupRounding = 6 * rnd;
    s.ScrollbarRounding = 6 * rnd;
    s.WindowBorderSize = 1;
    s.FrameBorderSize = l.square ? 1.0f : 0.0f;  // square: fields and buttons outlined, like the panels
    if (l.compact) {
        s.WindowPadding = ImVec2(6, 4);
        s.FramePadding = ImVec2(5, 2);  // 14 px type + 4 = 18 px fields, 21 px rows
        s.ItemSpacing = ImVec2(4, 3);
        s.ItemInnerSpacing = ImVec2(3, 3);
        s.IndentSpacing = 12;
    } else {
        s.WindowPadding = ImVec2(8, 6);
        s.FramePadding = ImVec2(8, 4);   // 14 px type + 8 = 22 px fields, 26 px rows with the spacing
        s.ItemSpacing = ImVec2(6, 4);    // (4 px grid)
        s.ItemInnerSpacing = ImVec2(4, 4);
        s.IndentSpacing = 16;
    }
    s.ScrollbarSize = 10;
    s.GrabMinSize = 10;
    s.DockingSeparatorSize = 3;
    if (scale != 1.0f) s.ScaleAllSizes(scale);  // (below 1 too: the UI scale preference can shrink it)

    ImVec4* c = s.Colors;
    const ImVec4 accent = v4(p.accent);
    c[ImGuiCol_Text] = v4(p.text);
    c[ImGuiCol_TextDisabled] = v4(p.muted);
    c[ImGuiCol_WindowBg] = c[ImGuiCol_ChildBg] = v4(p.panel);
    c[ImGuiCol_PopupBg] = v4(p.bg, 0.98f);
    c[ImGuiCol_Border] = c[ImGuiCol_Separator] = v4(p.border);
    c[ImGuiCol_BorderShadow] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_FrameBg] = v4(p.frame);
    c[ImGuiCol_FrameBgHovered] = v4(p.frameHi);
    c[ImGuiCol_FrameBgActive] = v4(p.frameHi);
    c[ImGuiCol_TitleBg] = c[ImGuiCol_TitleBgCollapsed] = v4(p.bg);
    c[ImGuiCol_TitleBgActive] = v4(p.bg);
    c[ImGuiCol_MenuBarBg] = v4(p.bg);
    c[ImGuiCol_ScrollbarBg] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_ScrollbarGrab] = v4(p.button);
    c[ImGuiCol_ScrollbarGrabHovered] = c[ImGuiCol_ScrollbarGrabActive] = v4(p.buttonHi);
    c[ImGuiCol_CheckMark] = accent;
    c[ImGuiCol_SliderGrab] = v4(p.muted);
    c[ImGuiCol_SliderGrabActive] = accent;
    c[ImGuiCol_Button] = v4(p.button);
    c[ImGuiCol_ButtonHovered] = v4(p.buttonHi);
    c[ImGuiCol_ButtonActive] = v4(p.buttonHi);
    c[ImGuiCol_Header] = v4(p.card);
    c[ImGuiCol_HeaderHovered] = v4(p.button);
    c[ImGuiCol_HeaderActive] = v4(p.buttonHi);
    c[ImGuiCol_SeparatorHovered] = c[ImGuiCol_SeparatorActive] = accent;
    c[ImGuiCol_ResizeGrip] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_ResizeGripHovered] = v4(p.buttonHi);
    c[ImGuiCol_ResizeGripActive] = accent;
    c[ImGuiCol_Tab] = c[ImGuiCol_TabDimmed] = v4(p.bg);
    c[ImGuiCol_TabHovered] = v4(p.button);
    c[ImGuiCol_TabSelected] = c[ImGuiCol_TabDimmedSelected] = v4(p.panel);
    c[ImGuiCol_TabSelectedOverline] = accent;
    c[ImGuiCol_TabDimmedSelectedOverline] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_DockingPreview] = ImVec4(accent.x, accent.y, accent.z, 0.5f);
    c[ImGuiCol_DockingEmptyBg] = v4(p.bg);
    c[ImGuiCol_TextSelectedBg] = ImVec4(accent.x, accent.y, accent.z, 0.35f);
    c[ImGuiCol_NavHighlight] = accent;
    c[ImGuiCol_PlotHistogram] = accent;
    c[ImGuiCol_ModalWindowDimBg] = ImVec4(0, 0, 0, 0.45f);

    ThemeColors& t = theme();
    t.canvas = u32(p.canvas);
    t.viewerBg = u32(p.viewerBg);
    t.accent = u32(p.accent);
    t.accentDim = u32(p.accent, 70);
    t.card = u32(p.card);
    t.cardBorder = u32(p.border);
    t.frame = u32(p.frame);
    t.grid = u32(p.grid);
    t.tile = u32(p.tile);
    t.tileText = u32(p.tileText);
    t.text = u32(p.text);
    t.muted = u32(p.muted);
    t.value = u32(p.value);
    t.icon = u32(p.icon);
    t.segment = u32(p.frame);
    t.segmentOn = u32(p.button);
    t.bg = u32(p.bg);
    t.rounding = rnd;
}

// ------------------------------------------------------------------ presets

namespace fs = std::filesystem;

std::string lookPresetDir() { return (fs::path(brand::configDir()) / "looks").string(); }

namespace {
std::string safeName(const std::string& name) {  // a file name from a preset name
    std::string s;
    for (char ch : name) s += (std::isalnum((unsigned char)ch) || ch == ' ' || ch == '-' || ch == '_' || ch == '(' || ch == ')') ? ch : '_';
    while (!s.empty() && s.back() == ' ') s.pop_back();
    return s;
}
bool writeJson(const fs::path& p, const json& j, std::string* err) {
    std::error_code ec;
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    std::ofstream out(p);
    if (!(out << j.dump(2))) {
        if (err) *err = "can't write " + p.string();
        return false;
    }
    return true;
}
bool readJson(const fs::path& p, json& j, std::string* err) {
    try {
        std::ifstream in(p);
        if (!in) {
            if (err) *err = "can't read " + p.string();
            return false;
        }
        j = json::parse(in);
        if (!j.is_object()) throw std::runtime_error("not a look");
        return true;
    } catch (std::exception& e) {
        if (err) *err = p.filename().string() + ": " + e.what();
        return false;
    }
}
}  // namespace

std::vector<std::string> lookPresetNames() {
    std::vector<std::string> r;
    std::error_code ec;
    for (auto& e : fs::directory_iterator(lookPresetDir(), ec))
        if (e.path().extension() == ".json") r.push_back(e.path().stem().string());
    std::sort(r.begin(), r.end());
    return r;
}

bool saveLookPreset(const std::string& name, std::string* err) {
    const std::string fn = safeName(name);
    if (fn.empty()) {
        if (err) *err = "give the preset a name";
        return false;
    }
    json j = lookToJson(look());
    j["name"] = name;
    return writeJson(fs::path(lookPresetDir()) / (fn + ".json"), j, err);
}

bool loadLookPreset(const std::string& name, std::string* err) {
    json j;
    if (!readJson(fs::path(lookPresetDir()) / (safeName(name) + ".json"), j, err)) return false;
    look() = lookFromJson(j);
    return true;
}

bool deleteLookPreset(const std::string& name) {
    std::error_code ec;
    return fs::remove(fs::path(lookPresetDir()) / (safeName(name) + ".json"), ec);
}

bool exportLook(const std::string& path, std::string* err) {
    fs::path p(path);
    if (p.extension() != ".json") p += ".json";
    json j = lookToJson(look());
    j["name"] = p.stem().string();
    return writeJson(p, j, err);
}

std::string importLook(const std::string& path, std::string* err) {
    json j;
    if (!readJson(path, j, err)) return "";
    look() = lookFromJson(j);
    const std::string name = safeName(j.value("name", fs::path(path).stem().string()));
    if (!saveLookPreset(name, err)) return "";
    return name;
}

}  // namespace strata::ui
