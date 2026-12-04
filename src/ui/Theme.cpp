// Themes: the ImGui style plus the colours Welder draws by hand (node graph canvas and tiles,
// viewer surround, cards, toolbar icons). Five palettes; Graphite is the default. The other themes
// (Linux Dark, Studio Light, Mono ...) are looks over one of these palettes (kThemeLooks below).
//   graphite  neutral greys, amber accent (the classic look, refined)
//   forge     warm charcoal, molten orange accent
//   midnight  cool blue-black, teal accent
//   neutral   true mid grey, quiet blue accent (colour-critical work)
//   linux     flat mid-dark grey, compact square panels, solid node tiles, black pipes (a classic
//             workstation compositor feel)
// Each one is a starting Look (Look.h): Preferences > Appearance changes any of it.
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
    static const std::vector<std::string> n = {"graphite",  "forge",  "midnight",      "neutral",    "linux",  "linux-dark",
                                               "studio-light", "slate", "mono",         "outline",    "harbor", "pewter",
                                               "retro-desktop", "soft-glass", "hacker", "workstation"};
    return n;
}

std::string themeLabel(const std::string& name) {
    if (name == "forge") return "Forge (warm, orange)";
    if (name == "graphite") return "Graphite (grey, amber)";
    if (name == "midnight") return "Midnight (blue-black, teal)";
    if (name == "neutral") return "Neutral (mid grey, for grading)";
    if (name == "linux") return "Linux (flat grey, compact, solid nodes)";
    if (name == "linux-dark") return "Linux Dark (Linux, darker)";
    if (name == "studio-light") return "Studio Light (light grey, pastel nodes)";
    if (name == "slate") return "Slate (blue-grey, teal, bevelled nodes)";
    if (name == "mono") return "Mono (greyscale, square)";
    if (name == "outline") return "Outline (black and white, coloured edges)";
    if (name == "harbor") return "Harbor (blue-grey, underlined nodes)";
    if (name == "pewter") return "Pewter (mid grey, pill nodes, curved pipes)";
    if (name == "retro-desktop") return "Retro Desktop (90s desktop, raised 3D)";
    if (name == "soft-glass") return "Soft Glass (light, soft blue)";
    if (name == "hacker") return "Hacker (black and green, pixel font)";
    if (name == "workstation") return "Workstation (old Unix, slate and tan)";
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

// The palette a theme's look starts from (the five palettes are themes of their own too).
std::string paletteOf(const std::string& theme) {
    if (theme == "linux-dark") return "linux";
    if (theme == "slate" || theme == "harbor" || theme == "workstation") return "midnight";
    if (theme == "studio-light" || theme == "mono" || theme == "outline" || theme == "pewter" || theme == "retro-desktop" ||
        theme == "soft-glass" || theme == "hacker")
        return "neutral";
    return theme;
}

// The themes that are looks over a palette: the look's values (lookFromJson's keys) over the defaults.
const std::map<std::string, const char*>& themeLooks() {
    static const std::map<std::string, const char*> m = {
        {"linux-dark", R"({"brightness":0.13,"contrast":1.1,"canvas":"#2E2E2E","viewer_bg":"#121212","pipe":"#000000","mask_pipe":"#1C1C1C","node_colors":{"Read":"#8C8C8C","Write":"#B8A23A","Image":"#8C8C8C","Merge":"#3D66A8","Filter":"#B86E2C","Draw":"#4A8F46","Color":"#7E67A8","Transform":"#97708A","Keyer":"#2F857D","Channel":"#8A674A","Time":"#6F9682","Viewer":"#555555"}})"},
        {"studio-light", R"({"brightness":0.66,"contrast":0.9,"accent":"#2F6FD0","canvas":"#B4B4B4","viewer_bg":"#6E6E6E","compact":true,"square":false,"labels_right":true,"buttons_right":true,"grid_dots":false,"tiles":"solid","shape":"rounded","tint_pipes":false,"pipe":"#262626","mask_pipe":"#5A5A5A","node_text":"dark","fit_panels":true,"node_colors":{"Read":"#D6D6D6","Write":"#F0DC78","Image":"#D6D6D6","Merge":"#8DB0E8","Filter":"#F0AE72","Draw":"#94D08F","Color":"#C2B0E6","Transform":"#DDB3CB","Keyer":"#7FCFC6","Channel":"#D2B08E","Time":"#B5D6C4","Viewer":"#A0A0A0"}})"},
        {"slate", R"({"brightness":0.19,"accent":"#4FD1C5","compact":true,"labels_right":true,"tiles":"solid","shape":"bevel","tint_pipes":false,"pipe":"#9AA8BC","mask_pipe":"#5E6B80","grid_dots":false,"node_text":"auto","fit_panels":true,"node_colors":{"Read":"#7D8898","Write":"#C9B86A","Image":"#7D8898","Merge":"#5B7FB8","Filter":"#C08A5A","Draw":"#6AA37A","Color":"#8E7FB8","Transform":"#A07F9E","Keyer":"#4F9E98","Channel":"#9C8466","Time":"#7FA39A","Viewer":"#56627A"}})"},
        {"mono", R"({"brightness":0.18,"contrast":0.85,"accent":"#E0E0E0","canvas":"#262626","viewer_bg":"#2E2E2E","square":true,"compact":true,"tiles":"strip","shape":"square","tint_pipes":false,"pipe":"#8A8A8A","mask_pipe":"#555555","grid_dots":false,"node_colors":{"Image":"#9A9A9A","Read":"#9A9A9A","Write":"#C8C8C8","Merge":"#7A8AA0","Filter":"#A09080","Draw":"#88A088","Color":"#9C94A8","Transform":"#A0909A","Keyer":"#80A09C","Channel":"#A09888","Time":"#90A098","Viewer":"#707070"}})"},
        {"outline", R"({"brightness":0.07,"contrast":1.4,"accent":"#FFFFFF","text":"#F2F2F2","canvas":"#000000","viewer_bg":"#000000","square":false,"compact":false,"tiles":"outline","shape":"rounded","node_text":"light","tint_pipes":false,"pipe":"#E6E6E6","mask_pipe":"#7A7A7A","grid_dots":true,"node_colors":{"Image":"#BDBDBD","Read":"#BDBDBD","Write":"#FFD23F","Merge":"#3FA0FF","Filter":"#FF8A2A","Draw":"#45D16B","Color":"#B57BFF","Transform":"#FF6FB5","Keyer":"#2FE0C8","Channel":"#E0A060","Time":"#9AE6B4","Viewer":"#8A8A8A"}})"},
        {"harbor", R"({"brightness":0.16,"contrast":1.15,"accent":"#F05A3C","text":"#D8DCE2","canvas":"#262A31","viewer_bg":"#1B1E23","square":true,"compact":true,"tiles":"underline","shape":"square","node_text":"light","tint_pipes":false,"pipe":"#E8C547","mask_pipe":"#4AA8FF","grid_dots":true,"labels_right":true,"node_colors":{"Image":"#D0D0D0","Read":"#D0D0D0","Write":"#D0D0D0","Merge":"#B8B8B8","Filter":"#F0962E","Draw":"#E0E0E0","Color":"#C04AD8","Transform":"#4AA8FF","Keyer":"#3FCB6E","Channel":"#E8C547","Time":"#FFFFFF","Viewer":"#8A8A8A"}})"},
        {"pewter", R"({"brightness":0.3,"contrast":0.8,"accent":"#C9C46A","text":"#E4E4E4","canvas":"#4C4C4C","viewer_bg":"#3E3E3E","square":false,"compact":true,"tiles":"solid","shape":"pill","node_text":"dark","tint_pipes":false,"pipe":"#EDEDED","mask_pipe":"#9A9A9A","grid_dots":false,"node_colors":{"Image":"#C8CBB8","Read":"#C8CBB8","Write":"#D9D58A","Merge":"#C9CEC0","Filter":"#C6CBBE","Draw":"#CFD4B0","Color":"#C3C8C8","Transform":"#BFC6D0","Keyer":"#BFD0C4","Channel":"#D0C8B8","Time":"#C8C8C8","Viewer":"#A8A8A8"},"curved_pipes":true})"},
        {"retro-desktop", R"({"brightness":0.75,"contrast":1.5,"accent":"#000080","text":"#000000","canvas":"#008080","viewer_bg":"#000000","square":true,"compact":false,"tiles":"solid","shape":"bevel","node_text":"auto","tint_pipes":false,"pipe":"#FFFFFF","mask_pipe":"#C0C0C0","grid_dots":false,"buttons_right":true,"node_colors":{"Image":"#C0C0C0","Read":"#C0C0C0","Write":"#FFFF00","Merge":"#0000FF","Filter":"#FF8000","Draw":"#00C000","Color":"#C000C0","Transform":"#00C0C0","Keyer":"#008000","Channel":"#808000","Time":"#FFFFFF","Viewer":"#808080"},"raised":true,"font":"pixel"})"},
        {"soft-glass", R"({"brightness":0.9,"contrast":0.7,"accent":"#2F7BF6","text":"#1D1D1F","canvas":"#E8E8EC","viewer_bg":"#2B2B2E","square":false,"compact":false,"tiles":"solid","shape":"rounded","node_text":"auto","tint_pipes":true,"grid_dots":true,"buttons_right":true,"labels_right":true,"fit_panels":true,"node_colors":{"Image":"#D1D1D6","Read":"#D1D1D6","Write":"#FFD60A","Merge":"#64A8FF","Filter":"#FF9F43","Draw":"#5FD178","Color":"#BF8CFF","Transform":"#FF7FAF","Keyer":"#40D0C8","Channel":"#D8B48A","Time":"#A0E0C0","Viewer":"#8E8E93"}})"},
        {"hacker", R"({"brightness":0.02,"contrast":1.6,"accent":"#33FF66","text":"#33FF66","canvas":"#000000","viewer_bg":"#000000","square":true,"compact":true,"tiles":"outline","shape":"square","node_text":"light","tint_pipes":false,"pipe":"#1FAF46","mask_pipe":"#0B5F24","grid_dots":true,"labels_right":true,"node_colors":{"Image":"#33FF66","Read":"#33FF66","Write":"#33FF66","Merge":"#33FF66","Filter":"#33FF66","Draw":"#33FF66","Color":"#33FF66","Transform":"#33FF66","Keyer":"#33FF66","Channel":"#33FF66","Time":"#33FF66","Viewer":"#33FF66"},"font":"pixel"})"},
        {"workstation", R"({"brightness":0.42,"contrast":1.35,"accent":"#E2C48E","text":"#F4F1EA","canvas":"#4F5E73","viewer_bg":"#2E3644","square":true,"compact":false,"tiles":"solid","shape":"bevel","node_text":"dark","tint_pipes":false,"pipe":"#F0E6D2","mask_pipe":"#9AA6B6","grid_dots":false,"buttons_right":false,"labels_right":true,"node_colors":{"Image":"#C9BFA9","Read":"#C9BFA9","Write":"#E2C48E","Merge":"#A9B8CC","Filter":"#D4A884","Draw":"#B5C49A","Color":"#BBA9C9","Transform":"#C9A9B5","Keyer":"#9EC4BE","Channel":"#CDB48E","Time":"#B8C8B8","Viewer":"#8E96A2"},"raised":true,"font":"pixel"})"},
    };
    return m;
}

Palette palette(const std::string& themeName) {
    const std::string name = paletteOf(themeName);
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
        if (target > 150) {  // a light interface: dark text (unless the look has its own) and dark icons
            if (l.text < 0) {
                p.text = {22, 22, 22};
                p.muted = {70, 70, 70};
                p.value = {0, 0, 0};
            }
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

static void applyLookJson(Look& l, const json& j);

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
    if (auto it = themeLooks().find(l.base); it != themeLooks().end()) applyLookJson(l, json::parse(it->second));
    return l;
}

json lookToJson(const Look& l) {
    json j = {{"base", l.base},       {"brightness", l.brightness}, {"contrast", l.contrast},   {"accent", l.accent},
              {"text", l.text},       {"canvas", l.canvas},         {"viewer_bg", l.viewerBg},  {"compact", l.compact},
              {"square", l.square},   {"labels_right", l.labelsRight}, {"buttons_right", l.buttonsRight},
              {"grid_dots", l.gridDots}, {"tiles", l.tiles},        {"shape", l.shape},         {"node_text", l.nodeText},
              {"tint_pipes", l.tintPipes}, {"pipe", l.pipe},        {"mask_pipe", l.maskPipe},
              {"viewer_rows", l.viewerRows}, {"fit_panels", l.fitPanels}, {"raised", l.raised}, {"font", l.font},
              {"curved_pipes", l.curvedPipes}};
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

// j's values over l (missing ones keep l's)
static void applyLookJson(Look& l, const json& j) {
    if (!j.is_object()) return;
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
    flag("raised", l.raised);
    str("font", l.font, {"default", "pixel"});
    flag("curved_pipes", l.curvedPipes);
    if (j.contains("node_colors") && j["node_colors"].is_object()) {
        l.nodeColors.clear();
        for (auto& [k, v] : j["node_colors"].items()) {
            const int c = hexValue(v, -1);
            if (c >= 0) l.nodeColors[k] = c;
        }
    }
}

Look lookFromJson(const json& j) {
    Look l = builtinLook(j.is_object() ? j.value("base", std::string("graphite")) : std::string("graphite"));
    applyLookJson(l, j);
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
    if (l.raised) {  // old-desktop 3D: fields and buttons with a light edge and a dark shadow below and right
        s.FrameBorderSize = 1;
        const RGB pn = p.panel;
        c[ImGuiCol_Border] = v4({clamp255(pn.r + (255 - pn.r) * 0.6f), clamp255(pn.g + (255 - pn.g) * 0.6f), clamp255(pn.b + (255 - pn.b) * 0.6f)});
        c[ImGuiCol_BorderShadow] = v4({clamp255(pn.r * 0.3f), clamp255(pn.g * 0.3f), clamp255(pn.b * 0.3f)});
    }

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
    // the font: the pixel one in place of all three (main.cpp loads it beside Roboto)
    if (!t.regular0 && !t.medium0 && !t.small0) t.regular0 = t.regular, t.medium0 = t.medium, t.small0 = t.small;
    const bool px = l.font == "pixel" && t.pixel;
    t.regular = px ? t.pixel : t.regular0;
    t.medium = px ? t.pixel : t.medium0;
    t.small = px ? t.pixel : t.small0;
    if (ImGui::GetCurrentContext() && t.regular) ImGui::GetIO().FontDefault = t.regular;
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
