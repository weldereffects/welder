// Node graph: draw and edit the comp.
//
// Graph coordinates match the classic xpos/ypos (pixels, y down), so imported
// scripts keep their layout. Positions live in Node::ui ("x", "y").
#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <iterator>
#include <functional>
#include <set>

#include "core/Brand.h"
#include "core/Crash.h"
#include "App.h"
#include "core/Audio.h"
#include "GL.h"
#include "Keymap.h"
#include "Panels.h"
#include "core/NetPath.h"
#include "nodes/NodeUtils.h"
#include "nodes/PrecompNode.h"
#include "io/MovieIO.h"
#include "io/ImageIO.h"
#include "core/NkExport.h"
#include "core/Schema.h"
#include "imgui_internal.h"

#include <limits>

namespace strata::ui {

namespace {

constexpr float kNodeW = 100, kNodeH = 22, kNodeHSub = 34, kDot = 12, kStub = 30;

bool hasPos(const Node* n) { return n->ui.contains("x") && n->ui.contains("y"); }
ImVec2 pos(const Node* n) {
    return ImVec2(n->ui.value("x", 0.0f), n->ui.value("y", 0.0f));
}
void setPos(Node* n, ImVec2 p) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) {  // (a NaN would be saved as null: issue #14)
        crash::crumb("node graph: non-finite position for " + n->name + " ignored");
        return;
    }
    n->ui["x"] = std::round(p.x);
    n->ui["y"] = std::round(p.y);
}

// A Precomp is a backdrop too (it holds the nodes on it), with a port at its top and OUT at its bottom.
bool isPrecomp(const Node* n) { return n->type == "Precomp"; }
bool isBackdrop(const Node* n) { return n->type == "Backdrop" || isPrecomp(n); }
bool isNote(const Node* n) { return n->type == "StickyNote"; }
bool isAnnotation(const Node* n) { return isBackdrop(n) || isNote(n); }

// A node's label (Node tab) with the .nk [value knob] filled in.
std::string expandLabel(const Node* n, std::string t) {
    size_t a;
    while ((a = t.find("[value ")) != std::string::npos) {
        size_t b = t.find(']', a);
        if (b == std::string::npos) break;
        std::string knob = t.substr(a + 7, b - a - 7), v;
        while (!knob.empty() && knob.back() == ' ') knob.pop_back();
        if (n->params.has(knob)) {
            const json& j = n->params.data[knob];
            if (j.is_string()) v = j.get<std::string>();
            else {
                double d = n->params.num(knob, 0, 0);
                char b2[32];
                std::snprintf(b2, sizeof b2, "%g", d);
                v = b2;
            }
        }
        t = t.substr(0, a) + v + t.substr(b + 1);
    }
    return t;
}

std::string subtitleOnly(const Node* n);
// The text under the name: the node's own subtitle, then its label's lines.
std::string subtitle(const Node* n) {
    std::string s = subtitleOnly(n);
    std::string lab = n->ui.value("label", "");
    if (!lab.empty()) s += (s.empty() ? "" : "\n") + expandLabel(n, lab);
    return s;
}

// The knob holding the channels a node works on ("" when it has none).
std::string channelKnob(const Node* n) {
    const NodeDef* d = nodeDef(n->type);
    if (!d) return "";
    for (const char* k : {"channels", "output"})
        for (auto& kd : d->knobs)
            if (kd.name == k && kd.type == Knob::Channels) return k;
    return "";
}
// Its value as text ("rgb", "all", "depth", "R G"), and its default.
std::string channelText(const Node* n, const std::string& knob, std::string* def = nullptr) {
    std::string dv;
    if (const NodeDef* d = nodeDef(n->type))
        for (auto& kd : d->knobs)
            if (kd.name == knob && kd.def.is_string()) dv = kd.def.get<std::string>();
    if (def) *def = dv;
    if (!n->params.has(knob)) return dv;
    const json& v = n->params.data[knob];
    if (v.is_string()) return v.get<std::string>();
    std::string t;
    if (v.is_array())
        for (auto& e : v)
            if (e.is_string()) t += (t.empty() ? "" : " ") + e.get<std::string>();
    return t;
}

std::string subtitleOnly(const Node* n) {
    if (n->type == "Merge") return "(" + n->params.str("operation", "over") + ")";
    if (n->type == "FrameHold") return "(frame " + std::to_string((long)std::lround(n->params.num("first_frame", 0, 1))) + ")";
    if (n->type == "Group") {
        std::string gz = n->params.str("gizmo", "");
        return gz.empty() ? "(group)" : "(" + std::filesystem::path(gz).stem().string() + ")";
    }
    if (n->type == "Input") return "(input " + std::to_string((int)n->params.num("number", 0, 0)) + ")";
    if (n->type == "Read" || n->type == "Write") {
        std::string f = n->params.str("file");
        return f.empty() ? "" : std::filesystem::path(f).filename().string();
    }
    if (n->type == "OFX") {
        std::string id = n->params.str("plugin");
        auto dot = id.rfind('.');
        return dot == std::string::npos ? id : id.substr(dot + 1);
    }
    if (isPlaceholderType(n->type)) return "(unsupported " + placeholderClass(n->type) + ")";
    {  // value nodes: what they do
        char b[96];
        auto g = [&](const char* k, double d) { return n->params.num(k, 0, d); };
        if (n->type == "Math") return "(" + n->params.str("operation", "add") + ")";
        if (n->type == "Value") {
            std::snprintf(b, sizeof b, "%.4g%s", g("value", 0.5), params::isAnimated(n->params.data.value("value", json())) ? " (animated)" : "");
            return b;
        }
        if (n->type == "MapRange") {
            std::snprintf(b, sizeof b, "(%.3g..%.3g -> %.3g..%.3g)", g("from_min", 0), g("from_max", 1), g("to_min", 0), g("to_max", 1));
            return b;
        }
        if (n->type == "Sample") return "(" + n->params.str("mode", "point") + ", " + n->params.str("channel", "luminance") + ")";
        if (n->type == "Time") return "(" + n->params.str("unit", "frame") + ")";
        if (n->type == "Oscillator") {
            const std::string a = n->params.str("waveform_x", "sine"), b = n->params.str("waveform_y", "sine"), c = n->params.str("waveform_z", "sine");
            return "(" + (a == b && b == c ? a : a + " / " + b + " / " + c) + ")";
        }
        if (n->type == "Cycle") return "(" + n->params.str("mode_x", "normal") + ")";
        if (n->type == "Combine") return "(" + n->params.str("mode", "add") + ")";
    }
    // the classic "(all)": the channels, when they aren't the node's usual ones
    if (std::string k = channelKnob(n); !k.empty() && n->type != "Merge") {
        std::string def, cur = channelText(n, k, &def);
        if (!cur.empty() && cur != def) return "(" + cur + ")";
    }
    return "";
}

// What a pipe carries, short: "rgba", "rgb + depth", "rgba + N + P + 3 more".
std::string channelSummary(const std::vector<std::string>& chans) {
    bool r = false, gch = false, b = false, a = false;
    std::vector<std::string> layers;
    for (auto& c : chans) {
        if (c == "R") r = true;
        else if (c == "G") gch = true;
        else if (c == "B") b = true;
        else if (c == "A") a = true;
        else {
            const size_t dot = c.find('.');
            const std::string l = dot == std::string::npos ? c : c.substr(0, dot);
            if (std::find(layers.begin(), layers.end(), l) == layers.end()) layers.push_back(l);
        }
    }
    std::string t = r && gch && b ? (a ? "rgba" : "rgb") : std::string(r ? "r" : "") + (gch ? "g" : "") + (b ? "b" : "") + (a ? "a" : "");
    for (size_t i = 0; i < layers.size() && i < 3; ++i) t += (t.empty() ? "" : " + ") + layers[i];
    if (layers.size() > 3) t += " + " + std::to_string(layers.size() - 3) + " more";
    return t;
}

bool hexagonal(const Node* n) { return n->type == "FrameHold" || n->type == "TimeOffset"; }

// the classic postage stamp: Reads show a thumbnail above their name (Node tab: postage stamp).
// Any other node shows one when asked (Alt+T, or the Node tab), off by default.
bool hasStamp(const Node* n) {
    if (n->type == "Dot" || n->type == "Viewer" || isAnnotation(n)) return false;
    return n->ui.value("postage_stamp", n->type == "Read");
}
constexpr float kStampW = 88;  // 16:9 inside, about the usual stamp height
float stampHeight(const Node* n) { return hasStamp(n) ? std::round(kStampW * 9.0f / 16.0f) : 0.0f; }

std::vector<std::string> noteLines(const Node* n) {
    std::vector<std::string> lines;
    std::string t = n->params.str("label", "");
    size_t a = 0;
    while (a <= t.size()) {
        size_t b = t.find('\n', a);
        if (b == std::string::npos) b = t.size();
        lines.push_back(t.substr(a, b - a));
        a = b + 1;
    }
    return lines;
}

// Keyframes anywhere in a node's params: animated knobs, shape keys (Roto / SplineWarp,
// GridWarp...), baked tracks and baked transforms - anything stored as a list of keys.
bool holdsKeys(const json& v) {
    if (v.is_object()) {
        for (const char* k : {"keys", "anim", "anim_b"})
            if (auto it = v.find(k); it != v.end() && it->is_array() && !it->empty()) return true;
        for (auto& [k, x] : v.items())
            if ((x.is_object() || x.is_array()) && holdsKeys(x)) return true;
    } else if (v.is_array()) {
        for (auto& x : v)
            if ((x.is_object() || x.is_array()) && holdsKeys(x)) return true;
    }
    return false;
}

// Whether a node is animated, re-checked only after an edit.
bool nodeAnimated(App& app, const Node* n) {
    static std::map<const Node*, std::pair<uint64_t, bool>> cache;
    static uint64_t seen = 0;
    const uint64_t gen = app.editGeneration();
    if (gen != seen) {
        cache.clear();
        seen = gen;
    }
    auto it = cache.find(n);
    if (it != cache.end()) return it->second.second;
    const bool a = holdsKeys(n->params.data);
    cache[n] = {gen, a};
    return a;
}

// Nodes are whole, even sizes so their centres (and the pipes snapped to them) land on whole pixels.
ImVec2 evenSize(float w, float h) { return ImVec2(2.0f * std::ceil(w / 2.0f), 2.0f * std::ceil(h / 2.0f)); }

ImVec2 size(const Node* n) {
    if (n->type == "Dot") return ImVec2(kDot, kDot);
    if (isBackdrop(n)) {
        if (n->ui.value("collapsed", false)) return ImVec2(std::max(kNodeW + 30, 130.0f), 40.0f);  // a node's size
        return ImVec2(std::max(60.0f, n->ui.value("w", 300.0f)), std::max(40.0f, n->ui.value("h", 200.0f)));
    }
    if (isNote(n)) {
        float w = 80, h = 8;
        for (auto& l : noteLines(n)) {
            w = std::max(w, ImGui::CalcTextSize(l.c_str()).x + 16);
            h += ImGui::GetFontSize() + 2;
        }
        return ImVec2(w, std::max(h + 6, 30.0f));
    }
    if (n->type == "Viewer") return ImVec2(std::max(160.0f, std::ceil(ImGui::CalcTextSize(n->name.c_str()).x / 10.0f) * 10.0f + 40.0f), kNodeH);
    // Graph units are pixels at zoom 1, so measure the name at the base font size.
    float w = std::max(kNodeW, std::ceil(ImGui::CalcTextSize(n->name.c_str()).x / 10.0f) * 10.0f + 20.0f);
    const float stamp = stampHeight(n);
    if (stamp > 0) w = std::max(w, kStampW + 8);
    std::string sub = subtitle(n);
    if (sub.empty()) return evenSize(w, kNodeH + stamp);
    int lines = 1 + (int)std::count(sub.begin(), sub.end(), '\n');
    for (size_t a = 0; a <= sub.size();) {  // labels widen the node, as is standard
        size_t b = sub.find('\n', a);
        if (b == std::string::npos) b = sub.size();
        w = std::max(w, std::min(300.0f, ImGui::CalcTextSize(sub.substr(a, b - a).c_str()).x * 0.82f + 16));
        a = b + 1;
    }
    return evenSize(w, kNodeHSub + (lines - 1) * (ImGui::GetFontSize() * 0.82f + 1) + stamp);
}

// The postage stamps' textures (RGBA8, display-encoded), per node.
struct Stamp {
    GLuint tex = 0;
    int w = 0, h = 0;
    uint64_t serial = 0;
    std::vector<std::string> channels;
};
std::map<std::string, Stamp> gStamps;

const Stamp* stampFor(App& app, const Node* n) {
    auto t = app.thumbnail(n->name);
    Stamp& st = gStamps[n->name];
    if (t && t->image && t->serial != st.serial) {
        st.serial = t->serial;
        const Image& im = *t->image;
        const int W = std::max(1, t->w), H = std::max(1, t->h);
        std::vector<unsigned char> px((size_t)W * H * 4, 0);
        const int R = im.ch("R"), G = im.ch("G"), B = im.ch("B");
        auto enc = [](float v) {  // linear -> sRGB, for a picture of the image (not a colour-managed view)
            v = v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(std::max(v, 0.0f), 1.0f / 2.4f) - 0.055f;
            return (unsigned char)std::clamp((int)std::lround(v * 255.0f), 0, 255);
        };
        for (int row = 0; row < H; ++row) {
            const int y = H - 1 - row;  // images are bottom row first
            for (int x = 0; x < W; ++x) {
                unsigned char* o = &px[((size_t)row * W + x) * 4];
                o[3] = 255;
                if (!im.bounds.contains(x, y)) continue;
                const float* p = im.px(x, y);
                const float r = R >= 0 ? p[R] : 0;
                o[0] = enc(r);
                o[1] = enc(G >= 0 ? p[G] : r);
                o[2] = enc(B >= 0 ? p[B] : r);
            }
        }
        if (!st.tex) glGenTextures(1, &st.tex);
        glBindTexture(GL_TEXTURE_2D, st.tex);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
        st.w = W;
        st.h = H;
        st.channels = im.channels;
    }
    return st.tex ? &st : nullptr;
}

ImU32 nodeColor(const Node* n) {
    if (isPlaceholderType(n->type)) return categoryColor("?");
    if (n->ui.contains("tile_color") && n->ui["tile_color"].is_array() && n->ui["tile_color"].size() >= 3) {  // Node tab colour
        const json& c = n->ui["tile_color"];
        return ImGui::ColorConvertFloat4ToU32(ImVec4(c[0].get<float>(), c[1].get<float>(), c[2].get<float>(), 1));
    }
    if (n->params.has("tile_color")) {  // a colour of the node's own (the classic tile_color)
        auto c = n->params.vec<4>("tile_color", 0, {0.5, 0.5, 0.5, 1});
        return ImGui::ColorConvertFloat4ToU32(ImVec4((float)c[0], (float)c[1], (float)c[2], 1));
    }
    return lookNodeColor(n->type, categoryOf(n->type));  // Preferences > Colours, else the category's
}

// A Precomp's tabs (graph space): its title on top (input 1 enters its top; its bottom feeds the
// nodes inside), OUT below (input 0 enters its top; its bottom is the output).
constexpr float kTabH = 26;
bool precompOpen(const Node* n) { return isPrecomp(n) && !n->ui.value("collapsed", false); }
std::string precompLabel(const Node* n) {
    std::string l = n->params.str("label", "Precomp");
    return l.empty() ? n->name : l;
}
void precompTabs(const Node* n, ImVec2& t0, ImVec2& t1, ImVec2& o0, ImVec2& o1) {
    const ImVec2 p = pos(n), s = size(n);
    const float cx = p.x + s.x / 2;
    const float tw = std::clamp(ImGui::CalcTextSize(precompLabel(n).c_str()).x * 1.25f + 40, 90.0f, std::max(90.0f, s.x - 40));
    t0 = ImVec2(cx - tw / 2, p.y - kTabH);
    t1 = ImVec2(cx + tw / 2, p.y);
    o0 = ImVec2(cx - 40, p.y + s.y);
    o1 = ImVec2(cx + 40, p.y + s.y + kTabH);
}
// Where the nodes inside take what's piped into the top from.
ImVec2 precompInnerPort(const Node* n) { return ImVec2(pos(n).x + size(n).x / 2, pos(n).y); }

// Side ports (Preferences > Node Graph > A and mask inputs on the side, on by default): on a
// node whose input 0 is B (Merge and the like), B stays top-centre, so the B pipe runs straight
// down; A, A2... come in on the left or right side, whichever faces the node they come from, and
// so do masks on every node. Unconnected: A on the left, mask on the right. A source within a
// deadzone either side of the node's centre keeps the side it had (no flicker while it's dragged
// over / under the node). The sides are display state only: nothing is saved.
bool gSidePorts = true;
// Preferences > Node Graph > flow: false = top to bottom (the classic), true = left to right (inputs
// on the left edge, the output on the right, A and masks on the top / bottom edges).
bool gHorizontal = false;
constexpr float kSideDeadzone = 24;  // graph px either side of the node's centre
std::map<std::pair<const Node*, int>, bool> gPortLeft;  // the side each port was last on

bool bInputNode(const Node* n) { return n->maxInputs() > 1 && n->inputLabel(0) == "B"; }
bool isALabel(const std::string& l) {
    if (l.empty() || l[0] != 'A') return false;
    for (size_t k = 1; k < l.size(); ++k)
        if (!std::isdigit((unsigned char)l[k])) return false;
    return true;
}
// Input i comes in on a side (an A on a B node, or a mask), with side ports on.
bool sidePort(const Node* n, int i) {
    if (!gSidePorts || Node::isKnobIndex(i)) return false;
    const std::string l = n->inputLabel(i);
    return l == "mask" || (isALabel(l) && bInputNode(n));
}
// The side a side port is on: towards its source, with the deadzone.
bool portLeft(const Node* n, int i) {
    const bool mask = n->inputLabel(i) == "mask";
    auto key = std::make_pair(n, i);
    const Node* src = n->input(i);
    if (!src || !hasPos(src)) {
        gPortLeft.erase(key);
        return !mask;
    }
    // (left to right: "left" is the top edge, and the source's height decides)
    const float cx = gHorizontal ? pos(n).y + size(n).y / 2 : pos(n).x + size(n).x / 2;
    const float sx = gHorizontal ? pos(src).y + size(src).y / 2 : pos(src).x + size(src).x / 2;
    bool left;
    if (sx < cx - kSideDeadzone) left = true;
    else if (sx > cx + kSideDeadzone) left = false;
    else {
        auto it = gPortLeft.find(key);
        left = it != gPortLeft.end() ? it->second : !mask;
    }
    gPortLeft[key] = left;
    return left;
}

// Where input i enters the node, and the direction a stub points away from it.
ImVec2 inputPoint(const Node* n, int i, ImVec2* dir) {
    ImVec2 p = pos(n), s = size(n);
    if (isPrecomp(n)) {
        *dir = ImVec2(0, -1);
        if (!precompOpen(n)) return ImVec2(p.x + s.x / 2, p.y);
        return i == 1 ? ImVec2(p.x + s.x / 2, p.y - kTabH) : ImVec2(p.x + s.x / 2, p.y + s.y);
    }
    std::string label = Node::isKnobIndex(i) ? std::string() : n->inputLabel(i);
    if (n->type == "Viewer") {  // ten pipes across the top, 1 on the left ... 0 on the right
        *dir = ImVec2(0, -1);
        return ImVec2(p.x + s.x * (i + 0.5f) / 10, p.y);
    }
    if (n->type == "Dot") {  // pipes run through a Dot's centre, so a corner made with Dots is square
        *dir = gHorizontal ? ImVec2(-1, 0) : ImVec2(0, -1);
        return ImVec2(p.x + s.x / 2, p.y + s.y / 2);
    }
    if (gHorizontal) {
        // Left to right: main inputs down the left edge; side ports (A on a B node, masks, exposed
        // knobs) along the top or bottom edge, the top for A / knobs, the bottom for masks (with side
        // ports on, whichever faces the source).
        const bool knob = Node::isKnobIndex(i);
        auto onSide = [&](int k) { return Node::isKnobIndex(k) || sidePort(n, k) || (!gSidePorts && n->inputLabel(k) == "mask"); };
        auto topOf = [&](int k) {
            if (Node::isKnobIndex(k)) return true;
            if (gSidePorts && sidePort(n, k)) return portLeft(n, k);
            return n->inputLabel(k) != "mask";
        };
        if (onSide(i)) {
            const bool top = topOf(i);
            int at = 0, count = 0;
            for (int k = 0; k < n->maxInputs(); ++k)
                if (onSide(k) && topOf(k) == top) {
                    if (k == i) at = count;
                    ++count;
                }
            if (top) {
                if (knob) at = count + (i - Node::kKnobBase);
                count += (int)n->knobInputs.size();
            }
            const float gap = count <= 1 ? 0.0f : std::clamp((s.x - 12) / (count - 1), 12.0f, 22.0f);
            const float x0 = std::max(p.x + 6, p.x + s.x / 2 - gap * (count - 1) / 2);
            *dir = ImVec2(0, top ? -1.0f : 1.0f);
            return ImVec2(std::round(x0 + gap * at), top ? p.y : p.y + s.y);
        }
        int at = 0, count = 0;
        for (int k = 0; k < std::max(n->maxInputs(), i + 1); ++k)
            if (!onSide(k)) {
                if (k == i) at = count;
                if (k < n->maxInputs() || k == i) ++count;
            }
        const float gap = count <= 1 ? 0.0f : std::clamp((s.y - 6) / (count - 1), 6.0f, 12.0f);
        const float y0 = std::max(p.y + 3, p.y + s.y / 2 - gap * (count - 1) / 2);
        *dir = ImVec2(-1, 0);
        return ImVec2(p.x, std::round(count <= 1 ? p.y + s.y / 2 : y0 + gap * at));
    }
    if (gSidePorts) {
        // Side ports, one under the other on each side in input order (A, mask, A2, ...; exposed
        // knobs last on the left), spread about the middle of the side.
        const bool knob = Node::isKnobIndex(i);
        if (knob || sidePort(n, i)) {
            const bool left = knob || portLeft(n, i);
            int at = 0, count = 0;
            for (int k = 0; k < n->maxInputs(); ++k)
                if (sidePort(n, k) && portLeft(n, k) == left) {
                    if (k == i) at = count;
                    ++count;
                }
            if (left) {
                const int nk = (int)n->knobInputs.size();
                if (knob) at = count + (i - Node::kKnobBase);
                count += nk;
            }
            const float gap = count <= 1 ? 0.0f : std::clamp((s.y - 8) / (count - 1), 9.0f, 14.0f);
            const float y0 = std::max(p.y + 4, p.y + s.y / 2 - gap * (count - 1) / 2);
            *dir = ImVec2(left ? -1.0f : 1.0f, 0);
            return ImVec2(left ? p.x : p.x + s.x, std::round(y0 + gap * at));
        }
        *dir = ImVec2(0, -1);
        if (bInputNode(n)) {  // B top-centre; anything else along the top (a depth input) out to the right
            if (i == 0) return ImVec2(std::round(p.x + s.x / 2), p.y);
            int j = 0;
            for (int k = 1; k < i; ++k)
                if (!sidePort(n, k)) ++j;
            return ImVec2(std::round(p.x + s.x * std::min(0.78f + 0.08f * j, 0.96f)), p.y);
        }
    }
    if (Node::isKnobIndex(i)) {  // exposed knobs: down the left side, one under the other
        *dir = ImVec2(-1, 0);
        return ImVec2(p.x, p.y + std::min(s.y * 0.5f, 10.0f) + 14.0f * (i - Node::kKnobBase));
    }
    // Masks come in on the right side, one under the other; every other input along the top.
    int maskIdx = 0, topIdx = 0, tops = 0;
    for (int k = 0; k < std::max(n->maxInputs(), i + 1); ++k) {
        const bool m = n->inputLabel(k) == "mask";
        if (k < i) (m ? maskIdx : topIdx) += 1;
        if (!m && k < n->maxInputs()) ++tops;
    }
    if (label == "mask") {
        *dir = ImVec2(1, 0);
        return ImVec2(p.x + s.x, p.y + std::min(s.y * 0.5f + 12.0f * maskIdx, s.y - 2));
    }
    *dir = ImVec2(0, -1);
    if (tops <= 1) return ImVec2(p.x + s.x / 2, p.y);
    // B (input 0) a third of the way in, A two thirds; any more (A2, A3...) out by the right edge,
    // so B and A stay put as extra inputs come and go
    float t = topIdx == 0 ? 1.0f / 3 : topIdx == 1 ? 2.0f / 3 : 0.88f + 0.04f * (topIdx - 2);
    return ImVec2(std::round(p.x + s.x * std::min(t, 0.96f)), p.y);
}

// The path a pipe takes on screen from a source's output (a) to an input (b) that points away
// along dir: a straight line, or (Preferences: right-angle pipes) down and across with square corners.
std::vector<ImVec2> pipeRouteDown(ImVec2 a, ImVec2 b, ImVec2 dir, bool square, float stub) {
    if (!square || (std::fabs(a.x - b.x) < 0.5f && dir.y < 0 && a.y <= b.y)) return {a, b};
    if (dir.y < 0) {  // into the top
        if (b.y - a.y >= stub) {
            const float mid = std::round((a.y + b.y) / 2);
            return {a, ImVec2(a.x, mid), ImVec2(b.x, mid), b};
        }
        // the source is below: out, across, up past it, across, in
        const float ya = a.y + stub * 0.5f, yb = b.y - stub * 0.5f;
        float xm = std::round((a.x + b.x) / 2);
        if (std::fabs(a.x - b.x) < stub) xm = std::max(a.x, b.x) + stub * 2;
        return {a, ImVec2(a.x, ya), ImVec2(xm, ya), ImVec2(xm, yb), ImVec2(b.x, yb), b};
    }
    // into a side (a mask on the right, an exposed knob on the left)
    const float ex = b.x + dir.x * stub * 0.6f;
    const bool sourceOnThatSide = dir.x * (a.x - ex) > 0;
    if (sourceOnThatSide && a.y < b.y + 0.5f) return {a, ImVec2(a.x, b.y), b};  // down (or level: straight), then across into the side
    const float ya = a.y < b.y ? std::round((a.y + b.y) / 2) : a.y + stub * 0.5f;
    return {a, ImVec2(a.x, ya), ImVec2(ex, ya), ImVec2(ex, b.y), b};
}

// The pipe's path for either flow, as a polyline (hit tests and the Alt+drag cut use the points).
// Left to right is the top-to-bottom layout transposed (x <-> y), so the square routing is shared.
// Curved (Preferences): a smooth S from the output (leaving along outDir) into the input (along -dir).
std::vector<ImVec2> pipeRoute(ImVec2 a, ImVec2 b, ImVec2 dir, bool square, float stub, ImVec2 outDir = ImVec2(0, 1),
                              bool curved = false) {
    if (curved) {
        const float d = std::hypot(b.x - a.x, b.y - a.y);
        if (d < 1.0f) return {a, b};
        const float k = std::clamp(d * 0.45f, stub * 0.6f, stub * 6.0f);
        const ImVec2 c1(a.x + outDir.x * k, a.y + outDir.y * k), c2(b.x + dir.x * k, b.y + dir.y * k);
        std::vector<ImVec2> pts;
        const int steps = std::clamp((int)(d / 12.0f), 8, 32);
        for (int i = 0; i <= steps; ++i) {
            const float t = (float)i / steps, u = 1 - t;
            const float w0 = u * u * u, w1 = 3 * u * u * t, w2 = 3 * u * t * t, w3 = t * t * t;
            pts.push_back(ImVec2(w0 * a.x + w1 * c1.x + w2 * c2.x + w3 * b.x, w0 * a.y + w1 * c1.y + w2 * c2.y + w3 * b.y));
        }
        return pts;
    }
    if (outDir.x == 0) return pipeRouteDown(a, b, dir, square, stub);
    auto T = [](ImVec2 v) { return ImVec2(v.y, v.x); };
    std::vector<ImVec2> pts = pipeRouteDown(T(a), T(b), T(dir), square, stub);
    for (auto& q : pts) q = T(q);
    return pts;
}

ImVec2 outputPoint(const Node* n) {
    ImVec2 p = pos(n), s = size(n);
    if (precompOpen(n)) return ImVec2(p.x + s.x / 2, p.y + s.y + kTabH);
    if (n->type == "Dot") return ImVec2(p.x + s.x / 2, p.y + s.y / 2);
    if (gHorizontal && !isPrecomp(n)) return ImVec2(p.x + s.x, p.y + s.y / 2);
    return ImVec2(p.x + s.x / 2, p.y + s.y);
}
// The way a pipe leaves a node's output.
ImVec2 outputDir(const Node* n) { return gHorizontal && !isPrecomp(n) ? ImVec2(1, 0) : ImVec2(0, 1); }

void autoLayout(Comp& c) {
    // Place nodes without a position under their first input (or in a new column).
    float maxX = 0;
    bool any = false;
    for (auto& n : c.nodes)
        if (hasPos(n.get()) && !isAnnotation(n.get())) {
            maxX = std::max(maxX, pos(n.get()).x);
            any = true;
        }
    float nextCol = any ? maxX + 160 : 0;
    // Topological order so inputs are placed first.
    std::vector<Node*> order;
    std::set<Node*> seen;
    std::function<void(Node*)> visit = [&](Node* n) {
        if (!n || seen.count(n)) return;
        seen.insert(n);
        for (Node* i : n->inputs) visit(i);
        order.push_back(n);
    };
    for (auto& n : c.nodes) visit(n.get());
    for (Node* n : order) {
        if (hasPos(n)) continue;
        Node* in = nullptr;
        for (Node* i : n->inputs)
            if (i) { in = i; break; }
        ImVec2 p = in ? (gHorizontal ? ImVec2(pos(in).x + size(in).x + 60, pos(in).y) : ImVec2(pos(in).x, pos(in).y + 70))
                      : ImVec2(nextCol, 0);
        if (!in) nextCol += 160;
        // Nudge right until free.
        for (int guard = 0; guard < 100; ++guard) {
            bool clash = false;
            for (auto& o : c.nodes)
                if (o.get() != n && o->group == n->group && !isAnnotation(o.get()) && hasPos(o.get()) &&
                    std::fabs(pos(o.get()).x - p.x) < 110 && std::fabs(pos(o.get()).y - p.y) < 40)
                    clash = true;
            if (!clash) break;
            if (gHorizontal) p.y += 50;
            else p.x += 130;
        }
        setPos(n, p);
    }
}

std::string lower(std::string s) {
    for (auto& ch : s) ch = (char)std::tolower((unsigned char)ch);
    return s;
}

// The named nodes plus everything inside the groups among them (at any depth).
// With `backdrops`, collapsed backdrops bring the nodes they hold (copy / duplicate them along).
std::set<std::string> withContents(const Comp& c, std::set<std::string> names, bool backdrops = false) {
    for (bool grew = true; grew;) {
        grew = false;
        if (backdrops)
            for (auto& n : c.nodes)
                if (n->type == "Backdrop" && names.count(n->name) && n->ui.value("collapsed", false))
                    for (auto& m : n->ui.value("members", json::array()))
                        if (m.is_string() && c.find(m.get<std::string>()) && names.insert(m.get<std::string>()).second) grew = true;
        for (auto& n : c.nodes)
            if (!n->group.empty() && names.count(n->group) && names.insert(n->name).second) grew = true;
    }
    return names;
}

}  // namespace

// ------------------------------------------------------------------ actions

void createNode(App& app, UiState& ui, const std::string& type, const json& params, bool branch) {
    if (type == "Read" && !params.contains("file")) {
        // As is standard: the browser first; each file opened (or Next) becomes a Read.
        const ImVec2 at0 = ui.graph.createAt;
        const bool atValid = ui.graph.createAtValid;
        openFileDialog(ui, "Read File(s)", false,
                       {".exr", ".dpx", ".tif", ".tiff", ".png", ".jpg", ".jpeg", ".tga", ".bmp", ".hdr", ".mov", ".mp4", ".mkv",
                        ".avi", ".mxf", ".m4v", ".webm", ".mts"},
                       [&app, &ui, at0, atValid, branch](const std::string& path) {
                           // the first at the click, the next ones beside it
                           ui.graph.createAt = at0;
                           ui.graph.createAtValid = atValid;
                           if (atValid) ui.graph.createAt.x += 130 * (float)ui.graph.readsCreated;
                           ++ui.graph.readsCreated;
                           app.selection.clear();
                           createNode(app, ui, "Read", {{"file", sequencePatternFor(path)}}, branch);
                       },
                       app.compPath.empty() ? "" : std::filesystem::path(app.compPath).parent_path().string());
        ui.fileDialog.allowNext = true;
        ui.graph.readsCreated = 0;
        return;
    }
    if (type == "Precomp") {  // around the selected nodes (or an empty one)
        graphPrecomp(app, ui);
        return;
    }
    // a pipe let go in empty space asked for this node: it goes where the pipe was dropped, wired to it
    const bool wire = ui.graph.wirePending;
    const std::string wireFrom = wire ? ui.graph.wireFrom : "", wireTo = wire ? ui.graph.wireTo : "";
    const int wireToInput = ui.graph.wireToInput;
    ui.graph.wirePending = false;
    std::string sel = wire ? "" : app.selection.size() == 1 ? *app.selection.begin() : "";
    Node* s = app.node(sel);
    ImVec2 at;
    if (gHorizontal && s && branch) at = ImVec2(pos(s).x + size(s).x + 60, pos(s).y + size(s).y + 30);
    else if (gHorizontal && s) at = ImVec2(pos(s).x + size(s).x + 60, pos(s).y);
    else if (s && branch) at = ImVec2(pos(s).x + size(s).x + 40, pos(s).y + size(s).y + 45);
    else if (s) at = ImVec2(pos(s).x, pos(s).y + size(s).y + 45);
    else if (ui.graph.createAtValid) at = ui.graph.createAt;
    else at = ImVec2(ui.graph.pan.x + 200 / ui.graph.zoom, ui.graph.pan.y + 150 / ui.graph.zoom);
    std::string base = type;
    if (type == "OFX") {
        std::string id = params.value("plugin", "Effect");
        base = id.substr(id.rfind('.') + 1);
        base.erase(std::remove_if(base.begin(), base.end(), [](char ch) { return !std::isalnum((unsigned char)ch); }),
                   base.end());
        if (base.empty()) base = "OFX";
    }
    json params0 = params;
    if (type == "ReferenceLink" && !params0.contains("reference_frame")) params0["reference_frame"] = std::round(app.frame);
    if (type == "Puddle" && !params0.contains("size") && app.comp) {  // a new puddle has an edge to drag (older scripts: none)
        const double w = std::max(64, app.comp->format.width);
        params0["size"] = std::round(w * 0.22);
        params0["feather"] = std::round(w * 0.06);
    }
    if (type == "Write" && !params0.contains("file") && app.comp) {  // a new Write is named after the comp
        const std::string f = app.comp->defaultWriteFile();
        if (!f.empty()) params0["file"] = f;
    }
    if (type == "IBKGimme" && !params0.contains("hdr")) params0["hdr"] = true;  // a new one keeps HDR highlights (#164)
    if (type == "EdgeExtend" && !params0.contains("mode")) {  // a new one carries the edge's own colours (#164); older scripts: the smooth fill
        params0["mode"] = "edge colours";
        params0["erode"] = 1;
        params0["smooth"] = 1;
    }
    if (type == "Copy" && !params0.contains("from") && !params0.contains("layer_copy")) {  // a new Copy copies the alpha
        params0["from"] = json::array({"A"});
        params0["to"] = json::array({"A"});
    }
    app.checkpoint();
    std::string level = ui.graph.level;
    const bool onA = app.newNodeOnA;
    app.edit([&app, type, params = params0, sel, at, base, branch, level, wireFrom, wireTo, wireToInput, onA](Comp& c) {
        json uij = {{"x", std::round(at.x)}, {"y", std::round(at.y)}};
        if (type == "Backdrop") {
            uij["w"] = 320;
            uij["h"] = 220;
        }
        Node* n = c.addNode(type, base + "1", params, uij);
        n->group = level;
        if ((type == "Read" || type == "DeepRead") && params.contains("file")) updateReadRange(n);
        if (type == "Group") {  // an empty group: one input straight to the output
            Node* in = c.addNode("Input", "Input1", json::object(), {{"x", 0}, {"y", 0}});
            in->group = n->name;
            Node* out = c.addNode("Output", "Output1", json::object(), {{"x", 0}, {"y", 150}});
            out->group = n->name;
            c.setInput(out, 0, in);
        }
        Node* s = c.find(sel);
        if (s && n->maxInputs() > 0) {
            // Insert into the selected node's outputs, as is standard (Shift: new branch instead).
            if (!branch)
                for (Node* o : c.outputsOf(s))
                    for (size_t k = 0; k < o->inputs.size(); ++k)
                        if (o->inputs[k] == s) c.setInput(o, (int)k, n);
            int slot = 0;  // B (the first input), or A when the setting says so (#174)
            if (onA)
                for (int k = 0; k < n->maxInputs(); ++k)
                    if (n->inputLabel(k) == "A") { slot = k; break; }
            c.setInput(n, slot, s);
        }
        if (Node* f = c.find(wireFrom); f && n->maxInputs() > 0) {  // its first input from the pipe's node
            int slot = 0;
            for (int k = 0; k < n->maxInputs(); ++k)
                if (n->inputLabel(k) != "mask") { slot = k; break; }
            c.setInput(n, slot, f);
        }
        if (Node* t = c.find(wireTo); t && type != "Write" && type != "Viewer") c.setInput(t, wireToInput, n);  // it feeds the input the pipe came from
        app.selection = {n->name};
        app.openPanel(n->name);
        app.message("created " + n->name);
        // A new Read is viewed. Set here, with the node that was really made: the edit runs on a
        // later frame when a render holds the comp, and until then the selection may be empty.
        if (type == "Read") app.viewed = n->name;  // applying the edits asks for the view
    });
    ui.graph.createAtValid = false;
    if (type == "Backdrop") {  // title, size and colour straight away (the popup finds the new, selected backdrop)
        ui.graph.openBackdropStyle = true;
        ui.graph.styleBackdrop.clear();
    }
}

// ------------------------------------------------------------------ files dropped on the window

// STRATA_TEST_PIPE: drives the mouse to drag node "C" onto the A->B pipe, then
// Ctrl-clicks the C->B pipe to make a Dot and drags it aside. Returns true while running.
std::string graphPortsText(App& app, const std::string& name) {
    const Node* n = app.node(name);
    if (!n) return "(none)";
    gSidePorts = app.sidePorts;
    gHorizontal = app.graphHorizontal;
    std::string r;
    for (int i = 0; i < n->maxInputs(); ++i) {
        ImVec2 dir;
        const ImVec2 p = inputPoint(n, i, &dir);
        const char* side = dir.x < 0 ? "L" : dir.x > 0 ? "R" : "T";
        char buf[96];
        std::snprintf(buf, sizeof buf, "%s%s:%s@%.0f,%.0f", r.empty() ? "" : " ", n->inputLabel(i).c_str(), side, p.x, p.y);
        r += buf;
    }
    return r;
}

bool graphTestPipe(App& app, UiState& ui, int frame) {
    static const bool on = std::getenv("STRATA_TEST_PIPE") != nullptr;
    if (!on || frame > 46) return false;
    auto& g = ui.graph;
    ImGuiIO& io = ImGui::GetIO();
    auto scr = [&](ImVec2 p) { return ImVec2(g.canvasOrigin.x + (p.x - g.pan.x) * g.zoom, g.canvasOrigin.y + (p.y - g.pan.y) * g.zoom); };
    auto centre = [&](const char* nm) {
        Node* n = app.node(nm);
        if (!n) return ImVec2(0, 0);
        ImVec2 p = pos(n), sz = size(n);
        return scr(ImVec2(p.x + sz.x * 0.5f, p.y + sz.y * 0.5f));
    };
    static ImVec2 from, to;
    if (frame == 10) {
        from = centre("C");
        ImVec2 a = centre("A"), b = centre("B");
        to = ImVec2((a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f);
        io.AddMousePosEvent(from.x, from.y);
    } else if (frame == 11) io.AddMouseButtonEvent(0, true);
    else if (frame >= 12 && frame <= 20) {
        float t = (frame - 11) / 9.0f;
        io.AddMousePosEvent(from.x + (to.x - from.x) * t, from.y + (to.y - from.y) * t);
    } else if (frame == 22) io.AddMouseButtonEvent(0, false);
    else if (frame == 28) {
        ImVec2 c = centre("C"), b = centre("B");
        from = ImVec2((c.x + b.x) * 0.5f, (c.y + b.y) * 0.5f);
        io.AddKeyEvent(ImGuiMod_Ctrl, true);
        io.AddKeyEvent(ImGuiKey_LeftCtrl, true);
        io.AddMousePosEvent(from.x, from.y);
    } else if (frame == 30) io.AddMouseButtonEvent(0, true);
    else if (frame >= 31 && frame <= 36) io.AddMousePosEvent(from.x - 15.0f * (frame - 30), from.y);
    else if (frame == 38) {
        io.AddMouseButtonEvent(0, false);
        io.AddKeyEvent(ImGuiMod_Ctrl, false);
        io.AddKeyEvent(ImGuiKey_LeftCtrl, false);
    } else if (frame == 44) {
        std::string r;
        for (auto& n : app.comp->nodes) {
            r += n->name + "<-";
            for (auto* in : n->inputs) r += in ? in->name + "," : std::string("-,");
            r += " ";
        }
        std::fprintf(stderr, "PIPETEST %s\n", r.c_str());
    }
    return true;
}

void graphDropFiles(App& app, UiState& ui, const std::vector<std::string>& paths0, ImVec2 screenPos) {
    std::vector<std::string> paths;
    for (auto& p : paths0) paths.push_back(netpath::maybeUnc(p));  // mapped drives: their network path
    for (auto& p : paths) crash::crumb("dropped " + p);
    namespace fs = std::filesystem;
    GraphState& g = ui.graph;
    // where: under the mouse when it's over the graph, else the middle of the graph view
    ImVec2 at;
    const bool overGraph = screenPos.x >= g.canvasOrigin.x && screenPos.y >= g.canvasOrigin.y &&
                           screenPos.x < g.canvasOrigin.x + g.canvasSize.x && screenPos.y < g.canvasOrigin.y + g.canvasSize.y;
    if (overGraph) at = ImVec2(g.pan.x + (screenPos.x - g.canvasOrigin.x) / g.zoom, g.pan.y + (screenPos.y - g.canvasOrigin.y) / g.zoom);
    else at = ImVec2(g.pan.x + g.canvasSize.x * 0.5f / g.zoom, g.pan.y + g.canvasSize.y * 0.4f / g.zoom);
    auto ext = [](const std::string& p) {
        std::string e = fs::path(p).extension().string();
        for (auto& c : e) c = (char)std::tolower((unsigned char)c);
        return e;
    };
    static const std::set<std::string> luts = {".cube", ".3dl", ".csp", ".spi1d", ".spi3d", ".spimtx", ".cc", ".ccc", ".cdl", ".clf", ".ctf", ".lut"};
    // what each file becomes; a folder brings its image sequences and movies
    struct Make { std::string type; json params; };
    std::vector<Make> make;
    std::set<std::string> seen;  // one Read per sequence, however many of its frames were dropped
    std::vector<std::string> nkFiles, comps, unknown;
    std::function<void(const std::string&, int)> add = [&](const std::string& p, int depth) {
        std::error_code ec;
        if (fs::is_directory(p, ec)) {
            if (depth > 0) return;
            std::vector<std::string> inside;
            for (auto& e : fs::directory_iterator(p, ec))
                if (e.is_regular_file(ec)) inside.push_back(e.path().string());
            std::sort(inside.begin(), inside.end());
            for (auto& f : inside) add(f, depth + 1);
            return;
        }
        const std::string e = ext(p);
        if (isSupportedImagePath(p) || movie::isMoviePath(p)) {
            std::string pat = sequencePatternFor(p);
            if (seen.insert(pat).second) make.push_back({"Read", {{"file", pat}}});
        } else if (depth > 0) {
            return;  // a folder's other files: ignored
        } else if (e == ".nk" || e == ".nkind" || e == ".nknc") nkFiles.push_back(p);
        else if (brand::isCompFile(p)) comps.push_back(p);
        else if (audio::isAudioFile(p)) addAudioTrack(app, p);  // a sound: onto the timeline
        else if (e == ".obj") make.push_back({"ReadGeo", {{"file", p}}});
        else if (e == ".ply") make.push_back({"ReadSplat", {{"file", p}}});
        else if (luts.count(e)) make.push_back({"OCIOFileTransform", {{"file", p}}});
        else if (e == ".gizmo" || e == ".sgizmo") {
            GizmoEntry ge{fs::path(p).stem().string(), p, e == ".sgizmo"};
            g.createAt = at;
            g.createAtValid = true;
            app.selection.clear();
            createGizmo(app, ui, ge);
        } else
            unknown.push_back(fs::path(p).filename().string());
    };
    for (auto& p : paths) add(p, 0);

    if (!make.empty()) {
        app.checkpoint();
        const std::string level = g.level;
        std::vector<std::string> names;
        for (auto& m : make) {  // names now, so the new nodes can be selected
            std::string base = m.type;
            for (int k = 1;; ++k) {
                std::string nm = base + std::to_string(k);
                if (!app.node(nm) && std::find(names.begin(), names.end(), nm) == names.end()) {
                    names.push_back(nm);
                    break;
                }
            }
        }
        app.edit([make, names, at, level](Comp& c) {
            for (size_t i = 0; i < make.size(); ++i) {  // side by side, from the drop point
                json uij = {{"x", std::round(at.x + 130.0f * (float)i)}, {"y", std::round(at.y)}};
                Node* n = c.addNode(make[i].type, names[i], make[i].params, uij);
                n->group = level;
                if (n->type == "Read" || n->type == "DeepRead") updateReadRange(n);
                n->paramsChanged();
            }
        });
        app.selection = std::set<std::string>(names.begin(), names.end());
        // A dropped Read is viewed only when the viewer's pipe is empty: it never replaces what the
        // viewer shows (#153). The number keys view it.
        if (make.size() == 1 && make[0].type == "Read") {
            bool pipeFree = true;
            if (Node* v = app.viewerNode()) pipeFree = !v->input(App::pipeIndex((int)v->params.num("a_pipe", 0, 1)));
            if (pipeFree) app.setViewed(names[0]);
        }
        app.message("dropped: " + std::to_string(make.size()) + " node(s)");
        at.x += 130.0f * (float)make.size();  // anything pasted next goes beside them
    }
    for (auto& nk : nkFiles) {  // a .nk script dropped: its nodes, pasted where it landed
        std::ifstream f(nk, std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::string err;
        json nodes = app.nkToNodes(text, &err);
        if (!err.empty() || !nodes.is_array()) {
            app.message("error: " + fs::path(nk).filename().string() + ": " + err);
            continue;
        }
        auto keep = app.selection;  // pasted at the drop point, not under (or wired to) a selected node
        app.selection.clear();
        g.mouseGraph = at;
        graphPasteNodes(app, ui, nodes);
        app.selection.insert(keep.begin(), keep.end());
        at.x += 260.0f;
    }
    for (auto& cp : comps) {  // a comp: open it (unsaved changes: asked first)
        ui.dropOpenComp = cp;
        break;
    }
    if (!unknown.empty()) {
        std::string t;
        for (auto& u : unknown) t += (t.empty() ? "" : ", ") + u;
        app.message("can't use dropped file(s): " + t);
    }
}

// A shake: a real one, not nudging a node into place. The drag's direction reverses 6+ times
// within 1.2 s, each leg 50+ screen px covered in under 0.3 s (fast); slow back-and-forth
// adjusting never counts.
bool graphShake(GraphState::Shake& s, ImVec2 delta, double now) {
    auto axis = [&](float d, int& sign, float& run, double& legStart) {
        if (std::fabs(d) < 0.5f) return;
        const int sg = d > 0 ? 1 : -1;
        if (sg != sign) {
            if (sign != 0 && run >= 50 && now - legStart <= 0.3) s.flips.push_back(now);
            sign = sg;
            run = 0;
            legStart = now;
        }
        run += std::fabs(d);
    };
    axis(delta.x, s.sx, s.runX, s.legX);
    axis(delta.y, s.sy, s.runY, s.legY);
    while (!s.flips.empty() && now - s.flips.front() > 1.2) s.flips.erase(s.flips.begin());
    return s.flips.size() >= 6;
}

// Takes nodes out of their pipes (the classic extract): what fed each one now feeds what it fed, and its
// own connections go. Connections among the nodes themselves stay. Returns a message.
std::string extractNodes(Comp& c, const std::set<std::string>& names) {
    int moved = 0;
    for (auto& name : names) {
        Node* m = c.find(name);
        if (!m) continue;
        Node* src = m->input(0);
        while (src && names.count(src->name)) src = src->input(0);
        bool any = false;
        for (Node* o : c.outputsOf(m)) {
            if (names.count(o->name)) continue;
            for (size_t k = 0; k < o->inputs.size(); ++k)
                if (o->inputs[k] == m) {
                    c.setInput(o, (int)k, src);
                    any = true;
                }
            for (size_t k = 0; k < o->knobInputs.size(); ++k)
                if (o->knobInputs[k].second == m) {
                    c.setInput(o, Node::kKnobBase + (int)k, nullptr);
                    any = true;
                }
        }
        for (size_t k = 0; k < m->inputs.size(); ++k)
            if (m->inputs[k] && !names.count(m->inputs[k]->name)) {
                m->inputs[k] = nullptr;
                any = true;
            }
        while (!m->inputs.empty() && !m->inputs.back()) m->inputs.pop_back();
        for (auto& kv : m->knobInputs)
            if (kv.second && !names.count(kv.second->name)) kv.second = nullptr, any = true;
        moved += any;
    }
    if (!moved) return "nothing to shake loose";
    return names.size() == 1 ? *names.begin() + " shaken loose (its pipes joined up behind it)"
                             : std::to_string(moved) + " nodes shaken loose";
}

void graphDelete(App& app) {
    if (app.selection.empty()) return;
    app.checkpoint();
    std::set<std::string> names = withContents(*app.comp, app.selection);
    app.edit([&app, names](Comp& c) {
        for (auto& name : names) {
            Node* d = c.find(name);
            if (!d) continue;
            Node* src = d->input(0);
            while (src && names.count(src->name)) src = src->input(0);
            for (Node* o : c.outputsOf(d))
                for (size_t k = 0; k < o->inputs.size(); ++k)
                    if (o->inputs[k] == d) c.setInput(o, (int)k, names.count(o->name) ? nullptr : src);
            c.removeNode(d);
            app.closePanel(name);
            if (app.viewed == name) app.viewed.clear();
        }
        app.selection.clear();
        app.message("deleted " + std::to_string(names.size()) + " node(s)");
    });
}

static void frameNodes(App& app, UiState& ui, ImVec2 winSize);

void graphFrame(App& app, UiState& ui) { frameNodes(app, ui, ui.graph.lastSize); }

// ---- clipboard: selected nodes as a .weld fragment ({"strata_nodes": [...]}).
void graphCopy(App& app, bool cut) {
    if (app.selection.empty()) return;
    json arr = json::array();
    std::set<std::string> names = withContents(*app.comp, app.selection, true);
    for (auto& n : app.comp->nodes) {
        if (!names.count(n->name)) continue;
        json jn = {{"name", n->name}, {"type", n->type}, {"params", n->params.data}, {"ui", n->ui}};
        if (names.count(n->group)) jn["group"] = n->group;  // inside a copied group
        jn["inputs"] = json::array();
        for (Node* in : n->inputs) jn["inputs"].push_back(in && names.count(in->name) ? json(in->name) : json(nullptr));
        if (!n->knobInputs.empty()) {
            jn["knob_inputs"] = json::array();
            for (auto& [k, in] : n->knobInputs) jn["knob_inputs"].push_back({k, in && names.count(in->name) ? json(in->name) : json(nullptr)});
        }
        arr.push_back(jn);
    }
    // the classic clipboard format (pastes into .nk apps), carrying the exact nodes for Welder
    nk::ExportResult info;
    ImGui::SetClipboardText(nk::clipboardText(arr, &info).c_str());
    std::string msg = std::string(cut ? "cut " : "copied ") + std::to_string(arr.size()) + " node(s) - paste in Welder or a .nk app";
    if (info.placeholders) msg += " (" + std::to_string(info.placeholders) + " have no .nk equivalent: NoOps there)";
    app.message(msg);
    for (auto& w : info.warnings) app.message("  " + w);
    if (cut) graphDelete(app);
}

// Text from the .nk clipboard: a .nk fragment ("set cut_paste_input [stack 0]", "Blur {...}").
static bool looksLikeNk(const std::string& t) {
    if (t.find("cut_paste_input") != std::string::npos || t.find("push $cut_paste_input") != std::string::npos) return true;
    // a node block: Name {\n ... }
    size_t b = t.find(" {\n");
    if (b == std::string::npos) b = t.find(" {\r\n");
    return b != std::string::npos && b < 64 && t.find('}') != std::string::npos;
}

void graphPaste(App& app, UiState& ui) {
    const char* clipC = ImGui::GetClipboardText();
    std::string clip = clipC ? clipC : "";
    json arr = nk::strataNodesIn(clip);  // copied in Welder (also valid .nk text)
    if (arr.is_null()) try {
        json j = json::parse(clip);  // older Welder copies: plain JSON
        if (j.contains("strata_nodes")) arr = j["strata_nodes"];
    } catch (...) {
    }
    if (arr.is_null() && looksLikeNk(clip)) {  // nodes copied in another .nk app
        std::string err;
        arr = app.nkToNodes(clip, &err);
        if (arr.is_null()) {
            app.message("couldn't paste the .nk nodes: " + err);
            return;
        }
    }
    if (arr.is_null() || arr.empty()) {
        app.message("clipboard has no nodes");
        return;
    }
    graphPasteNodes(app, ui, arr);
}

void graphPasteNodes(App& app, UiState& ui, const json& arr) {
    // Place the pasted nodes under the selected node, or at the mouse (contents of
    // pasted groups keep their own layout).
    std::set<std::string> pastedNames;
    for (auto& jn : arr) pastedNames.insert(jn.value("name", ""));
    auto topLevel = [&](const json& jn) { return !jn.contains("group") || !pastedNames.count(jn.value("group", "")); };
    // A pasted node's position may be null or missing (clipboards from older builds, issue #14):
    // only finite numbers count, anything else is placed by the graph.
    auto finiteXY = [](const json& jn, float& x, float& y) {
        if (!jn.contains("ui") || !jn["ui"].is_object()) return false;
        const json& u = jn["ui"];
        auto num = [&](const char* k, float& out) {
            auto it = u.find(k);
            if (it == u.end() || !it->is_number()) return false;
            out = it->get<float>();
            return std::isfinite(out);
        };
        return num("x", x) && num("y", y);
    };
    ImVec2 lo(1e9f, 1e9f);
    for (auto& jn : arr) {
        float x, y;
        if (topLevel(jn) && finiteXY(jn, x, y)) lo = ImVec2(std::min(lo.x, x), std::min(lo.y, y));
    }
    std::string sel = app.selection.size() == 1 ? *app.selection.begin() : "";
    ImVec2 at = ui.graph.mouseGraph;
    if (Node* sn = app.node(sel)) {
        at = ImVec2(pos(sn).x, pos(sn).y + size(sn).y + 45);
        // Don't drop the pasted nodes on top of what is already below the selection.
        for (int guard = 0; guard < 50; ++guard) {
            bool hit = false;
            for (auto& n : app.comp->nodes) {
                if (n->group != ui.graph.level) continue;
                ImVec2 p = pos(n.get()), sz = size(n.get());
                if (std::fabs(p.x - at.x) < sz.x && std::fabs(p.y - at.y) < sz.y + 10) hit = true;
            }
            if (!hit) break;
            at.x += 120;
        }
    }
    ImVec2 off(lo.x < 1e8f ? at.x - lo.x : 0, lo.y < 1e8f ? at.y - lo.y : 0);
    std::string level = ui.graph.level;
    app.checkpoint();
    app.edit([&app, arr, sel, off, level, pastedNames, finiteXY](Comp& c) {
        std::map<std::string, std::string> rename;
        std::vector<Node*> made;
        std::vector<bool> top;
        for (auto& jn : arr) {
            bool isTop = !jn.contains("group") || !pastedNames.count(jn.value("group", ""));
            json uij = jn.contains("ui") && jn["ui"].is_object() ? jn["ui"] : json::object();
            float px, py;
            if (finiteXY(jn, px, py)) {
                if (isTop) {
                    uij["x"] = px + off.x;
                    uij["y"] = py + off.y;
                }
            } else {
                uij.erase("x");  // (null / NaN / text: let the graph place it)
                uij.erase("y");
            }
            Node* n = nullptr;
            try {
                n = c.addNode(jn.value("type", "NoOp"), jn.value("name", "Node1"), jn.value("params", json::object()), uij);
            } catch (const std::exception& e) {
                app.message(jn.value("name", "?") + ": " + e.what());
                n = c.addNode("NoOp", jn.value("name", "Node1"), json::object(), uij);
            }
            rename[jn.value("name", "")] = n->name;
            made.push_back(n);
            top.push_back(isTop);
        }
        // membership, and expressions naming nodes that were renamed on the way in
        std::map<std::string, std::string> changed;
        for (auto& [a, b] : rename)
            if (a != b) changed[a] = b;
        for (Node* m : made)  // a collapsed backdrop holds the pasted copies of its nodes
            if (isBackdrop(m) && m->ui.contains("members")) {
                json nm = json::array();
                for (auto& x : m->ui["members"])
                    if (x.is_string() && rename.count(x.get<std::string>())) nm.push_back(rename[x.get<std::string>()]);
                m->ui["members"] = nm;
            }
        for (size_t i = 0; i < made.size(); ++i) {
            made[i]->group = top[i] ? level : rename[arr[i].value("group", "")];
            if (!changed.empty()) {
                Comp::renameReferences(made[i]->params.data, changed);
                made[i]->paramsChanged();
            }
        }
        Node* target = c.find(sel);
        if (target && target->group != level) target = nullptr;
        for (size_t i = 0; i < made.size(); ++i) {
            const json& ins = arr[i].value("inputs", json::array());
            for (size_t k = 0; k < ins.size(); ++k)
                if (ins[k].is_string() && rename.count(ins[k].get<std::string>()))
                    c.setInput(made[i], (int)k, c.find(rename[ins[k].get<std::string>()]));
            for (auto& kv : arr[i].value("knob_inputs", json::array())) {  // exposed knobs, and what drives them
                if (!kv.is_array() || kv.empty() || !kv[0].is_string()) continue;
                made[i]->knobInputs.push_back({kv[0].get<std::string>(), nullptr});
                if (kv.size() > 1 && kv[1].is_string() && rename.count(kv[1].get<std::string>()))
                    c.setInput(made[i], made[i]->knobIndex(kv[0].get<std::string>()), c.find(rename[kv[1].get<std::string>()]));
            }
            // The top of the pasted tree connects to the node that was selected, as is standard.
            if (target && top[i] && !made[i]->input(0) && made[i]->maxInputs() > 0) {
                bool isRoot = true;
                for (size_t k = 0; k < ins.size(); ++k)
                    if (ins[k].is_string()) isRoot = false;
                if (isRoot) c.setInput(made[i], 0, target);
            }
        }
        app.selection.clear();
        for (size_t i = 0; i < made.size(); ++i)
            if (top[i]) app.selection.insert(made[i]->name);
        app.message("pasted " + std::to_string(made.size()) + " node(s)");
    });
}

// Alt+C duplicate (keeps outside inputs too); Alt+B duplicate and branch.
void graphDuplicate(App& app, bool branch, GraphState* dragCopies) {
    if (app.selection.empty()) return;
    std::set<std::string> sel = app.selection;
    std::set<std::string> names = withContents(*app.comp, sel, true);
    app.checkpoint();
    app.edit([&app, names, sel, branch, dragCopies](Comp& c) {
        std::map<std::string, Node*> made;
        for (auto& name : names) {
            Node* src = c.find(name);
            if (!src) continue;
            json uij = src->ui;
            bool atLevel = sel.count(name) > 0;  // (and a collapsed backdrop's nodes, beside the selection)
            for (auto& sn : sel)
                if (Node* sx = c.find(sn); sx && sx->group == src->group) atLevel = true;
            if (atLevel && !dragCopies) {  // contents of duplicated groups keep their layout
                uij["x"] = uij.value("x", 0.0f) + (branch ? 130.0f : 30.0f);
                uij["y"] = uij.value("y", 0.0f) + (branch ? 0.0f : 30.0f);
            }
            made[name] = c.addNode(src->type, src->name, src->params.data, uij);
        }
        std::map<std::string, std::string> changed;
        for (auto& [name, n] : made) changed[name] = n->name;
        for (auto& [name, n] : made)  // a collapsed backdrop holds the copies of its nodes (or opens, if they stayed behind)
            if (isBackdrop(n) && n->ui.contains("members")) {
                json nm = json::array();
                for (auto& x : n->ui["members"])
                    if (x.is_string() && made.count(x.get<std::string>())) nm.push_back(made[x.get<std::string>()]->name);
                n->ui["members"] = nm;
            }
        for (auto& [name, n] : made) {
            Node* src = c.find(name);
            n->group = made.count(src->group) ? made[src->group]->name : src->group;
            Comp::renameReferences(n->params.data, changed);  // expressions among the copies point at the copies
            n->paramsChanged();
        }
        for (auto& [name, n] : made) {
            Node* src = c.find(name);
            for (size_t k = 0; k < src->inputs.size(); ++k) {
                Node* in = src->inputs[k];
                if (!in) continue;
                c.setInput(n, (int)k, made.count(in->name) ? made[in->name] : in);
            }
            for (auto& [key, in] : src->knobInputs)
                n->knobInputs.push_back({key, in ? (made.count(in->name) ? made[in->name] : in) : nullptr});
        }
        app.selection.clear();
        for (auto& [name, n] : made)
            if (sel.count(name)) app.selection.insert(n->name);
        if (dragCopies) {  // Alt+drag: the copies follow the mouse from where the originals are
            dragCopies->moveOrig.clear();
            for (auto& [name, n] : made) dragCopies->moveOrig[n->name] = pos(n);
            app.message("copied " + std::to_string(made.size()) + " node(s)");
        }
    });
}

// ---- Alt+Shift+A: auto-align. Each node's main input goes straight above it; other inputs
// branch off to the side they enter from (the left: B / A inputs, exposed knobs; the right: masks
// and extra inputs), every branch beside the whole of what's already placed, so nothing overlaps.
// Even gaps everywhere. Inputs outside the selection stay where they are.
namespace {
constexpr float kAlignGapX = 40, kAlignGapY = 36;
struct Laid {
    std::map<Node*, ImVec2> at;  // top-left, relative to the root's top-centre
    float l = 0, t = 0, r = 0, b = 0;
    void add(const Laid& o, float dx, float dy) {
        for (auto& [n, p] : o.at) at[n] = ImVec2(p.x + dx, p.y + dy);
        l = std::min(l, o.l + dx), r = std::max(r, o.r + dx), t = std::min(t, o.t + dy), b = std::max(b, o.b + dy);
    }
};
// Left to right, the tree is laid out top to bottom in transposed space (x <-> y) and turned back.
ImVec2 flowSize(const Node* n) {
    const ImVec2 s = size(n);
    return gHorizontal ? ImVec2(s.y, s.x) : s;
}
Laid layTree(Node* n, const std::set<Node*>& sel, std::set<Node*>& done) {
    Laid L;
    const ImVec2 s = flowSize(n);
    L.at[n] = ImVec2(-s.x / 2, 0);
    L.l = -s.x / 2, L.r = s.x / 2, L.t = 0, L.b = s.y;
    done.insert(n);
    auto take = [&](Node* in) { return in && sel.count(in) && !done.count(in) && !isAnnotation(in); };
    if (Node* m = n->input(0); take(m)) {  // straight above its port (B sits a third of the way in on a Merge)
        Laid M = layTree(m, sel, done);
        ImVec2 dir;
        const ImVec2 ip = inputPoint(n, 0, &dir);
        const float dx = gHorizontal ? ip.y - (pos(n).y + size(n).y / 2) : ip.x - (pos(n).x + s.x / 2);
        L.add(M, dx, -(gHorizontal ? kAlignGapX * 1.5f : kAlignGapY) - flowSize(m).y);
    }
    // A (and A2...) and masks: up to the right, where their ports are; with side ports on, A
    // up to the left (its port's side when nothing pulls it over) and masks to the right
    std::vector<Node*> left, right, knobs;
    const int nin = std::max(n->maxInputs(), (int)n->inputs.size());
    for (int i = 1; i < nin; ++i) {
        Node* in = n->input(i);
        if (!take(in)) continue;
        const bool toLeft = gSidePorts && sidePort(n, i) && n->inputLabel(i) != "mask";
        (toLeft ? left : right).push_back(in);
    }
    for (auto& [k, in] : n->knobInputs)
        if (take(in)) knobs.push_back(in);
    for (Node* in : left) {
        if (done.count(in)) continue;
        Laid B = layTree(in, sel, done);
        L.add(B, L.l - kAlignGapX - B.r, -kAlignGapY - flowSize(in).y);
    }
    for (Node* in : right) {
        if (done.count(in)) continue;
        Laid B = layTree(in, sel, done);
        L.add(B, L.r + kAlignGapX - B.l, -kAlignGapY - flowSize(in).y);
    }
    // exposed knobs come in on the left side, level with the node
    for (Node* in : knobs) {
        if (done.count(in)) continue;
        Laid B = layTree(in, sel, done);
        L.add(B, L.l - kAlignGapX - B.r, 0);
    }
    return L;
}
}  // namespace

void graphAutoAlign(App& app, UiState& ui) {
    Comp& comp = *app.comp;
    gSidePorts = app.sidePorts;
    gHorizontal = app.graphHorizontal;
    const std::string level = ui.graph.level;
    std::set<Node*> sel;
    for (auto& up : comp.nodes) {
        Node* n = up.get();
        if (n->group != level || isAnnotation(n)) continue;
        if (app.selection.empty() || app.selection.count(n->name)) sel.insert(n);
    }
    if (sel.size() < 1) return;
    // the roots: selected nodes nothing selected takes from, left to right
    std::vector<Node*> roots;
    for (Node* n : sel) {
        bool feeds = false;
        for (Node* o : comp.outputsOf(n)) feeds = feeds || sel.count(o);
        if (!feeds) roots.push_back(n);
    }
    std::sort(roots.begin(), roots.end(), [](Node* a, Node* b) { return gHorizontal ? pos(a).y < pos(b).y : pos(a).x < pos(b).x; });
    if (roots.empty()) roots.push_back(*sel.begin());  // (a loop can't happen, but be safe)
    std::set<Node*> done;
    Laid all;
    bool first = true;
    for (Node* r : roots) {
        if (done.count(r)) continue;
        Laid T = layTree(r, sel, done);
        if (first) all.add(T, 0, 0), first = false;
        else all.add(T, all.r + kAlignGapX * 2 - T.l, 0);
    }
    for (Node* n : sel)  // anything not reached (a node whose only links are outside): a row below
        if (!done.count(n)) {
            Laid T = layTree(n, sel, done);
            all.add(T, all.r + kAlignGapX * 2 - T.l, 0);
        }
    if (gHorizontal) {  // turned back: (u, v) top-left in transposed space -> (v, u)
        for (auto& [n, p] : all.at) p = ImVec2(p.y, p.x);
    }
    // anchored on the first root: its top-centre (left to right: its left-middle) stays put
    const ImVec2 rp = pos(roots[0]), rs = size(roots[0]);
    ImVec2 o = gHorizontal ? ImVec2(rp.x, rp.y + rs.y / 2) : ImVec2(rp.x + rs.x / 2, rp.y);
    // never on top of the nodes that aren't being aligned: move right until clear
    auto clashes = [&](ImVec2 off) {
        for (auto& up : comp.nodes) {
            Node* m = up.get();
            if (m->group != level || isAnnotation(m) || sel.count(m)) continue;
            const ImVec2 mp = pos(m), ms = size(m);
            for (auto& [n, p] : all.at) {
                const ImVec2 ns = size(n);
                const float x = p.x + off.x, y = p.y + off.y;
                if (x < mp.x + ms.x + 8 && x + ns.x + 8 > mp.x && y < mp.y + ms.y + 8 && y + ns.y + 8 > mp.y) return true;
            }
        }
        return false;
    };
    for (int i = 0; i < 400 && clashes(o); ++i) (gHorizontal ? o.y : o.x) += 20;
    app.checkpoint();
    for (auto& [n, p] : all.at) setPos(n, ImVec2(std::round(p.x + o.x), std::round(p.y + o.y)));
    app.message("aligned " + std::to_string(all.at.size()) + " node(s)");
}

bool graphStampTexture(App& app, const Node* n, unsigned* tex, int* w, int* h) {
    if (!n || !hasStamp(n)) return false;
    const Stamp* st = stampFor(app, n);
    if (!st || !st->tex) return false;
    *tex = st->tex;
    *w = st->w;
    *h = st->h;
    return true;
}

// ---- Alt+T: a postage stamp on any node (the selected ones: all on, or all off if they all had one)
void graphToggleStamps(App& app) {
    std::vector<Node*> sel;
    bool allOn = true;
    for (auto& nm : app.selection)
        if (Node* n = app.node(nm); n && n->type != "Dot" && n->type != "Viewer" && !isAnnotation(n)) {
            sel.push_back(n);
            allOn = allOn && hasStamp(n);
        }
    if (sel.empty()) return;
    app.checkpoint();
    for (Node* n : sel) n->ui["postage_stamp"] = !allOn;
    app.message(std::string(allOn ? "thumbnails off: " : "thumbnails on: ") + std::to_string(sel.size()) + " node(s)");
}

// ---- backdrops: collapse to a node's size (the nodes on it hidden, moving with it) and back
void graphToggleBackdrop(App& app, Node* b) {
    if (!b || !isBackdrop(b)) return;
    app.checkpoint();
    if (b->ui.value("collapsed", false)) {
        b->ui["w"] = b->ui.value("full_w", 300.0f);
        b->ui["h"] = b->ui.value("full_h", 200.0f);
        b->ui.erase("collapsed");
        b->ui.erase("members");
        b->ui.erase("full_w");
        b->ui.erase("full_h");
        return;
    }
    const ImVec2 bp = pos(b), bs = size(b);
    json members = json::array();
    for (auto& up : app.comp->nodes) {
        Node* o = up.get();
        if (o == b || o->group != b->group) continue;
        const ImVec2 op = pos(o), os = size(o);
        if (op.x >= bp.x && op.y >= bp.y && op.x + os.x <= bp.x + bs.x && op.y + os.y <= bp.y + bs.y) {
            members.push_back(o->name);
            app.selection.erase(o->name);
        }
    }
    b->ui["full_w"] = bs.x;
    b->ui["full_h"] = bs.y;
    b->ui["members"] = members;
    b->ui["collapsed"] = true;
}

// ---- precomps

// The nodes on a precomp (wholly inside its box, at its level).
std::vector<Node*> precompMembers(const Comp& c, const Node* pc) {
    std::vector<Node*> r;
    if (pc->ui.value("collapsed", false)) {
        for (auto& m : pc->ui.value("members", json::array()))
            if (Node* o = m.is_string() ? c.find(m.get<std::string>()) : nullptr) r.push_back(o);
        return r;
    }
    const ImVec2 bp = pos(pc), bs = size(pc);
    for (auto& up : c.nodes) {
        Node* o = up.get();
        if (o == pc || o->group != pc->group || isAnnotation(o)) continue;
        const ImVec2 op = pos(o), os = size(o);
        if (op.x >= bp.x && op.y >= bp.y && op.x + os.x <= bp.x + bs.x && op.y + os.y <= bp.y + bs.y) r.push_back(o);
    }
    return r;
}

// What's piped into a precomp's top becomes `src`: the nodes inside that took the old one take the new one.
void setPrecompSource(Comp& c, Node* pc, Node* src) {
    Node* old = pc->input(1);
    std::string err;
    c.setInput(pc, 1, src, &err);
    if (!old || old == src) return;
    for (Node* m : precompMembers(c, pc))
        for (int k = 0; k < (int)m->inputs.size(); ++k)
            if (m->inputs[k] == old) c.setInput(m, k, src, &err);
}

// Wire a new precomp around the nodes on it: OUT takes the node whose result leaves the box (else the
// lowest one nothing inside uses), the top takes what's piped in (when that's one node), and what
// used the result outside now uses the precomp.
void wirePrecomp(Comp& c, Node* pc) {
    std::vector<Node*> mem = precompMembers(c, pc);
    std::set<Node*> in(mem.begin(), mem.end());
    std::set<Node*> sources;
    for (Node* m : mem)
        for (Node* src : m->inputs)
            if (src && !in.count(src)) sources.insert(src);
    Node* result = nullptr;
    auto lower = [](Node* a, Node* b) { return !b || pos(a).y > pos(b).y; };
    for (Node* m : mem)
        for (Node* o : c.outputsOf(m))
            if (!in.count(o) && o != pc && lower(m, result)) result = m;
    if (!result)
        for (Node* m : mem) {
            bool used = false;
            for (Node* o : c.outputsOf(m)) used = used || in.count(o);
            if (!used && m->maxInputs() >= 0 && lower(m, result)) result = m;
        }
    std::string err;
    if (sources.size() == 1) c.setInput(pc, 1, *sources.begin(), &err);
    if (!result) return;
    std::vector<std::pair<Node*, int>> users;
    for (Node* o : c.outputsOf(result))
        if (!in.count(o) && o != pc)
            for (int k = 0; k < (int)o->inputs.size(); ++k)
                if (o->inputs[k] == result) users.push_back({o, k});
    c.setInput(pc, 0, result, &err);
    for (auto& [o, k] : users) c.setInput(o, k, pc, &err);
}

// A precomp around the selection (or an empty one where nodes are created).
void graphPrecomp(App& app, UiState& ui) {
    ImVec2 lo(1e9f, 1e9f), hi(-1e9f, -1e9f);
    for (auto& s : app.selection)
        if (Node* n = app.node(s); n && n->group == ui.graph.level && !isAnnotation(n)) {
            lo = ImVec2(std::min(lo.x, pos(n).x), std::min(lo.y, pos(n).y));
            hi = ImVec2(std::max(hi.x, pos(n).x + size(n).x), std::max(hi.y, pos(n).y + size(n).y));
        }
    json uij;
    if (lo.x > hi.x) {
        ImVec2 at = ui.graph.createAtValid ? ui.graph.createAt
                                           : ImVec2(ui.graph.pan.x + 200 / ui.graph.zoom, ui.graph.pan.y + 150 / ui.graph.zoom);
        uij = {{"x", std::round(at.x)}, {"y", std::round(at.y)}, {"w", 360}, {"h", 260}};
    } else {
        uij = {{"x", std::round(lo.x - 40)}, {"y", std::round(lo.y - 50)}, {"w", std::round(hi.x - lo.x + 80)}, {"h", std::round(hi.y - lo.y + 90)}};
    }
    std::string level = ui.graph.level;
    app.checkpoint();
    app.edit([&app, uij, level](Comp& c) {
        Node* b = c.addNode("Precomp", "Precomp1", {{"label", "Precomp"}}, uij);
        b->group = level;
        auto it = std::find_if(c.nodes.begin(), c.nodes.end(), [&](auto& p) { return p.get() == b; });
        std::rotate(c.nodes.begin(), it, it + 1);  // behind the nodes
        wirePrecomp(c, b);
        app.selection = {b->name};
        app.openPanel(b->name);
    });
}

// Backdrop <-> Precomp, keeping its name, place, size, colour and label.
void graphConvertBox(App& app, Node* box) {
    if (!box || !isBackdrop(box)) return;
    const bool toPrecomp = !isPrecomp(box);
    const std::string name = box->name;
    app.checkpoint();
    app.edit([&app, name, toPrecomp](Comp& c) {
        Node* b = c.find(name);
        if (!b) return;
        json uij = b->ui;
        json params = json::object();
        for (const char* k : {"label", "color", "note_font_size", "z_order"})
            if (b->params.has(k)) params[k] = b->params.data[k];
        std::string label = params.value("label", std::string());
        Node* result = toPrecomp ? nullptr : b->input(0);
        std::vector<std::pair<Node*, int>> users;
        if (!toPrecomp)
            for (Node* o : c.outputsOf(b))
                for (int k = 0; k < (int)o->inputs.size(); ++k)
                    if (o->inputs[k] == b) users.push_back({o, k});
        const std::string level = b->group;
        const size_t at = (size_t)(std::find_if(c.nodes.begin(), c.nodes.end(), [&](auto& p) { return p.get() == b; }) - c.nodes.begin());
        c.removeNode(b);
        if (toPrecomp && label.empty()) params["label"] = "Precomp";
        if (!toPrecomp && label == "Precomp") params["label"] = "";
        Node* n = c.addNode(toPrecomp ? "Precomp" : "Backdrop", name, params, uij);
        if (n->name != name) c.rename(n, name);
        n->group = level;
        auto it = std::find_if(c.nodes.begin(), c.nodes.end(), [&](auto& p) { return p.get() == n; });
        std::rotate(c.nodes.begin() + std::min(at, c.nodes.size() - 1), it, it + 1);
        std::string err;
        if (toPrecomp) wirePrecomp(c, n);
        else
            for (auto& [o, k] : users) c.setInput(o, k, result, &err);  // what used the precomp uses what it held
        app.selection = {n->name};
        app.message(n->name + (toPrecomp ? ": now a Precomp" : ": now a Backdrop"));
    });
}

// ---- gizmos: .gizmo  and .sgizmo (Welder groups saved as files)

std::vector<GizmoEntry> listGizmos(const App& app) {
    std::vector<GizmoEntry> out;
    std::set<std::string> seen;
    for (auto& d : app.gizmoDirs()) {
        std::error_code ec;
        if (!std::filesystem::is_directory(d, ec)) continue;
        auto it = std::filesystem::recursive_directory_iterator(d, std::filesystem::directory_options::skip_permission_denied, ec);
        for (; !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
            if (it.depth() > 2) {
                it.disable_recursion_pending();
                continue;
            }
            const auto& p = it->path();
            std::string ext = lower(p.extension().string());
            if (ext != ".gizmo" && ext != ".sgizmo") continue;
            std::string name = p.stem().string();
            if (!seen.insert(lower(name)).second) continue;  // the first folder wins, as is standard
            out.push_back({name, p.string(), ext == ".sgizmo"});
            if (out.size() > 2000) return out;
        }
    }
    std::sort(out.begin(), out.end(), [](auto& a, auto& b) { return lower(a.name) < lower(b.name); });
    return out;
}

void createGizmo(App& app, UiState& ui, const GizmoEntry& g) {
    json arr;
    std::string err;
    if (g.strata) {
        try {
            std::ifstream f(g.path);
            arr = json::parse(f).value("strata_nodes", json());
        } catch (const std::exception& e) {
            err = e.what();
        }
    } else {
        // an instance of the class, through the .nk importer (which finds the .gizmo)
        std::string nk = g.name + " {\n name " + g.name + "1\n}\n";
        arr = app.nkToNodes(nk, &err);
    }
    if (arr.is_null() || arr.empty()) {
        app.message("couldn't load gizmo " + g.name + (err.empty() ? "" : ": " + err));
        return;
    }
    // the new group goes where a new node would
    std::string sel = app.selection.size() == 1 ? *app.selection.begin() : "";
    Node* s = app.node(sel);
    ImVec2 at = s ? ImVec2(pos(s).x, pos(s).y + size(s).y + 45) : ui.graph.createAtValid ? ui.graph.createAt : ui.graph.mouseGraph;
    for (auto& jn : arr)
        if (!jn.contains("group") || jn["group"].get<std::string>().empty()) {
            jn["ui"]["x"] = at.x;
            jn["ui"]["y"] = at.y;
        }
    graphPasteNodes(app, ui, arr);
}

bool saveGizmo(App& app, const std::string& groupName, std::string* err) {
    Node* g = app.node(groupName);
    if (!g || g->type != "Group") {
        if (err) *err = "select a group";
        return false;
    }
    std::set<std::string> names = withContents(*app.comp, {groupName});
    json arr = json::array();
    for (auto& n : app.comp->nodes) {
        if (!names.count(n->name)) continue;
        json jn = {{"name", n->name}, {"type", n->type}, {"params", n->params.data}, {"ui", n->ui}};
        if (n.get() == g) jn["params"]["gizmo"] = groupName + ".sgizmo";
        if (names.count(n->group)) jn["group"] = n->group;
        jn["inputs"] = json::array();
        for (Node* in : n->inputs) jn["inputs"].push_back(in && names.count(in->name) ? json(in->name) : json(nullptr));
        if (!n->knobInputs.empty()) {
            jn["knob_inputs"] = json::array();
            for (auto& [k, in] : n->knobInputs) jn["knob_inputs"].push_back({k, in && names.count(in->name) ? json(in->name) : json(nullptr)});
        }
        arr.push_back(jn);
    }
    std::filesystem::path dir = app.userGizmoDir();
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::filesystem::path p = dir / (groupName + ".sgizmo");
    std::ofstream f(p);
    if (!f) {
        if (err) *err = "can't write " + p.string();
        return false;
    }
    f << json{{"strata_nodes", arr}}.dump(1);
    app.message("saved gizmo " + p.string());
    return true;
}

// ---- groups

void graphGoTo(App& app, UiState& ui, const std::string& level) {
    ui.graph.level = level;
    app.selection.clear();
    ui.graph.needsFrame = true;
}

void graphEnter(App& app, UiState& ui) {
    Node* n = app.selection.size() == 1 ? app.node(*app.selection.begin()) : nullptr;
    if (n && n->type == "Group") {
        graphGoTo(app, ui, n->name);
        return;
    }
    if (ui.graph.level.empty()) return;
    Node* g = app.node(ui.graph.level);
    std::string up = g ? g->group : "";
    std::string from = ui.graph.level;
    graphGoTo(app, ui, up);
    app.selection = {from};
}

void graphGroup(App& app, UiState& ui) {
    std::set<std::string> sel;
    for (auto& s : app.selection)
        if (Node* n = app.node(s); n && n->group == ui.graph.level) sel.insert(s);
    if (sel.empty()) return;
    std::string level = ui.graph.level;
    app.checkpoint();
    app.edit([&app, sel, level](Comp& c) {
        std::vector<Node*> S;
        ImVec2 lo(1e9f, 1e9f), hi(-1e9f, -1e9f);
        for (auto& n : c.nodes)
            if (sel.count(n->name)) {
                S.push_back(n.get());
                lo = ImVec2(std::min(lo.x, pos(n.get()).x), std::min(lo.y, pos(n.get()).y));
                hi = ImVec2(std::max(hi.x, pos(n.get()).x), std::max(hi.y, pos(n.get()).y));
            }
        auto inS = [&](const Node* n) { return n && sel.count(n->name); };
        Node* G = c.addNode("Group", "Group1", json::object(), {{"x", std::round((lo.x + hi.x) / 2)}, {"y", std::round((lo.y + hi.y) / 2)}});
        G->group = level;
        // one Input per distinct outside source
        std::vector<Node*> sources;
        std::map<Node*, Node*> inputFor;
        for (Node* n : S)
            for (auto& in : n->inputs)
                if (in && !inS(in)) {
                    if (!inputFor.count(in)) {
                        int k = (int)sources.size();
                        sources.push_back(in);
                        Node* I = c.addNode("Input", "Input1", {{"number", k}},
                                            {{"x", std::round(pos(n).x + 120 * k)}, {"y", std::round(lo.y - 80)}});
                        I->group = G->name;
                        inputFor[in] = I;
                    }
                    in = inputFor[in];
                }
        G->inputs = sources;
        // what leaves the selection: the Output, and the consumers now take the group
        std::vector<Node*> produced;
        for (auto& o : c.nodes) {
            if (inS(o.get()) || o.get() == G || o->group == G->name) continue;
            for (Node* in : o->inputs)
                if (inS(in) && std::find(produced.begin(), produced.end(), in) == produced.end()) produced.push_back(in);
        }
        Node* last = nullptr;
        if (!produced.empty()) last = produced.front();
        else  // the lowest node nothing in the selection reads
            for (Node* n : S) {
                bool used = false;
                for (Node* m : S)
                    for (Node* in : m->inputs)
                        if (in == n) used = true;
                if (!used && n->maxInputs() >= 0 && n->type != "Backdrop" && n->type != "StickyNote" &&
                    (!last || pos(n).y > pos(last).y))
                    last = n;
            }
        Node* O = c.addNode("Output", "Output1", json::object(), {{"x", std::round(last ? pos(last).x : lo.x)}, {"y", std::round(hi.y + 80)}});
        O->group = G->name;
        O->inputs = {last};
        for (auto& o : c.nodes) {
            if (inS(o.get()) || o.get() == G || o->group == G->name) continue;
            for (auto& in : o->inputs)
                if (inS(in)) in = G;
        }
        for (Node* n : S) n->group = G->name;
        if (produced.size() > 1)
            app.message("grouped; " + std::to_string(produced.size()) + " nodes fed the rest of the comp, now all through " + G->name + "'s one output");
        else
            app.message("grouped " + std::to_string(S.size()) + " node(s) into " + G->name + " (Ctrl+Enter to open it)");
        app.selection = {G->name};
    });
}

void graphBackdrop(App& app, UiState& ui) {
    ImVec2 lo(1e9f, 1e9f), hi(-1e9f, -1e9f);
    for (auto& s : app.selection)
        if (Node* n = app.node(s); n && n->group == ui.graph.level) {
            lo = ImVec2(std::min(lo.x, pos(n).x), std::min(lo.y, pos(n).y));
            hi = ImVec2(std::max(hi.x, pos(n).x + size(n).x), std::max(hi.y, pos(n).y + size(n).y));
        }
    if (lo.x > hi.x) return;
    std::string level = ui.graph.level;
    app.checkpoint();
    app.edit([&app, lo, hi, level](Comp& c) {
        json uij = {{"x", std::round(lo.x - 30)}, {"y", std::round(lo.y - 50)}, {"w", std::round(hi.x - lo.x + 60)}, {"h", std::round(hi.y - lo.y + 80)}};
        Node* b = c.addNode("Backdrop", "BackdropNode1", {{"label", ""}}, uij);
        b->group = level;
        // behind the nodes: first in the list
        auto it = std::find_if(c.nodes.begin(), c.nodes.end(), [&](auto& p) { return p.get() == b; });
        std::rotate(c.nodes.begin(), it, it + 1);
        app.selection = {b->name};
        app.openPanel(b->name);
    });
    ui.graph.openBackdropStyle = true;  // title, size and colour straight away
    ui.graph.styleBackdrop.clear();
}

void graphUngroup(App& app, UiState& ui) {
    Node* g = app.selection.size() == 1 ? app.node(*app.selection.begin()) : nullptr;
    if (!g || g->type != "Group") {
        app.message("select a group to expand it");
        return;
    }
    std::string gname = g->name;
    app.checkpoint();
    app.edit([&app, gname](Comp& c) {
        Node* G = c.find(gname);
        if (!G) return;
        std::vector<Node*> kids;
        Node* O = nullptr;
        ImVec2 lo(1e9f, 1e9f);
        for (auto& n : c.nodes)
            if (n->group == gname) {
                kids.push_back(n.get());
                if (n->type == "Output" && !O) O = n.get();
                lo = ImVec2(std::min(lo.x, pos(n.get()).x), std::min(lo.y, pos(n.get()).y));
            }
        ImVec2 off(pos(G).x - lo.x, pos(G).y - lo.y);
        bool usesParent = false;
        for (Node* k : kids) {
            for (auto& in : k->inputs)
                if (in && in->group == gname && in->type == "Input") in = G->input((int)std::lround(in->params.num("number", 0, 0)));
            if (k->params.data.dump().find("parent.") != std::string::npos) usesParent = true;
        }
        Node* result = O ? O->input(0) : G->input(0);
        for (auto& o : c.nodes)
            for (auto& in : o->inputs)
                if (in == G) in = result;
        for (Node* k : kids) {
            k->group = G->group;
            setPos(k, ImVec2(pos(k).x + off.x, pos(k).y + off.y));
        }
        app.selection.clear();
        for (Node* k : kids)
            if (k->type != "Input" && k->type != "Output") app.selection.insert(k->name);
        for (Node* k : kids)
            if (k->type == "Input" || k->type == "Output") c.removeNode(k);
        app.closePanel(gname);
        c.removeNode(G);
        app.message(usesParent ? "expanded " + gname + " (some expressions read parent.<knob>: they now look one level up)"
                               : "expanded " + gname);
    });
}

// D: enable / disable the selected nodes.
void graphToggleDisable(App& app) {
    if (app.selection.empty()) return;
    std::set<std::string> names = app.selection;
    app.checkpoint();
    app.edit([names](Comp& c) {
        for (auto& name : names)
            if (Node* n = c.find(name)) {
                bool d = n->params.flag("disable", false);
                if (d) n->params.data.erase("disable");
                else n->params.data["disable"] = true;
                n->paramsChanged();
            }
    });
}

// Ctrl+D: disconnect the selected nodes from their inputs.
void graphDisconnect(App& app) {
    if (app.selection.empty()) return;
    std::set<std::string> names = app.selection;
    app.checkpoint();
    app.edit([names](Comp& c) {
        for (auto& name : names)
            if (Node* n = c.find(name)) n->inputs.clear();
    });
}

// Shift+X: swap inputs 0 and 1 (B and A) of the selected nodes.
void graphSwapAB(App& app) {
    if (app.selection.empty()) return;
    std::set<std::string> names = app.selection;
    app.checkpoint();
    app.edit([names](Comp& c) {
        for (auto& name : names)
            if (Node* n = c.find(name)) {
                Node *b = n->input(0), *a = n->input(1);
                c.setInput(n, 0, a);
                c.setInput(n, 1, b);
            }
    });
}

// Y: first selected node takes the second's output; Shift+Y: the reverse.
void graphConnectSelected(App& app, UiState& ui, bool reverse) {
    auto& order = ui.graph.selOrder;
    if (order.size() < 2) {
        app.message("select two nodes (in order) to connect them");
        return;
    }
    std::string dst = reverse ? order[1] : order[0], src = reverse ? order[0] : order[1];
    app.checkpoint();
    app.edit([&app, dst, src](Comp& c) {
        Node *d = c.find(dst), *sn = c.find(src);
        if (!d || !sn) return;
        int slot = -1;
        for (int k = 0; k < std::max(d->maxInputs(), 1); ++k)
            if (!d->input(k) && d->inputLabel(k) != "mask") { slot = k; break; }
        if (slot < 0) slot = 0;  // replace input 0 when everything is connected
        std::string err;
        if (!c.setInput(d, slot, sn, &err)) app.message(err);
    });
}

// Up / Down: select the upstream (input 0) or downstream node.
void graphSelectUpDown(App& app, bool up) {
    if (app.selection.size() != 1) return;
    Node* n = app.node(*app.selection.begin());
    if (!n) return;
    Node* next = nullptr;
    if (up) next = n->input(0);
    else {
        auto outs = app.comp->outputsOf(n);
        if (!outs.empty()) next = outs.front();
    }
    if (next) app.selection = {next->name};
}

// \ snap all nodes (Shift: selected) to the grid.
void graphSnapToGrid(App& app, bool selectedOnly) {
    app.checkpoint();
    for (auto& n : app.comp->nodes) {
        if (selectedOnly && !app.selection.count(n->name)) continue;
        ImVec2 p = pos(n.get());
        setPos(n.get(), ImVec2(std::round(p.x / 10) * 10, std::round(p.y / 10) * 10));
    }
}

// Alt+Up / Alt+Down: bump the _v### version in the selected Read/Write file names.
void graphVersion(App& app, int delta) {
    std::set<std::string> names = app.selection;
    app.checkpoint();
    app.edit([&app, names, delta](Comp& c) {
        for (auto& name : names) {
            Node* n = c.find(name);
            if (!n || !n->params.has("file")) continue;
            std::string f = n->params.str("file");
            // last occurrence of v<digits>
            size_t best = std::string::npos, len = 0;
            for (size_t i = 0; i + 1 < f.size(); ++i)
                if ((f[i] == 'v' || f[i] == 'V') && std::isdigit((unsigned char)f[i + 1]) && (i == 0 || !std::isalnum((unsigned char)f[i - 1]))) {
                    size_t j = i + 1;
                    while (j < f.size() && std::isdigit((unsigned char)f[j])) ++j;
                    best = i;
                    len = j - i - 1;
                }
            if (best == std::string::npos) continue;
            int v = std::max(0, std::stoi(f.substr(best + 1, len)) + delta);
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%0*d", (int)len, v);
            f = f.substr(0, best + 1) + buf + f.substr(best + 1 + len);
            n->params.data["file"] = f;
            updateReadRange(n);
            n->paramsChanged();
            app.message(name + ": " + f);
        }
    });
}

// How far the graph zooms out: far enough to see a few hundred nodes at once (an imported .nk
// script, #83). Below the text threshold nodes draw as coloured boxes.
constexpr float kGraphMinZoom = 0.02f;

static void frameNodes(App& app, UiState& ui, ImVec2 winSize) {
    ImVec2 lo(1e9f, 1e9f), hi(-1e9f, -1e9f);
    bool any = false;
    for (auto& n : app.comp->nodes) {
        if (n->group != ui.graph.level) continue;
        if (!app.selection.empty() && !app.selection.count(n->name)) continue;
        ImVec2 p = pos(n.get()), s = size(n.get());
        lo = ImVec2(std::min(lo.x, p.x), std::min(lo.y, p.y));
        hi = ImVec2(std::max(hi.x, p.x + s.x), std::max(hi.y, p.y + s.y));
        any = true;
    }
    if (!any) {
        ui.graph.pan = ImVec2(-50, -50);
        ui.graph.zoom = 1;
        return;
    }
    float w = hi.x - lo.x + 120, h = hi.y - lo.y + 100;
    ui.graph.zoom = std::clamp(std::min(winSize.x / w, winSize.y / h), kGraphMinZoom, 1.5f);
    ImVec2 c((lo.x + hi.x) / 2, (lo.y + hi.y) / 2);
    ui.graph.pan = ImVec2(c.x - winSize.x / 2 / ui.graph.zoom, c.y - winSize.y / 2 / ui.graph.zoom);
}

// ------------------------------------------------------------------ panel

void drawNodeGraph(App& app, UiState& ui) {
    GraphState& g = ui.graph;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::Begin(ui.win("Node Graph").c_str(), nullptr, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::PopStyleVar();
    ui.noteHover("Node Graph");
    Comp& comp = *app.comp;
    gSidePorts = app.sidePorts;
    gHorizontal = app.graphHorizontal;
    autoLayout(comp);
    if (!g.level.empty()) {  // the group shown was deleted, renamed or isn't a group any more
        Node* lg = comp.find(g.level);
        if (!lg || lg->type != "Group") g.level.clear();
    }
    // nodes on a collapsed backdrop are hidden; their pipes go to / from the backdrop
    std::map<const Node*, Node*> hiddenIn;
    for (auto& up : comp.nodes)
        if (isBackdrop(up.get()) && up->ui.value("collapsed", false) && up->group == g.level)
            for (auto& m : up->ui.value("members", json::array()))
                if (m.is_string())
                    if (Node* h = comp.find(m.get<std::string>()); h && h != up.get() && !hiddenIn.count(up.get())) hiddenIn[h] = up.get();
    auto vis = [&](const Node* n) { return n->group == g.level && !hiddenIn.count(n); };

    ImVec2 o = ImGui::GetCursorScreenPos();
    ImVec2 sz = ImGui::GetContentRegionAvail();
    sz.x = std::max(sz.x, 50.0f);
    sz.y = std::max(sz.y, 50.0f);
    // Frame once the dock layout has given the window its real size.
    if (g.needsFrame && ImGui::GetFrameCount() > 3 && sz.x > 200 && sz.y > 100) {
        frameNodes(app, ui, sz);
        g.needsFrame = false;
    }
    g.lastSize = sz;
    // Selection order (for Y / Shift+Y): drop names no longer selected.
    g.selOrder.erase(std::remove_if(g.selOrder.begin(), g.selOrder.end(),
                                    [&](const std::string& n) { return !app.selection.count(n); }),
                     g.selOrder.end());
    for (auto& n : app.selection)
        if (std::find(g.selOrder.begin(), g.selOrder.end(), n) == g.selOrder.end()) g.selOrder.push_back(n);
    ImGui::InvisibleButton("##canvas", sz,
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonMiddle |
                               ImGuiButtonFlags_MouseButtonRight);
    const bool hovered = ImGui::IsItemHovered();
    const bool focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);
    ImGuiIO& io = ImGui::GetIO();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->PushClipRect(o, ImVec2(o.x + sz.x, o.y + sz.y), true);
    dl->AddRectFilled(o, ImVec2(o.x + sz.x, o.y + sz.y), theme().canvas);

    auto S = [&](ImVec2 p) { return ImVec2(o.x + (p.x - g.pan.x) * g.zoom, o.y + (p.y - g.pan.y) * g.zoom); };
    auto G = [&](ImVec2 s) { return ImVec2(g.pan.x + (s.x - o.x) / g.zoom, g.pan.y + (s.y - o.y) / g.zoom); };
    ImVec2 mouseG = G(io.MousePos);
    g.mouseGraph = mouseG;
    g.canvasOrigin = o;
    g.canvasSize = sz;
    g.hovered = hovered;

    // Grid: dots (a coarser step when zoomed out, so there are never too many)
    {
        float step = 25 * g.zoom;
        while (step < 14) step *= 2;
        float sx = std::fmod(-g.pan.x * g.zoom, step), sy = std::fmod(-g.pan.y * g.zoom, step);
        if (sx < 0) sx += step;
        if (sy < 0) sy += step;
        const ImU32 dot = look().gridDots ? theme().grid : 0;
        const float r = std::max(0.8f, std::min(1.4f, 1.1f * g.zoom));
        for (float y = sy; y < sz.y; y += step)
            for (float x = sx; x < sz.x && dot; x += step) dl->AddRectFilled(ImVec2(o.x + x - r * 0.5f, o.y + y - r * 0.5f), ImVec2(o.x + x + r * 0.5f, o.y + y + r * 0.5f), dot);
    }

    ImFont* font = theme().medium ? theme().medium : ImGui::GetFont();  // names in the medium weight
    const float fs = ImGui::GetFontSize() * g.zoom;
    const bool drawText = g.zoom > 0.35f;

    // Hit tests in graph space.
    const float bdTitle = 24;  // a backdrop is picked by its title bar (its body belongs to the canvas)
    auto nodeAt = [&](ImVec2 gp) -> Node* {
        for (auto it = comp.nodes.rbegin(); it != comp.nodes.rend(); ++it) {
            if (!vis(it->get()) || isBackdrop(it->get())) continue;
            ImVec2 p = pos(it->get()), s = size(it->get());
            if (gp.x >= p.x && gp.x <= p.x + s.x && gp.y >= p.y && gp.y <= p.y + s.y) return it->get();
        }
        for (auto it = comp.nodes.rbegin(); it != comp.nodes.rend(); ++it) {
            if (!vis(it->get()) || !isBackdrop(it->get())) continue;
            ImVec2 p = pos(it->get()), s = size(it->get());
            const float hit = it->get()->ui.value("collapsed", false) ? s.y : bdTitle;  // collapsed: all of it
            if (gp.x >= p.x && gp.x <= p.x + s.x && gp.y >= p.y && gp.y <= p.y + hit) return it->get();
            if (precompOpen(it->get())) {  // its tabs
                ImVec2 t0, t1, q0, q1;
                precompTabs(it->get(), t0, t1, q0, q1);
                if ((gp.x >= t0.x && gp.x <= t1.x && gp.y >= t0.y && gp.y <= t1.y) || (gp.x >= q0.x && gp.x <= q1.x && gp.y >= q0.y && gp.y <= q1.y))
                    return it->get();
            }
        }
        return nullptr;
    };
    // the topmost open (not collapsed) Backdrop whose body is under a graph point
    auto openBackdropAt = [&](ImVec2 gp) -> Node* {
        for (auto it = comp.nodes.rbegin(); it != comp.nodes.rend(); ++it) {
            Node* b = it->get();
            if (!vis(b) || b->type != "Backdrop" || b->ui.value("collapsed", false)) continue;
            const ImVec2 p = pos(b), sb = size(b);
            if (gp.x >= p.x && gp.y >= p.y && gp.x <= p.x + sb.x && gp.y <= p.y + sb.y) return b;
        }
        return nullptr;
    };
    // the resize corner of a backdrop under the mouse
    auto cornerAt = [&](ImVec2 gp) -> Node* {
        for (auto it = comp.nodes.rbegin(); it != comp.nodes.rend(); ++it) {
            if (!vis(it->get()) || !isBackdrop(it->get()) || it->get()->ui.value("collapsed", false)) continue;
            ImVec2 p = pos(it->get()), s = size(it->get());
            float c = 14 / std::max(0.3f, g.zoom);
            if (gp.x >= p.x + s.x - c && gp.x <= p.x + s.x && gp.y >= p.y + s.y - c && gp.y <= p.y + s.y) return it->get();
        }
        return nullptr;
    };
    struct Pipe { Node* src; Node* dst; int input; ImVec2 a, b; std::vector<ImVec2> pts; };  // screen space, src output -> dst input
    std::vector<Pipe> pipes;
    auto segDist = [](ImVec2 p, ImVec2 a, ImVec2 b, ImVec2* at) {
        ImVec2 d(b.x - a.x, b.y - a.y);
        float l2 = d.x * d.x + d.y * d.y;
        float t = l2 > 1e-6f ? std::clamp(((p.x - a.x) * d.x + (p.y - a.y) * d.y) / l2, 0.0f, 1.0f) : 0.0f;
        ImVec2 q(a.x + d.x * t, a.y + d.y * t);
        if (at) *at = q;
        return std::hypot(p.x - q.x, p.y - q.y);
    };
    // The pipe nearest a screen point (within r), skipping pipes touching `skip`.
    auto pipeAt = [&](ImVec2 sp, float r, const Node* skip, ImVec2* at) -> const Pipe* {
        const Pipe* best = nullptr;
        for (auto& pp : pipes) {
            if (skip && (pp.src == skip || pp.dst == skip)) continue;
            for (size_t k = 0; k + 1 < pp.pts.size(); ++k) {
                ImVec2 q;
                const float d = segDist(sp, pp.pts[k], pp.pts[k + 1], &q);
                if (d < r) {
                    r = d;
                    best = &pp;
                    if (at) *at = q;
                }
            }
        }
        return best;
    };
    struct Handle { Node* node; int input; ImVec2 at; };
    std::vector<Handle> handles;  // grab points for input pipes (screen space)
    std::vector<Handle> tails;    // ... and the other end of each pipe, by its source (drag to re-source / disconnect)
    // screen-pixel pick radius for ports and pipe ends: smaller zoomed far out, where a full-size one
    // would cover the (tiny) nodes and grab a pipe instead of the node (#111)
    const float grabR = std::clamp(12.0f * g.zoom / 0.5f, 5.0f, 12.0f);
    // A node too small on screen to click easily (zoomed far out) is picked within a few pixels of it,
    // ahead of the pipe ends and ports around it (#111).
    auto nodeNear = [&](ImVec2 sp) -> Node* {
        Node* best = nullptr;
        float bestD = 1e9f;
        for (auto it = comp.nodes.rbegin(); it != comp.nodes.rend(); ++it) {
            Node* n = it->get();
            if (!vis(n) || isAnnotation(n)) continue;
            const ImVec2 p0 = S(pos(n)), s = size(n);
            const float w = s.x * g.zoom, h = s.y * g.zoom;
            const float padX = std::max(0.0f, (14.0f - w) / 2), padY = std::max(0.0f, (14.0f - h) / 2);
            if (padX <= 0 && padY <= 0) continue;  // big enough: only the node itself
            const float dx = std::max({p0.x - sp.x, 0.0f, sp.x - (p0.x + w)}), dy = std::max({p0.y - sp.y, 0.0f, sp.y - (p0.y + h)});
            if (dx > padX || dy > padY) continue;
            const float d = std::hypot(dx, dy);
            if (d < bestD) { bestD = d; best = n; }
        }
        return best;
    };
    // Output port: a small circle just under each node (screen space).
    auto outPort = [&](const Node* n) {
        ImVec2 o = S(outputPoint(n));
        const ImVec2 od = outputDir(n);
        const float off = n->type == "Dot" ? 0.0f : 5.0f * g.zoom;
        return ImVec2(o.x + od.x * off, o.y + od.y * off);
    };
    auto outPortAt = [&](ImVec2 sp) -> Node* {
        // Over a node's body the node wins: its output is only grabbed from its bottom edge or
        // below (zoomed out, the port's pick radius would otherwise cover the whole node).
        if (Node* body = nodeAt(G(sp)); body && body->type != "Dot" && !isAnnotation(body) &&
                                        (gHorizontal && !isPrecomp(body) ? sp.x < S(pos(body)).x + size(body).x * g.zoom - 3.0f
                                                                        : sp.y < S(pos(body)).y + size(body).y * g.zoom - 3.0f))
            return nullptr;
        Node* best = nullptr;
        float bestD = grabR;
        for (auto& up : comp.nodes) {
            if (up->type == "Dot" || up->type == "Viewer" || !vis(up.get()) || (isAnnotation(up.get()) && !isPrecomp(up.get()))) continue;  // a Dot's whole body is its port
            ImVec2 o = outPort(up.get());
            float d = std::hypot(o.x - sp.x, o.y - sp.y);
            if (d < bestD) { bestD = d; best = up.get(); }
            if (precompOpen(up.get()) && up->input(1)) {  // the port inside the top: what's piped in
                ImVec2 q = S(precompInnerPort(up.get()));
                float dq = std::hypot(q.x - sp.x, q.y - sp.y);
                if (dq < bestD) { bestD = dq; best = up->input(1); }
            }
        }
        return best;
    };

    auto arrow = [&](ImVec2 tip, ImVec2 from, ImU32 col) {
        ImVec2 d(tip.x - from.x, tip.y - from.y);
        float len = std::sqrt(d.x * d.x + d.y * d.y);
        if (len < 1e-3f) return;
        d.x /= len;
        d.y /= len;
        float a = 9 * std::max(0.6f, g.zoom), w = 4.5f * std::max(0.6f, g.zoom);
        ImVec2 base(tip.x - d.x * a, tip.y - d.y * a);
        dl->AddTriangleFilled(tip, ImVec2(base.x - d.y * w, base.y + d.x * w), ImVec2(base.x + d.y * w, base.y - d.x * w), col);
    };

    // ---- backdrops (behind everything; larger ones further back)
    {
        std::vector<Node*> bds;
        for (auto& up : comp.nodes)
            if (vis(up.get()) && isBackdrop(up.get())) bds.push_back(up.get());
        std::sort(bds.begin(), bds.end(), [](Node* a, Node* b) {
            double za = a->params.num("z_order", 0, 0), zb = b->params.num("z_order", 0, 0);
            if (za != zb) return za < zb;
            return size(a).x * size(a).y > size(b).x * size(b).y;
        });
        for (Node* n : bds) {
            ImVec2 p0 = S(pos(n)), s = size(n);
            ImVec2 p1(p0.x + s.x * g.zoom, p0.y + s.y * g.zoom);
            auto c = n->params.vec<4>("color", 0, isPrecomp(n) ? std::array<double, 4>{0.93, 0.86, 0.05, 1} : std::array<double, 4>{0.33, 0.33, 0.42, 1});
            ImU32 body = ImGui::ColorConvertFloat4ToU32(ImVec4((float)c[0], (float)c[1], (float)c[2], 0.55f));
            ImU32 head = ImGui::ColorConvertFloat4ToU32(ImVec4((float)c[0] * 1.15f, (float)c[1] * 1.15f, (float)c[2] * 1.15f, 0.9f));
            bool sel = app.selection.count(n->name) > 0;
            dl->AddRectFilled(p0, p1, body, 3);
            dl->AddRectFilled(p0, ImVec2(p1.x, p0.y + bdTitle * g.zoom), head, 3, ImDrawFlags_RoundCornersTop);
            dl->AddRect(p0, p1, sel ? theme().accent : IM_COL32(20, 20, 20, 160), 3, 0, sel ? 2.0f : 1.0f);
            const bool collapsed = n->ui.value("collapsed", false);
            if (collapsed) {  // a node-sized box: opaque, with how many nodes it holds
                dl->AddRectFilled(p0, p1, head, 3);
                dl->AddRect(p0, p1, sel ? theme().accent : IM_COL32(20, 20, 20, 200), 3, 0, sel ? 2.0f : 1.0f);
                if (drawText) {
                    const int k = (int)n->ui.value("members", json::array()).size();
                    const std::string t = "(" + std::to_string(k) + " node" + (k == 1 ? "" : "s") + ")";
                    dl->AddText(font, fs * 0.8f, ImVec2(p0.x + 6 * g.zoom, p0.y + 21 * g.zoom), IM_COL32(25, 25, 25, 230), t.c_str());
                }
            } else {  // resize grip
                float gc = 12 * g.zoom;
                dl->AddTriangleFilled(ImVec2(p1.x - gc, p1.y), p1, ImVec2(p1.x, p1.y - gc), IM_COL32(220, 220, 220, 90));
            }
            if (drawText && isPrecomp(n)) {  // the title bar: cached or live, and from where
                std::string which;
                const bool cached = !precomp::cacheFile(n, app.frame, false, &which).empty();
                const bool on = n->params.flag("use_cache", false);
                std::string st = cached ? "cached (" + which + ")" : on ? "live (frame not on disk)" : "live";
                if (collapsed) st = precompLabel(n) + "  " + st;
                const ImVec2 tp(p0.x + 8 * g.zoom, p0.y + 4 * g.zoom);
                dl->AddCircleFilled(ImVec2(tp.x + 4 * g.zoom, tp.y + fs * 0.5f), 4 * g.zoom, cached ? IM_COL32(60, 200, 90, 255) : IM_COL32(60, 60, 60, 200));
                dl->PushClipRect(p0, ImVec2(p1.x - 22 * g.zoom, p1.y), true);
                dl->AddText(font, fs * 0.9f, ImVec2(tp.x + 12 * g.zoom, tp.y), IM_COL32(15, 15, 15, 255), st.c_str());
                dl->PopClipRect();
            } else if (drawText) {
                std::string label = n->params.str("label", "");
                if (label.empty()) label = n->name;
                float lfs = fs * std::clamp((float)n->params.num("note_font_size", 0, 20) / 16.0f, 0.8f, 3.0f);
                if (collapsed) lfs = std::min(lfs, fs);
                dl->PushClipRect(p0, ImVec2(p1.x - 22 * g.zoom, p1.y), true);
                dl->AddText(font, lfs, ImVec2(p0.x + 6 * g.zoom, p0.y + 3 * g.zoom), IM_COL32(15, 15, 15, 255), label.c_str());
                dl->PopClipRect();
            }
            {  // the minimise / open button in the title's corner
                const ImVec2 b0 = S(ImVec2(pos(n).x + s.x - 20, pos(n).y + 4)), b1 = S(ImVec2(pos(n).x + s.x - 4, pos(n).y + 20));
                const ImVec2 mg = mouseG;
                const bool hotB = mg.x >= pos(n).x + s.x - 20 && mg.x <= pos(n).x + s.x - 4 && mg.y >= pos(n).y + 4 && mg.y <= pos(n).y + 20;
                dl->AddRectFilled(b0, b1, hotB ? IM_COL32(255, 255, 255, 120) : IM_COL32(0, 0, 0, 60), 2);
                const float cy = (b0.y + b1.y) * 0.5f, cx = (b0.x + b1.x) * 0.5f, hw = (b1.x - b0.x) * 0.3f;
                dl->AddLine(ImVec2(cx - hw, cy), ImVec2(cx + hw, cy), IM_COL32(20, 20, 20, 255), std::max(1.0f, 2 * g.zoom));
                if (collapsed) dl->AddLine(ImVec2(cx, cy - hw), ImVec2(cx, cy + hw), IM_COL32(20, 20, 20, 255), std::max(1.0f, 2 * g.zoom));
                if (hotB && hovered) ImGui::SetTooltip(collapsed ? "open the backdrop (or double-click it)" : "minimise: collapse to one node's size, with its nodes");
            }
            if (precompOpen(n)) {  // the title tab on top (in), OUT below, and the port the nodes inside take the input from
                ImVec2 t0, t1, q0, q1;
                precompTabs(n, t0, t1, q0, q1);
                const ImU32 tab = ImGui::ColorConvertFloat4ToU32(ImVec4(std::min(1.f, (float)c[0] * 1.08f), std::min(1.f, (float)c[1] * 1.08f), std::min(1.f, (float)c[2] * 1.08f), 1));
                const ImU32 edge = sel ? theme().accent : IM_COL32(20, 20, 20, 200);
                dl->AddRectFilled(S(t0), S(t1), tab, 6 * g.zoom, ImDrawFlags_RoundCornersTop);
                dl->AddRect(S(t0), S(t1), edge, 6 * g.zoom, ImDrawFlags_RoundCornersTop, sel ? 2.0f : 1.0f);
                dl->AddRectFilled(S(q0), S(q1), tab, 6 * g.zoom, ImDrawFlags_RoundCornersBottom);
                dl->AddRect(S(q0), S(q1), edge, 6 * g.zoom, ImDrawFlags_RoundCornersBottom, sel ? 2.0f : 1.0f);
                if (drawText) {
                    const std::string lab = precompLabel(n);
                    const float tfs = fs * 1.2f;
                    ImVec2 ts = font->CalcTextSizeA(tfs, FLT_MAX, 0, lab.c_str());
                    const ImVec2 a = S(t0), b = S(t1);
                    dl->PushClipRect(a, b, true);
                    dl->AddText(font, tfs, ImVec2((a.x + b.x - ts.x) / 2, (a.y + b.y - ts.y) / 2), IM_COL32(15, 15, 15, 255), lab.c_str());
                    dl->PopClipRect();
                    ts = font->CalcTextSizeA(tfs, FLT_MAX, 0, "OUT");
                    const ImVec2 c0 = S(q0), c1 = S(q1);
                    dl->AddText(font, tfs, ImVec2((c0.x + c1.x - ts.x) / 2, (c0.y + c1.y - ts.y) / 2), IM_COL32(15, 15, 15, 255), "OUT");
                }
                if (n->input(1)) dl->AddCircleFilled(S(precompInnerPort(n)), 4 * std::max(0.7f, g.zoom), IM_COL32(230, 230, 230, 230));
            }
        }
    }

    // the nodes on each open precomp: what's piped into its top reaches them through it
    std::map<const Node*, Node*> onPrecomp;
    for (auto& up : comp.nodes)
        if (vis(up.get()) && precompOpen(up.get()) && up->input(1))
            for (Node* m : precompMembers(comp, up.get())) onPrecomp[m] = up.get();

    // Broken branches: everything downstream of a node this build can't run (an unsupported .nk
    // node passes its input through, so what follows may render wrong or fail) - red, like the node.
    std::map<const Node*, std::string> brokenBy;  // node -> the unsupported node upstream of it
    for (auto& up : comp.nodes)
        if (up->isPlaceholder()) {
            std::vector<Node*> todo = {up.get()};
            while (!todo.empty()) {
                Node* t = todo.back();
                todo.pop_back();
                for (Node* o : comp.outputsOf(t))
                    if (!o->isPlaceholder() && brokenBy.emplace(o, up->name).second) todo.push_back(o);
            }
        }
    // Per-node render times (Preferences: on the nodes), from the viewer's last render.
    std::map<std::string, double> nodeMs;
    if (app.nodeTimes) {
        if (!app.profiling()) app.setProfiling(true);
        for (auto& t : app.perfSnapshot().nodes) nodeMs[t.node] += t.ms;
    }
    // Channels down each pipe (Preferences), worked out again only after an edit.
    static std::map<std::string, std::string> chanText;
    static uint64_t chanGen = ~0ull;
    static double chanFrame = -1e9;
    if (app.pipeChannels && (chanGen != app.editGeneration() || chanFrame != app.frame)) {
        chanText.clear();
        chanGen = app.editGeneration();
        chanFrame = app.frame;
    }
    auto channelsOf = [&](Node* src) -> const std::string& {
        auto it = chanText.find(src->name);
        if (it != chanText.end()) return it->second;
        std::string t;
        try {
            t = channelSummary(app.uiEngine().channels(src, app.frame));
        } catch (...) {
        }
        return chanText[src->name] = t;
    };

    // ---- pipes
    for (auto& up : comp.nodes) {
        Node* n = up.get();
        if (!vis(n) || (isAnnotation(n) && !isPrecomp(n))) continue;
        int nin = std::max(n->maxInputs(), (int)n->inputs.size());
        std::vector<int> ids;
        for (int i = 0; i < nin; ++i) ids.push_back(i);
        for (size_t k = 0; k < n->knobInputs.size(); ++k) ids.push_back(Node::kKnobBase + (int)k);
        for (int i : ids) {
            const bool knob = Node::isKnobIndex(i);
            ImVec2 dir;
            ImVec2 ip = inputPoint(n, i, &dir);
            Node* src = n->input(i);
            std::string label = n->inputName(i);
            bool isMask = label == "mask";
            ImU32 col = isMask ? IM_COL32(150, 150, 150, 200) : IM_COL32(210, 210, 210, 230);
            if (!look().tintPipes) {  // Preferences > Colours: one colour for every pipe
                const int pc = isMask ? look().maskPipe : look().pipe;
                if (pc >= 0) col = IM_COL32((pc >> 16) & 255, (pc >> 8) & 255, pc & 255, isMask ? 220 : 255);
            } else if (src && src->type != "Dot") {  // tinted by the node it comes from, as is standard
                ImVec4 c = ImGui::ColorConvertU32ToFloat4(nodeColor(src));
                const float mx = std::max({c.x, c.y, c.z, 0.01f}), k = 0.85f / mx;  // full brightness, same hue
                c = ImVec4(std::min(1.f, c.x * k * 0.85f + 0.12f), std::min(1.f, c.y * k * 0.85f + 0.12f), std::min(1.f, c.z * k * 0.85f + 0.12f),
                           isMask ? 0.6f : 0.9f);
                col = ImGui::ColorConvertFloat4ToU32(c);
            }
            if (src && (src->isPlaceholder() || brokenBy.count(src))) col = IM_COL32(225, 70, 60, isMask ? 170 : 230);  // a broken branch
            if (n->type == "Viewer" && src) {  // the A pipe (shown) in the viewer orange, B in blue
                if (i == App::pipeIndex((int)n->params.num("a_pipe", 0, 1))) col = theme().accent;
                else if (n->params.str("compare", "off") != "off" && i == App::pipeIndex((int)n->params.num("b_pipe", 0, -1)))
                    col = IM_COL32(90, 170, 255, 255);
                else col = IM_COL32(160, 160, 160, 200);
            }
            if (g.drag == GraphState::Drag::FromInput && g.dragNode == n->name && g.dragInput == i) continue;
            Node* from = src && hiddenIn.count(src) ? hiddenIn[src] : src;  // on a collapsed backdrop: from the backdrop
            if (src && !vis(from)) src = nullptr;  // (connections across levels aren't drawn)
            if (src && from == n) continue;        // a collapsed precomp's own OUT
            Node* via = nullptr;                   // inside a precomp, from what's piped into its top: from the top
            if (src && onPrecomp.count(n) && onPrecomp[n]->input(1) == src && !onPrecomp.count(src)) via = onPrecomp[n];
            if (src && i == 0 && n->ui.value("hide_input", false)) {  // Node tab: hide input
                ImVec2 b = S(ip), a(b.x + dir.x * kStub * 0.5f * g.zoom, b.y + dir.y * kStub * 0.5f * g.zoom);
                dl->AddLine(a, b, IM_COL32(120, 120, 120, 160), 1.0f);
                arrow(b, a, IM_COL32(120, 120, 120, 160));
                continue;
            }
            if (src) {
                ImVec2 a = S(via ? precompInnerPort(via) : outputPoint(from)), b = S(ip);
                std::vector<ImVec2> pts = pipeRoute(a, b, dir, app.rightAnglePipes, kStub * g.zoom, via ? ImVec2(0, 1) : outputDir(from),
                                                    app.curvedPipes);
                pipes.push_back({src, n, i, a, b, pts});
                dl->AddPolyline(pts.data(), (int)pts.size(), col, 0, 1.5f);
                const ImVec2 pb = pts[pts.size() - 2];  // the last corner (or a): the arrow and the grab point sit on the last stretch
                arrow(b, pb, col);
                ImVec2 d(b.x - pb.x, b.y - pb.y);
                float len = std::max(1.0f, std::sqrt(d.x * d.x + d.y * d.y));
                const float gl = std::min(16.0f, len * 0.8f);
                ImVec2 grab(b.x - d.x / len * gl, b.y - d.y / len * gl);
                handles.push_back({n, i, grab});
                float total = 0;
                for (size_t k = 0; k + 1 < pts.size(); ++k) total += std::hypot(pts[k + 1].x - pts[k].x, pts[k + 1].y - pts[k].y);
                const ImVec2 f(pts[1].x - a.x, pts[1].y - a.y);
                const float fl = std::max(1.0f, std::hypot(f.x, f.y));
                if (total > 70) tails.push_back({n, i, ImVec2(a.x + f.x / fl * std::min(18.0f, fl * 0.8f), a.y + f.y / fl * std::min(18.0f, fl * 0.8f))});
                if (app.pipeChannels && drawText && g.zoom > 0.5f && !knob && from == src && n->type != "Viewer") {
                    const std::string& ct = channelsOf(src);
                    if (!ct.empty()) {  // at the pipe's middle, on a dark chip
                        float total2 = 0, half = 0;
                        for (size_t k = 0; k + 1 < pts.size(); ++k) total2 += std::hypot(pts[k + 1].x - pts[k].x, pts[k + 1].y - pts[k].y);
                        ImVec2 mid = pts[0];
                        for (size_t k = 0; k + 1 < pts.size(); ++k) {
                            const float l = std::hypot(pts[k + 1].x - pts[k].x, pts[k + 1].y - pts[k].y);
                            if (half + l >= total2 * 0.5f && l > 0) {
                                const float t = (total2 * 0.5f - half) / l;
                                mid = ImVec2(pts[k].x + (pts[k + 1].x - pts[k].x) * t, pts[k].y + (pts[k + 1].y - pts[k].y) * t);
                                break;
                            }
                            half += l;
                        }
                        if (total2 > 60 * g.zoom) {
                            const float cfs = fs * 0.75f;
                            const ImVec2 ts = font->CalcTextSizeA(cfs, FLT_MAX, 0, ct.c_str());
                            const ImVec2 c0(mid.x - ts.x / 2 - 3, mid.y - ts.y / 2 - 1), c1(mid.x + ts.x / 2 + 3, mid.y + ts.y / 2 + 1);
                            dl->AddRectFilled(c0, c1, IM_COL32(24, 24, 26, 220), 3.0f);
                            dl->AddText(font, cfs, ImVec2(c0.x + 3, c0.y + 1), IM_COL32(190, 200, 210, 235), ct.c_str());
                        }
                    }
                }
                if (drawText && !label.empty()) {
                    if (knob) {  // exposed knob: its name just left of the arrow, above the pipe
                        ImVec2 ts = font->CalcTextSizeA(fs * 0.8f, FLT_MAX, 0, label.c_str());
                        dl->AddText(font, fs * 0.8f, ImVec2(b.x - ts.x - 10, b.y - ts.y - 2), IM_COL32(200, 200, 230, 230), label.c_str());
                    } else
                        dl->AddText(font, fs * 0.85f, ImVec2(grab.x + 4, grab.y - fs), IM_COL32(200, 200, 200, 220), label.c_str());
                }
            } else if (i < n->maxInputs() && isMask) {  // the classic side tab: drag from it to connect a mask
                const float t = 6 * std::max(0.6f, g.zoom);
                ImVec2 b = S(ip);
                const float sd = dir.x < 0 ? -1.0f : 1.0f;  // (a mask on the left side, too)
                ImVec2 tip(b.x + sd * g.zoom, b.y), back(b.x + sd * t * 1.3f, b.y);
                const ImVec2 u(back.x, back.y - t * 0.75f * sd), v(back.x, back.y + t * 0.75f * sd);  // (same winding either side)
                dl->AddTriangleFilled(tip, u, v, IM_COL32(150, 160, 175, 220));
                handles.push_back({n, i, ImVec2(b.x + sd * t * 0.9f, b.y)});
            } else if (knob) {  // an exposed knob waiting for a value: a short stub in the Value colour, named
                ImVec2 a = S(ImVec2(ip.x - kStub * 0.6f, ip.y)), b = S(ip);
                const ImU32 vc = categoryColor("Value");
                dl->AddLine(a, b, vc, 1.4f);
                arrow(b, a, vc);
                handles.push_back({n, i, a});
                if (drawText) {
                    ImVec2 ts = font->CalcTextSizeA(fs * 0.8f, FLT_MAX, 0, label.c_str());
                    dl->AddText(font, fs * 0.8f, ImVec2(a.x - ts.x - 4, a.y - ts.y * 0.5f), IM_COL32(200, 200, 230, 230), label.c_str());
                }
            } else if (i < n->maxInputs() && n->type == "Viewer") {  // an empty pipe: a small dot to drag from
                ImVec2 b = S(ip);
                dl->AddCircleFilled(b, 2.5f * std::max(0.6f, g.zoom), IM_COL32(150, 150, 150, 140));
                handles.push_back({n, i, ImVec2(b.x, b.y - 4 * g.zoom)});
            } else if (i < n->maxInputs()) {
                float stub = isMask ? kStub * 0.6f : kStub;
                ImVec2 end(ip.x + dir.x * stub, ip.y + dir.y * stub);
                ImVec2 a = S(end), b = S(ip);
                ImU32 sc = IM_COL32(150, 150, 150, 160);
                dl->AddLine(a, b, sc, 1.2f);
                arrow(b, a, sc);
                handles.push_back({n, i, a});
                // (a mask's or a spare A2's name only close up: it would sit on its neighbour's)
                if (drawText && !label.empty() && ((!isMask && i < 2) || g.zoom > 0.9f)) {
                    ImVec2 ts = font->CalcTextSizeA(fs * 0.85f, FLT_MAX, 0, label.c_str());
                    ImVec2 tp(a.x - ts.x / 2 + dir.x * (ts.x / 2 + 3), a.y - ts.y - 1);
                    // a name that would run into a neighbour's already drawn on this node is left out
                    static const Node* labelsOf = nullptr;
                    static int labelsFrame = -1;
                    static std::vector<ImVec4> drawnLabels;
                    if (labelsOf != n || labelsFrame != ImGui::GetFrameCount()) {
                        labelsOf = n;
                        labelsFrame = ImGui::GetFrameCount();
                        drawnLabels.clear();
                    }
                    const ImVec4 r(tp.x - 2, tp.y, tp.x + ts.x + 2, tp.y + ts.y);
                    bool clash = false;
                    for (const ImVec4& o : drawnLabels)
                        clash |= r.x < o.z && o.x < r.z && r.y < o.w && o.y < r.w;
                    if (!clash) {
                        drawnLabels.push_back(r);
                        dl->AddText(font, fs * 0.85f, tp, IM_COL32(190, 190, 190, 220), label.c_str());
                    }
                }
            }
        }
    }

    // pipes into nodes on a collapsed backdrop, from outside it: to the backdrop's top
    for (auto& [h, bd] : hiddenIn) {
        if (!vis(bd)) continue;
        std::vector<Node*> ins = h->inputs;
        for (auto& kv : h->knobInputs) ins.push_back(kv.second);
        for (Node* src : ins) {
            if (!src) continue;
            Node* from = hiddenIn.count(src) ? hiddenIn[src] : src;
            if (from == bd || !vis(from)) continue;
            if (isPrecomp(bd) && bd->input(1) == src) continue;  // drawn as the precomp's input
            const ImVec2 a = S(outputPoint(from)), b = S(ImVec2(pos(bd).x + size(bd).x / 2, pos(bd).y));
            dl->AddLine(a, b, IM_COL32(200, 200, 200, 200), 1.5f);
            arrow(b, a, IM_COL32(200, 200, 200, 200));
        }
    }

    // What the mouse is over: an input pipe end, or an output port.
    const Handle* hoverHandle = nullptr;
    Node* hoverOut = nullptr;
    Node* nearTiny = hovered && g.drag == GraphState::Drag::None && !nodeAt(mouseG) ? nodeNear(io.MousePos) : nullptr;
    if (hovered && g.drag == GraphState::Drag::None && !nearTiny) {
        float bestD = grabR;
        for (auto& h : handles) {
            float d = std::hypot(h.at.x - io.MousePos.x, h.at.y - io.MousePos.y);
            if (d < bestD) { bestD = d; hoverHandle = &h; }
        }
        if (!hoverHandle) {  // the source end of a pipe (not over the node's own output port, which starts a new pipe)
            float bt = 7.0f;
            for (auto& h : tails) {
                float d = std::hypot(h.at.x - io.MousePos.x, h.at.y - io.MousePos.y);
                if (d < bt) { bt = d; hoverHandle = &h; }
            }
        }
        hoverOut = outPortAt(io.MousePos);
        if (hoverOut && hoverHandle) {
            ImVec2 o = outPort(hoverOut);
            if (std::hypot(o.x - io.MousePos.x, o.y - io.MousePos.y) < bestD) hoverHandle = nullptr;
            else hoverOut = nullptr;
        }
        if (!hoverHandle && !hoverOut && !nodeAt(mouseG) && cornerAt(mouseG)) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNWSE);
        if (hoverHandle || hoverOut) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            ImGui::SetTooltip(hoverOut ? "drag onto a node (or an input arrow) to connect"
                                       : hoverHandle->node->input(hoverHandle->input)
                                             ? "drag to reconnect, drop in empty space to disconnect"
                                             : "drag onto a node to connect this input");
        }
    }
    // A node's top and bottom edges are generous grab zones for its pipes: the top for its main
    // input (re-connect, or drop in empty space to disconnect), the bottom for a new pipe out of it.
    // The middle of the node stays for selecting and moving, and nodes too small on screen to
    // have room for the zones (zoomed far out) don't get them.
    struct EdgeHit { Node* node = nullptr; int input = -1; bool bottom = false; };
    auto edgeAt = [&](ImVec2 sp) -> EdgeHit {
        EdgeHit best;
        float bestD = 1e9f;
        for (auto& up : comp.nodes) {
            Node* n = up.get();
            if (!vis(n) || isAnnotation(n) || n->type == "Dot") continue;
            const ImVec2 p0 = S(pos(n)), sz = size(n);
            const float w = sz.x * g.zoom, h = sz.y * g.zoom;
            if (h < 14.0f) continue;
            if (gHorizontal && !isPrecomp(n)) {  // left to right: the left edge for the main input, the right for the output
                const float band = std::clamp(w * 0.12f, 5.0f, 12.0f), out = 8.0f, side = 4.0f;
                if (sp.y < p0.y - side || sp.y > p0.y + h + side) continue;
                if (sp.x >= p0.x - out && sp.x <= p0.x + band && n->maxInputs() > 0) {
                    int bi = -1;
                    float by = 1e9f;
                    for (int i = 0; i < n->maxInputs(); ++i) {
                        ImVec2 dir;
                        const float iy = S(inputPoint(n, i, &dir)).y;
                        if (dir.x >= 0) continue;
                        if (std::fabs(iy - sp.y) < by) { by = std::fabs(iy - sp.y); bi = i; }
                    }
                    const float d = std::fabs(sp.x - p0.x);
                    if (bi >= 0 && d < bestD) { bestD = d; best = {n, bi, false}; }
                } else if (sp.x >= p0.x + w - band && sp.x <= p0.x + w + out) {
                    const float d = std::fabs(sp.x - (p0.x + w));
                    if (d < bestD) { bestD = d; best = {n, -1, true}; }
                }
                continue;
            }
            const float band = std::clamp(h * 0.3f, 5.0f, 12.0f), out = 8.0f, side = 6.0f;
            if (sp.x < p0.x - side || sp.x > p0.x + w + side) continue;
            const float top = p0.y, bot = p0.y + h;
            if (sp.y >= top - out && sp.y <= top + band && n->maxInputs() > 0) {
                // the top-edge input nearest the mouse (the main input in the middle, extra ones to its right)
                int bi = -1;
                float bx = 1e9f;
                for (int i = 0; i < n->maxInputs(); ++i) {
                    if (n->inputLabel(i) == "mask") continue;
                    ImVec2 dir;
                    const float ix = S(inputPoint(n, i, &dir)).x;
                    if (dir.y >= 0) continue;
                    if (std::fabs(ix - sp.x) < bx) { bx = std::fabs(ix - sp.x); bi = i; }
                }
                const float d = std::fabs(sp.y - top);
                if (bi >= 0 && d < bestD) { bestD = d; best = {n, bi, false}; }
            } else if (sp.y >= bot - band && sp.y <= bot + out) {
                const float d = std::fabs(sp.y - bot);
                if (d < bestD) { bestD = d; best = {n, -1, true}; }
            }
        }
        return best;
    };
    EdgeHit hoverEdge;
    if (hovered && g.drag == GraphState::Drag::None && !hoverHandle && !hoverOut) {
        hoverEdge = edgeAt(io.MousePos);
        if (hoverEdge.node) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            Node* en = hoverEdge.node;
            if (hoverEdge.bottom) {
                dl->AddCircleFilled(outPort(en), 5.0f, theme().accent);
            } else {
                ImVec2 dir;
                const ImVec2 ip = S(inputPoint(en, hoverEdge.input, &dir));
                dl->AddCircleFilled(ImVec2(ip.x + dir.x * 4, ip.y + dir.y * 4), 5.0f, theme().accent);
            }
        }
    }
    for (auto& h : tails)  // a pipe's source end lights up under the mouse
        if (&h == hoverHandle) dl->AddCircleFilled(h.at, 5.0f, theme().accent);
    // Input pipe ends: small rings; the one under the mouse lights up.
    for (auto& h : handles) {
        bool hot = &h == hoverHandle;
        float r = hot ? 6.0f : 3.5f * std::max(0.7f, g.zoom);
        if (hot) dl->AddCircleFilled(h.at, r, theme().accent);
        else if (!h.node->input(h.input) && h.node->inputLabel(h.input) != "mask")
            dl->AddCircle(h.at, r, IM_COL32(170, 170, 170, 200), 0, 1.2f);
    }

    // ---- nodes
    // Problems (issue #11): red for a node that can't work (a type this build doesn't know, or the
    // viewer's render failed in it), amber for one the .nk import could only approximate.
    std::string renderErrNode, renderErr;
    {
        const std::string e = app.result().error;
        const size_t colon = e.find(": ");
        if (colon != std::string::npos && colon > 0 && app.node(e.substr(0, colon))) {
            renderErrNode = e.substr(0, colon);
            renderErr = e.substr(colon + 2);
        }
    }
    auto problemOf = [&](const Node* n, bool* severe) -> std::string {
        *severe = true;
        if (n->isPlaceholder()) return "unknown node type '" + n->type + "': this build can't run it, it passes its input through";
        if (n->name == renderErrNode) return renderErr;
        if (auto b = brokenBy.find(n); b != brokenBy.end())
            return "downstream of " + b->second + ", which this build can't run: this branch may render wrong or fail";
        *severe = false;
        auto it = app.importWarnings.find(n->name);
        return it != app.importWarnings.end() ? "imported from the .nk script with changes:\n" + it->second : std::string();
    };
    for (auto& up : comp.nodes) {
        Node* n = up.get();
        if (!vis(n) || isBackdrop(n)) continue;
        ImVec2 p0 = S(pos(n)), s = size(n);
        ImVec2 p1(p0.x + s.x * g.zoom, p0.y + s.y * g.zoom);
        bool sel = app.selection.count(n->name) > 0;
        ImU32 base = nodeColor(n);
        if (isNote(n)) {
            dl->AddRectFilled(p0, p1, IM_COL32(236, 222, 140, 255), 2);
            dl->AddRect(p0, p1, sel ? theme().accent : IM_COL32(120, 110, 60, 255), 2, 0, sel ? 2.0f : 1.0f);
            if (drawText) {
                float y = p0.y + 5 * g.zoom;
                for (auto& l : noteLines(n)) {
                    dl->AddText(font, fs, ImVec2(p0.x + 8 * g.zoom, y), IM_COL32(30, 30, 20, 255), l.c_str());
                    y += (ImGui::GetFontSize() + 2) * g.zoom;
                }
            }
            continue;
        }
        if (n->type == "Dot") {
            ImVec2 c((p0.x + p1.x) / 2, (p0.y + p1.y) / 2);
            dl->AddCircleFilled(c, s.x * 0.5f * g.zoom, base);
            dl->AddCircle(c, s.x * 0.5f * g.zoom, sel ? theme().accent : IM_COL32(20, 20, 20, 255), 0, sel ? 2.0f : 1.0f);
            continue;
        }
        // Header tiles: a quiet body in the theme's tile colour, the category colour as a strip
        // along the top (and the edge, faintly), a soft accent glow when selected; time nodes
        // keep their hexagon. Preferences > Colours: solid tiles (the whole tile in the colour,
        // a dark 1 px edge) and the shape (rounded, square, pill, bevelled corners).
        ImVec4 bc = ImGui::ColorConvertU32ToFloat4(base);
        const bool disabled = n->params.flag("disable", false);
        if (disabled) bc = ImVec4(0.45f, 0.45f, 0.45f, 1);
        ImVec4 tv = ImGui::ColorConvertU32ToFloat4(theme().tile);
        auto mixc = [&](float k, float a) {  // the tile tinted k toward the category colour
            return ImGui::ColorConvertFloat4ToU32(ImVec4(tv.x + (bc.x - tv.x) * k, tv.y + (bc.y - tv.y) * k, tv.z + (bc.z - tv.z) * k, a));
        };
        const bool solid = look().tiles == "solid";
        const bool outline = look().tiles == "outline";  // a plain tile, the colour only on its edge
        const std::string& shape = look().shape;
        const ImU32 strip = ImGui::ColorConvertFloat4ToU32(bc);
        const ImU32 fill = solid ? strip : outline ? theme().tile : mixc(0.12f, 1);
        const ImU32 dark = ImGui::ColorConvertFloat4ToU32(ImVec4(bc.x * 0.45f, bc.y * 0.45f, bc.z * 0.45f, 1));
        const ImU32 edge = solid ? dark : mixc(0.55f, 1);  // also the output port
        const float rad = shape == "square" ? 0.0f : shape == "pill" ? (p1.y - p0.y) * 0.5f : std::max(1.5f, 5.0f * g.zoom);
        const bool bevel = shape == "bevel";
        // the tile's outline as a path (bevel: corners cut at 45 degrees), grown by e
        auto tilePath = [&](float e, ImVec2 off = ImVec2(0, 0)) {
            const ImVec2 a(p0.x - e + off.x, p0.y - e + off.y), b(p1.x + e + off.x, p1.y + e + off.y);
            if (bevel) {
                const float c = std::min(std::max(2.0f, 6.0f * g.zoom), (b.y - a.y) * 0.3f) + e * 0.4f;
                dl->PathLineTo(ImVec2(a.x + c, a.y));
                dl->PathLineTo(ImVec2(b.x - c, a.y));
                dl->PathLineTo(ImVec2(b.x, a.y + c));
                dl->PathLineTo(ImVec2(b.x, b.y - c));
                dl->PathLineTo(ImVec2(b.x - c, b.y));
                dl->PathLineTo(ImVec2(a.x + c, b.y));
                dl->PathLineTo(ImVec2(a.x, b.y - c));
                dl->PathLineTo(ImVec2(a.x, a.y + c));
            } else
                dl->PathRect(a, b, rad > 0 ? rad + e : 0);
        };
        auto tileFill = [&](float e, ImU32 col, ImVec2 off = ImVec2(0, 0)) {
            tilePath(e, off);
            dl->PathFillConvex(col);
        };
        auto tileLine = [&](float e, ImU32 col, float th) {
            tilePath(e);
            dl->PathStroke(col, ImDrawFlags_Closed, th);
        };
        if (sel) {  // the glow
            for (int k = 6; k >= 1; --k) {
                const float e = k * 1.2f * std::max(0.7f, g.zoom);
                if (bevel) tileLine(e, themeAccent(14 + (6 - k) * 13), 1.6f);
                else dl->AddRect(ImVec2(p0.x - e, p0.y - e), ImVec2(p1.x + e, p1.y + e), themeAccent(14 + (6 - k) * 13), rad + e, 0, 1.6f);
            }
        }
        if (hexagonal(n)) {
            const float in = (p1.y - p0.y) * 0.5f;
            ImVec2 pts[6] = {ImVec2(p0.x, (p0.y + p1.y) * 0.5f), ImVec2(p0.x + in, p0.y), ImVec2(p1.x - in, p0.y),
                             ImVec2(p1.x, (p0.y + p1.y) * 0.5f), ImVec2(p1.x - in, p1.y), ImVec2(p0.x + in, p1.y)};
            dl->AddConvexPolyFilled(pts, 6, fill);
            dl->AddPolyline(pts, 6, sel ? theme().accent : solid ? dark : strip, ImDrawFlags_Closed, sel ? 2.0f : 1.5f);
        } else if (solid) {
            if (rad > 0 || bevel) tileFill(0, IM_COL32(0, 0, 0, 70), ImVec2(1, 2));  // a little shadow
            tileFill(0, fill);
            tileLine(0, sel ? theme().accent : IM_COL32(12, 12, 12, 255), sel ? 2.0f : 1.0f);
        } else if (outline) {
            tileFill(0, fill);
            if (sel) tileLine(std::max(1.5f, 2.0f * g.zoom), theme().accent, 1.5f);
            tileLine(0, strip, std::max(1.5f, 2.2f * g.zoom));
        } else if (bevel || shape == "pill") {  // no room for a strip: the colour as a thicker edge
            tileFill(0, mixc(0.2f, 1));
            tileLine(0, sel ? theme().accent : strip, sel ? 2.0f : std::max(1.5f, 2.0f * g.zoom));
        } else {
            dl->AddRectFilled(ImVec2(p0.x + 1, p0.y + 2), ImVec2(p1.x + 1, p1.y + 2), IM_COL32(0, 0, 0, 70), rad);  // a little shadow
            dl->AddRectFilled(p0, p1, fill, rad);
            const float sh = std::max(2.0f, 3.5f * g.zoom);  // the header strip (or "underline": along the bottom)
            if (look().tiles == "underline") {
                dl->AddRectFilled(ImVec2(p0.x, p1.y - sh - rad * 0.5f), p1, strip, rad, ImDrawFlags_RoundCornersBottom);
                dl->AddRectFilled(ImVec2(p0.x, p1.y - sh - rad * 0.5f - 1), ImVec2(p1.x, p1.y - sh), fill);
            } else {
                dl->AddRectFilled(p0, ImVec2(p1.x, p0.y + sh + rad * 0.5f), strip, rad, ImDrawFlags_RoundCornersTop);
                dl->AddRectFilled(ImVec2(p0.x, p0.y + sh), ImVec2(p1.x, p0.y + sh + rad * 0.5f + 1), fill);
            }
            dl->AddRect(p0, p1, sel ? theme().accent : mixc(0.3f, 1), rad, 0, sel ? 1.5f : 1.0f);
        }
        const ImU32 nameTextCol = solid ? tileTextFor(fill) : theme().tileText;
        // the category's line icon on the left, when the name leaves room for it
        if (drawText && g.zoom > 0.55f && !hexagonal(n) && stampHeight(n) <= 0 && n->type != "Viewer") {
            const float ih = 7.0f * g.zoom, nameW = font->CalcTextSizeA(fs, FLT_MAX, 0, n->name.c_str()).x;
            if ((p1.x - p0.x) - nameW >= 4 * ih + 16 * g.zoom) {
                const float cy = subtitle(n).empty() ? (p0.y + p1.y) * 0.5f + 1 * g.zoom : p0.y + 3 * g.zoom + fs * 0.5f;
                categoryIcon(dl, categoryOf(n->type), ImVec2(p0.x + 6 * g.zoom + ih, cy), ih * 0.85f,
                             solid ? (nameTextCol & 0x00FFFFFFu) | 0x99000000u : outline ? strip : mixc(0.7f, 0.9f));
            }
        }
        if (n->type == "Group")  // a container: a second frame inside
            dl->AddRect(ImVec2(p0.x + 3 * g.zoom, p0.y + 3 * g.zoom), ImVec2(p1.x - 3 * g.zoom, p1.y - 3 * g.zoom), IM_COL32(255, 255, 255, 60), rad, 0, 1.0f);
        if (disabled) dl->AddLine(p0, p1, theme().muted, 1.5f);
        {
            bool severe = false;
            const std::string problem = problemOf(n, &severe);
            if (!problem.empty()) {
                const ImU32 pc = severe ? IM_COL32(230, 60, 50, 255) : IM_COL32(235, 165, 40, 255);
                const float e = std::max(1.5f, 2.5f * g.zoom);
                if (severe) dl->AddRectFilled(p0, p1, IM_COL32(200, 40, 30, 70), rad);
                dl->AddRect(ImVec2(p0.x - e, p0.y - e), ImVec2(p1.x + e, p1.y + e), pc, rad + e, 0, std::max(1.5f, 2.0f * g.zoom));
                if (hovered && ImGui::IsMouseHoveringRect(p0, p1) && g.drag == GraphState::Drag::None)
                    ImGui::SetTooltip("%s", (n->name + ": " + problem).c_str());
            }
        }
        // postage stamp: the image, letterboxed in a dark inset at the top
        const float stampH = stampHeight(n) * g.zoom;
        const Stamp* stamp = stampH > 0 && g.zoom > 0.25f ? stampFor(app, n) : nullptr;
        if (stampH > 0) {
            const float in = 3 * g.zoom;
            ImVec2 a0(p0.x + in, p0.y + in), a1(p1.x - in, p0.y + stampH - in * 0.3f);
            dl->AddRectFilled(a0, a1, IM_COL32(12, 12, 12, 255), std::max(1.0f, rad - 1));
            if (stamp && stamp->w > 0) {
                const float aw = a1.x - a0.x, ah = a1.y - a0.y;
                const float sc = std::min(aw / stamp->w, ah / stamp->h);
                const float iw = stamp->w * sc, ih = stamp->h * sc;
                ImVec2 i0(a0.x + (aw - iw) * 0.5f, a0.y + (ah - ih) * 0.5f);
                dl->AddImage((ImTextureID)(intptr_t)stamp->tex, i0, ImVec2(i0.x + iw, i0.y + ih));
            }
        }
        // the channels it works on: red / green / blue / alpha marks along the bottom (grey: other layers)
        if (g.zoom > 0.45f) {
            std::string ck = channelKnob(n), ct;
            if (!ck.empty()) ct = channelText(n, ck);
            else if (stamp) {  // a Read: what its image holds
                bool r = false, gr = false, b = false, al = false, other = false;
                for (auto& c : stamp->channels) {
                    if (c == "R") r = true;
                    else if (c == "G") gr = true;
                    else if (c == "B") b = true;
                    else if (c == "A") al = true;
                    else other = true;
                }
                ck = "-";
                ct = std::string(r ? "R " : "") + (gr ? "G " : "") + (b ? "B " : "") + (al ? "A " : "") + (other ? "+ " : "");
                if (!ct.empty()) ct.pop_back();
            }
            if (!ck.empty()) {
                std::vector<ImU32> marks;
                auto has = [&](const char* w) { return (" " + ct + " ").find(std::string(" ") + w + " ") != std::string::npos; };
                const bool all = ct == "all", rgba = ct == "rgba" || all, rgb = ct == "rgb" || rgba;
                if (rgb || has("R")) marks.push_back(IM_COL32(230, 70, 70, 255));
                if (rgb || has("G")) marks.push_back(IM_COL32(80, 205, 90, 255));
                if (rgb || has("B")) marks.push_back(IM_COL32(80, 130, 255, 255));
                if (rgba || ct == "alpha" || has("A")) marks.push_back(IM_COL32(235, 235, 235, 255));
                if (all || has("+") || (!ct.empty() && ct != "none" && marks.empty() && ct != "rgb" && ct != "rgba"))
                    marks.push_back(IM_COL32(150, 150, 150, 255));  // other layers
                const float mw = 5.0f * g.zoom, mh = std::max(1.5f, 2.0f * g.zoom), gap = 1.5f * g.zoom;
                float x = p0.x + rad + 2 * g.zoom;
                for (ImU32 m : marks) {
                    dl->AddRectFilled(ImVec2(x, p1.y - mh - 2 * g.zoom), ImVec2(x + mw, p1.y - 2 * g.zoom), m);
                    x += mw + gap;
                }
            }
        }
        if (drawText) {
            ImVec2 ts = font->CalcTextSizeA(fs, FLT_MAX, 0, n->name.c_str());
            const float ty0 = p0.y + stampH;  // the text area: under the stamp
            float cy = subtitle(n).empty() ? (ty0 + p1.y - ts.y) / 2 : ty0 + 3 * g.zoom;
            const ImU32 nameCol = disabled && !solid ? theme().muted : nameTextCol;
            dl->AddText(font, fs, ImVec2((p0.x + p1.x - ts.x) / 2, cy), nameCol, n->name.c_str());
            std::string subAll = subtitle(n);
            float ly = cy + fs + 1;
            for (size_t a = 0; !subAll.empty() && a <= subAll.size();) {
                size_t b = subAll.find('\n', a);
                if (b == std::string::npos) b = subAll.size();
                std::string sub = subAll.substr(a, b - a);
                a = b + 1;
                float sfs = fs * 0.82f;
                ImVec2 ss = font->CalcTextSizeA(sfs, FLT_MAX, 0, sub.c_str());
                float maxW = p1.x - p0.x - 6;
                if (ss.x > maxW) {
                    while (sub.size() > 4 && font->CalcTextSizeA(sfs, FLT_MAX, 0, (sub + "...").c_str()).x > maxW) sub.pop_back();
                    sub += "...";
                    ss = font->CalcTextSizeA(sfs, FLT_MAX, 0, sub.c_str());
                }
                dl->AddText(font, sfs, ImVec2((p0.x + p1.x - ss.x) / 2, ly), solid ? (nameTextCol & 0x00FFFFFFu) | 0xB0000000u : theme().muted,
                            sub.c_str());
                ly += sfs + 1 * g.zoom;
            }
        }
        // Output port (a Viewer has none: it's where pipes end).
        if (n->type != "Viewer") {
            ImVec2 o = outPort(n);
            bool hot = n == hoverOut || (g.drag == GraphState::Drag::FromOutput && g.dragNode == n->name);
            const float t = (hot ? 6.5f : 4.5f) * std::max(0.6f, g.zoom);
            const ImU32 oc = hot ? theme().accent : edge;
            if (outputDir(n).x > 0) {  // left to right: a notch pointing right off the right edge
                const float lx = p1.x + 1.5f * g.zoom, cy = (p0.y + p1.y) * 0.5f;
                dl->AddTriangleFilled(ImVec2(lx, cy + t), ImVec2(lx, cy - t), ImVec2(lx + t * 1.1f, cy), oc);
            } else {
                const float top = p1.y + 1.5f * g.zoom;
                dl->AddTriangleFilled(ImVec2(o.x - t, top), ImVec2(o.x + t, top), ImVec2(o.x, top + t * 1.1f), oc);
            }
        }
        // The viewed marker (the active viewer's A pipe comes from here); left to right, under the
        // node (its right edge has the output).
        if (app.viewed == n->name) {
            if (gHorizontal) {
                const float ty = p1.y + 4 * g.zoom;
                dl->AddRectFilled(ImVec2(p0.x, ty), ImVec2(p1.x, ty + 4 * g.zoom), theme().accent, 1);
            } else {
                const float tx = p1.x + 4 * g.zoom;
                dl->AddRectFilled(ImVec2(tx, p0.y), ImVec2(tx + 5 * g.zoom, p1.y), theme().accent, 1);
            }
        }
        // Its own render time in the last viewer render (Preferences: render times on nodes).
        if (auto it = nodeMs.find(n->name); it != nodeMs.end() && drawText) {
            char tb[32];
            std::snprintf(tb, sizeof tb, it->second >= 100 ? "%.0f ms" : "%.1f ms", it->second);
            const float tfs = fs * 0.78f;
            const ImVec2 ts = font->CalcTextSizeA(tfs, FLT_MAX, 0, tb);
            const ImU32 tc = it->second >= 200 ? IM_COL32(240, 90, 70, 255) : it->second >= 50 ? IM_COL32(240, 170, 60, 255) : IM_COL32(150, 200, 150, 235);
            const ImVec2 t0(p1.x - ts.x - 2, p0.y - ts.y - 3 * g.zoom);
            dl->AddRectFilled(ImVec2(t0.x - 3, t0.y - 1), ImVec2(t0.x + ts.x + 3, t0.y + ts.y + 1), IM_COL32(20, 20, 22, 210), 3.0f);
            dl->AddText(font, tfs, t0, tc, tb);
        }
        // Animated (keyframes, shape keys, baked tracks or transforms): a little curve-and-key badge
        // on the node's top-left corner.
        if (!isAnnotation(n) && n->type != "Dot" && nodeAnimated(app, n)) {
            const float b = std::max(11.0f, 14.0f * g.zoom);
            const ImVec2 c0(p0.x - b * 0.45f, p0.y - b * 0.45f), c1(c0.x + b, c0.y + b);
            dl->AddRectFilled(c0, c1, IM_COL32(28, 28, 30, 235), 3.0f);
            dl->AddRect(c0, c1, themeAccent(230), 3.0f, 0, 1.0f);
            // an S-curve through two keys
            const float x0 = c0.x + b * 0.18f, x1 = c1.x - b * 0.18f, y0 = c1.y - b * 0.22f, y1 = c0.y + b * 0.22f;
            dl->AddBezierCubic(ImVec2(x0, y0), ImVec2(x0 + (x1 - x0) * 0.55f, y0), ImVec2(x1 - (x1 - x0) * 0.55f, y1), ImVec2(x1, y1),
                               theme().accent, std::max(1.0f, b * 0.1f));
            const float k = b * 0.13f;
            for (ImVec2 q : {ImVec2(x0, y0), ImVec2(x1, y1)})
                dl->AddQuadFilled(ImVec2(q.x, q.y - k), ImVec2(q.x + k, q.y), ImVec2(q.x, q.y + k), ImVec2(q.x - k, q.y), IM_COL32(255, 220, 140, 255));
            if (ImGui::IsMouseHoveringRect(c0, c1) && hovered) ImGui::SetTooltip("animated: this node has keyframes");
        }
    }

    // ---- interaction
    const bool popupOpen = ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId);
    // Ctrl over a pipe: where a Dot would go (Ctrl+drag makes it, as is standard)
    ImVec2 dotAt;
    const Pipe* dotPipe = hovered && io.KeyCtrl && !io.KeyShift && g.drag == GraphState::Drag::None && !nodeAt(mouseG)
                              ? pipeAt(io.MousePos, 8.0f, nullptr, &dotAt)
                              : nullptr;
    if (dotPipe) {
        const float r = 5.5f;
        dl->AddQuadFilled(ImVec2(dotAt.x, dotAt.y - r), ImVec2(dotAt.x + r, dotAt.y), ImVec2(dotAt.x, dotAt.y + r),
                          ImVec2(dotAt.x - r, dotAt.y), theme().accent);
        ImGui::SetTooltip("Ctrl+drag: a Dot in this pipe");
    }
    if (hovered && io.MouseWheel != 0 && !popupOpen) {
        ImVec2 before = mouseG;
        g.zoom = std::clamp(g.zoom * std::pow(1.12f, io.MouseWheel), kGraphMinZoom, 3.0f);
        ImVec2 after = G(io.MousePos);
        g.pan.x += before.x - after.x;
        g.pan.y += before.y - after.y;
    }

    if (hovered && !popupOpen && g.drag == GraphState::Drag::None) {
        Node* bdButton = nullptr;  // a backdrop's minimise / open button under the mouse
        for (auto& up : comp.nodes)
            if (vis(up.get()) && isBackdrop(up.get())) {
                const ImVec2 p = pos(up.get()), s = size(up.get());
                if (mouseG.x >= p.x + s.x - 20 && mouseG.x <= p.x + s.x - 4 && mouseG.y >= p.y + 4 && mouseG.y <= p.y + 20) bdButton = up.get();
            }
        Node* altHit = io.KeyAlt && !io.KeyCtrl && ImGui::IsMouseClicked(ImGuiMouseButton_Left) ? nodeAt(mouseG) : nullptr;
        if (altHit && isAnnotation(altHit)) altHit = nullptr;
        if (bdButton && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            graphToggleBackdrop(app, bdButton);
        } else if (altHit) {  // Alt+drag a node: copies of the selection, dragged off the originals
            if (!app.selection.count(altHit->name)) app.selection = {altHit->name};
            g.dragStartScreen = io.MousePos;
            g.drag = GraphState::Drag::Move;
            g.ctrlMadeDot = false;
            g.shake = GraphState::Shake();
            g.shake.done = true;  // (no shaking the fresh copies out of anything)
            g.moved = true;       // graphDuplicate takes the undo step
            g.moveOrig.clear();
            graphDuplicate(app, false, &g);
        } else if (io.KeyAlt && !io.KeyCtrl && app.altDragCuts && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            g.drag = GraphState::Drag::Cut;  // Alt+drag across pipes: cut them
            g.cutStart = io.MousePos;
            g.cutPath = {mouseG};
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Middle) && (app.middleDragZooms || io.KeyAlt)) {
            g.drag = GraphState::Drag::Zoom;  // (tablets: a pen has no wheel, issue #23)
            g.zoomAnchor = io.MousePos;
            g.comboZoom = false;
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Middle) || (io.KeyAlt && ImGui::IsMouseClicked(ImGuiMouseButton_Left))) {
            g.drag = GraphState::Drag::Pan;
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            g.dragStartScreen = io.MousePos;
            g.moved = false;
            // 1) ports: an input pipe end, or an output port (also a node's bottom edge)
            Node* exact = nodeAt(mouseG);
            Node* hit = exact ? exact : nearTiny;  // (zoomed far out: a node just next to the mouse)
            Node* corner = hit ? nullptr : cornerAt(mouseG);
            // Ctrl+click near a node's output: its layers. Checked before the Ctrl+click Dot, with a
            // wider reach than the port, since the pipes leaving the port are right there (#166).
            Node* layerOut = nullptr;
            if (io.KeyCtrl && !io.KeyShift) {
                if (hoverOut) layerOut = hoverOut;
                else if (!exact || exact->type == "Dot" || isAnnotation(exact) ||
                         (gHorizontal ? mouseG.x > pos(exact).x + size(exact).x - 8 : mouseG.y > pos(exact).y + size(exact).y - 8)) {
                    float bestD = std::max(grabR * 2.0f, 16.0f);
                    for (auto& up : comp.nodes) {
                        if (up->type == "Dot" || up->type == "Viewer" || !vis(up.get()) || isAnnotation(up.get())) continue;
                        const ImVec2 o = outPort(up.get());
                        const float d = std::hypot(o.x - io.MousePos.x, o.y - io.MousePos.y);
                        if (d < bestD) { bestD = d; layerOut = up.get(); }
                    }
                }
            }
            if (layerOut) {
                g.layerPick = layerOut->name;
                ImGui::OpenPopup("layer_pick");
            } else if (dotPipe && !hit) {  // a Dot into the pipe, then carry it
                std::string name;
                for (int k = 1;; ++k)
                    if (!app.node(name = "Dot" + std::to_string(k))) break;
                const std::string srcName = dotPipe->src->name, dstName = dotPipe->dst->name, level = g.level;
                const int input = dotPipe->input;
                const ImVec2 gp(mouseG.x - kDot / 2, mouseG.y - kDot / 2);
                app.checkpoint();
                app.edit([name, srcName, dstName, input, gp, level](Comp& c) {
                    Node* src = c.find(srcName);
                    Node* dst = c.find(dstName);
                    if (!src || !dst) return;
                    Node* d = c.addNode("Dot", name, json::object(), {{"x", std::round(gp.x)}, {"y", std::round(gp.y)}});
                    d->group = level;
                    c.setInput(d, 0, src);
                    c.setInput(dst, input, d);
                });
                app.selection = {name};
                g.drag = GraphState::Drag::Move;
                g.moved = true;  // the checkpoint is taken
                g.ctrlMadeDot = true;  // (still holding the Ctrl that made it: it snaps all the same)
                g.moveOrig.clear();
                g.moveOrig[name] = gp;
            } else if (corner) {
                g.drag = GraphState::Drag::Resize;
                g.dragNode = corner->name;
                g.resizeOrig = size(corner);
                app.checkpoint();
            } else if (hoverHandle && !hit) {
                g.drag = GraphState::Drag::FromInput;
                g.dragNode = hoverHandle->node->name;
                g.dragInput = hoverHandle->input;
            } else if (io.KeyCtrl && !io.KeyShift && hoverOut) {
                // Ctrl+click an output port: its layers, to view one or take it out as RGBA
                g.layerPick = hoverOut->name;
                ImGui::OpenPopup("layer_pick");
            } else if (EdgeHit e = edgeAt(io.MousePos); e.node && !(e.bottom && e.node == hoverOut) && !io.KeyCtrl && !io.KeyShift &&
                                                         !ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                g.drag = e.bottom ? GraphState::Drag::FromOutput : GraphState::Drag::FromInput;
                g.dragNode = e.node->name;
                g.dragInput = e.bottom ? 0 : e.input;
                g.edgeNode = e.node->name;
                g.edgeArmed = true;
            } else if (hoverOut || (exact && exact->type != "Dot" && exact->type != "Viewer" && !isAnnotation(exact) &&
                                    (gHorizontal ? mouseG.x > pos(exact).x + size(exact).x - 4 : mouseG.y > pos(exact).y + size(exact).y - 4))) {
                g.drag = GraphState::Drag::FromOutput;
                g.dragNode = hoverOut ? hoverOut->name : exact->name;
            } else if (hit) {
                g.lastClicked = hit->name;
                // Clicked nodes go to the end of the selection order.
                g.selOrder.erase(std::remove(g.selOrder.begin(), g.selOrder.end(), hit->name), g.selOrder.end());
                // 3) select / move
                if (io.KeyCtrl) {
                    if (!app.selection.erase(hit->name)) app.selection.insert(hit->name);
                } else if (io.KeyShift) {
                    app.selection.insert(hit->name);
                } else if (!app.selection.count(hit->name)) {
                    app.selection = {hit->name};
                    g.selOrder.clear();
                }
                if (app.selection.count(hit->name)) g.selOrder.push_back(hit->name);
                g.drag = GraphState::Drag::Move;
                g.ctrlMadeDot = false;
                g.shake = GraphState::Shake();
                g.moveOrig.clear();
                for (auto& s : app.selection)
                    if (Node* m = app.node(s)) {
                        g.moveOrig[s] = pos(m);
                        if (isBackdrop(m) && m->ui.value("collapsed", false)) {  // collapsed: its (hidden) nodes
                            for (auto& mm : m->ui.value("members", json::array()))
                                if (Node* o = mm.is_string() ? app.node(mm.get<std::string>()) : nullptr) g.moveOrig[o->name] = pos(o);
                        } else if (isBackdrop(m)) {  // a backdrop takes the nodes on it along
                            ImVec2 bp = pos(m), bs = size(m);
                            for (auto& o : comp.nodes)
                                if (o.get() != m && vis(o.get())) {
                                    ImVec2 op = pos(o.get()), os = size(o.get());
                                    if (op.x >= bp.x && op.y >= bp.y && op.x + os.x <= bp.x + bs.x && op.y + os.y <= bp.y + bs.y)
                                        g.moveOrig[o->name] = op;
                                }
                        }
                    }
                if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                    if (isBackdrop(hit) && hit->ui.value("collapsed", false)) {
                        graphToggleBackdrop(app, hit);
                        g.drag = GraphState::Drag::None;
                    } else if (hit->type == "Backdrop") {  // its title bar: the title, size and colour
                        g.styleBackdrop = hit->name;
                        g.openBackdropStyle = true;
                        g.drag = GraphState::Drag::None;
                    } else if (hit->type == "Group" && io.KeyCtrl) graphEnter(app, ui);
                    else app.openPanel(hit->name);
                }
            } else if (Node* bd = ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) ? openBackdropAt(mouseG) : nullptr) {
                graphToggleBackdrop(app, bd);  // double-click a backdrop's body: collapse it
            } else {
                // 4) marquee
                if (!io.KeyShift && !io.KeyCtrl) app.selection.clear();
                g.drag = GraphState::Drag::Marquee;
            }
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Right) && io.KeyCtrl && !nodeAt(mouseG) &&
                   pipeAt(io.MousePos, 8.0f, nullptr, nullptr)) {
            // Ctrl+right-click a pipe: disconnect it
            const Pipe* pp = pipeAt(io.MousePos, 8.0f, nullptr, nullptr);
            const std::string dst = pp->dst->name, srcN = pp->src->name;
            const int in = pp->input;
            app.checkpoint(pp->dst->type == "Viewer");
            app.edit([dst, in](Comp& c) {
                if (Node* d = c.find(dst)) c.setInput(d, in, nullptr);
            });
            app.message("disconnected " + srcN + " -> " + dst);
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            Node* hit = nodeAt(mouseG);
            if (hit && !app.selection.count(hit->name)) app.selection = {hit->name};
            g.createAt = mouseG;
            ImGui::OpenPopup("graph_ctx");
        }
    }

    // Dragging nodes, a pipe or a selection box to the edge of the graph scrolls the graph that way (#109).
    g.autoPanning = false;
    if ((g.drag == GraphState::Drag::Move && g.moved) || g.drag == GraphState::Drag::Marquee ||
        ((g.drag == GraphState::Drag::FromInput || g.drag == GraphState::Drag::FromOutput) && !g.edgeArmed)) {
        const float zone = 30.0f;
        auto push = [&](float m, float lo, float hi) {  // -1..1: how far into (or past) the edge zone
            if (m < lo + zone) return -std::min(1.0f, (lo + zone - m) / zone);
            if (m > hi - zone) return std::min(1.0f, (m - (hi - zone)) / zone);
            return 0.0f;
        };
        const float vx = push(io.MousePos.x, o.x, o.x + sz.x), vy = push(io.MousePos.y, o.y, o.y + sz.y);
        if (vx != 0 || vy != 0) {
            g.autoPanning = true;
            const float step = 900.0f * std::min(io.DeltaTime, 0.05f);  // screen px a frame at full push
            const ImVec2 ds(vx * step, vy * step);
            g.pan.x += ds.x / g.zoom;
            g.pan.y += ds.y / g.zoom;
            if (g.drag == GraphState::Drag::Move || g.drag == GraphState::Drag::Marquee) {
                g.dragStartScreen.x -= ds.x;  // (the drag measures from its start: keep that on the same graph spot)
                g.dragStartScreen.y -= ds.y;
            }
            mouseG = G(io.MousePos);
        }
    }

    switch (g.drag) {
        case GraphState::Drag::Cut: {
            // the cutting stroke (the path the mouse takes, freehand), and the pipes it crosses lit
            // up; let go to cut them all, one undo step
            auto crosses = [](ImVec2 p, ImVec2 q, ImVec2 a, ImVec2 b) {
                auto side = [](ImVec2 o, ImVec2 u, ImVec2 v) { return (u.x - o.x) * (v.y - o.y) - (u.y - o.y) * (v.x - o.x); };
                const float d1 = side(p, q, a), d2 = side(p, q, b), d3 = side(a, b, p), d4 = side(a, b, q);
                return ((d1 > 0) != (d2 > 0)) && ((d3 > 0) != (d4 > 0));
            };
            if (g.cutPath.empty()) g.cutPath.push_back(mouseG);
            {  // a new point once the mouse has gone a few pixels on
                const ImVec2 last = S(g.cutPath.back());
                if (std::hypot(io.MousePos.x - last.x, io.MousePos.y - last.y) >= 3.0f) g.cutPath.push_back(mouseG);
            }
            std::vector<ImVec2> stroke;
            for (const ImVec2& gp : g.cutPath) stroke.push_back(S(gp));
            stroke.push_back(io.MousePos);
            std::vector<const Pipe*> cut;
            for (auto& pp : pipes) {
                bool hit = false;
                for (size_t k = 0; k + 1 < pp.pts.size() && !hit; ++k)
                    for (size_t m = 0; m + 1 < stroke.size() && !hit; ++m) hit = crosses(stroke[m], stroke[m + 1], pp.pts[k], pp.pts[k + 1]);
                if (hit) cut.push_back(&pp);
            }
            const ImU32 red = IM_COL32(235, 80, 70, 255);
            for (const Pipe* pp : cut) dl->AddPolyline(pp->pts.data(), (int)pp->pts.size(), red, 0, 3.0f);
            {  // dashed, the dashes running on round the stroke's bends
                float phase = 0;
                for (size_t m = 0; m + 1 < stroke.size(); ++m) {
                    const ImVec2 p = stroke[m], q = stroke[m + 1];
                    const float len = std::hypot(q.x - p.x, q.y - p.y);
                    if (len < 1e-3f) continue;
                    const ImVec2 d((q.x - p.x) / len, (q.y - p.y) / len);
                    for (float t = -phase; t < len; t += 10) {
                        const float t0 = std::max(0.0f, t), t1 = std::min(len, t + 6);
                        if (t1 > t0) dl->AddLine(ImVec2(p.x + d.x * t0, p.y + d.y * t0), ImVec2(p.x + d.x * t1, p.y + d.y * t1), red, 2.0f);
                    }
                    phase = std::fmod(phase + len, 10.0f);
                }
            }
            ImGui::SetMouseCursor(ImGuiMouseCursor_NotAllowed);
            if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                g.drag = GraphState::Drag::None;
                if (!cut.empty()) {
                    std::vector<std::pair<std::string, int>> ends;
                    bool viewerPipe = false;
                    for (const Pipe* pp : cut) {
                        ends.push_back({pp->dst->name, pp->input});
                        viewerPipe = viewerPipe || pp->dst->type == "Viewer";
                    }
                    app.checkpoint(viewerPipe);
                    app.edit([ends](Comp& c) {
                        for (auto& [dst, in] : ends)
                            if (Node* d = c.find(dst)) c.setInput(d, in, nullptr);
                    });
                    app.message(ends.size() == 1 ? "cut 1 pipe" : "cut " + std::to_string(ends.size()) + " pipes");
                }
            }
            break;
        }
        case GraphState::Drag::Zoom: {
            // right / up zooms in, left / down out, about where the drag started
            const ImVec2 before = G(g.zoomAnchor);
            g.zoom = std::clamp(g.zoom * std::pow(1.006f, io.MouseDelta.x - io.MouseDelta.y), kGraphMinZoom, 3.0f);
            const ImVec2 after = G(g.zoomAnchor);
            g.pan.x += before.x - after.x;
            g.pan.y += before.y - after.y;
            if (!ImGui::IsMouseDown(ImGuiMouseButton_Middle)) g.drag = GraphState::Drag::None;
            else if (g.comboZoom && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) g.drag = GraphState::Drag::Pan;  // pen lifted: panning again
            break;
        }
        case GraphState::Drag::Pan:
            // middle + left held together (a tablet pen's side button, then the tip down) zooms (#104)
            if (ImGui::IsMouseDown(ImGuiMouseButton_Middle) && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                g.drag = GraphState::Drag::Zoom;
                g.zoomAnchor = io.MousePos;
                g.comboZoom = true;
                break;
            }
            g.pan.x -= io.MouseDelta.x / g.zoom;
            g.pan.y -= io.MouseDelta.y / g.zoom;
            if (!ImGui::IsMouseDown(ImGuiMouseButton_Middle) && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) g.drag = GraphState::Drag::None;
            break;
        case GraphState::Drag::Move: {
            ImVec2 d((io.MousePos.x - g.dragStartScreen.x) / g.zoom, (io.MousePos.y - g.dragStartScreen.y) / g.zoom);
            if (!g.moved && (std::fabs(d.x) > 2 || std::fabs(d.y) > 2)) {
                g.moved = true;
                app.checkpoint();
            }
            // Snapping (the classic): the node under the cursor lines up with a node nearby - its centre
            // under / over another's (x), or level with one (y) - when it comes within a few pixels;
            // drag on past and it lets go. Connected nodes first. Ctrl held: no snapping (except the
            // Ctrl still held from making a Dot with Ctrl+drag: let go and press it again to place it freely).
            // A Dot's centre is its port, so it snaps under / level with the ports it's piped to: square corners.
            g.snapX = g.snapY = std::numeric_limits<float>::quiet_NaN();
            if (!io.KeyCtrl) g.ctrlMadeDot = false;
            const float snapPx = app.graphSnapPx;
            if (g.moved && (!io.KeyCtrl || g.ctrlMadeDot) && snapPx > 0) {
                Node* lead = nullptr;
                const ImVec2 start = G(g.dragStartScreen);
                for (auto& [name, p] : g.moveOrig)
                    if (Node* m = app.node(name); m && !isAnnotation(m)) {
                        const ImVec2 sz = size(m);
                        if (start.x >= p.x && start.y >= p.y && start.x <= p.x + sz.x && start.y <= p.y + sz.y) lead = m;
                        if (!lead && g.moveOrig.size() == 1) lead = m;
                    }
                if (lead) {
                    const ImVec2 o = g.moveOrig[lead->name], ls = size(lead);
                    const float cx = o.x + d.x + ls.x / 2, cy = o.y + d.y + ls.y / 2;
                    // Targets for the lead's centre: (1) along its pipes, where the pipe comes out
                    // dead straight (its output under / level with the input it feeds, its input
                    // under / level with the output feeding it); (2) any node nearby, centre to centre.
                    struct Target { bool xAxis; float v, guideFrom; bool linked; };
                    std::vector<Target> targets;
                    const ImVec2 lp = pos(lead), lc0(lp.x + ls.x / 2, lp.y + ls.y / 2);
                    const ImVec2 lo = outputPoint(lead);
                    const ImVec2 oOff(lo.x - lc0.x, lo.y - lc0.y);  // the lead's output, from its centre
                    std::set<const Node*> linked;
                    const int nin = std::max(lead->maxInputs(), (int)lead->inputs.size());
                    for (int i = 0; i < nin; ++i) {
                        Node* in = lead->input(i);
                        if (!in || !vis(in) || g.moveOrig.count(in->name)) continue;
                        linked.insert(in);
                        ImVec2 dir;
                        const ImVec2 ip = inputPoint(lead, i, &dir), op = outputPoint(in);
                        if (dir.y != 0) targets.push_back({true, op.x - (ip.x - lc0.x), op.y, true});
                        else targets.push_back({false, op.y - (ip.y - lc0.y), op.x, true});
                    }
                    for (auto& kv : lead->knobInputs)
                        if (kv.second) linked.insert(kv.second);
                    for (Node* out : comp.outputsOf(lead)) {
                        if (!vis(out) || g.moveOrig.count(out->name)) continue;
                        linked.insert(out);
                        const int on = std::max(out->maxInputs(), (int)out->inputs.size());
                        for (int i = 0; i < on; ++i) {
                            if (out->input(i) != lead) continue;
                            ImVec2 dir;
                            const ImVec2 ip = inputPoint(out, i, &dir);
                            if (dir.y != 0) targets.push_back({true, ip.x - oOff.x, ip.y, true});
                            else targets.push_back({false, ip.y - oOff.y, ip.x, true});
                        }
                    }
                    for (auto& up : comp.nodes) {
                        const Node* c2 = up.get();
                        if (!vis(c2) || isAnnotation(c2) || g.moveOrig.count(c2->name)) continue;
                        const ImVec2 cp = pos(c2), cs = size(c2);
                        const float ox = cp.x + cs.x / 2, oy = cp.y + cs.y / 2;
                        const bool isLinked = linked.count(c2) > 0;
                        if (!isLinked && (std::fabs(ox - cx) > 600 || std::fabs(oy - cy) > 600)) continue;  // others: only nearby
                        targets.push_back({true, ox, oy, isLinked});
                        targets.push_back({false, oy, ox, isLinked});
                    }
                    // the closest within reach on each axis; pipes and linked nodes reach further
                    float bestX = 1e9f, bestY = 1e9f, sx = 0, sy = 0;
                    for (const Target& t : targets) {
                        const float thr = (t.linked ? snapPx : snapPx * 0.625f) / g.zoom;
                        const float dd = t.v - (t.xAxis ? cx : cy);
                        const float score = std::fabs(dd) - (t.linked ? snapPx * 0.375f / g.zoom : 0.0f);  // linked wins a near-tie
                        if (std::fabs(dd) >= thr) continue;
                        if (t.xAxis && score < bestX) {
                            bestX = score;
                            sx = dd;
                            g.snapX = t.v;
                            g.snapXTo = t.guideFrom;
                        } else if (!t.xAxis && score < bestY) {
                            bestY = score;
                            sy = dd;
                            g.snapY = t.v;
                            g.snapYTo = t.guideFrom;
                        }
                    }
                    d.x += sx;
                    d.y += sy;
                    // the guides
                    const ImVec2 lc(cx + sx, cy + sy);
                    if (!std::isnan(g.snapX)) {
                        const ImVec2 a = S(ImVec2(g.snapX, std::min(lc.y, g.snapXTo))), b = S(ImVec2(g.snapX, std::max(lc.y, g.snapXTo)));
                        dl->AddLine(a, b, themeAccent(150), 1.0f);
                    }
                    if (!std::isnan(g.snapY)) {
                        const ImVec2 a = S(ImVec2(std::min(lc.x, g.snapYTo), g.snapY)), b = S(ImVec2(std::max(lc.x, g.snapYTo), g.snapY));
                        dl->AddLine(a, b, themeAccent(150), 1.0f);
                    }
                }
            }
            if (g.moved)
                for (auto& [name, p] : g.moveOrig)
                    if (Node* m = app.node(name)) setPos(m, ImVec2(p.x + d.x, p.y + d.y));
            // shaken (4+ quick back-and-forths): the nodes come out of their pipes, the chain closes up
            if (g.moved && !g.shake.done && graphShake(g.shake, io.MouseDelta, ImGui::GetTime())) {
                g.shake.done = true;
                std::set<std::string> names;
                for (auto& [name, p] : g.moveOrig)
                    if (Node* m = app.node(name); m && !isAnnotation(m)) names.insert(name);
                if (!names.empty()) {
                    app.edit([&app, names](Comp& c) { app.message(extractNodes(c, names)); });
                }
            }
            // One unconnected node (or Dot) over a pipe: it drops into it, as is standard
            const Pipe* into = nullptr;
            Node* mover = g.moveOrig.size() == 1 ? app.node(g.moveOrig.begin()->first) : nullptr;
            if (g.moved && mover && !isAnnotation(mover) && mover->type != "Group" && mover->maxInputs() > 0) {
                bool free = comp.outputsOf(mover).empty();
                for (Node* in : mover->inputs)
                    if (in) free = false;
                if (free) {
                    ImVec2 c0 = S(pos(mover)), sz2 = size(mover);
                    ImVec2 centre(c0.x + sz2.x * g.zoom * 0.5f, c0.y + sz2.y * g.zoom * 0.5f);
                    ImVec2 at;
                    into = pipeAt(centre, std::max(10.0f, sz2.y * g.zoom * 0.6f), mover, &at);
                    if (into) {
                        dl->AddPolyline(into->pts.data(), (int)into->pts.size(), theme().accent, 0, 3.0f);
                        ImGui::SetTooltip("drop into %s -> %s", into->src->name.c_str(), into->dst->name.c_str());
                    }
                }
            }
            if (!ImGui::IsMouseDown(ImGuiMouseButton_Left) && into) {
                const std::string node = mover->name, srcName = into->src->name, dstName = into->dst->name;
                const int input = into->input;
                app.edit([node, srcName, dstName, input](Comp& c) {
                    Node* m = c.find(node);
                    Node* src = c.find(srcName);
                    Node* dst = c.find(dstName);
                    if (!m || !src || !dst) return;
                    c.setInput(m, 0, src);   // the node's main input from the pipe's source
                    c.setInput(dst, input, m);  // and it feeds where the pipe went
                });
                app.message("inserted " + node + " between " + srcName + " and " + dstName);
            }
            if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                if (!g.moved && !io.KeyShift && !io.KeyCtrl) {
                    if (Node* hit = nodeAt(mouseG)) app.selection = {hit->name};
                }
                // Dropped part-way onto a backdrop (its centre on it): the backdrop grows round it.
                // Shift+Ctrl held: no growing (to take nodes off a backdrop).
                if (g.moved && !into && !(io.KeyShift && io.KeyCtrl)) {
                    for (auto& [name, p0] : g.moveOrig) {
                        Node* m = app.node(name);
                        if (!m || isAnnotation(m) || !vis(m)) continue;
                        const ImVec2 mp = pos(m), ms = size(m), mc(mp.x + ms.x / 2, mp.y + ms.y / 2);
                        for (auto& up : comp.nodes) {
                            Node* b = up.get();
                            if (b->type != "Backdrop" || !vis(b) || g.moveOrig.count(b->name) || b->ui.value("collapsed", false)) continue;
                            const ImVec2 bp = pos(b), bs = size(b);
                            if (mc.x < bp.x || mc.y < bp.y + bdTitle || mc.x > bp.x + bs.x || mc.y > bp.y + bs.y) continue;
                            const float pad = 12;
                            const float x0 = std::min(bp.x, mp.x - pad), y0 = std::min(bp.y, mp.y - pad - bdTitle);
                            const float x1 = std::max(bp.x + bs.x, mp.x + ms.x + pad), y1 = std::max(bp.y + bs.y, mp.y + ms.y + pad);
                            if (x0 == bp.x && y0 == bp.y && x1 == bp.x + bs.x && y1 == bp.y + bs.y) continue;
                            setPos(b, ImVec2(x0, y0));
                            b->ui["w"] = std::round(x1 - x0);
                            b->ui["h"] = std::round(y1 - y0);
                        }
                    }
                }
                g.drag = GraphState::Drag::None;
            }
            break;
        }
        case GraphState::Drag::Resize: {
            Node* n = app.node(g.dragNode);
            if (n) {
                ImVec2 d((io.MousePos.x - g.dragStartScreen.x) / g.zoom, (io.MousePos.y - g.dragStartScreen.y) / g.zoom);
                n->ui["w"] = std::round(std::max(60.0f, g.resizeOrig.x + d.x));
                n->ui["h"] = std::round(std::max(40.0f, g.resizeOrig.y + d.y));
            }
            if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) g.drag = GraphState::Drag::None;
            break;
        }
        case GraphState::Drag::Marquee: {
            ImVec2 a = g.dragStartScreen, b = io.MousePos;
            ImVec2 lo(std::min(a.x, b.x), std::min(a.y, b.y)), hi(std::max(a.x, b.x), std::max(a.y, b.y));
            dl->AddRectFilled(lo, hi, themeAccent(30));
            dl->AddRect(lo, hi, themeAccent(160));
            if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                ImVec2 glo = G(lo), ghi = G(hi);
                for (auto& n : comp.nodes) {
                    if (!vis(n.get())) continue;
                    ImVec2 p = pos(n.get()), s = size(n.get());
                    bool touch = p.x + s.x >= glo.x && p.x <= ghi.x && p.y + s.y >= glo.y && p.y <= ghi.y;
                    bool inside = p.x >= glo.x && p.x + s.x <= ghi.x && p.y >= glo.y && p.y + s.y <= ghi.y;
                    if (isBackdrop(n.get()) ? inside : touch) app.selection.insert(n->name);
                }
                g.drag = GraphState::Drag::None;
            }
            break;
        }
        case GraphState::Drag::FromInput:
        case GraphState::Drag::FromOutput: {
            Node* n = app.node(g.dragNode);
            if (!n) { g.drag = GraphState::Drag::None; break; }
            if (g.edgeArmed) {
                const float moved = std::hypot(io.MousePos.x - g.dragStartScreen.x, io.MousePos.y - g.dragStartScreen.y);
                if (moved > 6.0f) {
                    g.edgeArmed = false;  // a real pipe drag now
                } else if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                    // released where it was pressed: a plain click on the node, as in its middle
                    g.edgeArmed = false;
                    g.drag = GraphState::Drag::None;
                    if (Node* c = app.node(g.edgeNode)) {
                        g.lastClicked = c->name;
                        if (!app.selection.count(c->name)) {
                            app.selection = {c->name};
                            g.selOrder = {c->name};
                        }
                    }
                    break;
                } else {
                    break;  // not far enough yet to show a pipe
                }
            }
            ImVec2 from;
            if (g.drag == GraphState::Drag::FromInput) {
                ImVec2 dir;
                from = S(inputPoint(n, g.dragInput, &dir));
                dl->AddLine(io.MousePos, from, theme().accent, 2);
                arrow(from, io.MousePos, theme().accent);
            } else {
                from = S(outputPoint(n));
                dl->AddLine(from, io.MousePos, theme().accent, 2);
                arrow(io.MousePos, from, theme().accent);
            }
            Node* target = nodeAt(mouseG);
            int snapInput = -1;  // dragging out of an output: a specific input arrow under the mouse
            if (g.drag == GraphState::Drag::FromOutput) {
                float bestD = 20.0f;
                for (auto& h : handles) {
                    if (h.node == n) continue;
                    float d = std::hypot(h.at.x - io.MousePos.x, h.at.y - io.MousePos.y);
                    if (d < bestD) { bestD = d; target = h.node; snapInput = h.input; }
                }
                if (snapInput >= 0)
                    for (auto& h : handles)
                        if (h.node == target && h.input == snapInput) dl->AddCircleFilled(h.at, 7, theme().accent);
            } else if (!target) {
                // dragging an input end: dropping on a node's output port counts as the node
                target = outPortAt(io.MousePos);
            }
            if (target && target != n) {
                ImVec2 tp = S(pos(target)), ts = size(target);
                dl->AddRect(tp, ImVec2(tp.x + ts.x * g.zoom, tp.y + ts.y * g.zoom), theme().accent, 2.0f, 0, 2.0f);
            }
            // A port clicked, not dragged: the pipe stays on the mouse until the next click (on a node:
            // connect; in empty space: the node search; right-click or Esc: cancel). Far-apart nodes.
            const float movedPx = std::hypot(io.MousePos.x - g.dragStartScreen.x, io.MousePos.y - g.dragStartScreen.y);
            if (g.clickLink && (ImGui::IsMouseClicked(ImGuiMouseButton_Right) || ImGui::IsKeyPressed(ImGuiKey_Escape))) {
                g.clickLink = false;
                g.drag = GraphState::Drag::None;
                break;
            }
            if (g.clickLink) ImGui::SetTooltip("click a node to connect  (empty space: create one, Esc: cancel)");
            const bool released = g.clickLink ? ImGui::IsMouseClicked(ImGuiMouseButton_Left) : !ImGui::IsMouseDown(ImGuiMouseButton_Left);
            if (released && !g.clickLink && movedPx < 4.0f && (!target || target == n)) {
                g.clickLink = true;
                break;
            }
            if (released) {
                g.clickLink = false;
                std::string nn = n->name, tn = target && target != n ? target->name : "";
                int idx = g.dragInput;
                bool fromInput = g.drag == GraphState::Drag::FromInput;
                bool hadInput = fromInput && n->input(idx);
                if (fromInput && (!tn.empty() || hadInput)) {
                    app.checkpoint(n->type == "Viewer");
                    app.edit([&app, nn, tn, idx](Comp& c) {
                        std::string err;
                        Node* dst = c.find(nn);
                        if (dst && isPrecomp(dst) && idx == 1) return setPrecompSource(c, dst, c.find(tn));  // the nodes inside follow
                        if (!c.setInput(dst, idx, c.find(tn), &err)) app.message(err);
                    });
                } else if (tn.empty() && !Node::isKnobIndex(idx) && !(fromInput && isPrecomp(n))) {
                    // let go in empty space: the node search, and the new node wired to this pipe
                    g.wirePending = true;
                    g.wireFrom = fromInput ? "" : nn;
                    g.wireTo = fromInput ? nn : "";
                    g.wireToInput = idx;
                    g.createAt = ImVec2(mouseG.x - kNodeW / 2, mouseG.y - (fromInput && !gHorizontal ? kNodeH + 10 : 0));
                    g.createAtValid = true;
                    g.search[0] = 0;
                    g.searchSel = 0;
                    ImGui::OpenPopup("tab_search");
                } else if (!fromInput && !tn.empty()) {
                    // The input arrow it was dropped on, else the first free non-mask input.
                    int slot = snapInput;
                    if (slot < 0 && isPrecomp(target)) {  // the top half: piped into its top; the bottom: its OUT
                        slot = mouseG.y < pos(target).y + size(target).y * 0.5f ? 1 : 0;
                    } else if (slot < 0) {
                        slot = 0;
                        int maxIn = target->maxInputs();
                        for (int k = 0; k < maxIn; ++k)
                            if (!target->input(k) && target->inputLabel(k) != "mask") { slot = k; break; }
                    }
                    app.checkpoint(target->type == "Viewer");
                    app.edit([&app, nn, tn, slot](Comp& c) {
                        std::string err;
                        Node* dst = c.find(tn);
                        if (dst && isPrecomp(dst) && slot == 1) return setPrecompSource(c, dst, c.find(nn));
                        if (!c.setInput(dst, slot, c.find(nn), &err)) app.message(err);
                    });
                }
                g.drag = GraphState::Drag::None;
            }
            break;
        }
        default:
            break;
    }

    dl->PopClipRect();

    // ---- popups requested by hotkeys (see Hotkeys.cpp)
    (void)focused;
    if (g.openTab) {
        g.openTab = false;
        g.search[0] = 0;
        g.searchSel = 0;
        g.createAt = mouseG;
        g.createAtValid = hovered;
        ImGui::OpenPopup("tab_search");
    }
    if (g.openFind) {
        g.openFind = false;
        g.search[0] = 0;
        g.searchSel = 0;
        ImGui::OpenPopup("find_node");
    }
    if (g.openRename && app.selection.size() == 1) {
        g.openRename = false;
        std::snprintf(g.renameBuf, sizeof(g.renameBuf), "%s", app.selection.begin()->c_str());
        ImGui::OpenPopup("rename_node");
    }
    if (g.openInfo && app.selection.size() == 1) {
        g.openInfo = false;
        ImGui::OpenPopup("node_info");
    }
    g.openRename = g.openInfo = false;

    // ---- a backdrop's title, label size and colour: on create, or double-click its title bar
    if (g.openBackdropStyle) {
        static int waited = 0;
        Node* b = !g.styleBackdrop.empty() ? app.node(g.styleBackdrop)
                  : app.selection.size() == 1 ? app.node(*app.selection.begin()) : nullptr;
        if (b && b->type == "Backdrop") {
            g.styleBackdrop = b->name;
            g.openBackdropStyle = false;
            waited = 0;
            ImGui::OpenPopup("backdrop_style");
        } else if (++waited > 30) {  // (the new backdrop never showed up)
            g.openBackdropStyle = false;
            waited = 0;
        }
    }
    if (ImGui::BeginPopup("backdrop_style")) {
        Node* b = app.node(g.styleBackdrop);
        static char title[256];
        static bool edited = false;
        if (!b) ImGui::CloseCurrentPopup();
        else {
            if (ImGui::IsWindowAppearing()) {
                std::snprintf(title, sizeof title, "%s", b->params.str("label", "").c_str());
                edited = false;
                ImGui::SetKeyboardFocusHere();
            }
            auto set = [&](const std::string& k, json v) {
                if (!edited) app.checkpoint(), edited = true;  // one undo step for the popup
                const std::string name = b->name;
                app.edit([name, k, v](Comp& c) {
                    if (Node* n = c.find(name)) n->params.data[k] = v;
                });
            };
            ImGui::TextDisabled("Backdrop %s", b->name.c_str());
            ImGui::SetNextItemWidth(260);
            if (ImGui::InputTextWithHint("##title", "title", title, sizeof title)) set("label", std::string(title));
            if (ImGui::IsItemDeactivated() && ImGui::IsKeyPressed(ImGuiKey_Enter)) ImGui::CloseCurrentPopup();
            float fsz = (float)b->params.num("note_font_size", 0, 20);
            ImGui::SetNextItemWidth(260);
            if (ImGui::SliderFloat("label size", &fsz, 8, 80, "%.0f")) set("note_font_size", std::round(fsz));
            auto c = b->params.vec<4>("color", 0, {0.33, 0.33, 0.42, 1});
            float col[3] = {(float)c[0], (float)c[1], (float)c[2]};
            if (ImGui::ColorEdit3("colour", col, ImGuiColorEditFlags_NoInputs)) set("color", json::array({col[0], col[1], col[2], 1.0}));
            ImGui::SameLine();
            static const float kSw[][3] = {{0.33f, 0.33f, 0.42f}, {0.45f, 0.30f, 0.30f}, {0.30f, 0.42f, 0.30f}, {0.28f, 0.36f, 0.50f},
                                           {0.50f, 0.44f, 0.26f}, {0.42f, 0.30f, 0.46f}, {0.25f, 0.42f, 0.44f}};
            for (int k = 0; k < 7; ++k) {  // quick swatches
                ImGui::PushID(k);
                ImGui::SameLine(0, 3);
                if (ImGui::ColorButton("##sw", ImVec4(kSw[k][0], kSw[k][1], kSw[k][2], 1), ImGuiColorEditFlags_NoTooltip, ImVec2(16, 16)))
                    set("color", json::array({kSw[k][0], kSw[k][1], kSw[k][2], 1.0}));
                ImGui::PopID();
            }
            if (ImGui::IsKeyPressed(ImGuiKey_Escape)) ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }

    // ---- right-click menu
    if (ImGui::BeginPopup("graph_ctx")) {
        g.createAtValid = true;
        for (auto& cat : categories()) {
            if (cat == "OFX") continue;
            if (ImGui::BeginMenu(cat.c_str())) {
                for (auto& d : nodeDefs())
                    if (d.category == cat && ImGui::MenuItem(d.type.c_str())) createNode(app, ui, d.type);
                ImGui::EndMenu();
            }
        }
        if (!ui.ofxPlugins.empty() && ImGui::BeginMenu("OFX")) {
            for (auto& [id, label] : ui.ofxPlugins)
                if (ImGui::MenuItem(label.c_str(), id.c_str())) createNode(app, ui, "OFX", {{"plugin", id}});
            ImGui::EndMenu();
        }
        if (ImGui::IsWindowAppearing() && ImGui::GetTime() - g.gizmosListedAt > 2) {
            g.gizmos = listGizmos(app);
            g.gizmosListedAt = ImGui::GetTime();
        }
        if (ImGui::BeginMenu("Gizmos")) {
            if (g.gizmos.empty()) ImGui::TextDisabled("no gizmos found");
            for (auto& gz : g.gizmos)
                if (ImGui::MenuItem(gz.name.c_str(), gz.strata ? "welder" : ".gizmo")) createGizmo(app, ui, gz);
            ImGui::Separator();
            ImGui::TextDisabled("searched: %s", app.userGizmoDir().c_str());
            ImGui::TextDisabled("  + WELDER_GIZMO_PATH");
            ImGui::EndMenu();
        }
        ImGui::Separator();
        if (ImGui::MenuItem("View selected", "1", false, app.selection.size() == 1)) app.viewPipe(1, *app.selection.begin());
        if (ImGui::MenuItem("Layers...", "Ctrl+click output", false, app.selection.size() == 1)) {
            g.layerPick = *app.selection.begin();
            g.openLayerPick = true;  // (opened next frame, outside this menu)
        }
        if (ImGui::MenuItem("Properties", keymap::label("graph.properties"), false, !app.selection.empty()))
            for (auto& s : app.selection) app.openPanel(s);
        if (ImGui::MenuItem("Properties in a floating window", nullptr, false, !app.selection.empty()))
            for (auto& s : app.selection) openFloatPanel(app, ui, s);
        // the clipboard from the mouse too (#166); paste lands where the menu was opened
        if (ImGui::MenuItem("Cut", keymap::label("graph.cut"), false, !app.selection.empty())) graphCopy(app, true);
        if (ImGui::MenuItem("Copy", keymap::label("graph.copy"), false, !app.selection.empty())) graphCopy(app, false);
        if (ImGui::MenuItem("Paste", keymap::label("graph.paste"))) {
            g.mouseGraph = g.createAt;
            graphPaste(app, ui);
        }
        if (ImGui::MenuItem("Duplicate", keymap::label("graph.duplicate"), false, !app.selection.empty())) graphDuplicate(app, false);
        if (ImGui::MenuItem("Delete", keymap::label("graph.delete"), false, !app.selection.empty())) graphDelete(app);
        ImGui::Separator();
        Node* one = app.selection.size() == 1 ? app.node(*app.selection.begin()) : nullptr;
        if (ImGui::MenuItem("Group selected", keymap::label("graph.group"), false, !app.selection.empty())) graphGroup(app, ui);
        if (ImGui::MenuItem("Open group", keymap::label("graph.enter_group"), false, one && one->type == "Group")) graphEnter(app, ui);
        if (ImGui::MenuItem("Expand group", keymap::label("graph.ungroup"), false, one && one->type == "Group")) graphUngroup(app, ui);
        if (ImGui::MenuItem("Save group as gizmo", nullptr, false, one && one->type == "Group")) {
            std::string err;
            if (!saveGizmo(app, one->name, &err)) app.message(err);
            g.gizmosListedAt = -1e9;
        }
        if (!g.level.empty() && ImGui::MenuItem("Up one level", keymap::label("graph.enter_group"))) {
            app.selection.clear();
            graphEnter(app, ui);
        }
        if (ImGui::MenuItem("Backdrop around selection", nullptr, false, !app.selection.empty())) graphBackdrop(app, ui);
        if (ImGui::MenuItem("Precomp around selection", nullptr, false, !app.selection.empty())) graphPrecomp(app, ui);
        if (one && one->type == "Backdrop" && ImGui::MenuItem("Convert backdrop to Precomp")) graphConvertBox(app, one);
        if (one && isPrecomp(one) && ImGui::MenuItem("Convert Precomp to backdrop")) graphConvertBox(app, one);
        if (ImGui::MenuItem("Find node...", keymap::label("graph.find"))) g.openFind = true;
        if (ImGui::MenuItem("Auto-align", keymap::label("graph.tidy"))) graphAutoAlign(app, ui);
        if (ImGui::MenuItem("Sticky note")) createNode(app, ui, "StickyNote", {{"label", "note"}});
        if (ImGui::MenuItem("Frame all", keymap::label("graph.fit"))) {
            app.selection.clear();
            frameNodes(app, ui, sz);
        }
        ImGui::EndPopup();
    }

    // ---- Ctrl+click on an output (or the right-click menu's Layers...): the node's layers
    if (g.openLayerPick) {
        g.openLayerPick = false;
        ImGui::OpenPopup("layer_pick");
    }
    if (ImGui::BeginPopup("layer_pick")) {
        Node* ln = app.node(g.layerPick);
        if (!ln) ImGui::CloseCurrentPopup();
        else {
            ImGui::TextDisabled("%s: layers", ln->name.c_str());
            std::vector<std::string> layers;
            ChannelSet cs;
            try { cs = app.uiEngine().channels(ln, app.frame); } catch (...) {}
            for (auto& c : cs) {
                const size_t dot = c.rfind('.');
                const std::string l = dot == std::string::npos ? "rgba" : c.substr(0, dot);
                if (std::find(layers.begin(), layers.end(), l) == layers.end()) layers.push_back(l);
            }
            for (auto& l : layers) {
                ImGui::PushID(l.c_str());
                if (ImGui::Selectable(l.c_str(), false, 0, ImVec2(160, 0))) {  // view it, no Shuffle
                    app.viewPipe(1, ln->name);
                    ui.viewer.layer = l;
                    ui.viewer.dirtyTexture = true;
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("View this layer");
                if (l != "rgba") {
                    ImGui::SameLine();
                    if (ImGui::SmallButton("as RGBA")) {  // a ChannelOps after the node: this layer into R G B A
                        const std::string src = ln->name, layer = l;
                        std::vector<std::string> lc;
                        for (auto& c : cs)
                            if (c.rfind(layer + ".", 0) == 0) lc.push_back(c);
                        std::string nm;
                        for (int k = 1;; ++k)
                            if (!app.node(nm = "ChannelOps" + std::to_string(k))) break;
                        const ImVec2 p = pos(ln), sz = size(ln);
                        const ImVec2 at = gHorizontal ? ImVec2(p.x + sz.x + 60, p.y) : ImVec2(p.x, p.y + sz.y + 60);
                        app.checkpoint();
                        app.edit([src, nm, lc, at](Comp& c) {
                            Node* s = c.find(src);
                            if (!s) return;
                            json params = json::object();
                            static const char* dst[] = {"R", "G", "B", "A"};
                            int row = 1;
                            for (const std::string& ch : lc) {
                                std::string d = ch.substr(ch.rfind('.') + 1);
                                for (auto& k : d) k = (char)std::toupper((unsigned char)k);
                                if (d == "X" || d == "U" || d == "RED") d = "R";
                                else if (d == "Y" || d == "V" || d == "GREEN") d = "G";
                                else if (d == "Z" || d == "W" || d == "BLUE") d = "B";
                                else if (d == "ALPHA") d = "A";
                                if (std::find(std::begin(dst), std::end(dst), d) == std::end(dst) || row > 4) continue;
                                const std::string k = std::to_string(row++);
                                params["op" + k] = "copy";
                                params["from" + k] = ch;
                                params["to" + k] = d;
                            }
                            Node* added = c.addNode("ChannelOps", nm, params, {{"x", at.x}, {"y", at.y}});
                            if (added) c.setInput(added, 0, s, nullptr);
                        });
                        app.selection = {nm};
                        ImGui::CloseCurrentPopup();
                    }
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Add a ChannelOps after this node that puts %s into R G B A", l.c_str());
                }
                ImGui::PopID();
            }
        }
        ImGui::EndPopup();
    }

    // ---- Tab search
    if (ImGui::BeginPopup("tab_search")) {
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        ImGui::SetNextItemWidth(220);
        bool enter = ImGui::InputTextWithHint("##q", "node name...", g.search, sizeof(g.search),
                                              ImGuiInputTextFlags_EnterReturnsTrue);
        std::string q = lower(g.search);
        struct Item { std::string label, type; json params; };
        std::vector<Item> items;
        for (auto& d : nodeDefs())
            if (d.type != "OFX" && (q.empty() || lower(d.type).find(q) != std::string::npos))
                items.push_back({d.type, d.type, json::object()});
        // What other apps call the job: the nodes that do it here
        static const std::vector<std::pair<std::string, std::vector<std::string>>> kJobs = {
            {"smart vector", {"SurfaceLock", "VectorGenerator"}}, {"smartvector", {"SurfaceLock", "VectorGenerator"}},
            {"vector distort", {"SurfaceLock"}}, {"vectordistort", {"SurfaceLock"}}, {"motion vectors", {"VectorGenerator"}},
        };
        if (q.size() >= 4)
            for (auto& [job, types] : kJobs)
                if (job.rfind(q, 0) == 0 || q.rfind(job, 0) == 0)
                    for (auto& t : types)
                        if (std::none_of(items.begin(), items.end(), [&](const Item& it) { return it.type == t; }))
                            items.push_back({t + "  (" + job + ")", t, json::object()});
        for (auto& [id, label] : ui.ofxPlugins)
            if (!q.empty() && (lower(label).find(q) != std::string::npos || lower(id).find(q) != std::string::npos))
                items.push_back({label + "  [OFX]", "OFX", {{"plugin", id}}});
        if (ImGui::IsWindowAppearing() && ImGui::GetTime() - g.gizmosListedAt > 2) {
            g.gizmos = listGizmos(app);
            g.gizmosListedAt = ImGui::GetTime();
        }
        for (size_t gi = 0; gi < g.gizmos.size(); ++gi)
            if (!q.empty() && lower(g.gizmos[gi].name).find(q) != std::string::npos)
                items.push_back({g.gizmos[gi].name + "  [gizmo]", "@gizmo", {{"index", gi}}});
        if (ImGui::IsKeyPressed(ImGuiKey_DownArrow)) g.searchSel = std::min(g.searchSel + 1, (int)items.size() - 1);
        if (ImGui::IsKeyPressed(ImGuiKey_UpArrow)) g.searchSel = std::max(g.searchSel - 1, 0);
        g.searchSel = std::clamp(g.searchSel, 0, std::max(0, (int)items.size() - 1));
        int shown = 0;
        for (int i = 0; i < (int)items.size() && shown < 14; ++i, ++shown) {
            bool selItem = i == g.searchSel;
            if (ImGui::Selectable(items[i].label.c_str(), selItem) || (enter && selItem)) {
                if (items[i].type == "@gizmo") createGizmo(app, ui, g.gizmos[items[i].params["index"].get<size_t>()]);
                else createNode(app, ui, items[i].type, items[i].params);
                ImGui::CloseCurrentPopup();
                break;
            }
        }
        if (items.empty()) ImGui::TextDisabled("no match");
        if (ImGui::IsKeyPressed(ImGuiKey_Escape)) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    if (!ImGui::IsPopupOpen("tab_search")) g.wirePending = false;  // (closed without a node: the pipe asks no more)

    // ---- / : find a node by name and frame it
    if (ImGui::BeginPopup("find_node")) {
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        ImGui::SetNextItemWidth(220);
        bool enter = ImGui::InputTextWithHint("##q", "find node...", g.search, sizeof(g.search), ImGuiInputTextFlags_EnterReturnsTrue);
        std::string q = lower(g.search);
        std::vector<std::string> hits;
        for (auto& n : comp.nodes)
            if (q.empty() || lower(n->name).find(q) != std::string::npos || lower(n->type).find(q) != std::string::npos)
                hits.push_back(n->name);
        if (ImGui::IsKeyPressed(ImGuiKey_DownArrow)) g.searchSel = std::min(g.searchSel + 1, (int)hits.size() - 1);
        if (ImGui::IsKeyPressed(ImGuiKey_UpArrow)) g.searchSel = std::max(g.searchSel - 1, 0);
        g.searchSel = std::clamp(g.searchSel, 0, std::max(0, (int)hits.size() - 1));
        for (int i = 0; i < (int)hits.size() && i < 14; ++i)
            if (ImGui::Selectable(hits[i].c_str(), i == g.searchSel) || (enter && i == g.searchSel)) {
                if (Node* hn = comp.find(hits[i])) g.level = hn->group;  // into its group
                app.selection = {hits[i]};
                frameNodes(app, ui, sz);
                ImGui::CloseCurrentPopup();
                break;
            }
        if (hits.empty()) ImGui::TextDisabled("no match");
        if (ImGui::IsKeyPressed(ImGuiKey_Escape)) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }

    // ---- N : rename
    if (ImGui::BeginPopup("rename_node")) {
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        ImGui::SetNextItemWidth(220);
        if (ImGui::InputText("##name", g.renameBuf, sizeof(g.renameBuf), ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll)) {
            if (app.selection.size() == 1) {
                std::string oldName = *app.selection.begin(), newName = g.renameBuf;
                if (newName != oldName) {
                    app.checkpoint();
                    app.edit([&app, oldName, newName](Comp& c) {
                        Node* nd = c.find(oldName);
                        if (nd && c.rename(nd, newName)) app.renameRefs(oldName, newName);
                        else app.message("name '" + newName + "' is taken or empty");
                    });
                }
            }
            ImGui::CloseCurrentPopup();
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Escape)) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }

    // ---- I : node info
    if (ImGui::BeginPopup("node_info")) {
        Node* n = app.selection.size() == 1 ? app.node(*app.selection.begin()) : nullptr;
        if (n) {
            ImGui::Text("%s  (%s)", n->name.c_str(), n->type.c_str());
            ImGui::Separator();
            std::string ins;
            for (int k = 0; k < (int)n->inputs.size(); ++k) {
                std::string l = n->inputLabel(k);
                ins += (ins.empty() ? "" : ", ") + (l.empty() ? std::to_string(k) : l) + "=" + (n->input(k) ? n->input(k)->name : "-");
            }
            ImGui::Text("inputs: %s", ins.empty() ? "none" : ins.c_str());
            ImGui::Text("outputs: %d", (int)comp.outputsOf(n).size());
            if (n->disabled()) ImGui::TextColored(ImVec4(1, .7f, .3f, 1), "disabled");
            ViewResult r = app.result();
            if (r.node == n->name && r.image) {
                ImGui::Text("format %dx%d  bbox %d %d %d %d", r.format.width, r.format.height, r.bbox.x1, r.bbox.y1, r.bbox.x2, r.bbox.y2);
                std::string chs;
                for (auto& ch : r.image->channels) chs += (chs.empty() ? "" : " ") + ch;
                ImGui::TextWrapped("channels: %s", chs.c_str());
            } else {
                ImGui::TextDisabled("view the node (1) to see its format, bbox and channels");
            }
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Escape)) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }

    // Where we are: Root > Group1 > Inner (click to go up).
    if (!g.level.empty()) {
        std::vector<std::string> trail;
        for (Node* l = comp.find(g.level); l; l = l->group.empty() ? nullptr : comp.find(l->group)) trail.insert(trail.begin(), l->name);
        ImGui::SetCursorScreenPos(ImVec2(o.x + 8, o.y + 6));
        if (ImGui::SmallButton("Root")) graphGoTo(app, ui, "");
        for (size_t i = 0; i < trail.size(); ++i) {
            ImGui::SameLine();
            ImGui::TextDisabled(">");
            ImGui::SameLine();
            ImGui::PushID((int)i);
            if (i + 1 < trail.size()) {
                if (ImGui::SmallButton(trail[i].c_str())) graphGoTo(app, ui, trail[i]);
            } else
                ImGui::TextUnformatted(trail[i].c_str());
            ImGui::PopID();
        }
        ImGui::SameLine();
        ImGui::TextDisabled("  (Ctrl+Enter: up)");
    }
    // Hint line.
    if (comp.nodes.empty()) {
        const char* hint = "Tab or right-click to add nodes  -  File > Open / Import .nk Script";
        ImVec2 ts = ImGui::CalcTextSize(hint);
        dl->AddText(ImVec2(o.x + (sz.x - ts.x) / 2, o.y + sz.y / 2), IM_COL32(130, 130, 130, 255), hint);
    }
    ImGui::End();
}

}  // namespace strata::ui
