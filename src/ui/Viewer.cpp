// Viewer: shows the viewed node at the current frame.
//
// Speed comes from three things:
//  * only the part of the image that is on screen is rendered, at a render
//    scale matched to the zoom (zoomed out to 40% renders at 1/2 resolution);
//  * renders are progressive (App), so a slow comp shows a quick preview first;
//  * exposure, gamma and channel views run in a shader, never on the CPU.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <set>

#include "GL.h"
#include "Panels.h"
#include "nodes/ai_tracker/AITrackerNode.h"
#include "nodes/ai_tracker/TrackerOverlay.h"
#include "PanelKit.h"
#include "nodes/Cryptomatte.h"
#include "nodes/Track.h"
#include "color/Color.h"
#include "ViewerGL.h"
#include "imgui_internal.h"
#include "LayerMenu.h"

namespace strata::ui {

namespace {

const char* kChannelNames[] = {"RGBA", "R", "G", "B", "A", "Luminance"};

// Layers present in a channel list: "rgba" first, then "<layer>" for "<layer>.<ch>".
std::vector<std::string> layersOf(const ChannelSet& cs) {
    std::vector<std::string> r = layers::layersIn(cs);
    r.insert(r.begin(), "rgba");
    return r;
}

// Channels of `layer` mapped to display R, G, B, A. A single-channel layer
// (depth.Z) shows as grey, and so does one picked on its own (`solo`).
std::array<int, 4> layerChannels(const Image& img, const std::string& layer, const std::string& solo = {}) {
    std::array<int, 4> m = {-1, -1, -1, -1};
    if (!solo.empty()) {
        const int i = img.ch(solo);
        return {i, i, i, -1};
    }
    if (layer == "rgba" || layer.empty()) {
        m = {img.ch("R"), img.ch("G"), img.ch("B"), img.ch("A")};
        return m;
    }
    std::vector<int> found;
    const char* names[4][3] = {{"R", "red", "X"}, {"G", "green", "Y"}, {"B", "blue", "Z"}, {"A", "alpha", "W"}};
    const bool one = layers::channelsIn(img.channels, layer).size() == 1;  // (depth.Z is grey, not blue)
    for (int k = 0; k < 4 && !one; ++k)
        for (auto* nm : names[k]) {
            int i = img.ch(layer + "." + nm);
            if (i >= 0) {
                m[k] = i;
                break;
            }
        }
    if (m[0] < 0 && m[1] < 0 && m[2] < 0) {  // e.g. depth.Z only, or oddly named channels
        for (size_t i = 0; i < img.channels.size(); ++i)
            if (img.channels[i].rfind(layer + ".", 0) == 0) found.push_back((int)i);
        if (!found.empty()) m = {found[0], found[0], found[0], found.size() > 1 ? found[1] : -1};
    }
    return m;
}

double pickScale(float zoom, bool fullRes) {
    if (fullRes || zoom > 0.5f) return 1.0;
    // Largest power-of-two reduction that still has at least one image pixel per screen pixel.
    double s = 1.0;
    while (s > 1.0 / 16 && zoom <= s * 0.5) s *= 0.5;
    return s;
}

}  // namespace

// One picture into a texture, its layer's channels as RGBA. From the playback cache (`hf`: the same
// pixels as stored) the half floats go to the GPU, directly when they are rgba. At 4.6K the float copy
// and upload of every frame (233 MB) was what held cached playback under 24 fps whenever the whole
// frame was at full size (#96); this is half the bytes and no copy. `floats` gives the image with its
// pixels filled in, asked for only when they are needed.
template <class Floats>
static void uploadPicture(unsigned int& tex, int& texW, int& texH, const Image& img, const std::shared_ptr<const HalfImage>& hf,
                          const ViewerState& v, Floats floats) {
    const int W = img.bounds.width(), H = img.bounds.height(), n = img.nch();
    const std::array<int, 4> m = layerChannels(img, v.layer, v.solo);
    const bool direct = n == 4 && m[0] == 0 && m[1] == 1 && m[2] == 2 && m[3] == 3;
    if (hf && hf->bounds == img.bounds && hf->channels == img.channels && hf->data.size() == (size_t)W * H * n) {
        if (direct) {
            viewerUploadHalf(tex, texW, texH, W, H, hf->data.data());
            return;
        }
        static std::vector<uint16_t> hb;  // RGB plates, layers: gathered to rgba, still as halves
        hb.resize((size_t)W * H * 4);
        const uint16_t* hs = hf->data.data();
        uint16_t* hd = hb.data();
        const uint16_t one = 0x3c00, zero = 0;
        halfbits::split((size_t)W * H, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i)
                for (int k = 0; k < 4; ++k) hd[i * 4 + k] = m[k] >= 0 ? hs[i * n + m[k]] : (k == 3 ? one : zero);
        });
        viewerUploadHalf(tex, texW, texH, W, H, hb.data());
        return;
    }
    const float* src0 = floats().data.data();
    if (direct) {
        viewerUploadFloat(tex, texW, texH, W, H, src0);
        return;
    }
    static std::vector<float> buf;
    buf.resize((size_t)W * H * 4);
    float* d0 = buf.data();
    halfbits::split((size_t)W * H, [&](size_t b, size_t e) {  // over a few cores: a 4K frame is a lot of bytes
        const float* src = src0 + b * n;
        float* d = d0 + b * 4;
        for (size_t i = b; i < e; ++i, src += n, d += 4)
            for (int k = 0; k < 4; ++k) d[k] = m[k] >= 0 ? src[m[k]] : (k == 3 ? 1.0f : 0.0f);
    });
    viewerUploadFloat(tex, texW, texH, W, H, buf.data());
}

void viewerUpload(ViewerState& v) {
    if (v.res.image && !v.res.shows(v.layer)) return;  // the layer just picked is being rendered: what's there stays till then
    v.dirtyTexture = false;
    v.hasB = false;
    const ImagePtr& img = v.res.image;
    if (!img || img->bounds.empty()) return;
    v.texBounds = img->bounds;
    v.texScale = v.res.scale;
    uploadPicture(v.tex, v.texW, v.texH, *img, v.res.half, v, [&]() -> const Image& { return pixels(v.res); });
    // The B buffer, over the same pixels, in the same layer. Each keeps its own texture and the shader
    // puts them together (viewerCompare), so moving a wipe costs nothing here (#235).
    const ImagePtr& ib = v.res.imageB;
    if (v.compare == "off" || !ib || ib->bounds != img->bounds) return;
    uploadPicture(v.texB, v.texBW, v.texBH, *ib, v.res.halfB, v, [&]() -> const Image& { return pixelsB(v.res); });
    v.hasB = v.texB != 0;
}

static bool besideCompare(const std::string& c) { return c == "side by side" || c == "above / below"; }

// How the shader combines B into the picture (the compare modes that show one picture).
static void viewerCompare(const ViewerState& v, DisplayParams& dp) {
    static const char* modes[] = {"wipe", "over", "under", "minus", "difference"};
    if (!v.hasB || !v.texB) return;
    for (int i = 0; i < 5; ++i)
        if (v.compare == modes[i]) dp.compare = i + 1;
    if (!dp.compare) return;
    dp.compareTex = v.texB;
    // the wipe line as a * px + b * py + c > 0 on B's side, in the texture's own pixels
    const double ang = v.wipeAngle * 3.14159265358979 / 180, nx = std::cos(ang), ny = std::sin(ang), s = v.texScale;
    dp.wipe[0] = (float)nx, dp.wipe[1] = (float)ny;
    dp.wipe[2] = (float)(nx * (v.texBounds.x1 - v.wipeC.x * s) + ny * (v.texBounds.y1 - v.wipeC.y * s));
    dp.wipeMix = std::clamp(v.wipeMix, 0.0f, 1.0f);
}

// The gap between A and B side by side, and where B sits (full-res pixels).
static ImVec2 sideOffset(const ViewerState& v) {
    const Format& f = v.res.format;
    if (v.compare == "side by side") return ImVec2((float)(f.width + std::max(8, f.width / 50)), 0);
    if (v.compare == "above / below") return ImVec2(0, -(float)(f.height + std::max(8, f.height / 50)));
    return ImVec2(0, 0);
}

// The pixel aspect the viewer draws with: the image's (a Read of anamorphic footage, else the
// project's), when the toolbar's PAR is on
float viewerPar(const ViewerState& v) {
    const double p = v.res.format.pixelAspect;
    return v.parOn && p > 0.01 && p < 100 ? (float)p : 1.0f;
}

void viewerFit(ViewerState& v, ImVec2 size) {
    const Format& f = v.res.format;
    if (f.width <= 0 || f.height <= 0 || size.x < 10 || size.y < 10) return;
    const ImVec2 off = sideOffset(v);
    const float w = (f.width + std::fabs(off.x)) * viewerPar(v), h = f.height + std::fabs(off.y);
    v.zoom = std::min((size.x - 40) / w, (size.y - 40) / h);
    v.zoom = std::max(v.zoom, 0.01f);
    v.pan = ImVec2(f.width * 0.5f + off.x * 0.5f, f.height * 0.5f + off.y * 0.5f);
    v.fitPending = false;
}

// The viewer's display transform: the comp's working space through the
// display / view chosen in the toolbar (stored with the comp, as is standard viewer process).
// The view stored with the comp, if the config still has it (else the display's default: a
// project saved with a view this build or config doesn't offer opens on the default).
static std::string storedView(const std::string& cfg, const std::string& d, const std::string& stored) {
    if (stored.empty()) return color::defaultView(cfg, d);
    for (auto& vv : color::views(cfg, d))
        if (vv == stored) return stored;
    return color::defaultView(cfg, d);
}

std::shared_ptr<const color::GpuShader> viewerTransform(App& app) {
    if (!app.comp || !color::haveOCIO()) return nullptr;
    const auto& pr = app.comp->project;
    std::string cfg = color::configOf(app.comp.get());
    std::string d = pr.viewerDisplay.empty() ? color::defaultDisplay(cfg) : pr.viewerDisplay;
    std::string view = storedView(cfg, d, pr.viewerView);
    if (view == "Raw") return nullptr;
    std::string err;
    auto sh = color::gpuDisplay(cfg, color::workingOf(app.comp.get()), d, view, &err);
    static std::string lastErr;
    if (!sh && err != lastErr) {
        lastErr = err;
        app.message("viewer colour: " + err);
    }
    return sh;
}

// How far the gain goes either way, in stops (#198: depth passes run to the thousands, 2^-30 brings
// 10^9 down to about 1).
static constexpr float kMaxStops = 30.0f;

// A slider's label in the viewer toolbar: clicking it puts the value back to its default.
static void resetLabel(const char* text, float& value, float def, const char* what) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled("%s", text);
    if (ImGui::IsItemHovered()) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        ImGui::SetTooltip("Click: %s back to %g", what, def);
    }
    if (ImGui::IsItemClicked(ImGuiMouseButton_Left)) value = def;
}

// The two-row toolbar's second row (Look::viewerRows): gain (f/stop) with step arrows, gamma and
// saturation, each a value field and a slider, sharing `width`; then a reset.
template <class Drag>
static void displaySliders(ViewerState& v, float width, Drag resettingDrag) {
    const ImGuiStyle& st = ImGui::GetStyle();
    const float field = 52, arrow = ImGui::GetFrameHeight(), resetW = ImGui::CalcTextSize("reset").x + st.FramePadding.x * 2;
    const float labGain = ImGui::CalcTextSize("gain").x, labGamma = ImGui::CalcTextSize("gamma").x,
                labSat = ImGui::CalcTextSize("saturation").x;
    // what's left for the three sliders after the labels, fields, arrows, gaps and the reset button
    const float fixed = labGain + labGamma + labSat + field * 3 + arrow * 2 + resetW + 4 * 3 + 2 * 2 + 4 * 3 + 14 * 3 + 6;
    const float sw = std::max(40.0f, (width - fixed) / 3);
    resetLabel("gain", v.fstop, 0, "gain");
    ImGui::SameLine(0, 4);
    if (ImGui::ArrowButton("##fdown", ImGuiDir_Left)) v.fstop = std::floor(v.fstop + 0.001f) - (std::fabs(v.fstop - std::round(v.fstop)) < 0.001f ? 1 : 0);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("One stop darker");
    ImGui::SameLine(0, 2);
    ImGui::SetNextItemWidth(field);
    resettingDrag("##fstop", &v.fstop, 0.05f, -kMaxStops, kMaxStops, v.fstop == 0 ? "0" : "%+.1f", 0.0f);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Gain in stops (double-click: 0, Ctrl+click: type a value)");
    ImGui::SameLine(0, 2);
    if (ImGui::ArrowButton("##fup", ImGuiDir_Right)) v.fstop = std::ceil(v.fstop - 0.001f) + (std::fabs(v.fstop - std::round(v.fstop)) < 0.001f ? 1 : 0);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("One stop brighter");
    ImGui::SameLine(0, 4);
    double d = v.fstop;
    if (kit::tickSlider("##fstop_s", &d, -12, 12, sw)) v.fstop = (float)d;
    ImGui::SameLine(0, 14);
    resetLabel("gamma", v.gamma, 1, "gamma");
    ImGui::SameLine(0, 4);
    ImGui::SetNextItemWidth(field);
    resettingDrag("##gamma", &v.gamma, 0.01f, 0.2f, 4.0f, "%.2f", 1.0f);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Gamma (double-click: 1, Ctrl+click: type a value)");
    ImGui::SameLine(0, 4);
    d = v.gamma;
    if (kit::tickSlider("##gamma_s", &d, 0.2, 5, sw, true)) v.gamma = (float)d;
    ImGui::SameLine(0, 14);
    resetLabel("saturation", v.saturation, 1, "saturation");
    ImGui::SameLine(0, 4);
    ImGui::SetNextItemWidth(field);
    resettingDrag("##sat", &v.saturation, 0.01f, 0.0f, 4.0f, "%.2f", 1.0f);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Saturation of the displayed image (0: grey, 1: as it is; double-click: 1). Only the view changes.");
    ImGui::SameLine(0, 4);
    d = v.saturation;
    if (kit::tickSlider("##sat_s", &d, 0, 2, sw)) v.saturation = (float)d;
    ImGui::SameLine(0, 6);
    if (ImGui::Button("reset")) {
        v.fstop = 0;
        v.gamma = 1;
        v.saturation = 1;
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Gain 0, gamma 1, saturation 1");
}

void viewerProcessCombo(App& app) {
    if (!app.comp) return;
    std::string cfg = color::configOf(app.comp.get());
    auto& pr = app.comp->project;
    std::string d = pr.viewerDisplay.empty() ? color::defaultDisplay(cfg) : pr.viewerDisplay;
    std::string view = storedView(cfg, d, pr.viewerView);
    ImGui::SetNextItemWidth(130.0f * theme().uiScale);
    if (ImGui::BeginCombo("##viewproc", view.c_str(), ImGuiComboFlags_HeightLarge)) {
        auto set = [&](const std::string& dd, const std::string& vv) {
            app.edit([dd, vv](Comp& c) {
                c.project.viewerDisplay = dd;
                c.project.viewerView = vv;
            });
        };
        for (auto& disp : color::displays(cfg)) {
            ImGui::SeparatorText(disp.c_str());
            ImGui::PushID(disp.c_str());
            for (auto& vv : color::views(cfg, disp))
                if (ImGui::Selectable(vv.c_str(), disp == d && vv == view)) set(disp, vv);
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Viewer transform (OCIO): %s, %s\nThe image is in %s", d.c_str(), view.c_str(),
                          color::workingOf(app.comp.get()).c_str());
}

ImVec2 gTestDeepHover(-1, -1);

// A deep node's samples at full-resolution pixel (x, y): their number on the info bar, and the
// list in a tooltip. They're rendered once the cursor has rested on the pixel for a moment.
static void drawDeepReadout(App& app, ViewerState& v, int x, int y) {
    const ViewResult& res = v.res;
    const double now = ImGui::GetTime();
    if (x != v.deepX || y != v.deepY || res.frame != v.deepFrame || res.content != v.deepContent || res.node != v.deepNode) {
        v.deepX = x, v.deepY = y, v.deepFrame = res.frame, v.deepContent = res.content, v.deepNode = res.node;
        v.deepSince = now;
        v.deepAsked = false;
        v.deepAt.reset();
        return;
    }
    if (!v.deepAsked) {
        if (now - v.deepSince < 0.3 || ImGui::IsAnyMouseDown()) return;
        v.deepAsked = true;
        v.deepAt = app.deepSamplesAt(res.node, x, y, res.frame);
    }
    if (!v.deepAt) return;
    const DeepImage& d = *v.deepAt;
    const int n = d.count(x, y);
    ImGui::SameLine(0, 16);
    ImGui::TextDisabled("deep: %d sample%s", n, n == 1 ? "" : "s");
    if (!n) return;
    const int R = d.ch("R"), G = d.ch("G"), B = d.ch("B");
    ImGui::BeginTooltip();
    ImGui::TextDisabled("%d deep sample%s at %d, %d (front to back)", n, n == 1 ? "" : "s", x, y);
    if (ImGui::BeginTable("deep_samples", 7, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_RowBg)) {
        for (const char* h : {"Z", "ZBack", "R", "G", "B", "A", "shows"}) ImGui::TableSetupColumn(h);
        ImGui::TableHeadersRow();
        const float* s = d.sample(x, y);
        double T = 1;
        const int shown = std::min(n, 32);
        for (int k = 0; k < shown; ++k, s += d.nch()) {
            const float a = s[d.ai];
            const double vis = T * std::clamp((double)a, 0.0, 1.0);
            T *= 1 - std::clamp((double)a, 0.0, 1.0);
            const float vals[6] = {s[d.zi], s[d.zbi], R >= 0 ? s[R] : 0.0f, G >= 0 ? s[G] : 0.0f, B >= 0 ? s[B] : 0.0f, a};
            ImGui::TableNextRow();
            for (int c = 0; c < 6; ++c) {
                ImGui::TableSetColumnIndex(c);
                if (c < 2 && std::isinf(vals[c])) ImGui::TextUnformatted("inf");
                else ImGui::Text(c < 2 ? "%.4g" : "%.4f", vals[c]);
            }
            ImGui::TableSetColumnIndex(6);
            ImGui::Text("%.1f%%", vis * 100);
        }
        ImGui::EndTable();
    }
    if (n > 32) ImGui::TextDisabled("... and %d more", n - 32);
    ImGui::EndTooltip();
}

void pickColorButton(UiState& ui, const char* id, const std::string& node, const std::string& what,
                     std::function<void(const float*)> apply) {
    PickerState& pk = ui.picker;
    const bool on = pk.active && pk.mode == "apply" && pk.node == node && pk.knob == what;
    if (kit::iconButton(id, kit::Icon::Eyedropper, on)) {
        pk.active = !on;
        if (!on) {
            pk.node = node;
            pk.knob = what;
            pk.comps = 4;
            pk.fromInput = false;
            pk.dragging = false;
            pk.mode = "apply";
            pk.apply = std::move(apply);
        }
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Pick from the viewer: click or drag a box (samples what the viewer shows).\nEsc or pick again to stop.");
}

// Cryptomatte / focus picking: one click in the viewer, read from the node's input.
static void pickSpecial(App& app, PickerState& pk, int x, int y) {
    Node* n = app.node(pk.node);
    if (!n) return;
    std::string name = pk.node;
    // a Cryptomatte with its ids on the second input reads them from there
    const int pin = n->type == "Cryptomatte" && n->input(1) ? 1 : 0;
    ImagePtr im = app.pickImage(name, pin, Box(x, y, x + 1, y + 1), app.frame);
    if (!im || !im->bounds.contains(x, y)) return;
    const float* px = im->px(x, y);
    if (pk.mode == "focus") {
        std::string dch = n->params.str("depth", "depth.Z");
        int zc = im->ch(dch);
        if (zc < 0) { app.message(name + ": no " + dch + " at that pixel"); return; }
        float v = px[zc];
        std::string math = n->params.str("math", "1/z");
        double d = math == "z" ? v : v > 0 ? 1.0 / v : 0;
        if (math == "direct" || d <= 0) { app.message(name + ": nothing to focus on there"); return; }
        app.checkpoint();
        app.edit([name, d](Comp& c) {
            if (Node* m = c.find(name)) {
                m->params.data["focus_plane"] = d;
                m->params.data["use_focus_point"] = false;
                m->paramsChanged();
            }
        });
        char msg[128];
        std::snprintf(msg, sizeof msg, "%s: focus plane %.4g", name.c_str(), d);
        app.message(msg);
        return;
    }
    std::string by = n->params.str("layer", "cryptoobject");
    if (by == "all") by = n->params.str("pick_by", "cryptoobject");
    crypto::Layer L = crypto::findLayer(im->channels, by, n->params.str("view_layer", "any"));
    float id;
    if (L.id.empty() || !crypto::topId(px, L, id)) { app.message(name + ": no cryptomatte id there"); return; }
    std::string entry = crypto::nameFor(id);
    bool remove = pk.mode == "crypto remove" || ImGui::GetIO().KeyCtrl;
    app.checkpoint();
    app.edit([name, entry, id, remove](Comp& c) {
        Node* m = c.find(name);
        if (!m) return;
        auto items = crypto::splitList(m->params.str("matte_list", ""));
        auto same = [&](const std::string& e) {
            float o;
            return crypto::entryId(e, o) && crypto::bitsOf(o) == crypto::bitsOf(id);
        };
        items.erase(std::remove_if(items.begin(), items.end(), same), items.end());
        if (!remove) items.push_back(entry);
        m->params.data["matte_list"] = crypto::joinList(items);
        m->paramsChanged();
    });
    app.message(name + (remove ? ": removed " : ": added ") + entry);
}

// The viewer's pipes in the toolbar: A (shown), B (compared) and how they're compared.
static std::string pipeLabel(Node* vn, int pipe) {
    Node* x = vn && pipe >= 0 ? vn->input(App::pipeIndex(pipe)) : nullptr;
    return std::to_string(pipe) + "  " + (x ? x->name : std::string("-"));
}

static void pipeCombos(App& app, Node* vn, int aPipe, int bPipe, ViewerState& v) {
    if (!vn) {
        ImGui::TextDisabled("(no viewer: press 1)");
        return;
    }
    const std::string vname = vn->name;
    auto list = [&](const char* id, int cur, bool isB) {
        std::string label = (isB ? "B: " : "A: ") + (cur < 0 ? std::string("none") : pipeLabel(vn, cur));
        ImGui::SetNextItemWidth((isB ? 100.0f : 130.0f) * theme().uiScale);
        if (ImGui::BeginCombo(id, label.c_str(), ImGuiComboFlags_HeightLarge)) {
            if (isB && ImGui::Selectable("none", cur < 0)) app.setViewerParam(vname, "b_pipe", -1);
            for (int k = 1; k <= 10; ++k) {
                const int pipe = k % 10;
                if (!vn->input(App::pipeIndex(pipe))) continue;
                if (ImGui::Selectable(pipeLabel(vn, pipe).c_str(), cur == pipe)) {
                    if (isB) {
                        app.setViewerParam(vname, "b_pipe", pipe);
                        if (v.compare == "off") app.setViewerParam(vname, "compare", "wipe");
                    } else {
                        app.setViewerParam(vname, "a_pipe", pipe);
                    }
                }
            }
            ImGui::Separator();
            ImGui::TextDisabled(isB ? "Shift+1-9, 0 over the viewer or graph" : "1-9, 0: select a node, press its pipe number");
            ImGui::EndCombo();
        }
    };
    list("##apipe", aPipe, false);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("A: the pipe shown (number keys)");
    ImGui::SameLine(0, 4);
    list("##bpipe", v.compare == "off" ? -1 : bPipe, true);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("B: the pipe to compare against (Shift+number)");
    ImGui::SameLine(0, 4);
    static const char* modes[] = {"off", "wipe", "over", "under", "minus", "difference", "side by side", "above / below"};
    const std::string cur = vn->params.str("compare", "off");
    ImGui::SetNextItemWidth(84.0f * theme().uiScale);
    if (ImGui::BeginCombo("##cmpmode", cur.c_str())) {
        for (const char* m : modes)
            if (ImGui::Selectable(m, cur == m)) {
                app.setViewerParam(vname, "compare", m);
                if (std::string(m) != "off" && bPipe < 0)  // no B yet: the next connected pipe
                    for (int step = 1; step < 10; ++step) {
                        const int i = (App::pipeIndex(aPipe) + step) % 10;
                        if (vn->input(i)) { app.setViewerParam(vname, "b_pipe", (i + 1) % 10); break; }
                    }
                v.fitPending = std::string(m) == "side by side" || std::string(m) == "above / below" || v.compare == "side by side" ||
                               v.compare == "above / below";
            }
        ImGui::EndCombo();
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("How A and B are compared (W: wipe on / off)\nwipe: drag the line's centre to move it, its handle to turn it\n"
                          "over / under: A over B, B over A\nminus: A - B   difference: |A - B| (black: the same)\n"
                          "side by side / above / below: next to each other");
    if (cur == "wipe") {
        ImGui::SameLine(0, 4);
        float mix = (float)vn->params.num("wipe_mix", 0, 1);
        ImGui::SetNextItemWidth(60.0f * theme().uiScale);
        if (ImGui::SliderFloat("##wmix", &mix, 0, 1, "mix %.2f")) app.setViewerParam(vname, "wipe_mix", mix);
    }
    if (cur != "off" && bPipe >= 0) {
        ImGui::SameLine(0, 4);
        if (ImGui::SmallButton("A<>B")) {  // swap the buffers
            app.setViewerParam(vname, "b_pipe", aPipe);
            app.setViewerParam(vname, "a_pipe", bPipe);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Swap A and B");
    }
}

// The wipe: a line through its centre (drag it), a handle to turn it, A on one side, B the other.
static void wipeHandles(App& app, Node* vn, ViewerState& v, ImDrawList* dl, const ViewXf& xf, const std::string& nodeA,
                        const std::string& nodeB) {
    if (!vn) return;
    ImGuiIO& io = ImGui::GetIO();
    const double a = v.wipeAngle * 3.14159265358979 / 180;
    const ImVec2 c = xf.toScreen(v.wipeC.x, v.wipeC.y);
    const ImVec2 n((float)std::cos(a), -(float)std::sin(a));  // B's side, on screen
    const ImVec2 d(-n.y, n.x);                                 // along the line
    const ImVec2 rh(c.x + n.x * 60, c.y + n.y * 60);
    const float dc = std::hypot(io.MousePos.x - c.x, io.MousePos.y - c.y), dr = std::hypot(io.MousePos.x - rh.x, io.MousePos.y - rh.y);
    if (v.hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !io.KeyAlt) {
        if (dr < 9) v.wipeDrag = 2;
        else if (dc < 10) v.wipeDrag = 1;
    }
    if (v.wipeDrag && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) v.wipeDrag = 0;
    if (v.wipeDrag == 1) {
        const ImVec2 mi = xf.toImage(io.MousePos);
        app.setViewerParam(vn->name, "wipe_center", json::array({std::round(mi.x), std::round(mi.y)}));
    } else if (v.wipeDrag == 2) {
        const ImVec2 mi = xf.toImage(io.MousePos);
        double deg = std::atan2(mi.y - v.wipeC.y, mi.x - v.wipeC.x) * 180 / 3.14159265358979;
        if (io.KeyShift) deg = std::round(deg / 15) * 15;  // Shift: 15 degree steps
        app.setViewerParam(vn->name, "wipe_angle", std::round(deg * 10) / 10);
    }
    const ImU32 w = IM_COL32(255, 255, 255, 190), hot = IM_COL32(255, 230, 40, 255);
    dl->AddLine(ImVec2(c.x - d.x * 5000, c.y - d.y * 5000), ImVec2(c.x + d.x * 5000, c.y + d.y * 5000), w, 1.5f);
    dl->AddCircle(c, 7, v.wipeDrag == 1 || (dc < 10 && !v.wipeDrag) ? hot : w, 0, 2);
    dl->AddLine(c, rh, w, 1.0f);
    dl->AddCircleFilled(rh, 5, v.wipeDrag == 2 || (dr < 9 && !v.wipeDrag) ? hot : w);
    const std::string la = "A " + nodeA, lb = "B " + nodeB;
    const ImVec2 sa = ImGui::CalcTextSize(la.c_str());
    dl->AddText(ImVec2(c.x - n.x * 24 - sa.x * (n.x > 0 ? 1.0f : 0.0f) + d.x * 40, c.y - n.y * 24 + d.y * 40 - 8), themeAccent(230), la.c_str());
    dl->AddText(ImVec2(c.x + n.x * 24 - ImGui::CalcTextSize(lb.c_str()).x * (n.x < 0 ? 1.0f : 0.0f) + d.x * 40, c.y + n.y * 24 + d.y * 40 - 8),
                IM_COL32(90, 170, 255, 230), lb.c_str());
}

// One viewer panel: `vn` is its Viewer node (may be null: nothing to look through yet); `active`:
// it is the active viewer (main renderer, overlays, tools).
// Follow: where the tracked area has moved to since the tracker's reference frame, whatever the
// node does to the picture. A Tracker set to "none" or to stabilise used to give no motion, or the
// motion backwards; an AITracker wasn't offered at all (#225). False: nothing to follow here.
static bool followable(const Node* n) { return n && (n->type == "Tracker" || n->type == "AITracker"); }
static bool followMatrix(App& app, Node* n, double frame, track::H9& M) {
    if (!followable(n)) return false;
    json p = n->params.data;
    if (!p.is_object()) return false;
    const double par = nodeAspectUI(app, n, frame);
    if (n->type == "AITracker") {
        p["output"] = "MatchMove";
        double m[9];
        if (!aitrack::outputMatrix(p, frame, m, app.comp ? app.comp->firstFrame : 1.0, par)) return false;
        for (int i = 0; i < 9; ++i) M.m[i] = m[i];
        return true;
    }
    const std::string mode = p.value("transform", std::string("none"));
    p["transform"] = mode.rfind("corner pin", 0) == 0 ? "corner pin match-move" : "match-move";
    M = track::trackerMatrix(p, frame, par);
    return true;
}

// The points Follow offers: a Tracker's tracks, an AITracker's points.
static const json& followPoints(const Node* n) {
    static const json none = json::array();
    if (!followable(n) || !n->params.data.is_object()) return none;
    if (n->type == "AITracker") return aitrack::pointsOf(n->params.data);
    const auto it = n->params.data.find("tracks");
    return it != n->params.data.end() && it->is_array() ? *it : none;
}
static std::string followPointName(const json& p) { return p.is_object() ? p.value("name", std::string()) : std::string(); }
static bool followPointAt(const Node* n, const json& p, double frame, double& x, double& y) {
    if (n->type == "AITracker") {
        const aitrack::PointSample s = aitrack::sampleAt(p, frame);
        if (s.ok) x = s.x, y = s.y;
        return s.ok;
    }
    const auto s = track::positionAt(p, frame);
    if (s) x = s->first, y = s->second;
    return (bool)s;
}
// The middle of the points seen on this frame. False when there are none.
static bool followMiddle(const Node* n, double frame, double& x, double& y) {
    double sx = 0, sy = 0;
    int count = 0;
    for (const json& p : followPoints(n)) {
        if (!p.is_object() || !p.value("enabled", true)) continue;
        if (n->type == "AITracker" && aitrack::sampleAt(p, frame).vis < aitrack::kVisHidden) continue;
        double px, py;
        if (!followPointAt(n, p, frame, px, py)) continue;
        sx += px, sy += py, ++count;
    }
    if (count) x = sx / count, y = sy / count;
    return count > 0;
}
// What the view rides on: the tracker's solve, or one point's own movement.
static bool followMotion(App& app, Node* n, const std::string& point, double frame, track::H9& M) {
    if (point.empty()) return followMatrix(app, n, frame, M);
    for (const json& p : followPoints(n))
        if (followPointName(p) == point) {
            M = track::H9();
            return followPointAt(n, p, frame, M.m[2], M.m[5]);
        }
    return false;
}
// Starts following: the view centres on the point, or on the middle of the points in sight, so
// zooming (about the view's centre while following) stays on the tracked area (#235).
static void startFollow(App& app, ViewerState& v, Node* n, const std::string& point) {
    v.follow = n->name;
    v.followPoint = point;
    const double f = app.frame;
    double x = v.pan.x, y = v.pan.y;
    if (point.empty()) followMiddle(n, f, x, y);
    else
        for (const json& p : followPoints(n))
            if (followPointName(p) == point) followPointAt(n, p, f, x, y);
    v.pan = v.followPan = ImVec2((float)x, (float)y);
    v.followFrame = f;
    track::H9 M;
    if (!followMotion(app, n, point, f, M)) M = track::H9();
    M.inverse().apply(x, y, v.followRef[0], v.followRef[1]);
}

// The channels the viewed layer has, by their own names: all of them, or one on its own (#241). The ones
// the R G B A switches stand for set those; any other (a fifth channel, an oddly named one) is `solo`.
static void channelCombo(ViewerState& v) {
    Image shape;  // (names only)
    shape.channels = v.channelNames;
    const std::array<int, 4> m = layerChannels(shape, v.layer);
    const bool main = v.layer == "rgba" || v.layer.empty();
    auto shortName = [&](const std::string& c) { return main ? c : c.substr(v.layer.size() + 1); };
    auto name = [&](int i) { return i >= 0 ? shortName(shape.channels[(size_t)i]) : std::string("-"); };
    const std::string now = !v.solo.empty()   ? (v.solo.rfind(v.layer + ".", 0) == 0 ? shortName(v.solo) : v.solo)
                            : v.channel == 0  ? "all"
                            : v.channel == 5  ? "luminance"
                                              : name(m[(size_t)v.channel - 1]);
    ImGui::SetNextItemWidth(76.0f * theme().uiScale);
    if (ImGui::BeginCombo("##layerchannel", now.c_str())) {
        auto pick = [&](int channel, const std::string& solo) {
            v.channel = channel;
            v.solo = solo;
            v.dirtyTexture = true;
        };
        if (ImGui::Selectable("all", v.channel == 0 && v.solo.empty())) pick(0, "");
        for (size_t i = 0; i < shape.channels.size(); ++i) {
            const std::string& c = shape.channels[i];
            if (main ? c.find('.') != std::string::npos : layers::layerOf(c) != v.layer) continue;
            int slot = 0;
            for (int k = 0; k < 4 && !slot; ++k)
                if (m[(size_t)k] == (int)i) slot = k + 1;
            if (ImGui::Selectable(shortName(c).c_str(), slot ? v.channel == slot && v.solo.empty() : v.solo == c)) pick(slot, slot ? "" : c);
        }
        ImGui::EndCombo();
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("channel of the layer");
}

static void drawViewerPanel(App& app, UiState& ui, ViewerState& v, Node* vn, bool active, const std::string& winName) {
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::Begin(winName.c_str(), nullptr, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                                               (ui.cinema && active ? ImGuiWindowFlags_NoTitleBar : 0));
    ImGui::PopStyleVar();
    ui.noteHover("Viewer");
    const std::string vname = vn ? vn->name : "";
    if (ImGui::IsWindowHovered(ImGuiHoveredFlags_RootAndChildWindows | ImGuiHoveredFlags_AllowWhenBlockedByActiveItem)) {
        ui.hoverViewer = vname;
        // a click anywhere in another viewer's panel makes it the active one
        if (!active && vn && (ImGui::IsMouseClicked(ImGuiMouseButton_Left) || ImGui::IsMouseClicked(ImGuiMouseButton_Middle) ||
                              ImGui::IsMouseClicked(ImGuiMouseButton_Right)))
            ui.activateNext = vname;
    }
    // what this viewer looks at: its A pipe, and B when comparing
    std::string nodeA, nodeB;
    int aPipe = 1, bPipe = -1;
    if (vn) {
        aPipe = (int)vn->params.num("a_pipe", 0, 1);
        bPipe = (int)vn->params.num("b_pipe", 0, -1);
        if (Node* x = vn->input(App::pipeIndex(aPipe))) nodeA = x->name;
        if (Node* x = bPipe >= 0 ? vn->input(App::pipeIndex(bPipe)) : nullptr) nodeB = x->name;
        const std::string cmp = nodeB.empty() ? "off" : vn->params.str("compare", "off");
        auto wc = vn->params.vec<2>("wipe_center", 0, {v.res.format.width / 2.0, v.res.format.height / 2.0});
        const ImVec2 c((float)wc[0], (float)wc[1]);
        const float ang = (float)vn->params.num("wipe_angle", 0, 0), mix = (float)vn->params.num("wipe_mix", 0, 1);
        if ((cmp == "off") != (v.compare == "off")) v.dirtyTexture = true;  // (B's texture comes or goes)
        v.compare = cmp, v.wipeC = c, v.wipeAngle = ang, v.wipeMix = mix;
        if (cmp == "off") nodeB.clear();
    }
    if (!active && vn) {
        // (the request is sent below, once the region on screen is known)
    }

    // Pick up a finished render (the active viewer's from the main renderer, others' from their own).
    ViewResult r = active ? app.result() : app.auxResult(vname);
    if (r.serial > v.shownSerial && (r.node == nodeA || nodeA.empty())) {
        const bool hadImage = v.res.image && v.res.format.width > 0;
        bool firstOfNode = r.node != v.res.node || v.res.format.width != r.format.width ||
                           v.res.format.height != r.format.height;
        v.shownSerial = r.serial;
        if (r.image || !r.error.empty() || r.node.empty()) {
            v.res = r;
            v.dirtyTexture = true;
            if (r.image && !r.lean) v.layers = layersOf(r.image->channels), v.channelNames = r.image->channels;
        }
        // Switching what's viewed (viewer inputs 1 / 2 ..., another node) keeps the zoom and pan, so
        // plate and comp can be flipped at the same spot; only the very first image fits, or one
        // that would land entirely off screen (checked once the viewport size is known).
        if (firstOfNode && r.image) {
            if (!hadImage) v.fitPending = true;
            else v.checkOnScreen = true;
            if (std::getenv("STRATA_DEBUG_AHEAD"))
                std::fprintf(stderr, "refit: %s %dx%d -> %s %dx%d (frame %g)\n", v.res.node.c_str(), v.res.format.width,
                             v.res.format.height, r.node.c_str(), r.format.width, r.format.height, r.frame);
        }
    }
    if (v.res.lean && v.res.image) {  // the picture holds one layer: the menus list all the node has
        if (const ChannelSet all = app.channelsOf(v.res.node); !all.empty() && all != v.channelNames) v.layers = layersOf(all), v.channelNames = all;
    }
    if (!v.solo.empty() && v.channel != 0) v.solo.clear(), v.dirtyTexture = true;  // (R, G, B... pressed: the layer's own again)
    if (v.dirtyTexture) viewerUpload(v);

    // ---- 3D mode (Tab): its own toolbar and viewport
    if (active && viewer3DActive(app, ui)) {
        ImGui::SetCursorPos(ImVec2(6, ImGui::GetCursorPosY() + 4));
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(app.viewed.empty() ? "(nothing viewed)" : app.viewed.c_str());
        ImGui::SameLine(0, 16);
        drawViewer3DToolbar(app, ui);
        ImVec2 q0 = ImGui::GetCursorScreenPos();
        q0.y += 4;
        ImVec2 av = ImGui::GetContentRegionAvail();
        drawViewer3D(app, ui, q0, ImVec2(av.x, std::max(50.0f, av.y - 4)));
        ImGui::End();
        return;
    }

    // Cinema mode (#145): the image alone on the whole window, no toolbars or info bar
    const bool cinema = ui.cinema && active;
    if (!cinema) {
    // ---- toolbar: grouped segments (channels | what's viewed | display | view), status on the right
    ImGui::SetCursorPos(ImVec2(8, ImGui::GetCursorPosY() + 6));
    ImDrawList* tdl = ImGui::GetWindowDrawList();
    auto segBegin = [&] {
        tdl->ChannelsSplit(2);
        tdl->ChannelsSetCurrent(1);
        ImGui::BeginGroup();
    };
    auto segEnd = [&] {
        ImGui::EndGroup();
        const ImVec2 mn = ImGui::GetItemRectMin(), mx = ImGui::GetItemRectMax();
        tdl->ChannelsSetCurrent(0);
        tdl->AddRectFilled(ImVec2(mn.x - 3, mn.y - 3), ImVec2(mx.x + 3, mx.y + 3), theme().card, 6);
        tdl->ChannelsMerge();
    };
    const float gap = 12;
    auto nextSeg = [&](float w) {  // on this row when it fits, otherwise the next
        const float right = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
        if (ImGui::GetItemRectMax().x + gap + w < right) ImGui::SameLine(0, gap);
        else ImGui::SetCursorPos(ImVec2(8, ImGui::GetCursorPosY() + 6));
    };
    ImGui::PushStyleColor(ImGuiCol_FrameBg, ImGui::ColorConvertU32ToFloat4(theme().segment));
    ImGui::PushStyleColor(ImGuiCol_Button, ImGui::ColorConvertU32ToFloat4(theme().segment));

    const bool rows = look().viewerRows;  // Preferences > Colours: the two-row toolbar
    // Double-click resets (#76). ImGui turns a double-click on a drag field into text entry, so
    // on that frame the field is drawn without it (Ctrl+click still types a value).
    auto resettingDrag = [](const char* id, float* val, float speed, float lo, float hi, const char* fmt, float def) {
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const ImVec2 q(p.x + ImGui::CalcItemWidth(), p.y + ImGui::GetFrameHeight());
        const bool dbl = ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && ImGui::IsMouseHoveringRect(p, q) &&
                         ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows);
        ImGui::DragFloat(id, val, speed, lo, hi, fmt, dbl ? ImGuiSliderFlags_NoInput : 0);
        if (dbl) {
            *val = def;
            ImGui::ClearActiveID();
        }
    };
    auto viewedSeg = [&] {
        segBegin();  // what's viewed
        ImGui::AlignTextToFramePadding();
        ImGui::PushFont(theme().medium, 0.0f);
        if (active) ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(themeAccent()), " %s", vname.empty() ? "Viewer" : vname.c_str());
        else ImGui::TextDisabled(" %s", vname.empty() ? "Viewer" : vname.c_str());
        ImGui::PopFont();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip(active ? "The active viewer (number keys route here)" : "Click in this viewer to make it active");
        ImGui::SameLine(0, 8);
        pipeCombos(app, vn, aPipe, bPipe, v);
        segEnd();
    };
    auto channelsSeg = [&] {
        segBegin();  // channels
        const std::string shown = layers::label(v.layer, v.layers);
        ImGui::SetNextItemWidth(std::clamp(ImGui::CalcTextSize(shown.c_str()).x + ImGui::GetFrameHeight() + 14, 76.0f * theme().uiScale,
                                           150.0f * theme().uiScale));
        if (ImGui::BeginCombo("##layer", shown.c_str(), ImGuiComboFlags_HeightLargest)) {
            if (std::string l; layerItems(v.layers, v.layer, l)) {
                v.layer = l;
                v.solo.clear();
                v.dirtyTexture = true;
            }
            ImGui::EndCombo();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip(shown == v.layer ? "layer" : "layer %s", v.layer.c_str());
        ImGui::SameLine(0, 4);
        channelCombo(v);
        {  // a segmented switch: RGB(A) R G B A Y
            static const char* shortNames[] = {"RGB", "R", "G", "B", "A", "Y"};
            static const ImU32 tints[] = {0, IM_COL32(255, 92, 92, 255), IM_COL32(110, 220, 110, 255), IM_COL32(100, 150, 255, 255),
                                          IM_COL32(230, 230, 230, 255), IM_COL32(200, 200, 200, 255)};
            ImGui::SameLine(0, 4);
            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(1, 0));
            for (int i = 0; i < 6; ++i) {
                if (i) ImGui::SameLine();
                const bool on = v.channel == i;
                ImGui::PushID(i);
                ImGui::PushStyleColor(ImGuiCol_Button, ImGui::ColorConvertU32ToFloat4(on ? theme().segmentOn : theme().segment));
                ImGui::PushStyleColor(ImGuiCol_Text, ImGui::ColorConvertU32ToFloat4(on ? (i ? tints[i] : theme().value) : theme().muted));
                const float bw = ImGui::CalcTextSize(shortNames[i]).x + 12;
                if (ImGui::Button(shortNames[i], ImVec2(std::max(bw, 22.0f), 0))) {
                    v.solo.clear();
                    v.channel = on && i ? 0 : i;  // clicking the shown channel again goes back to colour
                    v.dirtyTexture = true;
                }
                if (on) {
                    const ImVec2 mn = ImGui::GetItemRectMin(), mx = ImGui::GetItemRectMax();
                    tdl->AddLine(ImVec2(mn.x + 4, mx.y - 1), ImVec2(mx.x - 4, mx.y - 1), i ? tints[i] : themeAccent(), 2);
                }
                ImGui::PopStyleColor(2);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", kChannelNames[i]);
                ImGui::PopID();
            }
            ImGui::PopStyleVar();
        }
        segEnd();
    };
    auto displaySeg = [&] {
        segBegin();  // display: exposure, gamma, the viewer transform (rows: the transform; the rest on row 2)
        if (!rows) {
            resetLabel(" f/stop", v.fstop, 0, "exposure");
            ImGui::SameLine(0, 4);
            ImGui::SetNextItemWidth(52.0f * theme().uiScale);
            resettingDrag("##fstop", &v.fstop, 0.05f, -kMaxStops, kMaxStops, v.fstop == 0 ? "0" : "%+.1f", 0.0f);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Exposure in stops (double-click: 0, Ctrl+click: type a value)");
            ImGui::SameLine(0, 8);
            resetLabel("gamma", v.gamma, 1, "gamma");
            ImGui::SameLine(0, 4);
            ImGui::SetNextItemWidth(52.0f * theme().uiScale);
            resettingDrag("##gamma", &v.gamma, 0.01f, 0.2f, 4.0f, "%.2f", 1.0f);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Gamma (double-click: 1, Ctrl+click: type a value)");
            ImGui::SameLine(0, 6);
        }
        viewerProcessCombo(app);
        segEnd();
    };
    if (!rows) {  // channels | what's viewed | display (channels first in both toolbars, #174)
        channelsSeg();
        nextSeg(290);
        viewedSeg();
        nextSeg(340);
        displaySeg();
    } else {  // channels and display first (#174), then what's viewed
        channelsSeg();
        nextSeg(200);
        displaySeg();
        nextSeg(290);
        viewedSeg();
    }

    // the view's buttons, as pieces: one segment (classic) or split over the two rows
    // a toggle button in the segment's style
    auto toggle = [&](const char* label, bool on) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImGui::ColorConvertU32ToFloat4(on ? theme().segmentOn : theme().segment));
        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::ColorConvertU32ToFloat4(on ? themeAccent() : theme().muted));
        const bool hit = ImGui::Button(label);
        ImGui::PopStyleColor(2);
        return hit;
    };
    auto fitButtons = [&] {
        if (ImGui::Button("Fit")) v.fitPending = true;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Fit the image to the viewer (F)");
        ImGui::SameLine(0, 2);
        if (ImGui::Button("1:1")) v.zoom = 1.0f;
        ImGui::SameLine(0, 2);
        if (ImGui::Button("3D") && active) {
            ui.v3d.on = true;
            ui.v3d.force2D = false;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("3D view (Tab)");
    };
    auto fullResButton = [&] {
        {
            const bool fr = v.fullRes;
            ImGui::PushStyleColor(ImGuiCol_Button, ImGui::ColorConvertU32ToFloat4(fr ? theme().segmentOn : theme().segment));
            ImGui::PushStyleColor(ImGuiCol_Text, ImGui::ColorConvertU32ToFloat4(fr ? themeAccent() : theme().muted));
            if (ImGui::Button("full res")) v.fullRes = !v.fullRes;
            ImGui::PopStyleColor(2);
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Off: when zoomed out, render at a lower resolution that still fills the screen (faster).\n"
                              "On: always render every pixel.");
    };
    auto autoProxyButton = [&] {
        if (toggle("auto proxy", app.autoProxy)) {
            app.autoProxy = !app.autoProxy;
            app.saveSettings();
            app.requestView();
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("On: a slow render shows a quick low-resolution pass first, and dragging a handle or\n"
                              "painting renders at a lower resolution until you let go.\n"
                              "Off: always the finished image (lining up pixels at high zoom).");
    };
    auto proxyCombo = [&] {
        {  // proxy mode and scale (also Ctrl+P and the Project panel)
            const auto& pr = app.comp->project;
            static const double scales[] = {0.5, 0.25, 0.125};
            static const char* names[] = {"1/2", "1/4", "1/8"};
            std::string cur = "proxy off";
            for (int i = 0; i < 3; ++i)
                if (pr.proxyMode && std::fabs(pr.proxyScale - scales[i]) < 1e-6) cur = std::string("proxy ") + names[i];
            ImGui::SetNextItemWidth(ImGui::CalcTextSize("proxy off").x + ImGui::GetFrameHeight() + ImGui::GetStyle().FramePadding.x * 2 + 2);  // (room for the padding at any UI scale, #188)
            if (ImGui::BeginCombo("##proxy", cur.c_str())) {
                if (ImGui::Selectable("off", !pr.proxyMode)) app.edit([](Comp& c) { c.project.proxyMode = false; });
                for (int i = 0; i < 3; ++i)
                    if (ImGui::Selectable(names[i], pr.proxyMode && std::fabs(pr.proxyScale - scales[i]) < 1e-6)) {
                        const double sc = scales[i];
                        app.edit([sc](Comp& c) {
                            c.project.proxyMode = true;
                            c.project.proxyScale = sc;
                        });
                    }
                ImGui::EndCombo();
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Proxy: the viewer renders at this scale (Ctrl+P toggles). Write nodes render full size.");
        }
    };
    auto roiButton = [&] {
        if (toggle("ROI", v.roiOn)) {
            if (ImGui::GetIO().KeyShift || (!v.roiOn && v.roi.empty())) {  // draw one
                v.roiOn = true;
                ui.picker = PickerState();
                ui.picker.active = true;
                ui.picker.mode = "roi";
            } else {
                v.roiOn = !v.roiOn;
            }
            v.reqRegion = Box();  // ask again
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Region of interest: render only inside a box.\nClick: on / off (the first time, drag the box in the viewer).\n"
                              "Shift+click: draw a new box.");
    };
    auto parButton = [&] {
        {
            const double fp = v.res.format.pixelAspect;
            char pl[32];
            std::snprintf(pl, sizeof pl, std::fabs(fp - 1) > 1e-3 ? "PAR %.3g##par" : "PAR##par", fp);
            if (toggle(pl, v.parOn)) {
                v.parOn = !v.parOn;
                v.fitPending = true;
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Pixel aspect: show the image with its pixel aspect ratio (the footage's, else the project's),\n"
                                  "so anamorphic footage is unsqueezed for paint and roto without reformatting it.\n"
                                  "Off: one image pixel is one square screen pixel.");
        }
    };
    auto analyzeButton = [&] {
        if (toggle("Analyze", ui.showAnalyzer)) ui.showAnalyzer = !ui.showAnalyzer;
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Pixel analyzer: min, max, mean and spread of a region.\nShift+Ctrl+drag in the viewer sets the region.");
    };
    auto followCombo = [&] {
        {  // follow a Tracker: stabilised viewing (the picture still renders as it is)
            ImGui::SetNextItemWidth(ImGui::CalcTextSize(v.follow.empty() ? "follow" : "follow Tracker10").x + ImGui::GetFrameHeight() + ImGui::GetStyle().FramePadding.x * 2 + 2);
            const std::string cur = v.follow.empty() ? "follow" : "follow " + v.follow + (v.followPoint.empty() ? "" : " > " + v.followPoint);
            if (ImGui::BeginCombo("##follow", cur.c_str(), ImGuiComboFlags_HeightLarge)) {
                if (ImGui::Selectable("off", v.follow.empty())) v.follow.clear();
                for (auto& up : app.comp->nodes)
                    if (followable(up.get())) {
                        if (ImGui::Selectable(up->name.c_str(), v.follow == up->name && v.followPoint.empty())) startFollow(app, v, up.get(), "");
                        ImGui::PushID(up->name.c_str());
                        ImGui::Indent();
                        int i = 0;
                        for (const json& p : followPoints(up.get())) {
                            const std::string pn = followPointName(p);
                            ImGui::PushID(i++);
                            if (!pn.empty() && ImGui::Selectable(pn.c_str(), v.follow == up->name && v.followPoint == pn)) startFollow(app, v, up.get(), pn);
                            ImGui::PopID();
                        }
                        ImGui::Unindent();
                        ImGui::PopID();
                    }
                ImGui::EndCombo();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Follow a Tracker or AITracker, or one of its points: the view centres on it and moves with it, so the\n"
                                  "tracked area holds still while you paint and zoom. Pan to look beside it.\n"
                                  "(whatever the tracker's own transform is set to; the picture itself isn't changed)");
        }
    };
    auto pauseButton = [&] {
        if (toggle(app.viewPaused ? "paused" : "pause", app.viewPaused)) {
            app.viewPaused = !app.viewPaused;
            if (!app.viewPaused) app.requestView();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Pause viewer updates (P). While paused, U renders the current frame once.");
    };
    auto zoomAndStatus = [&] {
        {  // zoom: the level, and a menu of exact ones
            char zl[32];
            std::snprintf(zl, sizeof zl, "%d%%", (int)std::lround(v.zoom * 100));
            ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0, 0, 0, 0));
            ImGui::SetNextItemWidth(ImGui::CalcTextSize("0000%").x + ImGui::GetFrameHeight() + ImGui::GetStyle().FramePadding.x * 2 + 2);
            if (ImGui::BeginCombo("##zoom", zl)) {
                static const int levels[] = {800, 400, 300, 200, 100, 75, 50, 33, 25, 10};
                for (int z : levels) {
                    char b[16];
                    std::snprintf(b, sizeof b, "%d%%", z);
                    if (ImGui::Selectable(b, std::lround(v.zoom * 100) == z)) v.zoom = z / 100.0f;  // about the centre
                }
                ImGui::Separator();
                if (ImGui::Selectable("Fit  (F)")) v.fitPending = true;
                ImGui::EndCombo();
            }
            ImGui::PopStyleColor();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Zoom (wheel; 1:1 shows every pixel)");
        }
        // What changes with every render has a width of its own: the row jumped back and forth while painting (#245)
        auto slot = [](float gapBefore, const char* widest, const std::function<void()>& draw) {
            const float w = ImGui::CalcTextSize(widest).x;
            ImGui::SameLine(0, gapBefore);
            draw();
            ImGui::SameLine(0, 0);
            ImGui::Dummy(ImVec2(std::max(0.0f, w - ImGui::GetItemRectSize().x), 1));
        };
        slot(8, "1/16 res", [&] {
            const bool small = v.res.image && v.res.scale < 1.0;
            ImGui::TextDisabled(small ? "1/%d res" : "", small ? (int)std::lround(1.0 / v.res.scale) : 1);
            if (small && ImGui::IsItemHovered()) ImGui::SetTooltip("The picture shown was rendered at this fraction of full resolution");
        });
        if (app.comp->project.proxyMode) {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.6f, 0.8f, 1.0f, 1), "PROXY");
        }
        if (active && app.viewPaused) {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(1, 0.4f, 0.4f, 1), "PAUSED (U to update)");
        }
        slot(12, "rendering...0", [&] {  // (room for "9999999 ms" too)
            if (active && app.rendering()) ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(themeAccent()), "rendering...");
            else if (v.res.image) ImGui::TextDisabled("%.0f ms", active ? app.lastRenderMs() : v.res.ms);
            else ImGui::TextUnformatted("");
        });
    };
    auto buttonRow = [&](std::initializer_list<std::function<void()>> parts) {
        bool first = true;
        for (auto& part : parts) {
            if (!first) ImGui::SameLine(0, 2);
            first = false;
            part();
        }
    };
    // right-aligned on the current row, using the width it had last frame (w)
    auto toRight = [&](float w) {  // (no room: the next row, from the left)
        const float right = ImGui::GetWindowContentRegionMax().x;
        if (ImGui::GetItemRectMax().x + gap + w < ImGui::GetWindowPos().x + right) {
            ImGui::SameLine(0, gap);
            ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), right - w - 4));  // (4: the segment's edge)
        } else
            ImGui::SetCursorPos(ImVec2(8, ImGui::GetCursorPosY() + 6));
    };
    if (!rows) {
        nextSeg(390);
        segBegin();  // the view
        buttonRow({fitButtons, fullResButton, autoProxyButton, proxyCombo, roiButton, parButton, analyzeButton, followCombo, pauseButton});
        segEnd();
        ImGui::PopStyleColor(2);

        nextSeg(120);
        zoomAndStatus();
    } else {
        // row 1, on the right: resolution, proxy, ROI and pause
        toRight(v.rowRightW[0]);
        ImGui::BeginGroup();
        segBegin();
        buttonRow({fullResButton, autoProxyButton, proxyCombo, roiButton, pauseButton});
        segEnd();
        ImGui::EndGroup();
        v.rowRightW[0] = ImGui::GetItemRectSize().x;
        // row 2: gain / gamma / saturation across; the view's other buttons, the zoom and the render
        // time on the right
        ImGui::SetCursorPos(ImVec2(8, ImGui::GetCursorPosY() + 6));
        const float right = ImGui::GetWindowContentRegionMax().x;
        const float slidersW = std::max(330.0f, right - 8 - gap - 6 - v.rowRightW[1]);
        segBegin();
        displaySliders(v, slidersW, resettingDrag);
        segEnd();
        toRight(v.rowRightW[1]);
        ImGui::BeginGroup();
        segBegin();
        buttonRow({fitButtons, parButton, analyzeButton, followCombo});
        segEnd();
        ImGui::PopStyleColor(2);
        ImGui::SameLine(0, gap);
        zoomAndStatus();
        ImGui::EndGroup();
        v.rowRightW[1] = ImGui::GetItemRectSize().x;
    }
    ImGui::Dummy(ImVec2(0, 2));

    // ---- a viewer tool's own row (the Tracker's toolbar)
    if (active && activeTracker(app)) {
        ImGui::Spacing();
        drawTrackerToolbar(app, ui);
    }
    if (active && activeRoto(app)) {
        ImGui::SetCursorPosX(8);
        drawRotoToolbar(app, ui);
    }
    if (active && activeMarkup(app)) {
        ImGui::SetCursorPosX(8);
        drawMarkupToolbar(app, ui);
    }
    }  // (not cinema)

    // ---- image area
    const float infoH = cinema ? -4.0f : ImGui::GetFrameHeight() + 4;
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    if (cinema) p0 = ImGui::GetWindowPos();
    else p0.y += 4;
    ImVec2 avail = cinema ? ImGui::GetWindowSize() : ImGui::GetContentRegionAvail();
    ImVec2 size(avail.x, std::max(50.0f, avail.y - infoH - 4));
    v.viewSize = size;
    ImGui::SetCursorScreenPos(p0);
    ImGui::InvisibleButton("##viewport", size, ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonMiddle);
    v.hovered = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 p1(p0.x + size.x, p0.y + size.y);
    dl->AddRectFilled(p0, p1, cinema ? IM_COL32(0, 0, 0, 255) : theme().viewerBg);
    dl->PushClipRect(p0, p1, true);

    if (v.checkOnScreen && !v.fitPending && v.res.format.width > 0) {
        v.checkOnScreen = false;
        // the part of the image plane on screen, against the new image's format and bounding box
        const double hx = size.x * 0.5 / (v.zoom * viewerPar(v)), hy = size.y * 0.5 / v.zoom;
        Box seen((int)std::floor(v.pan.x - hx), (int)std::floor(v.pan.y - hy), (int)std::ceil(v.pan.x + hx), (int)std::ceil(v.pan.y + hy));
        Box shown = v.res.format.box();
        if (!v.res.bbox.empty()) shown = shown.unite(v.res.bbox);
        if (seen.intersect(shown).empty()) v.fitPending = true;
    }
    if (v.fitPending && v.res.format.width > 0) viewerFit(v, size);

    ImVec2 center(p0.x + size.x * 0.5f, p0.y + size.y * 0.5f);
    v.screenCentre = center;
    const float vpar = viewerPar(v);
    auto toScreen = [&](double x, double y) {
        return ImVec2(center.x + (float)((x - v.pan.x) * v.zoom * vpar), center.y - (float)((y - v.pan.y) * v.zoom));
    };
    auto toImage = [&](ImVec2 s) {
        return ImVec2(v.pan.x + (s.x - center.x) / (v.zoom * vpar), v.pan.y - (s.y - center.y) / v.zoom);
    };
    if (static const char* tdh = std::getenv("STRATA_TEST_DEEPHOVER"); tdh && *tdh) {
        int tx = 0, ty = 0;
        if (std::sscanf(tdh, "%d,%d", &tx, &ty) == 2) gTestDeepHover = toScreen(tx + 0.5, ty + 0.5);
    }

    // Navigation: wheel zooms about the cursor (following a tracker: about the view's centre), middle / alt+left drag pans.
    ImGuiIO& io = ImGui::GetIO();
    if (v.hovered && io.MouseWheel != 0) {
        const ImVec2 about = v.follow.empty() ? io.MousePos : center;
        ImVec2 before = toImage(about);
        v.zoom = std::clamp(v.zoom * std::pow(1.15f, io.MouseWheel), 0.02f, 64.0f);
        ImVec2 after = toImage(about);
        v.pan.x += before.x - after.x;
        v.pan.y += before.y - after.y;
    }
    const bool midZoom = app.middleDragZooms || io.KeyAlt;  // middle-drag zoom: tablets without a wheel (issue #23)
    // middle + left held together (a pen's side button, then the tip down) zooms, as in the node
    // graph (#104); letting the tip up pans again
    static ImVec2 penAnchor;
    static bool penZoom = false;
    const bool penBoth = ImGui::IsItemActive() && ImGui::IsMouseDown(ImGuiMouseButton_Middle) && ImGui::IsMouseDown(ImGuiMouseButton_Left);
    if (penBoth && !penZoom) penAnchor = io.MousePos;
    penZoom = penBoth;
    if (penZoom) {
        const ImVec2 before = toImage(v.follow.empty() ? penAnchor : center);
        v.zoom = std::clamp(v.zoom * std::pow(1.006f, io.MouseDelta.x - io.MouseDelta.y), 0.02f, 64.0f);
        const ImVec2 after = toImage(v.follow.empty() ? penAnchor : center);
        v.pan.x += before.x - after.x;
        v.pan.y += before.y - after.y;
    } else if (ImGui::IsItemActive() && midZoom && ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
        const ImVec2 anchor = v.follow.empty() ? io.MouseClickedPos[ImGuiMouseButton_Middle] : center;  // about where the drag started
        const ImVec2 before = toImage(anchor);
        v.zoom = std::clamp(v.zoom * std::pow(1.006f, io.MouseDelta.x - io.MouseDelta.y), 0.02f, 64.0f);
        const ImVec2 after = toImage(anchor);
        v.pan.x += before.x - after.x;
        v.pan.y += before.y - after.y;
    } else if (ImGui::IsItemActive() && (ImGui::IsMouseDragging(ImGuiMouseButton_Middle) ||
                                  (io.KeyAlt && !io.KeyCtrl && ImGui::IsMouseDragging(ImGuiMouseButton_Left)))) {
        v.pan.x -= io.MouseDelta.x / (v.zoom * vpar);
        v.pan.y += io.MouseDelta.y / v.zoom;
    }

    // Following a Tracker: the view centre rides along with the track
    if (!v.follow.empty()) {
        Node* tn = app.node(v.follow);
        track::H9 M;
        if (!followable(tn)) v.follow.clear();
        else {
            if ((v.pan.x != v.followPan.x || v.pan.y != v.followPan.y) && followMotion(app, tn, v.followPoint, v.followFrame, M))  // panned (or fitted) since
                M.inverse().apply(v.pan.x, v.pan.y, v.followRef[0], v.followRef[1]);
            if (followMotion(app, tn, v.followPoint, app.frame, M)) {  // (no points on this frame: the view stays put)
                double x, y;
                M.apply(v.followRef[0], v.followRef[1], x, y);
                if (std::isfinite(x) && std::isfinite(y)) v.pan = ImVec2((float)x, (float)y);
                v.followFrame = app.frame;
            }
            v.followPan = v.pan;
        }
    }

    // Tell the renderer what is on screen (full-res pixels) and at which scale.
    // The request is padded so small pans don't need a new render.
    {
        double sc = pickScale(v.zoom, v.fullRes);
        if (app.comp->project.proxyMode) sc = std::min(sc, app.comp->project.proxyScale);
        ImVec2 a = toImage(p0), b = toImage(p1);
        Box visible((int)std::floor(std::min(a.x, b.x)), (int)std::floor(std::min(a.y, b.y)),
                    (int)std::ceil(std::max(a.x, b.x)), (int)std::ceil(std::max(a.y, b.y)));
        const ImVec2 off = sideOffset(v);  // side by side: what's on screen of B, in B's own pixels, too
        if (off.x != 0 || off.y != 0)
            visible = visible.unite(Box(visible.x1 - (int)off.x, visible.y1 - (int)off.y, visible.x2 - (int)off.x, visible.y2 - (int)off.y));
        const bool roi = v.roiOn && !v.roi.empty();
        if (roi) {  // only what's inside the region of interest (#126)
            visible = visible.intersect(v.roi);
            if (visible.empty()) visible = v.roi;
        }
        bool covered = sc == v.reqScale && roi == v.reqRoi && !v.reqRegion.empty() && visible.intersect(v.reqRegion) == visible;
        if (!covered && !(active && app.viewPaused)) {
            int px = std::max(64, visible.width() / 3), py = std::max(64, visible.height() / 3);
            v.reqRegion = visible.pad(px, py);
            // Most of the image on screen: ask for all of it, so zooming out further (or back in)
            // keeps every cached frame instead of rendering them again for the larger region (#137).
            const Format& vf = v.res.format;
            if (roi) v.reqRegion = v.reqRegion.intersect(v.roi);
            else if (vf.width > 0 && vf.height > 0) {
                const Box fb = vf.box();
                if (v.reqRegion.intersect(fb).area() * 10 >= fb.area() * 6) v.reqRegion = v.reqRegion.unite(fb.pad(vf.width / 4 + 2, vf.height / 4 + 2));
            }
            v.reqScale = sc;
            v.reqRoi = roi;
            if (active) app.setViewWindow(v.reqRegion, sc, roi);
        }
        if (active) app.setViewLayer(v.layer);
        if (!active && vn) app.requestAuxView(vname, nodeA, nodeB, app.frame, v.reqRegion, v.reqScale, v.layer);
    }

    const ViewResult& res = v.res;
    DisplayParams dp;
    dp.gain = std::pow(2.0f, v.fstop);
    dp.gamma = v.gamma;
    dp.saturation = v.saturation;
    dp.channel = v.channel;
    dp.matte = v.matte ? 1 : 0;
    if (vn)
        if (Node* x = vn->input(App::pipeIndex(aPipe)); x && x->outputIsData()) dp.raw = 1;
    dp.ocio = viewerTransform(app);
    viewerCompare(v, dp);
    if (res.image && v.tex && !v.texBounds.empty()) {
        // Texture pixels are at render scale; draw them in full-res image coordinates.
        const Box& b = v.texBounds;
        const double s = v.texScale;
        viewerDrawImage(dl, v.tex, toScreen(b.x1 / s, b.y2 / s), toScreen(b.x2 / s, b.y1 / s), ImVec2(0, 1), ImVec2(1, 0), dp);
        if (v.hasB && v.texB && besideCompare(v.compare)) {  // side by side / above and below: B in its place, labelled
            const ImVec2 off = sideOffset(v);
            ImVec2 a0 = toScreen(b.x1 / s + off.x, b.y2 / s + off.y), a1 = toScreen(b.x2 / s + off.x, b.y1 / s + off.y);
            viewerDrawImage(dl, v.texB, a0, a1, ImVec2(0, 1), ImVec2(1, 0), dp);
            ImVec2 fa = toScreen(0, res.format.height), fb = toScreen(off.x, res.format.height + off.y);
            dl->AddText(ImVec2(fa.x + 4, fa.y - 18), themeAccent(230), ("A  " + nodeA).c_str());
            dl->AddText(ImVec2(fb.x + 4, fb.y - 18), IM_COL32(90, 170, 255, 230), ("B  " + nodeB).c_str());
            ImVec2 g0 = toScreen(off.x, res.format.height + off.y), g1 = toScreen(off.x + res.format.width, off.y);
            dl->AddRect(g0, g1, IM_COL32(90, 170, 255, 160));
        } else if (v.compare == "wipe" && res.imageB && res.format.width > 0) {
            wipeHandles(app, vn, v, dl, ViewXf{center, v.pan, v.zoom, vpar}, nodeA, nodeB);
        } else if (v.compare != "off" && res.imageB) {
            const std::string t = "A " + v.compare + " B";
            dl->AddText(ImVec2(p0.x + 10, p0.y + 8), IM_COL32(255, 255, 255, 170), t.c_str());
        }
        if (v.roiOn && !v.roi.empty()) {  // the region of interest (#126)
            const ImVec2 r0 = toScreen(v.roi.x1, v.roi.y2), r1 = toScreen(v.roi.x2, v.roi.y1);
            dl->AddRect(r0, r1, IM_COL32(255, 190, 80, 220), 0, 0, 1.5f);
            dl->AddText(ImVec2(r0.x + 3, r0.y - 16), IM_COL32(255, 190, 80, 220), "ROI");
        }
        // Format box and bbox (O toggles them).
        if (v.overlays) {
        ImU32 fmtCol = IM_COL32(150, 150, 150, 200);
        ImVec2 f0 = toScreen(0, res.format.height), f1 = toScreen(res.format.width, 0);
        dl->AddRect(f0, f1, fmtCol);
        char label[64];
        std::snprintf(label, sizeof(label), "%dx%d", res.format.width, res.format.height);
        dl->AddText(ImVec2(f1.x - ImGui::CalcTextSize(label).x, f1.y + 3), fmtCol, label);
        if (!res.bbox.empty() && res.bbox != res.format.box()) {
            ImVec2 b0 = toScreen(res.bbox.x1, res.bbox.y2), b1 = toScreen(res.bbox.x2, res.bbox.y1);
            ImU32 bc = IM_COL32(110, 160, 220, 160);
            for (float x = b0.x; x < b1.x; x += 8) {
                dl->AddLine(ImVec2(x, b0.y), ImVec2(std::min(x + 4, b1.x), b0.y), bc);
                dl->AddLine(ImVec2(x, b1.y), ImVec2(std::min(x + 4, b1.x), b1.y), bc);
            }
            for (float y = b0.y; y < b1.y; y += 8) {
                dl->AddLine(ImVec2(b0.x, y), ImVec2(b0.x, std::min(y + 4, b1.y)), bc);
                dl->AddLine(ImVec2(b1.x, y), ImVec2(b1.x, std::min(y + 4, b1.y)), bc);
            }
        }
        }
    } else {
        const char* msg = nodeA.empty() ? "Select a node and press 1 to view it" : "";
        if (!res.error.empty()) msg = "";
        ImVec2 ts = ImGui::CalcTextSize(msg);
        dl->AddText(ImVec2(center.x - ts.x / 2, center.y - ts.y / 2), IM_COL32(120, 120, 120, 255), msg);
    }
    // Colour picker (a Color knob's "pick" button): click samples a pixel,
    // drag averages a box. Takes the mouse from the roto tools while active.
    PickerState& pk = ui.picker;
    // The picker belongs to its node's panel: closing or folding that panel, or going on to work in
    // another one, puts it down. Left armed, it took every click meant for a Roto or a handle.
    if (pk.active && pk.mode != "roi" && (!app.node(pk.node) || !app.panelShown(pk.node))) pk.active = false;
    // So does another node's viewer tool taking over (its panel opened, or clicked in: see nodePanel).
    {
        Node* tn = activeToolNode(app);
        const std::string tool = tn ? tn->name : "";
        if (tool != ui.pickerToolSeen) {
            if (pk.active && pk.mode != "roi" && !tool.empty() && tool != pk.node) pk.active = false;
            ui.pickerToolSeen = tool;
        }
    }
    // Pixel analyzer: Shift+Ctrl+drag sets the region it measures
    if (active && ui.showAnalyzer && !pk.active) {
        const ImVec2 mi = toImage(io.MousePos);
        if (v.hovered && io.KeyShift && io.KeyCtrl && !io.KeyAlt && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            v.analyzeDrag = true;
            v.analyzeStart = mi;
        }
        if (v.analyzeDrag) {
            v.analyzeBox = Box((int)std::floor(std::min(v.analyzeStart.x, mi.x)), (int)std::floor(std::min(v.analyzeStart.y, mi.y)),
                               (int)std::ceil(std::max(v.analyzeStart.x, mi.x)), (int)std::ceil(std::max(v.analyzeStart.y, mi.y)));
            if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) v.analyzeDrag = false;
        }
        if (!v.analyzeBox.empty()) {
            const ImVec2 r0 = toScreen(v.analyzeBox.x1, v.analyzeBox.y2), r1 = toScreen(v.analyzeBox.x2, v.analyzeBox.y1);
            dl->AddRect(r0, r1, IM_COL32(120, 230, 160, 220), 0, 0, 1.5f);
            dl->AddText(ImVec2(r0.x + 3, r0.y - 16), IM_COL32(120, 230, 160, 220), "Analyze");
        }
    }
    if (active && pk.active) {
        ImVec2 mi = toImage(io.MousePos);
        if (v.hovered && ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            if (pk.mode == "roi" && v.roi.empty()) v.roiOn = false;
            pk.active = false;
        }
        if (v.hovered && !io.KeyAlt && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            pk.dragging = true;
            pk.startImg = mi;
        }
        if (pk.dragging) {
            ImVec2 a = toScreen(pk.startImg.x, pk.startImg.y);
            dl->AddRect(ImVec2(std::min(a.x, io.MousePos.x), std::min(a.y, io.MousePos.y)),
                        ImVec2(std::max(a.x, io.MousePos.x), std::max(a.y, io.MousePos.y)), IM_COL32(255, 210, 120, 220));
        }
        if (pk.dragging && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            pk.dragging = false;
            int x1 = (int)std::floor(std::min(pk.startImg.x, mi.x)), y1 = (int)std::floor(std::min(pk.startImg.y, mi.y));
            int x2 = std::max(x1 + 1, (int)std::ceil(std::max(pk.startImg.x, mi.x)));
            int y2 = std::max(y1 + 1, (int)std::ceil(std::max(pk.startImg.y, mi.y)));
            float rgba[4] = {0, 0, 0, 1};
            bool ok = false;
            if (pk.mode == "roi") {  // the region of interest: the dragged box
                if ((x2 - x1) * (y2 - y1) >= 16) {
                    v.roi = Box(x1, y1, x2, y2);
                    v.roiOn = true;
                } else if (v.roi.empty()) {
                    v.roiOn = false;
                }
                v.reqRegion = Box();
                pk.active = false;
            } else if (pk.mode == "point") {  // an XY knob's crosshair: the clicked spot, in image pixels
                std::string node = pk.node, knob = pk.knob;
                const double x = std::round(mi.x * 10) / 10, y = std::round(mi.y * 10) / 10, fr = app.frame;
                app.checkpoint();
                app.edit([node, knob, x, y, fr](Comp& c) {
                    if (Node* n = c.find(node)) {
                        json& v = n->params.data[knob];
                        const std::vector<double> defs = {x, y};
                        setParamComp(v, 2, 0, x, fr, defs);
                        setParamComp(v, 2, 1, y, fr, defs);
                        n->paramsChanged();
                    }
                });
                char msg[160];
                std::snprintf(msg, sizeof msg, "%s.%s = %g %g", node.c_str(), knob.c_str(), x, y);
                app.message(msg);
                pk.active = false;
            } else if (pk.mode != "color" && pk.mode != "apply") {
                pickSpecial(app, pk, (int)std::floor(mi.x), (int)std::floor(mi.y));
            } else if (pk.fromInput) {
                ok = app.samplePixels(pk.node, 0, Box(x1, y1, x2, y2), app.frame, rgba);
            } else if (res.image) {
                // What the viewer shows, at the scale it was rendered.
                const Image& im = pixels(res);
                const double s = res.scale;
                int idx[4] = {im.ch("R"), im.ch("G"), im.ch("B"), im.ch("A")};
                double acc[4] = {0, 0, 0, 0};
                long count = 0;
                for (int y = (int)std::floor(y1 * s); y < std::max((int)std::floor(y1 * s) + 1, (int)std::ceil(y2 * s)); ++y)
                    for (int x = (int)std::floor(x1 * s); x < std::max((int)std::floor(x1 * s) + 1, (int)std::ceil(x2 * s)); ++x) {
                        if (!im.bounds.contains(x, y)) continue;
                        for (int k = 0; k < 4; ++k) acc[k] += idx[k] >= 0 ? im.at(x, y, idx[k]) : (k == 3 ? 1.0 : 0.0);
                        ++count;
                    }
                if (count) {
                    for (int k = 0; k < 4; ++k) rgba[k] = (float)(acc[k] / count);
                    ok = true;
                }
            }
            if (ok && pk.mode == "apply") {  // once: the next click is the brush's (or the shape tool's) again
                pk.active = false;
                if (pk.apply) pk.apply(rgba);
                char msg[200];
                std::snprintf(msg, sizeof(msg), "%s %s = %.4f %.4f %.4f", pk.node.c_str(), pk.knob.c_str(), rgba[0], rgba[1], rgba[2]);
                app.message(msg);
            } else if (ok) {
                std::string node = pk.node, knob = pk.knob;
                json val = json::array({rgba[0], rgba[1], rgba[2], rgba[3]});
                app.checkpoint();
                app.edit([node, knob, val](Comp& c) {
                    if (Node* n = c.find(node)) {
                        n->params.data[knob] = val;
                        n->paramsChanged();
                    }
                });
                char msg[160];
                std::snprintf(msg, sizeof(msg), "%s.%s = %.4f %.4f %.4f", node.c_str(), knob.c_str(), rgba[0], rgba[1], rgba[2]);
                app.message(msg);
            }
        }
        const char* hint = pk.mode == "crypto add"      ? "PICK MATTES: click objects to add them (Ctrl: remove)   Esc: stop"
                           : pk.mode == "crypto remove" ? "PICK MATTES: click objects to remove them   Esc: stop"
                           : pk.mode == "focus"         ? "PICK FOCUS: click what should be sharp   Esc: stop"
                           : pk.mode == "point"         ? "PICK POINT: click to place it   Esc: stop"
                           : pk.mode == "roi"           ? "ROI: drag a box to render inside   Esc: stop"
                           : pk.fromInput ? "PICK (input): click or drag over the screen   Esc: stop" : "PICK: click or drag   Esc: stop";
        dl->AddText(ImVec2(p0.x + 10, p1.y - 22), IM_COL32(255, 210, 120, 255), hint);
    }

    // Q hid the overlays, and with them the viewer tools: a click in the viewer while a tool node's
    // panel is showing (Roto, Tracker, Transform, any node with handles) brings them back, and the
    // click goes on to the tool (it was a roto that "wouldn't draw", a handle that wasn't there).
    // A RotoPaint brush is the exception: Q hides the strokes and shapes, and painting goes on (#20).
    Node* roto = active ? activeRoto(app) : nullptr;
    const bool painting = roto && rotoBrushActive(app, ui);
    if (roto && !cinema) {  // turned off or on while painting: how the brushes want them from now on
        RotoState& r = ui.roto;
        if (painting && r.wasPaint && v.overlays != r.wasOverlays) r.paintBare = !v.overlays, r.autoBare = false;
        r.wasPaint = painting, r.wasOverlays = v.overlays;
    }
    if (active && !roto && ui.roto.autoBare) {  // (hidden by a new RotoPaint, not by Q: another node's handles show)
        ui.roto.autoBare = false;
        v.overlays = true;
    }
    const bool bareRoto = !v.overlays && painting;
    if (active && !v.overlays && !bareRoto && !(roto && ui.roto.overToolbar) && v.hovered && !pk.active && ImGui::IsMouseClicked(ImGuiMouseButton_Left) &&
        !ImGui::GetIO().KeyAlt)
        if (Node* tn = activeToolNode(app)) {
            v.overlays = true;
            app.message("viewer overlays back on for " + tn->name + " (Q hides them)");
        }
    // Roto shapes and tools (when a Roto node's properties are open): in the active viewer.
    // (A drag of the wipe is the wipe's alone: its handle starts in the middle of the frame, where a node's
    // centre handle is too, and moving both re-rendered the node at every step, #235.)
    if (!active) {
    } else if (v.overlays || bareRoto || (roto && !cinema)) {  // (off: a roto's tool buttons stay, #245)
        // (through the transforms after the roto, when a later node is viewed: the shapes sit on the picture shown, #273)
        const ViewXf xf = rotoViewXf(app, ViewXf{center, v.pan, v.zoom, vpar}, nodeA);
        ui.viewerImage = {res.image && v.tex && !v.texBounds.empty() ? v.tex : 0u, v.texBounds, v.texScale, dp};
        updatePaintSource(app, ui, rotoSourceRegion(app, xf, v.reqRegion, v.reqScale), v.reqScale);  // (a clone from bg / bg1 / another frame: its picture, #225)
        ui.roto.bare = !v.overlays;
        drawRotoViewer(app, ui, dl, p0, p1, xf, (v.hovered || ImGui::IsItemActive()) && !pk.active && !v.wipeDrag && !ImGui::IsMouseDown(ImGuiMouseButton_Middle));
    }
    if (v.overlays) {
        ViewXf xf{center, v.pan, v.zoom, vpar};
        drawTrackerViewer(app, ui, dl, p0, p1, xf, (v.hovered || ImGui::IsItemActive()) && !pk.active && !v.wipeDrag && !ImGui::IsMouseDown(ImGuiMouseButton_Middle));
    }
    if (v.overlays) {
        ViewXf xf{center, v.pan, v.zoom, vpar};
        drawPlanarViewer(app, ui, dl, p0, p1, xf, (v.hovered || ImGui::IsItemActive()) && !pk.active && !v.wipeDrag && !ImGui::IsMouseDown(ImGuiMouseButton_Middle));
    }
    if (v.overlays) {
        ViewXf xf{center, v.pan, v.zoom, vpar};
        drawTransformViewer(app, ui, dl, p0, p1, xf, (v.hovered || ImGui::IsItemActive()) && !pk.active && !v.wipeDrag && !ImGui::IsMouseDown(ImGuiMouseButton_Middle));
        drawKnobHandles(app, ui, dl, p0, p1, xf, (v.hovered || ImGui::IsItemActive()) && !pk.active && !v.wipeDrag && !ImGui::IsMouseDown(ImGuiMouseButton_Middle));
    }
    if (v.overlays) {
        ViewXf xf{center, v.pan, v.zoom, vpar};
        drawViewer3DIn2D(app, ui, dl, p0, p1, xf, (v.hovered || ImGui::IsItemActive()) && !pk.active && !v.wipeDrag && !ImGui::IsMouseDown(ImGuiMouseButton_Middle));
    }
    if (v.overlays && activeVanishCam(app)) {
        ViewXf xf{center, v.pan, v.zoom, vpar};
        drawVanishCamViewer(app, ui, dl, p0, p1, xf, (v.hovered || ImGui::IsItemActive()) && !pk.active && !v.wipeDrag && !ImGui::IsMouseDown(ImGuiMouseButton_Middle));
    }
    if (v.overlays && activeAITracker(app)) {
        ViewXf xf{center, v.pan, v.zoom, vpar};
        drawAITrackerViewer(app, ui, dl, p0, p1, xf, (v.hovered || ImGui::IsItemActive()) && !pk.active && !v.wipeDrag && !ImGui::IsMouseDown(ImGuiMouseButton_Middle));
    }
    if (v.overlays && activeFlowField(app)) {
        ViewXf xf{center, v.pan, v.zoom, vpar};
        drawFlowPaintViewer(app, ui, dl, p0, p1, xf, (v.hovered || ImGui::IsItemActive()) && !pk.active && !v.wipeDrag && !ImGui::IsMouseDown(ImGuiMouseButton_Middle));
    }
    if (active && v.overlays && activeMarkup(app)) {
        ViewXf xf{center, v.pan, v.zoom, vpar};
        drawMarkupViewer(app, ui, dl, p0, p1, xf, (v.hovered || ImGui::IsItemActive()) && !pk.active && !v.wipeDrag && !ImGui::IsMouseDown(ImGuiMouseButton_Middle));
    }
    if (v.overlays && activeTrackMask(app)) {
        ViewXf xf{center, v.pan, v.zoom, vpar};
        drawTrackMaskViewer(app, ui, dl, p0, p1, xf, (v.hovered || ImGui::IsItemActive()) && !pk.active && !v.wipeDrag && !ImGui::IsMouseDown(ImGuiMouseButton_Middle));
        drawTrackMaskHud(app, ui, p0, p1);
    }
    if (v.overlays) {
        ViewXf xf{center, v.pan, v.zoom, vpar};
        drawCamTrackerViewer(app, ui, dl, p0, p1, xf, (v.hovered || ImGui::IsItemActive()) && !pk.active && !v.wipeDrag && !ImGui::IsMouseDown(ImGuiMouseButton_Middle));
    }
    if (!v.overlays && !cinema) {  // Q hid the shapes and handles: say so, so a tool that ignores clicks isn't a mystery
        const char* t = bareRoto ? "strokes hidden [Q]  -  painting on" : "overlays off [Q]";
        ImVec2 ts = ImGui::CalcTextSize(t);
        dl->AddText(ImVec2(p1.x - ts.x - 10, p1.y - ts.y - 8), IM_COL32(200, 200, 200, 150), t);
    }
    if (!res.error.empty()) {
        std::string e = "ERROR: " + res.error;
        dl->AddRectFilled(ImVec2(p0.x + 10, p0.y + 10), ImVec2(p0.x + 20 + ImGui::CalcTextSize(e.c_str()).x, p0.y + 32),
                          IM_COL32(120, 20, 20, 230), 3);
        dl->AddText(ImVec2(p0.x + 15, p0.y + 13), IM_COL32(255, 220, 220, 255), e.c_str());
    }
    dl->PopClipRect();

    // ---- info bar: format, bbox, pixel under the cursor
    ImGui::SetCursorScreenPos(ImVec2(p0.x + 6, p1.y + 4));
    if (res.image && !cinema) {
        ImGui::TextDisabled("%dx%d  bbox %d %d %d %d  %d ch  frame %g", res.format.width, res.format.height,
                            res.bbox.x1, res.bbox.y1, res.bbox.x2, res.bbox.y2, res.lean ? (int)v.channelNames.size() : (int)res.image->channels.size(),
                            res.frame);
        if (v.hovered) {
            ImVec2 ip = toImage(io.MousePos);
            int x = (int)std::floor(ip.x), y = (int)std::floor(ip.y);
            const Image& im = *res.image;
            int sx = (int)std::floor(ip.x * res.scale), sy = (int)std::floor(ip.y * res.scale);
            std::array<int, 4> m = layerChannels(im, v.layer, v.solo);
            ImGui::SameLine(0, 20);
            ImGui::Text("x=%d y=%d", x, y);
            const ImVec4 cols[4] = {ImVec4(1, .45f, .45f, 1), ImVec4(.5f, 1, .5f, 1), ImVec4(.55f, .7f, 1, 1),
                                    ImVec4(.85f, .85f, .85f, 1)};
            for (int c = 0; c < 4; ++c) {
                ImGui::SameLine(0, 12);
                ImGui::TextColored(cols[c], "%.5f", pixelAt(res, sx, sy, m[c]));
            }
            if (v.deepReadout) drawDeepReadout(app, v, x, y);
        }
    }
    ImGui::Dummy(ImVec2(0, 0));

    // ---- S: viewer settings
    if (v.openSettings) {
        v.openSettings = false;
        ImGui::OpenPopup("viewer_settings");
    }
    if (ImGui::BeginPopup("viewer_settings")) {
        ImGui::TextDisabled("Viewer settings");
        ImGui::Separator();
        ImGui::SetNextItemWidth(160.0f * theme().uiScale);
        ImGui::SliderFloat("f/stop", &v.fstop, -12.0f, 12.0f, "%.1f");
        ImGui::SetNextItemWidth(160.0f * theme().uiScale);
        ImGui::SliderFloat("gamma", &v.gamma, 0.2f, 4.0f, "%.2f");
        ImGui::SetNextItemWidth(160.0f * theme().uiScale);
        ImGui::SliderFloat("saturation", &v.saturation, 0.0f, 2.0f, "%.2f");
        ImGui::Checkbox("full resolution (no automatic downscale)", &v.fullRes);
        ImGui::Checkbox("overlays (shapes, handles, format, bbox)  [Q]", &v.overlays);
        ImGui::Checkbox("matte overlay  [M]", &v.matte);
        ImGui::Checkbox("deep samples under the cursor", &v.deepReadout);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Viewing a deep node: rest the cursor on a pixel to list its samples (depth, colour, alpha).");
        bool paused = app.viewPaused;
        if (ImGui::Checkbox("pause updates  [P]", &paused)) app.viewPaused = paused;
        ImGui::EndPopup();
    }
    ImGui::End();
}

void activateViewer(App& app, UiState& ui, const std::string& name) {
    if (name.empty() || !app.viewerNode(name)) return;
    if (name != ui.viewerOf) {
        if (!ui.viewerOf.empty()) ui.otherViewers[ui.viewerOf] = ui.viewer;
        auto it = ui.otherViewers.find(name);
        if (it != ui.otherViewers.end()) {
            ui.viewer = it->second;
            ui.otherViewers.erase(it);
        } else {
            ViewerState fresh;
            fresh.layer = ui.viewer.layer;
            ui.viewer = fresh;
        }
        ui.viewerOf = name;
        ui.viewer.shownSerial = 0;  // the main renderer's results now
        ui.viewer.reqRegion = Box();
        ui.viewer.reqScale = 0;
    }
    if (app.activeViewer != name) {
        app.activeViewer = name;
        app.syncViewer();
    }
}

// Every viewer panel: the first Viewer node in the main "Viewer" panel, the others (Ctrl+I) in
// panels of their own, docked beside it when they first appear.
bool followInViewer(App& app, ViewerState& v, const std::string& node, const std::string& point) {
    Node* n = app.node(node);
    if (!followable(n)) return false;
    startFollow(app, v, n, point);
    return true;
}

void drawViewer(App& app, UiState& ui) {
    app.syncViewer();
    auto viewers = app.viewerNodes();
    if (!ui.activateNext.empty()) {
        activateViewer(app, ui, ui.activateNext);
        ui.activateNext.clear();
    }
    if (!app.viewerNode() && !viewers.empty()) app.activeViewer = viewers.front()->name;
    if (ui.viewerOf != app.activeViewer && app.viewerNode()) {
        if (ui.viewerOf.empty()) ui.viewerOf = app.activeViewer;  // the first frame: no swap
        else activateViewer(app, ui, app.activeViewer);
    }
    // forget the states of viewers that are gone
    for (auto it = ui.otherViewers.begin(); it != ui.otherViewers.end();)
        it = app.viewerNode(it->first) ? std::next(it) : ui.otherViewers.erase(it);
    ui.hoverViewer.clear();
    const bool maxed = ui.maximized == "Viewer";
    // the main panel (maximized: the active viewer takes the screen)
    Node* primary = viewers.empty() ? nullptr : viewers.front();
    Node* mainNode = maxed && app.viewerNode() ? app.viewerNode() : primary;
    const bool mainActive = !mainNode || mainNode->name == app.activeViewer;
    drawViewerPanel(app, ui, mainActive ? ui.viewer : ui.otherViewers[mainNode->name], mainNode, mainActive, ui.win("Viewer"));
    drawAnalyzerPanel(app, ui);
    if (maxed) return;
    ImGuiWindow* mainWin = ImGui::FindWindowByName("Viewer");
    // Viewer menu > Split: the viewer area divided evenly between the viewers, side by side or stacked
    if (ui.splitViewers && mainWin && mainWin->DockId && viewers.size() > 1) {
        const ImGuiDir dir = ui.splitViewers == 1 ? ImGuiDir_Right : ImGuiDir_Down;
        const size_t n = viewers.size();
        ImGuiID cur = mainWin->DockId;
        for (size_t i = 1; i < n; ++i) {
            ImGuiID at = 0, rest = 0;  // `at`: the side the rest of the viewers go; `rest`: this slot
            ImGui::DockBuilderSplitNode(cur, dir, (float)(n - i) / (float)(n - i + 1), &at, &rest);
            ImGui::DockBuilderDockWindow(i == 1 ? "Viewer" : (viewers[i - 1]->name + "###viewer_" + viewers[i - 1]->name).c_str(), rest);
            cur = at;
        }
        ImGui::DockBuilderDockWindow((viewers[n - 1]->name + "###viewer_" + viewers[n - 1]->name).c_str(), cur);
        ImGui::DockBuilderFinish(mainWin->DockId);
        ui.viewer.fitPending = true;
        for (auto& [k, st] : ui.otherViewers) st.fitPending = true;
    }
    ui.splitViewers = 0;
    for (size_t i = 1; i < viewers.size(); ++i) {
        Node* vn = viewers[i];
        const std::string title = vn->name + "###viewer_" + vn->name;
        if (!ImGui::FindWindowByName(title.c_str()) || ui.newViewer == vn->name) {  // first time: a tab beside the main viewer
            if (mainWin && mainWin->DockId) ImGui::SetNextWindowDockID(mainWin->DockId, ImGuiCond_Always);
            ImGui::SetNextWindowFocus();
            if (ui.newViewer == vn->name) ui.newViewer.clear();
        }
        const bool act = vn->name == app.activeViewer;
        drawViewerPanel(app, ui, act ? ui.viewer : ui.otherViewers[vn->name], vn, act, title);
    }
}

}  // namespace strata::ui
