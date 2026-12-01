// Viewer > Scopes and Viewer > Pixel Analyzer: panels that read the active viewer's image.
//
// Scopes: waveform (luma), RGB parade, vectorscope (Rec.709 Cb/Cr) and histogram, drawn from the
// image the viewer shows (at the scale it was rendered), sRGB-encoded so the traces sit where a
// grader expects them (0 black, 1 white). Up to ~250k pixels are sampled, built into a density
// image once per new render (a few ms on the CPU: no GPU pass is worth its upload here).
//
// Pixel Analyzer: Shift+Ctrl+drag a box in the viewer; min, max, mean and spread of each channel
// inside it (linear values), with the box size. The box stays on screen and is measured again
// whenever the image changes (another frame, an edit).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "GL.h"
#include "Panels.h"
#include "imgui_internal.h"

namespace strata::ui {

namespace {

float srgbEnc(float v) {
    v = std::clamp(v, 0.0f, 1.0f);
    return v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
}

struct ScopeTex {
    GLuint tex = 0;
    int w = 0, h = 0;
    uint64_t serial = 0;
    int mode = -1;
    std::string layer;
    std::vector<float> hist[4];  // histogram mode: R G B luma, 256 bins
};

void upload(ScopeTex& st, int w, int h, const std::vector<unsigned char>& px) {
    if (!st.tex) glGenTextures(1, &st.tex);
    glBindTexture(GL_TEXTURE_2D, st.tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
    st.w = w;
    st.h = h;
}

// Build the scope picture for the viewer's image.
void buildScope(ScopeTex& st, const Image& im, int mode) {
    const int W = im.bounds.width(), H = im.bounds.height();
    const int R = im.ch("R"), G = im.ch("G"), B = im.ch("B");
    const int step = std::max(1, (int)std::ceil(std::sqrt((double)W * H / 250000.0)));
    auto rgbAt = [&](int x, int y, float* c) {
        const float* p = im.px(im.bounds.x1 + x, im.bounds.y1 + y);
        const float r = R >= 0 ? p[R] : 0;
        c[0] = srgbEnc(r);
        c[1] = srgbEnc(G >= 0 ? p[G] : r);
        c[2] = srgbEnc(B >= 0 ? p[B] : r);
    };
    if (mode == 3) {  // histogram
        for (auto& h : st.hist) h.assign(256, 0.0f);
        for (int y = 0; y < H; y += step)
            for (int x = 0; x < W; x += step) {
                float c[3];
                rgbAt(x, y, c);
                const float l = 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
                for (int k = 0; k < 3; ++k) st.hist[k][std::clamp((int)(c[k] * 255.0f + 0.5f), 0, 255)] += 1;
                st.hist[3][std::clamp((int)(l * 255.0f + 0.5f), 0, 255)] += 1;
            }
        for (auto& h : st.hist) {  // square root, so small populations show
            float mx = 1;
            for (float v : h) mx = std::max(mx, v);
            for (float& v : h) v = std::sqrt(v / mx);
        }
        return;
    }
    const int TW = mode == 2 ? 256 : 512, TH = 256;
    std::vector<float> acc((size_t)TW * TH * 3, 0.0f);
    auto add = [&](int tx, int ty, int k, float a) {
        if (tx < 0 || ty < 0 || tx >= TW || ty >= TH) return;
        acc[((size_t)(TH - 1 - ty) * TW + tx) * 3 + k] += a;
    };
    for (int y = 0; y < H; y += step)
        for (int x = 0; x < W; x += step) {
            float c[3];
            rgbAt(x, y, c);
            if (mode == 0) {  // waveform: luma against the image's x
                const float l = 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
                const int tx = x * TW / std::max(1, W), ty = (int)(l * (TH - 1) + 0.5f);
                for (int k = 0; k < 3; ++k) add(tx, ty, k, 1);
            } else if (mode == 1) {  // parade: R, G, B side by side
                for (int k = 0; k < 3; ++k) add(k * TW / 3 + x * (TW / 3) / std::max(1, W), (int)(c[k] * (TH - 1) + 0.5f), k, 1);
            } else {  // vectorscope: Rec.709 Cb / Cr, in each pixel's own colour
                const float l = 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
                const float cb = (c[2] - l) / 1.8556f, cr = (c[0] - l) / 1.5748f;
                const int tx = (int)((cb + 0.5f) * (TW - 1) + 0.5f), ty = (int)((cr + 0.5f) * (TH - 1) + 0.5f);
                for (int k = 0; k < 3; ++k) add(tx, ty, k, 0.4f + c[k]);
            }
        }
    // density -> brightness (log-ish, so sparse traces show)
    float mx = 1e-6f;
    for (float v : acc) mx = std::max(mx, v);
    const float norm = 1.0f / std::log1p(mx * 0.25f + 1);
    std::vector<unsigned char> px((size_t)TW * TH * 4, 0);
    for (size_t i = 0; i < (size_t)TW * TH; ++i) {
        float a = 0;
        for (int k = 0; k < 3; ++k) {
            const float v = std::clamp(std::log1p(acc[i * 3 + k]) * norm * 1.6f, 0.0f, 1.0f);
            float tint = v;
            if (mode == 0) tint = v * (k == 1 ? 1.0f : 0.85f);  // a slightly green-white trace
            px[i * 4 + k] = (unsigned char)(tint * 255);
            a = std::max(a, v);
        }
        px[i * 4 + 3] = (unsigned char)(std::min(1.0f, a * 1.5f) * 255);
    }
    upload(st, TW, TH, px);
}

}  // namespace

void drawScopesPanel(App& app, UiState& ui) {
    if (!ui.showScopes) return;
    ImGui::SetNextWindowSize(ImVec2(560, 360), ImGuiCond_FirstUseEver);
    if (ImGuiWindow* vw = ImGui::FindWindowByName("Viewer"))  // first time: the viewer's bottom right corner
        ImGui::SetNextWindowPos(ImVec2(vw->Pos.x + vw->Size.x - 570, vw->Pos.y + vw->Size.y - 370), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Scopes", &ui.showScopes)) {
        ImGui::End();
        return;
    }
    static ScopeTex st;
    ViewerState& v = ui.viewer;
    const char* modes[] = {"Waveform", "RGB parade", "Vectorscope", "Histogram"};
    ImGui::SetNextItemWidth(140);
    ImGui::Combo("##mode", &ui.scopeMode, modes, 4);
    ImGui::SameLine();
    ImGui::TextDisabled("%s  (sRGB-encoded values)", v.res.node.empty() ? "nothing viewed" : v.res.node.c_str());
    const ImagePtr& im = v.res.image;
    if (!im || im->bounds.empty()) {
        ImGui::TextDisabled("View a node to see its scopes.");
        ImGui::End();
        return;
    }
    if (st.serial != v.res.serial || st.mode != ui.scopeMode) {
        buildScope(st, *im, ui.scopeMode);
        st.serial = v.res.serial;
        st.mode = ui.scopeMode;
    }
    ImVec2 avail = ImGui::GetContentRegionAvail();
    avail.x = std::max(avail.x, 100.0f);
    avail.y = std::max(avail.y, 80.0f);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    ImVec2 sz = avail;
    if (ui.scopeMode == 2) sz.x = sz.y = std::min(avail.x, avail.y);  // round
    const ImVec2 p1(p0.x + sz.x, p0.y + sz.y);
    dl->AddRectFilled(p0, p1, IM_COL32(12, 12, 14, 255));
    if (ui.scopeMode == 3) {
        const ImU32 cols[4] = {IM_COL32(240, 80, 80, 200), IM_COL32(90, 220, 90, 200), IM_COL32(90, 140, 255, 200), IM_COL32(220, 220, 220, 160)};
        for (int k = 0; k < 4; ++k) {
            std::vector<ImVec2> pts;
            for (int b = 0; b < 256; ++b) pts.push_back(ImVec2(p0.x + sz.x * b / 255.0f, p1.y - 2 - (sz.y - 6) * st.hist[k][b]));
            dl->AddPolyline(pts.data(), (int)pts.size(), cols[k], 0, 1.3f);
        }
    } else {
        // graticule
        if (ui.scopeMode == 2) {
            const ImVec2 c((p0.x + p1.x) / 2, (p0.y + p1.y) / 2);
            dl->AddCircle(c, sz.x * 0.5f, IM_COL32(70, 70, 80, 255), 64);
            dl->AddCircle(c, sz.x * 0.25f, IM_COL32(50, 50, 60, 255), 64);
            dl->AddLine(ImVec2(p0.x, c.y), ImVec2(p1.x, c.y), IM_COL32(50, 50, 60, 255));
            dl->AddLine(ImVec2(c.x, p0.y), ImVec2(c.x, p1.y), IM_COL32(50, 50, 60, 255));
            // the primaries' and secondaries' targets (75% bars)
            struct T { float r, g, b; const char* n; };
            const T tg[] = {{.75f, 0, 0, "R"}, {.75f, .75f, 0, "Yl"}, {0, .75f, 0, "G"}, {0, .75f, .75f, "Cy"}, {0, 0, .75f, "B"}, {.75f, 0, .75f, "Mg"}};
            for (auto& t : tg) {
                const float l = 0.2126f * t.r + 0.7152f * t.g + 0.0722f * t.b;
                const float cb = (t.b - l) / 1.8556f, cr = (t.r - l) / 1.5748f;
                const ImVec2 q(p0.x + (cb + 0.5f) * sz.x, p1.y - (cr + 0.5f) * sz.y);
                dl->AddRect(ImVec2(q.x - 4, q.y - 4), ImVec2(q.x + 4, q.y + 4), IM_COL32(120, 120, 130, 255));
                dl->AddText(ImVec2(q.x + 6, q.y - 7), IM_COL32(120, 120, 130, 255), t.n);
            }
        } else {
            for (int k = 0; k <= 10; ++k) {
                const float y = p1.y - sz.y * k / 10.0f;
                dl->AddLine(ImVec2(p0.x, y), ImVec2(p1.x, y), k % 5 ? IM_COL32(36, 36, 42, 255) : IM_COL32(60, 60, 70, 255));
            }
            if (ui.scopeMode == 1)
                for (int k = 1; k < 3; ++k) dl->AddLine(ImVec2(p0.x + sz.x * k / 3, p0.y), ImVec2(p0.x + sz.x * k / 3, p1.y), IM_COL32(70, 70, 80, 255));
        }
        if (st.tex) dl->AddImage((ImTextureID)(intptr_t)st.tex, p0, p1);
    }
    ImGui::Dummy(sz);
    ImGui::End();
}

void drawAnalyzerPanel(App& app, UiState& ui) {
    (void)app;
    if (!ui.showAnalyzer) return;
    ImGui::SetNextWindowSize(ImVec2(430, 220), ImGuiCond_FirstUseEver);
    if (ImGuiWindow* vw = ImGui::FindWindowByName("Viewer"))  // first time: the viewer's bottom left corner
        ImGui::SetNextWindowPos(ImVec2(vw->Pos.x + 10, vw->Pos.y + vw->Size.y - 230), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Pixel Analyzer", &ui.showAnalyzer)) {
        ImGui::End();
        return;
    }
    ViewerState& v = ui.viewer;
    const Box& b = v.analyzeBox;
    const ImagePtr& im = v.res.image;
    if (b.empty()) {
        ImGui::TextWrapped("Shift+Ctrl+drag a box in the viewer: the minimum, maximum, mean and spread of each channel inside it.");
        ImGui::End();
        return;
    }
    ImGui::Text("box %d %d - %d %d  (%d x %d px)", b.x1, b.y1, b.x2, b.y2, b.width(), b.height());
    ImGui::SameLine();
    if (ImGui::SmallButton("clear")) v.analyzeBox = Box();
    if (!im) {
        ImGui::TextDisabled("nothing viewed");
        ImGui::End();
        return;
    }
    // measured at the scale the viewer rendered, every pixel of the box
    static uint64_t seenSerial = 0;
    static Box seenBox;
    static std::vector<std::string> names;
    static std::vector<double> mn, mx, mean, sd;
    static long count = 0;
    if (seenSerial != v.res.serial || !(seenBox == b)) {
        seenSerial = v.res.serial;
        seenBox = b;
        const double s = v.res.scale;
        const Box sb((int)std::floor(b.x1 * s), (int)std::floor(b.y1 * s), std::max((int)std::floor(b.x1 * s) + 1, (int)std::ceil(b.x2 * s)),
                     std::max((int)std::floor(b.y1 * s) + 1, (int)std::ceil(b.y2 * s)));
        names.clear();
        std::vector<int> idx;
        for (const char* c : {"R", "G", "B", "A"})
            if (int i = im->ch(c); i >= 0) names.push_back(c), idx.push_back(i);
        const bool lum = im->ch("R") >= 0 && im->ch("G") >= 0 && im->ch("B") >= 0;
        if (lum) names.push_back("luma");
        const size_t n = names.size();
        mn.assign(n, 1e30), mx.assign(n, -1e30), mean.assign(n, 0), sd.assign(n, 0);
        std::vector<double> sq(n, 0);
        count = 0;
        const Box in = sb.intersect(im->bounds);
        for (int y = in.y1; y < in.y2; ++y)
            for (int x = in.x1; x < in.x2; ++x) {
                const float* p = im->px(x, y);
                for (size_t k = 0; k < n; ++k) {
                    double val = k < idx.size() ? p[idx[k]] : 0.2126 * p[im->ch("R")] + 0.7152 * p[im->ch("G")] + 0.0722 * p[im->ch("B")];
                    mn[k] = std::min(mn[k], val), mx[k] = std::max(mx[k], val), mean[k] += val, sq[k] += val * val;
                }
                ++count;
            }
        for (size_t k = 0; k < n && count; ++k) {
            mean[k] /= count;
            sd[k] = std::sqrt(std::max(0.0, sq[k] / count - mean[k] * mean[k]));
        }
    }
    if (!count) {
        ImGui::TextDisabled("the box is outside the image");
        ImGui::End();
        return;
    }
    ImGui::TextDisabled("%ld pixels at %s scale, frame %g, linear values", count, v.res.scale < 1 ? "the viewer's reduced" : "full", v.res.frame);
    if (ImGui::BeginTable("stats", 5, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders)) {
        for (const char* h : {"", "min", "max", "mean", "std dev"}) ImGui::TableSetupColumn(h);
        ImGui::TableHeadersRow();
        const ImVec4 tint[] = {ImVec4(1, .45f, .45f, 1), ImVec4(.5f, 1, .5f, 1), ImVec4(.55f, .7f, 1, 1), ImVec4(.85f, .85f, .85f, 1)};
        for (size_t k = 0; k < names.size(); ++k) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            const int ti = names[k] == "R" ? 0 : names[k] == "G" ? 1 : names[k] == "B" ? 2 : 3;
            ImGui::TextColored(tint[ti], "%s", names[k].c_str());
            const double vals[4] = {mn[k], mx[k], mean[k], sd[k]};
            for (int c = 0; c < 4; ++c) {
                ImGui::TableSetColumnIndex(c + 1);
                ImGui::Text("%.5f", vals[c]);
            }
        }
        ImGui::EndTable();
    }
    ImGui::End();
}

}  // namespace strata::ui
