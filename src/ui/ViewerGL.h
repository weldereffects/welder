// GPU display transform for the viewer.
//
// The viewer uploads the rendered float pixels once; exposure, gamma, the
// channel view and the sRGB encode then run in a fragment shader, so changing
// any of them costs nothing on the CPU and never waits for a render.
#pragma once

#include <cstdint>
#include <memory>

#include "color/Color.h"
#include "imgui.h"

namespace strata::ui {

struct DisplayParams {
    float gain = 1.0f;   // 2^fstop
    float gamma = 1.0f;
    float saturation = 1.0f;  // 0 grey, 1 as it is (colour view only)
    int channel = 0;     // 0 RGBA, 1 R, 2 G, 3 B, 4 A, 5 luminance
    int matte = 0;       // 1: alpha drawn as a red overlay (M)
    int raw = 0;         // 1: the RGB is data (a matte): no display transform, like the alpha channel always
    int paint = 0;       // a stroke's preview, blended over the picture by the vertex alpha: 1 paint (paintRGB),
                         // 2 dodge, 3 burn, 4 blur, 5 sharpen (paintFx: effect, tone range 0-3, radius in texels),
                         // 6 clone (the picture at paintXfU/V . (uv, 1): where the clone takes it from)
    float paintRGB[3] = {0, 0, 0};
    float paintFx[3] = {1, 0, 1};
    float paintXfU[3] = {1, 0, 0}, paintXfV[3] = {0, 1, 0};  // clone: destination uv -> source uv
    // clone / reveal from another picture than the one shown (bg, bg1, another frame, #225): its texture,
    // which paintXfU/V then index (0: the source is the shown picture itself)
    unsigned int paintSrcTex = 0;
    // A/B compare: 1 wipe, 2 over, 3 under, 4 minus, 5 difference with compareTex (the B picture, the
    // same size as the texture drawn). A wipe shows B where wipe . (px, py, 1) > 0, in texels.
    int compare = 0;
    unsigned int compareTex = 0;
    float wipe[3] = {1, 0, 0};
    float wipeMix = 1;
    // OCIO display transform (working space -> display / view); null: plain sRGB encode
    std::shared_ptr<const color::GpuShader> ocio;
};

// Load the GL entry points the shader needs. Call once with a current context.
bool viewerGLInit();

// Upload RGBA float pixels (row 0 = bottom). Reuses the texture when the size matches.
void viewerUploadFloat(unsigned int& tex, int& texW, int& texH, int w, int h, const float* rgba);
// The same from half floats (an RGBA16F texture): playback frames straight from the half cache.
void viewerUploadHalf(unsigned int& tex, int& texW, int& texH, int w, int h, const uint16_t* rgba);

// Make the next draws in `dl` use each texture's own filter (GL_NEAREST etc.) instead of
// the ImGui backend's linear sampler. Follow with ImDrawCallback_ResetRenderState.
void useTextureFilter(ImDrawList* dl);

// Draw `tex` over [p0, p1] (screen space, p0 = top-left) with the display
// transform, using UVs uv0 -> uv1. Adds ImGui draw callbacks around the image.
void viewerDrawImage(ImDrawList* dl, unsigned int tex, ImVec2 p0, ImVec2 p1, ImVec2 uv0, ImVec2 uv1,
                     const DisplayParams& d);

// Draw primitives with `tex` through the display transform (vertex alpha is the coverage): the
// calls between Begin and End use it. For previews made of the viewer's own pixels (a clone stroke).
void viewerBeginDisplay(ImDrawList* dl, unsigned int tex, const DisplayParams& d);
void viewerEndDisplay(ImDrawList* dl);

}  // namespace strata::ui
