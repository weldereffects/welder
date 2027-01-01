// Spatial filters: Blur, Sharpen, Dilate, Erode, EdgeBlur.
#include <cmath>
#include <algorithm>
#include <cstring>
#include <limits>

#include <map>

#include "../core/Parallel.h"
#include <optional>
#include "../gpu/Gpu.h"
#include "Masked.h"
#include "NodeUtils.h"

namespace strata {

namespace {

// Build a normalized 1D kernel for the given blur size (pixels).
// size is treated as the full width at half maximum of the Gaussian;
// TODO: calibrate against the classic Blur so imported scripts match exactly.
std::vector<float> kernel1D(double size, const std::string& type) {
    if (size <= 0.0) return {1.0f};
    std::vector<float> k;
    if (type == "box") {
        int r = (int)std::floor(size / 2.0);
        double frac = size / 2.0 - r;  // partial weight at the ends for fractional sizes
        for (int i = -r - 1; i <= r + 1; ++i) {
            double w = std::abs(i) <= r ? 1.0 : frac;
            k.push_back((float)w);
        }
    } else if (type == "triangle") {
        double hw = size / 2.0;
        int r = (int)std::ceil(hw);
        for (int i = -r; i <= r; ++i) k.push_back((float)std::max(0.0, 1.0 - std::abs(i) / (hw + 1e-9)));
    } else if (type == "quadratic") {  // the classic quadratic: a B-spline bump
        double hw = size / 2.0;
        int r = (int)std::ceil(hw);
        for (int i = -r; i <= r; ++i) {
            double t = 1.5 * std::abs(i) / (hw + 1e-9);
            k.push_back((float)(t < 0.5 ? 0.75 - t * t : t < 1.5 ? 0.5 * (1.5 - t) * (1.5 - t) : 0.0));
        }
    } else {  // gaussian
        double sigma = size / 2.354820045;
        int r = std::max(1, (int)std::ceil(3.0 * sigma));
        for (int i = -r; i <= r; ++i) k.push_back((float)std::exp(-0.5 * (i * i) / (sigma * sigma)));
    }
    double sum = 0;
    for (float w : k) sum += w;
    for (float& w : k) w = (float)(w / sum);
    return k;
}

// One axis of a blur: an explicit kernel for small sizes, or (for large
// gaussians) a recursive Young-van Vliet filter whose cost per pixel does not
// grow with the blur size, which keeps big blurs interactive.
struct Blur1D {
    std::vector<float> kernel;  // explicit kernel (used when !iir)
    bool iir = false;
    double B = 0, b1 = 0, b2 = 0, b3 = 0;  // recursive coefficients (normalised by b0)
    int radius = 0;                         // total reach on each side

    static Blur1D make(double size, const std::string& type) {
        Blur1D b;
        double sigma = size / 2.354820045;
        if (type == "gaussian" && sigma > 8.0) {
            // I. Young, L. van Vliet, "Recursive implementation of the Gaussian filter" (1995).
            double q = 0.98711 * sigma - 0.96330;
            double b0 = 1.57825 + 2.44413 * q + 1.4281 * q * q + 0.422205 * q * q * q;
            b.b1 = (2.44413 * q + 2.85619 * q * q + 1.26661 * q * q * q) / b0;
            b.b2 = -(1.4281 * q * q + 1.26661 * q * q * q) / b0;
            b.b3 = (0.422205 * q * q * q) / b0;
            b.B = 1.0 - (b.b1 + b.b2 + b.b3);
            b.iir = true;
            b.radius = (int)std::ceil(7.0 * sigma);  // the recursive response has heavier tails than a true gaussian
            return b;
        }
        b.kernel = kernel1D(size, type);
        b.radius = (int)b.kernel.size() / 2;
        return b;
    }

    // Filter `count` interleaved vectors of `stride` floats. `in` holds
    // count + 2*radius entries (radius of padding on each side); `out` gets count.
    void apply(const float* in, float* out, int count, int stride, std::vector<double>& w) const {
        const size_t S = (size_t)stride;
        if (!iir) {
            std::fill(out, out + (size_t)count * S, 0.0f);
            for (size_t k = 0; k < kernel.size(); ++k) {
                const float wk = kernel[k];
                const float* l = in + k * S;
                for (size_t i = 0; i < (size_t)count * S; ++i) out[i] += wk * l[i];
            }
            return;
        }
        const int len = count + 2 * radius;
        // Causal pass (history before the line is zero: data further than
        // `radius` contributes < 0.01%).
        // Three zero entries of history on each side avoid branches in the loops.
        w.assign((size_t)(len + 6) * S, 0.0);
        double* base = w.data() + 3 * S;
        for (int i = 0; i < len; ++i) {
            double* wi = base + (size_t)i * S;
            const float* x = in + (size_t)i * S;
            const double *w1 = wi - S, *w2 = wi - 2 * S, *w3 = wi - 3 * S;
            for (size_t c = 0; c < S; ++c) wi[c] = B * x[c] + b1 * w1[c] + b2 * w2[c] + b3 * w3[c];
        }
        // Anti-causal pass, in place.
        for (int i = len - 1; i >= 0; --i) {
            double* wi = base + (size_t)i * S;
            const double *y1 = wi + S, *y2 = wi + 2 * S, *y3 = wi + 3 * S;
            for (size_t c = 0; c < S; ++c) wi[c] = B * wi[c] + b1 * y1[c] + b2 * y2[c] + b3 * y3[c];
        }
        for (int i = 0; i < count; ++i) {
            const double* src = base + (size_t)(i + radius) * S;
            float* o = out + (size_t)i * S;
            for (size_t c = 0; c < S; ++c) o[c] = (float)src[c];
        }
    }
};

// Separable blur of `src` producing `out.bounds`, on the channels in idx.
// `src` may be any size; pixels outside it count as zero (black outside the bbox).
// The two passes on the GPU (explicit kernels only; the recursive gaussian stays
// on the CPU): rows into a temporary, then columns, as convolve() does.
bool gpuSeparable(const Image& src, Image& out, const Blur1D& bx, const Blur1D& by, const std::vector<int>& idx,
                  const std::vector<int>& smap) {
    if (bx.iir || by.iir || bx.kernel.empty() || by.kernel.empty() || idx.size() > 16 || !gpu::available()) return false;
    const int rx = bx.radius, ry = by.radius, ns = (int)idx.size();
    const int W = out.bounds.width(), OH = out.bounds.height(), H = OH + 2 * ry;
    if ((double)W * H * (bx.kernel.size() + by.kernel.size()) * ns < 1e6) return false;  // small: the CPU
    struct Push {
        int sw, sh, sn, ow, oh, on, offx, offy, dx, dy, ntaps;
    };
    // rows: tmp(x, r) = sum w[k] * src(out.x1 - rx + x + k, out.y1 - ry + r)
    std::vector<float> tmp((size_t)W * H * ns);
    Push h{src.bounds.width(), src.bounds.height(), src.nch(), W, H, ns, out.bounds.x1 - rx - src.bounds.x1,
           out.bounds.y1 - ry - src.bounds.y1, 1, 0, (int)bx.kernel.size()};
    if (!gpu::run("sep_conv",
                  {{src.data.data(), src.data.size() * sizeof(float)}, {bx.kernel.data(), bx.kernel.size() * sizeof(float)},
                   {smap.data(), smap.size() * sizeof(int)}},
                  {{tmp.data(), tmp.size() * sizeof(float)}}, &h, sizeof h, (uint32_t)(W + 15) / 16, (uint32_t)(H + 15) / 16))
        return false;
    // columns: col(x, y) = sum w[k] * tmp(x, y + k)
    std::vector<int> ident(ns);
    for (int c = 0; c < ns; ++c) ident[c] = c;
    std::vector<float> col((size_t)W * OH * ns);
    Push v{W, H, ns, W, OH, ns, 0, 0, 0, 1, (int)by.kernel.size()};
    if (!gpu::run("sep_conv",
                  {{tmp.data(), tmp.size() * sizeof(float)}, {by.kernel.data(), by.kernel.size() * sizeof(float)},
                   {ident.data(), ident.size() * sizeof(int)}},
                  {{col.data(), col.size() * sizeof(float)}}, &v, sizeof v, (uint32_t)(W + 15) / 16, (uint32_t)(OH + 15) / 16))
        return false;
    const int n = out.nch();
    for (int y = out.bounds.y1; y < out.bounds.y2; ++y) {
        const float* r = &col[(size_t)(y - out.bounds.y1) * W * ns];
        float* o = out.row(y);
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < ns; ++c) o[(size_t)x * n + idx[c]] = r[(size_t)x * ns + c];
    }
    return true;
}

void convolve(const Image& src, Image& out, const Blur1D& bx, const Blur1D& by, const std::vector<int>& idx) {
    const int rx = bx.radius, ry = by.radius;
    const int n = out.nch(), ns = (int)idx.size();
    const int W = out.bounds.width();
    if (ns == 0 || W == 0) return;
    std::vector<int> smap(ns);
    for (int c = 0; c < ns; ++c) smap[c] = src.ch(out.channels[idx[c]]);
    // the GPU only where it pays: on a 4090 a 256-px tile of size-20 blur was slower there (0.8x),
    // the upload and readback costing more than the sums; the router times both and picks
    std::optional<gpu::Routed> rt;
    if (!bx.iir && !by.iir && !bx.kernel.empty() && !by.kernel.empty()) {
        const size_t taps = bx.kernel.size() + by.kernel.size();
        uint64_t bucket = 0;  // (cost per element shifts with the kernel size: separate timings per size range)
        while (bucket < 8 && ((size_t)8 << bucket) < taps) ++bucket;
        rt.emplace("blur", bucket, (size_t)W * out.bounds.height() * taps * (size_t)ns);
    }
    if (rt && rt->gpu()) {
        if (gpuSeparable(src, out, bx, by, idx, smap)) {
            rt->done(true);
            return;
        }
    }
    struct CpuDone {
        std::optional<gpu::Routed>& r;
        ~CpuDone() {
            if (r) r->done(false);
        }
    } cpuDone{rt};
    std::vector<double> acc;

    // Horizontal pass into tmp (rows y1-ry .. y2+ry, only the selected channels).
    const int y0 = out.bounds.y1 - ry, y1 = out.bounds.y2 + ry, H = y1 - y0;
    std::vector<float> tmp((size_t)H * W * ns, 0.0f);
    std::vector<float> line;  // one padded source row, selected channels, zero outside src
    const int lx0 = out.bounds.x1 - rx, LW = W + 2 * rx;
    for (int y = y0; y < y1; ++y) {
        float* t = &tmp[(size_t)(y - y0) * W * ns];
        if (y < src.bounds.y1 || y >= src.bounds.y2) continue;  // whole row is black
        line.assign((size_t)LW * ns, 0.0f);
        const int a = std::max(lx0, src.bounds.x1), b = std::min(lx0 + LW, src.bounds.x2);
        if (a >= b) continue;
        const float* sp = src.px(a, y);
        const int sn = src.nch();
        for (int x = a; x < b; ++x, sp += sn)
            for (int c = 0; c < ns; ++c) line[(size_t)(x - lx0) * ns + c] = smap[c] >= 0 ? sp[smap[c]] : 0.0f;
        bx.apply(line.data(), t, W, ns, acc);
    }
    // Vertical pass: treat each row of tmp as one vector of W*ns floats.
    std::vector<float> col((size_t)out.bounds.height() * W * ns);
    by.apply(tmp.data(), col.data(), out.bounds.height(), W * ns, acc);
    for (int y = out.bounds.y1; y < out.bounds.y2; ++y) {
        const float* r = &col[(size_t)(y - out.bounds.y1) * W * ns];
        float* o = out.row(y);
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < ns; ++c) o[(size_t)x * n + idx[c]] = r[(size_t)x * ns + c];
    }
}

// How a blur is computed at a given render scale. Large blurs run on a
// box-filtered copy (factor f) and are scaled back up with bilinear filtering,
// like the classic Blur "quality" knob: blurs bigger than `quality` pixels are done
// at reduced resolution, which is visually equivalent and far cheaper.
struct BlurPlan {
    int f = 1;          // reduction factor (1 = full resolution)
    Blur1D bx, by;      // at reduced resolution
    int reachX = 0, reachY = 0;  // full-resolution reach on each side
};

// A copy of `src` where every pixel outside `valid` takes the value of the
// nearest pixel inside it (src itself if nothing lies outside).
ImagePtr edgeClamped(const ImagePtr& src, const Box& valid) {
    const Box& B = src->bounds;
    Box in = B.intersect(valid);
    if (in.empty() || (in.x1 == B.x1 && in.y1 == B.y1 && in.x2 == B.x2 && in.y2 == B.y2)) return src;
    auto img = std::make_shared<Image>(*src);
    const size_t n = img->channels.size();
    for (int y = B.y1; y < B.y2; ++y) {
        const int sy = std::clamp(y, in.y1, in.y2 - 1);
        float* o = img->row(y);
        const float* r = src->row(sy);
        for (int x = B.x1; x < B.x2; ++x) {
            if (y == sy && x >= in.x1 && x < in.x2) continue;
            const int sx = std::clamp(x, in.x1, in.x2 - 1);
            std::memcpy(o + (size_t)(x - B.x1) * n, r + (size_t)(sx - B.x1) * n, n * sizeof(float));
        }
    }
    return img;
}

class BlurBase : public Node {
public:
    virtual std::array<double, 2> defaultSize() const { return {0, 0}; }  // with no size in the comp's file: what the panel shows
    LayerDrop layerDrop() const override { return LayerDrop::Through; }
    bool gpuTileCandidate() const override { return true; }  // big tiles while the GPU takes its work
    int maxInputs() const override { return 2; }
    std::string inputLabel(int i) const override { return i == 1 ? "mask" : ""; }
    // Size is in full-resolution pixels; scaled to the render scale here.
    BlurPlan plan(double fr, double sc, double par) const {
        auto s = params.vec<2>("size", fr, defaultSize());
        std::string type = params.str("filter", "gaussian");
        double sx = std::max(0.0, s[0] * sc / par), sy = std::max(0.0, s[1] * sc);
        double q = params.num("quality", fr, 15.0);
        BlurPlan p;
        double big = std::max(sx, sy);
        if (q > 0 && big > q) p.f = std::min(64, 1 << (int)std::ceil(std::log2(big / q)));
        p.bx = Blur1D::make(sx / p.f, type);
        p.by = Blur1D::make(sy / p.f, type);
        if (p.f == 1) {
            p.reachX = p.bx.radius;
            p.reachY = p.by.radius;
        } else {  // reduced radius + bilinear neighbour, in full pixels
            p.reachX = (p.bx.radius + 2) * p.f;
            p.reachY = (p.by.radius + 2) * p.f;
        }
        return p;
    }
    std::pair<int, int> radius(Engine& e, double fr) const {
        BlurPlan p = plan(fr, e.scale(), pixelAspect(e, this, fr));
        return {p.reachX, p.reachY};
    }
    Box roi(Engine& e, int, const Box& req, double f) override {
        auto [rx, ry] = radius(e, f);
        return req.pad(rx, ry);
    }
    int identityInput(double f) override {
        auto s = params.vec<2>("size", f, defaultSize());
        return (s[0] <= 0 && s[1] <= 0) ? 0 : -1;
    }

protected:
    // Fill `out` with the blurred input on the selected channels; returns the
    // un-blurred source for mixing.
    // With `clampEdges`, pixels outside the input's bbox repeat its nearest edge
    // pixel instead of reading as black, so the frame edge isn't treated as a
    // hard edge (Sharpen would otherwise draw a bright rim round the frame).
    // With Edges::Frame (Blur's "extend", #200) only the frame edge repeats: outside the format, or
    // the bbox where it reaches past the format; inside the frame, black stays black.
    enum class Edges { Black, Bbox, Frame };
    ImagePtr blurInto(RenderArgs& a, Image& out, std::vector<int>& idx, const std::string& defSel = "all",
                      Edges clampEdges = Edges::Black) {
        BlurPlan p = plan(a.frame, a.engine.scale(), pixelAspect(a.engine, this, a.frame));
        const Box& R = a.region;
        Box valid;
        if (clampEdges == Edges::Bbox) valid = a.engine.dod(input(0), a.frame);
        else if (clampEdges == Edges::Frame)  // the format, or past it where the picture has overscan
            valid = nodeFormat(a.engine, this, input(0), a.frame).box().unite(a.engine.dod(input(0), a.frame));
        auto clamp = [&](ImagePtr src) { return valid.empty() ? src : edgeClamped(src, valid); };
        if (p.f == 1) {
            ImagePtr src = clamp(a.fetch(input(0), R.pad(p.bx.radius, p.by.radius)));
            out.copyFrom(*src);
            selectChannels(out, defSel, idx);
            convolve(*src, out, p.bx, p.by, idx);
            return src;
        }
        const int f = p.f;
        auto fdiv = [](int v, int d) { return v >= 0 ? v / d : -((-v + d - 1) / d); };
        // Reduced pixels needed for bilinear reconstruction of R, then their blur support.
        Box red(fdiv(R.x1, f) - 1, fdiv(R.y1, f) - 1, fdiv(R.x2 - 1, f) + 2, fdiv(R.y2 - 1, f) + 2);
        Box redSrc = red.pad(p.bx.radius, p.by.radius);
        Box full(redSrc.x1 * f, redSrc.y1 * f, redSrc.x2 * f, redSrc.y2 * f);  // block-aligned, so tiles agree
        ImagePtr src = clamp(a.fetch(input(0), full));
        out.copyFrom(*src);
        selectChannels(out, defSel, idx);
        if (idx.empty()) return src;
        auto small = downsample(*src, 1.0 / f);
        Image blurred(red, out.channels);
        convolve(*small, blurred, p.bx, p.by, idx);
        // Bilinear upsample: full pixel centre x+0.5 sits at reduced coordinate (x+0.5)/f - 0.5.
        const int n = out.nch(), bn = blurred.nch();
        std::vector<int> x0s(R.width());
        std::vector<float> txs(R.width());
        for (int x = R.x1; x < R.x2; ++x) {
            double u = (x + 0.5) / f - 0.5;
            int X = (int)std::floor(u);
            x0s[x - R.x1] = X;
            txs[x - R.x1] = (float)(u - X);
        }
        for (int y = R.y1; y < R.y2; ++y) {
            double v = (y + 0.5) / f - 0.5;
            int Y = (int)std::floor(v);
            float ty = (float)(v - Y);
            const float* r0 = blurred.row(Y);
            const float* r1 = blurred.row(Y + 1);
            float* o = out.row(y);
            for (int x = 0; x < R.width(); ++x, o += n) {
                const size_t i0 = (size_t)(x0s[x] - red.x1) * bn, i1 = i0 + bn;
                const float tx = txs[x];
                for (int c : idx) {
                    float top = r0[i0 + c] + (r0[i1 + c] - r0[i0 + c]) * tx;
                    float bot = r1[i0 + c] + (r1[i1 + c] - r1[i0 + c]) * tx;
                    o[c] = top + (bot - top) * ty;
                }
            }
        }
        return src;
    }

    void selectChannels(const Image& out, const std::string& defSel, std::vector<int>& idx) const {
        ChannelSet sel = parseChannels(params, "channels", defSel, out.channels);
        for (auto& c : sel)
            if (out.ch(c) >= 0) idx.push_back(out.ch(c));
    }
};

// Blur: size [x,y] (scalar broadcasts), filter ("gaussian"|"box"|"triangle"),
// channels, crop (clip the expanded bbox to the format), mix, mask (input 1).
class BlurNode : public BlurBase {
public:
    Box dod(Engine& e, double f) override {
        auto [rx, ry] = radius(e, f);
        Box b = e.dod(input(0), f).pad(rx, ry);
        if (params.flag("crop", true)) b = b.intersect(nodeFormat(e, this, input(0), f).box().unite(e.dod(input(0), f)));
        return b;
    }
    void render(RenderArgs& a, Image& out) override {
        std::vector<int> idx;
        // extend only with crop on: uncropped, the blur spreads out past the frame and fades as it always did
        const bool extend = params.flag("crop", true) && params.str("edges", "extend") != "black";
        ImagePtr src = blurInto(a, out, idx, "all", extend ? Edges::Frame : Edges::Black);
        MaskMix mm = MaskMix::setup(a, this, 1);
        if (!mm.active()) return;
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y)
            for (int x = out.bounds.x1; x < out.bounds.x2; ++x) {
                float w = mm.weight(x, y);
                float* o = out.px(x, y);
                for (int i : idx) o[i] = lerpf(src->at(x, y, src->ch(out.channels[i])), o[i], w);
            }
    }
};

// Sharpen (unsharp mask): amount, size, channels (default rgb).
class SharpenNode : public BlurBase {
public:
    std::array<double, 2> defaultSize() const override { return {3, 3}; }  // (#267: 0 here made a new one do nothing)
    void render(RenderArgs& a, Image& out) override {
        std::vector<int> idx;
        ImagePtr src = blurInto(a, out, idx, "rgb", Edges::Bbox);
        float amount = (float)params.num("amount", a.frame, 1.0);
        MaskMix mm = MaskMix::setup(a, this, 1);
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y)
            for (int x = out.bounds.x1; x < out.bounds.x2; ++x) {
                float* o = out.px(x, y);
                float w = mm.active() ? mm.weight(x, y) : 1.0f;
                for (int i : idx) {
                    float s = src->at(x, y, src->ch(out.channels[i]));
                    o[i] = s + (s - o[i]) * amount * w;
                }
            }
    }
};

// Running max (grow) or min over windows of 2r+1 entries, van Herk / Gil-Werman:
// three comparisons per entry at any radius. `in` holds count + 2r vectors of
// `stride` floats; `out` gets count.
void runningExtreme(const float* in, float* out, int count, int stride, int r, bool grow, std::vector<float>& g,
                    std::vector<float>& h) {
    const int w = 2 * r + 1, len = count + 2 * r;
    const size_t S = (size_t)stride;
    g.resize((size_t)len * S);
    h.resize((size_t)len * S);
    auto pick = [grow](float a, float b) { return grow ? std::max(a, b) : std::min(a, b); };
    for (int b0 = 0; b0 < len; b0 += w) {
        const int b1 = std::min(len, b0 + w);
        std::memcpy(&g[(size_t)b0 * S], in + (size_t)b0 * S, S * sizeof(float));
        for (int i = b0 + 1; i < b1; ++i)
            for (size_t c = 0; c < S; ++c) g[i * S + c] = pick(g[(i - 1) * S + c], in[i * S + c]);
        std::memcpy(&h[(size_t)(b1 - 1) * S], in + (size_t)(b1 - 1) * S, S * sizeof(float));
        for (int i = b1 - 2; i >= b0; --i)
            for (size_t c = 0; c < S; ++c) h[i * S + c] = pick(h[(i + 1) * S + c], in[i * S + c]);
    }
    for (int i = 0; i < count; ++i)
        for (size_t c = 0; c < S; ++c) out[i * S + c] = pick(h[i * S + c], g[(i + 2 * r) * S + c]);
}

// Dilate: size (px, full resolution; positive grows / max, negative shrinks / min),
// channels (default all). Square kernel, separable.
class DilateNode : public Node {
public:
    int r(double f, double sc) const { return (int)std::lround(params.num("size", f, 0) * sc); }
    int identityInput(double f) override { return std::lround(params.num("size", f, 0)) == 0 ? 0 : -1; }
    Box dod(Engine& e, double f) override {
        int s = std::abs(r(f, e.scale()));
        return r(f, e.scale()) > 0 ? e.dod(input(0), f).pad(s, s) : e.dod(input(0), f);
    }
    Box roi(Engine& e, int, const Box& req, double f) override {
        int s = std::abs(r(f, e.scale()));
        return req.pad(s, s);
    }
    void render(RenderArgs& a, Image& out) override {
        const int s = r(a.frame, a.engine.scale());
        const int rad = std::abs(s);
        const bool grow = s > 0;
        const Box& R = a.region;
        ImagePtr src = a.fetch(input(0), R.pad(rad, rad));
        out.copyFrom(*src);
        if (rad == 0) return;
        ChannelSet sel = parseChannels(params, "channels", "all", out.channels);
        std::vector<int> oc, scs;
        for (auto& cn : sel)
            if (out.ch(cn) >= 0 && src->ch(cn) >= 0) {
                oc.push_back(out.ch(cn));
                scs.push_back(src->ch(cn));
            }
        const int ns = (int)oc.size();
        if (!ns) return;
        const int W = R.width(), H = R.height(), LW = W + 2 * rad, TH = H + 2 * rad;
        const int sn = src->nch();
        std::vector<float> line((size_t)LW * ns), tmp((size_t)TH * W * ns), g, hb, col((size_t)H * W * ns);
        // Rows (src covers R padded on all sides, so no bounds checks are needed).
        for (int j = 0; j < TH; ++j) {
            const float* sp = src->px(R.x1 - rad, R.y1 - rad + j);
            for (int x = 0; x < LW; ++x, sp += sn)
                for (int c = 0; c < ns; ++c) line[(size_t)x * ns + c] = sp[scs[c]];
            runningExtreme(line.data(), &tmp[(size_t)j * W * ns], W, ns, rad, grow, g, hb);
        }
        // Columns: each row of tmp is one vector of W*ns floats.
        runningExtreme(tmp.data(), col.data(), H, W * ns, rad, grow, g, hb);
        const int n = out.nch();
        for (int y = 0; y < H; ++y) {
            const float* cp = &col[(size_t)y * W * ns];
            float* o = out.row(R.y1 + y);
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < ns; ++c) o[(size_t)x * n + oc[c]] = cp[(size_t)x * ns + c];
        }
    }
};

// The running min (grow = false) or max of `ch` of `src` over a square (or disc) of radius r
// around each pixel of `target`; src must cover target padded by r. Row-major, target-sized.
// par: the picture's pixel aspect. The footprint is that much narrower in pixels, so it's square (or
// round) on the picture as shown; part of a pixel at its sides counts by that part. src must then
// cover ceil(r / par) across.
std::vector<float> extremeOf(const Image& src, int ch, const Box& target, int r, bool grow, bool disc, double par = 1) {
    const int W = target.width(), H = target.height();
    std::vector<float> out((size_t)W * H);
    if (W <= 0 || H <= 0) return out;
    const int rx = (int)std::ceil(r / par);
    const int LW = W + 2 * rx, TH = H + 2 * r, sn = src.nch();
    std::vector<float> line(LW), g, hb, wider(W);
    auto rowsAt = [&](int half) {  // every source row's running extreme at half-width half / par
        const double hw = half / par;
        const int w = std::min(rx, (int)std::floor(hw + 1e-6));
        const float part = hw - w > 1e-6 && w < rx ? (float)(hw - w) : 0.0f;
        std::vector<float> rows((size_t)TH * W);
        for (int j = 0; j < TH; ++j) {
            const float* sp = src.px(target.x1 - rx, target.y1 - r + j);
            for (int x = 0; x < LW; ++x, sp += sn) line[x] = sp[ch];
            float* row = &rows[(size_t)j * W];
            runningExtreme(line.data() + (rx - w), row, W, 1, w, grow, g, hb);
            if (part > 0) {
                runningExtreme(line.data() + (rx - w - 1), wider.data(), W, 1, w + 1, grow, g, hb);
                for (int x = 0; x < W; ++x) row[x] = lerpf(row[x], wider[x], part);
            }
        }
        return rows;
    };
    if (r == 0) {
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) out[(size_t)y * W + x] = src.px(target.x1 + x, target.y1 + y)[ch];
        return out;
    }
    if (!disc) {
        std::vector<float> rows = rowsAt(r);
        runningExtreme(rows.data(), out.data(), H, W, r, grow, g, hb);
        return out;
    }
    // a disc: each row offset dy takes the row extreme over its chord's half-width
    std::map<int, std::vector<float>> byWidth;
    std::fill(out.begin(), out.end(), grow ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity());
    for (int dy = -r; dy <= r; ++dy) {
        const int w = (int)std::floor(std::sqrt((double)r * r - (double)dy * dy) + 1e-6);
        auto it = byWidth.find(w);
        if (it == byWidth.end()) it = byWidth.emplace(w, rowsAt(w)).first;
        const std::vector<float>& rows = it->second;
        for (int y = 0; y < H; ++y) {
            const float* rp = &rows[(size_t)(y + r + dy) * W];
            float* o = &out[(size_t)y * W];
            for (int x = 0; x < W; ++x) o[x] = grow ? std::max(o[x], rp[x]) : std::min(o[x], rp[x]);
        }
    }
    return out;
}

// Erode: shrinks (size > 0) or grows (size < 0) the chosen channels by a fractional number of
// pixels, with a square or round footprint, then softens the result by `blur`. Sizes are in pixels up
// and down, and the same distance across on the picture as shown (#255).
class ErodeNode : public Node {
public:
    int maxInputs() const override { return 2; }
    std::string inputLabel(int i) const override { return i == 1 ? "mask" : ""; }
    double amount(double f, double sc) const { return params.num("size", f, 1) * sc; }
    double softness(double f, double sc) const { return std::max(0.0, params.num("blur", f, 0) * sc); }
    int reach(double f, double sc) const { return (int)std::ceil(std::fabs(amount(f, sc))) + (int)std::ceil(softness(f, sc) * 1.5) + 1; }
    int identityInput(double f) override { return params.num("size", f, 1) == 0 && params.num("blur", f, 0) <= 0 ? 0 : -1; }
    int reachAcross(Engine& e, double f) const {
        const double par = pixelAspect(e, this, f), sc = e.scale();
        return (int)std::ceil(std::ceil(std::fabs(amount(f, sc))) / par) + (int)std::ceil(softness(f, sc) / par * 1.5) + 1;
    }
    Box dod(Engine& e, double f) override {
        Box b = e.dod(input(0), f);
        return amount(f, e.scale()) < 0 || softness(f, e.scale()) > 0 ? b.pad(reachAcross(e, f), reach(f, e.scale())) : b;
    }
    Box roi(Engine& e, int idx, const Box& req, double f) override {
        if (idx == 1) return req;
        return req.pad(reachAcross(e, f), reach(f, e.scale()));
    }
    void render(RenderArgs& a, Image& out) override {
        const double sc = a.engine.scale(), s = amount(a.frame, sc), soft = softness(a.frame, sc);
        const double par = pixelAspect(a.engine, this, a.frame);
        const bool grow = s < 0, disc = params.str("shape", "circle") == "circle";
        const double mag = std::fabs(s);
        const int r0 = (int)std::floor(mag), r1 = (int)std::ceil(mag);
        const double t = mag - r0;
        const int bp = soft > 0 ? (int)std::ceil(soft * 1.5) + 1 : 0, bpx = soft > 0 ? (int)std::ceil(soft / par * 1.5) + 1 : 0;
        const Box R = a.region, RR = R.pad(bpx, bp);
        ImagePtr src = a.fetch(input(0), RR.pad((int)std::ceil(r1 / par), r1));
        out.copyFrom(*src);
        ChannelSet sel = parseChannels(params, "channels", "alpha", out.channels);
        // the eroded channels over RR, then (with blur) softened down to R
        Image er(RR, out.channels);
        er.copyFrom(*src);
        std::vector<int> idx;
        for (auto& cn : sel) {
            const int oc = out.ch(cn), sc2 = src->ch(cn);
            if (oc < 0 || sc2 < 0) continue;
            idx.push_back(oc);
            std::vector<float> e0 = extremeOf(*src, sc2, RR, r0, grow, disc, par), e1;
            if (t > 1e-6) e1 = extremeOf(*src, sc2, RR, r1, grow, disc, par);
            const int W = RR.width(), n = er.nch();
            for (int y = 0; y < RR.height(); ++y) {
                float* o = er.row(RR.y1 + y);
                for (int x = 0; x < W; ++x) {
                    float v = e0[(size_t)y * W + x];
                    if (!e1.empty()) v = lerpf(v, e1[(size_t)y * W + x], (float)t);
                    o[(size_t)x * n + oc] = v;
                }
            }
        }
        Image res(R, out.channels);
        res.copyFrom(er);
        if (soft > 0 && !idx.empty()) blurSum(er, res, {roundBlur(soft, par)}, idx);
        MaskMix mm = MaskMix::setup(a, this, 1);
        for (int y = R.y1; y < R.y2; ++y)
            for (int x = R.x1; x < R.x2; ++x) {
                float* o = out.px(x, y);
                const float* v = res.px(x, y);
                const float w = mm.active() ? mm.weight(x, y) : 1.0f;
                for (int i : idx) o[i] = lerpf(o[i], v[i], w);
            }
    }
};

// EdgeBlur: blurs the image only along the edges of a matte (by default the image's own
// alpha) - softening a hard cut-out's outline without touching its inside.
//   size: the blur (px); edge_mult: how wide the edge band is, in sizes; edge_matte: the
//   channel whose edges count; mix / mask as usual.
class EdgeBlurNode : public Node {
public:
    int maxInputs() const override { return 3; }
    std::string inputLabel(int i) const override { return i == 1 ? "matte" : i == 2 ? "mask" : ""; }
    double size(double f, double sc) const { return std::max(0.0, params.num("size", f, 3) * sc); }
    int band(double f, double sc) const { return (int)std::ceil(size(f, sc) * std::max(0.0, params.num("edge_mult", f, 2)) * 0.5); }
    int pad(Engine& e, double f) const {
        return (int)std::ceil(size(f, e.scale()) * aspectReach(pixelAspect(e, this, f)) * 1.5) + band(f, e.scale()) + 2;
    }
    int identityInput(double f) override { return params.num("size", f, 3) <= 0 ? 0 : -1; }
    Box dod(Engine& e, double f) override {
        const int p = (int)std::ceil(size(f, e.scale()) * aspectReach(pixelAspect(e, this, f)) * 1.5) + 1;  // the softened outline reaches out a little
        return e.dod(input(0), f).pad(p, p);
    }
    Box roi(Engine& e, int idx, const Box& req, double f) override {
        if (idx == 2) return req;
        const int p = pad(e, f);
        return req.pad(p, p);
    }
    void render(RenderArgs& a, Image& out) override {
        const double sc = a.engine.scale(), sz = size(a.frame, sc);
        const int eb = band(a.frame, sc), P = pad(a.engine, a.frame);
        const Box R = a.region;
        ImagePtr src = a.fetch(input(0), R.pad(P, P));
        out.copyFrom(*src);
        if (sz <= 0) return;
        ImagePtr matteImg = input(1) ? a.fetch(input(1), R.pad(P, P)) : src;
        const int mc = matteImg->ch(params.str("edge_matte", "A"));
        if (mc < 0) throw RenderError(name + ": no " + params.str("edge_matte", "A") + " channel for the edges");
        // the edge band: where the matte changes within `eb` pixels (max - min), softened by size / 2
        const double par = pixelAspect(a.engine, this, a.frame);
        const int bp = (int)std::ceil(sz * aspectReach(par) * 0.75) + 1;
        const Box E = R.pad(bp, bp);
        std::vector<float> hi = extremeOf(*matteImg, mc, E, eb, true, true), lo = extremeOf(*matteImg, mc, E, eb, false, true);
        Image edge(E, ChannelSet{"A"});
        for (int y = 0; y < E.height(); ++y)
            for (int x = 0; x < E.width(); ++x) {
                const size_t k = (size_t)y * E.width() + x;
                edge.px(E.x1 + x, E.y1 + y)[0] = std::clamp(hi[k] - lo[k], 0.0f, 1.0f);
            }
        Image soft(R, ChannelSet{"A"});
        blurSum(edge, soft, {roundBlur(sz * 0.5, par)}, {0});
        // the blurred picture
        ChannelSet sel = parseChannels(params, "channels", "all", out.channels);
        std::vector<int> idx;
        for (auto& cn : sel)
            if (out.ch(cn) >= 0) idx.push_back(out.ch(cn));
        Image blurred(R, out.channels);
        blurSum(*src, blurred, {roundBlur(sz, par)}, idx);
        MaskMix mm = MaskMix::setup(a, this, 2);
        for (int y = R.y1; y < R.y2; ++y)
            for (int x = R.x1; x < R.x2; ++x) {
                float w = std::clamp(soft.px(x, y)[0] * 1.5f, 0.0f, 1.0f);
                if (mm.active()) w *= mm.weight(x, y);
                if (w <= 0) continue;
                float* o = out.px(x, y);
                const float* b = blurred.px(x, y);
                for (int i : idx) o[i] = lerpf(o[i], b[i], w);
            }
    }
};

}  // namespace

void blurSum(const Image& src, Image& out, const std::vector<BlurTerm>& terms, const std::vector<int>& idx, double quality) {
    for (int c : idx)
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y) {
            float* o = out.row(y);
            for (int x = 0; x < out.bounds.width(); ++x) o[(size_t)x * out.nch() + c] = 0.0f;
        }
    if (idx.empty() || out.bounds.empty() || src.bounds.empty()) return;
    std::map<int, ImagePtr> reduced;  // box-reduced copies of src, by factor (shared by the terms)
    const Box& R = out.bounds;
    const int n = out.nch();
    auto fdiv = [](int v, int d) { return v >= 0 ? v / d : -((-v + d - 1) / d); };
    for (const BlurTerm& t : terms) {
        Engine::cancelPoint();  // (a glow is many blurs: an edit doesn't wait for all of them)
        if (t.w == 0) continue;
        const double sx = std::max(0.0, t.sx), sy = std::max(0.0, t.sy), big = std::max(sx, sy);
        int f = 1;
        if (quality > 0 && big > quality) f = std::min(64, 1 << (int)std::ceil(std::log2(big / quality)));
        const Blur1D bx = Blur1D::make(sx / f, "gaussian"), by = Blur1D::make(sy / f, "gaussian");
        const float w = (float)t.w;
        if (f == 1) {
            Image b(R, out.channels);
            convolve(src, b, bx, by, idx);
            for (size_t i = 0; i < out.data.size(); i += n)
                for (int c : idx) out.data[i + c] += w * b.data[i + c];
            continue;
        }
        ImagePtr& small = reduced[f];
        if (!small) small = downsample(src, 1.0 / f);
        Box red(fdiv(R.x1, f) - 1, fdiv(R.y1, f) - 1, fdiv(R.x2 - 1, f) + 2, fdiv(R.y2 - 1, f) + 2);
        Image blurred(red, out.channels);
        convolve(*small, blurred, bx, by, idx);
        const int bn = blurred.nch();
        parallelFor(R.height(), 16, [&](long r0, long r1) {
            for (int y = R.y1 + (int)r0; y < R.y1 + (int)r1; ++y) {
                const double v = (y + 0.5) / f - 0.5;
                const int Y = (int)std::floor(v);
                const float ty = (float)(v - Y);
                const float* q0 = blurred.row(Y);
                const float* q1 = blurred.row(Y + 1);
                float* o = out.row(y);
                for (int x = R.x1; x < R.x2; ++x, o += n) {
                    const double u = (x + 0.5) / f - 0.5;
                    const int X = (int)std::floor(u);
                    const float tx = (float)(u - X);
                    const size_t i0 = (size_t)(X - red.x1) * bn, i1 = i0 + bn;
                    for (int c : idx) {
                        const float top = q0[i0 + c] + (q0[i1 + c] - q0[i0 + c]) * tx;
                        const float bot = q1[i0 + c] + (q1[i1 + c] - q1[i0 + c]) * tx;
                        o[c] += w * (top + (bot - top) * ty);
                    }
                }
            }
        });
    }
}

void registerFilterNodes() {
    auto& r = NodeRegistry::instance();
    r.add("Blur", [] { return std::make_unique<BlurNode>(); });
    r.add("Sharpen", [] { return std::make_unique<SharpenNode>(); });
    r.add("Dilate", [] { return masked<DilateNode>("Dilate"); });
    r.add("Erode", [] { return std::make_unique<ErodeNode>(); });
    r.add("EdgeBlur", [] { return std::make_unique<EdgeBlurNode>(); });
}

}  // namespace strata
