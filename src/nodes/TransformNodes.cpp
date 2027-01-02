// Transform, Reformat, Crop, Position.
//
// Transforms map output pixel centres back into the input with the inverse
// matrix and resample with the selected filter. Pixel centres sit at +0.5.
#include <cmath>
#include <cstring>

#include "Cam3D.h"
#include "CameraTrackerNode.h"
#include "Lens.h"
#include "Masked.h"
#include "NodeUtils.h"
#include "NoiseLib.h"
#include <array>
#include "Sample.h"
#include "PictureMap.h"
#include "Planar.h"
#include "Scene3D.h"
#include "Track.h"
#include "ai_tracker/AITrackerNode.h"
#include "GridWarp.h"
#include "Stabilize.h"
#include <mutex>
#include <optional>
#include <set>
#include "../gpu/Gpu.h"

namespace strata {

namespace {

struct Mat3 {
    double m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    static Mat3 translate(double x, double y) { Mat3 r; r.m[0][2] = x; r.m[1][2] = y; return r; }
    static Mat3 scale(double x, double y) { Mat3 r; r.m[0][0] = x; r.m[1][1] = y; return r; }
    static Mat3 rotate(double deg) {
        Mat3 r;
        double c = std::cos(deg * M_PI / 180.0), s = std::sin(deg * M_PI / 180.0);
        r.m[0][0] = c; r.m[0][1] = -s; r.m[1][0] = s; r.m[1][1] = c;
        return r;
    }
    static Mat3 skew(double sx, double sy) { Mat3 r; r.m[0][1] = sx; r.m[1][0] = sy; return r; }
    Mat3 operator*(const Mat3& o) const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                r.m[i][j] = 0;
                for (int k = 0; k < 3; ++k) r.m[i][j] += m[i][k] * o.m[k][j];
            }
        return r;
    }
    // M meant on the picture as shown, for pixels `par` times wider than high: rotations stay rotations.
    static Mat3 asShown(const Mat3& M, double par) { return par == 1 ? M : scale(1 / par, 1) * M * scale(par, 1); }
    void apply(double x, double y, double& ox, double& oy) const {
        double w = m[2][0] * x + m[2][1] * y + m[2][2];
        if (w == 0) w = 1e-12;
        ox = (m[0][0] * x + m[0][1] * y + m[0][2]) / w;
        oy = (m[1][0] * x + m[1][1] * y + m[1][2]) / w;
    }
    double det() const {
        return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
               m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    }
    Mat3 inverse() const {
        Mat3 r;
        double d = det();
        if (std::fabs(d) < 1e-15) d = 1e-15;
        r.m[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / d;
        r.m[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / d;
        r.m[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / d;
        r.m[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / d;
        r.m[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / d;
        r.m[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / d;
        r.m[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / d;
        r.m[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / d;
        r.m[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / d;
        return r;
    }
    bool isIdentity() const {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                if (std::fabs(m[i][j] - (i == j ? 1.0 : 0.0)) > 1e-12) return false;
        return true;
    }
    bool isIntegerTranslate() const {
        return std::fabs(m[0][0] - 1) < 1e-12 && std::fabs(m[1][1] - 1) < 1e-12 && std::fabs(m[0][1]) < 1e-12 &&
               std::fabs(m[1][0]) < 1e-12 && std::fabs(m[2][0]) < 1e-12 && std::fabs(m[2][1]) < 1e-12 &&
               std::fabs(m[0][2] - std::round(m[0][2])) < 1e-9 && std::fabs(m[1][2] - std::round(m[1][2])) < 1e-9;
    }
};

Box transformBox(const Mat3& M, const Box& b, int pad) {
    if (b.empty()) return Box();
    double xs[4] = {(double)b.x1, (double)b.x2, (double)b.x1, (double)b.x2};
    double ys[4] = {(double)b.y1, (double)b.y1, (double)b.y2, (double)b.y2};
    double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
    for (int i = 0; i < 4; ++i) {
        double ox, oy;
        M.apply(xs[i], ys[i], ox, oy);
        x0 = std::min(x0, ox); y0 = std::min(y0, oy);
        x1 = std::max(x1, ox); y1 = std::max(y1, oy);
    }
    auto clampi = [](double v) { return (int)std::clamp(v, -1e8, 1e8); };
    return Box(clampi(std::floor(x0)) - pad, clampi(std::floor(y0)) - pad, clampi(std::ceil(x1)) + pad,
               clampi(std::ceil(y1)) + pad);
}

// The filter's stretch for a matrix: how much one output pixel covers in the
// input, per axis (>= 1 when shrinking).
inline SampleOpts footprint(const Mat3& inv, double x, double y) {
    double ax, ay, bx, by, cx, cy;
    inv.apply(x, y, ax, ay);
    inv.apply(x + 1, y, bx, by);
    inv.apply(x, y + 1, cx, cy);
    SampleOpts so;
    so.footX = (float)std::max(1.0, std::hypot(bx - ax, cx - ax));
    so.footY = (float)std::max(1.0, std::hypot(by - ay, cy - ay));
    return so;
}

// The GPU version of a resample (gpu/shaders/warp.comp): the same filters and
// rules as sample(). False when the GPU isn't there or the job is too small to
// be worth sending: the caller samples on the CPU.
bool gpuWarp(const Image& src, const Mat3& inv, const Filter& f, const SampleOpts& so, bool affine, const std::vector<int>& map,
             Image& out) {
    const int n = out.nch();
    if (n == 0 || n > 16 || src.bounds.empty() || out.bounds.area() < 4096 || !gpu::available() || !gpu::hasFloat64()) return false;
    const Box& sb = src.bounds;
    const Box& ob = out.bounds;
    // local coordinates on both sides keep the float maths exact enough
    const Mat3 L = Mat3::translate(-sb.x1, -sb.y1) * inv * Mat3::translate(ob.x1, ob.y1);
    struct Push {
        double m[9];
        int sw, sh, sn, ow, oh, on;
        int kind;
        float B, C;
        int lobes;
        float footX, footY;
        int flags;
        float wt;
    } pc{};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) pc.m[r * 3 + c] = L.m[r][c];
    pc.sw = sb.width();
    pc.sh = sb.height();
    pc.sn = src.nch();
    pc.ow = ob.width();
    pc.oh = ob.height();
    pc.on = n;
    pc.kind = f.kind == Filter::Impulse ? 0 : f.kind == Filter::Bilinear ? 1 : f.kind == Filter::BC ? 2 : 3;
    pc.B = f.B;
    pc.C = f.C;
    pc.lobes = f.lobes;
    pc.footX = affine ? so.footX : -1.0f;
    pc.footY = affine ? so.footY : -1.0f;
    pc.flags = (so.clamp ? 1 : 0) | (so.blackOutside ? 2 : 0);
    std::vector<int> m(map.begin(), map.end());
    return gpu::run("warp", {{src.data.data(), src.data.size() * sizeof(float)}, {m.data(), m.size() * sizeof(int)}},
                    {{out.data.data(), out.data.size() * sizeof(float)}}, &pc, sizeof pc, (uint32_t)(pc.ow + 15) / 16,
                    (uint32_t)(pc.oh + 15) / 16);
}

// Motion blur on the GPU: the average of several resamples of one source (inverse matrices
// invs), each a dispatch adding its weighted sample into the output, in one submission (the
// source goes up once). The CPU sums the same samples in the same order.
bool gpuWarpBlur(const Image& src, const std::vector<Mat3>& invs, const Filter& f, const std::vector<SampleOpts>& sos,
                 const std::vector<bool>& affine, const std::vector<int>& map, Image& out) {
    const int n = out.nch();
    if (n == 0 || n > 16 || src.bounds.empty() || out.bounds.area() < 4096 || invs.empty() || !gpu::available() || !gpu::hasFloat64())
        return false;
    const Box& sb = src.bounds;
    const Box& ob = out.bounds;
    struct Push {
        double m[9];
        int sw, sh, sn, ow, oh, on;
        int kind;
        float B, C;
        int lobes;
        float footX, footY;
        int flags;
        float wt;
    };
    static_assert(sizeof(Push) <= 128, "push constants");
    std::vector<gpu::Dispatch> ds;
    const float w = 1.0f / invs.size();
    for (size_t k = 0; k < invs.size(); ++k) {
        const Mat3 L = Mat3::translate(-sb.x1, -sb.y1) * invs[k] * Mat3::translate(ob.x1, ob.y1);
        Push pc{};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) pc.m[r * 3 + c] = L.m[r][c];
        pc.sw = sb.width();
        pc.sh = sb.height();
        pc.sn = src.nch();
        pc.ow = ob.width();
        pc.oh = ob.height();
        pc.on = n;
        pc.kind = f.kind == Filter::Impulse ? 0 : f.kind == Filter::Bilinear ? 1 : f.kind == Filter::BC ? 2 : 3;
        pc.B = f.B;
        pc.C = f.C;
        pc.lobes = f.lobes;
        pc.footX = affine[k] ? sos[k].footX : -1.0f;
        pc.footY = affine[k] ? sos[k].footY : -1.0f;
        pc.flags = (sos[k].clamp ? 1 : 0) | (sos[k].blackOutside ? 2 : 0) | 4 | (k == 0 ? 8 : 0);
        pc.wt = w;
        gpu::Dispatch d;
        std::memcpy(d.push, &pc, sizeof pc);
        d.gx = (uint32_t)(pc.ow + 15) / 16;
        d.gy = (uint32_t)(pc.oh + 15) / 16;
        ds.push_back(d);
    }
    std::vector<int> m(map.begin(), map.end());
    return gpu::runSequence("warp",
                            {{src.data.data(), nullptr, src.data.size() * sizeof(float)}, {m.data(), nullptr, m.size() * sizeof(int)},
                             {nullptr, out.data.data(), out.data.size() * sizeof(float)}},
                            ds);
}

// Shared implementation for matrix-driven nodes.
// Transforms concatenate, as is standard: a chain of them (Transform, Position,
// FourPoint, Tracker, PlanarTracker, WarpStabilize, and a Reformat at its
// end) multiplies its matrices and samples the source once, with the last
// node's filter - so stacked transforms cost one resample and don't soften
// the image at every step. The chain stops at a node with motion blur, one
// whose edges differ (black outside vs extend), a Reformat in the middle,
// or anything that isn't a transform. Disabled and do-nothing ones are
// skipped. STRATA_NO_CONCAT=1 turns it off (for comparisons).
class MatrixNode : public Node {
public:
    LayerDrop layerDrop() const override { return LayerDrop::Through; }
    bool gpuTileCandidate() const override { return true; }  // big tiles while the GPU takes its work
    virtual Mat3 matrix(Engine& e, double frame) = 0;
    // The matrices to average (motion blur: several across the shutter).
    virtual std::vector<Mat3> matrices(Engine& e, double frame) { return {matrix(e, frame)}; }
    virtual Filter filter() const { return parseFilter(params.str("filter", "cubic")); }
    virtual bool clampFilter() const { return params.flag("clamp", false); }
    virtual bool blackOutside() const { return params.flag("black_outside", true); }
    // Can a transform after this one fold this one in?
    virtual bool concatenates() const { return true; }

    int pad() const { return (int)std::ceil(filter().radius()) + 1; }

    // What this node really samples: the start of its transform chain, and its matrices with the chain's folded in.
    struct Chain {
        Node* src = nullptr;
        std::vector<Mat3> Ms;
        int folded = 0;  // transforms folded in
    };
    Chain chain(Engine& e, double frame) {
        Chain c;
        Mat3 up;  // identity: what the upstream transforms do, in order
        Node* n = input(0);
        static const bool off = std::getenv("STRATA_NO_CONCAT") != nullptr;
        for (int depth = 0; n && !off && depth < 64; ++depth) {
            if (n->bypassed(frame)) {  // disabled: passes its input through
                n = n->input((size_t)n->mainInput());
                continue;
            }
            auto* m = dynamic_cast<MatrixNode*>(n);
            if (!m || !m->concatenates() || m->blackOutside() != blackOutside()) break;
            if (m->identityInput(frame) == 0) {  // a transform that does nothing
                n = n->input(0);
                continue;
            }
            std::vector<Mat3> um = m->matrices(e, frame);
            if (um.size() != 1) break;  // motion blur: it renders on its own
            up = up * um[0];
            ++c.folded;
            n = n->input(0);
        }
        c.src = n;
        for (const Mat3& M : matrices(e, frame)) c.Ms.push_back(M * up);
        return c;
    }

    Box dod(Engine& e, double frame) override {
        Chain ch = chain(e, frame);
        Box in = ch.src ? e.dod(ch.src, frame) : Box();
        if (in.empty()) return in;
        Box r;
        for (const Mat3& M : ch.Ms) {
            Box b = M.isIntegerTranslate() ? Box(in.x1 + (int)std::lround(M.m[0][2]), in.y1 + (int)std::lround(M.m[1][2]),
                                                 in.x2 + (int)std::lround(M.m[0][2]), in.y2 + (int)std::lround(M.m[1][2]))
                                           : transformBox(M, in, 1);
            r = r.empty() ? b : r.unite(b);
        }
        return r;
    }
    Box roi(Engine& e, int, const Box& req, double frame) override {
        Box r;
        for (const Mat3& M : chain(e, frame).Ms) {
            Mat3 inv = M.inverse();
            SampleOpts so = footprint(inv, (req.x1 + req.x2) / 2.0, (req.y1 + req.y2) / 2.0);
            Box b = transformBox(inv, req, pad() + (int)std::ceil(std::max(so.footX, so.footY) * filter().radius()));
            r = r.empty() ? b : r.unite(b);
        }
        return r;
    }
    int identityInput(double frame) override {
        (void)frame;
        return -1;  // resolved in render for cheapness; MatrixNode subclasses may override
    }
    void render(RenderArgs& a, Image& out) override {
        Chain ch = chain(a.engine, a.frame);
        const std::vector<Mat3>& Ms = ch.Ms;
        if (!ch.src) {  // nothing at the start of the chain
            std::fill(out.data.begin(), out.data.end(), 0.0f);
            return;
        }
        if (Ms.size() == 1) {
            renderOne(a, ch.src, Ms[0], out);
            return;
        }
        // motion blur: the average of the transforms across the shutter
        // (routed as a whole: on a 4090 it was 4.5x faster on the GPU, on a slow GPU 4x slower)
        gpu::Routed rt("warp_mb", (uint64_t)filter().kind, (size_t)out.bounds.area() * (size_t)std::max(1, out.nch()) * Ms.size());
        if (rt.gpu() && renderBlurGpu(a, ch.src, Ms, out)) {
            rt.done(true);
            return;
        }
        std::fill(out.data.begin(), out.data.end(), 0.0f);
        Image tmp(out.bounds, out.channels);
        const float w = 1.0f / Ms.size();
        for (const Mat3& M : Ms) {
            renderOne(a, ch.src, M, tmp);
            for (size_t i = 0; i < out.data.size(); ++i) out.data[i] += tmp.data[i] * w;
        }
        rt.done(false);
    }
    // Motion blur in one GPU submission: the source fetched once (the union of what each sample
    // needs), every sample a dispatch. False: the caller renders the samples one by one.
    bool renderBlurGpu(RenderArgs& a, Node* src0, const std::vector<Mat3>& Ms, Image& out) {
        if (!gpu::available() || out.bounds.area() < 4096) return false;
        const Filter f = filter();
        const bool black = blackOutside();
        Box need;
        std::vector<Mat3> invs;
        std::vector<SampleOpts> sos;
        std::vector<bool> affine;
        const Box in = black ? Box() : a.engine.dod(src0, a.frame);
        for (const Mat3& M : Ms) {
            if (M.isIntegerTranslate() && black) return false;  // renderOne's exact shift
            Mat3 inv = M.inverse();
            SampleOpts so = footprint(inv, (a.region.x1 + a.region.x2) / 2.0, (a.region.y1 + a.region.y2) / 2.0);
            Box nd = transformBox(inv, a.region, pad() + (int)std::ceil(std::max(so.footX, so.footY) * f.radius()));
            if (!black) {  // as renderOne: only real pixels, clamped to the input's bbox
                if (in.empty() || nd.intersect(in).empty()) return false;
                nd = nd.intersect(in);
            }
            need = need.empty() ? nd : need.unite(nd);
            so.clamp = clampFilter();
            so.blackOutside = black;
            invs.push_back(inv);
            sos.push_back(so);
            affine.push_back(std::fabs(inv.m[2][0]) < 1e-15 && std::fabs(inv.m[2][1]) < 1e-15);
        }
        ImagePtr src = a.fetch(src0, need);
        std::vector<int> map(out.nch());
        for (int c = 0; c < out.nch(); ++c) map[c] = src->ch(out.channels[c]);
        return gpuWarpBlur(*src, invs, f, sos, affine, map, out);
    }
    void renderOne(RenderArgs& a, Node* src0, const Mat3& M, Image& out) {
        Mat3 inv = M.inverse();
        const Filter f = filter();
        SampleOpts so0 = footprint(inv, (a.region.x1 + a.region.x2) / 2.0, (a.region.y1 + a.region.y2) / 2.0);
        Box need = transformBox(inv, a.region, pad() + (int)std::ceil(std::max(so0.footX, so0.footY) * f.radius()));
        const bool black = blackOutside();
        if (!black) {  // edges extend: sample only real pixels, clamped to the input's bbox
            Box in = a.engine.dod(src0, a.frame);
            Box clipped = need.intersect(in);
            if (clipped.empty()) {  // all outside: the nearest edge strip
                clipped = Box(std::clamp(need.x1, in.x1, in.x2 - 1), std::clamp(need.y1, in.y1, in.y2 - 1),
                              std::clamp(need.x2, in.x1 + 1, in.x2), std::clamp(need.y2, in.y1 + 1, in.y2));
            }
            if (!in.empty()) need = clipped;
        }
        ImagePtr src = a.fetch(src0, need);
        std::vector<int> map(out.nch());
        for (int c = 0; c < out.nch(); ++c) map[c] = src->ch(out.channels[c]);

        if (M.isIntegerTranslate() && black) {  // exact pixel shift, no filtering
            int tx = (int)std::lround(M.m[0][2]), ty = (int)std::lround(M.m[1][2]);
            for (int y = out.bounds.y1; y < out.bounds.y2; ++y)
                for (int x = out.bounds.x1; x < out.bounds.x2; ++x) {
                    float* o = out.px(x, y);
                    for (int c = 0; c < out.nch(); ++c) o[c] = map[c] >= 0 ? src->at(x - tx, y - ty, map[c]) : 0;
                }
            return;
        }
        const int n = out.nch();
        const bool affine = std::fabs(inv.m[2][0]) < 1e-15 && std::fabs(inv.m[2][1]) < 1e-15;
        SampleOpts so = so0;
        so.clamp = clampFilter();
        so.blackOutside = black;
        // the router keeps the warp on whichever side is faster (on a 4090 a rotate was 1.1x on the GPU)
        std::optional<gpu::Routed> rt;
        rt.emplace("warp", (uint64_t)f.kind * 2 + (affine ? 1 : 0), (size_t)out.bounds.area() * (size_t)std::max(1, n));
        if (rt->gpu() && gpuWarp(*src, inv, f, so, affine, map, out)) {
            rt->done(true);
            return;
        }
        struct CpuDone {
            std::optional<gpu::Routed>& r;
            ~CpuDone() { r->done(false); }
        } cpuDone{rt};
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y) {
            float* o = out.row(y);
            if (affine) {  // step the source position instead of a matrix multiply per pixel
                double sx, sy;
                inv.apply(out.bounds.x1 + 0.5, y + 0.5, sx, sy);
                const double dx = inv.m[0][0] / inv.m[2][2], dy = inv.m[1][0] / inv.m[2][2];
                for (int x = out.bounds.x1; x < out.bounds.x2; ++x, o += n, sx += dx, sy += dy) sample(*src, sx, sy, f, o, map, so);
            } else {
                for (int x = out.bounds.x1; x < out.bounds.x2; ++x, o += n) {
                    double sx, sy;
                    inv.apply(x + 0.5, y + 0.5, sx, sy);
                    SampleOpts sp = footprint(inv, x + 0.5, y + 0.5);  // perspective: per pixel
                    sp.clamp = so.clamp;
                    sp.blackOutside = black;
                    sample(*src, sx, sy, f, o, map, sp);
                }
            }
        }
    }
};

// Transform, with the .nk knobs: translate, rotate (deg, CCW), scale (one
// value or [w, h]), skewX / skewY with skew_order ("XY" | "YX"; the older
// "skew" [x, y] still reads), center, invert, filter, clamp, black_outside,
// motionblur (0 = off; the quality: more samples the higher), shutter (frames),
// shutteroffset ("centred" | "start" | "end" | "custom", with
// shuttercustomoffset). Scale, then skew, then rotate, then translate, about
// the centre (the classic SRT).
class TransformNode : public MatrixNode {
public:
    virtual Mat3 matrixAt(Engine& e, double f) {
        // Translate and center are in full-resolution pixels; at render scale
        // sc the matrix is S*M*S^-1, i.e. only the offsets scale.
        const double sc = e.scale();
        Format fmt = nodeFormat(e, this, input(0), f);
        auto t = params.vec<2>("translate", f, {0, 0});
        auto s = params.vec<2>("scale", f, {1, 1});
        auto c = params.vec<2>("center", f, {fmt.width / 2.0 / sc, fmt.height / 2.0 / sc});
        double kx, ky;
        if (params.has("skewX") || params.has("skewY")) {
            kx = params.num("skewX", f, 0);
            ky = params.num("skewY", f, 0);
        } else {
            auto k = params.vec<2>("skew", f, {0, 0});
            kx = k[0];
            ky = k[1];
        }
        double r = params.num("rotate", f, 0);
        t = {t[0] * sc, t[1] * sc};
        c = {c[0] * sc, c[1] * sc};
        Mat3 K = params.str("skew_order", "XY") == "YX" ? Mat3::skew(kx, 0) * Mat3::skew(0, ky) : Mat3::skew(0, ky) * Mat3::skew(kx, 0);
        const double par = pixelAspect(e, this, f);
        Mat3 M = Mat3::translate(t[0], t[1]) * Mat3::translate(c[0], c[1]) * Mat3::asShown(Mat3::rotate(r) * K, par) * Mat3::scale(s[0], s[1]) *
                 Mat3::translate(-c[0], -c[1]);
        if (params.flag("invert", false)) M = M.inverse();
        return M;
    }
    Mat3 matrix(Engine& e, double f) override { return matrixAt(e, f); }
    // The shutter, as (start, length) in frames relative to f.
    std::pair<double, double> shutter(double f) const {
        double len = std::max(0.0, params.num("shutter", f, 0.5));
        std::string o = params.str("shutteroffset", "start");
        double start = o == "centred" || o == "centered" ? -len / 2 : o == "end" ? -len : o == "custom" ? params.num("shuttercustomoffset", f, 0) : 0;
        return {start, len};
    }
    std::vector<Mat3> matrices(Engine& e, double f) override {
        double mb = params.num("motionblur", f, 0);
        if (mb <= 0 || !timeDependent()) return {matrixAt(e, f)};
        auto [t0, len] = shutter(f);
        if (len <= 0) return {matrixAt(e, f)};
        // how far the image moves over the shutter decides the samples
        Format fmt = nodeFormat(e, this, input(0), f);
        Mat3 A = matrixAt(e, f + t0), B = matrixAt(e, f + t0 + len);
        double move = 0;
        for (double px : {0.0, (double)fmt.width})
            for (double py : {0.0, (double)fmt.height}) {
                double ax, ay, bx, by;
                A.apply(px, py, ax, ay);
                B.apply(px, py, bx, by);
                move = std::max(move, std::hypot(bx - ax, by - ay));
            }
        int n = std::clamp((int)std::ceil(mb * std::max(2.0, move / 1.5)), 2, 100);
        if (move < 0.25) return {matrixAt(e, f + t0 + len / 2)};
        std::vector<Mat3> r;
        for (int i = 0; i < n; ++i) r.push_back(matrixAt(e, f + t0 + len * (i + 0.5) / n));
        return r;
    }
    bool timeDependent() const override { return Node::timeDependent(); }
    int identityInput(double frame) override {
        // Cheap check without an engine: no params that move pixels.
        auto t = params.vec<2>("translate", frame, {0, 0});
        auto s = params.vec<2>("scale", frame, {1, 1});
        auto k = params.vec<2>("skew", frame, {0, 0});
        double r = params.num("rotate", frame, 0), kx = params.num("skewX", frame, 0), ky = params.num("skewY", frame, 0);
        if (Node::timeDependent() && params.num("motionblur", frame, 0) > 0) return -1;
        if (t[0] == 0 && t[1] == 0 && s[0] == 1 && s[1] == 1 && k[0] == 0 && k[1] == 0 && kx == 0 && ky == 0 && r == 0) return 0;
        return -1;
    }
};

// Tracker: tracks (see Track.h) and, from them, the Transform tab's transform:
// transform ("none" | "stabilize" | "stabilize 1pt" | "match-move" | "match-move 1pt" |
// "remove jitter" | "add jitter" | "corner pin match-move" | "corner pin stabilize": the
// perspective from the enabled T tracks, see track::pinSolve), reference_frame, jitter_period, smooth [t, r, s],
// then filter / clamp / black_outside / motionblur / shutter / shutteroffset as Transform's.
class TrackerNode : public TransformNode {
public:
    std::string mode() const { return params.str("transform", "none"); }
    int identityInput(double) override { return mode() == "none" ? 0 : -1; }
    bool timeDependent() const override { return mode() != "none" || Node::timeDependent(); }
    Mat3 matrixAt(Engine& e, double f) override {
        Mat3 M;
        if (mode() == "none") return M;
        return toRenderScale(track::trackerMatrix(params.data, f, pixelAspect(e, this, f)), e.scale());
    }
    // A full-resolution 3x3 at render scale: S H S^-1.
    static Mat3 toRenderScale(const track::H9& H, double sc) {
        Mat3 M;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) M.m[i][j] = H.m[i * 3 + j];
        return Mat3::scale(sc, sc) * M * Mat3::scale(1 / sc, 1 / sc);
    }
};

// AITracker (nodes/ai_tracker): point tracks from the image model, and from them Output's
// transform: "MatchMove" (the image moves as the points move from reference_frame) or
// "Stabilize" (that motion undone), through the same warp as Transform (GPU with the CPU
// fallback, filter / black_outside / motionblur / shutter knobs, concatenation). Output "None"
// hands the plate on untouched (the engine passes input 0 straight through).
class AITrackerNode : public TransformNode {
public:
    bool moves() const {
        const std::string m = params.str("output", "None");
        return m == "MatchMove" || m == "Stabilize";
    }
    int maxInputs() const override { return 1; }
    std::string inputLabel(int) const override { return "src"; }
    int identityInput(double) override { return moves() || !input(0) ? -1 : 0; }
    bool timeDependent() const override { return moves() || Node::timeDependent(); }
    double defaultRef() const { return comp ? comp->firstFrame : 1.0; }
    Mat3 matrixAt(Engine& e, double f) override {
        double m[9];
        if (!aitrack::outputMatrix(params.data, f, m, defaultRef(), pixelAspect(e, this, f))) return Mat3();
        track::H9 H;
        for (int i = 0; i < 9; ++i) H.m[i] = m[i];
        return TrackerNode::toRenderScale(H, e.scale());
    }
    json info(Engine& e, double f) override { return aitrack::nodeInfo(params.data, f, defaultRef(), pixelAspect(e, this, f)); }
};

// WarpStabilize: the camera's motion measured through the shot (Analyse: see
// Stabilize.h, stored in "motion"), then smoothed ("smooth motion": a gaussian
// over `smoothness` frames) or removed ("no motion": every frame lined up with
// the reference frame). Method: "position" or "position, scale, rotation".
// Framing: "stabilize only" (black edges show) or "stabilize, crop, auto-scale"
// (zoomed just enough, over the whole shot, that no edge shows, up to max_scale).
class WarpStabilizeNode : public MatrixNode {
public:
    bool timeDependent() const override { return true; }
    int identityInput(double) override { return motionSize() < 2 ? 0 : -1; }
    Mat3 matrix(Engine& e, double f) override {
        Mat3 M;
        auto pl = plan(e);
        if (!pl || pl->frames.empty()) return M;
        // the analysed frame nearest to f
        int i = (int)std::lround(f) - pl->first;
        i = std::clamp(i, 0, (int)pl->corr.size() - 1);
        const stabilize::Sim& c = pl->corr[i];
        const double sc = e.scale(), z = pl->zoom;
        Format fm = nodeFormat(e, this, input(0), f);
        const double cx = fm.width * 0.5 * pl->par, cy = fm.height * 0.5;
        // T(c) * Z * C * T(-c), with C's offsets at render scale, on the picture as shown
        M.m[0][0] = z * c.a;
        M.m[0][1] = -z * c.b;
        M.m[1][0] = z * c.b;
        M.m[1][1] = z * c.a;
        M.m[0][2] = z * (c.tx * sc - c.a * cx + c.b * cy) + cx;
        M.m[1][2] = z * (c.ty * sc - c.b * cx - c.a * cy) + cy;
        return Mat3::asShown(M, pl->par);
    }

private:
    struct Plan {
        int first = 0;
        std::vector<int> frames;
        std::vector<stabilize::Sim> corr;  // per frame: the input point -> the stabilised point (full-res, centred)
        double zoom = 1;
        double par = 1;  // the pixel aspect the motion was measured at
    };
    std::mutex m_;
    std::string planKey_;
    std::shared_ptr<const Plan> plan_;

    size_t motionSize() const { return params.has("motion") && params.data["motion"].is_array() ? params.data["motion"].size() : 0; }

    std::shared_ptr<const Plan> plan(Engine& e) {
        if (motionSize() < 2) return nullptr;
        Format full = input(0) ? input(0)->format(e, 0) : Format();
        const double sc = e.scale();
        const int W = (int)std::lround(full.width / sc), H = (int)std::lround(full.height / sc);
        std::string key = params.str("motion_id", "") + "|" + std::to_string(motionSize()) + "|" + params.str("result", "smooth motion") +
                          "|" + params.str("method", "position, scale, rotation") + "|" + params.str("framing", "stabilize, crop, auto-scale") +
                          "|" + std::to_string(params.num("smoothness", 0, 20)) + "|" + std::to_string(params.num("max_scale", 0, 1.5)) +
                          "|" + std::to_string(params.num("additional_scale", 0, 1)) + "|" + std::to_string(params.num("reference_frame", 0, -1e9)) +
                          "|" + std::to_string(W) + "x" + std::to_string(H);
        {
            std::lock_guard<std::mutex> l(m_);
            if (key == planKey_ && plan_) return plan_;
        }
        auto p = std::make_shared<Plan>();
        const json& mo = params.data["motion"];
        std::vector<stabilize::Sim> path;
        for (auto& r : mo) {
            if (!r.is_array() || r.size() < 5) continue;
            p->frames.push_back(r[0].get<int>());
            path.push_back({r[1].get<double>(), r[2].get<double>(), r[3].get<double>(), r[4].get<double>()});
            if (const double par = r.size() > 5 ? r[5].get<double>() : 1; par > 0.01 && par < 100) p->par = par;
        }
        if (path.empty()) return nullptr;
        p->first = p->frames.front();
        const bool posOnly = params.str("method", "position, scale, rotation") == "position";
        if (posOnly)
            for (auto& s : path) s.a = 1, s.b = 0;
        // the path as (tx, ty, angle, log scale), smoothed, or held at the reference frame
        const size_t n = path.size();
        std::vector<double> tx(n), ty(n), an(n), ls(n);
        for (size_t i = 0; i < n; ++i) {
            tx[i] = path[i].tx;
            ty[i] = path[i].ty;
            an[i] = std::atan2(path[i].b, path[i].a);
            if (i && an[i] - an[i - 1] > M_PI) an[i] -= 2 * M_PI;  // unwrapped
            if (i && an[i] - an[i - 1] < -M_PI) an[i] += 2 * M_PI;
            ls[i] = std::log(std::max(1e-9, std::hypot(path[i].a, path[i].b)));
        }
        std::vector<stabilize::Sim> target(n);
        if (params.str("result", "smooth motion") == "no motion") {
            int ref = (int)params.num("reference_frame", 0, p->first);
            int ri = std::clamp(ref - p->first, 0, (int)n - 1);
            for (auto& t : target) t = path[ri];
        } else {
            const double sigma = std::max(0.01, params.num("smoothness", 0, 20));
            const int R = (int)std::ceil(3 * sigma);
            for (size_t i = 0; i < n; ++i) {
                double w = 0, a = 0, b = 0, c = 0, d = 0;
                for (int k = -R; k <= R; ++k) {
                    int j = (int)i + k;
                    if (j < 0 || j >= (int)n) continue;  // the window shrinks at the ends
                    double g = std::exp(-0.5 * k * k / (sigma * sigma));
                    w += g;
                    a += g * tx[j];
                    b += g * ty[j];
                    c += g * an[j];
                    d += g * ls[j];
                }
                const double sc2 = std::exp(d / w), th = c / w;
                target[i] = {sc2 * std::cos(th), sc2 * std::sin(th), a / w, b / w};
            }
        }
        // the correction: undo the frame's motion, apply the smoothed one
        for (size_t i = 0; i < n; ++i) p->corr.push_back(path[i].inverse().then(target[i]));
        // auto-scale: the least zoom (about the centre) that hides every edge in every frame
        if (params.str("framing", "stabilize, crop, auto-scale") != "stabilize only") {
            const double maxZ = std::max(1.0, params.num("max_scale", 0, 1.5));
            double need = 1;
            const double hw = W * 0.5 * p->par, hh = H * 0.5;
            for (const auto& c : p->corr) {
                stabilize::Sim inv = c.inverse();
                auto covers = [&](double z) {
                    for (int k = 0; k < 4; ++k) {
                        double qx = (k & 1 ? hw : -hw) / z, qy = (k & 2 ? hh : -hh) / z, sx, sy;
                        inv.apply(qx, qy, sx, sy);
                        if (std::fabs(sx) > hw + 1e-6 || std::fabs(sy) > hh + 1e-6) return false;
                    }
                    return true;
                };
                if (covers(need)) continue;
                double lo = need, hi = maxZ;
                if (!covers(hi)) {
                    need = maxZ;
                    continue;
                }
                for (int it = 0; it < 40; ++it) {
                    double mid = 0.5 * (lo + hi);
                    (covers(mid) ? hi : lo) = mid;
                }
                need = hi;
            }
            p->zoom = need;
        }
        p->zoom *= std::max(0.01, params.num("additional_scale", 0, 1));
        std::lock_guard<std::mutex> l(m_);
        planKey_ = key;
        plan_ = p;
        return p;
    }
};

// PlanarTracker: a planar track (see Planar.h) and, from it, a match-move or
// stabilise. params: region, surface, reference_frame, keys,
// transform ("none" | "match-move" | "stabilize"), filter.
class PlanarTrackerNode : public MatrixNode {
public:
    std::string mode() const { return params.str("transform", "none"); }
    int identityInput(double) override { return mode() == "none" ? 0 : -1; }
    bool timeDependent() const override { return mode() != "none" || Node::timeDependent(); }
    Mat3 matrix(Engine& e, double f) override {
        Mat3 M;
        if (mode() == "none" || !params.has("keys")) return M;
        auto h = planar::homographyAt(params.data["keys"], f);
        if (!h) return M;
        planar::H3 H = mode() == "stabilize" ? planar::inverse(*h) : *h;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) M.m[i][j] = H[i * 3 + j];
        const double sc = e.scale();
        Mat3 S = Mat3::scale(sc, sc), Si = Mat3::scale(1 / sc, 1 / sc);
        return S * M * Si;
    }
};

// FourPoint: maps the four "from" corners onto the four "to" corners.
// params: to1..to4, from1..from4 (default: the format corners, bottom-left
// first, counter-clockwise), invert, filter.
class CornerPin2DNode : public MatrixNode {
public:
    Mat3 matrix(Engine& e, double f) override {
        const double sc = e.scale();
        Format fmt = nodeFormat(e, this, input(0), f);
        const double W = fmt.width / sc, H = fmt.height / sc;
        const double corners[4][2] = {{0, 0}, {W, 0}, {W, H}, {0, H}};
        double src[8], dst[8];
        for (int i = 0; i < 4; ++i) {
            std::string k = std::to_string(i + 1);
            auto to = params.vec<2>("to" + k, f, {corners[i][0], corners[i][1]});
            auto fr = params.vec<2>("from" + k, f, {corners[i][0], corners[i][1]});
            src[2 * i] = fr[0];
            src[2 * i + 1] = fr[1];
            dst[2 * i] = to[0];
            dst[2 * i + 1] = to[1];
        }
        double h[9];
        Mat3 M;
        if (!track::homography(src, dst, h)) return M;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) M.m[i][j] = h[i * 3 + j];
        // Full-resolution pixels -> render scale: S H S^-1.
        Mat3 S = Mat3::scale(sc, sc), Si = Mat3::scale(1 / sc, 1 / sc);
        M = S * M * Si;
        if (params.flag("invert", false)) M = M.inverse();
        return M;
    }
};

// ReferenceLink: the classic reference-linked corner pins / transforms / trackers, as one node. The
// node on its link input (a Tracker, PlanarTracker, FourPoint, Transform or any 2D transform)
// supplies the motion; this node applies that motion relative to its own reference frame:
// M(frame) * M(reference)^-1 (match-move), or its inverse (stabilize). Many ReferenceLinks can
// share one link, each with its own reference frame; and a ReferenceLink with nothing on its
// image input is a hub - others linked to it follow whatever is on *its* link, so swapping the
// tracking for a whole tree is one reconnection. Motion blur, filter and edges as Transform.
// params: reference_frame, transform ("match-move" | "stabilize"), filter, black_outside,
// motionblur, shutter, shutteroffset.
class ReferenceLinkNode : public TransformNode {
public:
    int maxInputs() const override { return 2; }
    std::string inputLabel(int i) const override { return i == 1 ? "link" : ""; }
    Box roi(Engine& e, int idx, const Box& req, double f) override { return idx == 1 ? Box() : TransformNode::roi(e, idx, req, f); }
    bool timeDependent() const override { return true; }
    int identityInput(double) override { return source() ? -1 : 0; }
    bool concatenates() const override { return true; }

    // What the motion comes from: the link, through any hubs.
    Node* source() const {
        Node* n = input(1);
        for (int d = 0; n && n->type == "ReferenceLink" && d < 32; ++d) n = n->input(1);
        return n && n->type != "ReferenceLink" ? n : nullptr;
    }
    Mat3 matrixAt(Engine& e, double f) override {
        Node* src = source();
        if (!src) return Mat3();
        const double ref = params.num("reference_frame", f, comp ? comp->firstFrame : 1.0);
        std::optional<Mat3> m = motion(e, src, ref, f);
        if (!m) return Mat3();
        return params.str("transform", "match-move") == "stabilize" ? m->inverse() : *m;
    }

    // The motion of `n` from frame `ref` to frame `f` (render scale), if it has any.
    static std::optional<Mat3> motion(Engine& e, Node* n, double ref, double f) {
        const double sc = e.scale(), par = pixelAspect(e, n, f);
        if (n->type == "Tracker") {  // whatever the tracker itself is set to do
            if (!n->params.has("tracks")) return std::nullopt;
            if (track::isPinMode(n->params.str("transform", "none"))) {  // the tracker's corner pin
                track::Fit fit = track::pinSolve(n->params.data["tracks"], ref, f, nullptr, 0, par);
                if (!fit.ok) return std::nullopt;
                return TrackerNode::toRenderScale(fit.H, sc);
            }
            track::Solve so = track::solve(n->params.data["tracks"], ref, f, false, par);
            if (!so.ok) return std::nullopt;
            track::Affine A = so.matrix();
            Mat3 M;
            M.m[0][0] = A.a, M.m[0][1] = A.b, M.m[0][2] = A.tx * sc;
            M.m[1][0] = A.c, M.m[1][1] = A.d, M.m[1][2] = A.ty * sc;
            return M;
        }
        if (n->type == aitrack::kType) {  // its points' motion, as its MatchMove
            json p = n->params.data;
            p["output"] = "MatchMove";
            p["reference_frame"] = ref;
            double m[9];
            if (!aitrack::outputMatrix(p, f, m, 1, par)) return std::nullopt;
            track::H9 H;
            for (int i = 0; i < 9; ++i) H.m[i] = m[i];
            return TrackerNode::toRenderScale(H, sc);
        }
        if (n->type == "PlanarTracker") {
            if (!n->params.has("keys")) return std::nullopt;
            auto hf = planar::homographyAt(n->params.data["keys"], f), hr = planar::homographyAt(n->params.data["keys"], ref);
            if (!hf || !hr) return std::nullopt;
            planar::H3 H = planar::mul(*hf, planar::inverse(*hr));
            Mat3 M;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) M.m[i][j] = H[i * 3 + j];
            return Mat3::scale(sc, sc) * M * Mat3::scale(1 / sc, 1 / sc);
        }
        if (auto* m = dynamic_cast<MatrixNode*>(n)) return m->matrix(e, f) * m->matrix(e, ref).inverse();
        return std::nullopt;
    }
};

// CardTransform: the image driven by a card of a Scene3D (on its "scene" input) seen through the
// scene's camera (Scene3D.h has the maths):
//   insert      the whole input frame pinned onto the card at each frame
//   match-move  an element lined up with the plate at reference_frame follows the card
//   stabilize   the card's plane stays where it was at reference_frame
// params: card (a card of the scene; the first when empty), mode, reference_frame, clip_to_card
// (cuts what falls outside the card's quad), bbox ("expand": the warped bbox, may pass the
// format; "format": cut at the format), filter, black_outside, motionblur, shutter,
// shutteroffset. With nothing on "scene" the image passes through. A frame where the card is
// behind the camera is black (the image is moved out of the way, so a chain stays correct).
class CardTransformNode : public TransformNode {
public:
    int maxInputs() const override { return 2; }
    std::string inputLabel(int i) const override { return i == 1 ? "scene" : ""; }
    Box roi(Engine& e, int idx, const Box& req, double f) override { return idx == 1 ? Box() : TransformNode::roi(e, idx, req, f); }
    bool timeDependent() const override { return true; }
    int identityInput(double) override { return sceneNode() ? -1 : 0; }
    bool concatenates() const override { return !params.flag("clip_to_card", false) && params.str("bbox", "expand") == "expand"; }

    Node* sceneNode() const {
        Node* n = input(1);
        for (int d = 0; n && n->type == "Dot" && d < 32; ++d) n = n->input(0);
        return n && dynamic_cast<scene3d::SceneSource*>(n) ? n : nullptr;
    }
    std::vector<std::string> knobChoices(const std::string& knob) const override {
        std::vector<std::string> r;
        if (knob != "card") return r;
        if (Node* s = sceneNode()) r = scene3d::cardNames(s->params);
        return r;
    }
    // The plate's format: what the scene's camera sees.
    Format format(Engine& e, double f) override {
        if (Node* s = sceneNode()) return s->format(e, f);
        return nodeFormat(e, this, input(0), f);
    }

    struct Eval {
        bool ok = false;
        Mat3 M;                         // render scale
        std::array<double, 8> quad{};   // the card's quad in the output (render scale), for clip_to_card
    };
    Eval eval(Engine& e, double f) {
        Eval r;
        Node* sn = sceneNode();
        if (!sn) return r;
        auto* src = dynamic_cast<scene3d::SceneSource*>(sn);
        const double sc = e.scale();
        Format pf = sn->format(e, f), inf = nodeFormat(e, this, input(0), f);
        const double W = pf.width / sc, H = pf.height / sc, Win = inf.width / sc, Hin = inf.height / sc;
        const scene3d::Mode mode = scene3d::parseMode(params.str("mode", "insert"));
        std::string name = params.str("card", "");
        const double ref = params.num("reference_frame", f, comp ? comp->firstFrame : 1.0);
        auto at = [&](double t, cam3d::Camera& cam, scene3d::Card& card) {
            scene3d::Snapshot s = src->scene(t);
            if (!s.camera || s.cards.empty()) return false;
            const scene3d::Card* c = name.empty() ? &s.cards[0] : s.card(name);
            if (!c) return false;
            cam = *s.camera;
            card = *c;
            return scene3d::cardInFront(cam, card);
        };
        cam3d::Camera ct, cr;
        scene3d::Card kt, kr;
        if (!at(f, ct, kt)) return r;
        const scene3d::H3 Gt = scene3d::cardToImage(ct, kt, W, H);
        scene3d::H3 Gr = Gt, M, Q = Gt;
        if (mode != scene3d::Mode::Insert) {
            if (!at(ref, cr, kr)) return r;
            Gr = scene3d::cardToImage(cr, kr, W, H);
        }
        if (mode == scene3d::Mode::Insert) M = scene3d::insertMatrix(Gt, Win, Hin);
        else if (mode == scene3d::Mode::MatchMove) M = scene3d::matchMoveMatrix(Gt, Gr);
        else {
            M = scene3d::stabilizeMatrix(Gt, Gr);
            Q = Gr;
        }
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) r.M.m[i][j] = M.m[i][j];
        r.M = Mat3::scale(sc, sc) * r.M * Mat3::scale(1 / sc, 1 / sc);
        const double cu[4] = {-0.5, 0.5, 0.5, -0.5}, cv[4] = {-0.5, -0.5, 0.5, 0.5};
        for (int k = 0; k < 4; ++k) {
            double x, y;
            scene3d::applyH(Q, cu[k], cv[k], x, y);
            r.quad[2 * k] = x * sc;
            r.quad[2 * k + 1] = y * sc;
        }
        r.ok = true;
        return r;
    }
    Mat3 matrixAt(Engine& e, double f) override {
        if (!sceneNode()) return Mat3();
        Eval ev = eval(e, f);
        if (!ev.ok) return Mat3::translate(5e7, 5e7);  // nothing to show: out of the way
        Mat3 M = ev.M;
        if (params.flag("invert", false)) M = M.inverse();
        return M;
    }
    Box dod(Engine& e, double f) override {
        Box b = TransformNode::dod(e, f);
        if (!sceneNode()) return b;
        if (params.flag("clip_to_card", false)) {
            Eval ev = eval(e, f);
            if (!ev.ok) return Box();
            double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
            for (int k = 0; k < 4; ++k) {
                x0 = std::min(x0, ev.quad[2 * k]), x1 = std::max(x1, ev.quad[2 * k]);
                y0 = std::min(y0, ev.quad[2 * k + 1]), y1 = std::max(y1, ev.quad[2 * k + 1]);
            }
            auto ci = [](double v) { return (int)std::clamp(v, -1e8, 1e8); };
            b = b.intersect(Box(ci(std::floor(x0)) - 1, ci(std::floor(y0)) - 1, ci(std::ceil(x1)) + 1, ci(std::ceil(y1)) + 1));
        }
        if (params.str("bbox", "expand") == "format") b = b.intersect(format(e, f).box());
        return b;
    }
    void render(RenderArgs& a, Image& out) override {
        TransformNode::render(a, out);
        if (!sceneNode() || !params.flag("clip_to_card", false)) return;
        Eval ev = eval(a.engine, a.frame);
        if (!ev.ok) {
            std::fill(out.data.begin(), out.data.end(), 0.0f);
            return;
        }
        const int n = out.nch();
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y) {
            float* o = out.row(y);
            for (int x = out.bounds.x1; x < out.bounds.x2; ++x, o += n) {
                const float c = (float)scene3d::quadCoverage(ev.quad, x + 0.5, y + 0.5);
                if (c >= 1.0f) continue;
                for (int k = 0; k < n; ++k) o[k] *= c;
            }
        }
    }
};

// Position: integer-friendly translate (no filtering when whole pixels).
class PositionNode : public MatrixNode {
public:
    Mat3 matrix(Engine& e, double f) override {
        auto t = params.vec<2>("translate", f, {0, 0});
        return Mat3::translate(t[0] * e.scale(), t[1] * e.scale());
    }
    Filter filter() const override { return Filter::bilinear(); }
};

// Reformat: format [w,h] or scale [sx,sy] (relative to the input format),
// resize ("none"|"width"|"height"|"fit"|"fill"|"distort"), center (bool), flip, flop, filter.
class ReformatNode : public MatrixNode {
public:
    // the classic type: "to format" (format, or the project's), "to box" (box_width /
    // box_height; force the shape with box_fixed, else the height follows the
    // input's aspect), "scale" (scale, one value or [w, h]). Older comps: a
    // scale param without format means "scale".
    std::string type() const {
        if (params.has("type")) return params.str("type");
        return !params.has("format") && params.has("scale") ? "scale" : "to format";
    }
    Format format(Engine& e, double frame) override {
        if (disabled()) return nodeFormat(e, this, input(0), frame);
        Format f = comp ? comp->format : Format();
        const std::string t = type();
        Format in = nodeFormat(e, this, input(0), frame);
        const double sc = e.scale();
        const bool turn = params.flag("turn", false);
        if (t == "scale") {
            auto s = params.vec<2>("scale", frame, {1, 1});
            f = in;
            int w = turn ? in.height : in.width, h = turn ? in.width : in.height;
            f.width = std::max(1, (int)std::lround(w * s[0]));
            f.height = std::max(1, (int)std::lround(h * s[1]));
            f.pixelAspect = inputAspect(in);
            return f;
        }
        if (t == "to box") {
            double bw = params.num("box_width", frame, 1920), bh, par = params.num("pixel_aspect", frame, 0);
            if (par <= 0.01 || par >= 100) par = f.pixelAspect;
            if (params.flag("box_fixed", false)) bh = params.num("box_height", frame, 1080);
            else {
                double iw = turn ? in.height : in.width, ih = turn ? in.width : in.height;
                bh = bw * ih / std::max(1.0, iw) * par / inputAspect(in);
            }
            f.width = std::max(1, (int)std::lround(bw));
            f.height = std::max(1, (int)std::lround(bh));
            f.pixelAspect = par;
            return scaledFormat(f, sc);
        }
        return scaledFormat(formatKnob(params, frame, f), sc);
    }
    // The input's pixel aspect, turned with it.
    double inputAspect(const Format& in) const {
        const double p = in.pixelAspect > 0.01 && in.pixelAspect < 100 ? in.pixelAspect : 1;
        return params.flag("turn", false) ? 1 / p : p;
    }
    Mat3 matrix(Engine& e, double f) override {
        Format in = nodeFormat(e, this, input(0), f), out = format(e, f);
        const bool turn = params.flag("turn", false);
        const double iw = turn ? in.height : in.width, ih = turn ? in.width : in.height;
        double sx = (double)out.width / std::max(1.0, iw), sy = (double)out.height / std::max(1.0, ih);
        std::string mode = params.str("resize", type() == "scale" ? "distort" : "width");
        // the picture as shown keeps its shape: across and up scale alike there, so by k in pixels (#256)
        const double k = type() == "scale" ? 1 : inputAspect(in) / std::max(0.01, out.pixelAspect);
        if (mode == "none") sx = sy = 1;
        else if (mode == "width") sy = sx / k;
        else if (mode == "height") sx = sy * k;
        else if (mode == "fit") sy = std::min(sx / k, sy), sx = sy * k;
        else if (mode == "fill") sy = std::max(sx / k, sy), sx = sy * k;
        // "distort": independent sx, sy
        Mat3 M = Mat3::scale(sx, sy);
        if (turn)  // a quarter turn counter-clockwise first
            M = M * Mat3::translate(in.height, 0) * Mat3::rotate(90);
        if (params.flag("center", true)) M = Mat3::translate((out.width - iw * sx) / 2.0, (out.height - ih * sy) / 2.0) * M;
        if (params.flag("flop", false)) M = Mat3::translate(out.width, 0) * Mat3::scale(-1, 1) * M;
        if (params.flag("flip", false)) M = Mat3::translate(0, out.height) * Mat3::scale(1, -1) * M;
        return M;
    }
    bool blackOutside() const override { return params.flag("black_outside", false); }
    bool concatenates() const override { return false; }  // it crops to its format: a later transform can't fold it in
    Box dod(Engine& e, double frame) override {
        Box b = MatrixNode::dod(e, frame);
        if (params.flag("black_outside", false)) b = b.pad(1, 1);  // a black edge, as is standard
        if (!params.flag("pbb", false)) b = b.intersect(format(e, frame).box());  // preserve bounding box off: the format
        return b;
    }
};

// Match Size: the Source image (input 0) resized to the Target's format (input 1), with
// Reformat's own fitting options (resize type, centre, flip / flop / turn, black outside,
// preserve bounding box, filter, clamp). Only the Target's format is read, never its pixels.
// No Target: the Source passes through at its own size.
class MatchSizeNode : public ReformatNode {
public:
    int maxInputs() const override { return 2; }
    std::string inputLabel(int i) const override { return i == 1 ? "target" : "source"; }
    Format format(Engine& e, double frame) override {
        if (disabled() || !input(1)) return nodeFormat(e, this, input(0), frame);
        return nodeFormat(e, this, input(1), frame);
    }
};

// Crop: box [x, y, r, t], reformat (output format becomes the box size,
// shifted to the origin), softness (px, soft edge inside the box).
class CropNode : public Node {
public:
    Box cropBox(Engine& e, double f) {
        const double sc = e.scale();
        Format fmt = nodeFormat(e, this, input(0), f);
        auto b = params.vec<4>("box", f, {0, 0, fmt.width / sc, fmt.height / sc});
        return Box((int)std::floor(b[0] * sc), (int)std::floor(b[1] * sc), (int)std::ceil(b[2] * sc - 1e-9),
                   (int)std::ceil(b[3] * sc - 1e-9));
    }
    int shiftX(Engine& e, double f) { return params.flag("reformat", false) ? -cropBox(e, f).x1 : 0; }
    int shiftY(Engine& e, double f) { return params.flag("reformat", false) ? -cropBox(e, f).y1 : 0; }

    Format format(Engine& e, double f) override {
        Format fmt = nodeFormat(e, this, input(0), f);
        if (!disabled() && params.flag("reformat", false)) {
            Box b = cropBox(e, f);
            fmt.width = b.width();
            fmt.height = b.height();
        }
        return fmt;
    }
    Box dod(Engine& e, double f) override {
        Box b = e.dod(input(0), f).intersect(cropBox(e, f));
        int dx = shiftX(e, f), dy = shiftY(e, f);
        return b.empty() ? b : Box(b.x1 + dx, b.y1 + dy, b.x2 + dx, b.y2 + dy);
    }
    Box roi(Engine& e, int, const Box& req, double f) override {
        int dx = shiftX(e, f), dy = shiftY(e, f);
        return Box(req.x1 - dx, req.y1 - dy, req.x2 - dx, req.y2 - dy);
    }
    void render(RenderArgs& a, Image& out) override {
        int dx = shiftX(a.engine, a.frame), dy = shiftY(a.engine, a.frame);
        Box b = cropBox(a.engine, a.frame);
        Box req(a.region.x1 - dx, a.region.y1 - dy, a.region.x2 - dx, a.region.y2 - dy);
        ImagePtr src = a.fetch(input(0), req);
        double soft = std::max(0.0, params.num("softness", a.frame, 0) * a.engine.scale());
        int n = out.nch();
        std::vector<int> map(n);
        for (int c = 0; c < n; ++c) map[c] = src->ch(out.channels[c]);
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y)
            for (int x = out.bounds.x1; x < out.bounds.x2; ++x) {
                int sx = x - dx, sy = y - dy;
                float w = 1.0f;
                if (soft > 0) {
                    double d = std::min({sx + 0.5 - b.x1, b.x2 - (sx + 0.5), sy + 0.5 - b.y1, b.y2 - (sy + 0.5)});
                    double t = std::clamp(d / soft, 0.0, 1.0);
                    w = (float)(t * t * (3 - 2 * t));
                }
                float* o = out.px(x, y);
                for (int c = 0; c < n; ++c) o[c] = map[c] >= 0 ? src->at(sx, sy, map[c]) * w : 0;
            }
    }
};

// Plane3D: places the image on a card in 3D and renders it through a camera
// (input 1: a Camera or a solved CameraTracker; default: a 50 mm camera at the
// origin). The card sits at z = -1 in its own space, sized by the "lens-in"
// focal / h.aperture so that with default settings the image is unchanged;
// then translate / rotate / scaling / uniform_scale about pivot (rot_order).
// params: translate, rotate, scaling, uniform_scale, pivot, rot_order,
//         lens_in_focal, lens_in_haperture, filter.
class Card3DNode : public Node {
public:
    int maxInputs() const override { return 2; }
    std::string inputLabel(int i) const override { return i == 0 ? "img" : "cam"; }

    struct Setup {
        cam3d::Camera cam;
        cam3d::M3 R, Ri;      // card rotation and its inverse
        cam3d::V3 T, P, S;    // translate, pivot, scale
        double w = 1, h = 1;  // card size (local units)
        double W = 1, H = 1;  // output format (render-scale pixels)
        double Win = 1, Hin = 1;
        cam3d::V3 X0, n;      // card plane: point and normal (world)
    };

    Setup setup(Engine& e, double f) {
        Setup s;
        Format out = nodeFormat(e, this, input(0), f);
        s.W = out.width;
        s.H = out.height;
        s.Win = out.width;
        s.Hin = out.height;
        auto c = cam3d::cameraAt(input(1), f);
        if (c) s.cam = *c;
        auto t = params.vec<3>("translate", f, {0, 0, 0});
        auto r = params.vec<3>("rotate", f, {0, 0, 0});
        auto sc = params.vec<3>("scaling", f, {1, 1, 1});
        auto pv = params.vec<3>("pivot", f, {0, 0, 0});
        double us = params.num("uniform_scale", f, 1);
        s.T = cam3d::V3(t[0], t[1], t[2]);
        s.P = cam3d::V3(pv[0], pv[1], pv[2]);
        auto nz = [](double v) { return std::fabs(v) < 1e-9 ? 1e-9 : v; };
        s.S = cam3d::V3(nz(sc[0] * us), nz(sc[1] * us), nz(sc[2] * us));
        s.R = cam3d::eulerToMatrix(cam3d::V3(r[0], r[1], r[2]), params.str("rot_order", "ZXY"));
        s.Ri = s.R.transposed();
        s.w = std::max(1e-6, params.num("lens_in_haperture", f, 24.576)) / std::max(1e-6, params.num("lens_in_focal", f, 50));
        s.h = s.w * s.Hin / std::max(1.0, s.Win);
        s.X0 = toWorld(s, cam3d::V3(0, 0, -1));
        s.n = cam3d::normalize(s.R * cam3d::V3(0, 0, 1.0 / s.S.z));
        return s;
    }
    static cam3d::V3 toWorld(const Setup& s, const cam3d::V3& L) {
        cam3d::V3 q = L - s.P;
        q = cam3d::V3(q.x * s.S.x, q.y * s.S.y, q.z * s.S.z);
        return s.T + s.P + s.R * q;
    }
    static cam3d::V3 toLocal(const Setup& s, const cam3d::V3& X) {
        cam3d::V3 q = s.Ri * (X - s.T - s.P);
        return cam3d::V3(q.x / s.S.x, q.y / s.S.y, q.z / s.S.z) + s.P;
    }
    // input pixel (render scale) -> world
    static cam3d::V3 inToWorld(const Setup& s, double x, double y) {
        return toWorld(s, cam3d::V3((x / s.Win - 0.5) * s.w, (y / s.Hin - 0.5) * s.h, -1));
    }
    // output pixel position -> input pixel position; false when the ray misses the card plane
    static bool outToIn(const Setup& s, double u, double v, double& x, double& y) {
        cam3d::V3 D = s.cam.ray(u, v, s.W, s.H);
        double den = cam3d::dot(s.n, D);
        if (std::fabs(den) < 1e-12) return false;
        double t = cam3d::dot(s.n, s.X0 - s.cam.C) / den;
        if (t <= 1e-9) return false;
        cam3d::V3 L = toLocal(s, s.cam.C + D * t);
        x = (L.x / s.w + 0.5) * s.Win;
        y = (L.y / s.h + 0.5) * s.Hin;
        return true;
    }

    Box dod(Engine& e, double f) override {
        Box in = e.dod(input(0), f);
        if (in.empty()) return in;
        Setup s = setup(e, f);
        // card corners in camera space, clipped against the near plane, projected
        std::vector<cam3d::V3> poly;
        const double xs[4] = {(double)in.x1, (double)in.x2, (double)in.x2, (double)in.x1};
        const double ys[4] = {(double)in.y1, (double)in.y1, (double)in.y2, (double)in.y2};
        for (int i = 0; i < 4; ++i) poly.push_back(s.cam.toCamera(inToWorld(s, xs[i], ys[i])));
        const double zn = -std::max(1e-6, s.cam.nearClip * 1e-3);
        std::vector<cam3d::V3> clipped;
        for (size_t i = 0; i < poly.size(); ++i) {
            const cam3d::V3 &a = poly[i], &b = poly[(i + 1) % poly.size()];
            bool ina = a.z <= zn, inb = b.z <= zn;
            if (ina) clipped.push_back(a);
            if (ina != inb) {
                double t = (zn - a.z) / (b.z - a.z);
                clipped.push_back(a + (b - a) * t);
            }
        }
        if (clipped.empty()) return Box();
        const double fp = s.cam.focalPx(s.W);
        double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
        for (auto& q : clipped) {
            double u = s.W * 0.5 + fp * q.x / -q.z, v = s.H * 0.5 + fp * q.y / -q.z;
            x0 = std::min(x0, u);
            y0 = std::min(y0, v);
            x1 = std::max(x1, u);
            y1 = std::max(y1, v);
        }
        // a card running towards the horizon can project very far: keep it to a sane area
        const double lim = 4 * std::max(s.W, s.H);
        auto cl = [&](double v) { return (int)std::clamp(v, -lim, lim + std::max(s.W, s.H)); };
        return Box(cl(std::floor(x0)) - 2, cl(std::floor(y0)) - 2, cl(std::ceil(x1)) + 2, cl(std::ceil(y1)) + 2);
    }

    Box roi(Engine& e, int idx, const Box& req, double f) override {
        Box in = e.dod(input(0), f);
        if (idx != 0 || req.empty() || in.empty()) return Box();
        Setup s = setup(e, f);
        double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
        const double us[4] = {(double)req.x1, (double)req.x2, (double)req.x2, (double)req.x1};
        const double vs[4] = {(double)req.y1, (double)req.y1, (double)req.y2, (double)req.y2};
        for (int i = 0; i < 4; ++i) {
            double x, y;
            if (!outToIn(s, us[i], vs[i], x, y)) return in;
            x0 = std::min(x0, x);
            y0 = std::min(y0, y);
            x1 = std::max(x1, x);
            y1 = std::max(y1, y);
        }
        auto cl = [](double v) { return (int)std::clamp(v, -1e8, 1e8); };
        return Box(cl(std::floor(x0)) - 3, cl(std::floor(y0)) - 3, cl(std::ceil(x1)) + 3, cl(std::ceil(y1)) + 3).intersect(in.pad(3, 3));
    }

    void render(RenderArgs& a, Image& out) override {
        Setup s = setup(a.engine, a.frame);
        Box need = roi(a.engine, 0, a.region, a.frame);
        if (need.empty()) return;
        ImagePtr src = a.fetch(input(0), need);
        std::vector<int> map(out.nch());
        for (int c = 0; c < out.nch(); ++c) map[c] = src->ch(out.channels[c]);
        Filter fl = parseFilter(params.str("filter", "cubic"));
        const int n = out.nch();
        std::vector<float> acc(n), tmp(n);
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y) {
            float* o = out.row(y);
            for (int x = out.bounds.x1; x < out.bounds.x2; ++x, o += n) {
                double sx, sy, ax, ay, bx, by;
                if (!outToIn(s, x + 0.5, y + 0.5, sx, sy)) {
                    for (int c = 0; c < n; ++c) o[c] = 0;
                    continue;
                }
                // footprint of the output pixel in the input: where the card is
                // minified, average several samples over it (no aliasing)
                double jx0 = 0, jy0 = 0, jx1 = 0, jy1 = 0;
                if (outToIn(s, x + 1.5, y + 0.5, ax, ay) && outToIn(s, x + 0.5, y + 1.5, bx, by)) {
                    jx0 = ax - sx;
                    jy0 = ay - sy;
                    jx1 = bx - sx;
                    jy1 = by - sy;
                }
                double fp = std::max(std::hypot(jx0, jy0), std::hypot(jx1, jy1));
                if (fp <= 1.25) {
                    sample(*src, sx, sy, fl, o, map);
                    continue;
                }
                const int k = std::min(8, (int)std::ceil(fp));
                std::fill(acc.begin(), acc.end(), 0.0f);
                for (int j = 0; j < k; ++j)
                    for (int i = 0; i < k; ++i) {
                        double u = (i + 0.5) / k - 0.5, v = (j + 0.5) / k - 0.5;
                        sample(*src, sx + u * jx0 + v * jx1, sy + u * jy0 + v * jy1, Filter::bilinear(), tmp.data(), map);
                        for (int c = 0; c < n; ++c) acc[c] += tmp[c];
                    }
                for (int c = 0; c < n; ++c) o[c] = acc[c] / (k * k);
            }
        }
    }
};


// ------------------------------------------------------------------ LensDistortion
// params: mode ("undistort" | "redistort"), output ("image" | "stmap"),
//         k1, k2, k3, center [x, y], squeeze (Lens.h), filter.
// inputs: src, lens (optional: a solved CameraTracker; its lens replaces the knobs)
class LensDistortionNode : public Node {
public:
    int maxInputs() const override { return 2; }
    std::string inputLabel(int i) const override { return i == 0 ? "src" : "lens"; }

    lens::Lens lensAt(double f) const {
        if (Node* t = input(1))
            if (auto sol = camtracker::solutionOf(t)) return sol->lens;
        lens::Lens L;
        L.k1 = params.num("k1", f, 0);
        L.k2 = params.num("k2", f, 0);
        L.k3 = params.num("k3", f, 0);
        auto c = params.vec<2>("center", f, {0, 0});
        L.cx = c[0];
        L.cy = c[1];
        L.squeeze = std::max(1e-3, params.num("squeeze", f, 1));
        return L;
    }
    bool undistorting() const { return params.str("mode", "undistort") != "redistort"; }
    bool stmap() const { return params.str("output", "image") == "stmap"; }
    // the source position an output pixel samples
    void source(const lens::Lens& L, double x, double y, double W, double H, double& sx, double& sy) const {
        if (undistorting()) L.distort(x, y, W, H, sx, sy);
        else L.undistort(x, y, W, H, sx, sy);
    }
    // the output position a source pixel ends up at
    void dest(const lens::Lens& L, double x, double y, double W, double H, double& dx, double& dy) const {
        if (undistorting()) L.undistort(x, y, W, H, dx, dy);
        else L.distort(x, y, W, H, dx, dy);
    }
    template <class F>
    static Box mapBox(const Box& b, F fn, int pad) {
        if (b.empty()) return Box();
        double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
        const int n = 32;
        for (int i = 0; i <= n; ++i)
            for (int side = 0; side < 4; ++side) {
                double t = (double)i / n;
                double x = side < 2 ? b.x1 + t * b.width() : (side == 2 ? b.x1 : b.x2);
                double y = side < 2 ? (side == 0 ? b.y1 : b.y2) : b.y1 + t * b.height();
                double ox, oy;
                fn(x, y, ox, oy);
                if (!std::isfinite(ox) || !std::isfinite(oy)) continue;
                x0 = std::min(x0, ox);
                y0 = std::min(y0, oy);
                x1 = std::max(x1, ox);
                y1 = std::max(y1, oy);
            }
        if (x0 > x1) return Box();
        auto c = [](double v) { return (int)std::clamp(v, -1e7, 1e7); };
        return Box(c(std::floor(x0)) - pad, c(std::floor(y0)) - pad, c(std::ceil(x1)) + pad, c(std::ceil(y1)) + pad);
    }

    ChannelSet channels(Engine& e, double f) override {
        if (stmap()) return {"R", "G", "B", "A"};
        return input(0) ? e.channels(input(0), f) : rgbaChannels();
    }
    Box dod(Engine& e, double f) override {
        Format fm = format(e, f);
        if (stmap()) return fm.box();
        if (!input(0)) return Box();
        lens::Lens L = lensAt(f);
        if (L.none()) return e.dod(input(0), f);
        const double W = fm.width, H = fm.height;
        return mapBox(e.dod(input(0), f), [&](double x, double y, double& ox, double& oy) { dest(L, x, y, W, H, ox, oy); }, 2);
    }
    Box roi(Engine& e, int idx, const Box& req, double f) override {
        if (idx != 0 || stmap()) return Box();
        lens::Lens L = lensAt(f);
        if (L.none()) return req;
        Format fm = format(e, f);
        const double W = fm.width, H = fm.height;
        return mapBox(req, [&](double x, double y, double& ox, double& oy) { source(L, x, y, W, H, ox, oy); }, 3);
    }
    int identityInput(double f) override { return !stmap() && lensAt(f).none() ? 0 : -1; }
    void render(RenderArgs& a, Image& out) override {
        std::fill(out.data.begin(), out.data.end(), 0.0f);
        Format fm = format(a.engine, a.frame);
        const double W = fm.width, H = fm.height;
        lens::Lens L = lensAt(a.frame);
        if (stmap()) {  // R, G = where to sample the source, normalised (the classic STMap convention)
            for (int y = a.region.y1; y < a.region.y2 && (Engine::cancelPoint(), true); ++y)
                for (int x = a.region.x1; x < a.region.x2; ++x) {
                    double sx, sy;
                    source(L, x + 0.5, y + 0.5, W, H, sx, sy);
                    float* p = out.px(x, y);
                    p[0] = (float)(sx / W);
                    p[1] = (float)(sy / H);
                    p[2] = 0;
                    p[3] = 1;
                }
            return;
        }
        if (!input(0)) return;
        Box need = roi(a.engine, 0, a.region, a.frame).intersect(a.engine.dod(input(0), a.frame));
        if (need.empty()) return;
        ImagePtr src = a.fetch(input(0), need);
        std::vector<int> map(out.nch());
        for (int c = 0; c < out.nch(); ++c) map[c] = src->ch(out.channels[c]);
        Filter fl = parseFilter(params.str("filter", "cubic"));
        for (int y = a.region.y1; y < a.region.y2 && (Engine::cancelPoint(), true); ++y)
            for (int x = a.region.x1; x < a.region.x2; ++x) {
                double sx, sy;
                source(L, x + 0.5, y + 0.5, W, H, sx, sy);
                sample(*src, sx, sy, fl, out.px(x, y), map);
            }
    }
};

// ------------------------------------------------------------------ STMap
// Moves pixels by a UV map: output pixel = src at (u * width, v * height).
// params: uv ("R,G" default: the stmap input's red and green), filter.
// inputs: src, stmap (its format is the output's).
class STMapNode : public Node {
public:
    int maxInputs() const override { return 2; }
    std::string inputLabel(int i) const override { return i == 0 ? "src" : "stmap"; }
    Format format(Engine& e, double f) override {
        return input(1) ? input(1)->format(e, f) : Node::format(e, f);
    }
    ChannelSet channels(Engine& e, double f) override { return input(0) ? e.channels(input(0), f) : rgbaChannels(); }
    Box dod(Engine& e, double f) override { return input(1) ? e.dod(input(1), f) : Box(); }
    Box roi(Engine& e, int idx, const Box& req, double f) override {
        if (idx == 1) return req;
        return input(0) ? e.dod(input(0), f) : Box();  // the map can point anywhere
    }
    void render(RenderArgs& a, Image& out) override {
        std::fill(out.data.begin(), out.data.end(), 0.0f);
        if (!input(0) || !input(1)) return;
        ImagePtr m = a.fetch(input(1), a.region);
        Box sb = a.engine.dod(input(0), a.frame);
        if (sb.empty()) return;
        ImagePtr src = a.fetch(input(0), sb);
        Format sf = input(0)->format(a.engine, a.frame);
        std::string uv = params.str("uv", "R,G");
        auto comma = uv.find(',');
        int uc = m->ch(comma == std::string::npos ? "R" : uv.substr(0, comma));
        int vc = m->ch(comma == std::string::npos ? "G" : uv.substr(comma + 1));
        if (uc < 0 || vc < 0) throw RenderError(name + ": the stmap has no " + uv + " channels");
        std::vector<int> map(out.nch());
        for (int c = 0; c < out.nch(); ++c) map[c] = src->ch(out.channels[c]);
        Filter fl = parseFilter(params.str("filter", "cubic"));
        for (int y = a.region.y1; y < a.region.y2 && (Engine::cancelPoint(), true); ++y)
            for (int x = a.region.x1; x < a.region.x2; ++x) {
                const float* mp = m->px(x, y);
                sample(*src, mp[uc] * sf.width, mp[vc] * sf.height, fl, out.px(x, y), map);
            }
    }
};

// ------------------------------------------------------------------ TransformMasked
// A Transform whose result is mixed back over the untransformed input through the mask input.
class TransformMaskedNode : public TransformNode {
public:
    int maxInputs() const override { return 2; }
    std::string inputLabel(int i) const override { return i == 1 ? "mask" : ""; }
    bool concatenates() const override { return false; }
    Box dod(Engine& e, double f) override { return TransformNode::dod(e, f).unite(e.dod(input(0), f)); }
    Box roi(Engine& e, int idx, const Box& req, double f) override {
        if (idx == 1) return req;
        return TransformNode::roi(e, idx, req, f).unite(req);
    }
    int identityInput(double f) override { return input(1) ? TransformNode::identityInput(f) : TransformNode::identityInput(f); }
    void render(RenderArgs& a, Image& out) override {
        TransformNode::render(a, out);
        const MaskPlane mp = nodeMatte(a, this, 1, maskSetting(this), a.region);
        if (!mp.img) return;
        ImagePtr src = a.fetch(input(0), a.region);
        const ImagePtr m = mp.img;
        const int mc = mp.ch;
        const bool inv = params.flag("invert_mask", false);
        std::vector<int> map(out.nch());
        for (int c = 0; c < out.nch(); ++c) map[c] = src->ch(out.channels[c]);
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y)
            for (int x = out.bounds.x1; x < out.bounds.x2; ++x) {
                float w = mc >= 0 ? m->at(x, y, mc) : 0.0f;
                if (inv) w = 1 - w;
                float* o = out.px(x, y);
                for (int c = 0; c < out.nch(); ++c) {
                    const float s = map[c] >= 0 ? src->at(x, y, map[c]) : 0.0f;
                    o[c] = s + (o[c] - s) * w;
                }
            }
    }
};

// ------------------------------------------------------------------ CameraShake
// Hand-held / impact shake: noise-driven translation, rotation and scale (amplitude in pixels,
// degrees and percent), `frequency` cycles per second-ish, several octaves, a seed.
class CameraShakeNode : public TransformNode {
public:
    bool timeDependent() const override { return true; }
    static double fbm(double t, int oct, uint32_t seed, int axis) {
        double s = 0, amp = 1, fr = 1, norm = 0;
        for (int o = 0; o < oct; ++o) {
            s += amp * noise::perlin3((float)(t * fr), (float)(axis * 17.31 + o * 3.7), 0.5f, seed);
            norm += amp;
            amp *= 0.5;
            fr *= 2;
        }
        return s / std::max(1e-9, norm) * 1.6;  // about -1..1
    }
    Mat3 matrixAt(Engine& e, double f) override {
        const double sc = e.scale();
        Format fmt = nodeFormat(e, this, input(0), f);
        const double fps = comp && comp->fps > 0 ? comp->fps : 24;
        const double t = f / fps * params.num("frequency", f, 2);
        const int oct = std::clamp((int)params.num("octaves", f, 3), 1, 8);
        const uint32_t seed = (uint32_t)params.num("seed", f, 0);
        const double amp = params.num("amplitude", f, 10) * sc, rot = params.num("rotation", f, 0), scl = params.num("scale", f, 0) / 100;
        const double tx = amp * fbm(t, oct, seed, 0), ty = amp * fbm(t, oct, seed, 1);
        const double r = rot * fbm(t, oct, seed, 2), s = 1 + scl * fbm(t, oct, seed, 3);
        const double cx = fmt.width / 2.0, cy = fmt.height / 2.0;
        return Mat3::translate(tx, ty) * Mat3::translate(cx, cy) * Mat3::asShown(Mat3::rotate(r), pixelAspect(e, this, f)) * Mat3::scale(s, s) * Mat3::translate(-cx, -cy);
    }
    int identityInput(double f) override {
        return params.num("amplitude", f, 10) == 0 && params.num("rotation", f, 0) == 0 && params.num("scale", f, 0) == 0 ? 0 : -1;
    }
};

// ------------------------------------------------------------------ MotionBlur2D
// Motion blur from the transforms upstream of the second input (connect the Transform /
// Tracker / CornerPin itself): each pixel smeared along where that transform moves it over the
// shutter. "output vectors" writes the motion into forward.u / forward.v instead.
class MotionBlur2DNode : public Node {
public:
    int maxInputs() const override { return 2; }
    std::string inputLabel(int i) const override { return i == 1 ? "transform" : ""; }
    bool timeDependent() const override { return true; }
    MatrixNode* xform() const {
        Node* n = input(1);
        for (int g = 0; n && g < 64; ++g, n = n->input(0))
            if (auto* m = dynamic_cast<MatrixNode*>(n)) return m;
        return nullptr;
    }
    int reach(Engine& e, double f) const { return (int)std::ceil(params.num("max_length", f, 200) * e.scale()); }
    Box dod(Engine& e, double f) override {
        const int p = params.flag("output_vectors", false) ? 0 : reach(e, f);
        return e.dod(input(0), f).pad(p, p);
    }
    Box roi(Engine& e, int idx, const Box& req, double f) override {
        if (idx != 0) return req;
        const int p = reach(e, f) + 2;
        return req.pad(p, p);
    }
    ChannelSet channels(Engine& e, double f) override {
        ChannelSet c = e.channels(input(0), f);
        if (params.flag("output_vectors", false)) c = unionChannels(c, {"forward.u", "forward.v"});
        return c;
    }
    uint64_t pastHash(Engine& e, double f) override {
        const double sh = params.num("shutter", f, 0.5);
        return hashCombine(e.hash(input(1), f - sh), e.hash(input(1), f + sh));
    }
    void render(RenderArgs& a, Image& out) override {
        Engine& e = a.engine;
        const double f = a.frame, sh = params.num("shutter", f, 0.5);
        const std::string off = params.str("shutteroffset", "centred");
        const double t0 = off == "start" ? 0 : off == "end" ? -sh : -sh / 2, t1 = t0 + sh;
        const int p = reach(e, f) + 2;
        ImagePtr src = a.fetch(input(0), a.region.pad(p, p));
        out.copyFrom(*src);
        MatrixNode* m = xform();
        if (!m) return;
        // where a pixel of this frame was at the shutter's start and end
        const Mat3 now = m->matrix(e, f), inv = now.inverse();
        const Mat3 A = m->matrix(e, f + t0) * inv, B = m->matrix(e, f + t1) * inv;
        const double maxL = reach(e, f);
        if (params.flag("output_vectors", false)) {
            const int cu = out.ch("forward.u"), cv = out.ch("forward.v");
            for (int y = out.bounds.y1; y < out.bounds.y2; ++y)
                for (int x = out.bounds.x1; x < out.bounds.x2; ++x) {
                    double ax, ay, bx, by;
                    A.apply(x + 0.5, y + 0.5, ax, ay);
                    B.apply(x + 0.5, y + 0.5, bx, by);
                    out.px(x, y)[cu] = (float)((bx - ax) / std::max(1e-9, sh));
                    out.px(x, y)[cv] = (float)((by - ay) / std::max(1e-9, sh));
                }
            return;
        }
        const int samples = std::clamp((int)params.num("samples", f, 16), 2, 128);
        std::vector<int> map(out.nch());
        for (int c = 0; c < out.nch(); ++c) map[c] = src->ch(out.channels[c]);
        const Filter flt = Filter::bilinear();
        std::vector<float> tmp(out.nch());
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y)
            for (int x = out.bounds.x1; x < out.bounds.x2; ++x) {
                double ax, ay, bx, by;
                A.apply(x + 0.5, y + 0.5, ax, ay);
                B.apply(x + 0.5, y + 0.5, bx, by);
                // gather: the pixel saw what was at x - (motion) over the shutter
                double ux = bx - ax, uy = by - ay;
                const double l = std::hypot(ux, uy);
                if (l < 0.25) continue;
                if (l > maxL) ux *= maxL / l, uy *= maxL / l;
                float* o = out.px(x, y);
                std::vector<double> acc(out.nch(), 0.0);
                for (int s = 0; s < samples; ++s) {
                    const double t = (s + 0.5) / samples - 0.5;
                    sample(*src, x + 0.5 + ux * t, y + 0.5 + uy * t, flt, tmp.data(), map);
                    for (int c = 0; c < out.nch(); ++c) acc[c] += tmp[c];
                }
                for (int c = 0; c < out.nch(); ++c) o[c] = (float)(acc[c] / samples);
            }
    }
};

// ------------------------------------------------------------------ AdjustBBox / BlackOutside
class AdjustBBoxNode : public Node {
public:
    Box dod(Engine& e, double f) override {
        auto n = params.vec<2>("numpixels", f, {25, 25});
        const int px = (int)std::lround(n[0] * e.scale()), py = (int)std::lround(n[1] * e.scale());
        Box b = e.dod(input(0), f);
        if (b.empty()) return b;
        Box r(b.x1 - px, b.y1 - py, b.x2 + px, b.y2 + py);
        return r.empty() ? Box() : r;
    }
    void render(RenderArgs& a, Image& out) override {
        std::fill(out.data.begin(), out.data.end(), 0.0f);
        out.copyFrom(*a.fetch(input(0), a.region));
    }
};

// One black pixel around the bbox, so anything that extends the edge (a Transform without black
// outside, a blur) sees black instead of the edge pixels.
class BlackOutsideNode : public Node {
public:
    Box dod(Engine& e, double f) override {
        Box b = e.dod(input(0), f);
        return b.empty() ? b : b.pad(1, 1);
    }
    void render(RenderArgs& a, Image& out) override {
        std::fill(out.data.begin(), out.data.end(), 0.0f);
        out.copyFrom(*a.fetch(input(0), a.region));
    }
};

// ------------------------------------------------------------------ Tile
// The image shrunk into rows x columns copies (mirrored alternately if asked), filling the format.
class TileNode : public Node {
public:
    Box dod(Engine& e, double f) override { return nodeFormat(e, this, input(0), f).box(); }
    Box roi(Engine& e, int, const Box&, double f) override { return nodeFormat(e, this, input(0), f).box().intersect(e.dod(input(0), f)); }
    void render(RenderArgs& a, Image& out) override {
        std::fill(out.data.begin(), out.data.end(), 0.0f);
        Format fm = nodeFormat(a.engine, this, input(0), a.frame);
        const int rows = std::max(1, (int)params.num("rows", a.frame, 2)), cols = std::max(1, (int)params.num("columns", a.frame, 2));
        const bool mr = params.flag("mirror_rows", false), mc = params.flag("mirror_columns", false);
        Box need = fm.box().intersect(a.engine.dod(input(0), a.frame));
        if (need.empty()) return;
        ImagePtr src = a.fetch(input(0), need);
        std::vector<int> map(out.nch());
        for (int c = 0; c < out.nch(); ++c) map[c] = src->ch(out.channels[c]);
        const Filter flt = parseFilter(params.str("filter", "cubic"));
        SampleOpts so;
        so.footX = (float)cols;
        so.footY = (float)rows;
        const double W = fm.width, H = fm.height;
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y)
            for (int x = out.bounds.x1; x < out.bounds.x2; ++x) {
                double u = (x + 0.5) / W * cols, v = (y + 0.5) / H * rows;
                const int ci = (int)std::floor(u), ri = (int)std::floor(v);
                u -= ci;
                v -= ri;
                if (mc && (ci & 1)) u = 1 - u;
                if (mr && (ri & 1)) v = 1 - v;
                sample(*src, u * W, v * H, flt, out.px(x, y), map, so);
            }
    }
};

// ------------------------------------------------------------------ SphericalTransform
// Between panoramic projections: latlong (equirectangular), cube (a horizontal cross), angular
// map (a light probe), mirror ball and fisheye 180, with a rotation.
enum class Proj { LatLong, Cube, Angular, Ball, Fisheye };
Proj parseProj(const std::string& s) {
    if (s == "cube") return Proj::Cube;
    if (s == "angular map") return Proj::Angular;
    if (s == "mirror ball") return Proj::Ball;
    if (s == "fisheye") return Proj::Fisheye;
    return Proj::LatLong;
}
// (u, v) in 0..1 (v up) -> direction; false where the projection has no picture
bool toDir(Proj p, double u, double v, double d[3]) {
    switch (p) {
        case Proj::LatLong: {
            const double lon = (u - 0.5) * 2 * M_PI, lat = (v - 0.5) * M_PI;
            d[0] = std::cos(lat) * std::sin(lon);
            d[1] = std::sin(lat);
            d[2] = -std::cos(lat) * std::cos(lon);
            return true;
        }
        case Proj::Angular:
        case Proj::Ball:
        case Proj::Fisheye: {
            const double x = u * 2 - 1, y = v * 2 - 1, r = std::hypot(x, y);
            if (r > 1) return false;
            double theta;  // angle from the forward axis
            if (p == Proj::Angular) theta = r * M_PI;
            else if (p == Proj::Fisheye) theta = r * M_PI / 2;
            else theta = 2 * std::asin(r);  // a mirror ball's reflection
            const double phi = std::atan2(y, x);
            d[0] = std::sin(theta) * std::cos(phi);
            d[1] = std::sin(theta) * std::sin(phi);
            d[2] = -std::cos(theta);
            return true;
        }
        case Proj::Cube: {  // horizontal cross: 4 x 3 faces, +Y on top of -Z (front), -Y below
            const double fx = u * 4, fy = v * 3;
            const int col = (int)std::floor(fx), row = (int)std::floor(fy);
            const double a = (fx - col) * 2 - 1, b = (fy - row) * 2 - 1;
            if (row == 1) {
                if (col == 0) { d[0] = -1, d[1] = b, d[2] = a; }        // left (-X)
                else if (col == 1) { d[0] = a, d[1] = b, d[2] = -1; }   // front (-Z)
                else if (col == 2) { d[0] = 1, d[1] = b, d[2] = -a; }   // right (+X)
                else { d[0] = -a, d[1] = b, d[2] = 1; }                // back (+Z)
            } else if (col == 1 && row == 2) { d[0] = a, d[1] = 1, d[2] = b; }   // up
            else if (col == 1 && row == 0) { d[0] = a, d[1] = -1, d[2] = -b; }   // down
            else return false;
            const double l = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            for (int k = 0; k < 3; ++k) d[k] /= l;
            return true;
        }
    }
    return false;
}
bool fromDir(Proj p, const double d[3], double& u, double& v) {
    switch (p) {
        case Proj::LatLong:
            u = std::atan2(d[0], -d[2]) / (2 * M_PI) + 0.5;
            v = std::asin(std::clamp(d[1], -1.0, 1.0)) / M_PI + 0.5;
            return true;
        case Proj::Angular:
        case Proj::Ball:
        case Proj::Fisheye: {
            const double theta = std::acos(std::clamp(-d[2], -1.0, 1.0)), phi = std::atan2(d[1], d[0]);
            double r = p == Proj::Angular ? theta / M_PI : p == Proj::Fisheye ? theta / (M_PI / 2) : std::sin(theta / 2);
            if (r > 1) return false;
            u = (r * std::cos(phi) + 1) / 2;
            v = (r * std::sin(phi) + 1) / 2;
            return true;
        }
        case Proj::Cube: {
            const double ax = std::fabs(d[0]), ay = std::fabs(d[1]), az = std::fabs(d[2]);
            int col, row;
            double a, b;
            if (ax >= ay && ax >= az) {
                row = 1;
                if (d[0] < 0) col = 0, a = d[2] / ax, b = d[1] / ax;
                else col = 2, a = -d[2] / ax, b = d[1] / ax;
            } else if (ay >= az) {
                col = 1;
                if (d[1] > 0) row = 2, a = d[0] / ay, b = d[2] / ay;
                else row = 0, a = d[0] / ay, b = -d[2] / ay;
            } else {
                row = 1;
                if (d[2] < 0) col = 1, a = d[0] / az, b = d[1] / az;
                else col = 3, a = -d[0] / az, b = d[1] / az;
            }
            u = (col + (a + 1) / 2) / 4;
            v = (row + (b + 1) / 2) / 3;
            return true;
        }
    }
    return false;
}

class SphericalTransformNode : public Node {
    // output pixel -> input pixel (the rotation applied to the output's directions)
    struct Mapper {
        double cx, sx, cy, sy, cz, sz;
        bool source(Proj po, Proj pi, double x, double y, const Format& fo, const Format& fi, double& sxp, double& syp) const {
            double d[3];
            if (!toDir(po, x / fo.width, y / fo.height, d)) return false;
            // Y (pan), then X (tilt), then Z (roll)
            double x1 = cy * d[0] + sy * d[2], z1 = -sy * d[0] + cy * d[2], y1 = d[1];
            double y2 = cx * y1 - sx * z1, z2 = sx * y1 + cx * z1;
            double x3 = cz * x1 - sz * y2, y3 = sz * x1 + cz * y2;
            const double q[3] = {x3, y3, z2};
            double u, v;
            if (!fromDir(pi, q, u, v)) return false;
            sxp = u * fi.width, syp = v * fi.height;
            if (pi == Proj::LatLong) sxp = std::fmod(std::fmod(sxp, (double)fi.width) + fi.width, (double)fi.width);
            return true;
        }
    };
    Mapper mapper(double f) const {
        auto r = params.vec<3>("rotate", f, {0, 0, 0});
        const double rx = r[0] * M_PI / 180, ry = r[1] * M_PI / 180, rz = r[2] * M_PI / 180;
        return {std::cos(rx), std::sin(rx), std::cos(ry), std::sin(ry), std::cos(rz), std::sin(rz)};
    }

public:
    Format format(Engine& e, double f) override {
        Format in = nodeFormat(e, this, input(0), f);
        if (!params.has("format")) {
            // a sensible size for the output projection from the input's width
            Format r = in;
            const Proj po = parseProj(params.str("output_type", "latlong"));
            const int w = in.width;
            if (po == Proj::LatLong) r.height = std::max(1, w / 2);
            else if (po == Proj::Cube) r.height = std::max(1, w * 3 / 4);
            else r.height = w;
            r.width = w;
            return r;
        }
        auto wh = params.vec<2>("format", f, {(double)in.width, (double)in.height});
        Format r = formatKnob(params, f, in);
        r.width = std::max(1, (int)std::ceil(wh[0] * e.scale() - 1e-9));
        r.height = std::max(1, (int)std::ceil(wh[1] * e.scale() - 1e-9));
        return r;
    }
    Box dod(Engine& e, double f) override { return format(e, f).box(); }
    // The input pixels an output region reads: its directions mapped back, sampled on a grid and
    // densely along the edges, plus the filter's reach. (It used to be the whole input for every
    // tile: a 14000x7000 lat-long copied per tile took minutes and gigabytes, #125.)
    Box roi(Engine& e, int, const Box& req, double f) override {
        const Format fo = format(e, f), fi = nodeFormat(e, this, input(0), f);
        const Box all = fi.box();
        if (req.empty()) return all;
        const Proj pi = parseProj(params.str("input_type", "latlong")), po = parseProj(params.str("output_type", "latlong"));
        const Mapper M = mapper(f);
        double xa = 1e300, xb = -1e300, ya = 1e300, yb = -1e300;
        int seen = 0;
        auto at = [&](double x, double y) {
            double sxp, syp;
            if (!M.source(po, pi, x, y, fo, fi, sxp, syp)) return;  // a hole (outside a fisheye's circle...)
            ++seen;
            xa = std::min(xa, sxp), xb = std::max(xb, sxp), ya = std::min(ya, syp), yb = std::max(yb, syp);
        };
        const int n = 17, edge = 65;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                at(req.x1 + (req.x2 - req.x1) * (i + 0.5) / n, req.y1 + (req.y2 - req.y1) * (j + 0.5) / n);
        for (int i = 0; i <= edge; ++i) {
            const double t = (double)i / edge;
            at(req.x1 + (req.x2 - req.x1) * t, req.y1 + 0.5), at(req.x1 + (req.x2 - req.x1) * t, req.y2 - 0.5);
            at(req.x1 + 0.5, req.y1 + (req.y2 - req.y1) * t), at(req.x2 - 0.5, req.y1 + (req.y2 - req.y1) * t);
        }
        if (!seen) return Box();  // (only holes: nothing to read)
        const double step = std::max((xb - xa) / n, (yb - ya) / n);
        const int pad = 6 + (int)std::ceil(step);  // the filter, and what falls between the samples
        if (pi == Proj::LatLong && xb - xa > fi.width * 0.5) {
            // across the wrap or round a pole: every longitude, and on to the pole it nears
            xa = 0, xb = fi.width;
            if (ya < fi.height - yb) ya = 0;
            else yb = fi.height;
        }
        Box b((int)std::floor(xa) - pad, (int)std::floor(ya) - pad, (int)std::ceil(xb) + pad, (int)std::ceil(yb) + pad);
        return b.intersect(all);
    }
    void render(RenderArgs& a, Image& out) override {
        std::fill(out.data.begin(), out.data.end(), 0.0f);
        const double f = a.frame;
        Format fo = format(a.engine, f), fi = nodeFormat(a.engine, this, input(0), f);
        const Box need = roi(a.engine, 0, a.region, f);
        if (need.empty()) return;
        ImagePtr src = a.fetch(input(0), need);
        const Proj pi = parseProj(params.str("input_type", "latlong")), po = parseProj(params.str("output_type", "latlong"));
        const Mapper M = mapper(f);
        std::vector<int> map(out.nch());
        for (int c = 0; c < out.nch(); ++c) map[c] = src->ch(out.channels[c]);
        const Filter flt = parseFilter(params.str("filter", "cubic"));
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y)
            for (int x = out.bounds.x1; x < out.bounds.x2; ++x) {
                double sxp, syp;
                if (!M.source(po, pi, x + 0.5, y + 0.5, fo, fi, sxp, syp)) continue;
                SampleOpts so;
                so.blackOutside = pi != Proj::LatLong;
                sample(*src, sxp, syp, flt, out.px(x, y), map, so);
            }
    }
};

// ------------------------------------------------------------------ SmartUpscale
// Upscales by 2 or 4 with a sharp (lanczos) filter and a touch of detail recovery.
class TVIScaleNode : public Node {
public:
    int factor() const { return params.str("scale", "2x") == "4x" ? 4 : 2; }
    Format format(Engine& e, double f) override {
        Format in = nodeFormat(e, this, input(0), f);
        in.width *= factor();
        in.height *= factor();
        return in;
    }
    Box dod(Engine& e, double f) override {
        Box b = e.dod(input(0), f);
        const int k = factor();
        return Box(b.x1 * k, b.y1 * k, b.x2 * k, b.y2 * k);
    }
    Box roi(Engine&, int, const Box& req, double) override {
        const int k = factor();
        return Box((int)std::floor(req.x1 / (double)k) - 4, (int)std::floor(req.y1 / (double)k) - 4, (int)std::ceil(req.x2 / (double)k) + 4,
                   (int)std::ceil(req.y2 / (double)k) + 4);
    }
    void render(RenderArgs& a, Image& out) override {
        const int k = factor();
        ImagePtr src = a.fetch(input(0), roi(a.engine, 0, a.region, a.frame));
        std::vector<int> map(out.nch());
        for (int c = 0; c < out.nch(); ++c) map[c] = src->ch(out.channels[c]);
        const Filter flt = Filter::lanczos(3);
        SampleOpts so;
        so.clamp = true;
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y)
            for (int x = out.bounds.x1; x < out.bounds.x2; ++x) sample(*src, (x + 0.5) / k, (y + 0.5) / k, flt, out.px(x, y), map, so);
        const float sharp = (float)params.num("detail", a.frame, 0.3);
        if (sharp <= 0) return;
        // unsharp against a light blur of the result
        Image bl(out.bounds, out.channels);
        std::vector<int> idx;
        for (int c = 0; c < out.nch(); ++c) idx.push_back(c);
        blurSum(out, bl, {{(double)k, (double)k, 1}}, idx);
        for (size_t i = 0; i < out.data.size(); ++i) out.data[i] += sharp * (out.data[i] - bl.data[i]);
    }
};

// ------------------------------------------------------------------ GridWarp
// Two grids of points (nodes/GridWarp.h), each a smooth surface through its points: the picture under the
// source grid moves to the destination grid (outside the grid: untouched). "amount" blends the
// destination back towards the source.
class GridWarpNode : public Node {
public:
    int maxInputs() const override { return 2; }
    std::string inputLabel(int i) const override { return i == 1 ? "mask" : ""; }
    bool timeDependent() const override { return gridwarp::animated(params) || Node::timeDependent(); }
    void grids(Engine& e, double f, gridwarp::Grid& src, gridwarp::Grid& dst) const {
        const double sc = e.scale();
        Format fm = nodeFormat(e, const_cast<GridWarpNode*>(this), input(0), f);
        const double W = fm.width / sc, H = fm.height / sc, par = pixelAspect(e, this, f);
        src = gridwarp::gridOf(params, "source", f, W, H);
        dst = gridwarp::gridOf(params, "destination", f, W, H);
        src.apply(gridwarp::transformOf(params, "source", f, W, H, par));
        dst.apply(gridwarp::transformOf(params, "destination", f, W, H, par));
        const double amt = params.num("amount", f, 1);
        auto blend = [&](std::vector<gridwarp::P2>& s, std::vector<gridwarp::P2>& d) {
            for (size_t k = 0; k < d.size(); ++k)
                for (int c = 0; c < 2; ++c) d[k][c] = (s[k][c] + (d[k][c] - s[k][c]) * amt) * sc, s[k][c] *= sc;
        };
        blend(src.p, dst.p), blend(src.u, dst.u), blend(src.v, dst.v), blend(src.u2, dst.u2), blend(src.v2, dst.v2), blend(src.uv, dst.uv);
    }
    Box dod(Engine& e, double f) override {
        gridwarp::Grid s, d;
        grids(e, f, s, d);
        Box b = e.dod(input(0), f);
        double x1 = b.x1, y1 = b.y1, x2 = b.x2, y2 = b.y2;
        d.bounds(x1, y1, x2, y2);
        auto whole = [](double v) { return (int)std::clamp(v, -1e6, 1e6); };
        return Box(whole(std::floor(x1 + 1e-6)), whole(std::floor(y1 + 1e-6)), whole(std::ceil(x2 - 1e-6)), whole(std::ceil(y2 - 1e-6)));
    }
    Box roi(Engine& e, int idx, const Box& req, double f) override { return idx == 1 ? req : e.dod(input(0), f); }
    void render(RenderArgs& a, Image& out) override {
        std::fill(out.data.begin(), out.data.end(), 0.0f);
        gridwarp::Grid S, D;
        grids(a.engine, a.frame, S, D);
        Box need = a.engine.dod(input(0), a.frame);
        ImagePtr src = a.fetch(input(0), need.empty() ? a.region : need);
        std::vector<int> map(out.nch());
        for (int c = 0; c < out.nch(); ++c) map[c] = src->ch(out.channels[c]);
        // start from the untouched picture; the grid's cells are drawn over it
        out.copyFrom(*src);
        const Filter flt = parseFilter(params.str("filter", "cubic"));
        std::vector<char> done((size_t)out.bounds.area(), 0);
        // Each cell of the destination in small quads that follow its curves: which quad a pixel is in gives
        // a first (u, v), a few Newton steps on the surface itself the exact one.
        constexpr int kSub = 8;
        for (int j = 0; j + 1 < D.rows; ++j)
            for (int i = 0; i + 1 < D.cols; ++i) {
                Engine::cancelPoint();
                const gridwarp::Patch dp = D.patch(i, j), sp = S.patch(i, j);
                gridwarp::P2 q[kSub + 1][kSub + 1];
                double bx1 = 1e30, by1 = 1e30, bx2 = -1e30, by2 = -1e30;
                for (int n = 0; n <= kSub; ++n)
                    for (int m = 0; m <= kSub; ++m) {
                        q[n][m] = dp.at((double)m / kSub, (double)n / kSub);
                        bx1 = std::min(bx1, q[n][m][0]), by1 = std::min(by1, q[n][m][1]);
                        bx2 = std::max(bx2, q[n][m][0]), by2 = std::max(by2, q[n][m][1]);
                    }
                if (bx1 > out.bounds.x2 || bx2 < out.bounds.x1 || by1 > out.bounds.y2 || by2 < out.bounds.y1) continue;
                for (int n = 0; n < kSub; ++n)
                    for (int m = 0; m < kSub; ++m) quad(dp, sp, q[n][m], q[n][m + 1], q[n + 1][m], q[n + 1][m + 1], m, n, kSub, *src, flt, map, done, out);
            }
        if (const MaskPlane mp = nodeMatte(a, this, 1, maskSetting(this), a.region); mp.img) {  // mask: back towards the input
            const ImagePtr m = mp.img;
            const int mc = mp.ch;
            std::vector<int> smap(out.nch());
            for (int c = 0; c < out.nch(); ++c) smap[c] = src->ch(out.channels[c]);
            for (int y = out.bounds.y1; y < out.bounds.y2; ++y)
                for (int x = out.bounds.x1; x < out.bounds.x2; ++x) {
                    const float w = mc >= 0 ? m->at(x, y, mc) : 0.0f;
                    float* o = out.px(x, y);
                    for (int c = 0; c < out.nch(); ++c) {
                        const float s = smap[c] >= 0 ? src->at(x, y, smap[c]) : 0.0f;
                        o[c] = s + (o[c] - s) * w;
                    }
                }
        }
    }

private:
    static void quad(const gridwarp::Patch& dp, const gridwarp::Patch& sp, const gridwarp::P2& p00, const gridwarp::P2& p10,
                     const gridwarp::P2& p01, const gridwarp::P2& p11, int m, int n, int sub, const Image& src, const Filter& flt,
                     const std::vector<int>& map, std::vector<char>& done, Image& out) {
        auto lo = [&](int c) { return (int)std::floor(std::clamp(std::min({p00[c], p10[c], p01[c], p11[c]}), -1e8, 1e8)); };
        auto hi = [&](int c) { return (int)std::ceil(std::clamp(std::max({p00[c], p10[c], p01[c], p11[c]}), -1e8, 1e8)) + 1; };
        const Box cb = Box(lo(0), lo(1), hi(0), hi(1)).intersect(out.bounds);
        for (int y = cb.y1; y < cb.y2; ++y)
            for (int x = cb.x1; x < cb.x2; ++x) {
                const size_t di = (size_t)(y - out.bounds.y1) * out.bounds.width() + (x - out.bounds.x1);
                if (done[di]) continue;
                // inverse bilinear: (u, v) with P = lerp(lerp(p00, p10, u), lerp(p01, p11, u), v)
                const double px = x + 0.5, py = y + 0.5;
                double u = 0.5, v = 0.5;
                bool ok = false;
                for (int it = 0; it < 12; ++it) {
                    const double ex = (1 - u) * (1 - v) * p00[0] + u * (1 - v) * p10[0] + (1 - u) * v * p01[0] + u * v * p11[0] - px;
                    const double ey = (1 - u) * (1 - v) * p00[1] + u * (1 - v) * p10[1] + (1 - u) * v * p01[1] + u * v * p11[1] - py;
                    const double dxu = (1 - v) * (p10[0] - p00[0]) + v * (p11[0] - p01[0]), dxv = (1 - u) * (p01[0] - p00[0]) + u * (p11[0] - p10[0]);
                    const double dyu = (1 - v) * (p10[1] - p00[1]) + v * (p11[1] - p01[1]), dyv = (1 - u) * (p01[1] - p00[1]) + u * (p11[1] - p10[1]);
                    const double det = dxu * dyv - dxv * dyu;
                    if (std::fabs(det) < 1e-12) break;
                    const double du = (ex * dyv - ey * dxv) / det, dv = (dxu * ey - dyu * ex) / det;
                    u -= du;
                    v -= dv;
                    if (std::fabs(du) < 1e-6 && std::fabs(dv) < 1e-6) {
                        ok = true;
                        break;
                    }
                }
                if (!ok || u < -1e-6 || u > 1 + 1e-6 || v < -1e-6 || v > 1 + 1e-6) continue;
                done[di] = 1;
                u = (m + u) / sub, v = (n + v) / sub;
                for (int it = 0; it < 4; ++it) {
                    const gridwarp::P2 at = dp.at(u, v);
                    const double ex = at[0] - px, ey = at[1] - py;
                    if (ex * ex + ey * ey < 1e-8) break;
                    gridwarp::P2 a, b;
                    dp.slopes(u, v, a, b);
                    const double det = a[0] * b[1] - b[0] * a[1];
                    if (std::fabs(det) < 1e-9) break;
                    const double du = (ex * b[1] - ey * b[0]) / det, dv = (a[0] * ey - a[1] * ex) / det;
                    if (std::fabs(du) > 0.25 || std::fabs(dv) > 0.25) break;  // a fold: the first guess is as good
                    u -= du, v -= dv;
                }
                const gridwarp::P2 from = sp.at(u, v);
                sample(src, from[0], from[1], flt, out.px(x, y), map);
            }
    }
};

// The way from `from` down to `n`, as pictureMap() wants it: false when there is none.
bool mapAlong(Engine& e, Node* from, Node* n, double frame, std::set<std::pair<Node*, double>>& seen, Mat3& out) {
    if (!n || !seen.insert({n, frame}).second) return false;
    if (n == from) {
        out = Mat3();
        return true;
    }
    if (n->bypassed(frame)) return mapAlong(e, from, n->input((size_t)n->mainInput()), frame, seen, out);
    Node* to = nullptr;
    if (n->redirect(e, frame, to)) return mapAlong(e, from, to, frame, seen, out);
    const int first = n->mainInput(), count = (int)n->inputs.size();
    for (int k = -1; k < count; ++k) {
        const int i = k < 0 ? first : k;
        if ((k >= 0 && i == first) || i < 0 || i >= count) continue;
        if (!mapAlong(e, from, n->input((size_t)i), n->inputTime(i, frame), seen, out)) continue;
        if (i == 0) {
            if (auto* m = dynamic_cast<MatrixNode*>(n)) out = m->matrix(e, frame) * out;
            else if (auto* c = dynamic_cast<CropNode*>(n)) out = Mat3::translate(c->shiftX(e, frame), c->shiftY(e, frame)) * out;
        }
        return true;
    }
    return false;
}
}  // namespace

roto::Xf pictureMap(Engine& e, Node* from, Node* to, double frame) {
    roto::Xf r;
    Mat3 M;
    std::set<std::pair<Node*, double>> seen;
    if (!from || !to || from == to || !mapAlong(e, from, to, frame, seen, M)) return r;
    // one scale: w is 1 in the middle of the picture (a corner pin inverted may come out negative)
    const Format f = from->format(e, frame);
    double w = M.m[2][0] * f.width / 2.0 + M.m[2][1] * f.height / 2.0 + M.m[2][2];
    if (std::fabs(w) < 1e-12 || !std::isfinite(w) || std::fabs(M.det()) < 1e-18) return r;
    if (M.m[2][0] == 0 && M.m[2][1] == 0) w = M.m[2][2];
    r.a = M.m[0][0] / w, r.b = M.m[0][1] / w, r.tx = M.m[0][2] / w;
    r.c = M.m[1][0] / w, r.d = M.m[1][1] / w, r.ty = M.m[1][2] / w;
    r.g = M.m[2][0] / w, r.h = M.m[2][1] / w, r.i = M.m[2][2] / w;
    return r;
}

void registerTransformNodes() {
    NodeRegistry::instance().add("Tracker", [] { return std::make_unique<TrackerNode>(); });
    NodeRegistry::instance().add(aitrack::kType, [] { return std::make_unique<AITrackerNode>(); });
    NodeRegistry::instance().add("PlanarTracker", [] { return std::make_unique<PlanarTrackerNode>(); });
    NodeRegistry::instance().add("Plane3D", [] { return masked<Card3DNode>("Plane3D"); });
    NodeRegistry::instance().add("FourPoint", [] { return masked<CornerPin2DNode>("FourPoint"); });
    auto& r = NodeRegistry::instance();
    r.add("Transform", [] { return masked<TransformNode>("Transform"); });
    r.add("TransformMasked", [] { return masked<TransformMaskedNode>("TransformMasked"); });
    r.add("CameraShake", [] { return masked<CameraShakeNode>("CameraShake"); });
    r.add("MotionBlur2D", [] { return masked<MotionBlur2DNode>("MotionBlur2D"); });
    r.add("AdjustBBox", [] { return std::make_unique<AdjustBBoxNode>(); });
    r.add("BlackOutside", [] { return std::make_unique<BlackOutsideNode>(); });
    r.add("Tile", [] { return masked<TileNode>("Tile"); });
    r.add("SphericalTransform", [] { return masked<SphericalTransformNode>("SphericalTransform"); });
    r.add("SmartUpscale", [] { return masked<TVIScaleNode>("SmartUpscale"); });
    r.add("GridWarp", [] { return masked<GridWarpNode>("GridWarp"); });
    r.add("ReferenceLink", [] { return masked<ReferenceLinkNode>("ReferenceLink"); });
    r.add("CardTransform", [] { return masked<CardTransformNode>("CardTransform"); });
    r.add("Position", [] { return masked<PositionNode>("Position"); });
    r.add("Reformat", [] { return masked<ReformatNode>("Reformat"); });
    r.add("MatchSize", [] { return masked<MatchSizeNode>("MatchSize"); });
    r.add("Crop", [] { return masked<CropNode>("Crop"); });
    r.add("LensDistortion", [] { return masked<LensDistortionNode>("LensDistortion"); });
    r.add("STMap", [] { return masked<STMapNode>("STMap"); });
    r.add("WarpStabilize", [] { return masked<WarpStabilizeNode>("WarpStabilize"); });
}

}  // namespace strata
