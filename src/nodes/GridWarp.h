// GridWarp's grids, for the node and its handles in the viewer.
//
// Params: "source" and "destination" are lists of points [[x, y], ...], row by row from the bottom left,
// in full-resolution pixels (none: a regular grid over the format). Any coordinate can be animated.
// "source_tangents" / "destination_tangents", in step with them: null (automatic: smooth through the
// neighbours) or [ux, uy, vx, vy], the surface's slope along the row and up the column per grid step. A
// broken point has four more, [..., u2x, u2y, v2x, v2y]: the slopes on its left and below (the first are then right and above).
// Each grid has a transform (<grid>_translate, _rotate, _scale, _center); with "link_transforms" the
// source's moves both.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "../core/Params.h"

namespace strata::gridwarp {

using P2 = std::array<double, 2>;

struct Affine {  // x' = a x + b y + c, y' = d x + e y + f
    double a = 1, b = 0, c = 0, d = 0, e = 1, f = 0;
    P2 at(const P2& p) const { return {a * p[0] + b * p[1] + c, d * p[0] + e * p[1] + f}; }
    P2 dir(const P2& p) const { return {a * p[0] + b * p[1], d * p[0] + e * p[1]}; }
    Affine inverse() const {
        double k = a * e - b * d;
        if (std::fabs(k) < 1e-12) k = 1e-12;
        return {e / k, -b / k, (b * f - e * c) / k, -d / k, a / k, (d * c - a * f) / k};
    }
};

// The transform of a grid ("source" or "destination") at a frame; W x H the full-size format, par its pixel aspect.
inline Affine transformOf(const Params& p, std::string grid, double f, double W, double H, double par) {
    if (p.flag("link_transforms", false)) grid = "source";
    const auto t = p.vec<2>(grid + "_translate", f, {0, 0}), s = p.vec<2>(grid + "_scale", f, {1, 1}),
               c = p.vec<2>(grid + "_center", f, {W / 2, H / 2});
    const double r = p.num(grid + "_rotate", f, 0) * M_PI / 180, co = std::cos(r), si = std::sin(r);
    Affine m;  // a rotation on the picture as shown
    m.a = co * s[0], m.b = -si * s[1] / par, m.d = si * s[0] * par, m.e = co * s[1];
    m.c = c[0] + t[0] - m.a * c[0] - m.b * c[1];
    m.f = c[1] + t[1] - m.d * c[0] - m.e * c[1];
    return m;
}

// One grid cell as a bicubic surface: P(u, v) = sum k[i][j] u^i v^j, u and v 0..1.
struct Patch {
    double k[2][4][4];
    P2 at(double u, double v) const {
        P2 r;
        for (int c = 0; c < 2; ++c) {
            double s = 0;
            for (int i = 3; i >= 0; --i) s = s * u + (((k[c][i][3] * v + k[c][i][2]) * v + k[c][i][1]) * v + k[c][i][0]);
            r[c] = s;
        }
        return r;
    }
    void slopes(double u, double v, P2& du, P2& dv) const {
        for (int c = 0; c < 2; ++c) {
            double a = 0, b = 0;
            for (int i = 3; i >= 0; --i) {
                if (i) a = a * u + i * (((k[c][i][3] * v + k[c][i][2]) * v + k[c][i][1]) * v + k[c][i][0]);
                b = b * u + ((3 * k[c][i][3] * v + 2 * k[c][i][2]) * v + k[c][i][1]);
            }
            du[c] = a, dv[c] = b;
        }
    }
};

struct Grid {
    int cols = 5, rows = 5;
    std::vector<P2> p;
    std::vector<P2> u, v;    // the slopes at each point, per grid step (settle() fills the automatic ones)
    std::vector<P2> u2, v2;  // on its left and below: the same, unless the point is broken
    std::vector<P2> uv;      // and the twist
    std::vector<char> own;   // the point has tangents of its own (2: broken)

    size_t idx(int i, int j) const { return (size_t)j * cols + i; }

    void settle() {
        const size_t n = p.size();
        // the slope of `q` along one direction: through both neighbours, at the edge towards the one there is
        auto along = [&](const std::vector<P2>& q, int i, int j, bool row) {
            const int k = row ? i : j, last = (row ? cols : rows) - 1;
            const int a = std::max(0, k - 1), b = std::min(last, k + 1);
            const P2 &A = q[row ? idx(a, j) : idx(i, a)], &B = q[row ? idx(b, j) : idx(i, b)];
            return P2{(B[0] - A[0]) / (b - a), (B[1] - A[1]) / (b - a)};
        };
        u.resize(n), v.resize(n), u2.resize(n), v2.resize(n), uv.assign(n, P2{0, 0}), own.resize(n, 0);
        for (int j = 0; j < rows; ++j)
            for (int i = 0; i < cols; ++i)
                if (const size_t k = idx(i, j); !own[k]) u[k] = along(p, i, j, true), v[k] = along(p, i, j, false);
        for (size_t k = 0; k < n; ++k)
            if (own[k] < 2) u2[k] = u[k], v2[k] = v[k];
        for (int j = 0; j < rows; ++j)
            for (int i = 0; i < cols; ++i) {
                const P2 a = along(v, i, j, true), b = along(u, i, j, false);
                uv[idx(i, j)] = {(a[0] + b[0]) / 2, (a[1] + b[1]) / 2};
            }
    }

    Patch patch(int i, int j) const {  // the cell right of and above point (i, j)
        static constexpr double M[4][4] = {{1, 0, 0, 0}, {0, 0, 1, 0}, {-3, 3, -2, -1}, {2, -2, 1, 1}};  // Hermite
        const size_t q[2][2] = {{idx(i, j), idx(i, j + 1)}, {idx(i + 1, j), idx(i + 1, j + 1)}};
        Patch r;
        for (int c = 0; c < 2; ++c) {
            double g[4][4];
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b) {
                    const size_t k = q[a][b];
                    g[a][b] = p[k][c], g[a][b + 2] = (b ? v2 : v)[k][c], g[a + 2][b] = (a ? u2 : u)[k][c], g[a + 2][b + 2] = uv[k][c];
                }
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) {
                    double s = 0;
                    for (int x = 0; x < 4; ++x)
                        for (int y = 0; y < 4; ++y) s += M[a][x] * g[x][y] * M[b][y];
                    r.k[c][a][b] = s;
                }
        }
        return r;
    }

    // Nothing of the surface lies outside (its Bezier control points span it).
    void bounds(double& x1, double& y1, double& x2, double& y2) const {
        for (size_t k = 0; k < p.size(); ++k)
            for (int a = -1; a <= 1; ++a)
                for (int b = -1; b <= 1; ++b) {
                    const P2 &du = (a < 0 ? u2 : u)[k], &dv = (b < 0 ? v2 : v)[k];
                    const double x = p[k][0] + a * du[0] / 3 + b * dv[0] / 3 + a * b * uv[k][0] / 9;
                    const double y = p[k][1] + a * du[1] / 3 + b * dv[1] / 3 + a * b * uv[k][1] / 9;
                    x1 = std::min(x1, x), y1 = std::min(y1, y), x2 = std::max(x2, x), y2 = std::max(y2, y);
                }
    }
    void apply(const Affine& m) {
        for (auto& q : p) q = m.at(q);
        for (auto* t : {&u, &v, &u2, &v2, &uv})
            for (auto& q : *t) q = m.dir(q);
    }
};

inline std::array<int, 2> sizeOf(const Params& p, double f) {
    const auto n = p.vec<2>("grid_size", f, {5, 5});
    return {std::clamp((int)n[0], 2, 64), std::clamp((int)n[1], 2, 64)};
}

// A grid as drawn, before its transform, over a W x H format.
inline Grid gridOf(const Params& prm, const std::string& key, double f, double W, double H) {
    Grid g;
    const auto n = sizeOf(prm, f);
    g.cols = n[0], g.rows = n[1];
    g.p.resize((size_t)g.cols * g.rows);
    for (int j = 0; j < g.rows; ++j)
        for (int i = 0; i < g.cols; ++i) g.p[g.idx(i, j)] = {W * i / (g.cols - 1), H * j / (g.rows - 1)};
    if (prm.has(key) && prm.data[key].is_array() && prm.data[key].size() == g.p.size())
        for (size_t k = 0; k < g.p.size(); ++k) {
            const json& q = prm.data[key][k];
            if (q.is_array() && q.size() >= 2)
                for (int c = 0; c < 2; ++c) g.p[k][c] = params::evalScalar(q[c], f, g.p[k][c], prm.owner);
        }
    g.own.assign(g.p.size(), 0);
    g.u.resize(g.p.size()), g.v.resize(g.p.size()), g.u2.resize(g.p.size()), g.v2.resize(g.p.size());
    const std::string tk = key + "_tangents";
    if (prm.has(tk) && prm.data[tk].is_array() && prm.data[tk].size() == g.p.size())
        for (size_t k = 0; k < g.p.size(); ++k) {
            const json& q = prm.data[tk][k];
            if (!q.is_array() || q.size() < 4) continue;
            g.own[k] = q.size() >= 8 ? 2 : 1;
            for (int c = 0; c < 2; ++c) {
                if (q.size() >= 8) {
                    g.u2[k][c] = params::evalScalar(q[c + 4], f, 0, prm.owner);
                    g.v2[k][c] = params::evalScalar(q[c + 6], f, 0, prm.owner);
                }
                g.u[k][c] = params::evalScalar(q[c], f, 0, prm.owner);
                g.v[k][c] = params::evalScalar(q[c + 2], f, 0, prm.owner);
            }
        }
    g.settle();
    return g;
}

// Is any point or tangent animated? (Node::timeDependent doesn't look that deep.)
inline bool animated(const Params& prm) {
    for (const char* key : {"source", "destination", "source_tangents", "destination_tangents"})
        if (prm.has(key) && prm.data[key].is_array())
            for (auto& q : prm.data[key])
                if (q.is_array())
                    for (auto& e : q)
                        if (e.is_object()) return true;
    return false;
}

// Set a number at a frame: a key when it's animated or `key` asks for one.
inline void setNumber(json& e, double frame, double val, bool key) {
    val = std::round(val * 1000) / 1000;
    if (!params::isAnimated(e)) {
        if (!key) {
            e = val;
            return;
        }
        e = json{{"keys", json::array()}};
    }
    json& keys = e["keys"];
    for (auto& k : keys)
        if (std::fabs(k[0].get<double>() - frame) < 1e-6) {
            k[1] = val;
            return;
        }
    auto it = keys.begin();
    while (it != keys.end() && (*it)[0].get<double>() < frame) ++it;
    keys.insert(it, json::array({frame, val}));
}

// The stored points of a grid as numbers to edit (the regular grid written out the first time).
inline json& storedPoints(Params& prm, const std::string& key, double f, double W, double H) {
    json& a = prm.data[key];
    const auto n = sizeOf(prm, f);
    if (!a.is_array() || a.size() != (size_t)n[0] * n[1]) {
        a = json::array();
        for (int j = 0; j < n[1]; ++j)
            for (int i = 0; i < n[0]; ++i) a.push_back(json::array({W * i / (n[0] - 1), H * j / (n[1] - 1)}));
    }
    return a;
}
inline json& storedTangents(Params& prm, const std::string& key, size_t n) {
    json& a = prm.data[key + "_tangents"];
    if (!a.is_array() || a.size() != n) {
        a = json::array();
        for (size_t k = 0; k < n; ++k) a.push_back(nullptr);
    }
    return a;
}

}  // namespace strata::gridwarp
