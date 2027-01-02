// Roto and RotoPaint: Bezier / B-spline / ellipse / rectangle shapes rendered
// as anti-aliased, feathered mattes (per-shape and per-point feather), paint
// strokes (paint, eraser, clone, reveal, blur), per-item transforms and
// lifetimes, and motion blur, optionally over background inputs.
//
// params: shapes (see Roto.h), output ("alpha" | "rgba" | "rgb"),
//         premultiply (bool: multiply the background's rgb by the result alpha),
//         motionblur (samples, 0 = off), shutter (frames, 0.5),
//         shutter_offset ("centred" | "start" | "end").
#include "Roto.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <chrono>
#include <list>
#include <memory>
#include <mutex>

#include "NodeUtils.h"
#include "Retime.h"
#include "../core/Comp.h"
#include "../core/Expr.h"

namespace strata::roto {

// ------------------------------------------------------------------ storage

namespace {
constexpr int kComps = 15;  // x, y, lx, ly, rx, ry, fx, fy, dw, df, s, flx, fly, frx, fry
double comp(const Pt& p, int c) { return (&p.x)[c]; }
double& comp(Pt& p, int c) { return (&p.x)[c]; }
double rnd(double v) { return std::round(v * 1000.0) / 1000.0; }  // keep files readable
}  // namespace

Pts parsePts(const json& j) {
    Pts r;
    if (!j.is_array()) return r;
    for (auto& e : j) {
        if (!e.is_array() || e.size() < 2) continue;
        Pt p;
        for (int c = 0; c < kComps && c < (int)e.size(); ++c)
            if (e[c].is_number()) comp(p, c) = e[c].get<double>();
        r.push_back(p);
    }
    return r;
}

json ptsJson(const Pts& pts) {
    json a = json::array();
    for (auto& p : pts) {
        json e = {rnd(p.x), rnd(p.y), rnd(p.lx), rnd(p.ly), rnd(p.rx), rnd(p.ry)};
        const bool ftan = p.featherTangents();  // (the feather's own tangents: values 12-15)
        const bool typed = p.s != 0 || ftan;  // (an X-spline point's type / a B-spline weight: the 11th value)
        const bool extra = p.dw != 0 || p.df != 0 || typed;
        if (p.fx != 0 || p.fy != 0 || extra) {
            e.push_back(rnd(p.fx));
            e.push_back(rnd(p.fy));
        }
        if (extra) {
            e.push_back(rnd(p.dw));
            e.push_back(rnd(p.df));
        }
        if (typed) e.push_back(rnd(p.s));
        if (ftan)
            for (double v : {p.flx, p.fly, p.frx, p.fry}) e.push_back(rnd(v));
        a.push_back(e);
    }
    return a;
}

Pts featherCurve(const Pts& curve) {
    Pts f = curve;
    for (auto& p : f) {
        p.x += p.fx, p.y += p.fy;
        p.lx += p.flx, p.ly += p.fly;
        p.rx += p.frx, p.ry += p.fry;
    }
    return f;
}

Pt mapPt(const Pt& p, const std::function<V2(double, double)>& f) {
    Pt o = p;
    const V2 q = f(p.x, p.y), L = f(p.x + p.lx, p.y + p.ly), R = f(p.x + p.rx, p.y + p.ry);
    o.x = q.x, o.y = q.y;
    o.lx = L.x - q.x, o.ly = L.y - q.y, o.rx = R.x - q.x, o.ry = R.y - q.y;
    if (p.fx != 0 || p.fy != 0) {
        const V2 F = f(p.x + p.fx, p.y + p.fy);
        o.fx = F.x - q.x, o.fy = F.y - q.y;
    }
    if (p.featherTangents()) {  // the feather's handle ends, less the point's mapped tangents
        const double Fx = p.x + p.fx, Fy = p.y + p.fy;
        const V2 F = f(Fx, Fy), FL = f(Fx + p.lx + p.flx, Fy + p.ly + p.fly), FR = f(Fx + p.rx + p.frx, Fy + p.ry + p.fry);
        o.flx = FL.x - F.x - o.lx, o.fly = FL.y - F.y - o.ly;
        o.frx = FR.x - F.x - o.rx, o.fry = FR.y - F.y - o.ry;
    }
    return o;
}

bool isStroke(const json& s) {
    if (!s.is_object()) return false;
    const auto k = s.find("kind");
    return k != s.end() && k->is_string() && k->get_ref<const std::string&>() == "stroke";
}

bool animated(const json& s) { return s.contains("anim") && s["anim"].is_array() && !s["anim"].empty(); }

std::vector<double> keyFrames(const json& s) {
    std::vector<double> r;
    if (!animated(s)) return r;
    for (auto& k : s["anim"])
        if (k.is_array() && k.size() == 2 && k[0].is_number()) r.push_back(k[0].get<double>());
    return r;
}

bool hasKeyAt(const json& s, double frame) {
    for (double f : keyFrames(s))
        if (std::fabs(f - frame) < 1e-6) return true;
    return false;
}

Pts pointsAt(const json& s, double frame) {
    if (!animated(s)) return parsePts(s.value("points", json::array()));
    const json& a = s["anim"];
    const size_t n = a.size();
    std::vector<double> t(n);
    std::vector<Pts> v(n);
    for (size_t i = 0; i < n; ++i) {
        t[i] = a[i][0].get<double>();
        v[i] = parsePts(a[i][1]);
    }
    if (n == 1 || frame <= t[0]) return v[0];
    if (frame >= t[n - 1]) return v[n - 1];
    size_t i = 0;
    while (i + 1 < n && t[i + 1] <= frame) ++i;
    if (std::fabs(t[i] - frame) < 1e-9) return v[i];
    const size_t j = i + 1;
    if (v[i].size() != v[j].size()) return frame - t[i] < t[j] - frame ? v[i] : v[j];
    // Smooth (Catmull-Rom style) interpolation per coordinate; flat at the ends.
    const double h = t[j] - t[i], s01 = (frame - t[i]) / h;
    const double h00 = 2 * s01 * s01 * s01 - 3 * s01 * s01 + 1, h10 = s01 * s01 * s01 - 2 * s01 * s01 + s01;
    const double h01 = -2 * s01 * s01 * s01 + 3 * s01 * s01, h11 = s01 * s01 * s01 - s01 * s01;
    auto slope = [&](size_t k, size_t idx, int c) -> double {
        if (k == 0 || k + 1 >= n) return 0.0;
        if (v[k - 1].size() != v[k].size() || v[k + 1].size() != v[k].size()) return 0.0;
        return (comp(v[k + 1][idx], c) - comp(v[k - 1][idx], c)) / (t[k + 1] - t[k - 1]);
    };
    Pts r(v[i].size());
    for (size_t p = 0; p < r.size(); ++p)
        for (int c = 0; c < kComps; ++c)
            comp(r[p], c) = h00 * comp(v[i][p], c) + h10 * h * slope(i, p, c) + h01 * comp(v[j][p], c) +
                            h11 * h * slope(j, p, c);
    return r;
}

// ------------------------------------------------------------------ transform and lifetime

Xf Xf::inverse() const {
    // the 3 x 3 inverse (adjugate / determinant)
    const double m[3][3] = {{a, b, tx}, {c, d, ty}, {g, h, i}};
    const double A = m[1][1] * m[2][2] - m[1][2] * m[2][1], B = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]),
                 C = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    const double det = m[0][0] * A + m[0][1] * B + m[0][2] * C;
    if (std::fabs(det) < 1e-18) return {};
    Xf r;
    r.a = A / det;
    r.b = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) / det;
    r.tx = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det;
    r.c = B / det;
    r.d = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det;
    r.ty = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) / det;
    r.g = C / det;
    r.h = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) / det;
    r.i = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det;
    if (std::fabs(r.i) > 1e-18 && r.g == 0 && r.h == 0) {  // keep affine ones exactly affine
        const double k = 1 / r.i;
        r.a *= k, r.b *= k, r.c *= k, r.d *= k, r.tx *= k, r.ty *= k, r.i = 1;
    }
    return r;
}

Xf Xf::operator*(const Xf& o) const {
    const double A[3][3] = {{a, b, tx}, {c, d, ty}, {g, h, i}}, B[3][3] = {{o.a, o.b, o.tx}, {o.c, o.d, o.ty}, {o.g, o.h, o.i}};
    double M[3][3] = {};
    for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 3; ++k)
            for (int q = 0; q < 3; ++q) M[r][k] += A[r][q] * B[q][k];
    Xf x;
    x.a = M[0][0], x.b = M[0][1], x.tx = M[0][2], x.c = M[1][0], x.d = M[1][1], x.ty = M[1][2], x.g = M[2][0], x.h = M[2][1], x.i = M[2][2];
    if (x.g == 0 && x.h == 0 && x.i != 1 && std::fabs(x.i) > 1e-18) {
        const double k = 1 / x.i;
        x.a *= k, x.b *= k, x.c *= k, x.d *= k, x.tx *= k, x.ty *= k, x.i = 1;
    }
    return x;
}

namespace {

double num(const json& obj, const char* key, int idx, double frame, double def) {
    if (!obj.contains(key)) return def;
    const json& v = obj[key];
    if (idx >= 0 && v.is_array()) return idx < (int)v.size() ? params::evalScalar(v[idx], frame, def) : def;
    return params::evalScalar(v, frame, def);
}

}  // namespace

Xf transformAt(const json& s, double frame) {
    Xf m;
    if (s.contains("transform") && s["transform"].is_object()) {
        const json& t = s["transform"];
        double tx = num(t, "translate", 0, frame, 0) + num(t, "extra_translate", 0, frame, 0),
               ty = num(t, "translate", 1, frame, 0) + num(t, "extra_translate", 1, frame, 0);
        double rot = num(t, "rotate", -1, frame, 0) * M_PI / 180.0;
        double sx = num(t, "scale", 0, frame, 1), sy = t.contains("scale") && t["scale"].is_array() ? num(t, "scale", 1, frame, 1) : sx;
        double kx = num(t, "skew", 0, frame, 0), ky = num(t, "skew", 1, frame, 0);
        double cx = num(t, "center", 0, frame, 0), cy = num(t, "center", 1, frame, 0);
        double cs = std::cos(rot), sn = std::sin(rot);
        // "aspect": the pixel aspect the turn was made at (as shown, a turned shape keeps its form, #273)
        const double par = std::clamp(num(t, "aspect", -1, frame, 1), 0.01, 100.0);
        // R * K * S, K = [[1, kx], [ky, 1]] (a shear)
        const double s00 = sx, s01 = kx * sy, s10 = ky * sx, s11 = sy;
        m.a = cs * s00 - sn * s10;
        m.b = cs * s01 - sn * s11;
        m.c = sn * s00 + cs * s10;
        m.d = sn * s01 + cs * s11;
        m.b /= par, m.c *= par;
        m.tx = tx + cx - (m.a * cx + m.b * cy);
        m.ty = ty + cy - (m.c * cx + m.d * cy);
    }
    if (s.contains("matrix") && s["matrix"].is_array() && s["matrix"].size() == 9) {
        const json& e = s["matrix"];
        auto v = [&](int k, double def) { return params::evalScalar(e[k], frame, def); };
        Xf x;
        x.a = v(0, 1), x.b = v(1, 0), x.tx = v(2, 0), x.c = v(3, 0), x.d = v(4, 1), x.ty = v(5, 0), x.g = v(6, 0), x.h = v(7, 0), x.i = v(8, 1);
        m = m * x;  // the extra matrix first, then the controls
    }
    return m;
}

bool isLayer(const json& s) {
    if (!s.is_object()) return false;
    const auto k = s.find("kind");
    return k != s.end() && k->is_string() && k->get_ref<const std::string&>() == "layer";
}

Layers::Layers(const json& items) {
    if (!items.is_array()) return;
    for (const json& it : items) {
        if (!isLayer(it)) continue;
        const auto nm = it.find("name");
        byName_[nm != it.end() && nm->is_string() ? nm->get_ref<const std::string&>() : std::string()] = &it;  // (the last wins)
    }
}

const json* Layers::find(const std::string& name) const {
    const auto it = byName_.find(name);
    return it == byName_.end() ? nullptr : it->second;
}

namespace {
std::string parentOf(const json& s) {
    if (!s.is_object()) return {};
    const auto p = s.find("parent");
    return p != s.end() && p->is_string() ? p->get<std::string>() : std::string();
}
}  // namespace

bool shown(const Layers& layers, const json& s, double frame) {
    if (isLayer(s) || !s.value("visible", true) || !alive(s, frame)) return false;
    std::string p = parentOf(s);
    for (int depth = 0; !p.empty() && depth < 32; ++depth) {  // a hidden layer hides what's in it
        const json* layer = layers.find(p);
        if (!layer) break;
        if (!layer->value("visible", true)) return false;
        p = parentOf(*layer);
    }
    return true;
}

Xf parentTransformAt(const Layers& layers, const json& s, double frame) {
    Xf m;
    std::string p = parentOf(s);
    for (int depth = 0; !p.empty() && depth < 32; ++depth) {  // (a loop can't hang it)
        const json* layer = layers.find(p);
        if (!layer) break;
        m = transformAt(*layer, frame) * m;  // outer layers apply last
        p = parentOf(*layer);
    }
    return m;
}

Xf worldTransformAt(const Layers& layers, const json& s, double frame) { return parentTransformAt(layers, s, frame) * transformAt(s, frame); }

// One item on its own: no need to index every layer when it's in none
bool shown(const json& items, const json& s, double frame) {
    if (isLayer(s) || !s.value("visible", true) || !alive(s, frame)) return false;
    return parentOf(s).empty() || shown(Layers(items), s, frame);
}
Xf parentTransformAt(const json& items, const json& s, double frame) {
    return parentOf(s).empty() ? Xf() : parentTransformAt(Layers(items), s, frame);
}
Xf worldTransformAt(const json& items, const json& s, double frame) { return parentTransformAt(items, s, frame) * transformAt(s, frame); }

std::vector<std::array<double, 3>> pointPath(const json& items, const json& shape, int point, double first, double last) {
    std::vector<std::array<double, 3>> out;
    if (point < 0 || isLayer(shape)) return out;
    for (double f = std::round(first); f <= std::round(last) + 1e-9; f += 1) {
        if (!alive(shape, f)) continue;
        double x, y;
        if (isStroke(shape)) {
            if (!shape.contains("points") || point >= (int)shape["points"].size()) break;
            const json& e = shape["points"][point];
            x = e[0].get<double>(), y = e[1].get<double>();
        } else {
            const Pts pts = pointsAt(shape, f);
            if (point >= (int)pts.size()) break;
            x = pts[point].x, y = pts[point].y;
        }
        const V2 q = worldTransformAt(items, shape, f).apply(x, y);
        out.push_back({f, q.x, q.y});
    }
    return out;
}

json pointsToTracks(const json& items, const std::vector<std::pair<int, int>>& points, double first, double last) {
    json tracks = json::array();
    if (!items.is_array()) return tracks;
    for (auto [si, pi] : points) {
        if (si < 0 || si >= (int)items.size()) continue;
        const json& item = items[si];
        auto path = pointPath(items, item, pi, first, last);
        if (path.empty()) continue;
        json keys = json::array();
        for (auto& [f, x, y] : path)
            keys.push_back({f, std::round(x * 1000) / 1000, std::round(y * 1000) / 1000, 1.0, 0});
        tracks.push_back({{"name", item.value("name", std::string("shape")) + "." + std::to_string(pi + 1)},
                          {"enabled", true}, {"T", true}, {"R", false}, {"S", false},
                          {"pattern", {-15, -15, 15, 15}}, {"search", {-40, -40, 40, 40}},
                          {"keys", keys}});
    }
    return tracks;
}

bool alive(const json& s, double frame) {
    if (!s.contains("life") || !s["life"].is_object()) return true;
    const json& l = s["life"];
    std::string type = l.value("type", std::string("all"));
    double a = l.value("start", 0.0), b = l.value("end", 0.0);
    double f = std::round(frame);
    if (type == "single") return std::fabs(f - std::round(a)) < 0.5;
    if (type == "range") return f >= a && f <= b;
    if (type == "to") return f <= b;
    if (type == "from") return f >= a;
    return true;
}

namespace {

// An X-spline (Power Roto) as Bezier points, one per control point. Each point's type s blends three
// ways of passing it: -1 smooth (through the point, the tangent along its neighbours, as a cardinal
// spline), 0 a corner (through it, no tangents) and 1 B-spline (pulled towards it, as a uniform cubic
// B-spline). In between, the tangents shrink towards the corner and the curve moves towards the
// B-spline's. Open curves end on their end points.
Pts xsplineToBezier(const Pts& p, bool closed) {
    const int n = (int)p.size();
    Pts r(n);
    auto P = [&](int i) -> const Pt& { return closed ? p[(i % n + n) % n] : p[std::clamp(i, 0, n - 1)]; };
    for (int i = 0; i < n; ++i) {
        const Pt &a = P(i - 1), &b = P(i), &c = P(i + 1);
        const bool end = !closed && (i == 0 || i == n - 1);
        const double t = end ? std::min(0.0, std::clamp(b.s, -1.0, 1.0)) : std::clamp(b.s, -1.0, 1.0);
        Pt& o = r[i];
        if (t <= 0) {  // smooth (cardinal) to corner
            const double w = -t;
            o.x = b.x, o.y = b.y;
            const double tx = (c.x - a.x) / 6 * w, ty = (c.y - a.y) / 6 * w;
            o.rx = tx, o.ry = ty, o.lx = -tx, o.ly = -ty;
            if (end) {  // one-sided at an open end: towards the only neighbour
                const Pt& nb = i == 0 ? c : a;
                const double hx = (nb.x - b.x) / 3 * w, hy = (nb.y - b.y) / 3 * w;
                if (i == 0) o.rx = hx, o.ry = hy, o.lx = o.ly = 0;
                else o.lx = hx, o.ly = hy, o.rx = o.ry = 0;
            }
        } else {  // corner to B-spline
            const double jx = b.x + ((a.x + 4 * b.x + c.x) / 6 - b.x) * t, jy = b.y + ((a.y + 4 * b.y + c.y) / 6 - b.y) * t;
            o.x = jx, o.y = jy;
            o.rx = ((2 * b.x + c.x) / 3 - jx) * t, o.ry = ((2 * b.y + c.y) / 3 - jy) * t;
            o.lx = ((a.x + 2 * b.x) / 3 - jx) * t, o.ly = ((a.y + 2 * b.y) / 3 - jy) * t;
        }
        o.fx = b.fx, o.fy = b.fy, o.dw = b.dw, o.df = b.df;
    }
    return r;
}

}  // namespace

Pts toBezier(const json& s, const Pts& p) {
    const std::string kind = s.value("kind", std::string());
    if (kind == "xspline" && p.size() >= 2) return xsplineToBezier(p, s.value("closed", true));
    if (kind != "bspline" || p.size() < 3) return p;
    // Closed uniform cubic B-spline as Bezier segments; tension pulls the curve
    // towards the control points (1 = through them), plus each point's own weight.
    const int n = (int)p.size();
    const double tau = std::clamp(s.value("tension", 0.0), 0.0, 1.0);
    Pts r(n);
    auto P = [&](int i) -> const Pt& { return p[(i % n + n) % n]; };
    for (int i = 0; i < n; ++i) {
        const Pt &a = P(i - 1), &b = P(i), &c = P(i + 1);
        double jx = (a.x + 4 * b.x + c.x) / 6, jy = (a.y + 4 * b.y + c.y) / 6;
        const double tw = std::clamp(tau + b.s, 0.0, 1.0);
        jx += (b.x - jx) * tw;
        jy += (b.y - jy) * tw;
        r[i].x = jx;
        r[i].y = jy;
        r[i].rx = (2 * b.x + c.x) / 3 - jx;
        r[i].ry = (2 * b.y + c.y) / 3 - jy;
        r[i].lx = (a.x + 2 * b.x) / 3 - jx;
        r[i].ly = (a.y + 2 * b.y) / 3 - jy;
        r[i].fx = b.fx;
        r[i].fy = b.fy;
    }
    return r;
}

Pts curveAt(const json& s, double frame, const Xf& parent) {
    Pts c = toBezier(s, pointsAt(s, frame));
    const Xf m = parent * transformAt(s, frame);
    if (m.identity()) return c;
    const bool aff = m.affine();
    for (auto& p : c) {
        if (!aff) {  // projective: the handles' ends as positions
            p = mapPt(p, [&](double x, double y) { return m.apply(x, y); });
            continue;
        }
        const V2 q = m.apply(p.x, p.y), l = m.linear(p.lx, p.ly), r = m.linear(p.rx, p.ry), f = m.linear(p.fx, p.fy);
        const V2 fl = m.linear(p.flx, p.fly), fr = m.linear(p.frx, p.fry);
        p.x = q.x, p.y = q.y, p.lx = l.x, p.ly = l.y, p.rx = r.x, p.ry = r.y, p.fx = f.x, p.fy = f.y;
        p.flx = fl.x, p.fly = fl.y, p.frx = fr.x, p.fry = fr.y;
    }
    return c;
}

// ------------------------------------------------------------------ editing

namespace {

void sortKeys(json& s) {
    std::sort(s["anim"].begin(), s["anim"].end(), [](const json& a, const json& b) { return a[0].get<double>() < b[0].get<double>(); });
}

void putKey(json& s, double frame, const Pts& pts) {
    for (auto& k : s["anim"])
        if (std::fabs(k[0].get<double>() - frame) < 1e-6) {
            k[1] = ptsJson(pts);
            return;
        }
    s["anim"].push_back({frame, ptsJson(pts)});
    sortKeys(s);
}

}  // namespace

void setPointsAt(json& s, double frame, const Pts& pts, bool autokey) {
    if (!animated(s)) {
        if (autokey) {
            s["anim"] = json::array({{frame, ptsJson(pts)}});
            s.erase("points");
        } else {
            s["points"] = ptsJson(pts);
        }
        return;
    }
    if (autokey || hasKeyAt(s, frame)) {
        putKey(s, frame, pts);
        return;
    }
    // Autokey off between keys: move every key by the same offset.
    Pts cur = pointsAt(s, frame);
    for (auto& k : s["anim"]) {
        Pts kp = parsePts(k[1]);
        if (kp.size() != pts.size() || cur.size() != pts.size()) continue;
        for (size_t i = 0; i < kp.size(); ++i)
            for (int c = 0; c < kComps; ++c) comp(kp[i], c) += comp(pts[i], c) - comp(cur[i], c);
        k[1] = ptsJson(kp);
    }
}

void setKey(json& s, double frame) {
    Pts cur = pointsAt(s, frame);
    if (!animated(s)) {
        s["anim"] = json::array();
        s.erase("points");
    }
    putKey(s, frame, cur);
}

void deleteKey(json& s, double frame) {
    if (!animated(s)) return;
    Pts cur = pointsAt(s, frame);
    json& a = s["anim"];
    for (size_t i = 0; i < a.size(); ++i)
        if (std::fabs(a[i][0].get<double>() - frame) < 1e-6) {
            a.erase(a.begin() + (long)i);
            break;
        }
    if (a.empty()) {  // last key gone: the shape stays where it was, unanimated
        s.erase("anim");
        s["points"] = ptsJson(cur);
    }
}

namespace {

// B-splines: a new control point between two others (the curve barely moves).
Pts insertControl(const Pts& p, int seg) {
    Pts r = p;
    const int n = (int)p.size();
    if (n < 2) return r;
    const Pt &a = p[seg % n], &b = p[(seg + 1) % n];
    Pt m;
    m.x = (a.x + b.x) / 2;
    m.y = (a.y + b.y) / 2;
    m.fx = (a.fx + b.fx) / 2;
    m.fy = (a.fy + b.fy) / 2;
    m.s = (a.s + b.s) / 2;
    r.insert(r.begin() + seg + 1, m);
    return r;
}

}  // namespace

void insertPoint(json& s, int seg, double t, double frame) {
    (void)frame;
    bool closed = s.value("closed", true);
    const std::string kind = s.value("kind", std::string());
    const bool bspline = kind == "bspline" || kind == "xspline";  // (control points: a new one between two)
    auto split = [&](const Pts& p) { return bspline ? insertControl(p, seg) : splitSegment(p, closed, seg, t); };
    if (!animated(s)) {
        s["points"] = ptsJson(split(parsePts(s.value("points", json::array()))));
        return;
    }
    for (auto& k : s["anim"]) k[1] = ptsJson(split(parsePts(k[1])));
}

void deletePoints(json& s, const std::vector<int>& idx) {
    auto del = [&](Pts p) {
        Pts r;
        for (int i = 0; i < (int)p.size(); ++i)
            if (std::find(idx.begin(), idx.end(), i) == idx.end()) r.push_back(p[i]);
        return r;
    };
    if (!animated(s)) {
        s["points"] = ptsJson(del(parsePts(s.value("points", json::array()))));
        return;
    }
    for (auto& k : s["anim"]) k[1] = ptsJson(del(parsePts(k[1])));
}

void setAnimValue(json& v, double frame, double value, bool autokey) {
    if (params::isAnimated(v)) {
        json& keys = v["keys"];
        for (auto& k : keys)
            if (std::fabs(k[0].get<double>() - frame) < 1e-6) {
                k[1] = value;
                return;
            }
        keys.push_back({frame, value});
        std::sort(keys.begin(), keys.end(), [](const json& a, const json& b) { return a[0].get<double>() < b[0].get<double>(); });
        return;
    }
    if (autokey) v = {{"keys", json::array({{frame, value}})}, {"interp", "smooth"}};
    else v = value;
}

// ------------------------------------------------------------------ geometry

namespace {

V2 bez(const V2& a, const V2& b, const V2& c, const V2& d, double t) {
    double u = 1 - t;
    double w0 = u * u * u, w1 = 3 * u * u * t, w2 = 3 * u * t * t, w3 = t * t * t;
    return {w0 * a.x + w1 * b.x + w2 * c.x + w3 * d.x, w0 * a.y + w1 * b.y + w2 * c.y + w3 * d.y};
}

struct Seg {
    V2 a, b, c, d;
    bool straight;
};

Seg segment(const Pts& pts, int i, double scale) {
    const int n = (int)pts.size();
    const Pt& p = pts[i];
    const Pt& q = pts[(i + 1) % n];
    return {{p.x * scale, p.y * scale},
            {(p.x + p.rx) * scale, (p.y + p.ry) * scale},
            {(q.x + q.lx) * scale, (q.y + q.ly) * scale},
            {q.x * scale, q.y * scale},
            p.rx == 0 && p.ry == 0 && q.lx == 0 && q.ly == 0};
}

// Chords needed to stay within ~0.05 px of a segment (bound on the second derivative).
int stepsFor(const Seg& s) {
    if (s.straight) return 1;
    double ddx = std::max(std::fabs(s.a.x - 2 * s.b.x + s.c.x), std::fabs(s.b.x - 2 * s.c.x + s.d.x));
    double ddy = std::max(std::fabs(s.a.y - 2 * s.b.y + s.c.y), std::fabs(s.b.y - 2 * s.c.y + s.d.y));
    double m = 6.0 * std::hypot(ddx, ddy);
    return std::clamp((int)std::ceil(std::sqrt(m / (8 * 0.05))), 2, 400);
}

std::vector<V2> flattenWith(const Pts& pts, bool closed, double scale, const std::vector<int>& steps,
                            std::vector<int>* segOf, std::vector<double>* tOf) {
    std::vector<V2> out;
    if (segOf) segOf->clear();
    if (tOf) tOf->clear();
    const int n = (int)pts.size();
    if (n == 0) return out;
    const int segs = closed ? n : n - 1;
    for (int i = 0; i < segs; ++i) {
        Seg s = segment(pts, i, scale);
        for (int k = 0; k < steps[i]; ++k) {
            double t = (double)k / steps[i];
            out.push_back(k == 0 ? s.a : bez(s.a, s.b, s.c, s.d, t));
            if (segOf) segOf->push_back(i);
            if (tOf) tOf->push_back(t);
        }
    }
    if (!closed) {
        out.push_back({pts[n - 1].x * scale, pts[n - 1].y * scale});
        if (segOf) segOf->push_back(n - 1);
        if (tOf) tOf->push_back(0);
    }
    return out;
}

std::vector<int> stepsOf(const Pts& pts, bool closed, double scale) {
    const int n = (int)pts.size();
    std::vector<int> st;
    for (int i = 0; i < (closed ? n : n - 1); ++i) st.push_back(stepsFor(segment(pts, i, scale)));
    return st;
}

// The feather's falloff curve, 0 at the outer edge to 1 inside: linear; smooth (eased at both
// ends); smooth0 / smooth1 (eased at the outer / inner end only). Then raised to `falloff`.
double smooth01(double t, double falloff, int type = kFeatherSmooth) {
    t = std::clamp(t, 0.0, 1.0);
    double s = type == kFeatherLinear ? t : type == kFeatherSmooth0 ? t * t : type == kFeatherSmooth1 ? 1 - (1 - t) * (1 - t)
                                                                                                      : t * t * (3 - 2 * t);
    return falloff != 1.0 && falloff > 0 ? std::pow(s, falloff) : s;
}

// Triangle with per-vertex alpha, max-composited into cov. Pixels whose centre is up to `reach`
// pixels outside the triangle get the alpha carried on past its edge (clamped to 0..1), so a ramp
// that meets the anti-aliased inside of the shape at full alpha has no half-covered seam (#161).
void rasterTriangle(const V2& p0, const V2& p1, const V2& p2, double a0, double a1, double a2, const Region& r,
                    double falloff, std::vector<float>& cov, int type, double reach = 0.0) {
    double area = (p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y);
    if (std::fabs(area) < 1e-9) return;
    const int pad = reach > 0 ? (int)std::ceil(reach) : 0;
    int x1 = std::max(r.x1, (int)std::floor(std::min({p0.x, p1.x, p2.x})) - pad);
    int x2 = std::min(r.x2, (int)std::ceil(std::max({p0.x, p1.x, p2.x})) + 1 + pad);
    int y1 = std::max(r.y1, (int)std::floor(std::min({p0.y, p1.y, p2.y})) - pad);
    int y2 = std::min(r.y2, (int)std::ceil(std::max({p0.y, p1.y, p2.y})) + 1 + pad);
    const int W = r.x2 - r.x1;
    // A barycentric weight of -t is t times the opposite vertex's height outside that edge.
    const double aa = std::fabs(area);
    const double h0 = aa / std::max(1e-12, std::hypot(p2.x - p1.x, p2.y - p1.y));
    const double h1 = aa / std::max(1e-12, std::hypot(p0.x - p2.x, p0.y - p2.y));
    const double h2 = aa / std::max(1e-12, std::hypot(p1.x - p0.x, p1.y - p0.y));
    for (int y = y1; y < y2; ++y) {
        double cy = y + 0.5;
        for (int x = x1; x < x2; ++x) {
            double cx = x + 0.5;
            double w0 = ((p1.x - cx) * (p2.y - cy) - (p2.x - cx) * (p1.y - cy)) / area;
            double w1 = ((p2.x - cx) * (p0.y - cy) - (p0.x - cx) * (p2.y - cy)) / area;
            double w2 = 1 - w0 - w1;
            if (w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9) {
                if (reach <= 0) continue;
                const double out = std::max({-w0 * h0, -w1 * h1, -w2 * h2});
                if (out > reach) continue;
            }
            float v = (float)smooth01(w0 * a0 + w1 * a1 + w2 * a2, falloff, type);
            float& o = cov[(size_t)(y - r.y1) * W + (x - r.x1)];
            o = std::max(o, v);
        }
    }
}

}  // namespace

std::vector<V2> flatten(const Pts& pts, bool closed, double scale, std::vector<int>* segOf, std::vector<double>* tOf) {
    return flattenWith(pts, closed, scale, stepsOf(pts, closed, scale), segOf, tOf);
}

Pts splitSegment(const Pts& pts, bool closed, int seg, double t) {
    const int n = (int)pts.size();
    if (n < 2 || seg < 0 || seg >= (closed ? n : n - 1)) return pts;
    Pts r = pts;
    Pt& p = r[seg];
    Pt& q = r[(seg + 1) % n];
    V2 a{p.x, p.y}, b{p.x + p.rx, p.y + p.ry}, c{q.x + q.lx, q.y + q.ly}, d{q.x, q.y};
    auto lerp = [](V2 u, V2 v, double s) { return V2{u.x + (v.x - u.x) * s, u.y + (v.y - u.y) * s}; };
    V2 ab = lerp(a, b, t), bc = lerp(b, c, t), cd = lerp(c, d, t);
    V2 abc = lerp(ab, bc, t), bcd = lerp(bc, cd, t), m = lerp(abc, bcd, t);
    Pt np{m.x, m.y, abc.x - m.x, abc.y - m.y, bcd.x - m.x, bcd.y - m.y, p.fx + (q.fx - p.fx) * t, p.fy + (q.fy - p.fy) * t};
    if (p.featherTangents() || q.featherTangents()) {
        // The feather curve has its own shape here: split it too, so it doesn't move, and keep
        // its new handles as offsets from the main curve's.
        V2 fa{p.x + p.fx, p.y + p.fy}, fb{fa.x + p.rx + p.frx, fa.y + p.ry + p.fry}, fd{q.x + q.fx, q.y + q.fy},
            fc{fd.x + q.lx + q.flx, fd.y + q.ly + q.fly};
        V2 fab = lerp(fa, fb, t), fbc = lerp(fb, fc, t), fcd = lerp(fc, fd, t);
        V2 fabc = lerp(fab, fbc, t), fbcd = lerp(fbc, fcd, t), fm = lerp(fabc, fbcd, t);
        np.fx = fm.x - m.x, np.fy = fm.y - m.y;
        np.flx = (fabc.x - fm.x) - np.lx, np.fly = (fabc.y - fm.y) - np.ly;
        np.frx = (fbcd.x - fm.x) - np.rx, np.fry = (fbcd.y - fm.y) - np.ry;
        p.frx = (fab.x - fa.x) - (ab.x - a.x), p.fry = (fab.y - fa.y) - (ab.y - a.y);
        q.flx = (fcd.x - fd.x) - (cd.x - d.x), q.fly = (fcd.y - fd.y) - (cd.y - d.y);
    }
    p.rx = ab.x - a.x;
    p.ry = ab.y - a.y;
    q.lx = cd.x - d.x;
    q.ly = cd.y - d.y;
    r.insert(r.begin() + seg + 1, np);
    return r;
}

void smoothPoint(Pts& pts, bool closed, int i) {
    const int n = (int)pts.size();
    if (n < 2 || i < 0 || i >= n) return;
    int a = i - 1, b = i + 1;
    if (closed) {
        a = (a + n) % n;
        b %= n;
    } else {
        a = std::max(a, 0);
        b = std::min(b, n - 1);
    }
    double dx = pts[b].x - pts[a].x, dy = pts[b].y - pts[a].y;
    double len = std::hypot(dx, dy);
    if (len < 1e-9) return;
    double lp = std::hypot(pts[i].x - pts[a].x, pts[i].y - pts[a].y) / 3.0;
    double ln = std::hypot(pts[b].x - pts[i].x, pts[b].y - pts[i].y) / 3.0;
    pts[i].lx = -dx / len * lp;
    pts[i].ly = -dy / len * lp;
    pts[i].rx = dx / len * ln;
    pts[i].ry = dy / len * ln;
}

void cuspPoint(Pts& pts, int i) {
    if (i < 0 || i >= (int)pts.size()) return;
    pts[i].lx = pts[i].ly = pts[i].rx = pts[i].ry = 0;
    pts[i].flx = pts[i].fly = pts[i].frx = pts[i].fry = 0;  // (the feather's corner too)
}

V2 outwardNormal(const Pts& pts, int i) {
    const int n = (int)pts.size();
    if (n < 2) return {0, 0};
    const Pt& p = pts[i];
    double dx = p.rx - p.lx, dy = p.ry - p.ly;
    if (std::hypot(dx, dy) < 1e-9) {
        dx = pts[(i + 1) % n].x - pts[(i - 1 + n) % n].x;
        dy = pts[(i + 1) % n].y - pts[(i - 1 + n) % n].y;
    }
    double len = std::hypot(dx, dy);
    if (len < 1e-9) return {0, 0};
    double area = 0;  // shoelace: > 0 counter-clockwise
    for (int k = 0; k < n; ++k) area += pts[k].x * pts[(k + 1) % n].y - pts[(k + 1) % n].x * pts[k].y;
    double s = area >= 0 ? 1 : -1;  // interior on the left when counter-clockwise
    return {s * dy / len, -s * dx / len};
}

Pts ellipse(double cx, double cy, double rx, double ry) {
    const double k = 0.5522847498;  // cubic Bezier circle
    return {{cx + rx, cy, 0, -k * ry, 0, k * ry},
            {cx, cy + ry, k * rx, 0, -k * rx, 0},
            {cx - rx, cy, 0, k * ry, 0, -k * ry},
            {cx, cy - ry, -k * rx, 0, k * rx, 0}};
}

Pts rectangle(double x1, double y1, double x2, double y2) {
    return {{x1, y1}, {x2, y1}, {x2, y2}, {x1, y2}};
}

// ------------------------------------------------------------------ rasterising

void rasterize(const std::vector<V2>& poly, const Region& r, double feather, double falloff, std::vector<float>& cov, int type,
               double grow) {
    const int W = r.x2 - r.x1, H = r.y2 - r.y1;
    cov.assign((size_t)std::max(0, W) * std::max(0, H), 0.0f);
    const size_t n = poly.size();
    if (n < 3 || W <= 0 || H <= 0) return;
    const double f = std::fabs(feather) < 0.5 ? 0.0 : feather;
    const double band = std::fabs(f) + std::fabs(grow) + 1.0;  // distances beyond this don't change the result

    struct Edge {
        double ax, ay, bx, by, dx, dy, len2, ylo, yhi, xlo, xhi;
    };
    std::vector<Edge> edges;
    edges.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const V2& a = poly[i];
        const V2& b = poly[(i + 1) % n];
        Edge e{a.x, a.y, b.x, b.y, b.x - a.x, b.y - a.y, 0, std::min(a.y, b.y), std::max(a.y, b.y),
               std::min(a.x, b.x), std::max(a.x, b.x)};
        e.len2 = e.dx * e.dx + e.dy * e.dy;
        edges.push_back(e);
    }
    // Edges close enough to this region to matter for the soft edge.
    std::vector<const Edge*> nearEdges;
    for (auto& e : edges)
        if (e.xhi + band >= r.x1 && e.xlo - band <= r.x2 && e.yhi + band >= r.y1 && e.ylo - band <= r.y2) nearEdges.push_back(&e);

    std::vector<std::pair<double, int>> xs;
    std::vector<const Edge*> rowNear;
    for (int y = r.y1; y < r.y2; ++y) {
        const double cy = y + 0.5;
        // Crossings of the scanline (non-zero winding).
        xs.clear();
        for (auto& e : edges) {
            if ((e.ay <= cy) == (e.by <= cy)) continue;
            double x = e.ax + (cy - e.ay) * e.dx / e.dy;
            xs.emplace_back(x, e.by > e.ay ? 1 : -1);
        }
        std::sort(xs.begin(), xs.end());
        rowNear.clear();
        for (auto* e : nearEdges)
            if (e->yhi + band >= cy && e->ylo - band <= cy) rowNear.push_back(e);
        float* out = &cov[(size_t)(y - r.y1) * W];
        size_t xi = 0;
        int wind = 0;
        for (int x = r.x1; x < r.x2; ++x) {
            const double cx = x + 0.5;
            while (xi < xs.size() && xs[xi].first <= cx) wind += xs[xi++].second;
            const bool inside = wind != 0;
            double md = band;
            for (auto* e : rowNear) {
                if (cx < e->xlo - band || cx > e->xhi + band) continue;
                double t = e->len2 > 0 ? ((cx - e->ax) * e->dx + (cy - e->ay) * e->dy) / e->len2 : 0.0;
                t = std::clamp(t, 0.0, 1.0);
                double px = e->ax + t * e->dx - cx, py = e->ay + t * e->dy - cy;
                md = std::min(md, std::sqrt(px * px + py * py));
            }
            const double sd = (inside ? md : -md) + grow;  // signed distance to the (grown) edge, positive inside
            double a;
            if (f == 0.0) a = std::clamp(sd + 0.5, 0.0, 1.0);
            else if (f > 0) a = smooth01((sd + f) / f, falloff, type);  // soft edge outside the shape
            else a = smooth01(sd / -f, falloff, type);                  // soft edge inside the shape
            out[x - r.x1] = (float)a;
        }
    }
}

void rasterizeShape(const Pts& curve, double scale, const Region& r, double feather, double falloff, std::vector<float>& cov,
                    int type, double grow) {
    bool perPoint = false;
    for (auto& p : curve) perPoint = perPoint || p.feathered();
    if (!perPoint) {
        rasterize(flatten(curve, true, scale), r, feather, falloff, cov, type, grow);
        return;
    }
    // Per-point feather: the feather curve is the curve moved by each point's
    // feather offset. Alpha is 1 inside both curves and ramps between them
    // (1 at the curve, 0 at the feather for outward points; the other way round
    // for inward ones), built from matching samples of the two curves.
    Pts fc = featherCurve(curve);  // (with its own tangents, #147)
    std::vector<int> st = stepsOf(curve, true, scale), st2 = stepsOf(fc, true, scale);
    for (size_t i = 0; i < st.size(); ++i) st[i] = std::max(st[i], st2[i]);
    std::vector<int> segOf;
    std::vector<double> tOf;
    std::vector<V2> mp = flattenWith(curve, true, scale, st, &segOf, &tOf);
    std::vector<V2> fp = flattenWith(fc, true, scale, st, nullptr, nullptr);
    std::vector<float> covMain, covF;
    rasterize(mp, r, feather, falloff, covMain, type, grow);
    rasterize(fp, r, 0, 1, covF, type, grow);
    cov.resize(covMain.size());
    for (size_t i = 0; i < cov.size(); ++i) cov[i] = std::min(covMain[i], covF[i]);
    // Which way each point's feather goes.
    const int n = (int)curve.size();
    std::vector<double> outward(n, 1.0);
    for (int i = 0; i < n; ++i)
        if (curve[i].fx != 0 || curve[i].fy != 0) {
            V2 nrm = outwardNormal(curve, i);
            outward[i] = nrm.x * curve[i].fx + nrm.y * curve[i].fy >= 0 ? 1.0 : 0.0;
        }
    const size_t m = mp.size();
    auto amain = [&](size_t k) {
        int s = segOf[k];
        return outward[s] + (outward[(s + 1) % n] - outward[s]) * tOf[k];
    };
    for (size_t k = 0; k < m; ++k) {
        size_t k2 = (k + 1) % m;
        double a0 = amain(k), a1 = amain(k2);
        // Skip slivers where the feather hasn't moved (nothing to ramp).
        if (std::hypot(mp[k].x - fp[k].x, mp[k].y - fp[k].y) < 0.05 && std::hypot(mp[k2].x - fp[k2].x, mp[k2].y - fp[k2].y) < 0.05)
            continue;
        // Carried on 0.75 px: the ramp reaches 1 where it meets the inner curve, whose own
        // anti-aliased edge would otherwise leave a thin half-alpha line there (#161).
        rasterTriangle(mp[k], mp[k2], fp[k2], a0, a1, 1 - a1, r, falloff, cov, type, 0.75);
        rasterTriangle(mp[k], fp[k2], fp[k], a0, 1 - a1, 1 - a0, r, falloff, cov, type, 0.75);
    }
}

int featherType(const std::string& name) {
    if (name == "linear") return kFeatherLinear;
    if (name == "smooth0") return kFeatherSmooth0;
    if (name == "smooth1") return kFeatherSmooth1;
    return kFeatherSmooth;
}

namespace {
// Signed distance from (px, py) (relative to the segment's start) to the hull of a circle of radius ra at
// the start and one of radius rb at (bx, by): negative inside. (Inigo Quilez's uneven capsule.)
double unevenCapsuleDist(double px, double py, double bx, double by, double h, double ra, double rb) {
    if (h <= 1e-12) return std::hypot(px, py) - std::max(ra, rb);
    const double b = ra - rb;
    if (b * b >= h) {  // one end's circle holds the other: the bigger circle
        return b > 0 ? std::hypot(px, py) - ra : std::hypot(px - bx, py - by) - rb;
    }
    const double qx = std::abs(px * by - py * bx) / h, qy = (px * bx + py * by) / h;
    const double cx = std::sqrt(h - b * b), cy = b;
    const double k = cx * qy - cy * qx, m = cx * qx + cy * qy, n = qx * qx + qy * qy;
    if (k < 0.0) return std::sqrt(h * n) - ra;
    if (k > cx) return std::sqrt(h * (n + 1.0 - 2.0 * qy)) - rb;
    return m - ra;
}
}  // namespace

void rasterizeOpen(const Pts& curve, double scale, const Region& r, double width, double feather, double falloff, std::vector<float>& cov,
                   int type, double grow) {
    const int W = r.x2 - r.x1, H = r.y2 - r.y1;
    cov.assign((size_t)std::max(0, W) * std::max(0, H), 0.0f);
    if (W <= 0 || H <= 0 || curve.size() < 2) return;
    std::vector<int> segOf;
    std::vector<double> tOf;
    const std::vector<V2> line = flatten(curve, false, scale, &segOf, &tOf);
    // the width and feather along the line: the shape's, plus each point's own, eased between points
    std::vector<double> half(line.size()), fea(line.size());
    for (size_t k = 0; k < line.size(); ++k) {
        const int sg = k < segOf.size() ? std::clamp(segOf[k], 0, (int)curve.size() - 1) : 0;
        const int sn = std::min(sg + 1, (int)curve.size() - 1);
        const double t = k < tOf.size() ? std::clamp(tOf[k], 0.0, 1.0) : 0.0;
        const double dw = curve[sg].dw + (curve[sn].dw - curve[sg].dw) * t, df = curve[sg].df + (curve[sn].df - curve[sg].df) * t;
        half[k] = std::max(0.25, (width + dw) * scale * 0.5 + grow);
        fea[k] = std::max(0.0, (feather + df) * scale);
    }
    // max of the coverage of each segment (a round-capped, tapered capsule), pixel by pixel near it
    for (size_t k = 0; k + 1 < line.size(); ++k) {
        const V2 a = line[k], b = line[k + 1];
        const double dx = b.x - a.x, dy = b.y - a.y, len2 = dx * dx + dy * dy;
        const double reach = std::max(half[k], half[k + 1]) + std::max({fea[k], fea[k + 1], 1.0});
        const int x1 = std::max(r.x1, (int)std::floor(std::min(a.x, b.x) - reach)), x2 = std::min(r.x2, (int)std::ceil(std::max(a.x, b.x) + reach) + 1);
        const int y1 = std::max(r.y1, (int)std::floor(std::min(a.y, b.y) - reach)), y2 = std::min(r.y2, (int)std::ceil(std::max(a.y, b.y) + reach) + 1);
        for (int y = y1; y < y2; ++y) {
            const double cy = y + 0.5;
            float* out = &cov[(size_t)(y - r.y1) * W];
            for (int x = x1; x < x2; ++x) {
                const double cx = x + 0.5;
                double t = len2 > 0 ? ((cx - a.x) * dx + (cy - a.y) * dy) / len2 : 0.0;
                t = std::clamp(t, 0.0, 1.0);
                // distance past the edge of the segment's tapered capsule: the hull of its two end circles.
                // (Not the axis distance against the width at the nearest axis point: on a taper that bulges
                // the wider end's circle out past the next segment, a lump at every point (#146).)
                const double sd = unevenCapsuleDist(cx - a.x, cy - a.y, dx, dy, len2, half[k], half[k + 1]);
                const double f = fea[k] + (fea[k + 1] - fea[k]) * t;
                double v;
                if (f > 0.5) v = sd <= 0 ? 1.0 : smooth01((f - sd) / f, falloff, type);
                else v = std::clamp(0.5 - sd, 0.0, 1.0);
                float& o = out[x - r.x1];
                o = std::max(o, (float)v);
            }
        }
    }
}

int blurType(const std::string& name) {
    if (name == "inner") return kBlurInner;
    if (name == "outer") return kBlurOuter;
    return kBlurCentred;
}

void blurCoverage(std::vector<float>& cov, int w, int h, double sigma) {
    if (sigma <= 0.25 || w <= 0 || h <= 0 || (int)cov.size() != w * h) return;
    // three box passes of radius b each way: variance 3 * b (b + 1) / 3 = b (b + 1) = sigma^2
    const int b = std::max(1, (int)std::lround(std::sqrt(sigma * sigma + 0.25) - 0.5));
    std::vector<float> line, out;
    auto pass = [&](int len, int count, int stride, int step) {  // `count` lines of `len` samples
        line.resize(len);
        out.resize(len);
        for (int l = 0; l < count; ++l) {
            float* base = cov.data() + (size_t)l * stride;
            for (int k = 0; k < len; ++k) line[k] = base[(size_t)k * step];
            for (int rep = 0; rep < 3; ++rep) {
                double sum = 0;  // (past the ends: the end value, repeated)
                for (int k = -b; k <= b; ++k) sum += line[std::clamp(k, 0, len - 1)];
                for (int k = 0; k < len; ++k) {
                    out[k] = (float)(sum / (2 * b + 1));
                    sum += line[std::min(k + b + 1, len - 1)] - line[std::max(k - b, 0)];
                }
                std::swap(line, out);
            }
            for (int k = 0; k < len; ++k) base[(size_t)k * step] = line[k];
        }
    };
    pass(w, h, w, 1);  // rows
    pass(h, w, 1, w);  // columns
}

void edgeCoverage(const std::function<void(const Region&, double, std::vector<float>&)>& raster, const Region& r, double grow,
                  double blur, int type, std::vector<float>& cov) {
    const int W = r.x2 - r.x1, H = r.y2 - r.y1;
    if (blur <= 0.25) {
        raster(r, grow, cov);
        return;
    }
    // blur reaches about 2 sigma = blur pixels each way: draw a margin around the region for it
    const double sigma = blur * 0.5;
    const int m = (int)std::ceil(3 * sigma) + 2;
    const Region big{r.x1 - m, r.y1 - m, r.x2 + m, r.y2 + m};
    const int BW = W + 2 * m, BH = H + 2 * m;
    const double off = type == kBlurOuter ? blur : type == kBlurInner ? -blur : 0.0;  // the soft edge on one side
    std::vector<float> soft;
    raster(big, grow + off, soft);
    blurCoverage(soft, BW, BH, sigma);
    std::vector<float> hard;
    if (type != kBlurCentred) raster(r, grow, hard);  // inner: never past the edge; outer: never less than inside
    cov.assign((size_t)std::max(0, W) * std::max(0, H), 0.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float v = soft[(size_t)(y + m) * BW + (x + m)];
            if (type == kBlurOuter) v = std::max(v, hard[(size_t)y * W + x]);
            else if (type == kBlurInner) v = std::min(v, hard[(size_t)y * W + x]);
            cov[(size_t)y * W + x] = v;
        }
}

// ------------------------------------------------------------------ strokes

std::vector<StrokePt> strokePoints(const json& s, double frame, const Xf& parent) {
    std::vector<StrokePt> r;
    if (!s.contains("points") || !s["points"].is_array()) return r;
    Xf m = parent * transformAt(s, frame);
    for (auto& e : s["points"]) {
        if (!e.is_array() || e.size() < 2) continue;
        StrokePt p{e[0].get<double>(), e[1].get<double>(), e.size() > 2 && e[2].is_number() ? e[2].get<double>() : 1.0};
        V2 q = m.apply(p.x, p.y);
        p.x = q.x;
        p.y = q.y;
        r.push_back(p);
    }
    return r;
}

double smoothFalloff(double t) {
    t = std::clamp(t, 0.0, 1.0);
    return t * t * (3 - 2 * t);
}

Brush brushOf(const json& s) {
    Brush b;
    b.size = s.value("size", 25.0);
    b.hardness = s.value("hardness", 0.2);
    b.spacing = s.value("spacing", 0.1);
    if (const double a = s.value("aspect", 1.0); a > 0.01 && a < 100) b.aspect = a;
    if (s.contains("write_on") && s["write_on"].is_array() && s["write_on"].size() == 2) {
        b.writeOn = std::clamp(s["write_on"][0].get<double>(), 0.0, 1.0);
        b.writeOff = std::clamp(s["write_on"][1].get<double>(), b.writeOn, 1.0);
    }
    b.buildUp = s.value("build_up", false);
    if (s.contains("pressure") && s["pressure"].is_object()) {
        b.pSize = s["pressure"].value("size", true);
        b.pOpacity = s["pressure"].value("opacity", false);
        b.pHardness = s["pressure"].value("hardness", false);
    }
    return b;
}

std::vector<StrokePt> strokeDabs(const std::vector<StrokePt>& pts, double scale, const Brush& b) {
    std::vector<StrokePt> d;
    if (pts.empty()) return d;
    const double step = std::max(0.5, b.spacing * b.size * scale);
    double total = 0;
    for (size_t i = 1; i < pts.size(); ++i) total += std::hypot((pts[i].x - pts[i - 1].x) * b.aspect, pts[i].y - pts[i - 1].y) * scale;
    const double from = b.writeOn * total, to = b.writeOff * total;
    if (from <= 0) d.push_back({pts[0].x * scale, pts[0].y * scale, pts[0].pressure});
    double walked = 0, next = from <= 0 ? step : from;
    for (size_t i = 1; i < pts.size(); ++i) {
        const double ax = pts[i - 1].x * scale, ay = pts[i - 1].y * scale, bx = pts[i].x * scale, by = pts[i].y * scale;
        const double len = std::hypot((bx - ax) * b.aspect, by - ay);
        while (next <= walked + len && next <= to + 1e-9) {
            const double t = len > 0 ? (next - walked) / len : 0;
            d.push_back({ax + (bx - ax) * t, ay + (by - ay) * t, pts[i - 1].pressure + (pts[i].pressure - pts[i - 1].pressure) * t});
            next += step;
        }
        walked += len;
        if (walked > to) break;
    }
    return d;
}

void rasterizeStroke(const std::vector<StrokePt>& pts, double scale, const Brush& b, const Region& r, std::vector<float>& cov) {
    const int W = r.x2 - r.x1, H = r.y2 - r.y1;
    cov.assign((size_t)std::max(0, W) * std::max(0, H), 0.0f);
    if (pts.empty() || W <= 0 || H <= 0) return;
    const double rad0 = std::max(0.5, b.size * scale / 2);
    for (const StrokePt& p : strokeDabs(pts, scale, b)) {
        const double pr = std::clamp(p.pressure, 0.05, 2.0);
        const double rad = rad0 * (b.pSize ? pr : 1.0), rx = rad / b.aspect;
        if (p.x + rx < r.x1 || p.x - rx > r.x2 || p.y + rad < r.y1 || p.y - rad > r.y2) continue;  // (far from this region)
        const double hard = std::clamp(b.hardness * (b.pHardness ? std::min(pr, 1.0) : 1.0), 0.0, 0.999);
        const double op = b.pOpacity ? std::min(pr, 1.0) : 1.0;
        const int x1 = std::max(r.x1, (int)std::floor(p.x - rx)), x2 = std::min(r.x2, (int)std::ceil(p.x + rx) + 1);
        const int y1 = std::max(r.y1, (int)std::floor(p.y - rad)), y2 = std::min(r.y2, (int)std::ceil(p.y + rad) + 1);
        for (int y = y1; y < y2; ++y)
            for (int x = x1; x < x2; ++x) {
                const double dd = std::hypot((x + 0.5 - p.x) * b.aspect, y + 0.5 - p.y) / rad;
                if (dd >= 1) continue;
                const float a = (float)((dd <= hard ? 1.0 : smooth01((1 - dd) / (1 - hard), 1.0)) * op);
                float& o = cov[(size_t)(y - r.y1) * W + (x - r.x1)];
                o = b.buildUp ? o + a * (1 - o) : std::max(o, a);
            }
    }
}

void rasterizeStroke(const std::vector<StrokePt>& pts, double scale, double size, double hardness, double spacing, const Region& r,
                     std::vector<float>& cov) {
    Brush b;
    b.size = size, b.hardness = hardness, b.spacing = spacing;
    rasterizeStroke(pts, scale, b, r, cov);
}

}  // namespace strata::roto

namespace strata {

namespace {

using roto::Pts;

class RotoNode : public Node {
public:
    explicit RotoNode(bool paint) : paint_(paint) {}

    int maxInputs() const override { return paint_ ? 2 : 1; }
    std::string inputLabel(int i) const override { return i == 0 ? "bg" : "bg1"; }

    std::vector<std::string> outChannels() const {
        std::string o = params.str("output", paint_ ? "rgba" : "alpha");
        if (o == "rgba") return {"R", "G", "B", "A"};
        if (o == "rgb") return {"R", "G", "B"};
        return {"A"};
    }

    const json& items() const {
        static const json empty = json::array();
        return params.has("shapes") && params.data["shapes"].is_array() ? params.data["shapes"] : empty;
    }

    // Like Node::localHash, but of what this frame draws: a RotoPaint full of single-frame cleanup
    // strokes would otherwise hash megabytes of strokes on other frames, every frame.
    uint64_t localHash(double frame) const override {
        uint64_t h = hashString(type);
        if (comp) {
            h = hashCombine(h, ((uint64_t)(uint32_t)comp->format.width << 32) | (uint32_t)comp->format.height);
            h = hashBytes(&comp->format.pixelAspect, sizeof(double), h);
            h = hashString(comp->project.ocioConfig, h);
            h = hashString(comp->project.workingSpace, h);
            h = hashString(comp->project.integerSpace, h);
        }
        bool exprs = false;
        auto add = [&](const json& v) {
            const std::string d = v.dump();
            exprs = exprs || d.find("\"expr\"") != std::string::npos;
            h = hashString(d, h);
        };
        for (auto& [k, v] : params.data.items()) {
            if (k == "shapes") continue;
            h = hashString(k, h);
            add(v);
        }
        const json& its = items();
        h = hashCombine(h, its.size());
        const roto::Layers layers(its);
        for (size_t i = 0; i < its.size(); ++i) {
            const json& it = its[i];
            if (roto::isStroke(it) && !roto::shown(layers, it, frame)) continue;  // not on this frame: no part of it
            h = hashCombine(h, i);
            add(it);
        }
        if (exprs) h = expr::hashValues(*this, frame, h);
        if (timeDependent()) h = hashBytes(&frame, sizeof(frame), h);
        return h;
    }

    bool timeDependent() const override {
        for (auto& s : items()) {
            if (roto::keyFrames(s).size() > 1) return true;
            if (s.contains("life") && s["life"].value("type", std::string("all")) != "all") return true;
            for (const char* k : {"opacity", "feather", "grow", "blur"})
                if (s.contains(k) && params::isAnimated(s[k])) return true;
            for (const char* k : {"transform", "matrix"})
                if (s.contains(k) && s[k].dump().find("\"keys\"") != std::string::npos) return true;
        }
        return Node::timeDependent();
    }

    ChannelSet channels(Engine& e, double frame) override {
        ChannelSet c = input(0) ? e.channels(input(0), frame) : rgbaChannels();
        for (auto& o : outChannels())
            if (channelIndex(c, o) < 0) c.push_back(o);
        return c;
    }

    // Sample times for motion blur (just `frame` when it's off).
    std::vector<double> sampleTimes(double frame) const {
        int n = (int)params.num("motionblur", frame, 0);
        if (n <= 0) return {frame};
        n = std::min(n, 64);
        double shutter = std::max(0.0, params.num("shutter", frame, 0.5));
        std::string off = params.str("shutter_offset", "centred");
        double t0 = off == "start" ? frame : off == "end" ? frame - shutter : frame - shutter / 2;
        std::vector<double> t;
        for (int i = 0; i < n; ++i) t.push_back(t0 + shutter * (i + 0.5) / n);
        return t;
    }

    Box dod(Engine& e, double frame) override {
        Box b = input(0) ? e.dod(input(0), frame) : Box();
        const auto fl = frameList(e, frame);
        for (size_t idx = 0; idx < fl->shown.size(); ++idx) {
            if (!fl->shown[idx]) continue;
            if (fl->strokes[idx]) {
                if (!fl->strokes[idx]->box.empty()) b = b.unite(fl->strokes[idx]->box);
            } else if (fl->shapes[idx]) {
                if (fl->shapes[idx]->invert) b = b.unite(format(e, frame).box());
                else if (!fl->shapes[idx]->bounds.empty()) b = b.unite(fl->shapes[idx]->bounds);
            }
        }
        return clipBox(e, frame, b, input(0) ? e.dod(input(0), frame) : Box());
    }

    // "clip to": what the output is kept within. no clip / union bbox: everything; bbox: the input's
    // bbox; format: the format; intersection bbox: where the input's bbox and the shapes' meet.
    std::optional<Box> clipRegion(Engine& e, double frame, const Box& inBox, const Box& shapes) {
        const std::string c = params.str("clip_to", "no clip");
        if (c == "bbox") return inBox;
        if (c == "format") return format(e, frame).box();
        if (c == "intersection bbox") return inBox.intersect(shapes);
        return std::nullopt;
    }
    Box clipBox(Engine& e, double frame, const Box& all, const Box& inBox) {
        if (params.str("clip_to", "no clip") == "no clip" || params.str("clip_to", "no clip") == "union bbox") return all;
        auto c = clipRegion(e, frame, inBox, all);
        return c ? all.intersect(*c) : all;
    }

    // Extra background needed around a region: the brushes that reach past the pixel they change (blur,
    // sharpen, smear). Not clones: a clone fetches its own source area, from whichever input it takes it.
    // Padding every tile by the largest clone offset made one stroke cloned from 2600 px away fetch a
    // 5000-pixel square of the input for every tile of the frame: 12 s for a 4K frame (#225).
    int bgPad(Engine& e, double frame) const { return frameList(e, frame)->pad; }

    Box roi(Engine& e, int idx, const Box& req, double frame) override {
        if (idx == 0) {
            const int p = bgPad(e, frame);
            return p > 0 ? req.pad(p, p) : req;
        }
        return req;
    }

    void clearCaches() override {
        {
            std::lock_guard<std::mutex> l(tilesM_);
            tiles_.clear();
            tileBytes_ = 0;
        }
        {
            std::lock_guard<std::mutex> l(fgM_);
            fg_.clear();
        }
        std::lock_guard<std::mutex> l(listM_);
        lists_.clear();
    }

    void render(RenderArgs& a, Image& out) override {
        const Box& R = a.region;
        const bool surface = surfaceReplace();
        const auto times = sampleTimes(a.frame);
        bool anyMoving = false;
        for (auto& s : items()) anyMoving = anyMoving || (!roto::isStroke(s) && !roto::isLayer(s));
        const bool blurred = times.size() > 1 && anyMoving;
        const auto fl = frameList(a.engine, a.frame);
        const size_t n = fl->shown.size();
        const uint64_t ctx = fl->keepTiles ? tileContext(a.engine, a.frame, out.channels) : 0;
        const uint64_t base = hashBytes(&R, sizeof R, ctx);
        // The tile as it was last drawn, when none of the items reaching it changed since: moving one
        // shape of fifty redraws the tiles that shape was or is on, and no others (#235).
        const uint64_t here = fl->keepTiles ? fl->reaching(R) : 0;
        size_t from = 0;
        ImagePtr same = fl->keepTiles ? tileSame(base, here) : nullptr;
        // Painting: else the tile as it was before the newest strokes, and only the new strokes
        // painted on it (#166). Redrawing every stroke for every tile after each stroke made the
        // pause after a stroke longer the more there were.
        ImagePtr prev = same || blurred || !fl->keepTiles ? nullptr : tileBefore(base, *fl, from);

        const std::string clip = params.str("clip_to", "no clip");
        const bool clips = clip != "no clip" && clip != "union bbox";
        ImagePtr bg, bg1;
        if (!same || surface || clips) {
            const int pad = input(0) && !same ? fl->pad : 0;
            bg = input(0) ? a.fetch(input(0), pad > 0 ? R.pad(pad, pad) : R) : nullptr;
        }
        if (!same) bg1 = paint_ && input(1) ? a.fetch(input(1), R) : nullptr;
        if (same || prev) {
            out.copyFrom(same ? *same : *prev);
        } else {
            if (bg) {
                out.copyFrom(*bg);
            } else {
                std::vector<float> zero(out.channels.size(), 0.0f);
                out.fill(zero.data());
            }
            if (params.flag("replace", false))  // the output channels start empty: only the shapes are in them
                for (const auto& o : outChannels())
                    if (int k = out.ch(o); k >= 0 && (!surface || o == "A"))  // (painted surface: the alpha only)
                        for (int y = R.y1; y < R.y2; ++y) {
                            float* p = out.row(y);
                            for (int x = 0; x < R.width(); ++x) p[(size_t)x * out.nch() + k] = 0.0f;
                        }
        }
        if (same) {
            if (!blurred) keepTile(base, ctx, R, fl->underEnd, n, here, same);  // (right for these items too)
        } else if (!blurred) {
            // nothing new reaches this tile (the usual case for most tiles after a stroke): the kept
            // picture is still right, so keep it for the new items as it is, without another copy
            bool touched = !prev;
            for (size_t i = from; i < n && !touched; ++i)
                touched = fl->shown[i] && (!fl->strokes[i] || !fl->strokes[i]->box.intersect(R).empty());
            composite(a, out, bg.get(), bg1.get(), a.frame, (size_t)-1, from);
            if (fl->keepTiles) keepTile(base, ctx, R, fl->underEnd, n, here, touched ? std::make_shared<Image>(out) : prev);
        } else {
            // Motion blur: average whole composites over the shutter.
            Image start(out.bounds, out.channels);
            start.copyFrom(out);
            std::vector<double> acc(out.data.size(), 0.0);
            Image tmp(out.bounds, out.channels);
            for (double t : times) {
                tmp.copyFrom(start);
                composite(a, tmp, bg.get(), bg1.get(), t);
                for (size_t i = 0; i < acc.size(); ++i) acc[i] += tmp.data[i];
            }
            for (size_t i = 0; i < acc.size(); ++i) out.data[i] = (float)(acc[i] / times.size());
            // (kept for the same items only: a stroke going on from it, or a clone looking under it,
            // needs the picture on the frame itself)
            if (fl->keepTiles) keepTile(base, ctx, R, hashCombine(fl->underEnd, 0xb1), n, here, std::make_shared<Image>(out));
        }
        if (surface) {
            // The painted patch, premultiplied by the strokes' (and shapes') alpha (#20): what merged over
            // the plate gives back the painted picture exactly. The painted picture already has the plate
            // blended in at the soft edges (stroke over plate), so the patch is that picture less the plate
            // under the uncovered part, painted - plate x (1 - alpha). (Multiplying the painted picture by
            // the alpha counted the edges twice: merged back, they came out slightly off.)
            const int iA = out.ch("A"), nch = out.nch(), W = R.width();
            std::vector<std::pair<int, int>> ks;  // (out channel, plate channel)
            for (const auto& o : outChannels())
                if (o != "A" && out.ch(o) >= 0) ks.push_back({out.ch(o), bg ? bg->ch(o) : -1});
            for (int y = R.y1; y < R.y2; ++y) {
                float* p = out.row(y);
                for (int x = 0; x < W; ++x, p += nch) {
                    const float keep = 1.0f - p[iA];
                    for (auto [k, bc] : ks) {
                        const float plate = bc >= 0 && bg->bounds.contains(R.x1 + x, y) ? bg->at(R.x1 + x, y, bc) : 0.0f;
                        p[k] -= plate * keep;
                    }
                }
            }
        }
        // clip to: outside it the output channels are what came in
        if (clips) {
            const Box inBox = input(0) ? a.engine.dod(input(0), a.frame) : Box();
            const Box all = dod(a.engine, a.frame);
            if (auto cb = clipRegion(a.engine, a.frame, inBox, all)) {
                const int nch = out.nch(), W = R.width();
                std::vector<int> ks;
                for (const auto& o : outChannels())
                    if (out.ch(o) >= 0) ks.push_back(out.ch(o));
                for (int y = R.y1; y < R.y2; ++y) {
                    float* p = out.row(y);
                    for (int x = 0; x < W; ++x, p += nch) {
                        if (cb->contains(R.x1 + x, y)) continue;
                        for (int k : ks) {
                            const int bc = bg ? bg->ch(out.channels[k]) : -1;
                            p[k] = bc >= 0 && bg->bounds.contains(R.x1 + x, y) ? bg->at(R.x1 + x, y, bc) : 0.0f;
                        }
                    }
                }
            }
        }
        const int iA = out.ch("A");
        const auto outs = outChannels();
        if (params.flag("premultiply", false) && iA >= 0 && outs.size() == 1) {
            const int nch = out.nch(), W = R.width();
            for (int y = R.y1; y < R.y2; ++y) {
                float* p = out.row(y);
                for (int x = 0; x < W; ++x, p += nch)
                    for (int k : {out.ch("R"), out.ch("G"), out.ch("B")})
                        if (k >= 0) p[k] *= p[iA];
            }
        }
    }

private:
    bool paint_;

    // RotoPaint with "replace" and an alpha in its output: the strokes work on the painted picture
    // (the input, with every stroke before them), and what comes out is the painted patch with the
    // strokes' alpha, premultiplied - a clone, blur or smear patch ready to merge over the plate (#20). (Without an alpha, "replace" keeps its old meaning: only the strokes.)
    bool surfaceReplace() const {
        if (!paint_ || !params.flag("replace", false)) return false;
        const auto outs = outChannels();
        return outs.size() > 1 && std::find(outs.begin(), outs.end(), "A") != outs.end();
    }

    // ---- what a frame draws, worked out once and shared by all its tiles: which items are shown,
    // and each stroke's points (through its transforms) and bounds in pixels at the render scale.
    // Thousands of cleanup strokes cost a list lookup per tile instead of a full pass each.
    struct StrokeDraw {
        std::vector<roto::StrokePt> pts;
        Box box;  // what it can touch (pixels at the scale), with the brush and its effect's reach
        // other frames warped onto this one along the optical flow (flow-aligned clones, repair),
        // worked out once for the whole stroke and shared by its tiles
        mutable std::mutex alignM;
        mutable std::vector<std::pair<std::pair<Node*, double>, ImagePtr>> aligned;
        mutable bool grainDone = false;
        mutable std::vector<float> grain;  // per channel of the image: the plate's grain (std dev) around the stroke
    };
    // Each shape's curve through its transforms, at every sample time, and how far it reaches.
    struct ShapeDraw {
        std::vector<std::pair<double, Pts>> curves;  // (time, curve): the frame's, or one per motion blur sample
        Box bounds;               // the shape, soft edge and all (pixels at the scale): the node's bounding box
        Box reach;                // the same, with room to spare: outside it the shape's coverage is exactly 0
        bool invert = false;
        bool everywhere = false;  // changes pixels it doesn't cover: inverted, multiplied, min
        const Pts* at(double t) const {
            for (const auto& [ct, c] : curves)
                if (ct == t) return &c;
            return nullptr;
        }
    };
    struct FrameList {
        uint64_t key = 0;
        // per item: a hash of everything drawn under it on this frame (the node's other settings and
        // the items before it), so the painted picture under a stroke is recognised after more strokes
        // are added on top
        std::vector<uint64_t> under;
        uint64_t underEnd = 0;     // the same after the last item
        size_t lastNonStroke = 0;
        bool keepTiles = true;     // false: an expression somewhere, so the hashes above don't say it all  // one past the last shape or layer shown (a stroke is nobody's parent)
        std::vector<char> shown;               // per item
        std::vector<std::unique_ptr<StrokeDraw>> strokes;  // per item (strokes only)
        std::vector<std::unique_ptr<ShapeDraw>> shapes;    // per item (shapes only)
        uint64_t settings = 0;                 // a hash of the node's knobs other than the items
        std::vector<uint64_t> own;             // per item: a hash of what it draws, its layers with it
        int pad = 0;                           // how far past a tile its brushes read the input (bgPad)

        // A hash of what is drawn on region R: the items that reach it, in order.
        uint64_t reaching(const Box& R) const {
            uint64_t h = settings;
            for (size_t i = 0; i < shown.size(); ++i) {
                if (!shown[i]) continue;
                if (strokes[i] ? strokes[i]->box.intersect(R).empty()
                               : shapes[i] && !shapes[i]->everywhere && shapes[i]->reach.intersect(R).empty())
                    continue;
                h = hashCombine(h, own[i]);
            }
            return h;
        }
    };
    mutable std::mutex listM_;
    mutable std::vector<std::shared_ptr<const FrameList>> lists_;  // a few recent frames

    // The painted picture under each clone-from-fg stroke, over that stroke's whole source area.
    // Without it every tile re-painted every stroke under the clone, and each clone under it did
    // the same again for its own source: the work doubled with each clone stroke, so the pause
    // after a stroke grew and grew (#166). Kept by what is under the stroke, so a new stroke on
    // top reuses all of them.
    struct FgSlot {
        std::mutex m;
        ImagePtr img;
    };
    mutable std::mutex fgM_;
    mutable std::list<std::pair<uint64_t, std::shared_ptr<FgSlot>>> fg_;
    // Finished tiles before post-processing, by tile (base: region, inputs, channels) and by what was
    // drawn on them (the hash of the items, and how many). See render().
    struct KeptTile {
        uint64_t base = 0, items = 0;
        uint64_t here = 0;  // of the items reaching it alone (FrameList::reaching)
        uint64_t ctx = 0;  // base without the region: the inputs, frame, scale and channels
        Box region;
        size_t count = 0;
        ImagePtr img;
    };
    // What a tile's picture depends on besides its region and the items (see render()).
    uint64_t tileContext(Engine& e, double frame, const ChannelSet& channels) const {
        const double sc = e.scale();
        uint64_t h = hashCombine(hashCombine(e.hash(input(0), frame), input(1) ? e.hash(input(1), frame) : 0x51),
                                 hashBytes(&frame, sizeof frame, hashBytes(&sc, sizeof sc)));
        for (const auto& ch : channels) h = hashString(ch, h);
        return h;
    }
    // A kept tile of this context holding exactly the first `count` items (hash `items`) over `cell`.
    ImagePtr keptCell(uint64_t ctx, const Box& cell, uint64_t items, size_t count) const {
        std::lock_guard<std::mutex> l(tilesM_);
        for (const auto& t : tiles_)
            if (t.ctx == ctx && t.count == count && t.items == items && t.region.intersect(cell) == cell) return t.img;
        return nullptr;
    }
    mutable std::mutex tilesM_;
    mutable std::list<KeptTile> tiles_;
    mutable size_t tileBytes_ = 0;
    // The newest kept tile that this frame's items only add strokes to: `from` is where to go on.
    ImagePtr tileBefore(uint64_t base, const FrameList& fl, size_t& from) const {
        std::lock_guard<std::mutex> l(tilesM_);
        for (auto it = tiles_.begin(); it != tiles_.end(); ++it) {
            if (it->base != base || it->count > fl.shown.size() || it->count < fl.lastNonStroke) continue;
            const uint64_t h = it->count == fl.shown.size() ? fl.underEnd : fl.under[it->count];
            if (h != it->items) continue;
            from = it->count;
            tiles_.splice(tiles_.begin(), tiles_, it);
            return tiles_.front().img;
        }
        return nullptr;
    }
    // The kept tile, when the items reaching it are the ones it was drawn with.
    ImagePtr tileSame(uint64_t base, uint64_t here) const {
        std::lock_guard<std::mutex> l(tilesM_);
        for (const auto& t : tiles_)
            if (t.base == base) return t.here == here ? t.img : nullptr;
        return nullptr;
    }
    void keepTile(uint64_t base, uint64_t ctx, const Box& region, uint64_t items, size_t count, uint64_t here, ImagePtr copy) const {
        std::lock_guard<std::mutex> l(tilesM_);
        for (auto it = tiles_.begin(); it != tiles_.end(); ++it)
            if (it->base == base) {  // one per tile: the newest
                tileBytes_ -= it->img->bytes();
                tiles_.erase(it);
                break;
            }
        tileBytes_ += copy->bytes();
        tiles_.push_front({base, items, here, ctx, region, count, copy});
        // about 1 GB: a few frames of 4K RGBA (a 4.6K frame is about 230 MB). Once a frame's tiles no
        // longer fit, every stroke redraws every stroke under it. (Clear Buffers drops them.)
        while (tileBytes_ > (size_t(1024) << 20) && tiles_.size() > 1) {
            tileBytes_ -= tiles_.back().img->bytes();
            tiles_.pop_back();
        }
    }

    std::shared_ptr<FgSlot> fgSlot(uint64_t key) const {
        std::lock_guard<std::mutex> l(fgM_);
        for (auto it = fg_.begin(); it != fg_.end(); ++it)
            if (it->first == key) {
                fg_.splice(fg_.begin(), fg_, it);
                return it->second;
            }
        fg_.emplace_front(key, std::make_shared<FgSlot>());
        // keep about 1.5 GB of them (each is one stroke's source area), at least the newest 8
        size_t bytes = 0, n = 0;
        for (auto it = fg_.begin(); it != fg_.end();) {
            const size_t b = it->second->img ? it->second->img->bytes() : 0;
            if (n >= 8 && bytes + b > (size_t(1536) << 20)) {
                it = fg_.erase(it);
                continue;
            }
            bytes += b, ++n, ++it;
        }
        return fg_.front().second;
    }

    // The painted picture under item `idx`: the input `in` at `time`, with every item before `idx`
    // drawn over it, covering at least `need` (and `whole`, the stroke's full reach, the first time).
    // Worked out once per stroke and shared by its tiles: clones from the painted picture, and blur,
    // sharpen and smear, which reach past the tile they are drawn in (#166: next to a tile edge they
    // used to see the input there, not the paint on it). The finished tiles of the last render are
    // reused where they hold exactly the items under this one (the usual case: the newest stroke), so
    // only the part of the stroke outside them is drawn again. *keyOut: what the result depends on.
    ImagePtr underPicture(RenderArgs& a, const ChannelSet& channels, size_t idx, Node* in, double time, const Box& need,
                          const Box& whole0, uint64_t* keyOut = nullptr) const {
        const auto flSrc = frameList(a.engine, time);
        Node* in1 = paint_ ? input(1) : nullptr;
        uint64_t key = idx < flSrc->under.size() ? flSrc->under[idx] : hashCombine(0xf9, idx);
        key = hashCombine(hashCombine(key, in ? a.engine.hash(in, time) : 0x37), in1 ? a.engine.hash(in1, time) : 0x51);
        for (const auto& ch : channels) key = hashString(ch, key);
        key = hashCombine(key, idx);
        if (keyOut) *keyOut = key;
        auto slot = fgSlot(key);
        std::lock_guard<std::mutex> l(slot->m);
        if (slot->img && slot->img->bounds.intersect(need) == need) return slot->img;
        Box whole = whole0.unite(need);
        if (slot->img) whole = whole.unite(slot->img->bounds);
        auto under = std::make_shared<Image>(whole, channels);
        if (slot->img) under->copyFrom(*slot->img);  // (what was worked out before stays)
        // the kept tiles are the input with the items over it (and nothing cleared): only usable as
        // they are when the node doesn't start from empty channels, and the input is the tiles' own
        const bool tilesOk = flSrc->keepTiles && in == input(0) && !params.flag("replace", false) && idx < flSrc->under.size() &&
                             idx >= flSrc->lastNonStroke;
        const uint64_t ctx = tilesOk ? tileContext(a.engine, time, channels) : 0;
        const int T = std::max(16, a.engine.tileSize());
        auto fdiv = [](int v, int d) { return v >= 0 ? v / d : -((-v + d - 1) / d); };
        std::vector<float> zero(channels.size(), 0.0f);
        // tile by tile on the engine's grid: a kept tile, else drawn here
        for (int ty = fdiv(whole.y1, T); ty <= fdiv(whole.y2 - 1, T); ++ty)
            for (int tx = fdiv(whole.x1, T); tx <= fdiv(whole.x2 - 1, T); ++tx) {
                const Box cell = Box(tx * T, ty * T, (tx + 1) * T, (ty + 1) * T).intersect(whole);
                if (cell.empty()) continue;
                if (slot->img && slot->img->bounds.intersect(cell) == cell) continue;
                if (tilesOk)
                    if (ImagePtr k = keptCell(ctx, cell, flSrc->under[idx], idx)) {
                        Image part(cell, channels);
                        part.copyFrom(*k);
                        under->copyFrom(part);
                        continue;
                    }
                RenderArgs a2{a.engine, time, cell};
                const int pad = bgPad(a.engine, time);  // (as render() fetches it)
                ImagePtr b0 = in ? a.fetch(in, pad > 0 ? cell.pad(pad, pad) : cell, time) : nullptr;
                ImagePtr b1 = in1 ? a.fetch(in1, cell, time) : nullptr;
                Image part(cell, channels);
                part.fill(zero.data());
                if (b0) part.copyFrom(*b0);
                composite(a2, part, b0.get(), b1.get(), time, idx);
                under->copyFrom(part);
            }
        slot->img = under;
        return under;
    }

    std::unique_ptr<ShapeDraw> shapeDraw(const roto::Layers& layers, const json& s, double frame, double sc, const std::vector<double>& times) const {
        auto d = std::make_unique<ShapeDraw>();
        const bool open = !s.value("closed", true);
        const std::string blend = s.value("blend", std::string("over"));
        d->invert = s.value("invert", false);
        d->everywhere = d->invert || blend == "multiply" || blend == "min";
        double x1 = 1e30, y1 = 1e30, x2 = -1e30, y2 = -1e30;
        auto cover = [&](const Pts& c) {
            for (auto& p : roto::flatten(c, !open, sc)) {
                x1 = std::min(x1, p.x);
                y1 = std::min(y1, p.y);
                x2 = std::max(x2, p.x);
                y2 = std::max(y2, p.y);
            }
        };
        auto add = [&](double t) {
            if (d->at(t)) return;
            Pts c = roto::curveAt(s, t, roto::parentTransformAt(layers, s, t));
            cover(c);
            if (std::any_of(c.begin(), c.end(), [](const roto::Pt& p) { return p.feathered(); })) cover(roto::featherCurve(c));
            d->curves.push_back({t, std::move(c)});
        };
        const bool moves = s.value("motionblur", true);  // a shape with its motion blur off: as on the frame
        for (double t : times) add(moves ? t : frame);
        double pad = (s.value("feather_on", true) ? std::max(0.0, params::evalScalar(s.value("feather", json(0.0)), frame, 0.0)) : 0.0) * sc + 2;
        // grow and an outer / centred blur reach past the curve
        const double grow = std::max(0.0, params::evalScalar(s.value("grow", json(0.0)), frame, 0.0));
        const double blur = std::max(0.0, params::evalScalar(s.value("blur", json(0.0)), frame, 0.0));
        pad += (grow + (roto::blurType(s.value("blur_type", std::string("centred"))) == roto::kBlurInner ? 0.0 : 2 * blur)) * sc;
        if (open) {
            double extra = 0;  // the widest / most feathered point
            for (const auto& [t, c] : d->curves)
                for (auto& p : c) extra = std::max(extra, p.dw * 0.5 + std::max(0.0, p.df));
            pad += (params::evalScalar(s.value("width", json(10.0)), frame, 10.0) * 0.5 + extra) * sc;
        }
        auto padded = [&](double m) {
            if (x1 > x2) return Box();
            return Box((int)std::floor(x1 - m), (int)std::floor(y1 - m), (int)std::ceil(x2 + m), (int)std::ceil(y2 + m));
        };
        d->bounds = padded(pad);
        add(frame);  // (a clone or a blur looking under its stroke draws the shapes on the frame itself)
        d->reach = padded(pad + blur * sc + 4);  // (a blur's last trace, past what the bounding box allows for)
        return d;
    }

    std::shared_ptr<const FrameList> frameList(Engine& e, double frame) const {
        const double sc = e.scale();
        uint64_t key = hashCombine(e.hash(const_cast<RotoNode*>(this), frame), hashBytes(&frame, sizeof frame, hashBytes(&sc, sizeof sc)));
        {
            std::lock_guard<std::mutex> l(listM_);
            for (auto& f : lists_)
                if (f->key == key) return f;
        }
        auto fl = std::make_shared<FrameList>();
        fl->key = key;
        const json& its = items();
        fl->shown.resize(its.size(), 0);
        fl->strokes.resize(its.size());
        fl->shapes.resize(its.size());
        fl->own.resize(its.size(), 0);
        fl->under.resize(its.size(), 0);
        const roto::Layers layers(its);
        uint64_t uh = hashBytes(&sc, sizeof sc, hashBytes(&frame, sizeof frame));
        for (auto& [k, v] : params.data.items())
            if (k != "shapes") {
                const std::string d = v.dump();
                if (d.find("\"expr\"") != std::string::npos) fl->keepTiles = false;
                uh = hashString(d, hashString(k, uh));
            }
        fl->settings = uh;
        const std::vector<double> times = sampleTimes(frame);
        double pad = 0;
        std::map<const json*, uint64_t> layerHash;
        auto hashOf = [&](const json& it) {
            const std::string dump = it.dump();
            if (dump.find("\"expr\"") != std::string::npos) fl->keepTiles = false;  // (it may follow another node)
            return hashString(dump);
        };
        for (const json& it : its)
            if (roto::isLayer(it)) layerHash[&it] = hashOf(it);
        for (size_t i = 0; i < its.size(); ++i) {
            const json& it = its[i];
            fl->under[i] = uh;
            if (!roto::isStroke(it)) fl->lastNonStroke = i + 1;
            if (roto::isLayer(it)) uh = hashCombine(hashCombine(uh, i), layerHash[&it]);  // (moving a layer moves what's in it)
            if (!roto::shown(layers, it, frame)) continue;
            uint64_t itemHash = hashOf(it);
            if (roto::isStroke(it)) {  // what it takes from other frames of the inputs (as pastHash)
                const std::string tool = it.value("tool", std::string("paint"));
                if (tool == "repair" && input(0)) {
                    const auto [lo, hi] = repairFrames(it, frame);
                    itemHash = hashCombine(itemHash, hashCombine(e.hash(input(0), lo), e.hash(input(0), hi)));
                } else if (tool == "clone" || tool == "reveal") {
                    if (const CloneSource cs = cloneSource(it, frame); cs.in && cs.time != frame) itemHash = hashCombine(itemHash, e.hash(cs.in, cs.time));
                }
            }
            uh = hashCombine(hashCombine(uh, i), itemHash);
            fl->shown[i] = 1;
            uint64_t own = itemHash;
            const json* in = &it;
            for (int depth = 0; depth < 32; ++depth) {  // the layers it sits in (a loop can't hang it)
                const auto parent = in->find("parent");
                in = parent != in->end() && parent->is_string() ? layers.find(parent->get<std::string>()) : nullptr;
                if (!in) break;
                own = hashCombine(own, layerHash[in]);
            }
            fl->own[i] = own;
            if (!roto::isStroke(it)) {
                fl->shapes[i] = shapeDraw(layers, it, frame, sc, times);
                continue;
            }
            auto d = std::make_unique<StrokeDraw>();
            d->pts = roto::strokePoints(it, frame, roto::parentTransformAt(layers, it, frame));
            const std::string tool = it.value("tool", std::string("paint"));
            double reach = it.value("size", 25.0) * 0.5 * 2.0 + 2;  // (pressure can double a dab)
            if (tool == "smear") reach += it.value("size", 25.0);
            const double asp = roto::brushOf(it).aspect, reachX = reach / asp;
            if (tool == "blur" || tool == "sharpen" || tool == "smear") pad = std::max(pad, it.value("size", 25.0) * 0.5 / std::min(1.0, asp) + 2);
            // the others read the picture past the tile they draw on, so everything under them counts there too
            const bool local = (tool == "paint" || tool == "eraser" || tool == "dodge" || tool == "burn") && it.value("grain", 0.0) <= 0;
            if (!local) fl->own[i] = hashCombine(own, fl->under[i]);
            double x1 = 1e30, y1 = 1e30, x2 = -1e30, y2 = -1e30;
            for (auto& q : d->pts) x1 = std::min(x1, q.x), y1 = std::min(y1, q.y), x2 = std::max(x2, q.x), y2 = std::max(y2, q.y);
            if (x1 <= x2)
                d->box = Box((int)std::floor((x1 - reachX) * sc), (int)std::floor((y1 - reach) * sc), (int)std::ceil((x2 + reachX) * sc) + 1,
                             (int)std::ceil((y2 + reach) * sc) + 1);
            fl->strokes[i] = std::move(d);
        }
        fl->underEnd = uh;
        fl->pad = (int)std::ceil(pad * sc);
        std::lock_guard<std::mutex> l(listM_);
        lists_.insert(lists_.begin(), fl);
        if (lists_.size() > 8) lists_.pop_back();
        return fl;
    }

    // Draw every item over `img` (which holds the background already).
    // Shapes are evaluated at `t` (a motion-blur sample); lifetimes and strokes use the frame.
    // upto: only the items before this one (a clone from the painted picture under a stroke).
    // from: start at this item (`img` already has the ones before it, from tileBefore).
    void composite(RenderArgs& a, Image& img, const Image* bg, const Image* bg1, double t, size_t upto = (size_t)-1,
                   size_t from = 0) const {
        const double sc = a.engine.scale();
        const Box& R = a.region;
        const int nch = img.nch(), W = R.width();
        const auto outs = outChannels();
        std::vector<int> outIdx;
        for (auto& o : outs)
            if (img.ch(o) >= 0) outIdx.push_back(img.ch(o));
        const bool writeA = std::find(outs.begin(), outs.end(), "A") != outs.end();
        const bool writeRGB = outs.size() >= 3;
        const int iA = img.ch("A"), iR = img.ch("R"), iG = img.ch("G"), iB = img.ch("B");
        std::vector<float> cov;
        const auto fl = frameList(a.engine, a.frame);
        for (size_t idx = from; idx < items().size() && idx < upto; ++idx) {
            if (idx >= fl->shown.size() || !fl->shown[idx]) continue;
            const json& s = items()[idx];
            if (fl->strokes[idx] && fl->strokes[idx]->box.intersect(R).empty()) continue;  // a stroke nowhere near this tile
            const double opacity = std::clamp(params::evalScalar(s.value("opacity", json(1.0)), a.frame, 1.0), 0.0, 1.0);
            float col[4] = {1, 1, 1, 1};
            if (s.contains("color") && s["color"].is_array())
                for (size_t k = 0; k < 4 && k < s["color"].size(); ++k)
                    col[k] = (float)params::evalScalar(s["color"][k], a.frame, 1.0);
            if (roto::isStroke(s)) {
                if (fl->strokes[idx]) paintStroke(a, img, bg, bg1, s, *fl->strokes[idx], opacity, col, outIdx, idx);
                continue;
            }
            const bool open = !s.value("closed", true);
            const double ts = s.value("motionblur", true) ? t : a.frame;  // a shape with its motion blur off: as on the frame
            const ShapeDraw* sd = fl->shapes[idx].get();
            const bool reaches = !sd || !sd->reach.intersect(R).empty();
            if (sd && !sd->everywhere && !reaches) continue;  // nowhere near this tile
            const Pts* known = sd ? sd->at(ts) : nullptr;
            Pts curve = known ? *known : roto::curveAt(s, ts, roto::parentTransformAt(items(), s, ts));
            if (curve.size() < (open ? 2u : 3u)) continue;
            const bool featherOn = s.value("feather_on", true);
            const double feather = featherOn ? params::evalScalar(s.value("feather", json(0.0)), a.frame, 0.0) * sc : 0.0;
            if (!featherOn)
                for (auto& p : curve) p.fx = p.fy = p.df = p.flx = p.fly = p.frx = p.fry = 0;
            const double falloff = params::evalScalar(s.value("falloff", json(1.0)), a.frame, 1.0);
            const int ftype = roto::featherType(s.value("feather_type", std::string("smooth")));
            const bool invert = s.value("invert", false);
            std::string blend = s.value("blend", std::string("over"));
            if (blend == "add") blend = "plus";  // (Power Roto's names)
            else if (blend == "subtract") blend = "minus";
            // edge controls: grow / shrink, and a blur across the edge (centred, inner or outer)
            const double grow = params::evalScalar(s.value("grow", json(0.0)), a.frame, 0.0) * sc;
            const double blur = std::max(0.0, params::evalScalar(s.value("blur", json(0.0)), a.frame, 0.0)) * sc;
            const int btype = roto::blurType(s.value("blur_type", std::string("centred")));
            const double width = open ? params::evalScalar(s.value("width", json(10.0)), a.frame, 10.0) : 0.0;
            auto raster = [&](const roto::Region& rg, double g, std::vector<float>& out) {
                if (open) roto::rasterizeOpen(curve, sc, rg, width, feather / std::max(1e-9, sc), falloff, out, ftype, g);
                else roto::rasterizeShape(curve, sc, rg, feather, falloff, out, ftype, g);
            };
            if (reaches) roto::edgeCoverage(raster, {R.x1, R.y1, R.x2, R.y2}, grow, blur, btype, cov);
            else cov.assign((size_t)W * R.height(), 0.0f);  // (inverted, multiplied: what it doesn't cover changes)
            // a shape rendered into one channel (Power Roto): a plain matte there, nothing elsewhere
            const std::string chan = s.value("channel", std::string());
            const int only = chan.empty() ? -1 : img.ch(chan);
            if (!chan.empty() && only < 0) continue;
            enum class Mix { Over, Plus, Minus, Max, Min, Multiply, Difference };
            const Mix how = blend == "plus" ? Mix::Plus : blend == "minus" ? Mix::Minus : blend == "max" ? Mix::Max : blend == "min" ? Mix::Min
                            : blend == "multiply" ? Mix::Multiply : blend == "difference" ? Mix::Difference : Mix::Over;
            const bool zeroCounts = how == Mix::Min || how == Mix::Multiply;
            for (int y = R.y1; y < R.y2; ++y) {
                float* p = img.row(y);
                const float* c = &cov[(size_t)(y - R.y1) * W];
                for (int x = 0; x < W; ++x, p += nch) {
                    float v = (invert ? 1.0f - c[x] : c[x]) * (float)opacity;
                    if (v == 0.0f && !zeroCounts) continue;
                    auto mix = [&](float& d, float src) {
                        switch (how) {
                            case Mix::Plus: d += src; break;
                            case Mix::Minus: d = std::max(0.0f, d - src); break;
                            case Mix::Max: d = std::max(d, src); break;
                            case Mix::Min: d = std::min(d, src); break;
                            case Mix::Multiply: d = d * src; break;
                            case Mix::Difference: d = std::fabs(d - src); break;
                            case Mix::Over: d = src + d * (1.0f - v); break;
                        }
                    };
                    if (only >= 0) {
                        mix(p[only], v);
                        continue;
                    }
                    if (writeRGB) {
                        if (iR >= 0) mix(p[iR], col[0] * v);
                        if (iG >= 0) mix(p[iG], col[1] * v);
                        if (iB >= 0) mix(p[iB], col[2] * v);
                    }
                    if (writeA && iA >= 0) mix(p[iA], v);
                }
            }
        }
    }

    // Where a clone / reveal stroke takes its pixels: which input, at which frame.
    // "fg": the painted picture - the bg input with every stroke and shape under this one (#166), as
    // the viewer shows it while painting.
    struct CloneSource {
        Node* in = nullptr;
        double time = 0;
        bool fg = false;
    };
    CloneSource cloneSource(const json& s, double frame) const {
        const std::string tool = s.value("tool", std::string("paint"));
        const std::string src = s.value("source", std::string(tool == "reveal" ? "bg1" : "bg"));
        CloneSource c;
        c.in = input(src == "bg1" ? 1 : 0);
        c.fg = src == "fg";
        const double off = s.value("time_offset", 0.0);
        c.time = s.value("time_mode", std::string("relative")) == "absolute" ? off : frame + off;
        return c;
    }

    // Clones and reveals from other frames: the result depends on those frames too.
    uint64_t pastHash(Engine& e, double frame) override {
        uint64_t h = 0;
        const roto::Layers layers(items());
        for (auto& s : items()) {
            if (!roto::isStroke(s) || !roto::shown(layers, s, frame)) continue;
            const std::string tool = s.value("tool", std::string("paint"));
            if (tool == "repair") {
                const auto [lo, hi] = repairFrames(s, frame);
                if (Node* in = input(0)) h = hashCombine(h ? h : 0x9a1e, hashCombine(e.hash(in, lo), e.hash(in, hi)));
                continue;
            }
            if (tool != "clone" && tool != "reveal") continue;
            const CloneSource c = cloneSource(s, frame);
            if (c.in && c.time != frame) h = hashCombine(h ? h : 0x9a1e, e.hash(c.in, c.time));
        }
        return h;
    }

    // The two frames a repair stroke compares this one with: either side, or two on one side at
    // the ends of the comp's range (a frame outside it may be black).
    std::pair<double, double> repairFrames(const json& s, double frame) const {
        const double gap = std::max(1.0, s.value("repair_gap", 1.0));
        double lo = frame - gap, hi = frame + gap;
        if (comp && comp->lastFrame - comp->firstFrame >= 2 * gap) {
            if (lo < comp->firstFrame) lo = frame + 2 * gap;
            else if (hi > comp->lastFrame) hi = frame - 2 * gap;
        }
        return {lo, hi};
    }

    // `in` at frame `other`, warped onto the frame being drawn along the optical flow (from this frame
    // to the other), over `box`. Moving pictures line up, so a patch from another frame fits here.
    ImagePtr flowAligned(RenderArgs& a, Node* in, const Box& box, double other) const {
        if (!in || box.empty()) return nullptr;
        if (other == a.frame) return a.fetch(in, box);
        const double sc = a.engine.scale();
        const int margin = std::max((int)std::lround(24 * sc), std::max(box.width(), box.height()) / 2);  // (room for the motion)
        const Box W(box.x1 - margin, box.y1 - margin, box.x2 + margin, box.y2 + margin);
        ImagePtr curI = a.fetch(in, W, a.frame), othI = a.fetch(in, W, other);
        if (!curI || !othI) return othI;
        Image cur(W, othI->channels), oth(W, othI->channels);  // the whole window (black outside the data)
        cur.copyFrom(*curI);
        oth.copyFrom(*othI);
        const float wts[3] = {0.3f, 0.6f, 0.1f};
        retime::FlowOptions o;
        o.detail = 0.5;
        o.smoothness = 0.6;
        const retime::Flow f = retime::estimateFlow(retime::luminance(cur, wts), retime::luminance(oth, wts), o);
        auto out = std::make_shared<Image>(box, oth.channels);
        const int nc = out->nch();
        for (int y = box.y1; y < box.y2; ++y) {
            float* o2 = out->row(y);
            for (int x = box.x1; x < box.x2; ++x, o2 += nc) {
                float u = 0, v = 0;
                f.at((float)(x - W.x1), (float)(y - W.y1), u, v);
                for (int c = 0; c < nc; ++c) o2[c] = sampleBilinear(oth, c, x + 0.5 + u, y + 0.5 + v);
            }
        }
        return out;
    }
    // flowAligned, once per stroke (the tiles share it)
    ImagePtr alignedFor(RenderArgs& a, const StrokeDraw& draw, Node* in, const Box& box, double other) const {
        std::lock_guard<std::mutex> l(draw.alignM);
        for (auto& [k, im] : draw.aligned)
            if (k.first == in && k.second == other && im && im->bounds.intersect(box) == box) return im;
        ImagePtr im = flowAligned(a, in, box, other);
        draw.aligned.push_back({{in, other}, im});
        return im;
    }

    // The plate's grain around the stroke, per channel (as `img`'s channels): the median of the spread
    // in 8 x 8 blocks. Grain clumps over a few pixels, which a block sees whole; blocks spoiled by an
    // edge, dust or what the stroke covers are a minority, which the median ignores. Once per stroke.
    const std::vector<float>& grainFor(RenderArgs& a, const StrokeDraw& draw, const Image& img) const {
        std::lock_guard<std::mutex> l(draw.alignM);
        if (draw.grainDone) return draw.grain;
        draw.grainDone = true;
        draw.grain.assign(img.nch(), 0.0f);
        Node* in = input(0);
        if (!in) return draw.grain;
        const int m = std::max(8, (int)std::lround(16 * a.engine.scale()));
        const Box B(draw.box.x1 - m, draw.box.y1 - m, draw.box.x2 + m, draw.box.y2 + m);
        ImagePtr src = a.fetch(in, B);
        if (!src) return draw.grain;
        const Box R = src->bounds.intersect(B);
        constexpr int kB = 8;
        const int nbx = R.width() / kB, nby = R.height() / kB;
        if (nbx < 1 || nby < 1) return draw.grain;
        const int step = std::max(1, (int)std::sqrt((double)nbx * nby / 1500.0));  // (a sample of a big stroke's blocks)
        for (int k = 0; k < img.nch(); ++k) {
            const std::string& cn = img.channels[k];
            if (cn == "A") continue;
            const int c = src->ch(cn);
            if (c < 0) continue;
            std::vector<float> sd;
            for (int by = 0; by < nby; by += step)
                for (int bx = 0; bx < nbx; bx += step) {
                    double s1 = 0, s2 = 0;
                    for (int y = R.y1 + by * kB; y < R.y1 + by * kB + kB; ++y)
                        for (int x = R.x1 + bx * kB; x < R.x1 + bx * kB + kB; ++x) {
                            const double v = src->at(x, y, c);
                            s1 += v, s2 += v * v;
                        }
                    const double n = kB * kB, var = (s2 - s1 * s1 / n) / (n - 1);
                    sd.push_back((float)std::sqrt(std::max(0.0, var)));
                }
            std::nth_element(sd.begin(), sd.begin() + sd.size() / 2, sd.end());
            draw.grain[k] = sd[sd.size() / 2];
        }
        return draw.grain;
    }
    // Gaussian noise, the same for a pixel, frame and channel every time (so renders repeat).
    static float grainNoise(int x, int y, double frame, int c) {
        uint64_t h = hashCombine(hashCombine((uint64_t)(uint32_t)x * 0x9E3779B1u, (uint64_t)(uint32_t)y * 0x85EBCA77u),
                                 hashCombine((uint64_t)std::llround(frame * 64), (uint64_t)c + 0x51));
        auto u = [&](uint64_t v) { v ^= v >> 33; v *= 0xff51afd7ed558ccdULL; v ^= v >> 33; v *= 0xc4ceb9fe1a85ec53ULL; v ^= v >> 33; return (v >> 11) * (1.0 / 9007199254740992.0); };
        const double u1 = std::max(1e-12, u(h)), u2 = u(h ^ 0xa5a5a5a5a5a5a5a5ULL);
        return (float)(std::sqrt(-2 * std::log(u1)) * std::cos(2 * M_PI * u2));
    }

    static float sampleBilinear(const Image& im, int c, double x, double y) {  // x, y: pixel coordinates (centres at +0.5)
        const double fx = x - 0.5, fy = y - 0.5;
        const int x0 = (int)std::floor(fx), y0 = (int)std::floor(fy);
        const double tx = fx - x0, ty = fy - y0;
        auto at = [&](int xx, int yy) { return im.bounds.contains(xx, yy) ? im.at(xx, yy, c) : 0.0f; };
        return (float)((at(x0, y0) * (1 - tx) + at(x0 + 1, y0) * tx) * (1 - ty) + (at(x0, y0 + 1) * (1 - tx) + at(x0 + 1, y0 + 1) * tx) * ty);
    }

    // Smear: each dab takes the picture from where the last one was (in place, dab by dab).
    static void smearDabs(Image& img, const Box& R, const std::vector<roto::StrokePt>& pts, double sc, const roto::Brush& brush,
                          double size, double opacity, double effect, const std::vector<int>& outIdx, int iA) {
        const auto dabs = roto::strokeDabs(pts, sc, brush);
        const double rad0 = std::max(0.5, size * sc / 2), hard = std::clamp(brush.hardness, 0.0, 0.999);
        for (size_t j = 1; j < dabs.size(); ++j) {
            const auto& p = dabs[j];
            const double dx = p.x - dabs[j - 1].x, dy = p.y - dabs[j - 1].y;
            const double rad = rad0 * (brush.pSize ? std::clamp(p.pressure, 0.05, 2.0) : 1.0), rx = rad / brush.aspect;
            const int x1 = std::max(R.x1, (int)std::floor(p.x - rx)), x2 = std::min(R.x2, (int)std::ceil(p.x + rx) + 1);
            const int y1 = std::max(R.y1, (int)std::floor(p.y - rad)), y2 = std::min(R.y2, (int)std::ceil(p.y + rad) + 1);
            for (int y = y1; y < y2; ++y)
                for (int x = x1; x < x2; ++x) {
                    const double dd = std::hypot((x + 0.5 - p.x) * brush.aspect, y + 0.5 - p.y) / rad;
                    if (dd >= 1) continue;
                    const float w = (float)((dd <= hard ? 1.0 : roto::smoothFalloff((1 - dd) / (1 - hard))) * opacity * std::clamp(effect, 0.0, 1.0));
                    float* px = img.px(x, y);
                    const double sx = x + 0.5 - dx, sy = y + 0.5 - dy;
                    for (int k : outIdx) {
                        const float src = k == iA ? 1.0f : sampleBilinear(img, k, sx, sy);
                        px[k] = src * w + px[k] * (1 - w);
                    }
                }
        }
    }

    void paintStroke(RenderArgs& a, Image& img, const Image* bg, const Image* bg1, const json& s, const StrokeDraw& draw, double opacity,
                     const float col[4], const std::vector<int>& outIdx, size_t idx) const {
        const double sc = a.engine.scale();
        const Box R = a.region.intersect(draw.box);  // only where the stroke can reach (the tile's part of it)
        if (R.empty()) return;
        const int nch = img.nch(), W = R.width();
        const int rx0 = R.x1 - a.region.x1;  // (img rows start at the tile's left edge)
        const std::string tool = s.value("tool", std::string("paint"));
        const double size = s.value("size", 25.0);
        const double effect = s.value("effect", 1.0);
        // dodge / burn: the tones it works on (a weight from the pixel's value)
        const std::string toneRange = s.value("range", std::string("all"));
        const int toneMode = toneRange == "shadows" ? 1 : toneRange == "midtones" ? 2 : toneRange == "highlights" ? 3 : 0;
        auto toneW = [toneMode](float t) {
            t = std::clamp(t, 0.0f, 1.0f);
            return toneMode == 1 ? (1 - t) * (1 - t) : toneMode == 2 ? 4 * t * (1 - t) : toneMode == 3 ? t * t : 1.0f;
        };
        const auto& pts = draw.pts;
        const roto::Brush brush = roto::brushOf(s);
        const int iA = img.ch("A");
        // Every stroke has an alpha, as paint does (#20): its coverage. With "replace" and no alpha out,
        // the output starts empty, so the tools that work on the picture (blur, smear, dodge...) take it
        // from the input. With an alpha out, they work on the painted picture as usual, and render()
        // premultiplies the result by the alpha (surfaceReplace).
        const bool surface = surfaceReplace();
        const bool replaced = params.flag("replace", false) && !surface;
        auto under = [&](int k, int x, int y, float here) {  // what the tool works on at a pixel
            if (!replaced) return here;
            const int bc = bg ? bg->ch(img.channels[k]) : -1;
            return bc >= 0 && bg->bounds.contains(x, y) ? bg->at(x, y, bc) : 0.0f;
        };

        if (tool == "smear" && !replaced) {
            // drag the painted picture along the stroke, dab by dab, over the whole stroke at once and
            // shared by its tiles (#166: tile by tile, each tile's smear started again at its edge, and
            // pulled in the input from past it, so a long smear broke up into blocks)
            uint64_t key = 0;
            ImagePtr base = underPicture(a, img.channels, idx, input(0), a.frame, draw.box, draw.box, &key);
            auto slot = fgSlot(hashCombine(key, 0x5ea7));
            ImagePtr done;
            {
                std::lock_guard<std::mutex> l(slot->m);
                if (!slot->img || slot->img->bounds.intersect(draw.box) != draw.box) {
                    auto sm = std::make_shared<Image>(draw.box, img.channels);
                    sm->copyFrom(*base);
                    smearDabs(*sm, draw.box, pts, sc, brush, size, opacity, effect, outIdx, iA);
                    slot->img = sm;
                }
                done = slot->img;
            }
            for (int y = R.y1; y < R.y2; ++y) {
                float* p = img.row(y) + (size_t)rx0 * nch;
                const float* q = done->px(R.x1, y);
                for (int x = 0; x < W; ++x, p += nch, q += nch)
                    for (int k : outIdx) p[k] = q[k];
            }
            return;
        }
        if (tool == "smear") {  // with "replace" (no alpha out): the input dragged, tile by tile
            const auto dabs = roto::strokeDabs(pts, sc, brush);
            const double rad0 = std::max(0.5, size * sc / 2), hard = std::clamp(brush.hardness, 0.0, 0.999);
            for (size_t j = 1; j < dabs.size(); ++j) {
                const auto& p = dabs[j];
                const double dx = p.x - dabs[j - 1].x, dy = p.y - dabs[j - 1].y;
                const double rad = rad0 * (brush.pSize ? std::clamp(p.pressure, 0.05, 2.0) : 1.0), rx = rad / brush.aspect;
                const int x1 = std::max(R.x1, (int)std::floor(p.x - rx)), x2 = std::min(R.x2, (int)std::ceil(p.x + rx) + 1);
                const int y1 = std::max(R.y1, (int)std::floor(p.y - rad)), y2 = std::min(R.y2, (int)std::ceil(p.y + rad) + 1);
                for (int y = y1; y < y2; ++y)
                    for (int x = x1; x < x2; ++x) {
                        const double dd = std::hypot((x + 0.5 - p.x) * brush.aspect, y + 0.5 - p.y) / rad;
                        if (dd >= 1) continue;
                        const float w = (float)((dd <= hard ? 1.0 : roto::smoothFalloff((1 - dd) / (1 - hard))) * opacity * std::clamp(effect, 0.0, 1.0));
                        float* px = img.row(y) + (size_t)(x - a.region.x1) * nch;
                        const double sx = x + 0.5 - dx, sy = y + 0.5 - dy;
                        for (int k : outIdx) {
                            const Box& T = a.region;  // (what img holds)
                            const bool inside = sx >= T.x1 && sx < T.x2 && sy >= T.y1 && sy < T.y2;
                            const int bc = bg ? bg->ch(img.channels[k]) : -1;
                            const float src = k == iA ? 1.0f
                                              : inside && !replaced ? sampleBilinear(img, k, sx, sy)
                                              : bc >= 0 ? sampleBilinear(*bg, bc, sx, sy) : px[k];
                            px[k] = src * w + px[k] * (1 - w);
                        }
                    }
            }
            return;
        }

        std::vector<float> cov;
        roto::rasterizeStroke(pts, sc, brush, {R.x1, R.y1, R.x2, R.y2}, cov);

        // clone / reveal: the source input at its frame, through the source transform (a translate -
        // "offset" - and a rotate / scale about the stroke's start)
        ImagePtr srcImg;
        double m00 = 1, m01 = 0, m10 = 0, m11 = 1, mtx = 0, mty = 0;  // destination pixel -> source pixel
        if (tool == "clone" || tool == "reveal") {
            const CloneSource cs = cloneSource(s, a.frame);
            double ox = 0, oy = 0;
            if (tool == "clone" && s.contains("offset") && s["offset"].is_array() && s["offset"].size() == 2)
                ox = s["offset"][0].get<double>() * sc, oy = s["offset"][1].get<double>() * sc;
            const double rot = s.value("source_rotate", 0.0) * M_PI / 180.0, scl = std::max(1e-3, s.value("source_scale", 1.0));
            const double px = pts.empty() ? 0 : pts[0].x * sc, py = pts.empty() ? 0 : pts[0].y * sc;
            // source = pivot + (R S)^-1 (dest - pivot) - offset: the source region turned / scaled onto the destination
            const double c = std::cos(-rot) / scl, sn = std::sin(-rot) / scl;
            m00 = c, m01 = -sn, m10 = sn, m11 = c;
            mtx = px - (m00 * px + m01 * py) - ox;
            mty = py - (m10 * px + m11 * py) - oy;
            if (cs.in) {
                double bx1 = 1e30, by1 = 1e30, bx2 = -1e30, by2 = -1e30;
                for (auto [qx, qy] : {std::pair<double, double>{R.x1, R.y1}, {R.x2, R.y1}, {R.x1, R.y2}, {R.x2, R.y2}}) {
                    const double sx = m00 * qx + m01 * qy + mtx, sy = m10 * qx + m11 * qy + mty;
                    bx1 = std::min(bx1, sx), by1 = std::min(by1, sy), bx2 = std::max(bx2, sx), by2 = std::max(by2, sy);
                }
                const Box need((int)std::floor(bx1) - 2, (int)std::floor(by1) - 2, (int)std::ceil(bx2) + 2, (int)std::ceil(by2) + 2);
                if (cs.fg) {  // the painted picture over the source region: the input, then the items under this one
                    // worked out once for the stroke's whole source area and shared by its tiles (and kept)
                    double wx1 = 1e30, wy1 = 1e30, wx2 = -1e30, wy2 = -1e30;
                    const Box& D = draw.box;
                    for (auto [qx, qy] : {std::pair<double, double>{D.x1, D.y1}, {D.x2, D.y1}, {D.x1, D.y2}, {D.x2, D.y2}}) {
                        const double sx = m00 * qx + m01 * qy + mtx, sy = m10 * qx + m11 * qy + mty;
                        wx1 = std::min(wx1, sx), wy1 = std::min(wy1, sy), wx2 = std::max(wx2, sx), wy2 = std::max(wy2, sy);
                    }
                    const Box whole((int)std::floor(wx1) - 2, (int)std::floor(wy1) - 2, (int)std::ceil(wx2) + 2, (int)std::ceil(wy2) + 2);
                    srcImg = underPicture(a, img.channels, idx, cs.in, cs.time, need, whole);
                } else if (s.value("align", std::string()) == "flow" && cs.time != a.frame) {
                    // the whole stroke's source region (so tiles share one flow), warped onto this frame
                    double wx1 = 1e30, wy1 = 1e30, wx2 = -1e30, wy2 = -1e30;
                    const Box& D = draw.box;
                    for (auto [qx, qy] : {std::pair<double, double>{D.x1, D.y1}, {D.x2, D.y1}, {D.x1, D.y2}, {D.x2, D.y2}}) {
                        const double sx = m00 * qx + m01 * qy + mtx, sy = m10 * qx + m11 * qy + mty;
                        wx1 = std::min(wx1, sx), wy1 = std::min(wy1, sy), wx2 = std::max(wx2, sx), wy2 = std::max(wy2, sy);
                    }
                    const Box whole((int)std::floor(wx1) - 2, (int)std::floor(wy1) - 2, (int)std::ceil(wx2) + 2, (int)std::ceil(wy2) + 2);
                    srcImg = alignedFor(a, draw, cs.in, whole, cs.time);
                } else {
                    srcImg = a.fetch(cs.in, need, cs.time);
                }
            }
        }
        // repair (dust-bust): this frame and the frames either side, warped onto it; the median of
        // the three drops what is on this frame only (dust, a scratch, a dropout) and keeps the rest
        ImagePtr prevImg, nextImg;
        if (tool == "repair") {
            Node* in = input(0);
            const auto [lo, hi] = repairFrames(s, a.frame);
            prevImg = alignedFor(a, draw, in, draw.box, lo);
            nextImg = alignedFor(a, draw, in, draw.box, hi);
        }
        // grain: paint and blur leave a clean patch on a grainy plate; put the plate's grain back
        const double grainAmt = (tool == "paint" || tool == "blur") ? s.value("grain", 0.0) : 0.0;
        const std::vector<float>* grain = grainAmt > 0 ? &grainFor(a, draw, img) : nullptr;
        const bool integerShift = m00 == 1 && m11 == 1 && m01 == 0 && m10 == 0 && mtx == std::round(mtx) && mty == std::round(mty);

        // blur / sharpen: a box-blurred copy of what's there
        // of the painted picture (#166: blurring the input instead wiped the paint under the stroke), or
        // with "replace" (no alpha out), of the input
        std::vector<float> blurred;
        ImagePtr blurSrc;
        int rb = 0;
        if (tool == "blur" || tool == "sharpen") {
            rb = std::max(1, (int)std::lround(size * sc * 0.25 * std::max(0.1, effect)));
            if (tool == "sharpen") rb = std::max(1, (int)std::lround(size * sc * 0.08));
            if (!replaced) blurSrc = underPicture(a, img.channels, idx, input(0), a.frame, R.pad(rb + 1, rb + 1), draw.box.pad(rb + 1, rb + 1));
        }
        const Image* pic = replaced ? bg : blurSrc.get();
        if ((tool == "blur" || tool == "sharpen") && pic) {
            blurred.assign((size_t)W * R.height() * nch, 0.0f);
            std::vector<int> bcs(outIdx.size());  // (the picture's channel for each output channel, looked up once)
            for (size_t k = 0; k < outIdx.size(); ++k) bcs[k] = pic->ch(img.channels[outIdx[k]]);
            const int st = std::max(1, rb / 3), pn = pic->nch();
            std::vector<double> sum(outIdx.size());
            for (int y = R.y1; y < R.y2; ++y)
                for (int x = R.x1; x < R.x2; ++x) {
                    if (cov[(size_t)(y - R.y1) * W + (x - R.x1)] <= 0) continue;
                    float* o = &blurred[((size_t)(y - R.y1) * W + (x - R.x1)) * nch];
                    int count = 0;
                    std::fill(sum.begin(), sum.end(), 0.0);
                    for (int dy = -rb; dy <= rb; dy += st)
                        for (int dx = -rb; dx <= rb; dx += st) {
                            const int sx = x + dx, sy = y + dy;
                            if (!pic->bounds.contains(sx, sy)) continue;
                            const float* q = pic->px(sx, sy);
                            for (size_t k = 0; k < outIdx.size(); ++k)
                                if (bcs[k] >= 0 && bcs[k] < pn) sum[k] += q[bcs[k]];
                            ++count;
                        }
                    for (size_t k = 0; k < outIdx.size(); ++k) o[outIdx[k]] = count ? (float)(sum[k] / count) : 0.0f;
                }
        }
        for (int y = R.y1; y < R.y2; ++y) {
            float* p = img.row(y) + (size_t)rx0 * nch;
            const float* c = &cov[(size_t)(y - R.y1) * W];
            for (int x = 0; x < W; ++x, p += nch) {
                const float v = c[x] * (float)opacity;
                if (v <= 0.0f) continue;
                const int px = R.x1 + x;
                for (int k : outIdx) {
                    const std::string& chn = img.channels[k];
                    const bool alpha = k == iA;
                    float src;
                    const float here = under(k, px, y, p[k]);
                    if (tool == "eraser") {  // back to the input (replace: to nothing)
                        int bc = bg ? bg->ch(chn) : -1;
                        src = !replaced && !(surface && alpha) && bc >= 0 && bg->bounds.contains(px, y) ? bg->at(px, y, bc) : 0.0f;
                    } else if (alpha && tool != "paint") {
                        src = 1.0f;  // (the stroke's coverage, as paint's: also a clone of an RGB plate read with alpha 0)
                    } else if (tool == "clone" || tool == "reveal") {
                        const int bc = srcImg ? srcImg->ch(chn) : -1;
                        if (bc < 0) src = 0.0f;
                        else if (integerShift) {
                            const int sx = px + (int)mtx, sy = y + (int)mty;
                            src = srcImg->bounds.contains(sx, sy) ? srcImg->at(sx, sy, bc) : 0.0f;
                        } else {
                            const double cx = px + 0.5, cy = y + 0.5;
                            src = sampleBilinear(*srcImg, bc, m00 * cx + m01 * cy + mtx, m10 * cx + m11 * cy + mty);
                        }
                    } else if (tool == "repair") {
                        const int pc = prevImg ? prevImg->ch(chn) : -1, nc2 = nextImg ? nextImg->ch(chn) : -1;
                        const float a0 = here, a1 = pc >= 0 ? prevImg->at(px, y, pc) : here, a2 = nc2 >= 0 ? nextImg->at(px, y, nc2) : here;
                        src = std::max(std::min(a0, a1), std::min(std::max(a0, a1), a2));  // the median
                    } else if (tool == "blur") {
                        src = blurred.empty() ? here : blurred[((size_t)(y - R.y1) * W + x) * nch + k];
                    } else if (tool == "sharpen") {  // the detail pushed: p + (p - blurred) * effect
                        const float bl = blurred.empty() ? here : blurred[((size_t)(y - R.y1) * W + x) * nch + k];
                        src = here + (here - bl) * (float)effect;
                    } else if (tool == "dodge") {  // brighter
                        src = here * (1.0f + 0.5f * (float)effect * toneW(here));
                    } else if (tool == "burn") {  // darker
                        src = here * std::max(0.0f, 1.0f - 0.5f * (float)effect * toneW(here));
                    } else {  // paint: colour premultiplied by the brush alpha
                        src = chn == "A" ? col[3] : chn == "R" ? col[0] * col[3] : chn == "G" ? col[1] * col[3]
                              : chn == "B" ? col[2] * col[3] : 0.0f;
                    }
                    p[k] = src * v + p[k] * (1.0f - v);
                    if (grain && !alpha && (*grain)[k] > 0) p[k] += (float)(grainAmt * v) * (*grain)[k] * grainNoise(px, y, a.frame, k);
                }
            }
        }
    }
};

}  // namespace

void registerRotoNodes() {
    NodeRegistry::instance().add("Roto", [] { return std::make_unique<RotoNode>(false); });
    NodeRegistry::instance().add("RotoPaint", [] { return std::make_unique<RotoNode>(true); });
    // Power Roto: the same shapes and renderer as Roto (X-splines, edge controls and per-shape channels
    // are drawn by any of them), with its own viewer tools and panel (src/ui/RotoTool.cpp).
    NodeRegistry::instance().add("PowerRoto", [] { return std::make_unique<RotoNode>(false); });
}

}  // namespace strata
