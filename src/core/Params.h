// Parameter access with keyframe animation.
//
// A parameter value in a comp file is one of:
//   number                      -> constant
//   [n0, n1, ...]               -> vector; each element may itself be animated
//   {"keys": [[frame, value], ...], "interp": "linear"|"constant"|"smooth"}
//     (keys may carry per-key interpolation and slopes, see evalCurve)
//   {"expr": "Blur1.size * 2"} -> an expression (core/Expr.h), optionally with
//     "keys" (its own animation, read as `curve`)
//   string / bool
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace strata {

using json = nlohmann::json;

namespace params {

inline bool isAnimated(const json& v) { return v.is_object() && v.contains("keys"); }
inline bool isExpr(const json& v) { return v.is_object() && v.contains("expr") && v["expr"].is_string(); }

// The expression evaluator (installed by core/Expr.cpp). `owner` is the Node
// whose params hold the value (knob references resolve from it), or null.
using ExprHook = double (*)(const json& v, double frame, const void* owner, double def);
inline ExprHook& exprHook() {
    static ExprHook h = nullptr;
    return h;
}

// A knob exposed as an input (nodes/ValueNodes.h): {"link": "size", "comp": 0, "keep": 4}
// reads component `comp` of whatever is connected to the node's "size" knob input, or `keep`
// (the knob's own value) when nothing is. The evaluator is installed by the value nodes.
inline bool isLink(const json& v) { return v.is_object() && v.contains("link") && v["link"].is_string(); }
inline ExprHook& linkHook() {
    static ExprHook h = nullptr;
    return h;
}

// Keys are [frame, value] or [frame, value, {opts}] with per-key options:
//   "i": interpolation of the segment leaving the key ("linear", "constant",
//        "smooth", or "user": Hermite with the key's own slopes), overriding
//        the curve's "interp";
//   "r" / "l": out / in slope in value per frame ("l" defaults to "r"; both
//        set and different, or "b": true from "break tangents" = broken tangents);
//   "rw" / "lw": out / in handle length in frames (a weighted Bezier tangent, #139); without
//        them a handle is a third of its segment, which is the same curve as Hermite.
// Smooth slopes come from the neighbouring keys (Catmull-Rom).
// The curve's "pre" / "post" say what it does before its first key / after its last (#139):
//   "constant" (the default: the end key's value), "linear" (on along the end tangent),
//   "loop" (the keys repeat), "pingpong" (forwards, then backwards) or "relative" (repeats,
//   each cycle starting where the last ended). "pre_count" / "post_count" limit the repeats (then hold).
inline const json* keyOpts(const json& keys, size_t i) {
    const json& k = keys[i];
    return k.size() > 2 && k[2].is_object() ? &k[2] : nullptr;
}
inline std::string keyInterp(const json& v, size_t i) {
    const json& keys = v["keys"];
    if (auto o = keyOpts(keys, i))
        if (o->contains("i")) return (*o)["i"].get<std::string>();
    return v.value("interp", "linear");
}
// Out (side = 1) or in (side = 0) slope of key i, in value per frame.
inline double keySlope(const json& v, size_t i, int side) {
    const json& keys = v["keys"];
    const size_t n = keys.size();
    auto kf = [&](size_t j) { return keys[j][0].get<double>(); };
    auto kv = [&](size_t j) { return keys[j][1].get<double>(); };
    if (auto o = keyOpts(keys, i)) {
        if (side == 0 && o->contains("l")) return (*o)["l"].get<double>();
        if (o->contains("r")) return (*o)["r"].get<double>();
    }
    if (n < 2) return 0;
    // a linear key: its tangents follow the segments on both sides
    if (keyInterp(v, i) == "linear") {
        if (side == 1 && i + 1 < n) return (kv(i + 1) - kv(i)) / (kf(i + 1) - kf(i));
        if (side == 0 && i > 0) return (kv(i) - kv(i - 1)) / (kf(i) - kf(i - 1));
    }
    if (side == 0 && i > 0 && keyInterp(v, i - 1) == "linear") return (kv(i) - kv(i - 1)) / (kf(i) - kf(i - 1));
    // Catmull-Rom, the ends mirrored
    double fm, vm, fp, vp;
    if (i > 0) { fm = kf(i - 1); vm = kv(i - 1); } else { fm = kf(0) - (kf(1) - kf(0)); vm = kv(0); }
    if (i + 1 < n) { fp = kf(i + 1); vp = kv(i + 1); } else { fp = kf(n - 1) + (kf(n - 1) - kf(n - 2)); vp = kv(n - 1); }
    return (vp - vm) / (fp - fm);
}

// A key's handle length (frames) on a side, or -1: not weighted.
inline double keyWeight(const json& keys, size_t i, int side) {
    if (auto o = keyOpts(keys, i)) {
        const char* k = side ? "rw" : "lw";
        if (o->contains(k) && (*o)[k].is_number()) return (*o)[k].get<double>();
    }
    return -1;
}

inline double evalCurveIn(const json& v, double frame);

inline double evalCurveKeys(const json& v, double frame);

// The curve's noise modifier (#166), live on top of its keys: "noise": {"amount", "scale" (frames
// from one bump to the next), "seed", "detail" (octaves, 1-4), "first" / "last" (only between these
// frames, fading in and out over a bump; absent: everywhere)}. Smooth value noise, -amount..amount.
inline double curveNoise(const json& v, double frame) {
    auto it = v.find("noise");
    if (it == v.end() || !it->is_object()) return 0.0;
    const json& n = *it;
    const double amt = n.value("amount", 0.0);
    if (amt == 0) return 0.0;
    const double scale = std::max(0.01, n.value("scale", 10.0));
    const unsigned seed = (unsigned)n.value("seed", 1);
    const int detail = std::clamp(n.value("detail", 1), 1, 4);
    auto hash = [seed](long long i) {  // -1..1 for an integer lattice point
        unsigned long long h = (unsigned long long)i * 0x9E3779B97F4A7C15ULL ^ ((unsigned long long)seed * 0xC2B2AE3D27D4EB4FULL);
        h ^= h >> 31, h *= 0xBF58476D1CE4E5B9ULL, h ^= h >> 27, h *= 0x94D049BB133111EBULL, h ^= h >> 33;
        return (double)(h & 0xFFFFFF) / 0x7FFFFF - 1.0;
    };
    double sum = 0, norm = 0, a = 1, x = frame / scale;
    for (int o = 0; o < detail; ++o) {
        const double fl = std::floor(x), t = x - fl, u = t * t * (3 - 2 * t);
        const long long i = (long long)fl + o * 7919;
        sum += a * (hash(i) + (hash(i + 1) - hash(i)) * u);
        norm += a;
        a *= 0.5;
        x *= 2;
    }
    double r = amt * sum / norm;
    if (n.contains("first") && n.contains("last") && n["first"].is_number() && n["last"].is_number()) {
        const double f0 = n["first"].get<double>(), f1 = n["last"].get<double>();
        if (frame <= f0 || frame >= f1) return 0.0;
        const double ramp = std::min({1.0, (frame - f0) / scale, (f1 - frame) / scale});
        r *= ramp;
    }
    return r;
}

inline double evalCurve(const json& v, double frame) { return evalCurveKeys(v, frame) + curveNoise(v, frame); }

// The keys alone (and what they do before the first / after the last), without a modifier.
inline double evalCurveKeys(const json& v, double frame) {
    const json& keys = v["keys"];
    if (!keys.is_array() || keys.empty()) return 0.0;
    const size_t n = keys.size();
    const double a = keys[0][0].get<double>(), b = keys[n - 1][0].get<double>();
    if (n < 2 || b <= a || (frame >= a && frame <= b)) return evalCurveIn(v, frame);
    const bool before = frame < a;
    const std::string mode = v.value(before ? "pre" : "post", std::string("constant"));
    const double va = keys[0][1].get<double>(), vb = keys[n - 1][1].get<double>();
    // (the end keys' slopes on the curve's side: the tangent the curve really has there)
    if (mode == "linear") return before ? va + keySlope(v, 0, 1) * (frame - a) : vb + keySlope(v, n - 1, 0) * (frame - b);
    if (mode != "loop" && mode != "pingpong" && mode != "relative") return before ? va : vb;
    // "pre_count" / "post_count": repeat that many times, then hold where the last repeat ended (0: forever)
    if (const int cnt = v.value(before ? "pre_count" : "post_count", 0); cnt > 0) {
        const double P0 = b - a;
        if (before && frame < a - cnt * P0) frame = a - cnt * P0;
        if (!before && frame > b + cnt * P0) frame = b + cnt * P0 - 1e-9 * P0;
    }
    const double P = b - a, c = std::floor((frame - a) / P), t = frame - a - c * P;  // cycle c, t into it
    if (mode == "pingpong") return evalCurveIn(v, (long long)c % 2 != 0 ? b - t : a + t);
    double r = evalCurveIn(v, a + t);
    if (mode == "relative") r += c * (vb - va);
    return r;
}

// The curve between its first and last keys.
inline double evalCurveIn(const json& v, double frame) {
    const json& keys = v["keys"];
    if (!keys.is_array() || keys.empty()) return 0.0;
    auto kf = [&](size_t i) { return keys[i][0].get<double>(); };
    auto kv = [&](size_t i) { return keys[i][1].get<double>(); };
    size_t n = keys.size();
    if (frame <= kf(0)) return kv(0);
    if (frame >= kf(n - 1)) return kv(n - 1);
    size_t i = 0;
    while (i + 1 < n && kf(i + 1) < frame) ++i;
    double f0 = kf(i), f1 = kf(i + 1), v0 = kv(i), v1 = kv(i + 1);
    if (frame == f1) return v1;
    double t = (frame - f0) / (f1 - f0);
    std::string interp = keyInterp(v, i);
    if (interp == "constant") return v0;
    if (interp == "linear") {
        std::string next = keyInterp(v, i + 1);
        if (next != "smooth" && next != "user") return v0 + (v1 - v0) * t;
    }
    // weighted tangents: a cubic Bezier through the handles, solved for the frame
    const double w0 = keyWeight(keys, i, 1), w1 = keyWeight(keys, i + 1, 0);
    if (w0 >= 0 || w1 >= 0) {
        const double span = f1 - f0;
        const double a = std::clamp(w0 >= 0 ? w0 : span / 3, 0.0, span), b = std::clamp(w1 >= 0 ? w1 : span / 3, 0.0, span);
        const double x1 = f0 + a, x2 = f1 - b, y1 = v0 + keySlope(v, i, 1) * a, y2 = v1 - keySlope(v, i + 1, 0) * b;
        auto bz = [](double p0, double p1, double p2, double p3, double u) {
            const double m = 1 - u;
            return m * m * m * p0 + 3 * m * m * u * p1 + 3 * m * u * u * p2 + u * u * u * p3;
        };
        double lo = 0, hi = 1;  // x(u) only rises (the handles stay inside the segment)
        for (int it = 0; it < 40; ++it) {
            const double mid = 0.5 * (lo + hi);
            (bz(f0, x1, x2, f1, mid) < frame ? lo : hi) = mid;
        }
        return bz(v0, y1, y2, v1, 0.5 * (lo + hi));
    }
    // smooth / user: Hermite
    double m0 = keySlope(v, i, 1) * (f1 - f0), m1 = keySlope(v, i + 1, 0) * (f1 - f0);
    double t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * v0 + (t3 - 2 * t2 + t) * m0 + (-2 * t3 + 3 * t2) * v1 + (t3 - t2) * m1;
}

inline double evalScalar(const json& v, double frame, double def, const void* owner = nullptr) {
    if (v.is_number()) return v.get<double>();
    if (v.is_boolean()) return v.get<bool>() ? 1.0 : 0.0;
    if (isLink(v)) return linkHook() ? linkHook()(v, frame, owner, def) : v.value("keep", def);
    if (isExpr(v)) return exprHook() ? exprHook()(v, frame, owner, def) : def;
    if (isAnimated(v)) return evalCurve(v, frame);
    if (v.is_array() && !v.empty()) return evalScalar(v[0], frame, def, owner);
    return def;
}

}  // namespace params

class Params {
public:
    json data = json::object();
    const void* owner = nullptr;  // the Node these belong to (for expressions)

    bool has(const std::string& k) const { return data.contains(k) && !data[k].is_null(); }

    double num(const std::string& k, double frame, double def = 0.0) const {
        if (!has(k)) return def;
        return params::evalScalar(data[k], frame, def, owner);
    }

    // Read an N-vector. A scalar broadcasts to all components; a short array
    // is padded with `def`'s components.
    template <size_t N>
    std::array<double, N> vec(const std::string& k, double frame, std::array<double, N> def) const {
        if (!has(k)) return def;
        const json& v = data[k];
        std::array<double, N> r = def;
        if (v.is_array()) {
            for (size_t i = 0; i < N && i < v.size(); ++i) r[i] = params::evalScalar(v[i], frame, def[i], owner);
            // A 1-element array broadcasts like a scalar.
            if (v.size() == 1)
                for (size_t i = 1; i < N; ++i) r[i] = r[0];
        } else {
            double s = params::evalScalar(v, frame, def[0], owner);
            r.fill(s);
        }
        return r;
    }

    std::string str(const std::string& k, const std::string& def = "") const {
        if (!has(k)) return def;
        const json& v = data[k];
        if (v.is_string()) return v.get<std::string>();
        return v.dump();
    }

    bool flag(const std::string& k, bool def = false) const {
        if (!has(k)) return def;
        const json& v = data[k];
        if (v.is_boolean()) return v.get<bool>();
        if (v.is_number()) return v.get<double>() != 0.0;
        if (v.is_string()) return v == "true" || v == "1";
        return def;
    }

    std::vector<std::string> strList(const std::string& k) const {
        std::vector<std::string> r;
        if (!has(k)) return r;
        const json& v = data[k];
        if (v.is_array())
            for (auto& e : v)
                if (e.is_string()) r.push_back(e.get<std::string>());
        if (v.is_string()) r.push_back(v.get<std::string>());
        return r;
    }
};

}  // namespace strata
