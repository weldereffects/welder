// AITracker: the node (a pass-through holding the point tracks) and its key helpers.
#include "AITrackerNode.h"

#include <algorithm>
#include <cmath>
#include <set>

#include "../../core/Comp.h"
#include "../../core/Engine.h"
#include "TrackMath.h"

namespace strata::aitrack {

namespace {
constexpr double kSameFrame = 1e-6;

bool animated(const json& v) { return params::isAnimated(v) && v["keys"].is_array(); }
}  // namespace

const json& pointsOf(const json& params) {
    static const json kNone = json::array();
    auto it = params.find("points");
    return it != params.end() && it->is_array() ? *it : kNone;
}

PointSample sampleAt(const json& point, double frame) {
    PointSample s;
    if (!point.is_object() || !point.contains("x") || !point.contains("y")) return s;
    const json &x = point["x"], &y = point["y"];
    if (!(x.is_number() || animated(x)) || !(y.is_number() || animated(y))) return s;
    s.ok = true;
    s.x = params::evalScalar(x, frame, 0);
    s.y = params::evalScalar(y, frame, 0);
    s.vis = point.contains("vis") ? std::clamp(params::evalScalar(point["vis"], frame, 1), 0.0, 1.0) : 1.0;
    s.keyHere = hasKeyAt(x, frame) || hasKeyAt(y, frame);
    if (point.contains("rotate") && point.contains("scale")) {
        s.rotScale = true;
        s.rotate = params::evalScalar(point["rotate"], frame, 0);
        s.scale = params::evalScalar(point["scale"], frame, 1);
    }
    return s;
}

void setKey(json& value, double frame, double v, const char* interp) {
    if (!animated(value)) {
        value = json{{"keys", json::array({json::array({frame, v})})}, {"interp", interp}};
        return;
    }
    json& keys = value["keys"];
    for (auto& k : keys)
        if (k.is_array() && k.size() >= 2 && std::fabs(k[0].get<double>() - frame) < kSameFrame) {
            k[1] = v;
            return;
        }
    keys.push_back(json::array({frame, v}));
    std::stable_sort(keys.begin(), keys.end(), [](const json& a, const json& b) { return a[0].get<double>() < b[0].get<double>(); });
}

bool hasKeyAt(const json& value, double frame) {
    if (!animated(value)) return false;
    for (auto& k : value["keys"])
        if (k.is_array() && !k.empty() && std::fabs(k[0].get<double>() - frame) < kSameFrame) return true;
    return false;
}

void removeKey(json& value, double frame) {
    if (!animated(value)) return;
    const double held = params::evalScalar(value, frame, 0);
    json kept = json::array();
    for (auto& k : value["keys"])
        if (!(k.is_array() && !k.empty() && std::fabs(k[0].get<double>() - frame) < kSameFrame)) kept.push_back(k);
    if (kept.empty()) value = held;
    else value["keys"] = kept;
}

void clearKeys(json& point, double frame, int dir) {
    const PointSample s = sampleAt(point, frame);
    for (const char* c : {"x", "y", "vis", "rotate", "scale"}) {
        if (!point.contains(c) || !animated(point[c])) continue;
        const double here = params::evalScalar(point[c], frame, 0);
        json kept = json::array();
        for (auto& k : point[c]["keys"]) {
            const double f = k[0].get<double>();
            if (dir != 0 && (dir > 0 ? f <= frame + kSameFrame : f >= frame - kSameFrame)) kept.push_back(k);
        }
        point[c]["keys"] = kept;
        if (kept.empty()) setKey(point[c], frame, here);
    }
    if (dir == 0 && s.ok) keyPosition(point, frame, s.x, s.y);
}

std::vector<double> keyFrames(const json& point) {
    std::set<double> s;
    for (const char* c : {"x", "y", "vis", "rotate", "scale"})
        if (point.contains(c) && animated(point[c]))
            for (auto& k : point[c]["keys"])
                if (k.is_array() && !k.empty()) s.insert(k[0].get<double>());
    return {s.begin(), s.end()};
}

void keyPosition(json& point, double frame, double x, double y) {
    setKey(point["x"], frame, x);
    setKey(point["y"], frame, y);
}

void keyVisibility(json& point, double frame, double vis) { setKey(point["vis"], frame, std::clamp(vis, 0.0, 1.0)); }

void keyRotateScale(json& point, double frame, double rotate, double scale) {
    setKey(point["rotate"], frame, rotate);
    setKey(point["scale"], frame, scale);
}

void smoothPoint(json& point, double first, double last, double sigma, const std::vector<double>& keep) {
    if (sigma <= 0 || !point.is_object()) return;
    auto isKept = [&](double f) {
        for (double k : keep)
            if (std::fabs(k - f) < kSameFrame) return true;
        return false;
    };
    for (const char* c : {"x", "y", "rotate", "scale"}) {
        if (!point.contains(c) || !animated(point[c])) continue;
        json& keys = point[c]["keys"];
        std::vector<size_t> idx;
        std::vector<double> t, v, w;
        for (size_t i = 0; i < keys.size(); ++i) {
            const json& k = keys[i];
            if (!k.is_array() || k.size() < 2 || !k[0].is_number() || !k[1].is_number()) continue;
            const double f = k[0].get<double>();
            if (f < first - kSameFrame || f > last + kSameFrame) continue;
            idx.push_back(i), t.push_back(f), v.push_back(k[1].get<double>());
            w.push_back(point.contains("vis") ? std::max(0.05, params::evalScalar(point["vis"], f, 1)) : 1.0);
        }
        if (t.size() < 3) continue;
        if (std::string(c) == "rotate") v = unwrapDegrees(v);
        const std::vector<double> sm = smoothSeries(t, v, w, sigma);
        for (size_t j = 0; j < idx.size(); ++j)
            if (!isKept(t[j])) keys[idx[j]][1] = std::round(sm[j] * 1000) / 1000;
    }
}

bool outputMatrix(const json& P, double frame, double m[9], double defaultRef, double par) {
    Sim2().matrix(m);
    const std::string mode = P.value("output", std::string("None"));
    if (mode != "MatchMove" && mode != "Stabilize") return false;
    const json& pts = pointsOf(P);
    double ref = defaultRef;
    if (P.contains("reference_frame") && (P["reference_frame"].is_number() || params::isAnimated(P["reference_frame"])))
        ref = params::evalScalar(P["reference_frame"], frame, defaultRef);
    std::vector<Vec2> a, b;
    std::vector<double> w;
    Sim2 sim;
    bool have = false;
    for (const json& p : pts) {
        if (!p.is_object() || !p.value("enabled", true)) continue;
        const PointSample r = sampleAt(p, ref), c = sampleAt(p, frame);
        if (!r.ok || !c.ok) continue;
        if (r.rotScale && c.rotScale && r.scale > 1e-6) {  // Track Scale: this point's own similarity
            sim = Sim2::about({r.x * par, r.y}, {c.x * par, c.y}, c.rotate - r.rotate, c.scale / r.scale);
            have = true;
            break;
        }
        a.push_back({r.x * par, r.y}), b.push_back({c.x * par, c.y});
        w.push_back(std::max(1e-3, std::min(r.vis, c.vis)));
    }
    if (!have) {
        if (a.empty()) return false;
        solveSimilarity(a, b, w, a.size() >= 2, sim);
    }
    if (mode == "Stabilize") sim = sim.inverse();
    sim.matrix(m);
    m[1] /= par, m[2] /= par, m[3] *= par;  // solved on the picture as shown, back to pixels
    return true;
}

json newPoint(const json& points, double frame, double x, double y) {
    std::set<std::string> used;
    if (points.is_array())
        for (auto& p : points)
            if (p.is_object()) used.insert(p.value("name", std::string()));
    int n = 1;
    while (used.count("point " + std::to_string(n))) ++n;
    json p = {{"name", "point " + std::to_string(n)}, {"enabled", true}};
    keyPosition(p, frame, x, y);
    keyVisibility(p, frame, 1.0);
    return p;
}

json averagePoint(const json& points, const std::vector<int>& which) {
    std::vector<const json*> from;
    double a = -1e30, b = 1e30;
    std::set<double> frames;
    for (int i : which) {
        if (i < 0 || i >= (int)points.size()) continue;
        const std::vector<double> kf = keyFrames(points[i]);
        if (kf.empty()) continue;
        from.push_back(&points[i]);
        a = std::max(a, kf.front()), b = std::min(b, kf.back());
        frames.insert(kf.begin(), kf.end());
    }
    json p = newPoint(points, 0, 0, 0);
    std::string name = "average";
    for (int k = 2; std::any_of(points.begin(), points.end(), [&](const json& q) { return q.value("name", std::string()) == name; }); ++k)
        name = "average " + std::to_string(k);
    p["name"] = name;
    for (const char* c : {"x", "y", "vis"}) p[c] = json{{"keys", json::array()}, {"interp", "linear"}};
    for (double f : frames) {
        if (f < a - kSameFrame || f > b + kSameFrame) continue;
        double x = 0, y = 0, vis = 1;
        for (const json* q : from) {
            const PointSample s = sampleAt(*q, f);
            x += s.x / from.size(), y += s.y / from.size();
            vis = std::min(vis, s.vis);
        }
        keyPosition(p, f, std::round(x * 1000) / 1000, std::round(y * 1000) / 1000);
        keyVisibility(p, f, vis);
    }
    return p;
}

namespace {
json asTrack(const json& point, bool rs) {
    json keys = json::array();
    const std::vector<double> kf = keyFrames(point);
    std::set<double> frames(kf.begin(), kf.end());
    if (!kf.empty())
        for (double f = std::ceil(kf.front()); f <= kf.back(); f += 1) frames.insert(f);
    for (double f : frames) {
        const PointSample s = sampleAt(point, f);
        if (s.ok && s.vis >= kVisHidden) keys.push_back({f, s.x, s.y, s.vis, 0});
    }
    return {{"name", point.value("name", std::string("point"))}, {"enabled", point.value("enabled", true)}, {"T", true}, {"R", rs}, {"S", rs},
            {"keys", keys}};
}
}  // namespace

json toTracks(const json& params) {
    const json& pts = pointsOf(params);
    int on = 0;
    for (auto& p : pts) on += p.value("enabled", true);
    json r = json::array();
    for (auto& p : pts) r.push_back(asTrack(p, on >= 2));
    return r;
}

json motionTracks(const json& params, double par) {
    for (auto& p : pointsOf(params)) {
        if (!p.value("enabled", true) || !sampleAt(p, 0).rotScale) continue;
        json a = asTrack(p, true), b = a;
        for (auto& k : b["keys"]) {
            const PointSample s = sampleAt(p, k[0].get<double>());
            const double t = s.rotate * M_PI / 180.0, d = 100 * s.scale;
            k[1] = s.x + d * std::cos(t) / par, k[2] = s.y + d * std::sin(t);
        }
        return json::array({a, b});
    }
    return toTracks(params);
}

json nodeInfo(const json& params, double f, double defaultRef, double par) {
    json pts = json::array();
    for (auto& p : pointsOf(params)) {
        const PointSample s = sampleAt(p, f);
        json j = {{"name", p.value("name", std::string())}, {"enabled", p.value("enabled", true)}};
        if (s.ok) j["position"] = {s.x, s.y}, j["visibility"] = s.vis, j["key"] = s.keyHere;
        if (s.rotScale) j["rotate"] = s.rotate, j["scale"] = s.scale;
        pts.push_back(j);
    }
    json out = {{"points", pts}};
    double m[9];
    if (outputMatrix(params, f, m, defaultRef, par)) out["matrix"] = {m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]};
    return out;
}

}  // namespace strata::aitrack
