// AITracker: the node (a pass-through holding the point tracks) and its key helpers.
#include "AITrackerNode.h"

#include <algorithm>
#include <cmath>
#include <set>

#include "../../core/Comp.h"
#include "../../core/Engine.h"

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

std::vector<double> keyFrames(const json& point) {
    std::set<double> s;
    for (const char* c : {"x", "y", "vis"})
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

// ================================================================= the node
namespace {

// Phase 1 passes the image through whatever the settings say (Output: MatchMove / Stabilize
// arrive with the tracking in phase 2), so the plate is never touched: the engine hands input 0
// on as it is, and with nothing connected the node is empty.
class AITrackerNode : public Node {
public:
    int maxInputs() const override { return 1; }
    std::string inputLabel(int) const override { return "src"; }
    int identityInput(double) override { return input(0) ? 0 : -1; }
    Box dod(Engine& e, double f) override { return input(0) ? e.dod(input(0), f) : Box(); }
    ChannelSet channels(Engine& e, double f) override { return input(0) ? e.channels(input(0), f) : rgbaChannels(); }
    void render(RenderArgs&, Image& out) override { std::fill(out.data.begin(), out.data.end(), 0.0f); }

    json info(Engine&, double f) override {
        json pts = json::array();
        for (auto& p : pointsOf(params.data)) {
            const PointSample s = sampleAt(p, f);
            json j = {{"name", p.value("name", std::string())}, {"enabled", p.value("enabled", true)}};
            if (s.ok) j["position"] = {s.x, s.y}, j["visibility"] = s.vis, j["key"] = s.keyHere;
            pts.push_back(j);
        }
        return {{"points", pts}};
    }
};

}  // namespace

void registerNode() { NodeRegistry::instance().add(kType, [] { return std::make_unique<AITrackerNode>(); }); }

}  // namespace strata::aitrack
