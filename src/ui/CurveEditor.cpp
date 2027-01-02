// The Curve Editor and the Dope Sheet (bottom panels, next to the Node Graph).
//
// Both show the animation of the nodes whose properties are open (or that are
// selected): every animated param, and every animated component of a vector
// param. Curve Editor: keys and tangents in value / time; Dope Sheet: keys in
// time only, per node and per param.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>

#include "Keymap.h"
#include "Panels.h"
#include "nodes/Roto.h"
#include "nodes/Track.h"
#include "nodes/ai_tracker/AITrackerNode.h"
#include "imgui_internal.h"

namespace strata::ui {

namespace {

// ------------------------------------------------------------------ curve access
// A Tracker's tracks show as curves too: param "track:<i>:x" / "track:<i>:y" (track_x / track_y),
// built from the track's keys; edits to them are written back to the track (keys moved,
// deleted, or added as keyframes) when the edit is applied.
bool trackCurveRef(const CurveRef& r, int& index, int& axis) {
    if (r.param.rfind("track:", 0) != 0) return false;
    const size_t c2 = r.param.find(':', 6);
    if (c2 == std::string::npos) return false;
    index = std::atoi(r.param.c_str() + 6);
    axis = r.param.substr(c2 + 1) == "y" ? 1 : 0;
    return true;
}
std::map<std::string, json> gTrackCurves;
std::set<std::pair<std::string, std::string>> gTrackDirty;  // (node, param)
const json* trackCurve(const Comp& c, const CurveRef& r, bool dirty) {
    int i, axis;
    if (!trackCurveRef(r, i, axis)) return nullptr;
    Node* n = c.find(r.node);
    if (!n || !n->params.has("tracks") || !n->params.data["tracks"].is_array() || i < 0 || i >= (int)n->params.data["tracks"].size())
        return nullptr;
    json cv = {{"keys", json::array()}, {"interp", "linear"}};
    for (auto& k : track::keysOf(n->params.data["tracks"][i])) cv["keys"].push_back({k.frame, axis ? k.y : k.x});
    json& slot = gTrackCurves[r.node + "|" + r.param];
    if (!dirty || !gTrackDirty.count({r.node, r.param})) slot = cv;  // (an edit in progress keeps its own copy)
    if (dirty) gTrackDirty.insert({r.node, r.param});
    return &slot;
}
void writeBackTrackCurves(Comp& c) {
    for (auto& [node, param] : gTrackDirty) {
        int i, axis;
        CurveRef r{node, param, -1};
        if (!trackCurveRef(r, i, axis)) continue;
        Node* n = c.find(node);
        if (!n || !n->params.has("tracks") || i < 0 || i >= (int)n->params.data["tracks"].size()) continue;
        json& t = n->params.data["tracks"][i];
        const json& cv = gTrackCurves[node + "|" + param];
        auto old = track::keysOf(t);
        std::vector<track::Key> out;
        for (auto& e : cv["keys"]) {
            const double f = e[0].get<double>(), v = e[1].get<double>();
            track::Key k;
            bool found = false;
            for (auto& o : old)
                if (std::fabs(o.frame - f) < 1e-6) {
                    k = o;
                    found = true;
                }
            if (!found) {  // a key added on the curve: a keyframe, the other coordinate where the track is
                auto s = track::sampleAt(t, f);
                if (s) k = *s;
                k.frame = f;
                k.user = true;
                k.score = 1;
            }
            (axis ? k.y : k.x) = v;
            out.push_back(k);
        }
        std::sort(out.begin(), out.end(), [](const track::Key& a, const track::Key& b) { return a.frame < b.frame; });
        t["keys"] = track::keysJson(out);
    }
    gTrackDirty.clear();
}

// A roto item's animation shows too (#20): param "shape:<i>:<key>" (opacity, feather...) or
// "shape:<i>:transform/<key>" is the animated value in the item itself, edited in place.
// "shape:<i>:points" is its shape keys (the points' "anim" keys), a row of keys in the Dope Sheet:
// built as a curve whose value is the key's original frame, so a key moved, copied or deleted
// there is written back as the points' key moved, copied or deleted.
bool shapeRef(const CurveRef& r, int& index, std::string& key) {
    if (r.param.rfind("shape:", 0) != 0) return false;
    const size_t c2 = r.param.find(':', 6);
    if (c2 == std::string::npos) return false;
    index = std::atoi(r.param.c_str() + 6);
    key = r.param.substr(c2 + 1);
    return true;
}
json* shapeItem(const Comp& c, const std::string& node, int i) {
    Node* n = c.find(node);
    if (!n || !n->params.data.contains("shapes") || !n->params.data["shapes"].is_array() || i < 0 ||
        i >= (int)n->params.data["shapes"].size())
        return nullptr;
    return &n->params.data["shapes"][i];
}
json* shapeValue(const Comp& c, const CurveRef& r) {
    int i;
    std::string key;
    if (!shapeRef(r, i, key) || key == "points") return nullptr;
    json* it = shapeItem(c, r.node, i);
    if (!it) return nullptr;
    if (key.rfind("transform/", 0) == 0) {
        key = key.substr(10);
        if (!it->contains("transform") || !(*it)["transform"].is_object() || !(*it)["transform"].contains(key)) return nullptr;
        return &(*it)["transform"][key];
    }
    return it->contains(key) ? &(*it)[key] : nullptr;
}
std::map<std::string, json> gShapeKeys;
std::set<std::pair<std::string, std::string>> gShapeDirty;  // (node, param)
// A drag rewrites the keys every frame from where they started: the keys as they were then (base),
// what was last written, and each written key's frame in base (so the values stay base frames)
struct ShapeKeysBase {
    json base, written;
    std::map<double, double> from;
};
std::map<std::string, ShapeKeysBase> gShapeBase;
const json* shapeKeysCurve(const Comp& c, const CurveRef& r, bool dirty) {
    int i;
    std::string key;
    if (!shapeRef(r, i, key) || key != "points") return nullptr;
    json* it = shapeItem(c, r.node, i);
    if (!it) return nullptr;
    const std::string id = r.node + "|" + r.param;
    json& slot = gShapeKeys[id];
    // Once a UI frame is enough: the Dope Sheet asks for every key of every row, and the points'
    // keys can hold every point of every key - copying and comparing them each time made playback
    // crawl with a roto's keys on screen (#46).
    static std::map<std::string, int> builtOn;
    const int uiFrame = ImGui::GetFrameCount();
    if (!dirty) {
        auto bf = builtOn.find(id);
        if (bf != builtOn.end() && bf->second == uiFrame) return &slot;
        builtOn[id] = uiFrame;
    }
    static const json kNoKeys = json::array();
    const json& anim = it->contains("anim") ? (*it)["anim"] : kNoKeys;
    ShapeKeysBase& b = gShapeBase[id];
    if (anim != b.written) {  // changed elsewhere (or new): these keys are the base
        b.base = anim;
        b.written = anim;
        b.from.clear();
    }
    json cv = {{"keys", json::array()}, {"interp", "constant"}};
    for (double f : roto::keyFrames(*it)) {
        auto m = b.from.find(f);
        cv["keys"].push_back({f, m != b.from.end() ? m->second : f});
    }
    if (!dirty || !gShapeDirty.count({r.node, r.param})) slot = cv;
    if (dirty) gShapeDirty.insert({r.node, r.param});
    return &slot;
}
void writeBackShapeKeys(Comp& c) {
    for (auto& [node, param] : gShapeDirty) {
        CurveRef r{node, param, -1};
        int i;
        std::string key;
        if (!shapeRef(r, i, key)) continue;
        json* it = shapeItem(c, node, i);
        if (!it || !it->contains("anim") || !(*it)["anim"].is_array()) continue;
        ShapeKeysBase& b = gShapeBase[node + "|" + param];
        const json old = b.base.is_array() && !b.base.empty() ? b.base : (*it)["anim"];
        json out = json::array();
        std::map<double, double> from;
        for (auto& k : gShapeKeys[node + "|" + param]["keys"]) {
            const double f = k[0].get<double>(), src = k[1].get<double>();
            for (auto& o : old)
                if (o.is_array() && o.size() >= 2 && std::fabs(o[0].get<double>() - src) < 1e-6) {
                    json e = o;
                    e[0] = f;
                    out.push_back(e);
                    from[f] = src;
                    break;
                }
        }
        std::stable_sort(out.begin(), out.end(), [](const json& a, const json& b) { return a[0].get<double>() < b[0].get<double>(); });
        for (size_t j = 1; j < out.size();)  // (two keys on one frame: the later one)
            if (std::fabs(out[j][0].get<double>() - out[j - 1][0].get<double>()) < 1e-6) out.erase(out.begin() + (long)j - 1);
            else ++j;
        b.from = from;
        b.written = out.empty() ? json() : out;
        if (out.empty()) {  // every key deleted: the shape stays where it was on its first key
            if (!old.empty() && old[0].is_array() && old[0].size() >= 2) (*it)["points"] = old[0][1];
            it->erase("anim");
        } else {
            (*it)["anim"] = out;
        }
    }
    gShapeDirty.clear();
}

// An AITracker point's curves: param "aipt:<i>:x" / "y" / "vis" / "rotate" / "scale" is the animated value
// in the point itself (nodes/ai_tracker/AITrackerNode.h), edited in place like any knob's curve.
bool aiPointRef(const CurveRef& r, int& index, std::string& key) {
    if (r.param.rfind("aipt:", 0) != 0) return false;
    const size_t c2 = r.param.find(':', 5);
    if (c2 == std::string::npos) return false;
    index = std::atoi(r.param.c_str() + 5);
    key = r.param.substr(c2 + 1);
    return key == "x" || key == "y" || key == "vis" || key == "rotate" || key == "scale";
}
json* aiPointValue(const Comp& c, const CurveRef& r) {
    int i;
    std::string key;
    if (!aiPointRef(r, i, key)) return nullptr;
    Node* n = c.find(r.node);
    if (!n || !n->params.data.contains("points") || !n->params.data["points"].is_array() || i < 0 ||
        i >= (int)n->params.data["points"].size())
        return nullptr;
    json& p = n->params.data["points"][i];
    if (!p.is_object() || !p.contains(key) || !params::isAnimated(p[key])) return nullptr;
    return &p[key];
}

const json* curveJson(const Comp& c, const CurveRef& r) {
    if (r.param.rfind("aipt:", 0) == 0) return aiPointValue(c, r);
    if (r.param.rfind("track:", 0) == 0) return trackCurve(c, r, false);
    if (r.param.rfind("shape:", 0) == 0) {
        if (const json* k = shapeKeysCurve(c, r, false)) return k;
        const json* v = shapeValue(c, r);
        const json* cv = !v ? nullptr : r.comp < 0 ? v : (v->is_array() && r.comp < (int)v->size() ? &(*v)[r.comp] : nullptr);
        return cv && params::isAnimated(*cv) ? cv : nullptr;
    }
    Node* n = c.find(r.node);
    if (!n || !n->params.data.contains(r.param)) return nullptr;
    const json& v = n->params.data[r.param];
    const json* cv = r.comp < 0 ? &v : (v.is_array() && r.comp < (int)v.size() ? &v[r.comp] : nullptr);
    return cv && params::isAnimated(*cv) ? cv : nullptr;
}

// A curve whose keys all hold the same value and that has no noise on it (nothing animates)
bool flatCurve(const Comp& c, const CurveRef& r) {
    const json* cv = curveJson(c, r);
    if (!cv || !cv->is_object() || !cv->contains("keys") || !(*cv)["keys"].is_array()) return false;
    if (auto n = cv->find("noise"); n != cv->end() && n->is_object() && n->value("amount", 0.0) != 0) return false;
    const json& keys = (*cv)["keys"];
    for (size_t i = 1; i < keys.size(); ++i)
        if (keys[i][1] != keys[0][1]) return false;
    return true;
}

json* curveJsonMut(Comp& c, const CurveRef& r) {
    if (r.param.rfind("aipt:", 0) == 0) return aiPointValue(c, r);
    if (r.param.rfind("track:", 0) == 0) return const_cast<json*>(trackCurve(c, r, true));
    if (r.param.rfind("shape:", 0) == 0) {
        if (const json* k = shapeKeysCurve(c, r, true)) return const_cast<json*>(k);
        json* v = shapeValue(c, r);
        json* cv = !v ? nullptr : r.comp < 0 ? v : (v->is_array() && r.comp < (int)v->size() ? &(*v)[r.comp] : nullptr);
        return cv && params::isAnimated(*cv) ? cv : nullptr;
    }
    Node* n = c.find(r.node);
    if (!n || !n->params.data.contains(r.param)) return nullptr;
    json& v = n->params.data[r.param];
    json* cv = r.comp < 0 ? &v : (v.is_array() && r.comp < (int)v.size() ? &v[r.comp] : nullptr);
    return cv && params::isAnimated(*cv) ? cv : nullptr;
}

std::vector<std::string> shownNodes(App& app) {
    std::vector<std::string> v;
    std::set<std::string> seen;
    for (auto& p : app.panels)
        if (app.node(p) && seen.insert(p).second) v.push_back(p);
    for (auto& s : app.selection)
        if (app.node(s) && seen.insert(s).second) v.push_back(s);
    return v;
}

// params that are internal data, not knobs
bool internalParam(const std::string& k) {
    return k == "ml" || k == "tracks" || k == "solve" || k == "shapes" || k == "scene" || k == "keys" || k == "ui";
}

std::map<std::string, std::string> gShapeLabels;  // "node|param" -> "<item name> <key>"
// what a curve's param is called on screen
std::string paramLabel(const std::string& node, const std::string& param) {
    auto it = gShapeLabels.find(node + "|" + param);
    return it != gShapeLabels.end() ? it->second : param;
}

std::vector<CurveRef> curvesOf(App& app, const std::string& node) {
    std::vector<CurveRef> v;
    Node* n = app.node(node);
    if (!n) return v;
    if (n->type == "Tracker" && n->params.has("tracks") && n->params.data["tracks"].is_array())
        for (int i = 0; i < (int)n->params.data["tracks"].size(); ++i)
            if (!track::keysOf(n->params.data["tracks"][i]).empty()) {
                v.push_back({node, "track:" + std::to_string(i) + ":x", -1});
                v.push_back({node, "track:" + std::to_string(i) + ":y", -1});
            }
    // an AITracker's points: x, y, visibility (and Track Scale's rotate / scale), under the point's name
    if (n->type == aitrack::kType)
        for (int i = 0; i < (int)aitrack::pointsOf(n->params.data).size(); ++i) {
            const json& p = n->params.data["points"][i];
            if (!p.is_object()) continue;
            const std::string nm = p.value("name", std::string("point ") + std::to_string(i + 1));
            for (const char* k : {"x", "y", "vis", "rotate", "scale"})
                if (p.contains(k) && params::isAnimated(p[k])) {
                    const std::string param = "aipt:" + std::to_string(i) + ":" + k;
                    v.push_back({node, param, -1});
                    gShapeLabels[node + "|" + param] = nm + " " + aitrack::curveLabel(k);
                }
        }
    // a roto's shapes, strokes and layers: their shape keys and animated values, under their names
    if (n->params.data.contains("shapes") && n->params.data["shapes"].is_array()) {
        const json& items = n->params.data["shapes"];
        for (int i = 0; i < (int)items.size(); ++i) {
            const json& it = items[i];
            if (!it.is_object()) continue;
            const std::string nm = it.value("name", std::string("shape ") + std::to_string(i + 1));
            const std::string pre = "shape:" + std::to_string(i) + ":";
            auto add = [&](const std::string& key, const json& val, const std::string& label) {
                if (params::isAnimated(val)) {
                    v.push_back({node, pre + key, -1});
                    gShapeLabels[node + "|" + pre + key] = label;
                } else if (val.is_array())
                    for (int c = 0; c < (int)val.size() && c < 4; ++c)
                        if (params::isAnimated(val[c])) {
                            v.push_back({node, pre + key, c});
                            gShapeLabels[node + "|" + pre + key] = label;
                        }
            };
            if (it.contains("anim") && it["anim"].is_array() && !it["anim"].empty()) {
                v.push_back({node, pre + "points", -1});
                gShapeLabels[node + "|" + pre + "points"] = nm + " shape";
            }
            for (auto& [k, val] : it.items())
                if (k != "anim" && k != "points" && k != "transform" && k != "name") add(k, val, nm + " " + k);
            if (it.contains("transform") && it["transform"].is_object())
                for (auto& [k, val] : it["transform"].items()) add("transform/" + k, val, nm + " " + k);
        }
    }
    for (auto& [k, val] : n->params.data.items()) {
        if (internalParam(k)) continue;
        if (params::isAnimated(val)) v.push_back({node, k, -1});
        else if (val.is_array())
            for (int i = 0; i < (int)val.size() && i < 16; ++i)
                if (params::isAnimated(val[i])) v.push_back({node, k, i});
    }
    return v;
}

std::string curveName(const CurveRef& r) {
    int ti, ta;
    if (trackCurveRef(r, ti, ta)) return std::string(ta ? "track_y" : "track_x") + " " + std::to_string(ti + 1);
    static const char* xyzw[] = {"x", "y", "z", "w"};
    std::string s = paramLabel(r.node, r.param);
    if (r.comp >= 0) s += std::string(".") + (r.comp < 4 ? xyzw[r.comp] : std::to_string(r.comp).c_str());
    return s;
}

ImU32 curveColor(const CurveRef& r, int idx) {
    int ti, ta;
    if (trackCurveRef(r, ti, ta)) return ta ? IM_COL32(110, 220, 100, 255) : IM_COL32(235, 90, 80, 255);
    std::string aik;
    if (aiPointRef(r, ti, aik))
        return aik == "x"        ? IM_COL32(235, 90, 80, 255)
               : aik == "y"      ? IM_COL32(110, 220, 100, 255)
               : aik == "rotate" ? IM_COL32(120, 170, 255, 255)
               : aik == "scale"  ? IM_COL32(200, 130, 240, 255)
                                 : IM_COL32(230, 200, 90, 255);
    if (r.comp == 0) return IM_COL32(235, 90, 80, 255);
    if (r.comp == 1) return IM_COL32(110, 220, 100, 255);
    if (r.comp == 2) return IM_COL32(100, 150, 255, 255);
    static const ImU32 pal[] = {IM_COL32(230, 200, 90, 255), IM_COL32(200, 130, 230, 255), IM_COL32(90, 210, 210, 255),
                                IM_COL32(240, 150, 90, 255)};
    return pal[idx % 4];
}

int keyIndex(const json& cv, double frame) {
    const json& keys = cv["keys"];
    for (size_t i = 0; i < keys.size(); ++i)
        if (std::fabs(keys[i][0].get<double>() - frame) < 1e-6) return (int)i;
    return -1;
}

void sortKeys(json& cv) {
    auto& keys = cv["keys"];
    std::vector<json> v(keys.begin(), keys.end());
    std::stable_sort(v.begin(), v.end(), [](const json& a, const json& b) { return a[0].get<double>() < b[0].get<double>(); });
    // two keys on one frame: keep the later (moved) one
    std::vector<json> u;
    for (auto& k : v) {
        if (!u.empty() && std::fabs(u.back()[0].get<double>() - k[0].get<double>()) < 1e-6) u.back() = k;
        else u.push_back(k);
    }
    keys = u;
}

json& keyOptsMut(json& key) {
    if (key.size() < 3 || !key[2].is_object()) {
        while (key.size() < 2) key.push_back(0);
        if (key.size() < 3) key.push_back(json::object());
        else key[2] = json::object();
    }
    return key[2];
}

// nice tick spacing for a range spanning `pixels`
double niceStep(double range, double pixels, double minPx) {
    double raw = range * minPx / std::max(1.0, pixels);
    double p = std::pow(10.0, std::floor(std::log10(std::max(raw, 1e-12))));
    for (double m : {1.0, 2.0, 5.0, 10.0})
        if (p * m >= raw) return p * m;
    return p * 10;
}

void edit(App& app, std::function<void(Comp&)> fn) {
    app.edit([fn](Comp& c) {
        fn(c);
        writeBackTrackCurves(c);
        writeBackShapeKeys(c);
        for (auto& n : c.nodes) n->paramsChanged();
    });
}

// ------------------------------------------------------------------ copied keys (#270)
// The keys copied in the Curve Editor or the Dope Sheet (one clipboard for both), by curve. They're
// pasted onto the curves they came from with the earliest one at the playhead: as they were, or
// relative - each curve's keys moved up or down to start from the value it has there.
struct KeyClip {
    struct Part {
        CurveRef curve;
        json shape;              // the curve without its keys (its interpolation ...), for one that lost them all
        std::vector<json> keys;  // whole: interpolation and tangents too (a shape's keys: with their points)
    };
    std::vector<Part> parts;
    double first = 0;
    size_t count = 0;
};
KeyClip gKeyClip;

bool shapeKeysRef(const CurveRef& r) {
    int i;
    std::string key;
    return shapeRef(r, i, key) && key == "points";
}

void copyKeys(App& app, const std::set<KeySel>& sel) {
    KeyClip clip;
    std::map<CurveRef, std::set<double>> by;
    for (auto& k : sel) by[k.curve].insert(k.frame);
    for (auto& [cr, frames] : by) {
        const json* cv = curveJson(*app.comp, cr);
        if (!cv) continue;
        KeyClip::Part p{cr, *cv, {}};
        p.shape["keys"] = json::array();
        const json* keys = &(*cv)["keys"];
        if (shapeKeysRef(cr)) {
            int i;
            std::string key;
            shapeRef(cr, i, key);
            const json* it = shapeItem(*app.comp, cr.node, i);
            if (!it || !it->contains("anim")) continue;
            keys = &(*it)["anim"];
        }
        for (auto& k : *keys) {
            if (!k.is_array() || k.size() < 2 || !k[0].is_number()) continue;
            const double f = k[0].get<double>();
            if (std::none_of(frames.begin(), frames.end(), [&](double s) { return std::fabs(s - f) < 1e-6; })) continue;
            clip.first = clip.count ? std::min(clip.first, f) : f;
            p.keys.push_back(k);
            ++clip.count;
        }
        if (!p.keys.empty()) clip.parts.push_back(std::move(p));
    }
    if (!clip.count) return;
    gKeyClip = std::move(clip);
    app.message("copied " + std::to_string(gKeyClip.count) + (gKeyClip.count == 1 ? " key" : " keys"));
}

// The plain number a curve has become since its keys were copied (they were all deleted), or null.
json* plainValue(const Comp& c, const CurveRef& r) {
    json* v = nullptr;
    if (r.param.rfind("track:", 0) == 0 || r.param.rfind("aipt:", 0) == 0) return nullptr;
    if (r.param.rfind("shape:", 0) == 0) v = shapeValue(c, r);
    else if (Node* n = c.find(r.node); n && n->params.data.contains(r.param)) v = &n->params.data[r.param];
    if (v && r.comp >= 0) v = v->is_array() && r.comp < (int)v->size() ? &(*v)[r.comp] : nullptr;
    return v && v->is_number() ? v : nullptr;
}

// Why a copied curve's keys can't go back onto it ("" when they can).
std::string pasteProblem(const Comp& c, const KeyClip::Part& p) {
    if (!c.find(p.curve.node)) return p.curve.node + " is gone";
    if (shapeKeysRef(p.curve)) {
        int i;
        std::string key;
        shapeRef(p.curve, i, key);
        const json* it = shapeItem(c, p.curve.node, i);
        if (!it) return "the shape is gone";
        const json* now = it->contains("anim") && (*it)["anim"].is_array() && !(*it)["anim"].empty() ? &(*it)["anim"][0][1]
                          : it->contains("points")                                                   ? &(*it)["points"]
                                                                                                     : nullptr;
        if (!now || now->size() != p.keys[0][1].size()) return "the shape's points have changed";
        return "";
    }
    return curveJson(c, p.curve) || plainValue(c, p.curve) ? "" : curveName(p.curve) + " has no curve any more";
}

// Pastes the copied keys at the playhead and selects them (in `sel`).
void pasteKeys(App& app, std::set<KeySel>& sel, bool relative) {
    if (!gKeyClip.count) return;
    KeyClip clip = gKeyClip;
    std::string why;
    clip.parts.erase(std::remove_if(clip.parts.begin(), clip.parts.end(), [&](const KeyClip::Part& p) {
                         const std::string w = pasteProblem(*app.comp, p);
                         if (!w.empty()) why = w;
                         return !w.empty();
                     }), clip.parts.end());
    if (!why.empty()) app.message((clip.parts.empty() ? "paste keys: " : "some keys weren't pasted: ") + why);
    if (clip.parts.empty()) return;
    const double by = app.frame - clip.first;
    sel.clear();
    for (auto& p : clip.parts)
        for (auto& k : p.keys) sel.insert({p.curve, k[0].get<double>() + by});
    app.checkpoint();
    edit(app, [clip, by, relative](Comp& c) {
        for (auto& p : clip.parts) {
            if (shapeKeysRef(p.curve)) {  // the points themselves (they have no value to be relative to)
                int i;
                std::string key;
                shapeRef(p.curve, i, key);
                json* it = shapeItem(c, p.curve.node, i);
                if (!it) continue;
                json cv = {{"keys", it->contains("anim") && (*it)["anim"].is_array() ? (*it)["anim"] : json::array()}};
                for (json k : p.keys) {
                    k[0] = k[0].get<double>() + by;
                    cv["keys"].push_back(k);
                }
                sortKeys(cv);
                (*it)["anim"] = cv["keys"];
                continue;
            }
            json* cv = curveJsonMut(c, p.curve);
            double lift = 0;
            if (!cv) {  // its keys were all deleted: a curve again
                cv = plainValue(c, p.curve);
                if (!cv) continue;
                if (relative) lift = cv->get<double>() - p.keys[0][1].get<double>();
                *cv = p.shape;
            } else if (relative) {
                json clean = *cv;
                clean.erase("noise");  // (it's added on top of the keys)
                lift = params::evalCurve(clean, p.keys[0][0].get<double>() + by) - p.keys[0][1].get<double>();
            }
            json nv = *cv;
            for (json k : p.keys) {
                k[0] = k[0].get<double>() + by;
                k[1] = k[1].get<double>() + lift;
                nv["keys"].push_back(k);
            }
            sortKeys(nv);  // (a pasted key takes the place of one on its frame)
            *cv = nv;
            writeBackTrackCurves(c);  // (a track's y is built from the track as its x left it)
        }
    });
}

// The keys both panels share, over them: Ctrl+C, Ctrl+V, Ctrl+Shift+V by default.
void clipboardKeys(App& app, std::set<KeySel>& sel) {
    if (keymap::act("keys.copy")) copyKeys(app, sel);
    else if (keymap::act("keys.paste")) pasteKeys(app, sel, false);
    else if (keymap::act("keys.paste_relative")) pasteKeys(app, sel, true);
}
void clipboardMenu(App& app, std::set<KeySel>& sel) {
    if (ImGui::MenuItem("copy keys", keymap::label("keys.copy"), false, !sel.empty())) copyKeys(app, sel);
    const bool have = gKeyClip.count > 0;
    if (ImGui::MenuItem("paste keys at the playhead", keymap::label("keys.paste"), false, have)) pasteKeys(app, sel, false);
    if (ImGui::MenuItem("paste keys relative", keymap::label("keys.paste_relative"), false, have)) pasteKeys(app, sel, true);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("The copied keys continue from the value each curve has at the playhead");
}

}  // namespace

// =================================================================== Curve Editor
void drawCurveEditor(App& app, UiState& ui) {
    CurveEditorState& st = ui.curves;
    if (ImGuiWindow* g = ImGui::FindWindowByName("Node Graph"))
        if (g->DockId) ImGui::SetNextWindowDockID(g->DockId, ImGuiCond_FirstUseEver);
    if (!ImGui::Begin(ui.win("Curve Editor").c_str(), nullptr, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
        ImGui::End();
        return;
    }
    ui.noteHover("Curve Editor");
    if (!app.comp) {
        ImGui::End();
        return;
    }
    Comp& comp = *app.comp;

    // ---- the curves
    std::vector<std::pair<std::string, std::vector<CurveRef>>> groups;
    std::vector<CurveRef> all;
    for (auto& n : shownNodes(app)) {
        auto cs = curvesOf(app, n);
        cs.erase(std::remove_if(cs.begin(), cs.end(), [](const CurveRef& c) {  // (shape keys: Dope Sheet only, they have no value)
                     return c.param.rfind("shape:", 0) == 0 && c.param.size() > 7 && c.param.compare(c.param.size() - 7, 7, ":points") == 0;
                 }), cs.end());
        if (cs.empty()) continue;
        groups.push_back({n, cs});
        all.insert(all.end(), cs.begin(), cs.end());
    }
    // drop selections of keys that no longer exist
    for (auto it = st.sel.begin(); it != st.sel.end();) {
        const json* cv = curveJson(comp, it->curve);
        if (!cv || keyIndex(*cv, it->frame) < 0) it = st.sel.erase(it);
        else ++it;
    }

    // ---- left: the list
    const float listW = 190;
    ImGui::BeginChild("##curves", ImVec2(listW, 0), ImGuiChildFlags_Borders);
    if (groups.empty()) {
        ImGui::PushTextWrapPos(0);
        ImGui::TextDisabled("Open a node's properties (or select it) to see its animation here. Set keys with the key "
                            "buttons next to the knobs.");
        ImGui::PopTextWrapPos();
    }
    int ci = 0;
    std::map<CurveRef, ImU32> colors;
    for (auto& [node, cs] : groups) {
        ImGui::TextUnformatted(node.c_str());
        for (auto& c : cs) {
            ImU32 col = curveColor(c, ci++);
            colors[c] = col;
            bool vis = !st.hidden.count(c);
            ImGui::PushID((c.node + "/" + curveName(c)).c_str());
            ImGui::Indent(8);
            ImGui::PushStyleColor(ImGuiCol_CheckMark, col);
            if (ImGui::Checkbox(curveName(c).c_str(), &vis)) {
                if (vis) st.hidden.erase(c);
                else st.hidden.insert(c);
            }
            ImGui::PopStyleColor();
            ImGui::Unindent(8);
            ImGui::PopID();
        }
    }
    ImGui::EndChild();
    ImGui::SameLine();

    // ---- right: the graph
    ImGui::BeginChild("##graph", ImVec2(0, 0), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    // toolbar
    ImGui::Checkbox("snap frames", &st.snap);
    ImGui::SameLine();
    ImGui::Checkbox("hide flat", &st.hideFlat);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Hide curves whose keys all have the same value");
    ImGui::SameLine();
    if (ImGui::SmallButton("frame all (F)")) st.fitPending = true;
    ImGui::SameLine();
    ImGui::TextDisabled("%zu key%s selected", st.sel.size(), st.sel.size() == 1 ? "" : "s");
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    ImVec2 sz = ImGui::GetContentRegionAvail();
    sz.x = std::max(sz.x, 50.0f);
    sz.y = std::max(sz.y, 50.0f);
    ImVec2 p1(p0.x + sz.x, p0.y + sz.y);
    ImGui::InvisibleButton("##canvas", sz, ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonMiddle |
                                               ImGuiButtonFlags_MouseButtonRight);
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float rulerH = 18;

    // fit
    auto visibleCurves = [&] {
        std::vector<CurveRef> v;
        for (auto& c : all)
            if (!st.hidden.count(c) && !(st.hideFlat && flatCurve(comp, c))) v.push_back(c);
        return v;
    };
    {
        static std::string lastSig;
        std::string sig;
        for (auto& c : all) sig += c.node + "/" + curveName(c) + ";";
        if (sig != lastSig) {
            lastSig = sig;
            st.fitPending = true;
        }
    }
    if ((st.fitPending || (hovered && ImGui::IsKeyPressed(ImGuiKey_F) && !ImGui::GetIO().WantTextInput))) {
        const bool pressedF = !st.fitPending;
        st.fitPending = false;
        double fa = 1e300, fb = -1e300, va = 1e300, vb = -1e300;
        bool onlySel = !st.sel.empty() && pressedF;
        for (auto& c : visibleCurves()) {
            const json* cv = curveJson(comp, c);
            if (!cv) continue;
            for (auto& k : (*cv)["keys"]) {
                double f = k[0].get<double>(), v = k[1].get<double>();
                if (onlySel && !st.sel.count({c, f})) continue;
                fa = std::min(fa, f);
                fb = std::max(fb, f);
                va = std::min(va, v);
                vb = std::max(vb, v);
            }
            // the curve between keys can overshoot
            if (!onlySel && !(*cv)["keys"].empty())
                for (int i = 0; i <= 100; ++i) {
                    double f = fa + (fb - fa) * i / 100.0, v = params::evalCurve(*cv, f);
                    va = std::min(va, v);
                    vb = std::max(vb, v);
                }
        }
        if (fa > fb) {
            fa = comp.firstFrame;
            fb = comp.lastFrame;
            va = 0;
            vb = 1;
        }
        if (fb - fa < 1) {
            fa -= 5;
            fb += 5;
        }
        if (vb - va < 1e-6) {
            va -= 0.5;
            vb += 0.5;
        }
        double fm = (fb - fa) * 0.06, vm = (vb - va) * 0.12;
        st.f0 = fa - fm;
        st.f1 = fb + fm;
        st.v0 = va - vm;
        st.v1 = vb + vm;
    }
    auto X = [&](double f) { return (float)(p0.x + (f - st.f0) / (st.f1 - st.f0) * sz.x); };
    auto Y = [&](double v) { return (float)(p1.y - (v - st.v0) / (st.v1 - st.v0) * (sz.y - rulerH)); };
    auto F = [&](float x) { return st.f0 + (x - p0.x) / sz.x * (st.f1 - st.f0); };
    auto V = [&](float y) { return st.v0 + (p1.y - y) / (sz.y - rulerH) * (st.v1 - st.v0); };

    dl->PushClipRect(p0, p1, true);
    dl->AddRectFilled(p0, p1, IM_COL32(32, 32, 32, 255));
    dl->AddRectFilled(p0, ImVec2(p1.x, p0.y + rulerH), IM_COL32(40, 40, 40, 255));
    // grid
    double fs = niceStep(st.f1 - st.f0, sz.x, 70), vs = niceStep(st.v1 - st.v0, sz.y, 40);
    for (double f = std::ceil(st.f0 / fs) * fs; f <= st.f1; f += fs) {
        dl->AddLine(ImVec2(X(f), p0.y + rulerH), ImVec2(X(f), p1.y), IM_COL32(48, 48, 48, 255));
        char b[32];
        std::snprintf(b, sizeof(b), "%g", f);
        dl->AddText(ImVec2(X(f) + 3, p0.y + 2), IM_COL32(140, 140, 140, 255), b);
    }
    for (double v = std::ceil(st.v0 / vs) * vs; v <= st.v1; v += vs) {
        dl->AddLine(ImVec2(p0.x, Y(v)), ImVec2(p1.x, Y(v)), std::fabs(v) < vs * 1e-6 ? IM_COL32(70, 70, 70, 255) : IM_COL32(48, 48, 48, 255));
        char b[32];
        std::snprintf(b, sizeof(b), "%g", std::fabs(v) < vs * 1e-6 ? 0.0 : v);
        dl->AddText(ImVec2(p0.x + 3, Y(v) - 14), IM_COL32(120, 120, 120, 255), b);
    }
    // ruler (click / drag to change frame)
    dl->AddLine(ImVec2(X(app.frame), p0.y), ImVec2(X(app.frame), p1.y), IM_COL32(230, 160, 40, 200));

    // curves and keys
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    struct Hit {
        KeySel key;
        int handle = -1;  // -1 key, 0 in, 1 out
        float d = 1e9;
    } hit;
    // A Bezier handle (#139): along the tangent, as long as the key's weight on that side (frames),
    // else a third of the way to the neighbouring key - where the curve really is pulled
    auto handlePos = [&](const json& cv, size_t i, int side, ImVec2 kp) {
        const json& keys = cv["keys"];
        const double slope = params::keySlope(cv, i, side), kf = keys[i][0].get<double>(), kv = keys[i][1].get<double>();
        const size_t j = side ? i + 1 : i - 1;
        const double span = std::fabs(keys[j][0].get<double>() - kf);
        double w = params::keyWeight(keys, i, side);
        w = w >= 0 ? std::min(w, span) : span / 3;
        const double f = kf + (side ? w : -w), v = kv + slope * (f - kf);
        return ImVec2(X(f), Y(v));
    };
    for (auto& c : visibleCurves()) {
        const json* cvp = curveJson(comp, c);
        if (!cvp) continue;
        const json& cv = *cvp;
        ImU32 col = colors.count(c) ? colors[c] : IM_COL32_WHITE;
        // the curve
        // Sampled every 2 px, which is hundreds of evaluations a curve: kept while the curves and the
        // view stay as they are, so playing with the editor open doesn't redo them every frame (#166).
        // (A refresh twice a second catches a change made outside the edit queue, a script's.)
        struct Poly {
            uint64_t rev = 0;
            const void* comp = nullptr;
            double f0 = 0, f1 = 0, v0 = 0, v1 = 0, t = 0;
            ImVec2 a, b;
            std::vector<ImVec2> pts;
        };
        static std::map<CurveRef, Poly> polys;
        if (polys.size() > 512) polys.clear();  // (curves long gone)
        Poly& pc = polys[c];
        const double now = ImGui::GetTime();
        if (pc.rev != app.compRevision() || pc.comp != &comp || pc.f0 != st.f0 || pc.f1 != st.f1 || pc.v0 != st.v0 ||
            pc.v1 != st.v1 || pc.a.x != p0.x || pc.a.y != p0.y || pc.b.x != p1.x || pc.b.y != p1.y || now - pc.t > 0.5 ||
            pc.pts.empty()) {
            pc.pts.clear();
            for (float x = p0.x; x <= p1.x; x += 2) pc.pts.push_back(ImVec2(x, Y(params::evalCurve(cv, F(x)))));
            pc.rev = app.compRevision(), pc.comp = &comp, pc.t = now;
            pc.f0 = st.f0, pc.f1 = st.f1, pc.v0 = st.v0, pc.v1 = st.v1, pc.a = p0, pc.b = p1;
        }
        const std::vector<ImVec2>& pts = pc.pts;
        dl->AddPolyline(pts.data(), (int)pts.size(), (col & 0x00FFFFFF) | 0xC0000000, 0, 1.5f);
        const json& keys = cv["keys"];
        // repeats before the first key / after the last (loop, ping-pong, relative): a numbered tick where
        // each one starts, and a bar where a counted repeat ends and the curve holds (#166)
        if (keys.is_array() && keys.size() >= 2) {
            const double ka = keys[0][0].get<double>(), kb = keys[keys.size() - 1][0].get<double>(), P = kb - ka;
            for (int side = 0; side < 2 && P > 1e-9; ++side) {
                const std::string mode = cv.value(side ? "post" : "pre", std::string("constant"));
                if (mode != "loop" && mode != "pingpong" && mode != "relative") continue;
                const int cnt = cv.value(side ? "post_count" : "pre_count", 0);
                const int most = cnt > 0 ? cnt : 200;
                for (int r = 1; r <= most; ++r) {
                    const double f = side ? kb + r * P : ka - r * P;  // where repeat r ends (and r + 1 starts)
                    const double fs = side ? kb + (r - 1) * P : ka - (r - 1) * P;  // where repeat r starts
                    if ((side && fs > st.f1) || (!side && fs < st.f0)) break;
                    const float xs = X(fs);
                    const double vs = params::evalCurve(cv, fs);
                    dl->AddLine(ImVec2(xs, Y(vs) - 6), ImVec2(xs, Y(vs) + 6), (col & 0x00FFFFFF) | 0x90000000, 1.0f);
                    char lb[16];
                    std::snprintf(lb, sizeof lb, "%d", r);
                    dl->AddText(ImVec2(xs + 3, Y(vs) - 18), (col & 0x00FFFFFF) | 0xA0000000, lb);
                    if (cnt > 0 && r == cnt) {
                        const float xe = X(f);
                        dl->AddLine(ImVec2(xe, p0.y + rulerH), ImVec2(xe, p1.y), (col & 0x00FFFFFF) | 0x50000000, 1.0f);
                    }
                }
            }
        }
        for (size_t i = 0; i < keys.size(); ++i) {
            double f = keys[i][0].get<double>(), v = keys[i][1].get<double>();
            ImVec2 kp(X(f), Y(v));
            KeySel ks{c, f};
            bool sel = st.sel.count(ks) > 0;
            if (sel) {
                std::string in = i > 0 ? params::keyInterp(cv, i - 1) : "", out = params::keyInterp(cv, i);
                for (int side : {0, 1}) {
                    std::string ip = side ? out : in;
                    if (ip.empty() || ip == "linear" || ip == "constant") continue;
                    if ((side == 0 && i == 0) || (side == 1 && i + 1 == keys.size())) continue;
                    ImVec2 hp = handlePos(cv, i, side, kp);
                    dl->AddLine(kp, hp, IM_COL32(200, 200, 200, 180));
                    dl->AddCircleFilled(hp, 3.5f, IM_COL32(230, 230, 230, 255));
                    float d = std::hypot(mouse.x - hp.x, mouse.y - hp.y);
                    if (d < 7 && d < hit.d) hit = {ks, side, d};
                }
            }
            dl->AddRectFilled(ImVec2(kp.x - 3.5f, kp.y - 3.5f), ImVec2(kp.x + 3.5f, kp.y + 3.5f),
                              sel ? IM_COL32(255, 230, 120, 255) : col);
            if (sel) dl->AddRect(ImVec2(kp.x - 4.5f, kp.y - 4.5f), ImVec2(kp.x + 4.5f, kp.y + 4.5f), IM_COL32(0, 0, 0, 255));
            float d = std::hypot(mouse.x - kp.x, mouse.y - kp.y);
            if (d < 7 && d < hit.d - 0.5f) hit = {ks, -1, d};
        }
    }

    // ---- the transform box (#166): around two or more selected keys, with handles on its edges and
    // corners. Drag one to scale the keys' timing and / or values live, about the opposite side
    // (Alt: about the box's centre; Shift: both ways at once, keeping the shape).
    double bf0 = 1e300, bf1 = -1e300, bv0 = 1e300, bv1 = -1e300;
    int boxKeys = 0;
    if (st.showBox && st.sel.size() >= 2)
        for (auto& k : st.sel)
            if (const json* cv = curveJson(comp, k.curve)) {
                const int i = keyIndex(*cv, k.frame);
                if (i < 0) continue;
                const double v = (*cv)["keys"][i][1].get<double>();
                bf0 = std::min(bf0, k.frame), bf1 = std::max(bf1, k.frame), bv0 = std::min(bv0, v), bv1 = std::max(bv1, v);
                ++boxKeys;
            }
    int boxHit = -1;
    ImVec2 boxA, boxB;  // screen corners (top left, bottom right), padded off the keys
    const float boxPad = 9;
    const bool boxTime = boxKeys >= 2 && bf1 - bf0 > 1e-9, boxVal = boxKeys >= 2 && bv1 - bv0 > 1e-12;
    if ((boxTime || boxVal) && st.drag != 3) {
        boxA = ImVec2(X(bf0) - boxPad, Y(bv1) - boxPad);
        boxB = ImVec2(X(bf1) + boxPad, Y(bv0) + boxPad);
        const ImU32 bc = IM_COL32(120, 200, 255, 150);
        dl->AddRect(boxA, boxB, bc, 0, 0, 1.0f);
        const ImVec2 mid((boxA.x + boxB.x) * 0.5f, (boxA.y + boxB.y) * 0.5f);
        const ImVec2 hp[8] = {{boxA.x, mid.y}, {boxB.x, mid.y}, {mid.x, boxB.y}, {mid.x, boxA.y},
                              {boxA.x, boxB.y}, {boxB.x, boxB.y}, {boxA.x, boxA.y}, {boxB.x, boxA.y}};
        float bd = 8;
        for (int h = 0; h < 8; ++h) {
            const bool movesT = h == 0 || h == 1 || h >= 4, movesV = h == 2 || h == 3 || h >= 4;
            if ((movesT && !boxTime) || (movesV && !boxVal)) continue;
            const bool on = st.drag == 7 && st.boxHandle == h;
            dl->AddRectFilled(ImVec2(hp[h].x - 3.5f, hp[h].y - 3.5f), ImVec2(hp[h].x + 3.5f, hp[h].y + 3.5f),
                              on ? IM_COL32(255, 230, 120, 255) : IM_COL32(120, 200, 255, 230));
            const float d = std::hypot(mouse.x - hp[h].x, mouse.y - hp[h].y);
            if (d < bd) bd = d, boxHit = h;
        }
        if (boxHit >= 0 && st.drag == 0 && hovered) {
            ImGui::SetMouseCursor(boxHit <= 1 ? ImGuiMouseCursor_ResizeEW : boxHit <= 3 ? ImGuiMouseCursor_ResizeNS
                                  : (boxHit == 4 || boxHit == 7) ? ImGuiMouseCursor_ResizeNESW : ImGuiMouseCursor_ResizeNWSE);
            ImGui::SetTooltip("Drag to scale the selected keys (Alt: about the centre, Shift: keep the shape)");
        }
    }

    // ---- interaction
    ImGuiIO& io = ImGui::GetIO();
    const bool inRuler = mouse.y < p0.y + rulerH;
    if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !io.KeyAlt) {
        if (inRuler) {
            st.drag = 5;  // scrub
        } else if (boxHit >= 0 && hit.d > 4) {  // a transform box handle (a key right under it wins)
            app.checkpoint();
            st.drag = 7;
            st.boxHandle = boxHit;
            st.dragStart = mouse;
            st.boxF0 = bf0, st.boxF1 = bf1, st.boxV0 = bv0, st.boxV1 = bv1;
            st.dragOrig.clear();
            for (auto& k : st.sel)
                if (const json* cv = curveJson(comp, k.curve)) {
                    int i = keyIndex(*cv, k.frame);
                    if (i >= 0) st.dragOrig[k] = {k.frame, (*cv)["keys"][i][1].get<double>()};
                }
        } else if (io.KeyCtrl && io.KeyAlt) {
        } else if (hit.d < 1e8 && hit.handle >= 0) {
            app.checkpoint();
            st.drag = 2;
            st.dragHandleKey = hit.key;
            st.dragHandleSide = hit.handle;
        } else if (hit.d < 1e8) {
            if (io.KeyShift) {
                if (st.sel.count(hit.key)) st.sel.erase(hit.key);
                else st.sel.insert(hit.key);
            } else if (!st.sel.count(hit.key)) {
                st.sel = {hit.key};
            }
            if (st.sel.count(hit.key)) {
                app.checkpoint();
                st.drag = 1;
                st.dragStart = mouse;
                st.dragOrig.clear();
                for (auto& k : st.sel)
                    if (const json* cv = curveJson(comp, k.curve)) {
                        int i = keyIndex(*cv, k.frame);
                        if (i >= 0) st.dragOrig[k] = {k.frame, (*cv)["keys"][i][1].get<double>()};
                    }
            }
        } else {
            st.drag = 3;
            st.dragStart = mouse;
            if (!io.KeyShift) st.sel.clear();
        }
    }
    // Ctrl+Alt+click on a curve: add a key there
    if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && io.KeyCtrl && io.KeyAlt && !inRuler) {
        double f = F(mouse.x);
        if (st.snap) f = std::round(f);
        CurveRef best;
        float bd = 12;
        for (auto& c : visibleCurves())
            if (const json* cv = curveJson(comp, c)) {
                float d = std::fabs(Y(params::evalCurve(*cv, f)) - mouse.y);
                if (d < bd) {
                    bd = d;
                    best = c;
                }
            }
        if (!best.node.empty()) {
            app.checkpoint();
            edit(app, [best, f](Comp& c) {
                if (json* cv = curveJsonMut(c, best)) {
                    double v = params::evalCurve(*cv, f);
                    (*cv)["keys"].push_back({f, v});
                    sortKeys(*cv);
                }
            });
            st.sel = {{best, f}};
        }
    }
    // pan: middle drag or Alt+left drag; zoom: wheel (Ctrl: time only, Shift: values only)
    if (hovered && (ImGui::IsMouseClicked(ImGuiMouseButton_Middle) || (ImGui::IsMouseClicked(ImGuiMouseButton_Left) && io.KeyAlt && !io.KeyCtrl))) {
        st.drag = 4;
        st.dragStart = mouse;
    }
    if (hovered && io.MouseWheel != 0) {
        double z = std::pow(0.85, io.MouseWheel);
        double fm = F(mouse.x), vm = V(mouse.y);
        if (!io.KeyShift) {
            st.f0 = fm + (st.f0 - fm) * z;
            st.f1 = fm + (st.f1 - fm) * z;
        }
        if (!io.KeyCtrl) {
            st.v0 = vm + (st.v0 - vm) * z;
            st.v1 = vm + (st.v1 - vm) * z;
        }
    }
    if (st.drag == 5) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            app.frame = std::round(std::clamp(F(mouse.x), -1e6, 1e6));
            app.requestView();
        } else st.drag = 0;
    }
    if (st.drag == 4) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Middle) || ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            ImVec2 d = io.MouseDelta;
            double df = -d.x / sz.x * (st.f1 - st.f0), dv = d.y / (sz.y - rulerH) * (st.v1 - st.v0);
            st.f0 += df;
            st.f1 += df;
            st.v0 += dv;
            st.v1 += dv;
        } else st.drag = 0;
    }
    if (st.drag == 1) {
        // every moved key goes from its position at the drag start (a snapshot of its curve)
        static std::map<CurveRef, json> snap;
        if (snap.empty())
            for (auto& [k, fv] : st.dragOrig)
                if (!snap.count(k.curve))
                    if (const json* cv = curveJson(comp, k.curve)) snap[k.curve] = *cv;
        double df = (mouse.x - st.dragStart.x) / sz.x * (st.f1 - st.f0);
        double dv = -(mouse.y - st.dragStart.y) / (sz.y - rulerH) * (st.v1 - st.v0);
        if (io.KeyCtrl) {  // constrain to the main direction
            if (std::fabs(mouse.x - st.dragStart.x) > std::fabs(mouse.y - st.dragStart.y)) dv = 0;
            else df = 0;
        }
        if (st.snap) df = std::round(df);
        if (mouse.x != st.dragStart.x || mouse.y != st.dragStart.y) {
            auto orig = st.dragOrig;
            auto snapCopy = snap;
            edit(app, [snapCopy, orig, df, dv](Comp& c) {
                for (auto& [cr, base] : snapCopy) {
                    json* cv = curveJsonMut(c, cr);
                    if (!cv) continue;
                    json nv = base;
                    for (auto& k : nv["keys"]) {
                        double f = k[0].get<double>();
                        if (orig.count({cr, f})) {
                            k[0] = f + df;
                            k[1] = k[1].get<double>() + dv;
                        }
                    }
                    sortKeys(nv);
                    *cv = nv;
                }
            });
            std::set<KeySel> newSel;
            for (auto& [k, fv] : orig) newSel.insert({k.curve, fv.first + df});
            st.sel = newSel;
        }
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            snap.clear();
            st.drag = 0;
            st.dragOrig.clear();
        }
    }
    if (st.drag == 7) {
        // scale every selected key from where it was at the drag start (a snapshot of its curve)
        static std::map<CurveRef, json> snap;
        if (snap.empty())
            for (auto& [k, fv] : st.dragOrig)
                if (!snap.count(k.curve))
                    if (const json* cv = curveJson(comp, k.curve)) snap[k.curve] = *cv;
        const int h = st.boxHandle;
        const bool movesL = h == 0 || h == 4 || h == 6, movesR = h == 1 || h == 5 || h == 7;
        const bool movesB = h == 2 || h == 4 || h == 5, movesT = h == 3 || h == 6 || h == 7;
        const double df = (mouse.x - st.dragStart.x) / sz.x * (st.f1 - st.f0);
        const double dv = -(mouse.y - st.dragStart.y) / (sz.y - rulerH) * (st.v1 - st.v0);
        const double w = st.boxF1 - st.boxF0, hgt = st.boxV1 - st.boxV0;
        double sx = 1, sy = 1, pf = st.boxF0, pv = st.boxV0;
        if (io.KeyAlt) {  // about the centre: both sides move
            pf = 0.5 * (st.boxF0 + st.boxF1);
            pv = 0.5 * (st.boxV0 + st.boxV1);
            if (w > 0 && (movesL || movesR)) sx = (w + 2 * (movesR ? df : -df)) / w;
            if (hgt > 0 && (movesB || movesT)) sy = (hgt + 2 * (movesT ? dv : -dv)) / hgt;
        } else {
            if (w > 0 && movesR) sx = (w + df) / w, pf = st.boxF0;
            if (w > 0 && movesL) sx = (w - df) / w, pf = st.boxF1;
            if (hgt > 0 && movesT) sy = (hgt + dv) / hgt, pv = st.boxV0;
            if (hgt > 0 && movesB) sy = (hgt - dv) / hgt, pv = st.boxV1;
        }
        if (io.KeyShift && h >= 4) sx = sy = std::fabs(sx - 1) > std::fabs(sy - 1) ? sx : sy;  // corners: keep the shape
        if (std::fabs(sx) < 0.01) sx = sx < 0 ? -0.01 : 0.01;  // (keys can't all land on one frame)
        const bool snapF = st.snap;
        auto nf = [=](double f) {
            const double r = pf + (f - pf) * sx;
            return snapF ? std::round(r) : r;
        };
        if (mouse.x != st.dragStart.x || mouse.y != st.dragStart.y) {
            auto orig = st.dragOrig;
            auto snapCopy = snap;
            edit(app, [snapCopy, orig, nf, pv, sx, sy](Comp& c) {
                for (auto& [cr, base] : snapCopy) {
                    json* cv = curveJsonMut(c, cr);
                    if (!cv) continue;
                    json nv = base;
                    for (auto& k : nv["keys"]) {
                        const double f = k[0].get<double>();
                        if (!orig.count({cr, f})) continue;
                        k[0] = nf(f);
                        k[1] = pv + (k[1].get<double>() - pv) * sy;
                        // the tangents keep their shape: slopes by sy / sx, handle lengths by |sx|
                        if (k.size() >= 3 && k[2].is_object()) {
                            json& o = k[2];
                            for (const char* s : {"l", "r"})
                                if (o.contains(s) && o[s].is_number()) o[s] = o[s].get<double>() * sy / sx;
                            for (const char* s : {"lw", "rw"})
                                if (o.contains(s) && o[s].is_number()) o[s] = o[s].get<double>() * std::fabs(sx);
                        }
                    }
                    sortKeys(nv);
                    *cv = nv;
                }
            });
            std::set<KeySel> newSel;
            for (auto& [k, fv] : orig) newSel.insert({k.curve, nf(fv.first)});
            st.sel = newSel;
        }
        char tip[96];
        std::snprintf(tip, sizeof tip, "time x%.3g   value x%.3g", sx, sy);
        dl->AddText(ImVec2(mouse.x + 14, mouse.y + 14), IM_COL32(255, 230, 120, 255), tip);
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            snap.clear();
            st.drag = 0;
            st.boxHandle = -1;
            st.dragOrig.clear();
        }
    }
    if (st.drag == 2) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            const json* cv = curveJson(comp, st.dragHandleKey.curve);
            int i = cv ? keyIndex(*cv, st.dragHandleKey.frame) : -1;
            if (i >= 0) {
                const json& keys = (*cv)["keys"];
                double kf = keys[i][0].get<double>(), kv = keys[i][1].get<double>();
                double mf = F(mouse.x), mv = V(mouse.y);
                double dfr = mf - kf;
                if (st.dragHandleSide == 0) dfr = -dfr;
                const int nb = st.dragHandleSide ? i + 1 : i - 1;
                const double span = nb >= 0 && nb < (int)keys.size() ? std::fabs(keys[nb][0].get<double>() - kf) : 1.0;
                // the handle can't cross its key or pass the next one: its length, in frames
                const double weight = std::clamp(dfr, span * 0.01, span);
                double slope = std::fabs(mf - kf) < 1e-9 ? 0 : (mv - kv) / (mf - kf);
                if (dfr <= 0) slope = params::keySlope(*cv, i, st.dragHandleSide);  // (dragged past the key: keep the angle)
                CurveRef cr = st.dragHandleKey.curve;
                double frame = kf;
                int side = st.dragHandleSide;
                bool breakT = io.KeyAlt || io.KeyCtrl;
                edit(app, [cr, frame, slope, side, breakT, weight](Comp& c) {
                    json* cv = curveJsonMut(c, cr);
                    if (!cv) return;
                    int k = keyIndex(*cv, frame);
                    if (k < 0) return;
                    json& key = (*cv)["keys"][k];
                    json& o = keyOptsMut(key);
                    // "b": broken by "break tangents" while both sides still have the same slope (#139)
                    bool broken = o.value("b", false) ||
                                  (o.contains("l") && o.contains("r") && std::fabs(o["l"].get<double>() - o["r"].get<double>()) > 1e-12);
                    if (breakT || broken) {
                        if (!o.contains("r")) o["r"] = params::keySlope(*cv, k, 1);
                        if (!o.contains("l")) o["l"] = params::keySlope(*cv, k, 0);
                        o[side ? "r" : "l"] = slope;
                    } else {
                        o["r"] = slope;
                        o.erase("l");
                    }
                    o[side ? "rw" : "lw"] = weight;
                    o["i"] = "user";
                    // the segment coming in uses the in slope too
                    if (k > 0) {
                        json& prev = (*cv)["keys"][k - 1];
                        std::string pi = params::keyInterp(*cv, k - 1);
                        if (pi == "linear" || pi == "constant") {
                        } else keyOptsMut(prev)["i"] = pi == "user" ? "user" : "smooth";
                    }
                });
            }
        } else st.drag = 0;
    }
    if (st.drag == 3) {
        ImVec2 a(std::min(st.dragStart.x, mouse.x), std::min(st.dragStart.y, mouse.y));
        ImVec2 b(std::max(st.dragStart.x, mouse.x), std::max(st.dragStart.y, mouse.y));
        dl->AddRectFilled(a, b, IM_COL32(255, 200, 80, 30));
        dl->AddRect(a, b, IM_COL32(255, 200, 80, 160));
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            for (auto& c : visibleCurves())
                if (const json* cv = curveJson(comp, c))
                    for (auto& k : (*cv)["keys"]) {
                        ImVec2 kp(X(k[0].get<double>()), Y(k[1].get<double>()));
                        if (kp.x >= a.x && kp.x <= b.x && kp.y >= a.y && kp.y <= b.y) st.sel.insert({c, k[0].get<double>()});
                    }
            st.drag = 0;
        }
    }
    // keys: Delete; context menu
    auto setInterp = [&](const std::string& mode) {
        auto sel = st.sel;
        app.checkpoint();
        edit(app, [sel, mode](Comp& c) {
            for (auto& k : sel) {
                json* cv = curveJsonMut(c, k.curve);
                if (!cv) continue;
                int i = keyIndex(*cv, k.frame);
                if (i < 0) continue;
                json& o = keyOptsMut((*cv)["keys"][i]);
                if (mode == "horizontal") {
                    o["i"] = "user";
                    o["r"] = 0.0;
                    o.erase("l");
                    o.erase("b");
                } else if (mode == "break") {
                    o["r"] = params::keySlope(*cv, i, 1);
                    o["l"] = params::keySlope(*cv, i, 0);
                    o["i"] = "user";
                    o["b"] = true;  // each handle now moves on its own, even before the slopes differ
                } else if (mode == "unify") {
                    double s = 0.5 * (params::keySlope(*cv, i, 1) + params::keySlope(*cv, i, 0));
                    o["r"] = s;
                    o.erase("l");
                    o.erase("b");
                } else {
                    o["i"] = mode;
                    o.erase("l");
                    o.erase("r");
                    o.erase("lw");
                    o.erase("rw");
                    o.erase("b");
                }
                if (o.empty()) (*cv)["keys"][i].erase(2);
            }
        });
    };
    auto deleteSel = [&] {
        auto sel = st.sel;
        app.checkpoint();
        edit(app, [sel](Comp& c) {
            for (auto& k : sel) {
                Node* n = c.find(k.curve.node);
                json* cv = curveJsonMut(c, k.curve);
                if (!n || !cv) continue;
                int i = keyIndex(*cv, k.frame);
                if (i < 0) continue;
                double v = (*cv)["keys"][i][1].get<double>();
                (*cv)["keys"].erase(i);
                if ((*cv)["keys"].empty()) *cv = v;  // last key gone: a constant again
            }
        });
        st.sel.clear();
    };
    if (hovered && !st.sel.empty() && !io.WantTextInput &&
        (ImGui::IsKeyPressed(ImGuiKey_Delete) || ImGui::IsKeyPressed(ImGuiKey_Backspace)))
        deleteSel();
    if (hovered && st.drag == 0 && !io.WantTextInput) clipboardKeys(app, st.sel);
    if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
        if (hit.d < 1e8 && !st.sel.count(hit.key)) st.sel = {hit.key};
        ImGui::OpenPopup("##curvemenu");
    }
    dl->PopClipRect();
    if (ImGui::BeginPopup("##curvemenu")) {
        ImGui::BeginDisabled(st.sel.empty());
        ImGui::TextDisabled("interpolation");
        for (const char* m : {"smooth", "linear", "constant", "horizontal"})
            if (ImGui::MenuItem(m)) setInterp(m);
        ImGui::Separator();
        if (ImGui::MenuItem("break tangents")) setInterp("break");
        if (ImGui::MenuItem("unify tangents")) setInterp("unify");
        ImGui::Separator();
        if (ImGui::MenuItem("delete keys", "Del")) deleteSel();
        ImGui::EndDisabled();
        clipboardMenu(app, st.sel);
        ImGui::Separator();
        // before the first key / after the last: of the selected keys' curves, else every curve shown
        std::set<CurveRef> target;
        for (auto& k : st.sel) target.insert(k.curve);
        if (target.empty())
            for (auto& c : visibleCurves()) target.insert(c);
        auto extrap = [&](const char* side, const char* label) {
            std::string cur;
            for (auto& c : target)
                if (const json* cv = curveJson(comp, c)) {
                    const std::string m = cv->value(side, std::string("constant"));
                    cur = cur.empty() || cur == m ? m : "-";
                }
            if (!ImGui::BeginMenu(label, !target.empty())) return;
            static const char* modes[][2] = {{"constant", "constant"}, {"linear", "linear"}, {"loop", "loop"},
                                             {"pingpong", "ping-pong"}, {"relative", "relative (cycle with offset)"}};
            for (auto& m : modes)
                if (ImGui::MenuItem(m[1], nullptr, cur == m[0])) {
                    app.checkpoint();
                    const std::string key = side, mode = m[0];
                    const std::set<CurveRef> to = target;
                    edit(app, [to, key, mode](Comp& c) {
                        for (auto& cr : to)
                            if (json* cv = curveJsonMut(c, cr)) {
                                if (mode == "constant") cv->erase(key);
                                else (*cv)[key] = mode;
                            }
                    });
                }
            if (cur == "loop" || cur == "pingpong" || cur == "relative") {  // how many times (then hold)
                ImGui::Separator();
                const std::string ckey = std::string(side) + "_count";
                int cnt = 0;
                for (auto& c : target)
                    if (const json* cv = curveJson(comp, c)) { cnt = cv->value(ckey, 0); break; }
                ImGui::SetNextItemWidth(90);
                if (ImGui::InputInt("times (0 = endless)", &cnt)) {
                    cnt = std::max(0, cnt);
                    app.checkpoint();
                    const std::set<CurveRef> to = target;
                    edit(app, [to, ckey, cnt](Comp& c) {
                        for (auto& cr : to)
                            if (json* cv = curveJsonMut(c, cr)) {
                                if (cnt == 0) cv->erase(ckey);
                                else (*cv)[ckey] = cnt;
                            }
                    });
                }
            }
            ImGui::EndMenu();
        };
        extrap("pre", "before first key");
        extrap("post", "after last key");
        if (ImGui::MenuItem("loop both ends")) {
            app.checkpoint();
            const std::set<CurveRef> to = target;
            edit(app, [to](Comp& c) {
                for (auto& cr : to)
                    if (json* cv = curveJsonMut(c, cr)) (*cv)["pre"] = (*cv)["post"] = "loop";
            });
        }
        ImGui::Separator();
        // typed moves and scales of the selected keys, about a pivot
        if (ImGui::BeginMenu("move / scale by numbers", !st.sel.empty())) {
            static float mdx = 0, mdy = 0, msx = 1, msy = 1;
            static int pivot = 0;
            static const char* pivots[] = {"first selected key", "centre of the selection", "current frame, value 0", "last selected key"};
            ImGui::SetNextItemWidth(90);
            // Enter in any field applies, as the button does
            bool enter = false;
            const ImGuiInputTextFlags ef = ImGuiInputTextFlags_EnterReturnsTrue;
            enter |= ImGui::InputFloat("offset frames", &mdx, 0, 0, "%.3g", ef);
            ImGui::SetNextItemWidth(90);
            enter |= ImGui::InputFloat("offset value", &mdy, 0, 0, "%.4g", ef);
            ImGui::SetNextItemWidth(90);
            enter |= ImGui::InputFloat("time scale", &msx, 0, 0, "%.4g", ef);
            ImGui::SetNextItemWidth(90);
            enter |= ImGui::InputFloat("value scale", &msy, 0, 0, "%.4g", ef);
            ImGui::SetNextItemWidth(200);
            ImGui::Combo("pivot", &pivot, pivots, 4);
            if (ImGui::Button("apply") || enter) {
                double f0 = 1e300, f1 = -1e300, v0 = 1e300, v1 = -1e300, fFirst = 0, vFirst = 0, fLast = 0, vLast = 0;
                for (auto& k : st.sel)
                    if (const json* cv = curveJson(comp, k.curve)) {
                        const int i = keyIndex(*cv, k.frame);
                        if (i < 0) continue;
                        const double v = (*cv)["keys"][i][1].get<double>();
                        if (k.frame < f0) { fFirst = k.frame; vFirst = v; }
                        if (k.frame > f1) { fLast = k.frame; vLast = v; }
                        f0 = std::min(f0, k.frame), f1 = std::max(f1, k.frame), v0 = std::min(v0, v), v1 = std::max(v1, v);
                    }
                double pf = fFirst, pv = vFirst;
                if (pivot == 1) pf = 0.5 * (f0 + f1), pv = 0.5 * (v0 + v1);
                else if (pivot == 2) pf = app.frame, pv = 0;
                else if (pivot == 3) pf = fLast, pv = vLast;
                const double dx = mdx, dy = mdy, sx = msx, sy = msy;
                const bool snapF = st.snap;
                auto sel = st.sel;
                std::set<KeySel> newSel;
                auto nf = [=](double f) {
                    double r = pf + (f - pf) * sx + dx;
                    return snapF ? std::round(r) : r;
                };
                for (auto& k : sel) newSel.insert({k.curve, nf(k.frame)});
                app.checkpoint();
                edit(app, [sel, nf, pv, sy, dy](Comp& c) {
                    std::map<CurveRef, std::set<double>> by;
                    for (auto& k : sel) by[k.curve].insert(k.frame);
                    for (auto& [cr, frames] : by) {
                        json* cv = curveJsonMut(c, cr);
                        if (!cv) continue;
                        json nv = *cv;
                        for (auto& k : nv["keys"])
                            if (frames.count(k[0].get<double>())) {
                                k[1] = pv + (k[1].get<double>() - pv) * sy + dy;
                                k[0] = nf(k[0].get<double>());
                            }
                        sortKeys(nv);
                        *cv = nv;
                    }
                });
                st.sel = newSel;
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            if (ImGui::Button("reset")) mdx = mdy = 0, msx = msy = 1;
            ImGui::EndMenu();
        }
        // noise (#166): a live modifier on the curves, changed with the sliders and seen at once in the
        // editor and the viewer; "bake" turns it into keys, "remove" takes it off
        if (ImGui::BeginMenu("noise", !target.empty())) {
            json cur = json::object();  // the first target curve's settings, as the sliders' values
            for (auto& c : target)
                if (const json* cv = curveJson(comp, c); cv && cv->contains("noise") && (*cv)["noise"].is_object()) {
                    cur = (*cv)["noise"];
                    break;
                }
            const bool has = !cur.empty();
            float amt = (float)cur.value("amount", 0.0), scl = (float)cur.value("scale", 10.0);
            int seed = cur.value("seed", 1), detail = cur.value("detail", 1);
            bool ranged = cur.contains("first");
            const std::set<CurveRef> to = target;
            auto setNoise = [&](const std::function<void(json&)>& fn) {
                edit(app, [to, fn](Comp& c) {
                    for (auto& cr : to) {
                        if (cr.param.rfind("track:", 0) == 0 || cr.param.rfind("shape:", 0) == 0) continue;  // (their own tools)
                        json* cv = curveJsonMut(c, cr);
                        if (!cv || !cv->is_object()) continue;
                        json& n = (*cv)["noise"];
                        if (!n.is_object()) n = {{"amount", 0.0}, {"scale", 10.0}, {"seed", 1}};
                        fn(n);
                    }
                });
            };
            ImGui::TextDisabled(has ? "Live on the curve: drag to change it" : "Drag amount to add noise to the curves");
            ImGui::SetNextItemWidth(140);
            if (ImGui::DragFloat("amount", &amt, 0.002f * (float)std::max(1e-3, st.v1 - st.v0), 0, 0, "%.4g")) {
                const double a = amt;
                setNoise([a](json& n) { n["amount"] = a; });
            }
            if (ImGui::IsItemActivated()) app.checkpoint();
            ImGui::SetNextItemWidth(140);
            if (ImGui::DragFloat("size (frames)", &scl, 0.1f, 0.5f, 1000, "%.3g")) {
                const double v = std::max(0.5f, scl);
                setNoise([v](json& n) { n["scale"] = v; });
            }
            if (ImGui::IsItemActivated()) app.checkpoint();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Frames from one bump to the next: small is jittery, large drifts");
            ImGui::SetNextItemWidth(140);
            if (ImGui::SliderInt("detail", &detail, 1, 4)) {
                const int d = detail;
                setNoise([d](json& n) { n["detail"] = d; });
            }
            if (ImGui::IsItemActivated()) app.checkpoint();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Finer wiggles on top of the main ones (octaves)");
            ImGui::SetNextItemWidth(140);
            if (ImGui::DragInt("seed", &seed, 0.2f)) {
                const int sd = seed;
                setNoise([sd](json& n) { n["seed"] = sd; });
            }
            if (ImGui::IsItemActivated()) app.checkpoint();
            if (ImGui::Checkbox("only between the first and last key", &ranged)) {
                app.checkpoint();
                const bool r = ranged;
                edit(app, [to, r](Comp& c) {
                    for (auto& cr : to)
                        if (json* cv = curveJsonMut(c, cr); cv && cv->contains("noise") && (*cv)["noise"].is_object()) {
                            json& n = (*cv)["noise"];
                            const json& keys = (*cv)["keys"];
                            if (r && keys.is_array() && !keys.empty()) {
                                n["first"] = keys[0][0];
                                n["last"] = keys[keys.size() - 1][0];
                            } else {
                                n.erase("first");
                                n.erase("last");
                            }
                        }
                });
            }
            ImGui::Separator();
            if (ImGui::MenuItem("bake into keys (a key on every frame)", nullptr, false, has)) {
                app.checkpoint();
                const double fa = std::floor(st.f0), fb = std::ceil(st.f1);
                edit(app, [to, fa, fb](Comp& c) {
                    for (auto& cr : to) {
                        json* cv = curveJsonMut(c, cr);
                        if (!cv || !cv->contains("noise")) continue;
                        const json base = *cv;
                        const json& keys = base["keys"];
                        if (!keys.is_array() || keys.empty()) continue;
                        // over the keys, or what's in view when the keys are closer together than that
                        double f0 = keys[0][0].get<double>(), f1 = keys[keys.size() - 1][0].get<double>();
                        if (f1 - f0 < 2) f0 = fa, f1 = fb;
                        json nk = json::array();
                        for (double f = std::floor(f0); f <= f1 + 1e-9; f += 1) nk.push_back(json::array({f, params::evalCurve(base, f)}));
                        (*cv)["keys"] = nk;
                        cv->erase("noise");
                    }
                });
            }
            if (ImGui::MenuItem("remove noise", nullptr, false, has)) {
                app.checkpoint();
                edit(app, [to](Comp& c) {
                    for (auto& cr : to)
                        if (json* cv = curveJsonMut(c, cr)) cv->erase("noise");
                });
            }
            ImGui::EndMenu();
        }
        if (ImGui::MenuItem("fill gaps (a key on every frame)", nullptr, false, !target.empty())) {
            // between each curve's keys: keys on the frames in between, from the curve as it is now
            const std::set<CurveRef> to = target;
            app.checkpoint();
            edit(app, [to](Comp& c) {
                for (auto& cr : to) {
                    if (cr.param.rfind("track:", 0) == 0 || cr.param.rfind("shape:", 0) == 0) continue;  // (the Tracker fills its own)
                    json* cv = curveJsonMut(c, cr);
                    if (!cv || !cv->is_object() || !(*cv)["keys"].is_array() || (*cv)["keys"].size() < 2) continue;
                    const json base = *cv;
                    const json& keys = base["keys"];
                    json nk = json::array();
                    for (size_t i = 0; i < keys.size(); ++i) {
                        nk.push_back(keys[i]);
                        if (i + 1 < keys.size())
                            for (double f = std::floor(keys[i][0].get<double>()) + 1; f < keys[i + 1][0].get<double>() - 1e-9; f += 1)
                                nk.push_back(json::array({f, params::evalCurve(base, f)}));
                    }
                    (*cv)["keys"] = nk;
                }
            });
        }
        ImGui::Separator();
        ImGui::MenuItem("transform box on selected keys", nullptr, &st.showBox);
        if (ImGui::MenuItem("frame all", "F")) st.fitPending = true;
        ImGui::EndPopup();
    }
    if (hovered && hit.d < 1e8 && st.drag == 0) {
        const json* cv = curveJson(comp, hit.key.curve);
        int i = cv ? keyIndex(*cv, hit.key.frame) : -1;
        if (i >= 0)
            ImGui::SetTooltip("%s %s\nframe %g  value %.5g  (%s)", hit.key.curve.node.c_str(), curveName(hit.key.curve).c_str(),
                              hit.key.frame, (*cv)["keys"][i][1].get<double>(), params::keyInterp(*cv, i).c_str());
    }
    ImGui::EndChild();
    ImGui::End();
}

// =================================================================== Dope Sheet
void drawDopeSheet(App& app, UiState& ui) {
    DopeSheetState& st = ui.dope;
    if (ImGuiWindow* g = ImGui::FindWindowByName("Node Graph"))
        if (g->DockId) ImGui::SetNextWindowDockID(g->DockId, ImGuiCond_FirstUseEver);
    if (!ImGui::Begin(ui.win("Dope Sheet").c_str(), nullptr, ImGuiWindowFlags_NoScrollWithMouse)) {
        ImGui::End();
        return;
    }
    ui.noteHover("Dope Sheet");
    if (!app.comp) {
        ImGui::End();
        return;
    }
    Comp& comp = *app.comp;
    if (st.fitPending) {
        st.fitPending = false;
        st.f0 = comp.firstFrame - 2;
        st.f1 = comp.lastFrame + 2;
    }
    // rows: a node, then one row per param (vector components share the row)
    struct Row {
        std::string node, param;  // param "" = the node row
        std::vector<CurveRef> curves;
        std::set<double> frames;
    };
    std::vector<Row> rows;
    for (auto& n : shownNodes(app)) {
        auto cs = curvesOf(app, n);
        if (cs.empty()) continue;
        Row nr{n, "", cs, {}};
        std::map<std::string, Row> prm;
        for (auto& c : cs)
            if (const json* cv = curveJson(comp, c))
                for (auto& k : (*cv)["keys"]) {
                    double f = k[0].get<double>();
                    nr.frames.insert(f);
                    auto& r = prm[c.param];
                    r.node = n;
                    r.param = c.param;
                    if (std::find(r.curves.begin(), r.curves.end(), c) == r.curves.end()) r.curves.push_back(c);
                    r.frames.insert(f);
                }
        rows.push_back(nr);
        if (!st.collapsed.count({n, ""}))
            for (auto& [k, r] : prm) rows.push_back(r);
    }
    for (auto it = st.sel.begin(); it != st.sel.end();) {
        const json* cv = curveJson(comp, it->curve);
        if (!cv || keyIndex(*cv, it->frame) < 0) it = st.sel.erase(it);
        else ++it;
    }
    const float nameW = 170, rowH = ImGui::GetTextLineHeight() + 6, rulerH = 18;
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    ImVec2 sz = ImGui::GetContentRegionAvail();
    sz.y = std::max(sz.y, rulerH + rowH * std::max<size_t>(1, rows.size()) + 4);
    ImVec2 p1(p0.x + sz.x, p0.y + sz.y);
    const float gx0 = p0.x + nameW, gx1 = p1.x;
    ImGui::InvisibleButton("##dope", sz, ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight |
                                             ImGuiButtonFlags_MouseButtonMiddle);
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    auto X = [&](double f) { return (float)(gx0 + (f - st.f0) / (st.f1 - st.f0) * (gx1 - gx0)); };
    auto F = [&](float x) { return st.f0 + (x - gx0) / (gx1 - gx0) * (st.f1 - st.f0); };
    dl->PushClipRect(p0, p1, true);
    dl->AddRectFilled(p0, p1, IM_COL32(32, 32, 32, 255));
    dl->AddRectFilled(ImVec2(gx0, p0.y), ImVec2(gx1, p0.y + rulerH), IM_COL32(40, 40, 40, 255));
    double fs = niceStep(st.f1 - st.f0, gx1 - gx0, 50);
    for (double f = std::ceil(st.f0 / fs) * fs; f <= st.f1; f += fs) {
        dl->AddLine(ImVec2(X(f), p0.y + rulerH), ImVec2(X(f), p1.y), IM_COL32(46, 46, 46, 255));
        char b[32];
        std::snprintf(b, sizeof(b), "%g", f);
        dl->AddText(ImVec2(X(f) + 3, p0.y + 2), IM_COL32(140, 140, 140, 255), b);
    }
    // the comp's range
    dl->AddRectFilled(ImVec2(X(comp.firstFrame), p0.y + rulerH), ImVec2(X(comp.lastFrame), p1.y), IM_COL32(255, 255, 255, 8));
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    struct Hit {
        int row = -1;
        double frame = 0;
        float d = 1e9;
    } hit;
    int hoverRow = -1;
    for (size_t r = 0; r < rows.size(); ++r) {
        float y = p0.y + rulerH + 2 + r * rowH;
        bool nodeRow = rows[r].param.empty();
        if (nodeRow) dl->AddRectFilled(ImVec2(p0.x, y), ImVec2(p1.x, y + rowH), IM_COL32(44, 44, 48, 255));
        if (mouse.y >= y && mouse.y < y + rowH) hoverRow = (int)r;
        std::string label = nodeRow ? ((st.collapsed.count({rows[r].node, ""}) ? "+ " : "- ") + rows[r].node) : "    " + paramLabel(rows[r].node, rows[r].param);
        dl->AddText(ImVec2(p0.x + 6, y + 3), nodeRow ? IM_COL32(230, 230, 230, 255) : IM_COL32(170, 170, 170, 255), label.c_str());
        for (double f : rows[r].frames) {
            float x = X(f), cy = y + rowH * 0.5f, s = nodeRow ? 5.5f : 4.5f;
            bool sel = true;
            for (auto& c : rows[r].curves)
                if (const json* cv = curveJson(comp, c))
                    if (keyIndex(*cv, f) >= 0 && !st.sel.count({c, f})) sel = false;
            ImU32 col = sel ? IM_COL32(255, 220, 110, 255) : nodeRow ? IM_COL32(170, 170, 200, 255) : IM_COL32(150, 190, 150, 255);
            ImVec2 dpts[4] = {ImVec2(x, cy - s), ImVec2(x + s, cy), ImVec2(x, cy + s), ImVec2(x - s, cy)};
            dl->AddConvexPolyFilled(dpts, 4, col);
            float d = std::fabs(mouse.x - x) + std::fabs(mouse.y - cy) * 0.5f;
            if (d < 8 && d < hit.d) hit = {(int)r, f, d};
        }
    }
    if (rows.empty())
        dl->AddText(ImVec2(p0.x + 8, p0.y + rulerH + 6), IM_COL32(140, 140, 140, 255),
                    "Open a node's properties (or select it) to see its keys here.");
    dl->AddLine(ImVec2(X(app.frame), p0.y), ImVec2(X(app.frame), p1.y), IM_COL32(230, 160, 40, 200));
    dl->AddLine(ImVec2(gx0, p0.y), ImVec2(gx0, p1.y), IM_COL32(60, 60, 60, 255));

    // keys of a row at a frame
    auto rowKeys = [&](int r, double f) {
        std::vector<KeySel> v;
        for (auto& c : rows[r].curves)
            if (const json* cv = curveJson(comp, c))
                if (keyIndex(*cv, f) >= 0) v.push_back({c, f});
        return v;
    };
    // selection bounds (for the scale handles)
    double sa = 1e300, sb = -1e300;
    for (auto& k : st.sel) {
        sa = std::min(sa, k.frame);
        sb = std::max(sb, k.frame);
    }
    bool scalable = st.sel.size() > 1 && sb > sa;
    if (scalable) {
        float xa = X(sa) - 8, xb = X(sb) + 8, y = p0.y + rulerH;
        dl->AddRectFilled(ImVec2(xa - 3, y), ImVec2(xa, p1.y), IM_COL32(255, 200, 80, 120));
        dl->AddRectFilled(ImVec2(xb, y), ImVec2(xb + 3, p1.y), IM_COL32(255, 200, 80, 120));
    }
    ImGuiIO& io = ImGui::GetIO();
    if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        if (mouse.y < p0.y + rulerH) {
            st.drag = 4;  // scrub
        } else if (mouse.x < gx0) {
            if (hoverRow >= 0 && rows[hoverRow].param.empty()) {
                auto key = std::make_pair(rows[hoverRow].node, std::string());
                if (st.collapsed.count(key)) st.collapsed.erase(key);
                else st.collapsed.insert(key);
            }
        } else if (scalable && (std::fabs(mouse.x - (X(sa) - 9.5f)) < 4 || std::fabs(mouse.x - (X(sb) + 9.5f)) < 4)) {
            app.checkpoint();
            st.drag = 3;
            st.scaleEnd = std::fabs(mouse.x - (X(sb) + 9.5f)) < 4 ? 1 : 0;
            st.dragStart = mouse;
            st.dragOrig.clear();
            for (auto& k : st.sel) st.dragOrig[k] = k.frame;
        } else if (hit.row >= 0) {
            auto ks = rowKeys(hit.row, hit.frame);
            bool allSel = !ks.empty() && std::all_of(ks.begin(), ks.end(), [&](const KeySel& k) { return st.sel.count(k) > 0; });
            if (io.KeyShift) {
                for (auto& k : ks) {
                    if (allSel) st.sel.erase(k);
                    else st.sel.insert(k);
                }
            } else if (!allSel) {
                st.sel.clear();
                st.sel.insert(ks.begin(), ks.end());
            }
            app.checkpoint();
            st.drag = 1;
            st.dragStart = mouse;
            st.dragOrig.clear();
            for (auto& k : st.sel) st.dragOrig[k] = k.frame;
        } else {
            st.drag = 2;
            st.dragStart = mouse;
            if (!io.KeyShift) st.sel.clear();
        }
    }
    if (hovered && io.MouseWheel != 0) {
        double z = std::pow(0.85, io.MouseWheel), fm = F(mouse.x);
        st.f0 = fm + (st.f0 - fm) * z;
        st.f1 = fm + (st.f1 - fm) * z;
    }
    if (hovered && ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
        double df = -io.MouseDelta.x / (gx1 - gx0) * (st.f1 - st.f0);
        st.f0 += df;
        st.f1 += df;
    }
    // move / scale: rebuild from the keys' frames at the drag start
    auto applyRetime = [&](std::function<double(double)> map) {
        auto orig = st.dragOrig;
        static std::map<CurveRef, json> snap;
        if (snap.empty())
            for (auto& [k, f] : orig)
                if (!snap.count(k.curve))
                    if (const json* cv = curveJson(comp, k.curve)) snap[k.curve] = *cv;
        auto snapCopy = snap;
        edit(app, [snapCopy, orig, map](Comp& c) {
            for (auto& [cr, base] : snapCopy) {
                json* cv = curveJsonMut(c, cr);
                if (!cv) continue;
                json nv = base;
                for (auto& k : nv["keys"]) {
                    double f = k[0].get<double>();
                    if (orig.count({cr, f})) k[0] = map(f);
                }
                sortKeys(nv);
                *cv = nv;
            }
        });
        std::set<KeySel> ns;
        for (auto& [k, f] : orig) ns.insert({k.curve, map(f)});
        st.sel = ns;
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            snap.clear();
            st.drag = 0;
        }
    };
    if (st.drag == 1) {
        double df = std::round((mouse.x - st.dragStart.x) / (gx1 - gx0) * (st.f1 - st.f0));
        applyRetime([df](double f) { return f + df; });
    } else if (st.drag == 3) {
        double a0 = 1e300, b0 = -1e300;
        for (auto& [k, f] : st.dragOrig) {
            a0 = std::min(a0, f);
            b0 = std::max(b0, f);
        }
        double target = F(mouse.x);
        int end = st.scaleEnd;
        double s = end ? (target - a0) / std::max(1e-9, b0 - a0) : (b0 - target) / std::max(1e-9, b0 - a0);
        s = std::max(0.05, s);
        applyRetime([a0, b0, s, end](double f) { return std::round(end ? a0 + (f - a0) * s : b0 - (b0 - f) * s); });
    } else if (st.drag == 2) {
        ImVec2 a(std::min(st.dragStart.x, mouse.x), std::min(st.dragStart.y, mouse.y));
        ImVec2 b(std::max(st.dragStart.x, mouse.x), std::max(st.dragStart.y, mouse.y));
        dl->AddRectFilled(a, b, IM_COL32(255, 200, 80, 30));
        dl->AddRect(a, b, IM_COL32(255, 200, 80, 160));
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            for (size_t r = 0; r < rows.size(); ++r) {
                float y = p0.y + rulerH + 2 + r * rowH + rowH * 0.5f;
                if (y < a.y || y > b.y) continue;
                for (double f : rows[r].frames)
                    if (X(f) >= a.x && X(f) <= b.x)
                        for (auto& k : rowKeys((int)r, f)) st.sel.insert(k);
            }
            st.drag = 0;
        }
    } else if (st.drag == 4) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            app.frame = std::round(F(mouse.x));
            app.requestView();
        } else st.drag = 0;
    }
    auto deleteSel = [&] {
        auto sel = st.sel;
        app.checkpoint();
        edit(app, [sel](Comp& c) {
            for (auto& k : sel) {
                json* cv = curveJsonMut(c, k.curve);
                if (!cv) continue;
                int i = keyIndex(*cv, k.frame);
                if (i < 0) continue;
                double v = (*cv)["keys"][i][1].get<double>();
                (*cv)["keys"].erase(i);
                if ((*cv)["keys"].empty()) *cv = v;
            }
        });
        st.sel.clear();
    };
    if (hovered && !st.sel.empty() && !io.WantTextInput &&
        (ImGui::IsKeyPressed(ImGuiKey_Delete) || ImGui::IsKeyPressed(ImGuiKey_Backspace)))
        deleteSel();
    if (hovered && st.drag == 0 && !io.WantTextInput) clipboardKeys(app, st.sel);
    if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
        if (hit.row >= 0) {  // a key that isn't selected: it is now
            auto ks = rowKeys(hit.row, hit.frame);
            if (std::any_of(ks.begin(), ks.end(), [&](const KeySel& k) { return !st.sel.count(k); })) st.sel = {ks.begin(), ks.end()};
        }
        ImGui::OpenPopup("##dopemenu");
    }
    if (hovered && ImGui::IsKeyPressed(ImGuiKey_F) && !io.WantTextInput) {
        double a = 1e300, b = -1e300;
        for (auto& r : rows)
            for (double f : r.frames) {
                a = std::min(a, f);
                b = std::max(b, f);
            }
        if (a <= b) {
            double m = std::max(2.0, (b - a) * 0.06);
            st.f0 = a - m;
            st.f1 = b + m;
        }
    }
    if (hovered && hit.row >= 0 && st.drag == 0)
        ImGui::SetTooltip("%s  frame %g", rows[hit.row].param.empty() ? rows[hit.row].node.c_str() : paramLabel(rows[hit.row].node, rows[hit.row].param).c_str(), hit.frame);
    dl->PopClipRect();
    if (ImGui::BeginPopup("##dopemenu")) {
        clipboardMenu(app, st.sel);
        ImGui::Separator();
        if (ImGui::MenuItem("delete keys", "Del", false, !st.sel.empty())) deleteSel();
        ImGui::EndPopup();
    }
    ImGui::End();
}

}  // namespace strata::ui
