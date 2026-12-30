#include "nodes/BlenderPasses.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <map>
#include <set>

#include "core/Engine.h"
#include "core/Layers.h"
#include "core/Parallel.h"
#include "nodes/LayerRoute.h"
#include "nodes/NodeUtils.h"

namespace strata {
namespace cgpasses {

namespace {

const char* const kOnlyThis = "OneViewLayer";  // the LayerRouter inside that leaves the other view layers out

std::string norm(const std::string& s) {  // "Diffuse Direct" -> diffusedirect
    std::string r;
    for (unsigned char c : s)
        if (std::isalnum(c)) r += (char)std::tolower(c);
    return r;
}

bool isColour(const ChannelSet& cs, const std::string& layer) {
    bool rgb[3] = {};
    for (auto& c : layers::channelsIn(cs, layer))
        if (const int k = layers::colourRank(c); k < 3) rgb[k] = true;
    return rgb[0] && rgb[1] && rgb[2];
}

ChannelSet fileChannels(Node* read) {
    Engine e;
    return e.channels(read, read->params.num("first", 0, 1));
}

json at(double x, double y) { return {{"x", x}, {"y", y}}; }

// Puts a node's middle at (cx, cy). How big a node is depends on the font, so the graph sets it exactly
// the first time it shows it (ui.centre: the middle, and the guess it goes with); until then, a guess.
void centre(Node* n, double cx, double cy) {
    const bool dot = n->type == "Dot", stamp = n->type == "Read" || n->type == "Output";
    const double w = dot ? 12 : std::max(100.0, 7.0 * (double)n->name.size() + 20);
    const double h = dot ? 12 : (n->type == "Merge" || n->type == "Read" ? 34 : 22) + (stamp ? 50 : 0);
    const double x = std::round(cx - w / 2), y = std::round(cy - h / 2);
    n->ui["x"] = x;
    n->ui["y"] = y;
    n->ui["centre"] = {cx, cy, x, y};
}

// The inside of `group`: the Read on top of a straight trunk; a row of Dots with a pass under each; the
// passes of a part put together on its frame; room to grade; then each part down its own column and
// across into the trunk. Every pipe runs straight down or straight across.
void fill(Comp& c, Node* group, Node* read, const Passes& ps) {
    constexpr double kCol = 190, kPad = 88;  // a column, and from its middle to the frame's edge
    constexpr double kDots = 90, kFrame = 130, kPass = 200, kAdd = 270, kTint = 340, kFrameEnd = 380;
    constexpr double kGrade = 400, kGradeEnd = 620, kSum = 690, kStep = 60;
    constexpr double kPortA = 7;  // how far above its middle a Merge takes A (its next A, below, is the other port there)
    auto add = [&](const std::string& type, const std::string& name, const json& params, double x, double y) {
        Node* n = c.addNode(type, name + "1", params, at(x, y));
        n->group = group->name;
        if (type != "Backdrop") centre(n, x, y);
        return n;
    };
    auto dot = [&](Node* from, double x, double y) {
        Node* n = add("Dot", "Dot", json::object(), x, y);
        c.setInput(n, 0, from);
        return n;
    };
    auto frame = [&](const std::string& name, const std::string& label, double x0, double x1, double y0, double y1, const json& colour) {
        Node* n = add("Backdrop", name, {{"label", label}, {"color", colour}, {"note_font_size", 18}}, x0 - kPad, y0);
        n->ui["w"] = x1 - x0 + 2 * kPad;
        n->ui["h"] = y1 - y0;
    };
    const ChannelSet cs = fileChannels(read);
    std::string alpha = channelIndex(cs, "A") >= 0 ? "1:A" : "white";
    for (auto& ch : layers::channelsIn(cs, ps.combined))
        if (!ps.combined.empty() && layers::colourRank(ch) == 3) alpha = layerroute::sourceOf(0, ch);

    centre(read, 0, 0);
    Node* const top = dot(read, 0, kDots);
    Node* row = top;
    double x = 0;  // the column the next pass goes in
    auto feed = [&](Node* n) {
        if (x > 0) row = dot(row, x, kDots);
        c.setInput(n, 0, row);
        x += kCol;
        return n;
    };
    // a pass on its own as the main picture; nothing else goes along, which keeps the tree quick
    auto pass = [&](const std::string& layer) {
        json chans = json::array();
        static const char* names[] = {"red", "green", "blue"};
        std::string src[3];
        for (auto& ch : layers::channelsIn(cs, layer))
            if (const int k = layers::colourRank(ch); k < 3) src[k] = layerroute::sourceOf(0, ch);
        for (int k = 0; k < 3; ++k) chans.push_back({names[k], src[k]});
        chans.push_back({"alpha", alpha});
        std::string name;
        for (char ch : layers::shortName(layer))
            if (std::isalnum((unsigned char)ch)) name += ch;
        return feed(add("LayerRouter", name, {{"layers", json::array({{{"name", "rgba"}, {"channels", chans}}})}, {"others", "drop"}}, x, kPass));
    };
    // `a`, from its column at ax, down to a corner and across into a Merge on b's column
    auto merge = [&](const std::string& name, const char* op, Node* b, Node* a, double bx, double ax, double y) {
        Node* n = add("Merge", name, {{"operation", op}, {"channels", "rgb"}}, bx, y);
        c.setInput(n, 0, b);
        c.setInput(n, 1, dot(a, ax, y - kPortA));
        return n;
    };
    struct Column {
        std::string name;
        Node* node;
        double x;
    };
    std::vector<Column> columns;
    static const std::map<std::string, json> kColours = {
        {"Diffuse", {0.46, 0.33, 0.27, 1}},    {"Glossy", {0.28, 0.38, 0.48, 1}},   {"Transmission", {0.27, 0.43, 0.42, 1}},
        {"Subsurface", {0.47, 0.31, 0.36, 1}}, {"Volume", {0.37, 0.35, 0.47, 1}},   {"Emission", {0.47, 0.42, 0.26, 1}},
        {"Environment", {0.30, 0.42, 0.31, 1}}, {"Rest", {0.36, 0.36, 0.36, 1}}};
    auto part = [&](const std::string& name, const std::function<Node*(double)>& nodes) {
        const double x0 = x;
        Node* n = nodes(x0);
        columns.push_back({name, n, x0});
        frame(name + "Frame", name, x0, x - kCol, kFrame, kFrameEnd, kColours.at(name));
    };
    for (const Part& p : ps.parts)
        part(p.name, [&](double x0) {
            Node* n = pass(p.light[0]);
            for (size_t i = 1; i < p.light.size(); ++i) {
                const double ax = x;
                n = merge(p.name + "Light", "plus", n, pass(p.light[i]), x0, ax, kAdd);
            }
            if (!p.colour.empty()) {
                const double ax = x;
                n = merge(p.name, "multiply", n, pass(p.colour), x0, ax, kTint);
            }
            return n;
        });
    if (!ps.combined.empty())
        part("Rest", [&](double x0) { return feed(add("PassRemainder", "Rest", {{"view_layer", ps.viewLayer}}, x0, kPass)); });
    frame("GradeFrame", "Grade here", 0, x - kCol, kGrade, kGradeEnd, {0.24, 0.24, 0.27, 1});

    // the nearest column first, so no pipe crosses another
    Node* sum = columns.front().node;
    double y = kSum;
    for (size_t i = 1; i < columns.size(); ++i, y += kStep)
        sum = merge("Plus" + columns[i].name, "plus", sum, columns[i].node, 0, columns[i].x, y);
    // the render's other layers, down the outside
    const double outer = -kCol;
    // the other view layers stay behind (#245): a Cryptomatte after this would read the first one's ids
    json others = json::array();
    for (auto& l : layers::layersIn(cs))
        if (const std::string g = layers::groupOf(l); g != ps.viewLayer && !g.empty() && g != "Composite" && std::find(others.begin(), others.end(), json(g)) == others.end())
            others.push_back(g);
    Node* side = dot(top, outer, kDots);
    if (!others.empty()) {
        Node* only = add("LayerRouter", kOnlyThis, {{"layers", json::array()}, {"others", "keep"}, {"drop", others}}, outer, kPass);
        c.setInput(only, 0, side);
        side = only;
    }
    Node* all = add("Copy", "OtherLayers", {{"from", json::array()}, {"to", json::array()}, {"layer_copy", "not in B"}}, 0, y);
    c.setInput(all, 0, sum);
    c.setInput(all, 1, dot(side, outer, y));
    Node* out = add("Output", "Output", json::object(), 0, y + 90);
    c.setInput(out, 0, all);
    group->ui["blender_read"] = ps.viewLayer;
    for (auto& n : c.nodes)
        if (n->group == group->name) n->paramsChanged();
}

std::string whyNot(const std::string& viewLayer, const std::string& file) {
    return "no light passes in " + (file.empty() ? "the file" : file) + (viewLayer.empty() ? "" : " (" + viewLayer + ")") +
           ". In Blender, switch on Diffuse, Glossy, Emission... under View Layer > Passes > Light, and save as OpenEXR MultiLayer";
}

}  // namespace

std::vector<std::string> viewLayers(const ChannelSet& cs) {
    std::vector<std::string> r;
    for (auto& l : layers::layersIn(cs)) {
        const std::string g = layers::groupOf(l);
        if (std::find(r.begin(), r.end(), g) == r.end() && !passesOf(cs, g).parts.empty()) r.push_back(g);
    }
    return r;
}

Passes passesOf(const ChannelSet& cs, const std::string& viewLayer) {
    Passes r;
    r.viewLayer = viewLayer;
    std::vector<std::pair<std::string, std::string>> have;  // (its name, normalised; the layer)
    for (auto& l : layers::layersIn(cs))
        if (layers::groupOf(l) == viewLayer && isColour(cs, l)) have.emplace_back(norm(layers::shortName(l)), l);
    auto find = [&](std::initializer_list<const char*> names) -> std::string {
        for (const char* n : names)
            for (auto& [k, l] : have)
                if (k == n) return l;
        return "";
    };
    r.combined = find({"combined", "beauty", "rgba"});
    if (r.combined.empty() && viewLayer.empty() && channelIndex(cs, "R") >= 0) r.combined = "rgba";
    auto lit = [&](const char* name, std::string direct, std::string indirect, std::string colour) {
        Part p{name, {}, colour};
        if (!direct.empty()) p.light.push_back(direct);
        if (!indirect.empty()) p.light.push_back(indirect);
        if (!p.light.empty() && !colour.empty()) r.parts.push_back(p);  // (light with no colour isn't what shows)
    };
    lit("Diffuse", find({"diffusedirect", "diffdir"}), find({"diffuseindirect", "diffind"}), find({"diffusecolor", "diffcol"}));
    lit("Glossy", find({"glossydirect", "glossdir"}), find({"glossyindirect", "glossind"}), find({"glossycolor", "glosscol"}));
    lit("Transmission", find({"transmissiondirect", "transdir"}), find({"transmissionindirect", "transind"}),
        find({"transmissioncolor", "transcol"}));
    lit("Subsurface", find({"subsurfacedirect", "subsurfacedir"}), find({"subsurfaceindirect", "subsurfaceind"}),
        find({"subsurfacecolor", "subsurfacecol"}));
    auto plain = [&](const char* name, std::string a, std::string b = "") {
        Part p{name, {}, ""};
        if (!a.empty()) p.light.push_back(a);
        if (!b.empty()) p.light.push_back(b);
        if (!p.light.empty()) r.parts.push_back(p);
    };
    plain("Volume", find({"volumedirect", "volumedir"}), find({"volumeindirect", "volumeind"}));
    plain("Emission", find({"emission", "emit"}));
    plain("Environment", find({"environment", "env"}));
    return r;
}

bool isBlenderRead(const Node* n) { return n && n->type == "Group" && n->ui.contains("blender_read"); }

Node* readOf(const Node* group) {
    if (!group || !group->comp) return nullptr;
    for (auto& n : group->comp->nodes)
        if (n->group == group->name && n->type == "Read") return n.get();
    return nullptr;
}

Node* build(Comp& c, const json& params, const std::string& name, const json& ui, const std::string& level, std::string* err) {
    Node* group = c.addNode("Group", name.empty() ? "BlenderRead1" : name, json::object(), ui);
    group->group = level;
    Node* read = c.addNode("Read", "Read1", params, at(0, 0));
    read->group = group->name;
    std::string why;
    try {
        if (!params.contains("first")) updateReadRange(read);
        const ChannelSet cs = fileChannels(read);
        const auto vls = viewLayers(cs);
        if (vls.empty()) why = whyNot("", params.value("file", ""));
        else fill(c, group, read, passesOf(cs, vls.front()));
    } catch (const std::exception& e) {
        why = e.what();
    }
    if (why.empty()) return group;
    c.removeNode(read);
    c.removeNode(group);
    if (err) *err = why;
    return nullptr;
}

bool rebuild(Comp& c, Node* group, const std::string& viewLayer, std::string* err) {
    Node* read = readOf(group);
    if (!read) {
        if (err) *err = "there's no Read in " + group->name;
        return false;
    }
    Passes ps;
    try {
        const ChannelSet cs = fileChannels(read);
        ps = passesOf(cs, viewLayer);
        if (ps.parts.empty())
            if (const auto vls = viewLayers(cs); !vls.empty()) ps = passesOf(cs, vls.front());
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
    if (ps.parts.empty()) {
        if (err) *err = whyNot(viewLayer, read->params.str("file"));
        return false;
    }
    std::set<std::string> inside = {group->name};  // and what groups in there hold
    std::vector<Node*> old;
    for (bool more = true; more;) {
        more = false;
        for (auto& n : c.nodes)
            if (inside.count(n->group) && inside.insert(n->name).second) old.push_back(n.get()), more = true;
    }
    for (Node* n : old)
        if (n != read) c.removeNode(n);
    fill(c, group, read, ps);
    return true;
}

Node* viewLayerSwitch(const Node* group) {
    if (isBlenderRead(group))
        for (auto& n : group->comp->nodes)
            if (n->group == group->name && n->type == "LayerRouter" && n->name.rfind(kOnlyThis, 0) == 0) return n.get();
    return nullptr;
}

std::vector<std::string> changedPasses(const Node* group, const ChannelSet& file) {
    std::vector<std::string> r;
    if (!isBlenderRead(group) || file.empty()) return r;
    std::set<std::string> want, used;
    for (const Part& p : passesOf(file, group->ui.value("blender_read", "")).parts) {
        want.insert(p.light.begin(), p.light.end());
        if (!p.colour.empty()) want.insert(p.colour);
    }
    for (auto& n : group->comp->nodes) {
        if (n->group != group->name || n->type != "LayerRouter") continue;
        const Node* from = n->input(0);
        for (int d = 0; from && from->type == "Dot" && d < 64; ++d) from = from->input(0);
        if (!from || from->type != "Read") continue;
        for (auto& l : layerroute::read(n->params).layers)
            for (auto& [ch, s] : l.channels)
                if (const auto src = layerroute::parseSource(s); src.input == 0 && ch != "alpha") used.insert(layers::layerOf(src.channel));
    }
    for (auto& l : used)
        if (layers::channelsIn(file, l).empty()) r.push_back(layers::shortName(l));
    for (auto& l : want)
        if (!used.count(l)) r.push_back(layers::shortName(l));
    return r;
}

}  // namespace cgpasses

namespace {

// PassRemainder: the finished picture less its light passes put together, as the render has them. So
// it stays what it is when a pass is graded further down. Next to nothing in a plain Cycles render;
// what denoising changed, and anything lit by a pass that wasn't saved, otherwise.
class PassRemainderNode : public Node {
public:
    bool readsAnyLayer() const override { return true; }
    ChannelSet channels(Engine&, double) override { return rgbaChannels(); }
    void render(RenderArgs& a, Image& out) override {
        std::fill(out.data.begin(), out.data.end(), 0.0f);
        if (!input(0)) return;
        const ImagePtr in = a.fetch(input(0), a.region);
        cgpasses::Passes ps = cgpasses::passesOf(in->channels, params.str("view_layer", ""));
        if (ps.combined.empty() || ps.parts.empty())  // none picked, or not one of this input's: the first there is
            if (const auto vls = cgpasses::viewLayers(in->channels); !vls.empty()) ps = cgpasses::passesOf(in->channels, vls.front());
        if (ps.combined.empty()) return;
        auto rgba = [&](const std::string& layer) {
            std::array<int, 4> r = {-1, -1, -1, -1};
            for (auto& c : layers::channelsIn(in->channels, layer))
                if (const int k = layers::colourRank(c); k < 4) r[(size_t)k] = in->ch(c);
            return r;
        };
        struct P {
            std::vector<std::array<int, 4>> light;
            std::array<int, 4> colour;
            bool tinted;
        };
        std::vector<P> parts;
        for (auto& p : ps.parts) {
            P q{{}, {-1, -1, -1, -1}, !p.colour.empty()};
            for (auto& l : p.light) q.light.push_back(rgba(l));
            if (q.tinted) q.colour = rgba(p.colour);
            parts.push_back(q);
        }
        const std::array<int, 4> whole = rgba(ps.combined);
        const Box b = out.bounds;
        parallelFor(b.height(), 8, [&](long y0, long y1) {
            for (long y = y0; y < y1; ++y)
                for (int x = b.x1; x < b.x2; ++x) {
                    const float* s = in->px(x, b.y1 + (int)y);
                    float* o = out.px(x, b.y1 + (int)y);
                    for (size_t k = 0; k < 3; ++k) {
                        float sum = 0;
                        for (auto& p : parts) {
                            float l = 0;
                            for (auto& c : p.light) l += s[c[k]];
                            sum += p.tinted ? l * s[p.colour[k]] : l;
                        }
                        o[k] = s[whole[k]] - sum;
                    }
                    o[3] = whole[3] >= 0 ? s[whole[3]] : 1.0f;
                }
        });
    }
};

// Never in a comp: making one builds the group (cgpasses::build). Known here so scripts can ask for it.
class BlenderReadStandIn : public Node {
public:
    int maxInputs() const override { return 0; }
    void render(RenderArgs&, Image& out) override { std::fill(out.data.begin(), out.data.end(), 0.0f); }
};

}  // namespace

void registerBlenderPassNodes() {
    auto& r = NodeRegistry::instance();
    r.add("BlenderRead", [] { return std::make_unique<BlenderReadStandIn>(); });
    r.add("PassRemainder", [] { return std::make_unique<PassRemainderNode>(); });
}

}  // namespace strata
