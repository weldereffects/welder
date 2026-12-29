#include "nodes/BlenderPasses.h"

#include <algorithm>
#include <cctype>
#include <set>

#include "core/Engine.h"
#include "core/Layers.h"
#include "core/Parallel.h"
#include "nodes/LayerRoute.h"
#include "nodes/NodeUtils.h"

namespace strata {
namespace cgpasses {

namespace {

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

// The inside of `group`, below `read`.
void fill(Comp& c, Node* group, Node* read, const Passes& ps) {
    auto add = [&](const std::string& type, const std::string& name, const json& params, double x, double y) {
        Node* n = c.addNode(type, name + "1", params, at(x, y));
        n->group = group->name;
        return n;
    };
    const ChannelSet cs = fileChannels(read);
    std::string alpha = channelIndex(cs, "A") >= 0 ? "1:A" : "white";
    for (auto& ch : layers::channelsIn(cs, ps.combined))
        if (!ps.combined.empty() && layers::colourRank(ch) == 3) alpha = layerroute::sourceOf(0, ch);
    // a pass on its own as the main picture; nothing else goes along, which keeps the tree quick
    auto pass = [&](const std::string& layer, double x, double y) {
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
        Node* n = add("LayerRouter", name, {{"layers", json::array({{{"name", "rgba"}, {"channels", chans}}})}, {"others", "drop"}}, x, y);
        c.setInput(n, 0, read);
        return n;
    };
    auto merge = [&](const std::string& name, const char* op, Node* b, Node* a, double x, double y) {
        Node* n = add("Merge", name, {{"operation", op}, {"channels", "rgb"}}, x, y);
        c.setInput(n, 0, b);
        c.setInput(n, 1, a);
        return n;
    };
    constexpr double kCol = 160, kTop = 220, kRow = 100;
    double x = 0;
    Node* sum = nullptr;
    const double sumY = kTop + 3 * kRow;
    int k = 0;
    auto addToSum = [&](const std::string& name, Node* n) {
        const double nx = n->ui.value("x", 0.0);
        if (sum) sum = merge("Plus" + name, "plus", sum, n, nx, sumY + kRow * 0.6 * k++);
        else sum = n;
    };
    for (const Part& p : ps.parts) {
        Node* n = pass(p.light[0], x, kTop);
        const double x0 = x;
        x += kCol;
        for (size_t i = 1; i < p.light.size(); ++i, x += kCol)
            n = merge(p.name + "Light", "plus", n, pass(p.light[i], x, kTop), x0, kTop + kRow * (double)i);
        if (!p.colour.empty()) {
            n = merge(p.name, "multiply", n, pass(p.colour, x, kTop), x0, kTop + kRow * 2);
            x += kCol;
        }
        addToSum(p.name, n);
    }
    if (!ps.combined.empty()) {
        Node* rest = add("PassRemainder", "Rest", {{"view_layer", ps.viewLayer}}, x, kTop);
        c.setInput(rest, 0, read);
        addToSum("Rest", rest);
        x += kCol;
    }
    read->ui["x"] = std::round((x - kCol) / 2);
    read->ui["y"] = 0;
    // the picture, with the render's other layers
    const double endY = sumY + kRow * 0.6 * k + 40;
    // (round the outside, clear of the tree)
    Node* over = add("Dot", "Dot", json::object(), x + 50, 100);
    c.setInput(over, 0, read);
    Node* dot = add("Dot", "Dot", json::object(), x + 50, endY - 40);
    c.setInput(dot, 0, over);
    json rgba = json::array({{"red", "2:R"}, {"green", "2:G"}, {"blue", "2:B"}, {"alpha", "2:A"}});
    Node* all = add("LayerRouter", "Recombined", {{"layers", json::array({{{"name", "rgba"}, {"channels", rgba}}})}, {"others", "keep"}},
                    sum->ui.value("x", 0.0), endY);
    c.setInput(all, 0, dot);
    c.setInput(all, 1, sum);
    Node* out = add("Output", "Output", json::object(), sum->ui.value("x", 0.0), endY + kRow);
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

std::vector<std::string> changedPasses(const Node* group, const ChannelSet& file) {
    std::vector<std::string> r;
    if (!isBlenderRead(group) || file.empty()) return r;
    std::set<std::string> want, used;
    for (const Part& p : passesOf(file, group->ui.value("blender_read", "")).parts) {
        want.insert(p.light.begin(), p.light.end());
        if (!p.colour.empty()) want.insert(p.colour);
    }
    for (auto& n : group->comp->nodes) {
        if (n->group != group->name || n->type != "LayerRouter" || !n->input(0) || n->input(0)->type != "Read") continue;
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
    ChannelSet channels(Engine&, double) override { return rgbaChannels(); }
    void render(RenderArgs& a, Image& out) override {
        std::fill(out.data.begin(), out.data.end(), 0.0f);
        if (!input(0)) return;
        const ImagePtr in = a.fetch(input(0), a.region);
        const cgpasses::Passes ps = cgpasses::passesOf(in->channels, params.str("view_layer", ""));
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
