// LayerRouter's properties: the layers it puts out, one a row, each with a name and where it comes
// from. A row opens to its channels, which can each come from anywhere. Below, the layers of input 1
// that pass through, each with a box to drop it. The params and the edits are in nodes/LayerRoute.h.
#include <algorithm>
#include <cstdio>
#include <set>

#include "LayerMenu.h"
#include "PanelKit.h"
#include "Panels.h"
#include "nodes/LayerRoute.h"

namespace strata::ui {

namespace {

using layerroute::Layer;
using layerroute::Table;

struct Input {
    int index = 0;  // from 0
    std::string node;
    ChannelSet channels;
};

// "2: diffuse.red" for a source.
std::string sourceText(const std::string& s) {
    const layerroute::Source src = layerroute::parseSource(s);
    if (src.input < 0) return src.constant != 0 ? "white" : "black";
    static const char* names[] = {"rgba.red", "rgba.green", "rgba.blue", "rgba.alpha"};
    const bool plain = src.channel.find('.') == std::string::npos;
    const int k = layerroute::rank(src.channel);
    return std::to_string(src.input + 1) + ": " + (plain && k < 4 ? std::string(names[k]) : src.channel);
}

// What a row reads: "2: diffuse" when it's all one layer, else "mixed".
std::string rowText(const Layer& l, const std::vector<Input>& ins) {
    auto name = [&](const layerroute::Source& s) {  // (short: the row is narrow)
        for (auto& in : ins)
            if (in.index == s.input) return layers::label(shuffle::layerOf(s.channel), layers::layersIn(in.channels));
        return shuffle::layerOf(s.channel);
    };
    std::string r;
    for (auto& [c, s] : l.channels) {
        const layerroute::Source src = layerroute::parseSource(s);
        const std::string t = src.input < 0 ? sourceText(s) : std::to_string(src.input + 1) + ": " + name(src);
        if (!r.empty() && t != r) return "mixed";
        r = t;
    }
    return r.empty() ? "no channels" : r;
}

// A name field: true once it's been edited, with the new text in `v`.
bool nameField(const char* id, std::string& v, float width) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "%s", v.c_str());
    ImGui::SetNextItemWidth(width);
    ImGui::InputText(id, buf, sizeof buf, ImGuiInputTextFlags_AutoSelectAll);
    if (!ImGui::IsItemDeactivatedAfterEdit() || v == buf) return false;
    v = buf;
    return true;
}

// An input's heading in a menu: "1  Read3".
std::string inputText(const Input& in) { return std::to_string(in.index + 1) + "  " + in.node; }

}  // namespace

void drawLayerRouterPanel(App& app, Node* n) {
    const std::string name = n->name;
    std::vector<Input> ins;
    bool reading = false;
    for (int i = 0; i < (int)n->inputs.size(); ++i)
        if (Node* x = n->input((size_t)i)) {
            bool ready = true;
            Input in{i, x->name, app.channelsOf(x->name, &ready)};
            reading = reading || (!ready && in.channels.empty());
            ins.push_back(std::move(in));
        }
    const Input* first = !ins.empty() && ins[0].index == 0 ? &ins[0] : nullptr;
    const Table t = layerroute::read(n->params);
    auto save = [&](const Table& to) {
        app.checkpoint();
        app.edit([name, to](Comp& c) {
            if (Node* x = c.find(name)) {
                layerroute::write(x->params, to);
                x->paramsChanged();
            }
        });
    };
    // which rows are open: by node and layer name, for this session
    static std::set<std::string> open;
    if (reading) ImGui::TextDisabled("reading channels...");

    const float button = ImGui::GetFrameHeight(), gap = 6;
    ImGui::TextDisabled("output layers");
    if (t.layers.empty()) ImGui::TextDisabled("none yet: input 1 passes through. Add a layer, or edit one below.");
    for (size_t i = 0; i < t.layers.size(); ++i) {
        const Layer& l = t.layers[i];
        ImGui::PushID((int)i);
        const std::string key = name + "/" + l.name;
        const bool isOpen = open.count(key) > 0;
        if (ImGui::ArrowButton("##open", isOpen ? ImGuiDir_Down : ImGuiDir_Right)) {
            if (isOpen) open.erase(key);
            else open.insert(key);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("its channels");
        ImGui::SameLine(0, gap);
        const float rest = ImGui::GetContentRegionAvail().x - button - gap * 4 - ImGui::CalcTextSize("from").x;
        std::string v = l.name;
        if (nameField("##name", v, std::max(60.0f, rest * 0.45f))) {
            Table to = t;
            if (layerroute::rename(to, i, v)) {
                if (isOpen) open.erase(key), open.insert(name + "/" + to.layers[i].name);
                if (const std::string typed = layerroute::cleanName(v); to.layers[i].name != typed)
                    app.message(name + ": \"" + typed + "\" already means something in the channel lists; named " + to.layers[i].name);
                save(to);
            } else if (layerroute::cleanName(v) != l.name) {
                app.message(name + ": there's already a layer called " + layerroute::cleanName(v));
            }
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("The layer's name. \"rgba\" is the main picture.");
        ImGui::SameLine(0, gap);
        ImGui::AlignTextToFramePadding();
        ImGui::TextDisabled("from");
        ImGui::SameLine(0, gap);
        ImGui::SetNextItemWidth(std::max(60.0f, rest * 0.55f));
        if (kit::beginComboFlat("##from", rowText(l, ins).c_str(), ImGuiComboFlags_HeightLargest)) {
            for (auto& in : ins) {
                ImGui::PushID(in.index);
                ImGui::SeparatorText(inputText(in).c_str());
                if (std::string src; layerItems(layerroute::layersIn(in.channels), "", src)) {
                    Table to = t;
                    layerroute::setSource(to.layers[i], in.index, src, in.channels);
                    save(to);
                }
                ImGui::PopID();
            }
            if (ins.empty()) ImGui::TextDisabled("connect an input first");
            ImGui::EndCombo();
        }
        ImGui::SameLine(0, gap);
        if (ImGui::Button("x", ImVec2(button, 0))) {
            Table to = t;
            to.layers.erase(to.layers.begin() + (long)i);
            save(to);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("take this layer off the list");
        if (isOpen) {
            ImGui::Indent(button + gap);
            for (size_t k = 0; k < l.channels.size(); ++k) {
                ImGui::PushID((int)k);
                const auto& [ch, src] = l.channels[k];
                const float cr = ImGui::GetContentRegionAvail().x - button - gap * 4 - ImGui::CalcTextSize("from").x;
                std::string cv = ch;
                if (nameField("##ch", cv, std::max(50.0f, cr * 0.35f))) {
                    cv = layerroute::cleanName(cv);
                    const bool taken = std::any_of(l.channels.begin(), l.channels.end(), [&](const auto& c) { return c.first == cv; });
                    if (!cv.empty() && !taken) {
                        Table to = t;
                        to.layers[i].channels[k].first = cv;
                        save(to);
                    }
                }
                ImGui::SameLine(0, gap);
                ImGui::AlignTextToFramePadding();
                ImGui::TextDisabled("from");
                ImGui::SameLine(0, gap);
                ImGui::SetNextItemWidth(std::max(70.0f, cr * 0.65f));
                if (kit::beginComboFlat("##src", sourceText(src).c_str(), ImGuiComboFlags_HeightLargest)) {
                    std::string pick;
                    for (auto& in : ins) {
                        ImGui::PushID(in.index);
                        ImGui::SeparatorText(inputText(in).c_str());
                        const layerroute::Source now = layerroute::parseSource(src);
                        if (std::string c2; channelItems(in.channels, now.input == in.index ? now.channel : "", c2, [](const std::string& c) {
                                static const char* names[] = {"rgba.red", "rgba.green", "rgba.blue", "rgba.alpha"};
                                return layerroute::rank(c) < 4 ? std::string(names[layerroute::rank(c)]) : c;
                            }))
                            pick = layerroute::sourceOf(in.index, c2);
                        ImGui::PopID();
                    }
                    ImGui::Separator();
                    if (ImGui::Selectable("black", src == "black")) pick = "black";
                    if (ImGui::Selectable("white", src == "white")) pick = "white";
                    ImGui::EndCombo();
                    if (!pick.empty() && pick != src) {
                        Table to = t;
                        to.layers[i].channels[k].second = pick;
                        save(to);
                    }
                }
                ImGui::SameLine(0, gap);
                if (ImGui::Button("x", ImVec2(button, 0))) {
                    Table to = t;
                    to.layers[i].channels.erase(to.layers[i].channels.begin() + (long)k);
                    save(to);
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("take this channel off the layer");
                ImGui::PopID();
            }
            if (ImGui::SmallButton("+ channel")) {
                Table to = t;
                auto& cs = to.layers[i].channels;
                std::string cn;
                auto taken = [&](const std::string& s) { return std::any_of(cs.begin(), cs.end(), [&](const auto& c) { return c.first == s; }); };
                for (const char* c : {"red", "green", "blue", "alpha"})
                    if (cn.empty() && !taken(c)) cn = c;
                for (int q = 1; cn.empty(); ++q)
                    if (!taken("channel" + std::to_string(q))) cn = "channel" + std::to_string(q);
                cs.emplace_back(cn, "black");
                save(to);
            }
            ImGui::Unindent(button + gap);
        }
        ImGui::PopID();
    }

    // ---- adding
    if (ImGui::Button("+ layer")) ImGui::OpenPopup("##addlayer");
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Add an output layer: a layer of any input, all of an input's, or an empty one");
    if (ImGui::BeginPopup("##addlayer")) {
        auto addFrom = [&](Table& to, const Input& in, const std::string& src) {
            // rgba of a second picture is a new layer, named after its node; other layers keep their name
            const std::string want = src == "rgba" && in.index > 0 ? layerroute::cleanName(in.node) : src;
            Layer l{layerroute::freeName(to, want), layerroute::channelsFrom(in.index, src, in.channels)};
            open.erase(name + "/" + l.name);
            to.layers.push_back(std::move(l));
        };
        for (auto& in : ins) {
            ImGui::PushID(in.index);
            if (ImGui::BeginMenu(inputText(in).c_str(), !in.channels.empty())) {
                const auto ls = layerroute::layersIn(in.channels);
                if (ls.size() > 1) {
                    if (ImGui::MenuItem("all its layers")) {
                        Table to = t;
                        for (auto& l : ls) addFrom(to, in, l);
                        save(to);
                    }
                    ImGui::Separator();
                }
                if (std::string l; layerItems(ls, "", l)) {
                    Table to = t;
                    addFrom(to, in, l);
                    save(to);
                }
                ImGui::EndMenu();
            }
            ImGui::PopID();
        }
        if (!ins.empty()) ImGui::Separator();
        if (ImGui::MenuItem("empty layer")) {
            Table to = t;
            Layer l{layerroute::freeName(to, "layer"), {}};
            for (const char* c : {"red", "green", "blue", "alpha"}) l.channels.emplace_back(c, "black");
            open.insert(name + "/" + l.name);
            to.layers.push_back(std::move(l));
            save(to);
        }
        ImGui::EndPopup();
    }

    // ---- what else comes through
    ImGui::Spacing();
    bool keep = t.keepOthers;
    if (kit::checkbox("pass input 1's other layers", &keep)) {
        Table to = t;
        to.keepOthers = keep;
        save(to);
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Off: only the layers listed above come out");
    if (!keep || !first) return;
    const auto ls = layerroute::layersIn(first->channels);
    // the layers of a CG render's view layer stand under it, with one box for all of them (#245)
    std::vector<std::string> groups = {""};
    for (auto& l : ls)
        if (const std::string g = layers::groupOf(l); std::find(groups.begin(), groups.end(), g) == groups.end()) groups.push_back(g);
    static std::set<std::string> folded;
    for (auto& g : groups) {
    if (!g.empty()) {
        ImGui::PushID(g.c_str());
        const std::string key = name + "/" + g;
        const bool shut = folded.count(key) > 0;
        if (ImGui::ArrowButton("##fold", shut ? ImGuiDir_Right : ImGuiDir_Down)) {
            if (shut) folded.erase(key);
            else folded.insert(key);
        }
        ImGui::SameLine();
        int on = 0, all = 0;
        for (auto& l : ls)
            if (layers::groupOf(l) == g && !t.replaces(l)) ++all, on += !t.dropped(l);
        bool pass = on > 0;
        ImGui::BeginDisabled(all == 0);
        ImGui::PushItemFlag(ImGuiItemFlags_MixedValue, on > 0 && on < all);
        if (kit::checkbox(g.c_str(), &pass)) {
            Table to = t;
            for (auto& l : ls)
                if (layers::groupOf(l) == g) to.undrop(l, ls);
            if (on == all) to.drop.push_back(g);
            save(to);
        }
        ImGui::PopItemFlag();
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("All the layers of this view layer (%d of %d pass)", on, all);
        ImGui::PopID();
        if (shut) continue;
    }
    for (auto& l : ls) {
        if (layers::groupOf(l) != g) continue;
        ImGui::PushID(l.c_str());
        ImGui::Indent(g.empty() ? button : 2 * button);
        const bool replaced = t.replaces(l);
        bool pass = !replaced && !t.dropped(l);
        ImGui::BeginDisabled(replaced);
        if (kit::checkbox(layers::shortName(l).c_str(), &pass)) {
            Table to = t;
            if (pass) to.undrop(l, ls);
            else to.drop.push_back(l);
            save(to);
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (replaced) {
            ImGui::AlignTextToFramePadding();
            ImGui::TextDisabled("(replaced above)");
        } else {
            if (ImGui::Button("edit")) {
                Table to = t;
                to.layers.push_back({l, layerroute::channelsFrom(0, l, first->channels)});
                to.undrop(l, ls);
                save(to);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Put %s on the list above, to rename or rewire it", l.c_str());
        }
        ImGui::Unindent(g.empty() ? button : 2 * button);
        ImGui::PopID();
    }
    }
}

}  // namespace strata::ui
