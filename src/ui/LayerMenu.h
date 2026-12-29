// The lists that offer layers and channels, the same in every panel. A CG render brings dozens: the
// layers of a view layer stand under its name, Cryptomatte levels in a menu of their own, and a long
// list of channels opens layer by layer. Call these inside an open combo or popup.
#pragma once

#include <string>
#include <vector>

#include "core/Layers.h"
#include "imgui.h"

namespace strata::ui {

// Layers to pick from. True when one was picked (`out`).
inline bool layerItems(const std::vector<std::string>& ls, const std::string& current, std::string& out) {
    bool picked = false;
    auto item = [&](const std::string& l, const std::string& text) {
        ImGui::PushID(l.c_str());
        if (ImGui::Selectable(text.c_str(), l == current)) out = l, picked = true;
        ImGui::PopID();
    };
    std::vector<std::string> groups = {""}, crypto;
    for (auto& l : ls) {
        const std::string g = layers::groupOf(l);
        if (layers::isCryptoLevel(l)) crypto.push_back(l);
        else if (std::find(groups.begin(), groups.end(), g) == groups.end()) groups.push_back(g);
    }
    for (auto& g : groups) {
        if (!g.empty()) ImGui::SeparatorText(g.c_str());
        for (auto& l : ls)
            if (!layers::isCryptoLevel(l) && layers::groupOf(l) == g) item(l, layers::shortName(l));
    }
    if (!crypto.empty()) {
        ImGui::Separator();
        if (ImGui::BeginMenu("Cryptomatte")) {
            for (auto& l : crypto) item(l, layers::label(l, ls));
            ImGui::EndMenu();
        }
    }
    return picked;
}

// Channels to pick from, `text` naming the plain ones ("rgba.red"). A short list is flat.
template <class Text>
bool channelItems(const ChannelSet& cs, const std::string& current, std::string& out, Text text) {
    bool picked = false;
    auto item = [&](const std::string& c, const std::string& t) {
        ImGui::PushID(c.c_str());
        if (ImGui::Selectable(t.c_str(), c == current)) out = c, picked = true;
        ImGui::PopID();
    };
    ChannelSet plain = layers::channelsIn(cs, "rgba");
    layers::sortChannels(plain);
    for (auto& c : plain) item(c, text(c));
    const std::vector<std::string> ls = layers::layersIn(cs);
    const bool nested = cs.size() > 20;
    std::string group;
    for (const bool crypto : {false, true}) {
        if (crypto && nested) {
            if (std::none_of(ls.begin(), ls.end(), layers::isCryptoLevel)) break;
            ImGui::Separator();
            if (!ImGui::BeginMenu("Cryptomatte")) break;
        }
        for (auto& l : ls) {
            if (layers::isCryptoLevel(l) != crypto) continue;
            ChannelSet part = layers::channelsIn(cs, l);
            layers::sortChannels(part);
            if (!nested) {
                for (auto& c : part) item(c, c);
                continue;
            }
            if (const std::string g = layers::groupOf(l); !crypto && g != group) {
                ImGui::SeparatorText(g.empty() ? "layers" : g.c_str());
                group = g;
            }
            const std::string name = crypto ? layers::label(l, ls) : layers::shortName(l);
            if (part.size() == 1) {
                item(part[0], name + "." + layers::channelOf(part[0]));
                continue;
            }
            ImGui::PushID(l.c_str());
            if (ImGui::BeginMenu(name.c_str())) {
                for (auto& c : part) item(c, layers::channelOf(c));
                ImGui::EndMenu();
            }
            ImGui::PopID();
        }
        if (crypto && nested) ImGui::EndMenu();
    }
    return picked;
}

}  // namespace strata::ui
