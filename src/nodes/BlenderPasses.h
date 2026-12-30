// BlenderRead: a Blender (or other CG) multilayer render as a group, with its light passes put back
// together inside. Not a node that renders: making one builds an ordinary Group,
//
//   Read -> one LayerRouter a pass -> (direct + indirect) * colour ... + the rest -> Output
//
// so every pass can be graded on its way to the picture. What the group's Output is wired to is what
// comes out, with every other layer of the render (depth, normals, Cryptomatte) along.
// The group's ui["blender_read"] holds the view layer it was built from.
#pragma once

#include <string>
#include <vector>

#include "core/Comp.h"

namespace strata::cgpasses {

// One part of the light: the sum of `light`, times `colour` when there is one. Full layer names.
struct Part {
    std::string name;  // "Diffuse"
    std::vector<std::string> light;
    std::string colour;
};
struct Passes {
    std::string viewLayer;
    std::string combined;  // the finished picture's layer, or empty
    std::vector<Part> parts;
};

// The view layers of a render that hold light passes, in order ("" for passes with no view layer).
std::vector<std::string> viewLayers(const ChannelSet& cs);
// The light passes of one, under the names of Blender 2.8 to 5 ("DiffDir", "Diffuse Direct").
Passes passesOf(const ChannelSet& cs, const std::string& viewLayer);

bool isBlenderRead(const Node* n);
// The Read inside a group made here, or null.
Node* readOf(const Node* group);

// Builds the group. `read`: the Read's params (file ...). Null, with nothing made and why in `err`,
// when the file can't be read or has no light passes.
Node* build(Comp& c, const json& read, const std::string& name, const json& ui, const std::string& level, std::string* err);
// Builds the inside again for another view layer or a render with other passes. What was changed in
// there goes. False (nothing changed) as above.
bool rebuild(Comp& c, Node* group, const std::string& viewLayer, std::string* err);
// The passes the nodes inside read that the file hasn't got, and its passes nothing inside reads.
// The LayerRouter in there that leaves out the file's other view layers (null: it has only one).
Node* viewLayerSwitch(const Node* group);
std::vector<std::string> changedPasses(const Node* group, const ChannelSet& file);

}  // namespace strata::cgpasses
