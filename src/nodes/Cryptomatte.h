// Cryptomatte (the open spec Blender, Arnold, Redshift, V-Ray... write): each
// layer `<name>00`, `<name>01`, ... holds two (id, coverage) pairs in R G / B A,
// ranked by coverage. An id is the MurmurHash3 of the object / material name,
// as a float. EXR headers carry manifests (name -> id); Welder keeps every one
// it reads in a registry, so picked ids show their names.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "../core/Image.h"
#include "../core/Node.h"

namespace strata::crypto {

uint32_t murmur3(const std::string& s, uint32_t seed = 0);
float idOf(const std::string& name);  // the float id the spec gives a name
uint32_t bitsOf(float id);
std::string hexOf(float id);          // 8 hex digits, as in manifests

// Matte list entries: names, or raw ids as <hex> (written when a picked id has no name).
std::vector<std::string> splitList(const std::string& list);
std::string joinList(const std::vector<std::string>& items);
bool entryId(const std::string& entry, float& id);

// The manifests in EXR metadata (cryptomatte/<key>/name, .../manifest).
void registerMetadata(const std::map<std::string, std::string>& md);
std::string nameFor(float id);  // the manifest name, or <hex>
std::vector<std::pair<std::string, float>> knownNames(const std::string& layer = "");

// The layer's channels in order: <layer>00.R G B A, <layer>01..., present in `cs`.
struct Layer {
    std::vector<int> id, cov;  // channel indices, one per rank
};
// view: only the one in that view layer ("" or "any": the first there is).
Layer findLayer(const ChannelSet& cs, const std::string& layer, const std::string& view = "");
// The cryptomatte layers in `cs`, by the names `layer` takes (cryptoobject, Redshift's cryptoMesh...).
std::vector<std::string> layerNames(const ChannelSet& cs, const std::string& view = "");
// The view layers that have cryptomattes (ViewLayer.CryptoObject00.R: "ViewLayer").
std::vector<std::string> viewLayers(const ChannelSet& cs);
// The layers the node's `layer` means: that one, or with "all" each there is. Empty: none in `cs`.
std::vector<Layer> layersFor(const ChannelSet& cs, const std::string& layer, const std::string& view = "");
// The channels a Cryptomatte adds for its output (channel, the matte list entry in it or "" for all of them
// together).
std::vector<std::pair<std::string, std::string>> matteChannels(const Params& p);
// The picture "premultiplied rgba" cuts out: the layer whose R, G and B it reads ("" : the main one). By the node's
// `picture`, or on "auto" the Combined of the view layer it picks ids by.
std::string pictureLayer(const ChannelSet& cs, const Params& p);
// The id covering pixel `px` most (0 coverage: none).
bool topId(const float* px, const Layer& L, float& id);

}  // namespace strata::crypto
