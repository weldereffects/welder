// The look: every colour and style choice Preferences > Colours can change. Each built-in theme
// (Graphite, Forge, Midnight, Neutral, Linux) is a starting look; what the user changes is saved
// over it in the settings ("ui_look"), and a look can be saved under a name as a preset (a small
// .json file in the config folder's "looks" folder, so presets can be shared).
#pragma once

#include <map>
#include <string>
#include <vector>

#include "core/Params.h"  // json

namespace strata::ui {

struct Look {
    std::string base = "graphite";  // the palette it starts from (Theme.cpp)
    // Interface
    float brightness = -1;  // the panels' grey, 0-1 (-1: the palette's own); fields, bars and buttons follow
    float contrast = 1;     // how far fields, bars and buttons sit from the panel grey
    int accent = -1, text = -1, canvas = -1, viewerBg = -1;  // 0xRRGGBB; -1: the palette's
    bool compact = false;      // tighter rows and padding (more knobs on screen)
    bool square = false;       // square corners; knob groups as flat boxes instead of rounded cards
    bool labelsRight = false;  // knob labels right-aligned against their fields
    bool buttonsRight = false; // OK / Cancel in the dialog's right corner
    // Node graph
    bool gridDots = true;
    std::string tiles = "strip";    // "strip": the node's colour along its top; "underline": along its bottom;
                                    // "solid": the whole tile; "outline": its edge
    std::string shape = "rounded";  // rounded, square, pill, bevel
    std::string nodeText = "auto";  // auto (dark on light tiles), light, dark
    bool tintPipes = true;          // pipes take the colour of the node they come from
    int pipe = -1, maskPipe = -1;   // 0xRRGGBB when not tinted; -1: light grey
    std::map<std::string, int> nodeColors;  // a category ("Merge") or a node type ("Read") -> 0xRRGGBB
    // Viewer and panels
    bool viewerRows = true;   // the viewer toolbar as two rows (every theme's default): channels / display left, proxy / res / pause right,
                              // then gain / gamma / saturation sliders
    bool fitPanels = false;   // floating property windows open wide and tall enough for all their knobs
    bool raised = false;       // fields and buttons drawn raised (a light edge, a dark shadow): old-desktop 3D frames
    std::string font = "default";  // "pixel": the blocky bitmap font everywhere
    bool curvedPipes = false;  // picking the theme turns on Node Graph > Curved pipes (App::curvedPipes)

    bool operator==(const Look& o) const;
};

// What picking a built-in theme also sets outside the look (Linux: new nodes join on A; a theme with
// curved pipes: Node Graph > Curved pipes). Defined in Shell.cpp, where the App is.
// The look in use (applyTheme / applyLook set the ImGui style and theme() from it).
Look& look();
// A built-in theme's look ("graphite" when unknown).
Look builtinLook(const std::string& name);
json lookToJson(const Look& l);
// Values missing from j keep the base theme's (j["base"]).
Look lookFromJson(const json& j);
// Sets the ImGui style and theme() from look(). Call between frames.
void applyLook();

// A node's tile colour (ImU32): the look's colour for its type, else for its category, else the
// category's own.
unsigned int lookNodeColor(const std::string& type, const std::string& category);
// The categories Welder colours nodes by, in a sensible order.
const std::vector<std::string>& nodeCategories();
// Light or dark text for a tile of this colour (look().nodeText).
unsigned int tileTextFor(unsigned int fill);

// Saved presets (the config folder's "looks" folder).
std::string lookPresetDir();
std::vector<std::string> lookPresetNames();
bool saveLookPreset(const std::string& name, std::string* err = nullptr);
bool loadLookPreset(const std::string& name, std::string* err = nullptr);  // into look()
bool deleteLookPreset(const std::string& name);
bool exportLook(const std::string& path, std::string* err = nullptr);
// Reads a look file into look() and saves it as a preset named after the file; returns the name ("" on failure).
std::string importLook(const std::string& path, std::string* err = nullptr);

std::string colorHex(int rgb);  // "#RRGGBB"
// The theme's own panel grey, 0-1 (where the brightness slider starts).
float paletteBrightness(const std::string& base);

}  // namespace strata::ui
