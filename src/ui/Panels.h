// Panels of the editor window. Each draw* function renders one dockable window.
#pragma once

#include <array>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "core/Deep.h"
#include "core/Schema.h"
#include "Look.h"
#include "App.h"
#include "nodes/Roto.h"
#include "ViewerGL.h"
#include "imgui.h"

namespace strata::tmscene {
struct Object;
}

namespace strata::ui {

// Themes (ui/Theme.cpp): the ImGui style plus the colours Welder draws by hand. applyTheme()
// sets both; theme() holds the hand-drawn ones (ImU32) and the fonts.
struct ThemeColors {
    std::string name = "forge";
    float uiScale = 1.0f;               // the display's content scale (set once at start)
    unsigned int canvas = 0xFF1F1E1E;   // node graph background
    unsigned int viewerBg = 0xFF1A1A1A; // around the image
    unsigned int accent = 0xFF46C4FF;   // selection, the active thing
    unsigned int accentDim = 0x4646C4FF;
    unsigned int card = 0xFF3A3A3A;     // grouped knobs, toolbar segments
    unsigned int cardBorder = 0xFF1C1C1C;
    unsigned int frame = 0xFF242424;
    unsigned int grid = 0xFF303030;     // graph dots
    unsigned int tile = 0xFF383838;     // node tile body
    unsigned int tileText = 0xFFEAEAEA;
    unsigned int text = 0xFFD6D6D6, muted = 0xFF8C8C8C, value = 0xFFF0F0F0;
    unsigned int icon = 0xFFC0C0C0;     // toolbar line icons
    unsigned int segment = 0xFF242424, segmentOn = 0xFF484848;
    unsigned int bg = 0xFF282828;
    float rounding = 1.0f;      // corner radius factor: 0 = square (Look::square)
    ImFont* regular = nullptr;  // labels, menus (the default font)
    ImFont* medium = nullptr;   // values, names, headers
    ImFont* small = nullptr;    // uppercase section headers, captions
    ImFont* pixel = nullptr;    // the blocky bitmap font (Look::font "pixel" puts it in place of the three above)
    ImFont *regular0 = nullptr, *medium0 = nullptr, *small0 = nullptr;  // the three as loaded
};
ThemeColors& theme();
// Put the next popup window centred on the mouse when it opens (the main window's centre when
// the mouse isn't over Welder), clamped so it stays on that monitor (#152: the quit prompt
// used to appear wherever ImGui last left it).
void nextPopupAtMouse();
// the theme's accent at an alpha (0-255)
inline unsigned int themeAccent(int alpha = 255) { return (theme().accent & 0x00FFFFFFu) | ((unsigned int)alpha << 24); }
const std::vector<std::string>& themeNames();
std::string themeLabel(const std::string& name);
// A node category's line icon, centred on c, about 2s across.
void categoryIcon(ImDrawList* dl, const std::string& cat, ImVec2 c, float s, unsigned int col);
// Switches to a built-in theme's look (the same theme again keeps the user's changes) and applies it.
void applyTheme(const std::string& name);  // also re-reads STRATA_PREVIEW_THEME (screenshots)

struct ViewerState {
    unsigned int tex = 0;
    int texW = 0, texH = 0;
    Box texBounds;        // pixels (at texScale) the texture covers
    double texScale = 1;
    uint64_t shownSerial = 0;
    ViewResult res;
    bool dirtyTexture = false;
    std::string layer = "rgba";
    std::vector<std::string> layers = {"rgba"};
    std::string solo;     // one channel on its own, by its full name, where the R G B A switches can't say it (#241)
    std::vector<std::string> channelNames;  // of the picture shown
    bool fullRes = false;
    bool roiOn = false;   // render only inside `roi` (#126)
    bool parOn = true;    // show the image's pixel aspect (anamorphic footage unsqueezed, #126)
    Box roi;              // full-res pixels
    Box reqRegion;        // last region requested from the renderer (full-res pixels)
    double reqScale = 0;
    bool reqRoi = false;  // reqRegion was asked for with the ROI on (#126)
    float zoom = 1.0f;
    ImVec2 pan = {0, 0};  // image coordinate at the viewport centre
    bool fitPending = true;
    bool checkOnScreen = false;  // a new node is shown: fit only if it would be off screen
    int channel = 0;      // 0 RGBA, 1 R, 2 G, 3 B, 4 A, 5 luminance
    float fstop = 0.0f;
    float gamma = 1.0f;
    float saturation = 1.0f;  // the view's saturation (shader)
    float rowRightW[2] = {0, 0};  // Look::viewerRows: the right-aligned groups' widths last frame
    bool hovered = false;
    bool matte = false;      // M
    bool overlays = true;    // Q: shapes, handles, trackers, format / bbox lines
    bool openSettings = false;  // S: viewer settings popup
    ImVec2 viewSize = {800, 450};
    // A/B compare, from the Viewer node: "off", "wipe", "over", "under", "minus", "difference",
    // "side by side", "above / below". B has its own texture; the display shader combines the two.
    unsigned int texB = 0;
    int texBW = 0, texBH = 0;
    std::string compare = "off";
    ImVec2 wipeC = {0, 0};   // wipe centre (full-res image pixels)
    float wipeAngle = 0;     // degrees: 0 = a vertical line, B on the right
    float wipeMix = 1;       // how much B shows on its side
    int wipeDrag = 0;        // 1 dragging the centre, 2 the rotate handle
    bool hasB = false;       // texB holds the B image
    // A deep node's samples under the cursor, listed once it rests on a pixel for a moment
    bool deepReadout = true;
    int deepX = 0, deepY = 0;
    double deepFrame = 0, deepSince = 0;
    uint64_t deepContent = 0;
    std::string deepNode;
    bool deepAsked = false;
    DeepPtr deepAt;
    // Pixel Analyzer (its panel open: Shift+Ctrl+drag a box in the viewer)
    // Follow a Tracker: the view moves with the track (stabilised viewing while painting)
    std::string follow;
    std::string followPoint;       // one of its points, by name ("": the tracker's own solve)
    double followRef[2] = {0, 0};  // the view centre, in the tracker's reference frame (or from the point)
    double followFrame = 0;        // the frame and view centre Follow last set, to tell a pan since
    ImVec2 followPan;
    ImVec2 screenCentre;           // where the view's centre is on screen (scripted tests)
    Box analyzeBox;  // full-res pixels
    bool analyzeDrag = false;
    ImVec2 analyzeStart;
};

// The Viewer's 3D mode (Tab): Maya-style navigation and manipulators.
struct View3DState {
    bool on = false;                // 3D mode chosen with Tab / the toolbar
    bool force2D = false;           // Tab back to 2D while viewing a 3D node
    std::string view = "persp";     // "persp", "top", "front", "side", or a camera node's name
    double coi[3] = {0, 0, 0};      // persp: centre of interest
    double dist = 14, yaw = 35, pitch = -22;  // persp: distance and angles (degrees)
    double focal = 35;              // persp lens (mm on a 36 mm back)
    struct Ortho {
        double cx = 0, cy = 0, width = 24;  // centre (view plane) and width in units
    } ortho[3];                     // top, front, side
    int display = 6;                // 4 wireframe, 5 shaded, 6 textured
    enum class Tool { Select, Move, Rotate, Scale, Points, Card } tool = Tool::Move;  // Points / Card: a Scene3D's
    bool localSpace = false;        // move / rotate along the object's own axes (L)
    bool quad = false;              // four views: top, persp, side, camera
    int quadActive = 0;             // the view under the mouse / being dragged in
    bool lasso = false;             // the Points tool draws a lasso, not a box
    std::vector<ImVec2> lassoPts;
    bool cardDrag = false;          // the Card tool: dragging out a card
    ImVec2 cardStart;
    float manipSize = 1.0f;
    bool gizmo2D = false;           // the manipulator is showing in the 2D viewer this frame
    bool showGrid = true, showPoints = true, showCameras = true;
    // interaction
    enum class Nav { None, Tumble, Track, Dolly } nav = Nav::None;
    bool marquee = false;
    ImVec2 marqueeStart;
    int handle = -1;                // manipulator handle being dragged
    bool dragChanged = false;
    std::string dragNode;
    double dragStart[3] = {0, 0, 0};    // translate / rotate / scaling at the start
    double dragRefPoint[3] = {0, 0, 0}; // world point grabbed (move) or start angle (rotate)
    double dragCentre[3] = {0, 0, 0};   // the manipulator's centre when the drag started
    ImVec2 dragMouse;
    double dragParam = 0;
    // dragging a CameraTracker's scene: its transform and the linked nodes' params at the start
    bool dragScene = false;
    bool dragMesh = false;  // dragging an EditMesh's selected points
    json dragSceneStart;
    std::map<std::string, json> dragOrig;
};

struct GizmoEntry {
    std::string name, path;
    bool strata = false;  // .sgizmo (else a .gizmo)
};

struct GraphState {
    ImVec2 pan = {0, 0};   // graph coordinate at the window's top-left
    int readsCreated = 0;  // Reads made from one file browser (placed side by side)
    ImVec2 canvasOrigin = {0, 0}, canvasSize = {0, 0};  // where the graph is on screen (drops land there)
    float zoom = 1.0f;
    bool needsFrame = true;
    enum class Drag { None, Move, Marquee, Pan, FromInput, FromOutput, Resize, Cut, Zoom } drag = Drag::None;
    ImVec2 zoomAnchor;  // Zoom drag: the screen point that stays put
    bool comboZoom = false;  // the Zoom came from middle + left held together (back to a pan when left is let go)
    ImVec2 cutStart;    // Alt+drag: where the cutting line started (screen)
    std::vector<ImVec2> cutPath;  // ... and the path the mouse took since (graph space: it stays put if the graph scrolls)
    std::string level;  // the group shown ("" = the top level)
    ImVec2 resizeOrig;  // backdrop size when a resize started
    ImVec2 dragStartScreen;
    bool autoPanning = false;  // a drag is scrolling the graph at its edge (the UI keeps drawing frames)
    std::map<std::string, ImVec2> moveOrig;
    bool moved = false;
    // a pipe drag started from a node's top / bottom edge: until the mouse has moved a few
    // pixels it is still just a click on that node (selects it, changes no pipes)
    std::string edgeNode;
    bool edgeArmed = false;
    // shaking a dragged node loose (Blender too): direction reversals of the drag, in time
    struct Shake {
        int sx = 0, sy = 0;           // current direction of travel (-1, 0, 1)
        float runX = 0, runY = 0;     // distance travelled since the last reversal (screen px)
        double legX = 0, legY = 0;    // when the current leg began
        std::vector<double> flips;    // when the direction reversed (far enough)
        bool done = false;            // shaken loose already this drag
    } shake;
    std::string dragNode;
    int dragInput = -1;
    bool wireHeld = false;  // a FromInput drag picked from the list of inputs: it follows the mouse until a click
    // snapping while moving: the line the dragged node lines up on (NaN: none) and where the other node is
    float snapX = 0, snapY = 0, snapXTo = 0, snapYTo = 0;
    bool ctrlMadeDot = false;  // a Dot made with Ctrl+drag on a pipe: the Ctrl that made it doesn't stop its snapping
    std::string lastClicked;
    std::vector<std::string> selOrder;  // selection in click order (Y / Shift+Y)
    ImVec2 lastSize = {800, 400};
    ImVec2 mouseGraph = {0, 0};
    bool hovered = false;
    bool openTab = false, openFind = false, openRename = false, openInfo = false, openInputs = false;
    char renameBuf[128] = {0};
    std::string inputsOf, inputsFrom;  // the list of inputs (Shift+I): whose, and the node to put in ("": pick one after)
    bool tabOpen = false;
    char search[64] = {0};
    int searchSel = 0;
    ImVec2 createAt;
    bool createAtValid = false;
    std::vector<GizmoEntry> gizmos;  // listed when a menu opens
    double gizmosListedAt = -1e9;
    // a pipe let go in empty space: the node search opens, and the node made there is wired to it
    // (wireFrom: its input takes this node's output; wireTo/wireToInput: it feeds that input)
    bool wirePending = false;
    std::vector<std::pair<std::string, std::string>> wireSuggest;  // what it lists first: a heading ("": the same one on), the type
    std::string wireFrom, wireTo;
    int wireToInput = -1;

};

// Roto / RotoPaint tools in the viewer (active while such a node's properties are open).
struct RotoState {
    // The viewer's roto tools, in groups as on the toolbar (each group remembers its last tool):
    // select (Q cycles), point tools, shapes (V cycles), and RotoPaint's brushes.
    enum class Tool {
        Select, SelectSplines, SelectPoints, SelectFeather,
        AddPoints, RemovePoints, CuspPoints, SmoothPoints, OpenClose, RemoveFeather,
        Bezier, CuspedBezier, BSpline, Ellipse, Rectangle, CuspedRectangle, OpenSpline,
        Brush, Eraser, Clone, Reveal, Blur, Sharpen, Smear, Dodge, Burn, Repair,
        // Power Roto's own (after RotoPaint's, so the ranges above stay as they are)
        XSpline, Freehand, MagneticFreehand, MagneticReshape, BrushReshape
    } tool = Tool::Bezier;
    Tool lastOf[8] = {Tool::Select, Tool::AddPoints, Tool::Bezier, Tool::Brush, Tool::Clone, Tool::Blur, Tool::Dodge,
                      Tool::MagneticReshape};  // per toolbar group
    // Power Roto: new X-spline points' type (-1 smooth, 0 corner, 1 B-spline); freehand detail (0-1);
    // the magnetic snap's reach and the reshape tools' radius (image pixels); viewer display
    float newXType = -1, freehandDetail = 0.5f, magneticRadius = 8, reshapeRadius = 60;
    bool fillShapes = false, fadeOutline = false, shapeColors = true;
    std::vector<roto::V2> freehandPts;  // the freehand stroke being drawn (image space)
    std::string listFilter;             // the curves list's search
    bool autokey = true;                // edits key the shape at the current frame
    // the tool settings bar: new shapes (draw tools), and how the viewer shows them (select tools)
    float newColor[4] = {1, 1, 1, 1};
    std::string newBlend = "over", newLife = "all";
    float newOpacity = 1, newWidth = 10;  // (width: open splines)
    bool onion = false;
    float onionAmount = 0.5f;
    int onionFrames = 3;
    int onionAfter = -1, onionStep = 1;
    bool timelineSelOnly = false;  // the timeline marks only the selected shapes' keys  // frames ahead (-1: as many as back), every Nth frame
    bool featherLink = true;            // moving a point takes its feather point with it
    bool labelPoints = false, hideCurves = false, hidePoints = false, hideJack = false, hideJackOnMove = false;
    std::string toolNode;       // whose panel the tool was last picked for: another one starts with its own (#245)
    bool overToolbar = false;   // the mouse was on the viewer's tool buttons (last frame)
    // the picture the viewer shows, when 2D transforms lie between the node and it (#273): the node's -> the shown one
    bool viewMapped = false;
    roto::Xf toView, fromView;
    bool paintBare = false;     // the overlays were turned off while painting: every brush picked hides them, until they're back on
    bool autoBare = false;      // a new RotoPaint hid them (#245): they come back with the next node's tools
    bool wasPaint = false, wasOverlays = true;  // (how paintBare knows)
    bool bare = false;  // set by the viewer: Q hid the overlays while a brush is picked - paint on, nothing else drawn (#20)
    std::set<std::pair<int, int>> fsel; // selected feather points (Select Feather Points)
    int flyGroup = -1;                  // toolbar: the group being pressed (held: its menu opens)
    double flyPress = 0;
    std::string node;                   // node the selection belongs to
    std::set<std::pair<int, int>> sel;  // selected (item, point)
    int curShape = -1;                  // item shown in the properties panel
    std::set<int> listSel;              // layers picked in the curves list too (Ctrl / Shift: #20)
    int listAnchor = -1;                // the list's last plain click (Shift selects from it)
    std::set<std::string> folded;       // layers folded up in the curves list ("node/layer")
    // Bezier / B-spline being drawn
    bool drawing = false;
    roto::Pts drawPts;
    // Paint stroke being drawn and brush settings
    std::vector<roto::StrokePt> strokePts;
    // finished strokes, still previewed until the viewer's render has them all (no gap, no flicker).
    // All of them: painting the next stroke before the render caught up used to hide the ones
    // before it until it did (#166).
    // Each goes when the picture in the viewer has it, and not before: a render of the strokes before
    // it, or a quick low-res pass, used to count, and the newest stroke blinked out (#235).
    struct PendingStroke {
        json stroke;
        double t = 0;        // when it was let go
        uint64_t edits = 0;  // the edit that added it (0: not in the comp yet)
    };
    std::vector<PendingStroke> pendingStrokes;
    float brushColor[4] = {1, 1, 1, 1};
    std::string brushRange = "all";        // dodge / burn: all, shadows, midtones, highlights
    float brushSize = 25, brushHardness = 0.2f, brushOpacity = 1;
    // new strokes' settings (the tool settings bar)
    double brushAspect = 1;  // the picture's pixel aspect: new strokes are round on the picture as shown
    float brushSpacing = 0.1f, brushEffect = 1;  // effect: blur / sharpen / smear / dodge / burn strength
    bool brushBuildUp = false;
    bool pressureSize = true, pressureOpacity = false, pressureHardness = false;
    int cloneTimeOffset = 0;
    bool cloneTimeAbsolute = false;
    std::string cloneSourceInput = "fg";              // clone: fg (the painted picture, #166), bg or bg1 (reveal: bg1 or bg)
    std::string revealSourceInput = "bg1";
    float cloneRotate = 0, cloneScale = 1;
    bool cloneAlignFlow = false;
    bool paintGrain = false;      // new paint / blur strokes get the plate's grain back  // clones from other frames warped along the optical flow
    // tracked paint: new strokes go in a layer that follows this Tracker / PlanarTracker ("" = off)
    std::string paintTrack;
    bool listThisFrame = false;         // the curves list: only strokes on the current frame (cleanup has thousands)
    bool paintSingleFrame = true;       // new strokes live on the current frame only (the classic default)
    bool cloneSourceSet = false, cloneOffsetSet = false;
    ImVec2 cloneSource, cloneOffset;    // image space; offset = destination - source
    // Mouse drags
    enum class Drag { None, Points, TanL, TanR, Feather, FeatherTanL, FeatherTanR, PointFeather, Marquee, Box, NewTangent, Jack, JackRotate, Paint, BrushSize, FeatherPts, LineWidth, LineFeather,
                      Freehand, Reshape, ReshapeSize } drag = Drag::None;
    int lineShape = -1, linePoint = -1;  // an open spline's width / feather handle being dragged
    ImVec2 dragStartImg, dragStartScreen;
    std::map<int, roto::Pts> orig;      // shape -> control points when the drag started
    std::map<int, json> origStroke;     // stroke -> points when the drag started
    json origTransform;
    int tanShape = -1, tanPoint = -1;
    float origBrushSize = 25;
    bool dragChanged = false;
};

// Tracker tools in the viewer (active while a Tracker's properties are open).
struct TrackerState {
    std::string node;
    std::set<int> sel;                 // selected tracks
    enum class Drag { None, Move, Offset, Corner } drag = Drag::None;
    int corner = -1;                   // 0-3 pattern corners, 4-7 search corners
    int dragTrack = -1;
    ImVec2 startImg, startScreen;
    json orig;                         // tracks when the drag started
    bool changed = false;
    bool addMode = false;              // toolbar: clicks in the viewer add tracks
    bool centerViewer = false;         // toolbar: the viewer follows the selected tracks
    bool rangeOpen = false;            // toolbar: the track-range dialog
    int rangeFrom = 1, rangeTo = 100;
    int exportChoice = 0;              // the panel's export menu
    float keyScroll = 0;               // keyframe snapshots: scroll (in snapshots)
    double lastDragAt = -1;            // when a track was last moved (zoom window "on track change")
    // the panel's Fill gaps settings
    int fillMethod = 0;                // auto | from other tracks | smooth | linear
    bool fillInside = true, fillBefore = false, fillAfter = true;
    float fillRedo = 0;                // also refill keys with an error above this (0: off)
    int fillMaxGap = 0;                // longest gap filled (0: any)
};

// PlanarTracker tools in the viewer.
// 2D transform handles in the viewer (Transform, Position, FourPoint).
struct Transform2DState {
    enum class Drag { None, Move, Centre, Rotate, Scale, ScaleX, ScaleY, Corner, Tangent, Box } drag = Drag::None;
    std::string node;
    int corner = -1;
    ImVec2 startImg;
    double t0[2] = {0, 0}, c0[2] = {0, 0}, s0[2] = {1, 1}, r0 = 0, k0[2] = {0, 0};
    bool changed = false;
    // GridWarp: the selected points (of which node and grid), where they all were when a drag began, the tangent dragged
    std::set<int> gridSel;
    std::string gridNode, gridKey;
    std::vector<std::array<double, 2>> gridStart;
    int handle = 0;
    bool breakTangent = false;  // Ctrl: this side only
};

struct PlanarState {
    std::string node;
    bool drawing = false;
    std::vector<ImVec2> pts;           // region being drawn (image pixels, current frame)
    int exportChoice = 0;              // the panel's export menu
    enum class Drag { None, Region, Surface, Move } drag = Drag::None;
    int index = -1;
    ImVec2 startImg;
    json orig;
    bool changed = false;
};

// CameraTracker in the viewer: selected tracks (by id) and display options.
struct CamTrackerState {
    std::string node;
    std::set<int> sel;
    bool showTracks = true, showPoints = true, showGrid = true;
    bool boxing = false;
    ImVec2 boxStart;
    float scaleDistance = 1.0f;
    float deleteError = 3.0f;
    bool carryLinked = true;  // moving the scene moves the cameras / cards / geometry made from it
    int guideAxis = -1;       // drawing guides along this axis (0 x, 1 y, 2 z; -1 off)
    bool guiding = false;     // a guide being dragged out
    double guideStart[2] = {0, 0};
    std::string importFrom;   // Tracker whose tracks "add custom tracks" takes
};

// Colour picking from the viewer for a Color knob (the knob's "pick" button).
struct PickerState {
    bool active = false;
    std::string node, knob;
    int comps = 4;
    bool fromInput = false;   // sample the node's input instead of the viewer image
    // "color" (a Color knob), "crypto add" / "crypto remove" (a Cryptomatte's matte
    // list, from its input's ids), "focus" (a DepthDefocus's focus plane, from its input's depth)
    // "apply" (a colour that isn't a knob: a brush, a shape ...: pickColorButton)
    std::string mode = "color";
    std::function<void(const float*)> apply;  // "apply": given the picked rgba, once
    bool dragging = false;
    ImVec2 startImg;          // image coordinates where the drag started
};

struct FileDialogState {
    bool open = false;
    bool saving = false;
    std::string overwriteArmed;  // saving: the existing file the user was warned about (Save again replaces it)
    bool pickDir = false;    // choose a folder (Open returns it)
    bool allowNext = false;  // "Next": use the selection and stay open (several Reads)
    std::string title, dir, filename;
    std::vector<std::string> exts;
    std::function<void(const std::string&)> onOk;  // once per chosen file
    std::string error;
    std::string filter;      // "*.exr *.png" (empty: everything)
    bool sequences = true, splitSeq = false, preview = true;
    // Comps, scripts and settings: numbered ones are versions, each a file of its own (#235). Its own
    // switch, so turning either on or off leaves the other alone.
    bool documents = false, documentSequences = false;
};

// Curve editor / dope sheet: a curve is a node's param, or one component of a vector param.
struct CurveRef {
    std::string node, param;
    int comp = -1;  // -1: the param itself is the curve
    bool operator<(const CurveRef& o) const {
        if (node != o.node) return node < o.node;
        if (param != o.param) return param < o.param;
        return comp < o.comp;
    }
    bool operator==(const CurveRef& o) const { return node == o.node && param == o.param && comp == o.comp; }
};
struct KeySel {
    CurveRef curve;
    double frame;  // keys are identified by their frame (unique within a curve)
    bool operator<(const KeySel& o) const {
        if (!(curve == o.curve)) return curve < o.curve;
        return frame < o.frame;
    }
};
struct CurveEditorState {
    double f0 = 0, f1 = 100, v0 = -0.1, v1 = 1.1;  // visible frame / value range
    bool fitPending = true;
    std::set<KeySel> sel;
    std::set<CurveRef> hidden;
    // dragging
    int drag = 0;          // 0 none, 1 keys, 2 tangent, 3 marquee, 4 pan, 5 scrub, 7 transform box
    ImVec2 dragStart;
    std::map<KeySel, std::pair<double, double>> dragOrig;  // key -> (frame, value) at drag start
    // the transform box around 2+ selected keys (#166): which handle is dragged (0 left, 1 right,
    // 2 bottom, 3 top, 4-7 corners), and the box (frames / values) at the drag's start
    int boxHandle = -1;
    double boxF0 = 0, boxF1 = 0, boxV0 = 0, boxV1 = 0;
    bool showBox = true;
    KeySel dragHandleKey;
    int dragHandleSide = 1;
    bool snap = true;
    bool hideFlat = false;  // hide curves whose keys all hold one value
};
struct DopeSheetState {
    double f0 = 0, f1 = 100;
    bool fitPending = true;
    std::set<std::pair<std::string, std::string>> collapsed;  // (node, "") collapsed nodes
    std::set<KeySel> sel;  // per component key
    int drag = 0;          // 0 none, 1 move, 2 marquee, 3 scale (left / right end)
    int scaleEnd = 0;
    ImVec2 dragStart;
    std::map<KeySel, double> dragOrig;
};

// UiState::dropOpenComp for File > New / Close Comp (asks about unsaved changes like an open does)
inline const char* kNewComp = "\x01new";

// A node's properties in a window of its own (issue #25): OK keeps the changes, Cancel puts the
// knobs back as they were when it was opened. It can sit anywhere (another screen too).
struct FloatPanel {
    std::string node;
    json params;     // the knobs when it opened (what Cancel restores)
    bool focus = true;
    ImVec2 at{-1, -1};  // where the mouse was when it opened: the window appears there (#150); <0: ImGui's place
    // Look::fitPanels: sized to its knobs for its first few frames (their height is known once drawn)
    float knobsH = 0;
    int fitFrames = 0;
    ImVec2 workLo{0, 0}, workHi{0, 0};  // the monitor's work area it opened on
};

struct UiState {
    std::vector<FloatPanel> floatPanels;
    // ImageGen's contact sheet: Space over it toggles the 1:1 view of the selected take (not maximize)
    struct ImageGenUi {
        int sheetHoverFrame = -10;  // the last frame the mouse was over a contact sheet
        std::string spaceNode;      // whose
        bool spaceToggle = false;   // Space was pressed there (the panel consumes it)
    } imageGen;
    ViewerState viewer;
    bool showAnalyzer = false;  // the Pixel Analyzer panel (viewer toolbar: Analyze)
    CurveEditorState curves;
    DopeSheetState dope;
    GraphState graph;
    RotoState roto;
    // The active viewer's picture as drawn this frame (for previews made of its pixels: a clone stroke).
    struct ViewerImage {
        unsigned int tex = 0;
        Box bounds;          // pixels (at scale) the texture covers
        double scale = 1;
        DisplayParams dp;
    } viewerImage;
    // What a clone / reveal stroke takes its pixels from when that isn't the picture the viewer shows
    // (bg, bg1, or another frame, #225): rendered on the side and kept as a texture for the stroke preview.
    struct PaintSourceView {
        std::string want;     // "node@frame" asked for ("" = not needed)
        std::string key;      // what `tex` holds
        unsigned int tex = 0;
        int texW = 0, texH = 0;
        Box bounds;           // pixels (at scale) the texture covers
        double scale = 1;
        uint64_t serial = 0;
    } paintSource;
    double paintSourceFrame = 0;  // the frame the stroke previews are drawn on
    PickerState picker;
    std::string pickerToolSeen;  // the viewer tool's node when the viewer last looked: another one taking over puts the picker down
    TrackerState tracker;
    PlanarState planar;
    CamTrackerState camTracker;
    View3DState v3d;
    Transform2DState xform2d;
    FileDialogState fileDialog;
    // Render dialog (the classic): the Writes, the frame range menu and text, the options
    bool showRenderDialog = false;
    bool renderSelectedOnly = false;
    std::vector<std::string> renderWrites;  // set: just these (a Write's Render button)
    int renderRangeMode = 0;                // 0 input, 1 global, 2 in-out, 3 visible, 4 custom
    std::string renderRange;                // "1040-1105", "1-100x2", "1,5,9"
    bool renderProxy = false, renderFrameServer = false, renderContinue = true;
    bool renderStarted = false;             // OK pressed: the dialog shows progress
    // Hotkey routing: the panel under the mouse ("Viewer", "Node Graph", "Properties", "Timeline", ...)
    std::string hoverPanel, hoverNext;
    std::string menuAction;       // "open", "save", "saveas" (run by the menu bar, which owns the file dialog)
    bool openGotoFrame = false;
    int gotoFrame = 1;
    std::string toggleMaximize;   // Space: panel to maximize (or restore)
    // Cinema mode (#145): the viewer alone, full screen, no toolbars, timeline or overlays. ` or Esc.
    bool cinema = false, toggleCinema = false;
    std::string newViewer;        // Ctrl+I made this Viewer node: dock its panel beside the main viewer
    // The viewer panels: ui.viewer is the state of the active viewer's panel (app.activeViewer);
    // the others keep theirs here, by Viewer node name.
    std::string viewerOf;         // whose state ui.viewer holds
    std::map<std::string, ViewerState> otherViewers;
    std::string hoverViewer;      // the Viewer node of the viewer panel under the mouse
    std::string activateNext;     // a click in this viewer's panel: make it active next frame
    int splitViewers = 0;
    std::string pendingTheme;     // Preferences > Theme: applied before the next frame
    bool pendingLook = false;
    int prefsTab = -1;            // Preferences opens on this page (kPrefsPages: 0 Appearance, 1 Colours ...); -1: where it was     // Preferences > Colours changed look(): applied before the next frame         // Viewer menu: 1 lay the viewer panels side by side, 2 stacked
    std::string maximized;        // currently maximized panel
    bool showShortcuts = false;
    bool showAbout = false;
    // is there a newer Welder (#85): main.cpp turns the startup check on for interactive runs only
    bool updateAutoCheck = false;
    bool updateManual = false;  // Help > Check for Updates is running: say what it found
    bool showUpdate = false;    // the "Welder x.y.z is available" dialog
    bool resetWorkspace = false;  // Workspace > Reset Workspace: the default layout on the next frame
    int loadWorkspace = 0;        // 1-6: switch to that saved workspace before the next frame (Shift+F1-F6, #103)
    bool openSaveWorkspace = false;  // Workspace > Save Workspace...
    bool showPrefs = false;  // Edit > Preferences (Shift+S)
    std::string lastCrash;     // the report the previous run left when it crashed (shown once)
    bool showPerf = false;     // Viewer > Performance
    bool showMetadata = false; // Viewer > Metadata: the viewed frame's metadata (#99)
    bool showScriptEditor = false;  // Scripts > Script Editor (ScriptEditor.cpp)
    float frameMs[240] = {};   // the UI's work per frame, the last 240 frames (a ring)
    int frameIdx = 0;
    double frameStamp[240] = {};  // when each was drawn (s)
    // where a frame's time went: this frame's parts so far, and the slowest frame of the last 2 s
    struct FrameParts {
        float ms = 0;
        double when = 0;
        std::vector<std::pair<std::string, float>> parts;
    };
    std::vector<std::pair<std::string, float>> curParts;
    FrameParts slowFrame;
    std::string versionClash, versionFree;  // Save Incremental: the next version exists (asks: overwrite it, or this free one)
    char versionCustom[128] = {};           // ... or a version typed in ("v002_tp")
    std::string dropOpenComp;  // a comp to open (dropped, recent, File > Open), or kNewComp: done once unsaved changes are dealt with
    bool requestQuit = false;
    double lastPlayTime = 0;
    // Timeline (the classic): playback mode (0 repeat, 1 bounce, 2 stop at the end),
    // time format (0 frames, 1 timecode), the << >> increment, the measured
    // playback rate (shown in the fps box while playing).
    int playMode = 0;
    int timeFormat = 0;
    int frameIncrement = 10;
    double measuredFps = 0, lastAdvance = 0;
    float audioLaneH = 34;   // the timeline's audio lanes (drag a lane's bottom edge)
    bool audioMute = false;  // Project > audio > mute all
    bool audioFullSpeedOnly = true;  // Project > audio: quiet while playback runs slower than the fps (#166)
    // Window name for a panel. A maximized panel is drawn as a separate floating
    // window so the docked layout stays exactly as it was.
    std::string win(const char* panel) const {
        if (maximized == panel) return std::string(panel) + "###max";
        // under a maximized viewer the timeline is its own floating window too: moving the
        // docked one there would undock it, and it would stay at the bottom after the restore
        if (maximized == "Viewer" && std::string_view(panel) == "Timeline") return "Timeline###maxTimeline";
        return panel;
    }
    void noteHover(const char* panel) {
        if (ImGui::IsWindowHovered(ImGuiHoveredFlags_RootAndChildWindows | ImGuiHoveredFlags_AllowWhenBlockedByActiveItem))
            hoverNext = panel;
    }
    std::vector<std::pair<std::string, std::string>> ofxPlugins;  // id, label
    bool ofxScanned = false;
};

void drawMenuBar(App& app, UiState& ui);
// Saved workspaces (#103): six slots, switched with Shift+F1-F6. Slot 1 is "Compositing", the default
// layout until a layout is saved over it. Each is a layout .ini in <config>/workspaces.
constexpr int kWorkspaceSlots = 6;
std::string workspaceName(int slot);  // "" = nothing saved there (slot 1: "Compositing")
bool workspaceSaved(int slot);
std::string workspaceLayout(int slot);  // the saved layout ("" = none)
void drawToolbar(App& app, UiState& ui);
// Follow (the viewer's menu): a Tracker or AITracker, or one of its points by name.
bool followInViewer(App& app, ViewerState& v, const std::string& node, const std::string& point);
void drawViewer(App& app, UiState& ui);
void drawTimeline(App& app, UiState& ui);
// The timeline's fixed height (it never resizes vertically) and keeping its dock node at it.
float timelineHeight();
void lockTimelineHeight();
// Forget the height the timeline was dragged to (Reset Workspace).
void resetTimelineHeight();
// Every docked panel stays resizable (clears no-resize flags, including ones saved in an older layout).
void keepDockResizable();
void drawCurveEditor(App& app, UiState& ui);
void drawDopeSheet(App& app, UiState& ui);
void tickPlayback(App& app, UiState& ui);
// Audio tracks (AudioTracks.cpp): kept in sync with playback; lanes under the timeline; the Project panel's section
void tickAudio(App& app, UiState& ui);
void addAudioTrack(App& app, const std::string& path);
float audioLanesHeight(const App& app, const UiState& ui);
void drawAudioLanes(App& app, UiState& ui, ImVec2 labelPos, float labelW, float x0, float x1, float y, int first, int last,
                    float margin);
void drawAudioSection(App& app, UiState& ui);
// Edit mode (AudioTracks.cpp): play the viewed shot with the shots before and after it (Project > edit mode)
void drawNodeGraph(App& app, UiState& ui);
void drawProperties(App& app, UiState& ui);
void openFloatPanel(App& app, UiState& ui, const std::string& name);  // issue #25
void drawMessages(App& app, UiState& ui);
void drawDialogs(App& app, UiState& ui);
// Python (ScriptEditor.cpp): the Script Editor window and the Scripts menu.
void drawScriptEditor(App& app, UiState& ui);
void drawScriptsMenu(App& app, UiState& ui);
// A node's Python button (its ui "python_buttons"): runs its code, welder.this_node() = the node.
bool runPythonButton(App& app, const std::string& node, const std::string& label);
// The node's Python buttons, a row on its panel (nothing when it has none).
void drawPythonButtons(App& app, Node* n);
// The Node tab's editor for them: add, rename, edit and remove.
void editPythonButtons(App& app, Node* n);

// Shared actions
// I / O: set the in / out point at the current frame, or take it off when it is already there.
void toggleInOut(App& app, bool in);
void createNode(App& app, UiState& ui, const std::string& type, const json& params = json::object(), bool branch = false);
// One category's nodes as menu items (inside an open menu or popup): a long category is laid
// out in columns of labelled sections (Schema menuSections). Returns the type picked, or "".
std::string nodeCategoryMenuItems(const std::string& category);
// Node-graph actions (driven by hotkeys and menus)
void graphDelete(App& app);
void graphFrame(App& app, UiState& ui);
void graphGroup(App& app, UiState& ui);     // Ctrl+G: the selection into a new Group
void graphUngroup(App& app, UiState& ui);   // Ctrl+Alt+G: a Group's contents back out
void graphEnter(App& app, UiState& ui);     // Ctrl+Enter: into the selected Group (nothing selected: up)
void graphGoTo(App& app, UiState& ui, const std::string& level);
void graphBackdrop(App& app, UiState& ui);  // a Backdrop around the selected nodes
void graphPrecomp(App& app, UiState& ui);   // a Precomp around the selected nodes (wired: OUT, what's piped in)
void graphConvertBox(App& app, Node* box);  // Backdrop -> Precomp, or back
void precompAction(App& app, Node* n, const std::string& what);  // a Precomp's "render" | "clear" | "sync"
void graphPasteNodes(App& app, UiState& ui, const json& strataNodes);

std::vector<GizmoEntry> listGizmos(const App& app);
void createGizmo(App& app, UiState& ui, const GizmoEntry& g);
bool saveGizmo(App& app, const std::string& groupName, std::string* err);
void graphCopy(App& app, bool cut);
void graphPaste(App& app, UiState& ui);
void graphDuplicate(App& app, bool branch, GraphState* dragCopies = nullptr);  // dragCopies: Alt+drag (copies in place, dragged)
void graphAutoAlign(App& app, UiState& ui);
void runNodeButton(App& app, UiState& ui, Node* n, const std::string& action);  // a knob button, as if clicked (tests)
void graphToggleBackdrop(App& app, Node* backdrop);  // collapse a backdrop to a node's size (with its nodes) / open it
void graphToggleDisable(App& app);
void graphDisconnect(App& app);
void graphSwapAB(App& app);
void graphConnectSelected(App& app, UiState& ui, bool reverse);
void graphSelectUpDown(App& app, bool up);
void graphSnapToGrid(App& app, bool selectedOnly);
void graphVersion(App& app, int delta);
// Project settings panel and named formats
struct NamedFormat { std::string name; int w, h; double par; };
const std::vector<NamedFormat>& namedFormats();  // the built-in ones, then the user's
std::string formatLabel(const NamedFormat& f);
// The formats to pick from inside an open combo, and "New format..." (#256). True when one was picked.
bool formatItems(App& app, const NamedFormat& now, NamedFormat& out);
json userFormatsJson();
void setUserFormats(const json& j);
void drawProjectPanel(App& app, UiState& ui, bool* keepOpen);
// Roto: viewer tools and overlay, hotkeys over the viewer, properties panel.
struct ViewXf {
    ImVec2 center, pan;
    float zoom = 1;
    float par = 1;  // the viewer's pixel aspect: image x is drawn par times wider (#126)
    // The image isn't the picture shown but one from further up the graph, seen through the 2D transforms
    // between the two (nodes/PictureMap.h): a Roto's shapes while a later node is viewed (#273).
    bool mapped = false;
    roto::Xf fwd, inv;    // that image -> the one shown, and back
    float fromPar = 1;    // its pixel aspect
    static roto::V2 project(const roto::Xf& m, double x, double y) {  // (behind the eye: far away, not mirrored)
        const double w = std::max(1e-6, m.g * x + m.h * y + m.i);
        return {(m.a * x + m.b * y + m.tx) / w, (m.c * x + m.d * y + m.ty) / w};
    }
    ImVec2 toScreen(double x, double y) const {
        if (mapped) {
            const roto::V2 q = project(fwd, x, y);
            x = q.x, y = q.y;
        }
        return ImVec2(center.x + (float)((x - pan.x) * zoom * par), center.y - (float)((y - pan.y) * zoom));
    }
    ImVec2 toImage(ImVec2 s) const {
        const double x = pan.x + (s.x - center.x) / (zoom * par), y = pan.y - (s.y - center.y) / zoom;
        if (!mapped) return ImVec2((float)x, (float)y);
        const roto::V2 q = inv.apply(x, y);
        return ImVec2((float)q.x, (float)q.y);
    }
    // Screen pixels for a length of 1 (up and down) at a point of the image: the zoom, and the transforms'
    // scale there.
    float sizeAt(double x, double y) const {
        if (!mapped) return zoom;
        const roto::V2 o = project(fwd, x, y), u = project(fwd, x + 0.5, y), v = project(fwd, x, y + 0.5);
        const double area = std::fabs((u.x - o.x) * (v.y - o.y) - (u.y - o.y) * (v.x - o.x)) * 4;
        return (float)std::clamp(zoom * std::sqrt(area * par / fromPar), 1e-4, 1e5);
    }
    // The same image at about the same size with nothing between: things with a width are laid out there,
    // then moved point by point onto the screen (place).
    ViewXf flatAt(double x, double y) const {
        ViewXf f;
        f.center = ImVec2(0, 0), f.pan = ImVec2((float)x, (float)y), f.zoom = sizeAt(x, y), f.par = fromPar;
        return f;
    }
    ImVec2 place(const ViewXf& flat, double sx, double sy) const {
        return toScreen(flat.pan.x + (sx - flat.center.x) / (flat.zoom * flat.par), flat.pan.y - (sy - flat.center.y) / flat.zoom);
    }
};
// A node's format at full resolution (the UI's engine; the project's format if it can't be read).
Format nodeFormatUI(App& app, Node* n, double f);
double nodeAspectUI(App& app, Node* n, double f);  // its pixel aspect
Node* activeToolNode(App& app);  // Roto, RotoPaint or Tracker whose panel was opened last

// A tool's viewer state (selection, a drag, an armed button) belongs to the node whose tools are
// live in the viewer. Another node's Properties panel draws with a state of its own while this is in
// scope: sharing it, two panels of one kind each cleared the selection every frame, and nothing in
// the viewer could be selected or moved (#65, #235).
template <class State>
class PanelToolState {
public:
    PanelToolState(App& app, const Node* n, State& live) : live_(live) {
        static std::map<std::string, State> parked;
        if (activeToolNode(app) == n) return;
        own_ = &parked[n->name];
        std::swap(live_, *own_);
    }
    ~PanelToolState() {
        if (own_) std::swap(live_, *own_);
    }
    PanelToolState(const PanelToolState&) = delete;
    PanelToolState& operator=(const PanelToolState&) = delete;

private:
    State& live_;
    State* own_ = nullptr;
};

// The eyedropper beside a colour that isn't a Color knob (a paint brush, a shape, a gradient stop):
// arms the picker, and `apply` gets the rgba of the next click or box in the viewer. `what` names
// the colour within `node`. `apply` runs later: capture by value. (Viewer.cpp)
void pickColorButton(UiState& ui, const char* id, const std::string& node, const std::string& what,
                     std::function<void(const float*)> apply);

Node* activeRoto(App& app);
Node* activeTracker(App& app);
Node* activePlanar(App& app);
void drawPlanarViewer(App& app, UiState& ui, ImDrawList* dl, ImVec2 p0, ImVec2 p1, const ViewXf& xf, bool hovered);
bool planarHotkeys(App& app, UiState& ui);
void drawPlanarPanel(App& app, UiState& ui, Node* n);
Node* activeCamTracker(App& app);
Node* activeFlowField(App& app);
Node* activeTrackMask(App& app);
void drawTrackMaskViewer(App& app, UiState& ui, ImDrawList* dl, ImVec2 p0, ImVec2 p1, const ViewXf& xf, bool hovered);
void trackMaskClear(App& app, Node* n, bool all);
void trackMaskAddObject(App& app, Node* n);
void trackMaskDeleteObject(App& app, Node* n, int id);
void trackMaskSetActive(App& app, Node* n, int id);
void trackMaskRename(App& app, Node* n, int id, const std::string& name);
void trackMaskToggleKeyframe(App& app, Node* n, int id = 0);   // id 0: the active object
void trackMaskJumpKey(App& app, Node* n, int dir, int id = 0);
void trackMaskToSplines(App& app, Node* n);
void trackMaskSetObject(App& app, Node* n, int id, std::function<void(tmscene::Object&)> fn);
// The object manager floating over the viewer (TrackMaskHud.cpp), and (tests) where a control of it was last
// drawn ("o<id>.eye", ".vis", ".name", ".R" ... ".A", ".prev", ".key", ".next", ".overlay", ".delete"; "add").
void drawTrackMaskHud(App& app, UiState& ui, ImVec2 p0, ImVec2 p1);
ImVec2 trackMaskHudSpot(const std::string& name);
void rotoExportPoints(App& app, UiState& ui, Node* n);
// (UI tests) pick the Roto tool by its toolbar name ("Repair", "Brush"...); false if there's none.
std::string rotoToolName(const UiState& ui);
bool rotoSetToolByName(App& app, UiState& ui, Node* n, const std::string& name);
void addReferenceLink(App& app, Node* link, bool stabilize);
void drawFlowPaintViewer(App& app, UiState& ui, ImDrawList* dl, ImVec2 p0, ImVec2 p1, const ViewXf& xf, bool hovered);
// VanishingCamera (VanishTool.cpp): lines, origin and the solved camera in the viewer; its keys;
// its panel rows (info "vanishcam" / "vanishlines") and buttons ("vcam_..."): true when handled.
Node* activeVanishCam(App& app);
void drawVanishCamViewer(App& app, UiState& ui, ImDrawList* dl, ImVec2 p0, ImVec2 p1, const ViewXf& xf, bool hovered);
bool vanishCamHotkeys(App& app, UiState& ui);
bool vanishCamInfo(App& app, Node* n, const std::string& info);
bool vanishCamButton(App& app, Node* n, const std::string& action);
ImVec2 vanishTestScreen(double x, double y);  // (UI tests) an image position on screen in the viewer
// Markup (MarkupTool.cpp): its tool row over the viewer, drawing / editing in the viewer, its panel,
// and Save image (the node at the current frame, at scale 1 / 0.5 / 0.25, written to `path`).
Node* activeMarkup(App& app);
void drawMarkupToolbar(App& app, UiState& ui);
void drawMarkupViewer(App& app, UiState& ui, ImDrawList* dl, ImVec2 p0, ImVec2 p1, const ViewXf& xf, bool hovered);
bool markupHotkeys(App& app, UiState& ui);
void drawMarkupPanel(App& app, UiState& ui, Node* n);
bool markupSaveImage(App& app, const std::string& node, double scale, const std::string& path, std::string* err);
ImVec2 markupTestScreen(double x, double y);  // (UI tests) an image position on screen in the viewer
void markupTestTool(const std::string& name);  // (UI tests) "Select", "Paint", "Box", "Circle", "Text"
int markupTestSelected();
void drawCamTrackerViewer(App& app, UiState& ui, ImDrawList* dl, ImVec2 p0, ImVec2 p1, const ViewXf& xf, bool hovered);
bool camTrackerHotkeys(App& app, UiState& ui);
// Set component k (-1: all) of an n-component param value; animated components get a key at `frame`.
void setParamComp(json& v, int n, int k, double val, double frame, const std::vector<double>& defs);
// A viewer handle about to write component k (-1: all) of a param that is an expression there: true,
// and says so in Messages (once a second at most). The handle leaves it alone instead of replacing
// the expression without a word (#225).
bool exprBlocksHandle(App& app, const Node* n, const std::string& key, int k);
// 2D transform handles (TransformTool.cpp): Transform, Position, FourPoint
Node* activeTransform2D(App& app);
void drawTransformViewer(App& app, UiState& ui, ImDrawList* dl, ImVec2 p0, ImVec2 p1, const ViewXf& xf, bool hovered);
// Handles for the positions / transforms in a node's knobs (ui/KnobHandles.cpp): the node types
// that have them, and the overlay for the node whose panel was opened last.
bool hasKnobHandles(const std::string& type);
void drawKnobHandles(App& app, UiState& ui, ImDrawList* dl, ImVec2 p0, ImVec2 p1, const ViewXf& xf, bool hovered);
// A knob's default (with "$center" etc. resolved against the format), and whether the panel shows it now.
std::vector<double> knobDefaults(const KnobDef& k, int n, const Format& f);
bool knobShown(const Node* n, const NodeDef& def, const KnobDef& k);
// 3D viewer (Viewer3D.cpp)
bool viewer3DActive(App& app, UiState& ui);
void drawViewer3DToolbar(App& app, UiState& ui);
void drawViewer3D(App& app, UiState& ui, ImVec2 p0, ImVec2 size);
bool viewer3DHotkeys(App& app, UiState& ui);
// The selected 3D object's manipulator in the 2D viewer, through the SceneRender's camera.
void drawViewer3DIn2D(App& app, UiState& ui, ImDrawList* dl, ImVec2 p0, ImVec2 p1, const ViewXf& xf, bool hovered);
void drawCamTrackerPanel(App& app, UiState& ui, Node* n);
void drawMLPanel(App& app, UiState& ui, Node* n);  // ML nodes: worker, models, run
// The ML worker's row (state, Set up ML, HF token); `needPkg`: a Python package the node needs.
void drawMLWorker(App& app, const std::string& needPkg);
void drawManageModelsButton(UiState& ui);          // opens Preferences > ML models
void drawModelsPrefs(App& app, UiState& ui);       // Preferences > ML models
void drawMLModelRow(App& app, const std::string& id);
void drawAITrackerML(App& app, UiState& ui, Node* n);  // the AITracker's ML section: worker, model Downloads, ONNX Runtime  // a model's ready / Download / install by hand row
// ImageGen's panel (ImageGenPanel.cpp): Generate bar, contact sheet, source chip, mode, LoRA stack,
// size presets. `knob` draws one of the node's schema knobs by name with the panel's own widgets.
void drawImageGenPanel(App& app, UiState& ui, Node* n, const std::function<void(const char*)>& knob);
// The LoRA stack (rows of on/off, file, weight) over the node's "loras" param; the files are the
// node's knobChoices("lora"). ImageGen's panel and LTX's properties draw it.
void drawLoraStack(App& app, Node* n);
void drawTrackerViewer(App& app, UiState& ui, ImDrawList* dl, ImVec2 p0, ImVec2 p1, const ViewXf& xf, bool hovered);
// The Tracker's row of tools over the viewer (add track, grab, track, keyframes, clear, centre).
void drawTrackerToolbar(App& app, UiState& ui);
bool trackerHotkeys(App& app, UiState& ui);
void drawTrackerPanel(App& app, UiState& ui, Node* n);
// Bake a Tracker's match-move into keys (exports and roto shapes).
std::vector<std::pair<double, json>> trackerMatchMove(Node* tracker, double ref, double par);
// The same written into a roto shape or layer: as transform keys, or (pixels that aren't square: those turn in
// pixels) as matrix keys.
void followMotion(json& item, const std::vector<std::pair<double, json>>& motion, double par);
void drawRotoViewer(App& app, UiState& ui, ImDrawList* dl, ImVec2 p0, ImVec2 p1, const ViewXf& xf, bool hovered);
bool rotoBrushActive(App& app, UiState& ui);  // a RotoPaint's brush is the roto tool
// A clone / reveal from bg, bg1 or another frame: render its source beside the viewer for the stroke preview (#225).
void updatePaintSource(App& app, UiState& ui, const Box& region, double scale);
// The viewer's own ViewXf with the transforms between the active roto and the node shown in it (#273).
ViewXf rotoViewXf(App& app, const ViewXf& xf, const std::string& shown);
Box rotoSourceRegion(App& app, const ViewXf& xf, const Box& region, double scale);
bool rotoHotkeys(App& app, UiState& ui);
// The viewer's roto tool settings row (new shapes' colour / blend / opacity / lifetime, onion skin,
// what's shown, lock / keys for the selection), under the viewer toolbar while a Roto is open.
void drawRotoToolbar(App& app, UiState& ui);
void drawRotoPanel(App& app, UiState& ui, Node* n);
// Roto / RotoPaint's other tabs: 1 Transform, 2 Motion Blur, 3 Shape, 4 Lifetime, 5 Tracking,
// RotoPaint's 6 Stroke and 7 Clone.
void drawRotoTab(App& app, UiState& ui, Node* n, int section);
void drawSplineWarpSwitch(App& app, UiState& ui, Node* n);  // SplineWarp: edit the A or the B curves
// LayerRouter's table of output layers (Properties).
void drawLayerRouterPanel(App& app, Node* n);
// Shuffle's channel-routing knobs (Properties).
void drawShufflePanel(App& app, UiState& ui, Node* n);
// Hotkeys
// A row of Help > Keyboard Shortcuts. With an id it's an action the user can rebind (Keymap.h) and
// keys are its default keys; without one the row only describes a fixed key or mouse gesture.
struct Shortcut {
    const char* context;
    const char* keys;
    const char* action;
    bool available;
    const char* id = nullptr;
};
const std::vector<Shortcut>& shortcuts();
// Help > Keyboard Shortcuts: every key, and changing them (Keymap.h).
void drawShortcutsWindow(App& app, UiState& ui);  // opens Preferences on the Keyboard and mouse page
void drawShortcutsEditor(App& app, UiState& ui);  // that page (Keymap.cpp)
bool shortcutsTakingKeys();                       // a key being recorded (Esc is the editor's, this frame)
void shortcutsStopRecording();
constexpr int kPrefsModelsPage = 12;               // UiState::prefsTab for ML models
constexpr int kPrefsKeysPage = 2;                 // UiState::prefsTab for Keyboard and mouse
// A box with a title bar around a group of settings (Preferences). Boxes don't nest.
void prefsBox(const char* title);
void prefsBoxEnd();
void handleHotkeys(App& app, UiState& ui);
void openFileDialog(UiState& ui, const std::string& title, bool saving, std::vector<std::string> exts,
                    std::function<void(const std::string&)> onOk, const std::string& startDir = "");
// The same, choosing a folder.
void openFolderDialog(UiState& ui, const std::string& title, std::function<void(const std::string&)> onOk,
                      const std::string& startDir = "");
void drawFileDialog(App& app, UiState& ui);
// Asks for an .abc path and writes the node's 3D (Scene3D, VanishingCamera, CameraTracker...) there.
void exportAlembic(App& app, UiState& ui, Node* n);
// The same without the dialog (".abc" added when missing); false (with a message) when nothing was written.
bool exportAlembicTo(App& app, Node* n, const std::string& path);
// Render > Render (F5) / Render Selected (F7) / a Write's Render button: the classic Render dialog.
void openRenderDialog(App& app, UiState& ui, bool selectedOnly, std::vector<std::string> writes = {});
void testSelectInBrowser(const std::string& name);
// Files dropped on the window (from Explorer / Finder): Reads, imported scripts, comps, geometry, LUTs.
void graphDropFiles(App& app, UiState& ui, const std::vector<std::string>& paths, ImVec2 screenPos);
extern ImVec2 gTestKnobPos;  // STRATA_TEST_ALTKEY (Properties.cpp)
extern ImVec2 gTest3DOrigin, gTest3DSize;  // STRATA_TEST_SCENE3D: the (first) 3D view drawn (Viewer3D.cpp)
extern ImVec2 gTestDeepHover;  // STRATA_TEST_DEEPHOVER: the screen position of the pixel to rest on (Viewer.cpp)
extern ImVec2 gTestXformCentre;  // STRATA_TEST_VIEWERCLICK: the open Transform's centre handle (TransformTool.cpp)
bool graphTestPipe(App& app, UiState& ui, int frame);
// Tests: where each of a node's inputs comes in, "label:side@x,y" (side T, L or R; graph units).
std::string graphPortsText(App& app, const std::string& node);

bool typingInText();
void viewerUpload(ViewerState& v);  // rebuild the display texture
void drawScopesPanel(App& app, UiState& ui);    // the Scopes workspace panel (the active viewer's image)
void drawAnalyzerPanel(App& app, UiState& ui);  // Viewer > Pixel Analyzer
void viewerFit(ViewerState& v, ImVec2 size);
// Make `name` the active viewer: its panel's state moves into ui.viewer, it drives the main render.
void activateViewer(App& app, UiState& ui, const std::string& name);

// Viewer > Performance > Run GPU benchmark (size 0 HD, 1 4K, 2 4.6K); for tests and screenshots too.
void startGpuBench(int size);
bool& gpuBenchWindowOpen();
bool gpuBenchRunning();

}  // namespace strata::ui
