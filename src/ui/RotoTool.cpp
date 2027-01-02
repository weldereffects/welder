// Roto and RotoPaint in the editor: drawing and editing shapes and strokes in
// the viewer, the roto hotkeys, and the Roto / RotoPaint properties panel.
//
// The tools work on the Roto or RotoPaint node whose properties panel is open
// (the most recently opened one), as is standard. The toolbar has the classic
// groups (select, points, shapes; RotoPaint's brushes): a click picks the group's
// tool, holding it / right-clicking it / its corner arrow opens the group's menu.
// The tool settings row above the viewer is drawRotoToolbar. Viewer controls:
//   Bezier / Cusped Bezier / B-spline / Open Spline (V cycles)  click to add
//                          points (Bezier: click-drag pulls tangents); click the
//                          first point or Enter closes (Open Spline: Enter, or the
//                          last point again, finishes it open);
//                          Backspace removes the last point, Esc cancels
//   Ellipse / Rectangle / Cusped Rectangle  drag a box (Shift: circle / square)
//   Point tools            Add / Remove / Cusp / Smooth Points, Open/Close
//                          Curve, Remove Feather: click a point, curve or shape
//   Select (Q cycles All / Splines / Points / Feather Points)
//                          drag points, tangents (Ctrl breaks), feather points
//                          and their own tangents (orange, on a selected point's
//                          feather / a selected feather point; Ctrl breaks);
//                          click a curve / inside a shape / a stroke to pick it;
//                          drag the transform jack (centre: move, handle: rotate);
//                          marquee in empty space; Shift adds; Ctrl+Alt+click
//                          on a curve inserts a point
//   E / Shift+E            push the selected points' feather out / in
//   Z / Shift+Z            smooth / cusp the selected points
//   Delete, Ctrl+A         delete selected points / select every point
//   double-click a shape   select all its points (any select tool)
//   right-click            the shape menu: copy / paste points, keys, smooth / cusp,
//                          open / close, visible / invert / lock, duplicate, delete
//   Ctrl+C / Ctrl+V        copy the current shape's (selected) points; paste them on
//                          the current shape at the current frame (keyed there)
// RotoPaint adds paint tools: N brush / eraser, C clone / reveal, X blur.
// Drag to paint; Shift+drag sizes the brush; Ctrl+click sets the clone source.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <map>
#include <set>

#include "Keymap.h"
#include "Panels.h"
#include "Tablet.h"
#include "PanelKit.h"
#include "imgui_internal.h"
#include "nodes/PictureMap.h"
#include "nodes/Planar.h"
#include "nodes/PowerRoto.h"

namespace strata::ui {

using roto::Pt;
using roto::Pts;
using Tool = RotoState::Tool;
using Drag = RotoState::Drag;

namespace {

const ImU32 kCurve = IM_COL32(236, 96, 120, 255);
const ImU32 kCurveSel = IM_COL32(255, 196, 80, 255);
const ImU32 kHidden = IM_COL32(150, 110, 120, 120);
const ImU32 kFeather = IM_COL32(236, 96, 120, 110);
const ImU32 kFeatherLink = IM_COL32(236, 70, 90, 210);  // a point to its feather point
const ImU32 kStroke = IM_COL32(120, 190, 255, 200);

const json& itemsOf(const Node* n) {
    static const json empty = json::array();
    return n->params.has("shapes") && n->params.data["shapes"].is_array() ? n->params.data["shapes"] : empty;
}

bool paintNode(const Node* n) { return n->type == "RotoPaint"; }
bool powerNode(const Node* n) { return n->type == "PowerRoto"; }
bool rotoLike(const Node* n) { return n->type == "Roto" || n->type == "RotoPaint" || n->type == "PowerRoto"; }
bool paintTool(Tool t) { return t >= Tool::Brush && t <= Tool::Repair; }
bool powerTool(Tool t) { return t >= Tool::XSpline; }  // Power Roto's own tools
bool freehandTool(Tool t) { return t == Tool::Freehand || t == Tool::MagneticFreehand; }
bool reshapeTool(Tool t) { return t == Tool::MagneticReshape || t == Tool::BrushReshape; }
bool selectTool(Tool t) { return t == Tool::Select || t == Tool::SelectSplines || t == Tool::SelectPoints || t == Tool::SelectFeather; }
bool pointTool(Tool t) { return t >= Tool::AddPoints && t <= Tool::RemoveFeather; }
bool curveTool(Tool t) { return t == Tool::Bezier || t == Tool::CuspedBezier || t == Tool::BSpline || t == Tool::OpenSpline || t == Tool::XSpline; }  // click points
bool boxTool(Tool t) { return t == Tool::Ellipse || t == Tool::Rectangle || t == Tool::CuspedRectangle; }                     // drag a box

// The toolbar's groups (as the classic roto toolbar: select, points, shapes; RotoPaint's brushes).
struct ToolInfo {
    Tool t;
    const char* name;
    const char* key;
    const char* tip;
};
int groupOf(Tool t) {
    if (selectTool(t)) return 0;
    if (pointTool(t)) return 1;
    if (t == Tool::Brush || t == Tool::Eraser) return 3;
    if (t == Tool::Clone || t == Tool::Reveal || t == Tool::Repair) return 4;
    if (t == Tool::Blur || t == Tool::Sharpen || t == Tool::Smear) return 5;
    if (t == Tool::Dodge || t == Tool::Burn) return 6;
    if (reshapeTool(t)) return 7;
    return 2;
}
// Whether node n has tool t (RotoPaint's brushes, Power Roto's own tools).
bool toolAvailable(const Node* n, Tool t) { return paintTool(t) ? paintNode(n) : powerTool(t) ? powerNode(n) : true; }
// The blending modes a shape can have.
const std::vector<const char*>& blendModes(const Node* n) {
    static const std::vector<const char*> classic = {"over", "plus", "minus", "max", "min", "multiply"};
    static const std::vector<const char*> power = {"over", "add", "subtract", "multiply", "difference", "max", "min"};
    return powerNode(n) ? power : classic;
}
const std::vector<ToolInfo>& groupTools(int g) {
    static const std::vector<ToolInfo> groups[8] = {
        {{Tool::Select, "Select All", "", "Select points, tangents, feather points and whole shapes; the transform jack"},
         {Tool::SelectSplines, "Select Splines", "", "Select and move whole shapes"},
         {Tool::SelectPoints, "Select Points", "", "Select and move points and their tangents only"},
         {Tool::SelectFeather, "Select Feather Points", "", "Select and move feather points only"}},
        {{Tool::AddPoints, "Add Points", "", "Click a curve to add a point there"},
         {Tool::RemovePoints, "Remove Points", "", "Click a point to remove it"},
         {Tool::CuspPoints, "Cusp Points", "Shift+Z", "Click a point to make it a corner (no tangents)"},
         {Tool::SmoothPoints, "Smooth Points", "Z", "Click a point to smooth it"},
         {Tool::OpenClose, "Open/Close Curve", "", "Click a shape to open it (a line) or close it"},
         {Tool::RemoveFeather, "Remove Feather", "", "Click a point (or a shape: all of them) to take its feather off"}},
        {{Tool::Bezier, "Bezier", "V", "Click to add points, drag for tangents; click the first point or Enter closes"},
         {Tool::CuspedBezier, "Cusped Bezier", "V", "Click to add corner points (no tangents)"},
         {Tool::BSpline, "B-Spline", "V", "Click to add control points"},
         {Tool::Ellipse, "Ellipse", "V", "Drag a box (Shift: a circle)"},
         {Tool::Rectangle, "Rectangle", "V", "Drag a box (Shift: a square); its corners can be smoothed"},
         {Tool::CuspedRectangle, "Cusped Rectangle", "V", "Drag a box: sharp corners"},
         {Tool::OpenSpline, "Open Spline", "V", "Click points for a line with a width; Enter finishes"},
         {Tool::XSpline, "X-Spline", "V", "Click to add points: each one smooth, a corner or B-spline (the type in the tool bar; Z / Shift+Z / Shift+B: smooth / corner / B-spline)"},
         {Tool::Freehand, "Freehand", "V", "Drag around the shape: it becomes a smooth Bezier (detail: how closely it follows)"},
         {Tool::MagneticFreehand, "Magnetic Freehand", "V", "Drag roughly along an edge in the picture: the shape snaps onto it"}},
        {{Tool::Brush, "Brush", "N", "Drag to paint. Shift+drag: brush size"},
         {Tool::Eraser, "Eraser", "N", "Drag to erase paint"}},
        {{Tool::Clone, "Clone", "C", "Ctrl+click the source, then paint"},
         {Tool::Reveal, "Reveal", "C", "Paint in the bg1 input"},
         {Tool::Repair, "Repair", "C", "Dust-bust: click or paint over dust, scratches or dropouts - the frames either side,\n"
                                       "lined up along the motion, fill in what is on this frame only"}},
        {{Tool::Blur, "Blur", "X", "Paint a blur of the background (effect: how much)"},
         {Tool::Sharpen, "Sharpen", "X", "Paint sharper detail (effect: how much)"},
         {Tool::Smear, "Smear", "X", "Drag the picture along the stroke"}},
        {{Tool::Dodge, "Dodge", "D", "Paint brighter (effect: how much)"},
         {Tool::Burn, "Burn", "D", "Paint darker (effect: how much)"}},
        {{Tool::MagneticReshape, "Magnetic Reshape", "", "Drag near a curve: the points nearest move most, falling off over the radius.\n"
                                                         "Works on the selected shapes (or all of them). Shift+drag: the radius"},
         {Tool::BrushReshape, "Brush Reshape", "", "Brush the curve into shape: points under the circle are pushed along as you drag.\n"
                                                   "Shift+drag: the radius"}}};
    return groups[std::clamp(g, 0, 7)];
}

// A line icon for each tool (drawn, so it is sharp at any size), centred on c, about 2s across.
void toolIcon(ImDrawList* dl, Tool t, ImVec2 c, float s, ImU32 col) {
    const float w = std::max(1.2f, s * 0.12f);
    auto P = [&](float x, float y) { return ImVec2(c.x + x * s, c.y + y * s); };
    auto arrow = [&](float ox, float oy, float k) {  // the selection pointer
        ImVec2 q[7] = {P(ox - 0.55f * k, oy - 0.85f * k), P(ox - 0.55f * k, oy + 0.55f * k), P(ox - 0.2f * k, oy + 0.2f * k),
                       P(ox + 0.05f * k, oy + 0.75f * k), P(ox + 0.25f * k, oy + 0.65f * k), P(ox + 0.0f * k, oy + 0.1f * k),
                       P(ox + 0.45f * k, oy + 0.1f * k)};
        dl->AddConvexPolyFilled(q, 3, col);
        dl->AddPolyline(q, 7, col, ImDrawFlags_Closed, w);
    };
    auto pen = [&](float ox, float oy) {  // the pen nib of the point tools
        ImVec2 q[5] = {P(ox, oy + 0.85f), P(ox - 0.45f, oy + 0.05f), P(ox - 0.25f, oy - 0.65f), P(ox + 0.25f, oy - 0.65f), P(ox + 0.45f, oy + 0.05f)};
        dl->AddPolyline(q, 5, col, ImDrawFlags_Closed, w);
        dl->AddLine(P(ox, oy + 0.85f), P(ox, oy + 0.15f), col, w);
        dl->AddCircleFilled(P(ox, oy + 0.1f), s * 0.1f, col);
    };
    auto curve = [&](bool cusp) {
        if (cusp) {  // corners
            ImVec2 q[4] = {P(-0.85f, 0.6f), P(-0.3f, -0.6f), P(0.3f, 0.5f), P(0.85f, -0.6f)};
            dl->AddPolyline(q, 4, col, 0, w);
            for (auto& v : q) dl->AddRectFilled(ImVec2(v.x - s * 0.1f, v.y - s * 0.1f), ImVec2(v.x + s * 0.1f, v.y + s * 0.1f), col);
        } else {  // a curve through a point, its tangent showing
            dl->AddBezierCubic(P(-0.9f, 0.7f), P(-0.5f, -0.4f), P(0.4f, 0.9f), P(0.9f, -0.5f), col, w);
            const ImVec2 m = P(-0.02f, 0.28f);
            dl->AddLine(P(-0.55f, -0.2f), P(0.5f, 0.75f), col, w * 0.6f);
            dl->AddCircleFilled(P(-0.55f, -0.2f), s * 0.11f, col);
            dl->AddCircleFilled(P(0.5f, 0.75f), s * 0.11f, col);
            dl->AddRectFilled(ImVec2(m.x - s * 0.13f, m.y - s * 0.13f), ImVec2(m.x + s * 0.13f, m.y + s * 0.13f), col);
        }
    };
    switch (t) {
        case Tool::Select: arrow(0, 0, 1); break;
        case Tool::SelectSplines: arrow(-0.25f, -0.1f, 0.8f); dl->AddBezierCubic(P(0.1f, 0.9f), P(0.4f, 0.2f), P(0.7f, 0.9f), P(0.95f, 0.3f), col, w); break;
        case Tool::SelectPoints: arrow(-0.25f, -0.1f, 0.8f); dl->AddRectFilled(P(0.4f, 0.45f), P(0.85f, 0.9f), col); break;
        case Tool::SelectFeather:
            arrow(-0.25f, -0.1f, 0.8f);
            for (int k = 0; k < 3; ++k) dl->AddLine(P(0.35f, 0.3f + k * 0.28f), P(0.95f, 0.3f + k * 0.28f), col, w * 0.8f);
            break;
        case Tool::AddPoints: pen(-0.2f, 0); dl->AddLine(P(0.45f, -0.75f), P(0.95f, -0.75f), col, w); dl->AddLine(P(0.7f, -1.0f), P(0.7f, -0.5f), col, w); break;
        case Tool::RemovePoints: pen(-0.2f, 0); dl->AddLine(P(0.45f, -0.75f), P(0.95f, -0.75f), col, w); break;
        case Tool::CuspPoints: pen(-0.2f, 0); dl->AddPolyline(std::array<ImVec2, 3>{P(0.45f, -0.4f), P(0.45f, -0.95f), P(0.95f, -0.95f)}.data(), 3, col, 0, w); break;
        case Tool::SmoothPoints: pen(-0.2f, 0); dl->PathArcTo(P(0.85f, -0.4f), s * 0.45f, 3.14159f, 4.71f, 8); dl->PathStroke(col, 0, w); break;
        case Tool::OpenClose: pen(-0.2f, 0); dl->AddCircle(P(0.7f, -0.7f), s * 0.25f, col, 0, w); break;
        case Tool::RemoveFeather: pen(-0.2f, 0); dl->AddLine(P(0.5f, -0.95f), P(0.95f, -0.5f), col, w); dl->AddLine(P(0.5f, -0.5f), P(0.95f, -0.95f), col, w); break;
        case Tool::Bezier: curve(false); break;
        case Tool::CuspedBezier: curve(true); break;
        case Tool::BSpline: {
            ImVec2 q[4] = {P(-0.85f, 0.7f), P(-0.4f, -0.8f), P(0.4f, 0.8f), P(0.85f, -0.7f)};
            dl->AddPolyline(q, 4, col, 0, w * 0.5f);
            dl->AddBezierCubic(q[0], P(-0.3f, -0.4f), P(0.3f, 0.4f), q[3], col, w);
            for (auto& v : q) dl->AddCircleFilled(v, s * 0.1f, col);
            break;
        }
        case Tool::Ellipse: dl->AddEllipse(c, ImVec2(s * 0.9f, s * 0.65f), col, 0, 0, w); break;
        case Tool::Rectangle: dl->AddRect(P(-0.85f, -0.6f), P(0.85f, 0.6f), col, s * 0.25f, 0, w); break;
        case Tool::CuspedRectangle:
            dl->AddRect(P(-0.85f, -0.6f), P(0.85f, 0.6f), col, 0, 0, w);
            for (ImVec2 q : {P(-0.85f, -0.6f), P(0.85f, -0.6f), P(0.85f, 0.6f), P(-0.85f, 0.6f)})
                dl->AddRectFilled(ImVec2(q.x - s * 0.13f, q.y - s * 0.13f), ImVec2(q.x + s * 0.13f, q.y + s * 0.13f), col);
            break;
        case Tool::OpenSpline: dl->AddBezierCubic(P(-0.9f, 0.6f), P(-0.4f, -0.9f), P(0.3f, 0.9f), P(0.9f, -0.5f), col, w * 2.2f); break;
        case Tool::XSpline: {  // a curve through a round point, a square corner and past a B-spline point
            dl->AddBezierCubic(P(-0.9f, 0.7f), P(-0.5f, -0.6f), P(0.0f, -0.6f), P(0.2f, 0.1f), col, w);
            dl->AddLine(P(0.2f, 0.1f), P(0.9f, -0.7f), col, w);
            dl->AddCircleFilled(P(-0.42f, -0.28f), s * 0.13f, col);
            dl->AddRectFilled(P(0.1f, 0.0f), P(0.3f, 0.2f), col);
            dl->AddTriangleFilled(P(0.9f, -0.95f), P(1.0f, -0.75f), P(0.8f, -0.75f), col);
            break;
        }
        case Tool::Freehand:
        case Tool::MagneticFreehand: {
            ImVec2 pts[9];
            for (int k = 0; k < 9; ++k) pts[k] = P(-0.9f + k * 0.2f, 0.35f * std::sin(k * 1.3f) + (t == Tool::MagneticFreehand ? 0.25f : 0.0f));
            dl->AddPolyline(pts, 9, col, 0, w);
            if (t == Tool::MagneticFreehand) {  // a magnet
                dl->PathArcTo(P(0, -0.55f), s * 0.35f, 0.0f, 3.14159f, 10);
                dl->PathStroke(col, 0, w * 1.6f);
            }
            break;
        }
        case Tool::MagneticReshape:
        case Tool::BrushReshape: {
            dl->AddCircle(c, s * 0.85f, col, 0, w * 0.8f);
            if (t == Tool::BrushReshape) dl->AddCircleFilled(c, s * 0.3f, col);
            dl->AddBezierCubic(P(-0.9f, 0.5f), P(-0.3f, 0.5f), P(-0.2f, -0.3f), P(0.6f, -0.3f), col, w);
            dl->AddTriangleFilled(P(0.95f, -0.3f), P(0.55f, -0.5f), P(0.55f, -0.1f), col);
            break;
        }
        case Tool::Brush:
            dl->AddLine(P(0.8f, -0.8f), P(-0.1f, 0.2f), col, w * 1.6f);
            dl->AddCircleFilled(P(-0.4f, 0.5f), s * 0.38f, col);
            break;
        case Tool::Eraser: {
            ImVec2 q[4] = {P(-0.9f, 0.3f), P(0.1f, -0.7f), P(0.9f, 0.1f), P(-0.1f, 1.0f)};
            dl->AddPolyline(q, 4, col, ImDrawFlags_Closed, w);
            dl->AddLine(P(-0.4f, -0.2f), P(0.4f, 0.6f), col, w);
            break;
        }
        case Tool::Clone: dl->AddRect(P(-0.7f, 0.2f), P(0.7f, 0.85f), col, 0, 0, w); dl->AddLine(P(0, 0.2f), P(0, -0.4f), col, w * 1.4f); dl->AddCircle(P(0, -0.6f), s * 0.3f, col, 0, w); break;
        case Tool::Reveal: dl->AddCircle(c, s * 0.8f, col, 0, w); dl->AddCircleFilled(c, s * 0.35f, col); break;
        case Tool::Repair:  // a sparkle (the speck that goes away)
            dl->AddLine(P(0, -0.9f), P(0, 0.9f), col, w);
            dl->AddLine(P(-0.9f, 0), P(0.9f, 0), col, w);
            dl->AddLine(P(-0.45f, -0.45f), P(0.45f, 0.45f), col, w * 0.8f);
            dl->AddLine(P(-0.45f, 0.45f), P(0.45f, -0.45f), col, w * 0.8f);
            break;
        case Tool::Blur:
            dl->PathArcTo(P(0, 0.3f), s * 0.55f, -0.3f, 3.14159f + 0.3f, 14);
            dl->PathLineTo(P(0, -0.9f));
            dl->PathStroke(col, ImDrawFlags_Closed, w);
            break;
        case Tool::Sharpen: {  // a triangle (a point)
            ImVec2 q[3] = {P(0, -0.9f), P(0.8f, 0.7f), P(-0.8f, 0.7f)};
            dl->AddPolyline(q, 3, col, ImDrawFlags_Closed, w);
            break;
        }
        case Tool::Smear:  // a finger's swipe
            dl->AddBezierCubic(P(-0.9f, 0.6f), P(-0.3f, 0.6f), P(0.2f, -0.6f), P(0.9f, -0.6f), col, w);
            dl->AddCircleFilled(P(0.9f, -0.6f), s * 0.22f, col);
            break;
        case Tool::Dodge:  // a lollipop (the classic dodge tool)
            dl->AddCircle(P(0, -0.35f), s * 0.45f, col, 0, w);
            dl->AddLine(P(0, 0.1f), P(0, 0.95f), col, w * 1.4f);
            break;
        case Tool::Burn:  // a hand cupping light: a filled half
            dl->AddCircle(c, s * 0.8f, col, 0, w);
            dl->PathArcTo(c, s * 0.8f, 1.5708f, 4.712f, 12);
            dl->PathFillConvex(col);
            break;
    }
}

// Rectangle points with tangents along its edges (straight, but the corners can be smoothed).
Pts rectangleSmooth(double x1, double y1, double x2, double y2) {
    Pts p = roto::rectangle(x1, y1, x2, y2);
    for (size_t i = 0; i < p.size(); ++i) {
        const Pt& prev = p[(i + p.size() - 1) % p.size()];
        const Pt& next = p[(i + 1) % p.size()];
        p[i].lx = (prev.x - p[i].x) / 3, p[i].ly = (prev.y - p[i].y) / 3;
        p[i].rx = (next.x - p[i].x) / 3, p[i].ry = (next.y - p[i].y) / 3;
    }
    return p;
}

// Locked: the item, or a layer it's in.
bool lockedItem(const roto::Layers& layers, const json& s) {
    if (s.value("locked", false)) return true;
    std::string p = s.value("parent", std::string());
    for (int guard = 0; !p.empty() && guard < 64; ++guard) {
        const json* up = layers.find(p);
        if (!up) break;
        if (up->value("locked", false)) return true;
        p = up->value("parent", std::string());
    }
    return false;
}
bool lockedItem(const json& items, const json& s) {
    if (s.value("locked", false)) return true;
    return s.value("parent", std::string()).empty() ? false : lockedItem(roto::Layers(items), s);
}

// What a new shape starts with (the tool settings bar).
void newShapeSettings(json& s, const RotoState& r, double frame) {
    if (r.newColor[0] != 1 || r.newColor[1] != 1 || r.newColor[2] != 1) s["color"] = {r.newColor[0], r.newColor[1], r.newColor[2], 1.0};
    if (r.newBlend != "over") s["blend"] = r.newBlend;
    if (r.newOpacity != 1) s["opacity"] = r.newOpacity;
    if (r.newLife != "all") s["life"] = {{"type", r.newLife}, {"start", std::round(frame)}, {"end", std::round(frame)}};
}

// Queue a change to the node's item list.
void editShapes(App& app, const std::string& node, std::function<void(json&)> fn) {
    app.edit([node, fn](Comp& c) {
        Node* n = c.find(node);
        if (!n) return;
        json& s = n->params.data["shapes"];
        if (!s.is_array()) s = json::array();
        fn(s);
        n->paramsChanged();
    });
}

// The eyedropper for the colour of shapes / strokes `to`. Their alpha stays: a plate's is often 0.
void pickItemsColor(App& app, UiState& ui, const char* id, const std::string& node, std::set<int> to) {
    const std::string what = to.empty() ? "color" : "item " + std::to_string(*to.begin() + 1) + " color";
    pickColorButton(ui, id, node, what, [&app, node, to](const float* c) {
        app.checkpoint();
        editShapes(app, node, [to, rgb = std::array<float, 3>{c[0], c[1], c[2]}](json& sh) {
            for (int j : to) {
                if (j >= (int)sh.size()) continue;
                json a = 1.0;
                if (sh[j].contains("color") && sh[j]["color"].is_array() && sh[j]["color"].size() > 3) a = sh[j]["color"][3];
                sh[j]["color"] = json::array({rgb[0], rgb[1], rgb[2], a});
            }
        });
    });
}

// A row's colour fields, with room after them for the eyedropper and the keyframe button.
void colorFieldWidth() {
    const float after = (ImGui::GetFrameHeight() + ImGui::GetStyle().ItemSpacing.x) * 2;
    ImGui::SetNextItemWidth(std::clamp(ImGui::GetContentRegionAvail().x - after, 80.0f, ImGui::CalcItemWidth()));
}

// The eyedropper for a tool's colour (the brush, new shapes): `to` is one of RotoState's.
void pickToolColor(UiState& ui, const char* id, const std::string& node, const char* what, float* to) {
    pickColorButton(ui, id, node, what, [to](const float* c) { std::copy(c, c + 3, to); });
}

std::string uniqueName(const json& items, const std::string& base) {
    for (int i = 1;; ++i) {
        std::string nm = base + std::to_string(i);
        bool taken = false;
        for (auto& s : items)
            if (s.value("name", "") == nm) taken = true;
        if (!taken) return nm;
    }
}

// Points in screen space (an affine map, so tangents and feathers map linearly).
// A closed loop drawn dashed (a feather's edge).
void dashedPolyline(ImDrawList* dl, const std::vector<roto::V2>& pts, ImU32 col, float dash = 4.0f, float gap = 4.0f) {
    if (pts.size() < 2) return;
    double carry = 0;
    bool on = true;
    for (size_t k = 0; k < pts.size(); ++k) {
        const roto::V2 a = pts[k], b = pts[(k + 1) % pts.size()];
        const double len = std::hypot(b.x - a.x, b.y - a.y);
        double pos = 0;
        while (pos < len) {
            const double step = std::min(len - pos, (on ? dash : gap) - carry);
            if (on) {
                const double t0 = pos / len, t1 = (pos + step) / len;
                dl->AddLine(ImVec2((float)(a.x + (b.x - a.x) * t0), (float)(a.y + (b.y - a.y) * t0)),
                            ImVec2((float)(a.x + (b.x - a.x) * t1), (float)(a.y + (b.y - a.y) * t1)), col, 1.0f);
            }
            pos += step;
            carry += step;
            if (carry >= (on ? dash : gap) - 1e-9) carry = 0, on = !on;
        }
    }
}

Pts toScreenPts(const Pts& pts, const ViewXf& xf) {
    Pts r = pts;
    if (xf.mapped) {  // (every handle as a position: a corner pin bends them)
        for (auto& p : r)
            p = roto::mapPt(p, [&](double x, double y) {
                const ImVec2 s = xf.toScreen(x, y);
                return roto::V2{s.x, s.y};
            });
        return r;
    }
    for (auto& p : r) {
        ImVec2 s = xf.toScreen(p.x, p.y);
        p.x = s.x;
        p.y = s.y;
        p.lx *= xf.zoom * xf.par;
        p.ly *= -xf.zoom;
        p.rx *= xf.zoom * xf.par;
        p.ry *= -xf.zoom;
        p.fx *= xf.zoom * xf.par;
        p.fy *= -xf.zoom;
        p.flx *= xf.zoom * xf.par;
        p.fly *= -xf.zoom;
        p.frx *= xf.zoom * xf.par;
        p.fry *= -xf.zoom;
    }
    return r;
}

float distToSeg(ImVec2 p, roto::V2 a, roto::V2 b, double* tOut = nullptr) {
    double dx = b.x - a.x, dy = b.y - a.y, l2 = dx * dx + dy * dy;
    double t = l2 > 0 ? ((p.x - a.x) * dx + (p.y - a.y) * dy) / l2 : 0;
    t = std::clamp(t, 0.0, 1.0);
    if (tOut) *tOut = t;
    return (float)std::hypot(a.x + t * dx - p.x, a.y + t * dy - p.y);
}

bool insidePoly(const std::vector<roto::V2>& poly, ImVec2 p) {
    int wind = 0;
    for (size_t i = 0, n = poly.size(); i < n; ++i) {
        const auto& a = poly[i];
        const auto& b = poly[(i + 1) % n];
        if ((a.y <= p.y) != (b.y <= p.y)) {
            double x = a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y);
            if (x > p.x) wind += b.y > a.y ? 1 : -1;
        }
    }
    return wind != 0;
}

float dist(ImVec2 a, ImVec2 b) { return std::hypot(a.x - b.x, a.y - b.y); }
ImVec2 iv(const roto::V2& v) { return ImVec2((float)v.x, (float)v.y); }

void polyline(ImDrawList* dl, const std::vector<roto::V2>& poly, ImU32 col, bool closed, float th) {
    if (poly.size() < 2) return;
    std::vector<ImVec2> line;
    line.reserve(poly.size());
    for (auto& v : poly) line.push_back(iv(v));
    dl->AddPolyline(line.data(), (int)line.size(), col, closed ? ImDrawFlags_Closed : 0, th);
}

// Centroid of a shape's control points (where new transforms pivot).
roto::V2 centroid(const Pts& p) {
    roto::V2 c;
    for (auto& q : p) {
        c.x += q.x;
        c.y += q.y;
    }
    if (!p.empty()) {
        c.x /= p.size();
        c.y /= p.size();
    }
    return c;
}

// The pivot of an item's transform (its centre, or the centroid of its points).
roto::V2 pivotOf(const json& s, double frame) {
    if (s.contains("transform") && s["transform"].contains("center") && s["transform"]["center"].is_array()) {
        const json& c = s["transform"]["center"];
        return {params::evalScalar(c[0], frame, 0), params::evalScalar(c[1], frame, 0)};
    }
    if (roto::isStroke(s)) {
        roto::V2 c;
        int n = 0;
        for (auto& e : s.value("points", json::array()))
            if (e.is_array() && e.size() >= 2) {
                c.x += e[0].get<double>();
                c.y += e[1].get<double>();
                ++n;
            }
        if (n) {
            c.x /= n;
            c.y /= n;
        }
        return c;
    }
    return centroid(roto::pointsAt(s, frame));
}

const char* toolName(Tool t) {
    for (int g = 0; g < 8; ++g)
        for (auto& ti : groupTools(g))
            if (ti.t == t) return ti.name;
    return "";
}

const char* strokeTool(Tool t) {
    switch (t) {
        case Tool::Eraser: return "eraser";
        case Tool::Clone: return "clone";
        case Tool::Reveal: return "reveal";
        case Tool::Repair: return "repair";
        case Tool::Blur: return "blur";
        case Tool::Sharpen: return "sharpen";
        case Tool::Smear: return "smear";
        case Tool::Dodge: return "dodge";
        case Tool::Burn: return "burn";
        default: return "paint";
    }
}

// The stroke being painted, as it will be saved (in image space, before tracked paint moves it into
// a layer): the toolbar's settings with `r.strokePts`.
json newStrokeJson(const RotoState& r, const json& items, double frame, bool named = true) {
    json pts = json::array();
    for (auto& p : r.strokePts) pts.push_back({std::round(p.x * 100) / 100, std::round(p.y * 100) / 100, p.pressure});
    const char* tool = strokeTool(r.tool);
    std::string base = toolName(r.tool);
    json s = {{"name", named ? uniqueName(items, base) : base}, {"kind", "stroke"}, {"tool", tool}, {"points", pts},
              {"size", r.brushSize}, {"hardness", r.brushHardness}, {"opacity", r.brushOpacity}, {"spacing", r.brushSpacing}};
    if (std::fabs(r.brushAspect - 1) > 1e-6) s["aspect"] = r.brushAspect;  // round on the picture as shown
    if (r.tool == Tool::Brush) s["color"] = {r.brushColor[0], r.brushColor[1], r.brushColor[2], r.brushColor[3]};
    if (r.tool == Tool::Clone) s["offset"] = {std::round(r.cloneOffset.x * 100) / 100, std::round(r.cloneOffset.y * 100) / 100};
    if (r.tool == Tool::Clone || r.tool == Tool::Reveal) {  // where it takes its pixels from
        const std::string src = r.tool == Tool::Clone ? r.cloneSourceInput : r.revealSourceInput;
        if (src != (r.tool == Tool::Clone ? "bg" : "bg1")) s["source"] = src;
        if (r.cloneTimeOffset != 0 || r.cloneTimeAbsolute) {
            s["time_offset"] = r.cloneTimeOffset;
            if (r.cloneTimeAbsolute) s["time_mode"] = "absolute";
        }
        if (r.tool == Tool::Clone && r.cloneRotate != 0) s["source_rotate"] = r.cloneRotate;
        if (r.cloneAlignFlow && (r.cloneTimeOffset != 0 || r.cloneTimeAbsolute)) s["align"] = "flow";
        if (r.tool == Tool::Clone && r.cloneScale != 1) s["source_scale"] = r.cloneScale;
    }
    if (r.tool == Tool::Blur || r.tool == Tool::Sharpen || r.tool == Tool::Smear || r.tool == Tool::Dodge || r.tool == Tool::Burn)
        s["effect"] = r.brushEffect;
    if ((r.tool == Tool::Dodge || r.tool == Tool::Burn) && r.brushRange != "all") s["range"] = r.brushRange;
    if (r.brushBuildUp) s["build_up"] = true;
    if (r.paintGrain && (r.tool == Tool::Brush || r.tool == Tool::Blur)) s["grain"] = 1.0;
    if (!r.pressureSize || r.pressureOpacity || r.pressureHardness)
        s["pressure"] = {{"size", r.pressureSize}, {"opacity", r.pressureOpacity}, {"hardness", r.pressureHardness}};
    if (r.paintSingleFrame || r.tool == Tool::Repair)  // (a repair is always for this frame: dust is)
        s["life"] = {{"type", "single"}, {"start", std::round(frame)}};
    return s;
}

// Where a clone / reveal stroke takes its pixels, as "bg@1001" (which picture, which frame), or "" when
// that is the picture the viewer shows (the painted picture, fg, on this frame) or the stroke takes none.
std::string paintSourceOf(const json& s, double frame) {
    const std::string tool = s.value("tool", std::string("paint"));
    if (tool != "clone" && tool != "reveal") return "";
    const std::string src = s.value("source", std::string(tool == "reveal" ? "bg1" : "bg"));
    const double off = s.value("time_offset", 0.0);
    const double f = s.value("time_mode", std::string("relative")) == "absolute" ? off : frame + off;
    if (src == "fg" && f == frame) return "";
    char b[96];
    std::snprintf(b, sizeof b, "%s@%.6g", src.c_str(), f);
    return b;
}

// The live preview of a stroke being painted (the classic paint feedback): a mesh over the stroke
// whose vertices carry the brush's coverage, worked out as the renderer does it (soft edge, spacing,
// pressure, no dab pile-up). A clone shows the viewer's own pixels from its source - through the
// viewer's display transform, so they match - a brush its colour, and dodge, burn, blur and sharpen
// their effect on the viewer's pixels (the viewer's shader works it out as the render does, #166);
// tools whose result needs a render (reveal, repair, smear, eraser) show where they act, lightly, until it lands.
// A curve of the image as a polyline on the screen.
std::vector<roto::V2> screenLine(const Pts& pts, bool closed, const ViewXf& xf) {
    if (!xf.mapped || pts.empty()) return roto::flatten(toScreenPts(pts, xf), closed, 1.0);
    const roto::V2 c = centroid(pts);
    const ViewXf flat = xf.flatAt(c.x, c.y);
    auto line = roto::flatten(toScreenPts(pts, flat), closed, 1.0);
    for (auto& v : line) {
        const ImVec2 s = xf.place(flat, v.x, v.y);
        v = {s.x, s.y};
    }
    return line;
}

// A circle of the image (`radius` up and down, `radius / aspect` sideways) as the screen shows it.
void imageRing(ImDrawList* dl, const ViewXf& xf, double x, double y, double radius, double aspect, ImU32 col) {
    ImVec2 p[48];
    for (int k = 0; k < 48; ++k) p[k] = xf.toScreen(x + radius / aspect * std::cos(k * M_PI / 24), y + radius * std::sin(k * M_PI / 24));
    dl->AddPolyline(p, 48, col, ImDrawFlags_Closed, 1.0f);
}

void drawStrokePreview(ImDrawList* dl, const ViewXf& xf, const UiState& ui, const json& s) {
    const auto pts = roto::strokePoints(s, 0);
    if (pts.empty() || xf.zoom <= 0) return;
    const roto::Brush brush = roto::brushOf(s);
    const double size = s.value("size", 25.0), opacity = std::clamp(s.value("opacity", 1.0), 0.0, 1.0);
    const std::string tool = s.value("tool", std::string("paint"));
    const double reach = size + 2;  // (pressure can double a dab)
    double x1 = 1e30, y1 = 1e30, x2 = -1e30, y2 = -1e30;
    for (auto& q : pts) x1 = std::min(x1, q.x), y1 = std::min(y1, q.y), x2 = std::max(x2, q.x), y2 = std::max(y2, q.y);
    x1 -= reach / brush.aspect, y1 -= reach, x2 += reach / brush.aspect, y2 += reach;
    // the coverage grid: a vertex every ~1.5 screen pixels (coarser for a huge stroke). At 3 px a hard
    // brush's edge was stepped while it was painted and turned smooth when the render landed (#225).
    const double mx = (x1 + x2) / 2, my = (y1 + y2) / 2, local = xf.sizeAt(mx, my);
    double g = local / 1.5;
    while ((x2 - x1) * (y2 - y1) * g * g > 250000) g *= 0.8;
    const int gx1 = (int)std::floor(x1 * g), gy1 = (int)std::floor(y1 * g), gx2 = (int)std::ceil(x2 * g) + 1, gy2 = (int)std::ceil(y2 * g) + 1;
    const int W = gx2 - gx1, H = gy2 - gy1;
    if (W < 2 || H < 2) return;
    std::vector<float> cov;
    roto::rasterizeStroke(pts, g, brush, {gx1, gy1, gx2, gy2}, cov);
    if ((int)cov.size() != W * H) return;
    auto at = [&](int i, int j) { return cov[(size_t)j * W + i]; };

    // what each vertex shows
    const auto& vi = ui.viewerImage;
    // paint: drawn by the viewer's shader over its own picture, blended in the working space and then through
    // the display transform, as the render will be - a soft dark edge on a bright plate looked fuller live
    // than once rendered (blended on the display's values), so strokes seemed to shrink when they landed (#166)
    const bool paintLive = tool == "paint" && vi.tex && !vi.bounds.empty() && s.contains("color") && s["color"].is_array() &&
                           s["color"].size() >= 4;
    const int fxMode = tool == "dodge" ? 2 : tool == "burn" ? 3 : tool == "blur" ? 4 : tool == "sharpen" ? 5 : 0;
    const bool fxLive = fxMode && vi.tex && !vi.bounds.empty() && vi.scale > 0;
    // clone / reveal: from the viewed picture, or from the source rendered beside it (bg, bg1, another frame, #225)
    const std::string srcKey = paintSourceOf(s, ui.paintSourceFrame);
    const auto& ps = ui.paintSource;
    const bool fromSource = !srcKey.empty() && ps.tex && ps.key == srcKey && !ps.bounds.empty() && ps.scale > 0;
    const bool cloneLive = tool == "clone" || fromSource;  // (a clone's source not rendered yet: the viewed picture meanwhile)
    const bool textured = (cloneLive || paintLive || fxLive) && vi.tex && !vi.bounds.empty();
    // clone: destination -> source (rotate / scale about the stroke's start, then the offset), as the renderer
    double m00 = 1, m01 = 0, m10 = 0, m11 = 1, mtx = 0, mty = 0;
    if (textured && !paintLive && !fxLive) {
        double ox = 0, oy = 0;
        if (s.contains("offset") && s["offset"].is_array() && s["offset"].size() == 2) ox = s["offset"][0].get<double>(), oy = s["offset"][1].get<double>();
        const double rot = s.value("source_rotate", 0.0) * M_PI / 180.0, scl = std::max(1e-3, s.value("source_scale", 1.0));
        const double c = std::cos(-rot) / scl, sn = std::sin(-rot) / scl;
        m00 = c, m01 = -sn, m10 = sn, m11 = c;
        mtx = pts[0].x - (m00 * pts[0].x + m01 * pts[0].y) - ox;
        mty = pts[0].y - (m10 * pts[0].x + m11 * pts[0].y) - oy;
        if (xf.mapped) {  // from the picture shown back to the painted one, and (no source of its own) out again
            auto affineAt = [](const roto::Xf& m, double x, double y) {  // (a corner pin: as it is around that point)
                const roto::V2 o = ViewXf::project(m, x, y), u = ViewXf::project(m, x + 0.5, y), v = ViewXf::project(m, x, y + 0.5);
                roto::Xf r;
                r.a = (u.x - o.x) * 2, r.c = (u.y - o.y) * 2, r.b = (v.x - o.x) * 2, r.d = (v.y - o.y) * 2;
                r.tx = o.x - r.a * x - r.b * y, r.ty = o.y - r.c * x - r.d * y;
                return r;
            };
            roto::Xf M;
            M.a = m00, M.b = m01, M.c = m10, M.d = m11, M.tx = mtx, M.ty = mty;
            const roto::V2 from = M.apply(mx, my);
            M = M * affineAt(xf.fwd, mx, my).inverse();
            if (!fromSource) M = affineAt(xf.fwd, from.x, from.y) * M;
            m00 = M.a, m01 = M.b, m10 = M.c, m11 = M.d, mtx = M.tx, mty = M.ty;
        }
    }
    float cr = 1, cg = 1, cb = 1, ca = 0.3f;  // (what the tools without a picture here show)
    DisplayParams dp = vi.dp;
    if (paintLive) {
        const float a = s["color"][3].get<float>();
        for (int k = 0; k < 3; ++k) dp.paintRGB[k] = s["color"][k].get<float>() * a;
        dp.paint = 1;
        ca = 1;  // (the vertex alpha is the coverage x opacity: the shader does the rest)
    } else if (textured && cloneLive && vi.scale > 0 && vi.bounds.width() > 0 && vi.bounds.height() > 0) {
        // clone: the shader blends the source over the destination in the working space, as the render
        // does (#166). The vertices carry the destination's uv; the source's is a uv -> uv transform,
        // into the viewed picture or the source's own texture (its region and scale, #225).
        const double bw = vi.bounds.width(), bh = vi.bounds.height(), bx = vi.bounds.x1, by = vi.bounds.y1, sc = vi.scale;
        const Box& sb = fromSource ? ps.bounds : vi.bounds;
        const double ss = fromSource ? ps.scale : sc, sw = sb.width(), sh = sb.height();
        const double k = ss / sc;  // (destination pixels -> source texture pixels)
        dp.paint = 6;
        dp.paintSrcTex = fromSource ? ps.tex : 0;
        dp.paintXfU[0] = (float)(k * m00 * bw / sw), dp.paintXfU[1] = (float)(k * m01 * bh / sw);
        dp.paintXfU[2] = (float)((k * (m00 * bx + m01 * by) + ss * mtx - sb.x1) / sw);
        dp.paintXfV[0] = (float)(k * m10 * bw / sh), dp.paintXfV[1] = (float)(k * m11 * bh / sh);
        dp.paintXfV[2] = (float)((k * (m10 * bx + m11 * by) + ss * mty - sb.y1) / sh);
        m00 = 1, m01 = 0, m10 = 0, m11 = 1, mtx = 0, mty = 0;
        ca = 1;
    } else if (fxLive) {  // the effect on the viewer's own pixels, as the render will work it out (Roto.cpp)
        const double effect = s.value("effect", 1.0);
        const std::string range = s.value("range", std::string("all"));
        const double rb = tool == "sharpen" ? size * 0.08 : size * 0.25 * std::max(0.1, effect);  // (image pixels)
        dp.paint = fxMode;
        dp.paintFx[0] = (float)effect;
        dp.paintFx[1] = range == "shadows" ? 1.f : range == "midtones" ? 2.f : range == "highlights" ? 3.f : 0.f;
        dp.paintFx[2] = (float)std::max(1.0, std::round(rb * local / xf.zoom * vi.scale));
        ca = 1;
    } else if (tool == "paint" && s.contains("color") && s["color"].is_array() && s["color"].size() >= 4) {
        cr = std::clamp(s["color"][0].get<float>(), 0.f, 1.f), cg = std::clamp(s["color"][1].get<float>(), 0.f, 1.f);
        cb = std::clamp(s["color"][2].get<float>(), 0.f, 1.f), ca = std::clamp(s["color"][3].get<float>(), 0.f, 1.f);
    } else if (tool == "burn") {
        cr = cg = cb = 0, ca = 0.35f;
    } else if (tool == "dodge") {
        ca = 0.35f;
    } else if (textured) {
        ca = 1;
    }
    const ImVec2 white = ImGui::GetDrawListSharedData()->TexUvWhitePixel;
    if (textured) viewerBeginDisplay(dl, vi.tex, dp);
    for (int j = 0; j + 1 < H; ++j)
        for (int i = 0; i + 1 < W; ++i) {
            const float c00 = at(i, j), c10 = at(i + 1, j), c11 = at(i + 1, j + 1), c01 = at(i, j + 1);
            if (c00 <= 0 && c10 <= 0 && c11 <= 0 && c01 <= 0) continue;
            dl->PrimReserve(6, 4);
            const ImDrawIdx base = (ImDrawIdx)dl->_VtxCurrentIdx;
            const int ci[4] = {i, i + 1, i + 1, i}, cj[4] = {j, j, j + 1, j + 1};
            const float cv[4] = {c00, c10, c11, c01};
            for (int k = 0; k < 4; ++k) {
                const double ix = (gx1 + ci[k] + 0.5) / g, iy = (gy1 + cj[k] + 0.5) / g;  // image coordinates
                ImVec2 uv = white;
                if (textured) {
                    const roto::V2 q = xf.mapped ? ViewXf::project(xf.fwd, ix, iy) : roto::V2{ix, iy};  // (on the picture shown)
                    const double sx = (m00 * q.x + m01 * q.y + mtx) * vi.scale, sy = (m10 * q.x + m11 * q.y + mty) * vi.scale;
                    uv = ImVec2((float)((sx - vi.bounds.x1) / vi.bounds.width()), (float)((sy - vi.bounds.y1) / vi.bounds.height()));
                }
                const float a = std::clamp(cv[k] * (float)opacity * ca, 0.f, 1.f);
                dl->PrimWriteVtx(xf.toScreen(ix, iy), uv, ImGui::ColorConvertFloat4ToU32(ImVec4(cr, cg, cb, a)));
            }
            dl->PrimWriteIdx(base), dl->PrimWriteIdx((ImDrawIdx)(base + 1)), dl->PrimWriteIdx((ImDrawIdx)(base + 2));
            dl->PrimWriteIdx(base), dl->PrimWriteIdx((ImDrawIdx)(base + 2)), dl->PrimWriteIdx((ImDrawIdx)(base + 3));
        }
    if (textured) viewerEndDisplay(dl);
}

// Tracked paint: a layer that follows a Tracker (its match-move, as transform keys) or a
// PlanarTracker (its plane, as matrix keys), relative to `ref` - so it is still at `ref`.
// Null (with the reason in `why`) when the tracker has nothing to follow.
json followLayer(App& app, Node* tracker, double ref, std::string& why) {
    json layer = {{"kind", "layer"}, {"name", "track_" + tracker->name}, {"visible", true}, {"follows", tracker->name}, {"reference", ref}};
    if (tracker->type == "PlanarTracker") {
        const json pk = tracker->params.data.value("keys", json::array());
        const auto hr = planar::homographyAt(pk, ref);
        if (!hr || pk.empty()) {
            why = tracker->name + " isn't tracked on this frame";
            return nullptr;
        }
        const planar::H3 hri = planar::inverse(*hr);
        json m = json::array();
        for (int k = 0; k < 9; ++k) m.push_back({{"keys", json::array()}, {"interp", "linear"}});
        for (auto& key : pk) {
            const double f = key[0].get<double>();
            planar::H3 rel = planar::mul(*planar::homographyAt(pk, f), hri);
            for (int k = 0; k < 9; ++k) m[k]["keys"].push_back({f, rel[k] / rel[8]});
        }
        layer["matrix"] = m;
        return layer;
    }
    const double par = nodeAspectUI(app, tracker, ref);
    auto mm = trackerMatchMove(tracker, ref, par);
    if (mm.empty()) {
        why = tracker->name + " has no solvable tracks (turn on T, R or S)";
        return nullptr;
    }
    followMotion(layer, mm, par);
    return layer;
}

// Commit the Bezier / B-spline being drawn as a new shape (closed; an open spline stays open).
void closeDrawing(App& app, UiState& ui, Node* n) {
    RotoState& r = ui.roto;
    const bool open = r.tool == Tool::OpenSpline;
    if (r.drawPts.size() >= (open ? 2u : 3u)) {
        Pts pts = r.drawPts;
        double frame = app.frame;
        bool ak = r.autokey;
        bool bs = r.tool == Tool::BSpline, xs = r.tool == Tool::XSpline;
        std::string name = uniqueName(itemsOf(n), bs ? "Bspline" : xs ? "Xspline" : open ? "OpenSpline" : "Bezier");
        int index = (int)itemsOf(n).size();
        roto::V2 c = centroid(pts);
        json base = {{"name", name}, {"kind", bs ? "bspline" : xs ? "xspline" : "bezier"}, {"closed", !open},
                     {"transform", {{"center", {std::round(c.x), std::round(c.y)}}}}};
        if (open) base["width"] = r.newWidth;
        newShapeSettings(base, r, frame);
        app.checkpoint();
        editShapes(app, n->name, [pts, frame, ak, base](json& shapes) {
            json s = base;
            roto::setPointsAt(s, frame, pts, ak);
            shapes.push_back(s);
        });
        r.sel.clear();
        for (int i = 0; i < (int)pts.size(); ++i) r.sel.insert({index, i});
        r.curShape = index;
        r.node = n->name;
        r.tool = Tool::Select;  // a finished shape: straight back to selecting / adjusting it
    }
    r.drawing = false;
    r.drawPts.clear();
}

void setTool(App& app, UiState& ui, Node* n, Tool t) {
    RotoState& r = ui.roto;
    if (r.drawing && n) closeDrawing(app, ui, n);
    r.drawing = false;
    r.drawPts.clear();
    r.tool = t;
    r.lastOf[groupOf(t)] = t;  // the group's button shows (and picks) it from now on
    // the select and draw tools work on the overlays: picking one turns them back on. Painting needs none, and
    // goes back to how it was (#245)
    if (!paintTool(t)) ui.viewer.overlays = true;
    else if (r.paintBare && n && paintNode(n)) ui.viewer.overlays = false;
}

// Selected points grouped by item.
std::map<int, std::vector<int>> selByShape(const RotoState& r) {
    std::map<int, std::vector<int>> m;
    for (auto& [s, p] : r.sel) m[s].push_back(p);
    return m;
}

std::set<int> selItemsOf(const RotoState& r) {
    std::set<int> m;
    for (auto& [s, p] : r.sel) m.insert(s);
    return m;
}

// How many layers an item is inside.
int layerDepth(const json& items, const json& s) {
    int d = 0;
    std::string p = s.value("parent", std::string());
    while (!p.empty() && d < 32) {
        const json* up = nullptr;
        for (auto& it : items)
            if (roto::isLayer(it) && it.value("name", std::string()) == p) up = &it;
        if (!up) break;
        ++d;
        p = up->value("parent", std::string());
    }
    return d;
}

// Is `item` (somewhere) inside the layer called `layer`?
bool layerInside(const json& items, const json& item, const std::string& layer) {
    std::string p = item.value("parent", std::string());
    for (int d = 0; !p.empty() && d < 32; ++d) {
        if (p == layer) return true;
        const json* up = nullptr;
        for (auto& it : items)
            if (roto::isLayer(it) && it.value("name", std::string()) == p) up = &it;
        if (!up) break;
        p = up->value("parent", std::string());
    }
    return false;
}

// The selected points (else every point of the current item, else of every item) as tracks of a
// new Tracker node, over the comp's range.
void exportPointsToTracker(App& app, Node* n, const RotoState& r, const json& items) {
    std::vector<std::pair<int, int>> pts(r.sel.begin(), r.sel.end());
    const double f = app.frame;
    auto allOf = [&](int si) {
        const json& s = items[si];
        if (roto::isLayer(s)) return;
        const int count = roto::isStroke(s) ? (int)s.value("points", json::array()).size() : (int)roto::pointsAt(s, f).size();
        for (int pi = 0; pi < count; ++pi) pts.push_back({si, pi});
    };
    if (pts.empty() && r.curShape >= 0 && r.curShape < (int)items.size()) allOf(r.curShape);
    if (pts.empty())
        for (int si = 0; si < (int)items.size(); ++si) allOf(si);
    const double first = app.comp->firstFrame, last = app.comp->lastFrame;
    json tracks = roto::pointsToTracks(items, pts, first, last);
    if (tracks.empty()) {
        app.message("no points to export");
        return;
    }
    if (tracks.size() > 200) {
        app.message("that's " + std::to_string(tracks.size()) + " points: select the ones to export (at most 200)");
        return;
    }
    const std::string src = n->input(0) ? n->input(0)->name : "";
    const json uij = {{"x", n->ui.value("x", 0.0) + 160}, {"y", n->ui.value("y", 0.0)}};
    const size_t count = tracks.size();
    const std::string from = n->name;
    app.checkpoint();
    app.edit([&app, tracks, uij, src, count, from](Comp& c) {
        Node* t = c.addNode("Tracker", "Tracker", {{"tracks", tracks}}, uij);
        if (!t) return;
        if (Node* s = c.find(src)) c.setInput(t, 0, s);
        app.selection = {t->name};
        app.message(t->name + ": " + std::to_string(count) + " track(s) from " + from + "'s points");
    });
}

// Apply `fn` to the control points of every shape with selected points, at the current frame.
void editSelectedPoints(App& app, UiState& ui, Node* n,
                        std::function<void(Pts&, const json& shape, const std::vector<int>&)> fn) {
    auto groups = selByShape(ui.roto);
    if (groups.empty()) return;
    double frame = app.frame;
    bool ak = ui.roto.autokey;
    app.checkpoint();
    editShapes(app, n->name, [groups, frame, ak, fn](json& shapes) {
        for (auto& [si, pts] : groups) {
            if (si < 0 || si >= (int)shapes.size() || roto::isStroke(shapes[si])) continue;
            json& s = shapes[si];
            Pts cur = roto::pointsAt(s, frame);
            fn(cur, s, pts);
            roto::setPointsAt(s, frame, cur, ak);
        }
    });
}

void deleteSelected(App& app, UiState& ui, Node* n) {
    auto groups = selByShape(ui.roto);
    if (groups.empty()) return;
    double frame = app.frame;
    app.checkpoint();
    editShapes(app, n->name, [groups, frame](json& shapes) {
        // From the last item down so indices stay valid.
        for (auto it = groups.rbegin(); it != groups.rend(); ++it) {
            int si = it->first;
            if (si < 0 || si >= (int)shapes.size()) continue;
            if (roto::isStroke(shapes[si])) {
                shapes.erase(shapes.begin() + si);  // strokes go as a whole
                continue;
            }
            size_t count = roto::pointsAt(shapes[si], frame).size();
            if (count - it->second.size() < 3) shapes.erase(shapes.begin() + si);
            else roto::deletePoints(shapes[si], it->second);
        }
    });
    ui.roto.sel.clear();
    ui.roto.curShape = -1;
}

// Copied points (Ctrl+C in the viewer, or the right-click menus): one shape's points at a frame, in
// its own space, and which of them were copied. Ctrl+V puts them on the current shape at the
// current frame - the same shape on another frame (copy a key to another time) or another shape
// with as many points. Shared by every roto node, so points go from a Roto to a Power Roto.
struct PointClip {
    bool set = false;
    Pts pts;               // all of the shape's points
    std::vector<int> idx;  // the ones copied (all of them for a whole shape)
    std::string shape;
    double frame = 0;
};
PointClip gPointClip;

// The shape copy / paste works on: the current one, else the only one with points selected.
int clipShape(const RotoState& r, const json& items) {
    auto ok = [&](int i) { return i >= 0 && i < (int)items.size() && !roto::isStroke(items[i]) && !roto::isLayer(items[i]); };
    if (ok(r.curShape)) return r.curShape;
    const std::set<int> s = selItemsOf(r);
    return s.size() == 1 && ok(*s.begin()) ? *s.begin() : -1;
}

bool copyPoints(App& app, UiState& ui, Node* n) {
    RotoState& r = ui.roto;
    const json& items = itemsOf(n);
    const int si = clipShape(r, items);
    if (si < 0) return false;
    PointClip c;
    c.pts = roto::pointsAt(items[si], app.frame);
    for (auto& [s, p] : r.sel)
        if (s == si && p < (int)c.pts.size()) c.idx.push_back(p);
    if (c.idx.empty())  // (a current shape with nothing picked: all of it)
        for (int i = 0; i < (int)c.pts.size(); ++i) c.idx.push_back(i);
    c.set = true;
    c.shape = items[si].value("name", std::string());
    c.frame = app.frame;
    gPointClip = c;
    char b[160];
    std::snprintf(b, sizeof b, "copied %s of %s at frame %g", c.idx.size() == c.pts.size() ? "all points" : (std::to_string(c.idx.size()) + " points").c_str(),
                  c.shape.c_str(), c.frame);
    app.message(b);
    return true;
}

// Why the copied points can't go on item `si` ("" when they can).
std::string pasteProblem(const json& items, int si, double frame) {
    if (!gPointClip.set) return "nothing copied";
    if (si < 0 || si >= (int)items.size() || roto::isStroke(items[si]) || roto::isLayer(items[si])) return "pick a shape to paste onto";
    if (roto::pointsAt(items[si], frame).size() != gPointClip.pts.size())
        return "the copied shape has " + std::to_string(gPointClip.pts.size()) + " points, this one " +
               std::to_string(roto::pointsAt(items[si], frame).size());
    return "";
}

bool pastePoints(App& app, UiState& ui, Node* n) {
    RotoState& r = ui.roto;
    const json& items = itemsOf(n);
    if (!gPointClip.set) return false;
    const int si = clipShape(r, items);
    const double frame = app.frame;
    if (std::string why = pasteProblem(items, si, frame); !why.empty()) {
        app.message("paste points: " + why);
        return true;
    }
    if (lockedItem(items, items[si])) {
        app.message("paste points: " + items[si].value("name", std::string()) + " is locked");
        return true;
    }
    Pts pts = roto::pointsAt(items[si], frame);
    for (int i : gPointClip.idx)
        if (i < (int)pts.size()) pts[i] = gPointClip.pts[i];
    // an animated shape always gets a key here (with autokey off, an edit between keys would move
    // every key by the difference instead)
    const bool ak = r.autokey || roto::animated(items[si]);
    app.checkpoint();
    editShapes(app, n->name, [si, pts, frame, ak](json& sh) {
        if (si < (int)sh.size()) roto::setPointsAt(sh[si], frame, pts, ak);
    });
    r.curShape = si;
    r.sel.clear();
    for (int i : gPointClip.idx) r.sel.insert({si, i});
    char b[160];
    std::snprintf(b, sizeof b, "pasted %zu points from %s (frame %g) at frame %g", gPointClip.idx.size(), gPointClip.shape.c_str(), gPointClip.frame, frame);
    app.message(b);
    return true;
}

// The topmost shape at a screen position (near one of its points or its outline, else inside a
// closed one), -1 for none. Strokes, locked shapes and ones not alive here are left out.
template <class DispList>
int shapeAtScreen(const DispList& ds, ImVec2 m) {
    for (int si = (int)ds.size() - 1; si >= 0; --si) {
        const auto& d = ds[si];
        if (d.stroke || !d.alive || d.locked) continue;
        for (const ImVec2& c : d.ctrlS)
            if (dist(m, c) < 10) return si;
        const size_t np = d.poly.size();
        for (size_t k = 0; np >= 2 && k + 1 < np + (d.closed ? 1 : 0); ++k)
            if (distToSeg(m, d.poly[k], d.poly[(k + 1) % np]) < 10) return si;
    }
    for (int si = (int)ds.size() - 1; si >= 0; --si)
        if (!ds[si].stroke && ds[si].alive && !ds[si].locked && ds[si].closed && ds[si].poly.size() >= 3 && insidePoly(ds[si].poly, m)) return si;
    return -1;
}

// The pixel aspect an item's turn and skew are made at: the one written with them, `par` for an item
// not turned yet, and square pixels for one turned before this was written (it stays as it was, #273).
double turnAspect(const json& t, double par) {
    if (!t.is_object()) return par;
    if (t.contains("aspect")) return params::evalScalar(t["aspect"], 0, 1.0);
    for (const char* k : {"rotate", "skew"})
        if (t.contains(k)) {
            const json& v = t[k];
            const bool still = v.is_number() ? v.get<double>() == 0 : v.is_array() && std::all_of(v.begin(), v.end(), [](const json& e) { return e.is_number() && e.get<double>() == 0; });
            if (!still) return 1;
        }
    return par;
}

// Write a (possibly animated) number inside an item's transform. `par`: the picture's pixel aspect, for a
// turn or a skew.
void setTransformValue(json& s, const char* key, int idx, double frame, double value, bool autokey, double par = 1) {
    json& t = s["transform"];
    if (!t.is_object()) t = json::object();
    if (par != 1 && !t.contains("aspect") && turnAspect(t, par) == par) t["aspect"] = par;
    if (idx < 0) {
        roto::setAnimValue(t[key], frame, value, autokey);
        return;
    }
    json& v = t[key];
    double def = std::string(key) == "scale" ? 1.0 : 0.0;
    if (!v.is_array()) v = json::array({def, def});
    while (v.size() < 2) v.push_back(def);
    roto::setAnimValue(v[idx], frame, value, autokey);
}

// One item as the viewer sees it.
struct Disp {
    bool stroke = false, visible = true, alive = true, closed = true, bspline = false;
    roto::Xf M, Minv;                 // shape space <-> image space
    Pts curveImg;                     // rendered curve (image space)
    Pts curveS;                       // the same in screen space
    std::vector<ImVec2> ctrlS;        // editable points (screen)
    std::vector<roto::V2> poly;       // curve / stroke polyline (screen)
    std::vector<int> segOf;
    std::vector<double> tOf;
    std::vector<roto::V2> featherPoly;
    bool hasFeather = false;
    bool locked = false;              // can't be picked or edited in the viewer
    float strokeWidth = 0;            // screen px
    // an open spline: the edges of its width and of its feather (closed loops, round ends), and per
    // point the width (green) and feather (pink) handles on either side, along the normal `nrm`
    bool line = false;
    double lineW = 0, lineF = 0;      // the shape's own width and feather (image px)
    std::vector<roto::V2> widthLoop, featherLoop;
    std::vector<ImVec2> widthH, featherH;
    std::vector<ImVec2> nrm;          // (in `flat`)
    ViewXf flat;                      // where the curve was laid out: the viewer's own, unless transforms lie between (#273)
};

Disp makeDisp(const roto::Layers& items, const json& s, double frame, const ViewXf& view) {
    Disp d;
    ViewXf xf = view;
    if (roto::isLayer(s)) {  // a layer has nothing of its own to draw or pick
        d.visible = false;
        return d;
    }
    d.stroke = roto::isStroke(s);
    d.locked = lockedItem(items, s);
    d.visible = roto::shown(items, s, frame) || (s.value("visible", true) && !roto::alive(s, frame));
    d.alive = roto::alive(s, frame);
    d.closed = s.value("closed", true);
    d.bspline = s.value("kind", std::string()) == "bspline" || s.value("kind", std::string()) == "xspline";  // (control points off the curve)
    const roto::Xf parent = roto::parentTransformAt(items, s, frame);
    if (d.stroke && !d.alive) return d;  // a stroke on another frame: nothing to draw or pick (cleanup paint has thousands)
    d.M = roto::worldTransformAt(items, s, frame);
    d.Minv = d.M.inverse();
    if (d.stroke) {
        for (auto& p : roto::strokePoints(s, frame, parent)) {
            ImVec2 sp = xf.toScreen(p.x, p.y);
            d.ctrlS.push_back(sp);
            d.poly.push_back({sp.x, sp.y});
        }
        d.closed = false;
        const ImVec2 at = xf.mapped && !d.ctrlS.empty() ? xf.toImage(d.ctrlS[0]) : ImVec2();
        d.strokeWidth = (float)(s.value("size", 25.0) * xf.sizeAt(at.x, at.y));
        return d;
    }
    d.curveImg = roto::curveAt(s, frame, parent);
    if (view.mapped) {  // laid out without the transforms (round ends, even widths), carried through them below
        const roto::V2 c = centroid(d.curveImg);
        xf = view.flatAt(c.x, c.y);
    }
    d.flat = xf;
    d.curveS = toScreenPts(d.curveImg, xf);
    d.poly = roto::flatten(d.curveS, d.closed, 1.0, &d.segOf, &d.tOf);
    if (d.bspline) {
        for (auto& p : roto::pointsAt(s, frame)) {
            roto::V2 q = d.M.apply(p.x, p.y);
            d.ctrlS.push_back(xf.toScreen(q.x, q.y));
        }
    } else {
        for (auto& p : d.curveS) d.ctrlS.push_back(ImVec2((float)p.x, (float)p.y));
    }
    for (auto& p : d.curveS) d.hasFeather = d.hasFeather || p.feathered();
    if (!d.closed && d.curveS.size() >= 2 && d.poly.size() >= 2) {
        d.line = true;
        d.hasFeather = false;  // (an open spline's feather is its edge, drawn below)
        d.lineW = params::evalScalar(s.value("width", json(10.0)), frame, 10.0);
        d.lineF = s.value("feather_on", true) ? params::evalScalar(s.value("feather", json(0.0)), frame, 0.0) : 0.0;
        const auto& P = d.poly;
        const size_t n = P.size();
        std::vector<roto::V2> nv(n);
        for (size_t k = 0; k < n; ++k) {  // normals of the flattened line
            const roto::V2 a = P[k == 0 ? 0 : k - 1], b = P[k + 1 < n ? k + 1 : n - 1];
            double tx = b.x - a.x, ty = b.y - a.y, l = std::hypot(tx, ty);
            if (l < 1e-9) tx = 1, ty = 0, l = 1;
            nv[k] = {-ty / l, tx / l};
        }
        auto along = [&](size_t k, bool feather) {  // half the width (+ the feather) at line vertex k, screen px
            const int sg = k < d.segOf.size() ? std::clamp(d.segOf[k], 0, (int)d.curveS.size() - 1) : 0;
            const int sn = std::min(sg + 1, (int)d.curveS.size() - 1);
            const double t = k < d.tOf.size() ? std::clamp(d.tOf[k], 0.0, 1.0) : 0.0;
            const auto& A = d.curveS[sg];
            const auto& B = d.curveS[sn];
            double h = std::max(0.25, (d.lineW + A.dw + (B.dw - A.dw) * t) * 0.5);
            if (feather) h += std::max(0.0, d.lineF + A.df + (B.df - A.df) * t);
            return h * xf.zoom;
        };
        for (int pass = 0; pass < 2; ++pass) {
            auto& loop = pass ? d.featherLoop : d.widthLoop;
            for (size_t k = 0; k < n; ++k) loop.push_back({P[k].x + nv[k].x * along(k, pass), P[k].y + nv[k].y * along(k, pass)});
            const double he = along(n - 1, pass), hs = along(0, pass);
            const roto::V2 te = {nv[n - 1].y, -nv[n - 1].x}, ts = {nv[0].y, -nv[0].x};  // (forward)
            for (int a = 1; a < 12; ++a) {  // round end
                const double an = M_PI * a / 12;
                loop.push_back({P[n - 1].x + (nv[n - 1].x * std::cos(an) + te.x * std::sin(an)) * he,
                                P[n - 1].y + (nv[n - 1].y * std::cos(an) + te.y * std::sin(an)) * he});
            }
            for (size_t k = n; k-- > 0;) loop.push_back({P[k].x - nv[k].x * along(k, pass), P[k].y - nv[k].y * along(k, pass)});
            for (int a = 1; a < 12; ++a) {  // round start
                const double an = M_PI * a / 12;
                loop.push_back({P[0].x + (-nv[0].x * std::cos(an) - ts.x * std::sin(an)) * hs,
                                P[0].y + (-nv[0].y * std::cos(an) - ts.y * std::sin(an)) * hs});
            }
        }
        // handles: at each control point, along the line's normal there
        for (size_t i = 0; i < d.curveS.size(); ++i) {
            const auto& p = d.curveS[i];
            double tx = p.rx, ty = p.ry;
            if (tx == 0 && ty == 0) tx = -p.lx, ty = -p.ly;
            if (tx == 0 && ty == 0) {
                const auto& a = d.curveS[i > 0 ? i - 1 : 0];
                const auto& b = d.curveS[i + 1 < d.curveS.size() ? i + 1 : i];
                tx = b.x - a.x, ty = b.y - a.y;
            }
            const double l = std::max(1e-9, std::hypot(tx, ty));
            const ImVec2 nn((float)(-ty / l), (float)(tx / l));
            const double h = std::max(0.25, (d.lineW + p.dw) * 0.5) * xf.zoom, f = std::max(0.0, d.lineF + p.df) * xf.zoom;
            d.nrm.push_back(nn);
            d.widthH.push_back(ImVec2((float)(p.x - nn.x * h), (float)(p.y - nn.y * h)));
            d.featherH.push_back(ImVec2((float)(p.x + nn.x * (h + std::max(f, 4.0))), (float)(p.y + nn.y * (h + std::max(f, 4.0)))));
        }
    }
    if (d.hasFeather) d.featherPoly = roto::flatten(roto::featherCurve(d.curveS), true, 1.0);
    if (view.mapped) {
        for (auto* line : {&d.poly, &d.featherPoly, &d.widthLoop, &d.featherLoop})
            for (auto& v : *line) {
                const ImVec2 q = view.place(xf, v.x, v.y);
                v = {q.x, q.y};
            }
        for (auto* pts : {&d.ctrlS, &d.widthH, &d.featherH})
            for (auto& p : *pts) p = view.place(xf, p.x, p.y);
        d.curveS = toScreenPts(d.curveImg, view);
    }
    return d;
}

ImVec2 featherHandle(const Disp& d, int i) {
    const Pt& p = d.curveS[i];
    return ImVec2((float)(p.x + p.fx), (float)(p.y + p.fy));
}

// A feather point's own tangent handle (#147): the point's tangent plus its feather offset, from the
// feather point. nullopt where that tangent has no length (nothing to grab).
std::optional<ImVec2> featherTanHandle(const Disp& d, int i, bool right) {
    if (d.bspline || d.line || i < 0 || i >= (int)d.curveS.size()) return std::nullopt;
    const Pt& p = d.curveS[i];
    const double tx = right ? p.rx + p.frx : p.lx + p.flx, ty = right ? p.ry + p.fry : p.ly + p.fly;
    if (std::hypot(tx, ty) < 0.5) return std::nullopt;
    return ImVec2((float)(p.x + p.fx + tx), (float)(p.y + p.fy + ty));
}

// The line from a point to its feather point, carried on a little past it (so a feather point
// sitting on another point's curve still shows which point it belongs to).
void featherLink(ImDrawList* dl, const Disp& d, int i, ImU32 col) {
    const Pt& p = d.curveS[i];
    const double len = std::hypot(p.fx, p.fy);
    if (len < 0.5) return;
    const double ext = (len + 14.0) / len;
    dl->AddLine(ImVec2((float)p.x, (float)p.y), ImVec2((float)(p.x + p.fx * ext), (float)(p.y + p.fy * ext)), col, 1.0f);
}

// The feather point's tangent handles (orange: the feather's colour).
void drawFeatherTans(ImDrawList* dl, const Disp& d, int i) {
    const ImVec2 fh = featherHandle(d, i);
    for (int side = 0; side < 2; ++side)
        if (auto h = featherTanHandle(d, i, side == 1)) {
            dl->AddLine(fh, *h, IM_COL32(255, 196, 80, 200), 1.0f);
            dl->AddRectFilled(ImVec2(h->x - 3, h->y - 3), ImVec2(h->x + 3, h->y + 3), IM_COL32(255, 196, 80, 255));
        }
}

// The point tools (Add / Remove / Cusp / Smooth Points, Open/Close Curve, Remove Feather): a click.
// a shape's control point within reach of the mouse (unlocked, alive shapes; strokes have none)
bool pointUnder(const std::vector<Disp>& ds, ImVec2 mouse) {
    for (const Disp& d : ds) {
        if (d.stroke || !d.alive || d.locked) continue;
        for (const ImVec2& c : d.ctrlS)
            if (dist(mouse, c) < 7) return true;
    }
    return false;
}

// starts a drag of an open spline's width (green) or feather (pink) handle under the mouse, on one of
// `shapes`; the nearest handle wins
bool lineHandleAt(RotoState& r, const std::vector<Disp>& ds, const std::set<int>& shapes, ImVec2 mouse) {
    float best = 6;
    int bs = -1, bk = -1;
    bool width = false;
    for (int si : shapes) {
        if (si < 0 || si >= (int)ds.size() || !ds[si].line || ds[si].locked) continue;
        for (int k = 0; k < (int)ds[si].widthH.size(); ++k) {
            if (float dw = dist(mouse, ds[si].widthH[k]); dw < best) best = dw, bs = si, bk = k, width = true;
            if (k < (int)ds[si].featherH.size())
                if (float df = dist(mouse, ds[si].featherH[k]); df < best) best = df, bs = si, bk = k, width = false;
        }
    }
    if (bs < 0) return false;
    r.drag = width ? RotoState::Drag::LineWidth : RotoState::Drag::LineFeather;
    r.lineShape = bs;
    r.linePoint = bk;
    return true;
}

void pointToolClick(App& app, UiState& ui, Node* n, const std::vector<Disp>& ds, ImVec2 mouse, double frame) {
    RotoState& r = ui.roto;
    const json& items = itemsOf(n);
    // what's under the mouse: a point, else a curve (segment, t), else the inside of a closed shape
    int hs = -1, hp = -1, cs = -1, cseg = -1;
    double ct = 0;
    for (int si = (int)ds.size() - 1; si >= 0 && hs < 0; --si) {
        if (ds[si].stroke || !ds[si].alive || ds[si].locked) continue;
        for (int pi = 0; pi < (int)ds[si].ctrlS.size(); ++pi)
            if (dist(mouse, ds[si].ctrlS[pi]) < 7) {
                hs = si, hp = pi;
                break;
            }
    }
    for (int si = (int)ds.size() - 1; si >= 0 && cs < 0; --si) {
        const Disp& d = ds[si];
        if (d.stroke || !d.alive || d.locked) continue;
        const size_t np = d.poly.size();
        for (size_t k = 0; np >= 2 && k + 1 < np + (d.closed ? 1 : 0); ++k) {
            double t;
            if (distToSeg(mouse, d.poly[k], d.poly[(k + 1) % np], &t) < 5) {
                cs = si;
                cseg = d.segOf[k];
                const double t0 = d.tOf[k], t1 = (k + 1 < np && d.segOf[k + 1] == cseg) ? d.tOf[k + 1] : 1.0;
                ct = t0 + (t1 - t0) * t;
                break;
            }
        }
    }
    int inside = -1;
    for (int si = (int)ds.size() - 1; si >= 0 && inside < 0; --si)
        if (!ds[si].stroke && ds[si].alive && !ds[si].locked && ds[si].closed && ds[si].poly.size() >= 3 && insidePoly(ds[si].poly, mouse)) inside = si;
    const int shape = hs >= 0 ? hs : cs >= 0 ? cs : inside;
    const std::string node = n->name;
    switch (r.tool) {
        case Tool::AddPoints:
            if (cs >= 0 && hs < 0) {
                app.checkpoint();
                editShapes(app, node, [cs, cseg, ct, frame](json& sh) {
                    if (cs < (int)sh.size()) roto::insertPoint(sh[cs], cseg, ct, frame);
                });
                r.sel = {{cs, cseg + 1}};
                r.curShape = cs;
            }
            break;
        case Tool::RemovePoints:
            if (hs >= 0) {
                const json& s = items[hs];
                const size_t count = roto::pointsAt(s, frame).size(), least = s.value("closed", true) ? 3 : 2;
                if (count <= least) {
                    app.message("a shape needs at least " + std::to_string(least) + " points (delete the shape instead)");
                    break;
                }
                app.checkpoint();
                const int pi = hp;
                editShapes(app, node, [hs, pi](json& sh) {
                    if (hs < (int)sh.size()) roto::deletePoints(sh[hs], {pi});
                });
                r.sel.clear();
                r.curShape = hs;
            }
            break;
        case Tool::CuspPoints:
        case Tool::SmoothPoints:
            if (hs >= 0) {
                if (!r.sel.count({hs, hp})) r.sel = {{hs, hp}};  // a selected point: all the selected ones
                r.curShape = hs;
                const bool cusp = r.tool == Tool::CuspPoints;
                editSelectedPoints(app, ui, n, [cusp](Pts& pts, const json& s, const std::vector<int>& idx) {
                    if (s.value("kind", std::string()) == "bspline") return;
                    if (s.value("kind", std::string()) == "xspline") {  // an X-spline point's type: a corner / smooth
                        for (int i : idx)
                            if (i < (int)pts.size()) pts[i].s = cusp ? 0 : -1;
                        return;
                    }
                    for (int i : idx) {
                        if (cusp) roto::cuspPoint(pts, i);
                        else roto::smoothPoint(pts, s.value("closed", true), i);
                    }
                });
            }
            break;
        case Tool::OpenClose:
            if (shape >= 0) {
                const json& s = items[shape];
                const bool closed = s.value("closed", true);
                if (!closed && roto::pointsAt(s, frame).size() < 3) {
                    app.message("a closed shape needs at least 3 points");
                    break;
                }
                app.checkpoint();
                const double w = r.newWidth;
                editShapes(app, node, [shape, closed, w](json& sh) {
                    if (shape >= (int)sh.size()) return;
                    sh[shape]["closed"] = !closed;
                    if (closed && !sh[shape].contains("width")) sh[shape]["width"] = w;  // opened: a line this wide
                });
                r.curShape = shape;
            }
            break;
        case Tool::RemoveFeather:
            if (shape >= 0) {
                app.checkpoint();
                const int only = hs >= 0 ? hp : -1;  // a point: its feather; the shape: all of them (and its feather)
                const bool ak = r.autokey;
                editShapes(app, node, [shape, only, frame, ak](json& sh) {
                    if (shape >= (int)sh.size()) return;
                    json& s = sh[shape];
                    Pts pts = roto::pointsAt(s, frame);
                    for (int i = 0; i < (int)pts.size(); ++i)
                        if (only < 0 || i == only) pts[i].fx = pts[i].fy = pts[i].flx = pts[i].fly = pts[i].frx = pts[i].fry = 0;
                    roto::setPointsAt(s, frame, pts, ak);
                    if (only < 0) s["feather"] = 0.0;
                });
                r.curShape = shape;
            }
            break;
        default:
            break;
    }
}

// ---- Power Roto

// Each shape's outline in its own colour (its "ui_color", or one of a set by its place in the list).
ImU32 shapeUiColor(const json& s, int index) {
    if (s.contains("ui_color") && s["ui_color"].is_array() && s["ui_color"].size() >= 3) {
        auto c = [&](int k) { return (int)std::lround(std::clamp(s["ui_color"][k].get<double>(), 0.0, 1.0) * 255); };
        return IM_COL32(c(0), c(1), c(2), 255);
    }
    static const ImU32 pal[8] = {IM_COL32(236, 96, 120, 255), IM_COL32(90, 200, 255, 255), IM_COL32(120, 230, 110, 255),
                                 IM_COL32(250, 170, 60, 255), IM_COL32(190, 130, 255, 255), IM_COL32(60, 230, 210, 255),
                                 IM_COL32(255, 120, 200, 255), IM_COL32(230, 230, 90, 255)};
    return pal[(index % 8 + 8) % 8];
}

// The picture in the viewer as an edge map (what Magnetic Freehand and snapping follow), built once
// per render.
const roto::EdgeMap& viewerEdges(App& app) {
    static roto::EdgeMap e;
    static uint64_t serial = ~0ull;
    const ViewResult& res = app.result();
    if (!res.image) {
        e = roto::EdgeMap();
        serial = ~0ull;
    } else if (res.serial != serial) {
        e = roto::edgeMap(pixels(res), res.scale);
        serial = res.serial;
    }
    return e;
}

// An item's points moved softly (Magnetic / Brush Reshape) in image space, carried back into its own
// space: the nearer a point is to `centre`, the more of `delta` it takes.
Pts reshapeItem(const Pts& from, const roto::Xf& M, const roto::Xf& Minv, roto::V2 centre, double radius, roto::V2 delta) {
    Pts out = from;
    for (auto& p : out) {
        const roto::V2 w = M.apply(p.x, p.y);
        const double wt = roto::softWeight(std::hypot(w.x - centre.x, w.y - centre.y), radius);
        if (wt <= 0) continue;
        const roto::V2 o = Minv.apply(w.x + delta.x * wt, w.y + delta.y * wt);
        p.x = o.x, p.y = o.y;
    }
    return out;
}

// The freehand stroke just drawn as a new closed Bezier (Magnetic Freehand: pulled onto the edges first).
void commitFreehand(App& app, UiState& ui, Node* n, const ViewXf& xf) {
    RotoState& r = ui.roto;
    std::vector<roto::V2> path = std::move(r.freehandPts);
    r.freehandPts.clear();
    if (path.size() < 3) return;
    double x1 = 1e30, y1 = 1e30, x2 = -1e30, y2 = -1e30;
    for (auto& p : path) x1 = std::min(x1, p.x), y1 = std::min(y1, p.y), x2 = std::max(x2, p.x), y2 = std::max(y2, p.y);
    const float zoom = xf.sizeAt((x1 + x2) / 2, (y1 + y2) / 2);
    if ((x2 - x1) * zoom < 4 || (y2 - y1) * zoom < 4) return;  // (a click, not a shape)
    const bool magnetic = r.tool == Tool::MagneticFreehand;
    if (magnetic) {
        const roto::EdgeMap& e = viewerEdges(app);
        if (e.empty()) app.message("Magnetic Freehand: no picture in the viewer to follow - drawn as freehand");
        else {  // (the edges are the shown picture's)
            if (xf.mapped) for (auto& p : path) p = ViewXf::project(xf.fwd, p.x, p.y);
            path = roto::magneticPath(e, path, r.magneticRadius, true);
            if (xf.mapped) for (auto& p : path) p = xf.inv.apply(p.x, p.y);
        }
    }
    // detail 1: within ~0.4 screen pixels of the stroke; 0: within ~6 (fewer points)
    const double tol = (0.4 + (1.0 - std::clamp(r.freehandDetail, 0.0f, 1.0f)) * 6.0) / std::max(0.05f, zoom);
    const Pts pts = roto::freehandCurve(path, true, tol);
    if (pts.size() < 3) {
        app.message("Freehand: too small for a shape");
        return;
    }
    const json& items = itemsOf(n);
    const double frame = app.frame;
    const bool ak = r.autokey;
    const int index = (int)items.size();
    const roto::V2 c = centroid(pts);
    json base = {{"name", uniqueName(items, magnetic ? "Magnetic" : "Freehand")}, {"kind", "bezier"}, {"closed", true},
                 {"transform", {{"center", {std::round(c.x), std::round(c.y)}}}}};
    newShapeSettings(base, r, frame);
    app.checkpoint();
    editShapes(app, n->name, [pts, frame, ak, base](json& shapes) {
        json s = base;
        roto::setPointsAt(s, frame, pts, ak);
        shapes.push_back(s);
    });
    r.sel.clear();
    for (int i = 0; i < (int)pts.size(); ++i) r.sel.insert({index, i});
    r.curShape = index;
    r.node = n->name;
}

// The selected points onto the nearest edges in the picture (Alt+S).
void snapSelectedToEdges(App& app, UiState& ui, Node* n) {
    RotoState& r = ui.roto;
    const roto::EdgeMap& e = viewerEdges(app);
    if (e.empty()) {
        app.message("snap to edges: no picture in the viewer to snap to");
        return;
    }
    const json& items = itemsOf(n);
    const double frame = app.frame;
    std::map<int, Pts> res;
    int count = 0;
    for (auto& [si, idx] : selByShape(r)) {
        if (si < 0 || si >= (int)items.size() || roto::isStroke(items[si]) || roto::isLayer(items[si]) || lockedItem(items, items[si])) continue;
        const json& s = items[si];
        Pts pts = roto::pointsAt(s, frame);
        const roto::Xf M = roto::worldTransformAt(items, s, frame), Mi = M.inverse();
        for (int i : idx) {
            if (i >= (int)pts.size()) continue;
            roto::V2 w = M.apply(pts[i].x, pts[i].y);
            if (r.viewMapped) w = ViewXf::project(r.toView, w.x, w.y);  // (the edges are the shown picture's)
            roto::V2 q = roto::snapToEdge(e, w, r.magneticRadius);
            if (q.x == w.x && q.y == w.y) continue;
            if (r.viewMapped) q = r.fromView.apply(q.x, q.y);
            const roto::V2 o = Mi.apply(q.x, q.y);
            pts[i].x = o.x, pts[i].y = o.y;
            ++count;
        }
        res[si] = pts;
    }
    if (!count) {
        app.message("snap to edges: no edge within " + std::to_string((int)r.magneticRadius) + " px of the selected points");
        return;
    }
    const bool ak = r.autokey;
    app.checkpoint();
    editShapes(app, n->name, [res, frame, ak](json& sh) {
        for (auto& [si, pts] : res)
            if (si < (int)sh.size()) roto::setPointsAt(sh[si], frame, pts, ak);
    });
    app.message("snapped " + std::to_string(count) + " point(s) to edges");
}

}  // namespace

// The clone / reveal preview's source when it isn't the viewed picture: the RotoPaint's bg or bg1 input
// (or the painted picture on another frame), rendered beside the viewer over the same region and kept
// as a texture. Before, the preview always showed the viewed (painted, fg) picture, so a clone from bg
// or bg1 changed when its render landed (#225).
void updatePaintSource(App& app, UiState& ui, const Box& region, double scale) {
    auto& ps = ui.paintSource;
    ps.want.clear();
    ui.paintSourceFrame = app.frame;
    Node* n = activeRoto(app);
    const RotoState& r = ui.roto;
    if (!n || !paintNode(n) || region.empty() || scale <= 0) return;
    // the newest stroke waiting for its render, else what the next stroke takes
    json s;
    if (!r.pendingStrokes.empty()) s = r.pendingStrokes.back().stroke;
    else if (r.tool == Tool::Clone || r.tool == Tool::Reveal) s = newStrokeJson(r, json::array(), app.frame, false);
    else return;
    const std::string want = paintSourceOf(s, app.frame);
    if (want.empty()) return;
    const size_t at = want.rfind('@');
    const std::string src = want.substr(0, at);
    const double f = std::atof(want.c_str() + at + 1);
    Node* in = src == "fg" ? n : n->input(src == "bg1" ? 1 : 0);
    if (!in) return;  // (nothing connected: the render has nothing to take either)
    ps.want = want;
    app.requestAuxView("#paint-source", in->name, "", f, region, scale);
    ViewResult res = app.auxResult("#paint-source");
    if (!res.image || res.serial == ps.serial || res.node != in->name || res.frame != f) return;
    ps.serial = res.serial;
    const Image& img = pixels(res);
    const int W = img.bounds.width(), H = img.bounds.height(), nc = img.nch();
    if (W <= 0 || H <= 0) return;
    const int m[4] = {img.ch("R"), img.ch("G"), img.ch("B"), img.ch("A")};
    static std::vector<float> buf;
    buf.resize((size_t)W * H * 4);
    const float* sp = img.data.data();
    for (size_t i = 0; i < (size_t)W * H; ++i, sp += nc)
        for (int k = 0; k < 4; ++k) buf[i * 4 + k] = m[k] >= 0 ? sp[m[k]] : (k == 3 ? 1.0f : 0.0f);
    viewerUploadFloat(ps.tex, ps.texW, ps.texH, W, H, buf.data());
    ps.key = want;
    ps.bounds = img.bounds;
    ps.scale = res.scale;
}


static bool hasViewerTools(const Node* n) {
    const std::string& t = n->type;
    return t == "Roto" || t == "RotoPaint" || t == "PowerRoto" || t == "SplineWarp" || t == "SplineFlow" || t == "Tracker" || t == "PlanarTracker" ||
           t == "CameraTracker" || t == "FlowField" || t == "TrackMask" || t == "Transform" || t == "Position" || t == "FourPoint" ||
           t == "TransformMasked" || t == "GridWarp" || t == "Markup" || t == "VanishingCamera" || t == "AITracker" || hasKnobHandles(t);
}

Node* activeToolNode(App& app) {
    // Whose viewer tools and handles are live: the panel last opened or clicked in, when it is a
    // tool node's and is showing; otherwise the most recently opened tool panel that is showing.
    // A panel folded in the bin (#29) or closed shows none; a floating one counts as open. (Before,
    // only the most recently opened panel counted: working in an older Roto / Transform panel in
    // the bin, or in a floating one, showed no handles at all.)
    if (Node* n = app.node(app.panelFocus); n && hasViewerTools(n) && app.panelShown(n->name)) return n;
    for (auto& p : app.panels)
        if (Node* n = app.node(p); n && hasViewerTools(n) && app.panelShown(p)) return n;
    for (auto& p : app.panelsFloating)
        if (Node* n = app.node(p); n && hasViewerTools(n)) return n;
    return nullptr;
}

Node* activeRoto(App& app) {
    Node* n = activeToolNode(app);
    return n && (rotoLike(n) || n->type == "SplineWarp" || n->type == "SplineFlow") ? n : nullptr;
}

// A RotoPaint's brush is picked: Q then hides the strokes and shapes but keeps painting (#20).
bool rotoBrushActive(App& app, UiState& ui) {
    Node* n = activeRoto(app);
    return n && paintNode(n) && paintTool(ui.roto.tool);
}

ViewXf rotoViewXf(App& app, const ViewXf& xf, const std::string& shown) {
    ViewXf r = xf;
    Node* n = activeRoto(app);
    Node* to = app.node(shown);
    if (!n || !to || n == to) return r;
    try {
        Engine& e = app.uiEngine();
        e.setScale(1.0);
        e.clearMemo();
        r.fwd = pictureMap(e, n, to, app.frame);
        r.mapped = !r.fwd.identity();
        if (r.mapped) r.inv = r.fwd.inverse();
    } catch (...) {  // (an input that can't be read)
        r.mapped = false;
    }
    if (r.mapped) r.fromPar = (float)nodeAspectUI(app, n, app.frame);
    return r;
}

// The part of the roto's own picture behind a region of the one shown (both at `scale`).
Box rotoSourceRegion(App& app, const ViewXf& xf, const Box& region, double scale) {
    Node* n = activeRoto(app);
    if (!xf.mapped || !n || region.empty() || scale <= 0) return region;
    const Box full = scaledFormat(nodeFormatUI(app, n, app.frame), scale).box();
    const Box most = full.pad(full.width() / 2, full.height() / 2);
    double x1 = 1e30, y1 = 1e30, x2 = -1e30, y2 = -1e30;
    for (int k = 0; k < 4; ++k) {
        const double x = (k & 1 ? region.x2 : region.x1) / scale, y = (k & 2 ? region.y2 : region.y1) / scale;
        const roto::V2 q = xf.inv.apply(x, y);
        if (xf.fwd.g * q.x + xf.fwd.h * q.y + xf.fwd.i <= 1e-6) return most;  // (past the plane's horizon)
        x1 = std::min(x1, q.x), y1 = std::min(y1, q.y), x2 = std::max(x2, q.x), y2 = std::max(y2, q.y);
    }
    auto lim = [&](double v) { return (int)std::clamp(v, -1e8, 1e8); };
    const Box b(lim(std::floor(x1 * scale)) - 2, lim(std::floor(y1 * scale)) - 2, lim(std::ceil(x2 * scale)) + 2, lim(std::ceil(y2 * scale)) + 2);
    return b.intersect(most);
}

void drawRotoViewer(App& app, UiState& ui, ImDrawList* dl, ImVec2 p0, ImVec2 p1, const ViewXf& xf, bool hoveredIn) {
    bool hovered = hoveredIn;
    Node* n = activeRoto(app);
    RotoState& r = ui.roto;
    if (!n) {
        r.drawing = false;
        r.drag = Drag::None;
        r.pendingStrokes.clear();
        app.editsPreviewed = false;
        return;
    }
    if (r.node != n->name) {  // another roto took over
        r.node = n->name;
        r.sel.clear();
        r.curShape = -1;
        r.drawing = false;
        r.drawPts.clear();
        r.strokePts.clear();
    }
    if (r.toolNode != n->name) {  // (not by r.node: the panel may have set that already)
        r.toolNode = n->name;
        // one that already has shapes or strokes opens ready to adjust them; an empty one, ready to draw or paint (#245)
        r.tool = !itemsOf(n).empty() ? Tool::Select : paintNode(n) ? Tool::Brush : Tool::Bezier;
        if (r.tool == Tool::Brush && ui.viewer.overlays) {  // a new RotoPaint: painting with the strokes' outlines hidden (Q shows them)
            ui.viewer.overlays = r.wasOverlays = false;
            r.paintBare = r.autoBare = r.bare = true;
        }
    }
    if (!toolAvailable(n, r.tool)) r.tool = Tool::Select;
    r.viewMapped = xf.mapped;
    r.toView = xf.fwd, r.fromView = xf.inv;
    ImGuiIO& io = ImGui::GetIO();
    if (paintTool(r.tool)) r.brushAspect = nodeAspectUI(app, n, app.frame);
    const ImVec2 mouse = io.MousePos;
    const ImVec2 mouseImg = xf.toImage(mouse);
    const json& items = itemsOf(n);
    const double frame = app.frame;

    // SplineWarp: the curves not being edited (B while editing A, A while editing B), dimmed and
    // joined to the edited ones at their starts so the pairs are easy to tell apart
    if (n->type == "SplineWarp") {
        const bool editB = n->params.flag("edit_b", false);
        const ImU32 other = editB ? IM_COL32(110, 200, 255, 150) : IM_COL32(120, 255, 160, 150);
        const roto::Layers layers(items);
        for (auto& s : items) {
            if (roto::isLayer(s) || roto::isStroke(s) || !roto::shown(layers, s, frame)) continue;
            json o = s;
            if (s.contains("points_b")) o["points"] = s["points_b"];
            if (s.contains("anim_b")) o["anim"] = s["anim_b"];
            else if (s.contains("points_b")) o.erase("anim");
            const roto::Xf par = roto::parentTransformAt(layers, s, frame);
            const bool closed = s.value("closed", true);
            auto po = roto::flatten(roto::curveAt(o, frame, par), closed, 1.0);
            auto pe = roto::flatten(roto::curveAt(s, frame, par), closed, 1.0);
            std::vector<roto::V2> sp;
            for (auto& p : po) {
                ImVec2 q = xf.toScreen(p.x, p.y);
                sp.push_back({q.x, q.y});
            }
            polyline(dl, sp, other, closed, 1.5f);
            if (!po.empty() && !pe.empty())
                dl->AddLine(xf.toScreen(po[0].x, po[0].y), xf.toScreen(pe[0].x, pe[0].y), IM_COL32(200, 200, 200, 70), 1.0f);
        }
        const char* t = editB ? "SPLINEWARP: editing B (destination)  -  A shown in blue" : "SPLINEWARP: editing A (source)  -  B shown in green";
        const ImVec2 tp(p0.x + 80, p0.y + 28), ts = ImGui::CalcTextSize(t);
        dl->AddRectFilled(ImVec2(tp.x - 4, tp.y - 2), ImVec2(tp.x + ts.x + 4, tp.y + ts.y + 2), IM_COL32(20, 20, 20, 190), 3);
        dl->AddText(tp, IM_COL32(220, 220, 220, 230), t);
    }

    // Drop selections that no longer exist (undo, deleted items).
    std::vector<Disp> ds;
    ds.reserve(items.size());
    {
        const roto::Layers layers(items);  // (looked up once, not once per stroke: #225)
        for (auto& s : items) ds.push_back(makeDisp(layers, s, frame, xf));
    }
    for (auto* set : {&r.sel, &r.fsel})
        for (auto it = set->begin(); it != set->end();) {
            bool ok = it->first < (int)ds.size() && it->second < (int)ds[it->first].ctrlS.size();
            it = ok ? std::next(it) : set->erase(it);
        }
    if (r.curShape >= (int)items.size()) r.curShape = -1;

    // ---- toolbar (left edge of the viewport): the tool groups, as the classic roto toolbar. A
    // click picks the group's tool; holding it, right-clicking it or clicking its corner arrow
    // opens the group's menu.
    bool overToolbar = false;
    {  // (stays with Q's overlays hidden while painting, #20: the tools stay to hand, the strokes go)
        static int menuGroup = -1;
        static ImVec2 menuAt;
        std::vector<int> groups = {0, 1, 2};
        if (paintNode(n)) groups.insert(groups.end(), {3, 4, 5, 6});
        if (powerNode(n)) groups.push_back(7);  // reshape
        const float bw = 34, bh = 30, x = p0.x + 6;
        float y = p0.y + 6;
        const int cur = groupOf(r.tool);
        const double now = ImGui::GetTime();
        // A tool menu open blocks the viewer's hover; a click into the viewer outside it closes it and
        // still lands there (the first point of a shape isn't lost to closing the menu).
        if (!hovered && ImGui::IsPopupOpen("##rotoToolMenu") && mouse.x >= p0.x && mouse.y >= p0.y && mouse.x < p1.x && mouse.y < p1.y &&
            ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByPopup))
            hovered = true;
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const int g = groups[gi];
            if (gi == 3) y += 8;  // the brushes, apart
            Tool shown = g == cur ? r.tool : r.lastOf[g];
            if (!toolAvailable(n, shown)) shown = groupTools(g)[0].t;  // (last used on a Power Roto)
            const ImVec2 a(x, y), b(x + bw, y + bh);
            const bool hov = mouse.x >= a.x && mouse.x < b.x && mouse.y >= a.y && mouse.y < b.y;
            const bool on = g == cur, many = groupTools(g).size() > 1;
            dl->AddRectFilled(a, b, on ? themeAccent(215) : hov ? IM_COL32(72, 72, 78, 235) : IM_COL32(38, 38, 42, 225), 4);
            toolIcon(dl, shown, ImVec2((a.x + b.x) * 0.5f - (many ? 2 : 0), (a.y + b.y) * 0.5f), 8.5f,
                     on ? IM_COL32(255, 255, 255, 255) : IM_COL32(210, 210, 214, 255));
            const bool inCorner = many && mouse.x > b.x - 11 && mouse.y > b.y - 11;
            if (many)
                dl->AddTriangleFilled(ImVec2(b.x - 3, b.y - 9), ImVec2(b.x - 3, b.y - 3), ImVec2(b.x - 9, b.y - 3),
                                      inCorner && hov ? IM_COL32(255, 255, 255, 255) : IM_COL32(190, 190, 196, 220));
            auto openMenu = [&] {
                menuGroup = g;
                menuAt = ImVec2(b.x + 4, a.y);
                ImGui::OpenPopup("##rotoToolMenu");
                r.flyGroup = -1;
            };
            if (hov) {
                overToolbar = true;
                std::string tip = std::string(toolName(shown));
                for (auto& ti : groupTools(g))
                    if (ti.t == shown && ti.key[0]) tip += std::string("  (") + ti.key + ")";
                if (many) tip += "\nhold, right-click or the corner arrow: the other tools";
                ImGui::SetTooltip("%s", tip.c_str());
                if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                    if (inCorner) openMenu();
                    else r.flyGroup = g, r.flyPress = now;
                }
                if (many && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) openMenu();
            }
            if (r.flyGroup == g) {
                // held (on the button) for a moment: the group's menu; a click, even a slow one, picks the tool
                if (many && ImGui::IsMouseDown(ImGuiMouseButton_Left) && hov && now - r.flyPress > 0.6) openMenu();
                else if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {  // a click: the group's tool
                    if (hov) setTool(app, ui, n, shown);
                    r.flyGroup = -1;
                }
            }
            y += bh + 4;
        }
        ImGui::SetNextWindowPos(menuAt, ImGuiCond_Appearing);
        if (ImGui::BeginPopup("##rotoToolMenu")) {
            if (ImGui::IsWindowHovered(ImGuiHoveredFlags_RootAndChildWindows)) overToolbar = true;  // (outside it: the viewer)
            for (auto& ti : groupTools(menuGroup)) {
                if (!toolAvailable(n, ti.t)) continue;
                ImGui::PushID((int)ti.t);
                const ImVec2 at = ImGui::GetCursorScreenPos();
                const float rh = ImGui::GetFrameHeight();
                if (ImGui::Selectable("##tool", r.tool == ti.t, 0, ImVec2(250, rh))) setTool(app, ui, n, ti.t);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", ti.tip);
                ImDrawList* pd = ImGui::GetWindowDrawList();
                toolIcon(pd, ti.t, ImVec2(at.x + 11, at.y + rh * 0.5f), 6.5f, IM_COL32(220, 220, 224, 255));
                pd->AddText(ImVec2(at.x + 28, at.y + (rh - ImGui::GetFontSize()) * 0.5f), ImGui::GetColorU32(ImGuiCol_Text), ti.name);
                if (ti.key[0]) {
                    const float kw = ImGui::CalcTextSize(ti.key).x;
                    pd->AddText(ImVec2(at.x + 250 - kw - 4, at.y + (rh - ImGui::GetFontSize()) * 0.5f), ImGui::GetColorU32(ImGuiCol_TextDisabled), ti.key);
                }
                ImGui::PopID();
            }
            ImGui::EndPopup();
        }
        std::string label = n->name + "  " + toolName(r.tool);
        if (paintTool(r.tool)) {
            char b[96];
            std::snprintf(b, sizeof(b), "   size %.0f   %s", r.brushSize, r.paintSingleFrame ? "this frame only" : "all frames");
            label += b;
        }
        dl->AddText(ImVec2(p0.x + 50, p0.y + 8), IM_COL32(236, 140, 150, 230), label.c_str());
    }
    r.overToolbar = overToolbar;
    if (r.bare && !paintTool(r.tool)) {  // the overlays are off: only the tool buttons stay (#245)
        r.drag = Drag::None;
        return;
    }

    // ---- onion skin: the selected shapes (or all, with none selected) a few frames back (red)
    // and ahead (green), fading with distance
    std::set<int> selItems;
    for (auto& [s, p] : r.sel) selItems.insert(s);
    if (r.onion && !r.bare) {
        const int back = r.onionFrames, ahead = r.onionAfter < 0 ? r.onionFrames : r.onionAfter, step = std::max(1, r.onionStep);
        for (int k = -back * step; k <= ahead * step; k += step) {
            if (k == 0) continue;
            const double f = frame + k;
            const int span = k < 0 ? back : ahead;
            const float fade = r.onionAmount * (1.0f - (std::abs(k) / step - 1) / (float)(span + 1));
            const ImU32 c = k < 0 ? IM_COL32(255, 80, 80, (int)(255 * fade)) : IM_COL32(90, 230, 110, (int)(255 * fade));
            const roto::Layers layers(items);
            for (size_t i = 0; i < items.size(); ++i) {
                if (!selItems.empty() && !selItems.count((int)i)) continue;
                const json& s = items[i];
                if (roto::isLayer(s) || roto::isStroke(s) || !roto::shown(layers, s, f)) continue;
                const bool closed = s.value("closed", true);
                auto line = screenLine(roto::curveAt(s, f, roto::parentTransformAt(layers, s, f)), closed, xf);
                polyline(dl, line, c, closed, 1.0f);
            }
        }
    }

    // ---- draw items
    const bool featherMode = r.tool == Tool::SelectFeather;
    // the shape under the mouse (its outline, or inside a closed one) shows its points before it is
    // picked, so a point can be aimed at with the select tools
    int hoverShape = -1;
    if ((r.tool == Tool::Select || r.tool == Tool::SelectPoints || r.tool == Tool::SelectSplines) && r.drag == Drag::None &&
        ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows)) {
        hoverShape = shapeAtScreen(ds, ImGui::GetIO().MousePos);
    }
    for (size_t i = 0; i < ds.size() && !r.bare; ++i) {  // (bare: the strokes and shapes hidden, #20)
        const Disp& d = ds[i];
        const bool sel = selItems.count((int)i) > 0;
        ImU32 col = !d.visible || !d.alive ? kHidden : sel ? kCurveSel : d.stroke ? kStroke : kCurve;
        if (powerNode(n) && !d.stroke && d.visible && d.alive) {
            // Power Roto: each shape in its own colour, optionally filled, faded with its opacity
            if (!sel && r.shapeColors) col = shapeUiColor(items[i], (int)i);
            float op = 1;
            if (r.fadeOutline) op = (float)std::clamp(params::evalScalar(items[i].value("opacity", json(1.0)), frame, 1.0), 0.15, 1.0);
            if (op < 1) col = (col & 0x00FFFFFF) | ((ImU32)(255 * op) << 24);
            if (r.fillShapes && d.closed && d.poly.size() >= 3) {
                std::vector<ImVec2> fill;
                fill.reserve(d.poly.size());
                for (auto& v : d.poly) fill.push_back(iv(v));
                dl->AddConcavePolyFilled(fill.data(), (int)fill.size(), (col & 0x00FFFFFF) | ((ImU32)(60 * op) << 24));
            }
        }
        if (d.locked) col = (col & 0x00FFFFFF) | 0x70000000;  // locked: faint
        if (d.stroke) {
            if (d.alive || sel) polyline(dl, d.poly, col, false, sel ? 2.0f : 1.0f);
            continue;
        }
        if (!r.hideCurves && d.line) {  // an open spline: its width's edge, its feather's (dashed)
            polyline(dl, d.widthLoop, (col & 0x00FFFFFF) | 0xC0000000, true, 1.0f);
            if (d.lineF > 0 || std::any_of(d.curveS.begin(), d.curveS.end(), [](const Pt& p) { return p.df > 0; }))
                dashedPolyline(dl, d.featherLoop, (col & 0x00FFFFFF) | 0xB0000000);
        }
        if (!r.hideCurves) {
            polyline(dl, d.poly, col, d.closed, sel ? 2.0f : 1.5f);
            if (d.hasFeather) polyline(dl, d.featherPoly, sel ? IM_COL32(255, 196, 80, 120) : kFeather, true, 1.0f);
            if (d.bspline)  // control polygon
                for (size_t k = 0; k + (d.closed ? 0 : 1) < d.ctrlS.size(); ++k)
                    dl->AddLine(d.ctrlS[k], d.ctrlS[(k + 1) % d.ctrlS.size()], IM_COL32(200, 200, 200, 70), 1.0f);
        }
        // points: on the selected shapes, the current one and the one under the mouse, or on all of them
        const bool pointsShown = sel || featherMode || app.rotoShowPoints == 1 || (int)i == r.curShape || (int)i == hoverShape;
        if (r.hidePoints || d.locked || !pointsShown) continue;
        // width (green) and feather (pink) at each point of an open spline: with Select on a selected
        // one, and on every one with Select Feather (Select Points / Splines leave them out)
        if (d.line && ((sel && r.tool == Tool::Select) || featherMode))
            for (size_t k = 0; k < d.widthH.size() && k < d.ctrlS.size(); ++k) {
                const ImVec2 c = d.ctrlS[k];
                const bool hotW = r.drag == Drag::LineWidth && r.lineShape == (int)i && r.linePoint == (int)k;
                const bool hotF = r.drag == Drag::LineFeather && r.lineShape == (int)i && r.linePoint == (int)k;
                dl->AddLine(c, d.widthH[k], IM_COL32(80, 220, 90, 160), 1.0f);
                dl->AddLine(c, d.featherH[k], IM_COL32(235, 70, 220, 160), 1.0f);
                const float q = 3.5f;
                dl->AddRectFilled(ImVec2(d.widthH[k].x - q, d.widthH[k].y - q), ImVec2(d.widthH[k].x + q, d.widthH[k].y + q),
                                  hotW ? IM_COL32(255, 255, 255, 255) : IM_COL32(80, 220, 90, 255));
                dl->AddRectFilled(ImVec2(d.featherH[k].x - q, d.featherH[k].y - q), ImVec2(d.featherH[k].x + q, d.featherH[k].y + q),
                                  hotF ? IM_COL32(255, 255, 255, 255) : IM_COL32(235, 70, 220, 255));
            }
        for (size_t k = 0; k < d.ctrlS.size(); ++k) {
            ImVec2 c = d.ctrlS[k];
            bool ps = r.sel.count({(int)i, (int)k}) > 0;
            if (featherMode && d.line) continue;  // (an open spline's feather is its pink handles)
            if (featherMode) {  // every point's feather point (at the point itself when it has none)
                const ImVec2 fh = featherHandle(d, (int)k);
                const bool fs = r.fsel.count({(int)i, (int)k}) > 0;
                featherLink(dl, d, (int)k, kFeatherLink);
                if (fs) drawFeatherTans(dl, d, (int)k);  // a selected feather point: its own tangents
                const float q = fs ? 5.0f : 4.0f;
                dl->AddQuadFilled(ImVec2(fh.x, fh.y - q), ImVec2(fh.x + q, fh.y), ImVec2(fh.x, fh.y + q), ImVec2(fh.x - q, fh.y),
                                  fs ? IM_COL32(255, 255, 255, 255) : IM_COL32(255, 196, 80, 220));
                continue;
            }
            // which feather point is this point's: a line from it through its feather point
            if (!d.line && !d.bspline && k < d.curveS.size()) featherLink(dl, d, (int)k, ps ? kFeatherLink : (kFeatherLink & 0x00FFFFFF) | 0x80000000);
            if (ps) {
                if (!d.bspline && r.tool != Tool::SelectSplines)
                    for (int side = 0; side < 2; ++side) {
                        double tx = side ? d.curveS[k].rx : d.curveS[k].lx, ty = side ? d.curveS[k].ry : d.curveS[k].ly;
                        if (tx == 0 && ty == 0) continue;
                        ImVec2 h(c.x + (float)tx, c.y + (float)ty);
                        dl->AddLine(c, h, IM_COL32(200, 200, 200, 200), 1.0f);
                        dl->AddCircleFilled(h, 3.5f, IM_COL32(230, 230, 230, 255));
                    }
                if (d.curveS[k].feathered() && !d.bspline && r.tool != Tool::SelectSplines)
                    drawFeatherTans(dl, d, (int)k);  // the feather point's own tangents (#147)
                if (d.curveS[k].fx != 0 || d.curveS[k].fy != 0) {
                    ImVec2 fh = featherHandle(d, (int)k);
                    dl->AddQuadFilled(ImVec2(fh.x, fh.y - 4), ImVec2(fh.x + 4, fh.y), ImVec2(fh.x, fh.y + 4), ImVec2(fh.x - 4, fh.y),
                                      IM_COL32(255, 196, 80, 230));
                }
                dl->AddRectFilled(ImVec2(c.x - 3.5f, c.y - 3.5f), ImVec2(c.x + 3.5f, c.y + 3.5f), IM_COL32(255, 255, 255, 255));
            } else {
                dl->AddRect(ImVec2(c.x - 3, c.y - 3), ImVec2(c.x + 3, c.y + 3), col);
            }
            if (r.labelPoints) {  // the point's number
                char num[16];
                std::snprintf(num, sizeof num, "%d", (int)k + 1);
                dl->AddText(ImVec2(c.x + 6, c.y - ImGui::GetFontSize() - 2), IM_COL32(255, 255, 255, 220), num);
            }
        }
    }

    // ---- transform jack of the current item
    bool jackShown = false;
    ImVec2 jack, jackRot;
    if ((r.tool == Tool::Select || r.tool == Tool::SelectSplines) && !r.hideJack && !(r.hideJackOnMove && r.drag == Drag::Points && r.dragChanged) &&
        r.curShape >= 0 && r.curShape < (int)items.size() && selItems.count(r.curShape) && !ds[r.curShape].locked) {
        const json& s = items[r.curShape];
        roto::V2 piv = pivotOf(s, frame);
        roto::V2 pj = ds[r.curShape].M.apply(piv.x, piv.y);
        jack = xf.toScreen(pj.x, pj.y);
        double rot = 0;
        if (s.contains("transform") && s["transform"].contains("rotate")) rot = params::evalScalar(s["transform"]["rotate"], frame, 0);
        double a = rot * M_PI / 180.0;
        const double ta = turnAspect(s.value("transform", json::object()), nodeAspectUI(app, n, frame));
        const ImVec2 out = xf.toScreen(pj.x + std::cos(a) / ta, pj.y + std::sin(a));  // (1 px along, on the screen)
        const float ol = std::max(1e-6f, dist(out, jack));
        jackRot = ImVec2(jack.x + (out.x - jack.x) / ol * 45, jack.y + (out.y - jack.y) / ol * 45);
        dl->AddCircle(jack, 7, IM_COL32(120, 200, 255, 230), 0, 1.5f);
        dl->AddLine(ImVec2(jack.x - 11, jack.y), ImVec2(jack.x + 11, jack.y), IM_COL32(120, 200, 255, 230));
        dl->AddLine(ImVec2(jack.x, jack.y - 11), ImVec2(jack.x, jack.y + 11), IM_COL32(120, 200, 255, 230));
        dl->AddLine(jack, jackRot, IM_COL32(120, 200, 255, 160));
        dl->AddCircleFilled(jackRot, 4, IM_COL32(120, 200, 255, 230));
        jackShown = true;
    }

    // ---- shape being drawn
    if (r.drawing && !r.drawPts.empty()) {
        Pts preview = r.drawPts;
        const bool xsp = r.tool == Tool::XSpline;
        bool bs = r.tool == Tool::BSpline || xsp;
        if (bs && preview.size() >= 3) preview = roto::toBezier(json{{"kind", xsp ? "xspline" : "bspline"}, {"closed", true}}, preview);
        polyline(dl, screenLine(preview, bs && preview.size() >= 3, xf), kCurveSel, bs && preview.size() >= 3, 1.5f);
        Pts cps = toScreenPts(r.drawPts, xf);
        if (bs)
            for (size_t k = 0; k + 1 < cps.size(); ++k)
                dl->AddLine(ImVec2((float)cps[k].x, (float)cps[k].y), ImVec2((float)cps[k + 1].x, (float)cps[k + 1].y),
                            IM_COL32(200, 200, 200, 90));
        ImVec2 last((float)cps.back().x, (float)cps.back().y);
        if (r.drag != Drag::NewTangent) dl->AddLine(last, mouse, IM_COL32(255, 196, 80, 120), 1.0f);
        ImVec2 first((float)cps[0].x, (float)cps[0].y);
        bool canClose = cps.size() >= 3 && dist(mouse, first) < 9;
        for (auto& c : cps)
            dl->AddRectFilled(ImVec2((float)c.x - 3, (float)c.y - 3), ImVec2((float)c.x + 3, (float)c.y + 3), IM_COL32(255, 255, 255, 255));
        if (canClose) dl->AddCircle(first, 8, IM_COL32(255, 255, 255, 230), 0, 1.5f);
        const Pt& lp = cps.back();
        if (lp.rx != 0 || lp.ry != 0)
            dl->AddLine(ImVec2((float)(lp.x + lp.lx), (float)(lp.y + lp.ly)), ImVec2((float)(lp.x + lp.rx), (float)(lp.y + lp.ry)),
                        IM_COL32(200, 200, 200, 200));
    }

    // ---- box preview (ellipse / rectangle)
    auto boxCorners = [&](ImVec2 a, ImVec2 b) {
        if (io.KeyShift) {  // square / circle
            const float par = (float)nodeAspectUI(app, n, frame);  // (as shown)
            float d = std::max(std::fabs(b.x - a.x) * par, std::fabs(b.y - a.y));
            b = ImVec2(a.x + (b.x >= a.x ? d : -d) / par, a.y + (b.y >= a.y ? d : -d));
        }
        return std::make_pair(a, b);
    };
    if (r.drag == Drag::Box) {
        auto [a, b] = boxCorners(r.dragStartImg, mouseImg);
        Pts pts = r.tool == Tool::Ellipse
                      ? roto::ellipse((a.x + b.x) / 2, (a.y + b.y) / 2, std::fabs(b.x - a.x) / 2, std::fabs(b.y - a.y) / 2)
                      : roto::rectangle(std::min(a.x, b.x), std::min(a.y, b.y), std::max(a.x, b.x), std::max(a.y, b.y));
        polyline(dl, screenLine(pts, true, xf), kCurveSel, true, 1.5f);
    }
    if (r.drag == Drag::Marquee) {
        dl->AddRectFilled(r.dragStartScreen, mouse, IM_COL32(255, 196, 80, 30));
        dl->AddRect(r.dragStartScreen, mouse, IM_COL32(255, 196, 80, 160));
    }

    // ---- paint preview: brush circle, stroke so far, clone source
    const bool inViewport = mouse.x >= p0.x && mouse.x < p1.x && mouse.y >= p0.y && mouse.y < p1.y;
    // Power Roto: the freehand stroke so far, the reshape tools' circle
    if (r.drag == Drag::Freehand && r.freehandPts.size() >= 2) {
        std::vector<roto::V2> sp;
        for (auto& p : r.freehandPts) {
            const ImVec2 q = xf.toScreen(p.x, p.y);
            sp.push_back({q.x, q.y});
        }
        polyline(dl, sp, r.tool == Tool::MagneticFreehand ? IM_COL32(120, 200, 255, 230) : kCurveSel, false, 1.5f);
    }
    if (reshapeTool(r.tool) && inViewport && !overToolbar) {
        const ImVec2 at = r.drag == Drag::ReshapeSize ? r.dragStartScreen : r.drag == Drag::Reshape && r.tool == Tool::MagneticReshape ? r.dragStartScreen : mouse;
        const ImVec2 o = xf.toImage(at);
        imageRing(dl, xf, o.x, o.y, r.reshapeRadius, 1, IM_COL32(255, 255, 255, 170));
        if (r.tool == Tool::BrushReshape) imageRing(dl, xf, o.x, o.y, r.reshapeRadius * 0.35, 1, IM_COL32(255, 255, 255, 70));
        if (r.drag == Drag::Reshape && r.tool == Tool::MagneticReshape) dl->AddLine(r.dragStartScreen, mouse, IM_COL32(255, 196, 80, 160), 1.0f);
    }
    if (paintTool(r.tool) && inViewport && !overToolbar) {
        float rad = std::max(1.0f, r.brushSize * 0.5f * xf.sizeAt(mouseImg.x, mouseImg.y));
        ImVec2 at = r.drag == Drag::BrushSize ? r.dragStartScreen : mouse;
        const float across = xf.par / (float)r.brushAspect;  // (round, unless the viewer shows the pixels square)
        auto ring = [&](ImVec2 c, float radius, ImU32 col) {
            const ImVec2 o = xf.mapped ? xf.toImage(c) : ImVec2();
            if (xf.mapped) imageRing(dl, xf, o.x, o.y, r.brushSize * 0.5 * radius / rad, r.brushAspect, col);
            else dl->AddEllipse(c, ImVec2(radius * across, radius), col, 0, 48, 1.0f);
        };
        ring(at, rad, IM_COL32(255, 255, 255, 180));
        if (r.brushHardness < 0.95f) ring(at, rad * std::max(0.05f, r.brushHardness), IM_COL32(255, 255, 255, 80));
        if (r.tool == Tool::Clone) {
            ImVec2 src;
            bool show = false;
            if (r.cloneOffsetSet) {
                src = xf.toScreen(mouseImg.x - r.cloneOffset.x, mouseImg.y - r.cloneOffset.y);
                show = true;
            } else if (r.cloneSourceSet) {
                src = xf.toScreen(r.cloneSource.x, r.cloneSource.y);
                show = true;
            }
            if (show) {
                dl->AddLine(ImVec2(src.x - 8, src.y), ImVec2(src.x + 8, src.y), IM_COL32(120, 200, 255, 230));
                dl->AddLine(ImVec2(src.x, src.y - 8), ImVec2(src.x, src.y + 8), IM_COL32(120, 200, 255, 230));
                ring(src, rad, IM_COL32(120, 200, 255, 120));
            } else {
                dl->AddText(ImVec2(mouse.x + 12, mouse.y + 10), IM_COL32(255, 220, 160, 230), "Ctrl+click: clone source");
            }
        }
    }
    // the stroke being painted, live; then, once let go, until the viewer's render has it
    if (!r.pendingStrokes.empty()) {
        const ViewResult& res = ui.viewer.res;  // (the picture drawn under this overlay, not one that finished since)
        const double now = ImGui::GetTime();
        static const bool debug = std::getenv("STRATA_DEBUG_PAINT") != nullptr;
        for (auto it = r.pendingStrokes.begin(); it != r.pendingStrokes.end();) {
            if (!it->edits && !app.editsPending()) it->edits = app.editGeneration();
            const bool landed = it->edits && res.edits >= it->edits && res.scale >= ui.viewer.reqScale - 1e-9;
            if (landed && debug)  // how long a let-go stroke took to land in the viewer
                std::fprintf(stderr, "PAINT landed after %.0f ms (render %.0f ms, scale %g)\n", (now - it->t) * 1000.0, res.ms, res.scale);
            if (landed || now - it->t > 60.0) {
                it = r.pendingStrokes.erase(it);
                continue;
            }
            drawStrokePreview(dl, xf, ui, it->stroke);
            ++it;
        }
    }
    app.editsPreviewed = !r.pendingStrokes.empty();
    if (r.drag == Drag::Paint && !r.strokePts.empty()) drawStrokePreview(dl, xf, ui, newStrokeJson(r, items, frame, false));

    // ---- mouse press
    // (Alt alone is the viewer's pan; Ctrl+Alt is "insert point".)
    const bool clicked = hovered && inViewport && !overToolbar && (!io.KeyAlt || io.KeyCtrl) && ImGui::IsMouseClicked(ImGuiMouseButton_Left);
    if (clicked) {
        r.dragStartImg = mouseImg;
        r.dragStartScreen = mouse;
        r.dragChanged = false;
        r.orig.clear();
        r.origStroke.clear();
        switch (r.tool) {
            case Tool::Bezier:
            case Tool::CuspedBezier:
            case Tool::OpenSpline:
            case Tool::XSpline:
            case Tool::BSpline: {
                if (r.drawing && r.drawPts.size() >= 3) {
                    ImVec2 first = xf.toScreen(r.drawPts[0].x, r.drawPts[0].y);
                    if (dist(mouse, first) < 9) {
                        closeDrawing(app, ui, n);
                        break;
                    }
                }
                if (r.drawing && r.tool == Tool::OpenSpline && r.drawPts.size() >= 2) {  // the last point again: done
                    const Pt& lp = r.drawPts.back();
                    if (dist(mouse, xf.toScreen(lp.x, lp.y)) < 9) {
                        closeDrawing(app, ui, n);
                        break;
                    }
                }
                r.drawing = true;
                Pt p;
                p.x = mouseImg.x;
                p.y = mouseImg.y;
                if (r.tool == Tool::XSpline) p.s = r.newXType;  // (the tool bar's point type)
                r.drawPts.push_back(p);
                r.drag = r.tool == Tool::Bezier || r.tool == Tool::OpenSpline ? Drag::NewTangent : Drag::None;  // (cusped: no tangents)
                break;
            }
            case Tool::Ellipse:
            case Tool::Rectangle:
            case Tool::CuspedRectangle:
                r.drag = Drag::Box;
                break;
            case Tool::Freehand:
            case Tool::MagneticFreehand:
                r.freehandPts = {{mouseImg.x, mouseImg.y}};
                r.drag = Drag::Freehand;
                break;
            case Tool::MagneticReshape:
            case Tool::BrushReshape:
                if (io.KeyShift) {  // the radius
                    r.drag = Drag::ReshapeSize;
                    r.origBrushSize = r.reshapeRadius;
                    break;
                }
                // the selected shapes, or every one that can be edited here
                for (int si = 0; si < (int)ds.size(); ++si) {
                    if (ds[si].stroke || !ds[si].alive || !ds[si].visible || ds[si].locked || roto::isLayer(items[si])) continue;
                    if (!selItems.empty() && !selItems.count(si)) continue;
                    r.orig[si] = roto::pointsAt(items[si], frame);
                }
                r.drag = r.orig.empty() ? Drag::None : Drag::Reshape;
                break;
            case Tool::AddPoints:
            case Tool::RemovePoints:
            case Tool::CuspPoints:
            case Tool::SmoothPoints:
            case Tool::OpenClose:
            case Tool::RemoveFeather:
                pointToolClick(app, ui, n, ds, mouse, frame);
                break;
            case Tool::SelectFeather: {
                // an open spline's width / feather handle (every open spline shows them here)
                {
                    std::set<int> lines;
                    for (int si = 0; si < (int)ds.size(); ++si)
                        if (ds[si].line && ds[si].alive) lines.insert(si);
                    if (lineHandleAt(r, ds, lines, mouse)) {
                        r.orig[r.lineShape] = roto::pointsAt(items[r.lineShape], frame);
                        r.curShape = r.lineShape;
                        break;
                    }
                }
                // a selected feather point's own tangent handle (#147)
                for (auto& [si, pi] : r.fsel) {
                    if (si >= (int)ds.size() || ds[si].locked || !ds[si].alive) continue;
                    if (auto h = featherTanHandle(ds[si], pi, false); h && dist(mouse, *h) < 7) r.drag = Drag::FeatherTanL;
                    else if (auto h2 = featherTanHandle(ds[si], pi, true); h2 && dist(mouse, *h2) < 7) r.drag = Drag::FeatherTanR;
                    if (r.drag != Drag::None) {
                        r.tanShape = si, r.tanPoint = pi, r.curShape = si;
                        r.orig[si] = roto::pointsAt(items[si], frame);
                        break;
                    }
                }
                if (r.drag != Drag::None) break;
                // a feather point (every point shows one), else a marquee of them
                int hs = -1, hp = -1;
                for (int si = (int)ds.size() - 1; si >= 0 && hs < 0; --si) {
                    if (ds[si].stroke || ds[si].line || !ds[si].alive || ds[si].locked) continue;
                    for (int pi = 0; pi < (int)ds[si].ctrlS.size(); ++pi)
                        if (dist(mouse, featherHandle(ds[si], pi)) < 7) {
                            hs = si, hp = pi;
                            break;
                        }
                }
                if (hs >= 0) {
                    if (io.KeyShift) {
                        if (!r.fsel.erase({hs, hp})) r.fsel.insert({hs, hp});
                    } else if (!r.fsel.count({hs, hp})) {
                        r.fsel = {{hs, hp}};
                    }
                    r.curShape = hs;
                    r.drag = Drag::FeatherPts;
                    for (auto& [si, pi] : r.fsel)
                        if (!r.orig.count(si) && si < (int)items.size()) r.orig[si] = roto::pointsAt(items[si], frame);
                } else {
                    if (!io.KeyShift) r.fsel.clear();
                    r.drag = Drag::Marquee;
                }
                break;
            }
            case Tool::Brush:
            case Tool::Eraser:
            case Tool::Clone:
            case Tool::Reveal:
            case Tool::Repair:
            case Tool::Blur:
            case Tool::Sharpen:
            case Tool::Smear:
            case Tool::Dodge:
            case Tool::Burn:
                if (io.KeyShift) {
                    r.drag = Drag::BrushSize;
                    r.origBrushSize = r.brushSize;
                } else if (r.tool == Tool::Clone && io.KeyCtrl) {
                    r.cloneSource = mouseImg;
                    r.cloneSourceSet = true;
                    r.cloneOffsetSet = false;
                } else if (r.tool == Tool::Clone && !r.cloneSourceSet && !r.cloneOffsetSet) {
                    app.message("Clone: Ctrl+click in the viewer to set the source first");
                } else {
                    if (r.tool == Tool::Clone && !r.cloneOffsetSet) {
                        r.cloneOffset = ImVec2(mouseImg.x - r.cloneSource.x, mouseImg.y - r.cloneSource.y);
                        r.cloneOffsetSet = true;  // aligned: later strokes keep the offset
                    }
                    r.strokePts = {{mouseImg.x, mouseImg.y, tablet::strokePressure()}};  // (a pen's pressure; 1 for a mouse)
                    r.drag = Drag::Paint;
                }
                break;
            case Tool::Select:
            case Tool::SelectSplines:
            case Tool::SelectPoints: {
                const bool splinesOnly = r.tool == Tool::SelectSplines, pointsOnly = r.tool == Tool::SelectPoints;
                // 0. a selected open spline's width (green) / feather (pink) handles: Select only (Select
                // Points leaves them to Select Feather), and a point under the mouse wins over them, since
                // at a thin, sharp end the handles sit right on top of the end points
                if (!splinesOnly && !pointsOnly && !pointUnder(ds, mouse) && lineHandleAt(r, ds, selItems, mouse)) {
                    r.orig[r.lineShape] = roto::pointsAt(items[r.lineShape], frame);
                    break;
                }
                // 1. the transform jack
                if (jackShown && dist(mouse, jackRot) < 7) {
                    r.drag = Drag::JackRotate;
                } else if (jackShown && dist(mouse, jack) < 9) {
                    r.drag = Drag::Jack;
                }
                if (r.drag == Drag::Jack || r.drag == Drag::JackRotate) {
                    r.origTransform = items[r.curShape].value("transform", json::object());
                    r.tanShape = r.curShape;
                    break;
                }
                // 2. tangent and feather handles of selected points
                for (auto& [si, pi] : r.sel) {
                    const Disp& d = ds[si];
                    if (d.stroke || d.locked || splinesOnly) continue;
                    const Pt& p = d.curveS[pi];
                    if (!d.bspline && (p.lx || p.ly) && dist(mouse, ImVec2((float)(p.x + p.lx), (float)(p.y + p.ly))) < 7) r.drag = Drag::TanL;
                    else if (!d.bspline && (p.rx || p.ry) && dist(mouse, ImVec2((float)(p.x + p.rx), (float)(p.y + p.ry))) < 7) r.drag = Drag::TanR;
                    else if ((p.fx || p.fy) && dist(mouse, featherHandle(d, pi)) < 7) r.drag = Drag::Feather;
                    else if (p.feathered()) {  // the feather point's own tangents (#147)
                        if (auto h = featherTanHandle(d, pi, false); h && dist(mouse, *h) < 7) r.drag = Drag::FeatherTanL;
                        else if (auto h2 = featherTanHandle(d, pi, true); h2 && dist(mouse, *h2) < 7) r.drag = Drag::FeatherTanR;
                    }
                    if (r.drag != Drag::None) {
                        r.tanShape = si;
                        r.tanPoint = pi;
                        break;
                    }
                }
                if (r.drag != Drag::None) {
                    r.orig[r.tanShape] = roto::pointsAt(items[r.tanShape], frame);
                    if (r.drag == Drag::Feather)  // the other selected points' feathers follow
                        for (auto& [si, pi] : r.sel)
                            if (!r.orig.count(si) && si < (int)items.size() && !ds[si].stroke) r.orig[si] = roto::pointsAt(items[si], frame);
                    break;
                }
                // 2b. a double-click on a shape (a point, its outline or inside it): all its points, with
                // any of the select tools (Select Points too, which single clicks on a curve pass by)
                if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && !io.KeyCtrl && !io.KeyAlt) {
                    if (const int ds2 = shapeAtScreen(ds, mouse); ds2 >= 0) {
                        if (!io.KeyShift) r.sel.clear();
                        for (int pi = 0; pi < (int)ds[ds2].ctrlS.size(); ++pi) r.sel.insert({ds2, pi});
                        r.curShape = ds2;
                        r.drag = Drag::Points;
                        for (auto& [si, pi] : r.sel) {
                            if (roto::isStroke(items[si])) r.origStroke[si] = items[si].value("points", json::array());
                            else r.orig[si] = roto::pointsAt(items[si], frame);
                        }
                        break;
                    }
                }
                // 3. a point (topmost item first; strokes have no editable points)
                int hs = -1, hp = -1;
                for (int si = (int)ds.size() - 1; si >= 0 && hs < 0; --si) {
                    if (ds[si].stroke || !ds[si].alive || ds[si].locked) continue;
                    for (int pi = 0; pi < (int)ds[si].ctrlS.size(); ++pi)
                        if (dist(mouse, ds[si].ctrlS[pi]) < 7) {
                            hs = si;
                            hp = pi;
                            break;
                        }
                }
                if (hs >= 0 && splinesOnly) {  // Select Splines: a point picks its whole shape
                    if (!io.KeyShift) r.sel.clear();
                    for (int pi = 0; pi < (int)ds[hs].ctrlS.size(); ++pi) r.sel.insert({hs, pi});
                    r.curShape = hs;
                    r.drag = Drag::Points;
                } else if (hs >= 0 && io.KeyCtrl && !io.KeyAlt && !io.KeyShift) {
                    // Ctrl+drag a point: pull its feather out (or in) from wherever it is now - and, when
                    // it is one of several selected points, all of theirs with it
                    if (!r.sel.count({hs, hp})) r.sel = {{hs, hp}};
                    r.curShape = hs;
                    r.tanShape = hs;
                    r.tanPoint = hp;
                    r.drag = Drag::PointFeather;
                    for (auto& [si, pi] : r.sel)
                        if (!r.orig.count(si) && si < (int)items.size() && !ds[si].stroke) r.orig[si] = roto::pointsAt(items[si], frame);
                    break;
                }
                if (hs >= 0 && splinesOnly) {
                    // (picked above)
                } else if (hs >= 0) {
                    std::pair<int, int> key{hs, hp};
                    if (io.KeyShift) {
                        if (r.sel.count(key)) r.sel.erase(key);
                        else r.sel.insert(key);
                    } else if (!r.sel.count(key)) {
                        r.sel = {key};
                    }
                    r.curShape = hs;
                    r.drag = Drag::Points;
                } else {
                    // 4. a curve or stroke (Ctrl+Alt on a curve inserts a point), then 5. inside a shape
                    int cs = -1, cseg = -1;
                    double ct = 0;
                    for (int si = (int)ds.size() - 1; si >= 0 && cs < 0 && !pointsOnly; --si) {
                        const Disp& d = ds[si];
                        if ((!d.alive && !selItems.count(si)) || d.locked) continue;
                        float tol = d.stroke ? std::max(5.0f, d.strokeWidth * 0.5f) : 5.0f;
                        const size_t np = d.poly.size();
                        for (size_t k = 0; np >= 2 && k + 1 < np + (d.closed ? 1 : 0); ++k) {
                            double t;
                            if (distToSeg(mouse, d.poly[k], d.poly[(k + 1) % np], &t) < tol) {
                                cs = si;
                                if (!d.stroke) {
                                    cseg = d.segOf[k];
                                    double t0 = d.tOf[k];
                                    double t1 = (k + 1 < np && d.segOf[k + 1] == cseg) ? d.tOf[k + 1] : 1.0;
                                    ct = t0 + (t1 - t0) * t;
                                }
                                break;
                            }
                        }
                        if (cs < 0 && d.stroke && np == 1 && dist(mouse, iv(d.poly[0])) < tol) cs = si;
                    }
                    if (cs < 0 && !pointsOnly)
                        for (int si = (int)ds.size() - 1; si >= 0; --si)
                            if (!ds[si].stroke && ds[si].alive && !ds[si].locked && ds[si].closed && ds[si].poly.size() >= 3 && insidePoly(ds[si].poly, mouse)) {
                                cs = si;
                                break;
                            }
                    if (cs >= 0 && io.KeyCtrl && io.KeyAlt && cseg >= 0) {
                        app.checkpoint();
                        editShapes(app, n->name, [cs, cseg, ct, frame](json& sh) {
                            if (cs < (int)sh.size()) roto::insertPoint(sh[cs], cseg, ct, frame);
                        });
                        r.sel = {{cs, cseg + 1}};
                        r.curShape = cs;
                    } else if (cs >= 0) {
                        if (!io.KeyShift) r.sel.clear();
                        for (int pi = 0; pi < (int)ds[cs].ctrlS.size(); ++pi) r.sel.insert({cs, pi});
                        r.curShape = cs;
                        r.drag = Drag::Points;
                    } else {
                        if (!io.KeyShift) r.sel.clear();
                        r.drag = Drag::Marquee;
                    }
                }
                if (r.drag == Drag::Points)
                    for (auto& [si, pi] : r.sel) {
                        if (roto::isStroke(items[si])) r.origStroke[si] = items[si].value("points", json::array());
                        else r.orig[si] = roto::pointsAt(items[si], frame);
                    }
                break;
            }
        }
    }

    // ---- right-click: the shape menu (the shape under the mouse, picked first if it isn't already)
    static int ctxShape = -1;
    if (hovered && inViewport && !overToolbar && !io.KeyAlt && r.drag == Drag::None && !r.drawing &&
        ImGui::IsMouseClicked(ImGuiMouseButton_Right) && !paintTool(r.tool)) {
        ctxShape = shapeAtScreen(ds, mouse);
        if (ctxShape >= 0 && !selItems.count(ctxShape)) {
            r.sel.clear();
            for (int pi = 0; pi < (int)ds[ctxShape].ctrlS.size(); ++pi) r.sel.insert({ctxShape, pi});
        }
        if (ctxShape >= 0) r.curShape = ctxShape;
        ImGui::OpenPopup("##rotoShapeMenu");
    }

    // ---- dragging
    const bool mouseMoved = io.MouseDelta.x != 0 || io.MouseDelta.y != 0;
    if (r.drag != Drag::None && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        const double dx = mouseImg.x - r.dragStartImg.x, dy = mouseImg.y - r.dragStartImg.y;
        const bool movedEnough = dist(mouse, r.dragStartScreen) > 2;
        switch (r.drag) {
            case Drag::NewTangent:
                if (movedEnough && !r.drawPts.empty()) {
                    Pt& p = r.drawPts.back();
                    p.rx = dx;
                    p.ry = dy;
                    p.lx = -dx;
                    p.ly = -dy;
                }
                break;
            case Drag::Paint:
                if (!r.strokePts.empty()) {
                    ImVec2 last = xf.toScreen(r.strokePts.back().x, r.strokePts.back().y);
                    if (dist(last, mouse) >= 1.5f) r.strokePts.push_back({mouseImg.x, mouseImg.y, tablet::strokePressure()});
                }
                break;
            case Drag::BrushSize:
                r.brushSize = std::clamp(r.origBrushSize + (mouse.x - r.dragStartScreen.x) / xf.sizeAt(r.dragStartImg.x, r.dragStartImg.y), 1.0f, 2000.0f);
                break;
            case Drag::ReshapeSize:
                r.reshapeRadius = std::clamp(r.origBrushSize + (mouse.x - r.dragStartScreen.x) / xf.sizeAt(r.dragStartImg.x, r.dragStartImg.y), 1.0f, 5000.0f);
                break;
            case Drag::Freehand:
                if (!r.freehandPts.empty()) {
                    const ImVec2 last = xf.toScreen(r.freehandPts.back().x, r.freehandPts.back().y);
                    if (dist(last, mouse) >= 2.0f) r.freehandPts.push_back({mouseImg.x, mouseImg.y});
                }
                break;
            case Drag::Reshape: {
                if ((!movedEnough && !r.dragChanged) || (r.dragChanged && !mouseMoved)) break;
                if (!r.dragChanged) app.checkpoint();
                r.dragChanged = true;
                std::map<int, Pts> result;
                const double rad = r.reshapeRadius;
                if (r.tool == Tool::MagneticReshape) {  // from where the drag began, by the whole drag
                    for (auto& [si, from] : r.orig)
                        if (si < (int)ds.size()) result[si] = reshapeItem(from, ds[si].M, ds[si].Minv, {r.dragStartImg.x, r.dragStartImg.y}, rad, {dx, dy});
                } else {  // brush: from where the mouse was, by this move (the points keep up with it)
                    const ImVec2 prevImg = xf.toImage(ImVec2(mouse.x - io.MouseDelta.x, mouse.y - io.MouseDelta.y));
                    for (auto& [si, from] : r.orig)
                        if (si < (int)ds.size()) {
                            result[si] = reshapeItem(from, ds[si].M, ds[si].Minv, {prevImg.x, prevImg.y}, rad,
                                                     {mouseImg.x - prevImg.x, mouseImg.y - prevImg.y});
                            from = result[si];
                        }
                }
                const bool ak = r.autokey;
                editShapes(app, n->name, [result, frame, ak](json& sh) {
                    for (auto& [si, pts] : result)
                        if (si < (int)sh.size()) roto::setPointsAt(sh[si], frame, pts, ak);
                });
                break;
            }
            case Drag::Jack:
            case Drag::JackRotate: {
                if ((!movedEnough && !r.dragChanged) || (r.dragChanged && !mouseMoved)) break;
                if (!r.dragChanged) app.checkpoint();
                r.dragChanged = true;
                int si = r.tanShape;
                json t0 = r.origTransform;
                bool ak = r.autokey;
                if (r.drag == Drag::Jack) {
                    double ox = 0, oy = 0;
                    if (t0.contains("translate") && t0["translate"].is_array()) {
                        ox = params::evalScalar(t0["translate"][0], frame, 0);
                        oy = params::evalScalar(t0["translate"][1], frame, 0);
                    }
                    double nx = ox + dx, ny = oy + dy;
                    editShapes(app, n->name, [si, t0, nx, ny, frame, ak](json& sh) {
                        if (si >= (int)sh.size()) return;
                        json& s = sh[si];
                        s["transform"] = t0;
                        if (!s["transform"].contains("center")) {
                            roto::V2 c = pivotOf(s, frame);
                            s["transform"]["center"] = {std::round(c.x), std::round(c.y)};
                        }
                        setTransformValue(s, "translate", 0, frame, nx, ak);
                        setTransformValue(s, "translate", 1, frame, ny, ak);
                    });
                } else {
                    ImVec2 jackImg = xf.toImage(jack);
                    const double par = nodeAspectUI(app, n, frame), ta = turnAspect(t0, par);
                    double a0 = std::atan2(r.dragStartImg.y - jackImg.y, (r.dragStartImg.x - jackImg.x) * ta);
                    double a1 = std::atan2(mouseImg.y - jackImg.y, (mouseImg.x - jackImg.x) * ta);
                    double rot0 = t0.contains("rotate") ? params::evalScalar(t0["rotate"], frame, 0) : 0;
                    double rot = rot0 + (a1 - a0) * 180.0 / M_PI;
                    editShapes(app, n->name, [si, t0, rot, frame, ak, par](json& sh) {
                        if (si >= (int)sh.size()) return;
                        json& s = sh[si];
                        s["transform"] = t0;
                        if (!s["transform"].contains("center")) {
                            roto::V2 c = pivotOf(s, frame);
                            s["transform"]["center"] = {std::round(c.x), std::round(c.y)};
                        }
                        setTransformValue(s, "rotate", -1, frame, rot, ak, par);
                    });
                }
                break;
            }
            case Drag::Points:
            case Drag::TanL:
            case Drag::TanR:
            case Drag::FeatherTanL:
            case Drag::FeatherTanR:
            case Drag::Feather:
            case Drag::PointFeather: {
                if (!movedEnough && !r.dragChanged) break;
                if (r.dragChanged && !mouseMoved) break;  // nothing new
                if (!r.dragChanged) app.checkpoint();
                r.dragChanged = true;
                auto groups = selByShape(r);
                std::map<int, Pts> result;
                std::map<int, json> strokes;
                if (r.drag == Drag::Points) {
                    for (auto& [si, idx] : groups) {
                        // the image-space move carried back into the item's own space (point by point:
                        // a corner-pinned layer moves different parts of the item by different amounts)
                        const Disp& d = ds[si];
                        auto moved = [&](double x, double y) {
                            roto::V2 w = d.M.apply(x, y);
                            roto::V2 o = d.Minv.apply(w.x + dx, w.y + dy);
                            return roto::V2{o.x - x, o.y - y};
                        };
                        if (r.origStroke.count(si)) {
                            json pts = r.origStroke[si];
                            for (int pi : idx)
                                if (pi < (int)pts.size()) {
                                    roto::V2 dl2 = moved(pts[pi][0].get<double>(), pts[pi][1].get<double>());
                                    pts[pi][0] = std::round((pts[pi][0].get<double>() + dl2.x) * 100) / 100;
                                    pts[pi][1] = std::round((pts[pi][1].get<double>() + dl2.y) * 100) / 100;
                                }
                            strokes[si] = pts;
                            continue;
                        }
                        if (!r.orig.count(si)) continue;
                        Pts pts = r.orig[si];
                        for (int pi : idx)
                            if (pi < (int)pts.size()) {
                                roto::V2 dl2 = moved(pts[pi].x, pts[pi].y);
                                pts[pi].x += dl2.x;
                                pts[pi].y += dl2.y;
                                if (!r.featherLink && (pts[pi].fx != 0 || pts[pi].fy != 0)) {  // the feather point stays put
                                    pts[pi].fx -= dl2.x;
                                    pts[pi].fy -= dl2.y;
                                }
                            }
                        result[si] = pts;
                    }
                } else if (r.orig.count(r.tanShape) && r.tanPoint < (int)r.orig[r.tanShape].size()) {
                    const Disp& d = ds[r.tanShape];
                    Pts pts = r.orig[r.tanShape];
                    Pt& p = pts[r.tanPoint];
                    roto::V2 m = d.Minv.apply(mouseImg.x, mouseImg.y);  // mouse in the item's own space
                    if (r.drag == Drag::PointFeather) {
                        // by how far the mouse has moved since the press (no jump on the first move)
                        roto::V2 m0 = d.Minv.apply(r.dragStartImg.x, r.dragStartImg.y);
                        p.fx += m.x - m0.x;
                        p.fy += m.y - m0.y;
                    } else if (r.drag == Drag::Feather) {
                        // Relative to where the curve passes (the point itself for Beziers).
                        Pts bez = roto::toBezier(items[r.tanShape], pts);
                        p.fx = m.x - bez[r.tanPoint].x;
                        p.fy = m.y - bez[r.tanPoint].y;
                    }
                    if (r.drag == Drag::Feather || r.drag == Drag::PointFeather) {
                        // Every other selected point's feather moves out (or in) by as much as this one did,
                        // each along its own outward direction, so a whole selection feathers evenly.
                        // Open curves have no outside: their feathers move by the same offset instead.
                        const Pt& o = r.orig[r.tanShape][r.tanPoint];
                        const double ddx = p.fx - o.fx, ddy = p.fy - o.fy;
                        const bool closedHere = items[r.tanShape].value("closed", true);
                        const roto::V2 n0 = roto::outwardNormal(r.orig[r.tanShape], r.tanPoint);
                        const double amount = ddx * n0.x + ddy * n0.y;  // how far it went outwards
                        for (auto& [si, idx] : selByShape(r)) {
                            if (!r.orig.count(si)) continue;
                            Pts q = si == r.tanShape ? pts : r.orig[si];
                            const bool closed = items[si].value("closed", true);
                            for (int pi : idx) {
                                if ((si == r.tanShape && pi == r.tanPoint) || pi >= (int)q.size()) continue;
                                const Pt& oq = r.orig[si][pi];
                                if (closed && closedHere) {
                                    const roto::V2 nn = roto::outwardNormal(r.orig[si], pi);
                                    q[pi].fx = oq.fx + nn.x * amount;
                                    q[pi].fy = oq.fy + nn.y * amount;
                                } else {
                                    q[pi].fx = oq.fx + ddx;
                                    q[pi].fy = oq.fy + ddy;
                                }
                            }
                            if (si == r.tanShape) pts = q;
                            else result[si] = q;
                        }
                    } else if (r.drag == Drag::FeatherTanL || r.drag == Drag::FeatherTanR) {
                        // The feather point's own tangent: from the feather point to the mouse, kept as an
                        // offset from the point's tangent (so the feather still follows the point's
                        // tangents as they change). Smooth unless Ctrl breaks it: the other side turns to
                        // stay opposite, keeping its length.
                        const bool left = r.drag == Drag::FeatherTanL;
                        const double hx = m.x - (p.x + p.fx), hy = m.y - (p.y + p.fy);
                        (left ? p.flx : p.frx) = hx - (left ? p.lx : p.rx);
                        (left ? p.fly : p.fry) = hy - (left ? p.ly : p.ry);
                        if (!io.KeyCtrl) {
                            const double ox = left ? p.rx + p.frx : p.lx + p.flx, oy = left ? p.ry + p.fry : p.ly + p.fly;
                            double ol = std::hypot(ox, oy);
                            const double hl = std::hypot(hx, hy);
                            if (hl > 1e-9) {
                                if (ol < 1e-9) ol = hl;
                                const double nx = -hx / hl * ol, ny = -hy / hl * ol;
                                (left ? p.frx : p.flx) = nx - (left ? p.rx : p.lx);
                                (left ? p.fry : p.fly) = ny - (left ? p.ry : p.ly);
                            }
                        }
                    } else {
                        double hx = m.x - p.x, hy = m.y - p.y;
                        bool left = r.drag == Drag::TanL;
                        (left ? p.lx : p.rx) = hx;
                        (left ? p.ly : p.ry) = hy;
                        if (!io.KeyCtrl) {  // smooth: the other handle stays opposite, keeping its length
                            double& ox = left ? p.rx : p.lx;
                            double& oy = left ? p.ry : p.ly;
                            double ol = std::hypot(ox, oy), hl = std::hypot(hx, hy);
                            if (hl > 1e-9) {
                                if (ol < 1e-9) ol = hl;
                                ox = -hx / hl * ol;
                                oy = -hy / hl * ol;
                            }
                        }
                    }
                    result[r.tanShape] = pts;
                }
                bool ak = r.autokey;
                editShapes(app, n->name, [result, strokes, frame, ak](json& sh) {
                    for (auto& [si, pts] : result)
                        if (si < (int)sh.size()) roto::setPointsAt(sh[si], frame, pts, ak);
                    for (auto& [si, pts] : strokes)
                        if (si < (int)sh.size()) sh[si]["points"] = pts;
                });
                break;
            }
            case Drag::LineWidth:
            case Drag::LineFeather: {  // an open spline's width / feather at one point: the distance from it along the normal
                const int si = r.lineShape, pi = r.linePoint;
                if (si < 0 || si >= (int)ds.size() || !r.orig.count(si) || pi >= (int)r.orig[si].size() || pi >= (int)ds[si].nrm.size()) break;
                if (!movedEnough && !r.dragChanged) break;
                if (r.dragChanged && !mouseMoved) break;
                if (!r.dragChanged) app.checkpoint();
                r.dragChanged = true;
                const Disp& d = ds[si];
                const ImVec2 nn = d.nrm[pi];
                const ImVec2 ci = xf.toImage(d.ctrlS[pi]), c = d.flat.toScreen(ci.x, ci.y), m = d.flat.toScreen(mouseImg.x, mouseImg.y);
                const double along = ((m.x - c.x) * nn.x + (m.y - c.y) * nn.y) / std::max(1e-6f, d.flat.zoom);  // image px
                Pts pts = r.orig[si];
                if (r.drag == Drag::LineWidth) {
                    const double half = std::max(0.25, -along);  // (green is on the other side)
                    pts[pi].dw = std::round((2 * half - d.lineW) * 100) / 100;
                } else {
                    const double half = std::max(0.25, (d.lineW + pts[pi].dw) * 0.5);
                    pts[pi].df = std::round((std::max(0.0, along - half) - d.lineF) * 100) / 100;
                }
                const bool ak = r.autokey;
                editShapes(app, n->name, [si, pts, frame, ak](json& sh) {
                    if (si < (int)sh.size()) roto::setPointsAt(sh[si], frame, pts, ak);
                });
                break;
            }
            case Drag::FeatherPts: {  // Select Feather Points: the selected feather points move
                if (!movedEnough && !r.dragChanged) break;
                if (r.dragChanged && !mouseMoved) break;
                if (!r.dragChanged) app.checkpoint();
                r.dragChanged = true;
                std::map<int, Pts> result;
                for (auto& [si, pi] : r.fsel) {
                    if (!r.orig.count(si) || si >= (int)ds.size()) continue;
                    if (!result.count(si)) result[si] = r.orig[si];
                    Pts& pts = result[si];
                    if (pi >= (int)pts.size()) continue;
                    const Disp& d = ds[si];
                    const roto::V2 a0 = d.Minv.apply(r.dragStartImg.x, r.dragStartImg.y), a1 = d.Minv.apply(mouseImg.x, mouseImg.y);
                    pts[pi].fx = r.orig[si][pi].fx + (a1.x - a0.x);
                    pts[pi].fy = r.orig[si][pi].fy + (a1.y - a0.y);
                }
                const bool ak = r.autokey;
                editShapes(app, n->name, [result, frame, ak](json& sh) {
                    for (auto& [si, pts] : result)
                        if (si < (int)sh.size()) roto::setPointsAt(sh[si], frame, pts, ak);
                });
                break;
            }
            default:
                break;
        }
    }

    // ---- release
    if (r.drag != Drag::None && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        if (r.drag == Drag::Box) {
            auto [a, b] = boxCorners(r.dragStartImg, mouseImg);
            const float size = xf.sizeAt((a.x + b.x) / 2, (a.y + b.y) / 2);
            if (std::fabs(b.x - a.x) * size > 3 && std::fabs(b.y - a.y) * size > 3) {
                bool ell = r.tool == Tool::Ellipse;
                const double rx1 = std::min(a.x, b.x), ry1 = std::min(a.y, b.y), rx2 = std::max(a.x, b.x), ry2 = std::max(a.y, b.y);
                Pts pts = ell ? roto::ellipse((a.x + b.x) / 2, (a.y + b.y) / 2, std::fabs(b.x - a.x) / 2, std::fabs(b.y - a.y) / 2)
                          : r.tool == Tool::Rectangle ? rectangleSmooth(rx1, ry1, rx2, ry2)  // (corners that can be smoothed)
                                                      : roto::rectangle(rx1, ry1, rx2, ry2);
                std::string name = uniqueName(items, ell ? "Ellipse" : "Rectangle");
                int index = (int)items.size();
                bool ak = r.autokey;
                double cx = std::round((a.x + b.x) / 2), cy = std::round((a.y + b.y) / 2);
                app.checkpoint();
                json base = {{"name", name}, {"kind", ell ? "ellipse" : "rectangle"}, {"closed", true}, {"transform", {{"center", {cx, cy}}}}};
                newShapeSettings(base, r, frame);
                editShapes(app, n->name, [pts, base, frame, ak](json& sh) {
                    json s = base;
                    roto::setPointsAt(s, frame, pts, ak);
                    sh.push_back(s);
                });
                r.sel.clear();
                for (int i = 0; i < (int)pts.size(); ++i) r.sel.insert({index, i});
                r.curShape = index;
                r.tool = Tool::Select;  // back to selecting once the shape is made
            }
        } else if (r.drag == Drag::Freehand) {
            commitFreehand(app, ui, n, xf);
        } else if (r.drag == Drag::Marquee) {
            ImVec2 a(std::min(r.dragStartScreen.x, mouse.x), std::min(r.dragStartScreen.y, mouse.y));
            ImVec2 b(std::max(r.dragStartScreen.x, mouse.x), std::max(r.dragStartScreen.y, mouse.y));
            for (int si = 0; si < (int)ds.size(); ++si) {
                if (ds[si].stroke || !ds[si].alive || ds[si].locked) continue;
                bool any = false;
                for (int pi = 0; pi < (int)ds[si].ctrlS.size(); ++pi) {
                    ImVec2 c = r.tool == Tool::SelectFeather ? featherHandle(ds[si], pi) : ds[si].ctrlS[pi];
                    if (c.x >= a.x && c.x <= b.x && c.y >= a.y && c.y <= b.y) {
                        any = true;
                        if (r.tool == Tool::SelectFeather) r.fsel.insert({si, pi});
                        else r.sel.insert({si, pi});
                        r.curShape = si;
                    }
                }
                if (any && r.tool == Tool::SelectSplines)  // whole shapes
                    for (int pi = 0; pi < (int)ds[si].ctrlS.size(); ++pi) r.sel.insert({si, pi});
            }
        } else if (r.drag == Drag::Paint && !r.strokePts.empty()) {
            json s = newStrokeJson(r, items, frame);
            r.pendingStrokes.push_back({s, ImGui::GetTime(), 0});  // (shown until the render has it)
            app.editsPreviewed = true;
            if (r.pendingStrokes.size() > 64) r.pendingStrokes.erase(r.pendingStrokes.begin());
            // tracked paint: into the layer that follows the track, in its space (so it moves with it)
            json newLayer;
            Node* tracker = r.paintTrack.empty() ? nullptr : app.node(r.paintTrack);
            if (!r.paintTrack.empty() && (!tracker || (tracker->type != "Tracker" && tracker->type != "PlanarTracker"))) {
                app.message("tracked paint: " + r.paintTrack + " isn't a Tracker any more - painting untracked");
                r.paintTrack.clear();
                tracker = nullptr;
            }
            if (tracker) {
                const std::string lname = "track_" + tracker->name;
                const json* layer = nullptr;
                for (auto& it : items)
                    if (roto::isLayer(it) && it.value("name", std::string()) == lname) layer = &it;
                std::string why;
                if (!layer) {
                    newLayer = followLayer(app, tracker, std::round(frame), why);
                    if (newLayer.is_null()) app.message("tracked paint: " + why + " - painting untracked");
                }
                if (layer || !newLayer.is_null()) {
                    json all = items;
                    if (!newLayer.is_null()) all.push_back(newLayer);
                    const json& L = layer ? *layer : newLayer;
                    const roto::Xf inv = roto::worldTransformAt(all, L, frame).inverse();
                    for (auto& q : s["points"]) {
                        const roto::V2 v = inv.apply(q[0].get<double>(), q[1].get<double>());
                        q[0] = std::round(v.x * 100) / 100, q[1] = std::round(v.y * 100) / 100;
                    }
                    s["parent"] = lname;
                }
            }
            app.checkpoint();
            editShapes(app, n->name, [s, newLayer](json& sh) {
                if (!newLayer.is_null()) sh.push_back(newLayer);
                sh.push_back(s);
            });
            if (!newLayer.is_null()) app.message("tracked paint: new layer " + newLayer["name"].get<std::string>() + " follows " + r.paintTrack);
            r.strokePts.clear();
        }
        r.drag = Drag::None;
        r.orig.clear();
        r.origStroke.clear();
    }

    if (ImGui::BeginPopup("##rotoShapeMenu")) {
        const int si = ctxShape >= 0 && ctxShape < (int)items.size() && !roto::isStroke(items[ctxShape]) ? ctxShape : -1;
        auto setField = [&](int i, const char* key, json v) {
            app.checkpoint();
            const std::string k = key;
            editShapes(app, n->name, [i, k, v](json& sh) {
                if (i < (int)sh.size()) sh[i][k] = v;
            });
        };
        if (si >= 0) {
            const json& s = items[si];
            ImGui::TextDisabled("%s", s.value("name", std::string()).c_str());
            ImGui::Separator();
            if (ImGui::MenuItem("Select all its points")) {
                r.sel.clear();
                for (int pi = 0; pi < (int)ds[si].ctrlS.size(); ++pi) r.sel.insert({si, pi});
                r.curShape = si;
            }
            if (ImGui::MenuItem("Copy points", "Ctrl+C")) copyPoints(app, ui, n);
            const std::string why = pasteProblem(items, si, frame);
            if (ImGui::MenuItem("Paste points", "Ctrl+V", false, why.empty())) {
                r.curShape = si;
                pastePoints(app, ui, n);
            }
            if (!why.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", why.c_str());
            else if (gPointClip.set && ImGui::IsItemHovered())
                ImGui::SetTooltip("The points copied from %s at frame %g, keyed here at frame %g", gPointClip.shape.c_str(), gPointClip.frame, frame);
            ImGui::Separator();
            const bool keyed = roto::hasKeyAt(s, frame);
            if (ImGui::MenuItem("Set key", nullptr, false, !keyed)) {
                app.checkpoint();
                editShapes(app, n->name, [si, frame](json& sh) {
                    if (si < (int)sh.size()) roto::setKey(sh[si], frame);
                });
            }
            if (ImGui::MenuItem("Delete key", nullptr, false, keyed)) {
                app.checkpoint();
                editShapes(app, n->name, [si, frame](json& sh) {
                    if (si < (int)sh.size()) roto::deleteKey(sh[si], frame);
                });
            }
            ImGui::Separator();
            const std::string kind = s.value("kind", std::string());
            if (kind != "bspline") {
                if (ImGui::MenuItem("Smooth points", keymap::label("roto.smooth")))
                    editSelectedPoints(app, ui, n, [](Pts& pts, const json& sh, const std::vector<int>& idx) {
                        for (int i : idx)
                            if (i < (int)pts.size()) {
                                if (sh.value("kind", std::string()) == "xspline") pts[i].s = -1;
                                else roto::smoothPoint(pts, sh.value("closed", true), i);
                            }
                    });
                if (ImGui::MenuItem("Cusp points", keymap::label("roto.cusp")))
                    editSelectedPoints(app, ui, n, [](Pts& pts, const json& sh, const std::vector<int>& idx) {
                        for (int i : idx)
                            if (i < (int)pts.size()) {
                                if (sh.value("kind", std::string()) == "xspline") pts[i].s = 0;
                                else roto::cuspPoint(pts, i);
                            }
                    });
            }
            const bool closed = s.value("closed", true);
            if (ImGui::MenuItem(closed ? "Open the curve" : "Close the curve")) {
                const double w = r.newWidth;
                app.checkpoint();
                editShapes(app, n->name, [si, closed, w](json& sh) {
                    if (si >= (int)sh.size()) return;
                    sh[si]["closed"] = !closed;
                    if (closed && !sh[si].contains("width")) sh[si]["width"] = w;  // opened: a line this wide
                });
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Visible", nullptr, s.value("visible", true))) setField(si, "visible", !s.value("visible", true));
            if (ImGui::MenuItem("Invert", nullptr, s.value("invert", false))) setField(si, "invert", !s.value("invert", false));
            if (ImGui::MenuItem("Lock", nullptr, false)) {
                setField(si, "locked", true);
                r.sel.clear();
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Duplicate")) {
                std::string base = s.value("name", std::string("Shape"));
                while (!base.empty() && std::isdigit((unsigned char)base.back())) base.pop_back();
                const std::string nm = uniqueName(items, base.empty() ? "Shape" : base);
                app.checkpoint();
                editShapes(app, n->name, [si, nm](json& sh) {
                    if (si >= (int)sh.size()) return;
                    json c = sh[si];
                    c["name"] = nm;
                    sh.insert(sh.begin() + si + 1, c);
                });
                r.sel.clear();
                for (int pi = 0; pi < (int)ds[si].ctrlS.size(); ++pi) r.sel.insert({si + 1, pi});
                r.curShape = si + 1;
            }
            if (ImGui::MenuItem("Delete selected points", "Delete")) deleteSelected(app, ui, n);
            if (ImGui::MenuItem("Delete shape")) {
                app.checkpoint();
                editShapes(app, n->name, [si](json& sh) {
                    if (si < (int)sh.size()) sh.erase(sh.begin() + si);
                });
                r.sel.clear();
                r.curShape = -1;
            }
        } else {
            ImGui::TextDisabled("%s", n->name.c_str());
            ImGui::Separator();
            if (ImGui::MenuItem("Select all points", "Ctrl+A")) {
                r.sel.clear();
                for (int i = 0; i < (int)ds.size(); ++i)
                    if (!ds[i].stroke && ds[i].alive && !ds[i].locked)
                        for (int pi = 0; pi < (int)ds[i].ctrlS.size(); ++pi) r.sel.insert({i, pi});
            }
            if (ImGui::MenuItem("Deselect", "Esc", false, !r.sel.empty())) r.sel.clear();
            if (ImGui::MenuItem("Paste points", "Ctrl+V", false, pasteProblem(items, clipShape(r, items), frame).empty())) pastePoints(app, ui, n);
            bool anyLocked = false;
            for (auto& it : items) anyLocked |= it.value("locked", false);
            if (ImGui::MenuItem("Unlock all", nullptr, false, anyLocked)) {
                app.checkpoint();
                editShapes(app, n->name, [](json& sh) {
                    for (auto& it : sh) it.erase("locked");
                });
            }
        }
        ImGui::Separator();
        bool always = app.rotoShowPoints == 1;
        if (ImGui::MenuItem("Points always visible", nullptr, always)) {
            app.rotoShowPoints = always ? 0 : 1;
            app.saveSettings();
        }
        ImGui::MenuItem("Label points", nullptr, &r.labelPoints);
        ImGui::EndPopup();
    }
}

bool rotoHotkeys(App& app, UiState& ui) {
    Node* n = activeRoto(app);
    if (!n) return false;
    RotoState& r = ui.roto;
    ImGuiIO& io = ImGui::GetIO();
    auto pressed = [&](ImGuiKey k, bool ctrl = false, bool shift = false) {
        return io.KeyCtrl == ctrl && io.KeyShift == shift && !io.KeyAlt && ImGui::IsKeyPressed(k, false);
    };
    auto cycle = [&](int g) {  // Q / V: the group's tools in turn (from its last one when another group is active)
        std::vector<Tool> tl;
        for (auto& ti : groupTools(g))
            if (toolAvailable(n, ti.t)) tl.push_back(ti.t);
        if (tl.empty()) return;
        if (groupOf(r.tool) != g) return setTool(app, ui, n, toolAvailable(n, r.lastOf[g]) ? r.lastOf[g] : tl[0]);
        for (size_t i = 0; i < tl.size(); ++i)
            if (tl[i] == r.tool) return setTool(app, ui, n, tl[(i + 1) % tl.size()]);
        setTool(app, ui, n, tl[0]);
    };
    if (keymap::act("roto.draw_tools")) {
        cycle(2);
        return true;
    }
    // (Q isn't a roto key: in the 2D viewer it always turns the overlays on and off)
    if (paintNode(n)) {
        if (keymap::act("roto.brush")) { setTool(app, ui, n, r.tool == Tool::Brush ? Tool::Eraser : Tool::Brush); return true; }
        if (keymap::act("roto.clone")) { cycle(4); return true; }
        if (keymap::act("roto.blur")) { cycle(5); return true; }
        if (keymap::act("roto.dodge")) { cycle(6); return true; }
    }
    if (r.drawing) {
        if (pressed(ImGuiKey_Enter) || pressed(ImGuiKey_KeypadEnter)) { closeDrawing(app, ui, n); return true; }
        if (pressed(ImGuiKey_Escape)) { r.drawing = false; r.drawPts.clear(); return true; }
        if (pressed(ImGuiKey_Backspace) || pressed(ImGuiKey_Delete)) {
            if (!r.drawPts.empty()) r.drawPts.pop_back();
            if (r.drawPts.empty()) r.drawing = false;
            return true;
        }
    }
    if (keymap::act("roto.select_all")) {
        r.sel.clear();
        const json& sh = itemsOf(n);
        for (int si = 0; si < (int)sh.size(); ++si) {
            if (roto::isStroke(sh[si]) || !roto::alive(sh[si], app.frame)) continue;
            for (int pi = 0; pi < (int)roto::pointsAt(sh[si], app.frame).size(); ++pi) r.sel.insert({si, pi});
        }
        return true;
    }
    // Ctrl+C / Ctrl+V: the current shape's points (the selected ones) copied, and pasted onto the
    // current shape at the current frame (a key at another time, or another shape with as many points)
    if (keymap::act("roto.copy_points") && copyPoints(app, ui, n)) return true;
    if (keymap::act("roto.paste_points") && pastePoints(app, ui, n)) return true;
    if (r.sel.empty()) return false;
    if (pressed(ImGuiKey_Escape)) { r.sel.clear(); return true; }
    if (powerNode(n)) {
        // Alt+S: the selected points onto the nearest edges in the picture
        if (keymap::act("roto.snap_edges")) {
            snapSelectedToEdges(app, ui, n);
            return true;
        }
        if (keymap::act("roto.bspline_points")) {  // Shift+B: selected X-spline points become B-spline points
            editSelectedPoints(app, ui, n, [](Pts& pts, const json& s, const std::vector<int>& idx) {
                if (s.value("kind", std::string()) != "xspline") return;
                for (int i : idx)
                    if (i < (int)pts.size()) pts[i].s = 1;
            });
            return true;
        }
    }
    if (pressed(ImGuiKey_Delete) || pressed(ImGuiKey_Backspace)) { deleteSelected(app, ui, n); return true; }
    const bool smooth = keymap::act("roto.smooth"), cusp = !smooth && keymap::act("roto.cusp");
    if (smooth || cusp) {
        editSelectedPoints(app, ui, n, [cusp](Pts& pts, const json& s, const std::vector<int>& idx) {
            if (s.value("kind", std::string()) == "bspline") return;
            if (s.value("kind", std::string()) == "xspline") {  // an X-spline point's type: a corner / smooth
                for (int i : idx)
                    if (i < (int)pts.size()) pts[i].s = cusp ? 0 : -1;
                return;
            }
            for (int i : idx) {
                if (cusp) roto::cuspPoint(pts, i);
                else roto::smoothPoint(pts, s.value("closed", true), i);
            }
        });
        return true;
    }
    const bool fout = keymap::act("roto.feather_out"), fin = !fout && keymap::act("roto.feather_in");
    if (fout || fin) {
        // Push the feather of the selected points out (E) or in (Shift+E) along the curve's normal.
        double step = (fin ? -6.0 : 6.0) / std::max(0.05f, ui.viewer.zoom);
        editSelectedPoints(app, ui, n, [step](Pts& pts, const json& s, const std::vector<int>& idx) {
            Pts bez = roto::toBezier(s, pts);
            for (int i : idx) {
                if (i >= (int)pts.size()) continue;
                roto::V2 nrm = roto::outwardNormal(bez, i);
                pts[i].fx += nrm.x * step;
                pts[i].fy += nrm.y * step;
            }
        });
        return true;
    }
    return false;
}

// ------------------------------------------------------------------ tool settings row

void drawRotoToolbar(App& app, UiState& ui) {
    Node* n = activeRoto(app);
    if (!n) return;
    RotoState& r = ui.roto;
    const double frame = app.frame;
    const json& items = itemsOf(n);
    ImGui::PushID("rotoBar");
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(2, 4));
    // the bar wraps onto another row when what comes next won't fit (narrow viewers, clone's many settings)
    auto fit = [](float w) {
        if (ImGui::GetContentRegionAvail().x < w) ImGui::NewLine();
    };
    auto toggle = [&](const char* label, bool on, const char* tip) {
        fit(ImGui::CalcTextSize(label).x + ImGui::GetStyle().FramePadding.x * 2 + 4);
        ImGui::PushStyleColor(ImGuiCol_Button, ImGui::ColorConvertU32ToFloat4(on ? theme().segmentOn : theme().segment));
        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::ColorConvertU32ToFloat4(on ? themeAccent() : theme().muted));
        const bool c = ImGui::Button(label);
        ImGui::PopStyleColor(2);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
        ImGui::SameLine();
        return c;
    };
    auto gap = [] {
        ImGui::SameLine(0, 12);
    };
    auto label = [&](const char* t) {
        fit(ImGui::CalcTextSize(t).x + 64);  // (with its field)
        ImGui::AlignTextToFramePadding();
        ImGui::TextDisabled("%s", t);
        ImGui::SameLine(0, 4);
    };
    // the selected items (shapes and strokes), for lock / visible / motion blur / keys
    std::set<int> sel = selItemsOf(r);
    if (sel.empty() && r.curShape >= 0 && r.curShape < (int)items.size()) sel.insert(r.curShape);
    auto allOf = [&](const char* key, bool def) {
        bool all = !sel.empty();
        for (int i : sel) all = all && i < (int)items.size() && items[i].value(key, def);
        return all;
    };
    auto setOnSel = [&](const char* key, bool v) {
        app.checkpoint();
        const std::string k = key;
        editShapes(app, n->name, [sel, k, v](json& sh) {
            for (int i : sel)
                if (i < (int)sh.size()) sh[i][k] = v;
        });
    };

    if (toggle("autokey", r.autokey, "On: editing a shape sets a key at the current frame.\nOff: edits apply to the whole animation."))
        r.autokey = !r.autokey;
    if (toggle(paintNode(n) ? "strokes" : "shapes", ui.viewer.overlays,
               (std::string("Show the strokes and shapes, and the viewer's other overlays (") + keymap::label("viewer.overlays") +
                ").\nOff: the picture alone. Painting still works; picking a select or draw tool turns them back on.").c_str()))
        ui.viewer.overlays = !ui.viewer.overlays;
    gap();
    const bool drawTool = curveTool(r.tool) || boxTool(r.tool) || freehandTool(r.tool);
    const bool power = powerNode(n);
    if (drawTool) {  // what a new shape starts with
        label("new shape");
        ImGui::ColorEdit3("##newcol", r.newColor, ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("colour (rgb output)");
        ImGui::SameLine(0, 2);
        pickToolColor(ui, "##newpick", n->name, "new shape color", r.newColor);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(80.0f * theme().uiScale);
        if (kit::beginComboFlat("##newblend", r.newBlend.c_str())) {
            for (const char* o : blendModes(n))
                if (ImGui::Selectable(o, r.newBlend == o)) r.newBlend = o;
            ImGui::EndCombo();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("blending mode");
        ImGui::SameLine();
        label("opacity");
        ImGui::SetNextItemWidth(46.0f * theme().uiScale);
        ImGui::DragFloat("##newop", &r.newOpacity, 0.01f, 0, 1, "%.2f");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(84.0f * theme().uiScale);
        static const char* lifeKeys[] = {"all", "single", "range", "to", "from"};
        static const char* lifeNames[] = {"all frames", "single frame", "frame range", "start to frame", "frame to end"};
        int li = 0;
        for (int i = 0; i < 5; ++i)
            if (r.newLife == lifeKeys[i]) li = i;
        if (kit::beginComboFlat("##newlife", lifeNames[li])) {
            for (int i = 0; i < 5; ++i)
                if (ImGui::Selectable(lifeNames[i], i == li)) r.newLife = lifeKeys[i];
            ImGui::EndCombo();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("lifetime (from the current frame)");
        ImGui::SameLine();
        if (r.tool == Tool::OpenSpline) {
            label("width");
            ImGui::SetNextItemWidth(46.0f * theme().uiScale);
            ImGui::DragFloat("##newwidth", &r.newWidth, 0.25f, 0.5f, 1000, "%.1f");
            ImGui::SameLine();
        }
        if (r.tool == Tool::XSpline) {
            label("points");
            ImGui::SetNextItemWidth(92.0f * theme().uiScale);
            const char* tn = r.newXType <= -0.99f ? "smooth" : std::fabs(r.newXType) < 0.01f ? "corner" : r.newXType >= 0.99f ? "B-spline" : "custom";
            if (kit::beginComboFlat("##xtype", tn)) {
                for (auto [nm, v] : {std::pair<const char*, float>{"smooth", -1.0f}, {"corner", 0.0f}, {"B-spline", 1.0f}})
                    if (ImGui::Selectable(nm, r.newXType == v)) r.newXType = v;
                ImGui::EndCombo();
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("New points: smooth (the curve passes through them, rounded),\na corner, or B-spline (the curve is pulled towards them)");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(46.0f * theme().uiScale);
            ImGui::DragFloat("##xtypev", &r.newXType, 0.01f, -1, 1, "%.2f");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("-1 smooth, 0 corner, 1 B-spline, or anything between");
            ImGui::SameLine();
        }
        if (freehandTool(r.tool)) {
            label("detail");
            ImGui::SetNextItemWidth(50.0f * theme().uiScale);
            ImGui::SliderFloat("##fhdetail", &r.freehandDetail, 0, 1, "%.2f");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("How closely the shape follows what you drew: more detail, more points");
            ImGui::SameLine();
            if (r.tool == Tool::MagneticFreehand) {
                label("reach");
                ImGui::SetNextItemWidth(46.0f * theme().uiScale);
                ImGui::DragFloat("##magrad", &r.magneticRadius, 0.25f, 1, 200, "%.0f px");
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("How far from your stroke it looks for an edge (image pixels). It follows the picture in the viewer:\n"
                                      "view the plate (or this node over it, output alpha) for the edges you want.");
                ImGui::SameLine();
            }
        }
        gap();
    } else if (reshapeTool(r.tool)) {
        label("radius");
        ImGui::SetNextItemWidth(56.0f * theme().uiScale);
        ImGui::DragFloat("##rsrad", &r.reshapeRadius, 0.5f, 1, 5000, "%.0f px");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("How far the reshape reaches (image pixels). Shift+drag in the viewer sets it");
        ImGui::SameLine();
        ImGui::TextDisabled(selItemsOf(r).empty() ? "(all shapes)" : "(selected shapes)");
        ImGui::SameLine();
        gap();
    } else if (selectTool(r.tool) || pointTool(r.tool)) {  // the selection, and what's shown
        if (toggle("feather link", r.featherLink, "On: moving points takes their feather points along.\nOff: the feather points stay where they are."))
            r.featherLink = !r.featherLink;
        gap();
        ImGui::BeginDisabled(sel.empty());
        const bool locked = allOf("locked", false);
        if (toggle("lock", locked, "Lock the selected shapes: they can't be picked or edited in the viewer")) setOnSel("locked", !locked);
        const bool vis = sel.empty() || allOf("visible", true);
        if (toggle("visible", vis, "Show / hide the selected shapes")) setOnSel("visible", !vis);
        const bool mb = sel.empty() || allOf("motionblur", true);
        if (toggle("motion blur", mb, "The selected shapes take part in motion blur (the node's Motion Blur tab)")) setOnSel("motionblur", !mb);
        gap();
        bool keyed = false;
        for (int i : sel) keyed = keyed || (i < (int)items.size() && roto::hasKeyAt(items[i], frame));
        if (toggle("key +", false, "Set a shape key on the selected shapes at this frame")) {
            app.checkpoint();
            editShapes(app, n->name, [sel, frame](json& sh) {
                for (int i : sel)
                    if (i < (int)sh.size() && !roto::isLayer(sh[i]) && !roto::isStroke(sh[i])) roto::setKey(sh[i], frame);
            });
        }
        ImGui::BeginDisabled(!keyed);
        if (toggle("key -", false, "Delete the selected shapes' keys at this frame")) {
            app.checkpoint();
            editShapes(app, n->name, [sel, frame](json& sh) {
                for (int i : sel)
                    if (i < (int)sh.size()) roto::deleteKey(sh[i], frame);
            });
        }
        ImGui::EndDisabled();
        ImGui::EndDisabled();
        gap();
        if (toggle("labels", r.labelPoints, "Number the points")) r.labelPoints = !r.labelPoints;
        if (toggle("hide curves", r.hideCurves, "Hide the curves (the points stay)")) r.hideCurves = !r.hideCurves;
        if (toggle("hide points", r.hidePoints, "Hide the points")) r.hidePoints = !r.hidePoints;
        if (toggle("hide jack", r.hideJack, "Hide the transform jack")) r.hideJack = !r.hideJack;
        if (toggle("jack on move", !r.hideJackOnMove, "Off: the jack hides while points are being moved")) r.hideJackOnMove = !r.hideJackOnMove;
        gap();
        if (power) {
            ImGui::BeginDisabled(r.sel.empty());
            if (toggle("snap to edges", false, "Move the selected points onto the nearest edges in the picture in the viewer (Alt+S)"))
                snapSelectedToEdges(app, ui, n);
            ImGui::EndDisabled();
            label("reach");
            ImGui::SetNextItemWidth(46.0f * theme().uiScale);
            ImGui::DragFloat("##snaprad", &r.magneticRadius, 0.25f, 1, 200, "%.0f px");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("How far a point looks for an edge (image pixels)");
            ImGui::SameLine();
            // the selected X-spline points' type
            bool anyX = false;
            float xv = 0;
            for (auto& [si, pi] : r.sel)
                if (si < (int)items.size() && items[si].value("kind", std::string()) == "xspline") {
                    const Pts p = roto::pointsAt(items[si], frame);
                    if (pi < (int)p.size()) xv = (float)p[pi].s, anyX = true;
                }
            if (anyX) {
                label("point type");
                ImGui::SetNextItemWidth(60.0f * theme().uiScale);
                if (ImGui::SliderFloat("##selxtype", &xv, -1, 1, "%.2f")) {
                    const double v = xv;
                    const bool ak = r.autokey;
                    auto groups = selByShape(r);
                    if (ImGui::IsItemActivated()) app.checkpoint();
                    editShapes(app, n->name, [groups, frame, ak, v](json& sh) {
                        for (auto& [si, idx] : groups) {
                            if (si >= (int)sh.size() || sh[si].value("kind", std::string()) != "xspline") continue;
                            Pts p = roto::pointsAt(sh[si], frame);
                            for (int i : idx)
                                if (i < (int)p.size()) p[i].s = v;
                            roto::setPointsAt(sh[si], frame, p, ak);
                        }
                    });
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("The selected X-spline points: -1 smooth, 0 corner, 1 B-spline (Z / Shift+Z / Shift+B)");
                ImGui::SameLine();
            }
            gap();
        }
    }
    if (paintTool(r.tool)) {  // the brush: what the next stroke is
        if (r.tool == Tool::Brush) {
            ImGui::ColorEdit4("##bcol", r.brushColor, ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("brush colour");
            ImGui::SameLine(0, 2);
            pickToolColor(ui, "##bpick", n->name, "brush color", r.brushColor);
            ImGui::SameLine();
        }
        label("size");
        ImGui::SetNextItemWidth(50.0f * theme().uiScale);
        ImGui::DragFloat("##bsize", &r.brushSize, 0.5f, 1, 2000, "%.0f");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("brush size (Shift+drag in the viewer)");
        ImGui::SameLine();
        label("hardness");
        ImGui::SetNextItemWidth(42.0f * theme().uiScale);
        ImGui::DragFloat("##bhard", &r.brushHardness, 0.01f, 0, 1, "%.2f");
        ImGui::SameLine();
        label("opacity");
        ImGui::SetNextItemWidth(42.0f * theme().uiScale);
        ImGui::DragFloat("##bop", &r.brushOpacity, 0.01f, 0, 1, "%.2f");
        ImGui::SameLine();
        if (r.tool == Tool::Blur || r.tool == Tool::Sharpen || r.tool == Tool::Smear || r.tool == Tool::Dodge || r.tool == Tool::Burn) {
            label("effect");
            ImGui::SetNextItemWidth(42.0f * theme().uiScale);
            ImGui::DragFloat("##beff", &r.brushEffect, 0.01f, 0, 4, "%.2f");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("how strong: blur size, sharpening, smear, brighter / darker");
            ImGui::SameLine();
            if (r.tool == Tool::Dodge || r.tool == Tool::Burn) {
                ImGui::SetNextItemWidth(96.0f * theme().uiScale);
                if (ImGui::BeginCombo("##brange", r.brushRange.c_str())) {
                    for (const char* m : {"all", "shadows", "midtones", "highlights"})
                        if (ImGui::Selectable(m, r.brushRange == m)) r.brushRange = m;
                    ImGui::EndCombo();
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("the tones it works on: shadows, midtones or highlights (all: every tone alike)");
                ImGui::SameLine();
            }
        }
        gap();
        if (toggle(r.paintSingleFrame ? "this frame" : "all frames", true, "New strokes live on this frame only, or on all of them (click to switch)"))
            r.paintSingleFrame = !r.paintSingleFrame;
        if (toggle("build up", r.brushBuildUp, "Overlapping dabs add up (off: a stroke is as strong as its strongest dab)"))
            r.brushBuildUp = !r.brushBuildUp;
        if (r.tool == Tool::Brush || r.tool == Tool::Blur)
            if (toggle("grain", r.paintGrain, "Put the plate's grain back on what the stroke paints (measured around it),\n"
                                              "so a painted or blurred patch doesn't show as a clean spot"))
                r.paintGrain = !r.paintGrain;
        gap();
        label("track");
        ImGui::SetNextItemWidth((r.paintTrack.empty() ? 52.0f : 96.0f) * theme().uiScale);
        if (kit::beginComboFlat("##ptrack", r.paintTrack.empty() ? "off" : r.paintTrack.c_str())) {
            if (ImGui::Selectable("off", r.paintTrack.empty())) r.paintTrack.clear();
            bool any = false;
            for (auto& node : app.comp->nodes)
                if (node->type == "Tracker" || node->type == "PlanarTracker") {
                    any = true;
                    const std::string lbl = node->name + (node->type == "PlanarTracker" ? "  (planar)" : "");
                    if (ImGui::Selectable(lbl.c_str(), r.paintTrack == node->name)) r.paintTrack = node->name;
                }
            if (!any) ImGui::TextDisabled("no Tracker or PlanarTracker nodes");
            ImGui::EndCombo();
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Tracked paint: new strokes go in a layer that follows this track (a Tracker's match-move,\n"
                              "or a PlanarTracker's plane), so a fix painted once on \"all frames\" stays stuck to the plate.\n"
                              "The layer (track_<tracker>) is made on the first stroke, still on that frame.");
        ImGui::SameLine();
        if (r.tool == Tool::Clone || r.tool == Tool::Reveal) {
            gap();
            std::string& src = r.tool == Tool::Clone ? r.cloneSourceInput : r.revealSourceInput;
            label("from");
            ImGui::SetNextItemWidth(52.0f * theme().uiScale);
            if (kit::beginComboFlat("##csrc", src.c_str())) {
                for (const char* o : {"fg", "bg", "bg1"})
                    if (ImGui::Selectable(o, src == o)) src = o;
                ImGui::EndCombo();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("where it takes pixels from: fg, the painted picture (bg with the strokes under it, as the viewer\n"
                                  "shows it); bg or bg1, that input as it comes in");
            ImGui::SameLine();
            label(r.cloneTimeAbsolute ? "frame" : "frame offset");
            ImGui::SetNextItemWidth(46.0f * theme().uiScale);
            ImGui::DragInt("##ctime", &r.cloneTimeOffset, 0.1f, -100000, 100000, r.cloneTimeAbsolute || r.cloneTimeOffset <= 0 ? "%d" : "+%d");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip(r.cloneTimeAbsolute ? "take the pixels from this frame" : "take the pixels this many frames away (-1: the frame before)");
            ImGui::SameLine();
            if (toggle(r.cloneTimeAbsolute ? "absolute" : "relative", r.cloneTimeAbsolute, "relative: an offset from the current frame; absolute: a fixed frame"))
                r.cloneTimeAbsolute = !r.cloneTimeAbsolute;
            if (r.tool == Tool::Clone) {
                label("rotate");
                ImGui::SetNextItemWidth(44.0f * theme().uiScale);
                ImGui::DragFloat("##crot", &r.cloneRotate, 0.5f, -360, 360, "%.0f");
                ImGui::SameLine();
                label("scale");
                ImGui::SetNextItemWidth(40.0f * theme().uiScale);
                ImGui::DragFloat("##cscale", &r.cloneScale, 0.005f, 0.05f, 20, "%.2f");
                ImGui::SameLine();
                if (toggle("reset source", false, "Ctrl+click in the viewer sets the source again")) r.cloneSourceSet = r.cloneOffsetSet = false;
                if (toggle("align", r.cloneAlignFlow,
                           "Cloning from another frame: line its picture up with this one along the motion (optical flow),\n"
                           "so a patch from a moving plate fits. Only with a frame offset (or an absolute frame)."))
                    r.cloneAlignFlow = !r.cloneAlignFlow;
            }
        }
    }
    if (!paintTool(r.tool)) {
        if (power) {
            if (toggle("colours", r.shapeColors, "Each shape's outline in its own colour (set it in the Shape tab)")) r.shapeColors = !r.shapeColors;
            if (toggle("fill", r.fillShapes, "Fill the shapes lightly in their colours, to see what each one covers")) r.fillShapes = !r.fillShapes;
            if (toggle("fade", r.fadeOutline, "Fade each outline with its shape's opacity")) r.fadeOutline = !r.fadeOutline;
            gap();
        }
        if (toggle("keys: sel", r.timelineSelOnly, "The timeline marks only the selected shapes' keys (none selected: everything open)"))
            r.timelineSelOnly = !r.timelineSelOnly;
        if (toggle("onion", r.onion, "Onion skin: the shapes a few frames back (red) and ahead (green)")) r.onion = !r.onion;
        if (r.onion) {
            ImGui::SetNextItemWidth(42.0f * theme().uiScale);
            ImGui::DragFloat("##onion", &r.onionAmount, 0.01f, 0.05f, 1, "%.2f");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("onion skin strength");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(36.0f * theme().uiScale);
            ImGui::DragInt("##onionf", &r.onionFrames, 0.1f, 1, 50, "-%d");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("frames back");
            ImGui::SameLine(0, 2);
            ImGui::SetNextItemWidth(36.0f * theme().uiScale);
            ImGui::DragInt("##oniona", &r.onionAfter, 0.1f, -1, 50, r.onionAfter < 0 ? "+=" : "+%d");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("frames ahead (+=: as many as back)");
            ImGui::SameLine(0, 2);
            ImGui::SetNextItemWidth(36.0f * theme().uiScale);
            ImGui::DragInt("##onions", &r.onionStep, 0.05f, 1, 25, "x%d");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("every Nth frame (x2: every other frame)");
            ImGui::SameLine();
        }
        gap();
        ImGui::SetNextItemWidth(104.0f * theme().uiScale);
        static const char* showNames[] = {"points: selected", "points: always"};
        const int shown = std::clamp(app.rotoShowPoints, 0, 1);
        if (kit::beginComboFlat("##showpts", showNames[shown])) {
            for (int i = 0; i < 2; ++i)
                if (ImGui::Selectable(showNames[i], shown == i)) {
                    app.rotoShowPoints = i;
                    app.saveSettings();
                }
            ImGui::EndCombo();
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Points shown on the shapes:\n"
                              "selected: on the selected shapes, the current one and the one under the mouse\n"
                              "always: on every shape\n(remembered; also in Preferences)");
    }
    ImGui::PopStyleVar();
    ImGui::PopID();
    ImGui::NewLine();
}

// ------------------------------------------------------------------ properties

void drawSplineWarpSwitch(App& app, UiState& ui, Node* n) {
    const bool editB = n->params.flag("edit_b", false);
    ImGui::SeparatorText("curves");
    auto button = [&](const char* label, bool on, const char* tip) {
        if (on) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.85f, 0.55f, 0.2f, 1));
        bool pressed = ImGui::Button(label);
        if (on) ImGui::PopStyleColor();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
        return pressed && !on;
    };
    bool flip = button("edit A (source)", !editB, "Draw and shape the source curves: what gets moved.");
    ImGui::SameLine();
    flip |= button("edit B (destination)", editB, "Shape the destination curves: where the source curves end up. New shapes start with B = A.");
    if (!flip) return;
    // the roto tools always edit "points": swap the two curves of every shape, and the flag
    const std::string name = n->name;
    app.checkpoint();
    app.edit([name](Comp& c) {
        Node* x = c.find(name);
        if (!x) return;
        json& sh = x->params.data["shapes"];
        if (sh.is_array())
            for (auto& s : sh) {
                if (!s.is_object() || roto::isLayer(s) || roto::isStroke(s)) continue;
                if (!s.contains("points_b")) {  // B was still the same as A
                    if (s.contains("points")) s["points_b"] = s["points"];
                    if (s.contains("anim")) s["anim_b"] = s["anim"];
                }
                std::swap(s["points"], s["points_b"]);
                json a = s.contains("anim") ? s["anim"] : json(), b = s.contains("anim_b") ? s["anim_b"] : json();
                if (b.is_null()) s.erase("anim");
                else s["anim"] = b;
                if (a.is_null()) s.erase("anim_b");
                else s["anim_b"] = a;
            }
        x->params.data["edit_b"] = !x->params.flag("edit_b", false);
    });
    ui.roto.sel.clear();
}

// The curves list (the classic roto curves table): Root, then each item under its layer, topmost
// first. Columns: visible, locked, invert, colour, blend, motion blur, life. Click to select,
// double-click to rename, drag to reorder or into a layer, right-click for more.
static void rotoCurvesTable(App& app, UiState& ui, Node* n) {
    RotoState& r = ui.roto;
    const json& items = itemsOf(n);
    const std::string name = n->name;
    const double frame = app.frame;
    const bool paint = paintNode(n);
    const bool rgb = n->params.str("output", paint ? "rgba" : "alpha") != "alpha";
    static int renaming = -1;
    static char renameBuf[128];
    auto setItem = [&](int i, const std::string& key, json v) {
        app.checkpoint();
        editShapes(app, name, [i, key, v](json& sh) {
            if (i < 0 || i >= (int)sh.size()) return;
            if (v.is_null()) sh[i].erase(key);  // (no parent: out of any layer)
            else sh[i][key] = v;
        });
    };
    // add an item to the selection (its points; a layer: listSel)
    auto addSel = [&](int i) {
        if (i < 0 || i >= (int)items.size()) return;
        const json& s = items[i];
        if (roto::isLayer(s)) r.listSel.insert(i);
        int count = roto::isLayer(s) ? 0 : roto::isStroke(s) ? (int)s.value("points", json::array()).size() : (int)roto::pointsAt(s, frame).size();
        for (int pi = 0; pi < count; ++pi) r.sel.insert({i, pi});
    };
    auto select = [&](int i) {
        r.curShape = i;
        r.sel.clear();
        r.fsel.clear();
        r.listSel.clear();
        r.listAnchor = i;
        addSel(i);
    };
    for (auto it = r.listSel.begin(); it != r.listSel.end();)  // (gone, or no longer a layer)
        it = *it < (int)items.size() && roto::isLayer(items[*it]) ? std::next(it) : r.listSel.erase(it);
    std::set<int> picked = selItemsOf(r);
    picked.insert(r.listSel.begin(), r.listSel.end());
    if (r.curShape >= 0 && r.curShape < (int)items.size()) picked.insert(r.curShape);
    // a click on a selected row's toggle (vis, lock...) sets every selected row the same way
    auto setPicked = [&](int i, const std::string& key, json v) {
        if (!picked.count(i) || picked.size() < 2) return setItem(i, key, v);
        app.checkpoint();
        const std::set<int> all = picked;
        const bool lay = roto::isLayer(items[i]), str = roto::isStroke(items[i]);
        const bool any = key == "visible" || key == "locked";  // (on every kind; the rest: the clicked row's kind)
        std::set<int> to;
        for (int j : all)
            if (j < (int)items.size() && (any || (roto::isLayer(items[j]) == lay && roto::isStroke(items[j]) == str))) to.insert(j);
        editShapes(app, name, [to, key, v](json& sh) {
            for (int j : to)
                if (j < (int)sh.size()) sh[j][key] = v;
        });
    };
    // display order: each parent's children topmost first, a layer's contents under it
    std::vector<std::pair<int, int>> rows;  // (item, depth)
    std::set<std::string> layerNames;
    for (auto& it : items)
        if (roto::isLayer(it)) layerNames.insert(it.value("name", std::string()));
    std::function<void(const std::string&, int)> walk = [&](const std::string& parent, int depth) {
        if (depth > 32) return;
        for (int i = (int)items.size() - 1; i >= 0; --i) {
            std::string p = items[i].value("parent", std::string());
            if (!layerNames.count(p)) p.clear();
            if (p != parent) continue;
            rows.push_back({i, depth});
            if (roto::isLayer(items[i]) && !r.folded.count(name + "/" + items[i].value("name", std::string())))
                walk(items[i].value("name", std::string()), depth + 1);
        }
    };
    walk("", 1);
    // Power Roto's search: names containing the text; /l layers, /s shapes, /k keyed, /h hidden, /x locked
    if (!r.listFilter.empty()) {
        std::string f = r.listFilter, flag;
        if (f.size() >= 2 && f[0] == '/') {
            flag = f.substr(1, 1);
            f = f.size() > 2 ? f.substr(2) : std::string();
            while (!f.empty() && f[0] == ' ') f.erase(0, 1);
        }
        auto lower = [](std::string v) {
            for (auto& ch : v) ch = (char)std::tolower((unsigned char)ch);
            return v;
        };
        const std::string lf = lower(f);
        rows.erase(std::remove_if(rows.begin(), rows.end(), [&](const std::pair<int, int>& rw) {
                       const json& it = items[rw.first];
                       if (!lf.empty() && lower(it.value("name", std::string())).find(lf) == std::string::npos) return true;
                       if (flag == "l") return !roto::isLayer(it);
                       if (flag == "s") return roto::isLayer(it) || roto::isStroke(it);
                       if (flag == "k") return roto::keyFrames(it).empty();
                       if (flag == "h") return it.value("visible", true);
                       if (flag == "x") return !it.value("locked", false);
                       return false;
                   }), rows.end());
    }
    // strokes on this frame (cleanup paint: a stroke or two per frame over thousands of frames)
    std::vector<int> onFrame;
    if (paint)
        for (int i = 0; i < (int)items.size(); ++i)
            if (roto::isStroke(items[i]) && roto::alive(items[i], frame) && items[i].contains("life") &&
                items[i]["life"].is_object() && items[i]["life"].value("type", std::string("all")) != "all")
                onFrame.push_back(i);  // (strokes on every frame aren't this frame's)
    if (paint && r.listThisFrame)
        rows.erase(std::remove_if(rows.begin(), rows.end(), [&](const std::pair<int, int>& rw) {
                       return roto::isStroke(items[rw.first]) && !roto::alive(items[rw.first], frame);  // (all-frame strokes stay)
                   }), rows.end());
    // move item `from` onto row item `to`: into it (a layer) or above it, beside it
    auto moveItem = [&](int from, int to, bool into) {
        if (from == to || from < 0 || to < 0) return;
        const json& f = items[from];
        const std::string target = items[to].value("name", std::string());
        if (roto::isLayer(f) && (target == f.value("name", std::string()) || layerInside(items, items[to], f.value("name", std::string())))) return;
        app.checkpoint();
        const std::string newParent = into ? target : items[to].value("parent", std::string());
        editShapes(app, name, [from, to, into, newParent](json& sh) {
            if (from >= (int)sh.size() || to >= (int)sh.size()) return;
            json it = sh[from];
            if (newParent.empty()) it.erase("parent");
            else it["parent"] = newParent;
            sh.erase(sh.begin() + from);
            int t = to > from ? to - 1 : to;
            // above the target in the list = after it in the drawing order; into a layer: just under it
            sh.insert(sh.begin() + (into ? t : t + 1), it);
        });
        r.curShape = -1;
        r.sel.clear();
    };

    ImGui::SeparatorText(paint ? "curves and strokes" : "curves");
    {
        char buf[128];
        std::snprintf(buf, sizeof buf, "%s", r.listFilter.c_str());
        ImGui::SetNextItemWidth(-1);
        if (ImGui::InputTextWithHint("##curvesearch", "search  (/l layers, /s shapes, /k keyed, /h hidden, /x locked)", buf, sizeof buf))
            r.listFilter = buf;
    }
    if (paint) {
        char lbl[64];
        std::snprintf(lbl, sizeof lbl, "this frame only (%zu)##thisframe", onFrame.size());
        kit::checkbox(lbl, &r.listThisFrame);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("List only the strokes painted for this frame (with the shapes, layers and strokes on every frame)");
        ImGui::SameLine();
        ImGui::BeginDisabled(onFrame.empty());
        if (ImGui::SmallButton("select##frame")) {
            r.sel.clear();
            r.fsel.clear();
            for (int i : onFrame)
                for (int pi = 0; pi < (int)items[i].value("points", json::array()).size(); ++pi) r.sel.insert({i, pi});
            r.curShape = onFrame.back();
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("Select every stroke on this frame");
        ImGui::SameLine();
        if (ImGui::SmallButton("delete##frame")) {
            app.checkpoint();
            const std::vector<int> gone = onFrame;
            editShapes(app, name, [gone](json& sh) {
                for (auto it = gone.rbegin(); it != gone.rend(); ++it)
                    if (*it < (int)sh.size()) sh.erase(sh.begin() + *it);
            });
            app.message("deleted " + std::to_string(gone.size()) + " stroke(s) on frame " + std::to_string((int)std::round(frame)));
            r.curShape = -1;
            r.sel.clear();
            r.fsel.clear();
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("Delete every stroke on this frame (undo brings them back)");
        ImGui::EndDisabled();
    }
    if (ImGui::SmallButton("select all##list")) {
        r.sel.clear();
        r.fsel.clear();
        r.listSel.clear();
        for (auto& rw : rows) {  // what the list shows (its search, this frame only), and what's in folded layers
            addSel(rw.first);
            const json& it = items[rw.first];
            if (roto::isLayer(it) && r.folded.count(name + "/" + it.value("name", std::string())))
                for (int j = 0; j < (int)items.size(); ++j)
                    if (layerInside(items, items[j], it.value("name", std::string()))) addSel(j);
        }
        if (!rows.empty()) r.curShape = rows.front().first;
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Select everything in the list. Ctrl+click a row adds or takes it out, Shift+click selects a run;\n"
                          "then the list's toggles and the settings tabs change all of them");
    ImGui::SameLine();
    ImGui::BeginDisabled(picked.empty());
    if (ImGui::SmallButton("select none##list")) select(-1);
    ImGui::EndDisabled();
    if (!picked.empty()) {
        ImGui::SameLine();
        ImGui::TextDisabled("%zu selected", picked.size());
    }
    const float rowH = ImGui::GetFrameHeight();
    const float tableH = std::clamp((float)(rows.size() + 2) * (rowH + 2) + 6, rowH * 4, rowH * 14);
    const ImGuiTableFlags tf = ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_BordersOuter | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
                               ImGuiTableFlags_SizingFixedFit;
    int contextFor = -2;
    if (ImGui::BeginTable("##curves", 8, tf, ImVec2(0, tableH))) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch);
        // SplineWarp / SplineFlow: their curves make no matte, so invert, colour, blend and motion blur do
        // nothing there - not shown (#100)
        const bool matte = n->type != "SplineWarp" && n->type != "SplineFlow";
        for (const char* c : {"vis", "lock", "inv", "col", "blend", "mb", "life"}) {
            const std::string cn = c;
            const bool matteOnly = cn == "inv" || cn == "col" || cn == "blend" || cn == "mb";
            ImGui::TableSetupColumn(c, ImGuiTableColumnFlags_WidthFixed | (matteOnly && !matte ? ImGuiTableColumnFlags_Disabled : 0),
                                    cn == "blend" || cn == "life" ? 52.0f : 30.0f);
        }
        ImGui::TableHeadersRow();
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImU32 ic = ImGui::GetColorU32(ImGuiCol_Text), dim = ImGui::GetColorU32(ImGuiCol_TextDisabled);
        // a clickable glyph cell
        auto glyphCell = [&](const char* id, bool on, const char* tip, std::function<void(ImVec2, ImU32)> draw) {
            const ImVec2 at = ImGui::GetCursorScreenPos();
            const bool c = ImGui::InvisibleButton(id, ImVec2(ImGui::GetContentRegionAvail().x, rowH));
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
            draw(ImVec2(at.x + ImGui::GetItemRectSize().x * 0.5f, at.y + rowH * 0.5f), on ? ic : dim);
            return c;
        };
        // Root: the node
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        if (ImGui::Selectable("Root##root", r.curShape < 0, ImGuiSelectableFlags_SpanAllColumns)) select(-1);
        ImGuiListClipper clipper;  // only the rows in view (a cleanup RotoPaint can have thousands)
        clipper.Begin((int)rows.size(), rowH + ImGui::GetStyle().CellPadding.y * 2);
        if (renaming >= 0)
            for (int ri = 0; ri < (int)rows.size(); ++ri)
                if (rows[ri].first == renaming) clipper.IncludeItemByIndex(ri);
        while (clipper.Step())
        for (int ri = clipper.DisplayStart; ri < clipper.DisplayEnd; ++ri) {
            const int i = rows[ri].first, depth = rows[ri].second;
            const json& s = items[i];
            const bool layer = roto::isLayer(s), stroke = roto::isStroke(s);
            ImGui::PushID(i);
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::Indent(depth * 12.0f);
            std::string label = s.value("name", std::string("shape"));
            if (stroke) label += "  (" + s.value("tool", std::string("paint")) + ")";
            if (!layer && !roto::alive(s, frame)) label += "  -";
            if (renaming == i) {
                ImGui::SetNextItemWidth(-1);
                if (ImGui::IsWindowAppearing() || !ImGui::IsAnyItemActive()) ImGui::SetKeyboardFocusHere();
                const bool done = ImGui::InputText("##rename", renameBuf, sizeof renameBuf, ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
                if (done || ImGui::IsItemDeactivated()) {
                    const std::string old = s.value("name", std::string()), nm = renameBuf;
                    if (!nm.empty() && nm != old) {
                        app.checkpoint();
                        const bool isLayer = layer;
                        editShapes(app, name, [i, old, nm, isLayer](json& sh) {
                            if (i < (int)sh.size()) sh[i]["name"] = nm;
                            if (isLayer)  // what's in the layer follows it
                                for (auto& it : sh)
                                    if (it.value("parent", std::string()) == old) it["parent"] = nm;
                        });
                    }
                    renaming = -1;
                }
            } else {
                const ImVec2 at = ImGui::GetCursorScreenPos();
                ImGui::SetCursorScreenPos(ImVec2(at.x + 16, at.y));
                ImGui::PushStyleColor(ImGuiCol_Header, ImGui::ColorConvertU32ToFloat4(themeAccent(70)));  // the selected row stands out
                const bool clicked = ImGui::Selectable(label.c_str(), picked.count(i) > 0, ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowOverlap |
                                                                                               ImGuiSelectableFlags_AllowDoubleClick);
                ImGui::PopStyleColor();
                const ImGuiIO& io = ImGui::GetIO();
                if (clicked && io.KeyShift && r.listAnchor >= 0) {  // from the last click to this row
                    int a = -1, b = -1;
                    for (int k = 0; k < (int)rows.size(); ++k) {
                        if (rows[k].first == r.listAnchor) a = k;
                        if (rows[k].first == i) b = k;
                    }
                    if (a < 0) a = b;
                    if (!io.KeyCtrl) {
                        r.sel.clear();
                        r.fsel.clear();
                        r.listSel.clear();
                    }
                    for (int k = std::min(a, b); k <= std::max(a, b); ++k) addSel(rows[k].first);
                    r.curShape = i;
                } else if (clicked && io.KeyCtrl) {  // add or take out this row
                    if (picked.count(i)) {
                        for (auto it = r.sel.begin(); it != r.sel.end();) it = it->first == i ? r.sel.erase(it) : std::next(it);
                        r.listSel.erase(i);
                        if (r.curShape == i) {
                            std::set<int> left = selItemsOf(r);
                            left.insert(r.listSel.begin(), r.listSel.end());
                            r.curShape = left.empty() ? -1 : *left.rbegin();
                        }
                    } else {
                        addSel(i);
                        r.curShape = i;
                    }
                    r.listAnchor = i;
                } else if (clicked) {
                    select(i);
                    if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                        renaming = i;
                        std::snprintf(renameBuf, sizeof renameBuf, "%s", s.value("name", std::string()).c_str());
                    }
                }
                if (ImGui::IsItemClicked(ImGuiMouseButton_Right)) {
                    if (!picked.count(i)) select(i);  // (a right-click in the selection keeps it)
                    contextFor = i;
                }
                // drag to reorder, or onto a layer to put it in
                if (ImGui::BeginDragDropSource()) {
                    ImGui::SetDragDropPayload("ROTO_ITEM", &i, sizeof(int));
                    ImGui::TextUnformatted(label.c_str());
                    ImGui::EndDragDropSource();
                }
                if (ImGui::BeginDragDropTarget()) {
                    if (const ImGuiPayload* pl = ImGui::AcceptDragDropPayload("ROTO_ITEM")) moveItem(*(const int*)pl->Data, i, layer);
                    ImGui::EndDragDropTarget();
                }
                // its kind, as an icon
                const ImVec2 c(at.x + 7, at.y + rowH * 0.5f);
                const std::string kind = s.value("kind", std::string("bezier"));
                const Tool kt = layer ? Tool::Select : stroke ? Tool::Brush : kind == "ellipse" ? Tool::Ellipse : kind == "rectangle" ? Tool::CuspedRectangle
                                : kind == "bspline" ? Tool::BSpline : !s.value("closed", true) ? Tool::OpenSpline : Tool::Bezier;
                if (layer) {  // a folder, with a triangle to fold up what's in it
                    const std::string fk = name + "/" + s.value("name", std::string());
                    const bool fold = r.folded.count(fk) > 0;
                    ImGui::SetCursorScreenPos(ImVec2(at.x - 12, at.y));
                    if (ImGui::InvisibleButton("##fold", ImVec2(12, rowH))) {
                        if (fold) r.folded.erase(fk);
                        else r.folded.insert(fk);
                    }
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip(fold ? "unfold: show what's in the layer" : "fold up what's in the layer");
                    const ImVec2 tc(at.x - 7, at.y + rowH * 0.5f);
                    if (fold) dl->AddTriangleFilled(ImVec2(tc.x - 2.5f, tc.y - 4), ImVec2(tc.x + 3, tc.y), ImVec2(tc.x - 2.5f, tc.y + 4), dim);
                    else dl->AddTriangleFilled(ImVec2(tc.x - 4, tc.y - 2.5f), ImVec2(tc.x + 4, tc.y - 2.5f), ImVec2(tc.x, tc.y + 3), dim);
                    dl->AddRect(ImVec2(c.x - 6, c.y - 3), ImVec2(c.x + 6, c.y + 5), ic, 1.5f);
                    dl->AddRectFilled(ImVec2(c.x - 6, c.y - 5), ImVec2(c.x - 1, c.y - 3), ic);
                } else {
                    toolIcon(dl, kt, c, 5.5f, ic);
                }
            }
            ImGui::Unindent(depth * 12.0f);
            // visible
            ImGui::TableNextColumn();
            const bool vis = s.value("visible", true);
            if (glyphCell("##vis", vis, "visible", [&](ImVec2 c, ImU32 col) {
                    dl->AddEllipse(c, ImVec2(7, 4), col, 0, 0, 1.3f);
                    if (vis) dl->AddCircleFilled(c, 2.2f, col);
                    else dl->AddLine(ImVec2(c.x - 7, c.y + 5), ImVec2(c.x + 7, c.y - 5), col, 1.3f);
                }))
                setPicked(i, "visible", !vis);
            // locked
            ImGui::TableNextColumn();
            const bool lk = s.value("locked", false);
            if (glyphCell("##lock", lk, "locked: can't be picked or edited in the viewer", [&](ImVec2 c, ImU32 col) {
                    dl->AddRectFilled(ImVec2(c.x - 5, c.y - 1), ImVec2(c.x + 5, c.y + 6), col, 1.5f);
                    dl->PathArcTo(ImVec2(c.x, c.y - 1), 3.5f, 3.14159f, lk ? 6.2832f : 5.4f, 8);
                    dl->PathStroke(col, 0, 1.6f);
                }))
                setPicked(i, "locked", !lk);
            // invert
            ImGui::TableNextColumn();
            if (!layer && !stroke) {
                const bool inv = s.value("invert", false);
                if (glyphCell("##inv", inv, "invert", [&](ImVec2 c, ImU32 col) {
                        dl->AddRect(ImVec2(c.x - 6, c.y - 6), ImVec2(c.x + 6, c.y + 6), col, 0, 0, 1.3f);
                        if (inv) dl->AddTriangleFilled(ImVec2(c.x - 6, c.y + 6), ImVec2(c.x + 6, c.y - 6), ImVec2(c.x + 6, c.y + 6), col);
                        else dl->AddLine(ImVec2(c.x - 6, c.y + 6), ImVec2(c.x + 6, c.y - 6), col, 1.3f);
                    }))
                    setPicked(i, "invert", !inv);
            }
            // colour
            ImGui::TableNextColumn();
            if (!layer && (!stroke || s.value("tool", std::string("paint")) == "paint")) {
                float col[4] = {1, 1, 1, 1};
                if (s.contains("color") && s["color"].is_array())
                    for (size_t k = 0; k < 4 && k < s["color"].size(); ++k) col[k] = (float)params::evalScalar(s["color"][k], frame, 1);
                if (ImGui::ColorButton("##colb", ImVec4(col[0], col[1], col[2], 1), ImGuiColorEditFlags_NoTooltip, ImVec2(16, 16)))
                    ImGui::OpenPopup("##colpick");
                if (ImGui::IsItemHovered()) ImGui::SetTooltip(rgb ? "colour" : "colour (shown with an rgb / rgba output)");
                if (ImGui::BeginPopup("##colpick")) {
                    if (ImGui::IsWindowAppearing()) app.checkpoint();
                    std::set<int> to{i};
                    if (picked.count(i))  // the selected shapes / paint strokes too
                        for (int j : picked)
                            if (j < (int)items.size() && !roto::isLayer(items[j]) &&
                                (!roto::isStroke(items[j]) || items[j].value("tool", std::string("paint")) == "paint"))
                                to.insert(j);
                    const bool armed = ui.picker.active;
                    pickItemsColor(app, ui, "##listpick", name, to);
                    if (!armed && ui.picker.active) ImGui::CloseCurrentPopup();  // (open, it would take the viewer's click)
                    ImGui::SameLine();
                    ImGui::TextDisabled("pick from the viewer");
                    if (ImGui::ColorPicker3("##cp", col, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR))
                    {
                        editShapes(app, name, [to, c = std::array<float, 4>{col[0], col[1], col[2], col[3]}](json& sh) {
                            for (int j : to)
                                if (j < (int)sh.size()) sh[j]["color"] = {c[0], c[1], c[2], c[3]};
                        });
                    }
                    ImGui::EndPopup();
                }
            }
            // blend
            ImGui::TableNextColumn();
            if (!layer && !stroke) {
                const std::string b = s.value("blend", std::string("over"));
                if (ImGui::Selectable((b + "##bl").c_str(), false)) ImGui::OpenPopup("##blendpick");
                if (ImGui::BeginPopup("##blendpick")) {
                    for (const char* o : blendModes(n))
                        if (ImGui::Selectable(o, b == o)) setPicked(i, "blend", o);
                    ImGui::EndPopup();
                }
            }
            // motion blur
            ImGui::TableNextColumn();
            if (!layer && !stroke) {
                const bool mb = s.value("motionblur", true);
                if (glyphCell("##mb", mb, "motion blur (the Motion Blur tab)", [&](ImVec2 c, ImU32 col) {
                        for (int k = 0; k < 3; ++k) dl->AddLine(ImVec2(c.x - 7, c.y - 4 + k * 4), ImVec2(c.x + 7, c.y - 4 + k * 4), col, 1.3f);
                    }))
                    setPicked(i, "motionblur", !mb);
            }
            // life
            ImGui::TableNextColumn();
            if (!layer) {
                const json l = s.value("life", json::object());
                const std::string lt = l.value("type", std::string("all"));
                std::string text = lt == "all" ? "all" : lt == "single" ? std::to_string((int)l.value("start", frame))
                                   : lt == "to" ? "-" + std::to_string((int)l.value("end", frame))
                                   : lt == "from" ? std::to_string((int)l.value("start", frame)) + "-"
                                   : std::to_string((int)l.value("start", frame)) + "-" + std::to_string((int)l.value("end", frame));
                ImGui::TextDisabled("%s", text.c_str());
                if (ImGui::IsItemHovered()) ImGui::SetTooltip(matte ? "lifetime (the Lifetime tab)" : "lifetime (set below the list)");
            }
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    if (contextFor >= 0) ImGui::OpenPopup("##curvectx");
    // the buttons under it: + a layer (from the selection), - delete, duplicate, up / down
    const int cs = r.curShape >= 0 && r.curShape < (int)items.size() ? r.curShape : -1;
    auto newLayer = [&] {
        app.checkpoint();
        const std::string nm = uniqueName(items, "Layer");
        std::set<int> into = selItemsOf(r);
        if (into.empty() && cs >= 0) into.insert(cs);
        roto::V2 c;
        int cn = 0;
        for (int i : into)
            if (i < (int)items.size() && !roto::isLayer(items[i])) {
                roto::V2 p = pivotOf(items[i], frame);
                roto::V2 w = roto::parentTransformAt(items, items[i], frame).apply(p.x, p.y);
                c.x += w.x, c.y += w.y, ++cn;
            }
        if (cn) c.x /= cn, c.y /= cn;
        const std::string up = cs >= 0 ? items[cs].value("parent", std::string()) : std::string();
        editShapes(app, name, [nm, into, c, cn, up](json& sh) {
            json layer = {{"kind", "layer"}, {"name", nm}, {"visible", true}};
            if (cn) layer["transform"] = {{"center", {std::round(c.x), std::round(c.y)}}};
            if (!up.empty()) layer["parent"] = up;
            for (int i : into)
                if (i < (int)sh.size()) sh[i]["parent"] = nm;
            sh.push_back(layer);
        });
        r.curShape = (int)items.size();
        r.sel.clear();
    };
    auto deleteItem = [&](int i) {
        app.checkpoint();
        editShapes(app, name, [i](json& sh) {
            if (i >= (int)sh.size()) return;
            if (roto::isLayer(sh[i])) {  // what was in the layer moves up to the layer's parent
                const std::string nm = sh[i].value("name", std::string()), up = sh[i].value("parent", std::string());
                for (auto& it : sh)
                    if (it.value("parent", std::string()) == nm) {
                        if (up.empty()) it.erase("parent");
                        else it["parent"] = up;
                    }
            }
            sh.erase(sh.begin() + i);
        });
        r.curShape = -1;
        r.sel.clear();
    };
    auto duplicate = [&](int i) {
        app.checkpoint();
        std::string base = items[i].value("name", std::string("Shape"));
        while (!base.empty() && std::isdigit((unsigned char)base.back())) base.pop_back();
        std::string nm = uniqueName(items, base.empty() ? "Shape" : base);
        editShapes(app, name, [i, nm](json& sh) {
            json c = sh[i];
            c["name"] = nm;
            sh.insert(sh.begin() + i + 1, c);
        });
        r.curShape = i + 1;
        r.sel.clear();
    };
    auto swap = [&](int i, int j) {
        if (j < 0 || j >= (int)items.size()) return;
        app.checkpoint();
        editShapes(app, name, [i, j](json& sh) { std::swap(sh[i], sh[j]); });
        r.curShape = j;
        r.sel.clear();
    };
    if (ImGui::Button("+")) newLayer();
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("A new layer (the selected shapes go into it)");
    ImGui::SameLine(0, 2);
    ImGui::BeginDisabled(cs < 0);
    if (ImGui::Button("-")) deleteItem(cs);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Delete the selected shape or layer");
    ImGui::SameLine(0, 10);
    if (ImGui::Button("duplicate")) duplicate(cs);
    ImGui::SameLine(0, 2);
    if (ImGui::Button("up")) swap(cs, cs + 1);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Move it up the list (drawn later, over the others)");
    ImGui::SameLine(0, 2);
    if (ImGui::Button("down")) swap(cs, cs - 1);
    ImGui::EndDisabled();
    // the right-click menu
    if (ImGui::BeginPopup("##curvectx")) {
        if (cs >= 0) {
            ImGui::TextDisabled("%s", items[cs].value("name", std::string()).c_str());
            ImGui::Separator();
            if (ImGui::MenuItem("Rename")) {
                renaming = cs;
                std::snprintf(renameBuf, sizeof renameBuf, "%s", items[cs].value("name", std::string()).c_str());
            }
            if (ImGui::MenuItem("Duplicate")) duplicate(cs);
            if (!roto::isLayer(items[cs]) && !roto::isStroke(items[cs])) {
                if (ImGui::MenuItem("Copy points", "Ctrl+C")) copyPoints(app, ui, n);
                const std::string why = pasteProblem(items, cs, frame);
                if (ImGui::MenuItem("Paste points", "Ctrl+V", false, why.empty())) pastePoints(app, ui, n);
                if (!why.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", why.c_str());
            }
            if (ImGui::BeginMenu("Move to layer")) {
                const std::string cur = items[cs].value("parent", std::string()), me = items[cs].value("name", std::string());
                if (ImGui::MenuItem("(none)", nullptr, cur.empty())) setItem(cs, "parent", nullptr);
                for (auto& it : items) {
                    if (!roto::isLayer(it)) continue;
                    const std::string ln = it.value("name", std::string());
                    if (roto::isLayer(items[cs]) && (ln == me || layerInside(items, it, me))) continue;  // no loops
                    if (ImGui::MenuItem(ln.c_str(), nullptr, ln == cur)) setItem(cs, "parent", ln);
                }
                ImGui::EndMenu();
            }
            if (ImGui::MenuItem("New layer from selection")) newLayer();
            ImGui::Separator();
            if (ImGui::MenuItem("Delete")) deleteItem(cs);
        }
        ImGui::EndPopup();
    }
}

// The Roto / RotoPaint panel, in sections (the node's tabs): 0 Roto (output, the selected shape,
// the curves list), 1 Transform, 2 Motion Blur, 3 Shape, 4 Lifetime, 5 Tracking. SplineWarp and
// SplineFlow show 0, 1, 3 and 4 one after another on their own tab (`combined`).
static void rotoSection(App& app, UiState& ui, Node* n, int section, bool combined) {
    // The viewer's roto state (selection, tool, a shape being drawn) belongs to the active roto
    // (activeRoto). Another roto's panel showing in the bin draws with a state of its own: taking
    // ui.roto over, each panel cleared what the viewer was doing every frame, so with two rotos
    // open nothing could be drawn, selected or moved (#65).
    static std::map<std::string, RotoState> parked;
    struct Park {
        UiState& ui;
        RotoState* other = nullptr;
        ~Park() {
            if (other) std::swap(ui.roto, *other);
        }
    } park{ui};
    if (Node* act = activeRoto(app); act && act != n) {
        park.other = &parked[n->name];
        std::swap(ui.roto, *park.other);
    }
    RotoState& r = ui.roto;
    const json& items = itemsOf(n);
    const std::string name = n->name;
    const double frame = app.frame;
    const bool paint = paintNode(n);
    const bool makesMatte = n->type != "SplineWarp" && n->type != "SplineFlow";  // (their curves make no matte)
    if (r.node != name) {
        r.node = name;
        r.sel.clear();
        r.fsel.clear();
        r.curShape = -1;
    }
    // A control's label: double-click it, or right-click it or the control, to reset (#20)
    static bool rowDbl = false, rowCtx = false;
    auto row = [](const char* label) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextDisabled("%s", label);
        rowDbl = ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);
        rowCtx = ImGui::IsItemHovered() && ImGui::IsMouseReleased(ImGuiMouseButton_Right);
        ImGui::SameLine(kit::labelWidth());
    };
    auto setParam = [&](const std::string& key, json v) {
        app.checkpoint();
        app.edit([name, key, v](Comp& c) {
            if (Node* x = c.find(name)) {
                x->params.data[key] = v;
                x->paramsChanged();
            }
        });
    };
    const int cs = r.curShape >= 0 && r.curShape < (int)items.size() ? r.curShape : -1;
    static const json kNone = json::object();
    const json& s = cs >= 0 ? items[cs] : kNone;
    const bool stroke = cs >= 0 && roto::isStroke(s);
    const bool layer = cs >= 0 && roto::isLayer(s);
    // The items a setting goes to: the shown one, and with it every other selected item of its kind
    // (shapes, strokes of the same brush, layers), so a setting changes the whole selection (#20)
    std::set<int> targets;
    if (cs >= 0) {
        targets.insert(cs);
        std::set<int> sel = selItemsOf(r);
        sel.insert(r.listSel.begin(), r.listSel.end());
        if (sel.count(cs))
            for (int j : sel)
                if (j < (int)items.size() && roto::isLayer(items[j]) == layer && roto::isStroke(items[j]) == stroke &&
                    (!stroke || items[j].value("tool", std::string("paint")) == s.value("tool", std::string("paint"))))
                    targets.insert(j);
    }
    auto itemSet = [&](const std::string& key, json v) {
        app.edit([name, targets, key, v](Comp& c) {
            Node* x = c.find(name);
            if (!x || !x->params.data["shapes"].is_array()) return;
            for (int j : targets)
                if (j < (int)x->params.data["shapes"].size()) x->params.data["shapes"][j][key] = v;
            x->paramsChanged();
        });
    };
    auto itemEdit = [&](std::function<void(json&)> fn) {
        editShapes(app, name, [targets, fn](json& sh) {
            for (int j : targets)
                if (j < (int)sh.size()) fn(sh[j]);
        });
    };
    // Called after a control: reset its value to the default (the key erased) from its label or a
    // right-click menu. node: a key of the node's own; else of the selected shape or stroke.
    // onItem false: the control has a right-click menu of its own (colours), so only the label.
    auto reset = [&](const std::string& key, bool node = false, bool onItem = true) {
        bool doIt = rowDbl;
        rowDbl = false;
        const std::string pid = "##reset_" + key;
        if ((onItem && ImGui::IsItemHovered() && ImGui::IsMouseReleased(ImGuiMouseButton_Right)) || rowCtx) ImGui::OpenPopup(pid.c_str());
        rowCtx = false;
        if (ImGui::BeginPopup(pid.c_str())) {
            if (ImGui::MenuItem("Reset to default")) doIt = true;
            ImGui::EndPopup();
        }
        if (!doIt) return;
        app.checkpoint();
        if (node)
            app.edit([name, key](Comp& c) {
                if (Node* x = c.find(name)) {
                    x->params.data.erase(key);
                    x->paramsChanged();
                }
            });
        else if (key.rfind("transform/", 0) == 0)
            itemEdit([key](json& x) {
                if (x.contains("transform") && x["transform"].is_object()) x["transform"].erase(key.substr(10));
            });
        else itemEdit([key](json& x) { x.erase(key); });
    };
    auto number = [&](const char* label, const char* key, double def, float lo, float hi, const char* fmt, bool drag = false) {
        row(label);
        float v = (float)params::evalScalar(s.value(key, json(def)), frame, def);
        ImGui::SetNextItemWidth(220.0f * theme().uiScale);
        bool changed = drag ? ImGui::DragFloat((std::string("##") + key).c_str(), &v, 0.25f, lo, hi, fmt)
                            : ImGui::SliderFloat((std::string("##") + key).c_str(), &v, lo, hi, fmt);
        if (ImGui::IsItemActivated()) app.checkpoint();
        if (changed) itemSet(key, v);
        reset(key);
        return changed;
    };
    auto noShape = [&](const char* what) {
        ImGui::TextDisabled("%s", what);
    };
    ImGui::PushID(section);

    if (section == 0) {
        // ---- output
        if (makesMatte) {
            row("output");
            std::string out = n->params.str("output", paint ? "rgba" : "alpha");
            ImGui::SetNextItemWidth(110.0f * theme().uiScale);
            if (kit::beginComboFlat("##output", out.c_str())) {
                for (const char* o : {"alpha", "rgba", "rgb"})
                    if (ImGui::Selectable(o, out == o)) setParam("output", o);
                ImGui::EndCombo();
            }
            reset("output", true);
            if (out == "alpha") {
                ImGui::SameLine();
                bool pm = n->params.flag("premultiply", false);
                if (kit::checkbox("premultiply", &pm)) setParam("premultiply", pm);
                reset("premultiply", true);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("multiply the background's rgb by the new alpha");
            }
            row("clip to");
            std::string clip = n->params.str("clip_to", "no clip");
            ImGui::SetNextItemWidth(140.0f * theme().uiScale);
            if (kit::beginComboFlat("##clipto", clip.c_str())) {
                for (const char* o : {"no clip", "bbox", "format", "union bbox", "intersection bbox"})
                    if (ImGui::Selectable(o, clip == o)) setParam("clip_to", o);
                ImGui::EndCombo();
            }
            reset("clip_to", true);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Where the output is kept: everywhere (no clip / union bbox), the input's bbox,\nthe format, or where the input's bbox and the shapes meet");
            ImGui::SameLine();
            bool rep = n->params.flag("replace", false);
            if (kit::checkbox("replace", &rep)) setParam("replace", rep);
            reset("replace", true);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("The output channels start empty: only the shapes are in them (the input's are replaced)");
        }
        if (paint) {
            ImGui::SeparatorText("brush");
            row("color");
            colorFieldWidth();
            ImGui::ColorEdit4("##bcol", r.brushColor, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR | ImGuiColorEditFlags_AlphaBar);
            ImGui::SameLine();
            pickToolColor(ui, "##bpick", name, "brush color", r.brushColor);
            row("size");
            ImGui::SetNextItemWidth(220.0f * theme().uiScale);
            ImGui::DragFloat("##bsize", &r.brushSize, 0.5f, 1.0f, 2000.0f, "%.0f px");
            row("hardness");
            ImGui::SetNextItemWidth(220.0f * theme().uiScale);
            ImGui::SliderFloat("##bhard", &r.brushHardness, 0.0f, 1.0f, "%.2f");
            row("opacity");
            ImGui::SetNextItemWidth(220.0f * theme().uiScale);
            ImGui::SliderFloat("##bop", &r.brushOpacity, 0.0f, 1.0f, "%.2f");
            row("lifetime");
            int life = r.paintSingleFrame ? 1 : 0;
            const char* lifes[] = {"all frames", "this frame only"};
            ImGui::SetNextItemWidth(150.0f * theme().uiScale);
            if (ImGui::Combo("##blife", &life, lifes, 2)) r.paintSingleFrame = life == 1;
            if (r.cloneOffsetSet) {
                row("clone offset");
                ImGui::Text("%.0f, %.0f", r.cloneOffset.x, r.cloneOffset.y);
                ImGui::SameLine();
                if (ImGui::SmallButton("reset")) r.cloneOffsetSet = r.cloneSourceSet = false;
            }
        }

        // ---- item list (top of the list draws on top)
        // ---- the selected shape: opacity, feather, keys, visible / locked
        if (cs >= 0 && !layer && !stroke) {
            ImGui::SeparatorText(s.value("name", "shape").c_str());
            // SplineWarp / SplineFlow: their curves make no matte, so no opacity or feather (#100)
            if (makesMatte) {
            number("opacity", "opacity", 1.0, 0, 1, "%.3f");
            const bool fOn = s.value("feather_on", true);
            ImGui::BeginDisabled(!fOn);
            number("feather", "feather", 0.0, -2000, 2000, "%.1f px", true);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Soft edge in pixels: positive grows outward, negative inward");
            ImGui::EndDisabled();
            ImGui::SameLine();
            bool on = fOn;
            if (kit::checkbox("on##fon", &on)) {
                app.checkpoint();
                itemSet("feather_on", on);
            }
            reset("feather_on");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("The feather (shape and point feathers) on or off");
            ImGui::BeginDisabled(!fOn);
            row("feather falloff");
            {
                float v = (float)params::evalScalar(s.value("falloff", json(1.0)), frame, 1.0);
                ImGui::SetNextItemWidth(150.0f * theme().uiScale);
                const bool ch = ImGui::SliderFloat("##falloff", &v, 0.1f, 4, "%.2f");
                if (ImGui::IsItemActivated()) app.checkpoint();
                if (ch) itemSet("falloff", v);
                reset("falloff");
                ImGui::SameLine();
                const std::string ft = s.value("feather_type", std::string("smooth"));
                ImGui::SetNextItemWidth(82.0f * theme().uiScale);
                if (kit::beginComboFlat("##ftype", ft.c_str())) {
                    for (const char* o : {"linear", "smooth", "smooth0", "smooth1"})
                        if (ImGui::Selectable(o, ft == o)) {
                            app.checkpoint();
                            itemSet("feather_type", o);
                        }
                    ImGui::EndCombo();
                }
                reset("feather_type");
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("The falloff's curve: linear, smooth, or eased at the outer (smooth0) / inner (smooth1) end");
            }
            ImGui::EndDisabled();
            }  // (makesMatte)
            // spline key  N of M  |< >| + -
            row("spline key");
            {
                auto keys = roto::keyFrames(s);
                int idx = 0;
                for (size_t i = 0; i < keys.size(); ++i)
                    if (std::fabs(keys[i] - frame) < 1e-6) idx = (int)i + 1;
                ImGui::AlignTextToFramePadding();
                ImGui::Text("%d", idx);
                ImGui::SameLine();
                ImGui::TextDisabled("of");
                ImGui::SameLine();
                ImGui::Text("%d", (int)keys.size());
                ImGui::SameLine(0, 10);
                double prev = -1e30, next = 1e30;
                for (double k : keys) {
                    if (k < frame - 1e-6) prev = std::max(prev, k);
                    if (k > frame + 1e-6) next = std::min(next, k);
                }
                ImGui::BeginDisabled(prev < -1e29);
                if (ImGui::Button("|<")) {
                    app.frame = prev;
                    app.requestView();
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("previous key");
                ImGui::EndDisabled();
                ImGui::SameLine(0, 2);
                ImGui::BeginDisabled(next > 1e29);
                if (ImGui::Button(">|")) {
                    app.frame = next;
                    app.requestView();
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("next key");
                ImGui::EndDisabled();
                ImGui::SameLine(0, 2);
                const bool here = roto::hasKeyAt(s, frame);
                if (ImGui::Button("key +")) {
                    app.checkpoint();
                    itemEdit([frame](json& x) { roto::setKey(x, frame); });
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip(here ? "update the key at this frame" : "set a key at this frame");
                ImGui::SameLine(0, 2);
                ImGui::BeginDisabled(!here);
                if (ImGui::Button("key -")) {
                    app.checkpoint();
                    itemEdit([frame](json& x) { roto::deleteKey(x, frame); });
                }
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("delete the key at this frame");
                ImGui::EndDisabled();
            }
            row("");
            bool vis = s.value("visible", true), lk = s.value("locked", false);
            if (kit::checkbox("visible", &vis)) {
                app.checkpoint();
                itemSet("visible", vis);
            }
            reset("visible");
            ImGui::SameLine(0, 16);
            if (kit::checkbox("locked", &lk)) {
                app.checkpoint();
                itemSet("locked", lk);
            }
            reset("locked");
        }
        rotoCurvesTable(app, ui, n);
    }

    if (section == 1 || (combined && section == 0)) {
        if (cs < 0) noShape("Select a shape or layer to transform it.");
        else {
    // ---- transform (shapes, strokes and layers)
    if (combined) ImGui::SeparatorText("transform");
    {
        const json t = s.value("transform", json::object());
        auto val = [&](const char* key, int idx, double def) {
            if (!t.contains(key)) return def;
            const json& v = t[key];
            if (idx >= 0) return v.is_array() && idx < (int)v.size() ? params::evalScalar(v[idx], frame, def) : (v.is_array() ? def : params::evalScalar(v, frame, def));
            return params::evalScalar(v, frame, def);
        };
        auto animatedAny = t.dump().find("\"keys\"") != std::string::npos;
        auto field2 = [&](const char* label, const char* key, double def, float speed) {
            row(label);
            float v[2] = {(float)val(key, 0, def), (float)val(key, 1, def)};
            ImGui::SetNextItemWidth(220.0f * theme().uiScale);
            bool ch = ImGui::DragFloat2((std::string("##t") + key).c_str(), v, speed, 0, 0, "%.3g");
            if (ImGui::IsItemActivated()) app.checkpoint();
            if (ch) {
                std::string k = key;
                double a = v[0], b = v[1];
                const double par = k == "skew" ? nodeAspectUI(app, n, frame) : 1;
                auto fn = [k, a, b, frame, par](json& x) {
                    setTransformValue(x, k.c_str(), 0, frame, a, false, par);
                    setTransformValue(x, k.c_str(), 1, frame, b, false, par);
                };
                if (k == "center")  // (each shape's own pivot: only the shown one's)
                    editShapes(app, name, [cs, fn](json& sh) {
                        if (cs >= 0 && cs < (int)sh.size()) fn(sh[cs]);
                    });
                else itemEdit(fn);
            }
            reset(std::string("transform/") + key);
        };
        field2("translate", "translate", 0.0, 0.5f);
        row("rotate");
        {
            float v = (float)val("rotate", -1, 0.0);
            ImGui::SetNextItemWidth(220.0f * theme().uiScale);
            bool ch = ImGui::DragFloat("##trot", &v, 0.25f, 0, 0, "%.2f deg");
            if (ImGui::IsItemActivated()) app.checkpoint();
            if (ch) {
                double a = v;
                const double par = nodeAspectUI(app, n, frame);
                itemEdit([a, frame, par](json& x) { setTransformValue(x, "rotate", -1, frame, a, false, par); });
            }
            reset("transform/rotate");
        }
        field2("scale", "scale", 1.0, 0.005f);
        field2("skew", "skew", 0.0, 0.005f);
        field2("center", "center", 0.0, 0.5f);
        row("");
        if (ImGui::SmallButton("key transform")) {
            app.checkpoint();
            double tx = val("translate", 0, 0), ty = val("translate", 1, 0), rot = val("rotate", -1, 0),
                   sx = val("scale", 0, 1), sy = val("scale", 1, 1);
            const double par = nodeAspectUI(app, n, frame);
            itemEdit([tx, ty, rot, sx, sy, frame, par](json& x) {
                setTransformValue(x, "translate", 0, frame, tx, true);
                setTransformValue(x, "translate", 1, frame, ty, true);
                setTransformValue(x, "rotate", -1, frame, rot, true, par);
                setTransformValue(x, "scale", 0, frame, sx, true);
                setTransformValue(x, "scale", 1, frame, sy, true);
            });
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Set a key on translate, rotate and scale at this frame");
        row("");
        ImGui::BeginDisabled(!animatedAny);
        if (ImGui::SmallButton("delete transform key")) {
            app.checkpoint();
            itemEdit([frame](json& x) {
                std::function<void(json&)> drop = [&](json& v) {
                    if (params::isAnimated(v)) {
                        json& k = v["keys"];
                        for (size_t i = 0; i < k.size(); ++i)
                            if (std::fabs(k[i][0].get<double>() - frame) < 1e-6) {
                                k.erase(k.begin() + (long)i);
                                break;
                            }
                        if (k.empty()) v = 0.0;
                    } else if (v.is_array() || v.is_object()) {
                        for (auto& e : v) drop(e);
                    }
                };
                if (x.contains("transform")) drop(x["transform"]);
            });
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::SmallButton("reset")) {
            app.checkpoint();
            itemEdit([](json& x) {
                json c = x.contains("transform") && x["transform"].contains("center") ? x["transform"]["center"] : json();
                x["transform"] = json::object();
                if (!c.is_null()) x["transform"]["center"] = c;
            });
        }
        // the extra matrix (the classic roto "extra matrix": a corner pin / projective transform,
        // applied before the controls above)
        if (s.contains("matrix") && s["matrix"].is_array() && s["matrix"].size() == 9) {
            const json& m = s["matrix"];
            const bool anim = m.dump().find("\"keys\"") != std::string::npos;
            row(anim ? "matrix (animated)" : "matrix");
            ImGui::BeginGroup();
            for (int rr = 0; rr < 3; ++rr)
                ImGui::TextDisabled("%10.4f %10.4f %10.4f", params::evalScalar(m[rr * 3], frame, 0), params::evalScalar(m[rr * 3 + 1], frame, 0),
                                    params::evalScalar(m[rr * 3 + 2], frame, 0));
            ImGui::EndGroup();
            row("");
            if (ImGui::SmallButton("clear matrix")) {
                app.checkpoint();
                itemEdit([](json& x) { x.erase("matrix"); });
            }
        }
    }

        }
    }

    if (section == 2) {  // motion blur: the node's, and the selected shapes' part in it
        row("motion blur");
        int mb = (int)n->params.num("motionblur", frame, 0);
        ImGui::SetNextItemWidth(110.0f * theme().uiScale);
        static int mbEdit = 0;
        if (ImGui::GetActiveID() != ImGui::GetID("##mb")) mbEdit = mb;
        ImGui::SliderInt("##mb", &mbEdit, 0, 32, mbEdit == 0 ? "off" : "%d samples");
        if (ImGui::IsItemDeactivatedAfterEdit()) setParam("motionblur", mbEdit);
        reset("motionblur", true);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Samples across the shutter for moving shapes (0 = off)");
        row("shutter");
        float sh = (float)n->params.num("shutter", frame, 0.5);
        ImGui::SetNextItemWidth(110.0f * theme().uiScale);
        ImGui::DragFloat("##shutter", &sh, 0.01f, 0.0f, 4.0f, "%.2f");
        if (ImGui::IsItemActivated()) app.checkpoint();
        if (ImGui::IsItemEdited()) {
            double v = sh;
            app.edit([name, v](Comp& c) {
                if (Node* x = c.find(name)) x->params.data["shutter"] = v;
            });
        }
        reset("shutter", true);
        row("shutter offset");
        std::string off = n->params.str("shutter_offset", "centred");
        ImGui::SetNextItemWidth(110.0f * theme().uiScale);
        if (kit::beginComboFlat("##shoff", off.c_str())) {
            for (const char* o : {"centred", "start", "end"})
                if (ImGui::Selectable(o, off == o)) setParam("shutter_offset", o);
            ImGui::EndCombo();
        }
        reset("shutter_offset", true);
        if (cs >= 0 && !layer && !stroke) {
            row(s.value("name", "shape").c_str());
            bool on = s.value("motionblur", true);
            if (kit::checkbox("motion blur##shape", &on)) {
                app.checkpoint();
                itemSet("motionblur", on);
            }
            reset("motionblur");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Off: this shape stays sharp (drawn as on the frame) while the others blur");
        }
    }

    if (section == 3 || (combined && section == 0)) {  // the shape's own settings
        if (combined && cs >= 0) ImGui::SeparatorText("shape");
        if (cs < 0 || layer) noShape("Select a shape to see its settings.");
        else if (stroke && paint && !combined) noShape("A paint stroke: its settings are on the Stroke tab.");
        else if (stroke) {
            number("opacity", "opacity", 1.0, 0, 1, "%.3f");
            row("tool");
            ImGui::TextUnformatted(s.value("tool", std::string("paint")).c_str());
            number("size", "size", 25.0, 1, 2000, "%.0f px", true);
            number("hardness", "hardness", 0.2, 0, 1, "%.2f");
            if (s.value("tool", std::string("paint")) == "paint") {
                row("color");
                float col[4] = {1, 1, 1, 1};
                if (s.contains("color") && s["color"].is_array())
                    for (size_t k = 0; k < 4 && k < s["color"].size(); ++k) col[k] = (float)params::evalScalar(s["color"][k], frame, 1);
                colorFieldWidth();
                bool ch = ImGui::ColorEdit4("##col", col, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
                if (ImGui::IsItemActivated()) app.checkpoint();
                if (ch) itemSet("color", json::array({col[0], col[1], col[2], col[3]}));
                ImGui::SameLine();
                pickItemsColor(app, ui, "##coldrop", name, targets);
                reset("color", false, false);
            }
        } else {
            // (opacity and feather: in the shape's header above, on every panel; drawn here too they were the
            // same widgets twice, which ImGui flags as an ID conflict and neither then works: #100)
            row("closed");
            bool closed = s.value("closed", true);
            if (kit::checkbox("##closed", &closed)) {
                app.checkpoint();
                itemSet("closed", closed);
            }
            reset("closed");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Off: an open spline, drawn as a line `width` wide");
            if (!closed && makesMatte) number("width", "width", 10.0, 0.5f, 1000, "%.1f px", true);
            if (s.value("kind", std::string()) == "bspline") number("tension", "tension", 0.0, 0, 1, "%.2f");
            if (makesMatte) {  // (SplineWarp / SplineFlow curves make no matte: no feather, invert, blend or colour: #100)
            row("point feather");
            if (ImGui::SmallButton("reset selected")) {
                editSelectedPoints(app, ui, n, [](Pts& pts, const json&, const std::vector<int>& idx) {
                    for (int i : idx)
                        if (i < (int)pts.size()) pts[i].fx = pts[i].fy = pts[i].flx = pts[i].fly = pts[i].frx = pts[i].fry = 0;
                });
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Takes the selected points' feather off (feather point and tangents)");
            ImGui::SameLine();
            if (ImGui::SmallButton("reset tangents")) {
                editSelectedPoints(app, ui, n, [](Pts& pts, const json&, const std::vector<int>& idx) {
                    for (int i : idx)
                        if (i < (int)pts.size()) pts[i].flx = pts[i].fly = pts[i].frx = pts[i].fry = 0;
                });
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("The selected points' feather tangents follow the points' own tangents again");
            ImGui::SameLine();
            ImGui::TextDisabled("E / Shift+E in the viewer");
            row("invert");
            bool inv = s.value("invert", false);
            if (kit::checkbox("##inv", &inv)) {
                app.checkpoint();
                itemSet("invert", inv);
            }
            reset("invert");
            row("blend");
            {
                std::string b = s.value("blend", std::string("over"));
                ImGui::SetNextItemWidth(120.0f * theme().uiScale);
                if (kit::beginComboFlat("##blend", b.c_str())) {
                    for (const char* o : blendModes(n))
                        if (ImGui::Selectable(o, b == o)) {
                            app.checkpoint();
                            itemSet("blend", o);
                        }
                    ImGui::EndCombo();
                }
                reset("blend");
            }
            if (n->params.str("output", paint ? "rgba" : "alpha") != "alpha") {
                row("color");
                float col[3] = {1, 1, 1};
                if (s.contains("color") && s["color"].is_array())
                    for (size_t k = 0; k < 3 && k < s["color"].size(); ++k) col[k] = (float)params::evalScalar(s["color"][k], frame, 1);
                colorFieldWidth();
                bool ch = ImGui::ColorEdit3("##col", col, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
                if (ImGui::IsItemActivated()) app.checkpoint();
                if (ch) itemSet("color", json::array({col[0], col[1], col[2], 1.0}));
                ImGui::SameLine();
                pickItemsColor(app, ui, "##coldrop", name, targets);
                reset("color", false, false);
            }
            }  // (makesMatte)
        }
    }

    if (section == 4 || (combined && section == 0)) {
        if (cs < 0 || layer) {
            if (!combined) noShape("Select a shape to set its lifetime.");
        } else {
    // ---- lifetime
    if (!layer) {
        if (combined) ImGui::SeparatorText("lifetime");
        const json l = s.value("life", json::object());
        std::string type = l.value("type", std::string("all"));
        const char* types[] = {"all", "single", "range", "to", "from"};
        const char* labels[] = {"all frames", "single frame", "frame range", "start to frame", "frame to end"};
        int cur = 0;
        for (int i = 0; i < 5; ++i)
            if (type == types[i]) cur = i;
        row("type");
        ImGui::SetNextItemWidth(150.0f * theme().uiScale);
        if (ImGui::Combo("##ltype", &cur, labels, 5)) {
            app.checkpoint();
            std::string nt = types[cur];
            double f = std::round(frame);
            itemEdit([nt, f](json& x) {
                json& life = x["life"];
                if (!life.is_object()) life = json::object();
                life["type"] = nt;
                if (!life.contains("start")) life["start"] = f;
                if (!life.contains("end")) life["end"] = f;
            });
        }
        if (type != "all") {
            row("frames");
            int se[2] = {(int)l.value("start", frame), (int)l.value("end", frame)};
            ImGui::SetNextItemWidth(150.0f * theme().uiScale);
            ImGui::InputInt2("##lse", se);
            if (ImGui::IsItemDeactivatedAfterEdit()) {
                app.checkpoint();
                int a = se[0], b = std::max(se[0], se[1]);
                itemEdit([a, b](json& x) {
                    x["life"]["start"] = a;
                    x["life"]["end"] = b;
                });
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("from current")) {
                app.checkpoint();
                double f = std::round(frame);
                itemEdit([f, type](json& x) {
                    if (type == "to") x["life"]["end"] = f;
                    else x["life"]["start"] = f;
                    if (type == "single") x["life"]["end"] = f;
                });
            }
        }
    }
        }
    }

    if (section == 5) {  // tracking: shapes follow a Tracker; points become one
        if (cs >= 0) {
            row("follow");
        // Match-move from a Tracker: bake its transform (relative to this frame) into keys.
        row("");
        ImGui::SetNextItemWidth(220.0f * theme().uiScale);
        if (kit::beginComboFlat("##fromtracker", "match-move from tracker...")) {
            bool any = false;
            for (auto& node : app.comp->nodes) {
                if (node->type == "PlanarTracker") {
                    if (layer) continue;  // bakes points: shapes only
                    any = true;
                    if (ImGui::Selectable((node->name + "  (planar: bakes the points)").c_str())) {
                        const json pk = node->params.data.value("keys", json::array());
                        auto hc = planar::homographyAt(pk, frame);
                        if (!hc || pk.empty()) {
                            app.message(node->name + " isn't tracked on this frame");
                        } else {
                            // Every tracked frame gets a shape key: this frame's curve carried by the plane.
                            planar::H3 hci = planar::inverse(*hc);
                            Pts cur = roto::curveAt(s, frame, roto::parentTransformAt(items, s, frame));
                            std::vector<std::pair<double, Pts>> bake;
                            for (auto& key : pk) {
                                double f = key[0].get<double>();
                                planar::H3 rel = planar::mul(*planar::homographyAt(pk, f), hci);
                                Pts out = cur;
                                for (auto& p : out)
                                    p = roto::mapPt(p, [&](double x, double y) {
                                        roto::V2 o;
                                        planar::apply(rel, x, y, o.x, o.y);
                                        return o;
                                    });
                                // back into the space of the layer the shape is in
                                const roto::Xf pinv = roto::parentTransformAt(items, s, f).inverse();
                                if (!pinv.identity())
                                    for (auto& p : out) p = roto::mapPt(p, [&](double x, double y) { return pinv.apply(x, y); });
                                bake.push_back({f, out});
                            }
                            app.checkpoint();
                            editShapes(app, name, [cs, bake](json& sh) {  // (this shape's own points: not the selection's)
                                if (cs < 0 || cs >= (int)sh.size()) return;
                                json& x = sh[cs];
                                x.erase("transform");
                                x.erase("anim");
                                x.erase("points");
                                if (x.value("kind", std::string()) == "bspline") x["kind"] = "bezier";
                                for (auto& [f, pts] : bake) roto::setPointsAt(x, f, pts, true);
                            });
                            app.message("baked " + node->name + " into " + s.value("name", "the shape") + "'s points (" +
                                        std::to_string(bake.size()) + " keys)");
                        }
                    }
                    continue;
                }
                if (node->type != "Tracker") continue;
                any = true;
                if (ImGui::Selectable(node->name.c_str())) {
                    const double par = nodeAspectUI(app, node.get(), frame);
                    auto mm = trackerMatchMove(node.get(), frame, par);
                    if (mm.empty()) {
                        app.message(node->name + " has no solvable tracks (turn on T, R or S)");
                    } else {
                        app.checkpoint();
                        std::string tn = node->name;
                        itemEdit([mm, par](json& x) {
                            followMotion(x, mm, par);
                        });
                        app.message("baked " + tn + "'s match-move into " + s.value("name", "the shape") + " (reference: this frame)");
                    }
                }
            }
            if (!any) ImGui::TextDisabled("no Tracker nodes in the comp");
            ImGui::EndCombo();
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Make the shape follow a Tracker: its match-move from the current frame is baked into the transform keys");
        } else {
            noShape("Select a shape or layer to make it follow a Tracker.");
        }
        row("");
        if (ImGui::Button("points -> Tracker")) exportPointsToTracker(app, n, r, items);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("A Tracker node with a track for each selected point (or every point of the current shape,\n"
                              "or of every shape), over the comp's frame range - where the points are drawn,\n"
                              "through the shape's transform, its matrix and every layer it's in.");
    }
    if (section == 6) {  // RotoPaint's Stroke tab: the selected stroke's brush
        if (!stroke) noShape("Select a stroke (in the curves list, or click it in the viewer).");
        else {
            row("brush");
            const std::string tool = s.value("tool", std::string("paint"));
            ImGui::SetNextItemWidth(120.0f * theme().uiScale);
            if (kit::beginComboFlat("##stool", tool.c_str())) {
                for (const char* o : {"paint", "eraser", "clone", "reveal", "repair", "blur", "sharpen", "smear", "dodge", "burn"})
                    if (ImGui::Selectable(o, tool == o)) {
                        app.checkpoint();
                        itemSet("tool", o);
                    }
                ImGui::EndCombo();
            }
            reset("tool");
            number("opacity", "opacity", 1.0, 0, 1, "%.3f");
            number("size", "size", 25.0, 1, 2000, "%.0f px", true);
            number("hardness", "hardness", 0.2, 0, 1, "%.2f");
            number("spacing", "spacing", 0.1, 0.01f, 2, "%.2f");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Dabs every this many brush sizes along the stroke");
            if (tool == "blur" || tool == "sharpen" || tool == "smear" || tool == "dodge" || tool == "burn") number("effect", "effect", 1.0, 0, 4, "%.2f");
            if (tool == "paint" || tool == "blur") {
                number("grain", "grain", 0.0, 0, 2, "%.2f");
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("How much of the plate's grain (measured around the stroke) goes back on it; 1 matches it");
            }
            if (tool == "repair") {
                number("frames away", "repair_gap", 1.0, 1, 10, "%.0f");
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("The frames it compares with, this many either side (two after / before at the ends of the range).\n"
                                      "Raise it for dust or damage that lasts more than one frame.");
            }
            if (tool == "paint") {
                row("color");
                float col[4] = {1, 1, 1, 1};
                if (s.contains("color") && s["color"].is_array())
                    for (size_t k = 0; k < 4 && k < s["color"].size(); ++k) col[k] = (float)params::evalScalar(s["color"][k], frame, 1);
                colorFieldWidth();
                bool ch = ImGui::ColorEdit4("##col", col, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
                if (ImGui::IsItemActivated()) app.checkpoint();
                if (ch) itemSet("color", json::array({col[0], col[1], col[2], col[3]}));
                ImGui::SameLine();
                pickItemsColor(app, ui, "##coldrop", name, targets);
                reset("color", false, false);
            }
            row("build up");
            bool bu = s.value("build_up", false);
            if (kit::checkbox("##bu", &bu)) {
                app.checkpoint();
                itemSet("build_up", bu);
            }
            reset("build_up");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Overlapping dabs add up (off: as strong as the strongest dab)");
            row("write on");
            {
                float wo[2] = {0, 1};
                if (s.contains("write_on") && s["write_on"].is_array() && s["write_on"].size() == 2)
                    wo[0] = s["write_on"][0].get<float>(), wo[1] = s["write_on"][1].get<float>();
                ImGui::SetNextItemWidth(220.0f * theme().uiScale);
                const bool ch = ImGui::DragFloat2("##wo", wo, 0.005f, 0, 1, "%.3f");
                if (ImGui::IsItemActivated()) app.checkpoint();
                if (ch) itemSet("write_on", json::array({std::clamp(wo[0], 0.0f, 1.0f), std::clamp(std::max(wo[0], wo[1]), 0.0f, 1.0f)}));
                reset("write_on");
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("start, end: the part of the stroke drawn (0 to 1 along it); key them to write it on");
            }
            row("pressure alters");
            {
                json pr = s.value("pressure", json::object());
                bool ps = pr.value("size", true), po = pr.value("opacity", false), ph = pr.value("hardness", false);
                bool ch = kit::checkbox("size##ps", &ps);
                ImGui::SameLine();
                ch |= kit::checkbox("opacity##po", &po);
                ImGui::SameLine();
                ch |= kit::checkbox("hardness##ph", &ph);
                if (ch) {
                    app.checkpoint();
                    itemSet("pressure", {{"size", ps}, {"opacity", po}, {"hardness", ph}});
                }
                reset("pressure");
            }
        }
    }

    if (section == 7) {  // RotoPaint's Clone tab: where a clone / reveal stroke takes its pixels
        const std::string tool = stroke ? s.value("tool", std::string("paint")) : std::string();
        if (tool != "clone" && tool != "reveal") noShape("Select a clone or reveal stroke. (New strokes: the settings above the viewer.)");
        else {
            row("source");
            const std::string src = s.value("source", std::string(tool == "reveal" ? "bg1" : "bg"));
            ImGui::SetNextItemWidth(90.0f * theme().uiScale);
            if (kit::beginComboFlat("##csource", src.c_str())) {
                for (const char* o : {"fg", "bg", "bg1"})
                    if (ImGui::Selectable(o, src == o)) {
                        app.checkpoint();
                        itemSet("source", o);
                    }
                ImGui::EndCombo();
            }
            reset("source");
            row("time offset");
            int to = (int)s.value("time_offset", 0.0);
            ImGui::SetNextItemWidth(90.0f * theme().uiScale);
            const bool ch = ImGui::DragInt("##ctoff", &to, 0.1f);
            if (ImGui::IsItemActivated()) app.checkpoint();
            if (ch) itemSet("time_offset", to);
            reset("time_offset");
            ImGui::SameLine();
            const std::string mode = s.value("time_mode", std::string("relative"));
            ImGui::SetNextItemWidth(90.0f * theme().uiScale);
            if (kit::beginComboFlat("##ctmode", mode.c_str())) {
                for (const char* o : {"relative", "absolute"})
                    if (ImGui::Selectable(o, mode == o)) {
                        app.checkpoint();
                        itemSet("time_mode", o);
                    }
                ImGui::EndCombo();
            }
            reset("time_mode");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("relative: frames away from the current one; absolute: that frame");
            row("align");
            {
                bool al = s.value("align", std::string()) == "flow";
                if (kit::checkbox("along the motion##calign", &al)) {
                    app.checkpoint();
                    itemSet("align", al ? json("flow") : json(""));
                }
                reset("align");
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("From another frame: its picture lined up with this one along the optical flow,\n"
                                      "so a patch from a moving plate fits (slower to render)");
            }
            if (tool == "clone") {
                row("translate");
                float off[2] = {0, 0};
                if (s.contains("offset") && s["offset"].is_array() && s["offset"].size() == 2)
                    off[0] = s["offset"][0].get<float>(), off[1] = s["offset"][1].get<float>();
                ImGui::SetNextItemWidth(220.0f * theme().uiScale);
                const bool c2 = ImGui::DragFloat2("##coff", off, 0.5f);
                if (ImGui::IsItemActivated()) app.checkpoint();
                if (c2) itemSet("offset", json::array({off[0], off[1]}));
                reset("offset");
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("from the source to where it's painted, in pixels");
                number("rotate", "source_rotate", 0.0, -360, 360, "%.1f deg", true);
                number("scale", "source_scale", 1.0, 0.05f, 20, "%.3f", true);
            }
        }
    }

    if (section == 8) {  // Power Roto's Edge tab: grow / shrink, the edge blur, the channel, the outline colour
        if (cs < 0 || layer || stroke) noShape("Select a shape for its edge.");
        else {
            number("grow / shrink", "grow", 0.0, -500, 500, "%.1f px", true);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Moves the whole edge out (positive) or in (negative), feather and all");
            number("blur", "blur", 0.0, 0, 500, "%.1f px", true);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Softens the edge this many pixels each way (on top of the feather)");
            row("blur type");
            {
                const std::string bt = s.value("blur_type", std::string("centred"));
                ImGui::SetNextItemWidth(120.0f * theme().uiScale);
                if (kit::beginComboFlat("##btype", bt.c_str())) {
                    for (const char* o : {"centred", "inner", "outer"})
                        if (ImGui::Selectable(o, bt == o)) {
                            app.checkpoint();
                            itemSet("blur_type", o);
                        }
                    ImGui::EndCombo();
                }
                reset("blur_type");
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("centred: across the edge; inner: only inside it (the shape never grows);\nouter: only outside it (the inside stays solid)");
            }
            row("channel");
            {
                const std::string ch = s.value("channel", std::string());
                ImGui::SetNextItemWidth(120.0f * theme().uiScale);
                if (kit::beginComboFlat("##chan", ch.empty() ? "output" : ch.c_str())) {
                    for (const char* o : {"", "R", "G", "B", "A"})
                        if (ImGui::Selectable(*o ? o : "output", ch == o)) {
                            app.checkpoint();
                            if (*o) itemSet("channel", o);
                            else itemEdit([](json& x) { x.erase("channel"); });
                        }
                    ImGui::EndCombo();
                }
                reset("channel");
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("output: the node's output channels (and the shape's colour). R, G, B or A: the shape is a\n"
                                      "plain matte in that channel only - several mattes in one image, one per channel");
            }
            row("outline colour");
            {
                const ImU32 c = shapeUiColor(s, cs);
                float col[3] = {((c >> IM_COL32_R_SHIFT) & 0xFF) / 255.0f, ((c >> IM_COL32_G_SHIFT) & 0xFF) / 255.0f, ((c >> IM_COL32_B_SHIFT) & 0xFF) / 255.0f};
                if (ImGui::ColorEdit3("##uicol", col, ImGuiColorEditFlags_NoInputs)) itemSet("ui_color", {col[0], col[1], col[2]});
                reset("ui_color", false, false);
                if (ImGui::IsItemActivated()) app.checkpoint();
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("The shape's outline in the viewer (not its render)");
            }
        }
    }

    if (section == 9) {  // Power Roto's Points tab: point groups and whole-shape operations
        // point groups: click recalls a saved selection; Ctrl+click saves the current one there
        ImGui::SeparatorText("point groups");
        const json groups = n->params.data.value("point_groups", json::object());
        for (int g = 1; g <= 8; ++g) {
            const std::string key = std::to_string(g);
            const bool has = groups.contains(key) && !groups[key].empty();
            if (g > 1) ImGui::SameLine(0, 3);
            ImGui::PushStyleColor(ImGuiCol_Button, ImGui::ColorConvertU32ToFloat4(has ? theme().segmentOn : theme().segment));
            const bool click = ImGui::Button((key + "##pg").c_str(), ImVec2(26 * theme().uiScale, 0));
            ImGui::PopStyleColor();
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip(has ? "Click: select group %s (%zu points). Ctrl+click: save the selection here instead" : "Ctrl+click: save the selected points as group %s", key.c_str(),
                                  has ? groups[key].size() : (size_t)0);
            if (!click) continue;
            if (ImGui::GetIO().KeyCtrl) {
                json pts = json::array();
                for (auto& [si, pi] : r.sel)
                    if (si < (int)items.size()) pts.push_back({items[si].value("name", std::string()), pi});
                json all = groups;
                if (pts.empty()) all.erase(key);
                else all[key] = pts;
                setParam("point_groups", all);
            } else if (has) {
                r.sel.clear();
                r.fsel.clear();
                for (auto& e : groups[key]) {
                    if (!e.is_array() || e.size() != 2) continue;
                    const std::string nm = e[0].get<std::string>();
                    for (int si = 0; si < (int)items.size(); ++si)
                        if (items[si].value("name", std::string()) == nm && e[1].get<int>() < (int)roto::pointsAt(items[si], frame).size()) {
                            r.sel.insert({si, e[1].get<int>()});
                            r.curShape = si;
                        }
                }
            }
        }
        ImGui::SeparatorText("shapes");
        std::set<int> selShapes;
        for (int i : selItemsOf(r))
            if (i < (int)items.size() && !roto::isStroke(items[i]) && !roto::isLayer(items[i])) selShapes.insert(i);
        if (selShapes.empty() && cs >= 0 && !layer && !stroke) selShapes.insert(cs);
        const auto selPts = selByShape(r);
        auto op = [&](const char* label, const char* tip, bool ok, std::function<void()> fn) {
            ImGui::BeginDisabled(!ok);
            if (ImGui::Button(label)) fn();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", tip);
            ImGui::EndDisabled();
            ImGui::SameLine(0, 4);
        };
        const std::vector<int> shapesV(selShapes.begin(), selShapes.end());
        op("reverse", "The selected shapes' points in the other order (the curve doesn't change)", !shapesV.empty(), [&] {
            app.checkpoint();
            editShapes(app, name, [shapesV](json& sh) {
                for (int i : shapesV)
                    if (i < (int)sh.size()) roto::forEachKey(sh[i], [](const Pts& p) { return roto::reversed(p); });
            });
            r.sel.clear();
        });
        op("distribute", "Spread the selected shapes' points evenly along their curves (every key)", !shapesV.empty(), [&] {
            app.checkpoint();
            editShapes(app, name, [shapesV](json& sh) {
                for (int i : shapesV) {
                    if (i >= (int)sh.size()) continue;
                    const std::string k = sh[i].value("kind", std::string());
                    const bool closed = sh[i].value("closed", true), ctrl = k == "bspline" || k == "xspline";
                    roto::forEachKey(sh[i], [&](const Pts& p) { return ctrl ? roto::distributePolygon(p, closed) : roto::distributeBezier(p, closed); });
                }
            });
        });
        op("tween", "A key on this frame on the straight line between the keys either side\n(takes the overshoot out of an in-between)", !shapesV.empty(), [&] {
            int done = 0;
            for (int i : shapesV) {
                json t = items[i];
                done += roto::tweenKey(t, frame) ? 1 : 0;
            }
            if (!done) {
                app.message("tween: the selected shapes need a key before and after this frame");
                return;
            }
            app.checkpoint();
            editShapes(app, name, [shapesV, frame](json& sh) {
                for (int i : shapesV)
                    if (i < (int)sh.size()) roto::tweenKey(sh[i], frame);
            });
        });
        op("to Bezier", "Turn the selected B-splines and X-splines into Beziers (the same curve, with tangents)", !shapesV.empty(), [&] {
            app.checkpoint();
            editShapes(app, name, [shapesV](json& sh) {
                for (int i : shapesV)
                    if (i < (int)sh.size()) roto::convertToBezier(sh[i]);
            });
            r.sel.clear();
        });
        ImGui::NewLine();
        // split: two points of one closed shape; extract: some points of one shape; join: two open shapes
        const bool twoOnOne = selPts.size() == 1 && selPts.begin()->second.size() == 2;
        op("split", "Select two points of a closed shape: it splits in two along the line between them", twoOnOne, [&] {
            const int si = selPts.begin()->first, a = selPts.begin()->second[0], b = selPts.begin()->second[1];
            json test = items[si];
            const std::string nn = uniqueName(items, items[si].value("name", std::string("Shape")) + "_");
            if (roto::splitShape(test, a, b, nn).is_null()) {
                app.message("split: pick two points of a closed shape that aren't next to each other");
                return;
            }
            app.checkpoint();
            editShapes(app, name, [si, a, b, nn](json& sh) {
                if (si >= (int)sh.size()) return;
                json other = roto::splitShape(sh[si], a, b, nn);
                if (!other.is_null()) sh.insert(sh.begin() + si + 1, other);
            });
            r.sel.clear();
        });
        const bool somePts = selPts.size() == 1 && selPts.begin()->second.size() >= 2 &&
                             selPts.begin()->second.size() < roto::pointsAt(items[selPts.begin()->first], frame).size();
        op("extract", "A new shape from the selected points of a shape (the original stays)", somePts, [&] {
            const int si = selPts.begin()->first;
            const std::vector<int> idx = selPts.begin()->second;
            const std::string nn = uniqueName(items, items[si].value("name", std::string("Shape")) + "_");
            app.checkpoint();
            editShapes(app, name, [si, idx, nn](json& sh) {
                if (si >= (int)sh.size()) return;
                json e = roto::extractPoints(sh[si], idx, nn);
                if (!e.is_null()) sh.push_back(e);
            });
            r.sel.clear();
        });
        bool twoOpen = shapesV.size() == 2;
        for (int i : shapesV) twoOpen = twoOpen && !items[i].value("closed", true);
        if (twoOpen) twoOpen = items[shapesV[0]].value("parent", std::string()) == items[shapesV[1]].value("parent", std::string());
        op("join", "Join two open shapes (in the same layer) end to end into one", twoOpen, [&] {
            const int a = shapesV[0], b = shapesV[1];
            const std::string nn = items[a].value("name", std::string("Shape"));
            app.checkpoint();
            editShapes(app, name, [a, b, nn](json& sh) {
                if (b >= (int)sh.size()) return;
                json j = roto::joinShapes(sh[a], sh[b], nn);
                if (j.is_null()) return;
                sh[a] = j;
                sh.erase(sh.begin() + b);
            });
            r.sel.clear();
            r.curShape = a;
        });
        ImGui::NewLine();
        ImGui::TextDisabled("Alt+S snaps the selected points to edges; Z / Shift+Z / Shift+B set X-spline points");
    }

    if (section > 0 && !combined) {  // the curves list under every tab, to pick what the tab works on
        ImGui::Spacing();
        rotoCurvesTable(app, ui, n);
    }
    ImGui::PopID();
}

void drawRotoPanel(App& app, UiState& ui, Node* n) {
    const bool tabs = rotoLike(n);
    rotoSection(app, ui, n, 0, !tabs);
}

void drawRotoTab(App& app, UiState& ui, Node* n, int section) { rotoSection(app, ui, n, section, false); }

std::string rotoToolName(const UiState& ui) { return toolName(ui.roto.tool); }

bool rotoSetToolByName(App& app, UiState& ui, Node* n, const std::string& name) {
    for (int g = 0; g < 8; ++g)
        for (auto& ti : groupTools(g))
            if (name == ti.name && toolAvailable(n, ti.t)) {
                setTool(app, ui, n, ti.t);
                return true;
            }
    return false;
}

// The panel's "points -> Tracker" (for the UI test).
void rotoExportPoints(App& app, UiState& ui, Node* n) {
    if (n) exportPointsToTracker(app, n, ui.roto, itemsOf(n));
}

}  // namespace strata::ui
