// Alembic (.abc) export of a 3D scene: cameras, geometry (Scene3D cards, Card / Cube / Sphere /
// ReadGeo / PointsToMesh meshes) and point clouds, written natively (vendored Alembic, Ogawa).
//
// Conventions in the file: Y up, cameras look down -Z, scene units as in Welder - the Alembic
// standard, so Maya, Houdini, Katana and compositors read it as is and Blender's importer turns it to
// Z up itself. (The 3D viewer's Z-up preference only changes how Welder draws the scene.)
// Each item is an Xform with its shape under it ("Camera1" / "Camera1Shape"); transforms that
// change over the frames are written per frame (uniform time sampling at the comp's fps, from
// its first frame), constant ones once. Cameras: focal length in mm, apertures in cm (Alembic's
// units). Polygons are written clockwise, as Alembic expects.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "Geo.h"

namespace strata::abcexport {

struct CameraTrack {
    std::string name;
    std::vector<cam3d::Camera> samples;  // one per frame (or one: constant)
    double farClip = 10000;
};
struct MeshTrack {
    std::string name;
    std::shared_ptr<const geo::Mesh> mesh;  // object space (the first frame's)
    bool quad = false;                      // a unit card: written as one quad, not two triangles
    std::vector<geo::M4> samples;           // object -> world per frame (or one)
};
struct PointsTrack {
    std::string name;
    std::vector<cam3d::V3> points;
};

struct Scene {
    double fps = 24, firstFrame = 1;
    double aspect = 0;  // image height / width: sets the vertical aperture (0: each camera's own)
    std::vector<CameraTrack> cameras;
    std::vector<MeshTrack> meshes;
    std::vector<PointsTrack> points;
    int frames = 1;
    std::string summary() const;  // "1 camera, 2 cards, 1 point cloud, frames 1-100"
};

// The nodes whose 3D a node's export writes: the node itself, and for a camera node (a
// VanishingCamera, Camera or CameraTracker) the Scene3D nodes built on it too.
std::vector<Node*> exportRoots(Comp& comp, Node* n);

// Everything 3D upstream of `roots` (as the 3D viewer shows it) sampled over frames
// first..last. Cameras seen twice (a Scene3D shows its input's camera) are written once.
Scene gather(Comp& comp, const std::vector<Node*>& roots, double first, double last, Engine* e);

// Writes the scene to `path`. False (with `err`) when it couldn't.
bool write(const std::string& path, const Scene& s, std::string* err);

}  // namespace strata::abcexport
