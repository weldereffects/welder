#include "AbcExport.h"

#include <Alembic/AbcCoreOgawa/All.h>
#include <Alembic/AbcGeom/All.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <tuple>

#include "../core/Comp.h"

namespace strata::abcexport {

namespace AG = Alembic::AbcGeom;
using cam3d::V3;
using geo::M4;

namespace {

bool sameM4(const M4& a, const M4& b) {
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            if (a.m[i][j] != b.m[i][j]) return false;
    return true;
}

bool sameCam(const cam3d::Camera& a, const cam3d::Camera& b, double tol = 0) {
    for (int i = 0; i < 3; ++i) {
        if (std::fabs(a.C[i] - b.C[i]) > tol) return false;
        for (int j = 0; j < 3; ++j)
            if (std::fabs(a.R.m[i][j] - b.R.m[i][j]) > tol) return false;
    }
    return std::fabs(a.focal - b.focal) <= tol && std::fabs(a.haperture - b.haperture) <= tol &&
           std::fabs(a.vaperture - b.vaperture) <= tol && std::fabs(a.nearClip - b.nearClip) <= tol;
}

// One sample when every frame is the same.
template <class T, class Eq>
void collapse(std::vector<T>& v, Eq eq) {
    for (size_t i = 1; i < v.size(); ++i)
        if (!eq(v[0], v[i])) return;
    if (v.size() > 1) v.resize(1);
}

// Welder's column-vector matrix (translation in the last column) -> Imath's row-vector M44d.
AG::M44d toImath(const M4& m) {
    AG::M44d r;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) r[j][i] = m.m[i][j];
    return r;
}

AG::M44d cameraMatrix(const cam3d::Camera& c) {
    M4 m;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) m.m[i][j] = c.R.m[i][j];
        m.m[i][3] = c.C[i];
    }
    return toImath(m);
}

// A name safe in every reader: letters, digits and _, not starting with a digit.
std::string cleanName(const std::string& s) {
    std::string r;
    for (char ch : s) r += (std::isalnum((unsigned char)ch) || ch == '_') ? ch : '_';
    if (r.empty()) r = "item";
    if (std::isdigit((unsigned char)r[0])) r = "_" + r;
    return r;
}

Node* throughDots(Node* n) {
    std::set<Node*> seen;
    while (n && n->type == "Dot" && !seen.count(n)) {
        seen.insert(n);
        n = n->input(0);
    }
    return n;
}

std::string plural(size_t n, const char* one, const char* many) {
    return std::to_string(n) + " " + (n == 1 ? one : many);
}

}  // namespace

std::string Scene::summary() const {
    size_t cards = 0, other = 0;
    for (auto& m : meshes) (m.quad ? cards : other)++;
    std::vector<std::string> parts;
    if (!cameras.empty()) parts.push_back(plural(cameras.size(), "camera", "cameras"));
    if (cards) parts.push_back(plural(cards, "card", "cards"));
    if (other) parts.push_back(plural(other, "mesh", "meshes"));
    if (!points.empty()) parts.push_back(plural(points.size(), "point cloud", "point clouds"));
    std::string s;
    for (size_t i = 0; i < parts.size(); ++i) s += (i ? ", " : "") + parts[i];
    if (s.empty()) s = "nothing 3D";
    char b[64];
    if (frames > 1)
        std::snprintf(b, sizeof(b), ", frames %g-%g", firstFrame, firstFrame + frames - 1);
    else
        std::snprintf(b, sizeof(b), ", frame %g", firstFrame);
    return s + b;
}

std::vector<Node*> exportRoots(Comp& comp, Node* n) {
    std::vector<Node*> r;
    if (!n) return r;
    r.push_back(n);
    if (n->type == "VanishingCamera" || n->type == "Camera" || n->type == "CameraTracker") {
        for (auto& x : comp.nodes)
            if (x->type == "Scene3D" && !x->disabled() && throughDots(x->input(1)) == n) r.push_back(x.get());
    }
    return r;
}

Scene gather(Comp& comp, const std::vector<Node*>& roots, double first, double last, Engine* e) {
    Scene s;
    s.fps = comp.fps > 0 ? comp.fps : 24;
    first = std::round(first);
    last = std::max(first, std::round(last));
    s.firstFrame = first;
    s.frames = (int)(last - first) + 1;
    if (comp.format.width > 0 && comp.format.height > 0) s.aspect = (double)comp.format.height / comp.format.width;

    struct CamAcc {
        Node* node;
        CameraTrack t;
    };
    struct MeshAcc {
        Node* node;
        MeshTrack t;
    };
    std::vector<CamAcc> cams;
    std::vector<MeshAcc> meshes;
    std::map<Node*, size_t> camIndex;
    std::map<std::tuple<Node*, std::string, int>, size_t> meshIndex;
    std::set<std::pair<Node*, int>> pointsSeen;

    for (int k = 0; k < s.frames; ++k) {
        const double f = first + k;
        std::set<Node*> camsThisFrame;
        std::set<std::tuple<Node*, std::string, int>> meshesThisFrame;
        for (Node* root : roots) {
            geo::SceneData sd = geo::viewerScene(comp, root, f, e);
            for (auto& c : sd.cameras) {
                if (!c.node || camsThisFrame.count(c.node)) continue;
                camsThisFrame.insert(c.node);
                auto it = camIndex.find(c.node);
                if (it == camIndex.end()) {
                    if (k > 0) continue;  // appeared later: not part of the shot's scene
                    it = camIndex.emplace(c.node, cams.size()).first;
                    cams.push_back({c.node, {c.node->name, {}, 10000}});
                    if (c.node->type == "Scene3D") cams.back().t.farClip = c.node->params.num("far", f, 10000);
                }
                cams[it->second].t.samples.push_back(c.cam);
            }
            std::map<std::pair<Node*, std::string>, int> ordinal;
            for (auto& o : sd.objects) {
                if (!o.mesh || o.mesh->triangles() == 0) continue;
                const int ord = ordinal[{o.node, o.part}]++;
                auto key = std::make_tuple(o.node, o.part, ord);
                if (meshesThisFrame.count(key)) continue;
                meshesThisFrame.insert(key);
                auto it = meshIndex.find(key);
                if (it == meshIndex.end()) {
                    if (k > 0) continue;
                    it = meshIndex.emplace(key, meshes.size()).first;
                    MeshTrack t;
                    std::string nm = o.part.empty() ? (o.node ? o.node->name : "mesh") : o.part;
                    if (ord > 0) nm += "_" + std::to_string(ord + 1);
                    t.name = nm;
                    t.mesh = o.mesh;
                    t.quad = !o.part.empty() && o.node && o.node->type == "Scene3D";
                    meshes.push_back({o.node, std::move(t)});
                }
                meshes[it->second].t.samples.push_back(o.xform);
            }
            if (k == 0) {
                std::map<Node*, int> pord;
                for (auto& p : sd.points) {
                    const int ord = pord[p.node]++;
                    if (p.points.empty() || !pointsSeen.insert({p.node, ord}).second) continue;
                    std::string nm = (p.node ? p.node->name : std::string("points")) + "_points";
                    if (ord > 0) nm += "_" + std::to_string(ord + 1);
                    s.points.push_back({nm, p.points});
                }
            }
        }
        // a track that vanished on this frame (disabled / no longer solved) keeps its last value
        for (auto& c : cams)
            if (!camsThisFrame.count(c.node) && !c.t.samples.empty()) c.t.samples.push_back(c.t.samples.back());
        for (auto& [key, idx] : meshIndex)
            if (!meshesThisFrame.count(key) && !meshes[idx].t.samples.empty())
                meshes[idx].t.samples.push_back(meshes[idx].t.samples.back());
    }

    // a Scene3D showing its input's camera: that camera once, named after the camera node
    std::vector<bool> drop(cams.size(), false);
    for (size_t i = 0; i < cams.size(); ++i) {
        if (cams[i].node->type != "Scene3D") continue;
        for (size_t j = 0; j < cams.size(); ++j) {
            if (i == j || drop[j] || cams[j].t.samples.size() != cams[i].t.samples.size()) continue;
            bool same = true;
            for (size_t q = 0; q < cams[i].t.samples.size() && same; ++q)
                same = sameCam(cams[i].t.samples[q], cams[j].t.samples[q], 1e-9);
            if (same) {
                cams[j].t.farClip = cams[i].t.farClip;
                drop[i] = true;
                break;
            }
        }
    }
    for (size_t i = 0; i < cams.size(); ++i)
        if (!drop[i]) {
            collapse(cams[i].t.samples, [](const cam3d::Camera& a, const cam3d::Camera& b) { return sameCam(a, b); });
            s.cameras.push_back(std::move(cams[i].t));
        }
    for (auto& m : meshes) {
        collapse(m.t.samples, sameM4);
        s.meshes.push_back(std::move(m.t));
    }

    // unique, clean names (siblings under the archive's top)
    std::set<std::string> used;
    auto unique = [&used](std::string nm) {
        nm = cleanName(nm);
        std::string r = nm;
        for (int i = 2; used.count(r) || used.count(r + "Shape"); ++i) r = nm + "_" + std::to_string(i);
        used.insert(r);
        used.insert(r + "Shape");
        return r;
    };
    for (auto& c : s.cameras) c.name = unique(c.name);
    for (auto& m : s.meshes) m.name = unique(m.name);
    for (auto& p : s.points) p.name = unique(p.name);
    return s;
}

bool write(const std::string& path, const Scene& s, std::string* err) {
    try {
        AG::OArchive archive = Alembic::Abc::CreateArchiveWithInfo(Alembic::AbcCoreOgawa::WriteArchive(), path,
                                                                   std::string("Welder ") + STRATA_VERSION,
                                                                   "3D scene exported from Welder (Y up)", AG::MetaData());
        const double fps = s.fps > 0 ? s.fps : 24;
        const uint32_t animTs = archive.addTimeSampling(AG::TimeSampling(1.0 / fps, s.firstFrame / fps));
        AG::OObject top = archive.getTop();
        auto tsFor = [&](size_t samples) { return samples > 1 ? animTs : 0u; };

        for (auto& c : s.cameras) {
            if (c.samples.empty()) continue;
            const uint32_t ts = tsFor(c.samples.size());
            AG::OXform xf(top, c.name, ts);
            AG::OCamera cam(xf, c.name + "Shape", ts);
            for (auto& k : c.samples) {
                AG::XformSample xs;
                xs.setMatrix(cameraMatrix(k));
                xf.getSchema().set(xs);
                AG::CameraSample cs;
                cs.setFocalLength(k.focal);
                cs.setHorizontalAperture(k.haperture / 10.0);  // cm
                cs.setVerticalAperture((s.aspect > 0 ? k.haperture * s.aspect : k.vaperture) / 10.0);
                cs.setHorizontalFilmOffset(0);
                cs.setVerticalFilmOffset(0);
                cs.setLensSqueezeRatio(1);
                cs.setNearClippingPlane(k.nearClip);
                cs.setFarClippingPlane(c.farClip);
                cam.getSchema().set(cs);
            }
        }

        for (auto& m : s.meshes) {
            if (m.samples.empty() || !m.mesh) continue;
            const uint32_t ts = tsFor(m.samples.size());
            AG::OXform xf(top, m.name, ts);
            for (auto& x : m.samples) {
                AG::XformSample xs;
                xs.setMatrix(toImath(x));
                xf.getSchema().set(xs);
            }
            std::vector<AG::V3f> P;
            std::vector<int32_t> idx, counts;
            std::vector<AG::V2f> uv;
            std::vector<AG::N3f> N;
            if (m.quad) {
                // the unit card (size and placement are in the transform), one clockwise quad
                P = {AG::V3f(-0.5f, -0.5f, 0), AG::V3f(0.5f, -0.5f, 0), AG::V3f(0.5f, 0.5f, 0), AG::V3f(-0.5f, 0.5f, 0)};
                idx = {0, 3, 2, 1};
                counts = {4};
                uv = {AG::V2f(0, 0), AG::V2f(0, 1), AG::V2f(1, 1), AG::V2f(1, 0)};
                N.assign(4, AG::N3f(0, 0, 1));
            } else {
                const geo::Mesh& g = *m.mesh;
                std::map<std::tuple<float, float, float>, int32_t> weld;
                const size_t corners = g.P.size() / 3;
                const bool hasUV = g.UV.size() >= corners * 2, hasN = g.N.size() >= corners * 3;
                for (size_t t = 0; t < g.triangles(); ++t) {
                    counts.push_back(3);
                    for (int c : {0, 2, 1}) {  // clockwise
                        const size_t q = t * 3 + c;
                        auto key = std::make_tuple(g.P[q * 3], g.P[q * 3 + 1], g.P[q * 3 + 2]);
                        auto it = weld.find(key);
                        if (it == weld.end()) {
                            it = weld.emplace(key, (int32_t)P.size()).first;
                            P.emplace_back(g.P[q * 3], g.P[q * 3 + 1], g.P[q * 3 + 2]);
                        }
                        idx.push_back(it->second);
                        if (hasUV) uv.emplace_back(g.UV[q * 2], g.UV[q * 2 + 1]);
                        if (hasN) N.emplace_back(g.N[q * 3], g.N[q * 3 + 1], g.N[q * 3 + 2]);
                    }
                }
            }
            AG::OPolyMesh pm(xf, m.name + "Shape", 0);
            AG::OV2fGeomParam::Sample uvs;
            if (!uv.empty()) uvs = AG::OV2fGeomParam::Sample(AG::V2fArraySample(uv), AG::kFacevaryingScope);
            AG::ON3fGeomParam::Sample ns;
            if (!N.empty()) ns = AG::ON3fGeomParam::Sample(AG::N3fArraySample(N), AG::kFacevaryingScope);
            AG::OPolyMeshSchema::Sample ms(AG::V3fArraySample(P), AG::Int32ArraySample(idx), AG::Int32ArraySample(counts), uvs, ns);
            pm.getSchema().set(ms);
        }

        for (auto& p : s.points) {
            AG::OXform xf(top, p.name, 0);
            AG::XformSample identity;
            xf.getSchema().set(identity);
            AG::OPoints pts(xf, p.name + "Shape", 0);
            std::vector<AG::V3f> P;
            std::vector<uint64_t> ids;
            P.reserve(p.points.size());
            for (size_t i = 0; i < p.points.size(); ++i) {
                P.emplace_back((float)p.points[i].x, (float)p.points[i].y, (float)p.points[i].z);
                ids.push_back(i);
            }
            pts.getSchema().set(AG::OPointsSchema::Sample(AG::V3fArraySample(P), AG::UInt64ArraySample(ids)));
        }
        return true;
    } catch (const std::exception& ex) {
        if (err) *err = std::string("couldn't write the Alembic file: ") + ex.what();
        return false;
    }
}

}  // namespace strata::abcexport
