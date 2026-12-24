"""Tests for the worker's GeoGen task (image -> textured mesh). Needs numpy, PyTorch (the CPU build is
enough), Pillow and OpenCV; trimesh for the GLB check. TRELLIS.2, its CUDA helpers and a GPU aren't needed:
the bake (Welder's own UV rasteriser and sparse voxel sampling) is checked against known answers, and the
job's plumbing runs end to end with stand-ins for TRELLIS.2's pipeline and cumesh.
Run: python -m unittest tests/test_ml_geogen.py
"""

import json
import os
import shutil
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.join(HERE, "..", "ml")
sys.path.insert(0, ML)

try:
    import numpy as np
    import torch
    import cv2  # noqa: F401
    from PIL import Image
    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False

try:
    import trimesh  # noqa: F401
    HAVE_TRIMESH = True
except Exception:  # noqa: BLE001
    HAVE_TRIMESH = False


def dump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def touch(path):
    open(path, "w").close()


def box_mesh(lo=-0.3, hi=0.3):
    """An axis-aligned box as 12 triangles, each face its own UV cell (3 x 2 grid, two triangles a cell)."""
    c = np.array([[x, y, z] for x in (lo, hi) for y in (lo, hi) for z in (lo, hi)], np.float32)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    V, UV, F = [], [], []
    for i, q in enumerate(quads):
        cx, cy = (i % 3) / 3.0, (i // 3) / 2.0
        m = 0.02  # a margin inside each cell
        uvq = [(cx + m, cy + m), (cx + 1 / 3 - m, cy + m), (cx + 1 / 3 - m, cy + 0.5 - m), (cx + m, cy + 0.5 - m)]
        base = len(V)
        for k in range(4):
            V.append(c[q[k]])
            UV.append(uvq[k])
        F += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return np.array(V, np.float32), np.array(F, np.int64), np.array(UV, np.float32)


def shell_voxels(res, lo=-0.3, hi=0.3, origin=-0.5):
    """Voxels on the surface of the box (within 1.5 voxels of it), coloured by their position."""
    vs = 1.0 / res
    idx = np.stack(np.meshgrid(*[np.arange(res)] * 3, indexing="ij"), -1).reshape(-1, 3)
    p = (idx + 0.5) * vs + origin
    d_in = np.minimum(p - lo, hi - p).min(1)          # distance inside (negative: outside)
    d_out = np.maximum(np.maximum(lo - p, p - hi), 0).max(1)
    near = (np.abs(d_in) < 1.5 * vs) & (d_out < 1.5 * vs)
    idx, p = idx[near], p[near]
    col = (p - origin)  # 0..1 over the grid
    attrs = np.concatenate([col, np.full((len(p), 1), 0.25), np.full((len(p), 1), 0.75), np.ones((len(p), 1))], 1)
    return idx.astype(np.int32), attrs.astype(np.float32)


@unittest.skipUnless(HAVE, "needs numpy, torch, OpenCV and Pillow")
class TestBake(unittest.TestCase):
    def test_rasterize_two_triangles_cover_the_square(self):
        from strata_ml.tasks.geogen_bake import rasterize_uv
        uv = torch.tensor([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=torch.float32)
        f = torch.tensor([[0, 1, 2], [0, 2, 3]])
        fid, bary = rasterize_uv(uv, f, 32, max_candidates=300)  # (small budget: many chunks)
        self.assertTrue(bool((fid >= 0).all()))
        self.assertTrue(torch.allclose(bary.sum(-1), torch.ones(32, 32), atol=1e-5))
        # rows are top first: the bottom-right texel (v small, u big) is in triangle 0, the top-left in 1
        self.assertEqual(int(fid[31, 31]), 0)
        self.assertEqual(int(fid[0, 0]), 1)
        # barycentrics give back the texel's own uv
        y, x = 5, 20
        tri = uv[f[fid[y, x]]]
        u, v = (bary[y, x][:, None] * tri).sum(0).tolist()
        self.assertAlmostEqual(u, (x + 0.5) / 32, places=5)
        self.assertAlmostEqual(v, 1 - (y + 0.5) / 32, places=5)

    def test_rasterize_leaves_outside_empty(self):
        from strata_ml.tasks.geogen_bake import rasterize_uv
        uv = torch.tensor([[0.25, 0.25], [0.75, 0.25], [0.5, 0.75]], dtype=torch.float32)
        fid, _ = rasterize_uv(uv, torch.tensor([[0, 2, 1]]), 64)  # (clockwise: either winding works)
        cov = float((fid >= 0).float().mean())
        self.assertAlmostEqual(cov, 0.125, delta=0.01)  # the triangle's area
        self.assertEqual(int(fid[0, 0]), -1)

    def test_sample_sparse_is_trilinear(self):
        from strata_ml.tasks.geogen_bake import sample_sparse
        n = 8
        idx = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
        val = (idx[:, :1] + 0.5) + 2 * (idx[:, 1:2] + 0.5) + 3 * (idx[:, 2:3] + 0.5)  # linear in the centres
        perm = np.random.default_rng(0).permutation(len(idx))  # (order mustn't matter)
        q = torch.tensor([[2.3, 4.1, 5.7], [1.0, 1.0, 1.0], [6.5, 0.9, 3.2]], dtype=torch.float64)
        out, ws = sample_sparse(torch.tensor(val[perm], dtype=torch.float32), torch.tensor(idx[perm]), (n, n, n), q)
        want = q[:, 0] + 2 * q[:, 1] + 3 * q[:, 2]
        self.assertTrue(torch.allclose(out[:, 0].double(), want, atol=1e-4), (out[:, 0], want))
        self.assertTrue(bool((ws > 0.99).all()))

    def test_sample_sparse_missing_neighbours_and_reach(self):
        from strata_ml.tasks.geogen_bake import sample_sparse
        coords = torch.tensor([[3, 3, 3]])
        feats = torch.tensor([[7.0, 1.0]])
        # next to the only voxel: its value whatever the weights
        out, ws = sample_sparse(feats, coords, (8, 8, 8), torch.tensor([[3.9, 3.2, 3.4]], dtype=torch.float64))
        self.assertTrue(torch.allclose(out, feats))
        self.assertGreater(float(ws[0]), 0)
        # two voxels away: found by the reach search; four away with reach 2: nothing
        out, ws = sample_sparse(feats, coords, (8, 8, 8), torch.tensor([[5.6, 3.5, 3.5]], dtype=torch.float64))
        self.assertTrue(torch.allclose(out, feats))
        out, ws = sample_sparse(feats, coords, (8, 8, 8), torch.tensor([[7.9, 3.5, 3.5]], dtype=torch.float64), reach=2)
        self.assertEqual(float(ws[0]), 0.0)

    def test_bake_box_colours_follow_position(self):
        from strata_ml.tasks.geogen_bake import bake
        V, F, UV = box_mesh()
        res = 40
        coords, attrs = shell_voxels(res)
        size = 96
        maps, mask = bake(torch.tensor(V), torch.tensor(F), torch.tensor(UV), torch.tensor(attrs), torch.tensor(coords),
                          [-0.5, -0.5, -0.5], 1.0 / res, (res, res, res), size)
        self.assertEqual(maps.shape, (size, size, 6))
        self.assertGreater(mask.mean(), 0.6)  # the six cells, less their margins
        # every baked texel's colour is its surface point's position (0..1 over the grid), to a voxel or so
        from strata_ml.tasks.geogen_bake import rasterize_uv
        fid, bary = rasterize_uv(torch.tensor(UV), torch.tensor(F), size)
        hit = (fid >= 0).numpy() & mask
        tri = V[F[fid.numpy()[hit]]]
        pos = (tri * bary.numpy()[hit][:, :, None]).sum(1) + 0.5
        err = np.abs(maps[hit][:, :3] - pos).max(1)
        self.assertLess(float(np.percentile(err, 99)), 1.6 / res)
        self.assertTrue(np.allclose(maps[hit][:, 3], 0.25) and np.allclose(maps[hit][:, 4], 0.75))

    def test_fill_gutters_reaches_everywhere(self):
        from strata_ml.tasks.geogen_bake import fill_gutters
        img = np.zeros((64, 64, 3), np.float32)
        mask = np.zeros((64, 64), bool)
        img[10:20, 10:20] = [1, 0.5, 0.25]
        mask[10:20, 10:20] = True
        out = fill_gutters(img, mask)
        self.assertTrue(np.allclose(out[10:20, 10:20], [1, 0.5, 0.25]))
        self.assertTrue(np.allclose(out[21, 15], [1, 0.5, 0.25], atol=1e-5))  # grown from the island
        self.assertFalse((out == 0).all(2).any())                           # nothing left empty

    def test_axes(self):
        from strata_ml.tasks.geogen_bake import trellis_to_welder
        self.assertTrue(np.allclose(trellis_to_welder(np.array([[1, 2, 3]], np.float32)), [[1, 3, -2]]))

    def test_write_outputs(self):
        from strata_ml.tasks.geogen_bake import write_outputs, vertex_normals
        V, F, UV = box_mesh()
        maps = np.zeros((32, 32, 6), np.float32)
        maps[..., :3] = 0.5
        maps[..., 3], maps[..., 4], maps[..., 5] = 0.2, 0.6, 1.0
        mask = np.ones((32, 32), bool)
        d = tempfile.mkdtemp()
        try:
            layout = {"base_color": slice(0, 3), "metallic": slice(3, 4), "roughness": slice(4, 5), "alpha": slice(5, 6)}
            files, tex = write_outputs(d, "geogen", V, F, UV, vertex_normals(V, F), maps, mask, layout)
            with open(os.path.join(d, files["obj"]), encoding="utf-8") as f:
                obj = f.read()
            self.assertIn("mtllib geogen.mtl", obj)
            self.assertEqual(obj.count("\nf "), len(F))
            self.assertEqual(obj.count("\nvt "), len(UV))
            with open(os.path.join(d, files["mtl"]), encoding="utf-8") as f:
                self.assertIn("map_Kd geogen_basecolor.png", f.read())
            with Image.open(os.path.join(d, files["metallic_roughness"])) as im:
                mr = np.asarray(im)
            self.assertEqual(tuple(mr[0, 0]), (0, 153, 51))  # glTF: G roughness, B metallic
            self.assertAlmostEqual(float(tex[0, 0, 0]), 0.214, places=2)  # sRGB 0.5 -> linear
            self.assertEqual(float(tex[0, 0, 3]), 1.0)
            if HAVE_TRIMESH:
                self.assertIn("glb", files)
                self.assertGreater(os.path.getsize(os.path.join(d, files["glb"])), 1000)
        finally:
            shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------- the job, with stand-ins
FAKE_PIPE_LOG = {}


def fake_xatlas(uv_of):
    """xatlas's compiled module, as cumesh binds it: every patch comes back as it went in, with uv_of(vertices)."""
    class Atlas:
        def __init__(self):
            self.meshes, self.stopped = [], False

        def add_mesh(self, v, f, normals, uvs):
            assert v.dtype == torch.float32 and f.dtype == torch.int32 and v.is_contiguous() and f.is_contiguous()
            self.meshes.append((v.clone(), f.clone()))

        def _work(self, callback):
            for i in range(0, 101, 10):
                try:
                    callback("work", i)
                except Exception:  # (the binding swallows it and stops)
                    self.stopped = True
                    return

        def compute_charts(self, options, callback):
            self._work(callback)

        def pack_charts(self, options, callback):
            assert not self.stopped, "packed after a stop"
            self._work(callback)

        def get_mesh(self, i):
            v, f = self.meshes[i]
            return torch.arange(len(v)).int(), f, torch.as_tensor(uv_of(v)).float()

    m = types.ModuleType("cumesh._cumesh_xatlas")
    m.Atlas, m.ChartOptions, m.PackOptions = Atlas, types.SimpleNamespace, types.SimpleNamespace
    return m


def install_fakes():
    """Stand-ins for trellis2 (the pipeline: a box with position-coloured voxels) and cumesh (no simplifying;
    the box's own UV layout)."""
    V, F, UV = box_mesh()
    res = 32
    coords, attrs = shell_voxels(res)

    class Mesh:
        pass

    class Pipe:
        @classmethod
        def from_pretrained(cls, root, cfg_name):
            cfg = load(os.path.join(root, cfg_name))
            FAKE_PIPE_LOG["cfg"] = cfg
            FAKE_PIPE_LOG["root"] = root
            for k, v in cfg["args"]["models"].items():
                assert os.path.exists(os.path.join(root, v) + ".json"), (k, v)
            return cls()

        def to(self, device):
            FAKE_PIPE_LOG["device"] = str(device)

        def preprocess_image(self, image):
            FAKE_PIPE_LOG["image_mode"] = image.mode
            return image

        def run(self, image, seed=0, pipeline_type=None, **k):
            self.preprocess_image(image)
            FAKE_PIPE_LOG.update(seed=seed, pipeline_type=pipeline_type, sampler=k)
            m = Mesh()
            m.vertices = torch.tensor(V)
            m.faces = torch.tensor(F).int()
            m.coords = torch.tensor(coords)
            m.attrs = torch.tensor(attrs)
            m.origin = torch.tensor([-0.5, -0.5, -0.5])
            m.voxel_size = 1.0 / res
            m.voxel_shape = torch.Size([1, 6, res, res, res])
            m.layout = {"base_color": slice(0, 3), "metallic": slice(3, 4), "roughness": slice(4, 5), "alpha": slice(5, 6)}
            return [m]

    t2 = types.ModuleType("trellis2")
    pipes = types.ModuleType("trellis2.pipelines")
    pipes.Trellis2ImageTo3DPipeline = Pipe
    t2.pipelines = pipes
    sys.modules["trellis2"] = t2
    sys.modules["trellis2.pipelines"] = pipes

    class CuMesh:
        def init(self, v, f):
            self.v, self.f = v, f

        def read(self):
            return self.v, self.f

        def simplify(self, target, verbose=False):
            FAKE_PIPE_LOG.setdefault("simplify", []).append(target)

        def fill_holes(self, **k):
            pass

        remove_duplicate_faces = repair_non_manifold_edges = unify_face_orientations = lambda self: None

        def remove_small_connected_components(self, t):
            pass

        remove_degenerate_faces = lambda self: None

        def compute_charts(self, **k):
            pass

        def read_atlas_charts(self):  # one patch: the whole mesh
            n, m = len(V), len(F)
            return 1, torch.zeros(m), torch.arange(n), self.f, torch.tensor([0, n]), torch.tensor([0, m])

        def compute_vertex_normals(self):
            pass

        def read_vertex_normals(self):
            from strata_ml.tasks.geogen_bake import vertex_normals
            return torch.tensor(vertex_normals(V, F))

    cm = types.ModuleType("cumesh")
    cm.CuMesh = CuMesh
    cm._cumesh_xatlas = fake_xatlas(lambda vertices: UV)
    sys.modules["cumesh"] = cm
    sys.modules["cumesh._cumesh_xatlas"] = cm._cumesh_xatlas


@unittest.skipUnless(HAVE, "needs numpy, torch, OpenCV and Pillow")
class TestJob(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        self.job = os.path.join(self.home, "jobs", "k")
        os.makedirs(os.path.join(self.job, "in"))
        mdir = os.path.join(self.home, "models")
        # the downloads, as models.json lays them out
        t2 = os.path.join(mdir, "trellis2-4b")
        os.makedirs(os.path.join(t2, "ckpts"))
        models = {"sparse_structure_decoder": "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16",
                  "sparse_structure_flow_model": "ckpts/ss_flow_img_dit_1_3B_64_bf16",
                  "shape_slat_flow_model_512": "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16"}
        for v in models.values():
            if v.startswith("ckpts/"):
                for ext in (".json", ".safetensors"):
                    open(os.path.join(t2, v + ext), "w").close()
        dump({"name": "Trellis2ImageTo3DPipeline", "args": {
            "models": models, "image_cond_model": {"name": "DinoV3FeatureExtractor",
                                                   "args": {"model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m"}},
            "rembg_model": {"name": "BiRefNet", "args": {"model_name": "briaai/RMBG-2.0"}}}},
            os.path.join(t2, "pipeline.json"))
        ss = os.path.join(mdir, "trellis-image-ssdec", "ckpts")
        os.makedirs(ss)
        for ext in (".json", ".safetensors"):
            open(os.path.join(ss, "ss_dec_conv3d_16l8_fp16" + ext), "w").close()
        for m in ("trellis2-4b", "trellis-image-ssdec", "dinov3-vitl16", "birefnet"):
            os.makedirs(os.path.join(mdir, m), exist_ok=True)
            open(os.path.join(mdir, m, ".complete"), "w").close()
        install_fakes()
        FAKE_PIPE_LOG.clear()

    def tearDown(self):
        for m in ("trellis2", "trellis2.pipelines", "cumesh", "cumesh._cumesh_xatlas"):
            sys.modules.pop(m, None)
        shutil.rmtree(self.home, ignore_errors=True)

    def write_input(self, name, frame, arr, channels=("R", "G", "B", "A")):
        np.save(os.path.join(self.job, "in", f"{name}.{frame}.npy"), arr.astype(np.float32))
        return {"pattern": f"in/{name}.%d.npy", "frames": [frame], "width": arr.shape[1], "height": arr.shape[0],
                "channels": list(channels)}

    def ctx(self, inputs, params):
        dump({"task": "geogen", "params": params, "inputs": inputs}, os.path.join(self.job, "job.json"))
        from strata_ml.util import JobContext
        return JobContext(self.home, self.job)

    def run_job(self, inputs, params):
        from strata_ml.tasks import geogen
        geogen.DEVICE = "cpu"
        ctx = self.ctx(inputs, params)
        real = (torch.cuda.is_available, torch.cuda.get_device_properties, torch.cuda.get_device_name)
        torch.cuda.is_available = lambda: True
        torch.cuda.get_device_properties = lambda i: types.SimpleNamespace(total_memory=12 * 2**30)
        torch.cuda.get_device_name = lambda i: "Test GPU"
        try:
            return geogen.run_core(ctx, params), ctx
        finally:
            torch.cuda.is_available, torch.cuda.get_device_properties, torch.cuda.get_device_name = real
            geogen.DEVICE = "cuda"
            ctx.close()

    def test_job_end_to_end(self):
        img = np.zeros((40, 60, 4), np.float32)
        img[..., :3] = 0.18
        img[..., 3] = 0.0
        img[10:30, 20:40, 3] = 1.0  # a cut-out: its alpha is used, no BiRefNet
        inputs = {"img": self.write_input("img", 7, img)}
        r, ctx = self.run_job(inputs, {"quality": "Draft", "seed": 5, "texture_size": 256, "triangles": 5000, "steps": 12})
        self.assertEqual(FAKE_PIPE_LOG["pipeline_type"], "512")
        self.assertEqual(FAKE_PIPE_LOG["seed"], 5)
        self.assertEqual(FAKE_PIPE_LOG["sampler"]["shape_slat_sampler_params"], {"steps": 12})
        self.assertEqual(FAKE_PIPE_LOG["image_mode"], "RGBA")
        self.assertEqual(FAKE_PIPE_LOG["simplify"], [15000, 5000])
        self.assertEqual(r["cutout"], "alpha")
        self.assertTrue(r["low_vram"])  # 12 GB
        # every model points at the downloads: none at Hugging Face, and BiRefNet (MIT) instead of RMBG-2.0
        cfg = FAKE_PIPE_LOG["cfg"]["args"]
        self.assertEqual(cfg["rembg_model"]["args"]["model_name"], os.path.join(self.home, "models", "birefnet"))
        self.assertEqual(cfg["image_cond_model"]["args"]["model_name"], os.path.join(self.home, "models", "dinov3-vitl16"))
        self.assertTrue(cfg["models"]["sparse_structure_decoder"].startswith("../trellis-image-ssdec/"))
        self.assertTrue(cfg["low_vram"])
        out = os.path.join(self.job, "out")
        for k in ("obj", "mtl", "base_color", "metallic_roughness"):
            self.assertTrue(os.path.exists(os.path.join(self.job, r["files"][k])), k)
        self.assertEqual(r["mesh"], "out/geogen.obj")
        self.assertEqual(r["texture_frame"], 7)
        tex = np.load(os.path.join(out, "rgba.7.npy"))
        self.assertEqual(tex.shape, (256, 256, 4))
        self.assertEqual(r["outputs"]["rgba"]["frames"], [7])
        # +Y up: the box's corners came through the axis swap
        with open(os.path.join(out, "geogen.obj"), encoding="utf-8") as f:
            vs = [ln for ln in f if ln.startswith("v ")]
        self.assertEqual(len(vs), 24)
        self.assertEqual(r["triangles"], 12)

    def test_mask_input_and_birefnet(self):
        from strata_ml.tasks import geogen
        img = np.ones((20, 20, 4), np.float32) * 0.5  # solid alpha: nothing to use
        mask = np.zeros((10, 10, 4), np.float32)
        mask[3:7, 3:7, :] = 1.0                        # half size: resized to the image
        ctx = self.ctx({"img": self.write_input("img", 1, img), "mask": self.write_input("mask", 1, mask)}, {})
        pil, src, frame = geogen.input_image(ctx, {})
        self.assertEqual((pil.mode, src, frame), ("RGBA", "mask", 1))
        a = np.asarray(pil)[..., 3]
        self.assertEqual(a.shape, (20, 20))
        self.assertGreater(a[10, 10], 200)
        self.assertLess(a[0, 0], 10)
        ctx.close()
        ctx = self.ctx({"img": self.write_input("img", 1, img)}, {})
        pil, src, _ = geogen.input_image(ctx, {})
        self.assertEqual((pil.mode, src), ("RGB", ""))  # BiRefNet cuts it out
        ctx.close()
        empty = np.zeros((10, 10, 4), np.float32)
        ctx = self.ctx({"img": self.write_input("img", 1, img), "mask": self.write_input("mask", 1, empty)}, {})
        with self.assertRaises(RuntimeError):
            geogen.input_image(ctx, {})
        ctx.close()

    def test_vram_mode(self):
        from strata_ml.tasks.geogen import vram_mode
        self.assertFalse(vram_mode({}, 24.0))
        self.assertTrue(vram_mode({}, 16.0))
        self.assertTrue(vram_mode({"vram": "Low"}, 48.0))
        self.assertFalse(vram_mode({"vram": "Full"}, 8.0))

    def test_unknown_checkpoint_is_reported(self):
        from strata_ml.tasks import geogen
        p = os.path.join(self.home, "models", "trellis2-4b", "pipeline.json")
        cfg = load(p)
        cfg["args"]["models"]["tex_slat_decoder"] = "someone/else/ckpts/x"
        dump(cfg, p)
        ctx = self.ctx({}, {})
        with self.assertRaises(RuntimeError) as e:
            geogen.pipeline_config(ctx, True)
        self.assertIn("someone/else/ckpts/x", str(e.exception))
        ctx.close()

    def test_registered(self):
        from strata_ml.tasks import core_tasks, registry
        self.assertIn("geogen", registry())
        self.assertIn("geogen", core_tasks())
        models = load(os.path.join(ML, "strata_ml", "models.json"))["models"]
        from strata_ml.tasks.geogen import MODELS
        for m in MODELS:
            self.assertIn(m, models)
            self.assertNotIn("RMBG", models[m]["repo"])  # non-commercial: never



@unittest.skipUnless(HAVE, "needs numpy, torch, OpenCV and Pillow")
class UnwrapTest(unittest.TestCase):
    """UVs are unwrapped in small patches at a scale xatlas can see (#235: Ultra stalled there, thin
    triangles came back without a texture)."""

    def grid(self, n):
        x, y = np.meshgrid(np.arange(n), np.arange(n))
        v = np.stack([x, y, np.zeros_like(x)], -1).reshape(-1, 3).astype(np.float32) / n
        i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
        f = np.concatenate([np.stack([i, i + 1, i + n], 1), np.stack([i + 1, i + n + 1, i + n], 1)])
        return v, f

    def atlas(self):
        from strata_ml.tasks.geogen import XAtlas
        cm = types.ModuleType("cumesh")
        cm._cumesh_xatlas = fake_xatlas(lambda v: v[:, :2] / 1000)
        old = sys.modules.get("cumesh")
        sys.modules["cumesh"] = cm
        try:
            return XAtlas()
        finally:
            sys.modules.pop("cumesh")
            if old is not None:
                sys.modules["cumesh"] = old

    def test_every_face_once_in_small_patches(self):
        from strata_ml.tasks.geogen import unwrap_patches
        v, f = self.grid(40)
        labels = (f[:, 0] % 40 > 30).astype(int)
        a, seen = self.atlas(), []
        vmap, of, uv = unwrap_patches(a, v, f, labels, seen.append, cap=100)
        self.assertLessEqual(max(len(m[1]) for m in a.atlas.meshes), 100)
        area = [float(torch.linalg.cross(m[0][m[1][:, 1].long()] - m[0][m[1][:, 0].long()],
                                         m[0][m[1][:, 2].long()] - m[0][m[1][:, 0].long()]).norm(dim=1).min())
                for m in a.atlas.meshes]
        self.assertGreater(min(area), 1.0)  # (1000 units across, not one)
        key = lambda q: sorted(map(tuple, np.sort(q, 1).tolist()))
        self.assertEqual(key(vmap[of]), key(f))
        np.testing.assert_allclose(uv, v[vmap][:, :2] * 40 / 39, atol=1e-4)  # each corner keeps its own UV
        self.assertEqual((seen[0], round(seen[-1], 6)), (0.0, 1.0))
        self.assertEqual(seen, sorted(seen))

    def test_cancel_stops_it(self):
        from strata_ml.tasks.geogen import unwrap_patches
        v, f = self.grid(10)

        def stop(x):
            if x > 0.3:
                raise KeyboardInterrupt
        a = self.atlas()
        a.atlas._work = lambda cb: self._swallow(cb)
        with self.assertRaises(KeyboardInterrupt):
            unwrap_patches(a, v, f, np.zeros(len(f), int), stop)

    @staticmethod
    def _swallow(cb):
        for i in range(0, 101, 10):
            try:
                cb("work", i)
            except BaseException:  # noqa: BLE001
                return


class NvdiffrastPlaceholderTest(unittest.TestCase):
    """o_voxel's __init__ imports postprocess, which does `import nvdiffrast.torch as dr` at the top. Welder
    never installs nvdiffrast (non-commercial licence), so GeoGen puts a placeholder in its place (#210)."""

    def test_o_voxel_style_import_works_and_use_fails_clearly(self):
        from strata_ml import geogen_compat
        saved = {k: sys.modules.pop(k) for k in ("nvdiffrast", "nvdiffrast.torch") if k in sys.modules}
        tmp = tempfile.mkdtemp()
        try:
            pkg = os.path.join(tmp, "fake_o_voxel")
            os.makedirs(pkg)
            with open(os.path.join(pkg, "__init__.py"), "w") as f:
                f.write("from . import postprocess\n")
            with open(os.path.join(pkg, "postprocess.py"), "w") as f:
                f.write("import nvdiffrast.torch as dr\n\ndef to_glb():\n    return dr.RasterizeCudaContext()\n")
            sys.path.insert(0, tmp)
            real = geogen_compat.importlib.util.find_spec("nvdiffrast") is not None
            if not real:
                with self.assertRaises(ImportError):
                    import fake_o_voxel  # noqa: F401
                sys.modules.pop("fake_o_voxel", None)
                sys.modules.pop("fake_o_voxel.postprocess", None)
            geogen_compat.stub_nvdiffrast()
            import fake_o_voxel
            if not real:
                with self.assertRaisesRegex(ImportError, "non-commercial"):
                    fake_o_voxel.postprocess.to_glb()
                self.assertFalse(geogen_compat.stub_nvdiffrast())  # (already there: left alone)
        finally:
            sys.path.remove(tmp)
            for k in ("fake_o_voxel", "fake_o_voxel.postprocess", "nvdiffrast", "nvdiffrast.torch"):
                sys.modules.pop(k, None)
            sys.modules.update(saved)
            shutil.rmtree(tmp, ignore_errors=True)


@unittest.skipUnless(HAVE, "needs numpy, torch, OpenCV and Pillow")
class FastModelLoaderTest(unittest.TestCase):
    """The models are built without random initialisation and get their checkpoint's weights (#225);
    a checkpoint that leaves a weight out falls back to the usual build."""

    def test_loads_checkpoint_and_falls_back(self):
        try:
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("needs safetensors")
        from strata_ml.tasks.geogen import fast_model_loader

        class Net(torch.nn.Module):
            def __init__(self, width):
                super().__init__()
                self.a = torch.nn.Linear(width, width)
                self.b = torch.nn.Linear(width, 3)

        calls = []
        mod = types.ModuleType("fake_models")
        mod.Net = Net

        def original(path, **kwargs):
            calls.append(path)
            return Net(8)
        mod.from_pretrained = original
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "net")
            dump({"name": "Net", "args": {"width": 8}}, p + ".json")
            ref = Net(8)
            sd = {k: v.contiguous() for k, v in ref.state_dict().items()}
            save_file(sd, p + ".safetensors")
            fast_model_loader(mod)
            m = mod.from_pretrained(p)
            for k, v in sd.items():
                self.assertTrue(torch.equal(m.state_dict()[k], v), k)
            self.assertEqual(calls, [])
            self.assertTrue(torch.nn.init.kaiming_uniform_ is not None and Net(4).a.weight.abs().sum() > 0)  # init is back
            save_file({k: v for k, v in sd.items() if k != "b.bias"}, p + ".safetensors")
            mod.from_pretrained(p)
            self.assertEqual(calls, [p])
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
