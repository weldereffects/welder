"""GeoGen: a textured 3D mesh from one image, with Microsoft's TRELLIS.2 (MIT code and weights).

TRELLIS.2 needs three compiled CUDA helpers (flex_gemm for its sparse convolutions, cumesh for mesh
clean-up and UV unwrapping, o_voxel for turning its voxels into a mesh; MIT, built by
.github/workflows/geogen-wheels.yml, cumesh without its NVIDIA-licensed BVH) built for one PyTorch, so it runs
in its own environment (venv-geogen, made by ML setup on NVIDIA PCs): the worker hands the job to that
Python (strata_ml.subtask), which runs run_core below. There is no CPU path: the sparse convolutions are
CUDA (Triton) only.

Licences: TRELLIS.2's own exporter bakes textures with nvdiffrast and its pipeline.json removes the
background with RMBG-2.0; both are non-commercial only. Welder uses neither: textures are baked by
geogen_bake (plain PyTorch) and the background is removed with BiRefNet (MIT), the model RMBG-2.0 is a
fine-tune of. The image encoder is DINOv3 (Meta's DINOv3 Licence: gated on Hugging Face).

The job: img (the picture; one frame, the one shown when Run was pressed) and an optional mask (white =
the object). Without a mask, the image's own alpha is used when it has one, else BiRefNet cuts the
object out. Outputs, in out/: <name>.obj / .mtl / _basecolor.png / _metallic_roughness.png, <name>.glb
when trimesh is there, and the base colour again as the "rgba" output (linear RGBA) the node shows.
"""

import contextlib
import json
import os
import shutil
import sys
import time

import numpy as np

MODEL_ID = "trellis2-4b"           # microsoft/TRELLIS.2-4B: pipeline.json + ckpts/
SSDEC_ID = "trellis-image-ssdec"   # microsoft/TRELLIS-image-large's sparse structure decoder, which TRELLIS.2 reuses
DINO_ID = "dinov3-vitl16"          # facebook/dinov3-vitl16-pretrain-lvd1689m (gated)
BIREFNET_ID = "birefnet"           # ZhengPeng7/BiRefNet (MIT)
MODELS = [MODEL_ID, SSDEC_ID, DINO_ID, BIREFNET_ID]

# Quality -> TRELLIS.2's pipeline type (voxel resolution of the shape)
PIPELINES = {"Draft": "512", "High": "1024_cascade", "Ultra": "1536_cascade"}

DEVICE = "cuda"  # (the tests run the plumbing on the CPU with stand-ins)

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(os.path.dirname(HERE), "vendor", "trellis2pkg")


# ---------------------------------------------------------------- the environment
def geogen_python(home):
    """The python of GeoGen's environment, if there is one."""
    p = os.environ.get("STRATA_ML_GEOGEN_PYTHON")
    if p and os.path.exists(p):
        return p
    if not home:
        return None
    for rel in (("venv-geogen", "Scripts", "python.exe"), ("venv-geogen", "bin", "python")):
        q = os.path.join(home, *rel)
        if os.path.exists(q):
            return q
    return None


def run(ctx, p):
    if ctx.input("img") is None:
        raise RuntimeError("connect an image to the img input")
    for m in MODELS:
        ctx.require_model(m)
    py = geogen_python(ctx.home)
    if not py:
        raise RuntimeError("GeoGen runs in its own Python environment (venv-geogen), which isn't set up: it needs an "
                           "NVIDIA GPU. On an NVIDIA PC click 'Update ML' in the ML worker row, then try again")
    from ..subtask import run_in
    ctx.progress(0.0, "starting GeoGen", force=True)
    return run_in(py, ctx, "geogen", p, extra_env={"HF_HUB_OFFLINE": "1"})


# ---------------------------------------------------------------- the job (GeoGen's environment)
def attention_backend():
    """flash-attn when it's installed, else xformers (TRELLIS.2's sparse attention has no plain-PyTorch path)."""
    import importlib.util
    if os.environ.get("ATTN_BACKEND"):
        return os.environ["ATTN_BACKEND"]
    if importlib.util.find_spec("flash_attn") is not None:
        return "flash_attn"
    return "xformers"


def input_image(ctx, p):
    """The picture as 8-bit sRGB RGBA (PIL) and where its alpha came from ("mask", "alpha" or "" = none: cut out)."""
    from PIL import Image
    from ..util import srgb_encode
    src = ctx.input("img")
    frame = int(p.get("frame", src.frames[0]))
    if frame not in src.frames:
        frame = src.frames[0]
    rgb = np.clip(srgb_encode(src.rgb(frame)), 0, 1)
    alpha, source = None, ""
    mask = ctx.input("mask")
    if mask is not None:
        mf = frame if frame in mask.frames else mask.frames[0]
        if p.get("mask_channel", "alpha") == "luminance" or "A" not in mask.channels:
            m = mask.rgb(mf) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        else:
            m = mask.alpha(mf)
        if m.shape != rgb.shape[:2]:
            m = np.asarray(Image.fromarray(np.clip(m, 0, 1).astype(np.float32), "F")
                           .resize((rgb.shape[1], rgb.shape[0]), Image.BILINEAR))
        alpha, source = m, "mask"
    elif "A" in src.channels and p.get("use_alpha", True):
        a = src.alpha(frame)
        if (a < 0.05).any() and (a > 0.8).any():  # a real cut-out (background and object), not a solid plate
            alpha, source = a, "alpha"
    if alpha is not None:
        rgba = np.concatenate([rgb, np.clip(alpha, 0, 1)[..., None]], 2)
        img = Image.fromarray((rgba * 255 + 0.5).astype(np.uint8), "RGBA")
        if not (np.asarray(img)[..., 3] > 204).any():
            raise RuntimeError("the mask is empty: nothing to turn into 3D")
    else:
        img = Image.fromarray((rgb * 255 + 0.5).astype(np.uint8), "RGB")
    return img, source, frame


def _rel_or_copy(path_no_ext, root):
    """A model file's path (without its .json / .safetensors) relative to root, for TRELLIS's loader, which
    joins it onto root. On another drive (Windows) it's copied under root instead."""
    try:
        rel = os.path.relpath(path_no_ext, root)
        if os.path.exists(os.path.join(root, rel) + ".json"):
            return rel.replace("\\", "/")
    except ValueError:
        pass
    dst = os.path.join(root, "welder-extra", os.path.basename(path_no_ext))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for ext in (".json", ".safetensors"):
        if not os.path.exists(dst + ext):
            shutil.copyfile(path_no_ext + ext, dst + ext)
    return "welder-extra/" + os.path.basename(path_no_ext)


def pipeline_config(ctx, low_vram):
    """TRELLIS.2's pipeline.json with every model pointed at the local downloads (and BiRefNet for the cut-out).
    Written next to it as welder-pipeline.json; returns (model folder, that file's name)."""
    from ..util import find_file
    root = ctx.require_model(MODEL_ID)
    with open(os.path.join(root, "pipeline.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    args = cfg["args"]
    for k, v in list(args.get("models", {}).items()):
        v = str(v).replace("\\", "/")
        if os.path.exists(os.path.join(root, v + ".json")):
            continue
        parts = v.split("/")
        if len(parts) >= 3:  # "<org>/<repo>/<path in repo>": another repository's checkpoint
            repo = "/".join(parts[:2])
            if repo.lower() == "microsoft/trellis-image-large":
                d = ctx.require_model(SSDEC_ID)
                rel = "/".join(parts[2:])
                hit = find_file(d, rel + ".json")
                base = hit[:-len(".json")] if hit else os.path.join(d, rel)
                if not os.path.exists(base + ".safetensors"):
                    raise RuntimeError(f"TRELLIS.2 needs {v}, which isn't in the {SSDEC_ID} download: download it again")
                args["models"][k] = _rel_or_copy(base, root)
                continue
        raise RuntimeError(f"TRELLIS.2's pipeline.json names a checkpoint Welder doesn't download ({v}): this "
                           "version of the model isn't supported yet")
    args["image_cond_model"]["args"]["model_name"] = ctx.require_model(DINO_ID)
    args["rembg_model"] = {"name": "BiRefNet", "args": {"model_name": ctx.require_model(BIREFNET_ID)}}
    args["low_vram"] = bool(low_vram)
    name = "welder-pipeline.json"
    tmp = os.path.join(root, name + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    os.replace(tmp, os.path.join(root, name))
    return root, name


def vram_mode(p, total_gb):
    """Keep every model on the GPU (fast) or move each to the GPU only for its step (TRELLIS.2's low-VRAM mode)."""
    mode = p.get("vram", "Auto")
    if mode == "Low":
        return True
    if mode == "Full":
        return False
    return total_gb < 23.0


@contextlib.contextmanager
def _no_weight_init():
    """torch.nn.init does nothing while the models are built: their checkpoints overwrite the weights anyway.
    Five 1.3B-parameter transformers drew random weights on the CPU first, which took minutes with nothing
    happening on the disk or the GPU (#225). 1.3B: 15 s -> 0.7 s here."""
    import torch.nn.init as I
    names = ("uniform_", "normal_", "trunc_normal_", "xavier_uniform_", "xavier_normal_", "kaiming_uniform_",
             "kaiming_normal_", "constant_", "zeros_", "ones_", "orthogonal_", "eye_", "dirac_", "sparse_")
    saved = {n: getattr(I, n) for n in names if hasattr(I, n)}
    try:
        for n in saved:
            setattr(I, n, lambda t, *a, **k: t)
        yield
    finally:
        for n, f in saved.items():
            setattr(I, n, f)


def fast_model_loader(models_module, log=None):
    """Swap trellis2.models.from_pretrained for one that builds each model without random initialisation
    and loads its checkpoint. A checkpoint that leaves a weight out (its load is strict=False) would leave
    that weight unset, so that model is built again the usual way."""
    import json as _json
    original = models_module.from_pretrained

    def from_pretrained(path, **kwargs):
        if not (os.path.exists(f"{path}.json") and os.path.exists(f"{path}.safetensors")):
            return original(path, **kwargs)
        from safetensors.torch import load_file
        with open(f"{path}.json", encoding="utf-8") as f:
            config = _json.load(f)
        cls = getattr(models_module, config["name"])
        with _no_weight_init():
            model = cls(**config["args"], **kwargs)
        missing, _ = model.load_state_dict(load_file(f"{path}.safetensors"), strict=False)
        params = {n for n, _ in model.named_parameters()}
        if any(m in params for m in missing):
            if log:
                log(f"GeoGen: {os.path.basename(path)} leaves {len(missing)} weights out: built with initialisation")
            return original(path, **kwargs)
        return model

    models_module.from_pretrained = from_pretrained
    return original


def _progress_hooks(ctx, pipe):
    """Progress through the pipeline's stages (each sampler runs for a while with no other sign of life)."""
    stages = [("preprocess_image", 0.03, "cutting out the object"), ("get_cond", 0.06, "reading the image"),
              ("sample_sparse_structure", 0.10, "sampling the rough shape"),
              ("sample_shape_slat", 0.30, "sampling the detailed shape"),
              ("sample_shape_slat_cascade", 0.30, "sampling the detailed shape"),
              ("sample_tex_slat", 0.55, "sampling the materials"), ("decode_latent", 0.75, "decoding the mesh")]
    for name, frac, label in stages:
        fn = getattr(pipe, name, None)
        if fn is None:
            continue

        def wrap(*a, _fn=fn, _frac=frac, _label=label, **k):
            ctx.check()
            ctx.progress(_frac, _label, force=True)
            return _fn(*a, **k)
        setattr(pipe, name, wrap)


# xatlas grows charts triangle by triangle, looking at the whole patch each time: a patch of 200,000 triangles
# takes minutes, a million never seemed to end (#235). In patches of this many the time follows the triangles.
MAX_PATCH = 2000


def split_patches(centres, labels, cap=MAX_PATCH):
    """The faces of each label as index arrays of at most `cap`: larger ones are halved across their longest side."""
    order = np.argsort(labels, kind="stable")
    ends = np.flatnonzero(np.diff(labels[order])) + 1
    todo, out = list(np.split(order, ends))[::-1], []
    while todo:
        f = todo.pop()
        if len(f) <= cap:
            if len(f):
                out.append(f)
            continue
        c = centres[f]
        axis = int(np.argmax(c.max(0) - c.min(0)))
        half = len(f) // 2
        k = np.argpartition(c[:, axis], half)
        todo += [f[k[half:]], f[k[:half]]]
    return out


def unwrap_patches(atlas, vertices, faces, labels, progress=None, cap=MAX_PATCH):
    """UVs for a mesh already cut into patches (labels: one per face), with xatlas. progress(fraction) is called
    along the way; what it raises stops the work. Returns the source vertex of each new vertex, faces, uvs."""
    import torch
    # xatlas gives no UVs to a triangle under about 1e-7 in area, whatever the mesh's size. TRELLIS.2's object is
    # one unit across, so its thin triangles were under that, and their texture was one smeared texel.
    scale = 1000.0 / max(float((vertices.max(0) - vertices.min(0)).max()), 1e-9)
    big = (vertices * scale).astype(np.float32)
    maps = []
    for f in split_patches(vertices[faces].mean(1), labels, cap):
        used, local = np.unique(faces[f], return_inverse=True)
        atlas.add_mesh(torch.from_numpy(big[used]), torch.from_numpy(local.reshape(-1, 3).astype(np.int32)))
        maps.append(used)
    stopped = []

    def watch(first, share):
        def callback(_category, percent):
            try:
                if progress:
                    progress(first + share * percent / 100.0)
            except BaseException as e:  # (xatlas stops when its callback raises, but swallows what)
                stopped.append(e)
                raise
        return callback

    atlas.compute_charts(watch(0.0, 0.8))
    if not stopped:
        atlas.pack_charts(watch(0.8, 0.2))
    if stopped:
        raise stopped[0]
    vmaps, out_faces, uvs, n = [], [], [], 0
    for i, used in enumerate(maps):
        vmap, x_faces, x_uvs = (np.asarray(t) for t in atlas.get_mesh(i))
        vmaps.append(used[vmap])
        out_faces.append(x_faces + n)
        uvs.append(x_uvs)
        n += len(vmap)
    return np.concatenate(vmaps), np.concatenate(out_faces), np.concatenate(uvs)


class XAtlas:
    """cumesh's xatlas, with a progress callback of our own (its Python wrapper only prints a bar)."""

    def __init__(self):
        from cumesh import _cumesh_xatlas
        self.x = _cumesh_xatlas
        self.atlas = _cumesh_xatlas.Atlas()

    def add_mesh(self, vertices, faces):
        self.atlas.add_mesh(vertices, faces, None, None)

    def compute_charts(self, callback):
        self.atlas.compute_charts(self.x.ChartOptions(), callback)

    def pack_charts(self, callback):
        o = self.x.PackOptions()
        o.bilinear, o.rotate_charts, o.rotate_charts_to_axis = True, True, True
        self.atlas.pack_charts(o, callback)

    def get_mesh(self, i):
        return self.atlas.get_mesh(i)


def uv_unwrap(cm, ctx=None):
    """cumesh's uv_unwrap (patches on the GPU, then xatlas) with unwrap_patches in place of its xatlas part."""
    import torch
    cm.remove_degenerate_faces()
    cm.compute_charts(threshold_cone_half_angle_rad=float(np.radians(90.0)), refine_iterations=0, global_iterations=1,
                      smooth_strength=1)
    v, _ = cm.read()
    _, _, chart_vmap, chart_faces, _, face_offset = cm.read_atlas_charts()
    faces = chart_vmap.long()[chart_faces.long()].cpu().numpy()
    face_offset = face_offset.long().cpu().numpy()
    labels = np.repeat(np.arange(len(face_offset) - 1), np.diff(face_offset))
    progress = (lambda x: ctx.progress(0.85 + 0.05 * x, f"unwrapping UVs, {100 * x:.0f}%")) if ctx else None
    vmap, of, ouv = unwrap_patches(XAtlas(), v.cpu().numpy(), faces, labels, progress)
    vmap = torch.from_numpy(vmap)
    return v.cpu()[vmap], torch.from_numpy(of), torch.from_numpy(ouv), vmap


def clean_and_unwrap(mesh, target, ctx=None):
    """TRELLIS.2's dense mesh -> a lighter, cleaned, UV-unwrapped one (cumesh on the GPU; the same steps as its
    to_glb without remeshing; its BVH, which that uses to move texels back onto the dense surface, is left
    out of Welder's cumesh build for its licence: the bake takes the nearest voxels instead). Returns the new
    mesh's vertices, faces, uvs and normals."""
    import cumesh
    v = mesh.vertices.to(DEVICE)
    f = mesh.faces.to(DEVICE)
    cm = cumesh.CuMesh()
    cm.init(v, f)
    cm.fill_holes(max_hole_perimeter=3e-2)
    v0, f0 = cm.read()
    if ctx:
        ctx.progress(0.80, f"simplifying {int(f0.shape[0]):,} triangles to {target:,}", force=True)
    cm.simplify(target * 3, verbose=False)
    for final in (False, True):
        cm.remove_duplicate_faces()
        cm.repair_non_manifold_edges()
        cm.remove_small_connected_components(1e-5)
        cm.fill_holes(max_hole_perimeter=3e-2)
        if not final:
            cm.simplify(target, verbose=False)
    cm.unify_face_orientations()
    if ctx:
        ctx.progress(0.85, "unwrapping UVs", force=True)
    t0 = time.time()
    ov, of, ouv, vmap = uv_unwrap(cm, ctx)
    if ctx:
        ctx.log(f"GeoGen: UVs for {int(of.shape[0]):,} triangles in {time.time() - t0:.0f} s")
    cm.compute_vertex_normals()
    normals = cm.read_vertex_normals()[vmap.long().to(v0.device)]
    return ov.to(DEVICE).float(), of.to(DEVICE).long(), ouv.to(DEVICE).float(), normals.float()


def run_core(ctx, p):
    t0 = time.time()
    if ctx.input("img") is None:
        raise RuntimeError("connect an image to the img input")
    for m in MODELS:
        ctx.require_model(m)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["ATTN_BACKEND"] = attention_backend()
    os.environ.setdefault("SPARSE_CONV_BACKEND", "flex_gemm")
    from ..device import torch_problem
    broken = torch_problem()
    if broken:
        raise RuntimeError(f"{broken} in GeoGen's environment (venv-geogen): click 'Update ML' in the ML worker row to "
                           "reinstall it, then try again")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GeoGen needs an NVIDIA GPU (CUDA): TRELLIS.2's sparse 3D convolutions have no CPU or "
                           "AMD / Intel path")
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    quality = p.get("quality", "High")
    ptype = PIPELINES.get(quality, "1024_cascade")
    low_vram = vram_mode(p, total_gb)
    image, alpha_from, frame = input_image(ctx, p)
    ctx.log(f"GeoGen: {quality} ({ptype}), {'low-VRAM' if low_vram else 'full-VRAM'} mode on "
            f"{torch.cuda.get_device_name(0)} ({total_gb:.0f} GB), attention {os.environ['ATTN_BACKEND']}, "
            f"cut-out from {alpha_from or 'BiRefNet'}")

    if VENDOR not in sys.path:
        sys.path.insert(0, VENDOR)
    ctx.progress(0.01, "loading TRELLIS.2", force=True)
    root, cfg_name = pipeline_config(ctx, low_vram)
    from ..geogen_compat import stub_nvdiffrast
    stub_nvdiffrast()  # (o_voxel imports it for an exporter Welder doesn't use; see geogen_compat)
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    try:
        import trellis2.models as t2models
    except ImportError:
        t2models = None
    if t2models is not None and hasattr(t2models, "from_pretrained"):
        fast_model_loader(t2models, ctx.log)
    t0 = time.time()
    pipe = Trellis2ImageTo3DPipeline.from_pretrained(root, cfg_name)
    ctx.log(f"GeoGen: TRELLIS.2 loaded in {time.time() - t0:.0f} s")
    pipe.to(torch.device(DEVICE))
    _progress_hooks(ctx, pipe)
    steps = int(p.get("steps", 0))
    sp = {"steps": steps} if steps > 0 else {}
    seed = int(p.get("seed", 0)) % 2147483648
    with torch.inference_mode():
        meshes = pipe.run(image, seed=seed, pipeline_type=ptype, sparse_structure_sampler_params=dict(sp),
                          shape_slat_sampler_params=dict(sp), tex_slat_sampler_params=dict(sp))
    mesh = meshes[0]
    del pipe
    torch.cuda.empty_cache()
    ctx.check()

    target = int(np.clip(int(p.get("triangles", 200000)), 1000, 2000000))
    size = int(p.get("texture_size", 2048))
    size = size if size in (256, 512, 1024, 2048, 4096) else 2048
    with torch.inference_mode():
        ov, of, ouv, onrm = clean_and_unwrap(mesh, target, ctx)
        ctx.progress(0.90, f"baking {size}x{size} textures", force=True)
        from .geogen_bake import bake
        shape = tuple(int(s) for s in tuple(mesh.voxel_shape)[-3:])
        maps, mask = bake(ov, of, ouv, mesh.attrs.float(), mesh.coords[:, -3:].int(), mesh.origin.tolist(),
                          mesh.voxel_size, shape, size)
    ctx.check()
    ctx.progress(0.96, "writing the mesh", force=True)
    from .geogen_bake import trellis_to_welder, write_outputs
    name = "geogen"
    v = trellis_to_welder(ov.cpu().numpy())
    n = trellis_to_welder(onrm.cpu().numpy())
    files, texture = write_outputs(ctx.out_dir, name, v, of.cpu().numpy(), ouv.cpu().numpy(), n, maps, mask,
                                   mesh.layout)
    ctx.write_frame("rgba", frame, texture)  # (Welder converts "rgba" outputs to the working space)
    secs = time.time() - t0
    tris = int(of.shape[0])
    return ctx.result(message=f"{tris:,} triangles, {size}px textures, {secs:.0f} s", mesh=f"out/{files['obj']}",
                      files={k: f"out/{x}" for k, x in files.items()}, triangles=tris, vertices=int(v.shape[0]),
                      texture_frame=frame, texture_size=size, quality=quality, seed=seed, cutout=alpha_from or "birefnet",
                      low_vram=low_vram, seconds=round(secs, 1))
