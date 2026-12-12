"""GeoGen's texture bake and mesh writers: Welder's own code, no nvdiffrast.

TRELLIS.2 gives a dense triangle mesh plus a sparse voxel grid of PBR attributes (base colour, metallic,
roughness, alpha). Its own exporter (o_voxel.postprocess.to_glb) rasterises the new UV layout with NVIDIA's
nvdiffrast, whose licence allows non-commercial use only. This module does the same job with plain PyTorch
(GPU when there is one, CPU otherwise):

  rasterize_uv   which triangle (and where in it) covers each texel of the UV layout
  sample_sparse  trilinear interpolation in a sparse voxel grid (as flex_gemm's grid_sample_3d does)
  bake           both, giving the texture maps
  fill_gutters   pushes colours past the UV islands' edges, so filtering never shows the empty background

and writes the result as OBJ (+ MTL + PNG maps) and glTF binary (.glb, through trimesh when it's there).

Conventions: UVs as in OBJ / glTF texture space with v = 0 at the bottom of the image; images are stored
top row first. Positions in the GeoGen output are Welder's (+Y up), converted from TRELLIS's Z-up the same
way TRELLIS's own GLB export does: (x, y, z) -> (x, z, -y).
"""

import os

import numpy as np


# ---------------------------------------------------------------- rasterising the UV layout
def rasterize_uv(uv, faces, size, max_candidates=1 << 24):
    """uv: [V, 2] float tensor (0..1, v up), faces: [F, 3] long tensor, size: texture size in texels.
    Returns face_id [size, size] (long, -1 = empty) and bary [size, size, 3], rows top first.
    A texel belongs to a triangle when its centre is inside it (edges shared by two triangles go to one)."""
    import torch
    dev = uv.device
    faces = faces.long()
    # texel space: x right, y down, texel centres at integers
    px = uv[:, 0].double() * size - 0.5
    py = (1.0 - uv[:, 1].double()) * size - 0.5
    tx = px[faces]  # [F, 3]
    ty = py[faces]
    x0 = torch.ceil(tx.min(1).values).clamp(0, size - 1).long()
    x1 = torch.floor(tx.max(1).values).clamp(0, size - 1).long()
    y0 = torch.ceil(ty.min(1).values).clamp(0, size - 1).long()
    y1 = torch.floor(ty.max(1).values).clamp(0, size - 1).long()
    w = (x1 - x0 + 1).clamp_min(0)
    h = (y1 - y0 + 1).clamp_min(0)
    count = w * h
    # (triangles with no texel centre inside their box still cover none)
    face_id = torch.full((size * size,), -1, dtype=torch.long, device=dev)
    bary = torch.zeros((size * size, 3), dtype=torch.float32, device=dev)
    F = faces.shape[0]
    csum = torch.cumsum(count, 0)
    start = 0
    eps = 1e-9
    while start < F:
        base = int(csum[start - 1]) if start > 0 else 0
        # as many triangles as fit in the candidate budget (always at least one)
        end = int(torch.searchsorted(csum, torch.tensor(base + max_candidates, device=dev), right=True))
        end = max(end, start + 1)
        idx = torch.arange(start, end, device=dev)
        c = count[idx]
        n = int(c.sum())
        start = end
        if n == 0:
            continue
        tri = torch.repeat_interleave(idx, c)
        offs = torch.cumsum(c, 0) - c
        local = torch.arange(n, device=dev) - torch.repeat_interleave(offs, c)
        ww = w[tri]
        x = x0[tri] + local % ww
        y = y0[tri] + local // ww
        ax, ay = tx[tri, 0], ty[tri, 0]
        bx, by = tx[tri, 1], ty[tri, 1]
        cx, cy = tx[tri, 2], ty[tri, 2]
        xf, yf = x.double(), y.double()
        # barycentrics from the signed areas (either winding)
        area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        ok = area.abs() > eps
        area = torch.where(ok, area, torch.ones_like(area))
        l0 = ((bx - xf) * (cy - yf) - (cx - xf) * (by - yf)) / area
        l1 = ((cx - xf) * (ay - yf) - (ax - xf) * (cy - yf)) / area
        l2 = 1.0 - l0 - l1
        inside = ok & (l0 >= -1e-7) & (l1 >= -1e-7) & (l2 >= -1e-7)
        if not bool(inside.any()):
            continue
        lin = (y * size + x)[inside]
        face_id[lin] = tri[inside]
        bary[lin] = torch.stack([l0, l1, l2], 1)[inside].float()
    # a texel two triangles both claimed ends with one triangle's id but possibly the other's barycentrics:
    # recompute them from the winning triangle
    hit = face_id >= 0
    if bool(hit.any()):
        lin = torch.nonzero(hit).squeeze(1)
        tri = face_id[lin]
        xf = (lin % size).double()
        yf = (lin // size).double()
        ax, ay = tx[tri, 0], ty[tri, 0]
        bx, by = tx[tri, 1], ty[tri, 1]
        cx, cy = tx[tri, 2], ty[tri, 2]
        area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        area = torch.where(area.abs() > eps, area, torch.ones_like(area))
        l0 = ((bx - xf) * (cy - yf) - (cx - xf) * (by - yf)) / area
        l1 = ((cx - xf) * (ay - yf) - (ax - xf) * (cy - yf)) / area
        bary[lin] = torch.stack([l0, l1, 1.0 - l0 - l1], 1).float()
    return face_id.view(size, size), bary.view(size, size, 3)


# ---------------------------------------------------------------- sampling the voxel grid
def _keys(c, shape):
    W, H, D = shape
    return (c[:, 0].long() * H + c[:, 1].long()) * D + c[:, 2].long()


def sample_sparse(feats, coords, shape, q, chunk=1 << 22, reach=3):
    """Trilinear interpolation of a sparse voxel grid at points q.
    feats [N, C], coords [N, 3] (integer voxel indices), shape (W, H, D), q [M, 3] in voxel units
    (voxel i spans [i, i + 1), its value sits at its centre i + 0.5). Neighbours that aren't in the grid are
    left out and the weights of the rest renormalised, as flex_gemm's grid_sample_3d does.
    A point with no voxel among its 8 neighbours (the simplified mesh can sit a voxel or two off the surface
    the voxels hug) takes the nearest voxel within `reach` voxels, weighted by inverse distance.
    Returns values [M, C] and the summed weight [M] (0: no voxel within reach)."""
    import torch
    dev = feats.device
    keys = _keys(coords, shape)
    order = torch.argsort(keys)
    skeys = keys[order]
    W, H, D = shape
    offs = torch.tensor([[dx, dy, dz] for dx in (-0.5, 0.5) for dy in (-0.5, 0.5) for dz in (-0.5, 0.5)],
                        device=dev, dtype=q.dtype)
    out = torch.zeros((q.shape[0], feats.shape[1]), dtype=torch.float32, device=dev)
    wsum = torch.zeros((q.shape[0],), dtype=torch.float32, device=dev)
    lim = torch.tensor([W, H, D], device=dev)
    for s in range(0, q.shape[0], max(1, chunk // 8)):
        qq = q[s:s + max(1, chunk // 8)]
        nb = torch.floor(qq[:, None, :] + offs[None]).long()  # [m, 8, 3]
        wt = torch.prod((1 - torch.abs(nb.to(qq.dtype) + 0.5 - qq[:, None, :])).clamp_min(0), dim=-1)  # [m, 8]
        nbf = nb.reshape(-1, 3)
        inb = ((nbf >= 0) & (nbf < lim)).all(1)
        k = _keys(nbf.clamp_min(0), shape)
        pos = torch.searchsorted(skeys, k).clamp_max(max(0, skeys.numel() - 1))
        found = inb & (skeys[pos] == k) if skeys.numel() else torch.zeros_like(inb)
        idx = order[pos]
        w = torch.where(found, wt.reshape(-1).float(), torch.zeros_like(wt.reshape(-1).float()))
        v = w[:, None] * feats.index_select(0, idx).float()
        ws = w.view(-1, 8).sum(1)
        out[s:s + qq.shape[0]] = v.view(-1, 8, feats.shape[1]).sum(1) / ws.clamp_min(1e-12)[:, None]
        wsum[s:s + qq.shape[0]] = ws
    # misses: the voxels in growing shells around the point's own voxel
    for r in range(1, max(0, int(reach)) + 1):
        miss = torch.nonzero(wsum <= 0).squeeze(1)
        if miss.numel() == 0 or skeys.numel() == 0:
            break
        rng = torch.arange(-r, r + 1, device=dev)
        g = torch.stack(torch.meshgrid(rng, rng, rng, indexing="ij"), -1).reshape(-1, 3)
        g = g[(g.abs().max(1).values == r)]  # the shell only (inner ones were tried)
        for s0 in range(0, miss.numel(), max(1, chunk // g.shape[0])):
            mi = miss[s0:s0 + max(1, chunk // g.shape[0])]
            qq = q[mi]
            cell = torch.floor(qq).long()
            nb = (cell[:, None, :] + g[None]).reshape(-1, 3)
            inb = ((nb >= 0) & (nb < lim)).all(1)
            k = _keys(nb.clamp_min(0), shape)
            pos = torch.searchsorted(skeys, k).clamp_max(skeys.numel() - 1)
            found = inb & (skeys[pos] == k)
            d = torch.linalg.norm(nb.to(qq.dtype).view(-1, g.shape[0], 3) + 0.5 - qq[:, None, :], dim=-1).reshape(-1)
            w = torch.where(found, 1.0 / d.float().clamp_min(1e-3), torch.zeros_like(d.float()))
            v = w[:, None] * feats.index_select(0, order[pos]).float()
            ws = w.view(-1, g.shape[0]).sum(1)
            out[mi] = v.view(-1, g.shape[0], feats.shape[1]).sum(1) / ws.clamp_min(1e-12)[:, None]
            wsum[mi] = ws
    return out, wsum


# ---------------------------------------------------------------- the bake
def bake(vertices, faces, uv, attrs, coords, origin, voxel_size, shape, size, project=None):
    """Texture maps for a UV-mapped mesh from the attribute voxels.
    vertices [V, 3] (TRELLIS space), faces [F, 3], uv [V, 2]; attrs [N, C] / coords [N, 3] / shape (W, H, D):
    the voxels; origin (3) and voxel_size place them. `project`, when given, moves each texel's 3D point onto
    the original (dense) surface first (the simplified mesh lies a little off it): points [M, 3] -> [M, 3].
    Returns (maps [size, size, C] float32 numpy, mask [size, size] bool numpy), rows top first."""
    import torch
    face_id, bary = rasterize_uv(uv, faces, size)
    mask = face_id >= 0
    lin = torch.nonzero(mask.view(-1)).squeeze(1)
    fid = face_id.view(-1)[lin]
    b = bary.view(-1, 3)[lin]
    tri = vertices[faces.long()[fid]]  # [M, 3, 3]
    pts = (tri * b[:, :, None]).sum(1)
    if project is not None and pts.shape[0]:
        pts = project(pts)
    org = torch.as_tensor(origin, dtype=pts.dtype, device=pts.device)
    q = (pts - org) / float(voxel_size)
    vals, ws = sample_sparse(attrs, coords, shape, q)
    C = attrs.shape[1]
    maps = torch.zeros((size * size, C), dtype=torch.float32, device=attrs.device)
    good = ws > 0
    maps[lin[good]] = vals[good]
    m = torch.zeros(size * size, dtype=torch.bool, device=attrs.device)
    m[lin[good]] = True
    return maps.view(size, size, C).cpu().numpy(), m.view(size, size).cpu().numpy()


def fill_gutters(img, mask, passes=None):
    """Spread each texel's value into the empty texels around it (a pull-push dilation), so bilinear filtering
    and mip-maps never reach the empty background between UV islands. img [H, W, C] float, mask [H, W] bool."""
    import cv2
    img = img.astype(np.float32).copy()
    m = mask.astype(np.float32)
    H, W = mask.shape
    passes = passes if passes is not None else max(8, int(max(H, W) / 64))
    k = np.ones((3, 3), np.float32)
    for _ in range(passes):
        if m.min() > 0:
            break
        num = cv2.filter2D(img * m[..., None], -1, k, borderType=cv2.BORDER_REPLICATE)
        if num.ndim == 2:
            num = num[..., None]
        den = cv2.filter2D(m, -1, k, borderType=cv2.BORDER_REPLICATE)
        grow = (den > 0) & (m == 0)
        img[grow] = num[grow] / den[grow][:, None]
        m = np.where(grow, 1.0, m).astype(np.float32)
    if m.min() == 0:  # whatever is left (far from every island): the average colour
        avg = img[m > 0].mean(0) if (m > 0).any() else np.zeros(img.shape[2], np.float32)
        img[m == 0] = avg
    return img


# ---------------------------------------------------------------- coordinates
def trellis_to_welder(p):
    """TRELLIS is Z up; Welder (and glTF) +Y up: (x, y, z) -> (x, z, -y)."""
    p = np.asarray(p, np.float32)
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)


def vertex_normals(v, f):
    n = np.zeros_like(v, dtype=np.float64)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)
    for i in range(3):
        np.add.at(n, f[:, i], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / np.maximum(ln, 1e-20)).astype(np.float32)


# ---------------------------------------------------------------- writers
def to_png8(img):
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def write_png(path, img8):
    from PIL import Image
    img8 = np.asarray(img8)
    mode = {1: "L", 3: "RGB", 4: "RGBA"}[1 if img8.ndim == 2 else img8.shape[2]]
    Image.fromarray(img8 if img8.ndim == 2 or img8.shape[2] != 1 else img8[..., 0], mode).save(path)


def write_obj(path, v, f, uv, n, name="geogen", mtl=None):
    """A Wavefront OBJ with positions, UVs and normals sharing one index per corner (the layout is
    per-vertex already: seams are split vertices)."""
    with open(path, "w", encoding="utf-8", newline="\n") as o:
        o.write("# Welder GeoGen\n")
        if mtl:
            o.write(f"mtllib {os.path.basename(mtl)}\n")
        o.write(f"o {name}\n")
        o.write("".join(f"v {a:.6f} {b:.6f} {c:.6f}\n" for a, b, c in v))
        o.write("".join(f"vt {a:.6f} {b:.6f}\n" for a, b in uv))
        o.write("".join(f"vn {a:.5f} {b:.5f} {c:.5f}\n" for a, b, c in n))
        if mtl:
            o.write(f"usemtl {name}\n")
        ff = np.asarray(f, np.int64) + 1
        o.write("".join(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n" for a, b, c in ff))


def write_mtl(path, name, base_color_png, mr_png=None):
    with open(path, "w", encoding="utf-8", newline="\n") as o:
        o.write(f"newmtl {name}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nd 1\nillum 1\n")
        o.write(f"map_Kd {os.path.basename(base_color_png)}\n")
        if mr_png:  # (PBR extension lines most importers read: roughness in G, metallic in B)
            o.write(f"# glTF-style metallic (B) / roughness (G) map\nmap_Pr {os.path.basename(mr_png)}\n"
                    f"map_Pm {os.path.basename(mr_png)}\n")


def write_glb(path, v, f, uv, n, base_rgba8, mr8):
    """glTF binary with a metallic-roughness material (through trimesh). False when trimesh isn't there."""
    try:
        import trimesh
        from PIL import Image
    except ImportError:
        return False
    uv_gl = np.asarray(uv, np.float32)  # OBJ convention (v up): trimesh flips v for glTF when it exports
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(base_rgba8, "RGBA"),
        metallicRoughnessTexture=Image.fromarray(mr8, "RGB"),
        metallicFactor=1.0, roughnessFactor=1.0, alphaMode="OPAQUE", doubleSided=False)
    mesh = trimesh.Trimesh(vertices=v, faces=f, vertex_normals=n, process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uv_gl, material=material))
    mesh.export(path, file_type="glb")
    return True


def write_outputs(out_dir, name, v, f, uv, n, maps, mask, layout):
    """The OBJ / MTL / PNGs / GLB for a baked mesh. maps: [S, S, C] with `layout` naming channel slices
    (base_color, metallic, roughness, alpha). Returns {file kind: file name} and the base colour as linear
    RGBA float (for the node's texture output)."""
    from ..util import srgb_decode
    maps = fill_gutters(maps, mask)

    def ch(name_, default):
        s = layout.get(name_)
        return maps[..., s] if s is not None else np.full(maps.shape[:2] + (1,), default, np.float32)

    base = np.clip(ch("base_color", 0.8), 0, 1)
    if base.shape[2] == 1:
        base = np.repeat(base, 3, 2)
    alpha = np.ones(base.shape[:2] + (1,), np.float32)  # opaque: the voxels' alpha is almost always 1 and the
    # transparent bits it marks (glass) would need an alpha-blended material most viewers don't sort
    metallic = np.clip(ch("metallic", 0.0), 0, 1)
    rough = np.clip(ch("roughness", 0.5), 0, 1)
    base8 = to_png8(np.concatenate([base, alpha], 2))
    mr8 = to_png8(np.concatenate([np.zeros_like(rough), rough, metallic], 2))  # glTF: G roughness, B metallic
    files = {"base_color": f"{name}_basecolor.png", "metallic_roughness": f"{name}_metallic_roughness.png",
             "obj": f"{name}.obj", "mtl": f"{name}.mtl"}
    write_png(os.path.join(out_dir, files["base_color"]), base8)
    write_png(os.path.join(out_dir, files["metallic_roughness"]), mr8)
    write_mtl(os.path.join(out_dir, files["mtl"]), name, files["base_color"], files["metallic_roughness"])
    write_obj(os.path.join(out_dir, files["obj"]), v, f, uv, n, name=name, mtl=files["mtl"])
    if write_glb(os.path.join(out_dir, f"{name}.glb"), v, f, uv, n, base8, mr8):
        files["glb"] = f"{name}.glb"
    # (base colour is sRGB-encoded, as glTF has it; the node computes in linear light)
    linear = np.concatenate([srgb_decode(base), alpha], 2).astype(np.float32)
    return files, linear
