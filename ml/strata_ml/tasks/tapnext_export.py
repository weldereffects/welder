"""TAPNext++ checkpoint -> ONNX, one frame per run with the recurrent state as plain tensors.

The AITracker node (src/nodes/ai_tracker) runs TAPNext++ natively through ONNX Runtime, one frame at
a time: each run takes the frame, the query points and the state the last run left, and gives the
points' positions and visibility on that frame and the state for the next. Google publishes the
model as a PyTorch checkpoint only, so this converts it, once, on the user's machine (it needs the
ML worker's torch; the result needs no Python).

The graph ("Welder TAPNext step", see TrackerContract in src/nodes/ai_tracker/models/TapNextTracker.h):

  inputs
    frame           float32 [1, S, S, 3]     RGB in [-1, 1] (display-referred, stretched to S x S)
    query_points    float32 [1, Q, 3]        (t, y, x): t = the query's step - this step (0 on the
                                             seed frame, negative after), y / x in model space
                                             (0..256 whatever S is, (0, 0) the top-left corner)
    first_step      float32 [1]              1 on the seed frame (no state yet), else 0
    lru_state_in    float32 [12, N, 768]     N = (S / 8)^2 + Q; zeros on the seed frame
    conv_state_in   float32 [12, N, 3, 768]
  outputs
    tracks          float32 [1, Q, 2]        (x, y) in model space
    visible_logits  float32 [1, Q]           > 0: visible
    lru_state_out   float32 [12, N, 768]     feed back as lru_state_in on the next frame
    conv_state_out  float32 [12, N, 3, 768]

S is 256 (Fast) or 512 (High: the checkpoint fine-tuned at 512). The 12 layers' RG-LRU and causal
conv states are stacked into the two state tensors. The seed frame differs from the others only in
the RG-LRU's input normalisation (reset at the sequence start), which first_step selects, so one
graph serves every frame.

  python -m strata_ml.tasks.tapnext_export --ckpt tapnextpp_ckpt.pt --size 256 --out tapnextpp_256.onnx

install() is the ML panel's download for the "tapnextpp-256" / "tapnextpp-512" models (models.json
"installer": "tapnext"): Google's checkpoint is fetched, converted in a separate process (the export
needs several GB of memory, given back when it ends), checked against PyTorch and deleted; ONNX Runtime
(the native library, no Python) goes into <ML home>/onnxruntime for the node to load.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

MODEL_SPACE = 256
LAYERS = 12
WIDTH = 768
CONV_TAPS = 3  # the causal conv's temporal width (4) - 1
CONTRACT = "welder-tapnext-step-1"

ORT_VERSION = "1.32.0"
ORT_URL = "https://github.com/microsoft/onnxruntime/releases/download/v{v}/{name}"

CHECKPOINTS = {
    256: "https://storage.googleapis.com/dm-tapnet/tapnextpp/tapnextpp_ckpt.pt",
    512: "https://storage.googleapis.com/gresearch/tapnextpp/tapnextpp_512.ckpt",
}


def build_step_model(ckpt_path: str):
    import torch
    from torch import nn

    from ..vendor.tapnext import tapnext_lru_modules as lru
    from ..vendor.tapnext import tapnext_torch

    inner = tapnext_torch.TAPNext(image_size=(MODEL_SPACE, MODEL_SPACE))
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ck.get("state_dict", ck)
    sd = {k.removeprefix("tapnext."): v for k, v in sd.items()}
    inner.load_state_dict(sd)
    inner.eval()

    rglrus = [m for m in inner.modules() if isinstance(m, lru.RGLRU)]
    assert len(rglrus) == LAYERS, len(rglrus)

    # The RG-LRU with the sequence-start reset taken from a tensor (first_step) instead of from
    # whether a cache was passed: otherwise the same maths as the vendored forward.
    def rglru_forward(self, x, cache=None, use_linear_scan=True):
        gate_x = torch.sigmoid(self.input_gate(x))
        gate_a = torch.sigmoid(self.a_gate(x))
        log_a = -8.0 * gate_a * nn.functional.softplus(self.a_param)
        a = torch.exp(log_a)
        a_square = torch.exp(2 * log_a)
        gated_x = x * gate_x
        reset = self._welder_first.reshape(1, 1, 1)
        multiplier = reset + (1 - reset) * torch.sqrt(1 - a_square)
        normalized_x = gated_x * multiplier.type(x.dtype)
        y = a.type(torch.float32) * cache[:, None] + normalized_x.type(torch.float32)
        return y.type(x.dtype), y[:, -1]

    for m in rglrus:
        m.forward = rglru_forward.__get__(m, lru.RGLRU)

    # The ViT blocks' attention, written with -1 for the token count: the traced
    # nn.MultiheadAttention bakes the example's token count into its reshapes, which would tie the
    # exported file to one number of points. Same maths (no dropout, no mask, batch first).
    def mha_forward(self, query, key, value, need_weights=False, **kwargs):
        b, _, c = query.shape
        h = self.num_heads
        qkv = nn.functional.linear(query, self.in_proj_weight, self.in_proj_bias)
        qkv = qkv.reshape(b, -1, 3, h, c // h).permute(2, 0, 3, 1, 4)
        o = nn.functional.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        o = o.transpose(1, 2).reshape(b, -1, c)
        return self.out_proj(o), None

    mhas = [m for m in inner.modules() if isinstance(m, nn.MultiheadAttention)]
    assert len(mhas) == LAYERS and all(m.batch_first and m._qkv_same_embed_dim for m in mhas), len(mhas)
    for m in mhas:
        m.forward = mha_forward.__get__(m, nn.MultiheadAttention)

    class Step(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, frame, query_points, first_step, lru_state_in, conv_state_in):
            for m in rglrus:
                m._welder_first = first_step
            caches = [
                lru.RecurrentBlockCache(rg_lru_state=lru_state_in[i], conv1d_state=conv_state_in[i])
                for i in range(LAYERS)
            ]
            state = tapnext_torch.TAPNextTrackingState(step=0, query_points=query_points, hidden_state=caches)
            tracks, _, vis_logits, new_state = self.model(video=frame[:, None], query_points=query_points, state=state)
            tracks_xy = torch.flip(tracks[:, 0], dims=[-1])  # [1, Q, 2] (y, x) -> (x, y)
            lru_out = torch.stack([c.rg_lru_state for c in new_state.hidden_state])
            conv_out = torch.stack([c.conv1d_state for c in new_state.hidden_state])
            return tracks_xy, vis_logits[:, 0, :, 0], lru_out, conv_out

    return Step(inner).eval(), inner


def export(ckpt_path: str, size: int, out_path: str, opset: int = 17, check: bool = True) -> dict:
    import torch

    step, _ = build_step_model(ckpt_path)
    torch.backends.mha.set_fastpath_enabled(False)  # (the fused attention kernel has no ONNX form)
    q = 2
    n = (size // 8) ** 2 + q
    args = (
        torch.zeros(1, size, size, 3),
        torch.tensor([[[0.0, 128.0, 128.0], [0.0, 64.0, 200.0]]]),
        torch.ones(1),
        torch.zeros(LAYERS, n, WIDTH),
        torch.zeros(LAYERS, n, CONV_TAPS, WIDTH),
    )
    names_in = ["frame", "query_points", "first_step", "lru_state_in", "conv_state_in"]
    names_out = ["tracks", "visible_logits", "lru_state_out", "conv_state_out"]
    dyn = {
        "query_points": {1: "Q"},
        "lru_state_in": {1: "N"},
        "conv_state_in": {1: "N"},
        "tracks": {1: "Q"},
        "visible_logits": {1: "Q"},
        "lru_state_out": {1: "N"},
        "conv_state_out": {1: "N"},
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".part"
    with torch.no_grad():
        torch.onnx.export(step, args, tmp, input_names=names_in, output_names=names_out, dynamic_axes=dyn,
                          opset_version=opset, dynamo=False, do_constant_folding=True)
    import onnx

    m = onnx.load(tmp)
    meta = {"contract": CONTRACT, "model": "TAPNext++", "input_size": str(size), "model_space": str(MODEL_SPACE),
            "layers": str(LAYERS), "width": str(WIDTH), "conv_taps": str(CONV_TAPS)}
    for k, v in meta.items():
        e = m.metadata_props.add()
        e.key, e.value = k, v
    onnx.save(m, tmp)
    os.replace(tmp, out_path)
    info = {"path": out_path, "bytes": os.path.getsize(out_path), **meta}
    if check:
        info["check"] = compare(ckpt_path, size, out_path)
    return info


def compare(ckpt_path: str, size: int, onnx_path: str, frames: int = 4) -> dict:
    """Runs the torch model (its own online loop) and the ONNX step side by side on a moving pattern."""
    import numpy as np
    import onnxruntime as ort
    import torch

    from ..vendor.tapnext import tapnext_torch

    rng = np.random.default_rng(3)
    base = rng.uniform(-1, 1, (size + 64, size + 64, 3)).astype(np.float32)
    video = [base[4 * t: 4 * t + size, 3 * t: 3 * t + size] for t in range(frames)]
    # three points (the export's example has two): the file must take any number of points
    qp = np.array([[[0.0, 100.0, 120.0], [0.0, 160.0, 60.0], [0.0, 30.0, 220.0]]], np.float32)

    model = tapnext_torch.TAPNext(image_size=(MODEL_SPACE, MODEL_SPACE))
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ck.get("state_dict", ck)
    model.load_state_dict({k.removeprefix("tapnext."): v for k, v in sd.items()})
    model.eval()
    ref = []
    with torch.no_grad():
        st = None
        for t in range(frames):
            v = torch.from_numpy(video[t])[None, None]
            tr, _, vl, st = model(video=v, query_points=torch.from_numpy(qp) if st is None else None, state=st)
            ref.append((tr[0, 0].flip(-1).numpy(), vl[0, 0, :, 0].numpy()))

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    n = (size // 8) ** 2 + qp.shape[1]
    lru_s = np.zeros((LAYERS, n, WIDTH), np.float32)
    conv_s = np.zeros((LAYERS, n, CONV_TAPS, WIDTH), np.float32)
    worst_px, worst_logit = 0.0, 0.0
    for t in range(frames):
        q = qp.copy()
        q[..., 0] = -t
        tr, vl, lru_s, conv_s = sess.run(None, {"frame": video[t][None], "query_points": q,
                                                "first_step": np.array([1.0 if t == 0 else 0.0], np.float32),
                                                "lru_state_in": lru_s, "conv_state_in": conv_s})
        worst_px = max(worst_px, float(np.abs(tr[0] - ref[t][0]).max()))
        worst_logit = max(worst_logit, float(np.abs(vl[0] - ref[t][1]).max()))
    return {"frames": frames, "max_track_diff_px": worst_px, "max_visible_logit_diff": worst_logit}


def _ort_package():
    """The ONNX Runtime package for this machine: the CUDA build matching the worker's torch when it
    has CUDA (its cuDNN / cuBLAS libraries are the ones the node loads), else the CPU build."""
    import platform

    cuda = None
    try:
        import torch

        if torch.cuda.is_available() and torch.version.cuda:
            cuda = torch.version.cuda.split(".")[0]
    except Exception:  # noqa: BLE001
        pass
    if sys.platform == "win32":
        osname, ext = "win-x64", "zip"
    elif sys.platform == "darwin":
        osname, ext = "osx-arm64" if platform.machine() == "arm64" else "osx-x86_64", "tgz"
        cuda = None
    else:
        osname, ext = ("linux-aarch64" if platform.machine() in ("aarch64", "arm64") else "linux-x64"), "tgz"
        if osname != "linux-x64":
            cuda = None
    flavour = f"-gpu_cuda{cuda}" if cuda in ("12", "13") else ""
    return f"onnxruntime-{osname}{flavour}-{ORT_VERSION}.{ext}", bool(flavour)


def install_runtime(ctx, fetch):
    """ONNX Runtime's native library into <ML home>/onnxruntime/lib (kept when it's already this version
    and flavour)."""
    import shutil
    import tarfile
    import zipfile

    name, gpu = _ort_package()
    root = os.path.join(ctx.home, "onnxruntime")
    stamp = os.path.join(root, "PACKAGE.txt")
    if os.path.exists(stamp):
        with open(stamp, encoding="utf-8") as f:
            if f.read().strip() == name:
                return name
    os.makedirs(root, exist_ok=True)
    archive = os.path.join(root, name)
    url = ORT_URL.format(v=ORT_VERSION, name=name)
    ctx.log(f"downloading {url}")
    fetch(url, archive, "ONNX Runtime")
    lib = os.path.join(root, "lib")
    shutil.rmtree(lib, ignore_errors=True)
    os.makedirs(lib)
    root_abs = os.path.abspath(lib)

    def put(member_name, read):
        parts = member_name.replace("\\", "/").split("/")
        if len(parts) != 3 or parts[1] != "lib" or parts[2] in ("", ".", ".."):  # <top>/lib/<file> only
            return
        base = parts[-1]
        if not (base.endswith((".dll", ".so", ".dylib")) or ".so." in base or base.endswith(".txt")):
            return
        target = os.path.abspath(os.path.join(lib, base))
        if os.path.dirname(target) != root_abs:
            return
        with open(target, "wb") as out:
            out.write(read())

    if archive.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                put(info.filename, lambda info=info: z.read(info))
    else:
        links = []
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                if m.isfile():
                    put(m.name, lambda m=m: t.extractfile(m).read())
                elif m.issym():  # libonnxruntime.so -> .so.1 -> .so.1.32.0
                    links.append((m.name.split("/")[-1], m.linkname.split("/")[-1]))
        for _ in range(3):  # (chains resolve in a few passes)
            for name_, target in links:
                src, dst = os.path.join(lib, target), os.path.join(lib, name_)
                if os.path.exists(src) and not os.path.exists(dst) and os.path.dirname(os.path.abspath(dst)) == root_abs:
                    try:
                        os.symlink(target, dst)
                    except OSError:
                        shutil.copyfile(src, dst)
    os.remove(archive)
    with open(stamp, "w", encoding="utf-8") as f:
        f.write(name + "\n")
    ctx.log(f"ONNX Runtime {ORT_VERSION} ({'CUDA' if gpu else 'CPU'}) in {lib}")
    return name


def _fetch(ctx, url, path, what, lo=0.0, hi=1.0):
    import urllib.request

    tmp = path + ".part"
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = float(r.headers.get("Content-Length") or 0)
        while True:
            ctx.check()
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            frac = f.tell() / total if total else 0.0
            ctx.progress(lo + (hi - lo) * frac, f"{what}: {f.tell() / 1e6:.0f} MB")
    os.replace(tmp, path)


def ensure_runtime(ctx, lo=0.95, hi=1.0):
    """ONNX Runtime for the other ONNX models the AITracker loads (Florence-2, RT-DETR: models.json
    "onnxruntime": true), after their Hugging Face download."""
    return install_runtime(ctx, lambda url, path, what: _fetch(ctx, url, path, what, lo, hi))


def install_runtime_task(ctx, params):
    """The AITracker ML section's ONNX Runtime Download: the native library alone (when the models are
    already in place, installed by hand or copied from another machine)."""
    name = ensure_runtime(ctx, 0.0, 1.0)
    return {"message": f"ONNX Runtime ready ({name})"}


def install(ctx, m, dest):
    """The ML panel's download: checkpoint -> ONNX (checked) in dest, plus ONNX Runtime."""
    import subprocess

    size = int(m.get("input_size", 256))
    out = os.path.join(dest, f"tapnextpp_{size}.onnx")

    def fetch(url, path, what, lo=0.0, hi=1.0):
        _fetch(ctx, url, path, what, lo, hi)

    install_runtime(ctx, lambda url, path, what: fetch(url, path, what, 0.0, 0.05))
    if os.path.exists(out):
        return out
    ckpt = os.path.join(dest, f"_tapnextpp_{size}.ckpt")
    if not os.path.exists(ckpt):
        ctx.log(f"downloading {CHECKPOINTS[size]}")
        try:
            fetch(CHECKPOINTS[size], ckpt, "TAPNext++ checkpoint", 0.05, 0.8)
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ == "Cancelled":
                raise
            raise RuntimeError(f"Couldn't download the TAPNext++ checkpoint ({type(e).__name__}: {e})") from e
    ctx.progress(0.8, "converting TAPNext++ to ONNX (a few minutes)", force=True)
    pkg_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = dict(os.environ)
    env["PYTHONPATH"] = pkg_root + os.pathsep + env.get("PYTHONPATH", "")
    p = subprocess.Popen([sys.executable, "-m", "strata_ml.tasks.tapnext_export", "--ckpt", ckpt, "--size", str(size),
                          "--out", out], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    lines = []
    for line in p.stdout:  # (the exporter's tracer warnings are expected: only its summary is logged)
        lines.append(line.rstrip())
        ctx.check()
    p.wait()
    if "{" in lines:
        ctx.log("\n".join(lines[lines.index("{"):]))
    if p.returncode != 0 or not os.path.exists(out):
        raise RuntimeError("Converting TAPNext++ to ONNX failed:\n" + "\n".join(lines[-30:]))
    os.remove(ckpt)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--size", type=int, choices=(256, 512), default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args(argv)
    info = export(a.ckpt, a.size, a.out, check=not a.no_check)
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
