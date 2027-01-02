"""CorridorKey 2.0 (Corridor Digital): an AI green / blue screen keyer that looks at the whole clip,
so the matte holds steady from frame to frame and semi-transparent edges (hair, motion blur, glass)
keep their real colour.

CorridorKey is not part of Welder. Its licence (Corridor Key Licence 2.0: CC BY-NC-SA 4.0 with
additional terms, https://github.com/nikopueringer/CorridorKey2.0/blob/master/LICENSE) can't be
combined with Welder's AGPL, so Welder never ships its code or weights: the model's Download
button fetches CorridorKey's own repository (at the commit in models.json) from GitHub and runs its
scripts/download_weights.py, which gets the CorridorKey weights and the foundation models it uses
(C-RADIOv4, MoGe-2, RVM) from their publishers. Everything lands in <ml home>/models/corridorkey-2.

CorridorKey pins numpy < 2 and transformers < 5, which the main environment's other models can't
share, so it runs in its own environment (venv-corridorkey, made by ML setup): the worker hands the
job to that Python (strata_ml.subtask), which runs run_core below.

The job: src (the plate) and an optional hint (a rough matte: white = keep). Welder's frames are
linear Rec.709, which CorridorKey takes as scene-linear EXR frames (--frame_dir_linear). It writes
the keyed foreground (despilled, straight, scene-linear) with its matte as an EXR sequence; those
become the "rgba" output Welder shows.
"""

import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")  # before anything imports cv2

import numpy as np

MODEL_ID = "corridorkey-2"
HALF_MAX = 65504.0


# ---------------------------------------------------------------- the environment
def corridorkey_python(home):
    """The python of CorridorKey's environment, if there is one."""
    p = os.environ.get("STRATA_ML_CORRIDORKEY_PYTHON")
    if p and os.path.exists(p):
        return p
    for rel in (("venv-corridorkey", "Scripts", "python.exe"), ("venv-corridorkey", "bin", "python")):
        q = os.path.join(home, *rel)
        if os.path.exists(q):
            return q
    return None


# ---------------------------------------------------------------- download (the "download" task)
def _tree_size(d):
    total = 0
    for root, _, files in os.walk(d):
        for n in files:
            try:
                total += os.path.getsize(os.path.join(root, n))
            except OSError:
                pass
    return total


def _fetch(url, path, ctx):
    """Download url to path (through the system's proxy settings), reporting progress."""
    import urllib.request
    tmp = path + ".part"
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        while True:
            ctx.check()
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            ctx.progress(0.0, f"CorridorKey code: {f.tell() / 1e6:.1f} MB")
    os.replace(tmp, path)


def extract_code(zip_path, dest):
    """GitHub's archive has one top folder (<repo>-<commit>/): its contents go straight into dest."""
    dest_abs = os.path.abspath(dest)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            parts = info.filename.replace("\\", "/").split("/", 1)
            if len(parts) < 2 or not parts[1]:
                continue
            target = os.path.abspath(os.path.join(dest_abs, parts[1]))
            if os.path.commonpath([dest_abs, target]) != dest_abs:  # a crafted name: never outside dest
                raise RuntimeError(f"unexpected path in the CorridorKey archive: {info.filename}")
            if info.is_dir():
                os.makedirs(target, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)


def install(ctx, m, dest, token):
    """CorridorKey's code (pinned commit) and its weights into dest."""
    code = m["code"]
    if not os.path.exists(os.path.join(dest, "corridorkey", "runtime.py")):
        zip_path = os.path.join(dest, "_code.zip")
        ctx.log(f"downloading {code['url']}")
        from ..util import Cancelled
        try:
            _fetch(code["url"], zip_path, ctx)
        except Cancelled:
            raise
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"Couldn't download CorridorKey's code from GitHub ({type(e).__name__}: {e})") from e
        extract_code(zip_path, dest)
        os.remove(zip_path)
        with open(os.path.join(dest, "COMMIT.txt"), "w", encoding="utf-8") as f:
            f.write(code.get("commit", "") + "\n")
    script = os.path.join(dest, "scripts", "download_weights.py")
    if not os.path.exists(script):
        raise RuntimeError(f"CorridorKey's download script is missing from {dest}")
    total = float(m.get("size_gb", 5.0)) * 1e9
    env = dict(os.environ)
    if token:
        env["HF_TOKEN"] = token
    env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        env.pop(k, None)
    err_path = os.path.join(ctx.jobdir, "download.err")
    ctx.log(f"running {script}")
    with open(err_path, "w", encoding="utf-8") as err:
        # -I: don't let anything in the downloaded folder shadow a library the script imports
        p = subprocess.Popen([sys.executable, "-I", script, "--package_root", dest], stdout=err, stderr=err,
                             env=env, cwd=ctx.jobdir, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            while p.poll() is None:
                have = _tree_size(dest)
                ctx.progress(min(0.99, have / total), f"{have / 1e9:.1f} / {total / 1e9:.1f} GB")
                time.sleep(1.0)
        except BaseException:
            p.kill()
            p.wait()
            raise
    with open(err_path, encoding="utf-8", errors="replace") as f:
        err_text = f.read()
    if p.returncode != 0:
        ctx.log(err_text)
        from ..models import _explain
        raise RuntimeError(_explain(err_text, m))


# ---------------------------------------------------------------- the job (main worker)
def run(ctx, p):
    if ctx.input("src") is None:
        raise RuntimeError("connect the src input")
    ctx.require_model(MODEL_ID)
    py = corridorkey_python(ctx.home)
    if not py:
        raise RuntimeError("CorridorKey runs in its own Python environment, which isn't set up yet: "
                           "click 'Update ML' in the ML worker row, then try again")
    from ..subtask import run_in
    ctx.progress(0.0, "starting CorridorKey", force=True)
    return run_in(py, ctx, "corridorkey", p)


# ---------------------------------------------------------------- the job (CorridorKey's environment)
def work_size(W, H, max_size):
    """The size CorridorKey works at: the plate's, or smaller so the long side is at most max_size."""
    if not max_size or max_size <= 0 or max(W, H) <= max_size:
        return W, H
    s = float(max_size) / max(W, H)
    return max(16, int(round(W * s))), max(16, int(round(H * s)))


def hint_matte(seq, frame, channel):
    """The hint input's matte for a frame (0-1): its alpha, or its luminance (a matte drawn in RGB)."""
    if channel == "luminance":
        rgb = seq.rgb(frame)
        m = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    else:
        m = seq.alpha(frame)
    return np.clip(np.nan_to_num(m.astype(np.float32)), 0.0, 1.0)


def write_inputs(ctx, p, src, hint, work):
    """Welder's frames -> CorridorKey's: scene-linear EXR plates and 16-bit PNG hints, numbered from 0
    (it takes a folder of images and reads it in name order, so Welder's .npy frames have to become that). Returns (frames, (w, h), initial_hint_path, hint_dir, plate_dir)."""
    import cv2
    frames = list(src.frames)
    w, h = work_size(src.width, src.height, int(p.get("max_size", 0) or 0))
    in_dir = os.path.join(work, "plate")
    os.makedirs(in_dir, exist_ok=True)
    exr = exr_flags(cv2)

    def put(i, f):
        rgb = np.nan_to_num(src.rgb(f).astype(np.float32), posinf=HALF_MAX, neginf=-HALF_MAX)
        if rgb.shape[1] != w or rgb.shape[0] != h:
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(os.path.join(in_dir, f"plate_{i:06d}.exr"), np.ascontiguousarray(rgb[..., ::-1]), exr):
            raise RuntimeError("couldn't write the plate for CorridorKey (OpenCV without OpenEXR?)")

    with _Pool() as pool:  # OpenCV lets go of the GIL while it scales and writes: a few frames at once
        for i, f in enumerate(frames):
            ctx.progress(0.01 + 0.07 * i / max(1, len(frames)), f"writing frame {f}")
            pool.submit(put, i, f)
    first_hint, hint_dir = None, None
    mode = str(p.get("hint_frames", "every frame"))
    if hint is not None and mode != "none":
        channel = str(p.get("hint_channel", "alpha"))
        have = set(int(x) for x in hint.frames)
        use = [frames[0]] if mode == "first frame" else frames
        missing = [f for f in use if f not in have]
        if missing:
            raise RuntimeError(f"the hint input has no frame {missing[0]}")
        hdir = os.path.join(work, "hint")
        os.makedirs(hdir, exist_ok=True)

        def put_hint(i, f):
            m = hint_matte(hint, f, channel)
            if m.shape[1] != w or m.shape[0] != h:
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
            path = os.path.join(hdir, f"hint_{i:06d}.png")
            if not cv2.imwrite(path, (np.clip(m, 0, 1) * 65535.0 + 0.5).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise RuntimeError(f"couldn't write the hint to {path} (is the disk full?)")

        with _Pool() as pool:
            for i, f in enumerate(use):
                ctx.progress(0.08, f"writing hint {f}")
                pool.submit(put_hint, i, f)
        first_hint = os.path.join(hdir, "hint_000000.png")
        if mode != "first frame":
            hint_dir = hdir
    return frames, (w, h), first_hint, hint_dir, in_dir


def settle(alpha):
    """Solid is 1 and empty is 0: the model leaves them a rounding step short, flickering between 0.9995 and 1."""
    return np.where(alpha >= 0.999, np.float32(1), np.where(alpha <= 0.001, np.float32(0), alpha))


def exr_flags(cv2):
    """Half float EXR, uncompressed: Welder's frames are half float already, and the plates are read once, by
    CorridorKey on this machine, so compressing them only costs time (OpenCV builds without the compression flag:
    their default)."""
    flags = [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_HALF]
    if hasattr(cv2, "IMWRITE_EXR_COMPRESSION") and hasattr(cv2, "IMWRITE_EXR_COMPRESSION_NO"):
        flags += [cv2.IMWRITE_EXR_COMPRESSION, cv2.IMWRITE_EXR_COMPRESSION_NO]
    return flags


def on_network(path):
    """Is path on a network share (not a disk of this machine)? False when that can't be told."""
    p = os.path.abspath(path)
    if os.name == "nt":
        if p.startswith("\\\\"):
            return True
        try:
            import ctypes
            return ctypes.windll.kernel32.GetDriveTypeW(os.path.splitdrive(p)[0] + "\\") == 4  # DRIVE_REMOTE
        except Exception:  # noqa: BLE001
            return False
    best, kind = "", ""
    try:
        with open("/proc/mounts", encoding="utf-8", errors="replace") as f:
            for ln in f:
                mount, fs = ln.split()[1:3]
                mount = mount.replace("\\040", " ")
                if (p == mount or p.startswith(mount.rstrip("/") + "/")) and len(mount) >= len(best):
                    best, kind = mount, fs
    except (OSError, ValueError):
        return False
    return kind.startswith(("nfs", "cifs", "smb"))


def restore_detail(key, plate):
    """A key made from a smaller plate, at the plate's own size. key: h x w straight linear RGBA; plate: H x W linear
    RGB. Scaling it up alone is soft. The matte follows the full plate's edges instead (a guided filter: in each small
    window of the key it is fitted as a mix of the plate's colours, and the same mix of the full plate's pixels is the
    full matte), and solid parts get back the plate detail that the smaller plate lost."""
    import cv2
    H, W = plate.shape[:2]
    h, w = key.shape[:2]
    plate = np.maximum(np.nan_to_num(plate.astype(np.float32)), 0.0)
    small = cv2.resize(plate, (w, h), interpolation=cv2.INTER_AREA)

    def up(a):
        return cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)

    def mean(a):
        return cv2.blur(a, (5, 5), borderType=cv2.BORDER_REFLECT_101)

    def guide(a):  # even steps from shadows to highlights
        return np.sqrt(a / (1.0 + a))

    alpha = key[..., 3]
    g = guide(small)
    mg, ma = mean(g), mean(alpha)
    cov = np.empty((h, w, 3, 3), np.float32)
    for i in range(3):
        for j in range(i, 3):
            cov[..., i, j] = cov[..., j, i] = mean(g[..., i] * g[..., j]) - mg[..., i] * mg[..., j]
        cov[..., i, i] += 1e-4
    rhs = np.dstack([mean(g[..., i] * alpha) - mg[..., i] * ma for i in range(3)])
    a = np.linalg.solve(cov, rhs[..., None])[..., 0].astype(np.float32)
    b = ma - (a * mg).sum(axis=2)
    fine = (up(mean(a)) * guide(plate)).sum(axis=2) + up(mean(b))
    # where the key is solid or empty all around, it stays exactly that
    lo = up(cv2.erode(alpha, np.ones((3, 3), np.uint8)))
    hi = up(cv2.dilate(alpha, np.ones((3, 3), np.uint8)))
    fine = np.clip(np.minimum(np.maximum(fine, lo), hi), 0.0, 1.0)
    solid = np.clip((lo - 0.9) * 10.0, 0.0, 1.0)[..., None]
    out = np.empty((H, W, 4), np.float32)
    out[..., :3] = up(key[..., :3]) + solid * (plate - up(small))
    out[..., 3] = fine
    return out


def _clock(s):
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}"


def work_folder(ctx, pixels):
    """Where CorridorKey's own files go: the plates as EXR, its features for the whole clip and its output, tens of
    GB that it writes and reads again and again. In the job's folder, unless that's on a network share (a render
    farm's cache folder): then on this machine's disk, when it has room. WELDER_ML_SCRATCH names a folder for it.
    `pixels`: of the whole clip."""
    import tempfile
    inside = os.path.join(ctx.jobdir, "corridorkey")
    picked = os.environ.get("WELDER_ML_SCRATCH") or os.environ.get("STRATA_ML_SCRATCH")
    if not picked and not on_network(ctx.jobdir):
        return inside
    base = picked or tempfile.gettempdir()
    need = pixels * 40 + 5e9  # plates 6 bytes a pixel, output 8, the carried matte and the features the rest
    try:
        os.makedirs(base, exist_ok=True)
        free = shutil.disk_usage(base).free
        if free < need:
            ctx.slow_disk = f"its working files were on the network: {base} needs {need / 1e9:.0f} GB free, or set WELDER_ML_SCRATCH"
            ctx.log(f"working in the job's folder: {base} has {free / 1e9:.0f} GB free, and about {need / 1e9:.0f} GB are "
                    "needed (WELDER_ML_SCRATCH names another folder)")
            return inside
        if not picked and on_network(base):
            return inside
    except OSError as e:
        ctx.log(f"working in the job's folder: {base}: {e}")
        return inside
    work = os.path.join(base, f"welder-{os.path.basename(os.path.normpath(ctx.jobdir))}")
    ctx.log(f"working files in {work}")
    return work


class _Pool:
    """A few threads for frame I/O, with at most a few frames waiting (memory), errors raised in the caller."""

    def __init__(self, workers=None):
        from concurrent.futures import ThreadPoolExecutor
        self.n = max(1, min(8, workers or (os.cpu_count() or 4)))
        self.ex = ThreadPoolExecutor(max_workers=self.n)
        self.pending = []

    def submit(self, fn, *args):
        self.pending.append(self.ex.submit(fn, *args))
        while len(self.pending) > 2 * self.n:
            self.pending.pop(0).result()

    def map(self, fn, items):
        """fn over items in order, a few at once; yields the results in order."""
        futs = []
        it = iter(items)
        for x in it:
            futs.append(self.ex.submit(fn, x))
            if len(futs) >= 2 * self.n:
                break
        while futs:
            r = futs.pop(0).result()
            for x in it:
                futs.append(self.ex.submit(fn, x))
                break
            yield r

    def __enter__(self):
        return self

    def __exit__(self, et, e, tb):
        try:
            if et is None:
                while self.pending:
                    self.pending.pop(0).result()
        finally:
            self.ex.shutdown(wait=True, cancel_futures=True)
        return False


class _Tee:
    """CorridorKey prints its progress ("window 3/9"): keep printing it (the job log) and count windows."""

    WINDOW = re.compile(r"window (\d+)/(\d+)")

    def __init__(self, out):
        self.out = out
        self.windows = (0, 0)

    def write(self, s):
        m = None
        for m in self.WINDOW.finditer(s):
            pass
        if m:
            self.windows = (int(m.group(1)), int(m.group(2)))
        try:
            return self.out.write(s)
        except Exception:  # noqa: BLE001
            return len(s)

    def flush(self):
        try:
            self.out.flush()
        except Exception:  # noqa: BLE001
            pass


# CorridorKey's temporal window (frames) when it can't size one from the GPU's free memory (its auto VRAM sizing
# asks CUDA): by the card's memory, else the smallest safe one.
_WINDOWS = ((20, 16), (14, 12), (10, 8), (0, 4))


def fallback_window(vram_bytes):
    gb = (vram_bytes or 0) / 2 ** 30
    for need, w in _WINDOWS:
        if gb >= need:
            return w
    return 4


def inference_config(p, fps, temp_dir, dev=None):
    """CorridorKey's settings from the node's."""
    from pathlib import Path
    from corridorkey.runtime import InferenceConfig
    window = int(p.get("window", 0) or 0)
    cfg = InferenceConfig(
        outputs={"cutout"}, output_format="exr", exr_dtype="half",
        frame_dir_linear=True, frame_dir_fps=float(fps or 24.0),
        despill_strength=float(min(1.0, max(0.0, p.get("despill", 0.5)))),
        hint_quality=float(min(1.0, max(0.05, p.get("hint_quality", 0.95)))),
        carry_hint=bool(p.get("carry_hint", True)),
        temp_dir=Path(temp_dir),
    )
    if window > 0:
        cfg.auto_vram = False
        cfg.hann_chunk = window
        cfg.hann_stride = max(1, window // 2)
        cfg.low_vram = bool(p.get("low_vram", False))
    elif dev is not None and dev.kind not in ("cuda", "rocm"):
        # its auto sizing reads CUDA's free memory: on DirectML / XPU / the CPU, size the window from the card
        cfg.auto_vram = False
        window = fallback_window(dev.vram_bytes)
        cfg.hann_chunk = window
        cfg.hann_stride = max(1, window // 2)
        cfg.low_vram = bool(p.get("low_vram", dev.vram_bytes is None))
    else:
        cfg.auto_vram = True  # the largest window that fits the GPU's free memory
    return cfg


def tolerant_remove(remove, log=lambda s: None):
    """CorridorKey's safe_remove, minus Windows' "being used by another process". When the keying stops with an
    error, its read-only memmaps of the temp features are still open (the traceback holds them), so the clean-up
    in its `finally` failed with WinError 32 and that hid the real error on every retry (#210). The files are in
    the job's own folder, which Welder deletes after the job anyway."""
    def safe_remove(path):
        try:
            remove(path)
        except PermissionError as e:
            log(f"left {os.path.basename(str(path))} for later ({e.strerror or e})")
    return safe_remove


def float_inputs(model):
    """CorridorKey runs its stages under torch.autocast("cuda", bfloat16), and some of what it feeds them is
    bfloat16 (the hint, the carried matte). Away from CUDA that autocast does nothing, so the float32 model
    met bfloat16 inputs: "Input type (BFloat16) and bias type (float) should be the same" on the CPU fallback
    (#225, a Radeon whose DirectML couldn't load the model). Each stage gets its half-precision inputs as
    float32 there. Returns the hooks (remove() each to undo)."""
    import torch

    def cast(v):
        if isinstance(v, torch.Tensor) and v.dtype in (torch.bfloat16, torch.float16):
            return v.float()
        if isinstance(v, (list, tuple)):
            return type(v)(cast(x) for x in v)
        if isinstance(v, dict):
            return {k: cast(x) for k, x in v.items()}
        return v

    def hook(_m, args, kwargs):
        return cast(args), cast(kwargs)

    hooks = []
    for _name, m in model.named_modules():
        if m is model:
            continue
        p0 = next(m.parameters(recurse=True), None)
        if p0 is not None and p0.dtype == torch.float32:  # (a stage kept in half precision is left as it is)
            hooks.append(m.register_forward_pre_hook(hook, with_kwargs=True))
    return hooks


class cuda_calls_to:
    """While CorridorKey runs, its own .cuda() calls go to `dev` when that isn't a CUDA (or ROCm) GPU.
    Its runtime moves the first stage with model.foundations.cuda(), which on the CPU fallback (and on
    DirectML / XPU) stopped the job with "Torch not compiled with CUDA enabled" (#113)."""

    def __init__(self, dev):
        self.dev = dev
        self.saved = None

    def __enter__(self):
        if self.dev is None or self.dev.kind in ("cuda", "rocm"):
            return self
        import torch
        target = self.dev.torch_device
        self.saved = (torch.nn.Module.cuda, torch.Tensor.cuda, torch.cuda.synchronize, torch.cuda.empty_cache)
        torch.nn.Module.cuda = lambda m, device=None: m.to(target)
        torch.Tensor.cuda = lambda t, device=None, non_blocking=False, **kw: t.to(target, non_blocking=non_blocking)
        if not torch.cuda.is_available():  # (a build without CUDA raises on these)
            torch.cuda.synchronize = lambda device=None: None
            torch.cuda.empty_cache = lambda: None
        return self

    def __exit__(self, *exc):
        if self.saved:
            import torch
            torch.nn.Module.cuda, torch.Tensor.cuda, torch.cuda.synchronize, torch.cuda.empty_cache = self.saved
        return False


class _Background:
    """A call on its own thread; result() gives its value or raises what it raised."""

    def __init__(self, fn):
        self.value = self.error = None

        def go():
            try:
                self.value = fn()
            except BaseException as e:  # noqa: BLE001
                self.error = e

        self.thread = threading.Thread(target=go, daemon=True)
        self.thread.start()

    def done(self):
        return not self.thread.is_alive()

    def result(self):
        self.thread.join()
        if self.error is not None:
            raise self.error
        return self.value


def load_on(ctx, root, dev):
    """CorridorKey's model on dev, or on the CPU when its driver can't take it: (model, the device used)."""
    if root not in sys.path:
        sys.path.insert(0, root)
    from corridorkey import runtime as ck_runtime
    from corridorkey.runtime import RuntimePaths, load_model
    if hasattr(ck_runtime, "safe_remove") and not getattr(ck_runtime.safe_remove, "_welder", False):
        ck_runtime.safe_remove = tolerant_remove(ck_runtime.safe_remove, ctx.log)
        ck_runtime.safe_remove._welder = True
    ctx.log(f"CorridorKey on {dev.describe()}")
    t0 = time.time()
    try:
        model = load_model(RuntimePaths.from_package(root), device=dev.torch_device)
    except Exception as e:  # noqa: BLE001
        if dev.kind in ("cuda", "rocm", "cpu"):
            raise
        # DirectML / XPU drivers that can't take the model (#113: "Catastrophic failure" on a Radeon 8060S):
        # key on the CPU instead of failing, and say so
        why = str(e).strip().splitlines()[0][:300] if str(e).strip() else type(e).__name__
        ctx.log(f"CorridorKey couldn't load on {dev.describe()} ({why}): keying on the CPU instead (slow)")
        from ..device import cpu, empty_cache
        model = None
        empty_cache()
        dev = cpu()
        try:
            model = load_model(RuntimePaths.from_package(root), device=dev.torch_device)
        except Exception as e2:  # noqa: BLE001
            raise RuntimeError(f"CorridorKey couldn't load on the GPU ({why}) or on the CPU "
                               f"({str(e2).strip().splitlines()[0][:200] if str(e2).strip() else type(e2).__name__})") from e2
    ctx.log(f"loaded in {time.time() - t0:.0f} s")
    return model, dev


def run_core(ctx, p):
    src = ctx.input("src")
    if src is None:
        raise RuntimeError("connect the src input")
    hint = ctx.input("hint")
    root = ctx.require_model(MODEL_ID)
    from ..device import current, requested, torch_problem
    broken = torch_problem()
    if broken:
        raise RuntimeError(f"{broken} in CorridorKey's environment (venv-corridorkey): click 'Update ML' in the ML "
                           "worker row to reinstall it, then try again")
    dev = current()
    if not dev.is_gpu and requested() != "cpu":
        raise RuntimeError("CorridorKey needs a GPU: an NVIDIA RTX (CUDA), an AMD Radeon (DirectML on Windows, ROCm on "
                           "Linux) or an Intel Arc (XPU), with ML setup run for it. Set WELDER_ML_DEVICE=cpu to key "
                           "on the CPU anyway (very slow)")
    work = work_folder(ctx, float(src.width) * src.height * max(1, len(src.frames)))
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    full = bool(p.get("restore_detail", False)) and work_size(src.width, src.height, int(p.get("max_size", 0) or 0)) != (src.width, src.height)
    began = time.time()
    try:
        # Loading the model takes a minute or more, and so does writing the plates of a long clip: both at once
        loading = _Background(lambda: load_on(ctx, root, dev))
        frames, (w, h), first_hint, hint_dir, in_dir = write_inputs(ctx, p, src, hint, work)
        n = len(frames)
        ctx.progress(0.09, "loading CorridorKey", force=True)
        while not loading.done():
            ctx.check()
            time.sleep(0.1)
        model, dev = loading.result()
        from corridorkey.runtime import run_inference
        from corridorkey.video_io import WriterConfig
        ctx.check()
        if dev.kind not in ("cuda", "rocm"):
            float_inputs(model)
        cfg = inference_config(p, p.get("fps", 24.0), os.path.join(work, "tmp"), dev)
        out_dir = os.path.join(work, "out")
        state = {"error": None, "done": False}

        tee = _Tee(sys.stdout)

        def go():
            old = sys.stdout
            sys.stdout = tee
            try:
                with cuda_calls_to(dev):
                    run_inference(model, in_dir, out_dir, cfg, WriterConfig(),
                                  initial_hint_path=first_hint, hint_video_path=hint_dir)
            except BaseException as e:  # noqa: BLE001
                state["error"] = e
            finally:
                sys.stdout = old
                state["done"] = True

        import cv2
        big = threading.Semaphore(2)  # (restore_detail holds a dozen full size pictures: not in every thread)

        def save(i, path):
            bgra = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
                raise RuntimeError(f"couldn't read CorridorKey's output {os.path.basename(path)}")
            rgba = np.nan_to_num(bgra[..., [2, 1, 0, 3]].astype(np.float32))
            rgba[..., 3] = np.clip(rgba[..., 3], 0.0, 1.0)
            if full:
                with big:
                    rgba = restore_detail(rgba, src.rgb(frames[i]))
            rgba[..., 3] = settle(rgba[..., 3])
            ctx.write_frame("rgba", frames[i], rgba, channels=["R", "G", "B", "A"], dtype=np.float16)

        ready = time.time()
        t = threading.Thread(target=go, daemon=True)  # a cancel ends the process, and with it this thread
        t.start()
        # Its frames become Welder's as they come (it writes them in order: one is whole once the next is there)
        saved = 0
        out_pool = _Pool()
        while not state["done"]:
            done_w, total_w = tee.windows
            paths = _cutouts(out_dir)
            written = len(paths)
            while saved < min(written - 1, n):
                out_pool.submit(save, saved, paths[saved])
                saved += 1
            frac = max(done_w / total_w if total_w else 0.0, written / n)
            ctx.progress(0.12 + 0.78 * min(1.0, frac),
                         f"keying: window {done_w} of {total_w}" if total_w else "keying: preparing the clip")
            time.sleep(0.5)
        t.join()
        if state["error"] is not None:
            raise state["error"]
        keyed = time.time()
        paths = _cutouts(out_dir)
        if len(paths) < n:
            raise RuntimeError(f"CorridorKey wrote {len(paths)} of {n} frames")
        with out_pool as pool:
            for i in range(saved, n):
                ctx.progress(0.9 + 0.1 * i / n, f"saving frame {frames[i]}")
                pool.submit(save, i, paths[i])
        ctx.outputs["rgba"]["frames"].sort()
        # where the time went, for anyone wondering (#245)
        end = time.time()
        times = (f" in {_clock(end - began)} (plates and model {_clock(ready - began)}, keying {_clock(keyed - ready)}, "
                 f"last frames {_clock(end - keyed)})")
        size = f" at {w}x{h}" if (w, h) != (src.width, src.height) else ""
        slow = getattr(ctx, "slow_disk", "")
        return ctx.result(message=f"keyed {n} frames" + size + times + (f". Slower than it could be, {slow}" if slow else ""),
                          model=MODEL_ID, width=src.width if full else w, height=src.height if full else h, straight=True,
                          window=[int(cfg.hann_chunk), int(cfg.hann_stride)], low_vram=bool(cfg.low_vram))
    finally:
        shutil.rmtree(work, ignore_errors=True)  # the plates as EXR: big, and done with


def _cutouts(out_dir):
    found = []
    for root, _, names in os.walk(out_dir):
        found += [os.path.join(root, x) for x in names if x.startswith("cutout_") and x.endswith(".exr")]
    return sorted(found)
