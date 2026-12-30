"""Shared helpers for the worker and its tasks: job context, JSON and frame files."""

import json
import os
import time

import numpy as np


class Cancelled(Exception):
    pass


def atomic_write_json(path, data):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    for _ in range(50):  # Windows: the reader may hold the file for a moment
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.02)
    os.replace(tmp, path)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- colour
def srgb_encode(x):
    """Linear -> sRGB (display) for models trained on display-referred video."""
    x = np.clip(x, 0.0, None)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def srgb_decode(x):
    x = np.clip(x, 0.0, None)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


# ---------------------------------------------------------------- frames
class FrameSeq:
    """Frames Welder wrote for a job input: in/<name>.<frame>.npy, H x W x C float, top row first."""

    def __init__(self, jobdir, spec):
        self.jobdir = jobdir
        self.spec = spec
        self.frames = list(spec.get("frames", []))
        self.width = int(spec.get("width", 0))
        self.height = int(spec.get("height", 0))
        # the plate's own size: Welder may write the frames smaller than the plate (TrackMask: at most max_size)
        self.plate_width = int(spec.get("plate_width") or self.width)
        self.plate_height = int(spec.get("plate_height") or self.height)
        self.channels = list(spec.get("channels", ["R", "G", "B", "A"]))
        self.pattern = spec.get("pattern", "")

    def path(self, frame):
        return os.path.join(self.jobdir, self.pattern % int(frame))

    def read(self, frame):
        return np.load(self.path(frame)).astype(np.float32)

    def rgb(self, frame):
        a = self.read(frame)
        if a.shape[2] >= 3:
            return a[..., :3]
        return np.repeat(a[..., :1], 3, axis=2)

    def alpha(self, frame):
        a = self.read(frame)
        if "A" in self.channels:
            return a[..., self.channels.index("A")]
        return np.ones(a.shape[:2], np.float32)

    def __len__(self):
        return len(self.frames)


# ---------------------------------------------------------------- where models live
# ---------------------------------------------------------------- GPU memory
_OOM_MARKERS = ("out of memory", "cudnn_status_alloc_failed", "cublas_status_alloc_failed",
                "out_of_device_memory", "out of device memory", "e_outofmemory", "8007000e",
                "not enough memory", "hipErrorOutOfMemory".lower())


def is_oom(e):
    """Whether an exception is the GPU running out of memory: torch's OutOfMemoryError, or an allocation failure
    reported as a RuntimeError by CUDA / cuDNN / cuBLAS, ROCm, Intel's XPU runtime or DirectML."""
    if type(e).__name__ == "OutOfMemoryError":
        return True
    s = str(e).lower()
    return isinstance(e, (RuntimeError, MemoryError)) and any(k in s for k in _OOM_MARKERS)


def free_gpu():
    """Let go of the GPU memory torch keeps cached (after an out-of-memory, before trying again)."""
    import gc
    gc.collect()
    from .device import empty_cache
    empty_cache()


def vram_limit_bytes():
    """STRATA_ML_VRAM_GB (WELDER_ML_VRAM_GB in Welder): pretend the GPU has only this much memory, to try
    settings for a smaller card on a bigger one. None when it isn't set."""
    try:
        gb = float(os.environ.get("STRATA_ML_VRAM_GB") or os.environ.get("WELDER_ML_VRAM_GB") or 0)
    except ValueError:
        return None
    return int(gb * 2 ** 30) if gb > 0 else None


def apply_vram_limit():
    """Cap PyTorch's allocations at the VRAM limit (if one is set): past it, allocations fail with
    out-of-memory just as they would on the smaller card. Returns the cap in GB, or None. (CUDA / ROCm only:
    the other backends have no such cap.)"""
    cap = vram_limit_bytes()
    if cap is None:
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        total = torch.cuda.get_device_properties(0).total_memory
        if cap >= total:
            return None
        torch.cuda.set_per_process_memory_fraction(cap / total, 0)
        return round(cap / 2 ** 30, 1)
    except Exception:  # noqa: BLE001
        return None


def gpu_total_bytes():
    """The GPU's memory (or the VRAM limit, when it's smaller). None: no GPU, or one whose memory the backend
    can't tell (DirectML)."""
    from .device import current
    d = current()
    total = d.vram_bytes if d.is_gpu else None
    if total:
        cap = vram_limit_bytes()
        return min(total, cap) if cap else total
    return None


def gpu_free_mb():
    """Free GPU memory in MB (None: no GPU, or the backend can't say). Under a VRAM limit: what's left below it."""
    from .device import current, mem_info, memory_reserved
    d = current()
    if not d.is_gpu:
        return None
    info = mem_info(d)
    if info is None:
        return None
    free, total = info
    cap = vram_limit_bytes()
    if cap and cap < total:
        free = min(free, max(0, cap - memory_reserved(d)))
    return free / (1024 * 1024)


def offline(home=None):
    """Offline (airgapped) mode: STRATA_ML_OFFLINE=1 (WELDER_ML_OFFLINE in Welder), or a file named
    `offline` in the ML home (Welder's ML panel makes it). Nothing then goes to the network."""
    v = os.environ.get("STRATA_ML_OFFLINE") or os.environ.get("WELDER_ML_OFFLINE") or ""
    if v.strip().lower() in ("1", "true", "yes", "on"):
        return True
    return bool(home) and os.path.exists(os.path.join(home, "offline"))


def apply_hf_token(home):
    """The HF token set in Welder (<home>/hf_token), for every Hugging Face call a task makes: a FLUX 3
    part fetched while loading was asked for without it, and a gated repository refused it with 401
    (#152). Called for every job, so a token pasted after the worker started counts too."""
    try:
        with open(os.path.join(home, "hf_token"), encoding="utf-8") as f:
            tok = f.read().strip()
    except OSError:
        return
    if tok:
        os.environ["HF_TOKEN"] = tok


def setup_environment(home):
    """Environment for the worker and everything it starts, so caches stay in the ML home (a copied ML
    home brings them along) and offline mode stops Hugging Face and torch.hub going to the network."""
    os.environ.setdefault("HF_HOME", os.path.join(home, "hf"))
    os.environ.setdefault("TORCH_HOME", os.path.join(home, "torch"))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _adopt_torch_hub_cache(os.environ["TORCH_HOME"])
    apply_hf_token(home)
    if offline(home):
        os.environ["STRATA_ML_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        return True
    return False


def _adopt_torch_hub_cache(torch_home):
    """torch.hub code that MapAnything loads (DINOv2's) used to be cached in ~/.cache/torch: copy it into
    the ML home once, so it needn't be fetched from GitHub again and travels with a copied ML home."""
    import shutil
    hub = os.path.join(torch_home, "hub")
    old = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "torch", "hub")
    if os.path.isdir(hub) or not os.path.isdir(old) or os.path.abspath(old) == os.path.abspath(hub):
        return
    try:
        os.makedirs(hub, exist_ok=True)
        for n in os.listdir(old):
            src, dst = os.path.join(old, n), os.path.join(hub, n)
            if n == "checkpoints":  # weights torch.hub downloaded (DINOv2's, a few hundred MB at most)
                os.makedirs(dst, exist_ok=True)
                for f in os.listdir(src):
                    if f.startswith("dinov2") and not os.path.exists(os.path.join(dst, f)):
                        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
            elif n.startswith("facebookresearch_") and os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)
            elif n == "trusted_list" and os.path.isfile(src):
                shutil.copy2(src, dst)
    except OSError:
        pass


def _model_config(home):
    """What Welder wrote about where models are: <home>/model_dirs.json ({} when there's none)."""
    try:
        with open(os.path.join(home, "model_dirs.json"), encoding="utf-8") as f:
            j = json.load(f)
        return j if isinstance(j, dict) else {}
    except (OSError, ValueError):
        return {}


def models_dir(home):
    """The models folder downloads go to: the one picked in Preferences > ML models, else <home>/models."""
    d = _model_config(home).get("models_dir")
    return d if isinstance(d, str) and d else os.path.join(home, "models")


def model_path(home, model_id):
    """The folder picked in Preferences > ML models for this one model, or None."""
    paths = _model_config(home).get("paths")
    d = paths.get(model_id) if isinstance(paths, dict) else None
    return d if isinstance(d, str) and d else None


def model_dirs(home):
    """The models folder, <home>/models, then the folders Welder lists in <home>/model_dirs.json (the
    Welder folder's models/, for models installed by hand, and the user's own) and STRATA_ML_MODEL_DIRS."""
    dirs = [models_dir(home), os.path.join(home, "models")]
    more = _model_config(home).get("dirs")
    dirs += [d for d in more if isinstance(d, str)] if isinstance(more, list) else []
    dirs += [d for d in os.environ.get("STRATA_ML_MODEL_DIRS", "").split(os.pathsep) if d]
    out = []
    for d in dirs:
        if d not in out:
            out.append(d)
    return out


def _marked_for(d, mark, model_id):
    """Whether folder d's marker file (.complete, .downloading) names this model."""
    try:
        j = read_json(os.path.join(d, mark))
        return isinstance(j, dict) and j.get("model") == model_id
    except (OSError, ValueError):
        return False


def model_target(home, model_id):
    """Where a download of the model goes (ml::modelTarget in Welder works out the same folder)."""
    d = model_path(home, model_id)
    if not d:
        return os.path.join(models_dir(home), model_id)
    # the picked folder itself when it's empty, new or already this model's; else a folder inside it, so
    # its files and markers don't mix with what's there
    if os.path.basename(d.rstrip("/\\")) == model_id or not os.path.exists(d) or not os.listdir(d) \
            or _marked_for(d, ".complete", model_id) or _marked_for(d, ".downloading", model_id):
        return d
    return os.path.join(d, model_id)


def find_file(folder, rel):
    exact = os.path.join(folder, rel)
    if os.path.exists(exact):
        return exact
    name = os.path.basename(rel)
    base_depth = folder.rstrip(os.sep).count(os.sep)
    for root, dirs, files in os.walk(folder):
        if root.count(os.sep) - base_depth >= 3:
            dirs[:] = []
        if name in files:
            return os.path.join(root, name)
    return None


def parts_missing(d, info):
    """What folder d hasn't got of a model that is code and weights together (models.json "parts":
    {"*.pth": what it is} for such a file anywhere inside, "configs/*.py" for one in a folder of that name)."""
    have = set()
    base = d.rstrip("/\\").count(os.sep)
    for root, dirs, files in os.walk(d):
        if root.count(os.sep) - base >= 4:
            dirs[:] = []
        have |= {(os.path.basename(root), os.path.splitext(f)[1]) for f in files}
    out = []
    for pat, what in info["parts"].items():
        folder, name = os.path.split(pat)
        ext = os.path.splitext(name)[1]
        if not any(e == ext and folder in ("", f) for f, e in have):
            out.append(what)
    return out


def download_unfinished(d):
    """True for a model folder that a download is still filling (or that one left half done): Welder's
    .downloading marker, or Hugging Face's own *.incomplete files."""
    if os.path.exists(os.path.join(d, ".downloading")):
        return True
    part = os.path.join(d, ".cache", "huggingface", "download")
    for root, _, files in os.walk(part):
        if any(n.endswith(".incomplete") for n in files):
            return True
    return False


def _complete_for(d, model_id, info):
    """Whether the finished-download marker in d is this model's: a folder picked for one model may hold
    another's download."""
    p = os.path.join(d, ".complete")
    if not os.path.exists(p):
        return False
    if os.path.basename(d.rstrip("/\\")) == model_id:
        return True
    try:
        j = read_json(p)
    except (OSError, ValueError):
        return False
    if not isinstance(j, dict):
        return False
    if "model" in j:
        return j["model"] == model_id
    return "repo" in j and j["repo"] == info.get("repo")


def _ready_in(d, model_id, info, own):
    """The ready model in folder d, or None. `own`: d is the model's own folder (<models>/<id>); a folder
    the user picked may hold other models too, so its subfolders don't count."""
    if not os.path.isdir(d):
        return None
    if _complete_for(d, model_id, info):
        return d
    if download_unfinished(d):  # a download that was started here and hasn't finished (#152)
        return None
    if info.get("snapshot"):
        # config.json (a transformers model), or a Diffusers index (ImageGen's FLUX folders)
        marks = ("config.json", "model_index.json", "modular_model_index.json")
        if any(os.path.exists(os.path.join(d, m)) for m in marks):
            return d
        for e in sorted(os.listdir(d)) if own else ():
            if any(os.path.exists(os.path.join(d, e, m)) for m in marks):
                return os.path.join(d, e)
        return None
    if info.get("parts"):
        return d if own and not parts_missing(d, info) else None
    files = info.get("files", [])
    return d if files and all(find_file(d, f) for f in files) else None


def find_model(home, model_id):
    """The folder of an installed model, or None. Ready: a finished download (.complete), every file
    models.json lists (found by name at any depth), or config.json for whole-repository models. Looked
    for in the folder picked for it, then in <each of model_dirs>/<id>."""
    from .models import registry
    info = registry()["models"].get(model_id, {})
    picked = model_path(home, model_id)
    places = [(os.path.join(picked, model_id), True), (picked, False)] if picked else []
    places += [(os.path.join(base, model_id), True) for base in model_dirs(home)]
    for d, own in places:
        r = _ready_in(d, model_id, info, own)
        if r:
            return r
    return None


class JobContext:
    """What a task gets: params, inputs, progress / cancel, output writing."""

    def __init__(self, home, jobdir):
        self.home = home
        self.jobdir = jobdir
        self.out_dir = os.path.join(jobdir, "out")
        os.makedirs(self.out_dir, exist_ok=True)
        self.cancel_path = os.path.join(jobdir, "cancel")
        self.last_progress = 0.0
        self._last_status = 0.0
        self.detail = {}
        self._log = open(os.path.join(jobdir, "log.txt"), "a", encoding="utf-8", buffering=1)
        self.outputs = {}
        try:
            self.job = read_json(os.path.join(jobdir, "job.json"))
        except OSError:
            self.job = {}

    def close(self):
        try:
            self._log.close()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------ reporting
    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        try:
            self._log.write(line + "\n")
        except Exception:  # noqa: BLE001
            pass

    def status(self, state, progress, message):
        self.last_progress = float(progress)
        st = {"state": state, "progress": float(progress), "message": message, "time": time.time()}
        if self.detail:
            st["detail"] = self.detail
        atomic_write_json(os.path.join(self.jobdir, "status.json"), st)

    def progress(self, frac, message="", force=False, detail=None):
        """Report progress (0-1); also the cancel point. Writes at most 5 times a second.
        `detail` (a dict) is kept and written with every status as "detail" (steps, batch index, ...)."""
        self.check()
        if detail is not None:
            self.detail = dict(detail)
        now = time.time()
        frac = max(0.0, min(1.0, float(frac)))
        if force or now - self._last_status > 0.2 or frac >= 1.0:
            self._last_status = now
            self.status("running", frac, message)
        else:
            self.last_progress = frac

    def check(self):
        if os.path.exists(self.cancel_path):
            raise Cancelled()

    # ------------------------------------------------------------ inputs
    def input(self, name):
        spec = self.job.get("inputs", {}).get(name)
        if not spec or not spec.get("frames"):
            return None
        return FrameSeq(self.jobdir, spec)

    def in_path(self, rel):
        return os.path.join(self.jobdir, "in", rel)

    def model_dir(self, model_id):
        """Where a download of the model goes."""
        return model_target(self.home, model_id)

    def require_model(self, model_id):
        """The installed model's folder: downloaded, put there by hand, or picked in Preferences > ML models."""
        d = find_model(self.home, model_id)
        if d is None:
            raise RuntimeError(f"model '{model_id}' is not installed: use Download in the node's panel or in "
                               f"Preferences > ML models, or put its files in {self.model_dir(model_id)}")
        return d

    def model_file(self, model_id, rel):
        """One of the model's files (models.json path), at that path or anywhere below the folder by name."""
        return find_file(self.require_model(model_id), rel) or os.path.join(self.require_model(model_id), rel)

    # ------------------------------------------------------------ outputs
    def write_frame(self, name, frame, arr, channels=("R", "G", "B", "A"), dtype=np.float16):
        """Save an output frame (H x W x C, top row first)."""
        arr = np.asarray(arr)
        if arr.ndim == 2:
            arr = arr[..., None]
        o = self.outputs.setdefault(name, {"pattern": f"out/{name}.%d.npy", "frames": [], "width": int(arr.shape[1]),
                                           "height": int(arr.shape[0]), "channels": list(channels)})
        path = os.path.join(self.out_dir, f"{name}.{int(frame)}.npy")
        tmp = f"{path}.{os.getpid()}.tmp"  # Welder may read a frame while the job still runs: never half a file
        with open(tmp, "wb") as f:
            np.save(f, np.ascontiguousarray(arr.astype(dtype)))
        for _ in range(50):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                time.sleep(0.02)
        else:
            os.replace(tmp, path)
        if int(frame) not in o["frames"]:
            o["frames"].append(int(frame))

    def result(self, **extra):
        r = {"outputs": self.outputs}
        r.update(extra)
        return r
