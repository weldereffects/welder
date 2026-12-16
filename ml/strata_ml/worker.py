"""The Welder ML worker.

A long-running process on the machine with the GPU. Welder and the worker talk
through files in the ML home directory, so nothing needs a network port and a
worker can be started by Welder or by hand:

  <home>/worker.json         heartbeat (every 2 s): pid, time, device, packages, current job
  <home>/queue/<key>         a job waiting to run (empty file; oldest first)
  <home>/jobs/<key>/job.json {"task": ..., "params": {...}}  written by Welder
                   in/       inputs written by Welder (frames as .npy, cameras.json, ...)
                   out/      outputs written by the task
                   status.json  {"state": queued|running|done|error|cancelled, "progress": 0-1, "message"}
                   result.json  what the task produced (read by the node)
                   cancel    created by Welder to stop the job
                   log.txt   the job's log
  <home>/models/<id>/        downloaded models (<id>/.complete when finished)
  <home>/stop                created by Welder to stop the worker

Run:  python strata_ml_worker.py --home <ml home>
"""

import argparse
import json
import os
import platform
import sys
import threading
import time
import traceback

from . import __version__
from .util import Cancelled, JobContext, atomic_write_json, read_json

TASKS = {}


def task(name):
    def reg(fn):
        TASKS[name] = fn
        return fn
    return reg


def load_tasks():
    """Import task modules lazily so a missing optional package only disables its task."""
    from .tasks import registry
    TASKS.update(registry())


def default_home():
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~\\AppData\\Local")
        base = os.path.join(base, "{}")
    else:
        base = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "{}")
    new, old = (os.path.join(base.format(n), "ml") for n in (("Welder", "Strata") if os.name == "nt" else ("welder", "strata")))
    return old if not os.path.isdir(new) and os.path.isdir(old) else new  # models from before the rename stay put


def jobs_dir(home):
    """Where Welder puts the jobs: its cache folder's ml-jobs (from <home>/model_dirs.json), else <home>/jobs."""
    try:
        with open(os.path.join(home, "model_dirs.json"), encoding="utf-8") as f:
            d = json.load(f).get("jobs")
            if isinstance(d, str) and d:
                return d
    except (OSError, ValueError):
        pass
    return os.path.join(home, "jobs")


def job_dir(home, key):
    old = os.path.join(home, "jobs", key)
    if os.path.exists(os.path.join(old, "job.json")):
        return old
    return os.path.join(jobs_dir(home), key)


def probe_packages(home=None):
    """What's installed (for the heartbeat and Welder's ML panel)."""
    info = {"python": platform.python_version()}
    from .winfix import fix_torch_openmp
    fixed = fix_torch_openmp()
    if fixed:
        info["torch_fix"] = fixed
    try:
        from .device import torch_problem
        broken = torch_problem()  # a half-installed PyTorch says so, rather than "no attribute 'cuda'"
        if broken:
            raise RuntimeError(broken)
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())  # (ROCm's PyTorch says yes too)
        from .device import current
        d = current()
        info["backend"] = d.kind  # cuda, rocm, xpu, directml, mps or cpu
        if d.is_gpu:
            info["gpu"] = d.name
            if d.vram_bytes:
                info["vram_gb"] = round(d.vram_bytes / 2**30, 1)
    except Exception as e:  # noqa: BLE001
        info["torch"] = None
        info["torch_error"] = str(e)
    import importlib.util
    for mod, key in (("ltx_pipelines", "ltx"), ("gsplat", "gsplat"), ("mapanything", "mapanything"),
                     ("huggingface_hub", "huggingface_hub"), ("diffusers", "diffusers"), ("peft", "peft"), ("cv2", "opencv"), ("av", "av"), ("einops", "einops"), ("hydra", "hydra")):
        info[key] = importlib.util.find_spec(mod) is not None
    # CorridorKey runs in its own environment (venv-corridorkey): is it there?
    from .tasks.corridorkey import corridorkey_python
    info["corridorkey_env"] = bool(home) and corridorkey_python(home) is not None
    # GeoGen too (venv-geogen: NVIDIA only)
    from .tasks.geogen import geogen_python
    info["geogen_env"] = bool(home) and geogen_python(home) is not None
    return info


class Worker:
    def __init__(self, home, poll=0.5):
        self.home = os.path.abspath(home)
        self.poll = poll
        for d in ("queue", "jobs", "models"):
            os.makedirs(os.path.join(self.home, d), exist_ok=True)
        self.current = None
        self.started = time.time()
        self.packages = probe_packages(self.home)
        # the splat environment, tested in the background (starting its python takes a few seconds)
        threading.Thread(target=self._probe_splat, daemon=True).start()
        self.lock = threading.Lock()
        self.quit = False
        self.loop_time = time.time()  # the main loop's last pass: Welder restarts a worker whose loop hangs between jobs
        self.started_by_welder = False  # Welder launched it: the last Welder to quit stops it (one started by hand stays)

    def _probe_splat(self):
        from .subtask import check_directml_env, check_splat_env
        r = check_splat_env(self.home)
        if r is not None:
            with self.lock:
                self.packages = dict(self.packages, splat_env=r)
        from .tasks.corridorkey import corridorkey_python
        from .subtask import check_torch_env
        ck = corridorkey_python(self.home)
        if ck:  # a half-installed PyTorch there: the panel offers Update ML before a Key fails
            r = check_torch_env(ck)
            with self.lock:
                self.packages = dict(self.packages, corridorkey_torch=r)
                if r.get("error"):
                    self.packages["corridorkey_env"] = False
        r = check_directml_env(self.home)  # AMD / DirectX 12 GPUs on Windows: the masking tasks run there
        if r is not None:
            with self.lock:
                self.packages = dict(self.packages, directml_env=r)

    # ------------------------------------------------------------ heartbeat
    def heartbeat(self):
        while not self.quit:
            with self.lock:
                cur = self.current
            atomic_write_json(os.path.join(self.home, "worker.json"), {
                "pid": os.getpid(), "time": time.time(), "started": self.started, "version": __version__,
                "job": cur, "tasks": sorted(TASKS), "packages": self.packages, "loop": self.loop_time,
                "started_by_welder": self.started_by_welder, "code": CODE_DIR,
            })
            for _ in range(20):
                if self.quit:
                    break
                time.sleep(0.1)

    # ------------------------------------------------------------ queue
    def next_job(self):
        q = os.path.join(self.home, "queue")
        try:
            names = [(os.path.getmtime(os.path.join(q, n)), n) for n in os.listdir(q) if not n.startswith(".")]
        except OSError:
            return None
        for _, n in sorted(names):
            jobdir = job_dir(self.home, n)
            if os.path.exists(os.path.join(jobdir, "job.json")):
                # take it off the queue (a rename only one worker can win), so two workers sharing the ML
                # home never run the same job at once (#152)
                try:
                    os.replace(os.path.join(q, n), os.path.join(q, ".taken." + n))
                except OSError:
                    continue
                return n
            try:  # a stale queue entry
                os.remove(os.path.join(q, n))
            except OSError:
                pass
        return None

    def run_job(self, key):
        jobdir = job_dir(self.home, key)
        ctx = JobContext(self.home, jobdir)
        try:
            from .util import apply_hf_token
            apply_hf_token(self.home)
            job = read_json(os.path.join(jobdir, "job.json"))
            name = job.get("task")
            ctx.log(f"job {key}: {name}")
            if os.path.exists(ctx.cancel_path):
                raise Cancelled()
            fn = TASKS.get(name)
            if fn is None:
                raise RuntimeError(f"unknown task '{name}' (this worker has: {', '.join(sorted(TASKS))})")
            with self.lock:
                self.current = key
            ctx.status("running", 0.0, "starting")
            result = fn(ctx, job.get("params", {})) or {}
            atomic_write_json(os.path.join(jobdir, "result.json"), result)
            ctx.status("done", 1.0, result.get("message", "done"))
            ctx.log("done")
        except Cancelled:
            ctx.status("cancelled", ctx.last_progress, "cancelled")
            ctx.log("cancelled")
        except Exception as e:  # noqa: BLE001
            tb = traceback.format_exc()
            ctx.log(tb)
            msg = f"{type(e).__name__}: {e}"
            ctx.status("error", ctx.last_progress, msg[:2000])
        finally:
            with self.lock:
                self.current = None
            for n in (key, ".taken." + key):
                try:
                    os.remove(os.path.join(self.home, "queue", n))
                except OSError:
                    pass
            ctx.close()
            from .device import empty_cache
            empty_cache()

    @staticmethod
    def idle_release_seconds():
        """How long the worker keeps models in GPU memory with nothing to do (WELDER_ML_IDLE_RELEASE_S, default
        120 s; 0 keeps them). A model left loaded holds most of the card, and the viewer and the desktop share
        it: Windows then moves their memory about, which shows as glitches on screen (#210)."""
        try:
            return float(os.environ.get("WELDER_ML_IDLE_RELEASE_S") or os.environ.get("STRATA_ML_IDLE_RELEASE_S") or 120)
        except ValueError:
            return 120.0

    @staticmethod
    def release_models():
        """Drop the models the tasks keep between jobs (the next job loads them again, from disk) and give the
        GPU memory back."""
        dropped = []
        for name, m in list(sys.modules.items()):
            if not name.startswith(__package__ + ".tasks.") or m is None:
                continue
            try:
                if callable(getattr(m, "unload", None)):
                    m.unload()
                    dropped.append(name.rsplit(".", 1)[-1])
                    continue
                for attr in ("_LOADED", "_PIPE"):
                    d = getattr(m, attr, None)
                    if isinstance(d, dict) and any(v is not None for v in d.values()):
                        if attr == "_PIPE":
                            for k in d:
                                d[k] = None
                        else:
                            d.clear()
                        dropped.append(name.rsplit(".", 1)[-1])
            except Exception:  # noqa: BLE001
                pass
        from .util import free_gpu
        try:
            free_gpu()
        except Exception:  # noqa: BLE001
            pass
        if dropped:
            print(f"idle: let go of the loaded models ({', '.join(sorted(set(dropped)))}) and their GPU memory", flush=True)

    CODE_CHECK = 5.0  # seconds between looks at the code on disk

    @staticmethod
    def code_stamp():
        """What the worker's code on disk looks like (names, sizes, times of strata_ml's .py and .json files):
        a new Welder copied over the old one changes it, and the worker exits to be relaunched on the new code."""
        root = os.path.dirname(os.path.abspath(__file__))
        files = [os.path.join(os.path.dirname(root), "strata_ml_worker.py")]
        for d, _, names in os.walk(root):
            files += [os.path.join(d, n) for n in names if n.endswith((".py", ".json"))]
        out = []
        for f in sorted(files):
            try:
                st = os.stat(f)
            except OSError:
                continue
            out.append((os.path.relpath(f, root), st.st_size, int(st.st_mtime)))
        return tuple(out)

    def loop(self, once=False):
        hb = threading.Thread(target=self.heartbeat, daemon=True)
        hb.start()
        stop = os.path.join(self.home, "stop")
        try:
            os.remove(stop)
        except OSError:
            pass
        print(f"Welder ML worker {__version__} in {self.home}; tasks: {', '.join(sorted(TASKS))}", flush=True)
        print(f"packages: {json.dumps(self.packages)}", flush=True)
        code, checked = self.code_stamp(), time.time()
        last_job, released = time.time(), True
        idle_release = self.idle_release_seconds()
        try:
            while True:
                self.loop_time = time.time()
                if os.path.exists(stop):
                    os.remove(stop)
                    break
                if not once and time.time() - checked > self.CODE_CHECK:
                    checked = time.time()
                    if self.code_stamp() != code:  # (between jobs only: queued jobs wait for the new worker)
                        print("the worker's code changed on disk (Welder was updated): exiting so Welder starts the new one",
                              flush=True)
                        break
                key = self.next_job()
                if key:
                    self.run_job(key)
                    last_job, released = time.time(), False
                    if once:
                        break
                elif once:
                    break
                else:
                    if not released and idle_release > 0 and time.time() - last_job > idle_release:
                        released = True
                        self.release_models()
                    time.sleep(self.poll)
        finally:
            self.quit = True
            hb.join(timeout=3)
            try:
                os.remove(os.path.join(self.home, "worker.json"))
            except OSError:
                pass


# The ml folder this worker runs from (the one with strata_ml_worker.py). Welder replaces an idle worker
# whose folder isn't its own: one left running by an older Welder unzipped somewhere else keeps its old
# code (its own folder never changes, so the code check in loop() never fires).
CODE_DIR = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_instance_lock = None  # held open for the worker's whole life; the OS lets go when the process ends


def single_instance(home):
    """Take this machine's lock for the ML home. False when another worker on this machine holds it (#152: two
    workers fought over the GPU when Start was pressed while one was still loading). The lock file lives in
    this machine's temp folder, so a worker on another machine sharing the ML home still runs."""
    global _instance_lock
    import hashlib
    import tempfile
    tag = hashlib.sha1(os.path.normcase(os.path.abspath(home)).encode("utf-8")).hexdigest()[:16]
    path = os.path.join(tempfile.gettempdir(), f"welder-ml-worker-{tag}.lock")
    try:
        f = open(path, "a+")
    except OSError:
        return True  # (no lock file possible: run, as before)
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return False
    _instance_lock = f
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description="Welder ML worker")
    ap.add_argument("--home", default=os.environ.get("STRATA_ML_HOME") or default_home())
    ap.add_argument("--once", action="store_true", help="run queued jobs until the queue is empty, then exit")
    ap.add_argument("--log", help="append stdout/stderr to this file")
    ap.add_argument("--started-by-welder", action="store_true",
                    help="(set by Welder) stop when the last Welder using this worker quits")
    a = ap.parse_args(argv)
    os.makedirs(a.home, exist_ok=True)
    if a.log:
        f = open(a.log, "a", buffering=1, encoding="utf-8")
        sys.stdout = sys.stderr = f
    # Hugging Face and torch.hub caches live in the ML home too (a copied ML home brings them along);
    # offline mode (airgapped machines) keeps everything off the network.
    from .util import apply_vram_limit, setup_environment
    off = setup_environment(a.home)
    if not a.once and not single_instance(a.home):
        print("another Welder ML worker is already running for this ML home: exiting", flush=True)
        return
    load_tasks()
    w = Worker(a.home)
    w.started_by_welder = a.started_by_welder
    w.packages["offline"] = off
    cap = apply_vram_limit()
    if cap:
        w.packages["vram_limit_gb"] = cap
    if a.once:
        while True:
            key = w.next_job()
            if not key:
                break
            w.run_job(key)
        return
    w.loop()


if __name__ == "__main__":
    main()
