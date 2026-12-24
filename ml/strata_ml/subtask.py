"""Run one task of a job in a child process, possibly with another Python.

Gaussian splat training uses gsplat, whose prebuilt CUDA wheels exist for
PyTorch 2.4 / Python 3.10 only (newer versions compile their kernels on
first use, which needs the CUDA toolkit and a C++ compiler). Welder's setup
makes a second environment for it (venv-splat); the worker, which runs on
the newer PyTorch the LTX pipelines need, hands the training to it:

  python -m strata_ml.subtask <home> <jobdir> <task>

The child reports progress through the job's status.json like any task,
reads parameter overrides from <jobdir>/_params.json and writes its result
to <jobdir>/_subresult.json.
"""

import json
import os
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def splat_python(home):
    """The python of the splat environment, if there is one."""
    p = os.environ.get("STRATA_ML_SPLAT_PYTHON")
    if p and os.path.exists(p):
        return p
    for rel in (("venv-splat", "Scripts", "python.exe"), ("venv-splat", "bin", "python")):
        q = os.path.join(home, *rel)
        if os.path.exists(q):
            return q
    return None


_SPLAT_CHECK = (
    "import sys, json\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from strata_ml.winfix import fix_torch_openmp\n"
    "fix_torch_openmp()\n"
    "r = {}\n"
    "try:\n"
    "    import torch\n"
    "    r['torch'] = torch.__version__\n"
    "    r['cuda'] = bool(torch.cuda.is_available())\n"
    "except Exception as e:\n"
    "    r['error'] = '%s: %s' % (type(e).__name__, e)\n"
    "if 'error' not in r:\n"
    "    try:\n"
    "        import gsplat\n"
    "        r['gsplat'] = gsplat.__version__\n"
    "    except Exception as e:\n"
    "        r['gsplat_error'] = '%s: %s' % (type(e).__name__, e)\n"
    "if 'gsplat' in r and r.get('cuda'):\n"  # loading isn't enough: run its kernels once (what training does first)
    "    from strata_ml.tasks.gsraster import gsplat_rasterization, _GSPLAT\n"
    "    if gsplat_rasterization() is None:\n"
    "        r['gsplat_run_error'] = str(_GSPLAT['error'])[:600]\n"
    "print(json.dumps(r))\n"
)


# ---------------------------------------------------------------- CorridorKey's environment
_TORCH_CHECK = (
    "import sys, json\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from strata_ml.winfix import fix_torch_openmp\n"
    "fix_torch_openmp()\n"
    "from strata_ml.device import torch_problem\n"
    "r = {}\n"
    "p = torch_problem()\n"
    "if p:\n"
    "    r['error'] = p\n"
    "else:\n"
    "    import torch\n"
    "    r['torch'] = torch.__version__\n"
    "    r['cuda'] = bool(torch.cuda.is_available())\n"
    "print(json.dumps(r))\n"
)


def check_torch_env(python):
    """Does PyTorch load in that environment? {"torch", "cuda"}, or {"error"}."""
    try:
        out = subprocess.run([python, "-c", _TORCH_CHECK, HERE], capture_output=True, text=True, timeout=180,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        lines = [ln for ln in out.stdout.strip().splitlines() if ln.startswith("{")]
        if lines:
            return json.loads(lines[-1])
        return {"error": (out.stderr.strip().splitlines() or ["the environment's python failed"])[-1]}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------- the DirectML environment
# PyTorch has no AMD build for Windows that covers the Radeon range, so on a Windows PC without an NVIDIA or
# Intel Arc GPU ML setup makes venv-directml: Python 3.12, PyTorch 2.4.1 and Microsoft's torch-directml, which
# runs PyTorch on any DirectX 12 GPU. The AI masking tasks (TrackMask's SAM 2.1, OWLv2 text find, the matte
# refiners) run there, through run_in; everything else stays in the main environment.
DIRECTML_TASKS = ("segment", "textfind", "matte_refine")


def directml_python(home):
    """The python of the DirectML environment, if there is one."""
    p = os.environ.get("STRATA_ML_DIRECTML_PYTHON")
    if p and os.path.exists(p):
        return p
    if not home:
        return None
    for rel in (("venv-directml", "Scripts", "python.exe"), ("venv-directml", "bin", "python")):
        q = os.path.join(home, *rel)
        if os.path.exists(q):
            return q
    return None


def accelerated_python(home, task):
    """The Python to hand `task` to so it runs on the GPU, or None to run it here: the DirectML environment, for
    the masking tasks, when this worker's own PyTorch has no GPU (and WELDER_ML_DEVICE doesn't ask for the CPU)."""
    if task not in DIRECTML_TASKS or os.environ.get("STRATA_ML_SUBTASK"):
        return None
    from .device import current, requested
    if requested() not in ("auto", "directml") or current().is_gpu:
        return None
    return directml_python(home)


_DIRECTML_CHECK = (
    "import sys, json\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "r = {}\n"
    "try:\n"
    "    import torch\n"
    "    r['torch'] = torch.__version__\n"
    "    import torch_directml\n"
    "    r['adapters'] = [str(torch_directml.device_name(i)) for i in range(torch_directml.device_count())]\n"
    "    from strata_ml.device import detect\n"
    "    d = detect('directml')\n"
    "    r['gpu'] = d.name if d.kind == 'directml' else None\n"
    "    if d.kind == 'directml':\n"  # loading isn't enough: run something on it
    "        x = torch.ones(64, 64, device=d.torch_device)\n"
    "        r['ok'] = float((x @ x).sum().cpu()) == 64.0 ** 3\n"
    "except Exception as e:\n"
    "    r['error'] = '%s: %s' % (type(e).__name__, e)\n"
    "print(json.dumps(r))\n"
)


def check_directml_env(home):
    """Does the DirectML environment load and see a GPU? None when there's no such environment."""
    py = directml_python(home)
    if not py:
        return None
    try:
        out = subprocess.run([py, "-c", _DIRECTML_CHECK, HERE], capture_output=True, text=True, timeout=180,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        lines = [ln for ln in out.stdout.strip().splitlines() if ln.startswith("{")]
        if lines:
            return json.loads(lines[-1])
        return {"error": (out.stderr.strip().splitlines() or ["the DirectML environment's python failed"])[-1]}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


# PyTorch's CUDA errors end with boilerplate; the first real line says what went wrong.
_BOILERPLATE = ("CUDA kernel errors might be", "For debugging consider passing", "Compile with `TORCH_USE_CUDA_DSA`",
                "Search for `cudaErrorIllegalAddress`", "Exception raised from")


def error_summary(e):
    lines = [ln.strip() for ln in str(e).splitlines() if ln.strip()]
    useful = [ln for ln in lines if not ln.startswith(_BOILERPLATE)]
    return f"{type(e).__name__}: {(useful or lines or [''])[0]}"


def is_cuda_failure(msg):
    low = msg.lower()
    return any(k in low for k in ("cuda error", "illegal memory access", "device-side assert", "cublas", "cudnn",
                                  "torch_use_cuda_dsa", "misaligned address", "launch failure", "unspecified launch"))


def check_splat_env(home):
    """Can the splat environment import torch (and gsplat)? None when there's no such environment."""
    py = splat_python(home)
    if not py:
        return None
    try:
        out = subprocess.run([py, "-c", _SPLAT_CHECK, HERE], capture_output=True, text=True, timeout=180,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        lines = [ln for ln in out.stdout.strip().splitlines() if ln.startswith("{")]
        if lines:
            return json.loads(lines[-1])
        return {"error": (out.stderr.strip().splitlines() or ["the splat environment's python failed"])[-1]}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


class SubprocessCrashed(RuntimeError):
    """The task's process ended without a result or an error of its own: a crash in native code (a GPU driver,
    DirectML), or Windows / the OS ending it. Says how it ended and the last thing it printed."""


def exit_description(code):
    if code is None:
        return "still running"
    if -256 < code < 0:
        return f"killed by signal {-code}"
    u = code & 0xFFFFFFFF
    known = {0xC0000005: "access violation", 0xC00000FD: "stack overflow", 0xC0000409: "stack buffer overrun",
             0xC0000017: "out of memory", 0xC000001D: "illegal instruction", 0xC0000374: "heap corruption",
             0xC0000142: "a DLL failed to initialise", 0xC0000135: "a DLL is missing"}
    if u >= 0x80000000:
        return f"exit code 0x{u:08X}" + (f" ({known[u]})" if u in known else "")
    return f"exit code {code}"


def _tail(path, n=4000):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    return [ln.rstrip() for ln in text.splitlines() if ln.strip()]


def run_in(python, ctx, task, params, extra_env=None):
    """Run `task` for ctx's job with `python`; returns the task's result. Raises on error / cancel."""
    from .util import Cancelled, atomic_write_json
    atomic_write_json(os.path.join(ctx.jobdir, "_params.json"), params)
    res_path = os.path.join(ctx.jobdir, "_subresult.json")
    err_path = os.path.join(ctx.jobdir, "_suberror.txt")
    out_path = os.path.join(ctx.jobdir, "_suboutput.txt")
    for p in (res_path, err_path, out_path):
        try:
            os.remove(p)
        except OSError:
            pass
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + os.pathsep + env.get("PYTHONPATH", "")
    env["STRATA_ML_SUBTASK"] = "1"  # (the child runs the task itself, never hands it on again)
    env.update(extra_env or {})
    ctx.log(f"running {task} with {python}")
    # (its output to a file: when it crashes in native code, the last lines are all there is to go on)
    out = open(out_path, "wb")
    try:
        proc = subprocess.Popen([python, "-m", "strata_ml.subtask", ctx.home, ctx.jobdir, task], env=env, cwd=HERE,
                                stdout=out, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    finally:
        out.close()
    try:
        while proc.poll() is None:
            if os.path.exists(ctx.cancel_path):
                for _ in range(100):  # the child stops at its next check; give it a moment
                    if proc.poll() is not None:
                        break
                    time.sleep(0.1)
                if proc.poll() is None:
                    proc.kill()
                raise Cancelled()
            time.sleep(0.25)
    except BaseException:
        if proc.poll() is None:
            proc.kill()
        raise
    finally:  # into the worker's own output, worker.log, as when the child wrote there itself: after a cancel too
        try:  # (a job stopped because it hung is the one whose log is asked for)
            with open(out_path, encoding="utf-8", errors="replace") as f:
                sys.stdout.write(f.read())
            sys.stdout.flush()
        except (OSError, ValueError):
            pass
    if os.path.exists(res_path):
        with open(res_path, encoding="utf-8") as f:
            return json.load(f)
    if os.path.exists(ctx.cancel_path):
        raise Cancelled()
    if not os.path.exists(err_path):
        tail = _tail(out_path)
        last = next((ln.strip() for ln in reversed(tail) if not ln.lstrip().startswith(("File ", "^", "~"))), "")
        raise SubprocessCrashed(f"the {task} process stopped ({exit_description(proc.returncode)})"
                                + (f"; its last words: {last[:200]}" if last else ""))
    msg = f"the {task} process failed"
    with open(err_path, encoding="utf-8") as f:
        lines = [ln for ln in f.read().strip().splitlines() if ln.strip()]
        msg = lines[0] if lines else msg
    if msg.startswith("RuntimeError: "):  # raised again below as a RuntimeError: don't say it twice
        msg = msg[len("RuntimeError: "):]
    raise RuntimeError(msg)


def main():
    home, jobdir, task = sys.argv[1], sys.argv[2], sys.argv[3]
    from .winfix import fix_torch_openmp
    fix_torch_openmp()  # before anything imports torch
    from .tasks import core_tasks
    from .util import Cancelled, JobContext, apply_vram_limit, atomic_write_json
    apply_vram_limit()  # (the environment, offline mode included, comes from the worker)
    ctx = JobContext(home, jobdir)
    try:
        with open(os.path.join(jobdir, "_params.json"), encoding="utf-8") as f:
            params = json.load(f)
        result = core_tasks()[task](ctx, params)
        atomic_write_json(os.path.join(jobdir, "_subresult.json"), result)
    except Cancelled:
        sys.exit(2)
    except Exception as e:  # noqa: BLE001
        ctx.log(traceback.format_exc())
        with open(os.path.join(jobdir, "_suberror.txt"), "w", encoding="utf-8") as f:
            f.write(error_summary(e) + "\n")
        sys.exit(1)
    finally:
        ctx.close()


if __name__ == "__main__":
    main()
