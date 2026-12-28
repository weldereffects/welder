"""The model registry (models.json) and downloads from Hugging Face."""

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
HTTP_RETRIES = 2  # extra plain-HTTP attempts after a dropped connection
RETRY_WAIT = 5.0  # seconds


def registry():
    with open(os.path.join(HERE, "models.json"), encoding="utf-8") as f:
        return json.load(f)


def model_info(model_id):
    m = registry()["models"].get(model_id)
    if m is None:
        raise RuntimeError(f"unknown model '{model_id}'")
    return m


def hf_token(home):
    """The token from <home>/hf_token (set in Welder), else the environment / huggingface-cli login."""
    p = os.path.join(home, "hf_token")
    try:
        with open(p, encoding="utf-8") as f:
            t = f.read().strip()
            if t:
                return t
    except OSError:
        pass
    return os.environ.get("HF_TOKEN") or None


def _tree_size(d):
    total = 0
    for root, _, files in os.walk(d):
        for n in files:
            try:
                total += os.path.getsize(os.path.join(root, n))
            except OSError:
                pass
    return total


_DOWNLOAD = r"""
import sys, json
from huggingface_hub import hf_hub_download, snapshot_download
a = json.loads(sys.argv[1])
if a.get("snapshot"):
    snapshot_download(repo_id=a["repo"], local_dir=a["dir"], token=a.get("token"),
                      allow_patterns=a.get("allow_patterns") or None)
else:
    for f in a["files"]:
        hf_hub_download(repo_id=a["repo"], filename=f, local_dir=a["dir"], token=a.get("token"))
"""


def _explain(err, m, has_token=None):
    """The message the ML panel shows for a failed download. `has_token`: whether an HF token was sent
    (None: unknown), which tells apart "no token", "the token is wrong" and "the licence isn't accepted"."""
    url = m.get("license_url") or f"https://huggingface.co/{m['repo']}"
    low = err.lower()
    if _refused(err):
        if _no_space(err):
            return "Not enough disk space for the model."
        if has_token is False:
            return (f"{m['repo']} is gated: Hugging Face only gives it to a logged-in account that accepted its "
                    f"licence. Accept it at {url} (Open licence page), then make a Read token (Get a token) and "
                    f"paste it into HF token in Welder's ML panel.")
        if has_token and "401 client error" in low:
            return (f"{m['repo']} is gated, and Hugging Face didn't accept your HF token (401). Make a new Read "
                    f"token (Get a token) and paste it into HF token in Welder's ML panel.")
        if has_token:
            return (f"{m['repo']} is gated, and the account your HF token belongs to hasn't accepted its licence. "
                    f"Every LTX model and IC-LoRA has its own licence page: accept this one at {url} (Open licence "
                    f"page), then click Download again.")
        return (f"Hugging Face refused the download: {m['repo']} is gated. Open {url} while logged in, accept the "
                f"licence, then paste a Read token (huggingface.co/settings/tokens) into Welder's ML panel.")
    if "proxyerror" in low or "connecterror" in low or "connectionerror" in low or "name resolution" in low \
            or "timed out" in low or "sslerror" in low:
        return "Couldn't reach huggingface.co (network, firewall or proxy). Check the connection and try again."
    if _rust_panic(err):
        return ("Hugging Face's Xet downloader crashed: " + _error_line(err) + ". Click Download again: finished "
                "files are kept. If it keeps failing, see the ML log.")
    if _xet_failed(err):
        return ("The download broke off while writing to disk. Check there is room for the whole model on the "
                "drive Welder keeps models on, then click Download again: finished files are kept.")
    return _error_line(err)


_NOISE = ("note: run with `rust_backtrace", "note: some details are omitted", "stack backtrace:")


def _error_line(err):
    """The line of a failed download's output that says what went wrong.

    The last line is usually the Python exception, but a Rust panic (hf_xet) ends with
    "note: run with `RUST_BACKTRACE=1` ...", which says nothing; use the panic message instead."""
    lines = [ln.strip() for ln in err.strip().splitlines() if ln.strip()]
    for i, ln in enumerate(lines):
        if " panicked at " in ln:  # thread 'x' panicked at src/file.rs:1:2:\n<message>  (or 'message', file:1:2)
            head = ln.split(" panicked at ", 1)[1]
            if head.startswith("'") and "'," in head:  # older Rust: panicked at 'message', src/file.rs:1:2
                return head[1:head.index("',")]
            for nxt in lines[i + 1:]:
                if not nxt.lower().startswith(_NOISE):
                    return nxt
            return head.rstrip(":")
    for ln in reversed(lines):
        if not ln.lower().startswith(_NOISE) and not ln.startswith(("0:", "1:", "at ")):
            return ln
    return "download failed"


def _no_space(err):
    low = err.lower()
    return "no space" in low or "os error 112" in low or "disk full" in low or "not enough space" in low


def _refused(err):
    """Errors another attempt can't fix: a gated repo without access, or a full disk."""
    low = err.lower()
    return _no_space(err) or "gated" in low or "401 client error" in low or "403 client error" in low \
        or "restricted" in low or "access to model" in low


def _rust_panic(err):
    """hf_xet (Rust) panicked. Its output may not mention Xet at all, only the panic and the backtrace note."""
    low = err.lower()
    return " panicked at " in low or "rust_backtrace" in low or "panicexception" in low


def _xet_failed(err):
    low = err.lower()
    return "xet" in low or "reconstruction error" in low or "writer channel closed" in low or _rust_panic(err)


def _network_broke(err):
    low = err.lower()
    return any(k in low for k in ("connection reset", "connectionreset", "incompleteread", "chunkedencodingerror",
                                  "remotedisconnected", "connection aborted", "read timed out", "readtimeout",
                                  "protocolerror", "connection broken", "timed out", "502 server error",
                                  "503 server error", "504 server error"))


def _run_download(ctx, args, env, dest, total, err_path):
    with open(err_path, "w", encoding="utf-8") as err:
        p = subprocess.Popen([sys.executable, "-c", _DOWNLOAD, json.dumps(args)], stdout=err, stderr=err, env=env,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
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
        return p.returncode, f.read()


def download(ctx, params):
    model_id = params["model"]
    m = model_info(model_id)
    dest = ctx.model_dir(model_id)
    from .util import find_model
    have = find_model(ctx.home, model_id)
    if have:
        return {"message": f"already installed in {have}"}
    from .util import offline
    if offline(ctx.home):
        raise RuntimeError(f"Welder's ML is in offline mode, so it can't download {m['label']}. Copy the model in "
                           "by hand (install by hand), or turn offline mode off in the ML panel.")
    try:
        os.makedirs(dest, exist_ok=True)
    except OSError as e:
        raise RuntimeError(f"Can't make the folder {dest} ({e.strerror or e}). Is its drive connected? The models "
                           "folder is set in Preferences > ML models.") from e
    total = float(m.get("size_gb", 1.0)) * 1e9
    token = hf_token(ctx.home)
    if m.get("installer") == "tapnext":  # Google's checkpoint, converted here to ONNX (+ ONNX Runtime)
        from .tasks.tapnext_export import install as install_tapnext
        install_tapnext(ctx, m, dest)
        with open(os.path.join(dest, ".complete"), "w", encoding="utf-8") as f:
            json.dump({"model": model_id, "source": m.get("url"), "time": time.time()}, f)
        return {"message": f"downloaded {m['label']}"}
    if m.get("installer") == "corridorkey":  # its code from GitHub, then its own download script
        from .tasks.corridorkey import install
        install(ctx, m, dest, token)
        with open(os.path.join(dest, ".complete"), "w", encoding="utf-8") as f:
            json.dump({"model": model_id, "repo": m["repo"], "commit": m.get("code", {}).get("commit"), "time": time.time()}, f)
        return {"message": f"downloaded {m['label']}"}
    # Marks the folder as mid-download: a snapshot's small index files arrive first, and they alone made
    # the model look installed (green) seconds into a 20 GB download (#152). Removed once it's complete.
    with open(os.path.join(dest, ".downloading"), "w", encoding="utf-8") as f:
        json.dump({"model": model_id, "repo": m["repo"], "time": time.time()}, f)
    args = {"repo": m["repo"], "files": m.get("files", []), "snapshot": bool(m.get("snapshot")), "dir": dest, "token": token,
            "allow_patterns": m.get("allow_patterns")}  # (a snapshot of only these files: ImageGen's Diffusers parts)
    ctx.log(f"downloading {m['repo']} -> {dest}")
    env = dict(os.environ)
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    env.setdefault("RUST_BACKTRACE", "1")  # so a panic in hf_xet leaves a usable trace in the log
    err_path = os.path.join(ctx.jobdir, "download.err")
    returncode, err_text = _run_download(ctx, args, env, dest, total, err_path)
    if returncode != 0 and not _refused(err_text) and env.get("HF_HUB_DISABLE_XET") != "1":
        # hf_xet sometimes dies on very large files: "Background writer channel closed", or a Rust panic
        # whose output is only "thread ... panicked at ..." and "note: run with RUST_BACKTRACE=1".
        # Files already finished are kept; fetch the rest over plain HTTP, which resumes.
        ctx.log("the Xet downloader failed; retrying over plain HTTP:\n" + err_text)
        env["HF_HUB_DISABLE_XET"] = "1"
        returncode, err_text = _run_download(ctx, args, env, dest, total, err_path)
    for attempt in range(HTTP_RETRIES):  # a 70 GB download over HTTP can lose its connection; each try resumes
        if returncode == 0 or not _network_broke(err_text):
            break
        ctx.log(f"the download lost its connection; trying again ({attempt + 1}/{HTTP_RETRIES}):\n" + err_text)
        time.sleep(RETRY_WAIT)
        returncode, err_text = _run_download(ctx, args, env, dest, total, err_path)
    if returncode != 0:
        ctx.log(err_text)
        raise RuntimeError(_explain(err_text, m, has_token=bool(token)))
    if m.get("onnxruntime"):  # loaded by the editor through ONNX Runtime (AITracker): fetch it too
        from .tasks.tapnext_export import ensure_runtime
        ensure_runtime(ctx)
    with open(os.path.join(dest, ".complete"), "w", encoding="utf-8") as f:
        json.dump({"model": model_id, "repo": m["repo"], "time": time.time()}, f)
    try:
        os.remove(os.path.join(dest, ".downloading"))
    except OSError:
        pass
    return {"message": f"downloaded {m['label']}"}


def delete(ctx, params):
    """Deletes a model Welder downloaded. Only a folder with this model's own download marker: a folder
    picked by hand can hold anything."""
    import shutil
    from .util import _complete_for, _marked_for
    model_id = params["model"]
    info = model_info(model_id)
    d = ctx.model_dir(model_id)
    if not os.path.isdir(d):
        return {"message": f"{model_id} isn't in {d}"}
    if not (_complete_for(d, model_id, info) or _marked_for(d, ".downloading", model_id)):
        raise RuntimeError(f"{d} wasn't downloaded by Welder: delete it by hand")
    shutil.rmtree(d, ignore_errors=True)
    return {"message": f"deleted {model_id}"}
