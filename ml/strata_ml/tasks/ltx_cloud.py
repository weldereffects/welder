"""LTX Compositing on Lightricks' cloud API (a paid service: the clip is uploaded to LTX).

The input is a rough composite: the plate with a CG element already placed and tracked in it. LTX relights the
element from the plate, adds contact shadows and reflections, and matches its focus and edges; the rest of the
plate stays as it is. There are no open weights for it, so it can't run on this machine's GPU.

Steps: encode the src frames as a movie (H.264, or ProRes 4444 to keep alpha), ask LTX for an upload URL
(POST /v1/upload), PUT the movie there, submit POST /v2/video-compositing {video_uri, prompt}, poll
GET /v2/video-compositing/{id} until it's completed or failed, download result.video_url and write its frames.

Nothing here runs unless cloud nodes are on (<ml home>/cloud, Preferences > Cloud) and offline mode is off.
The API key: LTXV_API_KEY / WELDER_LTX_API_KEY, else <ml home>/ltx-api-key.dat (Windows: encrypted for this
user with DPAPI, as Welder saves it). The key never goes into the job or its log.

A submitted job is remembered in the job folder (remote.json), so a worker restart picks up the same LTX job
instead of paying for a second one, and the job key is sent as the Idempotency-Key for the same reason.
LTX has no cancel endpoint: cancelling stops the wait, but a job LTX already started is still billed.
"""

import json
import os
import random
import time
import urllib.error
import urllib.request

import numpy as np

from ..util import offline, srgb_decode, srgb_encode

API = os.environ.get("WELDER_LTX_API_URL", "https://api.ltx.io").rstrip("/")
KEY_FILE = "ltx-api-key.dat"
CLOUD_FILE = "cloud"

# the API's limits (docs.ltx.io, video compositing)
MAX_BYTES = 100 * 1024 * 1024
MAX_SECONDS = 20.0
MIN_FPS, MAX_FPS = 20.0, 60.0
LONG_SIDE = (448, 3840)
SHORT_SIDE = (256, 2176)
# frame caps the docs list (both these and the 20 s limit apply); sizes between are held to the nearest
# listed size's pixel budget, which is about the same for all of them
FRAME_CAPS = ((1280 * 720, 1689), (1920 * 1080, 761), (2560 * 1440, 417), (3840 * 2160, 185))
# dollars per second of input by its short side
PRICES = ((720, 0.20), (1080, 0.40), (1440, 0.80), (2176, 1.60))
POLL_SECONDS = 5.0


class LtxError(RuntimeError):
    pass


# ---------------------------------------------------------------- settings
def cloud_enabled(home):
    return bool(home) and os.path.exists(os.path.join(home, CLOUD_FILE))


def _dpapi_decrypt(data):
    import ctypes
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    buf = ctypes.create_string_buffer(data, len(data))
    src = Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    out = Blob()
    if not ctypes.windll.crypt32.CryptUnprotectData(ctypes.byref(src), None, None, None, None, 0x1, ctypes.byref(out)):
        return None
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(out.pbData)


def api_key(home):
    for v in ("LTXV_API_KEY", "WELDER_LTX_API_KEY"):
        k = os.environ.get(v, "").strip()
        if k:
            return k
    path = os.path.join(home or "", KEY_FILE)
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return ""
    if os.name == "nt":
        plain = _dpapi_decrypt(data)
        if plain is None:  # saved by another Windows user, or on another machine
            raise LtxError("the saved LTX API key can't be read on this account: save it again in Preferences > Cloud")
        data = plain
    return data.decode("utf-8", "replace").strip()


# ---------------------------------------------------------------- sizes and cost
def even(n):
    return max(2, int(round(n / 2.0)) * 2)


def fit_size(w, h, max_side):
    """The size the clip is sent at: the long side at most max_side (and the API's 3840), short side at most 2176,
    and both at least the API's minimum; even, so H.264 4:2:0 takes it."""
    s = min(1.0, float(max_side) / max(w, h), float(LONG_SIDE[1]) / max(w, h), float(SHORT_SIDE[1]) / min(w, h))
    s = max(s, float(LONG_SIDE[0]) / max(w, h), float(SHORT_SIDE[0]) / min(w, h))
    return even(w * s), even(h * s)


def frame_cap(w, h):
    px = w * h
    for size, cap in FRAME_CAPS:
        if px <= size:
            return cap if px == size else int(size * cap / max(px, 1))
    size, cap = FRAME_CAPS[-1]
    return int(size * cap / px)


def price_per_second(w, h):
    short = min(w, h)
    for edge, price in PRICES:
        if short <= edge:
            return price
    return PRICES[-1][1]


def check_limits(w, h, n, fps):
    if not (MIN_FPS <= fps <= MAX_FPS):
        raise LtxError(f"LTX Compositing takes 20 to 60 fps; the comp is {fps:g} fps")
    secs = n / fps
    if secs > MAX_SECONDS + 1e-6:
        raise LtxError(f"LTX Compositing takes at most 20 seconds; {n} frames at {fps:g} fps is {secs:.1f} s "
                       "(set a custom frame range)")
    cap = frame_cap(w, h)
    if n > cap:
        raise LtxError(f"LTX Compositing takes at most {cap} frames at {w}x{h}; this is {n} (lower max size or "
                       "the frame range)")


# ---------------------------------------------------------------- movies
def encode(path, frames, fps, codec="h264", crf=10):
    """frames: list of H x W x 3 or 4 float [0,1] (display-referred). H.264 (near-lossless) or ProRes 4444."""
    import av
    from fractions import Fraction
    h, w = frames[0].shape[:2]
    rate = Fraction(fps).limit_denominator(1001)
    c = av.open(path, mode="w")
    try:
        if codec == "prores":
            s = c.add_stream("prores_ks", rate=rate)
            s.options = {"profile": "4444", "vendor": "apl0", "alpha_bits": "16"}
            s.pix_fmt = "yuva444p10le"
            fmt = "rgba64le"
        else:
            s = c.add_stream("libx264", rate=rate)
            s.options = {"crf": str(crf), "preset": "medium"}
            s.pix_fmt = "yuv420p"
            fmt = "rgb24"
        s.width, s.height = w, h
        for f in frames:
            if fmt == "rgb24":
                img = (np.clip(f[..., :3], 0, 1) * 255.0 + 0.5).astype(np.uint8)
            else:
                if f.shape[2] == 3:
                    f = np.concatenate([f, np.ones_like(f[..., :1])], axis=2)
                img = (np.clip(f[..., :4], 0, 1) * 65535.0 + 0.5).astype(np.uint16)
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format=fmt)
            for p in s.encode(vf):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    finally:
        c.close()


def decode(path):
    """A movie's frames as H x W x 4 float [0,1] (alpha 1 when it has none), in order."""
    import av
    out = []
    with av.open(path) as c:
        st = c.streams.video[0]
        has_alpha = "a" in (st.codec_context.pix_fmt or "").replace("gray", "")
        for fr in c.decode(st):
            if has_alpha:
                a = fr.to_ndarray(format="rgba64le").astype(np.float32) / 65535.0
            else:
                rgb = fr.to_ndarray(format="rgb48le").astype(np.float32) / 65535.0
                a = np.concatenate([rgb, np.ones_like(rgb[..., :1])], axis=2)
            out.append(a)
    return out


# ---------------------------------------------------------------- HTTP
def _request(method, url, key=None, body=None, headers=None, timeout=120):
    h = dict(headers or {})
    if key:
        h["Authorization"] = "Bearer " + key
    data = None
    if body is not None:
        if isinstance(body, (dict, list)):
            data = json.dumps(body).encode("utf-8")
            h.setdefault("Content-Type", "application/json")
        else:
            data = body
    h.setdefault("User-Agent", "Welder")
    req = urllib.request.Request(url, data=data, method=method, headers=h)
    return urllib.request.urlopen(req, timeout=timeout)


def _error_text(e):
    try:
        j = json.loads(e.read().decode("utf-8", "replace"))
        err = j.get("error") if isinstance(j, dict) else None
        if isinstance(err, dict):
            return err.get("type", ""), err.get("message", "")
    except Exception:  # noqa: BLE001
        pass
    return "", ""


def _http_error(e, what):
    typ, msg = _error_text(e)
    if e.code == 401:
        return LtxError("LTX didn't accept the API key: check it in Preferences > Cloud")
    if e.code == 402:
        return LtxError("the LTX account is out of credit (console.ltx.io): " + (msg or "insufficient funds"))
    return LtxError(f"LTX {what} failed (HTTP {e.code}{', ' + typ if typ else ''}): {msg or e.reason}")


def call(ctx, method, url, key, body=None, what="request", tries=5, headers=None):
    """JSON in, JSON out; retries rate limits, server errors and dropped connections with backoff."""
    delay = 2.0
    for i in range(tries):
        try:
            with _request(method, url, key, body, headers=headers) as r:
                return json.loads(r.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and i < tries - 1:
                wait = e.headers.get("Retry-After") if e.headers else None
                try:
                    wait = float(wait) if wait else delay
                except ValueError:
                    wait = delay
                ctx.log(f"LTX {what}: HTTP {e.code}, trying again in {wait:.0f} s")
                sleep(ctx, wait)
                delay *= 2
                continue
            raise _http_error(e, what) from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if i < tries - 1:
                ctx.log(f"LTX {what}: {e}, trying again in {delay:.0f} s")
                sleep(ctx, delay)
                delay *= 2
                continue
            raise LtxError(f"couldn't reach LTX ({API}): {e}") from e
    raise LtxError(f"LTX {what} failed")


def ctx_key(ctx):
    return os.path.basename(os.path.normpath(ctx.jobdir))


def sleep(ctx, secs):
    end = time.time() + secs
    while time.time() < end:
        ctx.check()
        time.sleep(min(0.25, max(0.0, end - time.time())))


def upload(ctx, key, path, mime):
    u = call(ctx, "POST", API + "/v1/upload", key, body={}, what="upload request")
    headers = dict(u.get("required_headers") or {})
    headers["Content-Type"] = mime
    size = os.path.getsize(path)
    headers["Content-Length"] = str(size)
    with open(path, "rb") as f:
        data = f.read()
    for i in range(3):
        try:
            with _request("PUT", u["upload_url"], None, data, headers=headers, timeout=600):
                break
        except urllib.error.HTTPError as e:
            if e.code >= 500 and i < 2:
                sleep(ctx, 3 * (i + 1))
                continue
            raise LtxError(f"uploading the clip to LTX failed (HTTP {e.code}): {e.reason}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if i < 2:
                sleep(ctx, 3 * (i + 1))
                continue
            raise LtxError(f"uploading the clip to LTX failed: {e}") from e
    return u["storage_uri"]


def download(ctx, url, path):
    for i in range(4):
        try:
            with _request("GET", url, None, timeout=600) as r, open(path, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    ctx.check()
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if i == 3:
                raise LtxError(f"downloading LTX's result failed: {e}") from e
            sleep(ctx, 3 * (i + 1))


# ---------------------------------------------------------------- the task
def run(ctx, p):
    if offline(ctx.home):
        raise LtxError("offline mode is on: LTX Compositing runs on LTX's servers and needs the network")
    if not cloud_enabled(ctx.home):
        raise LtxError("cloud nodes are off: turn them on in Preferences > Cloud")
    key = api_key(ctx.home)
    if not key:
        raise LtxError("no LTX API key: save one in Preferences > Cloud (get one at console.ltx.io)")
    src = ctx.input("src")
    if src is None or not src.frames:
        raise LtxError("connect the src input (the rough composite)")
    frames = list(src.frames)
    fps = float(p.get("fps", 24))
    W, H = src.width, src.height
    sw, sh = fit_size(W, H, int(p.get("max_size", 1920)))
    check_limits(sw, sh, len(frames), fps)
    srgb = p.get("colorspace", "sRGB") == "sRGB"
    prores = p.get("codec", "H.264") == "ProRes 4444"
    prompt = str(p.get("prompt", "")).strip()[:5000]
    cost = price_per_second(sw, sh) * len(frames) / fps
    remote_path = os.path.join(ctx.jobdir, "remote.json")
    remote = {}
    try:
        with open(remote_path, encoding="utf-8") as f:
            remote = json.load(f)
    except (OSError, ValueError):
        pass

    if not remote.get("id"):
        ctx.progress(0.02, "encoding the clip", force=True)
        import cv2
        movie = os.path.join(ctx.jobdir, "rough.mov" if prores else "rough.mp4")
        imgs = []
        for i, f in enumerate(frames):
            rgb = src.rgb(f)
            if srgb:
                rgb = srgb_encode(rgb)
            img = np.clip(rgb, 0, 1).astype(np.float32)
            if prores:
                img = np.concatenate([img, src.alpha(f)[..., None].astype(np.float32)], axis=2)
            if (img.shape[1], img.shape[0]) != (sw, sh):
                img = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA if sw < img.shape[1] else cv2.INTER_CUBIC)
            imgs.append(img)
            if i % 8 == 0:
                ctx.progress(0.02 + 0.08 * i / len(frames), "reading frames")
        crf = 10
        while True:
            encode(movie, imgs, fps, "prores" if prores else "h264", crf)
            size = os.path.getsize(movie)
            if size <= MAX_BYTES:
                break
            if prores or crf >= 22:
                raise LtxError(f"the clip is {size / 1048576:.0f} MB encoded and LTX takes at most 100 MB: "
                               + ("use H.264, " if prores else "") + "lower max size or shorten the frame range")
            crf += 6
            ctx.log(f"{size / 1048576:.0f} MB is over LTX's 100 MB: encoding again at crf {crf}")
        del imgs
        ctx.log(f"LTX Compositing: {len(frames)} frames at {sw}x{sh}, {fps:g} fps, "
                f"{'ProRes 4444' if prores else 'H.264'} {size / 1048576:.1f} MB; about ${cost:.2f}")
        ctx.progress(0.12, f"uploading {size / 1048576:.0f} MB to LTX", force=True)
        uri = upload(ctx, key, movie, "video/quicktime" if prores else "video/mp4")
        ctx.check()
        body = {"video_uri": uri}
        if prompt:
            body["prompt"] = prompt
        ctx.progress(0.2, "submitting to LTX", force=True)
        r = call(ctx, "POST", API + "/v2/video-compositing", key, body=body, what="submit",
                 headers={"Idempotency-Key": ctx_key(ctx)})
        remote = {"id": r.get("id"), "submitted": time.time(), "cost": round(cost, 2), "size": [sw, sh]}
        if not remote["id"]:
            raise LtxError(f"LTX didn't return a job id: {r}")
        with open(remote_path, "w", encoding="utf-8") as f:
            json.dump(remote, f)
        try:
            os.remove(movie)
        except OSError:
            pass
        ctx.log(f"LTX job {remote['id']} submitted")
    else:
        ctx.log(f"picking up LTX job {remote['id']} submitted earlier")

    # wait
    t0 = time.time()
    url = API + "/v2/video-compositing/" + remote["id"]
    while True:
        try:
            st = call(ctx, "GET", url, key, what="status")
        except LtxError as e:
            if "HTTP 404" in str(e):
                try:
                    os.remove(remote_path)
                except OSError:
                    pass
                raise LtxError("LTX no longer has this job (results are kept 24 hours): run it again") from e
            raise
        state = st.get("status", "")
        if state == "completed":
            break
        if state == "failed":
            try:
                os.remove(remote_path)  # a failed job can't be resumed: the next run submits again
            except OSError:
                pass
            err = st.get("error") or {}
            raise LtxError(f"LTX Compositing failed ({err.get('type', 'error')}): {err.get('message', 'no reason given')}")
        mins = (time.time() - t0) / 60.0
        what = "waiting in LTX's queue" if state == "pending" else "LTX is compositing"
        # no progress from the API: creep towards 85 %
        frac = 0.2 + 0.65 * (1 - 1 / (1 + mins / 2.0))
        ctx.progress(frac, f"{what} ({mins:.0f} min)", force=True)
        sleep(ctx, POLL_SECONDS + random.uniform(0, 1))

    video_url = (st.get("result") or {}).get("video_url")
    if not video_url:
        raise LtxError(f"LTX finished without a video: {st}")
    ctx.progress(0.88, "downloading the result", force=True)
    out = os.path.join(ctx.jobdir, "composite" + (".mov" if prores else ".mp4"))
    download(ctx, video_url, out)
    ctx.progress(0.94, "reading the result", force=True)
    import cv2
    got = decode(out)
    if not got:
        raise LtxError("LTX's result has no frames")
    if len(got) != len(frames):
        ctx.log(f"note: LTX returned {len(got)} frames for {len(frames)}")
    for i, f in enumerate(frames):
        img = got[min(i, len(got) - 1)]
        # odd sizes come back padded by a pixel
        img = img[:sh, :sw]
        if (img.shape[1], img.shape[0]) != (W, H):
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC if W > img.shape[1] else cv2.INTER_AREA)
        rgb = np.clip(img[..., :3], 0, 1)
        if srgb:
            rgb = srgb_decode(rgb)
        a = np.clip(img[..., 3:4], 0, 1) if prores else np.ones_like(rgb[..., :1])
        ctx.write_frame("rgba", f, np.concatenate([rgb, a], axis=2))
    return ctx.result(message=f"LTX Compositing: {len(frames)} frames (about ${remote.get('cost', cost):.2f})",
                      ltx_job=remote["id"], movie=os.path.basename(out))
