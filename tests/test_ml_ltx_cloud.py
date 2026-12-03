"""Tests for the worker's LTX Compositing task (LTX's cloud API) against a stand-in API server on localhost:
the upload / submit / poll / download round trip, the API key and Idempotency-Key, resuming a submitted job,
failures, the cloud / offline switches, and the size, limit and price helpers. Nothing goes to the real API.
Needs numpy, PyAV and OpenCV (the ML environment has them).
Run: python -m unittest tests/test_ml_ltx_cloud.py
"""

import http.server
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ml"))

try:
    import av  # noqa: F401
    import cv2  # noqa: F401
    import numpy as np
    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False

KEY = "test-key-123"


class FakeLtx(http.server.BaseHTTPRequestHandler):
    """Just enough of api.ltx.io: the result is the uploaded movie, brightened (so a round trip shows)."""

    state = None

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _authed(self):
        if self.headers.get("Authorization") != "Bearer " + KEY:
            self._json(401, {"type": "error", "error": {"type": "authentication_error", "message": "bad key"}})
            return False
        return True

    def do_POST(self):
        st = self.state
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        if not self._authed():
            return
        base = f"http://127.0.0.1:{self.server.server_port}"
        if self.path == "/v1/upload":
            self._json(200, {"upload_url": base + "/bucket/rough", "storage_uri": "ltx://bucket/uploads/rough",
                             "expires_at": "2026-12-03T13:00:00Z",
                             "required_headers": {"x-goog-if-generation-match": "0"}})
        elif self.path == "/v2/video-compositing":
            j = json.loads(body)
            st["submits"].append({"body": j, "idem": self.headers.get("Idempotency-Key")})
            self._json(202, {"id": "job1", "created_at": "2026-12-03T12:00:00Z"})
        else:
            self._json(404, {"type": "error", "error": {"type": "not_found_error", "message": "?"}})

    def do_PUT(self):
        st = self.state
        n = int(self.headers.get("Content-Length") or 0)
        data = self.rfile.read(n)
        st["put_headers"] = {k.lower(): v for k, v in self.headers.items()}
        st["uploaded"] = data
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        st = self.state
        base = f"http://127.0.0.1:{self.server.server_port}"
        if self.path.startswith("/v2/video-compositing/"):
            if not self._authed():
                return
            st["polls"] += 1
            if st.get("fail"):
                self._json(200, {"id": "job1", "status": "failed",
                                 "error": {"type": "content_filtered_error", "message": "filtered"}})
            elif st["polls"] < 2:
                self._json(200, {"id": "job1", "status": "pending"})
            else:
                self._json(200, {"id": "job1", "status": "completed",
                                 "result": {"video_url": base + "/files/result"}})
        elif self.path == "/files/result":
            data = st.get("result") or st["uploaded"]
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(404)
            self.end_headers()


@unittest.skipUnless(HAVE, "needs numpy, PyAV and OpenCV")
class Helpers(unittest.TestCase):
    def setUp(self):
        from strata_ml.tasks import ltx_cloud
        self.lc = ltx_cloud

    def test_fit_size(self):
        self.assertEqual(self.lc.fit_size(1920, 1080, 1920), (1920, 1080))
        self.assertEqual(self.lc.fit_size(4096, 2160, 4096), (3840, 2024))
        self.assertEqual(self.lc.fit_size(1920, 1080, 1280), (1280, 720))
        w, h = self.lc.fit_size(320, 180, 1920)  # too small: up to the API's minimum
        self.assertTrue(w >= 448 and h >= 256 and w % 2 == 0 and h % 2 == 0)
        self.assertEqual(self.lc.fit_size(1081, 1081, 1920), (1080, 1080))

    def test_price(self):
        self.assertEqual(self.lc.price_per_second(1280, 720), 0.20)
        self.assertEqual(self.lc.price_per_second(1920, 1080), 0.40)
        self.assertEqual(self.lc.price_per_second(2560, 1440), 0.80)
        self.assertEqual(self.lc.price_per_second(3840, 2160), 1.60)

    def test_limits(self):
        self.lc.check_limits(1920, 1080, 480, 24)
        with self.assertRaisesRegex(RuntimeError, "20 seconds"):
            self.lc.check_limits(1280, 720, 500, 24)
        with self.assertRaisesRegex(RuntimeError, "fps"):
            self.lc.check_limits(1920, 1080, 48, 12)
        with self.assertRaisesRegex(RuntimeError, "at most 185 frames"):
            self.lc.check_limits(3840, 2160, 200, 60)
        self.assertEqual(self.lc.frame_cap(1920, 1080), 761)

    def test_movie_round_trip(self):
        d = tempfile.mkdtemp()
        try:
            g = np.linspace(0, 1, 64 * 48, dtype=np.float32).reshape(48, 64)
            fr = [np.stack([g, g * 0.5, 1 - g, np.full_like(g, 0.25)], axis=2) for _ in range(3)]
            p = os.path.join(d, "a.mov")
            self.lc.encode(p, fr, 24, "prores")
            back = self.lc.decode(p)
            self.assertEqual(len(back), 3)
            self.assertLess(float(np.abs(back[1] - fr[1]).mean()), 0.01)
            p = os.path.join(d, "a.mp4")
            self.lc.encode(p, [f[..., :3] for f in fr], 24, "h264")
            back = self.lc.decode(p)
            self.assertEqual(len(back), 3)
            self.assertTrue(np.all(back[0][..., 3] == 1))
            self.assertLess(float(np.abs(back[1][..., :3] - fr[1][..., :3]).mean()), 0.03)
        finally:
            shutil.rmtree(d, ignore_errors=True)


@unittest.skipUnless(HAVE, "needs numpy, PyAV and OpenCV")
class Task(unittest.TestCase):
    def setUp(self):
        from strata_ml.tasks import ltx_cloud
        self.lc = ltx_cloud
        self.home = tempfile.mkdtemp()
        open(os.path.join(self.home, "cloud"), "w").close()
        self.state = {"submits": [], "polls": 0}
        FakeLtx.state = self.state
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeLtx)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.old_api, self.old_poll = ltx_cloud.API, ltx_cloud.POLL_SECONDS
        ltx_cloud.API = f"http://127.0.0.1:{self.srv.server_port}"
        ltx_cloud.POLL_SECONDS = 0.0
        self.old_env = {k: os.environ.pop(k, None) for k in ("LTXV_API_KEY", "WELDER_LTX_API_KEY", "STRATA_ML_OFFLINE",
                                                              "WELDER_ML_OFFLINE")}
        os.environ["LTXV_API_KEY"] = KEY

    def tearDown(self):
        self.srv.shutdown()
        self.lc.API, self.lc.POLL_SECONDS = self.old_api, self.old_poll
        os.environ.pop("LTXV_API_KEY", None)
        for k, v in self.old_env.items():
            if v is not None:
                os.environ[k] = v
        shutil.rmtree(self.home, ignore_errors=True)

    def make_job(self, n=9, w=480, h=270, key="jobkey1"):
        from strata_ml.util import JobContext
        jd = os.path.join(self.home, "jobs", key)
        os.makedirs(os.path.join(jd, "in"))
        self.frames = {}
        for f in range(1, n + 1):
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            img = np.stack([xx / w, yy / h, np.full_like(xx, 0.2 + 0.05 * f), np.ones_like(xx)], axis=2) * 0.8
            img[..., 3] = 1
            np.save(os.path.join(jd, "in", f"src.{f}.npy"), img.astype(np.float32))
            self.frames[f] = img
        job = {"task": "ltx_composite", "inputs": {"src": {"frames": list(range(1, n + 1)), "width": w, "height": h,
                                                          "channels": ["R", "G", "B", "A"], "pattern": "in/src.%d.npy"}}}
        with open(os.path.join(jd, "job.json"), "w") as fh:
            json.dump(job, fh)
        return JobContext(self.home, jd)

    def test_round_trip(self):
        ctx = self.make_job()
        r = self.lc.run(ctx, {"fps": 24, "prompt": "the red bag on the table", "max_size": 1920})
        ctx.close()
        self.assertEqual(r["ltx_job"], "job1")
        self.assertEqual(len(self.state["submits"]), 1)
        sub = self.state["submits"][0]
        self.assertEqual(sub["body"], {"video_uri": "ltx://bucket/uploads/rough", "prompt": "the red bag on the table"})
        self.assertEqual(sub["idem"], "jobkey1")
        self.assertEqual(self.state["put_headers"].get("x-goog-if-generation-match"), "0")
        self.assertEqual(self.state["put_headers"].get("content-type"), "video/mp4")
        self.assertNotIn("authorization", self.state["put_headers"])  # the key only goes to the API
        out = r["outputs"]["rgba"]
        self.assertEqual(sorted(out["frames"]), list(range(1, 10)))
        self.assertEqual((out["width"], out["height"]), (480, 270))
        got = np.load(os.path.join(ctx.jobdir, "out", "rgba.5.npy")).astype(np.float32)
        self.assertLess(float(np.abs(got[..., :3] - self.frames[5][..., :3]).mean()), 0.03)
        # the key isn't in anything the job wrote
        for root, _, names in os.walk(ctx.jobdir):
            for nme in names:
                if nme.endswith((".json", ".txt")):
                    with open(os.path.join(root, nme), encoding="utf-8", errors="replace") as fh:
                        self.assertNotIn(KEY, fh.read())

    def test_resume_does_not_resubmit(self):
        ctx = self.make_job()
        with open(os.path.join(ctx.jobdir, "remote.json"), "w") as fh:
            json.dump({"id": "job1", "cost": 0.15}, fh)
        # a finished result to download (what a first run would have uploaded)
        p = os.path.join(self.home, "r.mp4")
        self.lc.encode(p, [self.frames[f][..., :3] for f in sorted(self.frames)], 24)
        with open(p, "rb") as fh:
            self.state["result"] = fh.read()
        r = self.lc.run(ctx, {"fps": 24})
        ctx.close()
        self.assertEqual(self.state["submits"], [])
        self.assertEqual(len(r["outputs"]["rgba"]["frames"]), 9)

    def test_failed_job(self):
        self.state["fail"] = True
        ctx = self.make_job()
        with self.assertRaisesRegex(RuntimeError, "content_filtered_error"):
            self.lc.run(ctx, {"fps": 24})
        self.assertFalse(os.path.exists(os.path.join(ctx.jobdir, "remote.json")))
        ctx.close()

    def test_bad_key(self):
        os.environ["LTXV_API_KEY"] = "wrong"
        ctx = self.make_job()
        with self.assertRaisesRegex(RuntimeError, "didn't accept the API key"):
            self.lc.run(ctx, {"fps": 24})
        ctx.close()

    def test_key_file(self):
        os.environ.pop("LTXV_API_KEY")
        self.assertEqual(self.lc.api_key(self.home), "")
        if os.name != "nt":
            with open(os.path.join(self.home, "ltx-api-key.dat"), "w") as fh:
                fh.write(KEY + "\n")
            self.assertEqual(self.lc.api_key(self.home), KEY)

    def test_switches(self):
        ctx = self.make_job()
        os.remove(os.path.join(self.home, "cloud"))
        with self.assertRaisesRegex(RuntimeError, "cloud nodes are off"):
            self.lc.run(ctx, {"fps": 24})
        open(os.path.join(self.home, "cloud"), "w").close()
        open(os.path.join(self.home, "offline"), "w").close()
        with self.assertRaisesRegex(RuntimeError, "offline mode"):
            self.lc.run(ctx, {"fps": 24})
        ctx.close()
        self.assertEqual(self.state["submits"], [])


if __name__ == "__main__":
    unittest.main()
