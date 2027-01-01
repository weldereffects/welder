"""`welder run`: one AI node's job from the command line, as a render farm runs it.
Run: python tests/run_command_test.py <welder> [<welder_ui>]
With the editor (needs a display or xvfb-run) it also checks that Run there and `welder run` are the same job.

Needs numpy only: the worker is the real one (ml/strata_ml), with CorridorKey's and TrackMask's tasks
replaced by stand-ins that write a plain picture, and no model or GPU.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

try:
    import numpy as np  # noqa: F401  (the worker needs it)
except ImportError:
    print("numpy isn't installed: skipped")
    sys.exit(0)

HERE = os.path.dirname(os.path.abspath(__file__))
WELDER = os.path.abspath(sys.argv.pop(1)) if len(sys.argv) > 1 else "welder"
UI = os.path.abspath(sys.argv.pop(1)) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") and os.path.exists(sys.argv[1]) else None

# strata_ml_worker.py of the stand-in ml folder. STAND_IN says how the key goes.
WORKER = '''
import os, sys, time
sys.path.insert(0, os.environ["REAL_ML"])
import numpy as np
from strata_ml import worker
def key(ctx, p):
    how = os.environ.get("STAND_IN", "")
    with open(os.path.join(os.environ["RUNS"], "%s-%d" % (os.path.basename(ctx.jobdir), os.getpid())), "w") as f:
        f.write(worker.jobs_dir(ctx.home))
    if how == "crash":
        print("a last word", flush=True)
        os._exit(7)
    if how == "error":
        raise RuntimeError("failed on purpose")
    src = ctx.input("src")
    for i, f in enumerate(src.frames):
        ctx.progress(i / len(src.frames), "frame %d" % f, force=True)
        if how == "slow":
            for _ in range(20):
                time.sleep(0.1)
                ctx.check()
        a = src.read(f)
        a[..., :3] = 0.25
        a[..., 3] = 0.5
        ctx.write_frame("rgba", f, a)
    return ctx.result(message="keyed %d frames" % len(src.frames))
def segment(ctx, p):
    ids = [o["id"] for o in p["objects"]]
    for f in p["needed"][str(ids[0])]:
        ctx.write_frame("matte", f, np.ones((36, 64, len(ids)), np.float32), channels=["A"] * len(ids))
    return ctx.result(message="tracked", objects=ids, object_tags=p["object_tags"])
def refine(ctx, p):
    crops = {}
    for o in p["objects"]:
        for f in o["coarse"]:
            ctx.write_frame("refined_%d" % o["id"], int(f), np.ones((36, 64), np.float32), channels=["A"])
            crops.setdefault(str(o["id"]), {})[f] = [0, 0, 64, 36]
    return ctx.result(message="refined", crops=crops, plate=[64, 36], object_tags=p["object_tags"])
worker.load_tasks = lambda: worker.TASKS.update({"corridorkey": key, "segment": segment, "matte_refine": refine})
worker.main()
'''


def comp(**params):
    return {
        "strata": 1, "format": {"width": 64, "height": 36}, "frame_range": [1, 3], "fps": 24,
        "kept": {"by": "the test"},  # something this Welder doesn't know
        "nodes": [
            {"name": "Plate", "type": "Constant", "params": {"color": [0.1, 0.8, 0.1, 1]}, "inputs": []},
            {"name": "Key1", "type": "CorridorKey", "params": params, "inputs": ["Plate"]},
            {"name": "Key2", "type": "CorridorKey", "params": {"despill": 0.9}, "inputs": ["Plate"]},
            {"name": "Write1", "type": "Write", "params": {"file": "out.####.exr"}, "inputs": ["Key1"]},
        ],
    }


class RunCommand(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="welder-run-test-")
        for x in ("pkg", "runs", "cache", "machine2"):
            os.makedirs(os.path.join(self.d, x))
        for m in ("corridorkey-2", "sam2.1-hiera-large", "vitmatte-small"):
            os.makedirs(os.path.join(self.d, "home/models", m))
            open(os.path.join(self.d, "home/models", m, ".complete"), "w").close()
        with open(os.path.join(self.d, "pkg/strata_ml_worker.py"), "w") as f:
            f.write(WORKER)
        os.makedirs(os.path.join(self.d, "pkg/strata_ml"))
        real = os.path.join(HERE, "..", "ml")
        shutil.copy(os.path.join(real, "strata_ml/models.json"), os.path.join(self.d, "pkg/strata_ml"))
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("WELDER_", "STRATA_"))}
        self.env.update(WELDER_ML_HOME=os.path.join(self.d, "home"), WELDER_ML_PYTHON=sys.executable, REAL_ML=os.path.abspath(real),
                        WELDER_ML_PACKAGE=os.path.join(self.d, "pkg"), WELDER_CACHE_DIR=os.path.join(self.d, "cache"),
                        RUNS=os.path.join(self.d, "runs"), HOME=self.d)
        self.comp = os.path.join(self.d, "shot.weld")
        self.write(comp())

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def write(self, c):
        with open(self.comp, "w") as f:
            json.dump(c, f)

    def read(self):
        with open(self.comp) as f:
            return json.load(f)

    def node(self, name="Key1"):
        return next(n for n in self.read()["nodes"] if n["name"] == name)

    def args(self, *a):
        return [WELDER, "run", "--no-gpu", self.comp, *a]

    def run_(self, *a, cmd=None, **env):
        p = subprocess.run(cmd or self.args(*a), env=dict(self.env, **env), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
        return p.returncode, p.stdout

    def start(self, *a, **env):
        return subprocess.Popen(self.args(*a), env=dict(self.env, **env), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def runs(self):
        return os.listdir(os.path.join(self.d, "runs"))

    def wait(self, what, seconds=30):
        t = time.time()
        while not what():
            self.assertLess(time.time() - t, seconds, "waited too long")
            time.sleep(0.05)

    def test_runs_saves_and_renders_on_another_machine(self):
        code, out = self.run_("Key1")
        self.assertEqual(code, 0, out)
        self.assertIn("frames 1-3", out)
        self.assertIn("keyed 3 frames", out)
        c = self.read()
        self.assertEqual(c["kept"], {"by": "the test"})
        ml = self.node()["params"]["ml"]["main"]
        self.assertEqual(ml["job"], ml["result"])
        self.assertNotIn("ml", self.node("Key2")["params"])
        self.assertEqual(sorted(os.listdir(os.path.join(self.d, "cache/ml-jobs"))), [ml["result"]])  # (no claim left)
        # the ordinary render finds the result, with no ML set up at all
        env = dict(WELDER_ML_HOME=os.path.join(self.d, "machine2"), WELDER_ML_PACKAGE="/nowhere", WELDER_ML_PYTHON="")
        code, out = self.run_(cmd=[WELDER, "render", "--no-gpu", self.comp, "-f", "1-3"], **env)
        self.assertEqual(code, 0, out)
        self.assertTrue(os.path.exists(os.path.join(self.d, "out.0003.exr")))
        # a machine with another cache folder of its own looks where the comp says the result is
        env["WELDER_CACHE_DIR"] = os.path.join(self.d, "machine2")
        self.assertEqual(ml["cache"], os.path.join(self.d, "cache"))
        code, out = self.run_(cmd=[WELDER, "render", "--no-gpu", self.comp, "-f", "1"], **env)
        self.assertEqual(code, 0, out)
        # and says so when it isn't there either; --cache-dir wins over the variable
        os.rename(os.path.join(self.d, "cache"), os.path.join(self.d, "moved"))
        code, out = self.run_(cmd=[WELDER, "render", "--no-gpu", self.comp, "-f", "1"], **env)
        self.assertNotEqual(code, 0, out)
        code, out = self.run_(cmd=[WELDER, "render", "--no-gpu", self.comp, "-f", "1", "--cache-dir", os.path.join(self.d, "moved")], **env)
        self.assertEqual(code, 0, out)
        os.rename(os.path.join(self.d, "moved"), os.path.join(self.d, "cache"))
        # again: the finished result is used
        code, out = self.run_("Key1")
        self.assertEqual(code, 0, out)
        self.assertIn("already", out)
        self.assertEqual(len(self.runs()), 1)

    def test_folders_from_preferences(self):
        cfg = os.path.join(self.d, "Welder" if os.name == "nt" else ".config/welder")
        os.makedirs(cfg)
        picked = os.path.join(self.d, "picked cache")
        with open(os.path.join(cfg, "settings.json"), "w") as f:
            json.dump({"cache_dir": picked, "ml_home": os.path.join(self.d, "home")}, f)
        env = {k: v for k, v in self.env.items() if k not in ("WELDER_CACHE_DIR", "WELDER_ML_HOME")}
        env.update(APPDATA=self.d)
        p = subprocess.run(self.args("Key1"), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertIn("cache folder: " + picked, p.stdout)
        self.assertEqual(len(os.listdir(os.path.join(picked, "ml-jobs"))), 1)

    def test_no_save(self):
        before = self.read()
        code, out = self.run_("Key1", "--no-save")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.read(), before)
        code, out = self.run_("Key1")
        self.assertIn("already", out)
        self.assertIn("ml", self.node()["params"])

    def test_edits_made_meanwhile_are_kept(self):
        p = self.start("Key1", STAND_IN="slow")
        self.wait(self.runs)
        c = self.read()
        c["nodes"][0]["params"]["color"] = [0, 0, 1, 1]
        c["nodes"][1]["params"]["despill"] = 0.1
        self.write(c)
        out = p.communicate(timeout=60)[0]
        self.assertEqual(p.returncode, 0, out)
        self.assertEqual(self.read()["nodes"][0]["params"]["color"], [0, 0, 1, 1])
        self.assertEqual(self.node()["params"]["despill"], 0.1)
        self.assertIn("result", self.node()["params"]["ml"]["main"])

    def test_two_nodes_at_once_both_saved(self):
        ps = [self.start("Key1"), self.start("Key2")]
        for p in ps:
            out = p.communicate(timeout=60)[0]
            self.assertEqual(p.returncode, 0, out)
        self.assertNotEqual(self.node("Key1")["params"]["ml"], self.node("Key2")["params"]["ml"])
        self.assertFalse([f for f in os.listdir(self.d) if f.endswith(".lock")])

    def test_same_job_on_two_machines_runs_once(self):
        a = self.start("Key1", STAND_IN="slow")
        self.wait(self.runs)
        b = self.start("Key1", STAND_IN="slow")
        oa, ob = a.communicate(timeout=90)[0], b.communicate(timeout=90)[0]
        self.assertEqual((a.returncode, b.returncode), (0, 0), oa + ob)
        self.assertIn("waiting for", ob)
        self.assertEqual(len(self.runs()), 1)

    def test_failures(self):
        before = self.read()
        code, out = self.run_("Key1", STAND_IN="error")
        self.assertEqual(code, 1, out)
        self.assertIn("failed on purpose", out)
        code, out = self.run_("Key1", STAND_IN="crash")
        self.assertEqual(code, 1, out)
        self.assertIn("exit code 7", out)
        self.assertIn("a last word", out)
        self.assertEqual(self.read(), before)
        code, out = self.run_("Key1")  # a failed job is run again
        self.assertEqual(code, 0, out)

    def test_bad_arguments(self):
        for a, code, says in ((["Nope"], 2, "Key1, Key2"), (["Plate"], 2, "isn't an AI node"), (["Key1", "-f", "1-3"], 2, "one frame"),
                              (["Key1", "--job", "nope"], 2, "main (Key)"), ([], 2, "usage")):
            c, out = self.run_(*a)
            self.assertEqual(c, code, out)
            self.assertIn(says, out)
        self.assertEqual(self.run_("Key1", "--ml-home", os.path.join(self.d, "machine2"))[0], 1)  # no models there

    def test_result_above_missing(self):
        c = comp()
        c["nodes"][2]["inputs"] = ["Key1"]
        self.write(c)
        code, out = self.run_("Key2", "--no-save")
        self.assertEqual(code, 0, out)
        self.assertIn("Key1, above Key2, has no result yet", out)
        c["nodes"][1]["params"]["ml"] = {"main": {"job": "corridorkey-0", "result": "corridorkey-0"}}
        self.write(c)
        code, out = self.run_("Key2")
        self.assertEqual(code, 1, out)
        self.assertIn("isn't in this machine's cache folder", out)

    def test_key_folder(self):
        self.write(comp(bake_path="keys"))
        code, out = self.run_("Key1")
        self.assertEqual(code, 0, out)
        self.assertEqual(sorted(os.listdir(os.path.join(self.d, "keys"))),
                         ["key.00001.exr", "key.00002.exr", "key.00003.exr", "manifest.json"])

    def test_trackmask_tracks_then_refines(self):
        c = comp()
        c["nodes"].append({"name": "Mask1", "type": "TrackMask", "inputs": ["Plate"], "params": {
            "mask_output": "ViTMatte", "scene": {"version": 1, "next_id": 2, "active": 1, "objects": [
                {"id": 1, "name": "car", "channels": "A", "anchors": [{"frame": 2, "points": [[30, 20, 1]]}]}]}}})
        self.write(c)
        code, out = self.run_("Mask1", "--job", "refine")  # nothing tracked yet
        self.assertEqual(code, 1, out)
        code, out = self.run_("Mask1")
        self.assertEqual(code, 0, out)
        p = self.node("Mask1")["params"]
        self.assertEqual(sorted(p["ml"]), ["main", "refine"], out)
        self.assertEqual((p["tracks"], p["refines"]), ([p["ml"]["main"]["result"]], [p["ml"]["refine"]["result"]]))
        for a in ([], ["--job", "refine"]):  # nothing left to do isn't a failure
            code, out = self.run_("Mask1", *a)
            self.assertEqual(code, 0, out)
            self.assertIn("every frame is done already", out)
        self.assertEqual(self.node("Mask1")["params"], p)
        c["nodes"][-1]["params"]["mask_output"] = "MEMatte"  # not on this machine: said, not left out quietly
        self.write(c)
        code, out = self.run_("Mask1")
        self.assertEqual(code, 0, out)
        self.assertIn("Mask1 (Refine edges): skipped", out)

    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root can write anywhere")
    def test_comp_that_cannot_be_saved(self):
        os.chmod(self.d, 0o555)
        try:
            code, out = self.run_("Key1")
        finally:
            os.chmod(self.d, 0o755)
        self.assertEqual(code, 1, out)
        self.assertIn("can't write in", out)
        self.assertEqual(self.runs(), [])  # said before the job, not after it

    def test_leaves_an_open_welders_worker_alone(self):
        with open(os.path.join(self.d, "home/model_dirs.json"), "w") as f:
            json.dump({"jobs": "/the/editors"}, f)
        os.makedirs(os.path.join(self.d, "home/queue"))
        open(os.path.join(self.d, "home/queue/other"), "w").close()
        code, out = self.run_("Key1")
        self.assertEqual(code, 0, out)
        with open(os.path.join(self.d, "home/model_dirs.json")) as f:
            self.assertEqual(json.load(f)["jobs"], "/the/editors")
        self.assertEqual(os.listdir(os.path.join(self.d, "home/queue")), ["other"])
        with open(os.path.join(self.d, "runs", self.runs()[0])) as f:  # ... and its own looks where this job is
            self.assertEqual(f.read(), os.path.join(self.d, "cache", "ml-jobs"))

    @unittest.skipIf(os.name == "nt", "kills with a signal")
    def test_killed_and_started_again(self):
        p = self.start("Key1", STAND_IN="slow")
        self.wait(self.runs)
        pid = int(self.runs()[0].rsplit("-", 1)[1])
        p.send_signal(signal.SIGKILL)
        p.wait()
        p.stdout.close()

        def gone():
            try:
                with open(f"/proc/{pid}/stat") as f:
                    return f.read().rsplit(")", 1)[1].split()[0] == "Z"
            except OSError:
                return True
        self.wait(gone, 20)  # the worker doesn't outlive it
        code, out = self.run_("Key1")
        self.assertEqual(code, 0, out)
        self.assertIn("taking it over", out)
        self.assertIn("result", self.node()["params"]["ml"]["main"])

    def editor_run(self, **env):
        cmd = [UI, self.comp, "--size", "1200x800", "--screenshot", os.path.join(self.d, "shot.png")]
        if not os.environ.get("DISPLAY"):
            cmd = ["xvfb-run", "-a", "-s", "-screen 0 1280x900x24"] + cmd
        out = self.run_(cmd=cmd, WELDER_TEST_RUNNODE="Key1", **env)[1]
        line = [ln for ln in out.splitlines() if ln.startswith("RUNNODE")]
        self.assertTrue(line, out)
        return line[0].split()[1][len("result="):], line[0]

    @unittest.skipUnless(UI, "no welder_ui given")
    def test_editor_picks_up_the_result(self):
        self.assertEqual(self.run_("Key1", "--no-save")[0], 0)
        key, line = self.editor_run()
        self.assertIn("reused", line)
        self.assertEqual(key, os.listdir(os.path.join(self.d, "cache/ml-jobs"))[0])
        self.assertEqual(len(self.runs()), 1)

    @unittest.skipUnless(UI, "no welder_ui given")
    def test_editor_runs_and_the_command_reuses_it(self):
        self.editor_run()
        self.assertEqual(len(self.runs()), 1)
        self.assertIn("already", self.run_("Key1")[1])

    @unittest.skipUnless(UI, "no welder_ui given")
    def test_editor_waits_for_the_farm(self):
        p = self.start("Key1", "--no-save", STAND_IN="slow")
        self.wait(self.runs)
        key, _ = self.editor_run(STAND_IN="slow")
        self.assertEqual(p.wait(60), 0)
        p.stdout.close()
        self.assertEqual(len(self.runs()), 1)
        self.assertTrue(key.startswith("corridorkey-"))


if __name__ == "__main__":
    unittest.main()
