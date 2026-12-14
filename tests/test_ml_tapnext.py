"""AITracker's model install (strata_ml.tasks.tapnext_export): the registry entries, which ONNX Runtime
package a machine gets, and unpacking it (symlinked libraries, nothing outside lib/). No torch needed.
Run: python3 -m unittest tests/test_ml_tapnext.py"""
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import types
import unittest
import zipfile
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ml"))
from strata_ml.tasks import tapnext_export as tx  # noqa: E402


def fake_torch(cuda):
    t = types.ModuleType("torch")
    t.cuda = types.SimpleNamespace(is_available=lambda: cuda is not None)
    t.version = types.SimpleNamespace(cuda=cuda)
    return t


class Registry(unittest.TestCase):
    def test_entries(self):
        with open(os.path.join(HERE, "..", "ml", "strata_ml", "models.json"), encoding="utf-8") as f:
            models = json.load(f)["models"]
        for size in (256, 512):
            m = models[f"tapnextpp-{size}"]
            self.assertEqual(m["installer"], "tapnext")
            self.assertEqual(m["input_size"], size)
            self.assertEqual(m["files"], [f"tapnextpp_{size}.onnx"])  # the file TapNextTracker.cpp opens
            self.assertEqual(m["url"], tx.CHECKPOINTS[size])
            self.assertIn("Apache", m["license"])


class Package(unittest.TestCase):
    def pick(self, platform, cuda, machine="x86_64"):
        with mock.patch.dict(sys.modules, {"torch": fake_torch(cuda)}), mock.patch.object(sys, "platform", platform), \
                mock.patch("platform.machine", return_value=machine):
            return tx._ort_package()

    def test_names(self):
        v = tx.ORT_VERSION
        self.assertEqual(self.pick("win32", "12.8"), (f"onnxruntime-win-x64-gpu_cuda12-{v}.zip", True))
        self.assertEqual(self.pick("win32", "13.0"), (f"onnxruntime-win-x64-gpu_cuda13-{v}.zip", True))
        self.assertEqual(self.pick("win32", None), (f"onnxruntime-win-x64-{v}.zip", False))
        self.assertEqual(self.pick("linux", "12.8"), (f"onnxruntime-linux-x64-gpu_cuda12-{v}.tgz", True))
        self.assertEqual(self.pick("linux", "11.8"), (f"onnxruntime-linux-x64-{v}.tgz", False))  # no CUDA 11 build
        self.assertEqual(self.pick("linux", "12.8", "aarch64"), (f"onnxruntime-linux-aarch64-{v}.tgz", False))
        self.assertEqual(self.pick("darwin", None, "arm64"), (f"onnxruntime-osx-arm64-{v}.tgz", False))


class Unpack(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.ctx = types.SimpleNamespace(home=self.d, log=lambda m: None)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def run_install(self, name, build):
        def fetch(url, path, what):
            self.assertTrue(url.endswith("/" + name))
            build(path)
        with mock.patch.object(tx, "_ort_package", return_value=(name, False)):
            return tx.install_runtime(self.ctx, fetch)

    def test_tgz_with_links(self):
        top = "onnxruntime-linux-x64-1.32.0"

        def build(path):
            with tarfile.open(path, "w:gz") as t:
                def add(n, data):
                    i = tarfile.TarInfo(f"{top}/{n}")
                    i.size = len(data)
                    t.addfile(i, io.BytesIO(data))
                def link(n, target):
                    i = tarfile.TarInfo(f"{top}/{n}")
                    i.type, i.linkname = tarfile.SYMTYPE, target
                    t.addfile(i)
                add("lib/libonnxruntime.so.1.32.0", b"ELF")
                link("lib/libonnxruntime.so.1", "libonnxruntime.so.1.32.0")
                link("lib/libonnxruntime.so", "libonnxruntime.so.1")
                add("include/onnxruntime_c_api.h", b"//")
                link("lib/escape.so", "../../../../etc/passwd")
        name = top + ".tgz"
        self.run_install(name, build)
        lib = os.path.join(self.d, "onnxruntime", "lib")
        self.assertEqual(sorted(os.listdir(lib)), ["libonnxruntime.so", "libonnxruntime.so.1", "libonnxruntime.so.1.32.0"])
        with open(os.path.join(lib, "libonnxruntime.so"), "rb") as f:
            self.assertEqual(f.read(), b"ELF")
        self.assertFalse(os.path.exists(os.path.join(self.d, "onnxruntime", name)))  # the archive is removed
        # the same package again: kept as it is
        self.assertEqual(self.run_install(name, lambda p: self.fail("downloaded again")), name)

    def test_zip(self):
        top = "onnxruntime-win-x64-gpu_cuda12-1.32.0"

        def build(path):
            with zipfile.ZipFile(path, "w") as z:
                z.writestr(f"{top}/lib/onnxruntime.dll", b"MZ")
                z.writestr(f"{top}/lib/onnxruntime_providers_cuda.dll", b"MZ")
                z.writestr(f"{top}/lib/onnxruntime.lib", b"x")
                z.writestr(f"{top}/lib/../../evil.dll", b"x")
        self.run_install(top + ".zip", build)
        lib = os.path.join(self.d, "onnxruntime", "lib")
        self.assertEqual(sorted(os.listdir(lib)), ["onnxruntime.dll", "onnxruntime_providers_cuda.dll"])
        self.assertFalse(os.path.exists(os.path.join(self.d, "evil.dll")))


if __name__ == "__main__":
    unittest.main()
