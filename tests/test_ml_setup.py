"""Which PyTorch build ml/setup-ml.sh picks, and what it leaves for Welder's ML section.
A stand-in lspci lists the card, and a stand-in uv stops the script before it installs anything."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml", "setup-ml.sh")
VGA = "00:02.0 VGA compatible controller: "


@unittest.skipIf(sys.platform == "win32", "the Linux setup script")
@unittest.skipIf(os.path.exists("/dev/kfd") or shutil.which("nvidia-smi"), "this machine has a real GPU")
class SetupGpu(unittest.TestCase):
    def pick(self, lspci):
        with tempfile.TemporaryDirectory() as d:
            for name, body in (("lspci", "cat <<'E'\n%s\nE\n" % lspci), ("uv", "echo no network; exit 3\n")):
                p = os.path.join(d, name)
                with open(p, "w") as f:
                    f.write("#!/bin/sh\n" + body)
                os.chmod(p, 0o755)
            home = os.path.join(d, "ml home")
            env = dict(os.environ, PATH=d + ":" + os.environ["PATH"])
            env.pop("WELDER_ML_GPU", None)
            r = subprocess.run(["/bin/sh", SCRIPT, home], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.assertNotEqual(r.returncode, 0)
            # it failed: said so, and no longer counts as running
            self.assertTrue(os.path.exists(os.path.join(home, "setup-failed.txt")))
            self.assertFalse(os.path.exists(os.path.join(home, "setup.pid")))
            with open(os.path.join(home, "gpu.txt")) as f:
                return f.read().strip()

    def test_cards(self):
        for card, want in (
            ("Intel Corporation UHD Graphics 620 (rev 07)", "cpu"),  # was "amd": compATIble, CorporATIon (#243)
            ("Intel Corporation DG2 [Arc A770] (rev 08)", "intel"),
            ("Intel Corporation Meteor Lake-P [Intel Arc Graphics] (rev 08)", "intel"),
            ("Advanced Micro Devices, Inc. [AMD/ATI] Navi 31 [Radeon RX 7900 XT/7900 XTX]", "amd"),
            ("NVIDIA Corporation AD103 [GeForce RTX 4080]", "nvidia"),
        ):
            self.assertEqual(self.pick(VGA + card), want, card)

    def test_two_cards_and_none(self):
        intel = VGA + "Intel Corporation UHD Graphics 620 (rev 07)\n"
        self.assertEqual(self.pick(intel + "01:00.0 3D controller: NVIDIA Corporation GP108M [GeForce MX150]"), "nvidia")
        self.assertEqual(self.pick(""), "nvidia")


if __name__ == "__main__":
    unittest.main()
