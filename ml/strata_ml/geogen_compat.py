"""GeoGen: let o_voxel import without nvdiffrast.

o_voxel's package __init__ imports its postprocess module, and that imports nvdiffrast at the top for
o_voxel.postprocess.to_glb, TRELLIS.2's own texture exporter. nvdiffrast's licence allows non-commercial
use only, so Welder never installs it and bakes textures with its own code (tasks/geogen_bake.py) instead.
Without this, `import o_voxel` (and so TRELLIS.2, which imports it) fails with "No module named
'nvdiffrast'". This puts a placeholder in its place: importing works, and anything that really tries to
use nvdiffrast gets a clear error. A real nvdiffrast, if one happens to be installed, is left alone.

No imports beyond the standard library, so the setup scripts can call it before torch."""

import importlib.util
import sys
import types

_WHY = ("nvdiffrast isn't installed (its licence allows non-commercial use only): Welder bakes GeoGen's "
        "textures with its own code instead of o_voxel.postprocess.to_glb")


class _Missing(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        raise ImportError(_WHY)


def stub_nvdiffrast():
    """Make `import nvdiffrast.torch` succeed when nvdiffrast isn't installed. Returns True if it stubbed."""
    if "nvdiffrast" in sys.modules:
        return False
    try:
        if importlib.util.find_spec("nvdiffrast") is not None:
            return False
    except (ImportError, ValueError):
        pass
    top = _Missing("nvdiffrast")
    top.__path__ = []  # (a package, so "nvdiffrast.torch" resolves to the entry below)
    sub = _Missing("nvdiffrast.torch")
    top.torch = sub
    sys.modules["nvdiffrast"] = top
    sys.modules["nvdiffrast.torch"] = sub
    return True
