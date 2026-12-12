"""Load every compiled extension inside the installed GeoGen wheels, without a GPU.

The packages' __init__ files query the GPU (flex_gemm autotunes on import), so this loads the
.pyd/.so files directly: that proves they link against this PyTorch and the CUDA runtime.
"""
import importlib.machinery
import importlib.util
import pathlib
import sys

import torch  # loads the torch / CUDA DLLs the extensions link against

found = 0
for pkg in ("flex_gemm", "cumesh", "o_voxel"):
    spec = importlib.util.find_spec(pkg)
    if spec is None or not spec.submodule_search_locations:
        sys.exit("not installed: " + pkg)
    root = pathlib.Path(list(spec.submodule_search_locations)[0])
    exts = [p for p in root.rglob("*") if p.suffix in (".pyd", ".so")]
    if not exts:
        sys.exit("no compiled extension in " + pkg)
    for p in exts:
        rel = p.relative_to(root.parent).with_suffix("")
        name = ".".join(rel.parts).split(".cp")[0].split(".cpython")[0]
        loader = importlib.machinery.ExtensionFileLoader(name, str(p))
        mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
        loader.exec_module(mod)
        print("loaded", name)
        found += 1
print("ok", found, "extensions, torch", torch.__version__)
