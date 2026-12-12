#!/usr/bin/env bash
# Sources of TRELLIS.2's CUDA helpers at the commits .github/workflows/geogen-wheels.yml pins
# (FLEX_GEMM_COMMIT, CUMESH_COMMIT, TRELLIS2_COMMIT), in <dest>/flex_gemm, <dest>/cumesh, <dest>/o_voxel.
# Usage: tools/geogen_wheel_sources.sh <dest>
set -euo pipefail
dest="${1:?destination folder}"
mkdir -p "$dest"
PY=python
command -v "$PY" >/dev/null 2>&1 || PY=python3

fetch() {  # <url> <commit> <folder>
    rm -rf "$3"
    git init -q "$3"
    git -C "$3" remote add origin "$1"
    git -C "$3" fetch -q --depth 1 origin "$2"
    git -C "$3" checkout -q FETCH_HEAD
}

fetch https://github.com/JeffreyXiang/FlexGEMM "$FLEX_GEMM_COMMIT" "$dest/flex_gemm"
# MSVC (through nvcc) needs "template" before a member template called on a tensor whose type depends on
# the generic lambda's T ("error: type name is not allowed"); GCC accepts both.
sed -i 's/\([a-z_]*\)\.data_ptr<T>(/\1.template data_ptr<T>(/g' "$dest/flex_gemm/flex_gemm/kernels/cuda/spconv/sparse_neighbor_map.cu"

fetch https://github.com/JeffreyXiang/CuMesh "$CUMESH_COMMIT" "$dest/cumesh"
# CuMesh's BVH (cumesh._cubvh, from the cubvh submodule) is based on instant-ngp's, under NVIDIA's
# non-commercial source licence: it is left out (the submodule isn't even fetched). Welder doesn't use it
# (GeoGen doesn't remesh and bakes without it); the rest of CuMesh (clean-up, simplify, xatlas UV
# unwrap) is MIT. cumesh's __init__ then imports cuBVH / remeshing only when they're there.
"$PY" - "$dest/cumesh" <<'EOF2'
import os, re, sys
root = sys.argv[1]
p = os.path.join(root, "setup.py")
s = open(p, encoding="utf-8").read()
start = s.index('    CUDAExtension(\n        name="cumesh._cubvh",')
end = s.index("    CUDAExtension(", start + 10)
s = s[:start] + "    # (cumesh._cubvh left out by Welder: NVIDIA non-commercial licence)\n\n" + s[end:]
assert "_cubvh" not in s.replace("cumesh._cubvh left out", "")
open(p, "w", encoding="utf-8").write(s)
p = os.path.join(root, "cumesh", "__init__.py")
s = open(p, encoding="utf-8").read()
s = s.replace("from . import remeshing\n", "").replace("from .bvh import cuBVH\n", "").rstrip() + "\n"
s += ("try:  # (Welder's build leaves out the BVH extension, which remeshing needs too)\n"
      "    from . import remeshing\n    from .bvh import cuBVH\nexcept ImportError:\n    pass\n")
open(p, "w", encoding="utf-8").write(s)
EOF2

fetch https://github.com/microsoft/TRELLIS.2 "$TRELLIS2_COMMIT" "$dest/trellis2"
git -C "$dest/trellis2" submodule update -q --init --depth 1 o-voxel/third_party/eigen
mv "$dest/trellis2/o-voxel" "$dest/o_voxel"
rm -rf "$dest/trellis2"
# "1e-6d" / "0.0d" are GCC-only double literal suffixes; MSVC rejects them (C3688).
sed -i -E 's/\b([0-9]+(\.[0-9]*)?(e-?[0-9]+)?)d\b/\1/g' "$dest/o_voxel/src/convert/flexible_dual_grid.cpp"
grep -qE '\b[0-9.e-]+d\b' "$dest/o_voxel/src/convert/flexible_dual_grid.cpp" && { echo "double-literal patch missed" >&2; exit 1; }
# Braced size lists like torch::zeros({N, C}) / from_blob(p, {v.size()}) with size_t N narrow to int64_t: GCC warns, MSVC errors (C2398).
"$PY" - "$dest/o_voxel/src" <<'EOF3'
import pathlib, re, sys
pat = re.compile(r"(torch::(?:zeros|empty|ones|full)\(|torch::from_blob\(\w+\.data\(\), *)\{([^{}]*)\}")
n = 0
for f in pathlib.Path(sys.argv[1]).rglob("*.cpp"):
    s = f.read_text(encoding="utf-8")
    t = pat.sub(lambda m: "%s{%s}" % (m.group(1), ", ".join("(int64_t)(%s)" % a.strip() for a in m.group(2).split(","))), s)
    t = re.sub(r"int4 quad_indices\{([^{}]*)\}", lambda m: "int4 quad_indices{%s}" % ", ".join("(int)(%s)" % a.strip() for a in m.group(1).split(",")), t)
    if t != s:
        f.write_text(t, encoding="utf-8"); n += 1
print("size-list casts patched in", n, "files")
EOF3

# o_voxel's setup.py passes GCC-style flags (-O3 -std=c++17) to every compiler; MSVC ignores them and
# then compiles as C++14. Give MSVC its own.
if [ "${OS:-}" = "Windows_NT" ]; then
    "$PY" - "$dest/o_voxel/setup.py" <<'EOF'
import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
old = '"cxx": ["-O3", "-std=c++17"],'
assert old in s, "o_voxel setup.py changed: check its compile flags"
s = s.replace(old, '"cxx": ["/O2", "/std:c++17", "/EHsc", "/permissive-", "/Zc:__cplusplus"] if __import__("platform").system() == "Windows" else ["-O3", "-std=c++17"],')
s = s.replace('"nvcc": ["-O3","-std=c++17"] + cc_flag,', '"nvcc": ["-O3", "-std=c++17"] + (["-allow-unsupported-compiler", "-Xcompiler=/std:c++17", "-Xcompiler=/EHsc", "-Xcompiler=/permissive-", "-Xcompiler=/Zc:__cplusplus"] if __import__("platform").system() == "Windows" else []) + cc_flag,')
open(p, "w", encoding="utf-8").write(s)
EOF
fi
echo "sources ready in $dest"
