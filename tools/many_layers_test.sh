#!/usr/bin/env bash
# A render with many layers in the viewer (#245): welder_ui shows one layer after the other
# (STRATA_TEST_LAYERS in src/ui/main.cpp), fills the playback cache and goes back to a layer. Each
# must show the same picture as with every layer rendered (WELDER_ALL_LAYERS=1), from fewer
# channels, with all the layers still in the viewer's menu.
#
#   tools/many_layers_test.sh [build dir]
#
# KEEP=<dir> keeps the logs and screenshots there. Needs a display or xvfb-run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
UI="$BUILD/welder_ui"
[ -x "$UI" ] && [ -x "$BUILD/many_layers_bench" ] || { echo "no $UI or many_layers_bench (build first)"; exit 1; }
WORK="$(mktemp -d -t welder-layers-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/home"
"$BUILD/many_layers_bench" 16 960 540 "$WORK/render.exr"
cat > "$WORK/comp.weld" <<JSON
{
  "strata": 1,
  "format": {"width": 960, "height": 540},
  "frame_range": [1, 6],
  "fps": 24,
  "nodes": [
    {"name": "Read1", "type": "Read", "params": {"file": "$WORK/render.exr"}},
    {"name": "Move", "type": "Transform", "inputs": ["Read1"], "params": {"translate": [{"expr": "frame*10"}, 0]}},
    {"name": "Defocus1", "type": "Defocus", "inputs": ["Move"], "params": {"defocus": 6, "channels": "all"}},
    {"name": "Grade1", "type": "Grade", "inputs": ["Defocus1"], "params": {"gain": 1.5, "channels": "all"}},
    {"name": "Viewer1", "type": "Viewer", "inputs": ["Grade1", "Read1"]}
  ]
}
JSON
run() {  # <name>
  local cmd=("$UI" "$WORK/comp.weld" --view Viewer1 --size 1400x900 --screenshot "$WORK/$1.png")
  if [ -z "${DISPLAY:-}" ]; then cmd=(xvfb-run -a -s "-screen 0 1400x1000x24" "${cmd[@]}"); fi
  HOME="$WORK/home" STRATA_TEST_LAYERS=rgba,pass100,pass107,cache,rgba,cache,pass107 timeout 300 "${cmd[@]}" > "$WORK/$1.txt" 2>&1 || true
}
run one
WELDER_ALL_LAYERS=1 run all
[ -z "${KEEP:-}" ] || { mkdir -p "$KEEP" && cp "$WORK"/{one,all}.{png,txt} "$KEEP/"; }
sed 's/^/one layer    /' <(grep "^LAYER" "$WORK/one.txt")
sed 's/^/every layer  /' <(grep "^LAYER" "$WORK/all.txt")
python3 -I - "$WORK/one.txt" "$WORK/all.txt" <<'PY'
import re, sys
def read(p):
    return [re.match(r"LAYER (\S+): (.*), channels (\d+), in the menu (\d+), mean (\S+), frames cached (\d+)", l).groups()
            for l in open(p) if l.startswith("LAYER")]
one, every = read(sys.argv[1]), read(sys.argv[2])
bad = [] if len(one) == len(every) == 7 else ["steps missing"]
for a, b in zip(one, every):
    if a[1] != "shown" or b[1] != "shown": bad.append(a[0] + ": not shown")
    if abs(float(a[4]) - float(b[4])) > 2e-5: bad.append(a[0] + ": another picture")
    if a[3] != b[3] or int(a[3]) != 17: bad.append(a[0] + ": layers missing in the menu")
    if int(a[2]) > 8 or int(b[2]) != 68: bad.append(a[0] + ": channels")
    if a[0] == "cache" and a[5] != "6": bad.append("cache: not every frame")
print("FAIL " + "; ".join(bad) if bad else "ok")
sys.exit(bool(bad))
PY
