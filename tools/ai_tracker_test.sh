#!/usr/bin/env bash
# AITracker in the editor (welder_ui driven with scripted mouse input, see STRATA_TEST_AITRACKER in
# src/ui/main.cpp): Add Point, click on the plate (a point keyed on frame 1, visible), go to frame 8
# and drag the point (a key on frame 8, frame 1's key kept), Ctrl+Alt+click a second point; then
# checks the keys the clicks wrote.
#
#   tools/ai_tracker_test.sh [build dir]
#   AITRACK_SHOT=out.png tools/ai_tracker_test.sh   keeps the screenshot (STRATA_TEST_AITRACKER_CURVES=1: with the Curve Editor)
#
# Needs python3 with numpy and Pillow, and a display or xvfb-run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
UI="$BUILD/welder_ui"
[ -x "$UI" ] || { echo "no $UI (build first)"; exit 1; }

WORK="$(mktemp -d -t welder-aitrack-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/home"
python3 - "$WORK" <<'PY'
import json, sys
import numpy as np
from PIL import Image
work = sys.argv[1]
W, H = 1920, 1080
ys, xs = np.mgrid[0:H, 0:W]
img = np.stack([0.25 + 0.5 * xs / W, 0.3 + 0.4 * ys / H, np.full((H, W), 0.45)], -1)
img[((xs // 120) + (ys // 120)) % 2 == 0] *= 0.6
Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(f"{work}/plate.png")
comp = {"strata": 1, "format": {"width": W, "height": H}, "frame_range": [1, 20], "fps": 24,
        "nodes": [{"name": "Plate", "type": "Read", "params": {"file": f"{work}/plate.png"}},
                  {"name": "AITracker1", "type": "AITracker", "inputs": ["Plate"]}]}
json.dump(comp, open(f"{work}/comp.weld", "w"))
PY

# a: the first click, b: where it is dragged on frame 8, c: the Ctrl+Alt+click (image pixels, y up)
AX=600 AY=700 BX=900 BY=520 F2=8 CX=1300 CY=640
cmd=("$UI" "$WORK/comp.weld" --frame 1 --view AITracker1 --props AITracker1 --size 1600x1000 --screenshot "$WORK/shot.png")
if [ -z "${DISPLAY:-}" ]; then cmd=(xvfb-run -a -s "-screen 0 1600x1100x24" "${cmd[@]}"); fi
out=$(HOME="$WORK/home" STRATA_TEST_AITRACKER="$AX,$AY,$BX,$BY,$F2,$CX,$CY" timeout 180 "${cmd[@]}" 2>&1 | grep "^AITRACK" || true)
printf '%s\n' "$out"
[ -n "${AITRACK_SHOT:-}" ] && cp "$WORK/shot.png" "$AITRACK_SHOT" || true

python3 - "$AX" "$AY" "$BX" "$BY" "$F2" "$CX" "$CY" <<PY
import json, re, sys
out = """$out"""
ax, ay, bx, by, f2, cx, cy = map(float, sys.argv[1:])
fail = 0
def expect(what, ok):
    global fail
    print(("ok   " if ok else "FAIL ") + what)
    fail |= not ok
def points(when):
    m = re.search(r"AITRACK %s frame \S+ armed (\d) points (\[.*\])" % when, out)
    return (int(m.group(1)), json.loads(m.group(2))) if m else (None, None)
# (a scripted click lands on a whole screen pixel: within ~2 image pixels at this zoom)
near = lambda a, b: abs(a - b) < 3
expect("Add Point armed the viewer", "AITRACK armed 1" in out)
armed, pts = points("added")
expect("the click placed one point (add point stays on for the next)", pts is not None and len(pts) == 1 and armed == 1)
if pts:
    p = pts[0]
    kx, ky, kv = p["x"]["keys"], p["y"]["keys"], p["vis"]["keys"]
    expect(f"keyed on frame 1 where clicked: {kx} {ky}", len(kx) == 1 and kx[0][0] == 1 and near(kx[0][1], ax) and near(ky[0][1], ay))
    expect("visible (1) on that frame", kv == [[1, 1.0]] or kv == [[1.0, 1.0]])
    expect("native curves (keys + interp)", p["x"].get("interp") == "linear" and p["y"].get("interp") == "linear")
_, pts = points("dragged")
if pts:
    kx, ky = pts[0]["x"]["keys"], pts[0]["y"]["keys"]
    frames = [k[0] for k in kx]
    expect(f"dragging on frame {f2:g} added a key there, frame 1 kept: {kx} {ky}",
           frames == [1, f2] and near(kx[0][1], ax) and near(ky[0][1], ay) and near(kx[1][1], bx) and near(ky[1][1], by))
else:
    expect("dragged", False)
_, pts = points("ctrl-alt")
expect("Ctrl+Alt+click placed a second point on the current frame",
       pts is not None and len(pts) == 2 and pts[1]["x"]["keys"][0][0] == f2 and near(pts[1]["x"]["keys"][0][1], cx) and near(pts[1]["y"]["keys"][0][1], cy))
expect("sampled between keys and on them", re.search(r"AITRACK sample point 1 f1 \S+ \S+ vis 1.00 key 1 \| f%g \S+ \S+ vis 1.00 key 1" % f2, out) is not None)
sys.exit(fail)
PY
