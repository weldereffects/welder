#!/usr/bin/env bash
# The controls Tracker, PlanarTracker and AITracker share in Properties (src/ui/TrackControls.h, #235):
# add track / add point arms the viewer and each click places one there; both ways tracks from the
# frame you're on to both ends and comes back; set to current frame / go to; Export. welder_ui driven
# with STRATA_TEST_KEYS (src/ui/main.cpp).
#
#   tools/tracker_controls_test.sh [build dir]
#   TRACKUI_SHOTS=dir tools/tracker_controls_test.sh   keeps a screenshot of each node
#
# Needs python3 with numpy and Pillow, and a display or xvfb-run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UI="${1:-$ROOT/build}/welder_ui"
[ -x "$UI" ] || { echo "no $UI (build first)"; exit 1; }
WORK="$(mktemp -d -t welder-tracker-controls-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
python3 - "$WORK" <<'PY'
import json, sys
import numpy as np
from PIL import Image
work = sys.argv[1]
rng = np.random.default_rng(4)
def noise(n):  # soft blobs of a size
    a = rng.random((360 // n + 2, 640 // n + 2))
    return np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((640, 360), Image.BICUBIC), float)
img = 0.5 * noise(24) + 0.35 * noise(9) + 0.15 * noise(4)
Image.fromarray(np.stack([img] * 3, -1).clip(0, 255).astype(np.uint8)).save(f"{work}/plate.png")
# the plate moves 3 px right and 1 px up a frame
move = [{"keys": [[1, 0], [10, 27]], "interp": "linear"}, {"keys": [[1, 0], [10, 9]], "interp": "linear"}]
curve = lambda a, b: {"keys": [[1, a], [10, b]], "interp": "linear"}
points = [{"name": n, "enabled": True, "x": curve(x, x + 27), "y": curve(y, y + 9), "vis": curve(1, 1)}
          for n, x, y in (("tl", 200, 260), ("tr", 400, 260), ("br", 400, 120), ("bl", 200, 120))]
json.dump({"strata": 1, "format": {"width": 640, "height": 360}, "frame_range": [1, 10], "fps": 24, "nodes": [
    {"name": "Plate", "type": "Read", "params": {"file": f"{work}/plate.png"}},
    {"name": "Move", "type": "Transform", "inputs": ["Plate"], "params": {"translate": move}},
    {"name": "T1", "type": "Tracker", "inputs": ["Move"]},
    {"name": "P1", "type": "PlanarTracker", "inputs": ["Move"]},
    {"name": "A1", "type": "AITracker", "inputs": ["Move"], "params": {"points": points}},
    {"name": "A2", "type": "AITracker", "inputs": ["Move"]}]}, open(f"{work}/comp.weld", "w"))
PY
WAIT="w;w;w;w;w;w;w;w;w;w;w;w"
run() {  # <node> <steps>
  mkdir -p "$WORK/home-$1"
  local cmd=("$UI" "$WORK/comp.weld" --view "$1" --props "$1" --size 1600x1200 --screenshot "$WORK/$1.png")
  if [ -z "${DISPLAY:-}" ]; then cmd=(xvfb-run -a -s "-screen 0 1600x1300x24" "${cmd[@]}"); fi
  HOME="$WORK/home-$1" STRATA_TEST_KEYS="$2" timeout 240 "${cmd[@]}" > "$WORK/$1.log" 2>&1 || true
  grep "^KEYS" "$WORK/$1.log" > "$WORK/$1.txt" || true
}
click() { echo "vdrag=$1,$2,$1,$2"; }
run T1 "frame=5;trackbtn=add track;$(click 200 240);$(click 400 240);$(click 400 120);$(click 200 120);at=5,5;params=T1;trackbtn=both ways;$WAIT;$WAIT;view;params=T1;frame=3;trackbtn=set to current frame;frame=8;trackbtn=go to;view;params=T1;trackbtn=create;w;params=FourPoint" &
run P1 "frame=5;trackbtn=draw region;$(click 180 240);$(click 420 240);$(click 420 110);$(click 180 110);$(click 180 240);w;trackbtn=both ways;$WAIT;$WAIT;$WAIT;view;params=P1;frame=8;trackbtn=set to current frame;w;frame=2;trackbtn=go to;view;params=P1;trackbtn=create;w;params=FourPoint" &
wait
run A2 "frame=5;trackbtn=add point;$(click 200 240);$(click 400 240);at=5,5;w;params=A2;frame=7;trackbtn=set to current frame;w;params=A2" &
run A1 "frame=1;trackbtn=create;w;params=FourPoint;open=A1;w;trackbtn=export menu;w;trackbtn=Transform (match-move);w;trackbtn=create;w;params=Transform;open=A1;w;frame=4;w;params=A1" &
wait
[ -n "${TRACKUI_SHOTS:-}" ] && mkdir -p "$TRACKUI_SHOTS" && cp "$WORK"/{T1,P1,A1,A2}.png "$TRACKUI_SHOTS/" || true
python3 - "$WORK" <<'PY'
import json, re, sys
fail = 0
def expect(what, ok, got=""):
    global fail
    print(("ok   " if ok else "FAIL ") + what + ("" if ok else f"  ({got})"))
    fail |= not ok
def read(node):
    text = open(f"{sys.argv[1]}/{node}.txt").read()
    for line in re.findall(r"KEYS no .*", text): expect(node, False, line)
    par = [(m[1], json.loads(m[2])) for m in re.finditer(r"KEYS params (\w+): (.*)", text)]
    return par, [float(f) for f in re.findall(r"KEYS view .* frame (\S+)", text)]
near = lambda a, b, e=3: abs(a[0] - b[0]) < e and abs(a[1] - b[1]) < e  # (clicks land on whole screen pixels)
frames = list(range(1, 11))
placed = [(200, 240), (400, 240), (400, 120), (200, 120)]

par, views = read("T1")
p = [q for n, q in par if n == "T1"]
if len(p) == 3 and len(views) == 2:
    at = [t["keys"][0] for t in p[0].get("tracks", [])]
    expect("Tracker: add track places one where each click is", len(at) == 4 and all(near(k[1:3], c) and k[0] == 5 for k, c in zip(at, placed)), at)
    ok = len(p[1].get("tracks", [])) == 4
    for t in p[1].get("tracks", []):
        k5 = next((k for k in t["keys"] if k[0] == 5), [5, 0, 0])
        ok &= [k[0] for k in t["keys"]] == frames and all(near(k[1:3], (k5[1] + 3 * (k[0] - 5), k5[2] + k[0] - 5), 0.3) for k in t["keys"])
    expect("Tracker: both ways follows them over every frame", ok, p[1])
    expect("Tracker: and comes back to where it began", views[0] == 5, views)
    expect("Tracker: set to current frame, go to", p[2].get("reference_frame") == 3 and views[1] == 3, (p[2].get("reference_frame"), views))
else: expect("Tracker ran", False, open(sys.argv[1] + "/T1.log").read()[-600:])
fp = [q for n, q in par if n == "FourPoint"]
expect("Tracker: Export makes a FourPoint", fp and len(fp[0]["to1"][0]["keys"]) == 10, fp)

par, views = read("P1")
p = [q for n, q in par if n == "P1"]
if len(p) == 2 and len(views) == 2:
    moved = lambda q, ref: [k[0] for k in q["keys"]] == frames and all(near((k[3] / k[9], k[6] / k[9]), (3 * (k[0] - ref), k[0] - ref), 1.5) for k in q["keys"])
    expect("PlanarTracker: both ways", moved(p[0], 5), p[0]["keys"])
    expect("PlanarTracker: and back", views[0] == 5, views)
    a, b = p[0]["region"], p[1]["region"]
    expect("PlanarTracker: set to current frame moves the region with the plane", p[1]["reference_frame"] == 8 and moved(p[1], 8) and all(near(y, (x[0] + 9, x[1] + 3), 0.5) for x, y in zip(a, b)), (a, b))
    expect("PlanarTracker: go to", views[1] == 8, views)
else: expect("PlanarTracker ran", False, open(sys.argv[1] + "/P1.log").read()[-600:])
fp = [q for n, q in par if n == "FourPoint"]
expect("PlanarTracker: Export makes a FourPoint", fp and len(fp[0]["to1"][0]["keys"]) == 10, fp)

par, _ = read("A2")
p = [q for n, q in par]
at = [(q["x"]["keys"][0], q["y"]["keys"][0]) for q in p[0].get("points", [])] if p else []
expect("AITracker: add point places one where each click is", len(at) == 2 and all(near((x[1], y[1]), c) and x[0] == 5 for (x, y), c in zip(at, placed)), at)
expect("AITracker: set to current frame", len(p) == 2 and p[1].get("reference_frame") == 7, p)
par, _ = read("A1")
d = dict(par)
fp, tr = d.get("FourPoint"), d.get("Transform")
expect("AITracker: Export makes a FourPoint", fp and near([v["keys"][-1][1] for v in fp["to1"]], (227, 269), 0.01), fp)
expect("AITracker: Export makes a Transform", tr and near([v["keys"][-1][1] for v in tr["translate"]], (27, 9), 0.01), tr)
sys.exit(fail)
PY
