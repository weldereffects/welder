#!/usr/bin/env bash
# AITracker with the real tracking model (TAPNext++ through ONNX Runtime): a textured plate slides
# across the frame (a Transform with a straight-line translate, so every frame's true position is
# known); the test places one point by clicking on the middle frame, tracks it forward to the end
# and backward to the start (STRATA_TEST_AITRACKER_TRACK in src/ui/main.cpp), and checks the keys
# against the true motion.
#
#   STRATA_ML_HOME=<ML home with the model installed> tools/ai_tracker_model_test.sh [build dir]
#   WELDER_ONNXRUNTIME=<onnxruntime lib dir> WELDER_TAPNEXT_DIR=<folder with tapnextpp_256.onnx> \
#       tools/ai_tracker_model_test.sh [build dir]
#   AITRACK_QUALITY="High 512"   the 512 model (tapnextpp_512.onnx)
#   AITRACK_SHOT=out.png         keeps the screenshot
#
# Without the model it says so and exits 0 (skipped). Needs python3 with numpy and Pillow, and a
# display or xvfb-run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
UI="$BUILD/welder_ui"
[ -x "$UI" ] || { echo "no $UI (build first)"; exit 1; }
QUALITY="${AITRACK_QUALITY:-Fast 256}"
SIZE="${QUALITY##* }"
if [ -n "${WELDER_TAPNEXT_DIR:-}" ]; then
    [ -f "$WELDER_TAPNEXT_DIR/tapnextpp_$SIZE.onnx" ] || { echo "skipped: no tapnextpp_$SIZE.onnx in $WELDER_TAPNEXT_DIR"; exit 0; }
elif [ -z "${STRATA_ML_HOME:-}" ] || [ ! -f "$STRATA_ML_HOME/models/tapnextpp-$SIZE/tapnextpp_$SIZE.onnx" ]; then
    echo "skipped: set STRATA_ML_HOME to an ML home with the TAPNext++ $SIZE model installed, or WELDER_TAPNEXT_DIR"
    echo "to a folder with tapnextpp_$SIZE.onnx (and WELDER_ONNXRUNTIME to ONNX Runtime's lib folder)"
    exit 0
fi

WORK="$(mktemp -d -t welder-aitrack-model-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/home"
# the plate: smooth random blobs over a coarse pattern (something to hold on to everywhere), larger
# than the frame so the slide never shows its edge; it moves VX, VY pixels a frame (y up)
F0=1 F1=21 SEED=11 VX=9 VY=-4
python3 - "$WORK" "$QUALITY" "$F0" "$F1" "$VX" "$VY" <<'PY'
import json, sys
import numpy as np
from PIL import Image
work, quality = sys.argv[1], sys.argv[2]
f0, f1, vx, vy = int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
W, H = 1280, 720
PW, PH = W + 600, H + 400
rng = np.random.default_rng(7)
img = np.zeros((PH, PW, 3))
ys, xs = np.mgrid[0:PH, 0:PW]
for _ in range(260):
    cx, cy, r = rng.uniform(0, PW), rng.uniform(0, PH), rng.uniform(8, 60)
    col = rng.uniform(0, 1, 3)
    m = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * r * r))
    img = img * (1 - m[..., None]) + col * m[..., None]
img = 0.15 + 0.7 * img
Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(f"{work}/plate.png")
# the plate centred on the frame at f0 (Reformat-free: the Transform offsets it by its own size)
ox, oy = -(PW - W) / 2, -(PH - H) / 2
tx = {"keys": [[f0, ox], [f1, ox + vx * (f1 - f0)]], "interp": "linear"}
ty = {"keys": [[f0, oy], [f1, oy + vy * (f1 - f0)]], "interp": "linear"}
comp = {"strata": 1, "format": {"width": W, "height": H}, "frame_range": [f0, f1], "fps": 24,
        "nodes": [{"name": "Plate", "type": "Read", "params": {"file": f"{work}/plate.png"}},
                  {"name": "Move", "type": "Transform", "inputs": ["Plate"],
                   "params": {"translate": [tx, ty], "filter": "bilinear"}},
                  {"name": "Frame", "type": "Crop", "inputs": ["Move"], "params": {"box": [0, 0, W, H], "reformat": True}},
                  {"name": "AITracker1", "type": "AITracker", "inputs": ["Frame"], "params": {"quality": quality}}]}
json.dump(comp, open(f"{work}/comp.weld", "w"))
PY

PX=640 PY=360  # the point placed on the seed frame (image pixels, y up)
cmd=("$UI" "$WORK/comp.weld" --frame "$SEED" --view AITracker1 --props AITracker1 --size 1600x1000 --screenshot "$WORK/shot.png")
if [ -z "${DISPLAY:-}" ]; then cmd=(xvfb-run -a -s "-screen 0 1600x1100x24" "${cmd[@]}"); fi
start=$(date +%s)
HOME="$WORK/home" STRATA_TEST_AITRACKER_TRACK="$PX,$PY" timeout 1500 "${cmd[@]}" > "$WORK/log" 2>&1 || true
out=$(grep "^AITRACK" "$WORK/log" || true)
grep -q "^AITRACK both" "$WORK/log" || { echo "-- welder_ui's last lines:"; tail -20 "$WORK/log"; }
echo "($(( $(date +%s) - start )) s)"
printf '%s\n' "$out" | grep -v '^AITRACK \(placed\|forward\|both\) ' || true
[ -n "${AITRACK_SHOT:-}" ] && cp "$WORK/shot.png" "$AITRACK_SHOT" || true

python3 - "$SEED" "$F0" "$F1" "$VX" "$VY" <<PY
import json, re, sys
out = """$out"""
seed, f0, f1 = map(int, sys.argv[1:4])
vx, vy = map(float, sys.argv[4:6])
fail = 0
def expect(what, ok):
    global fail
    print(("ok   " if ok else "FAIL ") + what)
    fail |= not ok
def points(when):
    m = re.search(r"^AITRACK %s (\[.*\])$" % when, out, re.M)
    return json.loads(m.group(1)) if m else None
placed = points("placed")
expect("placed one point on the seed frame", placed is not None and len(placed) == 1)
if not placed: sys.exit(1)
px, py = placed[0]["x"]["keys"][0][1], placed[0]["y"]["keys"][0][1]
def check(when, frames):
    pts = points(when)
    if not pts:
        expect(f"{when}: keys printed", False)
        return
    p = pts[0]
    kx = {k[0]: k[1] for k in p["x"]["keys"]}
    ky = {k[0]: k[1] for k in p["y"]["keys"]}
    kv = {k[0]: k[1] for k in p["vis"]["keys"]}
    missing = [f for f in frames if f not in kx or f not in ky or f not in kv]
    expect(f"{when}: a key on every frame {frames[0]}..{frames[-1]}", not missing)
    errs = [((kx[f] - (px + vx * (f - seed))) ** 2 + (ky[f] - (py + vy * (f - seed))) ** 2) ** 0.5 for f in frames if f in kx and f in ky]
    worst = max(errs) if errs else 1e9
    mean = sum(errs) / len(errs) if errs else 1e9
    print(f"     {when}: error mean {mean:.2f} px, worst {worst:.2f} px over {len(errs)} frames (moves {abs(vx * (frames[-1] - frames[0])):.0f} px)")
    expect(f"{when}: follows the plate (worst error under 4 px)", worst < 4)
    expect(f"{when}: seen on every frame (visibility over 0.5)", all(kv.get(f, 0) > 0.5 for f in frames))
check("forward", list(range(seed, f1 + 1)))
check("both", list(range(f0, f1 + 1)))
sys.exit(fail)
PY
