#!/usr/bin/env bash
# AITracker with the real tracking model (TAPNext++ through ONNX Runtime): a textured plate moves
# through the frame (a Transform with straight-line keys, so every frame's true position, rotation
# and scale are known); the test places one point by clicking on the middle frame, tracks it
# forward to the end and backward to the start (STRATA_TEST_AITRACKER_TRACK in src/ui/main.cpp),
# checks the keys against the true motion, then renders the node with Output: Stabilize
# (`welder node`) and checks the plate holds still round the point.
#
#   STRATA_ML_HOME=<ML home with the model installed> tools/ai_tracker_model_test.sh [build dir]
#   WELDER_ONNXRUNTIME=<onnxruntime lib dir> WELDER_TAPNEXT_DIR=<folder with tapnextpp_256.onnx> \
#       tools/ai_tracker_model_test.sh [build dir]
#   AITRACK_MODE=slide|rs     slide: moves only (default); rs: also turns and grows (Track Scale on)
#   AITRACK_QUALITY="High 512"   the 512 model (tapnextpp_512.onnx)
#   AITRACK_REFINE=0|1        Neural Refine (default 1)    AITRACK_SMOOTH=0..1   Smooth (default 0)
#   AITRACK_SHOT=out.png      keeps the screenshot
#
# Without the model it says so and exits 0 (skipped). Needs python3 with numpy and Pillow, and a
# display or xvfb-run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
UI="$BUILD/welder_ui"
CLI="$BUILD/welder"
[ -x "$UI" ] && [ -x "$CLI" ] || { echo "no $UI / $CLI (build first)"; exit 1; }
QUALITY="${AITRACK_QUALITY:-Fast 256}"
SIZE="${QUALITY##* }"
MODE="${AITRACK_MODE:-slide}"
REFINE="${AITRACK_REFINE:-1}"
SMOOTH="${AITRACK_SMOOTH:-0}"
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
# the plate: smooth random blobs, larger than the frame so the move never shows its edge. Per
# frame it slides VX, VY pixels (y up), and in rs mode turns RV degrees and grows by SV
F0=1 F1=21 SEED=11 VX=9 VY=-4
if [ "$MODE" = rs ]; then RV=0.8 SV=0.01; TS=true; else RV=0 SV=0; TS=false; fi
python3 - "$WORK" "$QUALITY" "$F0" "$F1" "$VX" "$VY" "$RV" "$SV" "$TS" "$REFINE" "$SMOOTH" <<'PY'
import json, sys
import numpy as np
from PIL import Image
work, quality = sys.argv[1], sys.argv[2]
f0, f1 = int(sys.argv[3]), int(sys.argv[4])
vx, vy, rv, sv = map(float, sys.argv[5:9])
ts, refine, smooth = sys.argv[9] == "true", sys.argv[10] == "1", float(sys.argv[11])
W, H = 1280, 720
PW, PH = W + 900, H + 900
rng = np.random.default_rng(7)
img = np.zeros((PH, PW, 3))
ys, xs = np.mgrid[0:PH, 0:PW]
for _ in range(500):
    cx, cy, r = rng.uniform(0, PW), rng.uniform(0, PH), rng.uniform(8, 60)
    col = rng.uniform(0, 1, 3)
    m = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * r * r))
    img = img * (1 - m[..., None]) + col * m[..., None]
img = 0.15 + 0.7 * img
Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(f"{work}/plate.png")
# the plate's centre on the frame's centre at f0, then moving; turned and scaled about its centre
ox, oy = (W - PW) / 2, (H - PH) / 2
lin = lambda a, b: {"keys": [[f0, a], [f1, b]], "interp": "linear"}
n = f1 - f0
params = {"translate": [lin(ox, ox + vx * n), lin(oy, oy + vy * n)], "center": [PW / 2, PH / 2],
          "rotate": lin(0, rv * n), "scale": [lin(1, 1 + sv * n), lin(1, 1 + sv * n)], "filter": "cubic"}
comp = {"strata": 1, "format": {"width": W, "height": H}, "frame_range": [f0, f1], "fps": 24,
        "nodes": [{"name": "Plate", "type": "Read", "params": {"file": f"{work}/plate.png"}},
                  {"name": "Move", "type": "Transform", "inputs": ["Plate"], "params": params},
                  {"name": "Frame", "type": "Crop", "inputs": ["Move"], "params": {"box": [0, 0, W, H], "reformat": True}},
                  {"name": "AITracker1", "type": "AITracker", "inputs": ["Frame"],
                   "params": {"quality": quality, "track_scale": ts, "neural_refine": refine, "smooth": smooth}}]}
json.dump(comp, open(f"{work}/comp.weld", "w"))
json.dump({"W": W, "H": H, "PW": PW, "PH": PH, "ox": ox, "oy": oy, "f0": f0, "vx": vx, "vy": vy, "rv": rv, "sv": sv},
          open(f"{work}/truth.json", "w"))
PY

PX=640 PY=360  # the point placed on the seed frame (image pixels, y up)
cmd=("$UI" "$WORK/comp.weld" --frame "$SEED" --view AITracker1 --props AITracker1 --size 1600x1000 --screenshot "$WORK/shot.png")
if [ -z "${DISPLAY:-}" ]; then cmd=(xvfb-run -a -s "-screen 0 1600x1100x24" "${cmd[@]}"); fi
start=$(date +%s)
HOME="$WORK/home" STRATA_TEST_AITRACKER_TRACK="$PX,$PY" STRATA_TEST_AITRACKER_SAVE="$WORK/tracked.weld" \
    timeout 1500 "${cmd[@]}" > "$WORK/log" 2>&1 || true
[ -n "${AITRACK_LOG:-}" ] && cp "$WORK/log" "$AITRACK_LOG" || true
out=$(grep "^AITRACK" "$WORK/log" || true)
grep -q "^AITRACK both" "$WORK/log" || { echo "-- welder_ui's last lines:"; tail -20 "$WORK/log"; }
echo "(tracking: $(( $(date +%s) - start )) s; $MODE, $QUALITY, refine $REFINE, smooth $SMOOTH)"
printf '%s\n' "$out" | grep "AITRACK log: AITracker1: \(tracked\|tracking stopped\)" || true
[ -n "${AITRACK_SHOT:-}" ] && cp "$WORK/shot.png" "$AITRACK_SHOT" || true

# Stabilize: the tracked comp rendered with Output: Stabilize, reference = the seed frame
if [ -f "$WORK/tracked.weld" ]; then
    python3 - "$WORK" "$SEED" <<'PY'
import json, sys
work, seed = sys.argv[1], int(sys.argv[2])
c = json.load(open(f"{work}/tracked.weld"))
for n in c["nodes"]:
    if n["name"] == "AITracker1":
        n.setdefault("params", {})["output"] = "Stabilize"
        n["params"]["reference_frame"] = seed
json.dump(c, open(f"{work}/stab.weld", "w"))
PY
    for f in "$F0" "$SEED" "$F1"; do
        "$CLI" node "$WORK/stab.weld" AITracker1 -o "$WORK/stab_$f.png" -f "$f" > /dev/null 2>&1 || echo "render of frame $f failed"
        "$CLI" node "$WORK/stab.weld" Frame -o "$WORK/plain_$f.png" -f "$f" > /dev/null 2>&1 || true
    done
fi

python3 - "$WORK" "$SEED" "$F0" "$F1" "$MODE" <<PY
import json, math, os, re, sys
import numpy as np
out = """$out"""
work, seed, f0, f1, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
T = json.load(open(f"{work}/truth.json"))
fail = 0
def expect(what, ok):
    global fail
    print(("ok   " if ok else "FAIL ") + what)
    fail |= not ok
def M(f):  # the Transform's matrix on frame f (y up): T(t) T(c) R S T(-c)
    k = f - T["f0"]
    t = (T["ox"] + T["vx"] * k, T["oy"] + T["vy"] * k)
    c = (T["PW"] / 2, T["PH"] / 2)
    r, s = math.radians(T["rv"] * k), 1 + T["sv"] * k
    A = np.array([[s * math.cos(r), -s * math.sin(r)], [s * math.sin(r), s * math.cos(r)]])
    m = np.eye(3)
    m[:2, :2] = A
    m[:2, 2] = np.array(t) + np.array(c) - A @ np.array(c)
    return m
def truth(p, f):
    q = M(f) @ np.linalg.inv(M(seed)) @ np.array([p[0], p[1], 1.0])
    return q[0], q[1]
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
    errs = [math.dist((kx[f], ky[f]), truth((px, py), f)) for f in frames if f in kx and f in ky]
    worst = max(errs) if errs else 1e9
    print(f"     {when}: position error mean {sum(errs) / max(1, len(errs)):.2f} px, worst {worst:.2f} px over {len(errs)} frames")
    expect(f"{when}: follows the plate (worst error under 4 px)", worst < 4)
    expect(f"{when}: seen on every frame (visibility over 0.5)", all(kv.get(f, 0) > 0.5 for f in frames))
    if mode == "rs":
        kr = {k[0]: k[1] for k in p.get("rotate", {}).get("keys", [])}
        ks = {k[0]: k[1] for k in p.get("scale", {}).get("keys", [])}
        er = [abs(kr[f] - T["rv"] * (f - seed)) for f in frames if f in kr]
        es = [abs(ks[f] / ((1 + T["sv"] * (f - T["f0"])) / (1 + T["sv"] * (seed - T["f0"]))) - 1) for f in frames if f in ks]
        expect(f"{when}: rotate / scale keyed on every frame", len(er) == len(frames) and len(es) == len(frames))
        if er and es:
            print(f"     {when}: rotation error worst {max(er):.2f} deg (turns {abs(T['rv']) * (frames[-1] - frames[0]):.0f}), "
                  f"scale error worst {100 * max(es):.2f}%")
            expect(f"{when}: rotation within 1.5 deg, scale within 2%", max(er) < 1.5 and max(es) < 0.02)
check("forward", list(range(seed, f1 + 1)))
check("both", list(range(f0, f1 + 1)))
# Stabilize: round the point the frames line up with the seed frame
try:
    from PIL import Image
    def crop(name):
        a = np.asarray(Image.open(f"{work}/{name}").convert("RGB"), np.float64) / 255
        h = a.shape[0]
        cy = h - int(py)  # y up -> rows
        return a[cy - 100:cy + 100, int(px) - 100:int(px) + 100]
    ref = crop(f"stab_{seed}.png")
    for f in (f0, f1):
        d, d0 = np.abs(crop(f"stab_{f}.png") - ref).mean(), np.abs(crop(f"plain_{f}.png") - ref).mean()
        print(f"     Stabilize frame {f}: mean difference to frame {seed} round the point {d:.4f} (unstabilized {d0:.4f})")
        expect(f"Stabilize holds frame {f} on the seed frame", d < 0.025 and d < 0.3 * d0)
except FileNotFoundError as e:
    expect(f"Stabilize renders ({e})", False)
sys.exit(fail)
PY
