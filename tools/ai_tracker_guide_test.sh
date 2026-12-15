#!/usr/bin/env bash
# AITracker phase 4 with the real models: AI Target / AI Guide and Auto-Detect Subjects.
#
#   guide: a 12-frame sequence, two shots of the same portrait (frames 1-6 one framing sliding right,
#          7-12 another, bigger, sliding left: a hard cut at 7). No point is placed; AI Target
#          "her nose" with Find Start + Cuts: Florence-2 finds the nose on frame 1, TAPNext++ follows
#          it, the cut is detected at 7 and the nose found again there. Every key is checked against
#          where the nose really is.
#   detect: Auto-Detect Subjects (RT-DETR, classes "cup") on a still: one point "cup 1" on the cup.
#
#   WELDER_ONNXRUNTIME=<onnxruntime lib dir> WELDER_TAPNEXT_DIR=<folder with tapnextpp_256.onnx> \
#   WELDER_FLORENCE_DIR=<Florence-2-base-ft folder> WELDER_RTDETR_DIR=<rtdetr_r18vd folder> \
#   WELDER_AITRACK_IMAGES=<folder with astronaut.png and coffee.png (scikit-image's data)> \
#       tools/ai_tracker_guide_test.sh [build dir]
#   (or STRATA_ML_HOME with the models installed from the ML panel)   AITRACK_SHOT=out.png keeps a screenshot
#
# Without the models or pictures it says so and exits 0 (skipped). Needs python3 with numpy and
# Pillow, and a display or xvfb-run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
UI="$BUILD/welder_ui"
[ -x "$UI" ] || { echo "no $UI (build first)"; exit 1; }
IM="${WELDER_AITRACK_IMAGES:-}"
if [ -z "$IM" ] || [ ! -f "$IM/astronaut.png" ] || [ ! -f "$IM/coffee.png" ]; then
    echo "skipped: set WELDER_AITRACK_IMAGES to a folder with astronaut.png and coffee.png"; exit 0
fi
if [ -z "${STRATA_ML_HOME:-}" ] && { [ -z "${WELDER_TAPNEXT_DIR:-}" ] || [ -z "${WELDER_FLORENCE_DIR:-}" ] || [ -z "${WELDER_RTDETR_DIR:-}" ]; }; then
    echo "skipped: set STRATA_ML_HOME, or WELDER_TAPNEXT_DIR, WELDER_FLORENCE_DIR and WELDER_RTDETR_DIR"; exit 0
fi

WORK="$(mktemp -d -t welder-aitrack-guide-XXXXXX)"
[ -n "${AITRACK_KEEP:-}" ] && echo "work: $WORK" || trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/home" "$WORK/seq"
python3 - "$WORK" "$IM" <<'PY'
import json, sys
import numpy as np
from PIL import Image
work, im = sys.argv[1], sys.argv[2]
W, H = 960, 540
face = Image.open(f"{im}/astronaut.png").convert("RGB")
NOSE = (0.4365 * face.width, 0.2305 * face.height)  # in the picture, top-first (Florence-2's box centre in Python)
truth = {}
for f in range(1, 13):
    if f <= 6: s, x, y, bg = 0.95, 150 + 6 * (f - 1), 40, (60, 60, 60)
    else: s, x, y, bg = 1.25, 420 - 7 * (f - 7), -60, (20, 30, 70)
    canvas = Image.new("RGB", (W, H), bg)
    fw, fh = round(face.width * s), round(face.height * s)
    canvas.paste(face.resize((fw, fh), Image.BICUBIC), (x, y))
    canvas.save(f"{work}/seq/shot.{f:04d}.png")
    nx, ny = x + NOSE[0] * fw / face.width, y + NOSE[1] * fh / face.height
    truth[f] = [nx, H - ny]  # keyframe space: y up
json.dump(truth, open(f"{work}/truth.json", "w"))
comp = {"strata": 1, "format": {"width": W, "height": H}, "frame_range": [1, 12], "fps": 24,
        "nodes": [{"name": "Plate", "type": "Read", "params": {"file": f"{work}/seq/shot.####.png"}},
                  {"name": "AITracker1", "type": "AITracker", "inputs": ["Plate"],
                   "params": {"ai_target": "her nose", "ai_guide": "Find Start + Cuts"}}]}
json.dump(comp, open(f"{work}/guide.weld", "w"))
cup = Image.open(f"{im}/coffee.png").convert("RGB")
cup.save(f"{work}/cup.png")
comp = {"strata": 1, "format": {"width": cup.width, "height": cup.height}, "frame_range": [1, 3], "fps": 24,
        "nodes": [{"name": "Plate", "type": "Read", "params": {"file": f"{work}/cup.png"}},
                  {"name": "AITracker1", "type": "AITracker", "inputs": ["Plate"],
                   "params": {"detect_classes": "cup", "neural_refine": False}}]}
json.dump(comp, open(f"{work}/detect.weld", "w"))
PY

run() {  # comp, mode, log
    local cmd=("$UI" "$WORK/$1" --frame 1 --view AITracker1 --props AITracker1 --size 1600x1000 --screenshot "$WORK/$1.png")
    if [ -z "${DISPLAY:-}" ]; then cmd=(xvfb-run -a -s "-screen 0 1600x1100x24" "${cmd[@]}"); fi
    HOME="$WORK/home" STRATA_TEST_AITRACKER_TRACK="$2" timeout 1500 "${cmd[@]}" > "$WORK/$3" 2>&1 || true
}
start=$(date +%s)
run guide.weld none guide.log
echo "(guide: $(( $(date +%s) - start )) s)"
start=$(date +%s)
run detect.weld detect detect.log
echo "(detect: $(( $(date +%s) - start )) s)"
[ -n "${AITRACK_SHOT:-}" ] && cp "$WORK/guide.weld.png" "$AITRACK_SHOT" || true
grep -h "AITRACK log: AITracker1: \(tracked\|tracking stopped\|Auto-Detect\)" "$WORK/guide.log" "$WORK/detect.log" || true

python3 - "$WORK" <<'PY'
import json, math, re, sys
work = sys.argv[1]
fail = 0
def expect(what, ok):
    global fail
    print(("ok   " if ok else "FAIL ") + what)
    fail |= not ok
def points(log, when):
    m = re.search(r"^AITRACK %s (\[.*\])$" % when, open(f"{work}/{log}").read(), re.M)
    return json.loads(m.group(1)) if m else None
T = {int(k): v for k, v in json.load(open(f"{work}/truth.json")).items()}
glog = open(f"{work}/guide.log").read()
pts = points("guide.log", "forward")
expect("guide: tracked (keys printed)", bool(pts))
if pts:
    expect("guide: one point, made for the AI Target", len(pts) == 1 and pts[0].get("name") == "her nose")
    p = pts[0]
    kx = {k[0]: k[1] for k in p["x"]["keys"]}
    ky = {k[0]: k[1] for k in p["y"]["keys"]}
    kv = {k[0]: k[1] for k in p["vis"]["keys"]}
    errs = {f: math.dist((kx[f], ky[f]), T[f]) for f in T if f in kx and f in ky}
    print("     error per frame (px): " + " ".join(f"{f}:{e:.1f}" for f, e in sorted(errs.items())))
    expect("guide: a key on every frame 1..12", len(errs) == 12)
    expect("guide: found on frame 1 (within 12 px of the nose)", errs.get(1, 1e9) < 12)
    expect("guide: found again on the cut frame 7 (within 12 px)", errs.get(7, 1e9) < 12)
    expect("guide: follows the nose in both shots (every frame within 12 px)", errs and max(errs.values()) < 12)
    expect("guide: seen on every frame", all(kv.get(f, 0) > 0.5 for f in T))
expect("guide: the cut at frame 7 reported", "cuts at frame 7" in glog and "cuts at frame 7," not in glog)
expect("guide: the AI Target found twice", "AI Target found 2 of 2" in glog)
dlog = open(f"{work}/detect.log").read()
dp = points("detect.log", "placed")
expect("detect: Auto-Detect added one point, \"cup 1\"", bool(dp) and len(dp) == 1 and dp[0].get("name") == "cup 1")
if dp:
    x, y = dp[0]["x"]["keys"][0][1], dp[0]["y"]["keys"][0][1]
    print(f"     cup point at {x:.1f}, {y:.1f}")
    # the cup in scikit-image's coffee picture (400 x 600): its rim and body are round about x 200-430, rows 80-330
    expect("detect: the point is on the cup", 200 < x < 430 and 400 - 330 < y < 400 - 80)
fp = points("detect.log", "forward")
expect("detect: the detected point tracks", bool(fp) and len(fp[0]["x"]["keys"]) == 3)
sys.exit(fail)
PY
