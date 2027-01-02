#!/usr/bin/env bash
# Roto shapes and paint strokes worked on while a later node is viewed (#273): RotoPaint1 goes through a
# Transform and a corner pin, and the pin is in the viewer. Dragging a point, drawing and painting have to
# land where the mouse is on the picture shown, and a stroke held down has to look like the rendered one.
#
#   tools/roto_through_transforms_test.sh [build dir] [folder for the screenshots]
#
# Needs a display or xvfb-run, and python3 with numpy and Pillow.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
UI="$BUILD/welder_ui"
[ -x "$UI" ] || { echo "no $UI (build first)"; exit 1; }
WORK="$(mktemp -d -t welder-rotothrough-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
OUT="${2:-$WORK}"
mkdir -p "$OUT"
cat > "$WORK/check.py" <<'PY'
# check.py write <comp> | at <x> <y> | point <json> <i> <x> <y> | stroke <json> <x> <y> <x> <y> | same <a.png> <b.png>
import json, sys
import numpy as np
W, H = 1920, 1080
PIN = [(300, 100), (1800, 250), (1500, 950), (200, 1000)]
def homography(src, dst):
    a, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        a += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    return np.append(np.linalg.solve(np.array(a, float), np.array(b, float)), 1).reshape(3, 3)
t = np.radians(15)
mv = lambda x, y: np.array([[1, 0, x], [0, 1, y], [0, 0, 1.0]])
M = (homography([(0, 0), (W, 0), (W, H), (0, H)], PIN) @ mv(960, 540) @ np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
     @ np.diag([0.7, 0.7, 1]) @ mv(-960, -540))
def screen(x, y, top=610):  # (top: where y = 0 is, by the height of the tool's bar)
    q = M @ np.array([x, y, 1.0])
    return 244 + 0.3604 * q[0] / q[2], top - 0.3604 * q[1] / q[2]
cmd, a = sys.argv[1], sys.argv[2:]
if cmd == "write":
    nodes = [{"name": "Bg", "type": "CheckerBoard"}, {"name": "Red", "type": "Ramp", "params": {"p0": [0, 0], "p1": [1920, 0], "color0": [0.8, 0, 0, 1], "color": [0, 0, 0.8, 1]}},
             {"name": "RotoPaint1", "type": "RotoPaint", "inputs": ["Bg", "Red"], "params": {"shapes": [
                 {"name": "S", "kind": "bezier", "closed": True, "opacity": 0.6, "color": [0.9, 0.3, 0.1, 1],
                  "points": [[600, 340, 0, 0, 0, 0], [1320, 340, 0, 0, 0, 0], [1320, 740, 0, 0, 0, 0], [600, 740, 0, 0, 0, 0]]}]}},
             {"name": "T", "type": "Transform", "inputs": ["RotoPaint1"], "params": {"rotate": 15, "scale": 0.7, "center": [960, 540]}},
             {"name": "Pin", "type": "FourPoint", "inputs": ["T"], "params": {f"to{i + 1}": list(p) for i, p in enumerate(PIN)}}]
    json.dump({"strata": 1, "format": {"width": W, "height": H}, "frame_range": [1, 1], "fps": 24, "nodes": nodes}, open(a[0], "w"))
elif cmd == "at":
    print("%.1f,%.1f" % screen(float(a[0]), float(a[1]), float(a[2]) if len(a) > 2 else 610))
elif cmd in ("point", "stroke"):
    shapes = json.loads(a[0] or "[]")
    if cmd == "point":
        s = shapes[0]
        got = [(s.get("points") or s["anim"][0][1])[int(a[1])]]
        want = [(float(a[2]), float(a[3]))]
    else:
        pts = [s for s in shapes if s.get("kind") == "stroke"][-1]["points"]
        got, want = [pts[0], pts[-1]], [(float(a[1]), float(a[2])), (float(a[3]), float(a[4]))]
    off = max(np.hypot(g[0] - w[0], g[1] - w[1]) for g, w in zip(got, want))
    print("     off by %.1f px" % off)
    sys.exit(int(off > 8))  # (a screen pixel is about 5 here)
elif cmd == "same":
    from PIL import Image
    p, q = (np.asarray(Image.open(f).convert("RGB"), float)[240:590, 250:930] for f in a[:2])
    d = np.abs(p - q).mean(axis=2)
    base = np.abs(p - np.asarray(Image.open(a[2]).convert("RGB"), float)[240:590, 250:930]).mean(axis=2)
    print("     the stroke changes %.2f levels on average; held and rendered differ by %.2f" % (base.mean(), d.mean()))
    sys.exit(int(base.mean() < 1 or d.mean() > base.mean() * 0.25))
PY
c() { python3 "$WORK/check.py" "$@"; }
c write "$WORK/through.weld"
run() {  # <screenshot> <keys>: prints the shapes afterwards
  local cmd=("$UI" "$WORK/through.weld" --view Pin --props RotoPaint1 --size 1600x1200 --screenshot "$OUT/$1.png")
  if [ -z "${DISPLAY:-}" ]; then cmd=(xvfb-run -a -s "-screen 0 1600x1300x24" "${cmd[@]}"); fi
  mkdir -p "$WORK/home-$1"  # (its own, so runs side by side don't share preferences)
  HOME="$WORK/home-$1" STRATA_TEST_KEYS="$2" timeout 120 "${cmd[@]}" 2>&1 | grep "^KEYS shapejson" | tail -1 | cut -d' ' -f3- > "$WORK/$1.json" || true
}
J="at=1000,590;shapejson=RotoPaint1"
B=600.6  # (the brushes' bar is one line lower than the select tools')
S0=$(c at 300 400 $B) S1=$(c at 1500 560 $B)
CL="rototool=Clone;brush=160,1;cloneoffset=300,120"
run select "rototool=Select;click=$(c at 1320 340);drag=$(c at 1320 340),$(c at 1400 240);$J" &
run paint "rototool=Brush;brush=160,1;drag=$S0,$S1;$J" &
run paint-held "rototool=Brush;brush=160,1;hold=$S0,$S1" &
run plain "rototool=Brush;brush=60,1;at=1000,590" &
wait
run clone "$CL;drag=$S0,$S1;at=1000,590" &
run clone-held "$CL;hold=$S0,$S1" &
run clone-bg1 "$CL;clonesource=bg1;drag=$S0,$S1;at=1000,590" &
run clone-bg1-held "$CL;clonesource=bg1;hold=$S0,$S1" &
wait
fail=0
check() { local name=$1; shift; if c "$@"; then echo "ok   $name"; else echo "FAIL $name"; fail=1; fi; }
check "a dragged point lands under the mouse" point "$(cat "$WORK/select.json")" 1 1400 240
check "a stroke is painted under the mouse" stroke "$(cat "$WORK/paint.json")" 300 400 1500 560
for k in paint clone clone-bg1; do check "$k: held looks like rendered" same "$OUT/$k.png" "$OUT/$k-held.png" "$OUT/plain.png"; done
exit $fail
