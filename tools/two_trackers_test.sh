#!/usr/bin/env bash
# Two Trackers (then two AITrackers) open in Properties: the points of the one last clicked in are
# still selected and moved in the viewer (#235). And Follow: the view centres on the point picked,
# zooms about it, and moves with it. welder_ui driven with STRATA_TEST_KEYS (src/ui/main.cpp).
#
#   tools/two_trackers_test.sh [build dir]
#
# Needs python3 and a display or xvfb-run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UI="${1:-$ROOT/build}/welder_ui"
[ -x "$UI" ] || { echo "no $UI (build first)"; exit 1; }
WORK="$(mktemp -d -t welder-two-trackers-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/home"
python3 - "$WORK/comp.weld" <<'PY'
import json, sys
def track(n, x, y, dx):
    return {"name": n, "enabled": True, "T": True, "R": False, "S": False, "pattern": [-20, -20, 20, 20],
            "search": [-50, -50, 50, 50], "keys": [[1, x, y, 1, True], [10, x + dx, y, 1, True]]}
def point(n, x, y, dx):
    curve = lambda a, b: {"keys": [[1, a], [10, b]], "interp": "linear"}
    return {"name": n, "enabled": True, "x": curve(x, x + dx), "y": curve(y, y), "vis": curve(1, 1)}
json.dump({"strata": 1, "format": {"width": 640, "height": 360}, "frame_range": [1, 10], "fps": 24, "nodes": [
    {"name": "C", "type": "Checkerboard"},
    {"name": "T1", "type": "Tracker", "inputs": ["C"], "params": {"retrack_on_move": False, "tracks": [track("a", 400, 60, 0), track("b", 400, 240, 60)]}},
    {"name": "T2", "type": "Tracker", "inputs": ["T1"], "params": {"retrack_on_move": False, "tracks": [track("a", 300, 100, 0)]}},
    {"name": "A1", "type": "AITracker", "inputs": ["T2"], "params": {"points": [point("nose 1", 250, 100, 30), point("ear 1", 300, 200, 30)]}},
    {"name": "A2", "type": "AITracker", "inputs": ["A1"], "params": {"points": [point("hand 1", 500, 100, 30)]}}]}, open(sys.argv[1], "w"))
PY
run() {  # <panels, the last one given is on top> <steps>
  local cmd=("$UI" "$WORK/comp.weld" --view A2 --props "$1" --size 1600x1000 --screenshot "$WORK/shot.png")
  if [ -z "${DISPLAY:-}" ]; then cmd=(xvfb-run -a -s "-screen 0 1600x1100x24" "${cmd[@]}"); fi
  HOME="$WORK/home" STRATA_TEST_KEYS="$2" timeout 180 "${cmd[@]}" 2>&1 | grep "^KEYS" || true
}
# (each drag starts on a point: "vdrag" takes image pixels)
run T2,T1 "vdrag=300,100,340,120;params=T2;open=T1;vdrag=400,60,350,40;params=T1;params=T2" > "$WORK/trackers.txt" &
run A2,A1 "vdrag=500,100,540,120;params=A2;open=A1;vdrag=250,100,220,140;params=A1;params=A2" > "$WORK/aitrackers.txt" &
run T1 "follow=T1:b;view;at=300,300;wheel=2;view;frame=10;view;follow=T1;view;follow=A1:ear 1;view" > "$WORK/follow.txt" &
wait
python3 - "$WORK" <<'PY'
import json, re, sys
fail = 0
def expect(what, ok, got=""):
    global fail
    print(("ok   " if ok else "FAIL ") + what + ("" if ok else f"  ({got})"))
    fail |= not ok
def params(file):
    return [(m[1], json.loads(m[2])) for m in re.finditer(r"KEYS params (\w+): (.*)", open(f"{sys.argv[1]}/{file}").read())]
near = lambda a, b: abs(a[0] - b[0]) < 3 and abs(a[1] - b[1]) < 3  # (whole screen pixels)
for file, nodes, at in (("trackers.txt", ("T2", "T1"), lambda p: p["tracks"][0]["keys"][0][1:3]),
                        ("aitrackers.txt", ("A2", "A1"), lambda p: (p["points"][0]["x"]["keys"][0][1], p["points"][0]["y"]["keys"][0][1]))):
    want = {"T2": (340, 120), "T1": (350, 40), "A2": (540, 120), "A1": (220, 140)}
    got = params(file)
    for i, n in enumerate((nodes[0], nodes[1], nodes[0])):
        p = at(got[i][1]) if len(got) > i else None
        expect(f"{n}'s point where it was dragged" + (" (still)" if i == 2 else ""), p is not None and near(p, want[n]), p)
views = [tuple(map(float, m)) for m in re.findall(r"KEYS view (\S+) (\S+) zoom (\S+)", open(f"{sys.argv[1]}/follow.txt").read())]
expect("Follow centres on the point", len(views) == 5 and near(views[0], (400, 240)), views)
if len(views) == 5:
    expect("zooming stays on it", views[1][2] > views[0][2] and near(views[1], (400, 240)), views[1])
    expect("and moves with it", near(views[2], (460, 240)), views[2])
    expect("a whole Tracker: the middle of its points", near(views[3], (430, 150)), views[3])
    expect("an AITracker's point", near(views[4], (330, 200)), views[4])
sys.exit(fail)
PY
