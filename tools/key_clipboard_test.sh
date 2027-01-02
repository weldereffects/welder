#!/usr/bin/env bash
# Copy and paste of keys in the Curve Editor and the Dope Sheet (#270), with STRATA_TEST_KEYS (src/ui/main.cpp):
#   Ctrl+C / Ctrl+V     the selected keys, pasted with the first one at the playhead
#   Ctrl+Shift+V        relative: from the value each curve has there
# on a Transform's curve, a Roto's shape keys and a Tracker's track. The runs go side by side.
#
#   tools/key_clipboard_test.sh [build dir]        (SHOT_DIR=dir keeps the screenshots)
#
# Needs a display or xvfb-run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
UI="$BUILD/welder_ui"
[ -x "$UI" ] || { echo "no $UI (build first)"; exit 1; }

WORK="$(mktemp -d -t welder-keyclip-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
comp() {  # <name> <type> <params>
  cat > "$WORK/$1.weld" <<JSON
{"strata": 1, "format": {"width": 640, "height": 360}, "frame_range": [1, 100], "fps": 24,
 "nodes": [{"name": "Bg", "type": "Constant", "params": {"color": [0.2, 0.2, 0.2, 1]}},
           {"name": "N", "type": "$2", "inputs": ["Bg"], "params": $3}]}
JSON
}
comp curve Transform '{"translate": [{"keys": [[1, 0], [11, 50, {"i": "linear"}], [60, 200]]}, 7]}'
comp roto Roto '{"shapes": [{"name": "Sq", "kind": "bezier", "closed": true,
  "anim": [[1, [[10, 10, 0, 0, 0, 0], [90, 10, 0, 0, 0, 0], [90, 90, 0, 0, 0, 0]]], [11, [[20, 10, 0, 0, 0, 0], [99, 10, 0, 0, 0, 0], [99, 90, 0, 0, 0, 0]]]]}]}'
comp track Tracker '{"tracks": [{"name": "t", "keys": [[1, 100, 50], [11, 120, 60], [60, 300, 90]]}]}'

run() {  # <name> <comp> <keys>: the KEYS lines go to <name>.log
  mkdir -p "$WORK/home-$1"
  local cmd=("$UI" "$WORK/$2.weld" --view N --props N --size 1600x1200 --screenshot "$WORK/$1.png")
  if [ -z "${DISPLAY:-}" ]; then cmd=(xvfb-run -a -s "-screen 0 1600x1300x24" "${cmd[@]}"); fi
  { HOME="$WORK/home-$1" STRATA_TEST_KEYS="$3" timeout 180 "${cmd[@]}" 2>&1 | grep "^KEYS" || true; } > "$WORK/$1.log"
  [ -n "${SHOT_DIR:-}" ] && cp "$WORK/$1.png" "$SHOT_DIR/$1.png" 2>/dev/null || true
}

# the keys on frames 1 and 11: a box around them in each panel
ce="tab=Curve Editor;at=800,1000;drag=275,1060,450,1180"
ds="tab=Dope Sheet;at=800,1000;drag=420,900,236,800"
run paste curve "$ce;keysel;key=ctrl+c;frame=31;key=ctrl+v;keysel;params=N;key=ctrl+z;params=N" &
run relative curve "$ce;key=ctrl+c;frame=60;key=ctrl+shift+v;params=N" &
run cut curve "tab=Curve Editor;at=800,1000;drag=275,830,1115,1180;key=ctrl+c;key=delete;params=N;frame=5;key=ctrl+v;params=N" &
wait
run dope curve "$ds;keysel;key=ctrl+c;tab=Curve Editor;at=800,1000;frame=31;key=ctrl+v;params=N" &
run none curve "sel=N;gat=0,200;key=ctrl+c;tab=Dope Sheet;at=800,1000;frame=31;key=ctrl+v;pos=N;params=N" &
run menu curve "$ds;frame=31;rclick=330,824;pos=N" &
wait
run roto roto "$ds;key=ctrl+c;frame=31;key=ctrl+v;keysel;frame=51;key=ctrl+shift+v;shapejson=N" &
run track track "$ds;key=ctrl+c;frame=60;key=ctrl+shift+v;params=N" &
wait

python3 - "$WORK" <<'PY'
import json, sys
work, fail = sys.argv[1], 0
def lines(name, what): return [l.split(" ", 2)[2] for l in open(f"{work}/{name}.log") if l.startswith(f"KEYS {what} ")]
def params(name, i=-1): return json.loads(lines(name, "params")[i].split(": ", 1)[1])
def x(name, i=-1):
    v = params(name, i)["translate"][0]
    return v if not isinstance(v, dict) else {k[0]: k[1] for k in v["keys"]}
def ok(what, fn):
    global fail
    try: good = fn()
    except Exception as e: good = False; print("    ", repr(e))
    print("ok  " if good else "FAIL", what)
    fail |= not good
start = {1: 0, 11: 50, 60: 200}
ok("curve editor: pasted at the playhead", lambda: x("paste", 0) == {**start, 31: 0, 41: 50})
ok("... with its interpolation", lambda: [k for k in params("paste", 0)["translate"][0]["keys"] if k[0] == 41][0][2]["i"] == "linear")
ok("... and selected", lambda: [l.split()[0] for l in lines("paste", "keysel")] == ["2", "2"])
ok("one undo takes it back", lambda: x("paste", 1) == start)
ok("relative: goes on from the value there", lambda: x("relative") == {**start, 60: 200, 70: 250})
ok("every key deleted: a plain value", lambda: not isinstance(x("cut", 0), dict))
ok("... and pasting makes it a curve again", lambda: x("cut") == {5: 0, 15: 50, 64: 200})
ok("copied in the dope sheet, pasted in the curve editor", lambda: lines("dope", "keysel")[0].split()[1] == "2" and x("dope") == {**start, 31: 0, 41: 50})
ok("no keys copied: nothing pasted, no nodes either", lambda: x("none") == start and " 3 nodes" in lines("none", "pos")[0])
ok("dope sheet: a right-click opens the menu", lambda: "popup 1" in open(f"{work}/menu.log").read())
anim = {k[0]: k[1] for k in json.loads(lines("roto", "shapejson")[0])[0]["anim"]} if lines("roto", "shapejson") else {}
ok("roto shape keys: the points come along", lambda: sorted(anim) == [1, 11, 31, 41, 51, 61] and anim[31] == anim[51] == anim[1] and anim[41] == anim[61] == anim[11])
def track():
    t = {k[0]: [round(v, 3) for v in k[1:3]] for k in params("track")["tracks"][0]["keys"]}
    if t != {1: [100, 50], 11: [120, 60], 60: [300, 90], 70: [320, 100]}: print("    ", t); return False
    return True
ok("a track's keys, relative: x and y", track)
sys.exit(fail)
PY
