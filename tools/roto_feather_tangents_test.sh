#!/usr/bin/env bash
# Feather tangents (#147), with the classic Roto - the same tools drive RotoPaint and Power Roto:
#   Select: a selected point's feather point shows its own tangent handles (orange); dragging one
#           bends the feather edge and stores the feather tangent (values 12-15 of the point)
#   Select Feather Points: a selected feather point's tangents drag the same way
# A square from 760, 340 to 1160, 740 in a 1920 x 1080 comp; its top-right point (1160, 740) is
# feathered 100 px up and right, with tangents along the top edge.
#
#   tools/roto_feather_tangents_test.sh [build dir]     (SHOT_DIR=<dir> keeps the screenshots)
#
# Needs a display or xvfb-run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
UI="$BUILD/welder_ui"
[ -x "$UI" ] || { echo "no $UI (build first)"; exit 1; }

WORK="$(mktemp -d -t welder-feathertan-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/home"
cat > "$WORK/sq.weld" <<'JSON'
{"strata": 1, "format": {"width": 1920, "height": 1080}, "frame_range": [1, 20], "fps": 24,
 "nodes": [{"name": "Bg", "type": "Constant", "params": {"color": [0.1, 0.1, 0.1, 1]}},
           {"name": "Roto1", "type": "Roto", "inputs": ["Bg"], "params": {"shapes": [
             {"name": "Sq", "kind": "bezier", "closed": true,
              "points": [[760, 340, 0, -100, 100, 0], [1160, 340, -100, 0, 0, 100],
                         [1160, 740, 0, -100, -100, 0, 100, 100], [760, 740, 100, 0, 0, -100]]}]}}]}
JSON

run() {  # <keys> <shot name>: prints the KEYS lines
  local cmd=("$UI" "$WORK/sq.weld" --view Roto1 --props Roto1 --size 1600x1200 --screenshot "$WORK/shot.png")
  if [ -z "${DISPLAY:-}" ]; then cmd=(xvfb-run -a -s "-screen 0 1600x1300x24" "${cmd[@]}"); fi
  HOME="$WORK/home" STRATA_TEST_KEYS="$1" timeout 180 "${cmd[@]}" 2>&1 | grep "^KEYS" || true
  [ -n "${SHOT_DIR:-}" ] && cp "$WORK/shot.png" "$SHOT_DIR/$2.png" 2>/dev/null || true
}

fail=0
ok() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; echo "$out" | sed 's/^/     /'; fail=1; fi; }
pt() {  # <point index> <python condition on p (the point's values)>
  python3 - "$(echo "$out" | grep shapejson | tail -1 | cut -d" " -f3-)" "$1" "$2" <<'PY'
import json, sys
s = json.loads(sys.argv[1])[0]
p = (s["points"] if "points" in s else s["anim"][0][1])[int(sys.argv[2])]  # (autokey: a key on frame 1)
p = p + [0] * (15 - len(p))
ok = eval(sys.argv[3])
if not ok: print("     point:", p)
sys.exit(0 if ok else 1)
PY
}

# image x -> screen 216 + 0.3896 x, y -> 609 - 0.3896 y (as tools/roto_menu_test.sh)
sx() { python3 -c "print(round(216 + 0.3896 * $1))"; }
sy() { python3 -c "print(round(609 - 0.3896 * $1))"; }
P="$(sx 1160),$(sy 740)"                 # the point
L="$(sx 1260),$(sy 740)"                 # its feather point (1260, 840)'s incoming tangent end (l: 0, -100)
L2="$(sx 1260),$(sy 640)"                # ... dragged 100 px further down

out=$(run "at=1000,560;rototool=Select All;click=$P;drag=$L,$L2;shapejson=Roto1" select)
ok "select: the feather's incoming tangent drags on its own" 'pt 2 "abs(p[12] - (-100)) < 8 and abs(p[11]) < 8"'
ok "select: smooth, the outgoing feather tangent turns opposite" 'pt 2 "abs(p[14]) > 1 or abs(p[13]) > 1"'
ok "select: the point's own tangents are untouched" 'pt 2 "p[2:6] == [0, -100, -100, 0]"'

F="$(sx 1260),$(sy 840)"
out=$(run "at=1000,560;rototool=Select Feather Points;click=$F;drag=$L,$L2;shapejson=Roto1" featherpts)
ok "select feather points: a selected feather point's tangent drags" 'pt 2 "abs(p[12] - (-100)) < 8"'

out=$(run "at=1000,560;rototool=Select All;click=$P;drag=$L,$L2;key=ctrl+z;shapejson=Roto1" undo)
ok "undo puts the feather tangents back" 'pt 2 "p[11:15] == [0, 0, 0, 0]"'

[ $fail = 0 ] && echo "all ok"
exit $fail
