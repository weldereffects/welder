#!/usr/bin/env bash
# RotoPaint's live clone preview against the render (#166): a half-opacity clone that takes a bright
# HDR area (4.0) onto a dark one. Two screenshots: the stroke held (the live preview) and let go
# (the render). The cloned band should look the same in both (the old preview, blended after the
# display transform, showed it as a mid grey; the render, blended in linear light, is near white).
# Then the same from bg1, a picture of its own (red), which the viewer doesn't show: the held preview
# should be red too, not the viewed plate (#225).
#
#   tools/clone_preview_test.sh <out dir> [build dir]
#
# Needs a display or xvfb-run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:?out dir}"
BUILD="${2:-$ROOT/build}"
UI="$BUILD/welder_ui"
[ -x "$UI" ] || { echo "no $UI (build first)"; exit 1; }
mkdir -p "$OUT"
WORK="$(mktemp -d -t welder-clonepv-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/home"
cat > "$WORK/clone.weld" <<'JSON'
{"strata": 1, "format": {"width": 1920, "height": 1080}, "frame_range": [1, 1], "fps": 24,
 "nodes": [{"name": "Plate", "type": "Expression", "params": {"channel0": "rgb", "expr0": "x < 960 ? 4.0 : 0.05"}},
           {"name": "Red", "type": "Constant", "params": {"color": [0.8, 0.05, 0.05, 1]}},
           {"name": "RotoPaint1", "type": "RotoPaint", "inputs": ["Plate", "Red"], "params": {}}]}
JSON
run() {  # run <screenshot> <keys>
  local cmd=("$UI" "$WORK/clone.weld" --view RotoPaint1 --props RotoPaint1 --size 1600x1200 --screenshot "$1")
  if [ -z "${DISPLAY:-}" ]; then cmd=(xvfb-run -a -s "-screen 0 1600x1300x24" "${cmd[@]}"); fi
  HOME="$WORK/home" STRATA_TEST_KEYS="$2" timeout 180 "${cmd[@]}" >/dev/null 2>&1 || true
  [ -s "$1" ] && echo "ok   $1" || echo "FAIL no screenshot $1"
}
KEYS="rototool=Clone;brush=200,1;brushopacity=0.5;cloneoffset=700,0"
run "$OUT/clone-held.png" "$KEYS;hold=640,400,860,400"
run "$OUT/clone-rendered.png" "$KEYS;drag=640,400,860,400"
run "$OUT/clone-bg1-held.png" "$KEYS;clonesource=bg1;hold=640,400,860,400"
run "$OUT/clone-bg1-rendered.png" "$KEYS;clonesource=bg1;drag=640,400,860,400"
