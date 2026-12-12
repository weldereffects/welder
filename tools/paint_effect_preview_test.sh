#!/usr/bin/env bash
# The live preview of RotoPaint's effect tools (#166): a held, not yet let go, stroke of Dodge, Burn,
# Blur and Sharpen on a checkerboard; each screenshot should show the effect under the brush already
# (brighter, darker, soft or crisper squares), not just a light outline. Screenshots go to the folder given.
#
#   tools/paint_effect_preview_test.sh <out dir> [build dir]
#
# Needs a display or xvfb-run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:?out dir}"
BUILD="${2:-$ROOT/build}"
UI="$BUILD/welder_ui"
[ -x "$UI" ] || { echo "no $UI (build first)"; exit 1; }
mkdir -p "$OUT"
WORK="$(mktemp -d -t welder-paintfx-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/home"
cat > "$WORK/paint.weld" <<'JSON'
{"strata": 1, "format": {"width": 1920, "height": 1080}, "frame_range": [1, 1], "fps": 24,
 "nodes": [{"name": "Checker", "type": "CheckerBoard", "params": {}},
           {"name": "RotoPaint1", "type": "RotoPaint", "inputs": ["Checker"], "params": {}}]}
JSON
for tool in Dodge Burn Blur Sharpen; do
  cmd=("$UI" "$WORK/paint.weld" --view RotoPaint1 --props RotoPaint1 --size 1600x1200 --screenshot "$OUT/${tool,,}-held.png")
  if [ -z "${DISPLAY:-}" ]; then cmd=(xvfb-run -a -s "-screen 0 1600x1300x24" "${cmd[@]}"); fi
  HOME="$WORK/home" STRATA_TEST_KEYS="rototool=$tool;brush=120,1;hold=400,420,1000,420" timeout 180 "${cmd[@]}" >/dev/null 2>&1 || true
  [ -s "$OUT/${tool,,}-held.png" ] && echo "ok   $tool -> $OUT/${tool,,}-held.png" || echo "FAIL $tool: no screenshot"
done
