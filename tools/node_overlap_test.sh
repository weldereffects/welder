#!/usr/bin/env bash
# Node graph: a node lying over another moves when dragged by its body, even where the node underneath
# has its output edge (#210: the drag started a pipe from the hidden node instead).
#
#   tools/node_overlap_test.sh [build dir]
#
# Needs a display or xvfb-run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
UI="$BUILD/welder_ui"
[ -x "$UI" ] || { echo "no $UI (build first)"; exit 1; }
WORK="$(mktemp -d -t welder-overlap-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/home"
cat > "$WORK/comp.weld" <<'JSON'
{"strata": 1, "format": {"width": 640, "height": 360}, "frame_range": [1, 1], "fps": 24,
 "nodes": [
  {"name": "A", "type": "Grade", "params": {}, "ui": {"x": 0, "y": 0}},
  {"name": "B", "type": "Grade", "params": {}, "ui": {"x": 0, "y": 14}},
  {"name": "Far", "type": "Grade", "params": {}, "ui": {"x": 400, "y": 300}}
 ]}
JSON
cmd=("$UI" "$WORK/comp.weld" --size 1600x1200 --screenshot "$WORK/shot.png")
if [ -z "${DISPLAY:-}" ]; then cmd=(xvfb-run -a -s "-screen 0 1600x1300x24" "${cmd[@]}"); fi
out=$(HOME="$WORK/home" STRATA_TEST_KEYS="gdrag=50,26,250,200;pos=A;pos=B;inputs=B" timeout 180 "${cmd[@]}" 2>&1 | grep "^KEYS" || true)
fail=0
if echo "$out" | grep -q "pos B 200"; then echo "ok   the top node moved"; else echo "FAIL the top node didn't move"; fail=1; fi
if echo "$out" | grep -q "pos A 0.000000,0.000000"; then echo "ok   the node underneath stayed"; else echo "FAIL the node underneath moved"; fail=1; fi
if echo "$out" | grep "inputs B" | grep -q "=A"; then echo "FAIL a pipe was made"; fail=1; else echo "ok   no pipe"; fi
exit $fail
