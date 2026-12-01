#!/usr/bin/env bash
# Node graph flow and wiring: left-to-right flow (inputs on the left edge), a pipe let go in empty
# space opening the node search and wiring the new node, click-click connecting, and Ctrl+right-click
# on a pipe disconnecting it. welder_ui driven with STRATA_TEST_KEYS (src/ui/main.cpp).
#
#   tools/pipe_wiring_test.sh [build dir]
#
# Needs a display or xvfb-run. SHOT_DIR=dir keeps each run's screenshot.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
UI="$BUILD/welder_ui"
[ -x "$UI" ] || { echo "no $UI (build first)"; exit 1; }

WORK="$(mktemp -d -t welder-pipewire-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/home"
cat > "$WORK/comp.weld" <<'JSON'
{
  "strata": 1,
  "format": {"width": 640, "height": 360},
  "frame_range": [1, 1],
  "fps": 24,
  "nodes": [
    {"name": "C", "type": "Constant", "params": {"color": [0.2, 0.4, 0.6, 1]}, "ui": {"x": 0, "y": 0}},
    {"name": "G", "type": "Grade", "inputs": ["C"], "params": {}, "ui": {"x": 0, "y": 150}},
    {"name": "H", "type": "Grade", "params": {}, "ui": {"x": 300, "y": 0}},
    {"name": "K", "type": "Grade", "params": {}, "ui": {"x": 600, "y": 200}}
  ]
}
JSON

run() {  # <keys> <shot name>: prints the KEYS lines
  local cmd=("$UI" "$WORK/comp.weld" --size 1600x1200 --screenshot "$WORK/shot.png")
  if [ -z "${DISPLAY:-}" ]; then cmd=(xvfb-run -a -s "-screen 0 1600x1300x24" "${cmd[@]}"); fi
  rm -f "$WORK/home/.config/welder/settings.json"
  HOME="$WORK/home" STRATA_TEST_KEYS="$1" timeout 180 "${cmd[@]}" 2>&1 | grep "^KEYS" || true
  [ -n "${SHOT_DIR:-}" ] && cp "$WORK/shot.png" "$SHOT_DIR/$2.png" 2>/dev/null || true
}

fail=0
ok() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; echo "$out" | sed 's/^/     /'; fail=1; fi; }

# Left to right: G's input on its left edge, half way down (G is 100 x 22 at 0,150)
out=$(run "ports=G;horizontal=1;ports=G;horizontal=0" flow)
ok "top to bottom: input along the top" 'echo "$out" | grep "ports G" | head -1 | grep -q ":T@50,150"'
ok "left to right: input on the left edge" 'echo "$out" | grep "ports G" | tail -1 | grep -q ":L@0,161"'

# A pipe dragged out of C's output and let go in empty space: the search, then the new node wired to C
out=$(run "gdrag=50,22,420,300;type=Invert;key=enter;pos=Invert1;inputs=Invert1" drop)
ok "the new node is made" 'echo "$out" | grep -q "pos Invert1 [-0-9]"'
ok "and takes its input from C" 'echo "$out" | grep "inputs Invert1" | grep -q "=C"'

# Click H's output (no drag), then K far below: K takes H
out=$(run "gclick=350,21;gclick=650,211;inputs=K" clicklink)
ok "click, click connects" 'echo "$out" | grep "inputs K" | grep -q "=H"'

# Ctrl+right-click on the C -> G pipe disconnects it
out=$(run "inputs=G;ctrl=1;grclick=50,90;ctrl=0;inputs=G" cut)
ok "Ctrl+right-click on a pipe disconnects it" '[ "$(echo "$out" | grep "inputs G" | tail -1)" = "KEYS inputs G:" ]'
exit $fail
