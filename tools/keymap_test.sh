#!/usr/bin/env bash
# Custom keyboard shortcuts (#151): a rebound node key, the Blender style preset (Space plays,
# M no longer makes a Merge, Shift+A opens the node search), recording a key in Help > Keyboard
# Shortcuts (Esc cancels without closing it), clashes, and Export / Import settings on another
# "machine" (a second empty home). welder_ui driven with STRATA_TEST_KEYS (src/ui/main.cpp).
#
#   tools/keymap_test.sh [build dir]        (SHOT_DIR=dir keeps the screenshots)
#
# Needs a display or xvfb-run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
UI="$BUILD/welder_ui"
[ -x "$UI" ] || { echo "no $UI (build first)"; exit 1; }

WORK="$(mktemp -d -t welder-keymap-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
cat > "$WORK/comp.weld" <<'JSON'
{"strata": 1, "format": {"width": 640, "height": 360}, "frame_range": [1, 50], "fps": 24,
 "nodes": [{"name": "Bg", "type": "Constant", "params": {"color": [0.2, 0.2, 0.2, 1]}, "ui": {"x": 0, "y": 0}}]}
JSON

run() {  # <home> <keys> <shot name>: prints the KEYS lines
  mkdir -p "$1"
  local cmd=("$UI" "$WORK/comp.weld" --size 1600x1200 --screenshot "$WORK/shot.png")
  if [ -z "${DISPLAY:-}" ]; then cmd=(xvfb-run -a -s "-screen 0 1600x1300x24" "${cmd[@]}"); fi
  HOME="$1" STRATA_TEST_KEYMAP=1 STRATA_TEST_KEYS="$2" timeout 180 "${cmd[@]}" 2>&1 | grep "^KEYS" || true
  [ -n "${SHOT_DIR:-}" ] && cp "$WORK/shot.png" "$SHOT_DIR/$3.png" 2>/dev/null || true
}

fail=0
ok() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; echo "$out" | sed 's/^/     /'; fail=1; fi; }

# B makes a Blur; rebound to X, B does nothing and X (and Shift+X: a new branch) make Blurs
out=$(run "$WORK/h1" "sel=Bg;gat=0,200;key=b;pos=Blur1;keyset=node.blur:X;key=b;pos=Bg;key=x;pos=Blur2;keymap=node.blur;keyset=graph.delete:X;keyconflicts=graph.delete" rebind)
ok "B makes a Blur by default" 'echo "$out" | grep -q "pos Blur1 0.0"'
ok "rebound: B does nothing" 'echo "$out" | grep "pos Bg" | grep -q " 3 nodes"'
ok "rebound: X makes the Blur" 'echo "$out" | grep -q "pos Blur2 0.0"'
ok "the new key is listed" 'echo "$out" | grep -q "keymap node.blur: '"'"'X'"'"'"'
ok "a clash is reported" 'echo "$out" | grep -q "conflicts graph.delete: X: insert Blur (Node Graph)"'
ok "only the change is saved" 'grep -q "\"node.blur\": \"X\"" "$WORK/h1/.config/welder/keymap.json"'

# Blender style: Space plays over the viewer (and stops), M makes no Merge, Shift+A opens the search
out=$(run "$WORK/h2" "keypreset=Blender style;at=500,300;key=space;io;key=space;io;sel=Bg;gat=0,200;key=m;pos=Bg;key=shift+a;pos=Bg;keypreset=Welder;keymap=playback.forward" blender)
ok "preset: Blender mouse and Z up" 'echo "$out" | grep -q "keypreset Blender style: nav blender up z"'
ok "Space plays" 'echo "$out" | grep "KEYS io" | sed -n 1p | grep -q "playing 1"'
ok "Space again stops" 'echo "$out" | grep "KEYS io" | sed -n 2p | grep -q "playing 0"'
ok "M makes no Merge" 'echo "$out" | grep "pos Bg" | sed -n 1p | grep -q " 2 nodes"'
ok "Shift+A opens the node search" 'echo "$out" | grep "selected" | sed -n 2p | grep -q "popup 1"'
ok "back to Welder: L only" 'echo "$out" | grep -q "keymap playback.forward: '"'"'L'"'"' preset '"'"'Welder'"'"'"'

# the editor (Preferences > Keyboard and mouse): click Ctrl+N's key and press Ctrl+Shift+N; + on Ctrl+O and press F2; Esc while recording
out=$(run "$WORK/h3" "showkeys;click=425,563;key=ctrl+shift+n;keymap=global.new;click=464,582;key=f2;keymap=global.open;click=425,601;key=esc;keymap=global.save;pos=Bg;exportsettings=$WORK/setup.json" editor)
ok "recorded Ctrl+Shift+N" 'echo "$out" | grep -q "keymap global.new: '"'"'Ctrl+Shift+N'"'"'"'
ok "added F2" 'echo "$out" | grep -q "keymap global.open: '"'"'Ctrl+O / F2'"'"'"'
ok "Esc cancels the recording" 'echo "$out" | grep -q "keymap global.save: '"'"'Ctrl+S'"'"'"'
ok "... and leaves the window open" 'echo "$out" | grep "selected" | grep -q "popup 1"'
ok "settings exported" 'echo "$out" | grep -q "exportsettings 1"'

# another machine: import the setup file
out=$(run "$WORK/h4" "keymap=global.new;importsettings=$WORK/setup.json;keymap=global.new;keymap=global.open" import)
ok "fresh: Ctrl+N" 'echo "$out" | grep "keymap global.new" | sed -n 1p | grep -q "'"'"'Ctrl+N'"'"'"'
ok "imported keys" 'echo "$out" | grep "keymap global.new" | sed -n 2p | grep -q "Ctrl+Shift+N" && echo "$out" | grep -q "Ctrl+O / F2"'

exit $fail
