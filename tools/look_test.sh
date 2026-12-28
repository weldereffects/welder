#!/usr/bin/env bash
# Looks (Preferences > Colours, ui/Look.h): the Linux theme's look, a new Merge taking the selected
# node into A (feed A) or B, look values round-tripping through their JSON, and presets saved,
# loaded and deleted. (Feed A is App::newNodeOnA, a setting of its own; picking Linux turns it on.) welder_ui driven with STRATA_TEST_KEYS (src/ui/main.cpp).
#
#   tools/look_test.sh [build dir]
#
# Needs a display or xvfb-run. SHOT_DIR=dir keeps the screenshots.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
UI="$BUILD/welder_ui"
[ -x "$UI" ] || { echo "no $UI (build first)"; exit 1; }

WORK="$(mktemp -d -t welder-look-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/home"
cat > "$WORK/comp.weld" <<'JSON'
{"strata": 1, "format": {"width": 640, "height": 360}, "frame_range": [1, 1], "fps": 24,
 "nodes": [
  {"name": "Bg", "type": "Constant", "params": {"color": [0.2, 0.3, 0.4, 1]}, "ui": {"x": 0, "y": 0}},
  {"name": "G", "type": "Grade", "inputs": ["Bg"], "params": {}, "ui": {"x": 0, "y": 120}},
  {"name": "W", "type": "Write", "inputs": ["G"], "params": {}, "ui": {"x": 0, "y": 360}}
 ]}
JSON

run() {  # <keys> <shot name> [theme]: prints the KEYS lines
  local cmd=("$UI" "$WORK/comp.weld" --size 1600x1000 --screenshot "$WORK/shot.png")
  if [ -z "${DISPLAY:-}" ]; then cmd=(xvfb-run -a -s "-screen 0 1600x1100x24" "${cmd[@]}"); fi
  HOME="$WORK/home" STRATA_PREVIEW_THEME="${3:-}" STRATA_TEST_KEYS="$1" timeout 180 "${cmd[@]}" 2>&1 | grep "^KEYS" || true
  [ -n "${SHOT_DIR:-}" ] && cp "$WORK/shot.png" "$SHOT_DIR/$2.png" 2>/dev/null || true
}

fail=0
ok() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; echo "$out" | sed 's/^/     /'; fail=1; fi; }

out=$(run "sel=G;add=Merge;inputs=Merge1;lookprint" default)
ok "default look: the selected node goes into B" 'echo "$out" | grep -q "inputs Merge1: B=G"'
ok "default look is Graphite's: rounded strip tiles, tinted pipes" \
   'echo "$out" | grep "look " | grep -q "\"base\":\"graphite\"" && echo "$out" | grep "look " | grep -q "\"tint_pipes\":true"'

out=$(run "look=linux;sel=G;add=Merge;inputs=Merge1;float=Merge1;lookprint" linux)
ok "Linux: the selected node goes into A" 'echo "$out" | grep -q "inputs Merge1: B=- A=G"'
ok "Linux look: solid square tiles, black pipes, compact, buttons right" \
   'l=$(echo "$out" | grep "look "); for k in "\"tiles\":\"solid\"" "\"shape\":\"square\"" "\"pipe\":0" "\"compact\":true" "\"buttons_right\":true" "\"Write\":\"#D9C24A\""; do echo "$l" | grep -q "$k" || exit 1; done'

out=$(run 'look=linux;lookjson={"shape":"pill","brightness":0.31,"node_colors":{"Merge":"#112233","Shuffle":"#445566"}};lookprint;lookpreset=save:Mine test;look=graphite;lookprint;lookpreset=load:Mine test;lookprint;lookpreset=delete:Mine test;lookpreset=load:Mine test' presets)
ok "changed values stick" 'echo "$out" | grep "look " | sed -n 1p | grep -q "\"shape\":\"pill\"" && echo "$out" | grep "look " | sed -n 1p | grep -q "\"Shuffle\":\"#445566\""'
ok "a preset saves" 'echo "$out" | grep -q "lookpreset save Mine test 1"'
ok "switching theme resets the look" 'echo "$out" | grep "look " | sed -n 2p | grep -q "\"shape\":\"rounded\""'
ok "the preset loads back exactly" '[ "$(echo "$out" | grep "look " | sed -n 1p)" = "$(echo "$out" | grep "look " | sed -n 3p)" ]'
ok "deleted, it's gone" 'echo "$out" | grep -q "lookpreset load Mine test 0"'

# the new tile styles round-trip, and every Preferences page draws (the left-hand list, 0-12)
out=$(run 'lookjson={"tiles":"outline"};lookprint;lookjson={"tiles":"underline"};lookprint' tiles)
ok "outline and underline tiles stick" \
   'echo "$out" | grep "look " | sed -n 1p | grep -q "\"tiles\":\"outline\"" && echo "$out" | grep "look " | sed -n 2p | grep -q "\"tiles\":\"underline\""'
ok "the two-row viewer toolbar is every theme's default" 'echo "$out" | grep "look " | sed -n 1p | grep -q "\"viewer_rows\":true"'
pages_ok=1
for pg in 0 1 2 3 5 6 7 8 9 10 11 12; do
  run "prefs=$pg" "prefs$pg" >/dev/null
  [ -s "$WORK/shot.png" ] || pages_ok=0
  rm -f "$WORK/shot.png"
done
ok "every Preferences page draws" '[ $pages_ok = 1 ]'

# no two widgets on a Preferences page share a label (ImGui: "conflicting ID")
dups=$(python3 - "$ROOT/src/ui/Shell.cpp" <<'PY'
import re, sys, collections
s = open(sys.argv[1]).read()
a, b = s.index("static void drawLookPrefs("), s.index("static void drawPreferences(")
c = s.index("render dialog", b)
pat = r'(?:RadioButton|radioB|radioS|Button|SmallButton|checkbox|Checkbox|InputText\w*|SliderFloat|BeginCombo|beginCombo\w*|colorEdit|InvisibleButton|ArrowButton|InputInt)\(\s*"([^"]*)"'
pages = collections.defaultdict(str, {"colours": s[a:b]})
parts = re.split(r"    if \(page == (\d+)\) \{", s[b:c])
for i in range(1, len(parts), 2): pages[parts[i]] += parts[i + 1]
for k, v in pages.items():
    for lab, n in collections.Counter(re.findall(pat, v)).items():
        if n > 1: print(k, lab)
PY
)
out="$dups"
ok "no duplicate widget labels on a Preferences page" '[ -z "$dups" ]'

# every built-in theme: picked, its look is its own (the extra themes are looks over a palette)
themes_ok=1
for t in linux-dark studio-light slate mono outline harbor pewter retro-desktop soft-glass hacker workstation; do
  o=$(run "look=$t;lookprint" "theme-$t" "$t")
  echo "$o" | grep "look " | grep -q "\"base\":\"$t\"" || { themes_ok=0; echo "     $t: $o"; }
done
out=$(run "look=hacker;lookprint;look=retro-desktop;lookprint;look=pewter;lookprint" extras hacker)
ok "every built-in theme loads as itself" '[ $themes_ok = 1 ]'
ok "Hacker: the pixel font; Retro Desktop: raised frames; Pewter: curved pipes" \
   'echo "$out" | grep "look " | sed -n 1p | grep -q "\"font\":\"pixel\"" && echo "$out" | grep "look " | sed -n 2p | grep -q "\"raised\":true" && echo "$out" | grep "look " | sed -n 3p | grep -q "\"curved_pipes\":true"'

exit $fail
