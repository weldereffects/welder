#!/usr/bin/env bash
# Node graph: Alt+Shift+A (auto-align) lays a messy comp out with a straight trunk, side branches in
# columns and Dots on the corners; the wiring stays what it was, doing it twice changes nothing, one
# undo takes it back, a selection leaves the rest alone, and backdrops, notes, collapsed backdrops and
# Precomps go with their nodes. welder_ui driven with STRATA_TEST_KEYS (src/ui/main.cpp).
#
#   tools/auto_align_test.sh [build dir]
#
# Needs a display or xvfb-run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
UI="$BUILD/welder_ui"
[ -x "$UI" ] || { echo "no $UI (build first)"; exit 1; }
WORK="$(mktemp -d -t welder-align-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/home"

python3 - "$WORK" <<'PY'
import json, sys
work = sys.argv[1]
def node(name, type, inputs, x, y, params=None, **ui):
    return {"name": name, "type": type, "inputs": inputs, "params": params or {}, "ui": {"x": x, "y": y, **ui}}
def save(name, nodes):
    json.dump({"strata": 1, "format": {"width": 640, "height": 360}, "frame_range": [1, 1], "fps": 24, "nodes": nodes},
              open(f"{work}/{name}.weld", "w"))
col = {"color": [0.2, 0.4, 0.6, 1]}
save("main", [
    node("Box", "Backdrop", [], 460, 260, {"label": "FG"}, w=300, h=260),
    node("Note", "StickyNote", [], 500, 340, {"label": "hold"}),
    node("Bg", "Constant", [], 300, 90, col), node("Fg", "Constant", [], 500, 300, col), node("FgG", "Grade", ["Fg"], 620, 420),
    node("G1", "Grade", ["Bg"], 40, 10), node("G2", "Grade", ["OldDot"], 700, 60), node("OldDot", "Dot", ["Bg"], 20, 400),
    node("Stray", "Dot", ["G2"], 333, 21), node("Named", "Dot", ["G1"], 90, 330, None, label="graded plate"),
    node("M1", "Merge", ["Named", "Stray"], 10, 200), node("M2", "Merge", ["M1", "FgG"], 210, 150),
    node("G3", "Grade", ["M2", "Mask"], 120, 480), node("Mask", "Radial", [], 0, 600), node("G4", "Grade", ["G3", "Mask"], 777, 700),
    node("Viewer1", "Viewer", ["G4"], 0, 0)])
save("boxes", [
    node("In", "Constant", [], 900, 500, col), node("PG", "Grade", ["In"], 200, 200), node("PB", "Blur", ["PG"], 200, 300),
    node("Pre", "Precomp", ["PB", "In"], 150, 150, {"label": "pre"}, w=220, h=240),
    node("After", "Grade", ["Pre"], 0, 0),
    node("CB", "Backdrop", [], 600, 50, {"label": "shut"}, w=300, h=200, collapsed=True, members=["H1", "H2"], full_w=300, full_h=200),
    node("H1", "Constant", [], 620, 80, col), node("H2", "Grade", ["H1"], 620, 160),
    node("M", "Merge", ["After", "H2"], 500, 20)])
save("inside", [
    node("Box", "Backdrop", [], 100, 100, {"label": "inside"}, w=360, h=420),
    node("Constant4", "Constant", [], 130, 160, col), node("Checkerboard3", "CheckerBoard", [], 330, 300), node("G1", "Grade", ["Constant4"], 240, 220),
    node("M1", "Merge", ["G1", "Checkerboard3"], 180, 300), node("Bl", "Blur", ["M1"], 330, 400), node("M2", "Merge", ["Bl", "G1"], 150, 460),
    node("Out", "Grade", ["M2"], 520, 560), node("Near", "Constant", [], 500, 150, col), node("Far", "Grade", ["Near"], 520, 330)])
save("fed", [
    node("Box", "Backdrop", [], 100, 60, {"label": "group"}, w=720, h=640),
    node("In", "Constant", [], 250, 110, col), node("PG", "Grade", ["In"], 200, 300), node("PM", "Merge", ["PG", "Ext"], 200, 400),
    node("Pre", "Precomp", ["PM", "In"], 150, 230, {"label": "pre"}, w=220, h=240), node("Ext", "Constant", [], 430, 300, col),
    node("Ro", "Radial", [], 640, 400), node("After", "Grade", ["Pre", "Ro"], 330, 560), node("M", "Merge", ["After", "Side"], 200, 630),
    node("Side", "CheckerBoard", [], 560, 300), node("Out", "Grade", ["M"], 800, 760)])
# the same with a backdrop that only just holds the Precomp's body: its tabs stick out
tight = json.load(open(f"{work}/fed.weld"))
tight["nodes"] = [n for n in tight["nodes"] if n["name"] not in ("Ro", "Side", "M", "Ext", "After")]
by = {n["name"]: n for n in tight["nodes"]}
by["Box"]["ui"].update(x=140, y=100, w=240, h=380)
by["PM"]["inputs"] = ["PG", None]
by["Out"]["inputs"] = ["Pre"]
json.dump(tight, open(f"{work}/tight.weld", "w"))
PY

run() {  # <comp> <keys> <saved as>: a copy of the comp after the keys and Ctrl+S
  cp "$WORK/$1.weld" "$WORK/$3.weld"
  local cmd=("$UI" "$WORK/$3.weld" --size 1600x1200 --screenshot "$WORK/shot.png")
  if [ -z "${DISPLAY:-}" ]; then cmd=(xvfb-run -a -s "-screen 0 1600x1300x24" "${cmd[@]}"); fi
  HOME="$WORK/home" STRATA_TEST_KEYS="gat=0,0;$2;key=ctrl+s" timeout 180 "${cmd[@]}" > "$WORK/$3.log" 2>&1 || true
}
run main "key=alt+shift+a" once
run main "key=alt+shift+a;key=alt+shift+a" twice
run main "key=alt+shift+a;key=ctrl+z" undone
run main "sel=Bg,G1,G2,M1,Named;key=alt+shift+a" part
run boxes "key=alt+shift+a" boxed
run inside "sel=Box,Constant4,Checkerboard3,G1,M1,Bl,M2;gat=250,60;key=alt+shift+a" inside1
run fed "gat=20,300;key=alt+shift+a" fed1
run fed "leftright=1;gat=20,300;key=alt+shift+a" across
run fed "leftright=1;gat=20,300;key=alt+shift+a;key=alt+shift+a" across2
run tight "gat=20,300;key=alt+shift+a" tight1
run tight "leftright=1;gat=20,300;key=alt+shift+a" tight2

python3 - "$WORK" <<'PY'
import json, sys
work, fail = sys.argv[1], 0
def ok(what, good):
    global fail
    print(("ok   " if good else "FAIL ") + what)
    fail |= not good
def load(n): return {x["name"]: x for x in json.load(open(f"{work}/{n}.weld"))["nodes"]}
def pos(c, n): return c[n]["ui"]["x"], c[n]["ui"]["y"]
def mid(c, n): return c[n]["ui"]["x"] + (6 if c[n]["type"] == "Dot" else 80 if c[n]["type"] == "Viewer" else 50)
def real(c, n):  # through Dots with nothing written on them
    while n and c[n]["type"] == "Dot" and not c[n]["ui"].get("label"): n = c[n]["inputs"][0]
    return n
def wiring(c): return {n: [real(c, i) for i in x.get("inputs", [])] for n, x in c.items() if x["type"] != "Dot" or x["ui"].get("label")}
def inside(c, b, n):
    (x, y), (p, q), u = pos(c, b), pos(c, n), c[b]["ui"]
    return x <= p and y <= q and p + 60 <= x + u["w"] and q + 20 <= y + u["h"]
was, a = load("main"), load("once")
ok("the wiring is what it was", wiring(a) == wiring(was))
ok("the trunk is one straight line", len({mid(a, n) for n in ["Bg", "G1", "Named", "M1", "M2", "G3", "G4", "Viewer1"]}) == 1)
ok("A branches on the left, masks on the right", pos(a, "G2")[0] < pos(a, "M1")[0] and pos(a, "FgG")[0] < pos(a, "M2")[0] < pos(a, "Mask")[0])
slant = [(n, i) for n, x in a.items() if x["type"] == "Dot" for i in [x["inputs"][0]]
         if mid(a, n) != mid(a, i) and not (a[i]["type"] == "Dot" and a[i]["ui"]["y"] == x["ui"]["y"])]
ok("Dots only turn square corners", not slant)
ok("the mask's pipe carries on down to the second Grade", real(a, a["G4"]["inputs"][1]) == "Mask" and mid(a, a["G4"]["inputs"][1]) == mid(a, "Mask"))
ok("the backdrop went with its nodes", all(inside(a, "Box", n) for n in ["Fg", "FgG"]) and not any(inside(a, "Box", n) for n in ["G2", "M1", "M2", "G1"]))
d = lambda c: (pos(c, "Note")[0] - pos(c, "Fg")[0], pos(c, "Note")[1] - pos(c, "Fg")[1])
ok("so did the note", d(a) == d(was) and inside(a, "Box", "Note"))
ok("aligning again changes nothing", load("twice") == a)
u = load("undone")
ok("one undo takes it all back", all(pos(u, n) == pos(was, n) and u[n].get("inputs") == was[n]["inputs"] for n in was) and len(u) == len(was))
p = load("part")
ok("a selection leaves the rest where it was", all(pos(p, n) == pos(was, n) for n in ["Fg", "FgG", "M2", "G3", "Mask", "G4"]) and wiring(p) == wiring(was))
ok("and is lined up itself", len({mid(p, n) for n in ["Bg", "G1", "Named", "M1"]}) == 1)
w, b = load("boxes"), load("boxed")
ok("boxes: the wiring is what it was", {n: i for n, i in wiring(b).items() if n in w} == wiring(w))
mv = lambda n: (pos(b, n)[0] - pos(w, n)[0], pos(b, n)[1] - pos(w, n)[1])
ok("a Precomp moves with what's on it", mv("Pre") == mv("PG") == mv("PB") and b["Pre"]["ui"]["w"] == 220)
ok("a collapsed backdrop too", mv("CB") == mv("H1") == mv("H2"))
ok("they line up with the trunk", mid(b, "In") == pos(b, "Pre")[0] + 110 == mid(b, "After") == mid(b, "M") and pos(b, "CB")[0] < pos(b, "M")[0])
w, i = load("inside"), load("inside1")
names = [n for n, x in i.items() if x["type"] not in ("Backdrop", "Viewer") and n not in ("Out", "Near", "Far")]
ok("a backdrop aligned with its nodes stays where it was", pos(i, "Box") == pos(w, "Box") and pos(i, "M1") != pos(w, "M1"))
ok("and holds them all, the corner Dots too", len(names) > 6 and all(inside(i, "Box", n) for n in names))
ok("and nothing that wasn't on it", not any(inside(i, "Box", n) for n in ("Out", "Near", "Far")))
w, f = load("fed"), load("fed1")
fed = lambda c, n: c[n]["inputs"][1]  # the Dot a side pipe comes from
ok("fed: the wiring is what it was", {n: i for n, i in wiring(f).items() if n in w} == wiring(w))
ok("what feeds a node inside a Precomp stands beside it, its pipe level",
   f[fed(f, "PM")]["type"] == "Dot" and mid(f, fed(f, "PM")) == mid(f, "Ext") < pos(f, "Pre")[0] and pos(f, "Pre")[1] < pos(f, "Ext")[1] < pos(f, "PM")[1]
   and 0 <= pos(f, fed(f, "PM"))[1] + 6 - pos(f, "PM")[1] <= 34)
a = load("across")
row = lambda n: a[n]["ui"]["y"] + (120 if n == "Pre" else 17 if n == "M" else 11)
ok("left to right: the wiring is what it was", {n: i for n, i in wiring(a).items() if n in w} == wiring(w))
ok("left to right: the main pipe is one level line", max(row(n) for n in ["In", "Pre", "After", "M", "Out", "Viewer1"]) - min(row(n) for n in ["In", "Pre", "After", "M", "Out", "Viewer1"]) <= 1)
along = [pos(a, n)[0] for n in ["In", "Pre", "After", "M", "Out", "Viewer1"]]
ok("and runs to the right", along == sorted(along) and len(set(along)) == 6)
ok("A comes from above, a mask from below", pos(a, "Side")[1] < pos(a, "M")[1] and pos(a, "Ro")[1] > pos(a, "After")[1])
ok("the backdrop holds them", all(inside(a, "Box", n) for n in ["In", "Pre", "After", "M", "Side", "Ro", "Ext"]) and not inside(a, "Box", "Out"))
ok("and again changes nothing", load("across2") == a)
for c, way in ((load("tight1"), "down"), (load("tight2"), "left to right")):
    (x, y), (p, q), u, v = pos(c, "Box"), pos(c, "Pre"), c["Box"]["ui"], c["Pre"]["ui"]
    ok(f"{way}: a backdrop keeps a Precomp whose tabs stick out of it",
       x <= p and y <= q and p + v["w"] <= x + u["w"] and q + v["h"] <= y + u["h"] and inside(c, "Box", "In") and not inside(c, "Box", "Out"))
sys.exit(fail)
PY
