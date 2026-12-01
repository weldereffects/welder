"""Shared helpers for the production-tracker add-ons (kitsu_publish, ftrack_publish, flow_publish).

Not a menu item itself (the leading underscore keeps it out of the Scripts menu).
"""
import os
import re
import sys

import welder

# <sequence>_<shot>_..._v###: the comp's file name says which shot it is, unless the pipeline sets
# WELDER_SEQUENCE / WELDER_SHOT (the same variables ${sequence} / ${shot} read in paths).
NAME_RE = re.compile(r"^(?P<seq>[A-Za-z0-9]+)_(?P<shot>[A-Za-z0-9]+)")
VERSION_RE = re.compile(r"[vV](\d+)")


def shot_context():
    """{'sequence', 'shot', 'version', 'comp'} for the open comp."""
    comp = welder.comp()
    path = comp.path or ""
    stem = os.path.splitext(os.path.basename(path))[0]
    ctx = {"comp": stem, "sequence": None, "shot": None, "version": None}
    m = NAME_RE.match(stem)
    if m:
        ctx["sequence"], ctx["shot"] = m.group("seq"), m.group("shot")
    v = VERSION_RE.findall(stem)
    if v:
        ctx["version"] = int(v[-1])
    ctx["sequence"] = os.environ.get("WELDER_SEQUENCE", ctx["sequence"])
    ctx["shot"] = os.environ.get("WELDER_SHOT", ctx["shot"])
    return ctx


def writes_to_publish():
    """The selected Write nodes, else every Write in the comp."""
    comp = welder.comp()
    sel = [n for n in welder.selected() if n.type == "Write"] if welder.connected() else []
    return sel or list(comp.nodes(type="Write"))


def output_files(write, first, last):
    """The files a Write made for frames first..last (its main file and its 'also write')."""
    comp_dir = os.path.dirname(welder.comp().path or "")
    out = []
    for knob in ("file", "also_write"):
        try:
            pattern = write[knob].value
        except Exception:
            continue
        if not pattern:
            continue
        if not os.path.isabs(pattern):
            pattern = os.path.join(comp_dir, pattern)
        if "#" in pattern or "%" in pattern:
            out.append({"pattern": pattern, "first": first, "last": last, "movie": False})
        else:
            out.append({"pattern": pattern, "first": first, "last": last,
                        "movie": os.path.splitext(pattern)[1].lower() in (".mov", ".mp4", ".mxf", ".mkv", ".avi")})
    return out


def need(module, pip_name):
    """Import a tracker's Python library, or say how to get it."""
    try:
        return __import__(module)
    except ImportError:
        welder.message("%s is not installed for this Python: pip install %s" % (module, pip_name))
        sys.exit(1)


def env(name):
    v = os.environ.get(name)
    if not v:
        welder.message("set %s first (see the comment at the top of this script)" % name)
        sys.exit(1)
    return v


def render_and_collect():
    """Renders the Writes to publish over the comp's range; returns [(write name, files)]."""
    comp = welder.comp()
    writes = writes_to_publish()
    if not writes:
        welder.message("no Write node to publish")
        sys.exit(1)
    first, last = comp.first_frame, comp.last_frame
    comp.render(writes=[w.name for w in writes], frames="%d-%d" % (first, last))
    return [(w.name, output_files(w, first, last)) for w in writes]
