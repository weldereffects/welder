"""Publish to ftrack: render the Writes and add an asset version with their files on the shot.

Needs the ftrack_api library (pip install ftrack-python-api) and these environment variables:
  FTRACK_SERVER, FTRACK_API_USER, FTRACK_API_KEY   (the usual ftrack ones)
  FTRACK_PROJECT   project name (code)
  FTRACK_ASSET     asset name (default: comp)
The shot comes from the comp's name (<sequence>_<shot>_..._v###) or WELDER_SEQUENCE / WELDER_SHOT.
Movies get a reviewable component (encode_media); sequences are added as file components by path.
"""
import os

import welder
from _pipeline_common import env, need, render_and_collect, shot_context

ftrack_api = need("ftrack_api", "ftrack-python-api")
for v in ("FTRACK_SERVER", "FTRACK_API_USER", "FTRACK_API_KEY"):
    env(v)
session = ftrack_api.Session()

ctx = shot_context()
project = session.query('Project where name is "%s"' % env("FTRACK_PROJECT")).first()
shot = session.query('Shot where name is "%s" and parent.name is "%s" and project.id is "%s"'
                     % (ctx["shot"], ctx["sequence"], project["id"])).first() if project else None
if not shot:
    welder.message("ftrack: no shot %s/%s" % (ctx["sequence"], ctx["shot"]))
    raise SystemExit(1)
asset_name = os.environ.get("FTRACK_ASSET", "comp")
asset_type = session.query('AssetType where short is "comp"').first() or session.query("AssetType").first()
asset = session.query('Asset where name is "%s" and parent.id is "%s"' % (asset_name, shot["id"])).first()
if not asset:
    asset = session.create("Asset", {"name": asset_name, "type": asset_type, "parent": shot})
task = session.query('Task where parent.id is "%s" and type.name is "Compositing"' % shot["id"]).first()

for write, files in render_and_collect():
    version = session.create("AssetVersion", {"asset": asset, "task": task, "comment": "%s from Welder (%s)" % (write, ctx["comp"])})
    session.commit()
    location = session.pick_location()
    for f in files:
        if f["movie"]:
            if os.path.exists(f["pattern"]):
                version.encode_media(f["pattern"])
        else:
            seq = "%s [%d-%d]" % (f["pattern"].replace("####", "%04d"), f["first"], f["last"])
            version.create_component(seq, {"name": os.path.basename(f["pattern"]).split(".")[0]}, location=location)
    session.commit()
    welder.message("ftrack: published %s as version %s" % (write, version["version"]))
