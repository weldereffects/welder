"""Publish to Flow Production Tracking (ShotGrid): render the Writes and create a Version on the shot.

Needs shotgun_api3 (pip install git+https://github.com/shotgunsoftware/python-api.git) and:
  FLOW_SITE         e.g. https://mystudio.shotgrid.autodesk.com
  FLOW_SCRIPT_NAME  an API script's name
  FLOW_SCRIPT_KEY   its key
  FLOW_PROJECT      project name
The shot comes from the comp's name (<sequence>_<shot>_..._v###) or WELDER_SEQUENCE / WELDER_SHOT.
A movie output is uploaded to the Version for review; a sequence goes in its path_to_frames.
"""
import os

import welder
from _pipeline_common import env, need, render_and_collect, shot_context

shotgun_api3 = need("shotgun_api3", "shotgun_api3")
sg = shotgun_api3.Shotgun(env("FLOW_SITE"), script_name=env("FLOW_SCRIPT_NAME"), api_key=env("FLOW_SCRIPT_KEY"))

ctx = shot_context()
project = sg.find_one("Project", [["name", "is", env("FLOW_PROJECT")]])
shot = sg.find_one("Shot", [["project", "is", project], ["code", "is", ctx["shot"]]]) if project else None
if not shot:
    welder.message("Flow: no shot %s in the project" % ctx["shot"])
    raise SystemExit(1)

for write, files in render_and_collect():
    code = "%s_%s" % (ctx["comp"], write)
    data = {"project": project, "entity": shot, "code": code, "description": "%s from Welder" % write}
    seqs = [f for f in files if not f["movie"]]
    movies = [f for f in files if f["movie"] and os.path.exists(f["pattern"])]
    if seqs:
        data["sg_path_to_frames"] = seqs[0]["pattern"]
        data["sg_first_frame"], data["sg_last_frame"] = seqs[0]["first"], seqs[0]["last"]
    if movies:
        data["sg_path_to_movie"] = movies[0]["pattern"]
    version = sg.create("Version", data)
    for m in movies:
        sg.upload("Version", version["id"], m["pattern"], field_name="sg_uploaded_movie")
    welder.message("Flow: published %s as %s" % (write, code))
