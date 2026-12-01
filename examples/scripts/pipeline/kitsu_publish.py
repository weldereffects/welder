"""Publish to Kitsu: render the Writes and post the result on the shot's task as a new revision.

Needs the gazu library (pip install gazu) and these environment variables:
  KITSU_HOST      e.g. https://kitsu.mystudio.com/api
  KITSU_USER      login email
  KITSU_PASSWORD  password (or use KITSU_TOKEN with an access token instead)
  KITSU_PROJECT   project name
  KITSU_TASK      task type name (default: Compositing)
The shot comes from the comp's name (<sequence>_<shot>_..._v###) or WELDER_SEQUENCE / WELDER_SHOT.
A movie output is uploaded as the revision's preview; image sequences are referenced by path.
"""
import os

import welder
from _pipeline_common import env, need, render_and_collect, shot_context

gazu = need("gazu", "gazu")

gazu.set_host(env("KITSU_HOST"))
if os.environ.get("KITSU_TOKEN"):
    gazu.set_token(os.environ["KITSU_TOKEN"])
else:
    gazu.log_in(env("KITSU_USER"), env("KITSU_PASSWORD"))

ctx = shot_context()
if not ctx["shot"]:
    welder.message("Kitsu: can't tell the shot from the comp's name; set WELDER_SHOT")
    raise SystemExit(1)
project = gazu.project.get_project_by_name(env("KITSU_PROJECT"))
sequence = gazu.shot.get_sequence_by_name(project, ctx["sequence"]) if ctx["sequence"] else None
shot = gazu.shot.get_shot_by_name(sequence, ctx["shot"]) if sequence else None
if not shot:
    welder.message("Kitsu: no shot %s/%s in %s" % (ctx["sequence"], ctx["shot"], project["name"]))
    raise SystemExit(1)
task_type = gazu.task.get_task_type_by_name(os.environ.get("KITSU_TASK", "Compositing"))
task = gazu.task.get_task_by_entity(shot, task_type)
status = gazu.task.get_task_status_by_short_name("wfa")  # waiting for approval

for write, files in render_and_collect():
    lines = ["%s from Welder (%s)" % (write, ctx["comp"])] + ["%s  %d-%d" % (f["pattern"], f["first"], f["last"]) for f in files]
    comment = gazu.task.add_comment(task, status, "\n".join(lines))
    for f in files:
        if f["movie"] and os.path.exists(f["pattern"]):
            gazu.task.add_preview(task, comment, f["pattern"])
    welder.message("Kitsu: published %s on %s %s" % (write, ctx["sequence"], ctx["shot"]))
