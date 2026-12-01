# Production tracker add-ons

Python scripts that render the comp's Write nodes and publish the result to a tracker:

| Script | Tracker | Library |
|---|---|---|
| `kitsu_publish.py` | Kitsu | `pip install gazu` |
| `ftrack_publish.py` | ftrack | `pip install ftrack-python-api` |
| `flow_publish.py` | Flow Production Tracking (ShotGrid) | `shotgun_api3` |

To use them, copy this folder into Welder's scripts folder (Scripts > Open Scripts Folder), or
add it to `WELDER_SCRIPT_PATH`. They show up in the Scripts menu. The comment at the top of each
script lists the environment variables it needs (server, login, project).

The shot comes from the comp's file name (`<sequence>_<shot>_..._v###`), or from `WELDER_SEQUENCE`
and `WELDER_SHOT`. Those are the same variables that `${sequence}` and `${shot}` read in file
paths (Project panel > context variables). Selected Write nodes are published, or every Write in
the comp when none is selected, including each Write's "also write" output.

These scripts are starting points, so adapt the task, status and asset names to how your studio
sets the tracker up.
