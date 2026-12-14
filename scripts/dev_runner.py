import argparse
import importlib
import json
import time
import traceback
from pathlib import Path

p = argparse.ArgumentParser(description="Keep Isaac Sim running and execute episode jobs with hot-reloaded task code")
p.add_argument("--gui", action="store_true")
p.add_argument("--cameras", default="scene,wrist,overview")
a, _ = p.parse_known_args()

from scrubbench.sim.app import launch

app, isaac_version = launch(gui=a.gui, live=True)

from scrubbench import __version__, paths
from scrubbench.log import log

RELOAD = ["scrubbench.utils.se3", "scrubbench.oracles.grasps", "scrubbench.oracles.motion", "scrubbench.humans.receiver",
          "scrubbench.tasks.params", "scrubbench.tasks.predicates", "scrubbench.core.schema", "scrubbench.core.registry",
          "scrubbench.env", "scrubbench.oracles.tasks", "scrubbench.collector"]
jobs = paths.build_dir() / "dev" / "jobs"
results = paths.build_dir() / "dev" / "results"
jobs.mkdir(parents=True, exist_ok=True)
results.mkdir(parents=True, exist_ok=True)
cams = tuple(c for c in a.cameras.split(",") if c)
world = None
station = None
log("done", f"dev runner ready; drop jobs into {jobs}")


def run(job):
    global world, station
    mods = {m: importlib.reload(importlib.import_module(m)) for m in RELOAD}
    task = mods["scrubbench.core.registry"].get(job["task"])
    want = mods["scrubbench.env"].station_for(task)
    if world is None or want != station or job.get("rebuild"):
        from scrubbench.sim.world import SimWorld

        if world is not None:
            world.close()
        world = SimWorld(app, cameras=cams, rebuild=job.get("rebuild", False), station=want)
        station = want
    env = mods["scrubbench.env"].ScrubEnv(app, task, cameras=cams, world=world)
    col = mods["scrubbench.collector"].Collector(env, cameras=cams, record=job.get("record", True),
                                                 keep_failures=True, realtime=job.get("realtime", False),
                                                 versions={"scrubbench": __version__, "isaac_sim": isaac_version, "dev": True})
    out = []
    for i, seed in enumerate(job.get("seeds", [0])):
        r = col.run_episode(seed, i, len(job.get("seeds", [0])))
        out.append({"seed": seed, "ok": r["ok"], "error": r["error"], "steps": r["steps"], "path": str(r["path"]),
                    "checks": {k: bool(v) for k, v in r["outcome"]["checks"].items()}})
    return out


while app.is_running():
    app.update()
    for f in sorted(jobs.glob("*.json")):
        job = json.loads(f.read_text())
        f.unlink()
        t0 = time.time()
        try:
            res = {"job": job, "episodes": run(job)}
        except Exception as exc:
            res = {"job": job, "exception": repr(exc), "traceback": traceback.format_exc()}
            log("fail", f"job {f.stem}: {exc!r}")
        res["seconds"] = round(time.time() - t0, 1)
        (results / f.name).write_text(json.dumps(res, indent=1))
    time.sleep(0.05)
app.close()
