import argparse
import importlib
import json
import time
import traceback
from pathlib import Path

p = argparse.ArgumentParser(description="Keep Isaac Sim running and execute episode jobs with hot-reloaded task code")
p.add_argument("--gui", action="store_true")
p.add_argument("--cameras", default="scene,wrist,overview")
p.add_argument("--queue", default="", help="job queue name: several runners can work side by side")
a, _ = p.parse_known_args()

from scrubbench.sim.app import launch

app, isaac_version = launch(gui=a.gui, live=True)

from scrubbench import __version__, paths
from scrubbench.log import log

RELOAD = ["scrubbench.utils.se3", "scrubbench.embodiments.kinematics", "scrubbench.embodiments.spec",
          "scrubbench.embodiments.piper", "scrubbench.scenes.catalogue", "scrubbench.scenes.layout", "scrubbench.scenes.props",
          "scrubbench.humans.character", "scrubbench.humans.attire", "scrubbench.scenes.stage_builder", "scrubbench.sim.annotations", "scrubbench.sim.randomize", "scrubbench.embodiments.g1_arms", "scrubbench.metrics.telemetry",
          "scrubbench.data.language", "scrubbench.data.episode", "scrubbench.data.debug_frames",
          "scrubbench.sim.world", "scrubbench.oracles.grasps", "scrubbench.oracles.collision", "scrubbench.oracles.motion", "scrubbench.humans.receiver",
          "scrubbench.tasks.subtasks", "scrubbench.tasks.params", "scrubbench.tasks.predicates", "scrubbench.core.schema",
          "scrubbench.core.registry", "scrubbench.yield_stats",
          "scrubbench.env", "scrubbench.oracles.tasks", "scrubbench.oracles.mobile", "scrubbench.collector",
          "scrubbench.embodiments.humanoid", "scrubbench.sim.humanoid_world",
          "scrubbench.humanoid_env"]
jobs = paths.build_dir() / "dev" / ("jobs" if not a.queue else f"jobs_{a.queue}")
results = paths.build_dir() / "dev" / "results"
jobs.mkdir(parents=True, exist_ok=True)
results.mkdir(parents=True, exist_ok=True)
cams = tuple(c for c in a.cameras.split(",") if c)
world = None
station = None
log("done", f"dev runner ready; drop jobs into {jobs}")


def run(job):
    global world, station
    importlib.invalidate_caches()
    mods = {m: importlib.reload(importlib.import_module(m)) for m in RELOAD}
    task = mods["scrubbench.core.registry"].get(job["task"])
    if mods["scrubbench.embodiments.spec"].load(task.embodiments[0]).kind == "humanoid":
        return run_humanoid(job, task, mods)
    want = (task.layout or "theatre_piper", mods["scrubbench.env"].station_for(task))
    anns = tuple(job.get("annotators", ()))
    if anns == ("all",):
        anns = tuple(mods["scrubbench.sim.annotations"].KINDS)
    jc = tuple(job.get("cameras") or cams)
    if (world is None or want != station or job.get("rebuild") or anns != getattr(world, "_anns", ())
            or jc != getattr(world, "_cams", cams)):
        SimWorld = mods["scrubbench.sim.world"].SimWorld
        if world is not None:
            world.close()
        world = SimWorld(app, layout=want[0], cameras=jc, rebuild=job.get("rebuild", False), station=want[1],
                         annotators=anns)
        world._anns, world._cams = anns, jc
        station = want
    if getattr(world, "kind", "arm") != "arm":
        world.close()
        world = None
        return run(job)
    if job.get("dr"):
        world.enable_randomization(job["dr"])
    elif getattr(world, "randomizer", None) is not None:
        world.randomizer.restore()
        world.randomizer = None
    env = mods["scrubbench.env"].ScrubEnv(app, task, cameras=jc, world=world)
    col = mods["scrubbench.collector"].Collector(env, cameras=jc, record=job.get("record", True),
                                                 keep_failures=job.get("keep_failures", False),
                                                 realtime=job.get("realtime", False),
                                                 difficulty=job.get("difficulty", "standard"),
                                                 yield_stats=job.get("yield_stats", True),
                                                 debug_every=job.get("debug_every", 0),
                                                 versions={"scrubbench": __version__, "isaac_sim": isaac_version, "dev": True})
    out = []
    for i, seed in enumerate(job.get("seeds", [0])):
        r = col.run_until_accepted(seed, i, len(job.get("seeds", [0])), retries=int(job.get("retries", 0)))
        out.append({"seed": seed, "ok": r["ok"], "error": r["error"], "cause": r["cause"], "steps": r["steps"],
                    "path": str(r["path"]) if r["path"] else None, "wall_s": round(r["wall_s"], 1),
                    "retries_used": r.get("retries_used", 0),
                    "profile": r.get("profile"),
                    "checks": {k: bool(v) for k, v in r["outcome"]["checks"].items()},
                    "events": [list(map(str, e)) for e in r["events"]][-40:]})
    return out


def run_humanoid(job, task, mods):
    global world, station
    layout = task.layout or "theatre_g1"
    hc = tuple(job.get("cameras") or ("scene", "head"))
    anns = tuple(job.get("annotators", ()))
    if anns == ("all",):
        anns = tuple(mods["scrubbench.sim.annotations"].KINDS)
    key = ("humanoid", layout, hc, anns)
    if world is None or station != key or job.get("rebuild"):
        if world is not None:
            world.close()
        world = mods["scrubbench.sim.humanoid_world"].HumanoidWorld(app, layout=layout, rebuild=job.get("rebuild", False),
                                                                     cameras=hc, annotators=anns)
        world.kind = "humanoid"
        station = key
    HE = mods["scrubbench.humanoid_env"]
    env = HE.HumanoidEnv(world, task)
    out = []
    seeds = job.get("seeds", [0])
    for i, seed in enumerate(seeds):
        r = HE.run_episode(env, seed, record=job.get("record", True), realtime=job.get("realtime", False),
                           cameras=hc, versions={"scrubbench": __version__, "dev": True}, i=i, n=len(seeds))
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
            if job.get("cprofile"):                  # python profile of the whole job -> build/dev/profile.txt
                import cProfile
                import io
                import pstats

                pr = cProfile.Profile()
                pr.enable()
                eps = run(job)
                pr.disable()
                buf = io.StringIO()
                pstats.Stats(pr, stream=buf).sort_stats("cumulative").print_stats(45)
                (paths.build_dir() / "dev" / "profile.txt").write_text(buf.getvalue())
                res = {"job": job, "episodes": eps}
            else:
                res = {"job": job, "episodes": run(job)}
        except Exception as exc:
            res = {"job": job, "exception": repr(exc), "traceback": traceback.format_exc()}
            log("fail", f"job {f.stem}: {exc!r}")
        res["seconds"] = round(time.time() - t0, 1)
        (results / f.name).write_text(json.dumps(res, indent=1))
    time.sleep(0.05)
app.close()
