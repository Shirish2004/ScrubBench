import argparse
import sys
import time

p = argparse.ArgumentParser(description="ScrubBench data collection in Isaac Sim (scripted oracle or keyboard teleop)")
p.add_argument("--task", default="H-01")
p.add_argument("--episodes", type=int, default=1, help="number of ACCEPTED episodes (scripted mode)")
p.add_argument("--until-success", action="store_true", help="keep drawing seeds until --episodes are accepted")
p.add_argument("--max-attempts", type=int, default=0, help="seed budget with --until-success (default 4 x episodes)")
p.add_argument("--difficulty", choices=["easy", "standard", "hard"], default="standard")
p.add_argument("--retries", type=int, default=2, help="re-runs of a rejected seed (slower moves) before giving up")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--mode", choices=["scripted", "teleop"], default="scripted")
p.add_argument("--gui", action="store_true")
p.add_argument("--live", action="store_true", help="enable the live python server on 127.0.0.1:8226")
p.add_argument("--realtime", action="store_true", help="pace control steps to wall-clock time")
p.add_argument("--no-record", action="store_true")
p.add_argument("--keep-failures", action="store_true", help="debugging: rejected attempts go to failures/, never raw/")
p.add_argument("--debug-frames", type=int, default=0, metavar="N", help="save a camera frame every N steps to build/debug/")
p.add_argument("--cameras", default="scene,wrist")
p.add_argument("--rebuild", action="store_true")
p.add_argument("--annotators", default="", help="extra ground truth per camera: depth,instance,bbox2d,skeleton")
p.add_argument("--dr", action="store_true", help="domain randomisation per episode (lights, camera jitter, tints)")
p.add_argument("--dr-strength", type=float, default=1.0)
p.add_argument("--hold-open", action="store_true", help="keep the window open after the last episode")
a, _ = p.parse_known_args()

from scrubbench.sim.app import launch

gui = a.gui or a.mode == "teleop"
app, isaac_version = launch(gui=gui, live=a.live or gui)

from scrubbench import __version__
from scrubbench.collector import Collector
from scrubbench.core import registry
from scrubbench.env import ScrubEnv
from scrubbench.log import log

task = registry.get(a.task)
if not task.runnable:
    log("fail", f"{task.id} is {task.status}, not ready: needs {', '.join(task.needs) or 'an oracle'}")
    app.close()
    sys.exit(2)

cams = tuple(c for c in a.cameras.split(",") if c)
anns = tuple(x for x in a.annotators.split(",") if x)
if anns == ("all",):
    from scrubbench.sim.annotations import KINDS

    anns = tuple(KINDS)
env = ScrubEnv(app, task, cameras=cams, rebuild=a.rebuild, annotators=anns)
if a.dr:
    env.world.enable_randomization({"strength": a.dr_strength})
versions = {"scrubbench": __version__, "isaac_sim": isaac_version, "layout": env.layout.name, "station": env.station}
hud = None
if gui:
    from isaacsim.core.utils.viewports import set_camera_view

    from scrubbench.sim.hud import Hud

    c = env.layout.cfg["cameras"]["overview"]
    set_camera_view(eye=c["pos"], target=c["target"], camera_prim_path="/OmniverseKit_Persp")
    hud = Hud()
teleop = None
if a.mode == "teleop":
    from scrubbench.teleop.keyboard import HELP, KeyboardTeleop

    teleop = KeyboardTeleop(hz=env.hz)
    log("info", HELP)
    if hud:
        hud.set(help=HELP)

col = Collector(env, mode=a.mode, cameras=cams, record=not a.no_record, keep_failures=a.keep_failures,
                versions=versions, hud=hud, teleop=teleop, realtime=a.realtime, difficulty=a.difficulty,
                debug_every=a.debug_frames)
try:
    if a.mode == "teleop":
        for i in range(a.episodes):
            col.run_episode(a.seed + i, i, a.episodes)
    else:
        budget = (a.max_attempts or 4 * a.episodes) if a.until_success else a.episodes
        accepted, seed = 0, a.seed
        while accepted < a.episodes and seed - a.seed < budget:
            r = col.run_until_accepted(seed, accepted, a.episodes, retries=a.retries)
            accepted += int(r["ok"])
            seed += 1
        log("done" if accepted >= a.episodes else "warn",
            f"{task.id}: {accepted}/{a.episodes} accepted from {seed - a.seed} seeds "
            f"({col.stats['ok']} accepted / {col.stats['ok'] + col.stats['fail']} simulated attempts)")
    if a.hold_open and gui:
        while app.is_running():
            app.update()
finally:
    if teleop:
        teleop.close()
    env.close()
    app.close()
