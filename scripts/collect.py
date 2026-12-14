import argparse
import sys
import time

p = argparse.ArgumentParser(description="ScrubBench data collection in Isaac Sim (scripted oracle or keyboard teleop)")
p.add_argument("--task", default="H-01")
p.add_argument("--episodes", type=int, default=1)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--mode", choices=["scripted", "teleop"], default="scripted")
p.add_argument("--gui", action="store_true")
p.add_argument("--live", action="store_true", help="enable the live python server on 127.0.0.1:8226")
p.add_argument("--realtime", action="store_true", help="pace control steps to wall-clock time")
p.add_argument("--no-record", action="store_true")
p.add_argument("--keep-failures", action="store_true")
p.add_argument("--cameras", default="scene,wrist")
p.add_argument("--rebuild", action="store_true")
p.add_argument("--hold-open", action="store_true", help="keep the window open after the last episode")
a, _ = p.parse_known_args()

from scrubbench.sim.app import launch

gui = a.gui or a.mode == "teleop"
app, isaac_version = launch(gui=gui, live=a.live or gui)

import numpy as np

from scrubbench import __version__
from scrubbench.core import registry
from scrubbench.data.episode import EpisodeRecorder, next_index
from scrubbench.embodiments.piper import HOME
from scrubbench.env import ScrubEnv
from scrubbench.log import log
from scrubbench.oracles.motion import PlanError
from scrubbench.oracles.tasks import make_oracle
from scrubbench.utils.se3 import mat_to_quat_wxyz, rot6d

task = registry.get(a.task)
if task.status != "ready":
    log("fail", f"{task.id} is planned, not ready: needs {', '.join(task.needs) or 'an oracle'}")
    app.close()
    sys.exit(2)

cams = tuple(c for c in a.cameras.split(",") if c)
env = ScrubEnv(app, task, cameras=cams, rebuild=a.rebuild)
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

PHASES = {0: "start", 1: "reach + grasp", 2: "lift", 3: "approach receiver", 4: "present, wait for closure",
          5: "release + retreat", 6: "take from hand", 7: "return to slot", 8: "place", 9: "drop tip-down"}
stats = {"ok": 0, "fail": 0}


def frame_from(obs, q_cmd, opening, env):
    ee_cmd = env.world.base_inv @ env.world.base_T @ env.world.kin.fk(q_cmd)
    priv = env.privileged()
    return {
        "observation.state": obs["state"],
        "observation.ee_pose": obs["ee_pose"],
        "action": np.concatenate([q_cmd, [opening]]).astype(np.float32),
        "action.ee": np.concatenate([ee_cmd[:3, 3], rot6d(ee_cmd[:3, :3]), [opening]]).astype(np.float32),
        "privileged.instrument_poses": priv["instrument_poses"],
        "privileged.receiver_pose": priv["receiver_pose"],
        "privileged.receiver_closure": priv["receiver_closure"],
        "privileged.robot_holding": np.int16(priv["robot_holding"]),
        "subtask": np.int16(env.subtask),
        "intervention": np.int8(env.intervention),
        "timestamp": np.float32(env.t / env.hz),
        "instruction_id": np.int16(0),
    }


def run_episode(i):
    seed = a.seed + i
    obs = env.reset(seed)
    idx = next_index(task.slug, a.mode)
    rec = None if a.no_record else EpisodeRecorder(task, a.mode, seed, idx, env.hz, cams, env.instruction,
                                                    extra={"params": {k: v for k, v in env.params.items() if k != "receiver_motion"},
                                                           "robot": "agilex_piper", "control": "joint_position",
                                                           "state_names": [f"joint{j}" for j in range(1, 7)] + ["gripper_opening"],
                                                           "instrument_order": env.world.names})
    instructions = [env.instruction]
    log("start", f"{task.id} ep {i} seed {seed}: \"{env.instruction}\"")
    gen = make_oracle(env) if a.mode == "scripted" else None
    if teleop:
        teleop.opening = 1.0
        T_cmd = env.world.base_inv @ env.world.tcp_T()
        q_cmd = env.world.q_arm()
    error = None
    t_wall = time.time()
    while True:
        if a.mode == "scripted":
            try:
                q, opening = next(gen)
            except StopIteration:
                break
            except PlanError as exc:
                error = str(exc)
                log("warn", f"plan error: {exc}")
                break
        else:
            if teleop.pop("discard"):
                error = "discarded by operator"
                break
            if teleop.pop("finish"):
                break
            if teleop.pop("home"):
                T_cmd = env.world.kin.fk(HOME)
            T_new = teleop.apply(T_cmd)
            qn, ok = env.world.kin.ik(T_new, q_cmd)
            if ok:
                T_cmd, q_cmd = T_new, qn
            q, opening = q_cmd, teleop.opening
            env.intervention = True
        if env.instruction != instructions[-1]:
            instructions.append(env.instruction)
        if rec is not None:
            f = frame_from(obs, np.asarray(q, float), float(opening), env)
            f["instruction_id"] = np.int16(len(instructions) - 1)
            rec.add(f, obs["images"])
        obs, timeout = env.step(q, opening)
        if hud and env.t % 2 == 0:
            hud.set(task=f"{task.id} {task.name} ({task.level})  mode: {a.mode}",
                    instruction=f"\"{env.instruction}\"", phase=f"phase: {PHASES.get(env.subtask, env.subtask)}  "
                    f"receiver: {env.receiver.state}  step {env.t}",
                    episode=f"episode {i + 1}/{a.episodes}  seed {seed}",
                    stats=f"success {stats['ok']}  fail {stats['fail']}",
                    help=HELP if teleop else "")
        if a.realtime:
            dt = env.t / env.hz - (time.time() - t_wall)
            if dt > 0:
                time.sleep(dt)
        if timeout:
            error = "timeout"
            break
    for _ in range(15):
        q_hold, o_hold = env.world.q_arm(), env.world.gripper_opening()
        obs, _ = env.step(q_hold if a.mode == "teleop" else (q if error is None else q_hold), o_hold if a.mode == "teleop" else opening)
    ok, outcome = env.evaluate()
    ok = ok and error is None
    stats["ok" if ok else "fail"] += 1
    metrics = {k: v for k, v in outcome.items() if k != "checks"}
    log("done" if ok else "fail", f"{task.id} ep {i}: {'success' if ok else 'failure'} {outcome['checks']} "
        f"{'' if error is None else error} ({env.t} steps)")
    if rec is not None:
        if ok or a.keep_failures:
            rec.extra["instructions"] = instructions
            rec.extra["error"] = error
            path = rec.save(ok, metrics, env.events, versions)
            log("done", f"saved {path}")
        else:
            rec.discard()
    return ok


try:
    for i in range(a.episodes):
        run_episode(i)
    log("done", f"{task.id}: {stats['ok']}/{a.episodes} successful episodes")
    if a.hold_open and gui:
        while app.is_running():
            app.update()
finally:
    if teleop:
        teleop.close()
    env.close()
    app.close()
