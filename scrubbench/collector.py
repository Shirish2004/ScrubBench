import time

import numpy as np

from scrubbench.data.episode import EpisodeRecorder, next_index
from scrubbench.log import log
from scrubbench.oracles.motion import PlanError
from scrubbench.oracles.tasks import make_oracle
from scrubbench.utils.se3 import rot6d

PHASES = {0: "start", 1: "reach + grasp", 2: "lift", 3: "approach receiver", 4: "present, wait for closure",
          5: "release + retreat", 6: "take from hand", 7: "return to slot", 8: "place", 9: "drop tip-down"}


def frame_from(obs, q_cmd, opening, env, instruction_id):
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
        "privileged.human_palm": priv["human_palm"],
        "privileged.human_wrist": priv.get("human_wrist", np.full(3, np.nan, np.float32)),
        "privileged.robot_tcp": priv["robot_tcp"],
        "privileged.people": priv.get("people", np.zeros((0, 3), np.float32)),
        "subtask": np.int16(env.subtask),
        "intervention": np.int8(env.intervention),
        "timestamp": np.float32(env.t / env.hz),
        "instruction_id": np.int16(instruction_id),
    }


class Collector:
    def __init__(self, env, mode="scripted", cameras=("scene", "wrist"), record=True, keep_failures=False,
                 versions=None, hud=None, teleop=None, realtime=False, settle_steps=15):
        self.env, self.mode, self.cams = env, mode, tuple(cameras)
        self.record, self.keep_failures = record, keep_failures
        self.versions = versions or {}
        self.hud, self.teleop, self.realtime = hud, teleop, realtime
        self.settle_steps = settle_steps
        self.stats = {"ok": 0, "fail": 0}

    def _recorder(self, seed):
        env, task = self.env, self.env.task
        extra = {"params": {k: v for k, v in env.params.items() if k != "receiver_motion"},
                 "robot": env.world.emb.robot_type or env.world.emb.name, "embodiment": env.world.emb.name,
                 "control": env.world.emb.control.get("type", "joint_position"),
                 "state_names": env.world.emb.state_names,
                 "instrument_order": env.world.names}
        from scrubbench.data import language

        extra["cameras"] = language.camera_calibration(env.layout.cfg, self.cams)
        if getattr(env, "domain_randomization", None):
            extra["domain_randomization"] = env.domain_randomization

        extra.update(task_description=language.task_description(task, env.params),
                     plan=language.plan(task, env.params),
                     scene_description=language.scene_description(env.layout, env.world.emb.display_name
                                                                  if hasattr(env.world.emb, "display_name")
                                                                  else env.world.emb.name, env.world.names, env.params))
        return EpisodeRecorder(task, self.mode, seed, next_index(task.slug, self.mode), env.hz, self.cams,
                               env.instruction, extra=extra)

    def _teleop_command(self, state):
        tp, kin = self.teleop, self.env.world.kin
        if tp.pop("discard"):
            return None, "discarded by operator"
        if tp.pop("finish"):
            return None, "finished"
        if tp.pop("home"):
            state["T"] = kin.fk(self.env.world.home)
        T_new = tp.apply(state["T"])
        qn, ok = kin.ik(T_new, state["q"])
        if ok:
            state["T"], state["q"] = T_new, qn
        self.env.intervention = True
        return (state["q"], tp.opening), None

    def _hud(self, i, n, seed):
        env, task = self.env, self.env.task
        self.hud.set(task=f"{task.id} {task.name} ({task.level})  mode: {self.mode}",
                     instruction=f"\"{env.instruction}\"",
                     phase=f"phase: {PHASES.get(env.subtask, env.subtask)}  receiver: {env.receiver.state}  step {env.t}",
                     episode=f"episode {i + 1}/{n}  seed {seed}",
                     stats=f"success {self.stats['ok']}  fail {self.stats['fail']}")

    def run_episode(self, seed, i=0, n=1):
        env, task = self.env, self.env.task
        obs = env.reset(seed)
        rec = self._recorder(seed) if self.record else None
        instructions = [env.instruction]
        log("start", f"{task.id} ep {i} seed {seed}: \"{env.instruction}\"")
        gen = make_oracle(env) if self.mode == "scripted" else None
        tstate = {"T": env.world.base_inv @ env.world.tcp_T(), "q": env.world.q_arm()}
        error = None
        q, opening = env.world.q_arm(), env.world.gripper_opening()
        t_wall = time.time()
        while True:
            if gen is not None and getattr(env, "ssm_hold", False):
                pass                                   # protective stop: the plan waits until the person has passed
            elif gen is not None:
                try:
                    q, opening = next(gen)
                except StopIteration:
                    break
                except PlanError as exc:
                    error = str(exc)
                    log("warn", f"plan error: {exc}")
                    break
            else:
                cmd, stop = self._teleop_command(tstate)
                if cmd is None:
                    error = None if stop == "finished" else stop
                    break
                q, opening = cmd
            if env.instruction != instructions[-1]:
                instructions.append(env.instruction)
            if rec is not None:
                rec.add(frame_from(obs, np.asarray(q, float), float(opening), env, len(instructions) - 1), obs["images"],
                        obs.get("annotations"))
            obs, timeout = env.step(q, opening)
            if self.hud and env.t % 2 == 0:
                self._hud(i, n, seed)
            if self.realtime:
                dt = env.t / env.hz - (time.time() - t_wall)
                if dt > 0:
                    time.sleep(dt)
            if timeout:
                error = "timeout"
                break
        hold_q = q if error is None and gen is not None else env.world.q_arm()
        hold_o = opening if error is None and gen is not None else env.world.gripper_opening()
        for _ in range(self.settle_steps):
            obs, _ = env.step(hold_q, hold_o)
        ok, outcome = env.evaluate()
        ok = ok and error is None
        self.stats["ok" if ok else "fail"] += 1
        metrics = {k: v for k, v in outcome.items() if k != "checks"}
        if getattr(env, "ssm", None) and getattr(env, "people_moving", None):
            metrics["separation_monitoring"] = dict(env.ssm)
        log("done" if ok else "fail", f"{task.id} ep {i}: {'success' if ok else 'failure'} {outcome['checks']} "
            f"{'' if error is None else error} ({env.t} steps)")
        path = None
        if rec is not None:
            if ok or self.keep_failures:
                rec.extra["instructions"] = instructions
                rec.extra["error"] = error
                ws = getattr(env.world, "walkers", None)
                rec.extra["walker_roles"] = list(ws.roles) if ws else []
                rec.extra["people_moving"] = list(getattr(env, "people_moving", []) or [])
                path = rec.save(ok, metrics, env.events, self.versions)
                log("done", f"saved {path}")
            else:
                rec.discard()
        return {"ok": ok, "error": error, "outcome": outcome, "path": path, "steps": env.t}
