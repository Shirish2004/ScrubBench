"""Tasks for humanoid embodiments (kind: humanoid): fetch and carry an instrument tray inside the theatre.

Episode = navigate to the back table -> reach pose -> lift the tray (attached between the wrists) -> carry it along
the aisle -> place it on the instrument side table -> release -> step back. Sub-task ids come from
scrubbench/tasks/subtasks.py (navigate 10, grasp_tray 11, carry 12, place_tray 13, home 14).
Frames: state = joint positions + base (x, y, yaw); action = joint targets + base twist (v, 0, w).
"""

import math
import time

import numpy as np

from scrubbench.data.episode import EpisodeRecorder, next_index
from scrubbench.log import log
from scrubbench.tasks import subtasks


DEFAULT_ROUTE = {"pick": "back_table", "via": ["aisle"], "drop": "tray_table"}


def _yaw_T(pos, yaw):
    T = np.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = pos
    return T


class HumanoidEnv:
    """Carry tasks along a route (task ``route``): pick the tray up at the ``pick`` table, walk the ``via``
    waypoints, then either set it down on the ``drop`` table or hand it to a person (``handover_to``), who reaches
    out with both hands, takes it and holds it while the robot lets go and steps back."""

    def __init__(self, world, task, hz=20):
        self.w, self.task, self.hz = world, task, hz
        self.lay = world.layout.cfg
        self.route = {**DEFAULT_ROUTE, **(task.route or {})}
        # a fresh base controller from the (possibly reloaded) module: the world outlives code reloads
        from scrubbench.embodiments.humanoid import KinematicBase

        old = world.base
        world.base = KinematicBase(world.emb, world.joint_names, old.x, old.y, old.yaw, hz=old.hz)
        self.subtask, self.t, self.events = 0, 0, []
        lim = task.limits
        self.max_steps = int(lim.get("max_steps", 1600) if isinstance(lim, dict) else getattr(lim, "max_steps", 1600))

    def _table(self, name):
        e = self.lay["equipment"][name]
        return np.asarray(e["pos"][:2], float), float(e["params"].get("height", 0.85))

    def reset(self, seed):
        rng = np.random.default_rng(seed)
        self.rng, self.seed, self.t, self.events, self.subtask = rng, seed, 0, [], 0
        wp = self.lay["waypoints"]
        x, y, yaw = wp[self.route.get("start", "start")]
        x, y = x + rng.uniform(-0.15, 0.15), y + rng.uniform(-0.15, 0.15)
        self.w.reset_base(x, y, yaw + rng.uniform(-0.4, 0.4))
        self.w.unpin()
        self.people_moving = list(self.task.people_moving or [])
        if getattr(self.w, "walkers", None):
            self.w.walkers.reset(self.people_moving, np.random.default_rng([seed, 11]))
        self.separation = {"min_m": None, "yield_steps": 0, "yields": 0}
        self.yielding = False
        if self.task.oracle == "walk_to_station":         # X-05: nothing carried, walk to a named station
            names = self.lay.get("station_names", {})
            goals = (self.task.randomisation or {}).get("goal") or list(names)
            self.goal_name = str(rng.choice(goals))
            self.goal_pose = [float(v) for v in wp[self.goal_name]]
            self.tray = next(iter(self.lay["carry_objects"]))
            self.handover_to, self.goal = None, None
            self.instruction = str(rng.choice(self.task.instruction_templates)).format(
                station=names.get(self.goal_name, self.goal_name.replace("_", " ")))
            for _ in range(10):
                self.w.step()
            return self.observe()
        self.handover_to = self.route.get("handover_to")
        if self.handover_to:
            self.w.human_rest(self.handover_to)
        name, o = next(iter(self.lay["carry_objects"].items()))
        self.tray = name
        # the tray starts on the pick table, handles across the robot's approach direction
        _, top = self._table(self.route["pick"])
        heading = wp[self.route["pick"]][2]
        c = self._tray_spot(self.route["pick"], heading)          # near the edge the robot walks up to
        jitter = np.array([rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), 0.0])
        T = _yaw_T(np.array([c[0], c[1], top]) + jitter + [0, 0, 0.002], heading - math.pi / 2)
        self.w.detach(name)
        self.w.set_object_T(name, T)
        self.start_T = T
        self.goal = None if self.handover_to else self._table(self.route["drop"])[0]
        dest = self.handover_to.replace("_", " ") if self.handover_to else self.route["drop"].replace("_", " ")
        self.instruction = str(self.rng.choice(self.task.instruction_templates)).format(instrument="instrument tray",
                                                                                         destination=dest)
        for _ in range(10):
            self.w.step()
        return self.observe()

    # ---- geometry -----------------------------------------------------------------------------
    TRAY_AHEAD = 0.30        # tray centre ahead of the base point when held
    CARRY_AHEAD = 0.32       # while walking: upright, forearms forward
    EDGE_IN = 0.16           # tray centre this far in from the table edge (half the tray depth + 2 cm)

    def _edge_dist(self, table, heading):
        e = self.lay["equipment"][table]
        dx, dy = e["params"].get("top", [0.60, 0.45])
        rel = heading - e.get("yaw", 0.0)
        return abs(math.cos(rel)) * dx / 2 + abs(math.sin(rel)) * dy / 2

    def _tray_spot(self, table, heading):
        c, _ = self._table(table)
        h = np.array([math.cos(heading), math.sin(heading)])
        return c - h * (self._edge_dist(table, heading) - self.EDGE_IN)

    def _stand_spot(self, table, heading):
        h = np.array([math.cos(heading), math.sin(heading)])
        return self._tray_spot(table, heading) - h * self.TRAY_AHEAD

    def observe(self):
        return {"state": np.concatenate([self.w.q(), self.w.base_pose()]).astype(np.float32),
                "images": self.w.images(), "annotations": self.w.annotations()}

    ROBOT_R = 0.30          # G1 body footprint radius (arms and carried object included)
    YIELD_GAP = 0.45        # the robot stops while a person is this close (body gap) ahead of it

    def _people(self):
        """Walkers react to the robot; the robot gives way to anyone close in front of it. Returns True to wait."""
        ws = getattr(self.w, "walkers", None)
        if not ws or not ws.active:
            return False
        from scrubbench.humans.walker import BODY_R

        b = self.w.base
        h = np.array([math.cos(b.yaw), math.sin(b.yaw)])
        ahead = np.array([b.x, b.y]) + 0.30 * h               # the carried object / reaching arms
        ws.step(1.0 / self.w.base.hz, [(b.x, b.y, self.ROBOT_R), (ahead[0], ahead[1], 0.22)])
        wait = False
        for x, y, _ in ws.states().values():
            rel = np.array([x, y]) - np.array([b.x, b.y])
            gap = float(np.linalg.norm(rel)) - self.ROBOT_R - BODY_R
            gap2 = float(np.linalg.norm(np.array([x, y]) - ahead)) - 0.22 - BODY_R
            g = min(gap, gap2)
            s = self.separation
            s["min_m"] = g if s["min_m"] is None else min(s["min_m"], g)
            moving = abs(b.v) > 0.02 or abs(b.w) > 0.05 or b.goal is not None
            if moving and g < self.YIELD_GAP and rel @ h > -0.1:
                wait = True
        if wait and not self.yielding:
            self.separation["yields"] += 1
            self.events.append({"t": self.t, "event": "yield_to_person"})
        self.yielding = wait
        if wait:
            self.separation["yield_steps"] += 1
        return wait

    def step(self):
        if not self._people():
            self.w.base.step()
        else:
            self.w.base.v = self.w.base.w = 0.0                 # stand still and let them pass
        q = self.w.step()
        self.t += 1
        return q, self.t >= self.max_steps

    # ---- scripted oracle --------------------------------------------------------------------
    def _arms(self):
        if not hasattr(self, "_g1"):
            from scrubbench.embodiments.humanoid_arms import make_arms

            self._g1 = make_arms(self.w.emb)
        return self._g1

    def _hands_to(self, centre, lateral, name, seconds, pitch_down=0.0):
        """Both palms either side of ``centre`` (world), ``lateral`` m from it across the heading; blends there."""
        b, arms = self.w.base, self._arms()
        P = arms.pelvis_T(b.x, b.y, b.height, b.yaw)
        R = arms.hand_R(b.yaw, pitch_down)
        left = R[:, 1]
        joints = {}
        for side, sg in (("left", 1.0), ("right", -1.0)):
            j = arms.solve(side, np.asarray(centre, float) + sg * lateral * left, R, P)
            if j is None:
                self.events.append({"t": self.t, "event": "arm_ik_failed", "side": side,
                                    "target": np.round(centre, 3).tolist()})
                return False
            joints.update(j)
        b.set_joint_pose(name, joints, seconds)
        return True

    def _pelvis_T(self):
        """The simulated pelvis frame, yaw only (the IK chains start at the pelvis; the walking base's (x, y)
        is not the pelvis)."""
        from scrubbench.utils.se3 import quat_wxyz_to_mat

        p, q = self.w.robot.get_world_poses()
        p = np.asarray(p.numpy()[0], float)
        R = quat_wxyz_to_mat(np.asarray(q.numpy()[0], float))
        return self._arms().pelvis_T(p[0], p[1], p[2], math.atan2(R[1, 0], R[0, 0]))

    def _handle_height(self):
        o = self.lay["carry_objects"][self.tray]
        return o["params"].get("handle_z", 0.030) + 0.004 if o.get("builder") == "portable_device" else 0.034

    def _tray_handle_lateral(self):
        o = self.lay["carry_objects"][self.tray]["params"]
        lx = o.get("size", [0.40, 0.28])[0]
        return lx / 2 + o.get("handle", 0.035) / 2 + 0.008       # palm centre on the tab, just past its middle

    def oracle(self):
        b, wp, r = self.w.base, self.lay["waypoints"], self.route

        def walk(name):
            b.go_to(*wp[name])
            while not b.arrived():
                yield

        def walk_xy(xy, heading):
            b.go_to(xy[0], xy[1], heading)
            while not b.arrived(tol=0.02, tol_yaw=0.03):
                yield

        def settle():
            while not b.settled():
                yield

        def back(d):
            b.back_up(d)
            while not b.arrived():
                yield

        def wait(n):
            for _ in range(n):
                yield

        if self.task.oracle == "walk_to_station":
            self.subtask = 10
            b.go_to(*self.goal_pose)
            while not b.arrived():
                yield
            yield from wait(10)
            return
        lat = self._tray_handle_lateral()
        tab_h = self._handle_height()       # handle grip above the object's bottom
        self.subtask = 10
        yield from walk(r["pick"])
        heading = wp[r["pick"]][2]
        yield from walk_xy(self._stand_spot(r["pick"], heading), heading)
        self.subtask = 11
        T = self.w.object_T(self.tray)
        grip = T[:3, 3] + [0, 0, tab_h + 0.012]
        # open hands beside the tabs, then close in on them: the hands never come down onto the table
        if self._hands_to(grip + [0, 0, 0.03], lat + 0.06, "pre_grip", 1.0):
            yield from settle()
        self._hands_to(grip, lat + 0.06, "beside", 0.5)
        yield from settle()
        self._hands_to(grip, lat, "grip", 0.5)
        yield from settle()
        yield from wait(4)
        self.grip_error_mm = self._grip_error(lat)
        self.events.append({"t": self.t, "event": "grip", "palm_to_handle_mm": self.grip_error_mm})
        self.w.attach(self.tray)
        self.events.append({"t": self.t, "event": "tray_lifted"})
        self._hands_to(grip + [0, 0, 0.08], lat, "lift", 0.8)
        yield from settle()
        self.subtask = 12
        yield from back(0.25)
        carry_h = b.height + 0.16
        self._hands_to(self._ahead(self.CARRY_AHEAD, carry_h), lat, "carry_ik", 0.8)
        yield from settle()
        for v in r.get("via", []):
            yield from walk(v)
        if self.handover_to:
            yield from walk(r.get("handover_wp", self.handover_to))
            self.subtask = 15
            yield from self._give_to_person(lat)
        else:
            yield from walk(r["drop"])
            heading = wp[r["drop"]][2]
            yield from walk_xy(self._stand_spot(r["drop"], heading), heading)
            self.subtask = 13
            _, top = self._table(r["drop"])
            spot = self._ahead(self.TRAY_AHEAD, top + tab_h + 0.012 + 0.006)
            self._hands_to(spot + [0, 0, 0.04], lat, "over_table", 0.8)
            yield from settle()
            self._hands_to(spot, lat, "set_down", 0.6)
            yield from settle()
            self._place()
            self.events.append({"t": self.t, "event": "tray_placed"})
            self._hands_to(spot, lat + 0.06, "let_go", 0.5)
            yield from settle()
            self._hands_to(spot + [0, 0, 0.05], lat + 0.06, "hands_up", 0.4)
            yield from settle()
        self.subtask = 14
        yield from back(0.35)
        b.set_pose("stand", 1.0)
        yield from settle()

    def _grip_error(self, lat):
        """Distance (mm) from each simulated palm centre to the middle of its handle tab: is the tray really
        in the hands?"""
        T = self.w.object_T(self.tray)
        out = {}
        arms = self.w.emb.base.get("arms") or {}
        off = np.append(np.asarray(arms.get("palm", [0.10, 0.0, 0.0]), float), 1.0)   # palm centre in the hand link
        for k, link in enumerate(self.w.carry_links):
            side = ("left", "right")[k] if len(self.w.carry_links) == 2 else link
            palm = (self.w.link_T(link) @ off)[:3]
            tabs = [(T @ np.array([sg * (lat - 0.008), 0.0, self._handle_height(), 1.0]))[:3] for sg in (1.0, -1.0)]
            out[side] = round(1000 * min(float(np.linalg.norm(palm - t)) for t in tabs), 1)
        return out

    def _ahead(self, d, z):
        b = self.w.base
        return np.array([b.x + d * math.cos(b.yaw), b.y + d * math.sin(b.yaw), z])

    def _grip_points(self):
        """Where the person takes the tray: on the long rim facing them, 12 cm either side of the centre."""
        T = self.w.object_T(self.tray)
        size = self.lay["carry_objects"][self.tray]["params"].get("size", [0.40, 0.28])
        person = np.asarray(self.lay["humans"][self.handover_to]["pos"][:2], float)
        ny = 1.0 if (person - T[:2, 3]) @ T[:2, 1] > 0 else -1.0
        pts = {}
        for side in ("left", "right"):
            # the person's right hand is on their right: facing the tray, that is the tray's -x if ny > 0
            sx = (-1.0 if side == "right" else 1.0) * ny
            p = (T @ np.array([sx * 0.12, ny * (size[1] / 2 + 0.01), -0.012, 1.0]))[:3]
            pts[side] = p
        inward = -ny * T[:3, 1]
        return pts, inward

    def _give_to_person(self, lat, reach_steps=30, grip_steps=12):
        """The person reaches out with both palms under the near rim, closes the hands, takes the weight; the
        robot opens its arms and the tray stays in the person's hands."""
        role = self.handover_to
        self.events.append({"t": self.t, "event": "offering", "to": role})
        pts, inward = self._grip_points()
        start = {s: self.w.human_palm(role, s) for s in pts}
        for k in range(reach_steps + grip_steps):
            a = min(1.0, (k + 1) / reach_steps)
            a = 0.5 - 0.5 * math.cos(math.pi * a)
            closure = 0.15 + 0.6 * max(0.0, (k - reach_steps) / grip_steps)
            for side, p in pts.items():
                self.w.human_reach(role, side, (1 - a) * start[side] + a * p, inward, closure)
            yield
        T = self.w.object_T(self.tray)
        self.w.detach(self.tray)
        self.w.pin(self.tray, T)
        self.held_palms = {s: self.w.human_palm(role, s) for s in pts}
        self.events.append({"t": self.t, "event": "taken_by", "who": role})
        for _ in range(4):
            yield
        # the robot lets go only now: hands open sideways off the tabs, then up and back
        b = self.w.base
        c = T[:3, 3] + [0, 0, self._handle_height() + 0.012]
        self._hands_to(c, lat + 0.07, "let_go", 0.6)
        while not b.settled():
            yield
        self._hands_to(c + [0, 0, 0.05], lat + 0.07, "hands_up", 0.4)
        while not b.settled():
            yield

    def _place(self):
        """Release onto the table: drop the tray level at the table top, centred where the hands hold it."""
        T = self.w.object_T(self.tray)
        self.w.detach(self.tray)
        top = self._table(self.route["drop"])[1]
        yaw = math.atan2(T[1, 0], T[0, 0])
        self.w.set_object_T(self.tray, _yaw_T([T[0, 3], T[1, 3], top + 0.004], yaw))

    # ---- success ------------------------------------------------------------------------------
    def evaluate(self):
        ok, out = self._evaluate()
        if self.people_moving:
            sep = self.separation["min_m"]
            out["checks"]["no_person_contact"] = sep is None or sep > 0.0
            out["separation"] = dict(self.separation)
            ok = ok and out["checks"]["no_person_contact"]
        return ok, out

    def _evaluate(self):
        if self.task.oracle == "walk_to_station":
            b, g = self.w.base, self.goal_pose
            d = math.hypot(b.x - g[0], b.y - g[1])
            herr = abs(math.degrees((b.yaw - g[2] + math.pi) % (2 * math.pi) - math.pi))
            checks = {"base_at_goal": d <= float(self.task.success.get("goal_tolerance_m", 0.15)) and herr <= 10.0}
            return all(checks.values()), {"checks": checks, "base_dist_m": d, "base_heading_err_deg": herr,
                                          "goal": self.goal_name}
        T = self.w.object_T(self.tray)
        succ = self.task.success
        tilt = math.degrees(math.acos(np.clip(T[2, 2], -1, 1)))
        lifted = any(e["event"] == "tray_lifted" for e in self.events)
        grip = getattr(self, "grip_error_mm", None) or {}
        grip_ok = bool(grip) and max(grip.values()) < self.task.success.get("palm_to_handle_mm", 45)
        if self.handover_to:
            pts, _ = self._grip_points()            # where each hand should be on the rim
            d = max(float(np.linalg.norm(self.w.human_palm(self.handover_to, sd) - p)) for sd, p in pts.items())
            taken = any(e["event"] == "taken_by" for e in self.events)
            checks = {"taken_by_person": taken and self.tray in getattr(self.w, "pinned", {}),
                      "tray_in_hands": d * 1000 < succ.get("tray_in_hands_mm", 60),
                      "tray_level": tilt < succ.get("tray_tilt_deg_max", 10),
                      "released": self.tray not in self.w.attached, "lifted": lifted}
            return all(checks.values()), {"checks": checks, "palm_to_grip_m": d, "tray_tilt_deg": tilt,
                                          "robot_palm_to_handle_mm": grip}
        goal, top = self._table(self.route["drop"])
        d = float(np.linalg.norm(T[:2, 3] - goal))
        checks = {"tray_on_target_table": d * 1000 < succ.get("tray_on_target_mm", 150) and abs(T[2, 3] - top) < 0.05,
                  "tray_level": tilt < succ.get("tray_tilt_deg_max", 10),
                  "released": self.tray not in self.w.attached, "lifted": lifted}
        return all(checks.values()), {"checks": checks, "tray_xy_error_m": d, "tray_tilt_deg": tilt,
                                      "robot_palm_to_handle_mm": grip}


def run_episode(env, seed, record=True, realtime=False, cameras=(), versions=None, i=0, n=1):
    task, w = env.task, env.w
    obs = env.reset(seed)
    rec = None
    if record:
        extra = {"robot": w.emb.robot_type, "embodiment": w.emb.name, "control": w.emb.control.get("type"),
                 "state_names": list(w.joint_names) + ["base_x", "base_y", "base_yaw"],
                 "action_names": list(w.joint_names) + ["base_v", "base_vy", "base_w"]}
        from scrubbench.data import language

        extra.update(task_description=language.task_description(task),
                     plan=language.route_plan(env.route),
                     scene_description=language.scene_description(w.layout, w.emb.display_name or w.emb.name),
                     cameras=language.camera_calibration(w.layout.cfg, cameras))
        rec = EpisodeRecorder(task, "scripted", seed, next_index(task.slug, "scripted"), env.hz, cameras,
                              env.instruction, extra=extra)
    log("start", f"{task.id} ep {i} seed {seed}: \"{env.instruction}\"")
    gen, error, t0 = env.oracle(), None, time.time()
    while True:
        try:
            next(gen)
        except StopIteration:
            break
        q, timeout = env.step()
        if rec is not None:
            rec.add({"observation.state": obs["state"],
                     "action": np.concatenate([q, w.base.twist]).astype(np.float32),
                     "subtask": np.int16(env.subtask), "timestamp": np.float32(env.t / env.hz),
                     "privileged.tray_pose": w.object_T(env.tray)[:3, 3].astype(np.float32)},
                    obs["images"], obs.get("annotations"))
        obs = env.observe()
        if realtime:
            dt = env.t / env.hz - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)
        if timeout:
            error = "timeout"
            break
    for _ in range(10):
        env.step()
    ok, outcome = env.evaluate()
    ok = ok and error is None
    log("done" if ok else "fail", f"{task.id} ep {i}: {'success' if ok else 'failure'} {outcome['checks']} ({env.t} steps)")
    path = None
    if rec is not None:
        rec.extra["subtask_plan"] = rec.extra.get("plan") or subtasks.plan_text(task.oracle)
        rec.extra["route"] = env.route
        rec.save(ok, {k: v for k, v in outcome.items() if k != "checks"}, env.events, versions or {}, promote=False)
        # success-only dataset: a rejected episode goes to failures/ (kept for debugging), never to raw/
        path = rec.promote("raw" if ok else "failures")
    return {"ok": ok, "error": error, "outcome": outcome, "path": path, "steps": env.t}
