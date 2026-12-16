import numpy as np

from scrubbench.utils.se3 import axis_angle_vec, make_T, rot_log


class PlanError(RuntimeError):
    pass


class Motion:
    def __init__(self, kin, base_T, q_arm, opening=1.0, hz=20, lin_speed=0.22, ang_speed=1.6, joint_speed=1.4):
        self.kin, self.base_T, self.base_inv = kin, base_T, np.linalg.inv(base_T)
        self.q = np.asarray(q_arm, float).copy()
        self.opening = float(opening)
        self.dt = 1.0 / hz
        self.lin_speed, self.ang_speed, self.joint_speed = lin_speed, ang_speed, joint_speed
        self.speed_scale = 1.0       # < 1 on a retry: every move slower (less slip, more settling)
        self.checker = None          # oracles.collision.Checker: joint moves are planned around obstacles
        self.sync = None             # callable refreshing the checker (instrument poses, held object)
        self.log = None              # callable(event, detail)

    def tcp(self):
        return self.base_T @ self.kin.fk(self.q)

    def solve(self, T_world, q0=None, strict=True, wide=False):
        cands = T_world if isinstance(T_world, (list, tuple)) else [T_world]
        best = None
        ref = self.q if q0 is None else q0
        n = len(ref)
        d1, d2 = np.zeros(n), np.zeros(n)
        d1[min(3, n - 1)] = 0.6                                  # wrist/elbow flip (6-DoF Piper, 7-DoF Panda)
        d2[1:min(5, n)] = [0.2, -0.3, 0, 0.3][:min(5, n) - 1]
        seeds = [ref, ref + d1, ref - d1, ref + d2]
        if wide:
            seeds += list(self._wide_seeds)
        for ci, T in enumerate(cands):
            T_base = self.base_inv @ T
            for s in seeds:
                q, ok = self.kin.ik(T_base, s)
                if ok:
                    cost = np.linalg.norm(q - ref) + 0.05 * ci
                    if best is None or cost < best[1]:
                        best = (q, cost, ci)
            if best is not None and (not wide or ci >= best[2] + 2):
                break
        if best is None:
            if strict:
                raise PlanError(f"IK failed for target {np.round(cands[0][:3, 3], 3).tolist()}")
            return None
        self.last_choice = best[2]
        return best[0]

    @property
    def _wide_seeds(self):
        if not hasattr(self, "_ws"):
            rng = np.random.default_rng(7)
            self._ws = [rng.uniform(self.kin.lower, self.kin.upper) for _ in range(24)]
        return self._ws

    def pick(self, cands, wide=True):
        q = self.solve(cands, wide=wide)
        return cands[self.last_choice] if isinstance(cands, (list, tuple)) else cands

    def command(self):
        return self.q.copy(), self.opening

    def move_l(self, target, speed=None, track=False, settle=2, strict=True):
        T_goal = target() if callable(target) else target
        if isinstance(T_goal, (list, tuple)):
            T_goal = self.pick(T_goal)
        T0 = self.tcp()
        q0 = self.q.copy()
        q_goal = self.solve(T_goal, wide=True, strict=strict)
        if q_goal is None:
            return
        dist = np.linalg.norm(T_goal[:3, 3] - T0[:3, 3])
        ang = np.linalg.norm(rot_log(T0[:3, :3].T @ T_goal[:3, :3]))
        n = max(2, int(np.ceil(max(dist / ((speed or self.lin_speed) * self.speed_scale), ang / (self.ang_speed * self.speed_scale)) / self.dt)))
        for i in range(1, n + 1):
            if track and callable(target):
                T_goal = target()
            s = i / n
            s = s * s * (3 - 2 * s)
            p = T0[:3, 3] + s * (T_goal[:3, 3] - T0[:3, 3])
            R = T0[:3, :3] @ axis_angle_vec(rot_log(T0[:3, :3].T @ T_goal[:3, :3]) * s)
            T_base = self.base_inv @ make_T(R, p)
            q, ok = self.kin.ik(T_base, self.q)
            if not ok or np.max(np.abs(q - self.q)) > 0.35:
                q = q0 + s * (q_goal - q0)
            self.q = q
            yield self.command()
        if track and callable(target):
            q = self.solve(target(), strict=False)
            if q is not None:
                self.q = q
        for _ in range(settle):
            yield self.command()

    def free_solve(self, T_goal):
        """IK solution of T_goal (first of a candidate list) clear of obstacles; else the one with most clearance."""
        cands = T_goal if isinstance(T_goal, (list, tuple)) else [T_goal]
        best = None
        for T in cands:
            q = self.solve(T, strict=False, wide=True)
            if q is None:
                continue
            c = self.checker.clearance(q)[0]
            if c > self.checker.margin:
                return q
            if best is None or c > best[1]:
                best = (q, c)
        return None if best is None else best[0]

    def joint_path(self, q_goal):
        """Waypoints from the current joints to q_goal around obstacles (straight when nothing is in the way)."""
        q0 = self.q.copy()
        if self.checker is None:
            return [q0, q_goal]
        if self.sync:
            self.sync()
        ch = self.checker
        path = ch.plan(q0, q_goal, self.kin.lower, self.kin.upper)
        if path is None:
            # The goal itself may touch what it is meant to touch (the receiving hand, the instrument to grasp) or
            # the start may be in contact (fingers still round an instrument). Plan around everything else rather
            # than falling back to a blind straight line through the rack: ignore what blocks the two ends.
            ends = {ch.clearance(q)[1] for q in (q0, q_goal) if not ch.free(q)}
            # never plan through a person: only the receiving hand (names ending ":hand") may be touched at an end
            ends = {e for e in ends if not str(e).startswith("person:") or str(e).endswith(":hand")}
            if ends:
                saved = set(ch.ignore)
                ch.ignore = saved | ends
                try:
                    path = ch.plan(q0, q_goal, self.kin.lower, self.kin.upper, seed=1)
                finally:
                    ch.ignore = saved
                if path is not None and self.log:
                    self.log("replanned", f"{len(path) - 2} via points; ends touch {', '.join(sorted(ends))}")
                    return path
        if path is None:
            if self.log:
                c, who = self.checker.clearance(q_goal)
                self.log("plan_failed", f"no collision-free joint path (goal clearance {c * 1000:.0f} mm to {who})")
            return [q0, q_goal]
        if len(path) > 2 and self.log:
            self.log("replanned", f"{len(path) - 2} via points around obstacles")
        return path

    def move_j(self, target, duration=None, settle=3, speed=None):
        T_goal = target() if callable(target) else target
        if self.checker is not None:
            if self.sync:
                self.sync()
            q_goal = self.free_solve(T_goal)
            if q_goal is None:
                q_goal = self.solve(T_goal, wide=True)
        else:
            q_goal = self.solve(T_goal, wide=True)
        path = self.joint_path(q_goal)
        spans = [np.max(np.abs(b - a)) for a, b in zip(path[:-1], path[1:])]
        total = max(sum(spans), 1e-6)
        for (a, b), span in zip(zip(path[:-1], path[1:]), spans):
            dur = (duration * span / total) if duration else span / ((speed or self.joint_speed) * self.speed_scale)
            n = max(2, int(np.ceil(dur / self.dt)))
            for i in range(1, n + 1):
                s = i / n
                if len(path) == 2:
                    s = s * s * (3 - 2 * s)
                self.q = a + s * (b - a)
                yield self.command()
        self.q = q_goal.copy()
        for _ in range(settle):
            yield self.command()

    def move_q(self, q_goal, duration=None, settle=3):
        q_goal = np.asarray(q_goal, float)
        path = self.joint_path(q_goal)
        for a, b in zip(path[:-1], path[1:]):
            n = max(2, int(np.ceil((duration or np.max(np.abs(b - a)) / (self.joint_speed * self.speed_scale)) / self.dt)))
            for i in range(1, n + 1):
                s = i / n
                s = s * s * (3 - 2 * s)
                self.q = a + s * (b - a)
                yield self.command()
        for _ in range(settle):
            yield self.command()

    def grip(self, opening, steps=12):
        o0 = self.opening
        for i in range(1, steps + 1):
            self.opening = o0 + (opening - o0) * i / steps
            yield self.command()

    def hold(self, steps):
        for _ in range(steps):
            yield self.command()

    def wait(self, cond, timeout, min_steps=0):
        for k in range(timeout):
            if k >= min_steps and cond():
                return True
            yield self.command()
        return False
