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

    def tcp(self):
        return self.base_T @ self.kin.fk(self.q)

    def solve(self, T_world, q0=None, strict=True, wide=False):
        cands = T_world if isinstance(T_world, (list, tuple)) else [T_world]
        best = None
        ref = self.q if q0 is None else q0
        seeds = [ref, ref + np.array([0, 0, 0, 0.6, 0, 0]), ref - np.array([0, 0, 0, 0.6, 0, 0]),
                 ref + np.array([0, 0.2, -0.3, 0, 0.3, 0])]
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
        n = max(2, int(np.ceil(max(dist / (speed or self.lin_speed), ang / self.ang_speed) / self.dt)))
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

    def move_j(self, target, duration=None, settle=3, speed=None):
        T_goal = target() if callable(target) else target
        q_goal = self.solve(T_goal, wide=True)
        q0 = self.q.copy()
        span = np.max(np.abs(q_goal - q0))
        n = max(2, int(np.ceil((duration or span / (speed or self.joint_speed)) / self.dt)))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self.q = q0 + s * (q_goal - q0)
            yield self.command()
        for _ in range(settle):
            yield self.command()

    def move_q(self, q_goal, duration=None, settle=3):
        q_goal = np.asarray(q_goal, float)
        q0 = self.q.copy()
        n = max(2, int(np.ceil((duration or np.max(np.abs(q_goal - q0)) / self.joint_speed) / self.dt)))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self.q = q0 + s * (q_goal - q0)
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
