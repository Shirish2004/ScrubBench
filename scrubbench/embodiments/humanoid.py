"""Humanoid base controller for ``control.type: kinematic_base`` (numpy only, unit-tested).

The pelvis follows a floor path: turn in place towards the next waypoint, walk to it at a capped speed, turn to the
final heading. The legs play a sinusoidal gait whose phase advances with the distance walked, the arms blend
between named joint-space poses (``base.poses``) and swing while walking. The simulator applies the result: it
teleports the pelvis to ``pose()`` every physics substep and drives the joints to ``targets()``.

This is a scripted stand-in for a balance/locomotion policy, so episodes look like walking and record base twists
plus joint targets as actions; swapping in a policy (``control.type: policy``) needs only a new ``BaseController``
with the same ``command``/``step``/``pose``/``targets`` methods.
"""

import math

import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class KinematicBase:
    def __init__(self, spec, joint_names, x, y, yaw, hz=20):
        b = spec.base
        self.spec, self.names, self.hz = spec, list(joint_names), hz
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.x, self.y, self.yaw = float(x), float(y), float(yaw)
        self.height = float(b.get("height", 0.79))
        self.vmax, self.wmax = float(b.get("max_speed", 0.4)), float(b.get("max_yaw_rate", 0.8))
        self.stride = float(b.get("stride", 0.45))
        self.gait = dict(b.get("gait", {}))
        self.poses = {k: dict(v) for k, v in b.get("poses", {}).items()}
        self.phase = 0.0
        self.v = self.w = 0.0
        self.pose_from = self.pose_to = "stand"
        self.blend = 1.0
        self.blend_rate = 1.0
        self.goal = None
        self.backing = None
        self.twist = np.zeros(3)

    # ---- commands ---------------------------------------------------------------------------
    def go_to(self, x, y, heading=None):
        self.goal = (float(x), float(y), None if heading is None else float(heading))
        self.backing = None

    def back_up(self, dist):
        """Step straight backwards by ``dist`` keeping the heading (leaving a table, letting go of a tray)."""
        self.goal = None
        self.backing = (self.x - dist * math.cos(self.yaw), self.y - dist * math.sin(self.yaw))

    def set_joint_pose(self, name, joints, seconds=1.0):
        """Blend to a computed joint pose (e.g. from arm IK) registered under ``name``."""
        self.poses[name] = dict(joints)
        self.set_pose(name, seconds)

    def set_pose(self, name, seconds=1.0):
        if name not in self.poses:
            raise KeyError(f"pose {name} not in base.poses of {self.spec.name}")
        self.pose_from = self._current_pose_name()
        self._from_vec = self._pose_vec_now()
        self.pose_to, self.blend = name, 0.0
        self.blend_rate = 1.0 / max(seconds * self.hz, 1.0)

    def _current_pose_name(self):
        return self.pose_to

    def arrived(self, tol=0.05, tol_yaw=0.06):
        if getattr(self, "backing", None) is not None:
            return math.hypot(self.backing[0] - self.x, self.backing[1] - self.y) < 0.02
        if self.goal is None:
            return True
        gx, gy, gh = self.goal
        d = math.hypot(gx - self.x, gy - self.y)
        return d < tol and (gh is None or abs(wrap(gh - self.yaw)) < tol_yaw)

    def settled(self):
        return self.blend >= 1.0

    # ---- one control step -----------------------------------------------------------------
    def step(self):
        dt = 1.0 / self.hz
        v = w = 0.0
        if getattr(self, "backing", None) is not None:
            d = math.hypot(self.backing[0] - self.x, self.backing[1] - self.y)
            if d < 0.02:
                self.backing = None
            else:
                v = -min(0.2, d * 1.5, abs(self.v) + 0.4 * dt)
        elif self.goal is not None and not self.arrived(tol=0.012, tol_yaw=0.02):
            gx, gy, gh = self.goal
            dx, dy = gx - self.x, gy - self.y
            d = math.hypot(dx, dy)
            if d < 0.08 and d >= 0.012:
                # final creep: step straight in/out along the heading and turn to the goal heading together
                along = dx * math.cos(self.yaw) + dy * math.sin(self.yaw)
                v = float(np.clip(along * 1.5, -0.08, 0.08))
                if gh is not None:
                    w = np.clip(wrap(gh - self.yaw) * 2.0, -self.wmax, self.wmax)
                if abs(along) < 0.006 and d >= 0.012:     # sideways error only: accept it (no side-stepping gait)
                    self.goal = (self.x, self.y, gh)
            elif d >= 0.08:
                want = math.atan2(dy, dx)
                err = wrap(want - self.yaw)
                if abs(err) > 0.15:          # turn in place first
                    w = np.clip(err * 2.5, -self.wmax, self.wmax)
                else:
                    w = np.clip(err * 2.0, -self.wmax, self.wmax)
                    v = min(self.vmax, d * 1.5, self.v + 0.6 * dt)
            elif gh is not None:
                w = np.clip(wrap(gh - self.yaw) * 2.5, -self.wmax, self.wmax)
        self.v, self.w = v, w
        self.yaw = wrap(self.yaw + w * dt)
        self.x += v * dt * math.cos(self.yaw)
        self.y += v * dt * math.sin(self.yaw)
        self.phase = (self.phase + 2 * math.pi * (v * dt + 0.25 * abs(w) * dt) / self.stride) % (2 * math.pi)
        if abs(v) < 1e-3 and abs(w) < 1e-3:   # settle the legs back to the stance phase (0 or 2 pi)
            self.phase = self.phase * 0.8 if self.phase < math.pi else self.phase + (2 * math.pi - self.phase) * 0.2
            self.phase %= 2 * math.pi
        self.blend = min(1.0, self.blend + self.blend_rate)
        self.twist = np.array([v, 0.0, w])
        return self.twist

    # ---- outputs ----------------------------------------------------------------------------
    def pose(self):
        """Pelvis position and wxyz quaternion in the world."""
        return np.array([self.x, self.y, self.height]), np.array([math.cos(self.yaw / 2), 0, 0, math.sin(self.yaw / 2)])

    def _pose_vec(self, name):
        q = np.zeros(len(self.names))
        for j, val in {**self.poses.get("stand", {}), **self.poses.get(name, {})}.items():
            if j in self.idx:
                q[self.idx[j]] = val
        return q

    def _pose_vec_now(self):
        if not hasattr(self, "_from_vec"):
            return self._pose_vec(self.pose_to)
        s = 0.5 - 0.5 * math.cos(math.pi * self.blend)
        return (1 - s) * self._from_vec + s * self._pose_vec(self.pose_to)

    def targets(self):
        q = self._pose_vec_now()
        amp = min(1.0, abs(self.v) / max(self.vmax, 1e-6) + 0.6 * abs(self.w) / max(self.wmax, 1e-6))
        g = self.gait
        s = math.sin(self.phase)
        gj = self.spec.base.get("gait_joints") or {}       # per-robot joint names (default: the G1's)

        def jn(role, side):
            m = gj.get(role)
            return (m[side], float(m.get("sign", 1.0))) if m else (f"{side}_{role}_joint", 1.0)

        for side, sgn in (("left", 1.0), ("right", -1.0)):
            ls = sgn * s                                  # legs in antiphase
            n, k = jn("hip_pitch", side)
            self._add(q, n, -k * amp * g.get("hip_pitch", 0.35) * ls)
            n, k = jn("knee", side)
            self._add(q, n, k * amp * g.get("knee", 0.5) * max(0.0, ls))
            n, k = jn("ankle_pitch", side)
            self._add(q, n, -k * amp * g.get("ankle_pitch", 0.2) * max(0.0, ls) * 0.5)
            if self.pose_to in ("stand",):               # arms swing only when not holding something
                n, k = jn("shoulder_pitch", side)
                self._add(q, n, k * amp * g.get("arm_swing", 0.2) * ls)
        return q

    def _add(self, q, name, val):
        i = self.idx.get(name)
        if i is not None:
            q[i] += val
