"""Arm inverse kinematics for the Unitree G1 (URDF from xr_teleoperate), so the hands go where the task needs
them (the handle tabs of a tray) instead of to fixed joint poses.

Each arm is the chain pelvis -> waist (locked at 0) -> shoulder pitch/roll/yaw -> elbow -> wrist roll/pitch/yaw,
with the tool point at the palm centre (10 cm along the wrist x axis). Hand frame convention, both hands:
x = fingers, y = the robot's left, z = up, i.e. palms facing inward (left palm -y, right palm +y), as at the
zero pose with the arms hanging.
"""

import math
from pathlib import Path

import numpy as np

from scrubbench import paths
from scrubbench.embodiments.kinematics import SerialChain

URDF = paths.ROOT / "third_party" / "xr_teleoperate" / "assets" / "g1" / "g1_body29_hand14.urdf"
PALM = (0.10, 0.0, 0.0)
WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")


class G1Arms:
    def __init__(self, urdf=URDF, waist_pitch=(0.0, 0.0)):
        if not Path(urdf).exists():
            raise FileNotFoundError(f"G1 URDF not found: {urdf} (git submodule third_party/xr_teleoperate)")
        self.chains = {}
        for side in ("left", "right"):
            c = SerialChain.from_urdf(str(urdf), "pelvis", f"{side}_wrist_yaw_link", tcp=PALM)
            for i, n in enumerate(c.names):
                if n in WAIST:                  # yaw/roll locked; pitch: lean forward from the hips to reach
                    c.lower[i], c.upper[i] = waist_pitch if n == "waist_pitch_joint" else (0.0, 0.0)
            self.waist_range = tuple(waist_pitch)
            self.chains[side] = c
        self.q = {s: np.zeros(c.n) for s, c in self.chains.items()}

    @staticmethod
    def pelvis_T(x, y, z, yaw):
        T = np.eye(4)
        c, s = math.cos(yaw), math.sin(yaw)
        T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        T[:3, 3] = [x, y, z]
        return T

    def hand_R(self, yaw, pitch_down=0.0):
        """Hand orientation: fingers along the heading (tilted down by ``pitch_down``), y to the robot's left."""
        c, s = math.cos(yaw), math.sin(yaw)
        f = np.array([c, s, 0.0])
        left = np.array([-s, c, 0.0])
        cp, sp = math.cos(pitch_down), math.sin(pitch_down)
        x = cp * f + sp * np.array([0, 0, -1.0])
        z = np.cross(x, left)
        return np.stack([x, left, z], axis=1)

    def solve(self, side, palm_world, R_world, pelvis_T, q0=None, waist=None):
        """Joint angles (dict name -> rad) putting the ``side`` palm at ``palm_world`` with orientation
        ``R_world``; None if out of reach. Starts from the last solution for continuity. ``waist`` fixes the
        waist pitch (so the second arm uses the lean the first one chose)."""
        c = self.chains[side]
        wi = c.names.index("waist_pitch_joint")
        lo, hi = c.lower[wi], c.upper[wi]
        if waist is not None:
            c.lower[wi] = c.upper[wi] = float(waist)
        try:
            return self._solve(c, side, palm_world, R_world, pelvis_T, q0)
        finally:
            c.lower[wi], c.upper[wi] = lo, hi

    def _solve(self, c, side, palm_world, R_world, pelvis_T, q0):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_world, palm_world
        goal = np.linalg.inv(pelvis_T) @ T
        best = None
        for start in ([self.q[side]] if q0 is None else [q0]) + [np.zeros(c.n)]:
            q, ok = c.ik(goal, start, iters=150, tol_p=4e-3, tol_r=0.06, rot_weight=0.35)
            err = np.linalg.norm(c.fk(q)[:3, 3] - goal[:3, 3])
            if best is None or err < best[1]:
                best = (q, err, ok)
            if ok:
                break
        q, err, ok = best
        if err > 0.02:
            return None
        self.q[side] = q
        return {n: float(v) for n, v in zip(c.names, q) if n not in WAIST or n == "waist_pitch_joint"}

    def palm(self, side, joints, pelvis_T):
        c = self.chains[side]
        q = np.array([joints.get(n, 0.0) for n in c.names])
        return (pelvis_T @ c.fk(q))[:3, 3]
