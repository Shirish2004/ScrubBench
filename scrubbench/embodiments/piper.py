from dataclasses import dataclass, field

import numpy as np

from scrubbench import paths
from scrubbench.utils.se3 import axis_angle, make_T, rot_log, rpy_to_mat

JOINTS = [
    ("joint1", (0, 0, 0.123), (0, 0, 0), (-2.618, 2.618)),
    ("joint2", (0, 0, 0), (1.5708, -0.1359, -3.1416), (0.0, 3.14)),
    ("joint3", (0.28503, 0, 0), (0, 0, -1.7939), (-2.967, 0.0)),
    ("joint4", (-0.021984, -0.25075, 0), (1.5708, 0, 0), (-1.745, 1.745)),
    ("joint5", (0, 0, 0), (-1.5708, 0, 0), (-1.22, 1.22)),
    ("joint6", (8.8259e-05, -0.091, 0), (1.5708, 0, 0), (-2.0944, 2.0944)),
]
FINGER_STROKE = 0.035


@dataclass
class PiperKinematics:
    tcp_offset: float = 0.145
    damping: float = 0.03
    joints: list = field(default_factory=lambda: JOINTS)

    @property
    def lower(self):
        return np.array([j[3][0] for j in self.joints])

    @property
    def upper(self):
        return np.array([j[3][1] for j in self.joints])

    def chain(self, q):
        T = np.eye(4)
        frames = []
        for (name, xyz, rpy, _), qi in zip(self.joints, q):
            T = T @ make_T(rpy_to_mat(*rpy), xyz)
            frames.append(T.copy())
            T = T @ make_T(axis_angle([0, 0, 1], qi))
        return frames, T

    def fk(self, q):
        _, T6 = self.chain(q)
        return T6 @ make_T(p=[0, 0, self.tcp_offset])

    def jacobian(self, q):
        frames, T6 = self.chain(q)
        p = (T6 @ make_T(p=[0, 0, self.tcp_offset]))[:3, 3]
        J = np.zeros((6, 6))
        for i, F in enumerate(frames):
            z, o = F[:3, 2], F[:3, 3]
            J[:3, i] = np.cross(z, p - o)
            J[3:, i] = z
        return J

    def ik(self, T_goal, q0, iters=200, tol_p=5e-4, tol_r=5e-3, pos_only=False, rot_weight=1.0):
        q = np.clip(np.asarray(q0, float).copy(), self.lower, self.upper)
        for _ in range(iters):
            T = self.fk(q)
            ep = T_goal[:3, 3] - T[:3, 3]
            er = rot_log(T_goal[:3, :3] @ T[:3, :3].T)
            if np.linalg.norm(ep) < tol_p and (pos_only or np.linalg.norm(er) < tol_r):
                return q, True
            J = self.jacobian(q)
            if pos_only:
                J, e = J[:3], ep
            else:
                W = np.array([1, 1, 1, rot_weight, rot_weight, rot_weight])
                J, e = J * W[:, None], np.concatenate([ep, er]) * W
            dq = J.T @ np.linalg.solve(J @ J.T + self.damping ** 2 * np.eye(len(e)), e)
            n = np.linalg.norm(dq)
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, self.lower, self.upper)
        T = self.fk(q)
        ok = np.linalg.norm(T_goal[:3, 3] - T[:3, 3]) < 3 * tol_p and (
            pos_only or np.linalg.norm(rot_log(T_goal[:3, :3] @ T[:3, :3].T)) < 3 * tol_r)
        return q, ok


HOME = np.array([0.0, 0.6, -0.9, 0.0, 0.6, 0.0])
ASSET = paths.ASSETS / "robots" / "piper" / "piper_scrubbench.usda"
ARM_DOFS = [f"joint{i}" for i in range(1, 7)]
FINGER_DOFS = ["joint7", "joint8"]


def finger_targets(opening):
    w = float(np.clip(opening, 0.0, 1.0)) * FINGER_STROKE
    return np.array([w, w])
