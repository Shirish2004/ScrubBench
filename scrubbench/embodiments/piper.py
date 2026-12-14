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
    tcp_offset: float = 0.12
    joints: list = field(default_factory=lambda: JOINTS)

    def __post_init__(self):
        self._fixed = [make_T(rpy_to_mat(*rpy), xyz) for _, xyz, rpy, _ in self.joints]
        self._tcp = make_T(p=[0, 0, self.tcp_offset])
        self.lower = np.array([j[3][0] for j in self.joints])
        self.upper = np.array([j[3][1] for j in self.joints])

    def chain(self, q):
        T = np.eye(4)
        frames = []
        Rz = np.eye(4)
        for F, qi in zip(self._fixed, q):
            T = T @ F
            frames.append(T)
            c, s = np.cos(qi), np.sin(qi)
            Rz[0, 0], Rz[0, 1], Rz[1, 0], Rz[1, 1] = c, -s, s, c
            T = T @ Rz
        return frames, T

    def fk(self, q):
        return self.chain(q)[1] @ self._tcp

    def jacobian(self, q):
        frames, T6 = self.chain(q)
        p = (T6 @ self._tcp)[:3, 3]
        J = np.zeros((6, 6))
        for i, F in enumerate(frames):
            z, o = F[:3, 2], F[:3, 3]
            J[:3, i] = np.cross(z, p - o)
            J[3:, i] = z
        return J

    def _err(self, T_goal, q, w):
        frames, T6 = self.chain(q)
        T = T6 @ self._tcp
        e = np.concatenate([T_goal[:3, 3] - T[:3, 3], rot_log(T_goal[:3, :3] @ T[:3, :3].T)]) * w
        return e, frames, T

    def ik(self, T_goal, q0, iters=60, tol_p=5e-4, tol_r=5e-3, pos_only=False, rot_weight=0.25):
        w = np.array([1, 1, 1] + ([0, 0, 0] if pos_only else [rot_weight] * 3), float)
        q = np.clip(np.asarray(q0, float).copy(), self.lower, self.upper)
        e, frames, T = self._err(T_goal, q, w)
        cost = e @ e
        lam = 1e-3
        for _ in range(iters):
            if np.linalg.norm(e[:3]) < tol_p and (pos_only or np.linalg.norm(e[3:]) / rot_weight < tol_r):
                return q, True
            p = T[:3, 3]
            J = np.zeros((6, 6))
            for i, F in enumerate(frames):
                z = F[:3, 2]
                J[:3, i] = np.cross(z, p - F[:3, 3])
                J[3:, i] = z
            J *= w[:, None]
            H = J.T @ J
            g = J.T @ e
            for _ in range(6):
                dq = np.linalg.solve(H + lam * (np.diag(np.diag(H)) + 1e-6 * np.eye(6)), g)
                qn = np.clip(q + dq, self.lower, self.upper)
                en, fn, Tn = self._err(T_goal, qn, w)
                cn = en @ en
                if cn < cost:
                    q, e, frames, T, cost = qn, en, fn, Tn, cn
                    lam = max(lam / 5, 1e-7)
                    break
                lam *= 8
            else:
                break
        ok = np.linalg.norm(e[:3]) < 3 * tol_p and (pos_only or np.linalg.norm(e[3:]) / rot_weight < 3 * tol_r)
        return q, ok


HOME = np.array([0.0, 0.275, -0.647, 0.0, 0.751, 0.0])
ASSET = paths.ASSETS / "robots" / "piper" / "piper_scrubbench.usda"
ARM_DOFS = [f"joint{i}" for i in range(1, 7)]
FINGER_DOFS = ["joint7", "joint8"]


def finger_targets(opening):
    w = float(np.clip(opening, 0.0, 1.0)) * FINGER_STROKE
    return np.array([w, w])
