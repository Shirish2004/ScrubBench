"""Serial-chain kinematics built from URDF joint origins.

Any fixed-base arm whose arm joints are revolute can be described as a list of
``Joint(name, xyz, rpy, axis, (lower, upper))`` entries, read from a URDF with
:func:`chain_from_urdf` or written in an embodiment YAML. ``SerialChain`` gives
FK, the geometric Jacobian and a damped least-squares (LM) IK on that chain.
"""
# TO-DO
#Add collision detection and avoidance to resolve any IK failures due to collisions. 
#This will require a collision model of the robot and the environment, as well as a method to check for collisions during the IK iterations.
#Maybe will use Isaacsim motion planning RMPFlow, this will require to configure an unknown robot.

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from scrubbench.utils.se3 import axis_angle, make_T, rot_log, rpy_to_mat


@dataclass
class Joint:
    name: str
    xyz: tuple
    rpy: tuple
    limits: tuple
    axis: tuple = (0.0, 0.0, 1.0)
    kind: str = "revolute"


def _floats(s, n=3, default=0.0):
    return tuple(float(v) for v in s.split()) if s else (default,) * n


def parse_urdf_joints(urdf_path):
    """Return {joint_name: Joint} and {child_link: joint_name} for every joint in a URDF."""
    root = ET.parse(str(urdf_path)).getroot()
    joints, by_child, parent_of = {}, {}, {}
    for j in root.findall("joint"):
        o = j.find("origin")
        a = j.find("axis")
        lim = j.find("limit")
        kind = j.get("type")
        lo, hi = (float(lim.get("lower", 0)), float(lim.get("upper", 0))) if lim is not None else (0.0, 0.0)
        joints[j.get("name")] = Joint(
            name=j.get("name"), kind=kind,
            xyz=_floats(o.get("xyz") if o is not None else None),
            rpy=_floats(o.get("rpy") if o is not None else None),
            axis=_floats(a.get("xyz")) if a is not None else (1.0, 0.0, 0.0),
            limits=(lo, hi))
        child, parent = j.find("child").get("link"), j.find("parent").get("link")
        by_child[child] = j.get("name")
        parent_of[child] = parent
    return joints, by_child, parent_of


def chain_from_urdf(urdf_path, base_link, tip_link):
    """Joints from ``base_link`` to ``tip_link``; fixed joints are folded into the next joint's origin."""
    joints, by_child, parent_of = parse_urdf_joints(urdf_path)
    names, link = [], tip_link
    while link != base_link:
        if link not in by_child:
            raise ValueError(f"{tip_link} is not below {base_link} in {Path(urdf_path).name}")
        names.append(by_child[link])
        link = parent_of[link]
    out, pending = [], np.eye(4)
    for n in reversed(names):
        j = joints[n]
        T = pending @ make_T(rpy_to_mat(*j.rpy), j.xyz)
        if j.kind == "fixed":
            pending = T
            continue
        if j.kind not in ("revolute", "continuous"):
            raise ValueError(f"joint {n} is {j.kind}; SerialChain supports revolute arm joints only")
        lim = j.limits if j.kind == "revolute" else (-np.pi, np.pi)
        out.append(Joint(name=n, xyz=tuple(T[:3, 3]), rpy=None, limits=lim, axis=j.axis, kind=j.kind))
        out[-1]._R = T[:3, :3]
        pending = np.eye(4)
    tail = pending
    return out, tail


@dataclass
class SerialChain:
    joints: list
    tcp: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    tail: np.ndarray = None

    def __post_init__(self):
        self._fixed = []
        for j in self.joints:
            R = getattr(j, "_R", None)
            if R is None:
                R = rpy_to_mat(*j.rpy)
            self._fixed.append(make_T(R, j.xyz))
        self._axes = [np.asarray(j.axis, float) / np.linalg.norm(j.axis) for j in self.joints]
        self._axes_arr = np.stack(self._axes) if self._axes else np.zeros((0, 3))
        self._z_only = all(np.allclose(a, [0, 0, 1]) for a in self._axes)
        tail = np.eye(4) if self.tail is None else np.asarray(self.tail)
        self._tcp = tail @ make_T(p=self.tcp)
        self.lower = np.array([j.limits[0] for j in self.joints], float)
        self.upper = np.array([j.limits[1] for j in self.joints], float)
        self.names = [j.name for j in self.joints]
        self.n = len(self.joints)

    @classmethod
    def from_urdf(cls, urdf_path, base_link, tip_link, tcp=(0.0, 0.0, 0.0)):
        joints, tail = chain_from_urdf(urdf_path, base_link, tip_link)
        return cls(joints=joints, tcp=list(tcp), tail=tail)

    def _rot(self, i, qi):
        if self._z_only:
            c, s = np.cos(qi), np.sin(qi)
            R = np.eye(4)
            R[0, 0], R[0, 1], R[1, 0], R[1, 1] = c, -s, s, c
            return R
        return make_T(axis_angle(self._axes[i], qi))

    def chain(self, q):
        """World frames of each joint (before its rotation) and the last link frame."""
        T = np.eye(4)
        frames = []
        for i, (F, qi) in enumerate(zip(self._fixed, q)):
            T = T @ F
            frames.append(T)
            if self._z_only:                  # T @ Rz(qi) without building the 4x4 rotation
                c, s = np.cos(qi), np.sin(qi)
                T = T.copy()
                x, y = T[:, 0].copy(), T[:, 1]
                T[:, 0] = c * x + s * y
                T[:, 1] = c * y - s * x
            else:
                T = T @ self._rot(i, qi)
        return frames, T

    def _jac(self, frames, p):
        """Geometric Jacobian (6 x n) from the joint frames and the TCP position, vectorised over joints."""
        Fs = np.asarray(frames)
        Z = np.einsum("nij,nj->ni", Fs[:, :3, :3], self._axes_arr)
        D = p - Fs[:, :3, 3]
        Jp = Z[:, [1, 2, 0]] * D[:, [2, 0, 1]] - Z[:, [2, 0, 1]] * D[:, [1, 2, 0]]
        return np.vstack([Jp.T, Z.T])

    def _axis_world(self, i, F):
        return F[:3, :3] @ self._axes[i]

    def fk(self, q):
        return self.chain(q)[1] @ self._tcp

    def jacobian(self, q):
        frames, T = self.chain(q)
        return self._jac(frames, (T @ self._tcp)[:3, 3])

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
        n = self.n
        eye_n = 1e-6 * np.eye(n)
        ref_cost = cost
        for it in range(iters):
            if np.linalg.norm(e[:3]) < tol_p and (pos_only or np.linalg.norm(e[3:]) / rot_weight < tol_r):
                return q, True
            if it and it % 10 == 0:              # stalled far from the goal: it will not converge, stop early
                if cost > 0.9 * ref_cost and np.linalg.norm(e[:3]) > 0.03:
                    break
                ref_cost = cost
            J = self._jac(frames, T[:3, 3]) * w[:, None]
            H = J.T @ J
            g = J.T @ e
            dH = np.diag(np.diag(H)) + eye_n
            for _ in range(6):
                dq = np.linalg.solve(H + lam * dH, g)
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
