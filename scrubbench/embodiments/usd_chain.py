"""Serial chains read from a USD articulation's joint frames (for robots shipped without a URDF, e.g. the 1X NEO).

A USD physics joint connects body0 and body1 through two frames: (localPos0, localRot0) in body0 and
(localPos1, localRot1) in body1, which coincide when the joint is at zero; a revolute joint turns about its axis
(X, Y or Z of that frame). So child = parent @ T0 @ R(axis, q) @ inv(T1), which maps onto SerialChain's
fixed-then-rotate joints with inv(T1) folded into the next joint's fixed transform.
"""

import numpy as np

from scrubbench.embodiments.kinematics import Joint, SerialChain
from scrubbench.utils.se3 import make_T, quat_wxyz_to_mat

AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


def _frame(pos, rot):
    q = np.array([rot.GetReal(), *rot.GetImaginary()], float) if rot is not None else np.array([1.0, 0, 0, 0])
    return make_T(quat_wxyz_to_mat(q), np.asarray(pos if pos is not None else (0, 0, 0), float))


def read_joints(usd_path):
    """{child body name: (joint name, parent body name, kind, T0, T1, axis, (lo, hi) rad)}."""
    from pxr import Usd, UsdPhysics

    st = Usd.Stage.Open(str(usd_path))
    out = {}
    for p in st.Traverse():
        if not p.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(p)
        b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if not b0 or not b1:
            continue
        kind = "revolute" if p.IsA(UsdPhysics.RevoluteJoint) else ("fixed" if p.IsA(UsdPhysics.FixedJoint) else "other")
        axis, lim = None, (0.0, 0.0)
        if kind == "revolute":
            r = UsdPhysics.RevoluteJoint(p)
            axis = AXES[r.GetAxisAttr().Get()]
            lim = (np.radians(r.GetLowerLimitAttr().Get()), np.radians(r.GetUpperLimitAttr().Get()))
        out[b1[0].name] = (p.GetName(), b0[0].name, kind,
                           _frame(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get()),
                           _frame(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get()), axis, lim)
    return out


def chain(usd_path, base, tip, tcp=(0.0, 0.0, 0.0)):
    js = read_joints(usd_path)
    path, link = [], tip
    while link != base:
        if link not in js:
            raise ValueError(f"{tip} is not below {base} in {usd_path}")
        path.append(js[link])
        link = js[link][1]
    joints, pending = [], np.eye(4)
    for name, _, kind, T0, T1, axis, lim in reversed(path):
        T = pending @ T0
        if kind != "revolute":
            pending = T @ np.linalg.inv(T1)
            continue
        jt = Joint(name=name, xyz=tuple(T[:3, 3]), rpy=None, limits=lim, axis=axis, kind="revolute")
        jt._R = T[:3, :3]
        joints.append(jt)
        pending = np.linalg.inv(T1)
    return SerialChain(joints=joints, tcp=list(tcp), tail=pending)
