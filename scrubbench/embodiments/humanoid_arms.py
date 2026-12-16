"""Arm IK for humanoids, chosen from the embodiment spec: the G1 (URDF, g1_arms.G1Arms) or a robot whose arms are
read from its USD joint frames (``arms.source: usd`` in the spec, e.g. the NEO).

Interface (shared with G1Arms): pelvis_T, hand_R, solve(side, palm, R, pelvis_T, q0=None, waist=None), palm.
Hand frame convention of the targets (as G1Arms): x = fingers, y = the robot's left, z = up; ``arms.hand_axes``
maps it onto the robot's hand link (columns: the link's x, y, z in that frame).
"""

import numpy as np

from scrubbench.embodiments.g1_arms import G1Arms
from scrubbench.utils.se3 import make_T


class UsdArms(G1Arms):
    def __init__(self, spec):
        from scrubbench.embodiments import usd_chain

        a = spec.base.get("arms") or {}
        self.M = np.asarray(a.get("hand_axes", np.eye(3)), float)
        self.locked = set(a.get("locked", []))
        self.lean = a.get("lean_joint")
        self.chains = {}
        for side, tip in a["tips"].items():
            c = usd_chain.chain(spec.asset_path(), a["base"], tip, tcp=a.get("palm", [0.0, 0.0, 0.0]))
            for i, n in enumerate(c.names):
                if n in self.locked:
                    c.lower[i] = c.upper[i] = 0.0
            self.chains[side] = c
        self.q = {s: np.zeros(c.n) for s, c in self.chains.items()}

    def solve(self, side, palm_world, R_world, pelvis_T, q0=None, waist=None):
        return self._solve(self.chains[side], side, palm_world, np.asarray(R_world) @ self.M, pelvis_T, q0)

    def _solve(self, c, side, palm_world, R_world, pelvis_T, q0):
        goal = np.linalg.inv(pelvis_T) @ make_T(R_world, palm_world)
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
        return {n: float(v) for n, v in zip(c.names, q) if n not in self.locked}


def make_arms(spec):
    if (spec.base.get("arms") or {}).get("source") == "usd":
        return UsdArms(spec)
    return G1Arms()
