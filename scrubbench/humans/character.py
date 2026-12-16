"""Skinned human characters (Isaac People assets) posed by two-bone arm IK.

A character is referenced under ``/World/Humans/<role>/character``. ``CharacterRig`` binds one
``SkelAnimation`` to its skeleton and writes local joint transforms into it, so the arms can be
posed statically (idle, supine, hands on the field) or every control step (the surgeon's right
arm follows the receiver hand the robot hands instruments to).

Character frame (Reallusion rigs in Isaac People): +Z up, the character faces -Y, its left is +X.
"""

import numpy as np

FORWARD_LOCAL = np.array([0.0, -1.0, 0.0])
ARMS = {"right": ("R_Clavicle", "R_Upperarm", "R_Forearm", "R_Hand"),
        "left": ("L_Clavicle", "L_Upperarm", "L_Forearm", "L_Hand")}
FINGERS = ("Index", "Mid", "Ring", "Pinky")
CURL_DEG = (55.0, 75.0, 50.0)       # flexion of joints 1, 2, 3 of each finger at full closure
THUMB_CURL_DEG = (25.0, 35.0, 30.0)
PALM_FROM_WRIST = 0.055             # palm centre ahead of the wrist joint along the fingers (m)
# In the rest T-pose the hands point outwards (right: -X, left: +X) with the palms facing down (-Z).
REST_HAND = {"right": (np.array([-1.0, 0, 0]), np.array([0, 0, -1.0])),
             "left": (np.array([1.0, 0, 0]), np.array([0, 0, -1.0]))}


def _np(m):
    """Gf.Matrix4d (row vectors) -> numpy 4x4 (column vectors)."""
    return np.array(m, float).T


def _gf(T):
    from pxr import Gf

    return Gf.Matrix4d(*np.asarray(T, float).T.ravel().tolist())


def _axis_angle(axis, angle):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def rot_between(a, b):
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:
        axis = np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def two_bone(S, l1, l2, target, pole):
    """Elbow and wrist positions for a shoulder at S reaching for target, elbow bent towards pole."""
    d = np.asarray(target, float) - S
    dist = float(np.clip(np.linalg.norm(d), 1e-4, l1 + l2 - 1e-4))
    dn = d / max(np.linalg.norm(d), 1e-9)
    a = (l1 ** 2 - l2 ** 2 + dist ** 2) / (2 * dist)
    h = np.sqrt(max(l1 ** 2 - a ** 2, 0.0))
    p = np.asarray(pole, float) - (np.asarray(pole, float) @ dn) * dn
    p = p / np.linalg.norm(p) if np.linalg.norm(p) > 1e-9 else np.array([0.0, 0.0, -1.0])
    return S + a * dn + h * p, S + dist * dn


class Skeleton:
    """Joint topology and rest pose, independent of USD once loaded (testable with plain arrays)."""

    def __init__(self, joint_paths, rest_local):
        self.paths = list(joint_paths)
        self.names = [p.split("/")[-1] for p in self.paths]
        idx = {p: i for i, p in enumerate(self.paths)}
        self.parent = [idx.get(p.rsplit("/", 1)[0], -1) if "/" in p else -1 for p in self.paths]
        self.rest = np.asarray(rest_local, float)
        self.local = self.rest.copy()

    def index(self, name):
        return self.names.index(name)

    def globals(self, local=None):
        local = self.local if local is None else local
        G = np.zeros_like(local)
        for i, p in enumerate(self.parent):
            G[i] = local[i] if p < 0 else G[p] @ local[i]
        return G

    def pose_arm(self, side, target, pole, hand_dir=None, palm_normal=None):
        """Re-aim the upper arm, forearm and hand of ``side`` so the wrist lands on ``target`` (skeleton space)."""
        _, up, fo, ha = (self.index(n) for n in ARMS[side])
        G0 = self.globals(self.rest)
        Gp = self.globals()
        S, E0, H0 = G0[up][:3, 3], G0[fo][:3, 3], G0[ha][:3, 3]
        S = Gp[up][:3, 3]
        l1, l2 = np.linalg.norm(E0 - S), np.linalg.norm(H0 - E0)
        E, H = two_bone(S, l1, l2, target, pole)
        R1 = rot_between(E0 - G0[up][:3, 3], E - S)
        R2 = rot_between(R1 @ (H0 - E0), H - E) @ R1
        Gu, Gf, Gh = np.eye(4), np.eye(4), np.eye(4)
        Gu[:3, :3], Gu[:3, 3] = R1 @ G0[up][:3, :3], S
        Gf[:3, :3], Gf[:3, 3] = R2 @ G0[fo][:3, :3], E
        Rh = R2
        if hand_dir is not None:
            f0, n0 = REST_HAND[side]
            Rh = rot_between(R2 @ f0, hand_dir) @ R2
            if palm_normal is not None:
                hd = np.asarray(hand_dir, float) / np.linalg.norm(hand_dir)
                n_now = Rh @ n0
                n_want = np.asarray(palm_normal, float) - (np.asarray(palm_normal, float) @ hd) * hd
                if np.linalg.norm(n_want) > 1e-6:
                    n_now = n_now - (n_now @ hd) * hd
                    Rh = rot_between(n_now, n_want) @ Rh
        Gh[:3, :3], Gh[:3, 3] = Rh @ G0[ha][:3, :3], H
        self.local[up] = np.linalg.inv(Gp[self.parent[up]]) @ Gu
        self.local[fo] = np.linalg.inv(Gu) @ Gf
        self.local[ha] = np.linalg.inv(Gf) @ Gh
        return H

    def curl(self, side, closure):
        """Flex the fingers and thumb of one hand; closure 0 = open (rest), 1 = fist."""
        pre = "R_" if side == "right" else "L_"
        f0, n0 = REST_HAND[side]
        axis_rest = np.cross(f0, n0)              # flexion moves the finger tips towards the palm normal
        G0 = self.globals(self.rest)
        chains = [(f"{pre}{f}{k}", CURL_DEG[k - 1]) for f in FINGERS for k in (1, 2, 3)]
        chains += [(f"{pre}Thumb{k}", THUMB_CURL_DEG[k - 1]) for k in (1, 2, 3)]
        for name, deg in chains:
            if name not in self.names:
                continue
            i = self.index(name)
            a_local = G0[i][:3, :3].T @ axis_rest
            R = np.eye(4)
            R[:3, :3] = _axis_angle(a_local, np.radians(deg) * float(np.clip(closure, 0, 1)))
            self.local[i] = self.rest[i] @ R

    def shoulder(self, side):
        return self.globals()[self.index(ARMS[side][1])][:3, 3]

    def arm_length(self, side):
        G0 = self.globals(self.rest)
        _, up, fo, ha = (self.index(n) for n in ARMS[side])
        return np.linalg.norm(G0[fo][:3, 3] - G0[up][:3, 3]) + np.linalg.norm(G0[ha][:3, 3] - G0[fo][:3, 3])


# ---- named poses (skeleton space: forward -Y, left +X, up +Z) -----------------------------
def arms_down(sk):
    for side, sx in (("right", -1.0), ("left", 1.0)):
        S = sk.shoulder(side)
        L = sk.arm_length(side)
        sk.pose_arm(side, S + np.array([sx * 0.07, -0.05, -0.96 * L]), pole=[sx * 0.2, 1.0, 0.0])


def hands_on_field(sk, height=1.0, reach=0.38):
    for side, sx in (("right", -1.0), ("left", 1.0)):
        S = sk.shoulder(side)
        sk.pose_arm(side, np.array([sx * 0.12, -reach, height]), pole=[sx * 0.8, 0.4, -1.0])


def anaesthetist_pose(sk):
    arms_down(sk)
    sk.pose_arm("left", np.array([0.18, -0.42, 1.1]), pole=[0.8, 0.4, -1.0])


POSES = {"idle": arms_down, "supine": arms_down, "hands_on_field": hands_on_field, "anaesthetist": anaesthetist_pose,
         "reach_receiver": hands_on_field}


class CharacterRig:
    """A character on the stage: loads its skeleton, owns a SkelAnimation and writes poses into it."""

    def __init__(self, stage, root_path):
        from pxr import Usd, UsdGeom, UsdSkel

        root = stage.GetPrimAtPath(root_path)
        self.skel_prim = next(p for p in Usd.PrimRange(root) if p.IsA(UsdSkel.Skeleton))
        skel = UsdSkel.Skeleton(self.skel_prim)
        joints = skel.GetJointsAttr().Get()
        rest = [_np(m) for m in skel.GetRestTransformsAttr().Get()]
        self.sk = Skeleton([str(j) for j in joints], rest)
        self.stage = stage
        self.anim_path = f"{root_path}/pose_anim"
        anim = UsdSkel.Animation.Define(stage, self.anim_path)
        anim.CreateJointsAttr(joints)
        self.anim = anim
        UsdSkel.BindingAPI.Apply(self.skel_prim).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
        self.world_T = _np(UsdGeom.Xformable(self.skel_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        self.world_inv = np.linalg.inv(self.world_T)
        self.write()

    def to_skel(self, p_world):
        return (self.world_inv @ np.append(np.asarray(p_world, float), 1.0))[:3]

    def dir_to_skel(self, d_world):
        return self.world_inv[:3, :3] @ np.asarray(d_world, float)

    def pose(self, name):
        POSES[name](self.sk)
        self.write()

    def reach(self, side, p_world, pole_world=None, hand_dir_world=None, palm_normal_world=None, closure=None):
        """Put the wrist of ``side`` at ``p_world``; optionally aim the fingers, turn the palm and close the hand."""
        pole = [-0.8 if side == "right" else 0.8, 0.5, -1.0] if pole_world is None else self.dir_to_skel(pole_world)
        hd = None if hand_dir_world is None else self.dir_to_skel(hand_dir_world)
        pn = None if palm_normal_world is None else self.dir_to_skel(palm_normal_world)
        H = self.sk.pose_arm(side, self.to_skel(p_world), pole, hd, pn)
        if closure is not None:
            self.sk.curl(side, closure)
        self.write()
        return (self.world_T @ np.append(H, 1.0))[:3]

    def palm_world(self, side="right"):
        """Palm centre (between the wrist and the knuckles) of the posed hand, in world coordinates."""
        i = self.sk.index(ARMS[side][3])
        d_local = self.sk.globals(self.sk.rest)[i][:3, :3].T @ REST_HAND[side][0]
        p = self.sk.globals()[i] @ np.append(d_local * PALM_FROM_WRIST, 1.0)
        return (self.world_T @ p)[:3]

    def write(self):
        from pxr import Vt

        self.anim.SetTransforms(Vt.Matrix4dArray([_gf(T) for T in self.sk.local]))
