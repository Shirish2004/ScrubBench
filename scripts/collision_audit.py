"""Replay a recorded episode through the oracle collision model and report robot contacts.

For every frame: the robot's joint state, the recorded instrument poses and the surgeon's arm (re-posed so the palm
sits where it was recorded) give the clearance between the robot (links, gripper, wrist camera, held instrument)
and the people, instruments and furniture. Prints the worst frames per obstacle.

    .pixi/envs/default/bin/python scripts/collision_audit.py <episode dir> [--stage build/stages/...usda]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from scrubbench import paths
from scrubbench.embodiments import spec as emb_spec
from scrubbench.humans.character import ARMS, PALM_FROM_WRIST, CharacterRig
from scrubbench.oracles import collision
from scrubbench.scenes.layout import Layout
from scrubbench.utils.se3 import make_T, quat_wxyz_to_mat

p = argparse.ArgumentParser()
p.add_argument("episode")
p.add_argument("--layout", default="theatre_piper")
p.add_argument("--station", default="mayo_tray")
p.add_argument("--stage")
p.add_argument("--every", type=int, default=2)
a = p.parse_args()

ep = Path(a.episode)
meta = json.loads((ep / "meta.json").read_text())
z = np.load(ep / "lowdim.npz")
lay = Layout(a.layout, station=a.station)
emb = emb_spec.load(lay.embodiment)
kin = emb.kinematics()
base = lay.robot_T
names = meta["instrument_order"]
L = {n: lay.instrument(n).length for n in names if n in lay.instruments()}
r = {n: max(lay.instrument(n).width, lay.instrument(n).thickness) / 2 + 0.002 for n in L}
cam = lay.cfg["cameras"].get("wrist", {})
from scrubbench.embodiments import piper  # noqa: E402

model = collision.RobotModel(kin, base, piper.FINGER_STROKE, extras=[(cam["offset"], 0.022)] if "offset" in cam else [])

rig = None
stage_path = a.stage or paths.build_dir() / "stages" / f"{a.layout}__{a.station}.usda"
if Path(stage_path).exists():
    from pxr import Usd

    rig = CharacterRig(Usd.Stage.Open(str(stage_path)), "/World/Humans/surgeon")
    rig.pose("reach_receiver")
f = lay.receiver_finger_dir()
hcfg = lay.cfg["humans"].get("surgeon", {})
cross = np.radians(hcfg.get("receive_cross_deg", 90.0))
drop = hcfg.get("palm_below_handle", 0.016)


def pose_of(v):
    return make_T(quat_wxyz_to_mat(v[3:7]), v[:3])


worst = {}
series = []
state = z["observation.state"]
holding = z["privileged.robot_holding"]
for t in range(0, len(state), a.every):
    q = state[t, :6]
    opening = float(state[t, 6])
    insts = {n: pose_of(z["privileged.instrument_poses"][t, i]) for i, n in enumerate(names) if n in L}
    w = collision.scene_world(lay, insts, L, r, lay.cfg.get("humans"))
    if rig is not None:
        palm = z["privileged.human_palm"][t]
        if np.all(np.isfinite(palm)):
            side = np.cross([0, 0, 1.0], f)
            if side @ (base[:3, 3] - palm) < 0:
                side = -side
            h = np.cos(cross) * f + np.sin(cross) * side
            rig.reach("right", palm - PALM_FROM_WRIST * h, hand_dir_world=h, palm_normal_world=[0, 0, 1])
            G = rig.sk.globals()
            sh, el, wr = [(rig.world_T @ np.append(G[rig.sk.index(j)][:3, 3], 1))[:3] for j in ARMS["right"][1:]]
            mid = (el + wr) / 2
            w.add_capsule("person:surgeon:upper_arm", sh, el, 0.085)
            w.add_capsule("person:surgeon:forearm", el, mid, 0.055)
            w.add_capsule("person:surgeon:wrist:hand", mid, wr, 0.05)
            collision.hand_box(w, "person:surgeon:hand", wr, rig.palm_world("right"))
    held_i = int(holding[t])                     # index into instrument_order, -1 = nothing held
    held = None
    ignore = set()
    tcp = base @ kin.fk(q)
    if 0 <= held_i < len(names) and names[held_i] in insts:
        n = names[held_i]
        held = (np.linalg.inv(tcp) @ insts[n], L[n], r[n])
        ignore.add(f"inst:{n}")
    # instruments within the open fingers are being grasped, not hit
    for n, T in insts.items():
        s = np.clip((tcp[:3, 3] - T[:3, 3]) @ T[:3, 2], 0, L[n])
        if np.linalg.norm(T[:3, 3] + s * T[:3, 2] - tcp[:3, 3]) < 0.03:
            ignore.add(f"inst:{n}")
    ch = collision.Checker(model, w, margin=0.0)
    ch.held, ch.opening, ch.ignore = held, opening, ignore
    P, R = model.spheres(q, opening, None)
    for name in list(w.capsules) + list(w.boxes):
        if name in ignore:
            continue
        sub = collision.World()
        if name in w.capsules:
            sub.capsules[name] = w.capsules[name]
        else:
            sub.boxes[name] = w.boxes[name]
        d, _ = sub.distances(P, R)
        if name not in worst or d < worst[name][0]:
            worst[name] = (d, t)
    series.append((t, ch.clearance(q)[0]))

print(f"{ep.name}: {meta['task_id']} success={meta['success']}")
for name, (d, t) in sorted(worst.items(), key=lambda x: x[1][0]):
    flag = "CONTACT" if d < 0 else ("close" if d < 0.01 else "")
    print(f"  {name:32s} min clearance {d * 1000:+7.1f} mm at frame {t:4d} {flag}")
bad = [t for t, d in series if d < 0]
print(f"  frames in contact (any obstacle): {len(bad)} of {len(series)} sampled")
