import time

import numpy as np

from scrubbench.embodiments.piper import HOME, PiperKinematics
from scrubbench.oracles import grasps
from scrubbench.oracles.motion import Motion
from scrubbench.scenes.layout import Layout

lay = Layout()
kin = PiperKinematics()
base = lay.robot_T
bp = base[:3, 3]
m = Motion(kin, base, HOME)
palm = lay.receiving_T()[:3, 3]
print("receiving point", np.round(palm, 3), "rel", np.round(palm - bp, 3))


def first(cands):
    for c in cands:
        if m.solve(c, strict=False, wide=True) is not None:
            return c
    return None


for name in lay.instruments():
    t0 = time.time()
    I = lay.instrument(name)
    inst = lay.slot_T(name)
    m.q = HOME.copy()
    ok = {}
    G = first(grasps.side_grasp(inst, I.grasp_range[0] + 0.012, bp, pitch_deg=0))
    ok["grasp"] = G is not None
    if G is None:
        print(f"{name:16s} grasp NO")
        continue
    m.q = m.solve(G, wide=True)
    ok["pre"] = m.solve(grasps.offset(G, local=[0, 0, -0.08]), strict=False, wide=True) is not None
    L = grasps.offset(G, world=[0, 0, 0.13])
    ok["lift"] = m.solve(L, strict=False, wide=True) is not None
    rel = np.linalg.inv(G) @ inst
    cands = grasps.presentation_candidates(palm, lay.receiver_finger_dir(), I.length, 0.86, rel)
    P = first(cands)
    ok["present"] = P is not None
    ok["pre_present"] = P is not None and m.solve(grasps.offset(P, local=[0, 0, -0.08]), strict=False, wide=True) is not None
    ok["tray"] = first(grasps.placement_candidates(lay.mayo_region("centre"), rel, I.length)) is not None
    ok["basket"] = first(grasps.placement_candidates(lay.basket(name)[0] + [0, 0, 0.05], rel, I.length)) is not None if name in lay.cfg["basket_class"] else None
    tip_above = lay.sharps_opening() + [0, 0, 0.03]
    S = np.eye(4); S[:3, :3] = inst[:3, :3]; S[:3, 3] = tip_above
    ok["sharps"] = first([S @ np.linalg.inv(rel)] + [grasps.offset(c, world=tip_above - (c @ rel)[:3, 3]) for c in grasps.side_grasp(S, I.grasp_range[0] + 0.012, bp, 0)]) is not None
    ok["t"] = round(time.time() - t0, 1)
    print(f"{name:16s}", " ".join(f"{k}:{v}" for k, v in ok.items()), flush=True)
