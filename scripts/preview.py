import argparse

from scrubbench.sim.app import launch

p = argparse.ArgumentParser()
p.add_argument("--gui", action="store_true")
p.add_argument("--out", default="build/preview")
p.add_argument("--rebuild", action="store_true")
p.add_argument("--no-room", action="store_true")
a, _ = p.parse_known_args()
app, _ = launch(gui=a.gui)

import os

import cv2
import numpy as np

from scrubbench.sim.world import SimWorld

w = SimWorld(app, cameras=("scene", "wrist", "overview"), rebuild=a.rebuild, with_room=not a.no_room)
w.settle(60)
os.makedirs(a.out, exist_ok=True)
for name, img in w.images().items():
    if img is not None:
        cv2.imwrite(f"{a.out}/{name}.png", img[..., ::-1])
        print("IMG", name, img.shape, float(img.mean()), flush=True)
print("TCP", np.round(w.tcp_T()[:3, 3], 3).tolist(), flush=True)
for n in w.names:
    print("INST", n, np.round(w.instrument_T(n)[:3, 3], 4).tolist(), flush=True)
w.close()
app.close()
