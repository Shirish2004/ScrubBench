"""Synthetic data generation batch: many tasks x seeds through the running dev runner, each episode with domain
randomisation (lights, fixed-camera jitter, material tints) and the full ground truth (depth, instance masks,
2D boxes, human skeleton keypoints), recording every camera of the layout.

    .pixi/envs/default/bin/python scripts/sdg_batch.py --tasks H-01 H-03 T-01 --seeds 0 1 2 3
    .pixi/envs/default/bin/python scripts/sdg_batch.py --tasks all-ready --seeds 0 1 --dr-strength 1.5

The episodes land in the usual raw dataset (data/raw/<task>/scripted/...) with ``domain_randomization``,
``cameras`` (intrinsics + mounting) and ``annotations/`` per camera; export with ``scrubbench export``.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scrubbench.core import registry  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--tasks", nargs="+", default=["H-01"])
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
p.add_argument("--dr-strength", type=float, default=1.0)
p.add_argument("--annotators", default="all")
p.add_argument("--cameras", default="", help="default: every camera the task's layout defines")
p.add_argument("--timeout", type=float, default=3600)
a = p.parse_args()

if a.tasks == ["all-ready"]:
    tasks = [t.id for t in registry.runnable() if t.track in "HMTD"]
else:
    tasks = a.tasks

t0, ok, total = time.time(), 0, 0
for tid in tasks:
    t = registry.get(tid)
    cams = a.cameras
    if not cams:
        from scrubbench.scenes.layout import Layout

        lay = Layout(t.layout or "theatre_piper")
        cams = ",".join(lay.cfg["cameras"])
    cmd = [sys.executable, str(ROOT / "scripts" / "dev_job.py"), tid, "--seeds", *map(str, a.seeds),
           "--dr", "--dr-strength", str(a.dr_strength), "--annotators", a.annotators, "--cameras", cams,
           "--timeout", str(a.timeout)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    lines = [ln for ln in r.stdout.splitlines() if " seed " in ln]
    for ln in lines:
        print(ln[:160], flush=True)
        total += 1
        ok += "✓" in ln
    if r.returncode:
        print(f"{tid}: job failed\n{r.stdout[-1500:]}{r.stderr[-1500:]}", flush=True)
print(f"SDG: {ok}/{total} episodes succeeded across {len(tasks)} tasks in {time.time() - t0:.0f} s")
