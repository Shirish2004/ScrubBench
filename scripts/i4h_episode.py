"""Record a track-I task (an i4h-workflows workflow) as a ScrubBench episode.

Runs `run.sh <workflow> --mode <mode> --episodes N --record <hdf5>` in third_party/i4h-workflows (the i4h
IsaacLab-Arena environment, installed by its ./setup.sh), then converts the HDF5 into
<data>/raw/<task slug>/i4h/ep<k>_s<seed>_<time>/ with one mp4 per camera, lowdim.npz and meta.json.

    .pixi/envs/default/bin/python scripts/i4h_episode.py I-10 --seed 0
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from scrubbench import paths
from scrubbench.core import registry

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("task")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--episodes", type=int, default=1)
p.add_argument("--gui", action="store_true", help="show the Isaac window instead of running headless")
p.add_argument("--mode", help="override the workflow mode from the task spec")
p.add_argument("--convert-only", metavar="HDF5", help="skip the run and convert an existing recording")
p.add_argument("--timeout", type=float, default=3600)
a = p.parse_args()

task = registry.get(a.task)
if not task.i4h:
    sys.exit(f"{a.task} is not an i4h task (track I)")
wf, mode = task.i4h["workflow"], a.mode or task.i4h.get("mode", "rule-based")
I4H = paths.ROOT / "third_party" / "i4h-workflows"
stamp = time.strftime("%Y%m%d-%H%M%S")
base = paths.data_root() / "raw" / task.slug / "i4h"
k = len(list(base.glob("ep*"))) if base.exists() else 0
out = base / f"ep{k:05d}_s{a.seed}_{stamp}"
out.mkdir(parents=True, exist_ok=True)

if a.convert_only:
    h5 = Path(a.convert_only)
    log_text = ""
else:
    h5 = out / "demos.hdf5"
    cmd = ["./run.sh", wf, "--mode", mode, "--episodes", str(a.episodes), "--seed", str(a.seed),
           "--record", str(h5)]
    if not a.gui:
        cmd.append("--headless")
    print("$", " ".join(cmd), flush=True)
    t0 = time.time()
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX")}
    r = subprocess.run(cmd, cwd=I4H, env=env, capture_output=True, text=True, timeout=a.timeout)
    log_text = r.stdout + r.stderr
    (out / "run.log").write_text(log_text)
    print(f"run.sh exit {r.returncode} in {time.time() - t0:.0f} s; log {out / 'run.log'}", flush=True)
    if not h5.exists():
        print(log_text[-4000:])
        sys.exit(f"no recording written ({h5})")


def ffmpeg():
    local = paths.ROOT / ".pixi" / "envs" / "default" / "bin" / "ffmpeg"
    return str(local) if local.exists() else "ffmpeg"


def write_mp4(frames, path, fps=30):
    frames = np.asarray(frames)
    if frames.dtype != np.uint8:
        frames = np.clip(frames * (255.0 if frames.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    if frames.ndim == 3:
        frames = np.repeat(frames[..., None], 3, -1)
    T, H, W, C = frames.shape
    frames = frames[..., :3]
    proc = subprocess.Popen([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                             "-r", str(fps), "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                             "-pix_fmt", "yuv420p", "-crf", "20", str(path)], stdin=subprocess.PIPE)
    proc.stdin.write(np.ascontiguousarray(frames).tobytes())
    proc.stdin.close()
    proc.wait()


try:
    import h5py  # noqa: E402  (after the run, so a missing h5py does not block recording)
except ImportError:
    # h5py lives in the i4h arena venv: convert there (same script, --convert-only)
    arena = paths.ROOT / "third_party" / "i4h-workflows" / "arena" / ".venv" / "bin" / "python"
    if not arena.exists() or os.environ.get("SCRUBBENCH_I4H_REEXEC"):
        raise
    env = {**os.environ, "PYTHONPATH": str(paths.ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
           "SCRUBBENCH_I4H_REEXEC": "1"}
    argv = [str(arena), str(Path(__file__).resolve()), a.task, "--seed", str(a.seed), "--convert-only", str(h5)]
    if a.mode:
        argv += ["--mode", a.mode]
    sys.exit(subprocess.call(argv, env=env))

meta = {"task": task.id, "name": task.name, "workflow": wf, "mode": mode, "seed": a.seed,
        "instruction": task.instruction_templates[0], "description": task.description or task.summary,
        "subtasks": [s.get("name") if isinstance(s, dict) else str(s) for s in task.subtasks],
        "embodiment": task.embodiments[0], "source": "i4h-workflows", "hdf5": str(h5), "episodes": []}
with h5py.File(h5, "r") as f:
    demos = f["data"] if "data" in f else f
    for name in sorted(demos.keys()):
        g = demos[name]
        if not isinstance(g, h5py.Group):
            continue
        ep = {"name": name, "success": None, "cameras": [], "steps": None}
        for key in ("success", "is_success"):
            if key in g.attrs:
                ep["success"] = bool(np.asarray(g.attrs[key]).item())
        lowdim = {}

        def visit(path, d):
            if not isinstance(d, h5py.Dataset):
                return
            shp = d.shape
            if len(shp) == 4 and shp[-1] in (1, 3, 4) and shp[1] >= 32 and shp[2] >= 32:   # T,H,W,C images
                cam = path.replace("/", ".")
                if "depth" in cam or "seg" in cam:
                    return
                mp4 = out / f"{name}__{cam}.mp4"
                write_mp4(d[()], mp4)
                ep["cameras"].append(mp4.name)
            elif len(shp) >= 1 and d.dtype.kind in "fiub" and np.prod(shp) < 5_000_000:
                lowdim[path.replace("/", ".")] = d[()]
                if path.endswith("success") and ep["success"] is None and len(shp) >= 1:
                    ep["success"] = bool(np.asarray(d[()]).reshape(-1)[-1])
            ep["steps"] = ep["steps"] or (shp[0] if len(shp) else None)

        g.visititems(visit)
        np.savez_compressed(out / f"{name}__lowdim.npz", **lowdim)
        meta["episodes"].append(ep)
# i4h demo (rule-based) runs of some scenes are not scored by the scene's success term: say so, not "failed"
log = Path(h5).parent / "run.log"
unscored = log.exists() and "not scored by the scene's success term" in log.read_text(errors="ignore")
if unscored:
    for e in meta["episodes"]:
        e["success"], e["scored"] = None, False
meta["scored"] = not unscored
scored = [e["success"] for e in meta["episodes"] if e["success"] is not None]
meta["success"] = (bool(scored) and all(scored)) if scored else None
(out / "meta.json").write_text(json.dumps(meta, indent=2))
for e in meta["episodes"]:
    print(f"{task.id} {e['name']}: success={e['success']} steps={e['steps']} cameras={e['cameras']}")
print(out)
