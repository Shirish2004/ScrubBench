"""Grid video of the latest episode of every task: one tile per task (scene camera, or the first camera found),
labelled with the task id and the outcome, all tiles looping to the longest clip.

    .pixi/envs/default/bin/python scripts/demo_grid.py --out build/demos_latest/all_tasks_grid.mp4 [--since 20261216-04]
"""

import argparse
import json
import math
import subprocess
from pathlib import Path

from scrubbench import paths

p = argparse.ArgumentParser()
p.add_argument("--raw", default=None)
p.add_argument("--out", default=str(paths.build_dir() / "demos_latest" / "all_tasks_grid.mp4"))
p.add_argument("--since", default="", help="only episodes whose folder stamp is >= this (YYYYMMDD-HHMM)")
p.add_argument("--camera", default="scene")
p.add_argument("--cols", type=int, default=5)
p.add_argument("--tile", default="384x216")
a = p.parse_args()

raw = Path(a.raw) if a.raw else paths.data_root() / "raw"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
latest = {}
for meta in raw.glob("*/*/ep*/meta.json"):
    stamp = meta.parent.name.split("_")[-1]
    if a.since and stamp < a.since:
        continue
    m = json.loads(meta.read_text())
    key = m.get("task_id") or meta.parents[2].name
    if key not in latest or stamp > latest[key][0]:
        latest[key] = (stamp, meta.parent, m)

tiles = []
for key in sorted(latest):
    stamp, d, m = latest[key]
    vid = d / f"{a.camera}.mp4"
    if not vid.exists():
        vids = sorted(d.glob("*.mp4"))
        if not vids:
            continue
        vid = vids[0]
    tiles.append((key, vid, bool(m.get("success")), m.get("instruction", "")))
if not tiles:
    raise SystemExit(f"no episodes under {raw}")

w, h = map(int, a.tile.split("x"))
cols = min(a.cols, len(tiles))
rows = math.ceil(len(tiles) / cols)
ff = str(paths.ROOT / ".pixi" / "envs" / "default" / "bin" / "ffmpeg")
args, filt = [], []
for i, (key, vid, ok, instr) in enumerate(tiles):
    args += ["-stream_loop", "-1", "-i", str(vid)]
    label = f"{key} {'OK' if ok else 'FAIL'}".replace(":", "\\:")
    sub = instr[:48].replace(":", "\\:").replace("'", "")
    filt.append(f"[{i}:v]fps=20,scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,"
                f"drawtext=fontfile={FONT}:text='{label}':x=8:y=8:fontsize=18:fontcolor={'white' if ok else 'red'}"
                f":box=1:boxcolor=black@0.55,drawtext=fontfile={FONT}:text='{sub}':x=8:y=h-26:fontsize=13"
                f":fontcolor=white:box=1:boxcolor=black@0.5[t{i}]")
blank = len(tiles)
pad = rows * cols - len(tiles)
for j in range(pad):
    filt.append(f"color=c=black:s={w}x{h}:r=20[b{j}]")
names = [f"[t{i}]" for i in range(len(tiles))] + [f"[b{j}]" for j in range(pad)]
layout = "|".join(f"{(k % cols) * w}_{(k // cols) * h}" for k in range(rows * cols))
filt.append("".join(names) + f"xstack=inputs={rows * cols}:layout={layout}[out]")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
cmd = [ff, "-y", "-v", "error", *args, "-filter_complex", ";".join(filt), "-map", "[out]", "-t", "30",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", a.out]
subprocess.run(cmd, check=True)
print(f"{len(tiles)} tasks -> {a.out}")
for key, vid, ok, _ in tiles:
    print(f"  {key:6s} {'OK  ' if ok else 'FAIL'} {vid.parent}")
