import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from scrubbench import __version__, paths
from scrubbench.data.video import VideoWriter


def episode_root(task_slug, mode):
    return paths.data_root() / "raw" / task_slug / mode


class EpisodeRecorder:
    def __init__(self, task, mode, seed, index, fps, cameras, instruction, extra=None):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.dir = episode_root(task.slug, mode) / f"ep{index:05d}_s{seed}_{stamp}"
        self.tmp = self.dir.with_name(self.dir.name + ".partial")
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.task, self.mode, self.seed, self.index, self.fps = task, mode, seed, index, fps
        self.instruction = instruction
        self.cols = {}
        self.writers = {}
        self.camera_sizes = cameras
        self.extra = extra or {}
        self.t0 = time.time()

    def add(self, frame, images):
        for k, v in frame.items():
            self.cols.setdefault(k, []).append(np.asarray(v))
        for name, img in images.items():
            if img is None:
                continue
            if name not in self.writers:
                h, w = img.shape[:2]
                self.writers[name] = VideoWriter(self.tmp / f"{name}.mp4", self.fps, (w, h))
            self.writers[name].write(img)

    def __len__(self):
        return len(next(iter(self.cols.values()), []))

    def discard(self):
        for w in self.writers.values():
            w.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def save(self, success, metrics, events, versions):
        counts = {k: w.close() for k, w in self.writers.items()}
        np.savez_compressed(self.tmp / "lowdim.npz", **{k: np.stack(v) for k, v in self.cols.items()})
        meta = {
            "scrubbench_version": __version__, "task_id": self.task.id, "task": self.task.slug,
            "level": self.task.level, "track": self.task.track, "mode": self.mode, "seed": self.seed,
            "episode_index": self.index, "instruction": self.instruction, "fps": self.fps,
            "num_frames": len(self), "video_frames": counts, "success": bool(success),
            "metrics": metrics, "events": events, "versions": versions,
            "wall_time_s": round(time.time() - self.t0, 2), **self.extra,
        }
        (self.tmp / "meta.json").write_text(json.dumps(meta, indent=1, default=_json))
        os.replace(self.tmp, self.dir)
        return self.dir


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def next_index(task_slug, mode):
    root = episode_root(task_slug, mode)
    if not root.exists():
        return 0
    idx = [int(p.name[2:7]) for p in root.iterdir() if p.name.startswith("ep") and not p.name.endswith(".partial")]
    return max(idx) + 1 if idx else 0


def list_episodes(task_slug=None):
    root = paths.data_root() / "raw"
    out = []
    if not root.exists():
        return out
    for task_dir in sorted(root.iterdir()):
        if task_slug and task_dir.name != task_slug:
            continue
        for mode_dir in sorted(p for p in task_dir.iterdir() if p.is_dir()):
            for ep in sorted(mode_dir.iterdir()):
                if ep.is_dir() and (ep / "meta.json").exists():
                    out.append(ep)
    return out
