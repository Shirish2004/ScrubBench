import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from scrubbench import __version__, paths
from scrubbench.data.video import VideoWriter


def episode_root(task_slug, mode, tree="raw"):
    """raw/ holds accepted episodes only; failures/ holds rejected ones kept for debugging (--keep-failures)."""
    return paths.data_root() / tree / task_slug / mode


def staging_root():
    return paths.data_root() / "raw" / ".staging"


class EpisodeRecorder:
    def __init__(self, task, mode, seed, index, fps, cameras, instruction, extra=None):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.name = f"ep{index:05d}_s{seed}_{stamp}"
        self.dir = episode_root(task.slug, mode) / self.name
        # written under raw/.staging and moved into raw/ only once the episode passed the strict gate, so a crash
        # never leaves a partial episode in raw/
        self.tmp = staging_root() / f"{task.slug}__{mode}__{self.name}"
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.task, self.mode, self.seed, self.index, self.fps = task, mode, seed, index, fps
        self.instruction = instruction
        self.cols = {}
        self.writers = {}
        self.camera_sizes = cameras
        self.extra = extra or {}
        self.dense = {}
        self.instance_labels = {}
        self.t0 = time.time()

    def add(self, frame, images, annotations=None):
        for k, v in frame.items():
            self.cols.setdefault(k, []).append(np.asarray(v))
        for cam, kinds in (annotations or {}).items():
            for kind, data in kinds.items():
                self._annotation(cam, kind, data)
        for name, img in images.items():
            if img is None:
                continue
            if name not in self.writers:
                h, w = img.shape[:2]
                self.writers[name] = VideoWriter(self.tmp / f"{name}.mp4", self.fps, (w, h))
            self.writers[name].write(img)

    def _annotation(self, cam, kind, data):
        d = self.tmp / "annotations"
        d.mkdir(exist_ok=True)
        if kind in ("bbox2d", "skeleton"):
            with open(d / f"{cam}_{kind}.jsonl", "a") as f:
                f.write(json.dumps(data or [], default=_json) + "\n")
            return
        store = self.dense.setdefault((cam, kind), [])
        if kind == "depth":
            store.append(None if data is None else np.clip(np.asarray(data) * 1000.0, 0, 65535).astype(np.uint16))
        elif kind == "instance":
            store.append(None if not data or data["ids"] is None else data["ids"].astype(np.uint32))
            if data:
                self.instance_labels.setdefault(cam, {}).update({int(k): v for k, v in data["labels"].items()})

    def _flush_dense(self):
        d = self.tmp / "annotations"
        for (cam, kind), frames in self.dense.items():
            ok = [f for f in frames if f is not None]
            if not ok:
                continue
            shape = ok[0].shape
            arr = np.stack([f if f is not None and f.shape == shape else np.zeros(shape, ok[0].dtype) for f in frames])
            if kind == "depth":
                np.savez_compressed(d / f"{cam}_depth_mm.npz", depth_mm=arr)
            else:
                np.savez_compressed(d / f"{cam}_instance.npz", ids=arr)
                (d / f"{cam}_instance_labels.json").write_text(
                    json.dumps(self.instance_labels.get(cam, {}), indent=1, default=_json))

    def __len__(self):
        return len(next(iter(self.cols.values()), []))

    def discard(self):
        for w in self.writers.values():
            w.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def save(self, success, metrics, events, versions, promote=True):
        """Write the episode into staging; with promote, move it to raw/ at once (else call promote() / discard())."""
        self.meta = self._write(success, metrics, events, versions)
        return self.promote() if promote else self.meta

    def promote(self, tree="raw"):
        dest = episode_root(self.task.slug, self.mode, tree) / self.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if tree != "raw":
            self.meta["success"] = False
            (self.tmp / "meta.json").write_text(json.dumps(self.meta, indent=1, default=_json))
        os.replace(self.tmp, dest)
        self.dir = dest
        return dest

    def _write(self, success, metrics, events, versions):
        counts = {k: w.close() for k, w in self.writers.items()}
        self._flush_dense()
        np.savez_compressed(self.tmp / "lowdim.npz", **{k: np.stack(v) for k, v in self.cols.items()})
        segs = []
        if "subtask" in self.cols:
            from scrubbench.data import language

            segs = language.subtask_segments(self.task, self.cols["subtask"], self.extra.get("params"))
        meta = {
            "scrubbench_version": __version__, "task_id": self.task.id, "task": self.task.slug,
            "level": self.task.level, "track": self.task.track, "mode": self.mode, "seed": self.seed,
            "episode_index": self.index, "instruction": self.instruction, "fps": self.fps,
            "num_frames": len(self), "video_frames": counts, "success": bool(success),
            "metrics": metrics, "events": events, "versions": versions,
            "wall_time_s": round(time.time() - self.t0, 2), "subtask_segments": segs, **self.extra,
        }
        try:                                   # dense per-step telemetry + episode summary (never blocks a save)
            from scrubbench.metrics import telemetry

            per_step, summary = telemetry.compute({k: np.stack(v) for k, v in self.cols.items()}, meta)
            summary["train_quality_ok"] = telemetry.quality_filter(summary)
            np.savez_compressed(self.tmp / "telemetry.npz", **per_step)
            meta["telemetry"] = summary
        except Exception as exc:               # noqa: BLE001
            meta["telemetry_error"] = repr(exc)
        (self.tmp / "meta.json").write_text(json.dumps(meta, indent=1, default=_json))
        return meta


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
    fails = episode_root(task_slug, mode, "failures")
    if fails.exists():                         # keep indices unique across raw/ and failures/
        idx += [int(p.name[2:7]) for p in fails.iterdir() if p.name.startswith("ep")]
    return max(idx) + 1 if idx else 0


def list_episodes(task_slug=None):
    root = paths.data_root() / "raw"
    out = []
    if not root.exists():
        return out
    for task_dir in sorted(root.iterdir()):
        if task_dir.name.startswith(".") or (task_slug and task_dir.name != task_slug):
            continue
        for mode_dir in sorted(p for p in task_dir.iterdir() if p.is_dir()):
            for ep in sorted(mode_dir.iterdir()):
                if ep.is_dir() and (ep / "meta.json").exists():
                    out.append(ep)
    return out
