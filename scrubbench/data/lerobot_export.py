import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from scrubbench.data.video import ffmpeg_bin, read_frames
from scrubbench.log import log

POLICY_KEYS = {
    "observation.state": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper_opening"],
    "observation.ee_pose": ["x", "y", "z", "qw", "qx", "qy", "qz"],
    "action": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper_opening"],
    "action.ee": ["x", "y", "z", "r0", "r1", "r2", "r3", "r4", "r5", "gripper_opening"],
}
AUX_KEYS = {"subtask": "int64", "intervention": "int64"}
PRIVILEGED_PREFIX = "privileged."
CHUNK = 1000


def _policy_names(meta):
    """Feature names from the episode's embodiment (meta.json state_names), Piper names as the fallback."""
    names = dict(POLICY_KEYS)
    st = meta.get("state_names")
    if st:
        names["observation.state"] = list(st)
        names["action"] = list(st)
        names["action.ee"] = POLICY_KEYS["action.ee"][:9] + st[len(st) - 1:] if st[-1] == "gripper_opening" else POLICY_KEYS["action.ee"][:9]
    return names


def find_episodes(raw_root, tasks=None, modes=("scripted", "teleop"), only_success=True):
    out = []
    for task_dir in sorted(Path(raw_root).iterdir()):
        if not task_dir.is_dir() or task_dir.name.startswith("."):      # .staging holds unfinished episodes
            continue
        for mode in modes:
            for ep in sorted((task_dir / mode).glob("ep*")):
                if ep.name.endswith(".partial") or not (ep / "meta.json").exists():
                    continue
                meta = json.loads((ep / "meta.json").read_text())
                if tasks and meta["task_id"] not in tasks and meta["task"] not in tasks:
                    continue
                if only_success and not meta["success"]:
                    continue
                out.append((ep, meta))
    return out


def _stats(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    return {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0), "count": np.array([len(x)])}


def _image_stats(path, every=10):
    frames = [f for i, f in enumerate(read_frames(path)) if i % every == 0]
    x = np.stack(frames).astype(np.float64) / 255.0
    x = x.transpose(0, 3, 1, 2)
    red = lambda f: f(x, axis=(0, 2, 3)).reshape(3, 1, 1)
    return {"min": red(np.min), "max": red(np.max), "mean": red(np.mean), "std": red(np.std), "count": np.array([len(x)])}


def _merge(stats):
    n = np.array([s["count"][0] for s in stats], dtype=np.float64)
    w = n / n.sum()
    shape = stats[0]["mean"].shape
    wr = w.reshape((-1,) + (1,) * len(shape))
    means = np.stack([s["mean"] for s in stats])
    mean = (wr * means).sum(0)
    var = (wr * (np.stack([s["std"] for s in stats]) ** 2 + (means - mean) ** 2)).sum(0)
    return {"min": np.min([s["min"] for s in stats], 0), "max": np.max([s["max"] for s in stats], 0),
            "mean": mean, "std": np.sqrt(var), "count": np.array([int(n.sum())])}


def _tolist(d):
    return {k: {s: v.tolist() for s, v in st.items()} for k, st in d.items()}


def _concat_videos(paths, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{Path(p).resolve()}'\n" for p in paths))
    subprocess.run([ffmpeg_bin(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
    lst.unlink()


TELEMETRY_COLS = ("subtask_progress", "steps_to_go_norm", "pos_error_mm", "handle_axis_error_deg", "tip_exposure_deg",
                  "grasp_slip_mm", "finger_closure_ratio", "ee_speed", "ee_jerk", "action_tracking_error_mm",
                  "person_clearance_m", "time_to_collision_s", "sterile_clearance_m", "premature_release")


def export(raw_root, out, repo_id, tasks=None, modes=("scripted", "teleop"), cameras=None, privileged=False,
           only_success=True, overwrite=False, telemetry_cols=TELEMETRY_COLS):
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(out)
    eps = find_episodes(raw_root, tasks, modes, only_success)
    if not eps:
        raise SystemExit(f"no episodes under {raw_root} for {tasks or 'all tasks'}")
    if out.exists():
        if not overwrite:
            raise SystemExit(f"{out} exists; pass --overwrite")
        shutil.rmtree(out)
    cams = cameras or sorted(set.intersection(*[set(m["video_frames"]) for _, m in eps]))
    fps = eps[0][1]["fps"]
    log("start", f"exporting {len(eps)} episodes, cameras {cams}, fps {fps} → {out}")

    task_index = {}
    rows = {k: [] for k in ("index", "episode_index", "frame_index", "timestamp", "task_index")}
    feats = {}
    ep_rows = []
    ep_stats = []
    video_parts = {c: [] for c in cams}
    cursor = 0
    lengths = []
    for e, (ep, meta) in enumerate(eps):
        d = np.load(ep / "lowdim.npz")
        n = meta["num_frames"]
        instr = meta.get("instructions") or [meta["instruction"]]
        for s in instr:
            task_index.setdefault(s, len(task_index))
        iid = d["instruction_id"].astype(int) if "instruction_id" in d else np.zeros(n, int)
        tix = np.array([task_index[instr[i]] for i in iid], dtype=np.int64)
        rows["index"].append(np.arange(cursor, cursor + n, dtype=np.int64))
        rows["episode_index"].append(np.full(n, e, dtype=np.int64))
        rows["frame_index"].append(np.arange(n, dtype=np.int64))
        rows["timestamp"].append((np.arange(n) / fps).astype(np.float32))
        rows["task_index"].append(tix)
        st = {}
        for k in POLICY_KEYS:
            feats.setdefault(k, []).append(d[k].astype(np.float32))
            st[k] = _stats(d[k])
        for k in AUX_KEYS:
            if k in d:
                feats.setdefault(k, []).append(d[k].astype(np.int64))
                st[k] = _stats(d[k])
        if privileged:
            for k in d.files:
                if k.startswith(PRIVILEGED_PREFIX):
                    v = d[k].reshape(n, -1).astype(np.float32)
                    feats.setdefault(k, []).append(v)
                    st[k] = _stats(v)
        if telemetry_cols:                    # dense per-step telemetry (reward shaping, filtering, curricula)
            tf = ep / "telemetry.npz"
            if tf.exists():
                tel = dict(np.load(tf))
            else:
                from scrubbench.metrics import telemetry

                tel, summ = telemetry.compute(dict(d), meta)
                meta["telemetry"] = {**summ, "train_quality_ok": telemetry.quality_filter(summ)}
            for k in telemetry_cols:
                v = np.asarray(tel.get(k, np.full(n, np.nan)), np.float32)[:n]
                feats.setdefault(f"telemetry.{k}", []).append(v)
                st[f"telemetry.{k}"] = _stats(v)
        for c in cams:
            video_parts[c].append(ep / f"{c}.mp4")
            st[f"observation.images.{c}"] = _image_stats(ep / f"{c}.mp4")
        for k in ("index", "episode_index", "frame_index", "timestamp", "task_index"):
            st[k] = _stats(rows[k][-1])
        ep_stats.append(st)
        lengths.append(n)
        ep_rows.append({"episode_index": e, "tasks": list(dict.fromkeys(instr)), "length": n,
                        "dataset_from_index": cursor, "dataset_to_index": cursor + n,
                        "scrubbench/task_id": meta["task_id"], "scrubbench/mode": meta["mode"],
                        "scrubbench/seed": meta["seed"], "scrubbench/source": str(ep.name),
                        "scrubbench/task_description": meta.get("task_description", ""),
                        "scrubbench/plan": "\n".join(meta.get("plan", [])),
                        "scrubbench/scene_description": meta.get("scene_description", ""),
                        "scrubbench/subtask_segments": json.dumps(meta.get("subtask_segments", [])),
                        "scrubbench/telemetry": json.dumps(meta.get("telemetry", {}), default=float)})
        cursor += n

    data_dir = out / "data" / "chunk-000"
    data_dir.mkdir(parents=True)
    cols = {k: np.concatenate(v) for k, v in rows.items()}
    table = {}
    for k, v in feats.items():
        arr = np.concatenate(v)
        if arr.ndim == 1:
            table[k] = pa.array(arr)
        else:
            table[k] = pa.FixedSizeListArray.from_arrays(pa.array(arr.reshape(-1)), arr.shape[1])
    for k, v in cols.items():
        table[k] = pa.array(v)
    pq.write_table(pa.table(table), data_dir / "file-000.parquet")

    starts = np.cumsum([0] + lengths[:-1]) / fps
    for c in cams:
        _concat_videos(video_parts[c], out / "videos" / f"observation.images.{c}" / "chunk-000" / "file-000.mp4")

    meta_dir = out / "meta"
    (meta_dir / "episodes" / "chunk-000").mkdir(parents=True)
    import pandas as pd

    tasks_df = pd.DataFrame({"task_index": list(task_index.values())}, index=pd.Index(list(task_index), name="task"))
    tasks_df.to_parquet(meta_dir / "tasks.parquet")

    ep_table = {k: [r[k] for r in ep_rows] for k in ep_rows[0]}
    ep_table["data/chunk_index"] = [0] * len(eps)
    ep_table["data/file_index"] = [0] * len(eps)
    for c in cams:
        key = f"observation.images.{c}"
        ep_table[f"videos/{key}/chunk_index"] = [0] * len(eps)
        ep_table[f"videos/{key}/file_index"] = [0] * len(eps)
        ep_table[f"videos/{key}/from_timestamp"] = [float(s) for s in starts]
        ep_table[f"videos/{key}/to_timestamp"] = [float(s + n / fps) for s, n in zip(starts, lengths)]
    ep_table["meta/episodes/chunk_index"] = [0] * len(eps)
    ep_table["meta/episodes/file_index"] = [0] * len(eps)
    for k in ep_stats[0]:
        for s in ("min", "max", "mean", "std", "count"):
            ep_table[f"stats/{k}/{s}"] = [np.asarray(st[k][s]).tolist() for st in ep_stats]
    pd.DataFrame(ep_table).to_parquet(meta_dir / "episodes" / "chunk-000" / "file-000.parquet")

    agg = {k: _merge([st[k] for st in ep_stats]) for k in ep_stats[0]}
    (meta_dir / "stats.json").write_text(json.dumps(_tolist(agg), indent=1))

    features = {k: {"dtype": "float32", "shape": [len(v)], "names": v} for k, v in _policy_names(eps[0][1]).items()}
    for k, dt in AUX_KEYS.items():
        if k in feats:
            features[k] = {"dtype": dt, "shape": [1], "names": None}
    for k in feats:
        if k.startswith("telemetry."):
            features[k] = {"dtype": "float32", "shape": [1], "names": None}
    if privileged:
        for k, v in feats.items():
            if k.startswith(PRIVILEGED_PREFIX):
                features[k] = {"dtype": "float32", "shape": [v[0].shape[1]], "names": None}
    h, w = next(iter(read_frames(video_parts[cams[0]][0]))).shape[:2] if cams else (0, 0)
    for c in cams:
        features[f"observation.images.{c}"] = {
            "dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"],
            "info": {"video.height": h, "video.width": w, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                     "video.is_depth_map": False, "video.fps": fps, "video.channels": 3, "has_audio": False}}
    for k, dt in (("timestamp", "float32"), ("frame_index", "int64"), ("episode_index", "int64"),
                  ("index", "int64"), ("task_index", "int64")):
        features[k] = {"dtype": dt, "shape": [1], "names": None}
    info = {
        "codebase_version": "v3.0", "robot_type": eps[0][1].get("robot", "agilex_piper"), "total_episodes": len(eps),
        "total_frames": int(cursor), "total_tasks": len(task_index), "chunks_size": CHUNK,
        "data_files_size_in_mb": 100, "video_files_size_in_mb": 200, "fps": fps,
        "splits": {"train": f"0:{len(eps)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": features,
        "scrubbench": {"repo_id": repo_id, "tasks": sorted({m["task_id"] for _, m in eps}),
                       "privileged": privileged, "versions": eps[0][1].get("versions", {})},
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=1))
    log("done", f"{repo_id}: {len(eps)} episodes, {cursor} frames, {len(task_index)} instructions → {out}")
    return out
