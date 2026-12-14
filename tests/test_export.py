import json

import numpy as np
import pytest

from scrubbench.core import registry
from scrubbench.data.episode import EpisodeRecorder

pa = pytest.importorskip("pyarrow")


def _record(task, idx, n, instructions):
    rec = EpisodeRecorder(task, "scripted", idx, idx, 20, ("scene",), instructions[0], extra={})
    rng = np.random.default_rng(idx)
    for t in range(n):
        frame = {"observation.state": rng.normal(size=7), "observation.ee_pose": rng.normal(size=7),
                 "action": rng.normal(size=7), "action.ee": rng.normal(size=10),
                 "privileged.instrument_poses": rng.normal(size=(7, 7)), "subtask": np.int16(t // 5),
                 "intervention": np.int8(0), "timestamp": np.float32(t / 20),
                 "instruction_id": np.int16(min(t // (n // len(instructions)), len(instructions) - 1))}
        rec.add(frame, {"scene": np.full((36, 64, 3), t * 4 % 255, np.uint8)})
    rec.extra["instructions"] = instructions
    return rec.save(True, {}, [], {})


def test_export_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("SCRUBBENCH_DATA", str(tmp_path))
    from scrubbench.data.lerobot_export import export

    task = registry.get("H-08")
    _record(task, 0, 30, ["pass the scissors", "no, give me the needle driver"])
    _record(task, 1, 20, ["pass the scissors"])
    out = export(tmp_path / "raw", tmp_path / "ds", "t/ds")
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v3.0"
    assert info["total_episodes"] == 2 and info["total_frames"] == 50 and info["total_tasks"] == 2
    assert not any(k.startswith("privileged.") for k in info["features"])
    import pyarrow.parquet as pq

    data = pq.read_table(out / "data" / "chunk-000" / "file-000.parquet").to_pydict()
    assert data["index"] == list(range(50))
    assert set(data["task_index"][:30]) == {0, 1} and set(data["task_index"][30:]) == {0}
    eps = pq.read_table(out / "meta" / "episodes" / "chunk-000" / "file-000.parquet").to_pydict()
    assert eps["videos/observation.images.scene/from_timestamp"] == [0.0, 1.5]
    assert (out / "videos" / "observation.images.scene" / "chunk-000" / "file-000.mp4").stat().st_size > 0


def test_export_privileged_opt_in(tmp_path, monkeypatch):
    monkeypatch.setenv("SCRUBBENCH_DATA", str(tmp_path))
    from scrubbench.data.lerobot_export import export

    _record(registry.get("H-01"), 0, 10, ["scalpel, please"])
    out = export(tmp_path / "raw", tmp_path / "ds", "t/ds", privileged=True)
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["features"]["privileged.instrument_poses"]["shape"] == [49]
