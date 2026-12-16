import numpy as np

from scrubbench.metrics import telemetry


def _episode(T=60):
    t = np.arange(T)
    tcp = np.zeros((T, 7), np.float32)
    tcp[:, 0] = np.linspace(0, 0.3, T)          # straight line: path efficiency 1
    tcp[:, 3] = 1.0
    sub = np.where(t < 20, 1, np.where(t < 40, 3, 5)).astype(np.int16)
    state = np.zeros((T, 7), np.float32)
    state[:, 6] = np.where(t < 50, 0.0, 1.0)
    return {"subtask": sub, "privileged.robot_tcp": tcp, "observation.state": state,
            "observation.ee_pose": tcp, "action.ee": np.concatenate([tcp[:, :3], np.zeros((T, 7))], 1),
            "timestamp": (t / 20).astype(np.float32)}, {"fps": 20, "success": True, "task_id": "H-01", "params": {}}


def test_progress_and_quality():
    z, meta = _episode()
    per, s = telemetry.compute(z, meta, safety=False)
    assert per["subtask_progress"][19] == 1.0 and per["subtask_progress"][20] < 0.1
    assert per["steps_to_go_norm"][-1] == 0 and per["steps_to_go_norm"][0] == -1
    assert [x[0] for x in s["subtask_transition_steps"]] == [1, 3, 5]
    assert abs(s["path_efficiency_ratio"] - 1.0) < 1e-3
    assert s["action_tracking_error_mm_max"] < 20
    assert telemetry.quality_filter(s)


def test_failure_has_no_progress_to_go():
    z, meta = _episode()
    meta["success"] = False
    per, s = telemetry.compute(z, meta, safety=False)
    assert np.isnan(per["steps_to_go_norm"]).all() and s["time_to_completion_s"] is None
