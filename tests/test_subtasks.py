from scrubbench.core import registry
from scrubbench.tasks import subtasks


def test_every_ready_task_has_a_plan():
    for t in registry.ready():
        assert t.phases, t.id
        for s in t.phases:
            assert s.name


def test_describe_fills_parameters():
    txt = subtasks.describe(1, {"instrument": "needle_driver"})
    assert "needle driver" in txt
    lines = subtasks.plan_text("handover", {"instrument": "scissors"})
    assert lines[0].startswith("1. ") and "Mayo scissors" in lines[0]


def test_segments():
    assert subtasks.segments([0, 0, 1, 1, 1, 2, 1]) == [(0, 0, 1), (1, 2, 4), (2, 5, 5), (1, 6, 6)]


def test_robot_status_table():
    t = registry.get("H-01")
    assert t.robot_status("piper")[0] == "ready"
    assert t.robot_status("unknown_robot")[0] == "unsupported"
