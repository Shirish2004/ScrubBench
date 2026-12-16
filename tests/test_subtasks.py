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


def test_each_step_names_its_own_instrument_and_target():
    lines = subtasks.plan_text("sort", {"items": ["scalpel_handle", "adson_forceps"],
                                        "item_targets": {"scalpel_handle": "sharps basket",
                                                         "adson_forceps": "blunt-instrument basket"}})
    assert "scalpel" in lines[2] and "sharps basket" in lines[2]
    assert "Adson forceps" in lines[3] and "blunt-instrument basket" in lines[5]
    assert not any("Mayo tray" in x for x in lines)
    seq = subtasks.plan_text("handover_sequence", {"sequence": ["scissors", "needle_driver", "scalpel_handle"]})
    assert "Mayo scissors" in seq[5] and "needle driver" in seq[7]     # take back the first, then fetch the next
    assert "sharps container" in subtasks.plan_text("sharps", {"instrument": "scalpel_handle"})[2]


def test_segments_text_follows_the_items():
    from scrubbench.data import language

    t = registry.get("T-08")
    col = [1, 1, 2, 8, 8, 1, 2, 2, 8, 14]
    segs = language.subtask_segments(t, col, {"items": ["scalpel_handle", "needle_driver"],
                                              "item_targets": {"scalpel_handle": "sharps basket",
                                                               "needle_driver": "blunt-instrument basket"}})
    assert "sharps basket" in segs[2]["instruction"] and "needle driver" in segs[3]["instruction"]
