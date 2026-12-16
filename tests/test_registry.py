import pytest

from scrubbench.core import registry
from scrubbench.core.schema import TaskSpec


def test_all_tracks_present():
    ids = {t.id for t in registry.all_tasks()}
    for prefix, n in (("H", 10), ("M", 10), ("T", 10), ("X", 4)):
        assert {f"{prefix}-{i:02d}" for i in range(1, n + 1)} <= ids


def test_ready_tasks_have_oracle_and_success():
    ready = registry.ready()
    assert ready
    for t in ready:
        # instruments, an i4h workflow, or (humanoid track) a carried object such as the tray
        assert t.oracle and t.success and (t.instruments or t.i4h.get("workflow") or t.track == "D"), t.id


def test_lookup_by_slug_and_name():
    t = registry.get("H-01")
    assert registry.get(t.slug) is t
    assert registry.get(t.name) is t
    with pytest.raises(KeyError):
        registry.get("Z-99")


def test_invalid_level_rejected():
    with pytest.raises(ValueError):
        TaskSpec(id="Q-01", name="q", track="A", level="L9", scene="s", summary="", embodiments=[],
                 instruction_templates=["x"])
