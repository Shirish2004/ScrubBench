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
        nav = t.oracle in ("go_to_station", "walk_to_station")       # navigation tasks carry nothing
        assert t.oracle and t.success and (t.instruments or t.i4h.get("workflow") or t.track == "D" or nav), t.id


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


def test_aliases_resolve_to_the_stored_id():
    assert registry.get("T-12").id == "M-05"
    assert registry.get("t-13").id == "M-06"
    assert registry.get("M-05").track == "C"


def test_status_words_and_yield_targets():
    assert registry.get("H-05").status == "ready-low-yield"
    assert registry.get("H-05") in registry.runnable() and registry.get("H-05") not in registry.ready()
    assert registry.get("H-01").target_yield == 0.95          # fixed-arm default by level
    assert registry.get("M-14").target_yield == 0.95          # explicit mobile target
    assert registry.get("I-05").target_yield is None
    for t in registry.all_tasks():
        assert "g1_revo2" not in t.embodiments and "g1_revo2" not in t.robots, t.id


def test_difficulty_profiles_and_excluded_pool():
    t = registry.get("H-09")
    assert t.success_for("standard")["handle_in_receiving_zone_mm"] == 25
    assert t.success_for("easy")["handle_in_receiving_zone_mm"] == 40
    assert t.success_for("hard") == t.success                  # no profile: the base block
    h05 = registry.get("H-05")
    assert "angled_tweezers" not in h05.pool("standard") and "angled_tweezers" in h05.pool("easy")


def test_legacy_g1_and_neo_variants():
    t = registry.get("X-01")
    assert t.robot_status("g1")[0] == "legacy" and t.robot_status("neo")[0] == "planned"


def test_invalid_difficulty_rejected():
    with pytest.raises(ValueError):
        TaskSpec(id="Q-02", name="q", track="A", level="L1", scene="s", summary="", embodiments=[],
                 instruction_templates=["x"], difficulty={"medium": {}})
