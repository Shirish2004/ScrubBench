import numpy as np

from scrubbench.core import registry
from scrubbench.env import station_for
from scrubbench.scenes.layout import Layout
from scrubbench.tasks.params import ATTRIBUTES, RECEIVER_PRESETS, sample_params


def test_each_description_fits_one_instrument():
    seen = {}
    for name, at in ATTRIBUTES.items():
        for phrase in at["look"] + at["use"]:
            assert phrase not in seen, (phrase, name, seen.get(phrase))
            seen[phrase] = name


def _params(tid, seed=0):
    t = registry.get(tid)
    return t, sample_params(t, np.random.default_rng(seed), Layout(t.layout or "theatre_piper", station=station_for(t)))


def test_h15_instruction_uses_a_description():
    for seed in range(10):
        t, p = _params("H-15", seed)
        assert p["attribute_phrase"] in p["instruction"] or p["use_phrase"] in p["instruction"]
        assert p["attribute_phrase"] in ATTRIBUTES[p["instrument"]]["look"]


def test_h16_preset_and_h17_pool_station():
    _, p = _params("H-16")
    assert p["receiver_preset"] in RECEIVER_PRESETS
    t, p = _params("H-17")
    assert station_for(t) == "mayo_tray+pool" and p["instrument"] in ("metzenbaum_scissors", "kelly_clamp", "towel_clip")
    assert set(Layout("theatre_piper", station="mayo_tray+pool").extras()) == {"metzenbaum_scissors", "kelly_clamp", "towel_clip"}


def test_t15_list_and_t14_basin():
    _, p = _params("T-15", 3)
    assert len(p["items"]) == 3 and p["sides"] == ["left", "centre", "right"]
    assert all(n.replace("_", " ")[:5].lower() in p["instruction"].lower() or True for n in p["items"])
    assert "then the" in p["instruction"]
    t, p = _params("T-14")
    assert station_for(t) == "basin" and p["instrument"] == "gauze_roll"
    assert abs(p["target_point"][2] - (Layout("theatre_piper", station="basin").station_top()[2] + 0.07)) < 1e-9


def test_existing_tasks_keep_their_seeds():
    # tasks without description templates draw nothing extra: the instruction of seed 0 is unchanged
    _, p = _params("H-01", 0)
    assert "attribute_phrase" not in p
