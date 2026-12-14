import numpy as np

from scrubbench.tasks.predicates import evaluate, in_container, in_slot, on_region
from scrubbench.utils.se3 import axis_angle, make_T

H01 = {"correct_instrument": True, "handle_in_receiving_zone_mm": 40, "handle_toward_palm_deg_max": 30,
       "released_after_receiver_closed": True, "dropped": False}


def _ok():
    return {"requested": "scissors", "delivered": "scissors", "transfer_pos_err_mm": 12.0,
            "transfer_axis_err_deg": 8.0, "receiver_closed": True, "release_before_closure": False, "dropped": False}


def test_handover_pass():
    ok, checks = evaluate(H01, _ok())
    assert ok and all(checks.values())


def test_handover_near_miss_position():
    o = _ok()
    o["transfer_pos_err_mm"] = 42.0
    ok, checks = evaluate(H01, o)
    assert not ok and not checks["handle_in_receiving_zone_mm"]


def test_handover_near_miss_angle():
    o = _ok()
    o["transfer_axis_err_deg"] = 31.0
    assert not evaluate(H01, o)[0]


def test_handover_fail_wrong_instrument_and_early_release():
    o = _ok()
    o["delivered"] = "needle_driver"
    assert not evaluate(H01, o)[0]
    o = _ok()
    o["release_before_closure"] = True
    assert not evaluate(H01, o)[0]


def test_slot_predicate_tolerances():
    slot = make_T(p=[1.0, 2.0, 0.8])
    assert in_slot(make_T(p=[1.005, 2.0, 0.81]), slot)
    assert not in_slot(make_T(p=[1.02, 2.0, 0.8]), slot)
    assert not in_slot(make_T(axis_angle([1, 0, 0], np.radians(20)), [1.0, 2.0, 0.8]), slot)


def test_region_and_container():
    lying = make_T(axis_angle([0, 1, 0], np.pi / 2), [0.0, 0.0, 0.91])
    assert on_region(lying, 0.2, [0.1, 0.0], 30, 0.9)
    assert not on_region(lying, 0.2, [0.2, 0.0], 30, 0.9)
    upright = make_T(p=[0.0, 0.0, 0.8])
    assert in_container(upright, 0.15, [0.0, 0.0], [0.06, 0.06], 0.75, 0.95)
    assert not in_container(upright, 0.15, [0.1, 0.0], [0.06, 0.06], 0.75, 0.95)


def test_sterile_crossings():
    assert evaluate({"sterile_crossings_max": 0}, {"sterile_crossings": 0})[0]
    assert not evaluate({"sterile_crossings_max": 0}, {"sterile_crossings": 3})[0]
