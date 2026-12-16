import numpy as np

from scrubbench.utils.se3 import angle_between


def in_box(p, lo, hi):
    p = np.asarray(p, float)
    return bool(np.all(p >= lo) and np.all(p <= hi))


def in_slot(inst_T, slot_T, xy_mm=12.0, z_mm=20.0, tilt_deg=12.0):
    d = inst_T[:3, 3] - slot_T[:3, 3]
    return bool(np.linalg.norm(d[:2]) * 1000 <= xy_mm and abs(d[2]) * 1000 <= z_mm
                and angle_between(inst_T[:3, 2], [0, 0, 1]) <= tilt_deg)


def centre_of(inst_T, length):
    return (inst_T @ np.array([0, 0, length / 2, 1.0]))[:3]


def on_region(inst_T, length, target, tol_mm, surface_z, z_tol=0.04):
    c = centre_of(inst_T, length)
    return bool(np.linalg.norm(c[:2] - np.asarray(target)[:2]) * 1000 <= tol_mm and abs(c[2] - surface_z) <= z_tol)


def in_container(inst_T, length, centre, half_xy, z_lo, z_hi):
    c = centre_of(inst_T, length)
    return bool(np.all(np.abs(c[:2] - np.asarray(centre)[:2]) <= np.asarray(half_xy)) and z_lo <= c[2] <= z_hi)


def evaluate(spec_success, outcome):
    checks = {}
    for key, want in spec_success.items():
        if key == "correct_instrument":
            checks[key] = outcome.get("delivered") == outcome.get("requested")
        elif key == "handle_in_receiving_zone_mm":
            v = outcome.get("transfer_pos_err_mm")
            checks[key] = v is not None and v <= want
        elif key == "handle_toward_palm_deg_max":
            v = outcome.get("transfer_axis_err_deg")
            checks[key] = v is not None and v <= want
        elif key == "released_after_receiver_closed":
            checks[key] = bool(outcome.get("receiver_closed")) and not outcome.get("release_before_closure", False)
        elif key in ("dropped", "dropped_outside"):
            checks[key] = bool(outcome.get(key, False)) == bool(want)
        elif key == "sterile_crossings_max":
            checks[key] = outcome.get("sterile_crossings", 0) <= want
        elif key in ("target_tolerance_mm", "goal_tolerance_m"):
            continue
        else:
            checks[key] = bool(outcome.get(key, False)) == bool(want)
    return all(checks.values()) if checks else False, checks
