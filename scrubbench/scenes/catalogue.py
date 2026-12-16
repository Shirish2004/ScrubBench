"""Catalogue entries for procedural instruments, computed without USD so tests and planners can use them."""


def syringe(cap_len=0.028, barrel_len=0.085, barrel_r=0.0085, plunger_len=0.042, mass=0.022, **_):
    L = cap_len + barrel_len + 0.003 + plunger_len + 0.003
    return {"size_xyz_m": [0.032, 2 * barrel_r, L], "mass_kg": mass,
            "grasp": {"z_range": [cap_len + 0.012, cap_len + barrel_len - 0.01],
                      "site": [0.0, 0.0, cap_len + 0.6 * barrel_len]}}


ENTRIES = {"syringe": syringe}


def entry(builder, params):
    if builder not in ENTRIES:
        raise KeyError(f"builder {builder} has no catalogue entry; add one to scrubbench/scenes/catalogue.py")
    return ENTRIES[builder](**(params or {}))
