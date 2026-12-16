"""Catalogue entries for procedural instruments, computed without USD so tests and planners can use them."""


def syringe(cap_len=0.028, barrel_len=0.085, barrel_r=0.0085, plunger_len=0.042, mass=0.022, **_):
    L = cap_len + barrel_len + 0.003 + plunger_len + 0.003
    return {"size_xyz_m": [0.032, 2 * barrel_r, L], "mass_kg": mass,
            "grasp": {"z_range": [cap_len + 0.012, cap_len + barrel_len - 0.01],
                      "site": [0.0, 0.0, cap_len + 0.6 * barrel_len]}}


def ring_instrument(length=0.16, jaw_len=0.05, ring_r=0.011, shank_w=0.008, jaw_w=0.006, thickness=0.004, mass=0.035,
                    **_):
    """Grasp on the shank, from just above the box joint to just below the rings."""
    z0 = jaw_len + 0.012
    z1 = length - 2 * ring_r - 0.006
    return {"size_xyz_m": [2 * (2 * ring_r + 0.001), thickness + 0.002, length], "mass_kg": mass,
            "grasp": {"z_range": [z0, z1], "site": [0.0, 0.0, 0.5 * (z0 + z1)]}}


def gauze_roll(length=0.07, radius=0.012, mass=0.008, **_):
    return {"size_xyz_m": [2 * radius, 2 * radius, length], "mass_kg": mass,
            "grasp": {"z_range": [0.35 * length, 0.85 * length], "site": [0.0, 0.0, 0.6 * length]}}


def ultrasound_probe(length=0.15, body=(0.034, 0.026), head=(0.050, 0.020), head_len=0.025, mass=0.12, **_):
    return {"size_xyz_m": [head[0], max(body[1], head[1]), length], "mass_kg": mass,
            "grasp": {"z_range": [head_len + 0.015, length - 0.035], "site": [0.0, 0.0, head_len + 0.045]}}


def builder_params(name):
    """Default builder parameters of the catalogue's procedural instruments (for layouts)."""
    return INSTRUMENTS[name]


# procedural instruments for the extended pool (H-17), the swab (T-14) and the probe (H-19)
INSTRUMENTS = {
    "metzenbaum_scissors": {"builder": "ring_instrument", "params": {"length": 0.18, "jaw_len": 0.06, "jaw_w": 0.005,
                                                                    "curved": True, "mass": 0.035}},
    "kelly_clamp": {"builder": "ring_instrument", "params": {"length": 0.14, "jaw_len": 0.045, "jaw_w": 0.007,
                                                            "shank_w": 0.009, "curved": True, "mass": 0.045}},
    "towel_clip": {"builder": "ring_instrument", "params": {"length": 0.12, "jaw_len": 0.035, "jaw_w": 0.004,
                                                           "ring_r": 0.010, "mass": 0.030}},
    "gauze_roll": {"builder": "gauze_roll", "params": {}},
    "ultrasound_probe": {"builder": "ultrasound_probe", "params": {}},
}

ENTRIES = {"syringe": syringe, "ring_instrument": ring_instrument, "gauze_roll": gauze_roll,
           "ultrasound_probe": ultrasound_probe}


def entry(builder, params):
    if builder not in ENTRIES:
        raise KeyError(f"builder {builder} has no catalogue entry; add one to scrubbench/scenes/catalogue.py")
    return ENTRIES[builder](**(params or {}))
