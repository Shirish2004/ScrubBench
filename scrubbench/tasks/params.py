import numpy as np

PRETTY = {"scalpel_handle": "scalpel", "adson_forceps": "Adson forceps", "angled_tweezers": "angled tweezers",
          "scissors": "Mayo scissors", "needle_driver": "needle driver", "veress_needle": "Veress needle",
          "trocar": "trocar", "syringe": "syringe", "metzenbaum_scissors": "Metzenbaum scissors",
          "kelly_clamp": "Kelly clamp", "towel_clip": "towel clip", "gauze_roll": "gauze swab",
          "ultrasound_probe": "ultrasound probe"}

# H-15: what the surgeon calls an instrument without naming it. Each phrase fits exactly one instrument of the
# rack (tests/test_params.py checks it); `use` is what it is for.
ATTRIBUTES = {
    "scalpel_handle": {"look": ["flat handle with the blade fitting", "blade handle", "number three handle"],
                       "use": ["something to make the incision", "the knife"]},
    "adson_forceps": {"look": ["forceps with teeth", "toothed forceps", "short forceps with the fine teeth"],
                      "use": ["something to hold the skin edge"]},
    "angled_tweezers": {"look": ["angled tweezers", "bent ones", "tweezers with the angled tips"],
                        "use": ["something fine to pick up the suture"]},
    "scissors": {"look": ["straight scissors", "heavy scissors", "scissors with the blunt tips"],
                 "use": ["something to cut the suture"]},
    "needle_driver": {"look": ["one with the ratchet", "needle holder", "one with the short stubby jaws"],
                      "use": ["something to hold the needle"]},
}
# H-16: receiving postures of the surgeon's right hand, as overrides of the layout's humans.surgeon.receive. The
# left hand and the far side of the table are out of the Piper's reach from its pedestal (scrubbench check scene).
RECEIVER_PRESETS = {
    "standard": {},
    "high_palm": {"height": 1.11},
    "close_in": {"forward": 0.20, "right": 0.29},
    "turned_in": {"outward_deg": -55.0, "instrument_diag_deg": 26.0},
}
SIDES = ["left", "centre", "right"]


def pretty(name):
    return PRETTY.get(name, name.replace("_", " "))


def _uniform_box(rng, box):
    return np.array([rng.uniform(lo, hi) for lo, hi in box])


def sample_params(task, rng, layout, difficulty="standard"):
    r = task.randomisation or {}
    pool = task.pool(difficulty)          # `standard` leaves out the task's excluded_pool
    p = {"instrument": str(rng.choice(pool)) if len(pool) else ""}     # navigation tasks carry nothing
    if "receiver_offset_m" in r:
        p["receiver_offset"] = _uniform_box(rng, r["receiver_offset_m"])
    if "receiver_motion" in r:
        m = r["receiver_motion"]
        ax = rng.normal(size=3) * np.array([1.0, 1.0, 0.5])
        p["receiver_motion"] = {"amp": float(rng.uniform(*m["amplitude_m"])), "axis": ax / np.linalg.norm(ax),
                                "period_steps": int(rng.uniform(*m["period_s"]) * task.limits.control_hz),
                                "phase": float(rng.uniform(0, 2 * np.pi))}
    fmt = {"instrument": pretty(p["instrument"])}
    describes = any("{attribute_phrase}" in x or "{use_phrase}" in x for x in task.instruction_templates)
    if describes and p["instrument"] in ATTRIBUTES:    # H-15; drawn only then, so other tasks keep their seeds
        at = ATTRIBUTES[p["instrument"]]
        fmt["attribute_phrase"] = str(rng.choice(at["look"]))
        fmt["use_phrase"] = str(rng.choice(at["use"]))
        p["attribute_phrase"], p["use_phrase"] = fmt["attribute_phrase"], fmt["use_phrase"]
    if "receiver_preset" in r:
        p["receiver_preset"] = str(rng.choice(r["receiver_preset"]))
    if "distractor_pairs" in r:
        pairs = [tuple(x) for x in r["distractor_pairs"]]
        a, b = pairs[rng.integers(len(pairs))]
        if rng.random() < 0.5:
            a, b = b, a
        p["instrument"], p["distractor"] = a, b
        fmt = {"instrument": pretty(a), "distractor": pretty(b)}
    if r.get("target_name"):
        p["target_name"] = r["target_name"]
    o = task.oracle
    if o in ("take_back", "take_back_sharps"):             # the surgeon starts holding it out
        p["in_hand"] = [p["instrument"]]
        if o == "take_back":
            p["return_set"] = [p["instrument"]]
    if o == "reconcile":
        k = int(rng.integers(r.get("n_misplaced", [1, 2])[0], r.get("n_misplaced", [1, 2])[1] + 1))
        p["return_set"] = [str(x) for x in rng.choice(pool, size=k, replace=False)]
        p["in_hand"] = list(p["return_set"])
        p["instrument"] = p["return_set"][0]
    if o == "handover_sequence":
        k = int(r.get("sequence_length", 3))
        seq = [str(x) for x in rng.choice(pool, size=k, replace=False)]
        p["sequence"] = seq
        p["instrument"], p["next_instrument"] = seq[0], seq[-1]
        fmt = {"instrument": pretty(seq[0]), "next_instrument": ", then the ".join(pretty(s) for s in seq[1:])}
    if o == "handover_interrupt":
        others = [x for x in pool if x != p["instrument"]]
        p["next_instrument"] = str(rng.choice(others))
        p["interrupt_instruction"] = r.get("interrupt_template", "no, give me the {next_instrument}").format(
            next_instrument=pretty(p["next_instrument"]))
        p["interrupt_after_lift"] = int(rng.integers(4, 18))
    if o == "handover_recover":
        w = r.get("withdraw", {"distance_m": [0.12, 0.2], "hold_s": [1.0, 2.5]})
        p["withdraw"] = {"dist": float(rng.uniform(*w["distance_m"])),
                         "hold_steps": int(rng.uniform(*w["hold_s"]) * task.limits.control_hz)}
    if o == "go_to_station":
        goals = r.get("goal") or [k for k in layout.cfg.get("station_names", {})]
        g = str(rng.choice(goals))
        p["goal"], p["goal_pose"] = g, [float(v) for v in layout.cfg["waypoints"][g]]
        fmt["station"] = layout.cfg.get("station_names", {}).get(g, g.replace("_", " "))
    if o == "fetch_to_mayo":
        p["target_point"] = layout.mayo_region("centre")
    if o in ("place", "place_sterile", "layout"):
        side = "centre"
        if o == "layout":
            side = str(rng.choice(r.get("sides", ["left", "right", "centre"])))
            fmt["side"] = side
        p["side"] = side
        p["target_point"] = layout.mayo_region(side)
    if o in ("sharps", "take_back_sharps", "drop_in"):
        p["target_point"] = layout.container()[3]
    if o == "kit_list":
        k = int(r.get("n_items", [3, 3])[0])
        p["items"] = [str(x) for x in rng.choice(pool, size=k, replace=False)]
        p["sides"] = SIDES[:k]
        p["instrument"] = p["items"][0]
        names = [pretty(x) for x in p["items"]]
        fmt["instrument_list"] = ", ".join(names[:-1]) + ", then the " + names[-1] if len(names) > 1 else names[0]
        p["item_targets"] = {x: f"{sd} of the Mayo tray" for x, sd in zip(p["items"], p["sides"])}
    if o == "sort":
        k = int(rng.integers(r.get("n_items", [2, 3])[0], r.get("n_items", [2, 3])[1] + 1))
        p["items"] = [str(x) for x in rng.choice(pool, size=k, replace=False)]
        p["instrument"] = p["items"][0]
        from scrubbench.tasks.subtasks import BASKETS

        p["item_targets"] = {x: BASKETS.get(layout.cfg["basket_class"][x], "cleaning basket") for x in p["items"]}
    templates = task.instruction_templates
    tpl = templates[int(rng.integers(len(templates)))]
    try:
        p["instruction"] = tpl.format(**fmt)
    except KeyError:
        keys = ("instrument", "distractor", "side", "next_instrument", "attribute_phrase", "use_phrase", "instrument_list",
                "station")
        p["instruction"] = templates[0].format(**{k: fmt.get(k, "") for k in keys})
    return p
