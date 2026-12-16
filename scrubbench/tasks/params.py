import numpy as np

PRETTY = {"scalpel_handle": "scalpel", "adson_forceps": "Adson forceps", "angled_tweezers": "angled tweezers",
          "scissors": "Mayo scissors", "needle_driver": "needle driver", "veress_needle": "Veress needle",
          "trocar": "trocar", "syringe": "syringe"}


def pretty(name):
    return PRETTY.get(name, name.replace("_", " "))


def _uniform_box(rng, box):
    return np.array([rng.uniform(lo, hi) for lo, hi in box])


def sample_params(task, rng, layout, difficulty="standard"):
    r = task.randomisation or {}
    pool = task.pool(difficulty)          # `standard` leaves out the task's excluded_pool
    p = {"instrument": str(rng.choice(pool))}
    if "receiver_offset_m" in r:
        p["receiver_offset"] = _uniform_box(rng, r["receiver_offset_m"])
    if "receiver_motion" in r:
        m = r["receiver_motion"]
        ax = rng.normal(size=3) * np.array([1.0, 1.0, 0.5])
        p["receiver_motion"] = {"amp": float(rng.uniform(*m["amplitude_m"])), "axis": ax / np.linalg.norm(ax),
                                "period_steps": int(rng.uniform(*m["period_s"]) * task.limits.control_hz),
                                "phase": float(rng.uniform(0, 2 * np.pi))}
    fmt = {"instrument": pretty(p["instrument"])}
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
    if o in ("place", "place_sterile", "layout"):
        side = "centre"
        if o == "layout":
            side = str(rng.choice(r.get("sides", ["left", "right", "centre"])))
            fmt["side"] = side
        p["side"] = side
        p["target_point"] = layout.mayo_region(side)
    if o in ("sharps", "take_back_sharps"):
        p["target_point"] = layout.sharps_opening()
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
        p["instruction"] = templates[0].format(**{k: fmt.get(k, "") for k in ("instrument", "distractor", "side", "next_instrument")})
    return p
