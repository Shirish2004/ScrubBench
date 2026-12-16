"""Checks for user-made robots, scenes and tasks.

Each check returns ``(errors, todo)``. Errors mean the file will not load or run; todo lists the other changes the
new file still needs (code, assets or another config), so a user knows exactly what to do next.
``scrubbench check robot|scene|task <name>`` prints them.
"""

from pathlib import Path

import numpy as np
import yaml

SUCCESS_KEYS = {
    "correct_instrument", "handle_in_receiving_zone_mm", "handle_toward_palm_deg_max", "released_after_receiver_closed",
    "dropped", "dropped_outside", "sterile_crossings_max", "target_tolerance_mm", "instrument_in_slot",
    "receiver_released", "rack_complete", "object_on_target", "object_in_container", "all_sorted",
    "all_requests_served", "final_instrument_delivered", "first_instrument_in_slot", "tray_on_target", "tray_level_deg_max", "tray_on_target_mm", "tray_tilt_deg_max",
    "base_at_goal", "no_person_contact", "kit_in_order", "rest_untouched", "arrival_heading_deg_max",
    "carried_tilt_deg_max", "goal_tolerance_m",
}
I4H_SUCCESS_KEYS = {"i4h_success"}     # judged by the i4h workflow itself (scripts/i4h_episode.py)
SCENE_KEYS = {"frame", "base_layout", "wardzero_layers", "theatre_bounds", "hide_props", "robot", "objects", "station",
              "basket_class", "sterile_no_go", "cameras", "receiver", "humans", "hide_objects", "extra_instruments",
              "equipment", "waypoints", "description", "carry_objects"}


def check_robot(name):
    from scrubbench.embodiments import spec

    f = spec.CONFIGS / f"{name}.yaml"
    if not f.exists():
        return [f"no {f}; create it with `scrubbench new robot {name}`"], []
    try:
        s = spec._load_file(f)
    except TypeError as exc:
        return [f"unknown key in {f.name}: {exc}"], []
    errors, todo = s.check()
    scenes = [p.stem for p in _layouts() if (yaml.safe_load(p.read_text()).get("robot") or {}).get("embodiment") == name]
    if not scenes:
        todo.append(f"no scene uses it yet: set robot.embodiment: {name} in a layout (scrubbench new scene <name> --robot {name})")
    return errors, todo


def _layouts():
    from scrubbench.scenes.layout import LAYOUTS

    return sorted(LAYOUTS.glob("*.yaml"))


def check_scene(name, probe_reach=True):
    from scrubbench import paths
    from scrubbench.embodiments import spec
    from scrubbench.scenes import catalogue
    from scrubbench.scenes.layout import LAYOUTS, Layout

    f = LAYOUTS / f"{name}.yaml"
    if not f.exists():
        return [f"no {f}; create it with `scrubbench new scene {name}`"], []
    cfg = yaml.safe_load(f.read_text()) or {}
    errors, todo = [], []
    for k in sorted(set(cfg) - SCENE_KEYS):
        todo.append(f"key {k!r} is not read by the stage builder; add code in scenes/stage_builder.py or remove it")
    emb_name = (cfg.get("robot") or {}).get("embodiment")
    if not emb_name:
        errors.append("robot.embodiment is missing")
        return errors, todo
    if emb_name not in spec.names():
        errors.append(f"robot.embodiment {emb_name!r} has no config; run `scrubbench new robot {emb_name}`")
        return errors, todo
    for obj, o in (cfg.get("objects") or {}).items():
        if o.get("parent") and o["parent"] not in cfg["objects"]:
            errors.append(f"objects.{obj}.parent {o['parent']!r} is not an object of this scene")
    for cam, c in (cfg.get("cameras") or {}).items():
        if "link" not in c and not {"pos", "target", "resolution", "fov_deg"} <= set(c):
            errors.append(f"camera {cam} needs pos, target, resolution and fov_deg (or link for a robot camera)")
    for role, h in (cfg.get("humans") or {}).items():
        a = Path(h.get("character", ""))
        a = a if a.is_absolute() else paths.isaac_assets() / "Isaac" / "People" / "Characters" / a
        if not a.exists():
            todo.append(f"human {role}: {a} is missing; install the Isaac 6.0 People asset pack or fix the path")
        if h.get("attire"):
            from scrubbench.humans.attire import ATTIRE

            if h["attire"] not in ATTIRE:
                errors.append(f"human {role}: attire {h['attire']!r} unknown; choose one of {sorted(ATTIRE)} "
                              f"or add it to ATTIRE in humans/attire.py")
        if h.get("pose") not in (None, "idle", "supine", "hands_on_field", "anaesthetist", "reach_receiver"):
            errors.append(f"human {role}: pose {h.get('pose')!r} unknown; add it to POSES in humans/character.py")
    for n, e in (cfg.get("extra_instruments") or {}).items():
        if e.get("builder") not in catalogue.ENTRIES:
            errors.append(f"extra instrument {n}: builder {e.get('builder')!r} needs a USD builder in scenes/props.py "
                          f"and a catalogue entry in scenes/catalogue.py")
        if "holder" not in e:
            errors.append(f"extra instrument {n}: needs a holder (where it rests)")
    if cfg.get("base_layout") == "wardzero" and not paths.wardzero_objects().exists():
        todo.append(f"WardZero objects not found at {paths.wardzero_objects()}; set WARDZERO_ROOT")
    if errors or not probe_reach:
        return errors, todo
    emb = spec.load(emb_name)
    if emb.kind in ("arm", "dual_arm") and paths.wardzero_objects().exists():
        todo += _reach_report(Layout(name), emb)
    return errors, todo


def _reach_report(lay, emb):
    """Which rest slots, station regions and the receiving hand the arm cannot reach from its base."""
    from scrubbench.oracles.motion import Motion

    kin = emb.kinematics()
    m = Motion(kin, lay.robot_T, emb.home)
    out = []

    def reachable(p):
        for down in (np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]).T, np.eye(3)):
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = down, p
            if m.solve(T, strict=False, wide=True) is not None:
                return True
        T = np.eye(4)
        T[:3, 3] = p
        return kin.ik(np.linalg.inv(lay.robot_T) @ T, emb.home, pos_only=True)[1]

    try:
        for n in lay.instruments():
            p = lay.slot_T(n)[:3, 3] + [0, 0, lay.instrument(n).grasp_site]
            if not reachable(p):
                out.append(f"rest slot of {n} at {np.round(p, 3).tolist()} is out of reach; move the robot or the rack")
        if "surgeon" in lay.cfg.get("objects", {}):
            p = lay.receiving_T()[:3, 3]
            if not reachable(p):
                out.append(f"receiving hand at {np.round(p, 3).tolist()} is out of reach; move the robot or the surgeon")
    except (KeyError, FileNotFoundError) as exc:
        out.append(f"reach probe skipped: {exc}")
    return out


def check_task(task_id):
    from scrubbench.core import registry
    from scrubbench.embodiments import spec
    from scrubbench.oracles.mobile import ORACLES as MOBILE
    from scrubbench.oracles.tasks import ORACLES as ARM

    ORACLES = {**ARM, **MOBILE}
    HUMANOID_ORACLES = ("tray_fetch", "walk_to_station")  # run by scrubbench/humanoid_env.py
    from scrubbench.scenes.layout import LAYOUTS

    t = registry.get(task_id)
    errors, todo = [], []
    i4h = bool(t.i4h) and t.oracle.startswith("i4h:")
    if t.oracle and t.oracle not in ORACLES and t.oracle not in HUMANOID_ORACLES and not i4h:
        (errors if t.runnable else todo).append(f"oracle {t.oracle!r} is not in ORACLES (oracles/tasks.py); write a generator and register it")
    for k in t.success:
        if i4h and k in I4H_SUCCESS_KEYS:
            continue
        if k not in SUCCESS_KEYS and not t.runnable:
            todo.append(f"success key {k!r} needs a predicate in env.evaluate and tasks/predicates.evaluate")
        elif k not in SUCCESS_KEYS:
            errors.append(f"success key {k!r} has no predicate; add it to env.evaluate and tasks/predicates.evaluate")
    layout = t.layout or "theatre_piper"
    if not (LAYOUTS / f"{layout}.yaml").exists():
        todo.append(f"scene {layout!r} does not exist; `scrubbench new scene {layout}`")
    for r in t.embodiments:
        if r not in spec.names():
            todo.append(f"robot {r!r} has no embodiment config; `scrubbench new robot {r}`")
    if t.status in ("planned", "build"):
        todo += [f"needs: {n}" for n in t.needs] or ["write an oracle and success predicates, then set status: ready"]
    if t.oracle and t.oracle not in __import__("scrubbench.tasks.subtasks", fromlist=["ORACLE_PHASES"]).ORACLE_PHASES \
            and not t.subtasks:
        todo.append(f"list the phases of oracle {t.oracle!r} in tasks/subtasks.ORACLE_PHASES or in the spec's subtasks")
    if t.instruments and (LAYOUTS / f"{layout}.yaml").exists():
        try:
            from scrubbench.scenes.layout import Layout

            known = set(Layout(layout).instruments())
            for n in t.instruments:
                if n not in known:
                    (errors if t.runnable else todo).append(f"instrument {n!r} is not in scene {layout}; add it under extra_instruments")
        except FileNotFoundError as exc:
            todo.append(f"instrument check skipped: {exc}")
    return errors, todo
