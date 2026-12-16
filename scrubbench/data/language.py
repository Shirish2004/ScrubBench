"""Language annotations for an episode, at three levels.

* ``instruction``: what the requester says ("needle driver, please"), already recorded per episode;
* ``task_description`` and ``plan``: the task in full sentences and its numbered steps with the episode's parameters
  filled in, the long-horizon annotation;
* ``subtask_segments``: [start, end, step instruction] over the frames, from the per-frame sub-task column, so a
  policy can be trained or evaluated on the step it is in;
* ``scene_description``: who and what is in the theatre (people with their role, attire and pose, the robot,
  the instruments and where the target is), for grounding and captioning.
"""

from scrubbench.tasks import subtasks

ATTIRE_TEXT = {"surgeon": "a sterile green gown, scrub cap, mask and latex gloves",
               "scrub_nurse": "a sterile green gown, scrub cap, mask and latex gloves",
               "anaesthetist": "blue scrubs, scrub cap, mask and nitrile gloves",
               "patient": "a blue hospital gown"}
POSE_TEXT = {"reach_receiver": "holding out the right hand, palm up, to receive instruments",
             "hands_on_field": "with both hands over the operative field",
             "anaesthetist": "at the head of the table by the anaesthesia machine",
             "supine": "lying supine on the operating table", "idle": "standing by"}


def task_description(task, params=None):
    from scrubbench.tasks.params import pretty

    text = (task.description or task.summary).strip()
    if params and params.get("instrument"):
        text += f" In this episode the requested instrument is the {pretty(params['instrument'])}."
    return text


def route_plan(route):
    """Numbered steps of a humanoid carry task from its route (pick table, via points, drop table or person)."""
    from scrubbench.humanoid_env import DEFAULT_ROUTE

    r = {**DEFAULT_ROUTE, **(route or {})}
    sp = lambda x: x.replace("_", " ")  # noqa: E731
    steps = [f"walk to the {sp(r['pick'])}", "take hold of the instrument tray with both hands and lift it level"]
    steps += [f"carry the tray along the {sp(v)} keeping clear of the sterile field" for v in r.get("via", [])]
    if r.get("handover_to"):
        who = sp(r["handover_to"])
        steps += [f"stop in front of the {who} holding the tray out", f"wait until the {who} has taken the tray in both hands",
                  "let go of the tray"]
    else:
        steps += [f"walk to the {sp(r['drop'])}", f"set the tray down level on the {sp(r['drop'])}"]
    steps.append("step back and stand")
    return [f"{k + 1}. {s}" for k, s in enumerate(steps)]


def plan(task, params=None):
    if task.track == "D":
        return route_plan(task.route)
    if task.subtasks:
        return [f"{k + 1}. {s.instruction or s.name}" for k, s in enumerate(task.phases)]
    return subtasks.plan_text(task.oracle, params or {})


def subtask_segments(task, subtask_column, params=None):
    out = []
    segs = subtasks.segments(subtask_column)
    per_step = subtasks.resolve([s[0] for s in segs], task.oracle, params or {})
    for (sid, a, b), p in zip(segs, per_step):
        try:
            text = subtasks.describe(sid, p)
        except Exception:
            text = ""
        out.append({"subtask": int(sid), "start": int(a), "end": int(b), "instruction": text})
    return out


def scene_description(layout, embodiment_name, instruments=(), params=None):
    from scrubbench.tasks.params import pretty

    parts = [f"An operating theatre. A {embodiment_name} robot arm stands beside the instrument table."]
    for role, h in (layout.cfg.get("humans") or {}).items():
        who = role.replace("_", " ")
        dress = ATTIRE_TEXT.get(h.get("attire", ""), "")
        pose = POSE_TEXT.get(h.get("pose", "idle"), "")
        parts.append(f"The {who}{' wears ' + dress if dress else ''}{', ' + pose if pose else ''}.")
    if instruments:
        parts.append("Instruments in the rack: " + ", ".join(pretty(n) for n in instruments) + ".")
    if params and params.get("side"):
        parts.append(f"Target: the {params['side']} of the Mayo tray.")
    return " ".join(parts)


def camera_calibration(layout_cfg, names):
    """Pinhole intrinsics (K, from the horizontal field of view) and the mounting of each recorded camera:
    a world pose (4x4, camera looks down -z, OpenGL/USD convention) for fixed cameras, link + offset for cameras
    on the robot. Lets depth frames be turned into point clouds and boxes into rays."""
    import numpy as np

    out = {}
    for n in names:
        c = layout_cfg["cameras"].get(n)
        if c is None:
            continue
        w, h = c["resolution"]
        f = (w / 2) / np.tan(np.radians(c["fov_deg"]) / 2)
        e = {"resolution": [w, h], "fov_deg_horizontal": c["fov_deg"],
             "K": [[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]]}
        if "link" in c:
            e.update(mount="link", link=c["link"], offset=c["offset"], look=c.get("look"), up=c.get("up"))
        else:
            p, t = np.asarray(c["pos"], float), np.asarray(c["target"], float)
            back = (p - t) / np.linalg.norm(p - t)
            x = np.cross([0.0, 0.0, 1.0], back)
            x = x / np.linalg.norm(x)
            T = np.eye(4)
            T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(back, x), back, p
            e.update(mount="world", T_world_camera=np.round(T, 6).tolist())
        out[n] = e
    return out
