"""Sub-task (phase) catalogue.

Every recorded frame carries a ``subtask`` id. This module names each id, gives it a
language template for step-level instructions, and lists which phases each oracle goes
through, so long-horizon episodes come with a step-by-step description.

Templates use the episode parameters: {instrument}, {next_instrument}, {side}, {target},
{receiver}, {destination}.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Subtask:
    id: int
    name: str
    template: str
    done_when: str


SUBTASKS = {s.id: s for s in [
    Subtask(0, "start", "wait for the request", "the instruction is given"),
    Subtask(1, "reach_grasp", "reach for the {instrument} and grasp it", "fingers closed on the {instrument}"),
    Subtask(2, "lift", "lift the {instrument} clear of its holder", "the {instrument} is 3 cm above its rest height"),
    Subtask(3, "approach_receiver", "carry the {instrument} towards the {receiver}'s hand",
            "the handle is inside the receiving zone"),
    Subtask(4, "present_wait", "hold the {instrument} handle-first until the {receiver}'s hand closes",
            "the hand has closed around the handle"),
    Subtask(5, "release_retreat", "open the gripper and move back", "the gripper is open and clear of the hand"),
    Subtask(6, "take_from_hand", "grasp the {instrument} the {receiver} is holding out",
            "the {receiver} has let go of the {instrument}"),
    Subtask(7, "return_to_slot", "put the {instrument} back in its slot", "the {instrument} stands upright in its slot"),
    Subtask(8, "place", "place the {instrument} on the {target}", "the {instrument} lies on the {target}"),
    Subtask(9, "drop_tip_down", "drop the {instrument} tip-down into the {target}",
            "the {instrument} is inside the container"),
    Subtask(10, "navigate", "walk to the {destination}", "the base is within 0.15 m of the {destination}"),
    Subtask(11, "grasp_tray", "take hold of the instrument tray with both hands", "the tray is attached to both hands"),
    Subtask(12, "carry", "carry the tray to the {destination} keeping it level", "the base is at the {destination}"),
    Subtask(13, "place_tray", "set the tray down on the {target}", "the tray rests on the {target}"),
    Subtask(14, "home", "return to the home pose", "the arm is at its home configuration"),
    Subtask(15, "give_tray", "hold the tray out to the {destination} until they have taken it",
            "the {destination} holds the tray level in both hands"),
]}

# oracle -> ordered phases it goes through (repeats are listed once per pass)
ORACLE_PHASES = {
    "handover": [1, 2, 3, 4, 5, 14],
    "handover_recover": [1, 2, 3, 4, 5, 14],
    "handover_sequence": [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 14],
    "handover_interrupt": [1, 2, 7, 1, 2, 3, 4, 5, 14],
    "take_back": [6, 7, 14],
    "reconcile": [6, 7, 6, 7, 14],
    "place": [1, 2, 8, 14],
    "place_sterile": [1, 2, 8, 14],
    "layout": [1, 2, 8, 14],
    "sharps": [1, 2, 9, 14],
    "sort": [1, 2, 8, 1, 2, 8, 14],
    "take_back_sharps": [6, 9, 14],
    "tray_fetch": [10, 11, 12, 13, 14],
    "tray_clear": [10, 11, 12, 13, 14],
    "tray_handover": [10, 11, 12, 15, 14],
}

RECEIVERS = {"surgeon": "surgeon", "anaesthetist": "anaesthetist", "nurse": "circulating nurse"}


def name(i):
    s = SUBTASKS.get(int(i))
    return s.name if s else str(i)


def describe(i, params, receiver="surgeon"):
    """Step-level instruction for phase ``i`` filled from episode parameters."""
    from scrubbench.tasks.params import pretty

    s = SUBTASKS.get(int(i))
    if s is None:
        return ""
    fmt = {"instrument": pretty(params.get("instrument", "instrument")),
           "next_instrument": pretty(params.get("next_instrument", "")),
           "side": params.get("side", ""), "target": params.get("target_name", "Mayo tray"),
           "receiver": RECEIVERS.get(params.get("receiver", receiver), receiver),
           "destination": params.get("destination", "instrument table")}
    return s.template.format(**fmt)


def plan(oracle):
    return [SUBTASKS[i] for i in ORACLE_PHASES.get(oracle, [])]


def plan_text(oracle, params=None):
    """Numbered step-by-step description, used as the long-horizon language annotation."""
    params = params or {}
    return [f"{k + 1}. {describe(s.id, params)}" for k, s in enumerate(plan(oracle))]


def segments(subtask_column):
    """[(subtask_id, first_frame, last_frame)] runs from a per-frame subtask array."""
    out = []
    for f, v in enumerate(list(map(int, subtask_column))):
        if out and out[-1][0] == v:
            out[-1][2] = f
        else:
            out.append([v, f, f])
    return [tuple(x) for x in out]
