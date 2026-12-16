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
    Subtask(8, "place", "place the {instrument} {target_at}", "the {instrument} lies {target_at}"),
    Subtask(9, "drop_tip_down", "drop the {instrument} tip-down into the {target}",
            "the {instrument} is inside the container"),
    Subtask(10, "navigate", "walk to the {destination}", "the base is within 0.15 m of the {destination}"),
    Subtask(11, "grasp_tray", "take hold of the instrument tray with both hands", "the tray is attached to both hands"),
    Subtask(12, "carry", "carry the tray to the {destination} keeping it level", "the base is at the {destination}"),
    Subtask(13, "place_tray", "set the tray down on the {target}", "the tray rests on the {target}"),
    Subtask(14, "home", "return to the home pose", "the arm is at its home configuration"),
    Subtask(15, "give_tray", "hold the tray out to the {destination} until they have taken it",
            "the {destination} holds the tray level in both hands"),
    Subtask(16, "drop_in", "let the {instrument} go inside the {target}", "the {instrument} is inside the {target}"),
    # mobile manipulation and humanoid skills (suite v2)
    Subtask(17, "park", "drive to the {destination} and stop at its standoff pose",
            "the base is within 0.15 m and 10 degrees of the standoff pose"),
    Subtask(18, "grasp_handle", "take hold of the {instrument} by its handle", "the gripper holds the handle"),
    Subtask(19, "carry_level", "carry the {instrument} to the {destination} keeping it level",
            "the base is at the {destination} with the {instrument} level"),
    Subtask(20, "place_object", "set the {instrument} down {target_at}", "the {instrument} rests {target_at}"),
    Subtask(21, "open_drawer", "pull the drawer open", "the drawer is open"),
    Subtask(22, "push", "push the {instrument} to the {destination}", "the {instrument} is at the {destination}"),
    Subtask(23, "hook", "hang the {instrument} on the hook", "the {instrument} hangs from the hook"),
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
    "drop_in": [1, 2, 16, 14],
    "kit_list": [1, 2, 8, 1, 2, 8, 1, 2, 8, 14],
    "walk_to_station": [10],
    # mobile (ridgeback_franka): park-and-manipulate
    "go_to_station": [17],
    "fetch_and_handover": [17, 1, 2, 17, 3, 4, 5, 14],
    "fetch_to_mayo": [17, 1, 2, 17, 8, 14],
    "mobile_tray_fetch": [17, 18, 19, 20, 14],
    "mobile_carry": [17, 18, 19, 20, 14],
    "mobile_place": [17, 1, 2, 17, 20, 14],
    "mobile_handover": [17, 1, 2, 17, 3, 4, 5, 14],
    "mobile_drawer": [17, 21, 1, 2, 20, 14],
    "mobile_push": [17, 18, 22, 14],
    "mobile_restock": [17, 1, 2, 17, 20, 14],
    "mobile_hook": [17, 1, 2, 23, 14],
}

RECEIVERS = {"surgeon": "surgeon", "anaesthetist": "anaesthetist", "nurse": "circulating nurse",
             "sonographer": "sonographer"}
# where a place / drop phase puts the instrument when the episode does not name it per item
TARGETS = {"sharps": "sharps container", "take_back_sharps": "sharps container"}
BASKETS = {"sharp": "sharps basket", "blunt": "blunt-instrument basket"}
ITEM_DONE = {7, 8, 9, 16, 20}      # return_to_slot, place, drop_tip_down: the current item is finished
ITEM_START = {1, 6}        # reach_grasp, take_from_hand: start on the next item after one is finished


def at(target):
    """'in the sharps basket', 'on the Mayo tray'."""
    inside = any(w in target for w in ("basket", "container", "basin", "bin", "hatch"))
    return f"{'in' if inside else 'on'} the {target}"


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
           "target_at": at(params.get("target_name", "Mayo tray")),
           "receiver": RECEIVERS.get(params.get("receiver", receiver), receiver),
           "destination": params.get("destination", "instrument table")}
    return s.template.format(**fmt)


def plan(oracle):
    return [SUBTASKS[i] for i in ORACLE_PHASES.get(oracle, [])]


def items(oracle, params):
    """Instruments the episode handles, in the order the oracle handles them."""
    for k in ("sequence", "items", "return_set"):
        if params.get(k):
            return list(params[k])
    if oracle == "handover_interrupt" and params.get("next_instrument"):
        return [params["instrument"], params["next_instrument"]]
    return [params.get("instrument", "instrument")]


def resolve(ids, oracle, params):
    """Per-step parameters for a run of sub-task ids, so each step names its own instrument and target.

    The current item moves on when a reach or take-from-hand follows a finished item (returned to its slot,
    placed or dropped): a sequence names its second instrument, a sorting task the basket of each item."""
    params = params or {}
    seq, k, prev, out = items(oracle, params), 0, None, []
    targets = params.get("item_targets") or {}
    for i in ids:
        i = int(i)
        if i in ITEM_START and prev in ITEM_DONE:
            k = min(k + 1, len(seq) - 1)
        inst = seq[k]
        out.append({**params, "instrument": inst,
                    "target_name": targets.get(inst) or params.get("target_name") or TARGETS.get(oracle, "Mayo tray")})
        prev = i
    return out


def plan_text(oracle, params=None):
    """Numbered step-by-step description, used as the long-horizon language annotation."""
    ids = ORACLE_PHASES.get(oracle, [])
    return [f"{k + 1}. {describe(i, p)}" for k, (i, p) in enumerate(zip(ids, resolve(ids, oracle, params)))]


def segments(subtask_column):
    """[(subtask_id, first_frame, last_frame)] runs from a per-frame subtask array."""
    out = []
    for f, v in enumerate(list(map(int, subtask_column))):
        if out and out[-1][0] == v:
            out[-1][2] = f
        else:
            out.append([v, f, f])
    return [tuple(x) for x in out]
