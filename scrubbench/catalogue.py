"""The task catalogue: `scrubbench tasks --detail` and `scrubbench docs` (docs/tasks.md).

Everything here is derived from the task specs (`tasks/specs/*.yaml`), the robot catalogue
(`embodiments/catalogue.yaml`) and, when a yield audit has run, the measured yield in
`$SCRUBBENCH_DATA/yield/<task>.json`. Nothing in docs/tasks.md is written by hand.
"""

import json
from functools import lru_cache

import yaml

from scrubbench import paths

MARK = {"ready": "●", "ready-low-yield": "◐", "build": "◇", "planned": "○", "legacy": "▪", "unsupported": ""}

TRACK_TITLES = {
    "A": "Track A: instrument handover (fixed arm)",
    "B": "Track B: mobile manipulation (Clearpath Ridgeback-Franka)",
    "C": "Track C: tabletop assistance (fixed arm)",
    "D": "Track D: humanoid (1X NEO; Unitree G1 legacy)",
    "E": "Track E: extra",
    "F": "Track F: sensing and imaging",
    "I": "Track I: i4h workflows",
}
TRACK_INTRO = {
    "A": "Hand instruments to and take them from the people at the table. Piper today; the Ridgeback-Franka runs the "
         "same oracles with its base parked at the instrument table once its arm is validated.",
    "B": "Park-and-manipulate: the holonomic base drives to a precomputed standoff pose, stops, and the fixed-base arm "
         "oracle runs on the actual base pose. Yield targets are first-pass goals (at least 70%, then 85%).",
    "C": "Lay out, dispose of, sort and count instruments at the instrument table and Mayo stand. M-05 and M-06 are "
         "tabletop tasks; they keep their ids for stored episodes and are also reachable as T-12 and T-13.",
    "D": "Tier 1: kinematic base, safety, collision and arm IK, with support or assisted grasp (the NEO asset has no "
         "finger joints). Tier 2: a locomotion policy trained for the NEO. Tier 3: physical grasp. The G1 episodes "
         "stay as legacy.",
    "I": "i4h workflows run through i4h-workflows and converted with scripts/i4h_episode.py; they pass the same "
         "success-only gate.",
}


@lru_cache(maxsize=1)
def robots():
    """Robot catalogue entries by name, in catalogue order."""
    f = paths.PACKAGE / "embodiments" / "catalogue.yaml"
    return {r["name"]: r for r in yaml.safe_load(f.read_text())["robots"]}


def measured_yield(task):
    """{sim_yield, attempts, accepted, ...} from the collector's yield statistics, or None before an audit."""
    for key in (task.id, task.slug):
        f = paths.data_root() / "yield" / f"{key}.json"
        if f.exists():
            try:
                return json.loads(f.read_text())
            except (OSError, ValueError):
                return None
    return None


def _yield_text(task):
    tgt = task.target_yield
    m = measured_yield(task)
    got = "not measured"
    if m and m.get("attempts"):
        got = f"{m.get('accepted', 0)}/{m['attempts']} = {m.get('accepted', 0) / m['attempts']:.0%}"
    return f"{tgt:.0%}" if tgt else "-", got


@lru_cache(maxsize=None)
def _layout_cfg(name):
    f = paths.PACKAGE / "scenes" / "layouts" / f"{name}.yaml"
    return yaml.safe_load(f.read_text()) if f.exists() else {}


def example_params(task):
    """Representative episode parameters, so the catalogue shows each step with its own instrument and target."""
    from scrubbench.tasks.subtasks import BASKETS

    pool = task.pool("standard") or task.instruments or ["instrument"]
    p = {"instrument": pool[0], "receiver": task.receiver}
    r = task.randomisation or {}
    if r.get("target_name"):
        p["target_name"] = r["target_name"]
    o = task.oracle
    if o == "handover_sequence":
        p["sequence"] = pool[: int(r.get("sequence_length", 3))]
    elif o == "handover_interrupt" and len(pool) > 1:
        p["next_instrument"] = pool[1]
    elif o == "reconcile":
        p["return_set"] = pool[: max(r.get("n_misplaced", [1, 2]))]
    elif o == "sort":
        p["items"] = pool[: max(r.get("n_items", [2, 3]))]
        classes = _layout_cfg(task.layout or "theatre_piper").get("basket_class", {})
        p["item_targets"] = {x: BASKETS.get(classes.get(x), "cleaning basket") for x in p["items"]}
    elif o == "layout":
        p["side"] = (r.get("sides") or ["left"])[0]
    return p


def task_detail(t):
    from scrubbench.embodiments import spec
    from scrubbench.tasks import subtasks
    from scrubbench.tasks.params import pretty

    head = f"{t.id}  {t.name}  (track {t.track}, {t.level}, {t.status})"
    if t.aliases:
        head += f"  also: {', '.join(t.aliases)}"
    lines = [head, f"  {t.summary}"]
    if t.description:
        lines.append("  " + t.description)
    lines.append(f"  scene: {t.layout or t.scene or 'theatre_piper'}   oracle: {t.oracle or '-'}   receiver: {t.receiver}")
    if t.skills:
        lines.append(f"  skills: {', '.join(t.skills)}")
    if t.people_moving:
        lines.append(f"  people moving: {', '.join(t.people_moving)}")
    if t.instruments:
        lines.append(f"  instruments: {', '.join(t.instruments)}")
    for x in t.excluded_pool:
        lines.append(f"  excluded on standard: {x['instrument']} ({x['reason']}{', since ' + str(x['since']) if x.get('since') else ''})")
    lines.append("  instructions: " + " | ".join(t.instruction_templates))
    if t.phases:
        lines.append("  sub-tasks (example episode):")
        params = example_params(t)
        steps = subtasks.resolve([max(s.id, 0) for s in t.phases], t.oracle, params)
        for k, (s, p) in enumerate(zip(t.phases, steps)):
            fmt = {"instrument": pretty(p["instrument"]), "receiver": subtasks.RECEIVERS.get(t.receiver, t.receiver),
                   "target": p["target_name"], "target_at": subtasks.at(p["target_name"]),
                   "destination": "destination"}
            txt = subtasks.describe(s.id, p, t.receiver) if s.id >= 0 else s.template
            lines.append(f"    {k + 1:2d}. [{s.name}] {txt}  -- done when {s.done_when.format(**fmt)}")
    if t.success:
        lines.append("  success (standard): " + ", ".join(f"{k}={v}" for k, v in t.success.items()))
    for name, prof in (t.difficulty or {}).items():
        lines.append(f"  difficulty {name}: " + ", ".join(f"{k}={v}" for k, v in prof.items()))
    tgt, got = _yield_text(t)
    lines.append(f"  yield target: {tgt}   measured: {got}")
    lines.append("  robots:")
    for r in _task_robots(t, spec.names()):
        st, needs, notes = t.robot_status(r)
        cfg = "" if r in spec.names() else "  (no config yet)"
        lines.append(f"    {r:16s} {st:15s} {'needs: ' + ', '.join(needs) if needs else ''} {notes}{cfg}".rstrip())
    return "\n".join(lines)


def _task_robots(t, configured):
    names = list(dict.fromkeys([*t.embodiments, *(t.robots or {})]))
    names += [r for r in configured if r not in names and t.robot_status(r)[0] != "unsupported"]
    return [r for r in names if t.robot_status(r)[0] != "unsupported"]


def _order_key(t, track):
    """Numeric order inside a track; a re-homed task sorts under its alias in that track (M-05 as T-12)."""
    ids = [t.id, *t.aliases]
    own = [i for i in ids if i[0] == {"A": "H", "B": "M", "C": "T", "D": "X"}.get(track, track)] or ids
    head, _, num = own[0].partition("-")
    return head, int(num) if num.isdigit() else 0


def _robot_order(names):
    cat = list(robots())
    return sorted(names, key=lambda r: (cat.index(r) if r in cat else len(cat), r))


def render():
    from scrubbench.core import registry
    from scrubbench.core.schema import STATUSES
    from scrubbench.embodiments import spec

    tasks = registry.all_tasks()
    configured = spec.names()
    out = ["# ScrubBench task catalogue (suite v2)", "",
           "Generated by `scrubbench docs` from `scrubbench/tasks/specs/*.yaml` and "
           "`scrubbench/embodiments/catalogue.yaml`; do not edit by hand. The design and priorities are in "
           "`docs/task_suite.md`, the metrics and acceptance gate in `docs/metrics.md`, how to add robots, scenes and "
           "tasks in `docs/customization.md`.", "",
           "**Status.** ● ready (the scripted oracle runs and its data passes the gate), ◐ ready-low-yield (runs, below "
           "its yield target, not a benchmark task yet), ◇ build (being rebuilt or implemented), ○ planned, ▪ legacy "
           "(kept with its episodes, not extended), blank: not supported.", "",
           "**Yield** is accepted episodes / simulated attempts. The target is a goal (fixed arm: L1 95%, L2 90%, L3 "
           "80%; mobile and humanoid targets per task). *Measured* stays \"not measured\" until the yield audit writes "
           "`$SCRUBBENCH_DATA/yield/<task>.json` (100 audit seeds, 5000-5999). Status ● predates the audit: every ready "
           "task is to be re-measured.", "",
           "**Only successes are kept.** An episode is recorded only if it passes the task's strict success predicate "
           "under its `difficulty` profile, the safety rules and `train_quality_ok`; a failed attempt leaves one line "
           "in `rejects.jsonl`.", ""]

    # --- summary counts
    tracks = [tr for tr in TRACK_TITLES if any(t.track == tr for t in tasks)]
    out += ["## Summary", "", "| track | " + " | ".join(STATUSES) + " | total |", "|---|" + "---:|" * (len(STATUSES) + 1)]
    for tr in tracks:
        ts = [t for t in tasks if t.track == tr]
        out.append(f"| {TRACK_TITLES[tr].split(':')[0]} | " + " | ".join(str(sum(t.status == s for t in ts)) for s in STATUSES)
                   + f" | {len(ts)} |")
    out.append("| **all** | " + " | ".join(str(sum(t.status == s for t in tasks)) for s in STATUSES) + f" | {len(tasks)} |")
    aliases = [f"{a} → {t.id}" for t in tasks for a in t.aliases]
    if aliases:
        out += ["", "ID aliases (stored episodes keep the original id): " + ", ".join(aliases) + "."]

    # --- robots
    used = {r for t in tasks for r in _task_robots(t, configured)}
    out += ["", "## Robots", "",
            "Assets with the `isaac:` prefix are used in place from the Isaac Sim asset pack "
            "(`$ISAAC_ASSET_ROOT/Isaac/...`). A robot without a config cannot run yet: "
            "`scrubbench new robot <name>`, then `scrubbench check robot <name>`.", "",
            "| robot | | role | config | asset | licence | tasks |", "|---|---|---|---|---|---|---:|"]
    for r in _robot_order(used):
        c = robots().get(r, {})
        n = sum(t.robot_status(r)[0] != "unsupported" for t in tasks)
        out.append(f"| `{r}` | {c.get('display', '')} | {c.get('role', '')} | {'yes' if r in configured else 'no'} | "
                   f"{('`' + c['asset'] + '`') if c.get('asset') else ''} | {c.get('licence', '')} | {n} |")
    notes = [(r, robots()[r]) for r in _robot_order(used) if r in robots() and (robots()[r].get("dof") or robots()[r].get("notes"))]
    if notes:
        out.append("")
        for r, c in notes:
            txt = " ".join(x.strip() for x in (f"DOF {c['dof']}." if c.get("dof") else "", c.get("notes", "")) if x)
            out.append(f"- **{r}**: {txt}")

    # --- per track
    for tr in tracks:
        ts = sorted((t for t in tasks if t.track == tr), key=lambda t: _order_key(t, tr))
        cols = _robot_order({r for t in ts for r in _task_robots(t, configured)})
        out += ["", f"## {TRACK_TITLES[tr]}", ""]
        if tr in TRACK_INTRO:
            out += [TRACK_INTRO[tr], ""]
        out += ["| id | name | level | status | yield target | measured | " + " | ".join(cols) + " | summary |",
                "|---|---|---|---|---:|---|" + "---|" * len(cols) + "---|"]
        for t in ts:
            tgt, got = _yield_text(t)
            tid = t.id + (f" ({', '.join(t.aliases)})" if t.aliases else "")
            out.append(f"| {tid} | {t.name} | {t.level} | {MARK[t.status]} {t.status} | {tgt} | {got} | "
                       + " | ".join(MARK[t.robot_status(r)[0]] for r in cols) + f" | {t.summary} |")
        for t in ts:
            out += ["", f"### {t.id} {t.name}", "", "```", task_detail(t), "```"]
    return "\n".join(out) + "\n"


def write():
    dest = paths.ROOT / "docs" / "tasks.md"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(render())
    return dest
