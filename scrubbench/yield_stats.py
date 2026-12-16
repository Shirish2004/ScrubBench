"""Collection yield: why an attempt failed, `rejects.jsonl`, and per-task yield statistics.

Yield = accepted episodes / simulated attempts. Every attempt, kept or not, updates
`$SCRUBBENCH_DATA/yield/<task id>.json`; every rejected attempt adds one line (no media) to
`$SCRUBBENCH_DATA/rejects.jsonl`. See docs/metrics.md §0 for the cause codes.
"""

import json
import time
from pathlib import Path

from scrubbench import paths

CAUSES = ("PREFLIGHT_IK", "PREFLIGHT_COLLISION", "PREFLIGHT_GRASP", "GRASP_MISS", "GRASP_SLIP", "DROP",
          "WRONG_INSTRUMENT", "PLAN_FAIL", "TIMEOUT", "SSM_DEADLOCK", "PERSON_CONTACT", "STERILE_BREACH",
          "PREMATURE_RELEASE", "RECEIVER_TIMING", "SIM_UNSTABLE", "PREDICATE_FAIL", "QUALITY_FILTER", "OTHER")
SEEDS = {"tuning": (0, 999), "audit": (5000, 5999), "reporting": (10000, None)}


def seed_split(seed):
    for name, (lo, hi) in SEEDS.items():
        if seed >= lo and (hi is None or seed <= hi):
            return name
    return "other"


def _names(events, kind):
    return [e for e in events if e[1] == kind]


def classify(task, ok, error, outcome, events, steps, ssm=None, quality=None):
    """Cause code of a finished attempt ("" when accepted). `events` are (step, kind, detail) tuples."""
    if ok and (quality is None or quality.get("train_quality_ok", True)):
        return ""
    if ok:
        bad = [k for k in ("person_contact_steps", "sterile_violation_steps") if quality.get(k)]
        bad += ["premature_release"] if quality.get("premature_release_flag") else []
        return f"QUALITY_FILTER:{(bad or ['idle_or_path'])[0]}"
    error = error or ""
    o = outcome or {}
    ssm = ssm or {}
    succ = task.success
    if error.startswith("preflight:"):
        return error.split(":", 2)[1]
    if error.startswith("abort:"):
        return error.split(":", 2)[1]
    if error.startswith("exception") or "nan" in error.lower():
        return "SIM_UNSTABLE"
    if "no_person_contact" in succ and o.get("min_person_separation_m") is not None and o["min_person_separation_m"] <= 0:
        return "PERSON_CONTACT"
    if o.get("sterile_crossings", 0) > succ.get("sterile_crossings_max", 10 ** 9):
        return "STERILE_BREACH"
    if o.get("dropped") and succ.get("dropped") is False:
        return "DROP"
    if o.get("release_before_closure"):
        return "PREMATURE_RELEASE"
    if error and error != "timeout":
        return "PLAN_FAIL"
    grasped = _names(events, "grasped")
    wants_grasp = task.oracle not in ("", None) and not task.oracle.startswith("i4h")
    if error == "timeout":
        last = [e for e in events if e[1] in ("ssm_stop", "ssm_resume")]
        if last and last[-1][1] == "ssm_stop":
            return "SSM_DEADLOCK"
        if task.oracle.startswith("handover") and grasped and not _names(events, "receiver_closed"):
            return "RECEIVER_TIMING"
        return "TIMEOUT"
    if wants_grasp and not grasped:
        return "GRASP_MISS"
    slips = [e for e in _names(events, "released") if not _names(events, "released_to_receiver")]
    if slips and o.get("dropped"):
        return "DROP"
    if "correct_instrument" in succ and o.get("delivered") and o.get("delivered") != o.get("requested"):
        return "WRONG_INSTRUMENT"
    if task.oracle.startswith("handover") and grasped and not _names(events, "receiver_closed"):
        return "RECEIVER_TIMING"
    failed = [k for k, v in (o.get("checks") or {}).items() if not v]
    return f"PREDICATE_FAIL:{failed[0]}" if failed else "OTHER"


def _root():
    return paths.data_root()


def record(task, seed, attempt, ok, cause, step, wall_s, difficulty="standard", preflight_resamples=0,
           retries_used=0, root=None):
    """Append the attempt to the task's yield statistics, and to rejects.jsonl if it was rejected."""
    root = Path(root or _root())
    (root / "yield").mkdir(parents=True, exist_ok=True)
    if not ok:
        with open(root / "rejects.jsonl", "a") as f:
            f.write(json.dumps({"task": task.id, "seed": int(seed), "attempt": int(attempt), "cause": cause,
                                "step": int(step), "difficulty": difficulty, "wall_s": round(float(wall_s), 2),
                                "split": seed_split(seed), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
    f = root / "yield" / f"{task.id}.json"
    s = json.loads(f.read_text()) if f.exists() else {"task": task.id, "splits": {}}
    sp = s["splits"].setdefault(seed_split(seed), {"attempts": 0, "accepted": 0, "preflight_resamples": 0,
                                                   "retries_used": 0, "wall_s": 0.0, "wall_s_accepted": 0.0,
                                                   "causes": {}, "seeds": []})
    sp["attempts"] += 1
    sp["accepted"] += int(ok)
    sp["preflight_resamples"] += int(preflight_resamples)
    sp["retries_used"] += int(retries_used)
    sp["wall_s"] += float(wall_s)
    if ok:
        sp["wall_s_accepted"] += float(wall_s)
    else:
        key = cause.split(":")[0] if not cause.startswith(("PREDICATE_FAIL", "QUALITY_FILTER")) else cause
        sp["causes"][key] = sp["causes"].get(key, 0) + 1
    sp["seeds"].append([int(seed), bool(ok), cause])
    _summarise(s)
    f.write_text(json.dumps(s, indent=1))
    return s


def _summarise(s):
    """Top-level fields read by the catalogue: the audit split if present, else every split together."""
    sp = s["splits"].get("audit") or {}
    if not sp:
        sp = {"attempts": sum(x["attempts"] for x in s["splits"].values()),
              "accepted": sum(x["accepted"] for x in s["splits"].values())}
    s["attempts"], s["accepted"] = sp.get("attempts", 0), sp.get("accepted", 0)
    s["sim_yield"] = round(s["accepted"] / s["attempts"], 4) if s["attempts"] else None
    s["split"] = "audit" if s["splits"].get("audit") else "all"
    for x in s["splits"].values():
        x["sim_yield"] = round(x["accepted"] / x["attempts"], 4) if x["attempts"] else None
        x["attempts_per_accepted"] = round(x["attempts"] / x["accepted"], 2) if x["accepted"] else None
        x["wall_s_per_accepted"] = round(x["wall_s"] / x["accepted"], 1) if x["accepted"] else None
