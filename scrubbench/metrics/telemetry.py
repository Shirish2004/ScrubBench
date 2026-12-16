"""Dense per-step telemetry and episode summaries for training-efficient benchmarking.

A pass/fail flag at the end of an episode is a poor training signal. For every recorded step this module emits
progress, spatial residuals, motion quality and safety margins, and per episode a summary that dataset filters,
critics and curricula can use directly. It runs on the recorded arrays (lowdim.npz + meta.json), so it is
identical for scripted demos, teleoperation and policy rollouts, and can be back-filled onto old episodes:

    .pixi/envs/default/bin/python -m scrubbench.metrics.telemetry <episode dir> [...]   # writes telemetry.npz

Tiers (names follow docs/metrics.md):
  1 progress      subtask_id, subtask_progress [0,1], steps_to_go_norm (-1,0], subtask_transition_steps
  2 residuals     pos_error_mm, handle_axis_error_deg, tip_exposure_deg, grasp_slip_mm, finger_closure_ratio
  3 quality       ee_speed, ee_jerk; time_to_completion_s, idle_dwell_steps, peak_ee_jerk, path_efficiency_ratio,
                  action_tracking_error_mm
  4 safety        person_clearance_m, nearest_person, time_to_collision_s, sterile_clearance_m, premature_release
  5 control loop  control_jitter_ms; policy_latency_ms p50/p95 when the runner recorded it
"""

import json
import sys
from pathlib import Path

import numpy as np

from scrubbench.utils.se3 import make_T, quat_wxyz_to_mat

WAIT_SUBTASKS = {0, 4, 6, 15}            # the robot is meant to hold still here (waiting for a person)
TTC_HORIZON_S = 10.0


def _T(v):
    return make_T(quat_wxyz_to_mat(np.asarray(v[3:7], float)), np.asarray(v[:3], float))


def _angle(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1.0, 1.0))))


def _box_sd(p, lo, hi):
    """Signed distance from point p to an axis-aligned box (negative inside)."""
    d = np.maximum(lo - p, p - hi)
    out = np.linalg.norm(np.maximum(d, 0.0))
    return float(out if out > 0 else d.max())


def _segments(sub):
    """[(subtask, start, end_inclusive)] runs of the subtask array."""
    segs, s = [], 0
    for t in range(1, len(sub) + 1):
        if t == len(sub) or sub[t] != sub[s]:
            segs.append((int(sub[s]), s, t - 1))
            s = t
    return segs


def _layout(meta):
    from scrubbench.core import registry
    from scrubbench.scenes.layout import Layout

    try:
        task = registry.get(meta["task_id"])
        name, station = task.layout or "theatre_piper", (meta.get("params") or {}).get("station")
    except Exception:                                         # noqa: BLE001
        name, station = "theatre_piper", None
    return Layout(name, station=station) if station else Layout(name)


class _Safety:
    """Robot-to-person and sterile-zone clearance from the oracle collision model (Piper-type arms)."""

    def __init__(self, meta):
        from scrubbench.embodiments import piper
        from scrubbench.embodiments import spec as emb_spec
        from scrubbench.oracles import collision
        from scrubbench.scenes.layout import Layout

        self.lay = _layout(meta)
        self.kin = emb_spec.load(self.lay.embodiment).kinematics()
        cam = self.lay.cfg["cameras"].get("wrist", {})
        self.model = collision.RobotModel(self.kin, self.lay.robot_T, piper.FINGER_STROKE,
                                          extras=[(cam["offset"], 0.022)] if "offset" in cam else [])
        self.collision = collision
        people = {k: v for k, v in (self.lay.cfg.get("humans") or {}).items() if v.get("pose") != "supine"}
        self.static_people = people
        self.no_go = self.lay.no_go() if "sterile_no_go" in self.lay.cfg else []

    def __call__(self, q, opening, palm, movers, wrist=None):
        ppl = dict(self.static_people)
        for role, xyh in (movers or {}).items():           # people walking: their recorded position this frame
            ppl[role] = {**ppl.get(role, {}), "pos": [xyh[0], xyh[1], 0.0], "heading_deg": float(np.degrees(xyh[2]))}
        w = self.collision.scene_world(self.lay, {}, {}, {}, ppl)
        if palm is not None and np.all(np.isfinite(palm)):
            if wrist is not None and np.all(np.isfinite(wrist)):
                # same hand model as the planner: an open hand as a box from the wrist along the fingers
                self.collision.hand_box(w, "person:surgeon:hand", wrist, palm)
            else:
                w.add_capsule("person:surgeon:hand", palm - [0, 0, 0.02], palm + [0, 0, 0.02], 0.045)
        P, R = self.model.spheres(q, opening, None)
        best, who = np.inf, ""
        for n in [k for k in list(w.capsules) + list(w.boxes) if k.startswith("person:")]:
            sub = self.collision.World()
            if n in w.capsules:
                sub.capsules[n] = w.capsules[n]
            else:
                sub.boxes[n] = w.boxes[n]
            d, _ = sub.distances(P, R)
            if d < best:
                best, who = d, n
        sterile = np.inf
        for lo, hi, _ in self.no_go:
            sterile = min(sterile, min(_box_sd(p, lo, hi) - r for p, r in zip(P, R)))
        return best, who, sterile


RECEIVING = ("person:surgeon:hand", "person:surgeon:wrist:hand")
HANDOVER_TOL = 0.04      # same tolerance the handover planner uses (scrubbench.oracles.tasks)


def compute(z, meta, safety=True):
    """Per-step arrays (dict name -> (T,) array) and the episode summary (dict)."""
    T = len(z["subtask"])
    hz = float(meta.get("fps") or meta.get("control", {}).get("hz") or 20)
    dt = 1.0 / hz
    sub = np.asarray(z["subtask"], int)
    names = meta.get("instrument_order") or []
    params = meta.get("params") or {}
    inst = params.get("instrument")
    ii = names.index(inst) if inst in names else -1
    holding = np.asarray(z["privileged.robot_holding"], int) if "privileged.robot_holding" in z else np.full(T, -1)
    tcp = np.asarray(z["privileged.robot_tcp"], float) if "privileged.robot_tcp" in z else None
    palm = np.asarray(z["privileged.human_palm"], float) if "privileged.human_palm" in z else None
    wrist = np.asarray(z["privileged.human_wrist"], float) if "privileged.human_wrist" in z else None
    closure = np.asarray(z["privileged.receiver_closure"], float) if "privileged.receiver_closure" in z else None
    poses = np.asarray(z["privileged.instrument_poses"], float) if "privileged.instrument_poses" in z else None
    state = np.asarray(z["observation.state"], float)
    opening = state[:, -1] if state.shape[1] in (7, 8) else np.full(T, np.nan)
    target = np.asarray(params["target_point"], float) if params.get("target_point") is not None else None
    out = {}

    # ---- tier 1: progress -------------------------------------------------------------------------------------
    segs = _segments(sub)
    prog = np.zeros(T)
    for _, s, e in segs:
        prog[s:e + 1] = (np.arange(e - s + 1) + 1) / (e - s + 1)
    out["subtask_id"] = sub.astype(np.int16)
    out["subtask_progress"] = prog.astype(np.float32)
    out["steps_to_go_norm"] = (-(T - 1 - np.arange(T)) / max(T - 1, 1)).astype(np.float32) if meta.get("success") \
        else np.full(T, np.nan, np.float32)

    # ---- tier 2: spatial residuals ----------------------------------------------------------------------------
    pos_err = np.full(T, np.nan)
    axis_err = np.full(T, np.nan)
    tip_exp = np.full(T, np.nan)
    slip = np.full(T, np.nan)
    L = None
    try:
        L = _layout(meta).instrument(inst).length if inst else None
    except Exception:                                         # noqa: BLE001
        pass
    if tcp is not None and poses is not None and ii >= 0:
        grip_rel = None
        for t in range(T):
            P = _T(poses[t, ii])
            G = _T(tcp[t])
            s = sub[t]
            p_inst = P[:3, 3]
            if s in (1, 6):                                      # reaching for it: TCP to the instrument
                pos_err[t] = 1000 * np.linalg.norm(G[:3, 3] - (p_inst + P[:3, 2] * 0.5 * (L or 0.12)))
            elif s in (3, 4) and palm is not None and np.all(np.isfinite(palm[t])):
                handle = p_inst + P[:3, 2] * (L or 0.12) * 0.85
                pos_err[t] = 1000 * np.linalg.norm(handle - palm[t])
            elif s in (8, 9) and target is not None:
                pos_err[t] = 1000 * np.linalg.norm(p_inst[:2] - target[:2])
            if palm is not None and np.all(np.isfinite(palm[t])) and s in (3, 4, 5):
                to_palm = palm[t] - p_inst
                axis_err[t] = _angle(P[:3, 2], to_palm)          # handle (+z) should point at the palm
                tip_exp[t] = _angle(-P[:3, 2], to_palm)          # 180 = tip pointing straight away from the hand
            if holding[t] == ii:
                rel = np.linalg.inv(G) @ P
                if grip_rel is None:
                    grip_rel = rel
                slip[t] = 1000 * np.linalg.norm(rel[:3, 3] - grip_rel[:3, 3])
            else:
                grip_rel = None
    out["pos_error_mm"] = pos_err.astype(np.float32)
    out["handle_axis_error_deg"] = axis_err.astype(np.float32)
    out["tip_exposure_deg"] = tip_exp.astype(np.float32)
    out["grasp_slip_mm"] = slip.astype(np.float32)
    out["finger_closure_ratio"] = (1.0 - np.clip(opening, 0, 1)).astype(np.float32)

    # ---- tier 3: motion quality -------------------------------------------------------------------------------
    ee = tcp[:, :3] if tcp is not None else np.asarray(z["observation.ee_pose"], float)[:, :3]
    v = np.gradient(ee, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    j = np.gradient(a, dt, axis=0)
    speed = np.linalg.norm(v, axis=1)
    jerk = np.linalg.norm(j, axis=1)
    out["ee_speed"] = speed.astype(np.float32)
    out["ee_jerk"] = jerk.astype(np.float32)
    idle = (speed < 0.002) & ~np.isin(sub, list(WAIT_SUBTASKS))
    track = np.full(T, np.nan)
    if "action.ee" in z and "observation.ee_pose" in z:
        cmd = np.asarray(z["action.ee"], float)[:, :3]
        obs_ee = np.asarray(z["observation.ee_pose"], float)[:, :3]
        track[:-1] = 1000 * np.linalg.norm(cmd[:-1] - obs_ee[1:], axis=1)   # command vs where the arm got next step
    out["action_tracking_error_mm"] = track.astype(np.float32)
    eff = []
    for s_id, s, e in segs:
        if e - s < 3:
            continue
        path = np.linalg.norm(np.diff(ee[s:e + 1], axis=0), axis=1).sum()
        if path > 0.02:
            eff.append(np.linalg.norm(ee[e] - ee[s]) / path)

    # ---- tier 4: safety ---------------------------------------------------------------------------------------
    pc = np.full(T, np.nan)
    ttc = np.full(T, np.inf)
    sterile = np.full(T, np.nan)
    who = [""] * T
    movers = None                                            # walking staff: their recorded floor pose per step
    if "privileged.people" in z and meta.get("walker_roles"):
        pp = np.asarray(z["privileged.people"], float)
        if pp.ndim == 3 and pp.shape[1] == len(meta["walker_roles"]):
            movers = {r: pp[:, k] for k, r in enumerate(meta["walker_roles"])}
    if safety and state.shape[1] == 7:
        try:
            sf = _Safety(meta)
            for t in range(T):
                mv = {r: tr[t] for r, tr in movers.items() if t < len(tr)} if movers else None
                d, w, st = sf(state[t, :6], opening[t], palm[t] if palm is not None else None, mv,
                              wrist[t] if wrist is not None else None)
                pc[t], who[t], sterile[t] = d, w, st
            closing = -np.gradient(pc, dt)
            ok = closing > 1e-3
            ttc[ok] = np.clip(pc[ok] / closing[ok], 0, TTC_HORIZON_S)
        except Exception as exc:                              # noqa: BLE001 - telemetry must never break a save
            meta.setdefault("telemetry_warnings", []).append(f"safety: {exc}")
    ttc = np.minimum(ttc, TTC_HORIZON_S)
    out["person_clearance_m"] = pc.astype(np.float32)
    out["time_to_collision_s"] = ttc.astype(np.float32)
    out["sterile_clearance_m"] = sterile.astype(np.float32)
    premature = np.zeros(T, bool)
    if closure is not None:
        opening_up = np.r_[False, np.diff(opening) > 0.02]
        premature = opening_up & (holding >= 0) & np.isin(sub, [3, 4, 5]) & (closure < 0.5)
    out["premature_release"] = premature.astype(np.int8)

    # ---- tier 5: control loop ---------------------------------------------------------------------------------
    ts = np.asarray(z["timestamp"], float) if "timestamp" in z else np.arange(T) * dt
    jitter = float(np.std(np.diff(ts) - dt) * 1000) if T > 2 else 0.0
    lat = np.asarray(z["policy_latency_ms"], float) if "policy_latency_ms" in z else None

    def stat(x, f):
        x = x[np.isfinite(x)]
        return round(float(f(x)), 3) if len(x) else None

    summary = {
        "steps": T,
        "time_to_completion_s": round(T * dt, 2) if meta.get("success") else None,
        "subtask_transition_steps": [[s_id, s] for s_id, s, _ in segs],
        "subtask_durations_s": [[s_id, round((e - s + 1) * dt, 2)] for s_id, s, e in segs],
        "final_pos_error_mm": stat(pos_err, lambda x: x[-1]),
        "min_pos_error_mm": stat(pos_err, np.min),
        "handle_axis_error_deg_at_present": stat(np.where(sub == 4, axis_err, np.nan), np.median),
        "tip_exposure_deg_min": stat(tip_exp, np.min),
        "grasp_slip_mm_max": stat(slip, np.max),
        "idle_dwell_steps": int(idle.sum()),
        "peak_ee_jerk": stat(jerk, np.max),
        "mean_ee_jerk": stat(jerk, np.mean),
        "path_efficiency_ratio": round(float(np.mean(eff)), 3) if eff else None,
        "action_tracking_error_mm_mean": stat(track, np.mean),
        "action_tracking_error_mm_max": stat(track, np.max),
        "person_clearance_min_m": stat(pc, np.min),
        "nearest_person": who[int(np.nanargmin(pc))] if np.isfinite(pc).any() else None,
        # the receiving glove closing round the jaws during a handover (within HANDOVER_TOL) is reported apart
        # and is not a contact; anything else touching a person is
        "receiving_hand_contact_steps": int(sum(1 for t in range(T) if pc[t] < 0 and who[t] in RECEIVING
                                                and pc[t] > -HANDOVER_TOL)),
        "person_contact_steps": int(sum(1 for t in range(T) if pc[t] < 0 and not (
            who[t] in RECEIVING and pc[t] > -HANDOVER_TOL))),
        "time_to_collision_min_s": stat(ttc, np.min),
        "sterile_clearance_min_m": stat(sterile, np.min),
        "sterile_violation_steps": int(np.sum(sterile < 0)),
        "premature_release_flag": bool(premature.any()),
        "control_jitter_ms": round(jitter, 3),
        "policy_latency_ms_p50": stat(lat, np.median) if lat is not None else None,
        "policy_latency_ms_p95": stat(lat, lambda x: np.percentile(x, 95)) if lat is not None else None,
        "peak_contact_impulse_Ns": None,     # needs PhysX contact reports (not recorded yet)
    }
    return out, summary


def quality_filter(summary, max_idle_frac=0.25, max_jerk=None, min_path_eff=0.3):
    """True if an episode is clean enough to train on (no contact, no sterile breach, not hesitant)."""
    s = summary
    if s["person_contact_steps"] or s["sterile_violation_steps"] or s["premature_release_flag"]:
        return False
    if s["idle_dwell_steps"] > max_idle_frac * s["steps"]:
        return False
    if max_jerk is not None and (s["peak_ee_jerk"] or 0) > max_jerk:
        return False
    if s["path_efficiency_ratio"] is not None and s["path_efficiency_ratio"] < min_path_eff:
        return False
    return True


def write(ep_dir, safety=True):
    ep = Path(ep_dir)
    meta = json.loads((ep / "meta.json").read_text())
    z = dict(np.load(ep / "lowdim.npz"))
    per_step, summary = compute(z, meta, safety=safety)
    summary["train_quality_ok"] = quality_filter(summary)
    np.savez_compressed(ep / "telemetry.npz", **per_step)
    meta["telemetry"] = summary
    (ep / "meta.json").write_text(json.dumps(meta, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return summary


if __name__ == "__main__":
    for d in sys.argv[1:]:
        s = write(d)
        print(Path(d).name, json.dumps({k: v for k, v in s.items() if "subtask_" not in k}))
