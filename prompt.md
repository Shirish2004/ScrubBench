# Claude Code prompt: evolve ScrubBench (yield-first data, mobile manipulation, humanoid, richer suite)

Paste this file as the task for Claude Code, run from the ScrubBench repo root. Work autonomously, in the
loop described in §0, and stop only at the conditions in §12. Everything in this prompt is a plan: numbers
marked *target* are goals to measure against, not results.

---

## 0. How to work

1. **Measure before changing.** The author reports more failed episodes than with previous strategies, but
   not which tasks or why. Do not guess. Phase 0 establishes the facts.
2. **One change at a time, measured.** Loop: pick the lowest-yield task → diagnose from logs → form one
   hypothesis → make the smallest change → check on 50 *tuning* seeds → confirm on 100 *audit* seeds →
   record before/after in `docs/yield.md` → commit → next task.
3. **Seed discipline** (to avoid tuning on the test): tuning seeds 0–999, audit seeds 5000–5999, reporting
   seeds 10000+. Never tune on audit or reporting seeds.
4. **Keep the existing interfaces.** Do not rename tasks or break `scrubbench collect/export/check/docs`,
   existing flags or the LeRobot exporter. Add flags and YAML keys; keep old behaviour as the default where
   it was valid.
5. **Time-box.** If one fix needs more than about a day of work or a design decision, stop, write the
   finding in `docs/yield.md` under "blocked", and move on.
6. **Be honest in reports.** Report yield as accepted / simulated attempts, say how many seeds, and never
   describe a target as achieved without the measurement.

## 1. Read first

`README.md`, `docs/customization.md`, `docs/metrics.md`, `docs/task_suite.md`, `docs/tasks.md`, `dev.md`,
`scrubbench/core/` (schema, registry, checks), `scrubbench/tasks/` (specs, predicates, subtasks),
`scrubbench/oracles/` (grasps, motion primitives, `tasks.py`), `scrubbench/env.py`,
`scrubbench/humanoid_env.py`, `scrubbench/humans/` (receiver model, walker), `scrubbench/sim/` (launcher,
world, GPU governor), `scrubbench/embodiments/`, `scrubbench/scenes/`, `scrubbench/data/` (recorder,
exporter), `scripts/`. Run `pixi run test` and `scrubbench tasks` to learn the current state. Note: `docs/tasks.md`
is generated and appears older than `docs/task_suite.md` (it lacks H-11..H-14, T-11, X-06, the i4h tasks);
regenerate it with `scrubbench docs` in Phase 7. `README.md` says the exporter writes LeRobot v3.0 while
`docs/customization.md` says v2.1: check the code and make the docs agree.

## 2. Goals and non-negotiables

Goals: (a) **high-quality data at high yield**, success-only; (b) an **efficient** collection pipeline;
(c) an **elaborate, well-structured suite** including mobile manipulation on the Isaac Sim asset
`Clearpath/RidgebackFranka/ridgeback_franka.usd`; (d) a **better humanoid on the 1X NEO asset (replacing the Unitree G1)** (safety, collision, then a
locomotion policy); (e) correct language annotations.

Non-negotiables:

- **Only successful episodes are kept.** A recorded episode must pass the strict success predicate *and*
  the safety rules (no robot-person contact, no sterile breach, no premature release, nothing dropped)
  *and* `train_quality_ok`. Failed attempts leave no video and no arrays, only one line in `rejects.jsonl`.
- **Never weaken a success predicate to raise yield.** Relaxation is allowed only as a named `difficulty`
  profile in the task YAML (`easy`, `standard`, `hard`), recorded in `meta.json`. Demos use `easy` and
  `standard`; `hard` is for evaluation.
- **Simulator ground truth never reaches the policy** (unchanged): privileged data only with `--privileged`.
- **Respect the GPU governor** in `scrubbench/sim/`. Assume a single GPU of about 14 GiB; do not run more
  Isaac processes than the governor allows.

## 3. Task suite v2 (the spec to implement)

### S0. Principles of suite v2

1. **Yield first.** Every task carries a *yield target* (accepted episodes / simulated attempts). A task is
   `ready` only when its scripted oracle meets the target on 100 fresh seeds. Below target it is
   `ready-low-yield` and is not advertised as a benchmark task. Targets are goals, not measurements.
2. **Relaxation is explicit.** Conditions may be relaxed, but only through a named `difficulty` profile
   (`easy`, `standard`, `hard`) in the task YAML, never by silently editing a success threshold. The profile
   name is stored in every episode's `meta.json`. Demos are collected on `easy` and `standard`; `hard` is
   for evaluation and stress tests.
3. **Only successes are kept.** A failed attempt writes no video and no arrays. Only a tiny line in
   `rejects.jsonl` (task, seed, cause, step) survives, so the yield can be measured and improved.
4. **Mobile = park-and-manipulate.** The base drives to a precomputed standoff pose, stops, then the existing
   fixed-base arm oracle runs. No whole-body coordination in v2; it comes later as a stretch.
5. **Humanoid in tiers, on the 1X NEO.** Tier 1 keeps a kinematic base and fixes safety, collision and arm
   control. Tier 2 swaps the legs for a locomotion policy trained for the NEO, tracking velocity commands.
   Tier 3 adds physical grasps in place of assisted attachment.
6. **Language is data.** Sub-task text, instructions and descriptions are validated by tests; no task may
   ship with placeholder phrases (for example "place the scalpel on the Mayo tray" in a sorting task).
7. **Same safety rules everywhere:** no robot-person contact, nothing dropped, no robot part inside the
   sterile no-go volume.

Status words: **ready** (oracle meets its yield target), **ready-low-yield**, **build**, **planned**.
Yield targets: L1 ≥ 95%, L2 ≥ 90%, L3 ≥ 80% for fixed-arm tasks; first pass for new mobile tasks ≥ 70%,
then ≥ 85%.

### S1. Track A, fixed-arm tabletop (Piper; Franka variants via the mobile base parked)

| id | task | level | reuses oracle | code needed | status |
|---|---|---|---|---|---|
| H-01 | rack → surgeon's hand, handle first | L1 | handover | none | ready, re-measure yield |
| H-02 | take a used instrument back to its slot | L2 | take_back | none | ready, re-measure |
| H-03 | handover with look-alike distractor | L2 | handover | none | ready, re-measure |
| H-04 | handover to a drifting hand | L2 | handover | none | ready, re-measure |
| H-05 | queue of requests with exchanges | L3 | handover_sequence | thin-instrument grasp (tweezers) | ready-low-yield |
| H-07 | surgeon withdraws mid-transfer | L3 | handover_recover | none | ready, re-measure |
| H-08 | request changes mid-transit | L2 | handover_interrupt | none | ready, re-measure |
| H-09 | needle driver, jaws away from the palm | L2 | handover | `easy` profile (25 mm / 20°), `standard` 40 mm / 30° | ready, re-measure |
| H-11 | capped syringe → surgeon | L1 | handover | none | ready, re-measure |
| H-12 | used syringe, needle-first into sharps bin | L2 | sharps | none | ready, re-measure |
| H-13 | syringe to the anaesthetist | L2 | handover | none | ready, re-measure |
| H-14 | handover while the circulating nurse walks behind (protective stop at 12 cm) | L3 | handover + SSM | stop/resume must not time out | ready, re-measure |
| **H-15** | **handover by description** ("the long scissors", "the one with teeth", "the curved one") | L2 | handover | instrument attribute list in the catalogue; templates | **new, YAML** |
| **H-16** | **receiver variants**: left hand, palm slightly pronated, receiver on the opposite side of the table | L2 | handover | receiver pose presets; reachability check | **new, YAML + layout** |
| **H-17** | **extended instrument pool** (Metzenbaum scissors, Kelly clamp, towel clip) | L2 | handover, take_back | catalogue labels; grasp widths | **new, YAML** |
| **H-19** | **ultrasound probe handover** to a sonographer's hand | L2 | handover | probe prop (from i4h) | **planned** |
| T-01 | lay instruments on the Mayo tray per spatial instruction | L2 | place | none | ready, re-measure |
| T-02 | scalpel tip-down into the sharps container | L2 | sharps | none | ready, re-measure |
| T-03 | scissors from the rack onto the Mayo tray | L1 | place | none | ready, re-measure |
| T-08 | sort used instruments into sharp / blunt baskets | L2 | sort | **fix sub-task text** | ready, fix annotations |
| T-11 | scalpel into sharps while the circulating nurse walks past | L3 | sharps + SSM | none | ready, re-measure |
| M-05 | place on the Mayo tray outside the sterile no-go volume | L2 | place_sterile | alias **T-12** (tabletop task) | ready, fix annotations |
| M-06 | count and reconcile returned instruments | L3 | reconcile | alias **T-13**; fix annotations | ready, fix annotations |
| **T-14** | **gauze to basin** (rigid gauze-pad proxy) | L1 | place | prop only | **new** |
| **T-15** | **kit by list**: assemble the three named instruments on the tray in the requested order | L3 | place ×3 | list-conditioned templates | **new** |
| T-04, T-06, T-07, T-09, T-10 | needle count, trocar, blade loading, count under towel, peel-pack | L2–L3 | — | assets / cloth | planned |

ID aliases keep recorded episodes valid: M-05 and M-06 stay as stored but are tabletop tasks; the catalogue
shows `track: C`.

### S2. Track B, mobile manipulation (Clearpath Ridgeback-Franka, Isaac Sim asset)

Embodiment `ridgeback_franka`, asset `Clearpath/RidgebackFranka/ridgeback_franka.usd` (path relative to
`Isaac Sim/Robots`, BSD-3, 12 DOF per the asset page, also present in Isaac Lab). Scout-Piper stays a second
embodiment, planned.

**Cross-embodiment for free:** a serial arm with a parallel gripper needs no new code (see
`customization.md`). So H-01, H-02, H-03, H-11, T-01, T-02, T-03 and T-08 get a `ridgeback_franka`
variant by parking the base at the instrument table. Check the Franka gripper opening against each
instrument before enabling it.

| id | task | level | skills | yield target | priority |
|---|---|---|---|---|---|
| **M-14** | **go to station**: drive to a named station among walking staff, stop within 0.15 m and 10° | L1 | navigate | 95% | 1 |
| M-01 | fetch the instrument tray from the sterile store to the theatre table | L1 | navigate, grasp_handle, carry_level, place_tray | 85% | 2 |
| M-10 | place a kit on the bedside table outside the keep-out volume | L2 | navigate, place, keep_out | 85% | 3 |
| M-07 | carry a specimen container to the PACU hatch, tilt ≤ 15° | L2 | navigate, grasp, carry_level | 85% | 4 |
| M-02 | fetch the named instrument and hand it to the surgeon | L3 | navigate, pick, navigate, handover | 75% | 5 |
| **M-11** | **used basket to decontamination bench** (chains from T-08) | L2 | navigate, grasp_handle, place | 80% | 6 |
| **M-12** | **equipment to the anaesthetist** (syringe tray or probe) and hand over | L3 | navigate, pick, handover | 70% | 7 |
| M-03 | open a cabinet or drawer and retrieve an instrument set | L2 | navigate, open_drawer, pick | 70% | 8 |
| M-04 | push a case cart through a doorway while staff cross | L2 | navigate, grasp_handle, push, yield | 70% | 9 |
| M-09 | restock supply bins from a cart by reading their labels | L3 | navigate, pick, place, label grounding | 65% | 10 |
| M-08 | hang an IV bag on a pole hook | L2 | pick, hook | 60% | planned |

### S3. Track D, humanoid (1X NEO, replaces Unitree G1)

Embodiment `neo`, asset `1X/Neo/Neo.usd` (path relative to `Isaac Sim/Robots`; multiphysics variant
`1X/Neo/Neo.usda`). The asset page lists 33 joints, 34 links and 33 DOF, with mimic-joint, joint and
articulation APIs. **Licence:** NVIDIA's "3D Content Sharing Agreement" with 1X, not BSD or MIT like the Piper
and G1 assets. Reference the asset in place (`asset: isaac:Robots/1X/Neo/Neo.usd`), do not copy it into the
repo, and read the agreement before publishing datasets or videos that show the robot.

The `g1` embodiment and its recorded episodes stay as **legacy** (not extended, not deleted); the planned
`g1_revo2` is dropped.

Resolve from the USD, do not assume: the joint layout (legs, torso, neck, arms, hands); whether the hands are
simple coupled-finger grippers (the mimic joints suggest coupling); mass and reachable workspace; head
camera; whether a locomotion policy exists. The asset page does not mark the NEO as an Isaac Lab robot and no
pretrained NEO locomotion policy was found in the Isaac Sim docs, so plan to train one (Tier 2).

| id | task | level | tier needed | status |
|---|---|---|---|---|
| **X-05** | **walk-to-station**: navigate to a named station without carrying anything (calibrates the base controller) | L1 | Tier 1 | **new** |
| X-01 | carry the tray / ultrasound unit, back table → side table | L2 | Tier 1 | legacy episodes on `g1`; rebuild on `neo` |
| X-06 | X-01 while staff cross the aisle, robot yields | L2 | Tier 1 | legacy episodes on `g1`; rebuild on `neo` |
| X-02 | hand the tray / ultrasound unit to the anaesthetist | L2 | Tier 1 | planned |
| X-04 | push a case cart through a corridor with both hands on the handle | L3 | Tier 2 | planned |
| X-03 | open a spring-loaded door, then carry the tray through | L3 | Tier 2 | planned |
| **X-07** | **physical-grasp tray carry** (no attachment constraint) | L2 | Tier 3 | **planned** |

First-pass yield targets on `neo`: X-05 ≥ 90%, X-01 / X-06 ≥ 70%, then ≥ 85%. Reduce carried masses where
needed (tray about 1.5 kg instead of 3.5 kg) and record the mass in `meta.json`. If the NEO hands cannot
pinch a handle, carry the tray on both palms and forearms (check friction and tilt) or use assisted
attachment, and record `grasp_mode: assisted | support | physical`.

### S4. Track I (i4h), unchanged

Ultrasound liver scan (I-05), probe reach (I-06), liver reach-retract (I-03), tissue poke (I-01/02),
catheter navigation (I-07/08/09), scissors pick-and-place on SO-ARM (I-10). Converted with
`scripts/i4h_episode.py`; they go through the same success-only gate.

### S5. Priority order (what to build and fix first)

1. Yield audit of all ready tasks (Phase 0 of the prompt).
2. Fix the tasks that lose the most episodes (expected: thin instruments, H-05, H-14, T-11).
3. M-14, then M-01 on `ridgeback_franka`.
4. Humanoid Tier 1: safety and collision, X-05, then X-01 and X-06 re-measured.
5. New YAML-only Piper tasks: H-15, H-16, H-17, T-14, T-15.
6. Remaining mobile tasks in the order of the table in S2.
7. Humanoid Tier 2 (locomotion policy), then X-04 and X-03.

---

## 4. Phase 0: yield audit (diagnose first)

Write `scripts/yield_audit.py` and run it on every task that is `ready` today.

1. For each ready task run **50 episodes on audit seeds** (5000+), headless, with `--keep-failures` writing to
   a separate `failures/` tree (never to `raw/`). Record for every attempt: success, cause, step, wall time.
2. **Failure taxonomy** (derive from `meta.json` events and telemetry; where a cause cannot be derived, add
   the missing event emission first, then re-run):
   `PREFLIGHT_IK`, `PREFLIGHT_COLLISION`, `PREFLIGHT_GRASP`, `GRASP_MISS` (fingers closed on nothing),
   `GRASP_SLIP` (slip above threshold after lift), `DROP`, `WRONG_INSTRUMENT`, `PLAN_FAIL`, `TIMEOUT`,
   `SSM_DEADLOCK` (protective stop never resumes), `PERSON_CONTACT`, `STERILE_BREACH`, `PREMATURE_RELEASE`,
   `RECEIVER_TIMING` (hand never closes or closes before arrival), `SIM_UNSTABLE` (NaN, explosion,
   penetration above a threshold), `PREDICATE_FAIL:<key>` (end reached but a success key is false),
   `QUALITY_FILTER:<reason>`, `OTHER`.
3. **Regression hunt:** the author says earlier strategies had fewer failures. Use `git log` to list the
   changes to controllers, planners, physics settings, safety rules (SSM, people, sterile volumes) and
   success predicates. For the 3 worst tasks, run the same audit on the last commit before each suspect
   change (`git stash`/worktree; do not rewrite history) and find which change dropped the yield.
4. Output `analysis/yield/<date>/summary.md` with: per-task yield, attempts per accepted episode, wall
   seconds per accepted episode, cause histogram (top 5 per task), and a **ranked fix list** ordered by
   (episodes lost × ease of fix). Include the suspected regression, if found.
5. **Stop and show the table** before large changes. Small instrumentation fixes made during the audit are fine.

## 5. Phase 1: success-only collection pipeline

Implement in the collector (extend the existing `collect`; keep current flags working):

1. **Pre-flight validator** `preflight(task, params)`: a fast kinematic dry run with no physics: IK solves at
   every key waypoint with joint-limit margin, collision-free path, grasp candidate exists, receiver position
   in reach, sterile no-go clear. Reject and **resample parameters** (budget `max_resample`, default 20) before
   simulating. Report the pre-flight reject rate per task; if it exceeds about 30%, the sampler ranges are
   wrong, so fix the ranges or add a `difficulty` profile.
2. **Early abort** on a definite failure (drop, person contact, sterile breach, IK failure, stall beyond a
   timeout) to save compute.
3. **Bounded retry** with the same parameters but a different grasp candidate or timing jitter, up to
   `retries` (default 2), before the seed is rejected.
4. **Staging and atomic promotion:** record into `<raw>/.staging/<id>`; if the episode fails the strict gate,
   delete it; if it passes, move it into `raw/<task>/<mode>/...`. A crash must never leave partial episodes
   in `raw/`.
5. **`rejects.jsonl`** (small, no media): `{task, seed, attempt, cause, step, difficulty, wall_s}`.
6. **Yield statistics** `data/yield/<task>.json`: attempts, accepted, pre-flight rejects, cause histogram,
   mean wall seconds per accepted episode.
7. **CLI semantics:** `--episodes N` means *N accepted episodes*. Add `--until-success`, `--max-attempts`
   (default 4×N), `--difficulty easy|standard|hard`, `--retries`. `--keep-failures` writes to `failures/`
   only, for debugging.
8. **`meta.json` additions:** `collection: {attempt_index, retries_used, preflight_resamples, difficulty,
   yield_context}` and the versions of controller, physics profile and success spec.
9. *(optional)* `scripts/replay_check.py`: re-execute the stored actions for about 5% of accepted episodes and
   report the mismatch rate; report only, never block.

## 6. Phase 2: control and physics for high yield (Piper first, then Franka)

Treat each item as a hypothesis to confirm from the Phase 0 causes, not a list to apply blindly.

- **Grasp planning:** generate several candidate grasps per instrument (side, angled, top), score by
  clearance, reachability and compatibility with the receiving orientation (handle toward the palm), pick the
  best, keep the next as the regrasp option.
- **Approach and closure:** pre-grasp offset, slow final approach (about 5 cm/s over the last 8 cm), slow
  closure, a short settle dwell, then verify finger closure ratio is in a plausible band (fully closed means
  a miss); lift 1 cm and check slip is below a threshold before continuing. On failure regrasp with the next
  candidate.
- **Motion quality:** min-jerk or trapezoidal time-parameterisation with acceleration and jerk limits;
  speed caps near a person (about 0.15 m/s within 0.3 m of the hand).
- **Receiver handshake:** explicit events `hand_ready`, `instrument_in_zone`, `hand_closing`, `hand_closed`;
  the receiver starts closing after the handle has been in the zone for about 0.3 s; the oracle waits with a
  generous timeout. If `RECEIVER_TIMING` is a top cause, fix `humans/` before touching the arm.
- **Thin instruments (angled tweezers, known take-back failure in H-05):** pinch near the shaft with the
  fingertips aligned to the flat, with a dedicated grasp model. Until the yield for that instrument reaches
  the target, list it under `excluded_pool` (with the reason) for H-02/H-05 on `standard`, so the suite
  ships clean data. Re-include it when it passes.
- **Walker and SSM tasks (H-14, T-11):** check for deadlocks (stop, resume, stop). Add resume hysteresis
  (stop at 12 cm, resume at about 18 cm), allow several stop cycles, scale `max_steps` accordingly, and make
  sure walker routes do not dwell next to the arm.
- **Physics sweep** with `scripts/tune_physics.py --task H-01 --episodes 20` over: physics dt, solver
  position and velocity iterations, contact and rest offsets for small instruments, CCD, pad and instrument
  friction, gripper drive stiffness, damping and max force, instrument mass and inertia (keep plausible),
  sleep thresholds. Choose by yield and slip on tuning seeds, confirm on audit seeds, write the chosen values
  into the embodiment YAML, and keep a changelog table in `docs/yield.md`.
- **Targets (goals):** L1 ≥ 95%, L2 ≥ 90%, L3 ≥ 80% sim yield on 100 audit seeds; pre-flight reject rate
  ≤ 30%.

## 7. Phase 3: Ridgeback-Franka mobile manipulation

Architecture: **park-and-manipulate.** Navigate to a precomputed standoff pose, stop, run the fixed-base arm
oracle, navigate again.

1. **Inspect the asset before configuring anything.** Load
   `Clearpath/RidgebackFranka/ridgeback_franka.usd` (path relative to `Isaac Sim/Robots`; BSD-3; the asset page
   lists 12 DOF and says it is in Isaac Lab). Through the Isaac python server print the articulation: joint
   names, types, limits, drives, links, whether the base is driven by virtual x/y/yaw joints or by wheel
   joints, finger joints and TCP, mounted cameras, masses. Write `docs/embodiments/ridgeback_franka.md`. Do
   not assume joint names.
2. **Config:** `scrubbench new robot ridgeback_franka`; fill `arm.joints`, `arm.home`, `arm.kinematics`
   (TCP between the fingertips), `gripper`, `wrist_link`, pad friction. Use `asset: isaac:Robots/...` if that
   prefix resolves; otherwise `convert-urdf` or copy per the licence. Check the Franka gripper opening
   against every instrument and the tray/basket handles (datasheet values to verify in the asset: reach about
   0.85 m, payload about 3 kg, opening about 80 mm).
3. **Base controller** `control.type: holonomic_velocity`: if the asset exposes virtual base joints, drive
   their velocity targets with acceleration limits (most stable); if only wheels, implement the omnidirectional
   wheel kinematics. Limits: v ≤ 0.4 m/s, ω ≤ 0.6 rad/s, a ≤ 0.5 m/s² (lower when carrying). Log base pose,
   commanded twist and tracking error.
4. **Navigation:** occupancy map from the layout (the Isaac Sim occupancy-map extension or computed from layout
   boxes) with the footprint inflated; planner (A* or theta*), path smoothing, pure-pursuit for a holonomic
   base; slow near people and stop-and-wait for walkers (reuse the walker and SSM logic and events). Put
   `standoff:` poses in the layout `waypoints:`; extend `scrubbench check scene` to perturb each standoff pose
   (±5 cm, ±5°) and verify every slot and receiver position stays reachable.
5. **Robust parking:** after parking, the arm oracle must use the *actual* base pose, not the nominal one;
   add small base-pose noise at collection so oracles do not overfit exact parking.
6. **New oracle skills** in `oracles/mobile.py`: `navigate(station)`, `carry_level` (acceleration-limited base
   motion while holding an object), `grasp_handle` (pinch on a tray, basket or cart handle), `open_drawer`,
   `push`. Register oracles and add correct `subtasks.ORACLE_PHASES` text for each.
7. **Props** in `scenes/props.py` and `scenes/catalogue.py`: light handled tray, handled basket, cart (rigid body
   on low-friction contact), cabinet with a damped prismatic drawer and a pinchable handle, bedside table,
   PACU hatch ledge, decontamination bench. Start with the ones M-14, M-01, M-10, M-07 need.
8. **Cameras:** `head` (mast), `wrist`, `scene`, optional `overview`.
9. **Dataset layout:** `action = [base_vx, base_vy, base_wz, arm joint targets (7), gripper]`; `action.ee =
   [base twist (3), ee position (3), rot6d (6), gripper]`; `observation.state = [base pose (odom), arm
   joints, gripper]`; extend the exporter; document the layout in `docs/`.
10. **Order and acceptance:** M-14 → M-01 → M-10 → M-07 → M-02 → M-11 → M-12 → M-03 → M-04 → M-09. A task
    becomes `ready` only with: all success keys implemented in `predicates.py`, correct sub-task text,
    `scrubbench check task` clean, yield at or above the S2 target on 100 audit seeds, quality filter pass
    rate reported, and 20 episodes watched in `pixi run live` without anomalies.
11. **Free cross-embodiment:** after the arm is validated, enable the `ridgeback_franka` variants of H-01,
    H-02, H-03, H-11, T-01, T-02, T-03, T-08 by parking at the instrument table.

## 8. Phase 4: humanoid (1X NEO replaces the Unitree G1)

Asset: `1X/Neo/Neo.usd` (relative to `Isaac Sim/Robots`), 33 DOF per the asset page, **licence: NVIDIA 3D
Content Sharing Agreement with 1X**, not BSD like G1. Do not copy it into the repo; reference it in place and add
a `NOTICE` that points to the agreement. Flag to the author that datasets and videos showing the robot may be
subject to that agreement before any public release.

**4.0 Inspect, then configure.** Load the asset through the Isaac python server and print the articulation:
joint names, types, limits, drives, links, free or fixed base, legs, torso, neck, arms, hands (are the fingers
coupled by mimic joints?), masses, cameras. Write `docs/embodiments/neo.md`. Then
`scrubbench new robot neo` and fill in the arm chains, hand or gripper model, `control.type: kinematic_base`,
head camera, home pose and stance pose. Do not assume joint names or that the G1 settings transfer.

**4.1 Migration.** Keep the `g1` config and every G1 episode as **legacy** (do not delete, do not extend; drop
the planned `g1_revo2`). Add `scrubbench new scene theatre_neo --robot neo` from the G1 theatre layout and run
`scrubbench check scene` (reachability). Put `neo` in the `embodiments:` list of X-01, X-06, X-02, X-03, X-04 and
mark the `g1` entries legacy. Keep the camera arrangement that shows the humanoid inside the theatre.

**Tier 1 (do now): kinematic base, safety, collision, arm control.**
- The existing scripted gait is tied to G1 joints. Write a NEO base controller: root-path following with the legs
  in a stance pose, or a simple cyclic leg motion authored from joint trajectories if it looks acceptable;
  mark episodes `locomotion: kinematic`.
- Arms: replace named poses by IK to the handle targets (Pink or Pinocchio from the USD/URDF structure, or the
  existing LM IK), with joint limits, forearm and wrist clearance against the tray and body, and a level-tray
  constraint. If the hands cannot pinch a handle, use a palm-and-forearm support carry with a friction and tilt
  check, or assisted attachment; record `grasp_mode: assisted | support | physical`.
- Collision: inflated-footprint planning on the occupancy map, swept-volume check along the path and an arm
  envelope check at every step, early abort on violation; reuse the people yield/SSM events; speed cap about
  0.3 m/s near people. Make `scripts/collision_audit.py` a blocking part of collection.
- Add **X-05 walk-to-station** to calibrate the base controller (arrival error, heading error), then rebuild
  X-01 and X-06 on `neo` and measure them with the yield tools (first-pass targets: X-05 ≥ 90%, X-01/X-06 ≥ 70%).
- Reduce carried mass where needed (tray about 1.5 kg) and store it in `meta.json`; fix annotations (the tray
  goes on the instrument side table, not the Mayo tray).

**Tier 2 (next): locomotion policy for the NEO.** The asset page does not mark the NEO as an Isaac Lab robot and
no pretrained NEO locomotion policy was found, so treat this as a time-boxed engineering sub-project. Follow the
Isaac Sim humanoid workflow (prepare the humanoid USD, create a custom task in AGILE, configure and validate the
locomotion MDP, train and export, deploy), handling the mimic joints and training with arm perturbations and a
payload. Interface: velocity commands in, leg joint targets out, upper body by IK plus PD. Gate before using it
in any oracle: walk 10 m and turn within tolerance, carrying 1.5 kg, in ≥ 95% of 50 trials, falls counted as
failures. Keep the kinematic base as the fallback; store `locomotion: policy`. Report progress and stop at the
time-box. Then X-04 (cart push, both hands on the handle) and X-03 (door).

**Tier 3 (later): physical grasp.** Handles with friction and a force-closure check in place of attachment
(X-07); `grasp_mode: physical`.

## 9. Phase 5: new and fixed tasks

Implement in the priority order of S5. For every new task provide: the YAML entry (use `scrubbench new task`),
`difficulty` profiles, `yield_target`, `instrument_pool` / `excluded_pool` with reasons, success keys (each
evaluated in `predicates.py`), correct sub-task text, `description` and `instruction_templates`
(H-15 needs attribute-based phrases; H-16 needs receiver presets; T-15 needs list-conditioned templates),
and a test. YAML-only tasks (H-15, H-16, H-17, T-14, T-15) must reuse existing oracles. Add ID aliases so
M-05/M-06 are also T-12/T-13 without invalidating stored episodes.

## 10. Phase 6: data richness and annotation correctness

1. **Annotation tests** (pytest): for every ready task, every sub-task instruction names the correct object and
   target (a sorting task may not say "place the scalpel on the Mayo tray"); every placeholder is resolved;
   `done_when` text matches the predicate; instruction templates parse. Fix T-08, M-05, X-01 and any other
   failures the tests find.
2. **Annotations from the simulator** behind `--annotations depth,seg,bbox,hand` (default off for the heavy
   ones): depth per camera, instance segmentation with an `id → label` map in `meta.json`, tight 2D bounding
   boxes for instruments, 3D hand joint markers of the surgeon in the world frame and in pixel coordinates,
   camera intrinsics and extrinsics per frame. Use the Replicator annotators. Store depth as 16-bit
   millimetres in compressed sidecar files; check what the pinned LeRobot version supports before adding them
   as dataset features. Estimate and print the storage per episode.
3. **Throughput:** profile one episode (physics, render, encode, disk). Render cameras only on control
   steps, lower the resolution of non-policy cameras, and add `--workers N` multi-process collection limited
   by the GPU governor. Report accepted episodes per hour before and after.
4. **Synthetic data generation:** integrate Isaac Sim Replicator for scene variation (lighting, instrument
   textures, distractors) as an optional `--sdg` mode, collected on top of the success-only gate.

## 11. Phase 7: docs, tests, `dev.md`, reporting

- Regenerate `docs/tasks.md` with `scrubbench docs`; sync `docs/task_suite.md` with S0–S5; reconcile the
  LeRobot version statement; update the task count in `README.md`.
- Add `docs/yield.md`: method, seed policy, per-task before/after table, physics-profile changelog, blocked items.
- Run `pixi run test` and `scrubbench check` on every robot, scene and task (non-zero exit blocks the work).
- Update `dev.md`: mark finished items, add new ones, never mark an item done without a measurement.

## 12. Guardrails and stop conditions

- Do not edit the WardZero assets, delete existing episodes, or delete the legacy `g1` config and its episodes.
  Do not copy the NEO asset into the repo (licence). Commit after every verified step with a message
  that includes the before/after yield.
- No per-seed hacks, no hard-coded special cases for audit seeds, no silent threshold changes.
- Record every parameter change in the `docs/yield.md` changelog.
- Stop and report if: the pre-flight reject rate stays above 50% after sampler fixes; the same task fails to
  improve after three hypotheses; a change would alter the public task interface; a licence is unclear.

## 13. Definition of done and report

Done when: (1) every ready task has a measured yield on 100 audit seeds and meets its target or is marked
`ready-low-yield` with the reason; (2) the collector keeps only strict, quality-filtered successes and writes
no failed media; (3) `ridgeback_franka` exists with M-14, M-01, M-10 and M-07 at or above target, and the
free cross-embodiment variants validated; (4) the humanoid Tier 1 items are done on `neo` and X-05, X-01, X-06 are
re-measured; (5) annotation tests pass; (6) docs and `dev.md` are updated.

Final report (fill with measurements only):

| task | yield before | yield after | attempts per accepted | wall s per accepted | top causes before → after | change |
|---|---|---|---|---|---|---|