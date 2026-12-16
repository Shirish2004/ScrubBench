# ScrubBench task suite (v2)

Every task is something a scrub nurse, circulating nurse or theatre assistant does in a real case. Each one
has a success check that a supervisor could verify by looking. v2 adds yield targets, explicit difficulty
profiles, a mobile-manipulation track on the Clearpath Ridgeback-Franka and a tiered humanoid plan.
The implementation prompt is `claude prompt.md`; progress is tracked in `dev.md`.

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

## People in the theatre

* **Surgeon**: receives instruments with a natural open-palm reach (forearm forward, palm up, slight
  supination); hands instruments back; may hesitate or drift (H-04, H-07). H-16 adds left-hand and
  opposite-side receiver presets.
* **Scrub nurse**: stands by the instrument table.
* **Circulating nurse** (navy scrubs, not scrubbed in): walks a layout route with a procedural gait, pauses at
  the count board, and steps round the robot (H-14, T-11, X-06, M-14). The Piper makes a protective stop when
  she is within 12 cm and resumes with hysteresis; mobile bases slow near people and wait; the humanoid waits while
  she is close in front of it. See `docs/metrics.md`.
* **Anaesthetist**: at the head of the table, steps to the machine and back (H-13, M-12, X-02).
* **Sonographer**: receives the ultrasound probe (H-19, planned).
* **Patient**: supine, draped.

Collision rule for every task: robot ↔ person clearance > 0 at every frame, enforced during collection
(early abort) and checked afterwards by `scripts/collision_audit.py`.

## Data gate (applies to every task)

An episode is kept only if it passes the strict success predicate, the safety rules and `train_quality_ok`.
Failed attempts leave no media; one line in `rejects.jsonl` records the cause. Per-task yield is measured on
100 audit seeds and published in `docs/yield.md`.