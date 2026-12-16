# Dense telemetry, episode metrics and collection yield

A single pass/fail at the end of an episode is a weak training signal. ScrubBench therefore writes, for every
**kept** episode (scripted demo, teleoperation or policy rollout):

- `telemetry.npz`: one value per control step for each signal below
- `meta.json["telemetry"]`: the episode summary, including `train_quality_ok` (the default curation filter)
- in a LeRobot export, `telemetry.<name>` columns per frame and `scrubbench/telemetry` (JSON) per episode

The signals are computed from the recorded arrays (`scrubbench/metrics/telemetry.py`), so they are identical for
every data source and can be back-filled onto existing episodes:

    .pixi/envs/default/bin/python -m scrubbench.metrics.telemetry <episode dir> [...]

> **Marker convention.** Items tagged **(v2)** are specified in `claude prompt.md` and are not implemented until
> `dev.md` says so. Untagged items describe what exists today.

## 0. The acceptance gate and collection yield *(v2)*

Only successful episodes are kept. An attempt is accepted if and only if all three hold:

1. the **strict success predicate** of the task passes (`predicates.py`; thresholds from the chosen `difficulty`
   profile),
2. the **safety rules** hold: no robot-person contact, no sterile breach, no premature release, nothing dropped,
3. `train_quality_ok` is true (see Curation).

A failed attempt writes no video and no arrays. It leaves one line in `rejects.jsonl`:

    {task, seed, attempt, cause, step, difficulty, wall_s}

**Cause codes:** `PREFLIGHT_IK`, `PREFLIGHT_COLLISION`, `PREFLIGHT_GRASP`, `GRASP_MISS`, `GRASP_SLIP`, `DROP`,
`WRONG_INSTRUMENT`, `PLAN_FAIL`, `TIMEOUT`, `SSM_DEADLOCK`, `PERSON_CONTACT`, `STERILE_BREACH`, `PREMATURE_RELEASE`,
`RECEIVER_TIMING`, `SIM_UNSTABLE`, `PREDICATE_FAIL:<key>`, `QUALITY_FILTER:<reason>`, `OTHER`.

**Collection metrics** (per task, in `data/yield/<task>.json` and `docs/yield.md`):

| metric | definition |
|---|---|
| `sim_yield` | accepted episodes / simulated attempts (pre-flight rejects excluded) |
| `preflight_reject_rate` | rejected parameter draws / all draws; above about 30% means the sampler ranges are wrong |
| `attempts_per_accepted` | simulated attempts per accepted episode |
| `wall_s_per_accepted` | wall-clock seconds per accepted episode (render, physics, encode, disk) |
| `retries_used` | mean retries before acceptance |
| `cause_histogram` | counts per cause code over rejected attempts |

Yield is always reported with the number of seeds and the seed split: tuning seeds 0–999, audit seeds 5000–5999,
reporting seeds 10000+. Never tune on audit or reporting seeds. Targets: L1 ≥ 95%, L2 ≥ 90%, L3 ≥ 80% for
fixed-arm tasks (goals, not measurements); mobile and humanoid targets are in `task_suite.md`.

**`meta.json` additions** *(v2)*:

    "collection": {"attempt_index", "retries_used", "preflight_resamples", "difficulty", "yield_context"}
    "versions":   {"controller", "physics_profile", "success_spec"}
    "embodiment": {"locomotion": "kinematic|policy", "grasp_mode": "assisted|support|physical", "payload_kg"}

`difficulty` is one of `easy`, `standard`, `hard`; relaxations only exist as named profiles, never as silent edits
of a success threshold.

## 1. Progress and credit assignment

| per step | meaning |
|---|---|
| `subtask_id` | current subtask (`scrubbench/tasks/subtasks.py`: reach_grasp, lift, approach_receiver, present_wait, release_retreat, take_from_hand, return_to_slot, place, drop_tip_down, navigate, grasp_tray, carry, place_tray, home, give_tray; mobile *(v2)*: park, grasp_handle, carry_level, open_drawer, push) |
| `subtask_progress` | fraction of the current subtask segment done, in [0, 1] |
| `steps_to_go_norm` | -(remaining steps) / (episode length), in [-1, 0]; successful episodes only (NaN otherwise) |

Summary: `subtask_transition_steps`, `subtask_durations_s`. These give keyframes for Isaac Lab Mimic-style
segment generation, N-step targets and per-stage curricula.

**Annotation correctness** *(v2)*: the text of every subtask must name the right object and target for *that
step* (the second instrument of a sequence, the basket of a sorting task). `pytest` checks this for every ready
task; a task with placeholder text cannot be `ready`.

## 2. Spatial residuals

| per step | meaning |
|---|---|
| `pos_error_mm` | reach/take: TCP to the instrument's grasp region; carry/present: handle to the receiving palm; place/drop: instrument to the target point (xy) |
| `handle_axis_error_deg` | angle between the instrument handle axis (+z) and the direction to the palm (present phases) |
| `tip_exposure_deg` | angle between the sharp/working end (-z) and the direction to the palm; 180 = pointing straight away |
| `grasp_slip_mm` | drift of the held instrument in the gripper frame since it was grasped |
| `finger_closure_ratio` | 1 - normalised gripper opening; a value near 1 means the fingers closed on nothing (`GRASP_MISS`) |

## 3. Trajectory quality and throughput

| per step | summary |
|---|---|
| `ee_speed`, `ee_jerk` | `peak_ee_jerk`, `mean_ee_jerk` (m/s^3) |
| `action_tracking_error_mm` (command vs. reached TCP one step later) | `action_tracking_error_mm_mean/max` |
| | `time_to_completion_s`, `idle_dwell_steps` (still while not waiting for a person), `path_efficiency_ratio` (straight-line / executed path per segment) |

## 4. Safety, contact and sterile margins

| per step | summary |
|---|---|
| `person_clearance_m`: robot (links, gripper, camera) to the nearest person (static staff, the receiving hand, **walking staff at their recorded position**) | `person_clearance_min_m`, `nearest_person`, `person_contact_steps` |
| `time_to_collision_s`: clearance / closing speed, capped at 10 s | `time_to_collision_min_s` |
| `sterile_clearance_m`: signed distance to the layout's `sterile_no_go` boxes (negative = inside) | `sterile_clearance_min_m`, `sterile_violation_steps` |
| `premature_release`: the gripper opened on a held instrument before the receiving hand closed | `premature_release_flag` |

`peak_contact_impulse_Ns` is reserved (needs PhysX contact reports, not recorded yet).

## 5. Control loop

`control_jitter_ms` from the recorded timestamps; `policy_latency_ms_p50/p95` when the policy runner records
`policy_latency_ms`.

## 6. Receiver handshake *(v2)*

Handover failures are often receiver-side. The receiver model emits events with step indices, and the telemetry
summary stores the intervals:

| event | meaning |
|---|---|
| `hand_ready` | open palm in the receiving pose |
| `instrument_in_zone` | handle inside the receiving zone |
| `hand_closing` | the receiver starts closing (after about 0.3 s in the zone) |
| `hand_closed` | the hand has closed around the handle |

Summary: `zone_to_close_s`, `close_to_release_s`, `receiver_timeout_flag` (the hand never closed within the wait
timeout, cause `RECEIVER_TIMING`).

## 7. Mobile base and carried objects *(v2)*

For `ridgeback_franka` (holonomic base) and any mobile robot:

| per step | summary |
|---|---|
| `base_pose` (odom), `base_cmd_twist`, `base_tracking_error_m`, `base_heading_error_deg` | `arrival_error_m`, `arrival_heading_error_deg` at each station |
| `base_speed`, `base_accel` | `peak_base_accel`, limits v ≤ 0.4 m/s, ω ≤ 0.6 rad/s, a ≤ 0.5 m/s² while carrying |
| `parking_pose_error` (actual vs nominal standoff) | `parking_error_mm`, `parking_error_deg` (the arm oracle must use the actual pose) |
| `carried_tilt_deg` | `carried_tilt_max_deg` (M-07 limit 15°, tray tasks limit 10°) |
| `footprint_clearance_m` (inflated footprint to obstacles and people) | `footprint_clearance_min_m`, `yield_to_person` and `ssm_stop`/`ssm_resume` counts |
| `path_efficiency_ratio` (as in §3, per navigation segment) | `path_length_m`, `nav_time_s` |

## 8. Humanoid (1X NEO; Unitree G1 data is legacy) *(v2)*

| per step | summary |
|---|---|
| `footprint_clearance_m`, `arm_envelope_clearance_m` (swept volume of the arms and carried tray to people and obstacles) | `footprint_clearance_min_m`, `arm_envelope_clearance_min_m` |
| `tray_tilt_deg` | `tray_tilt_max_deg` |
| `base_tracking_error_m`, `base_heading_error_deg` | `arrival_error_m`, `arrival_heading_error_deg` |
| `fall_flag` (policy locomotion only) | `fall_count` |
| `payload_kg` | stored in `meta.json` |

Episodes carry `locomotion: kinematic | policy` and `grasp_mode: assisted | support | physical`. Do not mix them
in one training split without saying so.

## Curation

`telemetry.quality_filter(summary)` (stored as `train_quality_ok`) rejects episodes with any person contact,
sterile breach or premature release, more than 25 % idle dwell, or path efficiency under 0.3 (turning from the
surgeon to the back of the table is legitimately indirect). Thresholds are arguments, so a training pipeline can
apply its own. Since the collector keeps only accepted episodes *(v2)*, `train_quality_ok` is true for every
episode under `raw/`; a pipeline that wants looser or stricter curation re-evaluates the stored telemetry.

## Annotations from the simulator *(v2)*

Behind `--annotations depth,seg,bbox,hand` (the heavy ones are off by default):

| flag | content |
|---|---|
| `depth` | depth per camera, 16-bit millimetres, compressed sidecar files |
| `seg` | instance segmentation with an `id → label` map in `meta.json` |
| `bbox` | tight 2D bounding boxes for instruments, per frame |
| `hand` | 3D hand joint markers of the surgeon, in the world frame and in pixel coordinates |
| always | camera intrinsics and extrinsics per frame |

Print the storage per episode before enabling them for a large run, and check what the pinned LeRobot version
supports before adding depth as a dataset feature.

## People moving in the theatre

Tasks with `people_moving: [role]` (H-14, T-11, X-06, M-14) make those people walk their layout route
(`humans.<role>.walk`). Walkers step round the robot (`scrubbench/humans/walker.py`). The Piper performs
speed-and-separation monitoring: a protective stop whenever a person's body is within 12 cm of the arm, then the
plan resumes (`ssm_stop` / `ssm_resume` events, `metrics.separation_monitoring`); *(v2)* resume uses hysteresis
(stop at 12 cm, resume at about 18 cm) and several stop cycles are allowed before a timeout. Mobile bases slow
near people and wait; the humanoid gives way to a person close in front of it (`yield_to_person` events).
Walkers' floor poses are recorded per step as `privileged.people` (order: `meta.walker_roles`) and feed the
safety telemetry above.