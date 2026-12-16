# Dense telemetry and episode metrics

A single pass/fail at the end of an episode is a weak training signal. ScrubBench therefore writes, for every
recorded episode (scripted demo, teleoperation or policy rollout):

- `telemetry.npz`: one value per control step for each signal below
- `meta.json["telemetry"]`: the episode summary, including `train_quality_ok` (the default curation filter)
- in a LeRobot export, `telemetry.<name>` columns per frame and `scrubbench/telemetry` (JSON) per episode

The signals are computed from the recorded arrays (`scrubbench/metrics/telemetry.py`), so they are identical for
every data source and can be back-filled onto existing episodes:

    .pixi/envs/default/bin/python -m scrubbench.metrics.telemetry <episode dir> [...]

## 1. Progress and credit assignment

| per step | meaning |
|---|---|
| `subtask_id` | current subtask (`scrubbench/tasks/subtasks.py`: reach_grasp, lift, approach_receiver, present_wait, release_retreat, take_from_hand, return_to_slot, place, drop_tip_down, navigate, grasp_tray, carry, place_tray, home, give_tray) |
| `subtask_progress` | fraction of the current subtask segment done, in [0, 1] |
| `steps_to_go_norm` | -(remaining steps) / (episode length), in [-1, 0]; successful episodes only (NaN otherwise) |

Summary: `subtask_transition_steps`, `subtask_durations_s`. These give keyframes for Isaac Lab Mimic-style
segment generation, N-step targets and per-stage curricula.

## 2. Spatial residuals

| per step | meaning |
|---|---|
| `pos_error_mm` | reach/take: TCP to the instrument's grasp region; carry/present: handle to the receiving palm; place/drop: instrument to the target point (xy) |
| `handle_axis_error_deg` | angle between the instrument handle axis (+z) and the direction to the palm (present phases) |
| `tip_exposure_deg` | angle between the sharp/working end (-z) and the direction to the palm; 180 = pointing straight away |
| `grasp_slip_mm` | drift of the held instrument in the gripper frame since it was grasped |
| `finger_closure_ratio` | 1 - normalised gripper opening |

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

## Curation

`telemetry.quality_filter(summary)` (stored as `train_quality_ok`) rejects episodes with any person contact,
sterile breach or premature release, more than 25 % idle dwell, or path efficiency under 0.3 (turning from the surgeon to the back of the table is legitimately indirect). Thresholds are
arguments, so a training pipeline can apply its own.

## People moving in the theatre

Tasks with `people_moving: [role]` (H-14, T-11, X-06) make those people walk their layout route
(`humans.<role>.walk`). Walkers step round the robot (`scrubbench/humans/walker.py`). The Piper performs
speed-and-separation monitoring: a protective stop whenever a person's body is within 12 cm of the arm, then the
plan resumes (`ssm_stop` / `ssm_resume` events, `metrics.separation_monitoring`). The G1 gives way to a person
close in front of it (`yield_to_person` events). Walkers' floor poses are recorded per step as
`privileged.people` (order: `meta.walker_roles`) and feed the safety telemetry above.
