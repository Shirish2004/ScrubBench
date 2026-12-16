# Customising ScrubBench: robots, scenes and tasks

ScrubBench works like robosuite: three independent pieces are combined at run time.

| piece | file | made from | read by |
|---|---|---|---|
| robot (embodiment) | `scrubbench/embodiments/configs/<name>.yaml` | `templates/robot.yaml` | `scrubbench/embodiments/spec.py` |
| scene (layout) | `scrubbench/scenes/layouts/<name>.yaml` | `templates/scene.yaml` | `scrubbench/scenes/layout.py`, `stage_builder.py` |
| task | an entry in `scrubbench/tasks/specs/track_<x>_*.yaml` | `templates/task.yaml` | `scrubbench/core/schema.py`, `registry.py` |

A task names a layout (`layout:`) and the robots that can attempt it (`embodiments:`). A layout names the robot
it places (`robot.embodiment:`). All three are YAML; most changes need no Python.

> **Marker convention.** Items tagged **(v2)** are specified in `claude prompt.md` and `task_suite.md` and are
> not implemented until `dev.md` says so. Untagged items describe what exists today. Update the tags as the
> work lands.

```bash
scrubbench new robot my_arm                  # -> embodiments/configs/my_arm.yaml
scrubbench new scene theatre_my_arm --robot my_arm
scrubbench new task H-20 --track A --task-name my_handover
scrubbench check robot my_arm                # errors + what is still missing
scrubbench check scene theatre_my_arm        # also checks every rest slot and the receiving hand are reachable
scrubbench check task H-20
scrubbench tasks --detail H-20               # description, sub-tasks, success, per-robot status
scrubbench docs                              # regenerate docs/tasks.md
```

`check` exits non-zero on errors, so it can gate CI.

## 0. What "ready" means (read this first) *(v2)*

Nothing is `ready` because it runs once. Each piece has a gate:

| piece | ready when |
|---|---|
| robot | `scrubbench check robot` is clean; the articulation was inspected and written up in `docs/embodiments/<name>.md`; one existing task runs with it at its yield target |
| scene | `scrubbench check scene` is clean, including reachability under base-pose noise for mobile robots; walkers and sterile volumes are defined |
| task | every success key is implemented in `predicates.py`; sub-task text passes the annotation tests; `scrubbench check task` is clean; the **oracle yield on 100 audit seeds meets `yield_target`**; 20 episodes watched in `pixi run live` without anomalies |

Yield means accepted episodes divided by simulated attempts. Seed policy: tuning seeds 0–999, audit seeds
5000–5999, reporting seeds 10000+. Never tune on audit or reporting seeds. Details: `docs/yield.md`,
`docs/metrics.md`.

## 1. A new robot

1. **Inspect the asset before configuring anything** *(v2)*. Load the USD through the Isaac python server and
   print the articulation: joint names, types, limits, drives, links, free or fixed base, how the base is
   driven (virtual joints or wheels), finger and mimic joints, masses, cameras. Write `docs/embodiments/<name>.md`.
   Do not assume joint names, and do not assume settings transfer from another robot.
2. Convert the URDF with Isaac Sim's importer:
   ```bash
   scrubbench convert-urdf --urdf /path/my_arm.urdf --out assets/robots/my_arm      # arms (fixed base)
   scrubbench convert-urdf --urdf g1.urdf --out assets/robots/g1 --floating-base --robot-type Humanoid
   ```
   This writes `assets/robots/my_arm/my_arm.usda` (+ `payloads/`) and copies the URDF to `assets/robots/my_arm/urdf/`.
   Assets from the Isaac pack are used in place with `asset: isaac:Robots/...`.
   **Licence check:** assets under a restrictive agreement (for example the 1X NEO, "3D Content Sharing
   Agreement") are referenced in place, never copied into the repo, and get a `NOTICE`. Piper (MIT) and the
   Clearpath Ridgeback-Franka (BSD-3) can be shipped as the licence allows.
3. `scrubbench new robot my_arm` and fill in:
   - `arm.joints`, in order from the base, and `arm.home` (one value each).
   - `arm.kinematics.base_link / tip_link / tcp`: IK is solved on this chain, read from the URDF (any joint axes).
     The TCP must sit between the fingertips: every grasp is planned for it.
   - `gripper.joints`, `open`, `closed` (signs follow the URDF axes), `finger_links` (they get the high-friction pad material).
   - `wrist_link` for the wrist camera.
4. `scrubbench check robot my_arm`.

**Robot types and what else is needed:**

| robot | works without code | needs code |
|---|---|---|
| serial arm + parallel gripper (Piper, Franka) | everything: oracles, collection, teleop, export | - |
| other grippers (suction, dexterous hand) | scene, teleop of the arm | a grasp model in `oracles/grasps.py` and finger targets in `EmbodimentSpec.finger_targets` |
| dual arm | each arm as above | a second chain in the spec and a bimanual oracle |
| **mobile manipulator** (Clearpath Ridgeback-Franka, `Clearpath/RidgebackFranka/ridgeback_franka.usd`) *(v2)* | the arm part: every tabletop oracle with the base parked at a station | `control.type: holonomic_velocity` base controller, navigation, standoff poses, the oracle skills `navigate`, `carry_level`, `grasp_handle`, `open_drawer`, `push` |
| **humanoid** (1X NEO, `1X/Neo/Neo.usd`; the Unitree G1 is legacy) *(v2)* | `control.type: kinematic_base`: root-path following, arm IK to targets, tray carry with assisted or support grasp | `policy` locomotion controller (`base.policy`) for balance, trained for the NEO; physical-grasp handles |

**Mobile and humanoid architecture (v2).** Mobile tasks use *park-and-manipulate*: the base drives to a
precomputed standoff pose, stops, then the fixed-base arm oracle runs on the **actual** base pose (add small
base-pose noise at collection so oracles do not overfit exact parking). Humanoid data records
`locomotion: kinematic | policy` and `grasp_mode: assisted | support | physical`.

Gains (`drive`), solver iterations and pad friction are per robot. Tune them with
`scripts/tune_physics.py` *(v2)* on tuning seeds when a grasp slips or the arm lags the plan, and write the
chosen values into the robot YAML with a line in the `docs/yield.md` changelog.
`scrubbench check scene` reports unreachable slots, which usually means the robot needs a different `robot.pos`.

## 2. A new scene

`scrubbench new scene theatre_x --robot my_arm` starts from the Piper theatre. The keys:

- `base_layout: wardzero | none`: build inside the WardZero theatre, or on an empty floor.
- `robot`: base pose and pedestal.
- `objects`: instrument table and rack (`parent:` nests poses), and the surgeon mannequin.
- `station`: the second work surface. A task picks the variant (mayo tray, cleaning baskets, sharps container).
- `humans`: Isaac People characters (`~/isaacsim_assets/.../People/Characters`) with a pose from
  `scrubbench/humans/character.py` (`idle`, `hands_on_field`, `anaesthetist`, `supine`, `reach_receiver`).
  The surgeon with `reach_receiver` is the human who takes and gives instruments: their own hand follows the receiver
  model. List the mannequin under `hide_objects` when a character stands in.
- `extra_instruments`: procedural objects from `scrubbench/scenes/props.py` (the syringe), with a holder and the
  stations they apply to.
- `equipment` (static) and `carry_objects` (rigid, for mobile robots): any builder in `props.BUILDERS`.
- `cameras`: fixed cameras (`pos`/`target`) or link cameras (`link`/`offset`/`look`/`up`).
- `sterile_no_go`: boxes the robot must not enter, counted by the safety metric.
- `waypoints`: named floor poses for mobile robots. *(v2)* Each waypoint may carry `standoff:` (base pose to park
  at) and is checked by `scrubbench check scene` with ±5 cm / ±5° base-pose noise.
- *(v2)* `walkers`: routes for people who walk (circulating nurse), with pauses and the minimum clearances used by
  the speed-and-separation monitor.
- *(v2)* `receiver_presets`: receiver variants (left hand, pronated palm, opposite side) used by H-16.
- *(v2)* `keep_out`: volumes around the patient (M-10), counted like `sterile_no_go`.

Build and look at it: `scrubbench build-stage --layout theatre_x` writes `build/stages/theatre_x__mayo_tray.usda`.

**What else is needed:** a new object type needs a builder in `props.py` (and a catalogue entry in `scenes/catalogue.py`
if it is grasped). A new human pose needs a function in `character.POSES`. New instruments from the WardZero
catalogue need only their label (and a grasp-width check against the robot's gripper opening).
Props for mobile tasks *(v2)*: light handled tray, handled basket, cart, cabinet with a damped prismatic drawer and
a pinchable handle, bedside table, PACU hatch ledge, decontamination bench.

## 3. A new task

`scrubbench new task H-20 --track A` appends an entry with every key. A task is `ready` when it passes the gate in §0
and:

1. `oracle:` names a generator in `scrubbench/oracles/tasks.py` (`ORACLES`). Existing generators: handover,
   handover_sequence, handover_interrupt, handover_recover, take_back, reconcile, place, place_sterile, sharps,
   sort, layout, plus tray_fetch for humanoids (`scrubbench/humanoid_env.py`).
2. Every `success:` key is evaluated in `scrubbench/tasks/predicates.py` (see `core/checks.SUCCESS_KEYS`).
3. `instruments:` exist in the layout.
4. Sub-tasks: by default the oracle's phases (`tasks/subtasks.py ORACLE_PHASES`). A task can list its own with ids or
   `{name, instruction, done_when}` dicts. They are stored per frame (`subtask` column) and as text in `meta.json`.
   **Sub-task text must be resolved per step, not once per task** *(v2)*: a sequence (H-05, H-08, M-06) names each
   step's own instrument, and a sorting task names its basket, not the Mayo tray. The annotation tests fail
   otherwise.
5. `description:` is the long-horizon language annotation. `instruction_templates:` are the short commands.
6. `robots:` gives the per-robot status when it differs (`ready | ready-low-yield | build | planned | legacy | unsupported` with `needs:` and `notes:`). Robots without a config are described in `scrubbench/embodiments/catalogue.yaml` (asset, licence, DOF, role), which `scrubbench docs` reads for the robot table.

New optional keys *(v2)*:

```yaml
yield_target: 0.90            # fixed-arm defaults: L1 0.95, L2 0.90, L3 0.80
difficulty:                   # named profiles; relaxations live here, never as silent threshold edits
  easy:     {handle_in_receiving_zone_mm: 50, handle_toward_palm_deg_max: 40, receiver_speed_scale: 0.7}
  standard: {handle_in_receiving_zone_mm: 40, handle_toward_palm_deg_max: 30}
  hard:     {handle_in_receiving_zone_mm: 25, handle_toward_palm_deg_max: 20, perturbations: [lighting, camera]}
instruments: [scalpel_handle, adson_forceps, scissors, needle_driver]   # the instrument pool
excluded_pool:                # instruments dropped from `standard` until their yield reaches target
  - {instrument: angled_tweezers, reason: "thin shaft, take-back grasp slips (H-05)", since: 2026-12}
aliases: [T-12]               # keeps stored episodes valid when a task is re-homed (M-05 -> T-12)
skills: [navigate, grasp_handle, carry_level, place_tray]   # mobile / humanoid: the skills the task chains
```

Status of these keys: `yield_target`, `difficulty`, `excluded_pool`, `aliases` and `skills` are read by the schema
(`core/schema.py`: `target_yield`, `success_for(profile)`, `pool(profile)`), resolved by `scrubbench tasks` /
`registry.get` (aliases) and shown in `docs/tasks.md`; the sampler already leaves the `excluded_pool` out on
`standard`. Still to do: the collector's `--difficulty` flag, and applying the profile's thresholds in `predicates.py`.

Demos are collected on `easy` and `standard`; `hard` is for evaluation and stress tests. The profile name goes into
every episode's `meta.json`.

**What else is needed:** reusing an oracle with new instruments, a new receiver offset or a new scene needs only YAML.
A new behaviour (for example a different hand-over sequence) needs a generator built from the skills in `oracles/tasks.py`
(`pick`, `present`, `place`, `take_from_hand`, `home`; and for mobile robots *(v2)* `navigate`, `carry_level`,
`grasp_handle`, `open_drawer`, `push`), registered in `ORACLES` and `subtasks.ORACLE_PHASES`.
New success keys need a predicate.

## 4. Run it

```bash
scrubbench collect --task H-20 --episodes 10          # headless, data under $SCRUBBENCH_DATA
scrubbench collect --task H-20 --gui                  # watch it
scripts/dev_runner.py --gui + scripts/dev_job.py H-20 # keep Isaac open and reload code between runs
scrubbench export --task H-20                          # LeRobot v3.0 dataset
```

**Success-only collection** *(v2)*: `--episodes N` means *N accepted episodes*. An episode is kept only if it passes
the strict success predicate, the safety rules and `train_quality_ok`; failed attempts leave no media, only a line
in `rejects.jsonl`.

```bash
scrubbench collect --task H-01 --episodes 200 --until-success --max-attempts 800 \
                   --difficulty standard --retries 2 --workers 2
scrubbench collect --task H-01 --episodes 5 --keep-failures      # debugging: failures go to failures/, never raw/
scrubbench collect --task H-01 --episodes 20 --annotations depth,seg,bbox,hand
python scripts/yield_audit.py --tasks ready --episodes 50 --seeds-start 5000
python scripts/tune_physics.py --task H-01 --episodes 20
python scripts/replay_check.py --task H-01 --fraction 0.05        # optional determinism report
```

What the collector does per attempt *(v2)*: pre-flight kinematic check (IK, reach, collisions, grasp candidate) with
parameter resampling → simulate with early abort on a definite failure → bounded retry with another grasp candidate →
strict gate → atomic move from `.staging/` into `raw/`. Yield statistics are written to `data/yield/<task>.json`
and summarised in `docs/yield.md`.

## 5. Troubleshooting: symptom → likely cause → what to change *(v2)*

| symptom (cause code from `rejects.jsonl`) | likely cause | change |
|---|---|---|
| `PREFLIGHT_IK`, high pre-flight reject rate | sampler ranges outside the workspace; robot placed badly | narrow ranges or add an `easy` profile; move `robot.pos`; check `scrubbench check scene` |
| `GRASP_MISS` (fingers closed on nothing) | approach too fast; grasp candidate off the handle; gripper width | slow the last 8 cm; rank grasp candidates; check opening against the instrument |
| `GRASP_SLIP` / `DROP` | pad friction, closure force, mass, lift acceleration | `tune_physics.py` on tuning seeds; slower lift; regrasp on slip |
| `RECEIVER_TIMING` | the hand never closes, or closes before arrival | receiver handshake events and closing delay in `humans/`; wait timeout |
| `SSM_DEADLOCK`, `TIMEOUT` in H-14, T-11 | protective stop never resumes; `max_steps` too small | resume hysteresis (stop 12 cm, resume about 18 cm); allow several stop cycles; scale `max_steps` |
| `SIM_UNSTABLE` | physics dt, solver iterations, tiny instrument inertia | smaller dt, more iterations, plausible mass and inertia, CCD for small parts |
| `PREDICATE_FAIL:<key>` | threshold too tight for the oracle's accuracy | fix the oracle first; if the profile is genuinely too hard, use `easy` for demos |
| `STERILE_BREACH` / `PERSON_CONTACT` | path planning ignores volumes or walker | inflate the footprint; swept-volume check; early abort |