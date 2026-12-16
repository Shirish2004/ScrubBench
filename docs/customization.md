# Customising ScrubBench: robots, scenes and tasks

ScrubBench works like robosuite: three independent pieces are combined at run time.

| piece | file | made from | read by |
|---|---|---|---|
| robot (embodiment) | `scrubbench/embodiments/configs/<name>.yaml` | `templates/robot.yaml` | `scrubbench/embodiments/spec.py` |
| scene (layout) | `scrubbench/scenes/layouts/<name>.yaml` | `templates/scene.yaml` | `scrubbench/scenes/layout.py`, `stage_builder.py` |
| task | an entry in `scrubbench/tasks/specs/track_<x>_*.yaml` | `templates/task.yaml` | `scrubbench/core/schema.py`, `registry.py` |

A task names a layout (`layout:`) and the robots that can attempt it (`embodiments:`). A layout names the robot it places (`robot.embodiment:`). All three are YAML; most changes need no Python.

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

## 1. A new robot

1. Convert the URDF with Isaac Sim's importer:
   ```bash
   scrubbench convert-urdf --urdf /path/my_arm.urdf --out assets/robots/my_arm      # arms (fixed base)
   scrubbench convert-urdf --urdf g1.urdf --out assets/robots/g1 --floating-base --robot-type Humanoid
   ```
   This writes `assets/robots/my_arm/my_arm.usda` (+ `payloads/`) and copies the URDF to `assets/robots/my_arm/urdf/`.
   Assets from the Isaac pack can be used in place with `asset: isaac:Robots/...`.
2. `scrubbench new robot my_arm` and fill in:
   - `arm.joints`, in order from the base, and `arm.home` (one value each).
   - `arm.kinematics.base_link / tip_link / tcp`: IK is solved on this chain, read from the URDF (any joint axes).
     The TCP must sit between the fingertips: every grasp is planned for it.
   - `gripper.joints`, `open`, `closed` (signs follow the URDF axes), `finger_links` (they get the high-friction pad material).
   - `wrist_link` for the wrist camera.
3. `scrubbench check robot my_arm`.

**What else is needed:**

| robot | works without code | needs code |
|---|---|---|
| serial arm + parallel gripper | everything: oracles, collection, teleop, export | - |
| other grippers (suction, dexterous hand) | scene, teleop of the arm | a grasp model in `oracles/grasps.py` and finger targets in `EmbodimentSpec.finger_targets` |
| dual arm | each arm as above | a second chain in the spec and a bimanual oracle |
| humanoid | `control.type: kinematic_base`: walking with the scripted gait, named arm poses, tray carry (X-01) | a `policy` controller (`base.policy`) for balance, and whole-body IK for reaching |
| mobile manipulator | base path following like the humanoid | arm-on-base IK (base pose + arm chain) |

Gains (`drive`), solver iterations and pad friction are per robot. Tune them when a grasp slips or the arm lags the plan.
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
- `waypoints`: named floor poses for mobile robots.

Build and look at it: `scrubbench build-stage --layout theatre_x` writes `build/stages/theatre_x__mayo_tray.usda`.

**What else is needed:** a new object type needs a builder in `props.py` (and a catalogue entry in `scenes/catalogue.py`
if it is grasped). A new human pose needs a function in `character.POSES`. New instruments from the WardZero
catalogue need only their label.

## 3. A new task

`scrubbench new task H-20 --track A` appends an entry with every key. A task is `ready` when:

1. `oracle:` names a generator in `scrubbench/oracles/tasks.py` (`ORACLES`). Existing generators: handover,
   handover_sequence, handover_interrupt, take_back, reconcile, place, place_sterile, sharps, sort, plus tray_fetch
   for humanoids (`scrubbench/humanoid_env.py`).
2. Every `success:` key is evaluated in `scrubbench/tasks/predicates.py` (see `core/checks.SUCCESS_KEYS`).
3. `instruments:` exist in the layout.
4. Sub-tasks: by default the oracle's phases (`tasks/subtasks.py ORACLE_PHASES`). A task can list its own with ids or
   `{name, instruction, done_when}` dicts. They are stored per frame (`subtask` column) and as text in `meta.json`.
5. `description:` is the long-horizon language annotation. `instruction_templates:` are the short commands.
6. `robots:` gives the per-robot status when it differs (`ready | planned | unsupported` with `needs:`).

**What else is needed:** reusing an oracle with new instruments, a new receiver offset or a new scene needs only YAML.
A new behaviour (for example a different hand-over sequence) needs a generator built from the skills in `oracles/tasks.py`
(`pick`, `present`, `place`, `take_from_hand`, `home`), registered in `ORACLES` and `subtasks.ORACLE_PHASES`.
New success keys need a predicate.

## 4. Run it

```bash
scrubbench collect --task H-20 --episodes 10          # headless, data under $SCRUBBENCH_DATA
scrubbench collect --task H-20 --gui                  # watch it
scripts/dev_runner.py --gui + scripts/dev_job.py H-20 # keep Isaac open and reload code between runs
scrubbench export --task H-20                          # LeRobot v2.1 dataset
```
