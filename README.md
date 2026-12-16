# ScrubBench 0.1.0

ScrubBench is a scrub-nurse robot benchmark on NVIDIA Isaac Sim 6.2. A robot at the instrument table hands instruments to a surgeon, takes them back, lays out the Mayo tray, disposes of sharps and sorts used instruments. The scene is the WardZero operating theatre. The first robot is the AgileX Piper.

Each task comes with:

- a scripted oracle that collects demonstrations in the style of LIBERO,
- keyboard teleoperation, so you can record episodes yourself,
- success predicates that check geometry and timing, not just "the instrument moved",
- a LeRobot v3.0 exporter.

## Install

```bash
git clone https://github.com/Shirish2004/ScrubBench.git && cd ScrubBench
pixi install
pixi run test
```

Isaac Sim is not a pip dependency. ScrubBench uses an existing Isaac Sim 6.2 build through its own `python.sh`. You also need the WardZero assets. All paths are found automatically, and environment variables override them:

| Variable | Default | Purpose |
|---|---|---|
| `ISAAC_SIM_DIR` | `~/isaacsim` | Isaac Sim 6.2 build (`python.sh`) |
| `WARDZERO_ROOT` | `third_party/WardZero`, then `../WardZero` | theatre USD layers and instrument catalogue |
| `SCRUBBENCH_DATA` | `./data` | episode store |

## Tasks

```bash
pixi run tasks            # all 66 tasks; ● ready, ◐ ready-low-yield, ◇ build, ○ planned (catalogue: docs/tasks.md)
pixi run tasks --ready
```

There are four tracks:

- A, handover (H-01..H-10)
- B, mobile scrub nurse (M-01..M-10)
- C, benchtop tray work (T-01..T-10)
- D, humanoid (X-01..X-04)

Task specs live in `scrubbench/tasks/specs/*.yaml`. A planned task lists what it still needs, such as a mobile base or deformable drapes.

## Collect demonstrations

```bash
pixi run collect --task H-01 --episodes 50                  # headless, scripted oracle
pixi run collect --task T-08 --episodes 20 --seed 1000
pixi run live --task H-01 --episodes 3                      # GUI, real time, HUD; stays open
pixi run teleop --task T-03                                 # keyboard teleop in the GUI
```

Episodes are written to `$SCRUBBENCH_DATA/raw/<task>/<mode>/epNNNNN_s<seed>_<stamp>/`. Each episode folder contains:

- `meta.json`: instruction(s), sampled parameters, outcome, metrics, events and versions
- `lowdim.npz`: state, action, end-effector pose and action, sub-task phase, intervention flag, and privileged ground truth
- one H.264 `<camera>.mp4` per camera (`scene` and `wrist` by default; add `overview` with `--cameras scene,wrist,overview`)

Failed episodes are dropped unless you pass `--keep-failures`.

Teleop keys:

- move: W/S, A/D, Q/E
- rotate: I/K, J/L, U/O
- fine motion: hold Shift
- gripper: Space
- finish: Enter
- discard: Backspace
- home: H

In the GUI, Isaac Sim's python server listens on `127.0.0.1:8226`, so you can inspect and edit the running scene while it collects.

## Export to LeRobot

```bash
pixi run datasets                                           # counts per task and mode
pixi run export --repo-id you/scrubbench_h01 --task H-01
pixi run export --repo-id you/scrubbench_all --overwrite
```

The export holds:

- `observation.state`: 6 joints plus gripper opening
- `observation.ee_pose`
- `action`: joint targets plus gripper
- `action.ee`: position, 6D rotation and gripper
- `subtask` and `intervention`
- one video stream per camera

Instructions are stored per frame, so a mid-episode correction (H-08) becomes a second task string.

Simulator ground truth (instrument poses, receiver pose) never reaches the policy. It is exported only with `--privileged`, for evaluation and analysis.

## Layout

```
scrubbench/
  core/          task schema and registry
  tasks/         YAML specs, per-episode parameters, success predicates
  embodiments/   Piper kinematics (FK, Jacobian, LM IK)
  scenes/        theatre layout and USD stage builder over WardZero
  sim/           Isaac Sim launcher, world, GPU governor, HUD
  humans/        surgeon receiver model
  oracles/       grasp geometry, motion primitives, task oracles
  teleop/        keyboard teleoperation
  data/          episode recorder, video IO, LeRobot exporter
  env.py         ScrubEnv: reset, step, observe, evaluate
scripts/         collect.py, smoke.py, preview.py, isaac.sh
assets/robots/   AgileX Piper USD (MIT, see NOTICE)
```

## Licence notes

The Piper description comes from AgileX under the MIT licence (`assets/robots/piper/NOTICE`). WardZero assets are referenced in place, not copied.
