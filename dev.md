# TO-DOs

Status words: (Done) finished and measured or checked; (partially done); (Incomplete) not finished;
(New) added 2026-12-14. Items marked (New) are plans, not results. The implementation prompt is
`claude prompt.md`; the task list is `task_suite.md`.

# Tasks
## Manipulation
    \item Add more manipulation handover tasks like equipments handover (handing the syringe, taking the syringe back, assisting by providing anesthesia machine). (Done)
    \item Sensing tasks like performing ultrasound and other from i4h workflows. (partially done)
    \item Add handover by description (H-15), receiver variants (H-16), extended instrument pool (H-17), gauze to basin (T-14), kit by list (T-15). All reuse existing oracles. (partially done 2026-12-16: specified in the task YAML and docs/tasks.md as planned; props, templates and predicates still to do)
    \item Add ultrasound probe handover (H-19, needs the i4h probe prop). (New)
    \item Fix thin-instrument grasps (angled tweezers take-back in H-05 fails); until yield reaches target, list the instrument under `excluded_pool` for H-02/H-05 on `standard`. (partially done 2026-12-16: tweezers are in `excluded_pool` of H-02 and H-05 and the sampler leaves them out on `standard`; H-05 is `ready-low-yield`; the grasp fix is still open)
    \item Add ID aliases so M-05 and M-06 are also T-12 and T-13 (they are tabletop tasks) without invalidating stored episodes. (Done 2026-12-16: `aliases:` in the spec, `registry.get("T-12")` → M-05; both are track C)
----
## Mobile manipulation (New)
    \item Add the Isaac Sim asset Clearpath/RidgebackFranka/ridgeback_franka.usd as embodiment `ridgeback_franka`; inspect its articulation first (base joints vs wheels, joint names, gripper opening). (partially done 2026-12-16: USD read with pxr: 12 DOF, virtual base joints dummy_base_prismatic_x/y + dummy_base_revolute_z, panda_joint1-7, panda_finger_joint1/2; no config yet; gripper opening still to check)
    \item Holonomic base controller with acceleration limits; navigation on the layout occupancy map with people yield. (New)
    \item Park-and-manipulate architecture: standoff poses per station, reachability check for pose noise, oracle uses the actual base pose. (New)
    \item New oracle skills: navigate, carry_level, grasp_handle, open_drawer, push. (New)
    \item Tasks in order: M-14 go to station, M-01 tray fetch, M-10 bedside delivery, M-07 specimen transport, M-02 fetch and handover, M-11 used basket to decon, M-12 equipment to anaesthetist, M-03 cabinet, M-04 cart push, M-09 restock. (New)
    \item Run the Piper tabletop tasks with the Franka parked at the table (free cross-embodiment). (New)
    \item Scout-Piper stays planned (needs a combined asset or a composed one). (New)
----
## Humanoid
    \item Add humanoids and its controller. (done on Unitree G1, controller need improvement for safety  and collision)
    \item Move in the operation theatre and perform tasks like bringing the instrument tray. (Done on G1, need to perform with improved controller)
    \item Adjust camera such that the humanoid is visible inside the OT. (Done)
    \item Performing some common scrub nurses tasks. (Some tasks done, some can be added)
    \item Switch the humanoid from Unitree G1 to 1X NEO (asset 1X/Neo/Neo.usd, 33 DOF, NVIDIA 3D Content Sharing Agreement, not copied into the repo); keep the g1 config and its episodes as legacy, drop g1_revo2. (New)
    \item Inspect the NEO articulation first (legs, torso, arms, hands and mimic joints, masses), write docs/embodiments/neo.md, create embodiment `neo` and scene `theatre_neo`. (partially done 2026-12-16: USD read with pxr: 33 revolute joints, no finger joints, so no pinch grasp; masses, drives and the config are still to do)
    \item Tier 1: NEO kinematic base controller (the old gait is G1-specific), arm IK to handle targets with clearance checks, inflated-footprint path planning, swept-volume collision checks with early abort, speed cap near people, reduced payload, fixed annotations; add X-05 walk-to-station; rebuild X-01 and X-06 on neo. (New)
    \item Tier 2: train a NEO locomotion policy (no pretrained one found; follow the Isaac Sim AGILE humanoid workflow), time-boxed; gate: 10 m walk and turn with 1.5 kg in at least 95% of 50 trials. Then X-04 cart push and X-03 door. (New)
    \item Tier 3: physical grasp of tray handles instead of the attachment constraint (X-07); record `grasp_mode` (assisted, support, physical) and `locomotion` in meta.json. (New)
    \item Check the 1X licence terms before releasing datasets or videos that show the NEO. (New)
----
## Catalogue and annotations
    \item docs/tasks.md regenerated for suite v2 by `scrubbench docs` from the specs and embodiments/catalogue.yaml (robot table, per-track tables, yield target vs measured, difficulty profiles, excluded pools, aliases). (Done 2026-12-16)
    \item Sub-task text names each step's own instrument and target (sequences, sorting baskets, sharps container). The fix is in subtasks.resolve and is used by recorded annotations and the catalogue. Episodes recorded before it keep the old text. (Done 2026-12-16, unit-tested; not yet checked on a new recording)
----
## Humans
    \item Add actual Human beings. (Done)
    \item Enhance the controllers of the human beings to interact with robots. (Done)
    \item Add actual nurses, patients, and surgeons with the improved controllers. (Done)
    \item Receiver handshake events (hand_ready, instrument_in_zone, hand_closing, hand_closed) with a closing delay; check for receiver-timing failures. (New)
    \item Add a sonographer and an assistant on the opposite side of the table for H-16 and H-19. (New)
----
## Dataset
    \item Add more information from camera like depth. (Incomplete)
    \item Add language instructions and detailed descriptions for long horizon tasks. (Done)
    \item Add and improve camera positions for larger world view perception (may be add extra camera). (Done)
    \item Adjust the physics of assets for proper handover.(Done)
    \item Adding the markers like hand markers, bboxes around the objects and their seg masks from simulation getting it is easy. (Incomplete)
    \item Adding the synthetic data gen capability of isaacsim to the suite for fast and multiple env based data collection. (Incomplete)
    \item Fix wrong sub-task text (T-08 says "place the scalpel on the Mayo tray", M-05 and X-01 mention the Mayo tray wrongly) and add pytest checks that every sub-task text names the right object and target. (New)
    \item Reconcile docs: README says LeRobot v3.0, customization.md says v2.1; docs/tasks.md is older than task_suite.md (missing H-11..H-14, T-11, X-06, i4h tasks); regenerate with `scrubbench docs`. (New)
----
## Yield and data quality (New)
    \item Yield audit of every ready task: 50 episodes on audit seeds, failure taxonomy from meta.json events, ranked fix list; find which recent change dropped the yield. (New)
    \item Pre-flight feasibility check (IK, collision, grasp, reach) with resampling before simulating. (New)
    \item Early abort on definite failure; bounded retry with a different grasp candidate. (New)
    \item Staging directory and atomic promotion so only strict, quality-filtered successes reach raw/; rejects.jsonl keeps only a one-line cause. (New)
    \item `--episodes` means accepted episodes; add `--until-success`, `--max-attempts`, `--difficulty`, `--retries`. (New)
    \item Named difficulty profiles (easy, standard, hard) instead of silent threshold edits; demos on easy and standard. (New)
    \item Grasp candidates with regrasp on slip; slow approach and closure; slip check after lift; min-jerk motion with limits. (New)
    \item Physics sweep (dt, solver iterations, contact offsets, friction, gripper drive, instrument mass) on tuning seeds; confirm on audit seeds. (New)
    \item Walker and SSM deadlock check for H-14 and T-11 (resume hysteresis, more stop cycles). (New)
    \item Throughput: profile an episode, render only on control steps, `--workers N` under the GPU governor, report accepted episodes per hour. (New)
    \item docs/yield.md with method, seed policy, per-task before/after table, physics changelog. (New)
----
## Benchmark side (New)
    \item Policy rollout runner and evaluation report (success, the telemetry metrics, latency) so the suite can score policies, not only collect data. (New)
    \item Perturbation options for evaluation: lighting, camera jitter, distractors, receiver speed, language paraphrase. (New)