# ScrubBench task suite

Every task is something a scrub nurse, circulating nurse or theatre assistant does in a real case. Each one
has a success check that a supervisor could verify by looking, and the same safety rules apply to all of them:
no contact between a robot and a person, nothing dropped, and no robot part inside the sterile field.

Status: **ready** = scripted oracle and success check, episodes recorded; **build** = being built now;
**planned** = specified, needs an asset or a policy listed under *needs*.

## A. Tabletop manipulation: robot arm at the instrument table (Piper)

### A1. Instrument handover (scrub nurse ↔ surgeon)
| id | task | why it matters | status |
|---|---|---|---|
| H-01 | rack → surgeon's hand, handle first | the core scrub-nurse action, dozens of times a case | ready |
| H-02 | take a used instrument back, return it to its slot | keeps the count and the set in order | ready |
| H-03 | handover with a look-alike in the next slot | wrong-instrument errors (Adson vs tweezers) | ready |
| H-04 | handover to a drifting hand | surgeons don't hold still | ready |
| H-05 | queue of requests with exchanges ("scissors… now the needle driver") | real pace of closing | ready (tweezers take-back fails, see notes) |
| H-07 | surgeon withdraws mid-transfer; hold, re-present | safe hold, no drop | ready |
| H-08 | request changes mid-transit | return the first, fetch the second | ready |
| H-09 | needle driver with the jaws pointed away from the palm | sharps-safe presentation | ready |
| H-11 | capped syringe from its holder → surgeon | equipment handover (dev.md) | ready |
| H-12 | used syringe back, needle-first into the sharps bin | sharps safety | ready |
| H-13 | syringe to the anaesthetist at the machine | anaesthesia assist (dev.md) | ready |
| H-14 | handover while the circulating nurse walks behind the robot | shared space, moving people | build |
| H-06/H-10 | bimanual pass / reorient between two hands | needs a second arm | planned |

### A2. Table work
| id | task | status |
|---|---|---|
| T-01 | lay instruments out on the Mayo tray where a spatial instruction says | ready |
| T-02 | scalpel tip-down into the sharps container | ready |
| T-03 | scissors from the rack onto the Mayo tray | ready |
| T-08 | sort used instruments into sharp / blunt cleaning baskets | ready |
| M-05 | place on the Mayo tray without entering the sterile no-go volume | ready |
| M-06 | count and reconcile: the surgeon hands back instruments, each back to its slot | ready |
| T-04, T-06, T-07, T-09, T-10 | needle count board, trocar assembly, blade loading, count under a towel, peel-pack presentation | planned (assets) |

### A3. Sensing and procedures from i4h (track I)
Ultrasound liver scan (I-05), probe reach (I-06), liver reach-retract (I-03), tissue poke (I-01/02), catheter
navigation under fluoroscopy (I-07/08/09), scissors pick-and-place on SO-ARM (I-10): run through
i4h-workflows and converted into ScrubBench episodes (`scripts/i4h_episode.py`).

## B. Humanoid (Unitree G1) in the theatre

The G1 walks on a planned path around furniture and people, holds the tray by its handles with both hands
(arm inverse kinematics to the handle tabs, not fixed poses), and keeps 0.35 m from every person.

| id | task | real-world role | status |
|---|---|---|---|
| X-01 | instrument tray: back table → instrument side table | setting up for the case | ready (grip and table clearance being rebuilt) |
| X-02 | instrument tray → into the scrub nurse's hands | receiving the set | ready (grip being rebuilt) |
| X-05 | used tray: side table → back table after the case | clearing for count / decontamination | ready (grip being rebuilt) |
| X-06 | tray delivery through a busy theatre: circulating nurse and anaesthetist moving | navigation among people | build |
| X-07 | scrub nurse hands the used tray to the G1, which takes it to the back table | person → robot handover | build |
| X-08 | fetch a sterile supply pack from the shelf for the circulating nurse | restocking during a case | build |
| X-03, X-04 | door while carrying, case-cart push through a corridor | need the hospital-wing scene and a balance policy | planned |

## C. People in the theatre

* **Surgeon**: receives instruments with a natural open-palm reach (forearm forward, palm up, slight
  supination); hands instruments back; may hesitate or drift (H-04, H-07).
* **Scrub nurse**: takes and hands over trays (X-02, X-07).
* **Circulating nurse**: walks between the door, the back table and the anaesthesia machine on timed routes,
  with a walking animation (C-01). Robots must give way.
* **Anaesthetist**: at the head of the table, steps to the machine and back.
* **Patient**: supine, draped.

Collision rule for every task: robot ↔ person clearance > 0 at every frame (checked by
`scripts/collision_audit.py` and by the oracles' planner).
