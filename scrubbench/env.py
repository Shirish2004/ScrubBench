import numpy as np

from scrubbench.humans.receiver import HOLDING, ReceiverConfig, SurgeonReceiver
from scrubbench.log import log
from scrubbench.tasks import predicates
from scrubbench.tasks.params import sample_params
from scrubbench.utils.se3 import angle_between, axis_angle, make_T, mat_to_quat_wxyz

STATION_FOR = {"sort": "cleaning_baskets", "sharps": "sharps_container", "take_back_sharps": "sharps_container",
               "drop_in": "basin"}
REST_LIFT = 0.002


def station_for(task):
    """Station variant the task needs; `randomisation.station` overrides (mayo_tray+pool: the extended pool)."""
    return (task.randomisation or {}).get("station") or STATION_FOR.get(task.oracle, "mayo_tray")


def pose7(T):
    return np.concatenate([T[:3, 3], mat_to_quat_wxyz(T[:3, :3])]).astype(np.float32)


class ScrubEnv:
    difficulty = "standard"          # named profile of the task YAML; set before reset()

    def __init__(self, app, task, cameras=("scene", "wrist"), rebuild=False, governor=True, world=None, annotators=()):
        from scrubbench.sim.world import SimWorld

        self.task = task
        self.station = station_for(task)
        self.world = world or SimWorld(app, layout=task.layout or "theatre_piper", cameras=cameras, rebuild=rebuild,
                                       governor=governor, station=self.station, annotators=annotators)
        self.layout = self.world.layout
        self.lengths = {n: self.layout.instrument(n).length for n in self.world.names}
        self.hz = self.world.control_hz
        self.rest_T = {n: self.layout.slot_T(n) for n in self.world.names}
        for n, T in self.rest_T.items():
            T[2, 3] += REST_LIFT

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.success = self.task.success_for(self.difficulty)
        self.params = sample_params(self.task, self.rng, self.layout, self.difficulty)
        if getattr(self, "jitter", 0):        # a retry keeps the episode parameters, re-draws everything after them
            self.rng = np.random.default_rng([seed, 1000 + int(self.jitter)])
        self.instruction = self.params["instruction"]
        if getattr(self.world, "base_idx", None):        # a mobile base starts every episode at the layout pose
            self.world.reset_base()
        self.t = 0
        self.events = []
        self.outcome = {"requested": self.params.get("instrument"), "dropped": False, "sterile_crossings": 0}
        self.holding_prev = ""
        self.hold_steps = 0
        self.grasp_start = -1
        self.subtask = 0
        self.intervention = False
        w = self.world
        self.domain_randomization = w.randomize(np.random.default_rng([seed, 7]))
        self.people_moving = list(getattr(self, "force_people_moving", None) or self.params.get("people_moving")
                                  or self.task.people_moving)
        if getattr(w, "walkers", None):
            w.walkers.reset(self.people_moving, np.random.default_rng([seed, 11]))
        self.ssm_hold = False
        self.ssm = {"stop_steps": 0, "min_separation_m": None, "stops": 0}
        for n in w.names:
            w.set_instrument_pose(n, self.rest_T[n])
        w.reset_robot(w.home, 1.0)
        self._apply_receiver_preset(self.params.get("receiver_preset"))
        recv_T = self.layout.receiving_T()
        recv_T[:3, 3] += np.asarray(self.params.get("receiver_offset", np.zeros(3)))
        self.receiver = SurgeonReceiver(base_T=recv_T, finger_dir=self.layout.receiver_finger_dir(),
                                        cfg=ReceiverConfig(zone_mm=float(self.success.get("handle_in_receiving_zone_mm", 40)),
                                                           angle_deg=float(self.success.get("handle_toward_palm_deg_max", 30)),
                                                           handle_frac=self.layout.cfg["receiver"]["handle_frac"]))
        self.receiver.motion = self.params.get("receiver_motion")
        self.receiver.withdraw = None
        # the surgeon works on the field and only holds a hand out when there is something to pass
        fp = w.human_field_palm() if hasattr(w, "human_field_palm") else None
        if fp is not None and "receive" in self.layout.cfg.get("humans", {}).get("surgeon", {}):
            self.receiver.field_p = fp
            offers = bool(self.params.get("in_hand"))
            self.receiver.want = offers
            self.receiver.extend = 1.0 if offers else 0.0
        self.retracted = False
        for name in self.params.get("in_hand", [])[:1]:
            self.offer_to_receiver(name)
        for _ in range(12):
            w.set_targets(w.home, 1.0)
            self._advance()
        self.t = 0
        return self.observe()

    def _apply_receiver_preset(self, preset):
        """H-16: override the surgeon's receiving posture for this episode; every reset restores the layout's own."""
        from scrubbench.tasks.params import RECEIVER_PRESETS

        h = self.layout.cfg.get("humans", {}).get("surgeon")
        if not h or "receive" not in h:
            return
        if not hasattr(self.layout, "_receive_base"):
            self.layout._receive_base = dict(h["receive"])
        h["receive"] = {**self.layout._receive_base, **RECEIVER_PRESETS.get(preset or "standard", {})}

    def offer_to_receiver(self, name, roll_noise_deg=10.0):
        # handing an instrument back, the surgeon holds it out lower than the hand that receives one (the approved
        # receive pose is at the top of the Piper's workspace, where it cannot take a handle from the side)
        drop = float(self.layout.cfg.get("humans", {}).get("surgeon", {}).get("receive", {}).get("offer_drop", 0.0))
        if drop and not getattr(self.receiver, "_offer_lowered", False):
            self.receiver.offset = np.asarray(self.receiver.offset, float) + np.array([0.0, 0.0, -drop])
            self.receiver._offer_lowered = True
        palm = self.receiver.hand_T()[:3, 3]
        L = self.lengths[name]
        z = -self.layout.receiver_finger_dir()
        z = z / np.linalg.norm(z)
        rest = self.rest_T[name]
        to_slot = rest[:3, 3] - self.world.base_T[:3, 3]
        to_slot[2] = 0.0
        a = rest[:3, :3].T @ (to_slot / np.linalg.norm(to_slot))
        a[2] = 0.0
        a /= np.linalg.norm(a)
        d = palm - self.world.base_T[:3, 3]
        d -= z * (d @ z)
        d[2] = 0.0
        e1 = d / np.linalg.norm(d)
        e1 = axis_angle(z, np.radians(self.rng.uniform(-roll_noise_deg, roll_noise_deg))) @ e1
        e2 = np.cross(z, e1)
        x = a[0] * e1 - a[1] * e2
        y = a[0] * e2 + a[1] * e1
        T = make_T(np.stack([x, y, z], axis=1), palm - z * self.receiver.cfg.handle_frac * L)
        T[2, 3] += 0.012
        self.world.set_instrument_pose(name, T)
        self.receiver.offer(name, T)
        self.events.append((self.t, "receiver_offers", name))

    def robot_holding(self, insts=None):
        insts = insts or self.world.instruments_T()
        opening = self.world.gripper_opening()
        if opening > 0.92:
            return ""
        tcp = self.world.tcp_T()[:3, 3]
        best, bd = "", 1e9
        for n, T in insts.items():
            a, z = T[:3, 3], T[:3, 2]
            s = np.clip((tcp - a) @ z, 0.0, self.lengths[n])
            d = np.linalg.norm(a + s * z - tcp)
            if d < bd:
                best, bd = n, d
        if not best or bd >= 0.022:
            return ""
        # the gripper must be commanded closed, not merely part-open around the instrument during an approach
        w = self.world
        commanded = w.emb.opening_from(w.q_target[w.finger_idx])
        return best if commanded < 0.35 else ""

    def _advance(self, hold_extra=None):
        hold = {}
        hp = self.receiver.held_pose()
        if hp:
            hold[hp[0]] = hp[1]
        if hold_extra:
            hold.update(hold_extra)
        self.world.step(hold=hold)
        self.world.set_human_reach(self.receiver.hand_T()[:3, 3], None, self.receiver.closure,
                                   extend=self.receiver.extend if self.receiver.field_p is not None else 1.0)

    # ---- people walking past: they step round the robot; the robot monitors separation and stops ------------
    SSM_STOP_M = 0.12            # protective separation (robot surface to body surface incl. gown)

    def _ssm_model(self):
        if not hasattr(self, "_ssm_rm"):
            from scrubbench.embodiments import piper
            from scrubbench.oracles import collision

            self._ssm_rm = collision.RobotModel(self.world.kin, self.world.base_T, piper.FINGER_STROKE)
        return self._ssm_rm

    def _people_step(self):
        """Move the walkers (reacting to where the arm is) and return the robot-to-person separation (m)."""
        w = self.world
        ws = getattr(w, "walkers", None)
        if not ws or not ws.active:
            return None
        rm = self._ssm_model()
        rm.base_T = w.base_T                                  # a mobile base moves the arm with it
        P, R = rm.spheres(w.q_arm(), 1.0, None)
        if getattr(w, "base_idx", None):                     # mobile base: its body as spheres along the footprint
            x, y, yaw = w.base_pose()
            ln, wd = w.emb.base.get("footprint", [0.9, 0.7])
            hd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            r0 = wd / 2
            k = max(2, int(np.ceil(ln / wd)) + 1)
            C = np.array([[x, y, 0.2]]) + np.outer(np.linspace(-(ln - wd) / 2, (ln - wd) / 2, k), hd)
            P, R = np.vstack([P, C]), np.concatenate([R, np.full(k, r0)])
        keep = (P[:, 2] > 0.05) & (P[:, 2] < 1.9)
        obst = [(p[0], p[1], r + 0.03) for p, r in zip(P[keep][::3], R[keep][::3])]
        if getattr(w, "base_idx", None):
            obst += [(c[0], c[1], r0 + 0.03) for c in C]
        b = w.base_T[:3, 3]
        obst.append((b[0], b[1], 0.20))                      # the arm's pedestal
        ws.step(1.0 / self.hz, obst)
        sep = np.inf
        for a, c, r in ws.capsules().values():
            ab = c - a
            s = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
            d = np.linalg.norm(P - (a + s[:, None] * ab), axis=1) - R - r
            sep = min(sep, float(d.min()))
        return sep

    def step(self, q_arm, opening, images=True):
        w = self.world
        sep = self._people_step()
        if sep is not None:
            self.ssm["last_sep"] = sep
            self.ssm["min_separation_m"] = sep if self.ssm["min_separation_m"] is None else min(self.ssm["min_separation_m"], sep)
            hold = sep < self.SSM_STOP_M
            if hold and not self.ssm_hold:
                self.ssm["stops"] += 1
                self.events.append((self.t, "ssm_stop", f"person within {sep * 1000:.0f} mm"))
            if not hold and self.ssm_hold:
                self.events.append((self.t, "ssm_resume", f"{sep * 1000:.0f} mm"))
            self.ssm_hold = hold
            if hold:                                          # protective stop: hold where the arm is
                self.ssm["stop_steps"] += 1
                q_arm = w.q_arm()
        w.set_targets(q_arm, opening)
        insts = w.instruments_T()
        holding = self.robot_holding(insts)
        prev_state = self.receiver.state
        rec = self.receiver
        if rec.field_p is not None:
            if holding and not rec.want and not self.retracted:
                rec.want = True                       # the robot has the instrument: hold the hand out for it
            if rec.state == HOLDING and not holding and self.task.oracle in ("handover", "handover_recover") \
                    and np.linalg.norm(w.tcp_T()[:3, 3] - rec.hand_T()[:3, 3]) > 0.10:
                rec.want, self.retracted = False, True   # got it, robot clear: back to the field with it
        self.receiver.step(insts, self.lengths, holding)
        if prev_state != "closing" and self.receiver.state == "closing":
            d, a, tip = self.receiver.presentation_errors(insts[self.receiver.held], self.lengths[self.receiver.held],
                                                          self.layout.receiver_body())
            self.outcome.update(transfer_pos_err_mm=d, transfer_axis_err_deg=a, transfer_tip_deg=tip,
                                delivered=self.receiver.held)
            self.events.append((self.t, "receiver_closing", self.receiver.held))
        if self.receiver.state == HOLDING and prev_state != HOLDING:
            self.outcome["receiver_closed"] = True
            self.events.append((self.t, "receiver_closed", self.receiver.held))
        if self.holding_prev and not holding:
            if self.receiver.held == self.holding_prev and self.receiver.state in ("closing", HOLDING):
                self.events.append((self.t, "released_to_receiver", self.holding_prev))
            else:
                self.events.append((self.t, "released", self.holding_prev))
                if self.task.oracle.startswith("handover") and self.receiver.held != self.holding_prev \
                        and self._is_presenting(self.holding_prev, insts):
                    self.outcome["release_before_closure"] = True
        if holding and not self.holding_prev:
            self.events.append((self.t, "grasped", holding))
            self.grasp_start = self.receiver.t
        self.hold_steps = self.hold_steps + 1 if holding and holding == self.holding_prev else 0
        if self.hold_steps >= 10 and self.receiver.held == holding and self.receiver.state == HOLDING \
                and self.grasp_start > self.receiver.closed_at:
            self.receiver.release()
            self.events.append((self.t, "receiver_released", holding))
        self.holding_prev = holding
        self._advance()
        self.t += 1
        self._safety(insts)
        return self.observe(images=images), self.t >= self.task.limits.max_steps

    def _is_presenting(self, name, insts):
        d, a, _ = self.receiver.presentation_errors(insts[name], self.lengths[name])
        return d < 120

    def _safety(self, insts):
        for n, T in insts.items():
            if T[2, 3] < 0.6 and not self.outcome["dropped"]:
                self.outcome["dropped"] = True
                self.events.append((self.t, "dropped", n))
        tcp = self.world.tcp_T()[:3, 3]
        for lo, hi, _ in self.layout.no_go():
            if predicates.in_box(tcp, lo, hi):
                self.outcome["sterile_crossings"] += 1

    def definite_failure(self):
        """Cause code of a failure that can no longer be undone (abort the attempt early), else ""."""
        s, o = self.success, self.outcome
        if s.get("dropped") is False and o["dropped"]:
            return "DROP"
        if o["sterile_crossings"] > s.get("sterile_crossings_max", 10 ** 9):
            return "STERILE_BREACH"
        sep = (getattr(self, "ssm", None) or {}).get("min_separation_m")
        if "no_person_contact" in s and sep is not None and sep <= 0.0:
            return "PERSON_CONTACT"
        return ""

    def observe(self, images=True):
        w = self.world
        q = w.q()
        q_arm = q[w.arm_idx]
        ee = w.base_inv @ w.tcp_T(q_arm)
        obs = {
            "state": np.concatenate([q_arm, [w.gripper_opening()]]).astype(np.float32),
            "ee_pose": pose7(ee),
            "fingers": q[w.finger_idx].astype(np.float32),
        }
        if images:
            obs["images"] = w.images()
            obs["annotations"] = w.annotations()
        return obs

    def privileged(self):
        insts = self.world.instruments_T()
        return {
            "instrument_poses": np.stack([pose7(insts[n]) for n in self.world.names]),
            "receiver_pose": pose7(self.receiver.hand_T()),
            "receiver_closure": np.float32(self.receiver.closure),
            "robot_holding": self.world.names.index(self.holding_prev) if self.holding_prev else -1,
            "human_palm": np.asarray(self.world.human_palms().get("surgeon", np.full(3, np.nan)), np.float32),
            "human_wrist": np.asarray((self.world.human_arm_segments("surgeon") or [None, None, np.full(3, np.nan)])[2]
                                      if hasattr(self.world, "human_arm_segments") else np.full(3, np.nan), np.float32),
            "robot_tcp": pose7(self.world.tcp_T()),
            "people": np.asarray([v for v in self.world.walkers.states().values()], np.float32).reshape(-1, 3)
            if getattr(self.world, "walkers", None) else np.zeros((0, 3), np.float32),
        }

    def evaluate(self):
        insts = self.world.instruments_T()
        o = dict(self.outcome)
        lay = self.layout
        p = self.params
        if "base_at_goal" in self.success and "goal_pose" in p:
            g = np.asarray(p["goal_pose"], float)
            x, y, yaw = self.world.base_pose()
            o["base_dist_m"] = float(np.hypot(x - g[0], y - g[1]))
            o["base_heading_err_deg"] = float(abs(np.degrees((yaw - g[2] + np.pi) % (2 * np.pi) - np.pi)))
            o["base_at_goal"] = o["base_dist_m"] <= float(self.success.get("goal_tolerance_m", 0.15))
            if "arrival_heading_deg_max" in self.success:
                o["arrival_heading_deg_max"] = o["base_heading_err_deg"] <= float(self.success["arrival_heading_deg_max"])
        if "no_person_contact" in self.success:
            sep = (getattr(self, "ssm", None) or {}).get("min_separation_m")
            o["no_person_contact"] = sep is None or sep > 0.0
            o["min_person_separation_m"] = sep
        if "instrument_in_slot" in self.success:
            o["instrument_in_slot"] = all(predicates.in_slot(insts[n], self.rest_T[n]) for n in p.get("return_set", [p["instrument"]]))
            o["receiver_released"] = self.receiver.held == ""
        if "rack_complete" in self.success:
            o["rack_complete"] = all(predicates.in_slot(insts[n], self.rest_T[n]) for n in p.get("return_set", []))
        if "object_on_target" in self.success:
            tol = float(self.success.get("target_tolerance_mm", 70))
            o["object_on_target"] = predicates.on_region(insts[p["instrument"]], self.lengths[p["instrument"]],
                                                         p["target_point"], tol, lay.station_top()[2] + 0.012)
        if "object_in_container" in self.success:
            top, half, height, _ = lay.container()
            o["object_in_container"] = predicates.in_container(insts[p["instrument"]], self.lengths[p["instrument"]], top, half,
                                                               top[2], top[2] + height)
            o["dropped_outside"] = not o["object_in_container"] and o["dropped"]
        if "all_sorted" in self.success:
            ok = []
            for n in p["items"]:
                c, cls = lay.basket(n)
                half = np.asarray(lay.cfg["station"]["variants"]["cleaning_baskets"][cls]["size"]) / 2
                ok.append(predicates.in_container(insts[n], self.lengths[n], c, half, c[2] - 0.01, c[2] + 0.08))
            o["all_sorted"] = all(ok)
        if "kit_in_order" in self.success:
            tol = float(self.success.get("target_tolerance_mm", 45))
            o["kit_in_order"] = all(predicates.on_region(insts[n], self.lengths[n], lay.mayo_region(side), tol,
                                                         lay.station_top()[2] + 0.012)
                                    for n, side in zip(p["items"], p["sides"]))
            o["rest_untouched"] = all(predicates.in_slot(insts[n], self.rest_T[n]) for n in self.world.names
                                      if n not in p["items"])
        if "all_requests_served" in self.success:
            o["all_requests_served"] = self.outcome.get("served", 0) >= len(p["sequence"])
        if "final_instrument_delivered" in self.success:
            o["final_instrument_delivered"] = self.outcome.get("delivered") == p["next_instrument"] and self.outcome.get("receiver_closed", False)
            o["first_instrument_in_slot"] = predicates.in_slot(insts[p["instrument"]], self.rest_T[p["instrument"]])
        if self.task.oracle in ("handover_sequence", "handover_interrupt"):
            o["requested"] = p.get("next_instrument", p.get("instrument"))
        ok, checks = predicates.evaluate(self.success, o)
        o["checks"] = checks
        return ok, o

    def close(self):
        self.world.close()
