import numpy as np

from scrubbench.oracles import grasps
from scrubbench.oracles.motion import Motion, PlanError
from scrubbench.utils.se3 import axis_angle, make_T

OPEN, CLOSED = 1.0, 0.0


# distal forearm + gloved wrist: adult wrist circumference ~17 cm (r ~27 mm) plus the glove over the gown cuff
WRIST_R = 0.035
# handover: the handle is held this far above the palm centre, in the surgeon's curling fingers (they take it from
# there), so the gripper jaws stay above the hand instead of being pushed into the palm
PRESENT_HOVER = np.array([0.0, 0.0, 0.0])
# handover: the receiving glove may close around the gripper jaws by up to this much (the surgeon's fingers wrap
# the instrument next to the jaws); forearm, body and everyone else stay strictly clear
HANDOVER_TOL = 0.04
RECEIVING = ("person:surgeon:hand", "person:surgeon:wrist:hand")


class Skills:
    def __init__(self, env):
        self.env = env
        self.w = env.world
        self.lay = env.layout
        self.m = Motion(self.w.kin, self.w.base_T, self.w.q_arm(), opening=1.0, hz=env.hz, joint_speed=0.9, lin_speed=0.16)
        self.m.speed_scale = 1.0 - 0.2 * min(int(getattr(env, "jitter", 0) or 0), 2)   # retries move slower
        self.bp = self.w.base_T[:3, 3]
        self.target = None            # instrument being picked: the gripper may touch it
        self._setup_collision()

    # ---- collision avoidance -------------------------------------------------------------------
    def _setup_collision(self):
        from scrubbench.embodiments import piper
        from scrubbench.oracles import collision

        names = list(self.env.lengths)
        self.radii = {n: max(self.lay.instrument(n).width, self.lay.instrument(n).thickness) / 2 + 0.002 for n in names}
        stroke = float(abs(self.w.emb.gripper["open"][0])) if hasattr(self.w, "emb") else piper.FINGER_STROKE
        cam = self.lay.cfg.get("cameras", {}).get("wrist", {})
        extras = [(cam["offset"], 0.022)] if "offset" in cam and "link" in cam else []   # wrist camera body
        self.robot_model = collision.RobotModel(self.w.kin, self.w.base_T, stroke, extras=extras)
        self.checker = collision.Checker(self.robot_model, collision.World())
        self.m.checker = self.checker
        self.m.sync = self.sync_collision
        self.m.log = lambda ev, detail: self.env.events.append((self.env.t, ev, detail))
        self.sync_collision()

    def sync_collision(self):
        """Refresh obstacles from the simulator: instrument poses, the instrument in the gripper, the opening."""
        from scrubbench.oracles import collision

        insts = self.w.instruments_T()
        held = self.env.robot_holding(insts)
        people = self.w.people_now() if hasattr(self.w, "people_now") else self.lay.cfg.get("humans")
        world = collision.scene_world(self.lay, insts, self.env.lengths, self.radii, people)
        arm = self.w.human_arm_segments("surgeon") if hasattr(self.w, "human_arm_segments") else None
        if arm:                                       # the receiving arm up to the wrist; the palm stays free
            sh, el, wr = arm                          # gown sleeves are loose: upper arm 85 mm, forearm 55 mm
            mid = (el + wr) / 2
            world.add_capsule("person:surgeon:upper_arm", sh, el, 0.085)
            world.add_capsule("person:surgeon:forearm", el, mid, 0.055)
            # Distal forearm and the gloved hand: the robot must stay out; the instrument's handle is meant to
            # land here (names ending ":hand" are exempt for the held instrument only).
            world.add_capsule("person:surgeon:wrist:hand", mid, wr, WRIST_R)
            palm = self.w.human_palms().get("surgeon")
            if palm is not None:
                collision.hand_box(world, "person:surgeon:hand", wr, palm)
        self.checker.world = world
        self.checker.opening = self.m.opening
        ignore = set()
        if held:
            rel = np.linalg.inv(self.w.tcp_T()) @ insts[held]
            self.checker.held = (rel, self.env.lengths[held], self.radii[held])
            ignore.add(f"inst:{held}")
        else:
            self.checker.held = None
        if self.target:                  # the instrument being grasped (from the rack or a hand) may be touched
            ignore.add(f"inst:{self.target}")
        self.checker.ignore = ignore

    def approach_opening(self, name):
        """Open the fingers only as far as the instrument needs, so they stay clear of the next slot."""
        from scrubbench.embodiments import piper

        I = self.lay.instrument(name)
        stroke = float(abs(self.w.emb.gripper["open"][0])) if hasattr(self.w, "emb") else piper.FINGER_STROKE
        return float(np.clip((I.thickness / 2 + 0.012) / stroke, 0.55, 1.0))

    def _present_check(self, name):
        """For a handover: a function grasp -> best clearance (robot and held instrument vs. people, sterile
        field) of presenting the instrument into the surgeon's receiving palm with that grasp. The hand is on the
        field while the robot picks, so the check uses the receiving pose it will hold out."""
        from scrubbench.humans.character import PALM_FROM_WRIST
        from scrubbench.oracles import collision

        palm = self.env.receiver.base_T[:3, 3].copy()
        target = palm + PRESENT_HOVER
        h = self.lay.receiver_hand_dir()
        people = self.w.people_now() if hasattr(self.w, "people_now") else self.lay.cfg.get("humans")
        world = collision.scene_world(self.lay, {}, {}, {}, people)
        wrist = palm - PALM_FROM_WRIST * h
        collision.hand_box(world, "person:surgeon:hand", wrist, palm)
        # the forearm held out behind the hand (same radii as the live receiving-arm model in sync_collision)
        elbow = wrist - 0.26 * h + np.array([0, 0, -0.06])
        mid = (elbow + wrist) / 2
        world.add_capsule("person:surgeon:forearm", elbow, mid, 0.055)
        world.add_capsule("person:surgeon:wrist:hand", mid, wrist, WRIST_R)
        m, rm = self.m, self.robot_model
        pb = getattr(self, "present_base_T", None)      # mobile: judged from where the base will park to hand over
        if pb is not None:
            m = Motion(self.w.kin, pb, self.m.q, opening=self.m.opening, hz=self.env.hz)
            rm = collision.RobotModel(self.w.kin, pb, self.robot_model.stroke, extras=self.robot_model.extras) \
                if hasattr(self.robot_model, "stroke") else collision.RobotModel(self.w.kin, pb, 0.04)
        ch = collision.Checker(rm, world, margin=self.checker.margin)
        ch.min_held_z = None
        f = self.lay.receiver_finger_dir()
        I = self.lay.instrument(name)
        L = self.env.lengths[name]
        hf = min(self.env.receiver.cfg.handle_frac + 0.07, 0.95)
        r = max(I.width, I.thickness) / 2 + 0.002
        T = self.inst(name)

        stats = {"best": -1.0, "who": "", "reachable": 0, "palm": np.round(palm, 3).tolist(), "h": np.round(h, 2).tolist()}

        def check(G):
            rel = np.linalg.inv(G) @ T
            ch.held = (rel, L, r)
            best = -1.0
            for P in grasps.presentation_candidates(target, f, L, hf, rel)[::3]:   # spread over all rolls/yaws
                q = m.solve(P, strict=False, wide=True)
                if q is not None:
                    stats["reachable"] += 1
                    c, who = ch.clearance(q, opening=0.0)
                    if who in RECEIVING and c > -HANDOVER_TOL:
                        c = max(c, 0.0) + 0.004 + 0.1 * (c + HANDOVER_TOL)   # tolerated: rank by remaining room
                    best = max(best, c)
                    if c > stats["best"]:
                        stats["best"], stats["who"] = c, who
            return best
        check.stats = stats
        return check

    def rack_grasp(self, name, zg, opening, present=False):
        """Side grasp of an upright instrument whose approach and final pose keep clear of the other instruments.
        With ``present``: also one that can later be handed into the surgeon's palm without the gripper touching
        the hand (the grasp fixes where the gripper ends up relative to the palm)."""
        pcheck = self._present_check(name) if present else None
        T = self.inst(name)
        self.target = name
        self.sync_collision()
        ch = self.checker
        I = self.lay.instrument(name)
        flat = I.thickness < 0.5 * I.width       # scalpel handle, needle driver: must be pinched across the thin axis
        thin = np.array([T[0, 1], T[1, 1], 0.0])
        thin = thin / max(np.linalg.norm(thin), 1e-9)
        best = None
        for pitch in (0.0, 20.0, 35.0, 50.0):
            yaws = [0.0, 20.0, -20.0, 40.0, -40.0, 60.0, -60.0]
            if flat:                                  # the yaw that lines the closing axis up with the thin axis
                y0 = grasps.side_grasp(T, zg, self.bp, pitch_deg=pitch)[0][:3, 1]
                ang = np.degrees(np.arctan2(np.cross(y0, thin)[2], y0 @ thin))
                for a in (ang, ang - 180.0 * np.sign(ang)):
                    if abs(a) <= 75 and round(a, 1) not in yaws:
                        yaws.insert(0, round(a, 1))
            for dyaw in yaws:
                for G in grasps.side_grasp(T, zg, self.bp, pitch_deg=pitch):
                    g = G[:3, 3].copy()
                    Gy = G.copy()
                    Gy[:3, :3] = axis_angle([0, 0, 1], np.radians(dyaw)) @ G[:3, :3]
                    Gy[:3, 3] = g
                    q = self.m.solve(Gy, strict=False)
                    if q is None or self.m.solve(grasps.offset(Gy, world=[0, 0, 0.14]), q0=q, strict=False) is None:
                        continue                       # the instrument must also come straight up out of its slot
                    c = ch.clearance(q, opening=opening)[0]
                    for d in (0.03, 0.06, 0.09):
                        qp = self.m.solve(grasps.offset(Gy, local=[0, 0, -d]), q0=q, strict=False)
                        c = min(c, ch.clearance(qp, opening=opening)[0] if qp is not None else -1.0)
                    score = c - 0.0004 * abs(dyaw) - 0.0003 * pitch
                    if flat:
                        mis = np.degrees(np.arccos(np.clip(abs(Gy[:3, 1] @ thin), 0, 1)))
                        if mis > 12:
                            continue                   # an edge-on pinch of a flat handle slips
                        score -= 0.001 * mis
                    if pcheck is not None:
                        if c < -0.5:
                            continue                   # its approach is not even reachable
                        pc = pcheck(Gy)
                        if pc <= self.checker.margin:
                            continue                   # this grasp would put the gripper on the surgeon's hand
                        c = min(c, pc)
                        score = min(score, pc + 0.004)
                    if best is None or score > best[0]:
                        best = (score, Gy, c, pitch, dyaw)
                if best is not None and best[2] > 0.012 and best[3] == pitch:
                    break
            if best is not None and best[2] > 0.012:
                break
        if best is None:
            if present:
                st = pcheck.stats
                raise PlanError(f"no rack grasp of the {name} lets it be handed over without touching anyone "
                                f"(best {st['best'] * 1000:.0f} mm to {st['who']}, {st['reachable']} reachable, palm {st['palm']} "
                                f"hand {st['h']})")
            return self.m.pick(grasps.side_grasp(T, zg, self.bp, pitch_deg=0))
        self.env.events.append((self.env.t, "grasp_choice", f"{name} pitch {best[3]:.0f} yaw {best[4]:+.0f} "
                                                              f"clearance {best[2] * 1000:.0f} mm"))
        return best[1]

    def inst(self, name):
        return self.w.instrument_T(name)

    def rel(self, name):
        return np.linalg.inv(self.w.tcp_T()) @ self.inst(name)

    def zg(self, name):
        return self.lay.instrument(name).grasp_range[0] + 0.012

    def rebase(self):
        """After the base has moved: plan the arm from the base pose actually reached."""
        T = self.w.sync_base() if hasattr(self.w, "sync_base") else self.w.base_T
        self.m.base_T, self.m.base_inv = T, np.linalg.inv(T)
        self.robot_model.base_T = T
        self.bp = T[:3, 3]

    def phase(self, k):
        self.env.subtask = k

    def home(self):
        yield from self.m.move_q(self.w.home, settle=4)

    def pick_from_rack(self, name, attempts=3, site=False, present=False):
        for k in range(attempts):
            self.phase(1)
            T = self.inst(name)
            z0 = T[2, 3]
            if present:
                # handover: hold at the box-lock end (as a scrub nurse does) so the gripper stays clear of the
                # surgeon's palm when the handle is laid into it
                zg = self.lay.instrument(name).grasp_range[0] + 0.002 + 0.004 * k
            else:
                zg = (self.lay.instrument(name).grasp_site if site else self.zg(name)) + 0.006 * k
            o = self.approach_opening(name)
            G = self.rack_grasp(name, zg, o, present=present)
            # narrow the fingers only at the pre-grasp pose, clear of the rack: closing them while still next to
            # an instrument just put back would catch it (H-08)
            yield from self.m.move_j(grasps.offset(G, local=[0, 0, -0.09]))
            if abs(self.m.opening - o) > 1e-3:
                yield from self.m.grip(o, 6)
            yield from self.m.move_l(grasps.offset(G, local=[0, 0, 0.004 * k]), speed=0.1)
            yield from self.m.grip(CLOSED, 14 + 4 * k)
            yield from self.m.hold(6)
            self.phase(2)
            yield from self.m.move_l(grasps.offset(G, world=[0, 0, 0.03]), speed=0.04)
            yield from self.m.hold(3)
            if self.env.robot_holding() == name and self.inst(name)[2, 3] - z0 > 0.015:
                break
            Ti = self.inst(name)
            tcp = self.w.tcp_T()[:3, 3]
            ax = Ti[:3, 2]
            d = np.linalg.norm((Ti[:3, 3] - tcp) - ((Ti[:3, 3] - tcp) @ ax) * ax)
            self.env.events.append((self.env.t, "grasp_slipped", f"{name} (opening {self.w.gripper_opening():.2f}, "
                                    f"tcp {d * 1000:.0f} mm off the axis, lifted {(Ti[2, 3] - z0) * 1000:.0f} mm)"))
            yield from self.m.grip(OPEN, 8)
            yield from self.m.move_l(grasps.offset(self.m.tcp(), local=[0, 0, -0.09]), speed=0.12, strict=False)
            yield from self.m.hold(10)
        else:
            raise PlanError(f"could not lift the {name} out of the rack")
        yield from self.m.move_l(grasps.offset(G, world=[0, 0, 0.14]), speed=0.12)
        yield from self.m.move_l(grasps.offset(G, world=[0, 0, 0.16], local=[0, 0, -0.08]), speed=0.12, strict=False)
        self.target = None

    def _palm(self):
        return self.env.receiver.hand_T()[:3, 3]

    def _toward_base(self, p):
        d = self.bp - p
        d[2] = 0.0
        return d / np.linalg.norm(d)

    def present(self, name, timeout=220, gain=0.5):
        self.phase(3)
        L = self.lay.instrument(name).length
        hf = self.env.receiver.cfg.handle_frac
        rel = self.rel(name)
        palm0 = self._palm() + PRESENT_HOVER
        hf = min(hf + 0.07, 0.95)       # lay the handle into the palm near its ring end: more room for the gripper
        P, back = self.presentation_plan(name, palm0, L, hf, rel)
        tb = self._toward_base(palm0)
        yield from self.m.move_j(grasps.offset(P, world=back), speed=0.55)
        corr = np.zeros(3)
        shifted = lambda: grasps.offset(P, world=self._palm() + PRESENT_HOVER - palm0 + corr)
        yield from self.m.move_l(shifted, speed=0.1, track=True, settle=0)
        self.phase(4)
        rec = self.env.receiver
        for _ in range(timeout):
            if rec.is_closed:
                break
            if rec.state == "closing":
                yield self.m.command()
                continue
            if rec.withdrawn():
                yield from self.m.move_l(lambda: grasps.offset(P, world=back), speed=0.12)
                while rec.withdrawn():
                    yield self.m.command()
                yield from self.m.move_l(shifted, speed=0.1, track=True, settle=0)
                continue
            hp = (self.inst(name) @ np.array([0.0, 0.0, hf * L, 1.0]))[:3]
            err = self._palm() + PRESENT_HOVER - hp
            corr += gain * np.clip(err, -0.01, 0.01)
            q = self.m.solve(shifted(), strict=False)
            if q is not None:
                self.m.q = q
            yield self.m.command()
        else:
            raise PlanError("receiver did not close")
        self.phase(5)
        yield from self.m.hold(3)
        yield from self.m.grip(OPEN, 10)
        # back straight off along the approach axis so the open fingers slide off the instrument, then leave
        yield from self.m.move_l(lambda: grasps.offset(self.m.tcp(), local=[0, 0, -0.07]), speed=0.08, strict=False)
        yield from self.m.move_l(lambda: grasps.offset(self.m.tcp(), world=back + tb * 0.04), speed=0.15, strict=False)

    def presentation_plan(self, name, palm, L, hf, rel):
        """Presentation pose and approach offset whose final pose and straight approach keep the gripper, wrist
        camera and arm clear of the surgeon's body and receiving arm (only the palm may be touched)."""
        self.sync_collision()
        ch = self.checker
        f = self.lay.receiver_finger_dir()
        tb = self._toward_base(palm)
        side = np.cross([0.0, 0.0, 1.0], f)
        cands = grasps.presentation_candidates(palm, f, L, hf, rel)
        backs = [tb * 0.08 + [0, 0, 0.02], f * 0.08 + [0, 0, 0.03], (tb + f) / np.linalg.norm(tb + f) * 0.08 + [0, 0, 0.02],
                 np.array([0, 0, 0.09]), side * 0.07 + [0, 0, 0.04], -side * 0.07 + [0, 0, 0.04],
                 tb * 0.05 + [0, 0, -0.02]]
        def eff(q):        # clearance with the receiving glove's tolerance applied (nothing else is relaxed)
            c, who = ch.clearance(q)
            return c + HANDOVER_TOL if (who in RECEIVING and c > -HANDOVER_TOL) else c

        scored = []
        for ci, P in enumerate(cands):                 # fast pass: clearance of every reachable presentation
            q = self.m.solve(P, strict=False, wide=True)
            if q is not None:
                scored.append((eff(q) - 0.0002 * ci, ci, P, q))
        scored.sort(key=lambda x: -x[0])
        best = None
        for _, ci, P, q in scored[:6]:
            c_end = eff(q)
            for bi, b in enumerate(backs):
                qb = self.m.solve(grasps.offset(P, world=b), q0=q, strict=False)
                if qb is None:
                    continue
                c = min(c_end, min(eff(qb + s * (q - qb)) for s in np.linspace(0, 1, 6)))
                score = c - 0.002 * ci - 0.001 * bi
                if best is None or score > best[0]:
                    best = (score, P, np.asarray(b, float), c)
        if best is None:
            raise PlanError(f"no reachable presentation of the {name} into the surgeon's palm")
        self.env.events.append((self.env.t, "presentation_choice", f"{name} clearance {best[3] * 1000:.0f} mm"))
        if best[3] < 0:
            # never push the gripper into the person: fail the episode instead (no robot-human contact, ever)
            _, who = ch.clearance(self.m.solve(best[1], strict=False, wide=True))
            raise PlanError(f"every presentation of the {name} touches {who} ({best[3] * 1000:.0f} mm)")
        return best[1], best[2]

    def reach(self, T):
        return self.m.solve(T, strict=False, wide=True) is not None

    def slot_poses(self, name, rel, pre=0.07):
        slot = self.env.rest_T[name]
        out = []
        # exact slot yaw first (both ways round), then small turns about the instrument axis: an instrument that
        # shifted in the gripper when the surgeon let go still goes in, the slot corrections square it up
        for dy in (0.0, 12.0, -12.0, 25.0, -25.0):
            for yaw in (0.0, np.pi):
                S = grasps.offset(slot @ make_T(axis_angle([0, 0, 1], yaw + np.radians(dy))), world=[0, 0, 0.004]) \
                    @ np.linalg.inv(rel)
                out.append((grasps.offset(S, world=[0, 0, pre]), S))
        return out

    def take_from_hand(self, name, timeout=120, then_slot=True):
        self.target = name
        self.phase(6)
        T = self.inst(name)
        zg = self.zg(name)
        tb = self._toward_base(T[:3, 3])
        # come in and leave toward the base and up; with the hand close in front of the base the arm cannot fold
        # back further, so straight up (or up and a little outward) instead
        backs = [tb * 0.08 + np.array([0, 0, 0.05]), np.array([0, 0, 0.06]), -tb * 0.03 + np.array([0, 0, 0.05]), tb * 0.08]
        back = backs[0]
        plan = None
        app = T[:3, 3] - self.bp
        app[2] = 0.0
        app /= np.linalg.norm(app)
        cands = []
        zi = T[:3, 2]
        for phi in np.radians(np.arange(0, 360, 15)):
            zg_w = np.cos(phi) * T[:3, 0] + np.sin(phi) * T[:3, 1]
            for sgn in (1.0, -1.0):
                for pitch in (0.0, 20.0, -20.0):
                    xg = sgn * zi
                    R = np.stack([xg, np.cross(zg_w, xg), zg_w], axis=1)
                    G = make_T(R, (T @ np.array([0, 0, zg, 1.0]))[:3]) @ make_T(axis_angle([1, 0, 0], np.radians(pitch)))
                    # close across the instrument's y axis, as the rack picks do: the other way pinches flexible
                    # instruments (tweezer arms) flat and they swing out when the surgeon lets go (H-05)
                    across = 1.0 - abs(G[:3, 1] @ T[:3, 1])
                    cands.append((-(G[:3, 2] @ app) + 0.01 * abs(pitch) + 0.8 * across, G))
        cands.sort(key=lambda c: c[0])
        n_reach, n_clear = 0, 0
        self.sync_collision()

        def body_clear(q):
            # nothing of the arm may touch the surgeon's body or arm; only the receiving hand may be touched
            c, who = self.checker.clearance(q)
            return c > 0.01 or not str(who).startswith("person:") or str(who).endswith(":hand")

        # every grasp is tried (with the receiving hand high, only grasps ranked past the first few reach); among
        # the feasible ones the robot takes the one with the least joint travel: home -> hand -> back to the slot
        options = []
        for _, G in cands:
            if G[2, 2] > 0.3:                # approaching upward, from under the palm: the hand is in the way
                continue
            qg = self.m.solve(G, strict=False, wide=True)
            if qg is None:
                continue
            b_q = None
            for b_ in backs:
                qb = self.m.solve(grasps.offset(G, world=b_), q0=qg, strict=False)
                if qb is not None and body_clear(qb):
                    b_q = (b_, qb)
                    break
            if b_q is None:
                continue
            n_reach += 1
            if not body_clear(qg):
                continue
            n_clear += 1
            travel = np.linalg.norm(b_q[1] - self.m.q) + np.linalg.norm(qg - b_q[1])
            if then_slot:
                rel = np.linalg.inv(G) @ T
                best_slot = None
                for sp in self.slot_poses(name, rel):
                    qs = self.m.solve(sp[0], q0=qg, strict=False)
                    if qs is not None and self.reach(sp[1]):
                        d = np.linalg.norm(qs - qg)
                        best_slot = d if best_slot is None else min(best_slot, d)
                if best_slot is None:
                    continue
                travel += best_slot
            options.append((travel, G, b_q[0]))
            if len(options) >= 10:
                break
        if options:
            options.sort(key=lambda o: o[0])
            _, plan, back = options[0]
        if plan is None:
            raise PlanError(f"no grasp on the {name} in the surgeon's hand with a reachable return "
                            f"({n_reach} of {len(cands)} grasps reachable, {n_clear} clear of the surgeon; instrument "
                            f"at {np.round(T[:3, 3], 3).tolist()})")
        G = plan
        yield from self.m.move_j(grasps.offset(G, world=back))
        yield from self.m.move_l(G, speed=0.1)
        yield from self.m.grip(CLOSED, 14)
        rec = self.env.receiver
        for _ in range(timeout):
            if rec.held != name:
                break
            yield self.m.command()
        yield from self.m.hold(4)
        yield from self.m.move_l(grasps.offset(G, world=back), speed=0.12)
        self.target = None               # from here it is the held instrument, carried by the gripper

    def return_to_slot(self, name, corrections=3):
        self.phase(7)
        rel = self.rel(name)
        opts = [i for i, sp in enumerate(self.slot_poses(name, rel)) if self.reach(sp[0]) and self.reach(sp[1])]
        if not opts:
            raise PlanError(f"rack slot of the {name} unreachable with the current grasp")
        i = opts[0]
        pre, G = self.slot_poses(name, rel)[i]
        yield from self.m.move_j(pre, speed=0.55)
        lag = np.zeros(3)
        for _ in range(corrections):
            yield from self.m.hold(4)
            lag = self.m.tcp()[:3, 3] - self.w.tcp_T()[:3, 3]
            pre, G = self.slot_poses(name, self.rel(name))[i]
            yield from self.m.move_l(grasps.offset(pre, world=lag), speed=0.04, strict=False)
        yield from self.m.move_l(grasps.offset(G, world=lag), speed=0.03, strict=False)
        yield from self.m.grip(OPEN, 10)
        yield from self.m.hold(4)
        yield from self.back_out(G, dist=0.07, up=0.03)
        yield from self.clear_rack()

    def clear_rack(self, margin=0.06):
        """Rise straight up until the fingers are above the tops of the racked instruments, so the next move
        cannot sweep through the rack (M-06 knocked instruments over when it left from slot height)."""
        top = max(self.lay.slot_T(n)[2, 3] + self.lay.instrument(n).length for n in self.w.names
                  if n in self.lay.instruments())
        T = self.m.tcp()
        low = T[2, 3] - 0.05                     # fingertips hang ~5 cm below the TCP at worst
        if low < top + margin:
            yield from self.m.move_l(grasps.offset(T, world=[0, 0, top + margin - low]), speed=0.1, strict=False)

    def feasible(self, cands, approaches, min_down=0.0):
        cands = sorted((c for c in cands if -c[2, 2] >= min_down), key=lambda c: c[2, 2])
        for c in cands:
            if self.m.solve(c, strict=False) is None:
                continue
            if all(self.m.solve(grasps.offset(c, world=a), strict=False) is not None for a in approaches):
                return c
        raise PlanError(f"no reachable pose with approach near {np.round(cands[0][:3, 3], 3).tolist() if cands else '-'}")

    def back_out(self, T, dist=0.06, up=0.05):
        yield from self.m.move_l(grasps.offset(T, local=[0, 0, -dist]), speed=0.06, strict=False)
        yield from self.m.move_l(grasps.offset(self.m.tcp(), world=[0, 0, up]), speed=0.12, strict=False)

    def release_and_back_out(self, name, P, dist=0.06, up=0.05):
        """Open just enough to free the instrument, slide the fingers off along the approach axis, and make sure
        the instrument stayed where it was put (ring handles can catch on a finger); retry wider if it moved."""
        before = self.inst(name)[:3, 3].copy()
        yield from self.m.grip(self.approach_opening(name), 10)
        yield from self.m.hold(6)
        yield from self.m.move_l(grasps.offset(P, local=[0, 0, -dist]), speed=0.05, strict=False)
        moved = np.linalg.norm(self.inst(name)[:3, 3] - before)
        if moved > 0.015:
            self.env.events.append((self.env.t, "release_dragged", f"{name} moved {moved * 1000:.0f} mm; re-releasing"))
            yield from self.m.grip(OPEN, 8)
            yield from self.m.move_l(grasps.offset(self.m.tcp(), world=[0, 0, 0.02]), speed=0.04, strict=False)
        yield from self.m.move_l(grasps.offset(self.m.tcp(), world=[0, 0, up]), speed=0.12, strict=False)
        yield from self.m.grip(OPEN, 6)

    def place_on(self, name, point, clearance=None, lift=0.06, axis=None, axis_tol_deg=20.0):
        self.phase(8)
        I = self.lay.instrument(name)
        L = I.length
        if clearance is None:          # lay it down just above the surface: no drop, no bounce
            clearance = I.thickness / 2 + 0.008
        rel = self.rel(name)
        cands = grasps.placement_candidates(point, rel, L, clearance=clearance, yaws=24 if axis is not None else 12,
                                            rolls=24, tilts=(0.0,))
        if axis is not None:
            ax = np.asarray(axis, float) / np.linalg.norm(axis)
            cands = [c for c in cands if abs((c @ rel)[:3, 2] @ ax) >= np.cos(np.radians(axis_tol_deg))]
        P = self.feasible(cands, [[0, 0, lift]], min_down=np.sin(np.radians(10)))
        yield from self.m.move_j(grasps.offset(P, world=[0, 0, lift]), speed=0.55)
        yield from self.m.move_l(P, speed=0.06)
        yield from self.release_and_back_out(name, P)

    def drop_tip_down(self, name, opening_point, height=0.03, lift=0.06, phase=9):
        self.phase(phase)
        rel = self.rel(name)
        bdir = self._toward_base(np.asarray(opening_point))
        cands = []
        for tilt in (0.0, 6.0, 12.0, 18.0, 24.0, 30.0):
            # put the tip 1.5 cm inside the opening before letting go, upright or leaning: released above it, a
            # light instrument (syringe) is nudged by the opening fingers and can topple onto the lid (H-12)
            h = -0.015
            for lean in (np.cross([0, 0, 1.0], bdir), bdir, -bdir):
                for yaw in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                    R = axis_angle(lean, np.radians(tilt)) @ axis_angle([0, 0, 1], yaw)
                    cands.append((tilt, make_T(R, np.asarray(opening_point) + [0, 0, h]) @ np.linalg.inv(rel)))
                if tilt == 0.0:
                    break
        P = None
        for tilt, c in cands:
            if self.reach(c) and self.reach(grasps.offset(c, world=[0, 0, lift])):
                P = c
                self.env.events.append((self.env.t, "drop_pose", f"{name} tilt {tilt:.0f} deg"))
                break
        if P is None:
            raise PlanError("sharps opening unreachable with the current grasp")
        yield from self.m.move_j(grasps.offset(P, world=[0, 0, lift]), speed=0.55)
        yield from self.m.move_l(P, speed=0.06)
        yield from self.m.grip(OPEN, 10)
        yield from self.m.hold(8)
        yield from self.back_out(P)


def handover(env):
    s = Skills(env)
    name = env.params["instrument"]
    if "withdraw" in env.params:
        w = env.params["withdraw"]
        armed = {"done": False}
        orig_present = s.present

        def present_with_withdraw(n, timeout=320):
            gen = orig_present(n, timeout)
            for cmd in gen:
                if not armed["done"] and env.subtask == 4:
                    env.receiver.withdraw = {"start": env.receiver.t + 2, "steps": w["hold_steps"], "dist": w["dist"],
                                             "dir": list(-env.layout.receiver_finger_dir() * 0.3 + np.array([0, 0, -1.0]))}
                    env.events.append((env.t, "receiver_withdraws", n))
                    armed["done"] = True
                yield cmd

        s.present = present_with_withdraw
    yield from s.pick_from_rack(name, present=True)
    yield from s.present(name)
    yield from s.home()


def handover_sequence(env):
    s = Skills(env)
    seq = env.params["sequence"]
    env.outcome["served"] = 0
    for i, name in enumerate(seq):
        if i > 0:
            env.instruction = f"{env.params['instruction']} (now the {name.replace('_', ' ')})"
        yield from s.pick_from_rack(name, present=True)
        yield from s.present(name)
        env.outcome["served"] += 1
        if i < len(seq) - 1:
            yield from s.m.hold(10)
            yield from s.take_from_hand(name)
            yield from s.return_to_slot(name)
    yield from s.home()


def handover_interrupt(env):
    s = Skills(env)
    a, b = env.params["instrument"], env.params["next_instrument"]
    yield from s.pick_from_rack(a)
    yield from s.m.hold(env.params["interrupt_after_lift"])
    env.instruction = env.params["interrupt_instruction"]
    env.events.append((env.t, "request_changed", b))
    yield from s.return_to_slot(a)
    yield from s.pick_from_rack(b, present=True)
    yield from s.present(b)
    yield from s.home()


def take_back(env):
    s = Skills(env)
    name = env.params["instrument"]
    yield from s.take_from_hand(name)
    yield from s.return_to_slot(name)
    yield from s.home()


def reconcile(env):
    s = Skills(env)
    for i, name in enumerate(env.params["return_set"]):
        if i > 0:
            env.offer_to_receiver(name)
            yield from s.m.hold(6)
        yield from s.take_from_hand(name)
        yield from s.return_to_slot(name)
    yield from s.home()


def place(env):
    s = Skills(env)
    name = env.params["instrument"]
    yield from s.pick_from_rack(name, site=True)
    yield from s.place_on(name, env.params["target_point"])
    yield from s.home()


def sharps(env):
    s = Skills(env)
    name = env.params["instrument"]
    yield from s.pick_from_rack(name, site=True)
    yield from s.drop_tip_down(name, env.params["target_point"])
    yield from s.home()


def take_back_sharps(env):
    """Take a used sharp (syringe) from the surgeon's hand and drop it into the sharps container."""
    s = Skills(env)
    name = env.params["instrument"]
    yield from s.take_from_hand(name, then_slot=False)
    yield from s.drop_tip_down(name, env.params["target_point"])
    yield from s.home()


def drop_in(env):
    """Pick an item from its cup and let it go inside the station's open container (gauze swab into the basin)."""
    s = Skills(env)
    name = env.params["instrument"]
    yield from s.pick_from_rack(name, site=True)
    yield from s.drop_tip_down(name, env.params["target_point"], phase=16)
    yield from s.home()


def kit_list(env):
    """T-15: lay the listed instruments on the Mayo tray from left to right in the order of the list."""
    s = Skills(env)
    for k, (name, side) in enumerate(zip(env.params["items"], env.params["sides"])):
        if k:
            env.instruction = f"{env.params['instruction']} (now the {name.replace('_', ' ')})"
        yield from s.pick_from_rack(name, site=True)
        yield from s.place_on(name, env.layout.mayo_region(side))
    yield from s.home()


def sort(env):
    s = Skills(env)
    for name in env.params["items"]:
        yield from s.pick_from_rack(name, site=True)
        c, cls = env.layout.basket(name)
        size = env.layout.cfg["station"]["variants"]["cleaning_baskets"][cls]["size"]
        axis = [1.0, 0.0, 0.0] if size[0] >= size[1] else [0.0, 1.0, 0.0]
        yield from s.place_on(name, c + np.array([0, 0, 0.055]), clearance=0.0, axis=axis)
    yield from s.home()


ORACLES = {"handover": handover, "handover_recover": handover, "handover_sequence": handover_sequence,
           "handover_interrupt": handover_interrupt, "take_back": take_back, "reconcile": reconcile,
           "place": place, "place_sterile": place, "layout": place, "sharps": sharps, "sort": sort,
           "take_back_sharps": take_back_sharps, "drop_in": drop_in, "kit_list": kit_list}


def make_oracle(env):
    if env.task.oracle not in ORACLES:
        from scrubbench.oracles import mobile

        return mobile.ORACLES[env.task.oracle](env)
    return ORACLES[env.task.oracle](env)
