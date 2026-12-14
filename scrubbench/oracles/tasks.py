import numpy as np

from scrubbench.embodiments.piper import HOME
from scrubbench.oracles import grasps
from scrubbench.oracles.motion import Motion, PlanError
from scrubbench.utils.se3 import axis_angle, make_T

OPEN, CLOSED = 1.0, 0.0


class Skills:
    def __init__(self, env):
        self.env = env
        self.w = env.world
        self.lay = env.layout
        self.m = Motion(self.w.kin, self.w.base_T, self.w.q_arm(), opening=1.0, hz=env.hz, joint_speed=0.9, lin_speed=0.16)
        self.bp = self.w.base_T[:3, 3]

    def inst(self, name):
        return self.w.instrument_T(name)

    def rel(self, name):
        return np.linalg.inv(self.w.tcp_T()) @ self.inst(name)

    def zg(self, name):
        return self.lay.instrument(name).grasp_range[0] + 0.012

    def phase(self, k):
        self.env.subtask = k

    def home(self):
        yield from self.m.move_q(HOME, settle=4)

    def pick_from_rack(self, name, attempts=3, site=False):
        for k in range(attempts):
            self.phase(1)
            T = self.inst(name)
            z0 = T[2, 3]
            zg = (self.lay.instrument(name).grasp_site if site else self.zg(name)) + 0.006 * k
            G = self.m.pick(grasps.side_grasp(T, zg, self.bp, pitch_deg=0))
            yield from self.m.move_j(grasps.offset(G, local=[0, 0, -0.09]))
            yield from self.m.move_l(grasps.offset(G, local=[0, 0, 0.004 * k]), speed=0.1)
            yield from self.m.grip(CLOSED, 14 + 4 * k)
            yield from self.m.hold(6)
            self.phase(2)
            yield from self.m.move_l(grasps.offset(G, world=[0, 0, 0.03]), speed=0.04)
            yield from self.m.hold(3)
            if self.env.robot_holding() == name and self.inst(name)[2, 3] - z0 > 0.015:
                break
            self.env.events.append((self.env.t, "grasp_slipped", name))
            yield from self.m.grip(OPEN, 8)
            yield from self.m.move_l(grasps.offset(self.m.tcp(), local=[0, 0, -0.09]), speed=0.12, strict=False)
            yield from self.m.hold(10)
        else:
            raise PlanError(f"could not lift the {name} out of the rack")
        yield from self.m.move_l(grasps.offset(G, world=[0, 0, 0.14]), speed=0.12)
        yield from self.m.move_l(grasps.offset(G, world=[0, 0, 0.16], local=[0, 0, -0.08]), speed=0.12, strict=False)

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
        palm0 = self._palm()
        P = self.m.pick(grasps.presentation_candidates(palm0, self.lay.receiver_finger_dir(), L, hf, rel))
        tb = self._toward_base(palm0)
        back = None
        for k, up in ((0.08, 0.02), (0.07, -0.02), (0.10, 0.0), (0.05, 0.04), (0.04, -0.03)):
            cand = tb * k + np.array([0, 0, up])
            if self.m.solve(grasps.offset(P, world=cand), strict=False, wide=True) is not None:
                back = cand
                break
        if back is None:
            back = np.zeros(3)
        yield from self.m.move_j(grasps.offset(P, world=back), speed=0.55)
        corr = np.zeros(3)
        shifted = lambda: grasps.offset(P, world=self._palm() - palm0 + corr)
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
            hp = rec.handle_point(self.inst(name), L)
            err = self._palm() - hp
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
        yield from self.m.move_l(lambda: grasps.offset(self.m.tcp(), world=back + tb * 0.04), speed=0.15, strict=False)

    def reach(self, T):
        return self.m.solve(T, strict=False, wide=True) is not None

    def slot_poses(self, name, rel, pre=0.07):
        slot = self.env.rest_T[name]
        out = []
        for yaw in (0.0, np.pi):
            S = grasps.offset(slot @ make_T(axis_angle([0, 0, 1], yaw)), world=[0, 0, 0.012]) @ np.linalg.inv(rel)
            out.append((grasps.offset(S, world=[0, 0, pre]), S))
        return out

    def take_from_hand(self, name, timeout=120, then_slot=True):
        self.phase(6)
        T = self.inst(name)
        zg = self.zg(name)
        back = self._toward_base(T[:3, 3]) * 0.08 + np.array([0, 0, 0.05])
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
                    cands.append((-(G[:3, 2] @ app) + 0.01 * abs(pitch), G))
        cands.sort(key=lambda c: c[0])
        for _, G in cands[:48]:
            if not (self.reach(G) and self.reach(grasps.offset(G, world=back))):
                continue
            if then_slot:
                rel = np.linalg.inv(G) @ T
                slots = [sp for sp in self.slot_poses(name, rel) if self.reach(sp[0]) and self.reach(sp[1])]
                if not slots:
                    continue
            plan = G
            break
        if plan is None:
            raise PlanError(f"no grasp on the {name} in the surgeon's hand with a reachable return")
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

    def place_on(self, name, point, clearance=0.045, lift=0.06, axis=None, axis_tol_deg=20.0):
        self.phase(8)
        L = self.lay.instrument(name).length
        rel = self.rel(name)
        cands = grasps.placement_candidates(point, rel, L, clearance=clearance, yaws=24 if axis is not None else 12,
                                            rolls=24, tilts=(0.0,))
        if axis is not None:
            ax = np.asarray(axis, float) / np.linalg.norm(axis)
            cands = [c for c in cands if abs((c @ rel)[:3, 2] @ ax) >= np.cos(np.radians(axis_tol_deg))]
        P = self.feasible(cands, [[0, 0, lift]], min_down=np.sin(np.radians(10)))
        yield from self.m.move_j(grasps.offset(P, world=[0, 0, lift]), speed=0.55)
        yield from self.m.move_l(P, speed=0.08)
        yield from self.m.grip(OPEN, 10)
        yield from self.m.hold(6)
        yield from self.back_out(P)

    def drop_tip_down(self, name, opening_point, height=0.03, lift=0.06):
        self.phase(9)
        rel = self.rel(name)
        bdir = self._toward_base(np.asarray(opening_point))
        cands = []
        for tilt in (0.0, 15.0, 30.0):
            for yaw in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                R = axis_angle(np.cross([0, 0, 1.0], bdir), np.radians(tilt)) @ axis_angle([0, 0, 1], yaw)
                cands.append(make_T(R, np.asarray(opening_point) + [0, 0, height]) @ np.linalg.inv(rel))
        P = None
        for c in cands:
            if self.reach(c) and self.reach(grasps.offset(c, world=[0, 0, lift])):
                P = c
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
    yield from s.pick_from_rack(name)
    yield from s.present(name)
    yield from s.home()


def handover_sequence(env):
    s = Skills(env)
    seq = env.params["sequence"]
    env.outcome["served"] = 0
    for i, name in enumerate(seq):
        if i > 0:
            env.instruction = f"{env.params['instruction']} (now the {name.replace('_', ' ')})"
        yield from s.pick_from_rack(name)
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
    yield from s.pick_from_rack(b)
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
           "place": place, "place_sterile": place, "layout": place, "sharps": sharps, "sort": sort}


def make_oracle(env):
    return ORACLES[env.task.oracle](env)
