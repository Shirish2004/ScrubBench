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

    def pick_from_rack(self, name):
        self.phase(1)
        G = self.m.pick(grasps.side_grasp(self.inst(name), self.zg(name), self.bp, pitch_deg=0))
        yield from self.m.move_j(grasps.offset(G, local=[0, 0, -0.09]))
        yield from self.m.move_l(G, speed=0.12)
        yield from self.m.grip(CLOSED, 14)
        yield from self.m.hold(6)
        self.phase(2)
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

    def take_from_hand(self, name, timeout=120):
        self.phase(6)
        T = self.inst(name)
        zg = self.zg(name)
        nominal = []
        for sx in (1.0, -1.0):
            for sy in (1.0, -1.0):
                R = np.zeros((3, 3))
                R[:, 2] = [sx, 0, 0]
                R[:, 1] = [0, sy, 0]
                R[:, 0] = np.cross(R[:, 1], R[:, 2])
                rel = make_T(R, -R @ np.array([0, 0, zg]))
                for a in (0, 25, -25, 45, -45):
                    nominal.append(T @ np.linalg.inv(rel) @ make_T(axis_angle([0, 1, 0], np.radians(a))))
        G = self.m.pick(nominal)
        back = self._toward_base(T[:3, 3]) * 0.08 + np.array([0, 0, 0.05])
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

    def return_to_slot(self, name):
        self.phase(7)
        rel = self.rel(name)
        slot = self.env.rest_T[name].copy()
        cands = []
        for yaw in (0.0, np.pi):
            S = slot @ make_T(axis_angle([0, 0, 1], yaw))
            cands.append(grasps.offset(S, world=[0, 0, 0.012]) @ np.linalg.inv(rel))
        G = self.m.pick(cands)
        yield from self.m.move_j(grasps.offset(G, world=[0, 0, 0.12]), speed=0.55)
        yield from self.m.move_l(grasps.offset(G, world=[0, 0, 0.03]), speed=0.1)
        yield from self.m.move_l(G, speed=0.04)
        yield from self.m.grip(OPEN, 10)
        yield from self.m.hold(4)
        a = G[:3, 2].copy()
        yield from self.m.move_l(grasps.offset(G, world=-a * 0.08 + np.array([0, 0, 0.03])), speed=0.12, strict=False)

    def place_on(self, name, point, clearance=0.02):
        self.phase(8)
        L = self.lay.instrument(name).length
        P = self.m.pick(grasps.placement_candidates(point, self.rel(name), L, clearance=clearance))
        yield from self.m.move_j(grasps.offset(P, world=[0, 0, 0.08]), speed=0.55)
        yield from self.m.move_l(P, speed=0.08)
        yield from self.m.grip(OPEN, 10)
        yield from self.m.hold(6)
        yield from self.m.move_l(grasps.offset(P, world=[0, 0, 0.08]), speed=0.12, strict=False)

    def drop_tip_down(self, name, opening_point, height=0.03):
        self.phase(9)
        rel = self.rel(name)
        cands = []
        for yaw in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            S = make_T(axis_angle([0, 0, 1], yaw), np.asarray(opening_point) + [0, 0, height])
            cands.append(S @ np.linalg.inv(rel))
        P = self.m.pick(cands)
        yield from self.m.move_j(grasps.offset(P, world=[0, 0, 0.08]), speed=0.55)
        yield from self.m.move_l(P, speed=0.08)
        yield from self.m.grip(OPEN, 10)
        yield from self.m.hold(8)
        yield from self.m.move_l(grasps.offset(P, world=[0, 0, 0.08]), speed=0.12, strict=False)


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
    yield from s.pick_from_rack(name)
    yield from s.place_on(name, env.params["target_point"])
    yield from s.home()


def sharps(env):
    s = Skills(env)
    name = env.params["instrument"]
    yield from s.pick_from_rack(name)
    yield from s.drop_tip_down(name, env.params["target_point"])
    yield from s.home()


def sort(env):
    s = Skills(env)
    for name in env.params["items"]:
        yield from s.pick_from_rack(name)
        c, _ = env.layout.basket(name)
        yield from s.place_on(name, c + np.array([0, 0, 0.055]), clearance=0.0)
    yield from s.home()


ORACLES = {"handover": handover, "handover_recover": handover, "handover_sequence": handover_sequence,
           "handover_interrupt": handover_interrupt, "take_back": take_back, "reconcile": reconcile,
           "place": place, "place_sterile": place, "layout": place, "sharps": sharps, "sort": sort}


def make_oracle(env):
    return ORACLES[env.task.oracle](env)
