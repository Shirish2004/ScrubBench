from dataclasses import dataclass, field

import numpy as np

from scrubbench.utils.se3 import angle_between, make_T

IDLE, AWAIT, CLOSING, HOLDING, OFFERING, RELEASING, WITHDRAWN = (
    "idle", "await", "closing", "holding", "offering", "releasing", "withdrawn")


@dataclass
class ReceiverConfig:
    zone_mm: float = 40.0
    angle_deg: float = 30.0
    dwell_steps: int = 6
    close_steps: int = 14
    open_steps: int = 10
    handle_frac: float = 0.86
    refractory_steps: int = 60


@dataclass
class SurgeonReceiver:
    base_T: np.ndarray
    finger_dir: np.ndarray
    cfg: ReceiverConfig = field(default_factory=ReceiverConfig)
    state: str = AWAIT
    closure: float = 0.0
    dwell: int = 0
    held: str = ""
    hold_rel: np.ndarray = None
    closed_at: int = -1
    motion: dict = None
    withdraw: dict = None
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    t: int = 0
    accept_after: int = 0
    log: list = field(default_factory=list)
    # Reaching out: the hand rests on the field (``field_p``) and moves to the receiving point when ``want`` is
    # set, with a minimum-jerk profile over ``reach_steps``; it goes back the same way (holding what it took).
    field_p: np.ndarray = None
    want: bool = True
    extend: float = 1.0
    reach_steps: int = 26

    def _s(self):
        e = float(np.clip(self.extend, 0.0, 1.0))
        return e * e * e * (10 - 15 * e + 6 * e * e)

    def hand_T(self, t=None):
        t = self.t if t is None else t
        p = self.base_T[:3, 3] + self.offset
        if self.field_p is not None:
            p = np.asarray(self.field_p, float) + self._s() * (p - np.asarray(self.field_p, float))
        if self.motion:
            a, per, ph, ax = self.motion["amp"], self.motion["period_steps"], self.motion["phase"], self.motion["axis"]
            p = p + a * np.sin(2 * np.pi * t / per + ph) * np.asarray(ax)
        if self.withdraw and self.withdraw["start"] <= t < self.withdraw["start"] + self.withdraw["steps"]:
            k = t - self.withdraw["start"]
            ramp = min(k, self.withdraw["steps"] - k, 10) / 10
            p = p + ramp * self.withdraw["dist"] * np.asarray(self.withdraw.get("dir", [0.0, 0.0, -1.0]))
        return make_T(self.base_T[:3, :3], p)

    def withdrawn(self):
        return bool(self.withdraw and self.withdraw["start"] <= self.t < self.withdraw["start"] + self.withdraw["steps"])

    def handle_point(self, inst_T, length):
        return (inst_T @ np.array([0, 0, self.cfg.handle_frac * length, 1.0]))[:3]

    def presentation_errors(self, inst_T, length, body=None):
        palm = self.hand_T()[:3, 3]
        hp = self.handle_point(inst_T, length)
        dist_mm = 1000 * np.linalg.norm(hp - palm)
        handle_axis = inst_T[:3, 2]
        ang = angle_between(handle_axis, -np.asarray(self.finger_dir, float))
        ref = palm if body is None else np.asarray(body, float)
        tip_ang = angle_between(-handle_axis, ref - inst_T[:3, 3])
        return dist_mm, ang, tip_ang

    def offer(self, name, inst_T):
        self.held, self.state, self.closure, self.closed_at = name, HOLDING, 1.0, self.t - 1
        self.hold_rel = np.linalg.inv(self.hand_T()) @ inst_T

    @property
    def extended(self):
        return self.field_p is None or self.extend >= 1.0

    def step(self, instruments, lengths, robot_holding):
        self.t += 1
        if self.field_p is not None:
            d = 1.0 / max(self.reach_steps, 1)
            self.extend = min(1.0, self.extend + d) if self.want else max(0.0, self.extend - d)
        if self.state == AWAIT and self.extended and not self.withdrawn() and self.t >= self.accept_after:
            ok = None
            for name, T in instruments.items():
                d, a, _ = self.presentation_errors(T, lengths[name])
                if d <= self.cfg.zone_mm and a <= self.cfg.angle_deg and robot_holding == name:
                    ok = name
            self.dwell = self.dwell + 1 if ok else 0
            if self.dwell >= self.cfg.dwell_steps:
                self.state, self.held = CLOSING, ok
                self.hold_rel = np.linalg.inv(self.hand_T()) @ instruments[ok]
                self.log.append((self.t, "closing", ok))
        elif self.state == CLOSING:
            self.closure = min(1.0, self.closure + 1.0 / self.cfg.close_steps)
            if self.closure >= 1.0:
                self.state, self.closed_at = HOLDING, self.t
                self.log.append((self.t, "closed", self.held))
        elif self.state == RELEASING:
            self.closure = max(0.0, self.closure - 1.0 / self.cfg.open_steps)
            if self.closure <= 0.0:
                self.log.append((self.t, "released", self.held))
                self.state, self.held, self.hold_rel = AWAIT, "", None
                self.accept_after = self.t + self.cfg.refractory_steps
        return self.held_pose()

    def held_pose(self):
        if self.held and self.state in (CLOSING, HOLDING) and self.hold_rel is not None:
            return self.held, self.hand_T() @ self.hold_rel
        return None

    def release(self):
        if self.state == HOLDING:
            self.state = RELEASING
            self.log.append((self.t, "releasing", self.held))

    @property
    def is_closed(self):
        return self.state == HOLDING
