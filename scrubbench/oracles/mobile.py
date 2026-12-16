"""Mobile manipulation oracles (track B, Ridgeback-Franka): park and manipulate.

The base drives along the layout's corridor graph (``nav.graph`` between ``waypoints``) with a holonomic
trapezoid profile, slows near people and stops while one is within the protective distance. Parked, the arm
chain is re-based on the base pose actually reached and the fixed-base Skills (pick, present, place) run as on
the Piper.
"""

import math
from collections import deque

import numpy as np

from scrubbench.oracles.motion import PlanError
from scrubbench.oracles.tasks import CLOSED, Skills

SLOW_M = 0.6          # people closer than this (surface to surface) slow the base down


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Base:
    def __init__(self, env, skills=None):
        self.env, self.w, self.lay = env, env.world, env.layout
        b = self.w.emb.base
        self.v, self.wmax, self.acc = float(b.get("max_speed", 0.5)), float(b.get("max_yaw_rate", 0.8)), float(b.get("accel", 0.5))
        self.dt = 1.0 / env.hz
        self.skills = skills
        self.wp = {k: np.asarray(v, float) for k, v in self.lay.cfg["waypoints"].items()}
        g = {}
        for a, c in self.lay.cfg.get("nav", {}).get("graph", []):
            g.setdefault(a, []).append(c)
            g.setdefault(c, []).append(a)
        self.graph = g

    def arm_base_T(self, name):
        """Arm chain base when parked exactly on waypoint ``name``."""
        return self.w.planar_T(self.w.world_to_base_q(*self.wp[name])) @ self.w.mount_T

    def nearest(self):
        x, y, _ = self.w.base_pose()
        return min(self.wp, key=lambda k: math.hypot(self.wp[k][0] - x, self.wp[k][1] - y))

    def route(self, goal):
        start = self.nearest()
        prev, q = {start: None}, deque([start])
        while q:
            n = q.popleft()
            if n == goal:
                break
            for m in self.graph.get(n, []):
                if m not in prev:
                    prev[m] = n
                    q.append(m)
        if goal not in prev:
            raise PlanError(f"no corridor from {start} to {goal}")
        path = [goal]
        while prev[path[-1]] is not None:
            path.append(prev[path[-1]])
        path.reverse()
        x, y, _ = self.w.base_pose()
        if math.hypot(self.wp[start][0] - x, self.wp[start][1] - y) < 0.05:
            path = path[1:]
        return path

    def _segment(self, a, b, hold):
        """Yield commands moving the base from pose a to pose b (x, y, heading): turn and translate together,
        trapezoid speed profile, paused while someone is within the protective distance."""
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        dyaw = _wrap(b[2] - a[2])
        T = max(d / self.v + self.v / self.acc, abs(dyaw) / self.wmax + 0.5, 0.5)
        s, t = 0.0, 0.0
        while s < 1.0:
            sep = (self.env.ssm or {}).get("last_sep")
            k = 1.0
            if self.env.ssm_hold:
                k = 0.0
            elif sep is not None and sep < SLOW_M:
                k = max(0.25, sep / SLOW_M)
            t = min(T, t + k * self.dt)
            u = t / T
            s = u * u * (3 - 2 * u)            # smooth start and stop
            p = np.array([a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]), a[2] + s * dyaw])
            self.w.set_base_target(self.w.world_to_base_q(*p))
            self.w.sync_base()
            yield hold()
            if t >= T:
                break

    def drive(self, goal, hold):
        """Drive to waypoint ``goal``; ``hold()`` gives the arm command to send meanwhile."""
        self.env.events.append((self.env.t, "drive", goal))
        for name in self.route(goal):
            a = self.w.base_pose()
            b = self.wp[name]
            yield from self._segment(a, b, hold)
        for _ in range(int(0.6 * self.env.hz)):         # settle on the parking pose
            yield hold()
        self.w.sync_base()
        self.env.events.append((self.env.t, "parked", goal))
        if self.skills is not None:
            self.skills.rebase()


def _skills(env):
    s = Skills(env)
    b = Base(env, s)
    return s, b


def _tuck(s):
    tuck = s.w.emb.arm.get("tuck")
    if tuck is not None:
        yield from s.m.move_q(np.asarray(tuck, float), settle=2)


def go_to_station(env):
    """M-14: drive to the named station and park on its standoff pose."""
    s, b = _skills(env)
    s.phase(17)
    yield from _tuck(s)
    yield from b.drive(env.params["goal"], s.m.command)


def fetch_and_handover(env):
    """M-02: drive to the instrument table, pick the requested instrument, drive to the surgeon, hand it over."""
    s, b = _skills(env)
    name = env.params["instrument"]
    s.phase(17)
    yield from _tuck(s)
    yield from b.drive("instrument_table", s.m.command)
    s.present_base_T = b.arm_base_T("surgeon")       # choose the rack grasp for the handover made from there
    yield from s.pick_from_rack(name, present=True)
    yield from s.m.move_q(_carry_q(s), settle=2)
    s.phase(17)
    yield from b.drive("surgeon", s.m.command)
    s.present_base_T = None
    yield from s.present(name)
    yield from s.home()


def fetch_to_mayo(env):
    """Drive to the instrument table, pick, carry to the Mayo stand and lay the instrument on the tray."""
    s, b = _skills(env)
    name = env.params["instrument"]
    s.phase(17)
    yield from _tuck(s)
    yield from b.drive("instrument_table", s.m.command)
    yield from s.pick_from_rack(name, site=True)
    yield from s.m.move_q(_carry_q(s), settle=2)
    s.phase(17)
    yield from b.drive("mayo_stand", s.m.command)
    yield from s.place_on(name, env.params["target_point"])
    yield from _tuck(s)


def _carry_q(s):
    """Carry pose: the instrument held up over the base, close in (the home pose of the arm)."""
    return np.asarray(s.w.home, float)


ORACLES = {"go_to_station": go_to_station, "fetch_and_handover": fetch_and_handover, "fetch_to_mayo": fetch_to_mayo}
