"""People who walk through the theatre (circulating nurse, runner, anaesthetist fetching drugs).

A ``Walker`` moves a skinned character along a route of floor waypoints at walking speed with a procedural gait
(hip/knee/ankle swing, counter-swinging arms, a little pelvis bob), pausing where the route says (checking the
count board, picking up a pack). It behaves like a person around a working robot: it does not walk into it. If the
robot is in its way it first slows and waits, then steps round it (a sideways detour that grows while it is
blocked and fades once past). The robot side of the safety contract (speed and separation monitoring) is in
``scrubbench.env``; this module only provides the person and their body volume.

Pure numpy apart from ``WalkerRig`` (USD), so the motion and the avoidance are testable without Isaac Sim.
"""

import math

import numpy as np

STRIDE = 0.68              # one step (m); a gait cycle is two steps
SPEED = 1.0                # comfortable indoor walking speed (m/s)
BODY_R = 0.24              # body capsule radius incl. gown, for the robot's separation monitoring
PERSONAL = 0.35            # gap a person keeps between their body and the robot when walking past (m)
LEG = ("Thigh", "Calf", "Foot")
SWING_DEG = (26.0, 38.0, 14.0)    # peak hip flexion, knee flexion, ankle at full speed


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Walker:
    def __init__(self, role, route, speed=SPEED, pauses=None, loop=True, start_delay_s=0.0, x0=None):
        """``route``: [[x, y], ...] floor waypoints; ``pauses``: {waypoint index: seconds}."""
        self.role = role
        self.route = [np.asarray(p, float)[:2] for p in route]
        self.speed = float(speed)
        self.pauses = {int(k): float(v) for k, v in (pauses or {}).items()}
        self.loop = loop
        self.start_delay = float(start_delay_s)
        self.reset(x0)

    def reset(self, x0=None, rng=None):
        self.i = 1
        self.p = self.route[0].copy() if x0 is None else np.asarray(x0, float)[:2].copy()
        d = self.route[1] - self.p
        self.yaw = math.atan2(d[1], d[0])
        self.v = 0.0
        self.phase = 0.0
        self.pause_left = self.start_delay + (rng.uniform(0, 1.5) if rng is not None else 0.0)
        self.via = None            # detour point round the robot, when it is in the way
        self.blocked_s = 0.0
        self.done = False
        self.log = []

    # ---- motion ---------------------------------------------------------------------------------------------
    def target(self):
        return self.via if self.via is not None else self.route[self.i]

    def step(self, dt, obstacles=()):
        """Advance by ``dt``. ``obstacles``: robot points [(x, y, r), ...] on the floor plane (the arm's links
        projected down, the humanoid's body). Returns the new (x, y, yaw)."""
        if self.done:
            self.v = 0.0
            return self.pose()
        if self.pause_left > 0:
            self.pause_left -= dt
            self._slow(dt)
            return self.pose()
        tgt = self.target()
        d = tgt - self.p
        dist = float(np.linalg.norm(d))
        if dist < 0.08:
            if self.via is not None:
                self.via = None
            else:
                self._next_waypoint()
            return self.pose()
        want = math.atan2(d[1], d[0])
        fwd = np.array([math.cos(want), math.sin(want)])
        free, side, hit = self._clearance_ahead(fwd, obstacles, look=min(1.0, dist))
        vmax = self.speed
        if free < PERSONAL:
            self.blocked_s += dt
            vmax = 0.0 if free < 0.6 * PERSONAL else 0.3 * self.speed
            if self.blocked_s > 0.6 and hit is not None:
                # step round it: a via point beside the robot, on the side away from it, then carry on
                ox, oy, r = hit
                left = np.array([-fwd[1], fwd[0]])
                self.via = np.array([ox, oy]) + side * (r + BODY_R + PERSONAL + 0.05) * left
                self.blocked_s = 0.0
                self.log.append(("detour", np.round(self.via, 2).tolist()))
        else:
            self.blocked_s = max(0.0, self.blocked_s - dt)
        vmax = min(vmax, 1.2 * dist + 0.15)       # slow down into waypoints
        acc = 1.2
        self.v = float(np.clip(vmax, self.v - 2.5 * dt, self.v + acc * dt))
        dyaw = wrap(want - self.yaw)
        self.yaw = wrap(self.yaw + np.clip(dyaw, -2.5 * dt, 2.5 * dt))
        if abs(dyaw) > 1.2:                       # turn on the spot before walking off
            self.v = min(self.v, 0.2)
        self.p = self.p + self.v * dt * np.array([math.cos(self.yaw), math.sin(self.yaw)])
        self.phase = (self.phase + math.pi * self.v * dt / STRIDE) % (2 * math.pi)
        return self.pose()

    def _slow(self, dt):
        self.v = max(0.0, self.v - 1.5 * dt)
        if self.v == 0.0:                         # feet together: settle the phase at a stance (0 or pi)
            k = round(self.phase / math.pi) * math.pi
            self.phase += np.clip(k - self.phase, -3 * dt, 3 * dt)

    def _next_waypoint(self):
        self.pause_left = self.pauses.get(self.i, 0.0)
        self.log.append(("reached", self.i))
        if self.i + 1 < len(self.route):
            self.i += 1
        elif self.loop:
            self.route = self.route[::-1]
            self.pauses = {len(self.route) - 1 - k: v for k, v in self.pauses.items()}
            self.i = 1
        else:
            self.done = True

    def _clearance_ahead(self, fwd, obstacles, look=1.0):
        """Smallest body gap along the next ``look`` m of my straight path to the obstacles, which side
        (+1 left / -1 right) to pass them on, and the obstacle concerned."""
        best, side, hit = np.inf, 1.0, None
        left = np.array([-fwd[1], fwd[0]])
        for ox, oy, r in obstacles:
            rel = np.array([ox, oy]) - self.p
            if rel @ fwd < -0.2:                  # behind me: no longer in the way
                continue
            s = float(np.clip(rel @ fwd, 0.0, look + 0.3))
            d = float(np.linalg.norm(rel - s * fwd)) - r - BODY_R
            if d < best:
                best, side, hit = d, (-1.0 if rel @ left > 0 else 1.0), (ox, oy, r)
        return best, side, hit

    # ---- state ------------------------------------------------------------------------------------------------
    def pose(self):
        return float(self.p[0]), float(self.p[1]), float(self.yaw)

    def capsule(self):
        """Body volume (floor point, top point, radius) for collision/separation checks."""
        return np.array([*self.p, 0.05]), np.array([*self.p, 1.70]), BODY_R

    def gait(self):
        """Gait amplitude 0..1 (from speed) and phase."""
        return min(1.0, self.v / max(self.speed, 1e-6)), self.phase


def gait_pose(sk, phase, amp):
    """Write a walking pose into a ``character.Skeleton`` (character frame: forward -Y, left +X, up +Z).
    Legs swing about the left (+X) axis; the knee bends in the swing phase; the arms counter-swing."""
    from scrubbench.humans.character import _axis_angle, arms_down

    sk.local = sk.rest.copy()
    G0 = sk.globals(sk.rest)
    ax = np.array([1.0, 0.0, 0.0])
    for side, ph in (("L", phase), ("R", phase + math.pi)):
        s = math.sin(ph)
        hip = -math.radians(SWING_DEG[0]) * amp * s                 # forward swing = rotation about -X
        knee = math.radians(SWING_DEG[1]) * amp * max(0.0, math.sin(ph - 0.6)) + math.radians(4) * amp
        ankle = -math.radians(SWING_DEG[2]) * amp * math.sin(ph - 1.2)
        for name, ang in zip(LEG, (hip, knee, ankle)):
            jn = f"{side}_{name}"
            if jn not in sk.names:
                continue
            i = sk.index(jn)
            R = np.eye(4)
            R[:3, :3] = _axis_angle(G0[i][:3, :3].T @ ax, ang)
            sk.local[i] = sk.rest[i] @ R
    arms_down(sk)
    for side, sx, ph in (("right", -1.0, phase), ("left", 1.0, phase + math.pi)):
        S = sk.shoulder(side)
        L = sk.arm_length(side)
        swing = 0.22 * amp * math.sin(ph)
        sk.pose_arm(side, S + np.array([sx * 0.08, -swing * L, -0.93 * L]), pole=[sx * 0.2, 1.0, 0.0])
    if "Hip" in sk.names:                                            # pelvis bob: lowest at mid-stride
        i = sk.index("Hip")
        sk.local[i] = sk.rest[i].copy()
        bob = 0.018 * amp * (abs(math.cos(phase)) - 0.5)
        G = sk.globals(sk.rest)
        up_local = G[i][:3, :3].T @ np.array([0, 0, 1.0])
        sk.local[i][:3, 3] += bob * up_local


class WalkerRig:
    """Binds a Walker to its character on the stage: moves the root and writes the gait every step."""

    def __init__(self, stage, root_path, walker, rig):
        from pxr import UsdGeom

        self.walker, self.rig = walker, rig
        self.xf = UsdGeom.Xformable(stage.GetPrimAtPath(root_path))
        ops = {op.GetOpName(): op for op in self.xf.GetOrderedXformOps()}
        self.t_op = ops.get("xformOp:translate")
        self.o_op = ops.get("xformOp:orient")
        from pxr import Usd

        root_T = np.array(self.xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        self.skel_in_root = np.linalg.inv(root_T) @ rig.world_T     # skeleton frame relative to the root

    def apply(self):
        from pxr import Gf

        x, y, yaw = self.walker.pose()
        h = yaw + math.pi / 2                   # character faces -Y in its own frame
        q = Gf.Quatd(math.cos(h / 2), 0.0, 0.0, math.sin(h / 2))
        self.t_op.Set(Gf.Vec3d(x, y, 0.0))
        self.o_op.Set(q)
        amp, ph = self.walker.gait()
        gait_pose(self.rig.sk, ph, amp)
        self.rig.write()
        # keep the rig's world frame current so reaching/IK and palm queries stay right
        from scrubbench.utils.se3 import axis_angle, make_T

        W = make_T(axis_angle([0, 0, 1], h), [x, y, 0.0])
        self.rig.world_T = W @ self.skel_in_root
        self.rig.world_inv = np.linalg.inv(self.rig.world_T)


class WalkerSet:
    """All people with a ``walk:`` route in a layout. Inactive ones stand at their layout position; active ones
    walk their route. Stage edits go to the session layer (the built stage on disk stays untouched)."""

    def __init__(self, stage, humans_cfg, root="/World/Humans"):
        from scrubbench.humans.character import CharacterRig

        self.stage, self.cfg, self.rigs, self.active = stage, {}, {}, []
        layer = stage.GetEditTarget()
        stage.SetEditTarget(stage.GetSessionLayer())
        try:
            for role, h in (humans_cfg or {}).items():
                wk = h.get("walk")
                path = f"{root}/{role}"
                if not wk or not stage.GetPrimAtPath(path).IsValid():
                    continue
                walker = Walker(role, wk["route"], speed=wk.get("speed", SPEED), pauses=wk.get("pauses"),
                                loop=wk.get("loop", True), start_delay_s=wk.get("start_delay_s", 0.0))
                self.rigs[role] = WalkerRig(stage, path, walker, CharacterRig(stage, path))
                self.cfg[role] = h
        finally:
            stage.SetEditTarget(layer)
        self.roles = sorted(self.rigs)

    def _edit(self, fn):
        layer = self.stage.GetEditTarget()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        try:
            fn()
        finally:
            self.stage.SetEditTarget(layer)

    def reset(self, active, rng=None):
        self.active = [r for r in (active or []) if r in self.rigs]

        def go():
            for role, wr in self.rigs.items():
                h = self.cfg[role]
                if role in self.active:
                    wr.walker.reset(rng=rng)
                else:                                   # standing still at the layout position
                    wr.walker.reset(x0=h["pos"])
                    wr.walker.yaw = math.radians(h.get("heading_deg", 0.0))
                    wr.walker.done = True
                wr.apply()
        self._edit(go)

    def step(self, dt, obstacles=()):
        def go():
            for role in self.active:
                wr = self.rigs[role]
                wr.walker.step(dt, obstacles)
                wr.apply()
        if self.active:
            self._edit(go)

    def states(self):
        """{role: (x, y, yaw)} for every walker (active or not), in ``self.roles`` order."""
        return {r: self.rigs[r].walker.pose() for r in self.roles}

    def capsules(self):
        return {r: self.rigs[r].walker.capsule() for r in self.roles}

    def people_cfg(self):
        """Layout ``humans`` entries for the walkers at their current positions (for collision worlds)."""
        out = {}
        for r, (x, y, yaw) in self.states().items():
            out[r] = {**self.cfg[r], "pos": [x, y, 0.0], "heading_deg": math.degrees(yaw)}
        return out
