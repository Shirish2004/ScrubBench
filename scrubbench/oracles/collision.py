"""Collision checking and avoidance for the scripted oracles.

Robot: spheres along every link of the serial chain, a gripper body and two fingers at the current opening, and
the held instrument as a capsule. World: capsules for the instruments still in the rack, boxes for the
furniture (instrument table, rack, operating table with the patient) and capsules for the people's bodies
(the receiving forearm and hand are left out: the instrument is meant to reach them).

``Checker.clearance(q, ...)`` is the smallest signed distance (m) between the two; ``free(q)`` compares it with a
margin. ``plan(q0, q1)`` returns a collision-free joint path: the straight segment when it is free, otherwise
RRT-Connect in joint space followed by shortcutting.
"""

import numpy as np

from scrubbench.utils.se3 import axis_angle, make_T

LINK_RADIUS = 0.038
BODY_RADIUS = 0.021          # Piper gripper housing ~90 x 42 mm: three spheres across the closing axis
FINGER_RADIUS = 0.010


def _seg_points(a, b, step=0.03):
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
    return a[None] + np.linspace(0, 1, n)[:, None] * (b - a)[None]


def _point_seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
    return np.linalg.norm(P - (a[None] + t[:, None] * ab[None]), axis=1)


def _point_box_dist(P, T_inv, lo, hi):
    """Signed distance from points to an oriented box (negative inside)."""
    L = (T_inv[:3, :3] @ P.T).T + T_inv[:3, 3]
    c, h = (lo + hi) / 2, (hi - lo) / 2
    d = np.abs(L - c) - h
    out = np.linalg.norm(np.maximum(d, 0.0), axis=1)
    inside = np.minimum(np.max(d, axis=1), 0.0)
    return out + inside


class World:
    """Obstacle set in world coordinates."""

    def __init__(self):
        self.capsules = {}     # name -> (a, b, radius)
        self.boxes = {}        # name -> (T_inv, lo, hi)

    GOWN = 0.025      # people wear loose gowns: keep this much further from their bodies (not hands)

    def add_capsule(self, name, a, b, r):
        # gown margin on the body (legs, torso, head); arm segments are given with their sleeve radius already
        if name.startswith("person:") and not name.endswith(":hand") and not name.endswith(("upper_arm", "forearm")):
            r = r + self.GOWN
        self.capsules[name] = (np.asarray(a, float), np.asarray(b, float), float(r))

    def add_box(self, name, T, lo, hi):
        self.boxes[name] = (np.linalg.inv(T), np.asarray(lo, float), np.asarray(hi, float))

    def distances(self, P, R, ignore=()):
        """Smallest (distance - radius) of points P with radii R over all obstacles, and the obstacle name."""
        best, who = np.inf, ""
        for n, (a, b, r) in self.capsules.items():
            if n in ignore:
                continue
            d = np.min(_point_seg_dist(P, a, b) - R - r)
            if d < best:
                best, who = d, n
        for n, (Ti, lo, hi) in self.boxes.items():
            if n in ignore:
                continue
            d = np.min(_point_box_dist(P, Ti, lo, hi) - R)
            if d < best:
                best, who = d, n
        return best, who


def hand_box(world, name, wrist, palm, normal=(0.0, 0.0, 1.0), length=0.17, width=0.085, thick=0.034):
    """An open hand as an oriented box from the wrist along the fingers (palm normal = box +z)."""
    x = np.asarray(palm, float) - np.asarray(wrist, float)
    x /= np.linalg.norm(x)
    z = np.asarray(normal, float) - (np.asarray(normal, float) @ x) * x
    z /= np.linalg.norm(z)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    T[:3, 3] = wrist
    world.add_box(name, T, [0.0, -width / 2, -thick / 2], [length, width / 2, thick / 2])


def scene_world(layout, instruments_T, lengths, radii, people=None):
    """Obstacles of a ScrubBench theatre layout (instrument poses from the simulator)."""
    w = World()
    for n, T in instruments_T.items():
        a = T[:3, 3]
        w.add_capsule(f"inst:{n}", a, a + T[:3, 2] * lengths[n], radii[n])
    for name in ("instrument_table", "tool_rack"):
        f = layout.cat["furniture"].get(name)
        if f and name in layout.placements["objects"]:
            lo, hi = np.array(f["bbox_min"], float), np.array(f["bbox_max"], float)
            if name == "instrument_table":
                lo[2] = hi[2] - 0.03           # only the top slab: the robot works above it
            w.add_box(f"box:{name}", layout.object_T(name), lo, hi)
    for lo, hi, name in (layout.no_go() if layout.cfg.get("sterile_no_go") else []):
        # the sterile field over the patient: nothing of the robot or what it carries may enter it
        w.add_box(f"box:sterile:{name}", np.eye(4), lo, hi)
    st = layout.cfg.get("station")
    if st:
        # the station between the robot and the table (Mayo tray / sharps bin / basket shelf on a stand): its stand
        # and the slab just under the working surface. Items go onto or into it from above, so only what lies
        # below the surface (and the sharps bin body below its opening) is an obstacle.
        sx, sy, top = st["pos"][0], st["pos"][1], st["top"]
        var = getattr(layout, "variant", layout.station or "mayo_tray")
        v = st["variants"].get(var, {})
        if var == "mayo_tray":
            hx, hy = v["size"][0] / 2, v["size"][1] / 2
        elif var in ("sharps_container", "basin"):
            hx, hy = v["outer"][0] / 2, v["outer"][1] / 2
        else:
            hx = max(abs(v[k]["offset"][0]) + v[k]["size"][0] / 2 for k in ("sharp", "blunt")) + 0.01
            hy = max(v[k]["size"][1] for k in ("sharp", "blunt")) / 2 + 0.01
        T = make_T(np.eye(3), [sx, sy, 0.0])
        w.add_box("box:station", T, [-hx, -hy, top - 0.03], [hx, hy, top - 0.004])
        w.add_box("box:station_stand", T, [-st["stand"][0] / 2, -st["stand"][1] / 2, 0.0],
                  [st["stand"][0] / 2, st["stand"][1] / 2, top - 0.03])
        if var in ("sharps_container", "basin"):
            w.add_box(f"box:{'sharps_bin' if var == 'sharps_container' else 'basin'}", T, [-hx, -hy, top], [hx, hy, top + v["height"] - 0.01])
    for role, h in (people or {}).items():
        pos = np.asarray(h["pos"], float)
        yaw = np.radians(h.get("heading_deg", 0.0))
        fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        if h.get("pose") == "supine":
            # patient lying on the operating table: one box for table + body, along the heading
            T = make_T(axis_angle([0, 0, 1], yaw), [pos[0], pos[1], 0.0])
            w.add_box(f"person:{role}", T, [-1.0, -0.27, 0.0], [1.0, 0.27, pos[2] + 0.12])
            continue
        base = pos + 0.02 * fwd
        side = np.cross([0.0, 0.0, 1.0], fwd)
        w.add_capsule(f"person:{role}:legs", base + [0, 0, 0.10], base + [0, 0, 0.85], 0.15)
        for k, lat in (("l", 1.0), ("r", -1.0)):          # chest/shoulders: two capsules, ~0.25 m deep
            c = base + lat * 0.09 * side
            w.add_capsule(f"person:{role}:torso_{k}", c + [0, 0, 0.90], c + [0, 0, 1.42], 0.125)
        w.add_capsule(f"person:{role}:head", base + [0, 0, 1.52], base + [0, 0, 1.72], 0.11)
    return w


class RobotModel:
    """Collision spheres of a serial arm with a parallel gripper (TCP frame: z approach, y closing)."""

    def __init__(self, kin, base_T, stroke, body_len=0.085, finger_len=0.045, extras=()):
        self.kin, self.base_T = kin, base_T
        self.stroke, self.body_len, self.finger_len = stroke, body_len, finger_len
        self.extras = [(np.asarray(p, float), float(r)) for p, r in extras]   # e.g. the wrist camera (last-link frame)

    def spheres(self, q, opening=1.0, held=None):
        frames, T_last = self.kin.chain(q)
        pts = [F[:3, 3] for F in frames[1:]] + [T_last[:3, 3]]
        P, R = [], []
        for a, b in zip(pts[:-1], pts[1:]):
            s = _seg_points(a, b)
            P.append(s)
            R.append(np.full(len(s), LINK_RADIUS))
        tcp = T_last @ self.kin._tcp
        z, y, o = tcp[:3, 2], tcp[:3, 1], tcp[:3, 3]
        fl = self.finger_len
        for k in np.linspace(-(self.body_len + fl), -fl, 4):
            for lat in (-0.025, 0.0, 0.025):
                P.append((o + k * z + lat * y)[None])
                R.append([BODY_RADIUS])
        for p, r in self.extras:
            P.append((T_last @ np.append(p, 1.0))[:3][None])
            R.append([r])
        half = self.stroke * float(np.clip(opening, 0, 1)) + 0.006
        for side in (-1.0, 1.0):
            s = _seg_points(o - fl * z + side * half * y, o + 0.008 * z + side * half * y, 0.012)
            P.append(s)
            R.append(np.full(len(s), FINGER_RADIUS))
        P = np.concatenate(P)
        R = np.concatenate([np.asarray(r, float) for r in R])
        P = (self.base_T[:3, :3] @ P.T).T + self.base_T[:3, 3]
        n_robot = len(P)
        if held is not None:
            rel, L, r = held               # instrument pose in the TCP frame, length, radius
            Tw = self.base_T @ tcp @ rel
            s = _seg_points(Tw[:3, 3], Tw[:3, 3] + Tw[:3, 2] * L, 0.02)
            P = np.concatenate([P, s])
            R = np.concatenate([R, np.full(len(s), r)])
        self.n_robot = n_robot
        return P, R


class Checker:
    def __init__(self, robot, world, margin=0.003):
        self.robot, self.world, self.margin = robot, world, margin
        self.opening, self.held, self.ignore = 1.0, None, set()
        # a carried instrument stays above this height: the planner may not swing it down past the table edge
        # (below 0.6 m the episode counts it as dropped)
        self.min_held_z = 0.66

    def clearance(self, q, opening=None, held="same", ignore=None):
        """The robot (links, gripper, camera) must clear everything; the held instrument may touch obstacles
        named ``...:hand`` (it is handed into a palm), but nothing else."""
        P, R = self.robot.spheres(q, self.opening if opening is None else opening,
                                  self.held if held == "same" else held)
        ign = set(self.ignore if ignore is None else ignore)
        n = self.robot.n_robot
        d, who = self.world.distances(P[:n], R[:n], ign)
        if len(P) > n:
            # the held (sterile) instrument may go into the palm and over the sterile field; the robot may not
            hands = {k for k in self.world.capsules if k.endswith(":hand")}
            hands |= {k for k in self.world.boxes if k.endswith(":hand") or k.startswith("box:sterile:")}
            d2, who2 = self.world.distances(P[n:], R[n:], ign | hands)
            if d2 < d:
                d, who = d2, who2
            if self.min_held_z is not None:
                dz = float(np.min(P[n:, 2] - R[n:])) - self.min_held_z
                if dz < d:
                    d, who = dz, "floor:carry_height"
        return d, who

    def free(self, q, **kw):
        return self.clearance(q, **kw)[0] > self.margin

    def segment_free(self, q0, q1, step=0.04, **kw):
        n = max(2, int(np.ceil(np.max(np.abs(q1 - q0)) / step)) + 1)
        return all(self.free(q0 + s * (q1 - q0), **kw) for s in np.linspace(0, 1, n)[1:])

    def plan(self, q0, q1, lower, upper, iters=1500, step=0.25, seed=0):
        """Collision-free joint path from q0 to q1 (list of waypoints), or None."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        if self.segment_free(q0, q1):
            return [q0, q1]
        if not self.free(q1):
            return None
        rng = np.random.default_rng(seed)
        lower, upper = np.asarray(lower, float), np.asarray(upper, float)
        # sample near the straight line first (a direct motion), the whole joint range only if that fails
        near_lo = np.maximum(lower, np.minimum(q0, q1) - 0.5)
        near_hi = np.minimum(upper, np.maximum(q0, q1) + 0.5)
        A, B = [q0], [q1]
        pa, pb = [-1], [-1]

        def extend(tree, par, target):
            i = int(np.argmin([np.linalg.norm(t - target) for t in tree]))
            d = target - tree[i]
            n = np.linalg.norm(d)
            new = target if n <= step else tree[i] + d / n * step
            if self.segment_free(tree[i], new):
                tree.append(new)
                par.append(i)
                return len(tree) - 1, np.linalg.norm(new - target) < 1e-6
            return None, False

        for it in range(iters):
            # bias towards the goal and towards "lifted" configurations
            lo, hi = (near_lo, near_hi) if it < iters // 2 else (lower, upper)
            r = q1 if it % 7 == 0 else rng.uniform(lo, hi)
            k, _ = extend(A, pa, r)
            if k is not None:
                while True:
                    j, reached = extend(B, pb, A[k])
                    if j is None or reached:
                        break
                if j is not None and reached:
                    path_a, i = [], k
                    while i >= 0:
                        path_a.append(A[i])
                        i = pa[i]
                    path_b, i = [], j
                    while i >= 0:
                        path_b.append(B[i])
                        i = pb[i]
                    path = path_a[::-1] + path_b[1:]
                    if np.allclose(path[0], q1):          # trees were swapped: A grew from the goal
                        path = path[::-1]
                    return self._shortcut(path, rng)
            A, B, pa, pb = B, A, pb, pa
        return None

    def _greedy(self, path):
        """From each kept waypoint jump to the farthest one reachable in a straight joint-space line."""
        out, i = [path[0]], 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self.segment_free(path[i], path[j]):
                j -= 1
            out.append(path[j])
            i = j
        return out

    def _shortcut(self, path, rng, rounds=120):
        path = self._greedy([np.asarray(p) for p in path])
        for _ in range(rounds):
            if len(path) <= 2:
                break
            i, j = sorted(rng.choice(len(path), 2, replace=False))
            if j - i > 1 and self.segment_free(path[i], path[j]):
                path = path[:i + 1] + path[j:]
            elif j - i == 1:                   # cut a corner: join points part-way along two segments
                k = min(j + 1, len(path) - 1)
                a = path[i] + rng.uniform(0.3, 0.7) * (path[j] - path[i])
                c = path[j] + rng.uniform(0.3, 0.7) * (path[k] - path[j])
                if k > j and self.segment_free(a, c) and self.segment_free(path[i], a) and self.segment_free(c, path[k]):
                    path = path[:i + 1] + [a, c] + path[k:]
        return self._greedy(path)
