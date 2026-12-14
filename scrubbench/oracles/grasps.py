import numpy as np

from scrubbench.utils.se3 import axis_angle, make_T

DOWN = np.array([0.0, 0.0, -1.0])


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _frame(z, y):
    z, y = _unit(z), _unit(y)
    y = _unit(y - z * (z @ y))
    return np.stack([np.cross(y, z), y, z], axis=1)


def side_grasp(inst_T, z_grasp, base_pos, pitch_deg=40.0, closing_axis="y"):
    g = (inst_T @ np.array([0, 0, z_grasp, 1.0]))[:3]
    h = g - np.asarray(base_pos, float)
    h[2] = 0.0
    h = _unit(h)
    th = np.radians(pitch_deg)
    a = h * np.cos(th) + DOWN * np.sin(th)
    y = inst_T[:3, 1] if closing_axis == "y" else inst_T[:3, 0]
    y = np.array([y[0], y[1], 0.0])
    y = _unit(y - h * (h @ y)) if np.linalg.norm(y - h * (h @ y)) > 1e-3 else _unit(np.cross([0, 0, 1.0], h))
    return [make_T(_frame(a, y), g), make_T(_frame(a, -y), g)]


def top_grasp(inst_T, z_grasp, closing_axis="y", tilt_deg=0.0, base_pos=None):
    g = (inst_T @ np.array([0, 0, z_grasp, 1.0]))[:3]
    y = inst_T[:3, 1] if closing_axis == "y" else inst_T[:3, 0]
    y = np.array([y[0], y[1], 0.0])
    if np.linalg.norm(y) < 1e-3:
        y = inst_T[:3, 0] if closing_axis == "y" else inst_T[:3, 1]
        y = np.array([y[0], y[1], 0.0])
    y = _unit(y)
    z = DOWN
    if tilt_deg and base_pos is not None:
        h = g - np.asarray(base_pos, float)
        h[2] = 0.0
        h = _unit(h - y * (y @ h)) if np.linalg.norm(h - y * (y @ h)) > 1e-3 else _unit(h)
        th = np.radians(tilt_deg)
        z = h * np.sin(th) + DOWN * np.cos(th)
    return [make_T(_frame(z, y), g), make_T(_frame(z, -y), g)]


def offset(T, world=None, local=None):
    T = T.copy()
    if world is not None:
        T[:3, 3] += np.asarray(world, float)
    if local is not None:
        T[:3, 3] += T[:3, :3] @ np.asarray(local, float)
    return T


def rotate_about_tcp_y(T, angle):
    return make_T(T[:3, :3] @ axis_angle([0, 1, 0], angle), T[:3, 3])


def tcp_for_instrument(inst_target_T, tcp_inst_rel):
    return inst_target_T @ np.linalg.inv(tcp_inst_rel)


def presentation_pose(inst_T_now, palm, robot_base, length, handle_frac):
    d = np.asarray(robot_base, float) - np.asarray(palm, float)
    d[2] = 0.0
    d = _unit(d)
    h = -d
    z_now = inst_T_now[:3, 2]
    axis = np.cross(z_now, h)
    s = np.linalg.norm(axis)
    ang = np.arctan2(s, z_now @ h)
    R_rot = np.eye(3) if s < 1e-8 else axis_angle(axis / s, ang)
    R = R_rot @ inst_T_now[:3, :3]
    origin = np.asarray(palm, float) - h * handle_frac * length
    return make_T(R, origin), d


def instrument_on_edge(center, u, length, width, up=(0.0, 0.0, 1.0)):
    z = _unit(u)
    x = _unit(np.asarray(up, float))
    y = np.cross(z, x)
    origin = np.asarray(center, float) - z * length / 2
    origin[2] += width / 2
    return make_T(np.stack([x, y, z], axis=1), origin)


def instrument_flat(center, u, length, thickness):
    z = _unit(u)
    y = np.array([0.0, 0.0, 1.0])
    x = np.cross(y, z)
    origin = np.asarray(center, float) - z * length / 2
    origin[2] += thickness / 2 + 0.002
    return make_T(np.stack([x, y, z], axis=1), origin)


def _orientations_with_axis(z, rolls=12):
    z = _unit(z)
    ref = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x0 = _unit(np.cross(ref, z))
    out = []
    for k in range(rolls):
        x = axis_angle(z, 2 * np.pi * k / rolls) @ x0
        out.append(np.stack([x, np.cross(z, x), z], axis=1))
    return out


def presentation_candidates(palm, finger_dir, length, handle_frac, rel, tilts=(0.0, 12.0, -12.0),
                            yaws=(0.0, 12.0, -12.0, 24.0, -24.0), rolls=12):
    f = np.asarray(finger_dir, float).copy()
    f[2] = 0.0
    f = _unit(f)
    out = []
    for yw in yaws:
        fy = axis_angle([0.0, 0.0, 1.0], np.radians(yw)) @ f
        side = _unit(np.cross([0.0, 0.0, 1.0], fy))
        for t in tilts:
            h = axis_angle(side, np.radians(t)) @ -fy
            origin = np.asarray(palm, float) - h * handle_frac * length
            for R in _orientations_with_axis(h, rolls):
                out.append(make_T(R, origin) @ np.linalg.inv(rel))
    return out


def placement_candidates(center, rel, length, clearance=0.015, yaws=12, rolls=8, tilts=(0.0, 25.0, 45.0)):
    out = []
    for t in tilts:
        for k in range(yaws):
            ang = 2 * np.pi * k / yaws
            u = np.array([np.cos(ang) * np.cos(np.radians(t)), np.sin(ang) * np.cos(np.radians(t)), -np.sin(np.radians(t))])
            for R in _orientations_with_axis(u, rolls):
                T = make_T(R, np.zeros(3))
                origin = np.asarray(center, float) - R[:, 2] * length / 2
                low = min(0.0, (R[:, 2] * length)[2])
                origin[2] += -low - (origin[2] - center[2]) * 0 + clearance + max(0.0, -(R[:, 2] * length / 2)[2])
                T[:3, 3] = origin
                out.append(T @ np.linalg.inv(rel))
    return out
