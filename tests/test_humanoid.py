import math

import numpy as np

from scrubbench.embodiments import spec
from scrubbench.embodiments.humanoid import KinematicBase


def _base():
    g1 = spec.load("g1")
    names = ["left_hip_pitch_joint", "right_hip_pitch_joint", "left_knee_joint", "right_knee_joint",
             "left_shoulder_pitch_joint", "right_shoulder_pitch_joint", "left_elbow_joint", "right_elbow_joint"]
    return KinematicBase(g1, names, 0.0, 0.0, 0.0, hz=20)


def test_walks_to_goal_and_heading():
    b = _base()
    b.go_to(1.0, 1.0, math.pi)
    for _ in range(600):
        b.step()
        if b.arrived():
            break
    assert b.arrived()
    assert math.hypot(b.x - 1.0, b.y - 1.0) < 0.05
    assert abs((b.yaw - math.pi + math.pi) % (2 * math.pi) - math.pi) < 0.06


def test_speed_limits():
    b = _base()
    b.go_to(5.0, 0.0)
    for _ in range(200):
        b.step()
        assert b.v <= b.vmax + 1e-9 and abs(b.w) <= b.wmax + 1e-9


def test_gait_moves_legs_and_pose_blend():
    b = _base()
    still = b.targets().copy()
    b.go_to(2.0, 0.0)
    qs = []
    for _ in range(40):
        b.step()
        qs.append(b.targets())
    assert np.ptp(np.array(qs)[:, 0]) > 0.1          # hip swings
    b.set_pose("carry", 1.0)
    for _ in range(25):
        b.step()
    assert b.settled()
    assert np.isfinite(still).all()
