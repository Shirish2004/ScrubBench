import numpy as np

from scrubbench.humans.receiver import HOLDING, ReceiverConfig, SurgeonReceiver
from scrubbench.utils.se3 import make_T


def _inst_at(palm, f, length):
    z = -f
    x = np.array([0.0, 0.0, 1.0])
    R = np.stack([x, np.cross(z, x), z], axis=1)
    return make_T(R, palm - z * 0.86 * length)


def test_receiver_closes_after_dwell_and_holds():
    f = np.array([-1.0, 0, 0])
    r = SurgeonReceiver(base_T=make_T(p=[0, 0, 1.0]), finger_dir=f, cfg=ReceiverConfig(dwell_steps=3, close_steps=4))
    T = _inst_at(np.array([0, 0, 1.0]), f, 0.19)
    for _ in range(3):
        r.step({"scissors": T}, {"scissors": 0.19}, robot_holding="scissors")
    assert r.state == "closing"
    for _ in range(4):
        r.step({"scissors": T}, {"scissors": 0.19}, robot_holding="scissors")
    assert r.state == HOLDING and r.is_closed
    name, held = r.held_pose()
    assert name == "scissors" and np.allclose(held, T)


def test_receiver_ignores_out_of_zone_and_wrong_orientation():
    f = np.array([-1.0, 0, 0])
    r = SurgeonReceiver(base_T=make_T(p=[0, 0, 1.0]), finger_dir=f, cfg=ReceiverConfig(dwell_steps=2))
    far = _inst_at(np.array([0.1, 0, 1.0]), f, 0.19)
    flipped = _inst_at(np.array([0, 0, 1.0]), -f, 0.19)
    for _ in range(5):
        r.step({"a": far}, {"a": 0.19}, robot_holding="a")
        r.step({"a": flipped}, {"a": 0.19}, robot_holding="a")
    assert r.state == "await"


def test_receiver_requires_robot_to_hold():
    f = np.array([-1.0, 0, 0])
    r = SurgeonReceiver(base_T=make_T(p=[0, 0, 1.0]), finger_dir=f, cfg=ReceiverConfig(dwell_steps=2))
    T = _inst_at(np.array([0, 0, 1.0]), f, 0.19)
    for _ in range(5):
        r.step({"a": T}, {"a": 0.19}, robot_holding="")
    assert r.state == "await"
