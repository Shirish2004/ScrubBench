import numpy as np

from scrubbench.embodiments.piper import HOME, PiperKinematics, finger_targets
from scrubbench.utils.se3 import make_T, rot_log


def test_fk_matches_isaac_reference():
    kin = PiperKinematics()
    _, T6 = kin.chain([0.3002, 0.8033, -0.7873, 0.2006, 0.3021, 0.4005])
    assert np.allclose(T6[:3, 3], [0.1597, 0.0551, 0.3724], atol=1e-3)


def test_jacobian_matches_finite_difference():
    kin = PiperKinematics()
    q = HOME + 0.1
    J = kin.jacobian(q)
    eps = 1e-6
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        dp = (kin.fk(q + dq)[:3, 3] - kin.fk(q - dq)[:3, 3]) / (2 * eps)
        assert np.allclose(J[:3, i], dp, atol=1e-5)


def test_ik_round_trip():
    kin = PiperKinematics()
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(20):
        q_true = rng.uniform(kin.lower * 0.6, kin.upper * 0.6)
        q_true[1] = rng.uniform(0.4, 1.6)
        q_true[2] = rng.uniform(-1.8, -0.4)
        T = kin.fk(q_true)
        q, ok = kin.ik(T, HOME)
        if ok:
            hits += 1
            Tq = kin.fk(q)
            assert np.linalg.norm(Tq[:3, 3] - T[:3, 3]) < 2e-3
            assert np.linalg.norm(rot_log(Tq[:3, :3].T @ T[:3, :3])) < 2e-2
    assert hits >= 14


def test_finger_targets_follow_urdf_signs():
    assert np.allclose(finger_targets(1.0), [0.035, -0.035])
    assert np.allclose(finger_targets(-1), [0, 0])


def test_joint_limits_come_from_urdf():
    kin = PiperKinematics()
    assert np.isclose(kin.upper[0], 2.168) and np.isclose(kin.lower[0], -2.618)
