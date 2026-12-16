import numpy as np
import pytest

from scrubbench.embodiments import spec
from scrubbench.embodiments.kinematics import SerialChain
from scrubbench.utils.se3 import make_T, rpy_to_mat

OLD_PIPER = [((0, 0, 0.123), (0, 0, 0)), ((0, 0, 0), (1.5708, -0.1359, -3.1416)), ((0.28503, 0, 0), (0, 0, -1.7939)),
             ((-0.021984, -0.25075, 0), (1.5708, 0, 0)), ((0, 0, 0), (-1.5708, 0, 0)),
             ((8.8259e-05, -0.091, 0), (1.5708, 0, 0))]


def _old_fk(q):
    T = np.eye(4)
    for (xyz, rpy), qi in zip(OLD_PIPER, q):
        T = T @ make_T(rpy_to_mat(*rpy), xyz)
        c, s = np.cos(qi), np.sin(qi)
        R = np.eye(4)
        R[:2, :2] = [[c, -s], [s, c]]
        T = T @ R
    return T @ make_T(p=[0, 0, 0.12])


def test_urdf_chain_matches_hand_written_piper():
    kin = spec.load("piper").kinematics()
    for q in np.random.default_rng(0).uniform(-1, 1, (30, 6)):
        assert np.allclose(kin.fk(q), _old_fk(q), atol=1e-9)


def test_link_paths_follow_importer_nesting():
    s = spec.load("piper")
    assert s.link_path("link6") == "Geometry/dummy_link/base_link/link1/link2/link3/link4/link5/link6"
    assert s.link_path("link8").endswith("link6/gripper_base/link8")


def test_opening_round_trip():
    s = spec.load("piper")
    for o in (0.0, 0.3, 1.0):
        assert np.isclose(s.opening_from(s.finger_targets(o)), o)


def test_every_shipped_config_loads():
    for n in spec.names():
        s = spec.load(n) if n == "piper" else spec._load_file(spec.CONFIGS / f"{n}.yaml")
        errors, _ = s.check()
        assert not errors, (n, errors)


def test_non_z_axis_jacobian():
    from scrubbench.embodiments.kinematics import Joint

    joints = [Joint("a", (0, 0, 0.1), (0, 0, 0), (-3, 3), axis=(0, 0, 1)),
              Joint("b", (0, 0, 0.2), (0, 0, 0), (-3, 3), axis=(0, 1, 0)),
              Joint("c", (0.2, 0, 0), (0, 0, 0), (-3, 3), axis=(1, 0, 0))]
    kin = SerialChain(joints, tcp=[0.1, 0, 0])
    q = np.array([0.3, -0.4, 0.5])
    J = kin.jacobian(q)
    for i in range(3):
        dq = np.zeros(3)
        dq[i] = 1e-6
        assert np.allclose(J[:3, i], (kin.fk(q + dq)[:3, 3] - kin.fk(q - dq)[:3, 3]) / 2e-6, atol=1e-5)


def test_bad_spec_reports_errors():
    s = spec.EmbodimentSpec(name="x", kind="arm", asset="robots/none.usda", arm={"joints": ["j1"], "home": []})
    errors, todo = s.check()
    assert any("home" in e for e in errors)
    assert any("convert" in t for t in todo)
    with pytest.raises(KeyError):
        spec.load("no_such_robot")
