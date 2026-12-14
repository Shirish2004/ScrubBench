import numpy as np

from scrubbench.oracles import grasps
from scrubbench.utils.se3 import angle_between, make_T


def test_side_grasp_is_perpendicular_and_horizontal():
    inst = make_T(np.eye(3), [0.4, 0.0, 0.0])
    for G in grasps.side_grasp(inst, 0.08, [0, 0, 0], pitch_deg=0):
        assert abs(G[2, 2]) < 1e-9
        assert abs(G[:3, 2] @ inst[:3, 2]) < 1e-9
        assert abs(abs(G[:3, 1] @ inst[:3, 1]) - 1) < 1e-9
        assert np.allclose(G[:3, 3], [0.4, 0, 0.08])


def test_presentation_puts_handle_on_palm_tip_distal():
    inst = make_T(np.eye(3), [0.4, 0.0, 0.0])
    G = grasps.side_grasp(inst, 0.08, [0, 0, 0], pitch_deg=0)[0]
    rel = np.linalg.inv(G) @ inst
    palm, f = np.array([0.0, -0.35, 0.3]), np.array([-1.0, 0, 0])
    for T in grasps.presentation_candidates(palm, f, 0.19, 0.86, rel, yaws=(0.0,), tilts=(0.0,), rolls=4):
        I = T @ rel
        handle = (I @ np.array([0, 0, 0.86 * 0.19, 1]))[:3]
        assert np.allclose(handle, palm, atol=1e-9)
        assert angle_between(-I[:3, 2], f) < 1e-3


def test_placement_candidates_keep_instrument_above_surface():
    inst = make_T(np.eye(3), [0.4, 0.0, 0.0])
    G = grasps.side_grasp(inst, 0.08, [0, 0, 0], pitch_deg=0)[0]
    rel = np.linalg.inv(G) @ inst
    centre = np.array([0.3, 0.2, 0.1])
    for T in grasps.placement_candidates(centre, rel, 0.19, clearance=0.015)[::7]:
        I = T @ rel
        ends = [(I @ np.array([0, 0, z, 1]))[2] for z in (0.0, 0.19)]
        assert min(ends) >= centre[2] + 0.014
