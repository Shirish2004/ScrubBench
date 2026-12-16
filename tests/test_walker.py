import numpy as np
import pytest

from scrubbench.humans.walker import BODY_R, Walker


@pytest.mark.parametrize("obst", [[(2.0, 0.05, 0.10)], [(2.0, 0.3, 0.10)], [(2.0, -0.2, 0.10)],
                                  [(2.0, 0.0, 0.1), (2.15, 0.1, 0.06), (2.3, 0.2, 0.06)]])
def test_walker_steps_round_the_robot(obst):
    w = Walker("n", [[0, 0], [4, 0]], loop=False)
    gap = np.inf
    for _ in range(1500):
        x, y, _ = w.step(0.05, obst)
        gap = min(gap, min(np.hypot(x - a, y - b) - r - BODY_R for a, b, r in obst))
        if w.done:
            break
    assert w.done and gap > 0.2


def test_walker_pauses_and_loops():
    w = Walker("n", [[0, 0], [1, 0]], pauses={1: 1.0}, loop=True)
    seen = []
    for _ in range(300):
        w.step(0.05)
        seen.append(w.pose()[0])
    assert max(seen) > 0.9 and seen[-1] < max(seen) - 0.05 and not w.done   # went there, paused, came back
