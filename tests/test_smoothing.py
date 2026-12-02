import numpy as np

from arm_planner import CollisionChecker, shortcut_smooth
from arm_planner.model import HOME
from arm_planner.planners.base import path_length


def test_shortcut_straightens_detour_in_free_space() -> None:
    c = CollisionChecker()
    a, b = HOME.copy(), HOME.copy()
    b[0] += 1.0
    detour = [
        a,
        a + np.array([0.5, -0.4, 0.3, 0, 0, 0]),
        a + np.array([0.7, 0.3, -0.2, 0, 0, 0]),
        b,
    ]
    out = shortcut_smooth(detour, c, iterations=50, seed=0)
    assert len(out) == 2
    assert np.isclose(path_length(out), 1.0)
