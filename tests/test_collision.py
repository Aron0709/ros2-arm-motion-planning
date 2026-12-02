import numpy as np

from arm_planner import Box, CollisionChecker, Scene
from arm_planner.collision import _bisection_order
from arm_planner.model import HOME


def test_home_is_free_in_empty_scene() -> None:
    assert CollisionChecker().is_free(HOME)


def test_box_around_end_effector_collides() -> None:
    ee = CollisionChecker().ee_position(HOME)
    scene = Scene([Box(tuple(ee), (0.05, 0.05, 0.05))])
    checker = CollisionChecker(scene)
    assert not checker.is_free(HOME)
    assert checker.clearance(HOME) < 0


def test_margin_is_enforced() -> None:
    """A box 5 mm from the robot is a collision with a 1 cm margin, not with 1 mm."""
    base = CollisionChecker()
    ee = base.ee_position(HOME)
    probe = Scene([Box((ee[0], ee[1], ee[2] + 0.5), (0.05, 0.05, 0.05))])
    gap = CollisionChecker(probe).clearance(HOME)
    z = ee[2] + 0.5 - (gap - 0.005)  # move box so clearance becomes 5 mm
    scene = Scene([Box((ee[0], ee[1], z), (0.05, 0.05, 0.05))])
    assert abs(CollisionChecker(scene).clearance(HOME) - 0.005) < 1e-6
    assert not CollisionChecker(scene, obstacle_margin=0.01).is_free(HOME)
    assert CollisionChecker(scene, obstacle_margin=0.001).is_free(HOME)


def test_floor_and_limits() -> None:
    c = CollisionChecker()
    q = HOME.copy()
    q[1] = 0.0  # upper arm horizontal
    q[2] = 2.5  # forearm folded down into the floor
    assert not c.is_free(q)
    q_out = HOME.copy()
    q_out[1] = 0.5  # beyond the planning limit (upper=0)
    assert not c.is_free(q_out)


def test_bisection_order_is_permutation() -> None:
    for n in [1, 2, 3, 7, 16, 33]:
        order = _bisection_order(n)
        assert order[0] == n
        assert sorted(order) == list(range(1, n + 1))


def test_edge_check_detects_obstacle_between_free_endpoints() -> None:
    a = HOME.copy()
    b = HOME.copy()
    b[0] += np.pi  # swing the arm half a turn
    mid = HOME.copy()
    mid[0] += np.pi / 2
    ee_mid = CollisionChecker().ee_position(mid)
    scene = Scene([Box(tuple(ee_mid), (0.08, 0.08, 0.08))])
    c = CollisionChecker(scene)
    assert c.is_free(a) and c.is_free(b)
    assert not c.edge_free(a, b)
