import numpy as np
import pytest

from arm_planner import CollisionChecker, PlanningPipeline, random_scene
from arm_planner.pipeline import densify, min_clearance
from arm_planner.planners.base import path_length


@pytest.fixture(scope="module")
def scene():
    return random_scene(3)


def test_scene_is_deterministic_and_nontrivial(scene) -> None:
    again = random_scene(3)
    assert np.allclose(scene.start, again.start) and np.allclose(scene.goal, again.goal)
    c = CollisionChecker(scene)
    assert c.is_free(scene.start) and c.is_free(scene.goal)
    assert not c.edge_free(scene.start, scene.goal)


def test_scene_json_roundtrip(scene) -> None:
    from arm_planner import Scene

    s2 = Scene.from_dict(scene.to_dict())
    assert s2.obstacles == scene.obstacles
    assert np.allclose(s2.goal, scene.goal)


@pytest.mark.parametrize("planner", ["rrt_connect", "rrt_star"])
def test_planner_finds_valid_path(scene, planner) -> None:
    pp = PlanningPipeline(
        scene,
        planner=planner,
        seed=0,
        planner_kwargs={"refine_iterations": 200} if planner == "rrt_star" else {},
    )
    res = pp.plan(scene.start, scene.goal, timeout=20.0)
    assert res.success, res.message
    for path in (res.raw.path, res.smoothed_path):
        assert np.allclose(path[0], scene.start) and np.allclose(path[-1], scene.goal)
        # independent re-check at 4x finer resolution than planning, without the
        # safety margin: the 1 cm margin must absorb the discretization error
        fine = CollisionChecker(scene, resolution=0.005, obstacle_margin=0.0)
        for a, b in zip(path[:-1], path[1:]):
            assert fine.edge_free(a, b)
        assert all(pp.arm.within_limits(q) for q in densify(path, 0.05))
    # smoothing never lengthens the path
    assert path_length(res.smoothed_path) <= path_length(res.raw.path) + 1e-9
    assert min_clearance(pp.checker, res.smoothed_path, max_step=0.02) > 0.005


def test_start_in_collision_is_reported() -> None:
    scene = random_scene(1)
    pp = PlanningPipeline(scene)
    bad = scene.goal.copy()
    bad[1], bad[2] = 0.0, 2.5  # forearm into the floor
    res = pp.plan(bad, scene.goal, timeout=1.0)
    assert not res.success and "start" in res.message


def test_unknown_planner_rejected() -> None:
    with pytest.raises(ValueError):
        PlanningPipeline(None, planner="nope")
