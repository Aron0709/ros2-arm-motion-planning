"""Human in the workspace: SSM layer, human model, predictor and short episodes."""

import numpy as np
import pytest

from arm_planner.hri import (
    HUMAN_MAX_ACCEL,
    HUMAN_MIN_RANGE,
    HUMAN_RADIUS,
    MODES,
    SCENARIOS,
    TASK_A,
    TASK_B,
    HRIConfig,
    HRISimulation,
    HRIWorld,
    HumanPath,
    HumanTracker,
    SSMParams,
    clamp_range,
    make_scenario,
    run_episode,
)


@pytest.fixture(scope="module")
def world() -> HRIWorld:
    return HRIWorld(n_pred=11)


def test_protective_distance_formula() -> None:
    p = SSMParams(t_reaction=0.1, t_stop=0.3, intrusion=0.1, uncertainty=0.1)
    # S_p = v_h (T_r + T_s) + v_r T_r + v_r T_s / 2 + C + Z
    assert p.protective_distance(1.6, 1.0) == pytest.approx(1.6 * 0.4 + 0.1 + 0.15 + 0.2)
    assert p.protective_distance(-1.0, -1.0) == pytest.approx(0.2)  # receding: clipped


@pytest.mark.parametrize("d", [0.1, 0.3, 0.6, 1.5])
def test_max_scale_is_tight(d: float) -> None:
    p = SSMParams()
    s = p.max_scale(d, 0.5, 2.0)
    assert 0.0 <= s <= 1.0
    if d < p.static_distance(0.5):
        assert s == 0.0
    elif s < 1.0:
        assert p.protective_distance(0.5, s * 2.0) == pytest.approx(d)


@pytest.mark.parametrize("kind", SCENARIOS)
def test_scenarios_bounded_and_deterministic(kind: str) -> None:
    for seed in range(5):
        h = make_scenario(kind, seed)
        acc = np.linalg.norm(np.diff(h.vxy, axis=0), axis=1) / np.diff(h.times)
        assert acc.max() <= HUMAN_MAX_ACCEL + 1e-6
        r = np.linalg.norm(h.xy, axis=1)
        assert r.min() >= HUMAN_MIN_RANGE - 0.03  # smoothing may cut corners slightly
        assert np.allclose(h.xy, make_scenario(kind, seed).xy)
    with pytest.raises(ValueError):
        make_scenario("teleport", 0)


def test_human_path_interpolation() -> None:
    h = HumanPath.from_waypoints(
        np.array([0.0, 1.0, 3.0], dtype=np.float64),
        np.array([[0.0, 0.0], [0.0, 0.0], [2.0, 0.0]], dtype=np.float64),
    )
    assert h.position(0.0)[0] == pytest.approx(0.0, abs=1e-9)
    assert h.position(h.duration)[0] == pytest.approx(2.0, abs=1e-6)  # no displacement lost
    assert h.velocity(2.0)[0] == pytest.approx(1.0, abs=1e-6)


def test_tracker_constant_velocity_and_braking() -> None:
    tr = HumanTracker(predictor="cv")
    for k in range(10):
        tr.update(np.array([0.1 * k, 0.0, 0.9], dtype=np.float64), 0.1 * k)
    pred = tr.predict(1.0, 0.5)
    assert np.allclose(pred[:, 0], [0.9, 1.4, 1.9])
    # braking: speed drops by 1 m/s per second -> predicted to stop, not walk on
    br = HumanTracker(predictor="cv_brake")
    x, v = 0.0, 1.5
    for k in range(20):
        br.update(np.array([x, 0.0, 0.9], dtype=np.float64), 0.02 * k)
        x += v * 0.02
        v -= 2.0 * 0.02
    p_far, v_far = br.state_at(5.0)
    assert np.linalg.norm(v_far) == pytest.approx(0.0)
    assert p_far[0] - br.position[0] < 0.5  # v^2 / 2a ~= 0.3 m
    # a standing human (sway below the deadband) is predicted to stay
    st = HumanTracker()
    st.update(np.zeros(3, dtype=np.float64), 0.0)
    st.update(np.array([0.002, 0.0, 0.0], dtype=np.float64), 0.02)
    assert np.allclose(st.predict(1.0, 0.5), st.position)


def test_clamp_range() -> None:
    pts = np.array([[0.3, 0.4, 0.9], [2.0, 0.0, 0.9]], dtype=np.float64)
    out = clamp_range(pts, 1.0)
    assert np.linalg.norm(out[0, :2]) == pytest.approx(1.0)
    assert np.allclose(out[1], pts[1])


def test_separation_and_occupancy(world: HRIWorld) -> None:
    ee = world.checker.ee_position(TASK_A)
    world.set_human(np.array([ee[0], ee[1], 0.9], dtype=np.float64) * [3.0, 3.0, 1.0])
    far = world.separation(TASK_A)
    assert far > 0.5
    world.set_human(np.array([ee[0], ee[1], 0.9], dtype=np.float64))
    assert world.separation(TASK_A) < 0.0  # the capsule swallows the flange
    world.set_human(None)
    # predicted occupancy collides with the planner, the true human never does
    assert world.occupancy_free(TASK_A)
    world.set_occupancy(np.array([[ee[0], ee[1], 0.9]], dtype=np.float64), 0.0)
    assert not world.occupancy_free(TASK_A)
    assert world.occupancy_free(TASK_B)
    world.set_occupancy(np.array([[ee[0] * 1.6, ee[1] * 1.6, 0.9]], dtype=np.float64), 0.0)
    free_without_margin = world.occupancy_free(TASK_A)
    world.set_occupancy(np.array([[ee[0] * 1.6, ee[1] * 1.6, 0.9]], dtype=np.float64), 0.5)
    assert free_without_margin and not world.occupancy_free(TASK_A)  # margin = inflation
    world.clear_occupancy()
    assert world.occupancy_free(TASK_A)


def test_ssm_scale(world: HRIWorld) -> None:
    qd = (TASK_B - TASK_A).astype(np.float64)
    still = np.zeros(3, dtype=np.float64)
    world.set_human(np.array([-3.0, 0.0, 0.9], dtype=np.float64))
    s, sep, margin = world.ssm_scale(TASK_A, qd, still)
    assert s == 1.0 and sep > 2.0 and margin > 0.0
    ee = world.checker.ee_position(TASK_A)
    close = ee * (np.linalg.norm(ee[:2]) + HUMAN_RADIUS + 0.1) / np.linalg.norm(ee[:2])
    world.set_human(np.array([close[0], close[1], 0.9], dtype=np.float64))
    s, sep, _ = world.ssm_scale(TASK_A, qd, still)
    assert sep < world.ssm.static_distance(0.0) and s == 0.0  # protective stop
    # at the returned scale every geom keeps d >= S_p
    world.set_human(np.array([close[0] * 1.5, close[1] * 1.5, 0.9], dtype=np.float64))
    s, _, margin = world.ssm_scale(TASK_A, qd, np.array([0.5, 0.0, 0.0], dtype=np.float64))
    assert 0.0 <= s <= 1.0 and margin >= -1e-9
    world.set_human(None)


@pytest.mark.parametrize("mode", MODES)
def test_short_episode_is_safe(world: HRIWorld, mode: str) -> None:
    sim = HRISimulation(HRIConfig(mode=mode, cycles=1, max_time=30.0), world)
    res = sim.run(make_scenario("approach", 0), seed=0)
    assert res.success
    assert res.violations == 0
    assert res.min_ssm_margin >= -1e-9
    assert res.cycle_time > 2 * 1.5  # two legs of >= 1.5 s each
    if mode == "ssm":
        assert res.n_replans == 0


def test_run_episode_records_log() -> None:
    res = run_episode("predictive", "crossing", 1, record=True, cycles=1, max_time=30.0)
    n = len(res.log["t"])
    assert n > 10 and res.log["q"].shape == (n, 6) and res.log["human"].shape == (n, 3)
    with pytest.raises(ValueError):
        HRISimulation(HRIConfig(mode="teleop"))


def test_world_with_scene_obstacles() -> None:
    from arm_planner import random_scene

    scene = random_scene(3)
    w = HRIWorld(n_pred=3, scene=scene)
    assert w.occupancy_free(scene.start) and w.occupancy_free(scene.goal)
    assert not w.checker.edge_free(scene.start, scene.goal)  # the shelf is in the way
    assert len(w.robot_geoms) == 9  # obstacles and human capsules are not robot geoms


def test_controller_ignores_stale_human(world: HRIWorld) -> None:
    from arm_planner.hri import IDLE, HRIController

    ctl = HRIController(HRIConfig(mode="ssm"), world, TASK_A)
    assert ctl.step(0.0) == IDLE
    ee = world.checker.ee_position(TASK_A)
    ctl.observe_human(np.array([ee[0], ee[1], 0.9], dtype=np.float64), 0.0)
    assert ctl.plan_and_start(TASK_B, 0.0) is not None
    ctl.step(0.02)
    assert ctl.scale == 0.0  # human at the flange: protective stop
    ctl.step(5.0)  # no measurement for 5 s: the human has left the sensed area
    assert ctl.scale > 0.0
    world.set_human(None)
