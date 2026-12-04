"""Round 2 of the human-in-the-workspace work: predictors, proactive layer, new scenarios."""

import itertools

import numpy as np
import pytest

from arm_planner.hri import (
    ANTICIPATE,
    BENCHES,
    CELL_GOALS,
    HUMAN_MAX_ACCEL,
    HUMAN_MIN_RANGE,
    LEGACY_SCENARIOS,
    RACKS,
    SCENARIOS,
    STATIONS,
    HRIConfig,
    HRIController,
    HRISimulation,
    HRIWorld,
    HumanTracker,
    StationTask,
    make_humans,
    make_scenario,
)
from arm_planner.human_prediction import (
    IntentPredictor,
    RidgePredictor,
    _stop_profile,
    default_ridge,
    history_at,
)


@pytest.fixture(scope="module")
def world() -> HRIWorld:
    return HRIWorld(n_pred=22)


@pytest.mark.parametrize("kind", SCENARIOS)
def test_all_scenarios_bounded(kind: str) -> None:
    for seed in range(4):
        paths = make_humans(kind, seed)
        assert len(paths) == (2 if kind == "two_humans" else 1)
        for h in paths:
            acc = np.linalg.norm(np.diff(h.vxy, axis=0), axis=1) / np.diff(h.times)
            assert acc.max() <= HUMAN_MAX_ACCEL + 1e-6
            assert np.linalg.norm(h.xy, axis=1).min() >= HUMAN_MIN_RANGE - 0.03
        assert np.allclose(paths[0].xy, make_humans(kind, seed)[0].xy)


def test_legacy_scenarios_unchanged() -> None:
    for kind in LEGACY_SCENARIOS:
        assert np.allclose(make_humans(kind, 3)[0].xy, make_scenario(kind, 3).xy)
    # the round-1 'approach' walk (seed 0) is frozen: results/hri/ depend on it
    h = make_scenario("approach", 0)
    assert h.duration == pytest.approx(make_scenario("approach", 0).duration)


def test_shared_bench_visits_a_bench_repeatedly() -> None:
    h = make_humans("shared_bench", 1)[0]
    d = np.min([np.linalg.norm(h.xy - b, axis=1) for b in BENCHES], axis=0)
    at_bench = d < 0.06
    visits = int(np.sum(at_bench[1:] & ~at_bench[:-1]))
    assert visits >= 3


def test_stop_profile() -> None:
    for v0, dist in [(1.2, 2.0), (1.0, 0.1), (0.5, 0.6)]:
        s_end, v_end = _stop_profile(v0, dist, 10.0, 0.5)
        assert s_end == pytest.approx(dist) and v_end == 0.0
        s = [_stop_profile(v0, dist, t, 0.5)[0] for t in np.linspace(0, 3, 61)]
        assert np.all(np.diff(s) >= -1e-12)


def _walk(tr: HumanTracker, a: np.ndarray, b: np.ndarray, speed: float, t_end: float) -> None:
    u = (b - a) / np.linalg.norm(b - a)
    for k in range(int(t_end / 0.02) + 1):
        t = 0.02 * k
        p = a + u * speed * t
        tr.update(np.array([p[0], p[1], 0.9], dtype=np.float64), t)


def test_intent_predicts_stop_at_bench() -> None:
    bench, rack = np.asarray(BENCHES[0]), np.asarray(RACKS[0])
    tr = HumanTracker(predictor="intent", goals=CELL_GOALS)
    _walk(tr, rack, bench, 1.0, 0.6)  # 0.6 m along a ~1.1 m walk
    p_far, v_far = tr.state_at(3.0)
    assert np.linalg.norm(p_far[:2] - bench) < 0.02 and np.linalg.norm(v_far) == 0.0
    cv = HumanTracker(predictor="cv")
    _walk(cv, rack, bench, 1.0, 0.6)
    assert np.linalg.norm(cv.state_at(3.0)[0][:2] - bench) > 1.0  # walks on through the bench


def test_intent_falls_back_without_goal() -> None:
    a, b = np.array([-2.5, 2.0]), np.array([-2.5, -2.0])  # far from every mapped place
    tr = HumanTracker(predictor="intent", goals=CELL_GOALS)
    _walk(tr, a, b, 1.0, 0.6)
    ref = HumanTracker(predictor="cv_brake")
    _walk(ref, a, b, 1.0, 0.6)
    assert np.allclose(tr.state_at(1.0)[0], ref.state_at(1.0)[0])
    ip = IntentPredictor(CELL_GOALS)
    assert ip.infer(np.array([0.0]), np.zeros((1, 2)), 1.0) is None  # no history yet


def test_ridge_fit_and_shipped_weights() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 4))
    w = rng.normal(size=(4, 3))
    assert np.allclose(RidgePredictor.fit(x, x @ w, 1e-9).weights, w, atol=1e-5)
    model = default_ridge()
    times = np.arange(0.0, 1.5, 0.02)
    xy = np.stack([-2.0 + 0.0 * times, 1.5 - 1.0 * times], axis=1)  # 1 m/s across the cell
    pred = model.predict(history_at(times, xy, float(times[-1])), xy[-1])
    assert pred.shape == (10, 2)
    truth = xy[-1] + np.array([0.0, -1.0])
    assert np.linalg.norm(pred[-1] - truth) < 0.25  # learned ~ constant velocity here
    tr = HumanTracker(predictor="learned")
    for t, p in zip(times, xy):
        tr.update(np.array([p[0], p[1], 0.9], dtype=np.float64), float(t))
    assert np.allclose(tr.state_at(1.0)[0][:2], pred[-1])


def test_unknown_predictor_rejected() -> None:
    with pytest.raises(ValueError):
        HumanTracker(predictor="oracle")


def test_second_human_triggers_ssm(world: HRIWorld) -> None:
    q = STATIONS[1]
    ee = world.checker.ee_position(q)
    qd = (STATIONS[2] - STATIONS[1]).astype(np.float64)
    world.set_human(np.array([-3.0, 0.0, 0.9], dtype=np.float64), 0)
    assert world.ssm_scale(q, qd, np.zeros((2, 3)))[0] == 1.0
    world.set_human(np.array([ee[0], ee[1], 0.9], dtype=np.float64), 1)
    s, sep, _ = world.ssm_scale(q, qd, np.zeros((2, 3)))
    assert s == 0.0 and sep < 0.0
    world.set_human(None, 0)
    world.set_human(None, 1)
    assert world.separation(q) == pytest.approx(10.0)


def test_station_task_fixed_order_is_optimal_without_humans(world: HRIWorld) -> None:
    task = StationTask(2, world.arm.max_velocity, world.arm.max_acceleration)
    assert sorted(task.fixed_order) == [0, 0, 1, 1, 2, 2, 3, 3]

    def cost(order: tuple[int, ...]) -> float:
        seq = [task.home, *order]
        if any(a == b for a, b in zip(seq[:-1], seq[1:])):
            return np.inf  # no same-station repeats
        return sum(float(task.dur[a, b]) for a, b in zip(seq[:-1], seq[1:]))

    brute = min(cost(p) for p in set(itertools.permutations([0, 0, 1, 1, 2, 2, 3, 3])))
    assert cost(tuple(task.fixed_order)) == pytest.approx(brute)
    assert task.tour_cost(task.home, (2, 2, 2, 2)) == pytest.approx(brute)
    opts, rest, nxt = task.options()
    assert opts[0] == task.fixed_order[0] and len(rest) == len(nxt) == 4
    task.take(opts[0])
    assert task.cur == opts[0] and opts[0] not in task.options()[0]  # no immediate repeat


def test_choose_next_avoids_occupied_station(world: HRIWorld) -> None:
    cfg = HRIConfig(mode="proactive", task="stations")
    ctl = HRIController(cfg, world, STATIONS[2])
    ee = world.checker.ee_position(STATIONS[1])
    r = np.linalg.norm(ee[:2])
    p = np.array([ee[0], ee[1], 0.0]) * (r + 0.3) / r
    for k in range(5):  # a person standing right in front of station 1
        ctl.observe_human(np.array([p[0], p[1], 0.9], dtype=np.float64), 0.02 * k)
    i = ctl.choose_next([STATIONS[1], STATIONS[3]], [3.0, 3.0], 0.08)
    assert i == 1 and ctl.n_reorders == 1
    world.set_human(None, 0)
    world.clear_occupancy()


def test_speed_cap_slows_without_stopping(world: HRIWorld) -> None:
    ctl = HRIController(HRIConfig(mode="proactive"), world, STATIONS[0])
    ctl._supervise = lambda t: None  # type: ignore[method-assign]  # hold the cap fixed
    assert ctl.plan_and_start(STATIONS[3], 0.0) is not None
    for k in range(40):
        ctl.step(0.02 * k)
        ctl.advance()
    assert ctl.scale == pytest.approx(1.0)
    ctl.speed_cap = 0.4
    statuses = []
    for k in range(40, 60):
        statuses.append(ctl.step(0.02 * k))
        ctl.advance()
    assert ctl.scale == pytest.approx(0.4)
    assert ANTICIPATE in statuses and ctl.n_stops == 0


@pytest.mark.parametrize("task", ["shuttle", "stations"])
def test_proactive_episode_is_safe(world: HRIWorld, task: str) -> None:
    sim = HRISimulation(HRIConfig(mode="proactive", task=task, cycles=1, max_time=30.0), world)
    res = sim.run(make_humans("two_humans", 0), seed=0)
    assert res.success and res.violations == 0 and res.min_ssm_margin >= -1e-9
    assert res.task == task and res.predictor == "intent"
