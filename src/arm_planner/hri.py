"""People walking into the workspace: SSM stop-and-go vs prediction-aware control.

Three controllers execute the same task (the arm shuttles between two task
poses, or works through four stations) while simulated people (vertical
capsules driven as MuJoCo mocap bodies) walk through the cell along scripted
paths:

* ``"ssm"`` - the baseline. The arm follows its nominal (human-agnostic)
  trajectory and a speed & separation monitoring (SSM) layer after ISO/TS 15066
  scales its speed along the path, down to a protective stop.
* ``"predictive"`` - the same SSM layer stays in place as the safety layer, but
  the planner predicts the human (constant velocity over a short horizon),
  checks the remaining trajectory against the predicted occupancy and replans
  around it before the SSM layer has to intervene.
* ``"proactive"`` - round 2: the same SSM layer, an intention-aware (goal-directed)
  predictor, anticipatory speed scaling, replanning gated by a second motion
  model, and dynamic task order for the free-order ``stations`` task.

The SSM layer is identical in all modes, so the comparison isolates what
prediction buys: cycle time and protective stops, with the separation limit
enforced (and independently re-checked against ground truth) in all.

Protective separation distance (ISO/TS 15066 Sec. 5.5.4, constant speeds)::

    S_p = v_h (T_r + T_s) + v_r T_r + v_r T_s / 2 + C + Z

``v_h`` is the human's speed towards the robot, ``v_r`` the robot's speed
towards the human (both directed along the line between the closest points,
clipped at zero), ``T_r``/``T_s`` the reaction and stopping times, ``v_r T_s/2``
the braking distance under constant deceleration, and ``C + Z`` the intrusion
distance plus sensing/positioning uncertainty. The check runs for every robot
collision geom against the human capsule. If any geom is closer than ``S_p``
evaluated at zero robot speed, the robot is stopped; otherwise its path speed is
scaled so that every geom satisfies ``d >= S_p``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import mujoco
import numpy as np
from numpy.typing import NDArray

from arm_planner.collision import CollisionChecker
from arm_planner.human_prediction import (
    HIST_STEP,
    IntentPredictor,
    default_ridge,
    history_at,
)
from arm_planner.model import ArmSpec, add_obstacles, base_spec
from arm_planner.planners import RRTConnect
from arm_planner.scene import Scene
from arm_planner.smoothing import shortcut_smooth
from arm_planner.timing import Trajectory, time_parameterize

Vec = NDArray[np.float64]

HUMAN_RADIUS = 0.2  # torso + arms close to the body [m]
HUMAN_HALF_HEIGHT = 0.6  # capsule spans z = 0.1 ... 1.7 m
HUMAN_Z = 0.9
HUMAN_MIN_RANGE = 0.85  # bench edge: the human axis stays this far from the robot base [m]
PARK = np.array([50.0, 50.0, -50.0], dtype=np.float64)

# Task poses: shoulder pan about the cell's "front" (-x) +- 1.0 rad, flange ~0.47 m
# from the base at ~0.27 m height (pick / place over a table).
PAN_FRONT = -0.215
_ARM_POSE = np.array([-1.5, 2.1, -2.17, -1.57, 0.0], dtype=np.float64)
TASK_A = np.concatenate([[PAN_FRONT + 1.0], _ARM_POSE]).astype(np.float64)
TASK_B = np.concatenate([[PAN_FRONT - 1.0], _ARM_POSE]).astype(np.float64)
# Folded arm (elbow tucked behind the shoulder): every collision geom within ~0.26 m
# of the base axis. Used as a via pose for "retract, swing, extend" candidates.
_TUCK_POSE = np.array([-2.2, 2.7, -2.1, -1.57, 0.0], dtype=np.float64)

# Stations task: four work stations across the front of the cell (pan offsets from
# the front), each visited twice in any order; the arm starts from a side "home" pose.
STATION_OFFSETS = (1.2, 0.4, -0.4, -1.2)
STATIONS = tuple(
    np.concatenate([[PAN_FRONT + off], _ARM_POSE]).astype(np.float64) for off in STATION_OFFSETS
)
STATION_HOME = np.concatenate([[PAN_FRONT + 1.8], _ARM_POSE]).astype(np.float64)
STATION_VISITS = 2  # operations per station (one per visit)

LEGACY_SCENARIOS = ("crossing", "approach", "wander")
SCENARIOS = (*LEGACY_SCENARIOS, "shared_bench", "two_humans", "hesitant")
MODES = ("ssm", "predictive", "proactive")
TASKS = ("shuttle", "stations")
PREDICTORS = ("static", "cv", "cv_brake", "intent", "learned")
MAX_HUMANS = 2
SPEED_SCALING_CAPS = (1.0, 0.7, 0.45, 0.25)  # HRIConfig.speed_caps to turn speed scaling on


# --------------------------------------------------------------------------- SSM
@dataclass(frozen=True)
class SSMParams:
    """ISO/TS 15066 speed & separation monitoring parameters (seconds, metres)."""

    t_reaction: float = 0.1  # T_r: sensing + controller reaction
    t_stop: float = 0.3  # T_s: robot stopping time
    intrusion: float = 0.1  # C
    uncertainty: float = 0.1  # Z_d + Z_r

    @property
    def robot_coeff(self) -> float:
        """d S_p / d v_r: reaction distance plus braking distance per unit speed."""
        return self.t_reaction + 0.5 * self.t_stop

    def static_distance(self, v_h: float) -> float:
        """S_p with the robot at rest."""
        v_h = max(v_h, 0.0)
        return v_h * (self.t_reaction + self.t_stop) + self.intrusion + self.uncertainty

    def protective_distance(self, v_h: float, v_r: float) -> float:
        return self.static_distance(v_h) + max(v_r, 0.0) * self.robot_coeff

    def max_scale(self, d: float, v_h: float, v_r_unit: float) -> float:
        """Largest ``s`` in [0, 1] with ``d >= S_p(v_h, s * v_r_unit)``."""
        slack = d - self.static_distance(v_h)
        if slack <= 0.0:
            return 0.0
        if v_r_unit <= 1e-9:
            return 1.0
        return float(min(1.0, slack / (v_r_unit * self.robot_coeff)))


# ------------------------------------------------------------------------- human
HUMAN_MAX_ACCEL = 3.0  # bound on the scripted human's acceleration [m/s^2] (tested)
_SMOOTH_WINDOW = 0.5  # box filter on the walking velocity -> bounded acceleration [s]
_GRID = 0.01


@dataclass
class HumanPath:
    """Walking path of the human's vertical axis, sampled on a fine time grid.

    Built from scripted waypoints (walk at constant speed, dwell, walk on); the
    velocity is box-filtered so that starting, stopping and turning take time and
    the acceleration stays below ``HUMAN_MAX_ACCEL``.
    """

    times: Vec
    xy: Vec
    vxy: Vec
    kind: str = ""

    @staticmethod
    def from_waypoints(times: Vec, xy: Vec, kind: str = "") -> HumanPath:
        t_end = float(times[-1]) + 2.0 * _SMOOTH_WINDOW
        # start one window early so the filter never pushes motion before the grid
        grid = np.arange(-_SMOOTH_WINDOW, t_end + _GRID, _GRID, dtype=np.float64)
        mid = grid[:-1] + 0.5 * _GRID
        v_raw = np.zeros((len(mid), 2), dtype=np.float64)
        for i in range(len(times) - 1):
            dt = times[i + 1] - times[i]
            if dt > 0:
                sel = (mid >= times[i]) & (mid < times[i + 1])
                v_raw[sel] = (xy[i + 1] - xy[i]) / dt
        k = int(round(_SMOOTH_WINDOW / _GRID))
        kernel = np.ones(k, dtype=np.float64) / k
        v = np.stack([np.convolve(v_raw[:, j], kernel, mode="same") for j in range(2)], axis=1)
        pos = np.vstack([xy[:1], xy[:1] + np.cumsum(v * _GRID, axis=0)])
        vel = np.vstack([v[:1], 0.5 * (v[:-1] + v[1:]), v[-1:]])
        return HumanPath(grid, pos, vel, kind)

    @property
    def duration(self) -> float:
        return float(self.times[-1])

    def position(self, t: float) -> Vec:
        x = float(np.interp(t, self.times, self.xy[:, 0]))
        y = float(np.interp(t, self.times, self.xy[:, 1]))
        return np.array([x, y, HUMAN_Z], dtype=np.float64)

    def velocity(self, t: float) -> Vec:
        vx = float(np.interp(t, self.times, self.vxy[:, 0], left=0.0, right=0.0))
        vy = float(np.interp(t, self.times, self.vxy[:, 1], left=0.0, right=0.0))
        return np.array([vx, vy, 0.0], dtype=np.float64)


def _front(az: float, r: float) -> Vec:
    """Point at range ``r`` and azimuth ``az`` measured from the cell front (-x)."""
    return np.array([-r * np.cos(az), -r * np.sin(az)], dtype=np.float64)


# Cell layout (the map the intention-aware predictor knows): two shared benches in
# the arm's sweep, two supply racks further out, three doors.
BENCHES = (_front(-0.35, 0.95), _front(0.35, 0.95))
RACKS = (_front(-1.25, 2.0), _front(1.25, 2.0))
DOORS = (_front(-1.7, 3.0), _front(0.0, 3.0), _front(1.7, 3.0))
CELL_GOALS = np.array([*BENCHES, *RACKS, *DOORS], dtype=np.float64)


def _around_robot(a: Vec, b: Vec, clearance: float) -> list[Vec]:
    """Via points so that walking a -> b never cuts closer than ``clearance`` to the base."""
    d = b - a
    s = float(np.clip(-(a @ d) / max(float(d @ d), 1e-12), 0.0, 1.0))
    if float(np.linalg.norm(a + s * d)) >= clearance:
        return [b]
    az_a, az_b = np.arctan2(a[1], a[0]), np.arctan2(b[1], b[0])
    daz = float(np.angle(np.exp(1j * (az_b - az_a))))
    n = max(int(np.ceil(abs(daz) / 0.25)), 1)
    r = clearance + 0.05
    arc = [
        np.array([r * np.cos(az_a + daz * k / n), r * np.sin(az_a + daz * k / n)])
        for k in range(1, n)
    ]
    return [*arc, b]


def _timed(points: list[Vec], speeds: list[float], dwells: list[float], t0: float) -> HumanPath:
    """Walk through ``points`` (speed per leg) and dwell at each point after the first.

    Legs that would cut through the robot's base area are routed around it.
    """
    times = [0.0, t0]
    xy = [points[0], points[0]]
    for i in range(1, len(points)):
        t = times[-1]
        for via in _around_robot(xy[-1], points[i], HUMAN_MIN_RANGE + 0.05):
            t += float(np.linalg.norm(via - xy[-1])) / speeds[i - 1]
            times.append(t)
            xy.append(via)
        if dwells[i - 1] > 0:
            times.append(t + dwells[i - 1])
            xy.append(points[i])
    return HumanPath.from_waypoints(
        np.array(times, dtype=np.float64), np.array(xy, dtype=np.float64)
    )


def make_scenario(kind: str, seed: int) -> HumanPath:
    """Scripted, seed-randomized walking paths through the front of the cell.

    * ``crossing`` - walks across the front of the cell four times, pausing at each end.
    * ``approach`` - walks up to a workbench next to the arm's sweep, works there,
      then leaves sideways.
    * ``wander`` - a sequence of random stops in the front half of the cell.
    """
    rng = np.random.default_rng(seed)
    if kind == "crossing":
        r = rng.uniform(0.9, 1.15)
        side = rng.choice([-1.0, 1.0])
        a = np.array([-r, side * 2.6], dtype=np.float64)
        b = np.array([-r - rng.uniform(-0.1, 0.1), -side * 2.6], dtype=np.float64)
        path = _timed(
            [a, b, a, b, a],
            list(rng.uniform(0.8, 1.5, size=4)),
            [*rng.uniform(0.5, 2.0, size=3), 0.0],
            rng.uniform(0.0, 2.0),
        )
    elif kind == "approach":
        az = rng.uniform(-0.45, 0.45)  # a bench in the middle of the arm's sweep
        station = _front(az, rng.uniform(0.9, 1.05))
        start = _front(az + rng.uniform(-0.4, 0.4), 3.0)
        exit_ = _front(az + rng.choice([-1.0, 1.0]) * 1.6, 2.8)
        path = _timed(
            [start, station, exit_],
            list(rng.uniform(0.9, 1.4, size=2)),
            [rng.uniform(4.0, 10.0), 0.0],
            rng.uniform(0.0, 1.5),
        )
    elif kind == "wander":
        n = int(rng.integers(4, 8))
        pts = [_front(rng.uniform(-1.4, 1.4), 3.0)]
        for _ in range(n):
            pts.append(_front(rng.uniform(-1.2, 1.2), rng.uniform(HUMAN_MIN_RANGE + 0.05, 1.6)))
        pts.append(_front(rng.uniform(-1.4, 1.4), 3.0))
        path = _timed(
            pts,
            list(rng.uniform(0.6, 1.3, size=len(pts) - 1)),
            [*rng.uniform(0.5, 3.0, size=n), 0.0],
            rng.uniform(0.0, 1.0),
        )
    elif kind in ("shared_bench", "two_humans", "hesitant"):
        path = make_humans(kind, seed)[0]
    else:
        raise ValueError(f"unknown scenario {kind!r}; choose from {SCENARIOS}")
    path.kind = kind
    return path


def _jit(rng: np.random.Generator, p: Vec, s: float = 0.04) -> Vec:
    return np.asarray(p + rng.uniform(-s, s, size=2), dtype=np.float64)


def _bench_worker(rng: np.random.Generator, visits: int, t0: float) -> HumanPath:
    """Door -> bench, then bench <-> rack ``visits`` times (works at the bench), -> door."""
    b = int(rng.integers(2))
    pts = [_jit(rng, DOORS[int(rng.integers(3))])]
    dwells: list[float] = []
    for i in range(visits):
        pts.append(_jit(rng, BENCHES[b]))
        dwells.append(float(rng.uniform(2.0, 5.0)))
        if i < visits - 1:
            pts.append(_jit(rng, RACKS[int(rng.integers(2))]))
            dwells.append(float(rng.uniform(0.8, 2.0)))
            if rng.random() < 0.3:
                b = 1 - b
    pts.append(_jit(rng, DOORS[int(rng.integers(3))]))
    dwells.append(0.0)
    return _timed(pts, list(rng.uniform(0.8, 1.3, size=len(pts) - 1)), dwells, t0)


def _push_out(p: Vec, r_min: float) -> Vec:
    r = float(np.linalg.norm(p))
    return p if r >= r_min else np.asarray(p * (r_min / max(r, 1e-9)), dtype=np.float64)


def make_humans(kind: str, seed: int) -> list[HumanPath]:
    """All people of a scenario (one, except ``two_humans``).

    New scenarios on the cell layout (benches, racks, doors):

    * ``shared_bench`` - a worker repeatedly works at a shared bench in the arm's
      sweep (2-5 s) and fetches parts from a rack in between, 3-4 visits.
    * ``two_humans`` - a bench worker (2 visits) plus a second person crossing the
      cell 1.25-1.5 m from the base twice.
    * ``hesitant`` - a person walking door -> bench -> other place -> door who stops
      unpredictably mid-walk (1-2 stops per leg, 0.5-2.5 s, 30 % of them followed by
      a step back) - stops that are not at any mapped location.
    """
    if kind in LEGACY_SCENARIOS:
        return [make_scenario(kind, seed)]
    rng = np.random.default_rng([seed, 7])
    paths: list[HumanPath]
    if kind == "shared_bench":
        paths = [_bench_worker(rng, int(rng.integers(3, 5)), float(rng.uniform(0.0, 1.5)))]
    elif kind == "two_humans":
        worker = _bench_worker(rng, 2, float(rng.uniform(0.0, 2.0)))
        r = rng.uniform(1.25, 1.5)
        side = rng.choice([-1.0, 1.0])
        a = np.array([-r, side * 2.6], dtype=np.float64)
        b = np.array([-r - rng.uniform(-0.1, 0.1), -side * 2.6], dtype=np.float64)
        crosser = _timed(
            [a, b, a],
            list(rng.uniform(0.8, 1.3, size=2)),
            [float(rng.uniform(0.5, 2.0)), 0.0],
            float(rng.uniform(1.0, 5.0)),
        )
        paths = [worker, crosser]
    elif kind == "hesitant":
        stops = [
            _jit(rng, DOORS[int(rng.integers(3))]),
            _jit(rng, BENCHES[int(rng.integers(2))]),
            _jit(rng, [*BENCHES, *RACKS][int(rng.integers(4))]),
            _jit(rng, DOORS[int(rng.integers(3))]),
        ]
        pts, dwells = [stops[0]], []
        for i in range(1, len(stops)):
            a, b = pts[-1], stops[i]
            if float(np.linalg.norm(b - a)) < 0.3:
                continue
            for f in np.sort(rng.uniform(0.25, 0.85, size=int(rng.integers(1, 3)))):
                p = _push_out(a + f * (b - a), 0.97)
                pts.append(p)
                dwells.append(float(rng.uniform(0.5, 2.5)))
                if rng.random() < 0.3:  # steps back, hesitates, then goes on
                    d = (b - a) / float(np.linalg.norm(b - a))
                    pts.append(_push_out(p - rng.uniform(0.2, 0.5) * d, 0.97))
                    dwells.append(float(rng.uniform(0.5, 1.5)))
            pts.append(b)
            dwells.append(float(rng.uniform(1.0, 4.0)) if i < len(stops) - 1 else 0.0)
        paths = [_timed(pts, list(rng.uniform(0.7, 1.2, size=len(pts) - 1)), dwells, 0.5)]
    else:
        raise ValueError(f"unknown scenario {kind!r}; choose from {SCENARIOS}")
    for h in paths:
        h.kind = kind
    return paths


@dataclass
class HumanTracker:
    """Finite-difference velocity estimate and a short-horizon motion predictor.

    ``predictor`` selects the model behind :meth:`state_at`:

    * ``"static"`` - the person stays where they are.
    * ``"cv"`` - plain constant velocity.
    * ``"cv_brake"`` - constant velocity, but the along-track acceleration over the
      last ``accel_window`` seconds is extrapolated if the person is clearly
      slowing down (predicted to stop instead of walking on).
    * ``"intent"`` - goal-directed: infers which mapped place (``goals``) or bench
      edge the person is heading to and predicts walk-and-stop there; falls back to
      ``"cv_brake"`` (:class:`~arm_planner.human_prediction.IntentPredictor`).
    * ``"learned"`` - ridge regression on the last 1 s of motion
      (:class:`~arm_planner.human_prediction.RidgePredictor`).

    Speeds below ``deadband`` count as standing (filters sway and estimator noise).
    """

    predictor: str = "cv_brake"
    deadband: float = 0.3
    accel_window: float = 0.2
    goals: Vec | None = None
    edge_range: float = HUMAN_MIN_RANGE + 0.1
    position: Vec | None = None
    velocity: Vec = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    stamp: float = -1.0
    _history: list[tuple[float, Vec]] = field(default_factory=list)
    _pos_t: list[float] = field(default_factory=list)
    _pos_xy: list[Vec] = field(default_factory=list)
    _cache_key: tuple[float, str] = (-np.inf, "")
    _cache: Vec | None = None  # intent: goal (2,); learned: predicted positions (PRED_LEN+1, 2)

    def __post_init__(self) -> None:
        if self.predictor not in PREDICTORS:
            raise ValueError(f"unknown predictor {self.predictor!r}; choose from {PREDICTORS}")

    def update(self, p: Vec, t: float) -> None:
        p = np.asarray(p, dtype=np.float64)
        if self.position is not None and t > self.stamp:
            v = (p - self.position) / (t - self.stamp)
            v[2] = 0.0
            self.velocity = v
            self._history.append((t, v))
            while len(self._history) > 2 and t - self._history[1][0] >= self.accel_window:
                self._history.pop(0)
        if not self._pos_t or t > self._pos_t[-1]:
            self._pos_t.append(t)
            self._pos_xy.append(p[:2].copy())
            while len(self._pos_t) > 2 and t - self._pos_t[1] >= 1.2:
                self._pos_t.pop(0)
                self._pos_xy.pop(0)
        self.position = p.copy()
        self.stamp = t

    def along_track(self, predictor: str | None = None) -> tuple[Vec, float, float]:
        """(unit direction, speed, along-track acceleration) used for prediction."""
        speed = float(np.linalg.norm(self.velocity))
        if speed < self.deadband:
            return np.zeros(3, dtype=np.float64), 0.0, 0.0
        u = self.velocity / speed
        acc = 0.0
        if (predictor or self.predictor) != "cv" and len(self._history) >= 2:
            t0, v0 = self._history[0]
            if self.stamp - t0 > 1e-9:
                acc = float(u @ (self.velocity - v0)) / (self.stamp - t0)
            acc = min(acc, 0.0)  # only braking is extrapolated
        return u, speed, acc

    def _cv_state(self, tau: float, predictor: str) -> tuple[Vec, Vec]:
        assert self.position is not None
        u, v, a = self.along_track(predictor)
        if a < -1e-9:
            tau = min(tau, v / -a)  # stops after braking to zero
        s = v * tau + 0.5 * a * tau * tau
        return self.position + s * u, max(v + a * tau, 0.0) * u

    def _model(self, predictor: str) -> Vec | None:
        key = (self.stamp, predictor)
        if self._cache_key != key:
            self._cache_key, self._cache = key, None
            times = np.array(self._pos_t, dtype=np.float64)
            xy = np.array(self._pos_xy, dtype=np.float64)
            speed = float(np.linalg.norm(self.velocity))
            if predictor == "intent" and speed >= self.deadband:
                goals = np.zeros((0, 2)) if self.goals is None else self.goals
                ip = IntentPredictor(np.asarray(goals, dtype=np.float64), self.edge_range)
                self._cache = ip.infer(times, xy, speed)
            elif predictor == "learned" and len(times) >= 2:
                p = xy[-1]
                fut = default_ridge().predict(history_at(times, xy, float(times[-1])), p)
                self._cache = np.vstack([p[None, :], fut])
        return self._cache

    def state_at(self, tau: float, predictor: str | None = None) -> tuple[Vec, Vec]:
        """Predicted (position, velocity) ``tau`` seconds ahead."""
        assert self.position is not None
        pred = predictor or self.predictor
        z = self.position[2]
        if pred == "static":
            return self.position.copy(), np.zeros(3, dtype=np.float64)
        if pred in ("intent", "learned"):
            m = self._model(pred)
            if m is not None and pred == "intent":
                speed = float(np.linalg.norm(self.velocity))
                ip = IntentPredictor(np.zeros((0, 2), dtype=np.float64))
                xy, vxy = ip.state_at(self.position[:2], m, speed, tau)
                return np.array([*xy, z], dtype=np.float64), np.array([*vxy, 0.0])
            if m is not None:  # learned: piecewise-linear through the predicted points
                k = np.arange(len(m), dtype=np.float64) * HIST_STEP
                tt = min(tau, float(k[-1]))
                xy = np.array([np.interp(tt, k, m[:, 0]), np.interp(tt, k, m[:, 1])])
                if tau >= k[-1]:
                    vxy = np.zeros(2, dtype=np.float64)
                else:
                    i = min(int(tt / HIST_STEP), len(m) - 2)
                    vxy = (m[i + 1] - m[i]) / HIST_STEP
                return np.array([*xy, z], dtype=np.float64), np.array([*vxy, 0.0])
            if pred == "learned":
                return self._cv_state(tau, "cv")
            return self._cv_state(tau, "cv_brake")
        return self._cv_state(tau, pred)

    def predicted_velocity(self) -> Vec:
        return self.state_at(0.0)[1]

    def predict(self, horizon: float, step: float, predictor: str | None = None) -> Vec:
        """Predicted positions at 0, step, ..., horizon (rows)."""
        k = np.arange(int(round(horizon / step)) + 1, dtype=np.float64) * step
        return np.array([self.state_at(float(x), predictor)[0] for x in k], dtype=np.float64)


# ------------------------------------------------------------------------- world
def build_hri_model(
    n_pred: int, *, scene: Scene | None = None, visual: bool = False, n_humans: int = MAX_HUMANS
) -> mujoco.MjModel:
    """UR5e + floor + ``n_humans`` human capsules + ``n_pred`` predicted-occupancy capsules.

    All human capsules are mocap bodies. The true human never generates contacts
    (it is only used for distance queries); the predicted capsules collide with the
    robot and their geom margin encodes the inflation used for planning.
    """
    spec = base_spec(visual=visual)
    if scene is not None:
        add_obstacles(spec, scene)
    names = ["human" if h == 0 else f"human_{h}" for h in range(n_humans)]
    names += [f"pred_{i}" for i in range(n_pred)]
    for i, name in enumerate(names):
        is_human = i < n_humans
        body = spec.worldbody.add_body()
        body.name = name
        body.mocap = True
        body.pos = PARK
        g = body.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        g.size = np.array([HUMAN_RADIUS, HUMAN_HALF_HEIGHT, 0.0], dtype=np.float64)
        g.contype = 0
        g.conaffinity = 0 if is_human else 1
        g.group = 1 if is_human else 3
        g.rgba = np.array([0.95, 0.75, 0.2, 1.0]) if is_human else np.array([0.3, 0.6, 1.0, 0.12])
    return spec.compile()


class HRIWorld:
    """Collision checking, separation distances and SSM scaling with a human present."""

    def __init__(
        self,
        n_pred: int = 11,
        ssm: SSMParams | None = None,
        arm: ArmSpec | None = None,
        scene: Scene | None = None,
        n_humans: int = MAX_HUMANS,
    ) -> None:
        self.ssm = ssm or SSMParams()
        self.checker = CollisionChecker(None, arm)
        m = build_hri_model(n_pred, scene=scene, n_humans=n_humans)
        self.checker.model = m
        self.checker.data = mujoco.MjData(m)
        self.model, self.data = m, self.checker.data
        self.arm = self.checker.arm
        self.n_pred = n_pred
        self.n_humans = n_humans
        self.human_geoms = [
            int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "human" if h == 0 else f"human_{h}"))
            for h in range(n_humans)
        ]
        self.human_mocaps = [int(m.body_mocapid[m.geom_bodyid[g]]) for g in self.human_geoms]
        self.human_geom, self.human_mocap = self.human_geoms[0], self.human_mocaps[0]
        self.active = [False] * n_humans
        self.pred_geoms = [
            int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"pred_{i}")) for i in range(n_pred)
        ]
        self.pred_mocap = [int(m.body_mocapid[m.geom_bodyid[g]]) for g in self.pred_geoms]
        self.robot_geoms = [
            g
            for g in range(m.ngeom)
            if m.geom_bodyid[g] != 0 and m.body_mocapid[m.geom_bodyid[g]] < 0
        ]
        self._jacp = np.zeros((3, m.nv), dtype=np.float64)
        self._fromto = np.zeros(6, dtype=np.float64)

    # -- human / occupancy
    def set_human(self, p: Vec | None, idx: int = 0) -> None:
        self.data.mocap_pos[self.human_mocaps[idx]] = PARK if p is None else p
        self.active[idx] = p is not None

    def human_positions(self) -> Vec:
        return np.array([self.data.mocap_pos[m] for m in self.human_mocaps], dtype=np.float64)

    def restore_humans(self, pos: Vec) -> None:
        for h, m in enumerate(self.human_mocaps):
            self.data.mocap_pos[m] = pos[h]
            self.active[h] = bool(pos[h][2] > -1.0)

    def set_occupancy(self, centers: Vec | None, margin: float = 0.0) -> None:
        """Place predicted capsules (rows of ``centers``) inflated by ``margin``; park the rest."""
        n = 0 if centers is None else min(len(centers), self.n_pred)
        for i, mid in enumerate(self.pred_mocap):
            self.data.mocap_pos[mid] = centers[i] if centers is not None and i < n else PARK
        for g in self.pred_geoms:
            self.model.geom_margin[g] = margin

    def occupancy_distance(self, q: Vec) -> float:
        """Distance from the robot at ``q`` to the nearest placed predicted capsule (no margin)."""
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        best = 10.0
        for g, mid in zip(self.pred_geoms, self.pred_mocap):
            if self.data.mocap_pos[mid][2] < -1.0:  # parked
                continue
            for r in self.robot_geoms:
                d = mujoco.mj_geomDistance(self.model, self.data, r, g, best, self._fromto)
                best = min(best, float(d))
        return best

    def clear_occupancy(self) -> None:
        self.set_occupancy(None, 0.0)

    # -- distances
    def separation(self, q: Vec) -> float:
        """Minimum distance (m) between any robot collision geom and any human capsule."""
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        return min(
            (
                self._dist(g, h)
                for h in range(self.n_humans)
                if self.active[h]
                for g in self.robot_geoms
            ),
            default=10.0,
        )

    def _dist(self, g: int, h: int = 0, distmax: float = 10.0) -> float:
        return float(
            mujoco.mj_geomDistance(
                self.model, self.data, g, self.human_geoms[h], distmax, self._fromto
            )
        )

    def ssm_scale(
        self, q: Vec, qd_nominal: Vec, v_human: Vec, v_margin: float = 0.0, d_margin: float = 0.0
    ) -> tuple[float, float, float]:
        """SSM speed scale for moving at ``s * qd_nominal`` from ``q``.

        ``v_human`` is one velocity (3,) or one row per human (k, 3); humans without
        a row are treated as standing. ``v_margin`` is added to the human's directed
        speed. The controller passes ``HUMAN_MAX_ACCEL * dt``: the finite-difference
        velocity lags the true one by at most that much, so the true directed speed
        can never exceed the one used. ``d_margin`` is subtracted from every distance
        (used only when scoring against an uncertain *prediction*).

        Returns ``(scale, separation, margin)``: the largest admissible scale in
        [0, 1] (0 = protective stop), the minimum robot-human distance, and the
        smallest ``d - S_p`` over all geoms at the returned scale.
        """
        m, d = self.model, self.data
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        scale, sep = 1.0, np.inf
        per_geom: list[tuple[float, float, float]] = []
        vh_all = np.atleast_2d(np.asarray(v_human, dtype=np.float64))
        pairs = [(h, g) for h in range(self.n_humans) if self.active[h] for g in self.robot_geoms]
        for h, g in pairs:
            dist = self._dist(g, h)
            if dist < 10.0 - 1e-9:
                dist -= d_margin
            v_human = vh_all[h] if h < len(vh_all) else np.zeros(3, dtype=np.float64)
            sep = min(sep, dist)
            if dist >= 10.0 - 1e-9:  # beyond the query range (or no human): unconstrained
                continue
            p_r, p_h = self._fromto[:3].copy(), self._fromto[3:].copy()
            n = p_h - p_r
            nn = float(np.linalg.norm(n))
            if dist <= 0.0 or nn < 1e-9:
                per_geom.append((dist, np.inf, 0.0))
                scale = 0.0
                continue
            n /= nn
            mujoco.mj_jac(m, d, self._jacp, None, p_r, int(m.geom_bodyid[g]))
            v_r_unit = float(n @ (self._jacp @ qd_nominal))  # >0: approaching the human
            v_h = float(-(n @ v_human)) + v_margin  # >0: human approaching this point
            per_geom.append((dist, v_h, v_r_unit))
            scale = min(scale, self.ssm.max_scale(dist, v_h, v_r_unit))
        margin = min(
            (dd - self.ssm.protective_distance(vh, scale * vr) for dd, vh, vr in per_geom),
            default=np.inf,
        )
        return scale, float(min(sep, 10.0)), float(margin)

    def occupancy_free(self, q: Vec) -> bool:
        return self.checker.is_free(q)


# -------------------------------------------------------------------- simulation
@dataclass(frozen=True)
class HRIConfig:
    mode: str = "ssm"
    task: str = "shuttle"  # "shuttle" (A <-> B, fixed order) or "stations" (order is free)
    dt: float = 0.02  # control period [s]
    cycles: int = 4  # shuttle: A->B->A round trips; stations: cycles // 2 visits per station
    dwell: float = 0.4  # gripper time at each task pose [s]
    horizon: float = 1.0  # occupancy prediction horizon used for planning [s]
    pred_step: float = 0.1
    predictor: str = ""  # one of PREDICTORS; "" = cv_brake (predictive) / intent (proactive)
    cost_horizon: float = 1.5  # trust the prediction this long when scoring
    min_range: float = HUMAN_MIN_RANGE  # map prior (bench edge): predicted human stays outside [m]
    sense_range: float = 3.0  # the predictive layer only acts on a human this close [m]
    replan_period: float = 0.1
    min_replan_interval: float = 0.3
    delay_threshold: float = 0.15  # predicted SSM delay of the current path that triggers a replan
    min_gain: float = 0.4  # a new path must be predicted to finish this much sooner [s]
    plan_buffer: float = 0.10  # extra inflation of the predicted occupancy [m]
    brake_time: float = 0.25  # path-consistent controlled stop from full speed [s]
    ramp_rate: float = 2.5  # max increase of the speed scale per second
    stop_threshold: float = 0.05  # scale below this is a protective stop
    max_time: float = 90.0
    plan_iterations: int = 3000
    smoothing_iterations: int = 60
    simulate_latency: bool = True  # hold the arm while the (measured) planner time elapses
    # proactive layer (mode="proactive")
    speed_caps: tuple[float, ...] = (1.0,)  # anticipatory speed scaling levels (off: README)
    cap_time: float = 1.0  # a chosen cap is simulated as held this long (re-chosen every period)
    stop_weight: float = 0.3  # cost of a predicted second of protective stop, on top of time
    check_predictor: str = "cv_brake"  # a path switch must also pay off under this model ("": off)
    reorder: bool = True  # choose the next station dynamically (stations task)
    reorder_gain: float = 0.2  # leave the default order only for this predicted gain [s]
    use_map: bool = True  # the intent predictor knows the benches, racks and doors
    pred_margin: float = 0.0  # proactive scoring: prediction uncertainty at 0 s [m] ...
    pred_margin_rate: float = 0.0  # ... growing per second of prediction [m/s] (off: see README)
    station_dwell: float = 1.0  # work time at each station (stations task) [s]
    cap_eval_time: float = 4.0  # simulated time when comparing speed caps [s]

    @property
    def effective_predictor(self) -> str:
        if self.predictor:
            return self.predictor
        return "intent" if self.mode == "proactive" else "cv_brake"


@dataclass
class EpisodeResult:
    mode: str
    scenario: str
    seed: int
    success: bool
    cycle_time: float
    n_stops: int
    stop_time: float
    slow_time: float
    min_separation: float
    min_separation_moving: float
    min_ssm_margin: float
    violations: int
    n_replans: int
    plan_times: list[float]
    monitor_times: list[float]
    task: str = "shuttle"
    n_reorders: int = 0
    anticipate_time: float = 0.0
    predictor: str = ""
    log: dict[str, Vec] = field(default_factory=dict)

    def row(self) -> dict[str, float | int | str | bool]:
        pt = np.asarray(self.plan_times, dtype=np.float64)
        mt = np.asarray(self.monitor_times, dtype=np.float64)
        return {
            "mode": self.mode,
            "task": self.task,
            "scenario": self.scenario,
            "seed": self.seed,
            "predictor": self.predictor,
            "success": self.success,
            "cycle_time": round(self.cycle_time, 3),
            "n_stops": self.n_stops,
            "stop_time": round(self.stop_time, 3),
            "slow_time": round(self.slow_time, 3),
            "anticipate_time": round(self.anticipate_time, 3),
            "min_separation": round(self.min_separation, 4),
            "min_separation_moving": round(self.min_separation_moving, 4),
            "min_ssm_margin": round(self.min_ssm_margin, 4),
            "violations": self.violations,
            "n_replans": self.n_replans,
            "n_reorders": self.n_reorders,
            "n_plans": len(self.plan_times),
            "plan_time_mean_ms": round(1e3 * float(pt.mean()), 2) if len(pt) else 0.0,
            "plan_time_max_ms": round(1e3 * float(pt.max()), 2) if len(pt) else 0.0,
            "monitor_time_mean_ms": round(1e3 * float(mt.mean()), 2) if len(mt) else 0.0,
            "monitor_time_max_ms": round(1e3 * float(mt.max()), 2) if len(mt) else 0.0,
        }


# status codes reported by HRIController.step
MOVING, SLOWED, PROTECTIVE_STOP, REPLAN_BRAKE, IDLE, ANTICIPATE = 0, 1, 2, 3, 4, 5


class HRIController:
    """Executes trajectories next to people: SSM layer (+ prediction-aware decisions).

    All modes share the SSM layer: every control step the path speed is scaled so
    that every robot geom keeps ``d >= S_p`` to every person (0 = protective stop).

    ``mode="predictive"`` adds, on top:

    1. Each person is predicted over a short horizon (default: braking-aware
       constant velocity).
    2. The current path is scored by *simulating the SSM layer* against that
       prediction: predicted time to finish, stops included.
    3. If the predicted SSM delay exceeds ``delay_threshold``, candidate paths are
       planned around the predicted occupancy (RRT-Connect + shortcutting for
       several horizons, plus retract-swing-extend paths), scored the same way,
       and the best is taken if it is predicted to finish ``min_gain`` sooner.
       The arm brakes along its current path (path-consistent), waits for the
       planner if it is still running, and switches paths at rest.

    ``mode="proactive"`` keeps all of that and changes the decision layer:

    4. Default predictor: intention-aware (goal-directed), see :class:`HumanTracker`.
    5. **Anticipatory speed scaling** (trajectory scaling): every ``replan_period``
       the SSM simulation is run with the path speed capped at each of
       ``speed_caps`` for the next ``cap_time`` seconds; the cap with the lowest
       predicted finish time (+ ``stop_weight`` x predicted stop time) is applied.
       The arm slows down early instead of driving into a protective stop, and no
       path switch (no braking to rest) is needed for it. Off by default (it did
       not pay off in the benchmark); ``speed_caps=SPEED_SCALING_CAPS`` turns it on.
    6. A path switch is taken only if it also pays off under ``check_predictor``
       (a second, independent motion model) - a cheap robustness check.
    7. :meth:`choose_next` picks the next subtask of a free-order task by predicted
       finish time (another station while a person occupies one).

    The same class drives the offline benchmark (:class:`HRISimulation`) and the
    ROS 2 node's fake controller.
    """

    def __init__(
        self, cfg: HRIConfig, world: HRIWorld, q0: Vec, seed: int = 0, human_timeout: float = 0.5
    ) -> None:
        if cfg.mode not in MODES:
            raise ValueError(f"unknown mode {cfg.mode!r}; choose from {MODES}")
        if cfg.task not in TASKS:
            raise ValueError(f"unknown task {cfg.task!r}; choose from {TASKS}")
        self.cfg, self.world, self.ssm = cfg, world, world.ssm
        self.v_margin = HUMAN_MAX_ACCEL * cfg.dt
        goals = CELL_GOALS if cfg.use_map else None
        self.trackers = [
            HumanTracker(
                predictor=cfg.effective_predictor, goals=goals, edge_range=cfg.min_range + 0.1
            )
            for _ in range(world.n_humans)
        ]
        if cfg.check_predictor and cfg.check_predictor not in PREDICTORS:
            raise ValueError(f"unknown check_predictor {cfg.check_predictor!r}")
        self.tracker = self.trackers[0]
        self.human_timeout = human_timeout
        self._human_stamp = [-np.inf] * world.n_humans
        self._now = 0.0
        self.q: Vec = np.asarray(q0, dtype=np.float64).copy()
        self.qd_cmd: Vec = np.zeros_like(self.q)
        self.traj: Trajectory | None = None
        self.goal: Vec | None = None
        self.tau = self.scale = self.hold_left = 0.0
        self.speed_cap = 1.0
        self.pending: Trajectory | None = None
        self.braking = False
        self.switched = False  # set when a replanned path was started (cleared by the caller)
        self._last_check = self._last_replan = -np.inf
        self._stopped = False
        self._seed = seed
        self._nominal: dict[tuple[float, ...], Trajectory] = {}
        self.plan_times: list[float] = []
        self.monitor_times: list[float] = []
        self.n_replans = self.n_stops = self.n_reorders = 0
        self.stop_time = self.slow_time = self.anticipate_time = 0.0

    @property
    def predictive(self) -> bool:
        return self.cfg.mode in ("predictive", "proactive")

    @property
    def proactive(self) -> bool:
        return self.cfg.mode == "proactive"

    @property
    def busy(self) -> bool:
        return self.traj is not None

    # -- human input
    def observe_human(self, p: Vec, t: float, idx: int = 0) -> None:
        """Feed a measured position (axis centre, world frame) of person ``idx`` at time ``t``."""
        p = np.asarray(p, dtype=np.float64)
        self.trackers[idx].update(p, t)
        self.world.set_human(p, idx)
        self._human_stamp[idx] = t

    def present(self, t: float | None = None) -> list[int]:
        """Indices of the people with a recent measurement."""
        t = self._now if t is None else t
        return [
            h
            for h, tr in enumerate(self.trackers)
            if tr.position is not None and t - self._human_stamp[h] <= self.human_timeout
        ]

    def human_present(self, t: float) -> bool:
        return bool(self.present(t))

    def human_near(self, t: float) -> bool:
        return any(
            float(np.linalg.norm(self.trackers[h].position[:2])) < self.cfg.sense_range  # type: ignore[index]
            for h in self.present(t)
        )

    def _velocities(self, t: float) -> Vec:
        v = np.zeros((len(self.trackers), 3), dtype=np.float64)
        for h in self.present(t):
            v[h] = self.trackers[h].velocity
        return v

    # -- planning
    def _next_seed(self) -> int:
        self._seed += 1
        return self._seed

    def _plan(self, start: Vec, goal: Vec, seed: int) -> Trajectory | None:
        chk = self.world.checker
        res = RRTConnect(chk, seed=seed, max_iterations=self.cfg.plan_iterations).plan(
            start, goal, timeout=5.0
        )
        if not res.success:
            return None
        path = res.path
        if len(path) > 2:
            path = shortcut_smooth(path, chk, self.cfg.smoothing_iterations, seed=seed)
        return time_parameterize(path, self.world.arm.max_velocity, self.world.arm.max_acceleration)

    def nominal_plan(self, start: Vec, goal: Vec) -> Trajectory | None:
        """Human-agnostic plan (cached per start/goal pair)."""
        key = tuple(np.round(np.concatenate([start, goal]), 9).tolist())
        if key not in self._nominal:
            t0 = time.perf_counter()
            tr = self._plan(start, goal, self._seed)
            self.plan_times.append(time.perf_counter() - t0)
            if tr is None:
                return None
            self._nominal[key] = tr
        return self._nominal[key]

    def predict(self, horizon: float | None = None) -> Vec:
        """Predicted positions of every present person (rows; one block per person)."""
        h = self.cfg.horizon if horizon is None else horizon
        blocks = [self.trackers[i].predict(h, self.cfg.pred_step) for i in self.present()]
        if not blocks:
            return np.zeros((0, 3), dtype=np.float64)
        return clamp_range(np.vstack(blocks), self.cfg.min_range)

    def _occupancy(self, horizon: float, start: Vec | None = None) -> bool:
        """Place the predicted occupancy; ``False`` if ``start`` cannot be made free.

        The capsules sweep the predicted walk, so the human's own motion is covered
        by the sweep and the inflation is the speed-independent part of the SSM
        distance (``C + Z``) plus ``plan_buffer``. If the arm is already inside that
        inflation (e.g. it was stopped next to the human), the inflation is shrunk
        just enough to let the planner start - the path then leads away.
        """
        margin = self.ssm.intrusion + self.ssm.uncertainty + self.cfg.plan_buffer
        centers = self.predict(horizon)
        self.world.set_occupancy(centers, margin)
        if start is not None:
            d0 = self.world.occupancy_distance(start)
            if d0 - 0.01 < margin:
                if d0 < 0.02:
                    return False
                self.world.set_occupancy(centers, d0 - 0.01)
        return True

    def candidates(self, start: Vec, goal: Vec) -> list[Trajectory]:
        """Candidate paths that avoid the predicted occupancy.

        RRT-Connect (+ shortcutting) for the full, half and zero prediction horizon,
        plus two "retract - swing - extend" paths through a folded-arm via pose,
        kept if their edges are free of the full-horizon occupancy.
        """
        arm = self.world.arm
        out: list[Trajectory] = []
        seed = self._next_seed()
        for i, h in enumerate((self.cfg.horizon, 0.5 * self.cfg.horizon, 0.0)):
            if not self._occupancy(h, start):
                continue
            traj = self._plan(start, goal, seed + 7919 * i)
            if traj is not None:
                out.append(traj)
        if self._occupancy(self.cfg.horizon, start):
            tuck_s = np.concatenate([[start[0]], _TUCK_POSE]).astype(np.float64)
            tuck_g = np.concatenate([[goal[0]], _TUCK_POSE]).astype(np.float64)
            tuck_m = np.concatenate([[0.5 * (start[0] + goal[0])], _TUCK_POSE]).astype(np.float64)
            for via in ([tuck_s, tuck_g], [tuck_m]):
                path = [start, *via, goal]
                if all(self.world.checker.edge_free(a, b) for a, b in zip(path[:-1], path[1:])):
                    out.append(time_parameterize(path, arm.max_velocity, arm.max_acceleration))
        self.world.clear_occupancy()
        return out

    def simulate(
        self,
        traj: Trajectory,
        tau: float,
        scale: float,
        t_offset: float = 0.0,
        max_time: float = 8.0,
        step: float = 0.05,
        with_human: bool = True,
        cap: float = 1.0,
        cap_time: float = 0.0,
        predictor: str | None = None,
    ) -> tuple[float, float]:
        """Predicted (time to finish ``traj``, protective-stop time) under the SSM layer.

        Starts at path time ``tau`` with speed scale ``scale`` after ``t_offset``
        seconds and simulates the SSM scaling against the predicted people (held
        still after ``cost_horizon`` or at the bench edge). The speed is capped at
        ``cap`` for the first ``cap_time`` seconds (anticipatory scaling). With
        ``with_human=False`` it returns the human-free reference (ramp-up only).
        """
        cfg, w = self.cfg, self.world
        present = self.present() if with_human else []
        unc0, unc_rate = (cfg.pred_margin, cfg.pred_margin_rate) if self.proactive else (0.0, 0.0)
        saved = w.human_positions()
        vhs = np.zeros((w.n_humans, 3), dtype=np.float64)
        t = stop_t = 0.0
        while tau < traj.duration - 1e-9 and t < max_time:
            if present:
                th = t_offset + t
                for h in present:
                    p, vh = self.trackers[h].state_at(min(th, cfg.cost_horizon), predictor)
                    if th >= cfg.cost_horizon or np.hypot(p[0], p[1]) < cfg.min_range:
                        vh = np.zeros(3, dtype=np.float64)
                    w.set_human(clamp_range(p[None, :], cfg.min_range)[0], h)
                    vhs[h] = vh
                q, qd, _ = traj.sample(tau)
                unc = unc0 + unc_rate * min(th, cfg.cost_horizon)
                s, _, _ = w.ssm_scale(q, qd, vhs, self.v_margin, unc)
            else:
                s = 1.0
            lim = cap if t < cap_time else 1.0
            if s < cfg.stop_threshold:
                scale = 0.0
                stop_t += step
            else:
                scale = min(
                    scale + cfg.ramp_rate * step, 1.0, s, max(lim, scale - step / cfg.brake_time)
                )
            tau += scale * step
            t += step
        w.restore_humans(saved)
        return t_offset + t + max(traj.duration - tau, 0.0), stop_t

    def predicted_finish(
        self,
        traj: Trajectory,
        tau: float,
        scale: float,
        t_offset: float = 0.0,
        max_time: float = 8.0,
        step: float = 0.05,
        with_human: bool = True,
        predictor: str | None = None,
    ) -> float:
        """Predicted time (from now) to finish ``traj`` under the SSM layer (:meth:`simulate`)."""
        return self.simulate(
            traj, tau, scale, t_offset, max_time, step, with_human, predictor=predictor
        )[0]

    def choose(
        self,
        start: Vec,
        goal: Vec,
        t_offset: float,
        incumbent: float,
        incumbent_check: float | None = None,
    ) -> Trajectory | None:
        """Best candidate predicted to finish before ``incumbent``, else ``None``.

        With ``incumbent_check`` (proactive mode) the winner must also beat the
        current path under ``cfg.check_predictor``.
        """
        best, best_cost = None, incumbent
        for c in self.candidates(start, goal):
            cost = self.predicted_finish(c, 0.0, 0.0, t_offset)
            if cost < best_cost:
                best, best_cost = c, cost
        if best is not None and incumbent_check is not None and self.cfg.check_predictor:
            check = self.predicted_finish(
                best, 0.0, 0.0, t_offset, predictor=self.cfg.check_predictor
            )
            if check >= incumbent_check:
                return None
        return best

    def _check_cost(self, traj: Trajectory, tau: float, scale: float) -> float | None:
        if not (self.proactive and self.cfg.check_predictor):
            return None
        return self.predicted_finish(traj, tau, scale, predictor=self.cfg.check_predictor)

    def choose_next(
        self,
        options: list[Vec],
        rest_costs: list[float],
        t: float,
        exits: list[Vec | None] | None = None,
        dwell: float = 0.0,
    ) -> int:
        """Index of the next subtask (goal pose) to do; ``options[0]`` is the default order.

        Each option costs its predicted finish time under the SSM layer (against the
        predicted people) plus ``rest_costs`` (human-free time for the rest of the
        task after it). With ``exits`` (the pose the arm goes to after each option),
        the predicted SSM delay of leaving the option after ``dwell`` seconds of work
        is added: a station a person is about to occupy is a trap even if the arm
        reaches it in time. The default is left only for ``reorder_gain`` seconds.
        """
        self._now = t
        t0 = time.perf_counter()
        near = self.human_near(t)
        costs = []
        for g, rest in zip(options, rest_costs):
            if float(np.max(np.abs(g - self.q))) < 1e-9:
                leg = 0.0
            else:
                nom = self.nominal_plan(self.q, g)
                if nom is None:
                    costs.append(np.inf)
                    continue
                leg = self.predicted_finish(nom, 0.0, 0.0) if near else nom.duration
            exit_delay = 0.0
            ex = exits[len(costs)] if exits is not None else None
            if near and ex is not None and float(np.max(np.abs(ex - g))) > 1e-9:
                out = self.nominal_plan(g, ex)
                if out is not None:
                    off = leg + dwell
                    pf = self.predicted_finish(out, 0.0, 0.0, t_offset=off)
                    free = self.predicted_finish(out, 0.0, 0.0, with_human=False)
                    exit_delay = max(pf - off - free, 0.0)
            costs.append(leg + exit_delay + rest)
        self.monitor_times.append(time.perf_counter() - t0)
        best = int(np.argmin(costs))
        if best != 0 and costs[best] < costs[0] - self.cfg.reorder_gain:
            self.n_reorders += 1
            return best
        return 0

    # -- execution
    def start(self, traj: Trajectory, goal: Vec, t: float) -> Trajectory:
        """Start executing ``traj`` (from the current, resting configuration).

        In predictive modes with a human nearby, a candidate around the predicted
        occupancy replaces ``traj`` if it is predicted to finish sooner. Returns
        the trajectory actually started.
        """
        self._now = t
        self.goal = np.asarray(goal, dtype=np.float64).copy()
        self.speed_cap = 1.0
        if self.predictive and self.human_near(t):
            t0 = time.perf_counter()
            cost = self.predicted_finish(traj, 0.0, 0.0)
            free = self.predicted_finish(traj, 0.0, 0.0, with_human=False)
            if cost - free > self.cfg.delay_threshold:
                better = self.choose(
                    self.q,
                    self.goal,
                    0.0,
                    cost - self.cfg.min_gain,
                    self._check_cost(traj, 0.0, 0.0),
                )
                traj = better or traj
                self.plan_times.append(time.perf_counter() - t0)
            else:
                self.monitor_times.append(time.perf_counter() - t0)
        self.traj, self.tau, self.braking, self.pending = traj, 0.0, False, None
        return traj

    def plan_and_start(self, goal: Vec, t: float) -> Trajectory | None:
        nominal = self.nominal_plan(self.q, np.asarray(goal, dtype=np.float64))
        return None if nominal is None else self.start(nominal, goal, t)

    def stop(self) -> None:
        self.traj, self.pending, self.braking, self.scale = None, None, False, 0.0
        self.speed_cap = 1.0
        self.qd_cmd = np.zeros_like(self.q)

    def _choose_cap(self, traj: Trajectory, cost: float, stop: float) -> float:
        """Anticipatory speed scaling: the cap with the best predicted finish (+ stops)."""
        cfg = self.cfg
        best_j, best_cap, best_cost = np.inf, 1.0, cost
        for c in sorted(cfg.speed_caps, reverse=True):
            fc, sc = self.simulate(
                traj,
                self.tau,
                self.scale,
                max_time=cfg.cap_eval_time,
                step=0.1,
                cap=c,
                cap_time=cfg.cap_time if c < 1.0 else 0.0,
            )
            j = fc + cfg.stop_weight * sc
            if j < best_j - 1e-9:
                best_j, best_cap = j, c
        self.speed_cap = best_cap
        return best_cost

    def _supervise(self, t: float) -> None:
        """Predictive layer: replan (and, if proactive, scale speed) when held up."""
        cfg, traj = self.cfg, self.traj
        assert traj is not None and self.goal is not None
        if not self.predictive or self.pending is not None:
            return
        if not self.human_near(t):
            self.speed_cap = 1.0
            return
        if t - self._last_check < cfg.replan_period - 1e-9:
            return
        if not self.proactive and t - self._last_replan < cfg.min_replan_interval:
            return
        self._last_check = t
        t0 = time.perf_counter()
        cost, stop = self.simulate(traj, self.tau, self.scale)
        free = self.predicted_finish(traj, self.tau, self.scale, with_human=False)
        if cost - free <= cfg.delay_threshold:
            self.speed_cap = 1.0
            self.monitor_times.append(time.perf_counter() - t0)
            return
        if self.proactive and len(cfg.speed_caps) > 1:
            cost = self._choose_cap(traj, cost, stop)
        if t - self._last_replan < cfg.min_replan_interval or cost - free <= cfg.delay_threshold:
            self.monitor_times.append(time.perf_counter() - t0)
            return
        self._last_replan = t
        t_brake = self.scale * cfg.brake_time
        tau_stop = min(self.tau + 0.5 * self.scale * t_brake, traj.duration)
        q_stop = traj.sample(tau_stop)[0]
        check = self._check_cost(traj, self.tau, self.scale)
        better = self.choose(q_stop, self.goal, t_brake, cost - cfg.min_gain, check)
        ptime = time.perf_counter() - t0
        self.plan_times.append(ptime)
        if better is not None:
            self.n_replans += 1
            self.pending, self.braking = better, True
            # planning latency: the arm cannot switch before the planner has finished
            self.hold_left = max(ptime - t_brake, 0.0) if cfg.simulate_latency else 0.0

    def step(self, t: float, dt: float | None = None) -> int:
        """Compute this control step's speed scale and commanded velocity; returns a status."""
        cfg = self.cfg
        dt = cfg.dt if dt is None else dt
        self._now = t
        self.qd_cmd = np.zeros_like(self.q)
        if self.traj is None:
            return IDLE
        present = self.present(t)
        for h in range(len(self.trackers)):
            if h not in present:
                self.world.set_human(None, h)
        self._supervise(t)
        traj = self.traj
        _, qd_nom, _ = traj.sample(self.tau)
        s_ssm, _, _ = self.world.ssm_scale(self.q, qd_nom, self._velocities(t), self.v_margin)
        anticipating = False
        if self.braking:
            target = max(self.scale - dt / cfg.brake_time, 0.0)
        else:
            target = min(self.scale + cfg.ramp_rate * dt, 1.0)
            if self.speed_cap < 1.0:
                capped = min(target, max(self.speed_cap, self.scale - dt / cfg.brake_time))
                anticipating = capped < target - 1e-12
                target = capped
        protective = s_ssm < cfg.stop_threshold
        self.scale = 0.0 if protective else min(target, s_ssm)
        status = MOVING
        if protective:
            status = PROTECTIVE_STOP
            self.n_stops += 0 if self._stopped else 1
            self.stop_time += dt
        elif self.braking:
            status = REPLAN_BRAKE
        elif s_ssm < target:
            status = SLOWED
            self.slow_time += dt
        elif anticipating:
            status = ANTICIPATE
            self.anticipate_time += dt
        self._stopped = protective
        if self.pending is not None and self.scale <= 0.0 and not protective:
            if self.hold_left > 0.0:
                self.hold_left -= dt
            else:  # at rest: switch to the replanned path
                if float(np.max(np.abs(self.pending.waypoints[0] - self.q))) > 1e-9:
                    # the SSM layer stopped the arm short of the predicted stop point:
                    # replan from where it actually is (it is at rest)
                    assert self.goal is not None
                    t0 = time.perf_counter()
                    cost = self.predicted_finish(traj, self.tau, 0.0)
                    self.pending = self.choose(
                        self.q, self.goal, 0.0, cost, self._check_cost(traj, self.tau, 0.0)
                    )
                    self.plan_times.append(time.perf_counter() - t0)
                if self.pending is not None:
                    self.traj, self.tau, self.switched = self.pending, 0.0, True
                    _, qd_nom, _ = self.traj.sample(self.tau)
                self.pending, self.braking = None, False
        self.qd_cmd = qd_nom * self.scale
        return status

    def advance(self, dt: float | None = None) -> bool:
        """Integrate the commanded motion; ``True`` when the trajectory has finished."""
        if self.traj is None:
            return False
        dt = self.cfg.dt if dt is None else dt
        self.tau = min(self.tau + self.scale * dt, self.traj.duration)
        self.q = self.traj.sample(self.tau)[0]
        if self.tau >= self.traj.duration - 1e-12 and self.pending is None:
            self.stop()
            return True
        return False


class StationTask:
    """Every station needs ``visits`` operations (one per visit), in any order.

    A visit must move the arm: the same station is never visited twice in a row
    (each operation is a new part brought in), unless nothing else is left.
    ``fixed_order`` is the shortest human-free order (dynamic programming over
    the remaining visit counts, ties to the lower station index); without people
    the dynamic order equals it, so reordering can only gain from the people.
    """

    REPEAT_PENALTY = 10.0  # a forced same-station repeat is avoided whenever possible

    def __init__(self, visits: int, arm_vel: Vec, arm_acc: Vec) -> None:
        self.poses = [*STATIONS, STATION_HOME]
        n = len(STATIONS)
        self.home = self.cur = n
        self.counts = [visits] * n
        self.dur = np.zeros((n + 1, n + 1), dtype=np.float64)
        for i in range(n + 1):
            for j in range(n + 1):
                if i != j:
                    tr = time_parameterize([self.poses[i], self.poses[j]], arm_vel, arm_acc)
                    self.dur[i, j] = tr.duration
        self._memo: dict[tuple[int, tuple[int, ...]], tuple[float, int | None]] = {}
        self.fixed_order: list[int] = []
        cur, counts = self.home, tuple(self.counts)
        while sum(counts):
            nxt = self._best(cur, counts)[1]
            assert nxt is not None
            self.fixed_order.append(nxt)
            counts = self._minus(counts, nxt)
            cur = nxt

    @staticmethod
    def _minus(counts: tuple[int, ...], i: int) -> tuple[int, ...]:
        return tuple(c - (k == i) for k, c in enumerate(counts))

    def _allowed(self, cur: int, counts: tuple[int, ...]) -> list[int]:
        left = [i for i, c in enumerate(counts) if c > 0]
        return [i for i in left if i != cur] or left

    def _best(self, cur: int, counts: tuple[int, ...]) -> tuple[float, int | None]:
        """(human-free travel time of the best order for ``counts`` from ``cur``, first stop)."""
        if not sum(counts):
            return 0.0, None
        key = (cur, counts)
        if key not in self._memo:
            best: tuple[float, int | None] = (np.inf, None)
            for i in self._allowed(cur, counts):
                c = float(self.dur[cur, i]) + self._best(i, self._minus(counts, i))[0]
                c += self.REPEAT_PENALTY * (i == cur)
                if c < best[0] - 1e-9:
                    best = (c, i)
            self._memo[key] = best
        return self._memo[key]

    def tour_cost(self, start: int, counts: tuple[int, ...]) -> float:
        """Human-free travel time of the best order (repeat penalties included)."""
        return self._best(start, counts)[0]

    def options(self) -> tuple[list[int], list[float], list[int | None]]:
        """Candidate next stations (the best human-free one first), the rest-of-task cost
        after each, and the station the best rest-of-task order continues with."""
        counts = tuple(self.counts)
        cands = self._allowed(self.cur, counts)
        first = self._best(self.cur, counts)[1]
        cands.sort(key=lambda i: i != first)
        rest = [self._best(i, self._minus(counts, i))[0] for i in cands]
        nxt = [self._best(i, self._minus(counts, i))[1] for i in cands]
        return cands, rest, nxt

    def take(self, i: int) -> None:
        self.counts[i] -= 1
        self.cur = i

    @property
    def done(self) -> bool:
        return not any(self.counts)


class HRISimulation:
    """One benchmark episode: the arm works through its task while scripted people walk."""

    def __init__(self, cfg: HRIConfig, world: HRIWorld | None = None) -> None:
        if cfg.mode not in MODES:
            raise ValueError(f"unknown mode {cfg.mode!r}; choose from {MODES}")
        self.cfg = cfg
        self.n_pred_per_human = int(round(cfg.horizon / cfg.pred_step)) + 1
        self.world = world or HRIWorld(n_pred=MAX_HUMANS * self.n_pred_per_human)

    def run(
        self, human: HumanPath | list[HumanPath], seed: int = 0, record: bool = False
    ) -> EpisodeResult:
        cfg, w = self.cfg, self.world
        humans = [human] if isinstance(human, HumanPath) else list(human)
        if len(humans) > w.n_humans:
            raise ValueError(f"{len(humans)} people but the world models {w.n_humans}")
        stations = cfg.task == "stations"
        task = StationTask(max(cfg.cycles // 2, 1), w.arm.max_velocity, w.arm.max_acceleration)
        fixed = list(task.fixed_order)
        q0 = STATION_HOME if stations else TASK_A
        ctl = HRIController(cfg, w, q0, seed=seed)
        shuttle_goals = [TASK_B, TASK_A] * cfg.cycles
        reorder = stations and ctl.proactive and cfg.reorder
        dwell = cfg.station_dwell if stations else cfg.dwell
        leg, dwell_left = 0, 0.0
        violations = 0
        min_sep = min_sep_moving = min_margin = np.inf
        keys = ("t", "q", "human", "humans", "scale", "status", "pred")
        logs: dict[str, list[Vec]] = {k: [] for k in keys}
        done_time, success = cfg.max_time, False
        for k in range(int(cfg.max_time / cfg.dt)):
            t = k * cfg.dt
            v_true = np.zeros((w.n_humans, 3), dtype=np.float64)
            for i, hp in enumerate(humans):
                ctl.observe_human(hp.position(t), t, i)  # ideal tracking; velocity is estimated
                v_true[i] = hp.velocity(t)
            if not ctl.busy and dwell_left <= 0.0:
                if task.done if stations else leg >= len(shuttle_goals):
                    success, done_time = True, t
                    break
                if stations:
                    opts, rest, nxt = task.options()
                    if not reorder:  # baseline: the fixed (human-free optimal) order
                        opts = [fixed[leg]]
                    i = 0
                    if reorder:
                        exits = [None if n is None else task.poses[n] for n in nxt]
                        poses = [task.poses[o] for o in opts]
                        i = ctl.choose_next(poses, rest, t, exits, cfg.station_dwell)
                    task.take(opts[i])
                    goal = task.poses[opts[i]]
                else:
                    goal = shuttle_goals[leg]
                if float(np.max(np.abs(goal - ctl.q))) < 1e-9:
                    leg, dwell_left = leg + 1, dwell  # same station again: work only
                elif ctl.plan_and_start(goal, t) is None:
                    break
            status = ctl.step(t)
            if status == IDLE:
                dwell_left -= cfg.dt

            # independent ground-truth check: true human velocity, commanded robot velocity
            sep = w.separation(ctl.q)
            min_sep = min(min_sep, sep)
            if float(np.max(np.abs(ctl.qd_cmd))) > 1e-9:
                min_sep_moving = min(min_sep_moving, sep)
                _, _, margin = w.ssm_scale(ctl.q, ctl.qd_cmd, v_true)
                min_margin = min(min_margin, margin)
                violations += int(margin < -1e-9)

            if record:
                near = ctl.predictive and ctl.human_near(t)
                pred = np.tile(PARK, (w.n_pred, 1))
                if near:
                    pp = ctl.predict()[: w.n_pred]
                    pred[: len(pp)] = pp
                logs["t"].append(np.array([t], dtype=np.float64))
                logs["q"].append(ctl.q.copy())
                logs["human"].append(humans[0].position(t))
                logs["humans"].append(np.array([hp.position(t) for hp in humans]))
                logs["scale"].append(np.array([ctl.scale], dtype=np.float64))
                logs["status"].append(np.array([status], dtype=np.float64))
                logs["pred"].append(pred)

            if ctl.advance():
                leg, dwell_left = leg + 1, dwell

        log = {k: np.asarray(v, dtype=np.float64) for k, v in logs.items()} if record else {}
        return EpisodeResult(
            cfg.mode,
            humans[0].kind,
            seed,
            success,
            done_time,
            ctl.n_stops,
            ctl.stop_time,
            ctl.slow_time,
            float(min_sep),
            float(min_sep_moving),
            float(min_margin),
            violations,
            ctl.n_replans,
            ctl.plan_times,
            ctl.monitor_times,
            cfg.task,
            ctl.n_reorders,
            ctl.anticipate_time,
            cfg.effective_predictor if ctl.predictive else "",
            log,
        )


def clamp_range(points: Vec, min_range: float) -> Vec:
    """Push predicted human positions out to ``min_range`` from the robot base axis."""
    out = np.array(points, dtype=np.float64)
    r = np.linalg.norm(out[:, :2], axis=1)
    close = (r < min_range) & (r > 1e-9)
    out[close, :2] *= (min_range / r[close])[:, None]
    return out


def run_episode(
    mode: str, scenario: str, seed: int, record: bool = False, **cfg_kwargs: object
) -> EpisodeResult:
    sim = HRISimulation(HRIConfig(mode=mode, **cfg_kwargs))  # type: ignore[arg-type]
    return sim.run(make_humans(scenario, seed), seed=seed, record=record)
