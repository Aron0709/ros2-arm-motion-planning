"""A human walking into the workspace: SSM stop-and-go vs prediction-aware replanning.

Two controllers execute the same pick-and-place task (the arm shuttles between
two task poses) while a simulated human (a vertical capsule driven as a MuJoCo
mocap body) walks through the cell along a scripted path:

* ``"ssm"`` - the baseline. The arm follows its nominal (human-agnostic)
  trajectory and a speed & separation monitoring (SSM) layer after ISO/TS 15066
  scales its speed along the path, down to a protective stop.
* ``"predictive"`` - the same SSM layer stays in place as the safety layer, but
  the planner predicts the human (constant velocity over a short horizon),
  checks the remaining trajectory against the predicted occupancy and replans
  around it before the SSM layer has to intervene.

The SSM layer is identical in both modes, so the comparison isolates what
prediction buys: cycle time and protective stops, with the separation limit
enforced (and independently re-checked against ground truth) in both.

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

SCENARIOS = ("crossing", "approach", "wander")
MODES = ("ssm", "predictive")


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
    else:
        raise ValueError(f"unknown scenario {kind!r}; choose from {SCENARIOS}")
    path.kind = kind
    return path


@dataclass
class HumanTracker:
    """Finite-difference velocity estimate and a short-horizon motion predictor.

    ``predictor="cv"`` is plain constant velocity. ``predictor="cv_brake"`` (the
    default) also estimates the along-track acceleration over the last
    ``accel_window`` seconds: a human who is clearly slowing down is predicted to
    keep braking and stop, instead of walking on at the current speed. Speeds
    below ``deadband`` count as standing (filters sway and estimator noise).
    """

    predictor: str = "cv_brake"
    deadband: float = 0.3
    accel_window: float = 0.2
    position: Vec | None = None
    velocity: Vec = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    stamp: float = -1.0
    _history: list[tuple[float, Vec]] = field(default_factory=list)

    def update(self, p: Vec, t: float) -> None:
        p = np.asarray(p, dtype=np.float64)
        if self.position is not None and t > self.stamp:
            v = (p - self.position) / (t - self.stamp)
            v[2] = 0.0
            self.velocity = v
            self._history.append((t, v))
            while len(self._history) > 2 and t - self._history[1][0] >= self.accel_window:
                self._history.pop(0)
        self.position = p.copy()
        self.stamp = t

    def along_track(self) -> tuple[Vec, float, float]:
        """(unit direction, speed, along-track acceleration) used for prediction."""
        speed = float(np.linalg.norm(self.velocity))
        if speed < self.deadband:
            return np.zeros(3, dtype=np.float64), 0.0, 0.0
        u = self.velocity / speed
        acc = 0.0
        if self.predictor == "cv_brake" and len(self._history) >= 2:
            t0, v0 = self._history[0]
            if self.stamp - t0 > 1e-9:
                acc = float(u @ (self.velocity - v0)) / (self.stamp - t0)
            acc = min(acc, 0.0)  # only braking is extrapolated
        return u, speed, acc

    def state_at(self, tau: float) -> tuple[Vec, Vec]:
        """Predicted (position, velocity) ``tau`` seconds ahead."""
        assert self.position is not None
        u, v, a = self.along_track()
        if a < -1e-9:
            tau = min(tau, v / -a)  # stops after braking to zero
        s = v * tau + 0.5 * a * tau * tau
        return self.position + s * u, max(v + a * tau, 0.0) * u

    def predicted_velocity(self) -> Vec:
        return self.state_at(0.0)[1]

    def predict(self, horizon: float, step: float) -> Vec:
        """Predicted positions at 0, step, ..., horizon (rows)."""
        k = np.arange(int(round(horizon / step)) + 1, dtype=np.float64) * step
        return np.array([self.state_at(float(x))[0] for x in k], dtype=np.float64)


# ------------------------------------------------------------------------- world
def build_hri_model(
    n_pred: int, *, scene: Scene | None = None, visual: bool = False
) -> mujoco.MjModel:
    """UR5e + floor + the human capsule + ``n_pred`` predicted-occupancy capsules.

    All human capsules are mocap bodies. The true human never generates contacts
    (it is only used for distance queries); the predicted capsules collide with the
    robot and their geom margin encodes the inflation used for planning.
    """
    spec = base_spec(visual=visual)
    if scene is not None:
        add_obstacles(spec, scene)
    for i in range(n_pred + 1):
        name = "human" if i == 0 else f"pred_{i - 1}"
        body = spec.worldbody.add_body()
        body.name = name
        body.mocap = True
        body.pos = PARK
        g = body.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        g.size = np.array([HUMAN_RADIUS, HUMAN_HALF_HEIGHT, 0.0], dtype=np.float64)
        g.contype = 0
        g.conaffinity = 0 if i == 0 else 1
        g.group = 1 if i == 0 else 3
        g.rgba = np.array([0.95, 0.75, 0.2, 1.0]) if i == 0 else np.array([0.3, 0.6, 1.0, 0.12])
    return spec.compile()


class HRIWorld:
    """Collision checking, separation distances and SSM scaling with a human present."""

    def __init__(
        self,
        n_pred: int = 11,
        ssm: SSMParams | None = None,
        arm: ArmSpec | None = None,
        scene: Scene | None = None,
    ) -> None:
        self.ssm = ssm or SSMParams()
        self.checker = CollisionChecker(None, arm)
        m = build_hri_model(n_pred, scene=scene)
        self.checker.model = m
        self.checker.data = mujoco.MjData(m)
        self.model, self.data = m, self.checker.data
        self.arm = self.checker.arm
        self.n_pred = n_pred
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "human")
        self.human_geom = int(gid)
        self.human_mocap = int(m.body_mocapid[m.geom_bodyid[gid]])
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
    def set_human(self, p: Vec | None) -> None:
        self.data.mocap_pos[self.human_mocap] = PARK if p is None else p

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
        """Minimum distance (m) between any robot collision geom and the human capsule."""
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        return min(self._dist(g) for g in self.robot_geoms)

    def _dist(self, g: int, distmax: float = 10.0) -> float:
        return float(
            mujoco.mj_geomDistance(self.model, self.data, g, self.human_geom, distmax, self._fromto)
        )

    def ssm_scale(
        self, q: Vec, qd_nominal: Vec, v_human: Vec, v_margin: float = 0.0
    ) -> tuple[float, float, float]:
        """SSM speed scale for moving at ``s * qd_nominal`` from ``q``.

        ``v_margin`` is added to the human's directed speed. The controller passes
        ``HUMAN_MAX_ACCEL * dt``: the finite-difference velocity lags the true one by
        at most that much, so the true directed speed can never exceed the one used.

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
        for g in self.robot_geoms:
            dist = self._dist(g)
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
        return scale, float(sep), float(margin)

    def occupancy_free(self, q: Vec) -> bool:
        return self.checker.is_free(q)


# -------------------------------------------------------------------- simulation
@dataclass(frozen=True)
class HRIConfig:
    mode: str = "ssm"
    dt: float = 0.02  # control period [s]
    cycles: int = 4  # A->B->A round trips
    dwell: float = 0.4  # gripper time at each task pose [s]
    horizon: float = 1.0  # occupancy prediction horizon used for planning [s]
    pred_step: float = 0.1
    predictor: str = "cv_brake"  # "cv" (constant velocity) or "cv_brake" (see HumanTracker)
    cost_horizon: float = 1.5  # trust the constant-velocity prediction this long when scoring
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
    log: dict[str, Vec] = field(default_factory=dict)

    def row(self) -> dict[str, float | int | str | bool]:
        pt = np.asarray(self.plan_times, dtype=np.float64)
        mt = np.asarray(self.monitor_times, dtype=np.float64)
        return {
            "mode": self.mode,
            "scenario": self.scenario,
            "seed": self.seed,
            "success": self.success,
            "cycle_time": round(self.cycle_time, 3),
            "n_stops": self.n_stops,
            "stop_time": round(self.stop_time, 3),
            "slow_time": round(self.slow_time, 3),
            "min_separation": round(self.min_separation, 4),
            "min_separation_moving": round(self.min_separation_moving, 4),
            "min_ssm_margin": round(self.min_ssm_margin, 4),
            "violations": self.violations,
            "n_replans": self.n_replans,
            "n_plans": len(self.plan_times),
            "plan_time_mean_ms": round(1e3 * float(pt.mean()), 2) if len(pt) else 0.0,
            "plan_time_max_ms": round(1e3 * float(pt.max()), 2) if len(pt) else 0.0,
            "monitor_time_mean_ms": round(1e3 * float(mt.mean()), 2) if len(mt) else 0.0,
            "monitor_time_max_ms": round(1e3 * float(mt.max()), 2) if len(mt) else 0.0,
        }


# status codes reported by HRIController.step
MOVING, SLOWED, PROTECTIVE_STOP, REPLAN_BRAKE, IDLE = 0, 1, 2, 3, 4


class HRIController:
    """Executes trajectories next to a human: SSM layer (+ prediction-aware replanning).

    Both modes share the SSM layer: every control step the path speed is scaled so
    that every robot geom keeps ``d >= S_p`` to the human (0 = protective stop).

    ``mode="predictive"`` adds, on top:

    1. The human is predicted (constant velocity, or braking-aware) over a short
       horizon.
    2. The current path is scored by *simulating the SSM layer* against that
       prediction: predicted time to finish, stops included.
    3. If the predicted SSM delay exceeds ``delay_threshold``, candidate paths are
       planned around the predicted occupancy (RRT-Connect + shortcutting for
       several horizons, plus retract-swing-extend paths), scored the same way,
       and the best is taken if it is predicted to finish ``min_gain`` sooner.
       The arm brakes along its current path (path-consistent), waits for the
       planner if it is still running, and switches paths at rest.

    The same class drives the offline benchmark (:class:`HRISimulation`) and the
    ROS 2 node's fake controller.
    """

    def __init__(
        self, cfg: HRIConfig, world: HRIWorld, q0: Vec, seed: int = 0, human_timeout: float = 0.5
    ) -> None:
        if cfg.mode not in MODES:
            raise ValueError(f"unknown mode {cfg.mode!r}; choose from {MODES}")
        self.cfg, self.world, self.ssm = cfg, world, world.ssm
        self.v_margin = HUMAN_MAX_ACCEL * cfg.dt
        self.tracker = HumanTracker(predictor=cfg.predictor)
        self.human_timeout = human_timeout
        self._human_stamp = -np.inf
        self.q: Vec = np.asarray(q0, dtype=np.float64).copy()
        self.qd_cmd: Vec = np.zeros_like(self.q)
        self.traj: Trajectory | None = None
        self.goal: Vec | None = None
        self.tau = self.scale = self.hold_left = 0.0
        self.pending: Trajectory | None = None
        self.braking = False
        self.switched = False  # set when a replanned path was started (cleared by the caller)
        self._last_check = self._last_replan = -np.inf
        self._stopped = False
        self._seed = seed
        self._nominal: dict[tuple[float, ...], Trajectory] = {}
        self.plan_times: list[float] = []
        self.monitor_times: list[float] = []
        self.n_replans = self.n_stops = 0
        self.stop_time = self.slow_time = 0.0

    @property
    def predictive(self) -> bool:
        return self.cfg.mode == "predictive"

    @property
    def busy(self) -> bool:
        return self.traj is not None

    # -- human input
    def observe_human(self, p: Vec, t: float) -> None:
        """Feed a measured human position (axis centre, world frame) taken at time ``t``."""
        p = np.asarray(p, dtype=np.float64)
        self.tracker.update(p, t)
        self.world.set_human(p)
        self._human_stamp = t

    def human_present(self, t: float) -> bool:
        return self.tracker.position is not None and t - self._human_stamp <= self.human_timeout

    def human_near(self, t: float) -> bool:
        if not self.human_present(t):
            return False
        assert self.tracker.position is not None
        return float(np.linalg.norm(self.tracker.position[:2])) < self.cfg.sense_range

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
        h = self.cfg.horizon if horizon is None else horizon
        return clamp_range(self.tracker.predict(h, self.cfg.pred_step), self.cfg.min_range)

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

    def predicted_finish(
        self,
        traj: Trajectory,
        tau: float,
        scale: float,
        t_offset: float = 0.0,
        max_time: float = 8.0,
        step: float = 0.05,
        with_human: bool = True,
    ) -> float:
        """Predicted time (from now) to finish ``traj`` under the SSM layer.

        Starts at path time ``tau`` with speed scale ``scale`` after ``t_offset``
        seconds and simulates the SSM scaling against the predicted human (held
        still after ``cost_horizon`` or at the bench edge). With
        ``with_human=False`` it returns the human-free reference (ramp-up only).
        """
        cfg, w, tracker = self.cfg, self.world, self.tracker
        assert tracker.position is not None
        saved = w.data.mocap_pos[w.human_mocap].copy()
        still = np.zeros(3, dtype=np.float64)
        t = 0.0
        while tau < traj.duration - 1e-9 and t < max_time:
            if with_human:
                p, vh = tracker.state_at(min(t_offset + t, cfg.cost_horizon))
                if t_offset + t >= cfg.cost_horizon or np.hypot(p[0], p[1]) < cfg.min_range:
                    vh = still
                w.set_human(clamp_range(p[None, :], cfg.min_range)[0])
                q, qd, _ = traj.sample(tau)
                s, _, _ = w.ssm_scale(q, qd, vh, self.v_margin)
            else:
                s = 1.0
            scale = 0.0 if s < cfg.stop_threshold else min(scale + cfg.ramp_rate * step, 1.0, s)
            tau += scale * step
            t += step
        w.data.mocap_pos[w.human_mocap] = saved
        return t_offset + t + max(traj.duration - tau, 0.0)

    def choose(self, start: Vec, goal: Vec, t_offset: float, incumbent: float) -> Trajectory | None:
        """Best candidate predicted to finish before ``incumbent``, else ``None``."""
        best, best_cost = None, incumbent
        for c in self.candidates(start, goal):
            cost = self.predicted_finish(c, 0.0, 0.0, t_offset)
            if cost < best_cost:
                best, best_cost = c, cost
        return best

    # -- execution
    def start(self, traj: Trajectory, goal: Vec, t: float) -> Trajectory:
        """Start executing ``traj`` (from the current, resting configuration).

        In predictive mode with a human nearby, a candidate around the predicted
        occupancy replaces ``traj`` if it is predicted to finish sooner. Returns
        the trajectory actually started.
        """
        self.goal = np.asarray(goal, dtype=np.float64).copy()
        if self.predictive and self.human_near(t):
            t0 = time.perf_counter()
            cost = self.predicted_finish(traj, 0.0, 0.0)
            free = self.predicted_finish(traj, 0.0, 0.0, with_human=False)
            if cost - free > self.cfg.delay_threshold:
                better = self.choose(self.q, self.goal, 0.0, cost - self.cfg.min_gain)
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
        self.qd_cmd = np.zeros_like(self.q)

    def _supervise(self, t: float) -> None:
        """Predictive layer: replan when the current path is predicted to be held up."""
        cfg, traj = self.cfg, self.traj
        assert traj is not None and self.goal is not None
        if (
            not self.predictive
            or self.pending is not None
            or not self.human_near(t)
            or t - self._last_check < cfg.replan_period - 1e-9
            or t - self._last_replan < cfg.min_replan_interval
        ):
            return
        self._last_check = t
        t0 = time.perf_counter()
        cost = self.predicted_finish(traj, self.tau, self.scale)
        free = self.predicted_finish(traj, self.tau, self.scale, with_human=False)
        if cost - free <= cfg.delay_threshold:
            self.monitor_times.append(time.perf_counter() - t0)
            return
        self._last_replan = t
        t_brake = self.scale * cfg.brake_time
        tau_stop = min(self.tau + 0.5 * self.scale * t_brake, traj.duration)
        q_stop = traj.sample(tau_stop)[0]
        better = self.choose(q_stop, self.goal, t_brake, cost - cfg.min_gain)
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
        self.qd_cmd = np.zeros_like(self.q)
        if self.traj is None:
            return IDLE
        if not self.human_present(t):
            self.world.set_human(None)
        self._supervise(t)
        traj = self.traj
        _, qd_nom, _ = traj.sample(self.tau)
        s_ssm, _, _ = self.world.ssm_scale(self.q, qd_nom, self.tracker.velocity, self.v_margin)
        if self.braking:
            target = max(self.scale - dt / cfg.brake_time, 0.0)
        else:
            target = min(self.scale + cfg.ramp_rate * dt, 1.0)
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
                    self.pending = self.choose(self.q, self.goal, 0.0, cost)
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


class HRISimulation:
    """One benchmark episode: the arm shuttles A -> B -> A ... while a scripted human walks."""

    def __init__(self, cfg: HRIConfig, world: HRIWorld | None = None) -> None:
        if cfg.mode not in MODES:
            raise ValueError(f"unknown mode {cfg.mode!r}; choose from {MODES}")
        self.cfg = cfg
        n_pred = int(round(cfg.horizon / cfg.pred_step)) + 1
        self.world = world or HRIWorld(n_pred=n_pred)

    def run(self, human: HumanPath, seed: int = 0, record: bool = False) -> EpisodeResult:
        cfg, w = self.cfg, self.world
        ctl = HRIController(cfg, w, TASK_A, seed=seed)
        goals = [TASK_B, TASK_A] * cfg.cycles
        n_pred = int(round(cfg.horizon / cfg.pred_step)) + 1
        leg, dwell_left = 0, 0.0
        violations = 0
        min_sep = min_sep_moving = min_margin = np.inf
        logs: dict[str, list[Vec]] = {k: [] for k in ("t", "q", "human", "scale", "status", "pred")}
        done_time, success = cfg.max_time, False
        for k in range(int(cfg.max_time / cfg.dt)):
            t = k * cfg.dt
            p_h, v_true = human.position(t), human.velocity(t)
            ctl.observe_human(p_h, t)  # ideal tracking (mocap); velocity is estimated
            if not ctl.busy and dwell_left <= 0.0:
                if leg >= len(goals):
                    success, done_time = True, t
                    break
                if ctl.plan_and_start(goals[leg], t) is None:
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
                logs["t"].append(np.array([t], dtype=np.float64))
                logs["q"].append(ctl.q.copy())
                logs["human"].append(p_h.copy())
                logs["scale"].append(np.array([ctl.scale], dtype=np.float64))
                logs["status"].append(np.array([status], dtype=np.float64))
                logs["pred"].append(ctl.predict() if near else np.tile(PARK, (n_pred, 1)))

            if ctl.advance():
                leg, dwell_left = leg + 1, cfg.dwell

        log = {k: np.asarray(v, dtype=np.float64) for k, v in logs.items()} if record else {}
        return EpisodeResult(
            cfg.mode,
            human.kind,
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
    mode: str, scenario: str, seed: int, record: bool = False, **cfg_kwargs: float | str
) -> EpisodeResult:
    sim = HRISimulation(HRIConfig(mode=mode, **cfg_kwargs))  # type: ignore[arg-type]
    return sim.run(make_scenario(scenario, seed), seed=seed, record=record)
