"""Short-horizon human motion predictors beyond constant velocity.

Two predictors complement the constant-velocity ones in :mod:`arm_planner.hri`:

* :class:`IntentPredictor` (goal-directed / intention-aware). The cell has a map of
  places a person walks to (workbenches, racks, doors). From the walking
  direction over the last 0.6 s it infers which of them the person is heading
  to; a generic "bench edge straight ahead" goal covers places not on the map.
  The person is then predicted to walk to that goal at the current speed and
  decelerate to a stop there (gait model: a person needs about ``stop_window``
  seconds to stop). If no goal explains the walking direction the caller falls
  back to the braking-aware constant-velocity model.
* :class:`RidgePredictor` (learned). A ridge regression from the last 1 s of
  motion, expressed in the polar frame of the cell (radial / tangential to the
  robot base), plus range features, to the displacement over the next
  0.1 ... 1.0 s. It is trained on scripted walks of *training* seeds only
  (``scripts/train_predictor.py``); evaluation uses held-out seeds.

Both work on a position history ``(times, xy)`` sampled at the control rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Vec = NDArray[np.float64]

HIST_STEP = 0.1  # history / prediction sampling [s]
HIST_LEN = 10  # 1.0 s of history
PRED_LEN = 10  # 1.0 s of prediction
_RBF_CENTERS = np.array([0.9, 1.2, 1.5, 1.8, 2.2, 2.6, 3.0], dtype=np.float64)
_RBF_WIDTH = 0.2
WEIGHTS_FILE = Path(__file__).with_name("data") / "ridge_predictor.npz"


# ------------------------------------------------------------------ intent model
def _stop_profile(v0: float, dist: float, tau: float, window: float) -> tuple[float, float]:
    """Arc length and speed after ``tau`` s for walking ``dist`` m and stopping there.

    Cruise at ``v0`` and brake linearly over ``window`` s (covering ``v0 window/2`` m);
    if the goal is closer than that, brake uniformly to stop exactly at the goal.
    """
    if dist <= 1e-9 or v0 <= 1e-9:
        return 0.0, 0.0
    brake_dist = 0.5 * v0 * window
    if dist <= brake_dist:
        a = v0 * v0 / (2.0 * dist)
        t_stop = v0 / a
        tt = min(tau, t_stop)
        return v0 * tt - 0.5 * a * tt * tt, max(v0 - a * tau, 0.0)
    t1 = (dist - brake_dist) / v0
    if tau <= t1:
        return v0 * tau, v0
    a = v0 / window
    tt = min(tau - t1, window)
    return dist - brake_dist + v0 * tt - 0.5 * a * tt * tt, max(v0 - a * (tau - t1), 0.0)


def _ray_circle(p: Vec, u: Vec, r: float) -> Vec | None:
    """First intersection of the ray ``p + s u`` (s > 0) with the circle |x| = r."""
    b = float(p @ u)
    c = float(p @ p) - r * r
    disc = b * b - c
    if disc < 0.0:
        return None
    s = -b - np.sqrt(disc)
    if s <= 0.0:
        return None
    return np.asarray(p + s * u, dtype=np.float64)


def _angle(a: Vec, b: Vec) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return np.pi
    return float(np.arccos(np.clip(float(a @ b) / (na * nb), -1.0, 1.0)))


@dataclass
class IntentPredictor:
    """Infer the walking goal from the recent heading; predict walk-and-stop at it.

    ``goals`` are map locations (xy). A map goal is a candidate when it lies ahead
    on the current walking line - lateral offset below ``lat_tol + lat_slope *
    distance`` - and the walking direction over the last 0.6 s (three 0.2 s
    windows) points at it within ``max_angle`` (RMS). The nearest candidate wins:
    people stop at the first place on their line. Without a map goal, a person
    heading towards the robot (within ~45 deg) is predicted to stop at the bench
    edge (``edge_range``) straight ahead. Otherwise ``None`` (caller falls back).
    """

    goals: Vec
    edge_range: float = 0.95
    max_angle: float = 0.35
    lat_tol: float = 0.06
    lat_slope: float = 0.04
    edge_cos: float = 0.7
    stop_window: float = 0.5
    min_goal_dist: float = 0.15

    def infer(self, times: Vec, xy: Vec, speed: float) -> Vec | None:
        """Most likely goal (xy) given the position history, or ``None``."""
        if len(times) < 2 or speed < 1e-9:
            return None
        t_now = float(times[-1])
        p = xy[-1]
        samples = [
            np.array([np.interp(t_now - k * 0.2, times, xy[:, j]) for j in range(2)])
            for k in (3, 2, 1, 0)
        ]
        segs = [(samples[i], samples[i + 1] - samples[i]) for i in range(3)]
        segs = [(a, d) for a, d in segs if float(np.linalg.norm(d)) > 0.02]
        if not segs:
            return None
        u = segs[-1][1] / float(np.linalg.norm(segs[-1][1]))
        best, best_along = None, np.inf
        for g in np.asarray(self.goals, dtype=np.float64).reshape(-1, 2):
            rel = g - p
            along = float(u @ rel)
            if along <= self.min_goal_dist or along >= best_along:
                continue
            lat = abs(float(u[0] * rel[1] - u[1] * rel[0]))
            if lat > self.lat_tol + self.lat_slope * along:
                continue
            errs = [_angle(d, g - a) for a, d in segs]
            if float(np.sqrt(np.mean(np.square(errs)))) < self.max_angle:
                best, best_along = g.copy(), along
        if best is not None:
            return best
        r = float(np.linalg.norm(p))
        if r > 1e-9 and -float(u @ p) / r > self.edge_cos:
            return _ray_circle(p, u, self.edge_range)
        return None

    def state_at(self, p: Vec, goal: Vec, speed: float, tau: float) -> tuple[Vec, Vec]:
        """Predicted (xy, vxy) after ``tau`` s walking from ``p`` to ``goal``."""
        d = goal - p
        dist = float(np.linalg.norm(d))
        if dist < 1e-9:
            return p.copy(), np.zeros(2, dtype=np.float64)
        u = d / dist
        s, v = _stop_profile(speed, dist, tau, self.stop_window)
        return np.asarray(p + s * u, dtype=np.float64), np.asarray(v * u, dtype=np.float64)


# ------------------------------------------------------------------ learned model
def _polar_frame(p: Vec) -> Vec:
    """Rows: radial and tangential unit vectors at ``p`` (2x2 rotation)."""
    r = float(np.linalg.norm(p))
    e_r = p / r if r > 1e-9 else np.array([1.0, 0.0], dtype=np.float64)
    return np.array([e_r, [-e_r[1], e_r[0]]], dtype=np.float64)


def features(history: Vec, p: Vec) -> Vec:
    """Feature vector from ``history`` = positions at t-0.1, ..., t-1.0 s (rows) and ``p``."""
    rot = _polar_frame(p)
    rel = (history - p) @ rot.T  # (HIST_LEN, 2) in the polar frame
    v = -rel[0] / HIST_STEP  # current velocity (radial, tangential)
    r = float(np.linalg.norm(p))
    rbf = np.exp(-0.5 * ((r - _RBF_CENTERS) / _RBF_WIDTH) ** 2)
    return np.concatenate(
        [rel.ravel(), [1.0, r], rbf, rbf * v[0], rbf * v[1], [v[0] * abs(v[0]), v[1] * abs(v[1])]]
    ).astype(np.float64)


def history_at(times: Vec, xy: Vec, t: float) -> Vec:
    """Positions at t - 0.1 k (k = 1..HIST_LEN), held at the oldest sample."""
    tk = t - HIST_STEP * np.arange(1, HIST_LEN + 1, dtype=np.float64)
    out = np.stack([np.interp(tk, times, xy[:, 0]), np.interp(tk, times, xy[:, 1])], axis=1)
    return np.asarray(out, dtype=np.float64)


@dataclass
class RidgePredictor:
    """Linear (ridge) map from :func:`features` to the next 1 s of displacements."""

    weights: Vec  # (n_features, 2 * PRED_LEN)

    def predict(self, history: Vec, p: Vec) -> Vec:
        """Predicted positions at t + 0.1 k, k = 1..PRED_LEN (rows, xy)."""
        y = features(history, p) @ self.weights
        rel = y.reshape(PRED_LEN, 2)
        return np.asarray(p + rel @ _polar_frame(p), dtype=np.float64)

    @staticmethod
    def fit(feats: Vec, targets: Vec, l2: float = 1e-2) -> RidgePredictor:
        n = feats.shape[1]
        a = feats.T @ feats + l2 * len(feats) * np.eye(n, dtype=np.float64)
        w = np.linalg.solve(a, feats.T @ targets)
        return RidgePredictor(np.asarray(w, dtype=np.float64))

    def save(self, path: Path = WEIGHTS_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, weights=self.weights)

    @staticmethod
    def load(path: Path = WEIGHTS_FILE) -> RidgePredictor:
        with np.load(path) as f:
            return RidgePredictor(np.asarray(f["weights"], dtype=np.float64))


def training_samples(
    times: Vec, xy: Vec, sense_range: float = 3.0, stride: float = 0.1
) -> tuple[Vec, Vec]:
    """(features, polar-frame target displacements) sampled along one walk."""
    feats, targets = [], []
    t_end = float(times[-1]) - HIST_STEP * PRED_LEN
    for t in np.arange(HIST_STEP * HIST_LEN, t_end, stride):
        p = np.array([np.interp(t, times, xy[:, 0]), np.interp(t, times, xy[:, 1])])
        if float(np.linalg.norm(p)) > sense_range:
            continue
        tf = t + HIST_STEP * np.arange(1, PRED_LEN + 1, dtype=np.float64)
        fut = np.stack([np.interp(tf, times, xy[:, 0]), np.interp(tf, times, xy[:, 1])], axis=1)
        feats.append(features(history_at(times, xy, float(t)), p))
        targets.append(((fut - p) @ _polar_frame(p).T).ravel())
    n = 2 * HIST_LEN + 2 + 3 * len(_RBF_CENTERS) + 2
    if not feats:
        return np.zeros((0, n), dtype=np.float64), np.zeros((0, 2 * PRED_LEN), dtype=np.float64)
    return np.array(feats, dtype=np.float64), np.array(targets, dtype=np.float64)


_CACHE: dict[str, RidgePredictor] = {}


def default_ridge() -> RidgePredictor:
    """The shipped weights (``data/ridge_predictor.npz``), trained on seeds >= 1000."""
    if "default" not in _CACHE:
        _CACHE["default"] = RidgePredictor.load()
    return _CACHE["default"]
