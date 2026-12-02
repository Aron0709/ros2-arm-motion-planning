"""Time parameterization of piecewise-linear joint paths under vel/acc limits.

Each straight joint-space segment is executed with a synchronized trapezoidal
(or triangular) velocity profile in the path parameter, starting and ending at
rest. Because the geometric path has corners (non-differentiable at waypoints),
stopping at every waypoint is the only way to follow it *exactly* with bounded
acceleration; after shortcut smoothing there are typically only a few waypoints.
The per-segment profile is time-optimal for that segment: the path speed is
limited by the joint that saturates first in velocity or acceleration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class _Segment:
    q0: NDArray[np.float64]
    direction: NDArray[np.float64]  # unit-free: q(s) = q0 + s * direction, s in [0, 1]
    t0: float
    duration: float
    v_peak: float  # in ds/dt
    acc: float  # in ds/dt^2
    t_acc: float


@dataclass
class Trajectory:
    segments: list[_Segment]
    waypoints: NDArray[np.float64]

    @property
    def duration(self) -> float:
        if not self.segments:
            return 0.0
        last = self.segments[-1]
        return last.t0 + last.duration

    def _seg_state(self, seg: _Segment, t: float) -> tuple[float, float, float]:
        """(s, ds, dds) of the path parameter at local time t."""
        t = min(max(t, 0.0), seg.duration)
        a, v, ta, T = seg.acc, seg.v_peak, seg.t_acc, seg.duration
        if T == 0.0:
            return 1.0, 0.0, 0.0
        if t < ta:
            return 0.5 * a * t * t, a * t, a
        if t <= T - ta:
            return 0.5 * a * ta * ta + v * (t - ta), v, 0.0
        tr = T - t
        return 1.0 - 0.5 * a * tr * tr, a * tr, -a

    def sample(
        self, t: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Position, velocity and acceleration at time ``t``."""
        if not self.segments:
            z = np.zeros_like(self.waypoints[0])
            return self.waypoints[0].copy(), z, z
        t = min(max(t, 0.0), self.duration)
        seg = self.segments[-1]
        for cand in self.segments:
            if t <= cand.t0 + cand.duration:
                seg = cand
                break
        s, ds, dds = self._seg_state(seg, t - seg.t0)
        return seg.q0 + s * seg.direction, ds * seg.direction, dds * seg.direction

    def sample_uniform(
        self, dt: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Arrays (times, q, qd, qdd) sampled every ``dt`` seconds, end time included."""
        n = max(int(np.ceil(self.duration / dt)), 1)
        times = np.linspace(0.0, self.duration, n + 1, dtype=np.float64)
        out = [self.sample(t) for t in times]
        return (
            times,
            np.array([o[0] for o in out]),
            np.array([o[1] for o in out]),
            np.array([o[2] for o in out]),
        )


def time_parameterize(
    waypoints: list[NDArray[np.float64]] | NDArray[np.float64],
    max_velocity: NDArray[np.float64],
    max_acceleration: NDArray[np.float64],
) -> Trajectory:
    wp = np.asarray(waypoints, dtype=float)
    vmax = np.asarray(max_velocity, dtype=float)
    amax = np.asarray(max_acceleration, dtype=float)
    segments: list[_Segment] = []
    t = 0.0
    for q0, q1 in zip(wp[:-1], wp[1:]):
        d = q1 - q0
        moving = np.abs(d) > 1e-12
        if not np.any(moving):
            continue
        # limits on ds/dt and d2s/dt2 so that every joint respects its own limits
        v_s = float(np.min(vmax[moving] / np.abs(d[moving])))
        a_s = float(np.min(amax[moving] / np.abs(d[moving])))
        if v_s * v_s / a_s >= 1.0:  # triangular: never reaches v_s
            t_acc = float(np.sqrt(1.0 / a_s))
            v_peak = a_s * t_acc
            dur = 2.0 * t_acc
        else:
            t_acc = v_s / a_s
            v_peak = v_s
            dur = 2.0 * t_acc + (1.0 - v_s * t_acc) / v_s
        segments.append(_Segment(q0.copy(), d, t, dur, v_peak, a_s, t_acc))
        t += dur
    return Trajectory(segments, wp)
