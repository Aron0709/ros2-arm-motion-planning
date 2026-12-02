"""Randomized shortcut smoothing for piecewise-linear joint-space paths."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from arm_planner.collision import CollisionChecker


def _interp(
    path: NDArray[np.float64], cum: NDArray[np.float64], s: float
) -> tuple[int, NDArray[np.float64]]:
    """Point at arc length ``s`` and the index of the segment it lies on."""
    i = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(path) - 2))
    seg = cum[i + 1] - cum[i]
    t = 0.0 if seg <= 0 else (s - cum[i]) / seg
    return i, path[i] + t * (path[i + 1] - path[i])


def prune_waypoints(
    path: list[NDArray[np.float64]], checker: CollisionChecker
) -> list[NDArray[np.float64]]:
    """Greedy pass: from each kept waypoint jump to the farthest directly reachable one."""
    if len(path) <= 2:
        return [p.copy() for p in path]
    out = [path[0].copy()]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not checker.edge_free(path[i], path[j]):
            j -= 1
        out.append(path[j].copy())
        i = j
    return out


def shortcut_smooth(
    path: list[NDArray[np.float64]],
    checker: CollisionChecker,
    iterations: int = 200,
    seed: int | None = None,
) -> list[NDArray[np.float64]]:
    """Random shortcutting (Geraerts & Overmars 2007 style) + greedy waypoint pruning.

    Each iteration picks two random points along the path (by arc length, not
    just at waypoints) and, if the straight joint-space segment between them is
    collision free, replaces the portion in between. Path length never increases.
    """
    rng = np.random.default_rng(seed)
    p = np.asarray(prune_waypoints(path, checker), dtype=float)
    for _ in range(iterations):
        if len(p) < 3:
            break
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        total = cum[-1]
        if total <= 1e-9:
            break
        s1, s2 = np.sort(rng.uniform(0.0, total, size=2))
        i1, q1 = _interp(p, cum, s1)
        i2, q2 = _interp(p, cum, s2)
        if i1 == i2:
            continue  # both on one straight segment: no gain
        if not checker.edge_free(q1, q2):
            continue
        new_len = np.linalg.norm(q2 - q1)
        old_len = s2 - s1
        if new_len >= old_len - 1e-9:
            continue
        p = np.vstack([p[: i1 + 1], q1, q2, p[i2 + 1 :]])
        # drop zero-length segments created when q1/q2 coincide with waypoints
        keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9])
        p = p[keep]
    return prune_waypoints(list(p), checker)
