"""End-to-end: plan -> shortcut -> time-parameterize -> verify."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from arm_planner.collision import CollisionChecker
from arm_planner.model import ArmSpec
from arm_planner.planners import PLANNERS, PlanResult
from arm_planner.planners.base import path_length
from arm_planner.scene import Scene
from arm_planner.smoothing import shortcut_smooth
from arm_planner.timing import Trajectory, time_parameterize


@dataclass
class PipelineResult:
    success: bool
    message: str
    raw: PlanResult
    smoothed_path: list[NDArray[np.float64]] = field(default_factory=list)
    trajectory: Trajectory | None = None
    smoothing_time: float = 0.0

    @property
    def raw_length(self) -> float:
        return path_length(self.raw.path)

    @property
    def smoothed_length(self) -> float:
        return path_length(self.smoothed_path)


def densify(
    path: list[NDArray[np.float64]] | NDArray[np.float64], max_step: float
) -> NDArray[np.float64]:
    """Insert points so that consecutive configurations differ by <= max_step (L-inf)."""
    p = np.asarray(path, dtype=float)
    out = [p[0]]
    for a, b in zip(p[:-1], p[1:]):
        n = max(int(np.ceil(np.max(np.abs(b - a)) / max_step)), 1)
        for i in range(1, n + 1):
            out.append(a + (b - a) * (i / n))
    return np.array(out)


def ee_path_length(
    checker: CollisionChecker, path: list[NDArray[np.float64]], max_step: float = 0.01
) -> float:
    """Cartesian length (m) of the end-effector trace along the joint path."""
    pts = np.array([checker.ee_position(q) for q in densify(path, max_step)])
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def min_clearance(
    checker: CollisionChecker, path: list[NDArray[np.float64]], max_step: float = 0.005
) -> float:
    """Minimum robot-obstacle distance (m) along the path, checked every ``max_step`` rad.

    This is 4x finer than the default planning resolution, so it independently
    verifies the discretized edge checks used during planning.
    """
    return float(min(checker.clearance(q) for q in densify(path, max_step)))


class PlanningPipeline:
    def __init__(
        self,
        scene: Scene | None = None,
        arm: ArmSpec | None = None,
        *,
        planner: str = "rrt_connect",
        seed: int | None = None,
        smoothing_iterations: int = 200,
        planner_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if planner not in PLANNERS:
            raise ValueError(f"unknown planner {planner!r}; choose from {sorted(PLANNERS)}")
        self.checker = CollisionChecker(scene, arm)
        self.arm = self.checker.arm
        self.planner = PLANNERS[planner](self.checker, seed=seed, **(planner_kwargs or {}))
        self.smoothing_iterations = smoothing_iterations
        self.seed = seed

    def plan(
        self, start: NDArray[np.float64], goal: NDArray[np.float64], timeout: float = 5.0
    ) -> PipelineResult:
        raw = self.planner.plan(np.asarray(start, float), np.asarray(goal, float), timeout=timeout)
        if not raw.success:
            return PipelineResult(False, raw.message, raw)
        t0 = time.perf_counter()
        smooth = shortcut_smooth(raw.path, self.checker, self.smoothing_iterations, seed=self.seed)
        t_smooth = time.perf_counter() - t0
        traj = time_parameterize(smooth, self.arm.max_velocity, self.arm.max_acceleration)
        return PipelineResult(True, raw.message, raw, smooth, traj, t_smooth)
