"""Shared planner types and a growable node store with brute-force NN queries."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from arm_planner.collision import CollisionChecker


@dataclass
class PlanResult:
    success: bool
    path: list[NDArray[np.float64]] = field(default_factory=list)
    planning_time: float = 0.0
    iterations: int = 0
    n_nodes: int = 0
    collision_checks: int = 0
    message: str = ""

    @property
    def path_array(self) -> NDArray[np.float64]:
        return np.asarray(self.path, dtype=float)


def path_length(path: list[NDArray[np.float64]] | NDArray[np.float64]) -> float:
    """Joint-space path length (sum of Euclidean segment lengths, rad)."""
    p = np.asarray(path, dtype=float)
    if len(p) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


class Tree:
    """Contiguous node storage: O(n) vectorized nearest-neighbour queries.

    For the tree sizes we see (<= ~10^4 nodes) this beats a KD-tree rebuilt
    on every insertion and keeps the code dependency-free.
    """

    def __init__(self, root: NDArray[np.float64], capacity: int = 4096) -> None:
        self.q: NDArray[np.float64] = np.empty((capacity, root.shape[0]))
        self.parent: NDArray[np.int64] = np.full(capacity, -1, dtype=np.int64)
        self.cost: NDArray[np.float64] = np.zeros(capacity)
        self.q[0] = root
        self.n = 1

    def add(self, q: NDArray[np.float64], parent: int, cost: float = 0.0) -> int:
        if self.n == self.q.shape[0]:
            self.q = np.concatenate([self.q, np.empty_like(self.q)])
            self.parent = np.concatenate([self.parent, np.full_like(self.parent, -1)])
            self.cost = np.concatenate([self.cost, np.zeros_like(self.cost)])
        i = self.n
        self.q[i], self.parent[i], self.cost[i] = q, parent, cost
        self.n += 1
        return i

    def dists(self, q: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.linalg.norm(self.q[: self.n] - q, axis=1)

    def nearest(self, q: NDArray[np.float64]) -> int:
        return int(np.argmin(self.dists(q)))

    def path_to_root(self, i: int) -> list[NDArray[np.float64]]:
        out = []
        while i != -1:
            out.append(self.q[i].copy())
            i = int(self.parent[i])
        return out


def steer(a: NDArray[np.float64], b: NDArray[np.float64], step: float) -> NDArray[np.float64]:
    d = b - a
    n = float(np.linalg.norm(d))
    return b.copy() if n <= step else a + d * (step / n)


class Planner(ABC):
    name: str = "planner"

    def __init__(
        self,
        checker: CollisionChecker,
        *,
        step_size: float = 0.3,
        goal_bias: float = 0.05,
        max_iterations: int | None = None,
        seed: int | None = None,
    ) -> None:
        self.checker = checker
        self.arm = checker.arm
        self.step = step_size
        self.goal_bias = goal_bias
        self.max_iterations = max_iterations
        self.rng = np.random.default_rng(seed)

    def _budget_left(self, it: int, t0: float, timeout: float) -> bool:
        """Iteration cap (hardware independent) and wall-clock timeout (backstop)."""
        if self.max_iterations is not None and it >= self.max_iterations:
            return False
        return time.perf_counter() - t0 < timeout

    def sample(self) -> NDArray[np.float64]:
        return self.rng.uniform(self.arm.lower, self.arm.upper)

    @abstractmethod
    def plan(
        self, start: NDArray[np.float64], goal: NDArray[np.float64], timeout: float = 5.0
    ) -> PlanResult: ...

    def _validate_endpoints(
        self, start: NDArray[np.float64], goal: NDArray[np.float64]
    ) -> PlanResult | None:
        if not self.checker.is_free(start):
            return PlanResult(False, message="start configuration in collision or out of limits")
        if not self.checker.is_free(goal):
            return PlanResult(False, message="goal configuration in collision or out of limits")
        return None
