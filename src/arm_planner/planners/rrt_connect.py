"""RRT-Connect (Kuffner & LaValle, 2000): bidirectional trees with greedy CONNECT."""

from __future__ import annotations

import time
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from arm_planner.planners.base import Planner, PlanResult, Tree, steer


class _Status(Enum):
    TRAPPED = 0
    ADVANCED = 1
    REACHED = 2


class RRTConnect(Planner):
    name = "rrt_connect"

    def _extend(self, tree: Tree, q: NDArray[np.float64]) -> tuple[_Status, int]:
        near = tree.nearest(q)
        q_new = steer(tree.q[near], q, self.step)
        if not self.checker.edge_free(tree.q[near], q_new):
            return _Status.TRAPPED, -1
        idx = tree.add(q_new, near)
        reached = bool(np.allclose(q_new, q))
        return (_Status.REACHED if reached else _Status.ADVANCED), idx

    def _connect(self, tree: Tree, q: NDArray[np.float64]) -> tuple[_Status, int]:
        status, idx = _Status.ADVANCED, -1
        while status == _Status.ADVANCED:
            status, new_idx = self._extend(tree, q)
            if new_idx >= 0:
                idx = new_idx
        return status, idx

    def plan(
        self, start: NDArray[np.float64], goal: NDArray[np.float64], timeout: float = 5.0
    ) -> PlanResult:
        t0 = time.perf_counter()
        checks0 = self.checker.n_checks
        bad = self._validate_endpoints(start, goal)
        if bad is not None:
            return bad
        if self.checker.edge_free(start, goal):
            return PlanResult(
                True,
                [start.copy(), goal.copy()],
                time.perf_counter() - t0,
                0,
                2,
                self.checker.n_checks - checks0,
                "direct",
            )
        ta, tb = Tree(start), Tree(goal)
        a_is_start = True
        it = 0
        while self._budget_left(it, t0, timeout):
            it += 1
            q_rand = self.sample()
            status, ia = self._extend(ta, q_rand)
            if status != _Status.TRAPPED:
                status_b, ib = self._connect(tb, ta.q[ia])
                if status_b == _Status.REACHED:
                    pa, pb = ta.path_to_root(ia), tb.path_to_root(ib)
                    # pa: ia..root_a, pb: ib..root_b ; ta.q[ia] == tb.q[ib]
                    path = pa[::-1] + pb[1:]
                    if not a_is_start:
                        path = path[::-1]
                    return PlanResult(
                        True,
                        path,
                        time.perf_counter() - t0,
                        it,
                        ta.n + tb.n,
                        self.checker.n_checks - checks0,
                        "solved",
                    )
            ta, tb = tb, ta
            a_is_start = not a_is_start
        return PlanResult(
            False,
            [],
            time.perf_counter() - t0,
            it,
            ta.n + tb.n,
            self.checker.n_checks - checks0,
            "timeout" if time.perf_counter() - t0 >= timeout else "iteration limit",
        )
