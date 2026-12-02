"""RRT* (Karaman & Frazzoli, 2011), unidirectional or bidirectional (B-RRT*-style)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from arm_planner.collision import CollisionChecker
from arm_planner.planners.base import Planner, PlanResult, Tree, steer


class RRTStar(Planner):
    """Asymptotically optimal RRT* minimizing joint-space path length.

    Path cost is the Euclidean joint-space length; neighbourhoods use the
    k-nearest rule ``k = e (1 + 1/d) log n`` with choose-parent and rewiring.

    ``mode``:
      * ``"bidirectional"`` (default): two RRT* trees, rooted at start and goal,
        grown alternately. After every insertion the new node is connected to its
        nearest neighbours in the other tree; the cheapest connection found so
        far is the current solution (Jordan & Perez, "Optimal bidirectional
        rapidly-exploring random trees", 2013).
      * ``"start"`` / ``"goal"``: classic single tree rooted at that endpoint.
        A single tree must *hit* the other endpoint with samples, which fails
        when it lies in a narrow passage (README, "What failed").

    Anytime behaviour: after the first solution the trees keep growing and
    rewiring for ``refine_iterations`` more iterations or until the timeout.
    """

    name = "rrt_star"

    def __init__(
        self,
        checker: CollisionChecker,
        *,
        refine_iterations: int = 1500,
        mode: str = "bidirectional",
        **kwargs: Any,
    ) -> None:
        super().__init__(checker, **kwargs)
        if mode not in ("bidirectional", "start", "goal"):
            raise ValueError("mode must be 'bidirectional', 'start' or 'goal'")
        self.refine_iterations = refine_iterations
        self.mode = mode

    # ------------------------------------------------------------------ core
    def _grow(self, tree: Tree, q_rand: NDArray[np.float64]) -> int:
        """Steer towards ``q_rand``, choose the best parent, insert and rewire."""
        d_all = tree.dists(q_rand)
        nearest = int(np.argmin(d_all))
        q_new = steer(tree.q[nearest], q_rand, self.step)
        if not self.checker.edge_free(tree.q[nearest], q_new):
            return -1
        dim = q_new.shape[0]
        k = min(tree.n, max(1, math.ceil(math.e * (1 + 1 / dim) * math.log(tree.n + 1))))
        d_new = tree.dists(q_new)
        nbrs = np.argpartition(d_new, k - 1)[:k] if k < tree.n else np.arange(tree.n)
        nbrs = nbrs[np.argsort(tree.cost[nbrs] + d_new[nbrs])]
        parent, best = nearest, float(tree.cost[nearest] + d_new[nearest])
        for j in nbrs:
            c = float(tree.cost[j] + d_new[j])
            if c >= best:
                break  # sorted by cost: nothing cheaper remains
            if self.checker.edge_free(tree.q[j], q_new):
                parent, best = int(j), c
                break
        new = tree.add(q_new, parent, best)
        for j in nbrs:
            j = int(j)
            if j == parent:
                continue
            c = best + float(d_new[j])
            if c + 1e-9 < tree.cost[j] and self.checker.edge_free(q_new, tree.q[j]):
                tree.parent[j] = new
                self._propagate(tree, j, float(tree.cost[j]) - c)
        return new

    @staticmethod
    def _propagate(tree: Tree, root: int, delta: float) -> None:
        """Lower the cost of ``root`` and all its descendants by ``delta``."""
        n = tree.n
        stack = [root]
        while stack:
            i = stack.pop()
            tree.cost[i] -= delta
            stack.extend(int(c) for c in np.nonzero(tree.parent[:n] == i)[0])

    def _try_connect(
        self, a: Tree, i: int, b: Tree, best: tuple[float, int, int], radius: float
    ) -> tuple[float, int, int]:
        """Connect node ``i`` of tree ``a`` to its cheapest reachable neighbour in ``b``."""
        d = b.dists(a.q[i])
        cand = np.nonzero(d <= radius)[0]
        if cand.size == 0:
            return best
        total = a.cost[i] + d[cand] + b.cost[cand]
        for j in cand[np.argsort(total)]:
            c = float(a.cost[i] + d[j] + b.cost[j])
            if c >= best[0]:
                break
            if self.checker.edge_free(a.q[i], b.q[j]):
                return (c, i, int(j))
        return best

    # ------------------------------------------------------------------ API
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
        if self.mode == "goal":
            res = self._plan_single(goal, start, t0, timeout)
            res.path = res.path[::-1]
        elif self.mode == "start":
            res = self._plan_single(start, goal, t0, timeout)
        else:
            res = self._plan_bidirectional(start, goal, t0, timeout)
        res.collision_checks = self.checker.n_checks - checks0
        return res

    def _plan_single(
        self, root: NDArray[np.float64], target: NDArray[np.float64], t0: float, timeout: float
    ) -> PlanResult:
        tree = Tree(root)
        target_idx, first_it, it = -1, -1, 0
        while self._budget_left(it, t0, timeout):
            it += 1
            if first_it >= 0 and it - first_it >= self.refine_iterations:
                break
            q_rand = target if self.rng.random() < self.goal_bias else self.sample()
            new = self._grow(tree, q_rand)
            if new < 0:
                continue
            d = float(np.linalg.norm(tree.q[new] - target))
            c = float(tree.cost[new]) + d
            if d <= self.step and (target_idx < 0 or c < tree.cost[target_idx]):
                if self.checker.edge_free(tree.q[new], target):
                    if target_idx < 0:
                        target_idx, first_it = tree.add(target.copy(), new, c), it
                    else:
                        tree.parent[target_idx] = new
                        self._propagate(tree, target_idx, float(tree.cost[target_idx]) - c)
        elapsed = time.perf_counter() - t0
        if target_idx < 0:
            return PlanResult(
                False,
                [],
                elapsed,
                it,
                tree.n,
                0,
                "timeout" if time.perf_counter() - t0 >= timeout else "iteration limit",
            )
        return PlanResult(
            True,
            tree.path_to_root(target_idx)[::-1],
            elapsed,
            it,
            tree.n,
            0,
            f"solved (first solution at iteration {first_it})",
        )

    def _plan_bidirectional(
        self, start: NDArray[np.float64], goal: NDArray[np.float64], t0: float, timeout: float
    ) -> PlanResult:
        trees = (Tree(start), Tree(goal))
        best: tuple[float, int, int] = (
            math.inf,
            -1,
            -1,
        )  # (cost, idx in start tree, idx in goal tree)
        first_it, it = -1, 0
        while self._budget_left(it, t0, timeout):
            it += 1
            if first_it >= 0 and it - first_it >= self.refine_iterations:
                break
            a_idx = it % 2
            a, b = trees[a_idx], trees[1 - a_idx]
            q_rand = b.q[0] if self.rng.random() < self.goal_bias else self.sample()
            new = self._grow(a, q_rand)
            if new < 0:
                continue
            # costs only decrease under rewiring: refresh the incumbent before comparing
            if best[1] >= 0:
                s, g = trees[0], trees[1]
                c = float(
                    s.cost[best[1]] + np.linalg.norm(s.q[best[1]] - g.q[best[2]]) + g.cost[best[2]]
                )
                best = (c, best[1], best[2])
            # express the incumbent from a's point of view, try to improve it
            cur = best if a_idx == 0 else (best[0], best[2], best[1])
            cand = self._try_connect(a, new, b, cur, self.step)
            if cand != cur:
                best = cand if a_idx == 0 else (cand[0], cand[2], cand[1])
                if first_it < 0:
                    first_it = it
        elapsed = time.perf_counter() - t0
        n = trees[0].n + trees[1].n
        if best[1] < 0:
            return PlanResult(
                False,
                [],
                elapsed,
                it,
                n,
                0,
                "timeout" if time.perf_counter() - t0 >= timeout else "iteration limit",
            )
        path = trees[0].path_to_root(best[1])[::-1] + trees[1].path_to_root(best[2])
        return PlanResult(
            True, path, elapsed, it, n, 0, f"solved (first solution at iteration {first_it})"
        )
