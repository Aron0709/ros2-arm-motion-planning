"""MuJoCo-based collision checking, clearance queries and forward kinematics."""

from __future__ import annotations

from collections import deque
from functools import lru_cache

import mujoco
import numpy as np
from numpy.typing import NDArray

from arm_planner.model import OBSTACLE_PREFIX, ArmSpec, build_model
from arm_planner.scene import Scene


class CollisionChecker:
    """Configuration and edge validity for a UR5e in a static box scene.

    ``is_free`` runs ``mj_kinematics`` + ``mj_collision`` (broad+narrow phase on
    the Menagerie capsule collision geometry). Self-collision between
    non-adjacent links, floor contact and obstacle contact all count; obstacle
    geoms carry a margin, so accepted states keep that clearance.
    """

    def __init__(
        self,
        scene: Scene | None = None,
        arm: ArmSpec | None = None,
        *,
        resolution: float = 0.02,
        obstacle_margin: float = 0.01,
    ) -> None:
        self.arm = arm or ArmSpec()
        self.scene = scene
        self.resolution = resolution
        self.model = build_model(scene, obstacle_margin=obstacle_margin)
        self.data = mujoco.MjData(self.model)
        self.n_checks = 0
        m = self.model
        self._ee_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        robot, env = [], []
        for g in range(m.ngeom):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if name.startswith(OBSTACLE_PREFIX):
                env.append(g)
            elif m.geom_bodyid[g] != 0:
                robot.append(g)
        self.robot_geoms: list[int] = robot
        self.obstacle_geoms: list[int] = env

    def _set(self, q: NDArray[np.float64]) -> None:
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)

    def is_free(self, q: NDArray[np.float64]) -> bool:
        if not self.arm.within_limits(q):
            self.n_checks += 1
            return False
        return self._free_no_limits(q)

    def _free_no_limits(self, q: NDArray[np.float64]) -> bool:
        self.n_checks += 1
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        return bool(self.data.ncon == 0)

    def edge_free(
        self, a: NDArray[np.float64], b: NDArray[np.float64], resolution: float | None = None
    ) -> bool:
        """Discretized check: max joint step between samples <= ``resolution`` rad.

        Joint limits are box constraints, so checking them at the endpoints
        covers the whole segment. Samples are visited in bisection order
        (endpoint, midpoint, quarter points, ...) so collisions are found early.
        """
        if not (self.arm.within_limits(a) and self.arm.within_limits(b)):
            return False
        res = resolution or self.resolution
        n = int(np.ceil(np.max(np.abs(b - a)) / res))
        if n <= 1:
            return self._free_no_limits(b)
        order = np.asarray(_bisection_order(n), dtype=float) / n
        samples = a + np.outer(order, b - a)
        for q in samples:
            if not self._free_no_limits(q):
                return False
        return True

    def ee_position(self, q: NDArray[np.float64]) -> NDArray[np.float64]:
        self._set(q)
        return np.array(self.data.site_xpos[self._ee_site])

    def clearance(self, q: NDArray[np.float64], distmax: float = 1.0) -> float:
        """Minimum signed distance between robot collision geoms and obstacles (m).

        Floor and self-collision are excluded: this is the obstacle clearance.
        """
        if not self.obstacle_geoms:
            return distmax
        self._set(q)
        best = distmax
        fromto = np.zeros(6)
        for g1 in self.robot_geoms:
            for g2 in self.obstacle_geoms:
                d = mujoco.mj_geomDistance(self.model, self.data, g1, g2, distmax, fromto)
                best = min(best, d)
        return float(best)


@lru_cache(maxsize=512)
def _bisection_order(n: int) -> tuple[int, ...]:
    """Indices 1..n in coarse-to-fine order: the endpoint, then recursive midpoints."""
    order = [n]
    queue: deque[tuple[int, int]] = deque([(0, n)])
    while queue:
        lo, hi = queue.popleft()
        if hi - lo < 2:
            continue
        mid = (lo + hi) // 2
        order.append(mid)
        queue.append((lo, mid))
        queue.append((mid, hi))
    return tuple(order)
