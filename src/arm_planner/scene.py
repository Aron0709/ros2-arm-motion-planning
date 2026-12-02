"""Randomized obstacle scenes (boxes + a shelf) and start/goal sampling."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Box:
    center: tuple[float, float, float]
    half_extents: tuple[float, float, float]
    yaw: float = 0.0


@dataclass
class Scene:
    obstacles: list[Box]
    start: NDArray[np.float64] = field(default_factory=lambda: np.zeros(6))
    goal: NDArray[np.float64] = field(default_factory=lambda: np.zeros(6))
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "obstacles": [asdict(b) for b in self.obstacles],
            "start": self.start.tolist(),
            "goal": self.goal.tolist(),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Scene:
        return Scene(
            obstacles=[
                Box(tuple(b["center"]), tuple(b["half_extents"]), float(b.get("yaw", 0.0)))
                for b in d["obstacles"]
            ],
            start=np.asarray(d.get("start", np.zeros(6)), dtype=float),
            goal=np.asarray(d.get("goal", np.zeros(6)), dtype=float),
            seed=int(d.get("seed", 0)),
        )


@dataclass(frozen=True)
class ShelfFrame:
    """Pose of the shelf and the free compartment between its two boards."""

    center: tuple[float, float]  # xy of the shelf centre
    yaw: float
    depth: float
    width: float
    z_low: float  # top of the lower board
    z_high: float  # bottom of the upper board

    def contains(self, p: NDArray[np.float64], inset: float = 0.05) -> bool:
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        dx, dy = p[0] - self.center[0], p[1] - self.center[1]
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        return bool(
            abs(lx) < self.depth / 2 - 0.02
            and abs(ly) < self.width / 2 - inset
            and self.z_low + inset < p[2] < self.z_high - inset
        )


def _shelf(rng: np.random.Generator) -> tuple[list[Box], ShelfFrame]:
    """A two-board shelf with side walls and a back panel, open towards the robot."""
    az = rng.uniform(-np.pi, np.pi)
    dist = rng.uniform(0.55, 0.65)
    width = rng.uniform(0.5, 0.7)
    depth = 0.3
    t = 0.015
    h1 = rng.uniform(0.2, 0.4)
    h2 = h1 + rng.uniform(0.3, 0.4)
    top = h2 + t
    c, s = np.cos(az), np.sin(az)
    radial, tangent = np.array([c, s]), np.array([-s, c])
    mid = dist * radial
    boxes: list[Box] = []
    for h in (h1, h2):
        boxes.append(Box((mid[0], mid[1], h), (depth / 2, width / 2, t), az))
    for side in (-1.0, 1.0):
        p = mid + side * (width / 2 + t) * tangent
        boxes.append(Box((p[0], p[1], top / 2), (depth / 2, t, top / 2), az))
    back = mid + (depth / 2 + t) * radial
    boxes.append(Box((back[0], back[1], top / 2), (t, width / 2 + 2 * t, top / 2), az))
    frame = ShelfFrame((float(mid[0]), float(mid[1])), float(az), depth, width, h1 + t, h2 - t)
    return boxes, frame


def _random_box(rng: np.random.Generator, avoid_az: float) -> Box:
    """A pillar or low wall in the reachable annulus, not in front of the shelf opening."""
    while True:
        az = rng.uniform(-np.pi, np.pi)
        if abs(np.angle(np.exp(1j * (az - avoid_az)))) > 0.6:
            break
    r = rng.uniform(0.35, 0.7)
    hx, hy = rng.uniform(0.03, 0.12, size=2)
    hz = rng.uniform(0.1, 0.5)
    return Box((r * np.cos(az), r * np.sin(az), hz), (hx, hy, hz), rng.uniform(-np.pi, np.pi))


def random_obstacles(
    rng: np.random.Generator, n_boxes: tuple[int, int] = (2, 4)
) -> tuple[list[Box], ShelfFrame]:
    obstacles, shelf = _shelf(rng)
    for _ in range(rng.integers(n_boxes[0], n_boxes[1] + 1)):
        obstacles.append(_random_box(rng, shelf.yaw))
    return obstacles, shelf


def random_scene(seed: int, samples_per_attempt: int = 30000) -> Scene:
    """Random clutter + shelf, with a start pose and a goal *inside* the shelf.

    The goal places the tool flange between the two shelf boards (a typical
    pick-from-shelf pose); the start is a free pose elsewhere (>0.4 m away in
    Cartesian space). Pairs whose straight joint-space segment is collision free
    are rejected, so every scene requires planning around obstacles.
    """
    from arm_planner.collision import CollisionChecker
    from arm_planner.model import ArmSpec

    rng = np.random.default_rng(seed)
    arm = ArmSpec()
    for _ in range(50):
        obstacles, shelf = random_obstacles(rng)
        scene = Scene(obstacles=obstacles, seed=seed)
        checker = CollisionChecker(scene, arm=arm)
        goals: list[NDArray[np.float64]] = []
        starts: list[NDArray[np.float64]] = []
        for _ in range(samples_per_attempt):
            q = rng.uniform(arm.lower, arm.upper)
            ee = checker.ee_position(q)
            in_shelf = shelf.contains(ee)
            if not in_shelf and (ee[2] < 0.1 or len(starts) >= 20):
                continue
            if not checker.is_free(q):
                continue
            (goals if in_shelf else starts).append(q)
            if goals and len(starts) >= 20:
                break
        for g in goals:
            ge = checker.ee_position(g)
            for st in starts:
                if np.linalg.norm(checker.ee_position(st) - ge) < 0.4:
                    continue
                if not checker.edge_free(st, g):
                    scene.start, scene.goal = st.copy(), g.copy()
                    return scene
    raise RuntimeError(f"could not build a non-trivial scene for seed {seed}")
