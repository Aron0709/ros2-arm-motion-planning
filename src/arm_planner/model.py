"""Loading the vendored MuJoCo Menagerie UR5e and adding obstacle geometry."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from arm_planner.scene import Scene

JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

# Collision filtering (MuJoCo rule: collide iff (ct1 & ca2) | (ct2 & ca1)):
#   robot geoms:     contype=1 conaffinity=1 -> robot/robot (self) + robot/env
#   floor/obstacles: contype=0 conaffinity=1 -> collide with the robot only
ENV_CONTYPE = 0
ENV_CONAFFINITY = 1
OBSTACLE_PREFIX = "obstacle_"


def model_dir() -> Path:
    """Directory holding the vendored Menagerie ``universal_robots_ur5e`` model."""
    env = os.environ.get("ARM_PLANNER_MODEL_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent / "assets" / "universal_robots_ur5e"


@dataclass(frozen=True)
class ArmSpec:
    """Kinematic limits used for planning and time parameterization.

    Position limits are narrowed from the UR5e's +-2*pi to +-pi (elbow is +-pi
    physically) to keep the C-space compact. Velocity limits are the UR5e
    datasheet value (180 deg/s); the acceleration limit is a conservative
    choice of ours (UR does not publish a single joint acceleration limit).
    """

    lower: NDArray[np.float64] = field(
        default_factory=lambda: np.array([-np.pi, -np.pi, -np.pi, -np.pi, -np.pi, -np.pi])
    )
    upper: NDArray[np.float64] = field(
        default_factory=lambda: np.array([np.pi, 0.0, np.pi, np.pi, np.pi, np.pi])
    )
    max_velocity: NDArray[np.float64] = field(default_factory=lambda: np.full(6, np.pi))
    max_acceleration: NDArray[np.float64] = field(default_factory=lambda: np.full(6, 3.0))

    @property
    def dof(self) -> int:
        return int(self.lower.shape[0])

    def clip(self, q: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.clip(q, self.lower, self.upper)

    def within_limits(self, q: NDArray[np.float64]) -> bool:
        lo, hi = self.lower, self.upper
        return all(lo[i] - 1e-9 <= q[i] <= hi[i] + 1e-9 for i in range(len(q)))


HOME = np.array([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])


def base_spec(*, visual: bool = False) -> mujoco.MjSpec:
    """UR5e + floor as an editable ``MjSpec`` with the planning collision filters applied."""
    spec = mujoco.MjSpec.from_file(str(model_dir() / "scene.xml"))
    if not visual:
        for g in [g for g in spec.geoms if g.contype == 0 and g.conaffinity == 0]:
            spec.delete(g)
        for mesh in list(spec.meshes):
            spec.delete(mesh)
    for g in spec.geoms:
        if g.name == "floor":
            g.contype = ENV_CONTYPE
            g.conaffinity = ENV_CONAFFINITY
    return spec


def add_obstacles(spec: mujoco.MjSpec, scene: Scene, obstacle_margin: float = 0.01) -> None:
    """Add the scene's boxes to ``spec`` as static obstacle geoms (robot-only collisions)."""
    for i, box in enumerate(scene.obstacles):
        g = spec.worldbody.add_geom()
        g.name = f"{OBSTACLE_PREFIX}{i}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = np.asarray(box.half_extents, dtype=float)
        g.pos = np.asarray(box.center, dtype=float)
        g.quat = np.array([np.cos(box.yaw / 2), 0.0, 0.0, np.sin(box.yaw / 2)])
        g.contype = ENV_CONTYPE
        g.conaffinity = ENV_CONAFFINITY
        g.margin = obstacle_margin
        g.rgba = np.array([0.85, 0.45, 0.2, 1.0])


def build_model(
    scene: Scene | None = None,
    *,
    visual: bool = False,
    obstacle_margin: float = 0.01,
) -> mujoco.MjModel:
    """Compile the UR5e (+ floor) with the obstacles of ``scene`` added as boxes.

    Args:
        scene: obstacles to add; ``None`` gives the empty workspace.
        visual: keep the visual meshes (needed for rendering only). The planning
            model drops them, which makes compilation ~20x faster.
        obstacle_margin: MuJoCo contact margin on obstacle geoms. Contacts are
            reported while the robot is closer than this, so every configuration
            the planner accepts keeps at least this much clearance.
    """
    spec = base_spec(visual=visual)
    if scene is not None:
        add_obstacles(spec, scene, obstacle_margin)
    return spec.compile()
