"""Collision-free joint-space motion planning for a UR5e arm (MuJoCo-backed)."""

from arm_planner.collision import CollisionChecker
from arm_planner.model import JOINT_NAMES, ArmSpec, build_model
from arm_planner.pipeline import PipelineResult, PlanningPipeline
from arm_planner.planners import PlanResult, RRTConnect, RRTStar
from arm_planner.scene import Box, Scene, random_scene
from arm_planner.smoothing import shortcut_smooth
from arm_planner.timing import Trajectory, time_parameterize

__all__ = [
    "JOINT_NAMES",
    "ArmSpec",
    "Box",
    "CollisionChecker",
    "PipelineResult",
    "PlanResult",
    "PlanningPipeline",
    "RRTConnect",
    "RRTStar",
    "Scene",
    "Trajectory",
    "build_model",
    "random_scene",
    "shortcut_smooth",
    "time_parameterize",
]

__version__ = "0.1.0"
