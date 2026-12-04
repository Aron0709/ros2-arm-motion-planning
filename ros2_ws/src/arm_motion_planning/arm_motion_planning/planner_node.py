"""ROS 2 node exposing the arm_planner pipeline as a service.

Services
  ~plan_to_joint_goal (arm_motion_planning_interfaces/srv/PlanToJointGoal)
  ~plan_scene_goal    (std_srvs/srv/Trigger) plan + execute to the scene's built-in goal
Publishers
  planned_trajectory  (trajectory_msgs/JointTrajectory)  every successful plan
  joint_states        (sensor_msgs/JointState)            built-in fake controller
  obstacles           (visualization_msgs/MarkerArray)    latched
  planned_path        (visualization_msgs/Marker)         end-effector trace
  ~/ssm_scale         (std_msgs/Float64)                  SSM speed scale (hri_mode != none)
Subscriptions
  human_pose          (geometry_msgs/PointStamped)        tracked human (hri_mode != none)

Parameter ``hri_mode`` selects how executed trajectories react to a human:
``none`` (ignore), ``ssm`` (ISO/TS 15066 speed & separation monitoring,
stop-and-go), ``predictive`` (SSM + prediction-aware replanning) or ``proactive``
(SSM + intention-aware prediction, anticipatory speed scaling and gain-gated
replanning). ``hri_predictor`` overrides the motion model ("" = mode default:
cv_brake for predictive, intent for proactive; or static | cv | cv_brake | intent |
learned). ``hri_speed_scaling`` (proactive only) turns on anticipatory speed scaling.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from geometry_msgs.msg import PointStamped
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory
from visualization_msgs.msg import Marker, MarkerArray

from arm_motion_planning.conversions import path_marker, scene_to_markers, trajectory_to_msg
from arm_motion_planning_interfaces.srv import PlanToJointGoal
from arm_planner import JOINT_NAMES, PlanningPipeline, Scene, Trajectory, random_scene
from arm_planner.hri import (HUMAN_Z, MODES, PREDICTORS, SPEED_SCALING_CAPS, HRIConfig,
                             HRIController, HRIWorld)
from arm_planner.pipeline import densify

HRI_MODES = ("none", *MODES)


class PlannerNode(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("planner_node", **kwargs)
        self.declare_parameter("scene_seed", 7)
        self.declare_parameter("scene_file", "")
        self.declare_parameter("planner", "rrt_connect")
        self.declare_parameter("timeout", 5.0)
        self.declare_parameter("sample_dt", 0.02)
        self.declare_parameter("publish_rate", 50.0)
        self.declare_parameter("frame_id", "world")
        self.declare_parameter("hri_mode", "none")
        self.declare_parameter("hri_predictor", "")
        self.declare_parameter("hri_speed_scaling", False)

        self.hri_mode = str(self.get_parameter("hri_mode").value)
        if self.hri_mode not in HRI_MODES:
            raise ValueError(f"hri_mode must be one of {HRI_MODES}, got {self.hri_mode!r}")
        self.hri_predictor = str(self.get_parameter("hri_predictor").value or "")
        if self.hri_predictor == "auto":  # launch-file default: mode default
            self.hri_predictor = ""
        if self.hri_predictor and self.hri_predictor not in PREDICTORS:
            raise ValueError(
                f"hri_predictor must be '' or one of {PREDICTORS}, got {self.hri_predictor!r}"
            )
        scene_file = self.get_parameter("scene_file").value
        if scene_file:
            self.scene = Scene.from_dict(json.loads(Path(scene_file).read_text()))
        else:
            self.scene = random_scene(int(self.get_parameter("scene_seed").value))
        self.frame_id = str(self.get_parameter("frame_id").value)
        self.default_planner = str(self.get_parameter("planner").value)
        self.default_timeout = float(self.get_parameter("timeout").value)
        self.sample_dt = float(self.get_parameter("sample_dt").value)
        self._pipelines: dict[str, PlanningPipeline] = {}
        self._pipeline(self.default_planner)  # fail fast on a bad planner name

        # fake controller state (guarded by _lock)
        self._lock = threading.Lock()
        self._q = self.scene.start.copy()
        self._active: Trajectory | None = None
        self._active_t0 = 0.0

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.traj_pub = self.create_publisher(JointTrajectory, "planned_trajectory", latched)
        self.js_pub = self.create_publisher(JointState, "joint_states", 10)
        self.obs_pub = self.create_publisher(MarkerArray, "obstacles", latched)
        self.path_pub = self.create_publisher(Marker, "planned_path", latched)

        srv_group = MutuallyExclusiveCallbackGroup()
        self.create_service(PlanToJointGoal, "~/plan_to_joint_goal", self._on_plan,
                            callback_group=srv_group)
        self.create_service(Trigger, "~/plan_scene_goal", self._on_plan_scene_goal,
                            callback_group=srv_group)
        rate = float(self.get_parameter("publish_rate").value)

        # human-aware execution (SSM / prediction-aware replanning)
        self.hri: HRIController | None = None
        self._last_tick = time.monotonic()
        if self.hri_mode != "none":
            caps = SPEED_SCALING_CAPS if self.get_parameter("hri_speed_scaling").value else (1.0,)
            cfg = HRIConfig(mode=self.hri_mode, dt=1.0 / rate, simulate_latency=False,
                            predictor=self.hri_predictor, speed_caps=caps)
            world = HRIWorld(int(round(cfg.horizon / cfg.pred_step)) + 1, scene=self.scene)
            self.hri = HRIController(cfg, world, self.scene.start)
            self.scale_pub = self.create_publisher(Float64, "~/ssm_scale", 10)
            self.create_subscription(PointStamped, "human_pose", self._on_human, 10,
                                     callback_group=MutuallyExclusiveCallbackGroup())
        self.create_timer(1.0 / rate, self._tick, callback_group=MutuallyExclusiveCallbackGroup())

        self.obs_pub.publish(scene_to_markers(self.scene, self.frame_id))
        self.get_logger().info(
            f"scene with {len(self.scene.obstacles)} obstacles loaded; "
            f"default planner={self.default_planner}, hri_mode={self.hri_mode}"
            + (f", hri_predictor={self.hri_predictor}" if self.hri_predictor else "")
        )

    # ------------------------------------------------------------------ planning
    def _pipeline(self, name: str) -> PlanningPipeline:
        if name not in self._pipelines:
            self._pipelines[name] = PlanningPipeline(self.scene, planner=name, seed=0)
        return self._pipelines[name]

    def current_position(self) -> np.ndarray:
        with self._lock:
            return self._q.copy()

    def plan(
        self,
        goal: np.ndarray,
        start: np.ndarray | None = None,
        planner: str = "",
        timeout: float = 0.0,
        execute: bool = False,
    ) -> PlanToJointGoal.Response:
        resp = PlanToJointGoal.Response()
        n = len(JOINT_NAMES)
        start = self.current_position() if start is None or len(start) == 0 else start
        if len(goal) != n or len(start) != n:
            resp.success, resp.message = False, f"start and goal must have {n} joint values"
            return resp
        try:
            pipeline = self._pipeline(planner or self.default_planner)
        except ValueError as exc:
            resp.success, resp.message = False, str(exc)
            return resp
        res = pipeline.plan(np.asarray(start, float), np.asarray(goal, float),
                            timeout=timeout if timeout > 0 else self.default_timeout)
        resp.success, resp.message = res.success, res.message
        resp.planning_time = float(res.raw.planning_time)
        if not res.success or res.trajectory is None:
            self.get_logger().warn(f"planning failed: {res.message}")
            return resp
        resp.path_length = float(res.smoothed_length)
        traj = res.trajectory
        if execute and self.hri is not None:
            # predictive mode may swap in a path around the predicted human occupancy
            with self._lock:
                self.hri.q = np.asarray(start, float).copy()
                self.hri.stop()
                traj = self.hri.start(traj, np.asarray(goal, float), time.monotonic())
            if traj is not res.trajectory:
                resp.message += " (prediction-aware detour)"
        resp.trajectory = trajectory_to_msg(traj, JOINT_NAMES, self.sample_dt)
        resp.trajectory.header.stamp = self.get_clock().now().to_msg()
        resp.trajectory.header.frame_id = self.frame_id
        self.traj_pub.publish(resp.trajectory)
        ee = np.array([pipeline.checker.ee_position(q) for q in densify(res.smoothed_path, 0.05)])
        self.path_pub.publish(path_marker(ee, self.frame_id))
        self.get_logger().info(
            f"planned in {res.raw.planning_time * 1e3:.1f} ms: {len(res.smoothed_path)} waypoints, "
            f"{res.smoothed_length:.2f} rad, duration {res.trajectory.duration:.2f} s"
        )
        if execute and self.hri is None:
            with self._lock:
                self._active = res.trajectory
                self._active_t0 = time.monotonic()
        return resp

    def _on_plan(self, req: PlanToJointGoal.Request, resp: PlanToJointGoal.Response):
        return self.plan(np.asarray(req.goal, float), np.asarray(req.start, float),
                         req.planner, req.timeout, req.execute)

    def _on_plan_scene_goal(self, req: Trigger.Request, resp: Trigger.Response):
        r = self.plan(self.scene.goal, execute=True)
        resp.success = r.success
        resp.message = (f"{r.message}: {len(r.trajectory.points)} points, "
                        f"{r.planning_time * 1e3:.1f} ms" if r.success else r.message)
        return resp

    # ------------------------------------------------------------ fake control
    def _on_human(self, msg: PointStamped) -> None:
        assert self.hri is not None
        p = np.array([msg.point.x, msg.point.y, HUMAN_Z], dtype=np.float64)
        with self._lock:
            self.hri.observe_human(p, time.monotonic())

    def _tick(self) -> None:
        now = time.monotonic()
        dt = min(max(now - self._last_tick, 0.0), 0.2)
        self._last_tick = now
        replanned = None
        with self._lock:
            if self.hri is not None:
                if self.hri.busy:
                    self.hri.step(now, dt)
                    self.hri.advance(dt)
                    if self.hri.switched and self.hri.traj is not None:
                        self.hri.switched = False
                        replanned = self.hri.traj
                self._q = self.hri.q.copy()
                scale = self.hri.scale
            elif self._active is not None:
                t = time.monotonic() - self._active_t0
                self._q, _, _ = self._active.sample(t)
                if t >= self._active.duration:
                    self._active = None
            q = self._q.copy()
        if self.hri is not None:
            self.scale_pub.publish(Float64(data=float(scale)))
            if replanned is not None:
                msg = trajectory_to_msg(replanned, JOINT_NAMES, self.sample_dt)
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.header.frame_id = self.frame_id
                self.traj_pub.publish(msg)
                self.get_logger().info(f"replanned around the human: {replanned.duration:.2f} s")
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(JOINT_NAMES)
        msg.position = [float(x) for x in q]
        self.js_pub.publish(msg)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = PlannerNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
