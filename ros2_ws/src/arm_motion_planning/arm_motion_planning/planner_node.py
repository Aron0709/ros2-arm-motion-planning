"""ROS 2 node exposing the arm_planner pipeline as a service.

Services
  ~plan_to_joint_goal (arm_motion_planning_interfaces/srv/PlanToJointGoal)
  ~plan_scene_goal    (std_srvs/srv/Trigger) plan + execute to the scene's built-in goal
Publishers
  planned_trajectory  (trajectory_msgs/JointTrajectory)  every successful plan
  joint_states        (sensor_msgs/JointState)            built-in fake controller
  obstacles           (visualization_msgs/MarkerArray)    latched
  planned_path        (visualization_msgs/Marker)         end-effector trace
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
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory
from visualization_msgs.msg import Marker, MarkerArray

from arm_motion_planning.conversions import path_marker, scene_to_markers, trajectory_to_msg
from arm_motion_planning_interfaces.srv import PlanToJointGoal
from arm_planner import JOINT_NAMES, PlanningPipeline, Scene, Trajectory, random_scene
from arm_planner.pipeline import densify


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
        self.create_timer(1.0 / rate, self._tick, callback_group=MutuallyExclusiveCallbackGroup())

        self.obs_pub.publish(scene_to_markers(self.scene, self.frame_id))
        self.get_logger().info(
            f"scene with {len(self.scene.obstacles)} obstacles loaded; "
            f"default planner={self.default_planner}"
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
        resp.trajectory = trajectory_to_msg(res.trajectory, JOINT_NAMES, self.sample_dt)
        resp.trajectory.header.stamp = self.get_clock().now().to_msg()
        resp.trajectory.header.frame_id = self.frame_id
        self.traj_pub.publish(resp.trajectory)
        ee = np.array([pipeline.checker.ee_position(q) for q in densify(res.smoothed_path, 0.05)])
        self.path_pub.publish(path_marker(ee, self.frame_id))
        self.get_logger().info(
            f"planned in {res.raw.planning_time * 1e3:.1f} ms: {len(res.smoothed_path)} waypoints, "
            f"{res.smoothed_length:.2f} rad, duration {res.trajectory.duration:.2f} s"
        )
        if execute:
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
    def _tick(self) -> None:
        with self._lock:
            if self._active is not None:
                t = time.monotonic() - self._active_t0
                self._q, _, _ = self._active.sample(t)
                if t >= self._active.duration:
                    self._active = None
            q = self._q.copy()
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
