"""In-process integration test: real rclpy node, real service call over DDS."""

import threading

import numpy as np
import pytest
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

from arm_motion_planning.planner_node import PlannerNode
from arm_motion_planning_interfaces.srv import PlanToJointGoal
from arm_planner import JOINT_NAMES


@pytest.fixture(scope="module")
def ros():
    rclpy.init()
    node = PlannerNode(parameter_overrides=[Parameter("scene_seed", value=3)])
    client = rclpy.create_node("planner_test_client")
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    executor.add_node(client)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    yield node, client
    executor.shutdown()
    node.destroy_node()
    client.destroy_node()
    rclpy.try_shutdown()


def _call(client, srv_type, name, request, timeout=30.0):
    cli = client.create_client(srv_type, name)
    assert cli.wait_for_service(timeout_sec=10.0), f"{name} not available"
    future = cli.call_async(request)
    done = threading.Event()
    future.add_done_callback(lambda _: done.set())
    assert done.wait(timeout), f"{name} timed out"
    return future.result()


@pytest.mark.parametrize("planner", ["rrt_connect", "rrt_star"])
def test_plan_to_joint_goal(ros, planner):
    node, client = ros
    req = PlanToJointGoal.Request()
    req.start = [float(x) for x in node.scene.start]
    req.goal = [float(x) for x in node.scene.goal]
    req.planner = planner
    req.timeout = 20.0
    resp = _call(client, PlanToJointGoal, "/planner_node/plan_to_joint_goal", req)
    assert resp.success, resp.message
    traj = resp.trajectory
    assert list(traj.joint_names) == list(JOINT_NAMES)
    assert len(traj.points) > 2
    assert np.allclose(traj.points[0].positions, node.scene.start)
    assert np.allclose(traj.points[-1].positions, node.scene.goal)
    t = [p.time_from_start.sec + 1e-9 * p.time_from_start.nanosec for p in traj.points]
    assert all(b > a for a, b in zip(t[:-1], t[1:]))
    v = np.array([p.velocities for p in traj.points])
    assert np.all(np.abs(v) <= np.pi + 1e-6)


def test_bad_goal_is_rejected(ros):
    _, client = ros
    req = PlanToJointGoal.Request()
    req.goal = [0.0, 0.0]
    resp = _call(client, PlanToJointGoal, "/planner_node/plan_to_joint_goal", req)
    assert not resp.success
    assert "6 joint values" in resp.message


def test_plan_scene_goal_executes(ros):
    node, client = ros
    received = []
    client.create_subscription(JointState, "joint_states", received.append, 10)
    resp = _call(client, Trigger, "/planner_node/plan_scene_goal", Trigger.Request())
    assert resp.success, resp.message
    deadline = threading.Event()
    deadline.wait(1.0)
    assert received, "no joint_states received"
    assert list(received[-1].name) == list(JOINT_NAMES)
