"""Human-aware execution in the node: SSM protective stop and prediction-aware mode."""

import threading
import time

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from std_msgs.msg import Float64
from std_srvs.srv import Trigger

from arm_motion_planning.planner_node import PlannerNode


def _spin(nodes):
    executor = MultiThreadedExecutor()
    for n in nodes:
        executor.add_node(n)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    return executor


def _call_trigger(client, name, timeout=30.0):
    cli = client.create_client(Trigger, name)
    assert cli.wait_for_service(timeout_sec=10.0), f"{name} not available"
    future = cli.call_async(Trigger.Request())
    done = threading.Event()
    future.add_done_callback(lambda _: done.set())
    assert done.wait(timeout), f"{name} timed out"
    return future.result()


def _publish_for(pub, xy, seconds):
    msg = PointStamped()
    msg.header.frame_id = "world"
    msg.point.x, msg.point.y = float(xy[0]), float(xy[1])
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        pub.publish(msg)
        time.sleep(0.02)


@pytest.fixture(scope="module")
def ros():
    rclpy.init()
    yield
    rclpy.try_shutdown()


def test_invalid_hri_mode_is_rejected(ros):
    with pytest.raises(ValueError):
        PlannerNode(parameter_overrides=[Parameter("hri_mode", value="teleport")])
    # the half-constructed node must not leave services behind
    probe = rclpy.create_node("hri_probe")
    try:
        assert not any("plan_scene_goal" in n for n, _ in probe.get_service_names_and_types())
    finally:
        probe.destroy_node()


def test_ssm_protective_stop_and_resume(ros):
    node = PlannerNode(parameter_overrides=[Parameter("scene_seed", value=3),
                                            Parameter("hri_mode", value="ssm")])
    client = rclpy.create_node("hri_test_client")
    executor = _spin([node, client])
    try:
        scales = []
        client.create_subscription(Float64, "/planner_node/ssm_scale",
                                   lambda m: scales.append(m.data), 10)
        pub = client.create_publisher(PointStamped, "human_pose", 10)
        ee = node.hri.world.checker.ee_position(node.scene.start)
        _publish_for(pub, ee[:2], 0.5)  # a person standing right at the tool
        start = node.current_position()
        resp = _call_trigger(client, "/planner_node/plan_scene_goal")
        assert resp.success, resp.message
        scales.clear()
        _publish_for(pub, ee[:2], 1.0)
        assert scales and max(scales) == 0.0, "SSM must hold the arm in a protective stop"
        # The arm may creep a few control ticks before the first pose arrives on a slow
        # CI runner; what matters is that it stays put while the person is there.
        held = node.current_position()
        _publish_for(pub, ee[:2], 0.5)
        assert np.allclose(node.current_position(), held)
        _publish_for(pub, (6.0, 6.0), 1.0)  # the person leaves the cell
        assert max(scales) > 0.0
        assert not np.allclose(node.current_position(), start), "arm should resume"
    finally:
        executor.shutdown()
        node.destroy_node()
        client.destroy_node()


def test_invalid_hri_predictor_is_rejected(ros):
    with pytest.raises(ValueError):
        PlannerNode(parameter_overrides=[Parameter("hri_mode", value="proactive"),
                                         Parameter("hri_predictor", value="oracle")])


@pytest.mark.parametrize("mode,predictor", [("predictive", ""), ("proactive", "learned")])
def test_predictive_mode_plans_and_executes(ros, mode, predictor):
    node = PlannerNode(parameter_overrides=[Parameter("scene_seed", value=3),
                                            Parameter("hri_mode", value=mode),
                                            Parameter("hri_predictor", value=predictor),
                                            Parameter("hri_speed_scaling", value=bool(predictor))])
    if predictor:
        assert node.hri.tracker.predictor == predictor
        assert len(node.hri.cfg.speed_caps) > 1
    client = rclpy.create_node(f"hri_test_client_{mode}")
    executor = _spin([node, client])
    try:
        pub = client.create_publisher(PointStamped, "human_pose", 10)
        _publish_for(pub, (-1.2, 0.0), 0.5)
        start = node.current_position()
        resp = _call_trigger(client, "/planner_node/plan_scene_goal")
        assert resp.success, resp.message
        _publish_for(pub, (-1.2, 0.0), 1.0)
        assert not np.allclose(node.current_position(), start)
    finally:
        executor.shutdown()
        node.destroy_node()
        client.destroy_node()
