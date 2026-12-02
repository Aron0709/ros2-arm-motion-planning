"""launch_testing smoke test: the launch file brings up both nodes and the service answers."""

import unittest

import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    share = get_package_share_directory("arm_motion_planning")
    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(f"{share}/launch/planner.launch.py"),
            launch_arguments={"rviz": "false", "scene_seed": "5"}.items(),
        ),
        launch_testing.actions.ReadyToTest(),
    ])


class TestLaunchSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node("launch_smoke_client")

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def test_service_returns_trajectory(self):
        trajs = []
        self.node.create_subscription(JointTrajectory, "planned_trajectory", trajs.append, 1)
        cli = self.node.create_client(Trigger, "/planner_node/plan_scene_goal")
        self.assertTrue(cli.wait_for_service(timeout_sec=30.0))
        future = cli.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=30.0)
        self.assertIsNotNone(future.result())
        self.assertTrue(future.result().success, future.result().message)
        for _ in range(50):
            if trajs:
                break
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self.assertTrue(trajs, "no JointTrajectory published on planned_trajectory")
        self.assertGreater(len(trajs[0].points), 2)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_planner_exit_code(self, proc_info):
        # Only our node is checked: on the macOS source build robot_state_publisher
        # occasionally aborts (-6) inside rclcpp's SIGINT handling, outside our control.
        launch_testing.asserts.assertExitCodes(
            proc_info, allowable_exit_codes=[0, -2, -15], process="planner_node"
        )
