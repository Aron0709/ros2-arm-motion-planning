"""Planner node + robot_state_publisher (+ optional RViz)."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    share = get_package_share_directory("arm_motion_planning")
    with open(os.path.join(share, "urdf", "ur5e.urdf")) as f:
        robot_description = f.read()

    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="false", description="Start RViz2"),
        DeclareLaunchArgument("scene_seed", default_value="7"),
        DeclareLaunchArgument("planner", default_value="rrt_connect"),
        DeclareLaunchArgument(
            "hri_mode", default_value="none",
            description="Human-aware execution: none | ssm | predictive | proactive (needs human_pose)",
        ),
        DeclareLaunchArgument(
            "hri_predictor", default_value="auto",
            description="Human motion model: auto (mode default) | static | cv | cv_brake | intent | learned",
        ),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[{"robot_description": robot_description}],
            output="screen",
        ),
        Node(
            package="arm_motion_planning",
            executable="planner_node",
            name="planner_node",
            parameters=[
                os.path.join(share, "config", "planner.yaml"),
                {
                    "scene_seed": LaunchConfiguration("scene_seed"),
                    "planner": LaunchConfiguration("planner"),
                    "hri_mode": LaunchConfiguration("hri_mode"),
                    "hri_predictor": LaunchConfiguration("hri_predictor"),
                },
            ],
            output="screen",
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", os.path.join(share, "rviz", "planner.rviz")],
            condition=IfCondition(LaunchConfiguration("rviz")),
            output="screen",
        ),
    ])
