"""Conversions between arm_planner types and ROS messages."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray

from arm_planner import Scene, Trajectory


def seconds_to_duration(t: float) -> Duration:
    sec = int(np.floor(t))
    nanosec = int(round((t - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec, nanosec = sec + 1, nanosec - 1_000_000_000
    return Duration(sec=sec, nanosec=nanosec)


def trajectory_to_msg(
    traj: Trajectory, joint_names: Sequence[str], dt: float
) -> JointTrajectory:
    """Sample the time-parameterized trajectory every ``dt`` seconds."""
    times, q, qd, qdd = traj.sample_uniform(dt)
    msg = JointTrajectory()
    msg.joint_names = list(joint_names)
    for t, p, v, a in zip(times, q, qd, qdd):
        pt = JointTrajectoryPoint()
        pt.positions = [float(x) for x in p]
        pt.velocities = [float(x) for x in v]
        pt.accelerations = [float(x) for x in a]
        pt.time_from_start = seconds_to_duration(float(t))
        msg.points.append(pt)
    return msg


def scene_to_markers(scene: Scene, frame_id: str) -> MarkerArray:
    out = MarkerArray()
    for i, box in enumerate(scene.obstacles):
        m = Marker()
        m.header.frame_id = frame_id
        m.ns = "obstacles"
        m.id = i
        m.type = Marker.CUBE
        m.action = Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(c) for c in box.center)
        m.pose.orientation.z = float(np.sin(box.yaw / 2))
        m.pose.orientation.w = float(np.cos(box.yaw / 2))
        m.scale.x, m.scale.y, m.scale.z = (2.0 * float(h) for h in box.half_extents)
        m.color.r, m.color.g, m.color.b, m.color.a = 0.85, 0.45, 0.2, 0.9
        out.markers.append(m)
    return out


def path_marker(points: np.ndarray, frame_id: str) -> Marker:
    """End-effector trace of the planned path as a LINE_STRIP."""
    m = Marker()
    m.header.frame_id = frame_id
    m.ns = "ee_path"
    m.id = 0
    m.type = Marker.LINE_STRIP
    m.action = Marker.ADD
    m.pose.orientation.w = 1.0
    m.scale.x = 0.01
    m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 0.8, 0.3, 1.0
    m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in points]
    return m
