#!/usr/bin/env python3
"""Regenerate the ROS package's URDF from the MuJoCo planning model."""

from pathlib import Path

from arm_planner.urdf import generate_urdf

OUT = Path(__file__).resolve().parents[1] / "ros2_ws/src/arm_motion_planning/urdf/ur5e.urdf"

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(generate_urdf())
    print(f"wrote {OUT}")
