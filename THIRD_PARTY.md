# Third-party content

| Path | Source | License |
|---|---|---|
| `src/arm_planner/assets/universal_robots_ur5e/` | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e), commit `79a68d43c43bf2a2b281495be4c0fe7759506db2`, unmodified | BSD-3-Clause (Copyright 2018 ROS Industrial Consortium), see `LICENSE` in that folder |
| `ros2_ws/src/arm_motion_planning/urdf/ur5e.urdf` | Generated from the Menagerie MJCF by `scripts/export_urdf.py` (kinematics identical, capsule collision geometry as primitives). The Menagerie model itself derives from [ros-industrial/universal_robot](https://github.com/ros-industrial/universal_robot). | BSD-3-Clause (derived work) |
