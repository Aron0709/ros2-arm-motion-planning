# Local (macOS, source-built ROS 2 Jazzy) environment for the ROS layer.
# The ROS Python venv has numpy but not mujoco, so mujoco is installed into a
# project-local overlay (ros2_ws/.pydeps, created with
#   .venv/bin/pip install --target ros2_ws/.pydeps --no-deps mujoco==4.1.0 mujoco-core==4.1.0 glfw pyopengl
# ) and the core library is taken from src/ via PYTHONPATH.
# Adjust ROS_SETUP / ROS_PY_BIN to your installation.
REPO="${0:A:h:h}"
: "${ROS_SETUP:=/Users/aron/Documents/Loch_drones/ros2_jazzy/install/local_setup.zsh}"
: "${ROS_PY_BIN:=/Users/aron/ros2_jazzy_py312/bin}"
. "$ROS_SETUP"
export PATH="$ROS_PY_BIN:$PATH"
export PYTHONPATH="$REPO/src:$REPO/ros2_ws/.pydeps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2
[ -f "$REPO/ros2_ws/install/local_setup.zsh" ] && . "$REPO/ros2_ws/install/local_setup.zsh"
