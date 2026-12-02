# ROS 2 Jazzy image with the core planner + ROS packages built.
#   docker build -t arm-motion-planning .
#   docker run --rm -it arm-motion-planning ros2 launch arm_motion_planning planner.launch.py
FROM ros:jazzy

SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive PIP_BREAK_SYSTEM_PACKAGES=1 OMP_NUM_THREADS=2

RUN apt-get update && apt-get install -y --no-install-recommends python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /ws
# core library (pulls the `mujoco` wheel from PyPI; no rosdep key exists for it)
COPY pyproject.toml README.md LICENSE /ws/core/
COPY src /ws/core/src
RUN pip3 install --no-cache-dir /ws/core

COPY ros2_ws/src /ws/ros2_ws/src
RUN apt-get update && rosdep update --rosdistro jazzy \
    && rosdep install --from-paths /ws/ros2_ws/src --ignore-src -y --rosdistro jazzy \
    && rm -rf /var/lib/apt/lists/*
RUN source /opt/ros/jazzy/setup.bash && cd /ws/ros2_ws && colcon build

RUN echo 'source /ws/ros2_ws/install/setup.bash' >> /root/.bashrc
COPY docker/entrypoint.sh /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
