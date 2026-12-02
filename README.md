# ros2-arm-motion-planning

**Collision-free motion planning for a UR5e: RRT-Connect and RRT\* written from scratch, MuJoCo collision checking, shortcut smoothing and velocity/acceleration-limited time parameterization, exposed to ROS 2 Jazzy as a planning service that returns `trajectory_msgs/JointTrajectory`.**

![UR5e reaching into a shelf around obstacles](media/demo.gif)

*Three random scenes. The red line is the raw RRT-Connect path of the end effector and the green line is the shortcut-smoothed path the arm actually executes. Each goal puts the tool flange inside a shelf compartment.*

---

## Highlights

- **The planners are my own code.** `RRT-Connect` and `RRT*` plan in the 6-D joint space. RRT\* runs either bidirectionally (B-RRT\*-style, the default) or as a single tree. Nearest-neighbour queries are vectorized NumPy. No OMPL or MoveIt is used.
- **Collision checking uses the real robot model.** The UR5e comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), with its capsule collision geometry. Each check calls `mj_kinematics` and `mj_collision` and covers self-collision, the floor and the obstacles. Obstacles carry a 1 cm safety margin.
- **Post-processing** has two steps. Random shortcutting plus greedy waypoint pruning shortens the path. A synchronized trapezoidal profile then keeps every joint within its velocity and acceleration limits.
- **The benchmark covers 60 random scenes.** Each scene has a shelf plus clutter, and the goal is inside the shelf. A scene is only kept if the straight-line motion would collide. Paths are re-verified at 4× finer resolution.
- **The ROS 2 Jazzy layer** is an `ament_python` node with a custom `.srv` (from an `ament_cmake` interface package), a launch file, a URDF and an RViz config. It has in-process and `launch_testing` tests, a GitHub Actions job in the `ros:jazzy` container, and a Dockerfile. It was built, tested and launched locally on a macOS source build of Jazzy (see [What is validated where](#what-is-validated-where)).
- **The URDF is generated from the MJCF**, and a test checks that URDF forward kinematics matches MuJoCo to 1e-7 over 50 random configurations. The ROS side therefore uses exactly the kinematics the planner used.

## Architecture

```mermaid
flowchart LR
    subgraph core["arm_planner (pure Python: numpy + mujoco)"]
        S[scene.py<br/>random shelf + clutter<br/>start/goal sampling] --> CC
        M[model.py<br/>Menagerie UR5e MJCF<br/>+ obstacle boxes via MjSpec] --> CC[collision.py<br/>mj_kinematics + mj_collision<br/>edge checks, clearance]
        CC --> P[planners/<br/>RRT-Connect · RRT*]
        P --> SM[smoothing.py<br/>random shortcuts + pruning]
        SM --> T[timing.py<br/>trapezoidal, vel/acc limits]
        M --> U[urdf.py<br/>MJCF → URDF]
    end
    subgraph ros["ROS 2 Jazzy workspace (ros2_ws/)"]
        N[planner_node<br/>~/plan_to_joint_goal<br/>~/plan_scene_goal] -->|JointTrajectory| PT[/planned_trajectory/]
        N -->|fake controller| JS[/joint_states/] --> RSP[robot_state_publisher] --> RV[RViz]
        N -->|MarkerArray| OB[/obstacles, planned_path/] --> RV
    end
    T --> N
    U -->|ur5e.urdf| RSP
```

## How it works

1. **Scenes** (`scene.py`). Each scene has a two-board shelf with side walls and a back panel at a random azimuth 0.55–0.65 m from the base, plus 2–4 random pillars or walls. Start and goal come from rejection sampling. The goal is a collision-free configuration whose tool flange lies *inside* the shelf compartment, which is a narrow passage in C-space. The start is a free configuration whose end effector is at least 0.4 m away. A pair is rejected if the straight joint-space segment between them is collision-free.
2. **Collision checking** (`collision.py`). The Menagerie model is compiled once per scene with `MjSpec`. The visual meshes are stripped, which makes compilation about 20× faster, and the obstacles are added as boxes. The filters work as follows: robot links collide with each other (MuJoCo skips parent/child pairs), with the floor and with the obstacles. Obstacles never collide with each other. An edge is checked at ≤ 0.02 rad joint steps in bisection order, so collisions are found early.
3. **RRT-Connect** grows two trees, one with greedy `EXTEND` and the other with `CONNECT`, and swaps them each iteration (Kuffner & LaValle 2000).
4. **RRT\*** uses k-nearest choose-parent and rewiring with `k = e(1+1/d)·log n` and cost propagation to descendants. The bidirectional mode grows a tree from each endpoint and keeps the cheapest connection found so far. After the first solution it refines for 1500 more iterations.
5. **Shortcutting** (`smoothing.py`) picks two random points by arc length, not only at waypoints. If the straight segment between them is free and shorter, it replaces the section in between. A greedy pass then prunes redundant waypoints. Path length never increases.
6. **Time parameterization** (`timing.py`). Each straight segment gets a trapezoidal (or triangular) profile in the path parameter. The profile is scaled by the joint that saturates first, so every joint respects `|q̇| ≤ π rad/s` (the UR5e datasheet value) and `|q̈| ≤ 3 rad/s²` (a conservative choice of mine). The arm comes to rest at each waypoint. That is the only way to follow a path with corners *exactly*, and after smoothing only about 5 waypoints remain.

## Results

Run: `python scripts/evaluate.py --scenes 60 --configs "RRT-Connect" "RRT* (bidirectional)"` (seeds 0–59, budget of 10 000 iterations, 60 s wall-clock backstop, 3 worker processes). Raw data is in [`results/results.csv`](results/results.csv) and [`results/summary.json`](results/summary.json).

| | RRT-Connect | RRT\* (bidirectional) |
|---|---:|---:|
| Success rate | **60/60 (100 %)** | **60/60 (100 %)** |
| Collision checks per query (median) | **2 328** | 101 723 |
| Planning time, median / p90 ⚠️ | 0.31 s / 1.04 s | 8.76 s / 15.7 s |
| Joint-space path length, raw → smoothed (median) | 13.1 → **7.30 rad** (−42 %) | 8.80 → **7.27 rad** (−16 %) |
| End-effector path length, raw → smoothed (median) | 3.53 → 1.66 m | 2.07 → 1.62 m |
| Waypoints, raw → smoothed (median) | 45 → 5 | 10 → 5 |
| Min. robot–obstacle clearance of the executed path (worst / median) | 9.5 mm / 10.3 mm | 9.3 mm / 10.1 mm |
| Trajectory duration (median) | 4.50 s | 4.53 s |

![planner comparison](media/planner_comparison.png)

**Reading the results:**
- RRT-Connect plus shortcutting is the practical choice here. It reaches essentially the same final path length as RRT\* (7.30 vs 7.27 rad median) with about 44× fewer collision checks. RRT\*'s optimality advantage shows up mostly *before* smoothing (8.8 vs 13.1 rad), and shortcutting removes most of that gap.
- ⚠️ **About the wall-clock times:** the benchmark ran on a shared M3 laptop with load averages of 100 to 300 from other jobs. Single collision checks measured 18 µs when the machine was quiet and about 80 µs under that load. Treat the times as upper bounds and use the **collision-check counts** for comparisons, since they do not depend on hardware. Success is decided by the iteration budget, not by the wall clock.
- **Clearance:** every executed path was re-checked at 0.005 rad steps, 4× finer than planning, against the exact obstacle distance (`mj_geomDistance`). No path penetrated an obstacle; the worst case was 9.3 mm from one. 17 of 120 paths dip slightly below the 10 mm margin (by at most 0.7 mm) between the discretized edge samples. That is the intended job of the margin: it absorbs discretization error. A unit test enforces "no contact at 4× resolution with a zero margin".

## What failed and how I fixed it

1. **Single-tree RRT\* could not find the shelf goals.** My first RRT\* grew one tree from the start with 5 % goal bias. On the first 60-scene run (10 s wall-clock timeout, results in [`results/ablation_rooting/`](results/ablation_rooting/)) it solved **8/60** scenes. RRT-Connect solved 60/60. The goal is inside a shelf compartment, and a single tree has to *hit* that narrow region with samples. Rooting the tree at the goal so it grows *out of* the narrow passage raised the rate to **55/60**. That was still not robust: in the 5 failing scenes the *start* was also constrained.
   - Next I tried a heuristic that roots the tree at whichever endpoint has the smaller collision-free neighbourhood, estimated from 100 Gaussian samples. It fixed **0 of those 5** scenes, so I dropped it.
   - The fix that worked was **bidirectional RRT\***: two RRT\* trees, one at each endpoint, which also try to connect to each other after every insertion. It solves **60/60** in the final benchmark.
2. **The fine-resolution test caught the safety margin being violated.** My first validity test re-checked paths at 4× resolution *with* the 1 cm margin, and it failed: between the 0.02 rad samples the arm comes up to 0.7 mm inside the margin. I changed the test to state the real guarantee, which is no contact at 4× resolution with a zero margin plus measured clearance > 5 mm. The README reports the true worst case (9.3 mm) instead of claiming 10 mm.
3. **Profiling found a slow joint-limit check.** Under cProfile, `np.all` on a 6-vector cost 74 µs per call, more than the 25 µs MuJoCo collision call itself. Joint limits are box constraints, so I now check them once at the edge endpoints, and the per-sample loop is just `mj_kinematics` plus `mj_collision`.
4. **ROS on macOS.**
   - CMake picked up Homebrew's Python 3.14 for `rosidl` and failed with `No module named 'em'`. Passing `-DPython3_EXECUTABLE` fixed it.
   - `colcon test` cannot load `rclpy` on macOS, because SIP strips `DYLD_LIBRARY_PATH` when colcon runs the tests through `/bin/sh`. Locally I run the package's pytest suite directly in the sourced environment. CI (Linux) uses `colcon test`.
   - `robot_state_publisher` from the source build occasionally aborts (exit −6) inside rclcpp's SIGINT handling at shutdown. The launch test therefore asserts the exit code of *our* node only.
   - `ros2 launch` in a backgrounded non-interactive shell ignores SIGINT, which once left an orphaned node behind. The smoke script stops it with SIGTERM.
   - zsh renices background jobs (`BG_NICE`). On a heavily loaded machine that starved the launched nodes, and service calls never returned. `scripts/ros_smoke.zsh` sets `NO_BG_NICE`.
5. **GIF colours.** The first GIF was 4.4 MB. The trace overlays then disappeared after palette quantization because they cover too few pixels. The fix was a shared adaptive palette seeded with a swatch of the overlay colours, which brought the file to 1.4 MB with visible traces.

## How to run

### Core library (any OS, Python ≥ 3.10)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,viz]"
pytest -q                                   # 20 tests, 5-15 s
python scripts/evaluate.py --scenes 60      # benchmark -> results/
python scripts/plot_results.py results/results.csv
python scripts/make_gif.py --seeds 7 3 12   # -> media/demo.gif
python scripts/export_urdf.py               # regenerate the ROS URDF
```

```python
from arm_planner import PlanningPipeline, random_scene
scene = random_scene(seed=7)
res = PlanningPipeline(scene, planner="rrt_connect").plan(scene.start, scene.goal)
times, q, qd, qdd = res.trajectory.sample_uniform(0.02)
```

### ROS 2 Jazzy with Docker (Linux / any Docker host)

```bash
docker build -t arm-motion-planning .
docker run --rm -it arm-motion-planning bash
# inside the container:
ros2 launch arm_motion_planning planner.launch.py &          # add rviz:=true with a display
ros2 service call /planner_node/plan_scene_goal std_srvs/srv/Trigger
ros2 service call /planner_node/plan_to_joint_goal arm_motion_planning_interfaces/srv/PlanToJointGoal \
  "{goal: [-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0], planner: rrt_star, timeout: 20.0, execute: true}"
ros2 topic echo --qos-durability transient_local /planned_trajectory
```

### ROS 2 Jazzy natively (Ubuntu 24.04)

```bash
pip install --break-system-packages .        # core + mujoco wheel
cd ros2_ws && rosdep install --from-paths src --ignore-src -y
colcon build && source install/setup.bash
colcon test && colcon test-result --verbose
ros2 launch arm_motion_planning planner.launch.py rviz:=true
```

### ROS 2 Jazzy from a macOS source build (how I ran it)

The ROS Python venv has no `mujoco`, so I install it into a project-local overlay instead of the ROS venv:

```bash
.venv/bin/pip install --target ros2_ws/.pydeps --no-deps mujoco==4.1.0 mujoco-core==4.1.0 glfw pyopengl
source scripts/ros_env.zsh          # sources ROS + sets PYTHONPATH=src:ros2_ws/.pydeps (edit paths inside)
cd ros2_ws && colcon build --symlink-install --cmake-args -DPython3_EXECUTABLE=$(which python)
source install/local_setup.zsh
(cd src/arm_motion_planning && python -m pytest test)   # colcon test can't load rclpy on macOS (SIP)
zsh ../scripts/ros_smoke.zsh        # launch, call both services, echo the trajectory
```

### ROS interface

| Name | Type | |
|---|---|---|
| `/planner_node/plan_to_joint_goal` | `arm_motion_planning_interfaces/srv/PlanToJointGoal` | goal, optional start (default: current state), planner, timeout, execute → success, message, planning_time, path_length, `JointTrajectory` |
| `/planner_node/plan_scene_goal` | `std_srvs/srv/Trigger` | plan and execute to the scene's built-in shelf goal (demo) |
| `/planned_trajectory` | `trajectory_msgs/JointTrajectory` (transient local) | positions, velocities and accelerations every 20 ms |
| `/joint_states` | `sensor_msgs/JointState` | built-in fake controller that plays back executed trajectories (drives `robot_state_publisher`/RViz) |
| `/obstacles`, `/planned_path` | `visualization_msgs/MarkerArray`, `Marker` | scene boxes and end-effector trace |

Parameters live in `config/planner.yaml`: `scene_seed`, `scene_file` (JSON from `Scene.to_json()`), `planner`, `timeout`, `sample_dt`, `publish_rate` and `frame_id`.

## What is validated where

| | Where it ran |
|---|---|
| Core library, 20 pytest tests, ruff, mypy | locally (macOS, Python 3.12) |
| Benchmark, plots, GIF | locally |
| URDF ↔ MuJoCo FK equivalence | locally (pytest) |
| `colcon build` of both ROS packages | locally, on a ROS 2 Jazzy **source build on macOS** |
| ROS node tests (in-process service calls + `launch_testing` smoke test, 5 tests) | locally: 5/5 passed in 3 consecutive runs (about 8 s each), by running pytest directly in the sourced environment (`colcon test` itself cannot load rclpy on macOS). ⚠️ That was before the final core changes (bidirectional RRT\*, iteration budgets, edge-check refactor). The node code did not change afterwards, but my re-runs against the final core hung, while the machine's load average was above 200 and FastDDS was shared with other jobs, so they are **not re-confirmed**. In the last attempt the test process sat idle while the launched node kept using CPU. I could not rule out a real regression in the time available. CI, or a quiet machine, needs to re-run them. |
| `ros2 launch` + `ros2 service call` + `ros2 topic echo` | locally, once (same caveat). `plan_scene_goal` returned `success=True` with "solved: 289 points, 136.8 ms", the node logged "6 waypoints, 8.26 rad, duration 5.75 s", and `ros2 topic echo /planned_trajectory` printed the full `JointTrajectory` (6 named joints, positions/velocities/accelerations, `time_from_start`). In the same session a `plan_to_joint_goal` call with the *old single-tree* RRT\* timed out after 10 s, one of the failures behind the bidirectional rewrite. |
| RViz config | **not run**: rviz2 is not in the local build. It ships for users who have it. |
| GitHub Actions (`core.yml`, `ros.yml` in `ros:jazzy` with `colcon test`), Dockerfile | **written but not yet executed**: no Docker on the dev machine and the repo has not been pushed yet. The first push will run them. |

## Limitations and next steps

- **Time parameterization stops at every waypoint.** Next I would add path blending plus TOPP-RA or Kunz–Stilman time-optimal parameterization, for continuous-velocity motion through waypoints.
- **Edge checking is discretized.** The margin absorbs this (measured worst case: 0.7 mm into the 10 mm margin). Conservative advancement or swept-volume checks would give a hard guarantee.
- **Speed.** Collision checking makes one Python→C call per state. Batching through `mujoco.rollout`, or a C++ planner core, would cut planning time a lot. A KD-tree or GNAT would help larger RRT\* trees.
- **Integration.** Add a `FollowJointTrajectory` action client so the node can drive `ros2_control` or a real UR driver, and add planning-scene updates from perception (octomap / `moveit_msgs/PlanningScene`).
- **Algorithms.** Informed RRT\*, BIT\*, and goals given as an end-effector pose through IK instead of a joint configuration.

## Credits and licenses

The code is MIT ([LICENSE](LICENSE)). The UR5e model is vendored unmodified from MuJoCo Menagerie (BSD-3-Clause, © 2018 ROS Industrial Consortium) and is itself derived from [ros-industrial/universal_robot](https://github.com/ros-industrial/universal_robot). See [THIRD_PARTY.md](THIRD_PARTY.md).
