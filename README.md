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
- **Human in the workspace (edge case).** The arm keeps working while a person walks in. ISO/TS 15066 speed & separation monitoring as stop-and-go is compared with prediction-aware replanning that keeps the same SSM safety layer. Over 300 episodes there were 0 separation violations, and protective-stop time dropped 65 %. See [the section below](#edge-case-a-human-walks-into-the-workspace).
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

## Edge case: a human walks into the workspace

![SSM stop-and-go (left) vs prediction-aware replanning (right)](media/hri_ssm_vs_predictive.gif)

*Same task, same scripted person (`approach` scenario, seed 0), played at 1.5× speed. Left: the arm follows its nominal path and the ISO/TS 15066 speed & separation monitor holds it in a protective stop for 6.6 s while the person works at the bench (the capsule turns red). Right: the same SSM layer, plus a planner that predicts the person and switches to a retract–swing–extend path around them. It finishes in 20.5 s instead of 25.4 s with no protective stop. Green dots: flange trail. Blue ghosts: predicted occupancy.*

### Problem

The arm shuttles between a pick pose and a place pose (4 round trips, 0.4 s at each pose). A person walks into the cell while it works. The person is a vertical capsule (r = 0.2 m, 1.6 m tall) driven as a MuJoCo mocap body. Safety follows **speed & separation monitoring (SSM, ISO/TS 15066 §5.5.4)**: every robot collision geom must stay at least the protective separation distance from the person,

`S_p = v_h (T_r + T_s) + v_r T_r + v_r T_s / 2 + C + Z`, with `T_r = 0.1 s`, `T_s = 0.3 s`, `C = Z = 0.1 m`.

Here `v_h` is the person's speed towards that geom and `v_r` the geom's speed towards the person. Both are taken along the line between the closest points and clipped at zero. The person's velocity is a finite difference of the tracked position. Its lag is bounded by `a_max·dt` with `a_max = 3 m/s²` (the scripted walks are acceleration-limited and a test checks it), and that bound is added to `v_h`. If any geom is closer than `S_p` at zero robot speed, the arm stops. Otherwise the path speed is scaled down until every geom satisfies `d ≥ S_p`.

Three scripted scenarios, 50 seeds each, the identical walk for both controllers (`hri.make_scenario`):
- **crossing:** the person crosses the front of the cell four times at 0.8–1.5 m/s, 0.9–1.15 m from the base, pausing at each end.
- **approach:** the person walks up to a bench in the middle of the arm's sweep (0.9–1.05 m from the base), works there for 4–10 s, then leaves.
- **wander:** 4–7 random stops in front of the robot.

A bench edge keeps the person at least 0.85 m from the base axis. Walks that would cut through the robot are routed around it.

### Approach (`src/arm_planner/hri.py`)

- **Baseline, `ssm`:** follow the human-agnostic path (a straight joint-space move) and let the SSM layer slow and stop the arm. This is the classic reactive stop-and-go.
- **New, `predictive`:** the same SSM layer stays in place as the safety layer and runs on every control step. On top of it, `HRIController` does the following (in the spirit of Tonola et al., RO-MAN 2021, and arXiv 2503.07192):
  1. **Predict** the person over 1 s with constant velocity, made braking-aware: a person who is clearly slowing down is predicted to stop. Speeds under 0.3 m/s count as standing. Predictions never pass the bench edge.
  2. **Score the current path by simulating the SSM layer against the prediction.** The score is the predicted time to finish the motion, stops included. This step costs 2.5 ms on average.
  3. If the predicted SSM delay exceeds 0.15 s, **generate candidates around the predicted occupancy**. RRT-Connect plus shortcutting plans against capsules swept along the predicted walk (inflated by `C + Z` + 0.1 m) for the 1 s, 0.5 s and 0 s horizons. Two "retract–swing–extend" paths through a folded-arm pose are also tried. Each candidate is scored with the same SSM simulation. One is taken only if it is predicted to finish ≥ 0.4 s sooner.
  4. **Switch safely:** brake along the current path (path-consistent, 0.25 s from full speed), wait for the planner if it is still running (the measured wall-clock planning time is charged to the cycle), and start the new path at rest.

Both modes are checked independently on every step against **ground truth**: the true human velocity and the commanded robot velocity.

### Results

Run: `python scripts/evaluate_hri.py --seeds 50` (150 paired episodes per mode). Raw data is in [`results/hri/results.csv`](results/hri/results.csv) and [`results/hri/summary.json`](results/hri/summary.json). Without any interference the task takes 17.92 s.

| all 150 episodes | SSM stop-and-go | prediction-aware + SSM |
|---|---:|---:|
| Task success | 150/150 | 150/150 |
| Cycle time, mean / median / p90 | 19.43 / 18.69 / 21.52 s | **19.12** / 18.80 / **20.71 s** |
| Protective stops (total) / episodes with ≥ 1 stop | 164 / 90 | **116 / 75** |
| Time in protective stop, mean per episode | 0.99 s | **0.35 s** (−65 %) |
| SSM violations vs ground truth (steps with `d < S_p` while moving) | **0** | **0** |
| Min. separation while moving (worst episode) | 0.202 m | 0.211 m |
| Planning time per replan decision, mean / max | – (nominal plan 0.6 ms) | 47 ms / 341 ms |
| Monitoring (score current path), mean / max | – | 2.5 ms / 88 ms |

| per scenario: mean cycle time, stop time | SSM | prediction-aware | paired: faster / equal / slower |
|---|---:|---:|---:|
| crossing | 18.46 s, 0.30 s | 18.46 s, 0.23 s | 2 / 46 / 2 |
| approach | 20.17 s, 1.62 s | **19.29 s, 0.15 s** (p90 25.6 → **20.6 s**) | 13 / 25 / 12 |
| wander | 19.66 s, 1.04 s | 19.62 s, 0.67 s | 10 / 28 / 12 |

**Reading the results:**
- **Safety holds in both modes.** Across all 300 episodes the ground-truth check found 0 steps where the arm moved closer than `S_p`. While moving, the arm never got closer than 0.202 m, just above `C + Z = 0.2 m`, which is the closest SSM allows next to a person standing still.
- **The prediction-aware arm stops much less.** Protective-stop time drops by 65 % and the number of stops by 29 %.
- **The cycle-time gain is concentrated where the person lingers in the arm's sweep.** In `approach`, the SSM arm is held for up to 6.6 s per episode, and prediction removes almost all of it: mean −0.89 s, and the p90 falls from 25.6 to 20.6 s. Over all scenarios the mean gain is modest (−0.31 s, −1.6 %).
- **It is not a free win.** In 26 of 150 pairs the prediction-aware arm was *slower*, by a median of 0.57 s (max 2.86 s). The person did something the predictor did not foresee (left early, or turned), so a detour or a braking-to-switch did not pay off. When it was faster, the median gain was 2.1 s (max 6.5 s).
- **Crossings at walking speed gain nothing.** The person is in the way for only ~0.3 s, less than a brake-and-switch costs, so the decision rule correctly almost never replans.
- **Tuning disclosure.** The decision thresholds were tuned on seeds 0–19. On the held-out seeds 20–49 the picture is the same: stop time 1.01 → 0.35 s, cycle time 19.43 → 19.16 s, 14 faster vs 20 slower pairs. Planning time includes the score simulations and was measured on the shared laptop (other jobs running).
- **Predictor ablation** ([`results/hri/ablation_cv_predictor/`](results/hri/ablation_cv_predictor/), `--predictor cv`). Plain constant velocity gives 19.21 s mean cycle time vs 19.12 s braking-aware, and 31 vs 26 slower pairs. Its main failure is the `wander` scenario, where it ends up *slower* than the baseline on average (+0.12 s).

### What failed and how I fixed it

1. **Replanning on any predicted conflict made the arm slower.** My first predictive controller replanned whenever the current path intersected the inflated predicted occupancy. Each switch costs a controlled stop, so it lost to plain SSM in most episodes (e.g. approach seed 0: 21.9 s vs 19.1 s). The fix was to **score paths by simulating the SSM layer against the prediction** and to replan only when the predicted delay exceeds 0.15 s and a candidate is predicted to save ≥ 0.4 s.
2. **Inflating the occupancy by the full `S_p` blocked the whole cell.** With `v_h (T_r + T_s)` added to the capsules *and* the capsules swept along the predicted walk, a walking person blocked every configuration and every replan failed. The sweep already covers the person's own motion, so the inflation is now only `C + Z` + 0.1 m. In addition, when the arm is already inside the inflation (stopped next to the person), the inflation shrinks just enough to let the planner leave.
3. **A one-step-lagged velocity estimate caused real SSM violations.** In the first runs the ground-truth check flagged a violation (−37 mm) when the person changed direction. The scripted walk had instantaneous velocity changes, and the finite-difference estimate lagged one step. Fix: the walks are now acceleration-limited (box-filtered velocity, ≤ 3 m/s², tested), and the controller adds the provable lag bound `a_max·dt` to the person's speed. That gave 0 violations in all 300 episodes.
4. **Constant velocity over-predicted a person walking up to the bench.** The predictor had them walk on into the robot. That triggered detours that turned out slower once they stopped at the bench (several `approach` seeds). Three fixes: the **bench-edge prior**, holding a predicted person still once they reach it, and the **braking-aware predictor**. The ablation above quantifies the last one.
5. **Scenario bug: the person walked through the robot.** A test asserting the minimum distance to the base found a `wander` path at 0.69 m. A straight walk between two stops at the edge cuts the chord across the cell. Walks are now routed along an arc around the robot. A related smoothing bug also lost 6 cm of displacement at the start of a path, because the filter pushed motion before t = 0.
6. **A person "beyond range" stopped the arm forever.** `mj_geomDistance` returns `distmax` with zeroed witness points when the geoms are farther apart than the query range. The zero direction vector was treated like penetration (scale 0), so in ROS, with no person published, the arm would never move. A controller test caught it. Distances at the query range now mean "unconstrained".
7. **The ROS launch smoke test hung after my new node tests.** A test that expects `hri_mode` validation to raise left a half-constructed `planner_node` alive with its services registered. The launch test's service call was then answered by that zombie, which never replies. The parameter is now validated before any service is created, and the test asserts that no service is left behind.

### ROS 2 interface

`hri_mode` parameter / launch argument: `none` (default, previous behaviour), `ssm` or `predictive`. The node subscribes to `human_pose` (`geometry_msgs/PointStamped`, the person's axis in `world`). The fake controller runs the same `HRIController` as the benchmark and publishes the speed scale on `~/ssm_scale` (`std_msgs/Float64`). A path switched around the person is re-published on `planned_trajectory`.

```bash
ros2 launch arm_motion_planning planner.launch.py hri_mode:=predictive &
ros2 topic pub -r 30 /human_pose geometry_msgs/msg/PointStamped "{header: {frame_id: world}, point: {x: -1.0, y: 0.2}}" &
ros2 service call /planner_node/plan_scene_goal std_srvs/srv/Trigger
ros2 topic echo /planner_node/ssm_scale
```

`test/test_hri_node.py` checks three things:
- A person published at the tool keeps the arm in a protective stop (scale 0, joints unchanged).
- The arm resumes once the person leaves.
- Predictive mode plans and executes.

### Limitations

- **Idealized perception.** The person is a single capsule with perfect mocap tracking at 50 Hz. There is no occlusion, no sensor noise and no limbs. A real setup needs a skeleton tracker, and `Z` would have to cover its error.
- **Simplified robot-side SSM.** The arm's stopping is modelled by the `T_s` term, and the speed scale may drop instantly. Real robots need a stopping-distance model per pose and payload.
- **Simple predictor.** It is constant-velocity or braking-aware. A learned or goal-directed model that knows the bench and exit locations would avoid most of the "slower" episodes.
- **Path-only replanning.** There is no task reordering (e.g. place first while the person blocks the pick side) and no speed-profile optimisation. Both would help the crossing case.
- **Shared-machine timing.** Replanning latency is the wall-clock time measured on a shared laptop and is charged to the cycle time, so episode results are not bit-reproducible across machines.

## How to run

### Core library (any OS, Python ≥ 3.10)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,viz]"
pytest -q                                   # 38 tests, ~5-15 s
python scripts/evaluate.py --scenes 60      # benchmark -> results/
python scripts/plot_results.py results/results.csv
python scripts/make_gif.py --seeds 7 3 12   # -> media/demo.gif
python scripts/export_urdf.py               # regenerate the ROS URDF
python scripts/evaluate_hri.py --seeds 50   # human-in-the-workspace benchmark -> results/hri/
python scripts/make_hri_gif.py              # -> media/hri_ssm_vs_predictive.gif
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

Parameters live in `config/planner.yaml`: `scene_seed`, `scene_file` (JSON from `Scene.to_json()`), `planner`, `timeout`, `sample_dt`, `publish_rate`, `frame_id` and `hri_mode` (`none` | `ssm` | `predictive`, see [the edge-case section](#ros-2-interface)). With `hri_mode` set, the node also subscribes to `human_pose` and publishes `~/ssm_scale`.

## What is validated where

| | Where it ran |
|---|---|
| Core library, 38 pytest tests, ruff, mypy | locally (macOS, Python 3.12) |
| Benchmark, plots, GIF | locally |
| URDF ↔ MuJoCo FK equivalence | locally (pytest) |
| `colcon build` of both ROS packages | locally, on a ROS 2 Jazzy **source build on macOS** |
| ROS node tests (in-process service calls, `launch_testing` smoke test, human-aware execution: 8 tests) | locally: 8/8 passed in two consecutive runs (about 11 s each) after the human-in-the-workspace work, by running pytest directly in the sourced environment (`colcon test` itself cannot load rclpy on macOS). This also re-confirms the 5 older tests, which had hung in earlier runs on a heavily loaded machine. |
| `ros2 launch ... hri_mode:=predictive` + `ros2 topic pub /human_pose` + service call | locally, once: the node planned the shelf goal (128 ms) and published `~/ssm_scale` |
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
