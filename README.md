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

Two rounds of work. Round 1 (below the round-2 summary) built the safety layer and a first prediction-aware planner. Round 2 tried to make the planner less conservative and tested it on harder scenarios with held-out seeds. **Short version of round 2:** the new `proactive` mode cut the episodes where the human-aware arm is *slower* than plain SSM from 62/300 to 21/300 on the shuttle task, with 0 SSM violations, but its mean cycle-time gain (−1.4 %) is no larger than the round-1 planner's on the same held-out episodes (−1.3 %). On a heavily loaded laptop, measured planning latency is charged to the cycle time. With planning treated as instantaneous (half the seeds), the proactive mode reaches −2.05 % and is slower than SSM in only 4 of 150 pairs. The intended big win, reordering subtasks around a person, did not materialise on the station task (±0 %). Details and the reasons are in [Round 2](#round-2-better-prediction-a-less-conservative-decision-layer-harder-scenarios).

![SSM stop-and-go (left) vs prediction-aware replanning (right)](media/hri_ssm_vs_predictive.gif)

*Same task, same scripted person (`approach` scenario, seed 0), played at 1.5× speed. Left: the arm follows its nominal path and the ISO/TS 15066 speed & separation monitor holds it in a protective stop for 6.6 s while the person works at the bench (the capsule turns red). Right: the same SSM layer, plus a planner that predicts the person and switches to a retract–swing–extend path around them. It finishes in 20.5 s instead of 25.4 s with no protective stop. Green dots: flange trail. Blue ghosts: predicted occupancy.*

### Round 1: problem

The arm shuttles between a pick pose and a place pose (4 round trips, 0.4 s at each pose). A person walks into the cell while it works. The person is a vertical capsule (r = 0.2 m, 1.6 m tall) driven as a MuJoCo mocap body. Safety follows **speed & separation monitoring (SSM, ISO/TS 15066 §5.5.4)**: every robot collision geom must stay at least the protective separation distance from the person,

`S_p = v_h (T_r + T_s) + v_r T_r + v_r T_s / 2 + C + Z`, with `T_r = 0.1 s`, `T_s = 0.3 s`, `C = Z = 0.1 m`.

Here `v_h` is the person's speed towards that geom and `v_r` the geom's speed towards the person. Both are taken along the line between the closest points and clipped at zero. The person's velocity is a finite difference of the tracked position. Its lag is bounded by `a_max·dt` with `a_max = 3 m/s²` (the scripted walks are acceleration-limited and a test checks it), and that bound is added to `v_h`. If any geom is closer than `S_p` at zero robot speed, the arm stops. Otherwise the path speed is scaled down until every geom satisfies `d ≥ S_p`.

Three scripted scenarios, 50 seeds each, the identical walk for both controllers (`hri.make_scenario`):
- **crossing:** the person crosses the front of the cell four times at 0.8–1.5 m/s, 0.9–1.15 m from the base, pausing at each end.
- **approach:** the person walks up to a bench in the middle of the arm's sweep (0.9–1.05 m from the base), works there for 4–10 s, then leaves.
- **wander:** 4–7 random stops in front of the robot.

A bench edge keeps the person at least 0.85 m from the base axis. Walks that would cut through the robot are routed around it.

### Round 1: approach (`src/arm_planner/hri.py`)

- **Baseline, `ssm`:** follow the human-agnostic path (a straight joint-space move) and let the SSM layer slow and stop the arm. This is the classic reactive stop-and-go.
- **New, `predictive`:** the same SSM layer stays in place as the safety layer and runs on every control step. On top of it, `HRIController` does the following (in the spirit of Tonola et al., RO-MAN 2021, and arXiv 2503.07192):
  1. **Predict** the person over 1 s with constant velocity, made braking-aware: a person who is clearly slowing down is predicted to stop. Speeds under 0.3 m/s count as standing. Predictions never pass the bench edge.
  2. **Score the current path by simulating the SSM layer against the prediction.** The score is the predicted time to finish the motion, stops included. This step costs 2.5 ms on average.
  3. If the predicted SSM delay exceeds 0.15 s, **generate candidates around the predicted occupancy**. RRT-Connect plus shortcutting plans against capsules swept along the predicted walk (inflated by `C + Z` + 0.1 m) for the 1 s, 0.5 s and 0 s horizons. Two "retract–swing–extend" paths through a folded-arm pose are also tried. Each candidate is scored with the same SSM simulation. One is taken only if it is predicted to finish ≥ 0.4 s sooner.
  4. **Switch safely:** brake along the current path (path-consistent, 0.25 s from full speed), wait for the planner if it is still running (the measured wall-clock planning time is charged to the cycle), and start the new path at rest.

Both modes are checked independently on every step against **ground truth**: the true human velocity and the commanded robot velocity.

### Round 1: results

Run: `python scripts/evaluate_hri.py --legacy --seeds 50 --first-seed 0 --out results/hri` (150 paired episodes per mode; at the time the script had no flags beyond `--seeds`). Raw data is in [`results/hri/results.csv`](results/hri/results.csv) and [`results/hri/summary.json`](results/hri/summary.json). Without any interference the task takes 17.92 s.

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

### Round 1: what failed and how I fixed it

1. **Replanning on any predicted conflict made the arm slower.** My first predictive controller replanned whenever the current path intersected the inflated predicted occupancy. Each switch costs a controlled stop, so it lost to plain SSM in most episodes (e.g. approach seed 0: 21.9 s vs 19.1 s). The fix was to **score paths by simulating the SSM layer against the prediction** and to replan only when the predicted delay exceeds 0.15 s and a candidate is predicted to save ≥ 0.4 s.
2. **Inflating the occupancy by the full `S_p` blocked the whole cell.** With `v_h (T_r + T_s)` added to the capsules *and* the capsules swept along the predicted walk, a walking person blocked every configuration and every replan failed. The sweep already covers the person's own motion, so the inflation is now only `C + Z` + 0.1 m. In addition, when the arm is already inside the inflation (stopped next to the person), the inflation shrinks just enough to let the planner leave.
3. **A one-step-lagged velocity estimate caused real SSM violations.** In the first runs the ground-truth check flagged a violation (−37 mm) when the person changed direction. The scripted walk had instantaneous velocity changes, and the finite-difference estimate lagged one step. Fix: the walks are now acceleration-limited (box-filtered velocity, ≤ 3 m/s², tested), and the controller adds the provable lag bound `a_max·dt` to the person's speed. That gave 0 violations in all 300 episodes.
4. **Constant velocity over-predicted a person walking up to the bench.** The predictor had them walk on into the robot. That triggered detours that turned out slower once they stopped at the bench (several `approach` seeds). Three fixes: the **bench-edge prior**, holding a predicted person still once they reach it, and the **braking-aware predictor**. The ablation above quantifies the last one.
5. **Scenario bug: the person walked through the robot.** A test asserting the minimum distance to the base found a `wander` path at 0.69 m. A straight walk between two stops at the edge cuts the chord across the cell. Walks are now routed along an arc around the robot. A related smoothing bug also lost 6 cm of displacement at the start of a path, because the filter pushed motion before t = 0.
6. **A person "beyond range" stopped the arm forever.** `mj_geomDistance` returns `distmax` with zeroed witness points when the geoms are farther apart than the query range. The zero direction vector was treated like penetration (scale 0), so in ROS, with no person published, the arm would never move. A controller test caught it. Distances at the query range now mean "unconstrained".
7. **The ROS launch smoke test hung after my new node tests.** A test that expects `hri_mode` validation to raise left a half-constructed `planner_node` alive with its services registered. The launch test's service call was then answered by that zombie, which never replies. The parameter is now validated before any service is created, and the test asserts that no service is left behind.

### Round 2: better prediction, a less conservative decision layer, harder scenarios

![SSM stop-and-go (left) vs the round-2 proactive mode (right)](media/hri_round2_ssm_vs_proactive.gif)

*`shared_bench` scenario, held-out seed 96, shuttle task, 1.5× speed. A worker keeps coming back to a bench in the arm's sweep and fetches parts from a rack in between. Left: plain SSM, 4 protective stops (5.2 s) and 25.1 s. Right: the proactive mode infers from the walking direction that the worker is heading for the bench, predicts them stopping there (blue ghosts) and swings round them once, which saves 2.1 s (23.1 s, 1.5 s of stops). Because measured planning time is charged to the cycle, this re-run differs from the benchmark row for the same seed (21.5 s).*

**Goal of this round:** a clearly larger cycle-time gain than round 1's −1.6 %, still with 0 SSM violations, and fewer episodes in which the human-aware arm is slower than plain SSM. Following Tonola et al. (RO-MAN 2021) and arXiv 2503.07192, I worked on three fronts.

#### What I built

1. **Better human-motion prediction** (`src/arm_planner/human_prediction.py`, selectable per mode with `HRIConfig.predictor` or the ROS parameter `hri_predictor`):
   - `intent`, goal-directed and intention-aware. The cell now has a map of two shared benches in the arm's sweep, two supply racks and three doors. From the walking direction over the last 0.6 s the predictor infers which mapped place the person is heading to: the nearest goal that lies on the walking line, with a lateral tolerance and an angle test. It then predicts that the person walks there and decelerates to a stop, using a 0.5 s stopping gait. A person heading towards the robot with no mapped goal ahead is predicted to stop at the bench edge. Otherwise it falls back to the braking-aware constant-velocity model `cv_brake`.
   - `learned`, a ridge regression from the last 1 s of motion to the next 1 s of displacements. It works in the polar frame of the cell (radial/tangential to the robot), plus range features. It is trained only on scripted walks with **seeds 1000–1299** (`scripts/train_predictor.py`, 45×20 weights shipped in `data/ridge_predictor.npz`). All evaluation uses seeds < 100.
2. **A less conservative decision layer**, the new mode `proactive` (`HRIController`). It keeps the same SSM safety layer and adds:
   - **Gain-gated replanning.** As in round 1, a candidate path must be predicted to finish ≥ 0.4 s sooner, with the brake-and-switch cost included. New: it must *also* be faster under a second, independent motion model (`check_predictor`, default `cv_brake`). If the two models disagree, the arm keeps its path.
   - **Anticipatory speed scaling** (trajectory scaling in the spirit of Tonola/Pupa). Every 0.1 s the SSM simulation is rerun with the path speed capped at 1.0 / 0.7 / 0.45 / 0.25 for the next second, and the best cap is applied. The arm slows down early instead of driving into a stop, with no path switch. This is implemented and tested, but **off by default** because it did not pay off (ablation below).
   - **Dynamic task order** (`choose_next`). In a free-order task the next subtask is chosen by predicted finish time under SSM against the predicted people, plus the human-free cost of the rest of the task (exact dynamic programming), plus the predicted delay of *leaving* that station afterwards. It deviates from the default order only for a predicted gain of ≥ 0.2 s.
3. **A new task and three new scenarios.** The **`stations`** task has four work stations across the front of the cell. Each needs two operations (1 s of work each) in any order, and the same station is never visited twice in a row. The baseline follows the human-free optimal order, found by DP, so reordering can only gain from the people. The new scenarios run on the cell map:
   - **`shared_bench`:** a worker does 3–4 work sessions of 2–5 s at a bench in the sweep and fetches parts from a rack in between.
   - **`two_humans`:** that worker (2 visits) plus a second person crossing the cell twice. The world, SSM check, tracker and occupancy all handle several people.
   - **`hesitant`:** a person who stops unpredictably mid-walk, 1–2 times per leg for 0.5–2.5 s, and in 30 % of the stops steps back first. None of these stops is at a mapped place.

   The original three scenarios are unchanged; a test checks this.

#### Prediction accuracy (open loop, held-out seeds 50–99)

Run: `python scripts/evaluate_prediction.py --leave-one-out` writes [`results/hri/prediction/summary.json`](results/hri/prediction/summary.json). Every 0.1 s while a person is within 3 m, each predictor forecasts 0.5 s and 1.0 s ahead (71 428 forecasts per horizon). The table gives the mean position error in cm at 0.5 s / 1.0 s.

| scenario | `cv` | `cv_brake` (round 1) | `intent` | `learned` |
|---|---:|---:|---:|---:|
| crossing | 5.2 / 20.0 | **4.3 / 17.6** | 5.1 / 20.1 | 4.6 / 17.9 |
| approach | 4.8 / 18.2 | 4.1 / 16.0 | 4.1 / 14.2 | **3.8 / 14.0** |
| wander | 7.4 / 25.8 | 6.3 / 22.8 | 7.0 / 24.3 | **5.7 / 21.5** |
| shared_bench | 7.7 / 27.5 | 6.6 / 24.6 | 6.3 / 20.5 | **5.4 / 20.2** |
| two_humans | 5.8 / 21.3 | 4.9 / 19.0 | **4.7 / 16.4** | 4.8 / 18.1 |
| hesitant | 8.4 / 27.9 | 7.1 / 24.7 | 7.5 / **23.5** | **6.4** / 23.6 |
| **all** | 6.7 / 23.9 | 5.7 / 21.2 | 5.9 / 20.0 | **5.2 / 19.6** |

- **At 1.0 s, `intent` cuts the error by 11–17 %** where people go to mapped places (`approach`, `shared_bench`, `two_humans`). It is worse than `cv_brake` where they don't (`crossing` +14 %, `wander` +7 %), because someone walking along the bench line looks like someone walking *to* the bench.
- **`learned` has the lowest mean error and a much lower p90 at 1.0 s** (45 cm vs 62 cm for `cv_brake` and `intent`). It is also *worse than `cv_brake` by more than 5 cm in 38 % of the forecasts*. It hedges: it predicts partial slowing for everyone, which is wrong for people who keep walking. Retrained without a scenario and tested on it (leave-one-scenario-out), its 1.0 s error rises by 0–5 cm (e.g. `crossing` 17.9 → 23.2 cm, `two_humans` 18.1 → 19.9 cm). It does not generalise beyond the walking patterns it has seen.

#### Closed-loop results (held-out seeds 50–99)

Run: `python scripts/evaluate_hri.py --seeds 50 --first-seed 50 --workers 3` writes [`results/hri/round2/`](results/hri/round2/). That is 2 tasks × 6 scenarios × 50 seeds × 3 modes = 1 800 episodes. Every mode sees the identical walks. Seeds 50–99 were never used during development. All tuning (and every failed idea below) used seeds 0–19. Without people, the shuttle takes 17.92 s and the station task 17.78 s.

**Shuttle task** (A ↔ B, fixed order). Each cell gives the mean cycle time in s and its paired change vs SSM. The proactive column adds the bootstrap 95 % CI of the paired difference in s. "f/e/s" is the number of paired episodes that were faster / equal / slower than SSM, and *p* is the exact sign test of the proactive mode.

| scenario | SSM | predictive (round 1) | proactive (round 2) | f/e/s predictive | f/e/s proactive | *p* proactive | stop time per episode SSM / pred. / proact. |
|---|---:|---:|---:|---:|---:|---:|---:|
| crossing | 18.49 | 18.50 (+0.0 %) | 18.49 (−0.0 %) [−0.00, +0.00] | 1/48/1 | 1/49/0 | 1 | 0.33 / 0.29 / 0.32 s |
| approach | 19.91 | 19.19 (−3.6 %) | 18.99 (−4.6 %) [−1.47, −0.44] | 10/24/**16** | 10/40/**0** | 0.002 | 1.49 / 0.12 / 0.17 s |
| wander | 19.47 | 19.68 (+1.1 %) | 19.60 (+0.7 %) [−0.01, +0.31] | 8/27/15 | 6/37/7 | 1 | 0.90 / 0.67 / 0.74 s |
| shared_bench | 22.22 | 21.65 (−2.6 %) | 21.64 (−2.6 %) [−1.01, −0.13] | 25/16/9 | 20/25/5 | 0.004 | 2.58 / 1.27 / 1.37 s |
| two_humans | 21.17 | 20.66 (−2.4 %) | 20.83 (−1.6 %) [−0.61, −0.13] | 20/25/5 | 16/30/4 | 0.012 | 1.88 / 0.73 / 0.92 s |
| hesitant | 19.68 | 19.70 (+0.1 %) | 19.63 (−0.2 %) [−0.15, +0.06] | 12/22/16 | 10/35/5 | 0.30 | 0.90 / 0.50 / 0.53 s |
| **all 300** | 20.16 | 19.90 (−1.3 %) | 19.86 (−1.4 %) [−0.43, −0.17] | 76/162/**62** | 63/216/**21** | < 0.001 | 1.34 / 0.60 / 0.67 s |

**Station task** (free order). The table has the same columns. The proactive mode reorders in 0.10 subtasks per episode on average.

| scenario | SSM | predictive | proactive | f/e/s predictive | f/e/s proactive | *p* proactive | stop time per episode |
|---|---:|---:|---:|---:|---:|---:|---:|
| crossing | 18.11 | 18.11 (+0.0 %) | 18.16 (+0.3 %) [+0.00, +0.13] | 0/50/0 | 0/47/3 | 0.25 | 0.21 / 0.21 / 0.20 s |
| approach | 18.79 | 18.76 (−0.2 %) | 18.59 (−1.1 %) [−0.44, −0.03] | 1/49/0 | 5/43/2 | 0.45 | 0.76 / 0.73 / 0.52 s |
| wander | 18.57 | 18.67 (+0.5 %) | 18.58 (+0.1 %) [−0.04, +0.06] | 3/42/5 | 4/44/2 | 0.69 | 0.55 / 0.46 / 0.44 s |
| shared_bench | 19.51 | 19.54 (+0.1 %) | 19.61 (+0.5 %) [−0.10, +0.29] | 1/47/2 | 1/44/5 | 0.22 | 1.33 / 1.32 / 1.24 s |
| two_humans | 19.20 | 19.23 (+0.2 %) | 19.18 (−0.1 %) [−0.15, +0.09] | 1/48/1 | 2/45/3 | 1 | 1.13 / 1.08 / 1.02 s |
| hesitant | 18.75 | 18.77 (+0.1 %) | 18.83 (+0.4 %) [−0.04, +0.24] | 0/48/2 | 2/43/5 | 0.45 | 0.65 / 0.65 / 0.60 s |
| **all 300** | 18.82 | 18.85 (+0.1 %) | 18.82 (+0.0 %) [−0.06, +0.06] | 6/284/10 | 14/266/20 | 0.39 | 0.77 / 0.74 / 0.67 s |

**Reading the results honestly:**
- **Safety holds everywhere.** Across all 1 800 episodes the independent ground-truth check (true human velocities, commanded robot velocity) found **0 SSM violations**, two-person episodes included. The minimum separation while moving was 0.200 m, which is `C + Z`.
- **The cycle-time target was not reached.** On the shuttle task the proactive mode is 1.4 % faster than SSM (−0.29 s, CI −0.43 to −0.17 s). The round-1 planner reaches −1.3 % on the same held-out episodes, and the paired proactive−predictive difference is −0.03 s with CI −0.13 to +0.06, so the two are not distinguishable. The gain sits where a person lingers in the arm's sweep: `approach` −4.6 %, `shared_bench` −2.6 %, `two_humans` −1.6 %. Walking-past scenarios (`crossing`, `wander`, `hesitant`) gain nothing.
- **What improved is reliability.** On the shuttle task the proactive arm was slower than SSM in **21 of 300** pairs, against **62** for the round-1 planner, and slower by more than 0.5 s in 12 vs 37. In `approach` it was never slower (0/50 vs 16/50). The ablation below shows where this comes from. A path switch now needs both the intention-aware model and constant velocity to agree that it pays off, which filters out the switches that did not.
- **Dynamic task order did not help** (station task ±0.0 %). A person at a mid-sweep bench splits the row of stations, so every remaining order has to pass them. It reordered only 0.10 times per episode. The station task also suffers less from people than the shuttle (+1.0 s over human-free vs +2.2 s), because the arm spends more of its time working at rest.
- **Machine load.** This run happened with load averages of 40–60 from other jobs on the 8-core laptop. The measured planning time per replanning decision, which is charged to the cycle time, was 261 ms mean for the predictive and 297 ms for the proactive mode, against 47 ms in round 1. To separate the method from the machine, I reran seeds 50–74 of the shuttle task with planning treated as instantaneous (`--set simulate_latency=false`, [`results/hri/round2_ablations/no_latency/`](results/hri/round2_ablations/no_latency/)). There the predictive mode reaches **−1.97 %** (26/150 slower) and the proactive mode **−2.05 %** (**4/150 slower**). With latency charged, the same 150 episodes give −1.5 % and −1.4 %. So under realistic, fast planning, both modes do beat round 1's −1.6 %. The gap between them stays small, but the proactive mode is almost never worse than plain SSM.

#### Ablations (shuttle task, held-out seeds)

Each variant changes one thing in the proactive mode and is compared pairwise with the same SSM episodes (shuttle task, seeds 50–99, 300 pairs, latency charged). Raw data is in [`results/hri/round2_ablations/`](results/hri/round2_ablations/).

| variant | mean vs SSM | slower pairs (> 0.5 s) | stop time / episode | approach | shared_bench | two_humans |
|---|---:|---:|---:|---:|---:|---:|
| proactive (default: `intent`, check model, no speed scaling) | −1.45 % | 21 (12) | 0.67 s | −4.6 % | −2.6 % | −1.6 % |
| + anticipatory speed scaling | −1.05 % | 70 (21) | 0.62 s | −4.4 % | −2.4 % | −0.7 % |
| predictor `learned` instead of `intent` | +0.08 % | 59 (39) | 0.77 s | −2.4 % | +0.1 % | +0.4 % |
| predictor `cv_brake` instead of `intent` | −1.28 % | 61 (37) | 0.60 s | −3.6 % | −2.5 % | −2.2 % |
| *round-1 `predictive` (for reference)* | −1.29 % | 62 (37) | 0.60 s | −3.6 % | −2.6 % | −2.4 % |

- **Speed scaling** lowers stop time a little (0.62 vs 0.67 s) but costs cycle time, and it more than triples the slower pairs. Slowing early only pays off if the person leaves just in time, and otherwise the crawl costs as much as the stop.
- **The learned predictor erases the gain** in closed loop despite its lower open-loop error (failure 7 below).
- **`intent` is what removes the slower episodes.** With `cv_brake` as the main model, the check model is the same model, so the check is a no-op. The proactive mode then behaves exactly like round 1: −1.28 % with 61 slower pairs. With `intent` as the main model and `cv_brake` as the check, a path switch needs two different models to agree, and the slower pairs fall to 21.

#### Round 2: what failed and how I fixed it

1. **The first goal-directed predictor thought every passer-by was going to the bench.** It accepted any mapped goal whose direction matched the heading within 20°. The `crossing` walks run right along the bench line, so it predicted people stopping in the arm's sweep. On dev seeds 0–9 its 1.0 s error on `crossing` was 32 cm against 18 cm for `cv_brake`. The fix: a goal must lie *on* the walking line (lateral offset ≤ 6 cm + 4 % of the distance), the nearest such goal wins, and the generic "stop at the bench edge" goal applies only to people walking towards the robot. `crossing` came down to 21 cm. It is still worse than `cv_brake`, as the table shows.
2. **The learned predictor was worse than constant velocity until I fixed its regularisation.** With ridge λ = 1e-3 (features in metres, unscaled) it averaged 7.4 / 22.5 cm against 5.5 / 20.6 cm for `cv_brake` on dev seeds. A sweep showed λ was 4 orders of magnitude too strong. With λ = 1e-7 it averages 5.1 / 19.1 cm.
3. **An "uncertainty margin" made the proactive arm 16 % slower than plain SSM.** I had shrunk every predicted distance by 5 cm + 10 cm/s × the prediction time. I added it because one dev episode got stuck when a person stood 4 cm closer than predicted. The margin reached 20 cm at 1.5 s, the same size as `C + Z`, so every pass near a person looked blocked and the arm took detours. On the 8-seed dev run the shuttle task was +3.3 s on average, slower in 44/48 pairs. Even a fixed 3 cm still cost +0.43 s against −0.53 s without it (5-seed dev grid). The margin is now off (`pred_margin = 0`). Prediction errors are handled by the SSM layer, which is what it is for.
4. **The first station task gave the reordering nothing to choose from.** Stations were visited in two fixed *rounds*, and the planner reordered 0 times in `approach` and `shared_bench`: with the person at a mid-sweep bench, each round still had to cross them. I changed the task to per-station operation counts with free order, and added the "exit delay" of leaving a station to the decision. Even so it reorders rarely (point above). Swapping the task for one where reordering trivially wins would have made the number look better without making the method better, so I kept it.
5. **Blending detour corners was slower, not faster.** I implemented a C2 cubic spline through the detour waypoints, time-scaled to the joint limits, to avoid stopping at every corner. It came out *slower* than stop-and-go: the retract–swing–extend detour went from 3.57 to 3.46 s, a 3-point path from 2.31 to 2.39 s, and a straight move from 1.63 to 2.02 s. The 3 rad/s² acceleration limit binds, and the trapezoidal profile is already time-optimal per segment. I removed it rather than ship it unused.
6. **Anticipatory speed scaling did not pay off.** On the dev grid it gave the same mean gain with more slower episodes, and the held-out ablation above confirms this. Slowing early mostly converts a protective stop into an equally long crawl. The cycle time only improves when the person leaves just in time, which the 1 s prediction cannot tell apart from them staying. It is kept as an option (`speed_caps=SPEED_SCALING_CAPS`, ROS `hri_speed_scaling:=true`) and is off by default.
7. **Lower open-loop error did not mean better decisions.** The `learned` predictor beats `intent` in the accuracy table above, yet in closed loop it gave no gain at all: +0.08 % against −1.45 % (ablation). The decision layer needs *where the person will stand*, and averaging over futures puts the predicted person between the bench and the walkway.

### ROS 2 interface

`hri_mode` parameter / launch argument: `none` (default, previous behaviour), `ssm`, `predictive` or `proactive`. `hri_predictor` selects the motion model (`""` = mode default: `cv_brake` for predictive and `intent` for proactive, or `static` / `cv` / `cv_brake` / `intent` / `learned`), and `hri_speed_scaling:=true` turns on anticipatory speed scaling in proactive mode. Task reordering belongs to the offline task runner. The node executes single goals, so reordering is not exposed there. The node subscribes to `human_pose` (`geometry_msgs/PointStamped`, the person's axis in `world`). The fake controller runs the same `HRIController` as the benchmark and publishes the speed scale on `~/ssm_scale` (`std_msgs/Float64`). A path switched around the person is re-published on `planned_trajectory`.

```bash
ros2 launch arm_motion_planning planner.launch.py hri_mode:=proactive hri_predictor:=intent &
ros2 topic pub -r 30 /human_pose geometry_msgs/msg/PointStamped "{header: {frame_id: world}, point: {x: -1.0, y: 0.2}}" &
ros2 service call /planner_node/plan_scene_goal std_srvs/srv/Trigger
ros2 topic echo /planner_node/ssm_scale
```

`test/test_hri_node.py` checks these things:
- A person published at the tool keeps the arm in a protective stop (scale 0, joints unchanged).
- The arm resumes once the person leaves.
- Predictive mode plans and executes, and so does proactive mode with the learned predictor and speed scaling.
- Invalid `hri_mode` / `hri_predictor` values are rejected before any service exists.

### Limitations

- **Idealized perception.** The person is a single capsule with perfect mocap tracking at 50 Hz. There is no occlusion, no sensor noise and no limbs. A real setup needs a skeleton tracker, and `Z` would have to cover its error.
- **Simplified robot-side SSM.** The arm's stopping is modelled by the `T_s` term, and the speed scale may drop instantly. Real robots need a stopping-distance model per pose and payload.
- **Predictors are only as good as their prior.** The intention-aware predictor knows the cell map (benches, racks, doors); people stopping somewhere unmapped (`wander`, `hesitant`) or walking past a bench (`crossing`) are predicted no better, or worse, than constant velocity. The learned predictor is a linear model trained on *scripted* walks of the same generator; it has never seen a real person, and its lower open-loop error did not translate into better decisions.
- **People are independent scripts.** They do not react to the robot or to each other (in `two_humans` the capsules can overlap).
- **The decision layer is still greedy.** Task reordering looks one subtask ahead (plus the exit leg), with human-free costs for the rest; it never plans for a person *leaving*. Detours are executed with stop-at-every-waypoint timing.
- **Shared-machine timing.** Replanning latency is the wall-clock time measured on a shared laptop and is charged to the cycle time, so episode results are not bit-reproducible across machines. The round-2 benchmark ran with load averages of 40–60 from other jobs, which inflates every planning delay of the two predictive modes (not of the SSM baseline).

## How to run

### Core library (any OS, Python ≥ 3.10)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,viz]"
pytest -q                                   # 61 tests, ~15-30 s
python scripts/evaluate.py --scenes 60      # benchmark -> results/
python scripts/plot_results.py results/results.csv
python scripts/make_gif.py --seeds 7 3 12   # -> media/demo.gif
python scripts/export_urdf.py               # regenerate the ROS URDF
python scripts/evaluate_hri.py --legacy --seeds 50 --first-seed 0 --out results/hri   # round 1
python scripts/make_hri_gif.py              # -> media/hri_ssm_vs_predictive.gif (round 1)
python scripts/train_predictor.py           # learned predictor, training seeds 1000-1299
python scripts/evaluate_prediction.py --leave-one-out          # -> results/hri/prediction/
python scripts/evaluate_hri.py --seeds 50 --first-seed 50 --workers 3   # round 2 -> results/hri/round2/
python scripts/make_hri_gif.py --right proactive --task shuttle --scenario shared_bench \
    --seed 96 --out media/hri_round2_ssm_vs_proactive.gif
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
source scripts/ros_env.zsh          # sources ROS + sets PYTHONPATH=src:ros2_ws/.pydeps (export ROS_SETUP / ROS_PY_BIN first)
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

Parameters live in `config/planner.yaml`: `scene_seed`, `scene_file` (JSON from `Scene.to_json()`), `planner`, `timeout`, `sample_dt`, `publish_rate`, `frame_id`, `hri_mode` (`none` | `ssm` | `predictive` | `proactive`), `hri_predictor` (`""` = mode default, or `static` | `cv` | `cv_brake` | `intent` | `learned`) and `hri_speed_scaling` (see [the edge-case section](#ros-2-interface)). With `hri_mode` set, the node also subscribes to `human_pose` and publishes `~/ssm_scale`.

## What is validated where

| | Where it ran |
|---|---|
| Core library, 61 pytest tests, ruff, mypy | locally (macOS, Python 3.12) |
| Benchmark, plots, GIF | locally |
| URDF ↔ MuJoCo FK equivalence | locally (pytest) |
| `colcon build` of both ROS packages | locally, on a ROS 2 Jazzy **source build on macOS** |
| ROS node tests (in-process service calls, `launch_testing` smoke test, human-aware execution: 10 tests) | locally, by running pytest directly in the sourced environment (`colcon test` itself cannot load rclpy on macOS). After round 2, run file by file: `test_planner_node.py` 4/4, `test_hri_node.py` 5/5 (10 s) and `test_launch_smoke.py` 1/1 (14 s). These include the new proactive-mode, learned-predictor and parameter-validation tests. While the laptop ran at load average 60–100 from other jobs, the same tests failed or hung. The smoke test's service call timed out at 30 s, one HRI test missed its 1 s timing window, and once FastDDS deadlocked while destroying a service. All passed as soon as the load dropped, without code changes. |
| `ros2 launch ... hri_mode:=predictive` + `ros2 topic pub /human_pose` + service call | locally, once (round 1): the node planned the shelf goal (128 ms) and published `~/ssm_scale`. Round 2 checked `ros2 launch` with the new `hri_predictor` default: the node starts and logs its configuration. |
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
