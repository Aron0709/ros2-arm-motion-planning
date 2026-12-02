#!/bin/zsh
# Local end-to-end check of the ROS layer: launch, call both services, echo the trajectory.
# Usage: zsh scripts/ros_smoke.zsh   (after colcon build; see README)
REPO="${0:A:h:h}"
# zsh renices background jobs by default (BG_NICE); on a loaded machine that starves the nodes
setopt NO_BG_NICE
source "$REPO/scripts/ros_env.zsh"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-73}
OUT="${OUT:-$REPO/scratch/ros_smoke}"; mkdir -p "$OUT"

ros2 launch arm_motion_planning planner.launch.py scene_seed:=7 > "$OUT/launch.log" 2>&1 &
LPID=$!
for i in {1..30}; do ros2 service list --no-daemon 2>/dev/null | grep -q plan_scene_goal && break; sleep 1; done
echo "--- nodes"; ros2 node list --no-daemon
echo "--- services"; ros2 service list --no-daemon | grep planner_node/plan

echo "--- Trigger: plan + execute to the scene's shelf goal"
ros2 service call /planner_node/plan_scene_goal std_srvs/srv/Trigger | tail -2
echo "--- /planned_trajectory (latched), first lines"
ros2 topic echo --once --qos-durability transient_local /planned_trajectory \
  trajectory_msgs/msg/JointTrajectory > "$OUT/trajectory.yaml"
head -12 "$OUT/trajectory.yaml"; echo "  ... points: $(grep -c time_from_start "$OUT/trajectory.yaml")"
sleep 7  # let the fake controller finish executing
echo "--- PlanToJointGoal back to home with RRT*"
ros2 service call /planner_node/plan_to_joint_goal arm_motion_planning_interfaces/srv/PlanToJointGoal \
  "{goal: [-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0], planner: rrt_star, timeout: 20.0, execute: true}" \
  > "$OUT/call_rrt_star.log"
grep -oE "success=[A-Za-z]+, message='[^']*', planning_time=[0-9.e-]+, path_length=[0-9.e-]+" "$OUT/call_rrt_star.log"
echo "--- /joint_states rate"
ros2 topic hz /joint_states > "$OUT/hz.log" 2>&1 & HPID=$!; sleep 4; kill -INT $HPID 2>/dev/null; wait $HPID 2>/dev/null
grep -m1 "average rate" "$OUT/hz.log"
kill -TERM $LPID; wait $LPID 2>/dev/null
echo "--- launch log"; cat "$OUT/launch.log"
