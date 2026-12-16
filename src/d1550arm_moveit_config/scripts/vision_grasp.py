#!/usr/bin/env python3
"""One-shot D1-550 simulation demo. Preview by default, with no motion commands."""
import math
import sys

import moveit_commander
import rospy
import tf2_geometry_msgs  # noqa: F401 - registers PointStamped with tf2
import tf2_ros
from geometry_msgs.msg import Point, PointStamped, Pose, Quaternion
from gazebo_msgs.srv import GetModelState
from ggcnn.srv import GraspPrediction


def target_poses(point, wrist_height, lift, place_dy):
    """Validate the entire set of tool targets in base_link before approaching."""
    if not (0.06 <= wrist_height <= 0.12 and 0.02 <= lift <= 0.2 and
            abs(place_dy) <= 0.25 and 0.0 <= point.z <= 0.4):
        raise ValueError("invalid grasp or clearance parameters")

    def pose(y, z):
        if not (0.05 <= point.x <= 0.55 and abs(y) <= 0.45 and
                0.05 <= z <= 0.55 and math.hypot(point.x, y) <= 0.55):
            raise ValueError("target outside demo workspace")
        # The gripper extends along +X in Empty_Link6. Rotate it towards -Z.
        return Pose(Point(point.x, y, z), Quaternion(0, math.sqrt(0.5), 0, math.sqrt(0.5)))

    z = point.z + wrist_height
    dest = point.y + place_dy
    return pose(point.y, z + lift), pose(point.y, z), pose(dest, z + lift), pose(dest, z)


def predict_target(buffer):
    name = '/ggcnn_service/predict'
    rospy.wait_for_service(name, timeout=20.0)
    result = rospy.ServiceProxy(name, GraspPrediction)()
    if not result.success:
        raise RuntimeError("no valid prediction")
    grasp = result.best_grasp
    if not (float(rospy.get_param('~min_quality', 0.5)) <= grasp.quality <= 1.0):
        raise ValueError("insufficient prediction quality")
    age = (rospy.Time.now() - grasp.header.stamp).to_sec()
    if (not grasp.header.frame_id or grasp.header.stamp.is_zero() or
            not 0 <= age <= float(rospy.get_param('~max_age', 2.0))):
        raise ValueError("stale or unstamped camera frame")
    sample = PointStamped(grasp.header, grasp.pose.position)
    target = buffer.transform(sample, 'base_link', timeout=rospy.Duration(1.0)).point
    rospy.loginfo("base_link target (m): %.4f %.4f %.4f, quality=%.3f, width=%.4f",
                  target.x, target.y, target.z, grasp.quality, grasp.width)
    return target_poses(target, float(rospy.get_param('~wrist_height', 0.116)),
                        float(rospy.get_param('~lift', 0.08)),
                        float(rospy.get_param('~place_dy', 0.08)))


def move(group, target):
    """Stop this sequence on the first rejected or incomplete movement."""
    if rospy.is_shutdown():
        raise RuntimeError("shutdown requested")
    try:
        if isinstance(target, str):
            group.set_named_target(target)
            done = group.go(wait=True)
        else:
            path, fraction = group.compute_cartesian_path(
                [target], 0.005, avoid_collisions=True)
            if not (0.999999 <= fraction <= 1.0 and path.joint_trajectory.points):
                raise RuntimeError("incomplete Cartesian plan: %.3f" % fraction)
            timed = group.retime_trajectory(group.get_current_state(), path, 0.3, 0.3)
            if not timed.joint_trajectory.points:
                raise RuntimeError("empty retimed trajectory")
            done = group.execute(timed, wait=True)
        if not done:
            raise RuntimeError("MoveIt rejected or aborted motion")
    finally:
        group.stop()
        group.clear_pose_targets()


def block_position():
    """Read the simulator only to evaluate the outcome, never to generate targets."""
    result = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)('demo_block', 'world')
    if not result.success:
        raise RuntimeError("demo_block missing from Gazebo")
    return result.pose.position


def run():
    buffer = tf2_ros.Buffer()
    listener = tf2_ros.TransformListener(buffer)  # keep subscriptions alive throughout the run
    if not rospy.get_param('~execute', False):
        predict_target(buffer)
        rospy.loginfo("Preview complete. No motion requested.")
        return
    if not rospy.get_param('/use_sim_time', False):
        raise RuntimeError("this example requires Gazebo simulation time")
    rospy.wait_for_service('/gazebo/get_model_state', timeout=5.0)
    arm = moveit_commander.MoveGroupCommander('d1550arm')
    hand = moveit_commander.MoveGroupCommander('hand')
    arm.set_pose_reference_frame('base_link')
    arm.set_end_effector_link('Empty_Link6')
    for group in (arm, hand):
        group.set_max_velocity_scaling_factor(0.3)
        group.set_max_acceleration_scaling_factor(0.3)
    move(hand, 'hand_open')
    move(arm, 'arm_look')
    above, grasp, retreat, place = predict_target(buffer)
    initial = block_position()
    for group, goal in ((arm, above), (arm, grasp), (hand, 'hand_block'), (arm, above)):
        move(group, goal)
    raised = block_position().z - initial.z
    rospy.loginfo("Measured lift: %.4f m", raised)
    if not raised >= 0.5 * (above.position.z - grasp.position.z):
        raise RuntimeError("block not lifted, skipping transfer")
    for group, goal in ((arm, retreat), (arm, place), (hand, 'hand_open'),
                        (arm, retreat), (arm, 'arm_look')):
        move(group, goal)
    final = block_position()
    error = math.hypot(final.x - initial.x, final.y - initial.y - (place.position.y - grasp.position.y))
    if not (error <= 0.02 and abs(final.z - initial.z) <= 0.005):
        raise RuntimeError("block outside placement tolerance, XY error %.4f m" % error)
    rospy.loginfo("Gazebo transfer verified, XY error %.4f m", error)


if __name__ == '__main__':
    moveit_commander.roscpp_initialize(sys.argv)
    rospy.init_node('vision_grasp_demo')
    try:
        run()
    except Exception as error:
        rospy.logerr("Demo ended: %s", error)
        sys.exit(1)
    finally:
        moveit_commander.roscpp_shutdown()
