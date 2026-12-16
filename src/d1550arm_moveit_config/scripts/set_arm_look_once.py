#!/usr/bin/env python3

import time

import rospy
from controller_manager_msgs.srv import ListControllers
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


def _to_list(value):
    if isinstance(value, list):
        return value
    return []


def main():
    rospy.init_node("set_arm_look_once")

    command_topic = rospy.get_param("~command_topic", "/d1550arm_controller/command")
    controller_name = rospy.get_param("~controller_name", "d1550arm_controller")
    list_service = rospy.get_param("~list_service", "/controller_manager/list_controllers")
    joint_names = _to_list(
        rospy.get_param("~joint_names", ["Joint1", "Joint2", "Joint3", "Joint4", "Joint5", "Joint6"])
    )
    positions = _to_list(
        rospy.get_param(
            "~positions",
            [-0.0055073366, -0.0034141589, -0.0039840793, 0.0092164330, 1.57, 0.0055929433],
        )
    )
    wait_timeout = float(rospy.get_param("~wait_timeout", 30.0))
    wait_poll = float(rospy.get_param("~wait_poll", 0.2))
    settle_delay = float(rospy.get_param("~settle_delay", 0.5))
    duration = float(rospy.get_param("~duration", 2.0))
    publish_retries = int(rospy.get_param("~publish_retries", 3))

    if len(joint_names) != len(positions) or not joint_names:
        rospy.logerr("set_arm_look_once invalid params: joint_names=%s positions=%s", joint_names, positions)
        return

    pub = rospy.Publisher(command_topic, JointTrajectory, queue_size=1)
    deadline = time.monotonic() + max(wait_timeout, 1.0)

    try:
        rospy.wait_for_service(list_service, timeout=max(wait_timeout, 1.0))
        list_controllers = rospy.ServiceProxy(list_service, ListControllers)
    except rospy.ROSException as exc:
        rospy.logwarn("set_arm_look_once: list service unavailable: %s", exc)
        return

    ready = False
    while not rospy.is_shutdown() and time.monotonic() < deadline:
        try:
            response = list_controllers()
            state_map = {c.name: c.state for c in response.controller}
            if state_map.get(controller_name) == "running":
                ready = True
                break
        except rospy.ServiceException:
            pass
        time.sleep(max(wait_poll, 0.05))

    if not ready:
        rospy.logwarn("set_arm_look_once: controller %s not running before timeout", controller_name)

    time.sleep(max(settle_delay, 0.0))

    msg = JointTrajectory()
    msg.joint_names = [str(x) for x in joint_names]
    point = JointTrajectoryPoint()
    point.positions = [float(x) for x in positions]
    point.time_from_start = rospy.Duration(max(duration, 0.2))
    msg.points = [point]

    for _ in range(max(publish_retries, 1)):
        if rospy.is_shutdown():
            return
        msg.header.stamp = rospy.Time.now() + rospy.Duration(0.05)
        pub.publish(msg)
        time.sleep(0.2)

    rospy.loginfo("set_arm_look_once: commanded %s to arm_look", controller_name)


if __name__ == "__main__":
    main()
