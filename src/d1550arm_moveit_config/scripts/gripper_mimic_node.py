#!/usr/bin/env python3

import math

import rospy
from control_msgs.msg import JointTrajectoryControllerState
from std_msgs.msg import Float64


class GripperMimicNode:
    def __init__(self):
        self.source_joint = rospy.get_param("~source_joint", "Joint_L")
        self.command_topic = rospy.get_param("~command_topic", "/joint_r_mimic_controller/command")
        self.deadband = float(rospy.get_param("~deadband", 1e-5))

        self._last_command = None
        self._pub = rospy.Publisher(self.command_topic, Float64, queue_size=20)
        # Mirror desired travel, not the compression of the finger touching the block.
        rospy.Subscriber("/hand_controller/state", JointTrajectoryControllerState,
                         self._on_joint_states, queue_size=1)

        rospy.loginfo(
            "gripper_mimic_node started: source_joint=%s, command_topic=%s",
            self.source_joint,
            self.command_topic,
        )

    def _on_joint_states(self, msg):
        try:
            idx = msg.joint_names.index(self.source_joint)
        except ValueError:
            return

        if idx >= len(msg.desired.positions):
            return

        target = msg.desired.positions[idx]
        if not math.isfinite(target) or not 0 <= target <= 0.033:
            return
        if self._last_command is None or abs(target - self._last_command) > self.deadband:
            self._pub.publish(Float64(data=target))
            self._last_command = target


def main():
    rospy.init_node("gripper_mimic_node")
    GripperMimicNode()
    rospy.spin()


if __name__ == "__main__":
    main()
