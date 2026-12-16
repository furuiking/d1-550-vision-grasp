#!/usr/bin/env python3

import math

import rospy
from sensor_msgs.msg import JointState


FULL_TURN = 2.0 * math.pi


def normalize_to_bounds(value, lower, upper):
    if not all(map(math.isfinite, (value, lower, upper))) or lower > upper:
        raise ValueError("invalid joint value or limits")
    if lower <= value <= upper:
        return value
    midpoint = (lower + upper) * 0.5
    normalized = midpoint + math.remainder(value - midpoint, FULL_TURN)
    return min(max(normalized, lower), upper)


class JointStateNormalizer:
    def __init__(self):
        self.input_topic = rospy.get_param("~input_topic", "/joint_states")
        self.output_topic = rospy.get_param("~output_topic", "/joint_states_normalized")
        self.joint_bounds = rospy.get_param("~joint_bounds", {"Joint6": {"lower": -2.36, "upper": 2.36}})

        self.publisher = rospy.Publisher(self.output_topic, JointState, queue_size=20)
        self.subscriber = rospy.Subscriber(self.input_topic, JointState, self.callback, queue_size=50)

    def callback(self, msg):
        normalized = JointState()
        normalized.header = msg.header
        normalized.name = list(msg.name)
        normalized.position = list(msg.position)
        normalized.velocity = list(msg.velocity)
        normalized.effort = list(msg.effort)

        if len(normalized.position) != len(normalized.name) or not all(map(math.isfinite, normalized.position)):
            rospy.logwarn_throttle(5.0, "Dropped malformed JointState")
            return

        changed = False
        for index, joint_name in enumerate(normalized.name):
            bounds = self.joint_bounds.get(joint_name)
            if not bounds:
                continue
            lower = float(bounds["lower"])
            upper = float(bounds["upper"])
            wrapped = normalize_to_bounds(normalized.position[index], lower, upper)
            if abs(wrapped - normalized.position[index]) > 1e-9:
                normalized.position[index] = wrapped
                changed = True

        if changed:
            rospy.logdebug_throttle(5.0, "normalize_joint_states: wrapped out-of-range joints into configured bounds")

        self.publisher.publish(normalized)


def main():
    rospy.init_node("normalize_joint_states")
    JointStateNormalizer()
    rospy.spin()


if __name__ == "__main__":
    main()
