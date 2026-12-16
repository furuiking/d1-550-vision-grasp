#!/usr/bin/env python3
"""Verify named targets using the planner only. Never execute the resulting plans."""
import sys

import moveit_commander
import rospy


def main():
    rospy.init_node('check_d1550_plans')
    for group, target in [('d1550arm', 'arm_look'), ('hand', 'hand_close')]:
        commander = moveit_commander.MoveGroupCommander(group, wait_for_servers=20)
        commander.set_named_target(target)
        ok, plan, seconds, code = commander.plan()
        if not ok or not plan.joint_trajectory.points:
            raise RuntimeError(f"Planning {target} failed: {code.val}")
        rospy.loginfo("Planned %s in %.3fs (plan only)", target, seconds)


if __name__ == '__main__':
    moveit_commander.roscpp_initialize(sys.argv)
    try:
        main()
    finally:
        moveit_commander.roscpp_shutdown()
