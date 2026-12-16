import rospy

import moveit_commander
from moveit_commander.conversions import list_to_pose


class D1550Commander(object):
    """
    D1550Commander is a class which wraps some basic moveit functions for the D1550 Robot.
    """
    def __init__(self, group_name=None):
        self.robot = moveit_commander.RobotCommander()
        self.scene = moveit_commander.PlanningSceneInterface()

        self.groups = {}
        self.active_group = None
        self.set_group(group_name)

    def print_debug_info(self):
        if self.active_group:
            planning_frame = self.active_group.get_planning_frame()
            print("============ Reference frame: %s" % planning_frame)
            eef_link = self.active_group.get_end_effector_link()
            print("============ End effector: %s" % eef_link)
        else:
            print("============ No active planning group.")
        print("============ Robot Groups:", self.robot.get_group_names())
        print("")

    def set_group(self, group_name):
        """
        Set the active move group
        :param group_name: move group name
        """
        if group_name is None:
            self.active_group = None
            return
        else:
            if group_name not in self.groups:
                if group_name not in self.robot.get_group_names():
                    raise ValueError('Group name %s is not valid. Options are %s' % (group_name, self.robot.get_group_names()))
                self.groups[group_name] = moveit_commander.MoveGroupCommander(group_name)
            self.active_group = self.groups[group_name]

    def goto_joints(self, joint_values, group_name=None, wait=True):
        """
        Move to joint positions.
        :param joint_values:  Array of joint positions
        :param group_name:  Move group (use current if None)
        :param wait:  Wait for completion if True
        :return: Bool success
        """
        if group_name:
            self.set_group(group_name)
        if not self.active_group:
            raise ValueError('No active Planning Group')

        joint_goal = self.active_group.get_current_joint_values()
        if len(joint_goal) != len(joint_values):
            raise IndexError('Expected %d Joint Values, got %d' % (len(joint_goal), len(joint_values)))
        for i, v in enumerate(joint_values):
            joint_goal[i] = v

        success = self.active_group.go(joint_goal, wait)
        if wait:
            self.active_group.stop()
        return success

    def goto_pose(self, pose, velocity=1.0, group_name=None, wait=True):
        """
        Move to pose
        :param pose: Array position & orientation [x, y, z, qx, qy, qz, qw]
        :param velocity: Velocity (fraction of max) [0.0, 1.0]
        :param group_name: Move group (use current if None)
        :param wait: Wait for completion if True
        :return: Bool success
        """
        if group_name:
            self.set_group(group_name)
        if not self.active_group:
            raise ValueError('No active Planning Group')

        if type(pose) is list:
            pose = list_to_pose(pose)
        self.active_group.set_max_velocity_scaling_factor(velocity)
        self.active_group.set_pose_target(pose)
        success = self.active_group.go(wait=wait)
        if wait:
            self.active_group.stop()
        self.active_group.clear_pose_targets()
        return success

    def goto_pose_cartesian(self, pose, velocity=1.0, group_name=None, wait=True):
        """
        Move to pose following a cartesian trajectory.
        :param pose: Array position & orientation [x, y, z, qx, qy, qz, qw]
        :param velocity: Velocity (fraction of max) [0.0, 1.0]
        :param group_name: Move group (use current if None)
        :param wait: Wait for completion if True
        :return: Bool success
        """
        if group_name:
            self.set_group(group_name)
        if not self.active_group:
            raise ValueError('No active Planning Group')

        if type(pose) is list:
            pose = list_to_pose(pose)

        self.active_group.set_max_velocity_scaling_factor(velocity)
        plan, fraction = self.active_group.compute_cartesian_path(
            [pose], 0.005, avoid_collisions=True)
        if fraction != 1.0 or not plan.joint_trajectory.points:
            raise ValueError('Unable to plan entire path!')
        plan = self.active_group.retime_trajectory(
            self.active_group.get_current_state(), plan, velocity, velocity)
        if not plan.joint_trajectory.points:
            raise ValueError('Unable to time the path!')
        success = self.active_group.execute(plan, wait=wait)
        if wait:
            self.active_group.stop()
        self.active_group.clear_pose_targets()
        return success

    def goto_named_pose(self, pose_name, velocity=1.0, group_name=None, wait=True):
        """
        Move to named pose
        :param pose_name: Name of named pose
        :param velocity: Velocity (fraction of max) [0.0, 1.0]
        :param group_name: Move group (use current if None)
        :param wait: Wait for completion if True
        :return: Bool success
        """
        if group_name:
            self.set_group(group_name)
        if not self.active_group:
            raise ValueError('No active Planning Group')

        self.active_group.set_max_velocity_scaling_factor(velocity)
        self.active_group.set_named_target(pose_name)
        success = self.active_group.go(wait=wait)
        if wait:
            self.active_group.stop()
        return success

    def home_gripper(self, group_name='hand'):
        """
        Home and initialise the gripper (move to hand_open pose)
        :param group_name: Gripper group name
        :return: Bool success
        """
        return self.goto_named_pose('hand_open', group_name=group_name)

    def set_gripper(self, width, group_name='hand', wait=True):
        """
        Set gripper width (approximated by moving to hand_open or hand_close)
        :param width: Width (0 for open, 0.033 for close)
        :param group_name: Gripper group name
        :param wait: Wait for completion if True
        :return: Bool success
        """
        if width <= 0.01:
            return self.goto_named_pose('hand_open', group_name=group_name, wait=wait)
        else:
            return self.goto_named_pose('hand_close', group_name=group_name, wait=wait)

    def grasp(self, width=0.033, group_name='hand'):
        """
        Perform grasp action (move to hand_close pose)
        :param width: Width (not used, kept for compatibility)
        :param group_name: Gripper group name
        :return: Bool success
        """
        return self.goto_named_pose('hand_close', group_name=group_name)

    def stop(self):
        """
        Stop the current movement.
        """
        if self.active_group:
            self.active_group.stop()

    def get_current_joint_values(self, group_name=None):
        """
        Get current joint values
        :param group_name: Move group (use current if None)
        :return: List of joint values
        """
        if group_name:
            self.set_group(group_name)
        if not self.active_group:
            raise ValueError('No active Planning Group')
        return self.active_group.get_current_joint_values()

    def get_current_pose(self, group_name=None):
        """
        Get current end effector pose
        :param group_name: Move group (use current if None)
        :return: PoseStamped message
        """
        if group_name:
            self.set_group(group_name)
        if not self.active_group:
            raise ValueError('No active Planning Group')
        return self.active_group.get_current_pose()
