"""ROS Noetic unit tests. No ROS master, controllers, GPU or model required."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

from geometry_msgs.msg import Point, Pose

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/d1550arm_moveit_config/scripts"))
from normalize_joint_states import normalize_to_bounds
from vision_grasp import move, target_poses


class TestMotion(unittest.TestCase):
    def test_joint_angle(self):
        self.assertAlmostEqual(normalize_to_bounds(math.tau * 500 + 0.2, -1, 1), 0.2)
        with self.assertRaises(ValueError):
            normalize_to_bounds(math.nan, -1, 1)

    def test_place_checked_before_approach(self):
        poses = target_poses(Point(0.3, 0.0, 0.1), 0.09, 0.08, 0.08)
        self.assertAlmostEqual(poses[0].position.z, 0.27)
        self.assertAlmostEqual(poses[3].position.y, 0.08)
        for point in (Point(0.3, 0.4, 0.1), Point(0.3, math.nan, 0.1), Point(0, 0, 0)):
            with self.assertRaises(ValueError):
                target_poses(point, 0.09, 0.08, 0.08)

    def test_incomplete_plans_never_execute(self):
        for fraction, points in [(0.7, [1]), (math.nan, [1]), (1.0, [])]:
            group, path = Mock(), Mock()
            path.joint_trajectory.points = points
            group.compute_cartesian_path.return_value = path, fraction
            with self.assertRaises(RuntimeError):
                move(group, Pose())
            group.execute.assert_not_called()
            group.stop.assert_called_once()

    def test_execution_failure_propagates(self):
        group, path = Mock(), Mock()
        path.joint_trajectory.points = [1]
        group.compute_cartesian_path.return_value = path, 1.0
        group.retime_trajectory.return_value = path
        group.execute.return_value = False
        with self.assertRaises(RuntimeError):
            move(group, Pose())
        group.execute.assert_called_once_with(path, wait=True)
        group.clear_pose_targets.assert_called_once()

    def test_gripper_failure_propagates(self):
        group = Mock()
        group.go.return_value = False
        with self.assertRaises(RuntimeError):
            move(group, 'hand_close')
        group.go.assert_called_once_with(wait=True)
        group.stop.assert_called_once()
