cmake_minimum_required(VERSION 2.8.3)
project(d1550_control_wrappers)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  geometry_msgs
  sensor_msgs
  trajectory_msgs
  moveit_msgs
)

catkin_package(
  CATKIN_DEPENDS rospy std_msgs geometry_msgs sensor_msgs trajectory_msgs moveit_msgs
)

include_directories(
  ${catkin_INCLUDE_DIRS}
)

catkin_python_setup()

catkin_install_python(PROGRAMS
  ros_nodes/test_d1550_commander.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
