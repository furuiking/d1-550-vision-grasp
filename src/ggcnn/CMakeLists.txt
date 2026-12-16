cmake_minimum_required(VERSION 2.8.3)
project(ggcnn)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  std_msgs
  geometry_msgs
  sensor_msgs
  tf
  tf2_ros
  cv_bridge
  message_generation
)

catkin_python_setup()

add_message_files(
  FILES
  Grasp.msg
)

add_service_files(
 FILES
 GraspPrediction.srv
)

generate_messages(
 DEPENDENCIES
 std_msgs
 geometry_msgs
)

catkin_package(
  CATKIN_DEPENDS roscpp rospy std_msgs geometry_msgs sensor_msgs tf tf2_ros cv_bridge message_runtime
)

catkin_install_python(PROGRAMS ros_nodes/ggcnn_service.py DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})

include_directories(
  ${catkin_INCLUDE_DIRS}
)

install(DIRECTORY launch cfg DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
