cmake_minimum_required(VERSION 3.1.3)
project(d1550arm_moveit_config)

find_package(catkin REQUIRED)

catkin_package()

install(DIRECTORY launch DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
  PATTERN "setup_assistant.launch" EXCLUDE)
install(DIRECTORY config DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
install(DIRECTORY worlds DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})

catkin_install_python(PROGRAMS
  scripts/vision_grasp.py
  scripts/gripper_mimic_node.py
  scripts/set_arm_look_once.py
  scripts/set_arm_home_once.py
  scripts/normalize_joint_states.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
