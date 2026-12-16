# D1-550 机械臂视觉抓取

我用 ROS Noetic、MoveIt 和 Gazebo Classic 搭建了一个桌面抓取场景。腕部深度相机观察红色方块，GG-CNN2 预测抓取候选点。程序把候选点变换到机械臂基座坐标系，再规划接近、夹取、抬升与放置动作。

[个人主页](https://furuiking.github.io/) · [抓取流程](src/d1550arm_moveit_config/scripts/vision_grasp.py) · [深度图处理](src/ggcnn/src/ggcnn/depth.py) · [单元测试](tests)

<img src="docs/gripper.webp" width="310" alt="项目原有的夹爪与红色方块仿真画面">

**验证记录**　ROS Noetic 下已完成四个包的编译和安装，10 项单元测试通过。一次 Gazebo 仿真中，CPU 推理得到抓取点后，夹爪把方块抬高了 79.4 mm，沿 Y 轴搬运并释放。相对预期平移 80 mm 后的位置，最终 XY 偏差为 2.0 mm。数据来自本场景单次仿真，不能用于推断实机精度或重复成功率。

## 从哪里读起

| 包 | 包含的内容 |
| --- | --- |
| [d1_550_description](src/d1_550_description) | 六轴机械臂、基座和双指夹爪的 URDF 与 9 个 STL 模型 |
| [d1550arm_moveit_config](src/d1550arm_moveit_config) | MoveIt 规划组、Gazebo 场景、控制器、手眼标定入口与视觉抓取脚本 |
| [ggcnn](src/ggcnn) | GG-CNN2、深度预处理、相机反投影与 ROS 预测服务 |
| [d1550_control_wrappers](src/d1550_control_wrappers) | 关节空间与笛卡尔空间控制接口、只规划的自检节点 |

## 编译和规划自检

使用 Ubuntu 20.04、ROS Noetic、Python 3.8 和已初始化的 rosdep。以下命令在一个新的 catkin 工作空间中运行。规划自检无需相机、GPU 或权重。

```bash
source /opt/ros/noetic/setup.bash
mkdir -p ~/d1550_ws/src
cd ~/d1550_ws
git clone https://github.com/furuiking/d1-550-vision-grasp.git src/d1-550-vision-grasp
rosdep install --from-paths src --ignore-src -r -y --skip-keys="easy_handeye aruco_ros"
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3
source devel/setup.bash
python3 -m unittest discover -s src/d1-550-vision-grasp/tests -v
roslaunch d1550arm_moveit_config demo.launch use_rviz:=false
```

另开终端，执行下面的命令。自检节点只为观察姿态和夹爪闭合生成轨迹，检查返回值和轨迹点数。省略上方的 `use_rviz:=false` 可查看 RViz。

```bash
source ~/d1550_ws/devel/setup.bash
rosrun d1550_control_wrappers test_d1550_commander.py
```

## 在 Gazebo 预览抓取点

先关闭上面的规划演示，避免两套控制器共用同一个 ROS Master。仿真需要 Gazebo 11、gazebo_ros_control、gazebo_plugins、ros_controllers 和 realsense2_description。D435 用 Gazebo 深度传感器模拟，使用标准 OpenNI 插件。无界面运行仍需要可用的图形渲染环境。

```bash
source ~/d1550_ws/devel/setup.bash
roslaunch d1550arm_moveit_config demo_gazebo.launch gazebo_gui:=false use_rviz:=false
```

在另一个终端中使用能同时导入 ROS 包与 PyTorch 的 Python 环境。请自行准备与 [GGCNN2 网络定义](src/ggcnn/src/ggcnn/ggcnn_torch.py) 匹配的可信 `state_dict` 权重，替换示例路径。加载器要求 PyTorch 支持 `weights_only=True`。仓库不含训练权重、数据集或训练环境。

```bash
source ~/d1550_ws/devel/setup.bash
python3 -c 'import torch, cv_bridge, scipy, ggcnn'
export GGCNN_MODEL_FILE="$HOME/models/epoch_50_cornell_statedict.pt"
roslaunch d1550arm_moveit_config vision_grasp.launch
```

默认只在终端输出 `base_link` 下的目标点、置信度和估计宽度，不发送运动指令。也可单独运行 `roslaunch ggcnn ggcnn_service.launch`，再用 `rosservice call /ggcnn_service/predict "{}"` 调用服务。

## 仿真执行与限制

只在独立的 Gazebo 演示环境中执行下列命令。请勿连接实体机械臂。示例使用固定向下的工具姿态、为演示方块设定的夹爪开度和固定高度的工作台，未实现任意物体的六自由度抓取。

```bash
roslaunch d1550arm_moveit_config vision_grasp.launch execute:=true
```

- 深度图支持毫米单位的 `16UC1` 和米单位的 `32FC1`。无效像素只用于补全网络输入，不能成为抓取点。相机话题和裁剪范围见 [服务配置](src/ggcnn/cfg/ggcnn_service.yaml)。
- 默认针对平顶方块，按候选点所在的深度连通区域修正中心。将 `center_block` 设为 `false` 可以直接查看网络峰值。服务返回图像时间戳和光学坐标系，客户端通过 TF2 查询采样时刻的变换。
- 程序会检查置信度、时间戳、工作范围和轨迹完整性。MoveIt 开启碰撞检查，检查范围取决于规划场景中建模的物体。控制器拒绝动作时停止后续步骤。
- 抬升后读取 Gazebo 中方块的实际高度，若不足计划升高量的一半则中止搬运。放置后检查平面位置和高度，容差分别为 20 mm 和 5 mm。这些是演示的通过条件，并非实测精度。仿真物体位置只用于检验结果，不参与目标点计算。
- 默认沿基座 Y 轴移动 80 mm。改变物体尺寸或场景时，需要重新核对 `wrist_height`、`lift`、`place_dy`、夹爪预设和控制器参数。更换相机后需要重新标定。

## 参考与可选组件

模型思路参考 Morrison 等人的 [GG-CNN](https://github.com/dougsm/ggcnn)。URDF 保留 SolidWorks 导出器署名。可选的 [手眼标定入口](src/d1550arm_moveit_config/launch/handeye_calib.launch) 需要单独安装 [easy_handeye](https://github.com/IFL-CAMP/easy_handeye) 和 [aruco_ros](https://github.com/pal-robotics/aruco_ros)，并准备标记板与相机话题。各依赖按其各自的许可使用。
