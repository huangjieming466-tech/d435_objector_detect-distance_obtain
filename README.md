# D435 相机物体检测与距离估算 ROS2 项目

基于 ROS2 Humble + Intel D435 的实时目标检测与距离估算系统，集成单目几何测距、深度相机测距及融合算法，并提供离线视频处理和后处理工具。

## 目录

- [项目结构](#项目结构)
- [模块说明](#模块说明)
- [算法原理](#算法原理)
- [快速开始](#快速开始)
- [ROS2 节点运行](#ros2-节点运行)
- [离线工具使用](#离线工具使用)
- [参数说明](#参数说明)
- [输出格式](#输出格式)
- [依赖安装](#依赖安装)
- [常见问题](#常见问题)

---

## 项目结构

```
project_ws/
├── src/d435_detector/
│   ├── d435_detector/
│   │   ├── object_detector.py                  # 主检测节点（深度相机 + 单目融合）
│   │   ├── object_detector_fusion_standalone.py# 独立融合节点（推荐部署）
│   │   ├── object_detector_mono.py             # 纯单目测距节点
│   │   ├── object_detector_fusion.py           # 早期融合节点（已归档）
│   │   ├── object_detector_mono_video.py       # 离线视频单目测距工具（无需ROS）
│   │   ├── recover_depth_from_fusion_csv.py    # 融合CSV反算深度工具
│   │   ├── concentric_detector.py              # 同心圆靶标检测器
│   │   └── rgb_depth_recorder.py               # RGB+深度录制工具
│   ├── launch/
│   │   └── d435_detector.launch.py             # Launch 文件（已弃用，见下方启动说明）
│   ├── package.xml
│   └── setup.py
├── exports/
│   ├── mono_video/                             # 离线视频处理输出
│   └── fusion/                                 # 融合节点 CSV 输出
├── best.pt / target+test.pt                    # 自定义 YOLO 模型
├── requirements.txt
└── QUICKSTART.md
```

## 模块说明

### ROS2 节点

| 文件 | 节点名 | 说明 |
|------|--------|------|
| `object_detector.py` | `d435_detector_node` | 主节点：YOLO 检测 + 深度相机测距 + 单目几何测距 + 融合 |
| `object_detector_fusion_standalone.py` | `d435_detector_fusion_standalone_node` | 独立融合节点，含完整 CSV 导出，推荐用于部署 |
| `object_detector_mono.py` | `d435_detector_mono_node` | 纯单目测距节点，不依赖深度图 |
| `concentric_detector.py` | - | 同心圆靶标几何检测器 |
| `rgb_depth_recorder.py` | - | 同步录制 RGB + 深度图到本地 |

### 离线工具（无需 ROS）

| 文件 | 说明 |
|------|------|
| `object_detector_mono_video.py` | 对本地视频文件执行单目测距，输出标注视频 + CSV |
| `recover_depth_from_fusion_csv.py` | 从单目 CSV + 融合 CSV 反算深度分支距离，生成新 CSV |

---

## 算法原理

### 单目几何测距

利用已知目标真实直径和相机焦距，通过透视关系估算距离：

$$d_{mono} = \frac{f \cdot D_{real}}{D_{pixel}}$$

其中 $f$ 为焦距（像素），$D_{real}$ 为目标真实直径（mm），$D_{pixel}$ 为检测框像素直径。

### 深度相机测距

从 D435 对齐深度图中取目标检测框中心区域（ROI），对有效深度值取百分位数（默认中位数），附加线性校正：

$$d_{depth} = scale \cdot d_{raw} + offset$$

### 深度融合

融合权重随距离动态变化（近处更信任深度相机，远处增加单目权重）：

$$w = w_{max} - (w_{max} - w_{min}) \cdot \text{clamp}\!\left(\frac{d - d_{near}}{d_{far} - d_{near}},\ 0,\ 1\right)^{\gamma}$$

$$d_{fused} = w \cdot d_{depth} + (1 - w) \cdot d_{mono}$$

**默认参数（室外配置）：**

| 参数 | 值 |
|------|----|
| `fusion_near_mm` | 4500 |
| `fusion_far_mm` | 7000 |
| `fusion_depth_weight_min` | 0.15 |
| `fusion_depth_weight_max` | 0.95 |
| `fusion_weight_curve_gamma` | 1.6 |

### 三维坐标计算

$$X = \frac{(u - c_x)}{f_x} \cdot Z, \quad Y = \frac{(v - c_y)}{f_y} \cdot Z, \quad Z = d_{fused}$$

偏航角 / 俯仰角：

$$\text{yaw} = \arctan2(X, Z), \quad \text{pitch} = \arctan2(Y, Z)$$

**已标定相机内参（D435 室外轨迹）：**
$f_x = 920.6,\ f_y = 919.4,\ c_x = 647.9,\ c_y = 363.4$

---

## 快速开始

### 依赖安装

```bash
# 系统依赖（RealSense SDK）
sudo apt-get install librealsense2-dev ros-humble-realsense2-camera

# Python 依赖（conda 环境 moveit_env）
conda activate moveit_env
pip install -r requirements.txt
```

### 编译工作空间

```bash
cd ~/ros2_D435_project/project_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

---

## ROS2 节点运行

### 启动相机驱动（终端 1）

```bash
source /opt/ros/humble/setup.bash
ros2 launch realsense2_camera rs_launch.py \
    depth_module.depth_profile:=640x480x30 \
    rgb_camera.color_profile:=640x480x30 \
    enable_sync:=true
```

### 启动融合检测节点（终端 2）

```bash
cd ~/ros2_D435_project/project_ws
source /opt/ros/humble/setup.bash
conda run -n moveit_env python3 \
    src/d435_detector/d435_detector/object_detector_fusion_standalone.py
```

### 查看检测结果（终端 3，可选）

```bash
source /opt/ros/humble/setup.bash

# 查看检测文本信息
ros2 topic echo /detector/detection_info

# 查看标注图像（需要 rqt_image_view）
ros2 run rqt_image_view rqt_image_view /detector/detection_image
```

### 订阅话题

| 话题 | 类型 | 说明 |
|------|------|------|
| `/camera/camera/color/image_raw` | `sensor_msgs/Image` | RGB 彩色图像 |
| `/camera/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` | 对齐深度图 |
| `/camera/camera/color/camera_info` | `sensor_msgs/CameraInfo` | 相机内参 |

### 发布话题

| 话题 | 类型 | 说明 |
|------|------|------|
| `/detector/detection_image` | `sensor_msgs/Image` | 标注检测结果的图像 |
| `/detector/detection_info` | `std_msgs/String` | JSON 格式检测信息 |
| `/detector/target_point` | `geometry_msgs/PointStamped` | 目标三维坐标 |

---

## 离线工具使用

### 视频单目测距

对本地视频文件进行目标检测和单目距离估算，输出标注视频和 CSV：

```bash
cd ~/ros2_D435_project/project_ws
conda run -n moveit_env python3 \
    src/d435_detector/d435_detector/object_detector_mono_video.py \
    --video_path "input.mp4" \
    --model_path "target+test.pt" \
    --target_class target \
    --fx 920.6 --fy 919.4 --cx 647.9 --cy 363.4 \
    --target_real_diameter_mm 200.0 \
    --save_csv --output_csv_path exports/mono_video/result.csv \
    --save_video --output_video_path exports/mono_video/result.mp4
```

**主要参数：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--video_path` | 必填 | 输入视频路径 |
| `--model_path` | `target+test.pt` | YOLO 模型路径 |
| `--target_class` | `target` | 检测目标类别名 |
| `--fx`, `--fy` | 920.6 / 919.4 | 相机焦距 |
| `--cx`, `--cy` | 647.9 / 363.4 | 主点坐标 |
| `--target_real_diameter_mm` | 200.0 | 目标真实直径（mm） |
| `--conf` | 0.30 | 置信度阈值 |
| `--save_csv` | - | 启用 CSV 导出 |
| `--save_video` | - | 启用视频保存 |
| `--display` | - | 实时显示窗口 |

---

### 融合 CSV 反算深度

从单目 CSV 和融合 CSV 出发，反算每帧对应的深度分支距离，并生成新的 CSV（主列被深度反算值覆盖，原单目值保存在 `*_orig` 列）：

```bash
conda run -n moveit_env python3 \
    src/d435_detector/d435_detector/recover_depth_from_fusion_csv.py \
    --mono_csv   "exports/mono_video/result.csv" \
    --fusion_csv "exports/fusion/detection_export.csv" \
    --output_csv "exports/fusion/recovered_depth.csv" \
    --pair_mode ratio \
    --near_mm 4500 --far_mm 7000 \
    --w_min 0.15 --w_max 0.95 --gamma 1.6
```

**反算逻辑：**

已知 $d_{fused}$ 和 $d_{mono}$，通过对融合公式求逆（二分搜索）恢复 $d_{depth}$，然后按比例缩放得到对应的相机坐标：

$$r = \frac{d_{depth}}{d_{mono}}, \quad X_{depth} = X_{mono} \cdot r, \quad Y_{depth} = Y_{mono} \cdot r$$

**配对模式：**

| 模式 | 说明 |
|------|------|
| `ratio`（默认）| 按帧进度比例配对，适合单目和融合帧数不同的情况 |
| `index` | 严格按序号逐行配对 |

**输出列说明：**

| 列名 | 说明 |
|------|------|
| `distance_mm` | **深度反算距离**（已覆盖单目值） |
| `cam_x_m`, `cam_y_m`, `cam_z_m` | **深度反算三维坐标** |
| `yaw_deg`, `pitch_deg` | 根据深度坐标重算的角度 |
| `mono_distance_mm_orig` | 原始单目距离（保留） |
| `mono_cam_x_m_orig` 等 | 原始单目坐标（保留） |
| `depth_distance_mm_est` | 反算得到的深度距离（同 `distance_mm`） |
| `fusion_distance_mm` | 匹配的融合帧距离 |
| `depth_weight_from_est` | 对应融合权重 $w$ |

---555

## 参数说明

### 检测与跟踪参数（ROS2 节点）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `model_path` | `target+test.pt` | YOLO 模型文件路径 |
| `confidence_threshold` | 0.3 / 0.4 | 检测置信度阈值 |
| `target_classes` | `['target']` | 目标类别列表（空=全部） |
| `target_real_diameter_mm` | 200.0 | 目标真实直径（mm） |
| `target_track_max_jump_px` | 140.0 | 跨帧最大像素跳跃量 |
| `target_track_hold_frames` | 4 | 目标丢失后保持帧数 |

### 深度相机参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `depth_estimate_percentile` | 50.0 | 深度取百分位数（中位数） |
| `depth_linear_scale` | 1.0214 | 深度线性校正系数 |
| `depth_linear_offset_mm` | 34.1 | 深度线性校正偏移（mm） |
| `depth_temporal_alpha` | 0.35 | 时序滤波系数（低=更平滑） |
| `depth_jump_reset_mm` | 250.0 | 深度突变重置阈值（mm） |

### 融合参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `fusion_near_mm` | 4500.0 | 融合近端距离（mm） |
| `fusion_far_mm` | 7000.0 | 融合远端距离（mm） |
| `fusion_depth_weight_min` | 0.15 | 远端最小深度权重 |
| `fusion_depth_weight_max` | 0.95 | 近端最大深度权重 |
| `fusion_weight_curve_gamma` | 1.6 | 权重曲线幂次（>1 使权重在远端衰减更快） |

---

## 输出格式

### CSV 字段说明（融合节点导出）

| 字段 | 单位 | 说明 |
|------|------|------|
| `timestamp` | ms | 毫秒时间戳（`YYYY-MM-DD HH:MM:SS.mmm`） |
| `event_type` | - | 事件类型（`target_found_best` 等） |
| `distance_mm` | mm | 融合后目标距离 |
| `cam_x_m` | m | 目标在相机坐标系 X |
| `cam_y_m` | m | 目标在相机坐标系 Y |
| `cam_z_m` | m | 目标在相机坐标系 Z（≈距离） |
| `yaw_deg` | ° | 偏航角（正右负左） |
| `pitch_deg` | ° | 俯仰角（正下负上） |
| `mono_distance_mm` | mm | 单目测距距离 |
| `depth_distance_mm` | mm | 深度相机距离（含校正） |
| `fusion_weight_depth` | - | 当前帧深度权重 |
| `bbox_x1/y1/x2/y2` | px | 检测框像素坐标 |
| `confidence` | - | 检测置信度 |
| `frame_id` | - | 帧序号 |

---444

## 常见问题

### Q: 相机无图像输出？
1. 检查 USB 连接（需要 USB 3.0 口）
2. `sudo usermod -a -G video $USER` 后重新登录
3. 使用 `realsense-viewer` 验证相机是否正常工作

### Q: YOLO 找不到模型文件？
确保在 `project_ws` 目录下运行，或用绝对路径指定 `--model_path`。

### Q: 融合 CSV 行数与单目 CSV 不同？
使用 `--pair_mode ratio`（默认），脚本会按帧进度比例自动配对，无需帧数相同。

### Q: 如何切换纯深度相机模式（不用单目）？
将 `fusion_depth_weight_min` 和 `fusion_depth_weight_max` 都设为 `1.0`，此时始终使用深度相机值。

### Q: 如何在没有 D435 的情况下测试？
使用 `object_detector_mono_video.py` 处理本地视频文件，无需 ROS 或深度相机。

---

## 许可证

Apache License 2.0
