# D435 相机物体检测和深度测量 ROS2 项目

这是一个基于ROS2框架的Intel D435相机物体检测和深度测量项目。

## 项目结构

```
project_ws/
├── src/
│   └── d435_detector/
│       ├── d435_detector/
│       │   ├── __init__.py                 # Python包初始化
│       │   ├── camera_subscriber.py        # 相机订阅节点
│       │   └── object_detector.py          # 物体检测节点
│       ├── launch/
│       │   └── d435_detector.launch.py     # Launch文件
│       ├── package.xml                     # ROS2包配置
│       ├── setup.py                        # Python包配置
│       └── README.md                       # 项目说明
```

## 功能介绍

### 1. 相机订阅节点 (camera_subscriber.py)
- **功能**: 驱动Intel D435相机，获取RGB和深度图像
- **发布话题**:
  - `/camera/rgb/image_raw`: RGB图像 (sensor_msgs/Image)
  - `/camera/depth/image_raw`: 深度图像 (sensor_msgs/Image)
- **参数**:
  - `camera_id`: 相机ID (默认: 0)
  - `depth_scale`: 深度标度 (默认: 0.001)
  - `fps`: 帧率 (默认: 30)

### 2. 物体检测节点 (object_detector.py)
- **功能**: 订阅RGB和深度图像，使用YOLOv8-seg进行物体检测和实例分割
- **分割功能**: 提供精确的物体轮廓掩码，支持基于掩码的深度测量
- **深度测量**: 
  - 优先使用分割掩码计算深度（精度更高）
  - 支持计算平均深度、中位数深度、最小/最大深度、像素数量等
- **订阅话题**:
  - `/camera/rgb/image_raw`: RGB图像
  - `/camera/depth/image_raw`: 深度图像
- **发布话题**:
  - `/detector/detection_image`: 绘制检测结果和分割掩码的图像
  - `/detector/detection_info`: 检测信息 (std_msgs/String)
- **参数**:
  - `rgb_topic`: RGB图像话题 (默认: `/camera/rgb/image_raw`)
  - `depth_topic`: 深度图像话题 (默认: `/camera/depth/image_raw`)
  - `model_type`: 检测模型类型 (默认: `yolo` - YOLOv8-seg)
  - `confidence_threshold`: 置信度阈值 (默认: 0.5)
  - `nms_threshold`: NMS阈值 (默认: 0.4)

## 安装依赖

### 系统依赖
```bash
# 安装RealSense SDK
sudo apt-get install librealsense2-dev

# 安装OpenCV
sudo apt-get install libopencv-dev python3-opencv

# 安装numpy
sudo apt-get install python3-numpy
```

### ROS2依赖
```bash
sudo apt-get install python3-pip

# 安装YOLOv8和深度学习框架
pip3 install ultralytics opencv-python numpy torch torchvision

# 或者使用requirements.txt
pip3 install -r requirements.txt
```

## 编译和安装

```bash
# 进入工作空间
cd ~/ros2_D435_project/project_ws

# 构建包
colcon build --symlink-install

# 设置环境
source install/setup.bash
```

## 运行项目

### 方法1: 使用launch文件启动所有节点
```bash
ros2 launch d435_detector d435_detector.launch.py
```

### 方法2: 分别启动各个节点
```bash
# 启动相机节点
ros2 run d435_detector d435_camera_node

# 在另一个终端启动检测节点
ros2 run d435_detector d435_detector_node
```

## 查看话题

```bash
# 列出所有话题
ros2 topic list

# 显示RGB图像
ros2 run image_view image_view image:=/camera/rgb/image_raw

# 显示深度图像
ros2 run image_view image_view image:=/camera/depth/image_raw

# 显示检测结果
ros2 run image_view image_view image:=/detector/detection_image

# 查看检测信息
ros2 topic echo /detector/detection_info
```

## 配置模型

项目已集成YOLOv8-seg分割模型。第一次运行时，模型会自动下载。

### 自动下载
- 启动节点时，ultralytics库会自动下载预训练模型到 `~/.config/Ultralytics/` 目录

### 手动下载（推荐）
可以预先下载模型以加快启动：
```bash
# 安装ultralytics
pip3 install ultralytics

# 手动下载YOLOv8模型（可选）
python3 -c "from ultralytics import YOLO; YOLO('yolov8n-seg.pt')"  # nano - 最快
# 或其他大小：yolov8s-seg, yolov8m-seg, yolov8l-seg, yolov8x-seg
```

### 模型选择
- `yolov8n-seg.pt`: Nano - 最快速度，精度稍低（推荐实时应用）
- `yolov8s-seg.pt`: Small - 平衡速度和精度
- `yolov8m-seg.pt`: Medium - 较好的精度
- `yolov8l-seg.pt`: Large - 高精度，速度较慢
- `yolov8x-seg.pt`: XLarge - 最高精度，速度最慢

### 自定义模型
如果想使用其他模型，修改 `object_detector.py` 中的 `load_yolo_model()` 方法：
```python
def load_yolo_model(self):
    from ultralytics import YOLO
    model = YOLO('yolov8m-seg.pt')  # 改为你想用的模型
    return model
```

## 常见问题

### Q: 如何修改相机参数？
A: 可以在launch文件中修改参数，或使用命令行参数覆盖:
```bash
ros2 run d435_detector d435_camera_node --ros-args -p fps:=15 -p depth_scale:=0.001
```

### Q: 如何调整检测阈值？
A: 修改 `object_detector.py` 中的参数或在启动时指定:
```bash
ros2 run d435_detector d435_detector_node --ros-args -p confidence_threshold:=0.6
```

### Q: 相机显示没有图像？
A: 
1. 检查相机是否正确连接
2. 检查USB权限: `sudo usermod -a -G video $USER`
3. 重新连接相机
4. 使用 `realsense-viewer` 测试相机

## 下一步计划

- [x] 集成YOLOv8-seg分割模型
- [x] 实时物体检测和实例分割
- [x] 基于掩码的精确深度测量
- [ ] 添加3D目标检测功能
- [ ] 添加目标跟踪功能
- [ ] 添加点云处理功能
- [ ] 添加录制和回放功能
- [ ] 优化推理速度和内存占用
- [ ] 添加配置文件支持

## 许可证

Apache License 2.0

## 联系方式

如有问题，请联系: user@example.com
