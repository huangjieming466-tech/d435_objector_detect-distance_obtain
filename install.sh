#!/bin/bash
# 安装脚本 - 一键安装所有依赖

set -e

echo "========================================"
echo "D435 物体检测和深度测量 ROS2项目安装"
echo "========================================"

# 检查ROS2是否已安装
if ! command -v colcon &> /dev/null; then
    echo "❌ 未检测到ROS2，请先安装ROS2"
    echo "参考: https://docs.ros.org/en/humble/Installation.html"
    exit 1
fi

echo "✓ ROS2已安装"

# 更新系统包
echo ""
echo "正在更新系统包..."
sudo apt-get update

# 安装系统依赖
echo ""
echo "正在安装系统依赖..."
sudo apt-get install -y librealsense2-dev libopencv-dev python3-opencv python3-numpy

# 安装Python依赖
echo ""
echo "正在安装Python依赖..."
pip3 install --upgrade pip
pip3 install -r requirements.txt

# 获取ROS2D435项目权限（如需要）
echo ""
echo "正在配置USB权限..."
sudo usermod -a -G video $USER

echo ""
echo "========================================"
echo "✓ 安装完成！"
echo "========================================"
echo ""
echo "后续步骤："
echo "1. 重新登录以应用组权限: exit"
echo "2. 编译ROS2包: colcon build --symlink-install"
echo "3. 启动项目: ros2 launch d435_detector d435_detector.launch.py"
echo ""
