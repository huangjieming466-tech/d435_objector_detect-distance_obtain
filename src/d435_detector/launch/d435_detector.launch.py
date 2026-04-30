#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# 本文件已弃用，不需要单独的 launch 文件。
#
# ============================================================
# 启动方式（两个终端分别执行）
# ============================================================
#
# 终端 1 — 启动官方 RealSense 相机驱动（标准分辨率）：
#   source /opt/ros/humble/setup.bash
#   ros2 launch realsense2_camera rs_launch.py \
#       depth_module.depth_profile:=640x480x30 \
#       rgb_camera.color_profile:=640x480x30 \
#       enable_sync:=true
#
# 终端 2 — 启动物体检测节点（需要 moveit_env conda 环境）：
#   cd ~/ros2_D435_project/project_ws
#   source /opt/ros/humble/setup.bash
#   conda run -n moveit_env python3 \
#       src/d435_detector/d435_detector/object_detector.py
#
# 终端 3（可选）— 查看检测结果：
#   source /opt/ros/humble/setup.bash
#   ros2 topic echo /detector/detection_info
#
# 终端 3（可选）— 深度验证工具：
#   conda run -n moveit_env python3 \
#       src/d435_detector/d435_detector/depth_verify.py
#
# ============================================================
# 注意事项
# ============================================================
# - realsense-viewer 与 rs_launch.py 不能同时运行（设备互占）
# - 检测节点必须在 moveit_env 下运行（含 ultralytics/torch）
# - 目标类别在 object_detector.py 的 target_classes 参数修改
# ============================================================
