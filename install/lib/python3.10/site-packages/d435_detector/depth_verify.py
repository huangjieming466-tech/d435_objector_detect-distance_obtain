#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
深度验证工具
订阅深度图像，实时显示图像中心点和鼠标点击位置的深度值
用于验证深度测量是否准确
运行：conda run -n moveit_env python3 src/d435_detector/d435_detector/depth_verify.py
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np


class DepthVerifyNode(Node):
    def __init__(self):
        super().__init__('depth_verify_node')
        self.bridge = CvBridge()
        self.latest_depth = None
        self.latest_rgb = None
        self.click_point = None

        self.create_subscription(Image, '/camera/camera/depth/image_rect_raw', self.depth_cb, 10)
        self.create_subscription(Image, '/camera/camera/color/image_raw', self.rgb_cb, 10)
        self.get_logger().info('深度验证工具启动，等待图像...')
        self.get_logger().info('操作说明：鼠标左键点击图像任意位置，查看该点深度值')

    def depth_cb(self, msg):
        self.latest_depth = self.bridge.imgmsg_to_cv2(msg)

    def rgb_cb(self, msg):
        self.latest_rgb = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        self.show()

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click_point = (x, y)

    def show(self):
        if self.latest_rgb is None or self.latest_depth is None:
            return

        display = self.latest_rgb.copy()
        h, w = self.latest_depth.shape
        cx, cy = w // 2, h // 2  # 图像中心

        # ——— 图像中心点深度 ———
        center_depth = self.latest_depth[cy, cx]

        # ——— 中心点 3x3 区域中位数（更稳定）———
        roi = self.latest_depth[cy-1:cy+2, cx-1:cx+2]
        valid = roi[roi > 0]
        center_median = int(np.median(valid)) if len(valid) > 0 else 0

        # ——— 鼠标点击位置深度 ———
        click_depth = 0
        click_median = 0
        if self.click_point:
            px, py = self.click_point
            px = max(1, min(px, w-2))
            py = max(1, min(py, h-2))
            click_depth = self.latest_depth[py, px]
            roi2 = self.latest_depth[py-1:py+2, px-1:px+2]
            valid2 = roi2[roi2 > 0]
            click_median = int(np.median(valid2)) if len(valid2) > 0 else 0

        # ——— 绘制 ———
        # 图像中心十字
        cv2.drawMarker(display, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
        # 中心点深度文字
        cv2.putText(display, f"Center: {center_depth}mm (med:{center_median}mm)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

        # 鼠标点击位置
        if self.click_point:
            px, py = self.click_point
            cv2.drawMarker(display, (px, py), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.putText(display, f"Click ({px},{py}): {click_depth}mm (med:{click_median}mm)",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)

        # 使用说明
        cv2.putText(display, "Left click: measure depth at point",
                    (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        cv2.imshow('Depth Verify (press Q to quit)', display)
        cv2.setMouseCallback('Depth Verify (press Q to quit)', self.mouse_callback)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            cv2.destroyAllWindows()
            rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = DepthVerifyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
