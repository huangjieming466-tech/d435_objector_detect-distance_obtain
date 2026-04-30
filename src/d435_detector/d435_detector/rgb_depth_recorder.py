#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
from datetime import datetime

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer
from message_filters import Subscriber as MFSubscriber
from rclpy.node import Node
from sensor_msgs.msg import Image


class RGBDepthRecorderNode(Node):
    """同步录制 D435 的 RGB 视频和深度伪彩图视频。"""

    def __init__(self):
        super().__init__('rgb_depth_recorder_node')

        self.declare_parameter('rgb_topic', '/detector/detection_image')
        self.declare_parameter('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('output_dir', os.path.expanduser('~/d435_recordings'))
        self.declare_parameter('file_prefix', 'd435')
        self.declare_parameter('fps', 30.0)
        self.declare_parameter('sync_queue_size', 30)
        self.declare_parameter('sync_tolerance_ms', 50.0)
        self.declare_parameter('depth_min_mm', 300)
        self.declare_parameter('depth_max_mm', 8000)
        self.declare_parameter('depth_colormap', 'turbo')
        self.declare_parameter('show_preview', False)
        self.rgb_topic = str(self.get_parameter('rgb_topic').value)
        self.depth_topic = str(self.get_parameter('depth_topic').value)
        self.output_dir = os.path.expanduser(str(self.get_parameter('output_dir').value))
        self.file_prefix = str(self.get_parameter('file_prefix').value).strip() or 'd435'
        self.record_fps = max(1.0, float(self.get_parameter('fps').value))
        self.sync_queue_size = max(2, int(self.get_parameter('sync_queue_size').value))
        self.sync_tolerance_ms = max(1.0, float(self.get_parameter('sync_tolerance_ms').value))
        self.depth_min_mm = max(0, int(self.get_parameter('depth_min_mm').value))
        self.depth_max_mm = max(self.depth_min_mm + 1, int(self.get_parameter('depth_max_mm').value))
        self.depth_colormap = str(self.get_parameter('depth_colormap').value).lower().strip()
        self.show_preview = bool(self.get_parameter('show_preview').value)

        self.bridge = CvBridge()
        self.rgb_writer = None
        self.depth_writer = None
        self.frame_count = 0
        self.start_time = None
        self.rgb_path = None
        self.depth_path = None
        self._preview_enabled = self.show_preview

        os.makedirs(self.output_dir, exist_ok=True)

        self.rgb_sub = MFSubscriber(self, Image, self.rgb_topic)
        self.depth_sub = MFSubscriber(self, Image, self.depth_topic)
        self.sync = ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub],
            queue_size=self.sync_queue_size,
            slop=self.sync_tolerance_ms / 1000.0,
            allow_headerless=False,
        )
        self.sync.registerCallback(self.synced_callback)

        self.get_logger().info(f'RGB 话题: {self.rgb_topic}')
        self.get_logger().info(f'深度话题: {self.depth_topic}')
        self.get_logger().info(f'输出目录: {self.output_dir}')
        self.get_logger().info(
            f'录制配置: fps={self.record_fps:.1f}, sync_slop={self.sync_tolerance_ms:.1f}ms, '
            f'depth_range=[{self.depth_min_mm},{self.depth_max_mm}]mm'
        )

    def _resolve_fourcc(self):
        for codec in ('mp4v', 'XVID', 'MJPG'):
            fourcc = cv2.VideoWriter_fourcc(*codec)
            if fourcc != 0:
                return fourcc
        return cv2.VideoWriter_fourcc(*'mp4v')

    def _colormap_code(self):
        cmap_map = {
            'turbo': cv2.COLORMAP_TURBO,
            'jet': cv2.COLORMAP_JET,
            'inferno': cv2.COLORMAP_INFERNO,
            'plasma': cv2.COLORMAP_PLASMA,
            'magma': cv2.COLORMAP_MAGMA,
            'viridis': cv2.COLORMAP_VIRIDIS,
        }
        return cmap_map.get(self.depth_colormap, cv2.COLORMAP_TURBO)

    def _build_output_paths(self):
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        base_name = f'{self.file_prefix}_{stamp}'
        self.rgb_path = os.path.join(self.output_dir, f'{base_name}_rgb.mp4')
        self.depth_path = os.path.join(self.output_dir, f'{base_name}_depth.mp4')

    def _init_writers(self, rgb_frame, depth_frame):
        if self.rgb_writer is not None and self.depth_writer is not None:
            return

        self._build_output_paths()
        fourcc = self._resolve_fourcc()
        rgb_h, rgb_w = rgb_frame.shape[:2]
        depth_h, depth_w = depth_frame.shape[:2]

        self.rgb_writer = cv2.VideoWriter(
            self.rgb_path,
            fourcc,
            self.record_fps,
            (rgb_w, rgb_h),
        )
        self.depth_writer = cv2.VideoWriter(
            self.depth_path,
            fourcc,
            self.record_fps,
            (depth_w, depth_h),
        )

        if not self.rgb_writer.isOpened() or not self.depth_writer.isOpened():
            raise RuntimeError('VideoWriter 初始化失败，请检查 OpenCV FFMPEG 编码支持')

        self.start_time = time.time()
        self.get_logger().info(f'开始录制 RGB 视频: {self.rgb_path}')
        self.get_logger().info(f'开始录制深度视频: {self.depth_path}')

    def _depth_to_bgr(self, depth_image):
        depth_mm = depth_image.astype(np.float32)
        valid_mask = np.isfinite(depth_mm)
        valid_mask &= depth_mm > 0

        clipped = np.clip(depth_mm, self.depth_min_mm, self.depth_max_mm)
        normalized = np.zeros_like(clipped, dtype=np.uint8)
        if np.any(valid_mask):
            scaled = (clipped - float(self.depth_min_mm)) / float(self.depth_max_mm - self.depth_min_mm)
            scaled = np.clip(scaled, 0.0, 1.0)
            normalized = (scaled * 255.0).astype(np.uint8)

        colored = cv2.applyColorMap(normalized, self._colormap_code())
        colored[~valid_mask] = (0, 0, 0)
        return colored

    def synced_callback(self, rgb_msg, depth_msg):
        try:
            rgb_frame = self.bridge.imgmsg_to_cv2(rgb_msg, 'bgr8')
            depth_frame = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')

            if depth_frame.ndim == 3:
                depth_frame = depth_frame[:, :, 0]
            depth_frame = depth_frame.astype(np.uint16, copy=False)
            depth_bgr = self._depth_to_bgr(depth_frame)

            self._init_writers(rgb_frame, depth_bgr)
            self.rgb_writer.write(rgb_frame)
            self.depth_writer.write(depth_bgr)
            self.frame_count += 1

            if self._preview_enabled:
                cv2.imshow('rgb', rgb_frame)
                cv2.imshow('depth', depth_bgr)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    self.get_logger().info('收到 q，停止录制')
                    rclpy.shutdown()

            if self.frame_count % 60 == 0 and self.start_time is not None:
                elapsed = max(1e-6, time.time() - self.start_time)
                actual_fps = self.frame_count / elapsed
                self.get_logger().info(
                    f'已录制 {self.frame_count} 帧，实际写盘 FPS={actual_fps:.2f}'
                )
        except Exception as exc:
            self.get_logger().error(f'录制失败: {exc}')

    def destroy_node(self):
        if self.rgb_writer is not None:
            self.rgb_writer.release()
            self.rgb_writer = None
        if self.depth_writer is not None:
            self.depth_writer.release()
            self.depth_writer = None
        if self._preview_enabled:
            cv2.destroyAllWindows()

        if self.start_time is not None:
            elapsed = max(1e-6, time.time() - self.start_time)
            actual_fps = self.frame_count / elapsed
            self.get_logger().info(
                f'录制结束: frames={self.frame_count}, duration={elapsed:.1f}s, avg_fps={actual_fps:.2f}'
            )
            if self.rgb_path:
                self.get_logger().info(f'RGB 文件: {self.rgb_path}')
            if self.depth_path:
                self.get_logger().info(f'深度文件: {self.depth_path}')

        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = RGBDepthRecorderNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('收到中断信号，准备退出')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()