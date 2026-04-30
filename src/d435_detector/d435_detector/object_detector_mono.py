#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import math
import time
from collections import deque
from datetime import datetime
import csv

import cv2
import numpy as np
import rclpy
import tf2_ros
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PointStamped, TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String


class MonocularTargetDetectorNode(Node):
    """基于 YOLO 框尺寸与真实靶圆直径的单目测距节点。"""

    def __init__(self):
        super().__init__('d435_detector_mono_node')

        # 输入/模型
        self.declare_parameter('rgb_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera/color/camera_info')
        self.declare_parameter('model_type', 'yolo')
        self.declare_parameter('model_path', 'target+test.pt')
        self.declare_parameter('target_classes', ['target'])
        self.declare_parameter('confidence_threshold', 0.3)
        self.declare_parameter('nms_threshold', 0.45)
        self.declare_parameter('yolo_infer_imgsz', 1280)
        self.declare_parameter('yolo_infer_imgsz_auto', False)
        self.declare_parameter('yolo_infer_imgsz_ratio', 0.75)
        self.declare_parameter('yolo_infer_imgsz_min', 640)
        self.declare_parameter('yolo_infer_imgsz_max', 1280)

        # 几何测距参数
        self.declare_parameter('target_real_diameter_mm', 200.0)
        self.declare_parameter('diameter_pixel_mode', 'mean')  # mean|min|max
        self.declare_parameter('mono_distance_scale', 1.0)
        self.declare_parameter('mono_distance_offset_mm', 0.0)
        self.declare_parameter('mono_distance_min_mm', 150.0)
        self.declare_parameter('mono_distance_max_mm', 20000.0)
        self.declare_parameter('mono_distance_median_window', 5)
        self.declare_parameter('mono_distance_outlier_reject_mm', 1200.0)
        self.declare_parameter('mono_distance_outlier_reject_ratio', 0.35)
        self.declare_parameter('mono_diameter_source_mode', 'bbox')  # bbox|circle|auto
        self.declare_parameter('mono_diameter_source_lock', True)
        self.declare_parameter('mono_circle_hold_frames', 6)
        self.declare_parameter('mono_circle_bbox_ratio_min', 0.60)
        self.declare_parameter('mono_circle_bbox_ratio_max', 1.70)
        self.declare_parameter('mono_use_circle_refine', True)
        self.declare_parameter('mono_circle_refine_min_radius_ratio', 0.18)
        self.declare_parameter('mono_circle_refine_max_radius_ratio', 0.55)
        self.declare_parameter('mono_circle_refine_param1', 120.0)
        self.declare_parameter('mono_circle_refine_param2', 18.0)

        # 检测后处理
        self.declare_parameter('detector_min_box_area_ratio', 0.0015)
        self.declare_parameter('target_max_box_area_ratio', 0.14)
        self.declare_parameter('target_min_box_aspect', 0.5)
        self.declare_parameter('target_max_box_aspect', 1.85)
        self.declare_parameter('target_track_max_jump_px', 140.0)
        self.declare_parameter('target_track_min_iou', 0.02)
        self.declare_parameter('target_track_hold_frames', 4)
        self.declare_parameter('distance_temporal_alpha', 0.35)
        self.declare_parameter('distance_jump_reset_mm', 400.0)
        self.declare_parameter('trajectory_length', 45)
        self.declare_parameter('target_frame_id', 'camera_color_optical_frame')
        self.declare_parameter('enable_pixel_undistort', True)
        self.declare_parameter('enable_csv_export', True)
        self.declare_parameter('csv_output_path', '/home/hjj/ros2_D435_project/project_ws/exports/mono/detection_export.csv')

        # 读取参数
        self.rgb_topic = self.get_parameter('rgb_topic').value
        self.camera_info_topic = self.get_parameter('camera_info_topic').value
        self.model_type = self.get_parameter('model_type').value
        self.model_path = self.get_parameter('model_path').value
        self.target_classes = self.get_parameter('target_classes').value
        self.confidence_threshold = float(self.get_parameter('confidence_threshold').value)
        self.nms_threshold = float(self.get_parameter('nms_threshold').value)
        self.yolo_infer_imgsz = int(self.get_parameter('yolo_infer_imgsz').value)
        self.yolo_infer_imgsz_auto = bool(self.get_parameter('yolo_infer_imgsz_auto').value)
        self.yolo_infer_imgsz_ratio = float(self.get_parameter('yolo_infer_imgsz_ratio').value)
        self.yolo_infer_imgsz_min = int(self.get_parameter('yolo_infer_imgsz_min').value)
        self.yolo_infer_imgsz_max = int(self.get_parameter('yolo_infer_imgsz_max').value)

        self.target_real_diameter_mm = float(self.get_parameter('target_real_diameter_mm').value)
        self.diameter_pixel_mode = str(self.get_parameter('diameter_pixel_mode').value).lower().strip()
        if self.diameter_pixel_mode not in ('mean', 'min', 'max'):
            self.get_logger().warn("diameter_pixel_mode 非法，回退为 mean")
            self.diameter_pixel_mode = 'mean'
        self.mono_distance_scale = float(self.get_parameter('mono_distance_scale').value)
        self.mono_distance_offset_mm = float(self.get_parameter('mono_distance_offset_mm').value)
        self.mono_distance_min_mm = float(self.get_parameter('mono_distance_min_mm').value)
        self.mono_distance_max_mm = float(self.get_parameter('mono_distance_max_mm').value)
        self.mono_distance_median_window = int(self.get_parameter('mono_distance_median_window').value)
        self.mono_distance_outlier_reject_mm = float(
            self.get_parameter('mono_distance_outlier_reject_mm').value
        )
        self.mono_distance_outlier_reject_ratio = float(
            self.get_parameter('mono_distance_outlier_reject_ratio').value
        )
        self.mono_diameter_source_mode = str(self.get_parameter('mono_diameter_source_mode').value).lower().strip()
        if self.mono_diameter_source_mode not in ('bbox', 'circle', 'auto'):
            self.get_logger().warn('mono_diameter_source_mode 非法，回退为 bbox')
            self.mono_diameter_source_mode = 'bbox'
        self.mono_diameter_source_lock = bool(self.get_parameter('mono_diameter_source_lock').value)
        self.mono_circle_hold_frames = int(self.get_parameter('mono_circle_hold_frames').value)
        self.mono_circle_bbox_ratio_min = float(self.get_parameter('mono_circle_bbox_ratio_min').value)
        self.mono_circle_bbox_ratio_max = float(self.get_parameter('mono_circle_bbox_ratio_max').value)
        self.mono_use_circle_refine = bool(self.get_parameter('mono_use_circle_refine').value)
        self.mono_circle_refine_min_radius_ratio = float(
            self.get_parameter('mono_circle_refine_min_radius_ratio').value
        )
        self.mono_circle_refine_max_radius_ratio = float(
            self.get_parameter('mono_circle_refine_max_radius_ratio').value
        )
        self.mono_circle_refine_param1 = float(self.get_parameter('mono_circle_refine_param1').value)
        self.mono_circle_refine_param2 = float(self.get_parameter('mono_circle_refine_param2').value)

        self.detector_min_box_area_ratio = float(self.get_parameter('detector_min_box_area_ratio').value)
        self.target_max_box_area_ratio = float(self.get_parameter('target_max_box_area_ratio').value)
        self.target_min_box_aspect = float(self.get_parameter('target_min_box_aspect').value)
        self.target_max_box_aspect = float(self.get_parameter('target_max_box_aspect').value)
        self.target_track_max_jump_px = float(self.get_parameter('target_track_max_jump_px').value)
        self.target_track_min_iou = float(self.get_parameter('target_track_min_iou').value)
        self.target_track_hold_frames = int(self.get_parameter('target_track_hold_frames').value)
        self.distance_temporal_alpha = float(self.get_parameter('distance_temporal_alpha').value)
        self.distance_jump_reset_mm = float(self.get_parameter('distance_jump_reset_mm').value)
        self.trajectory_length = int(self.get_parameter('trajectory_length').value)
        self.target_frame_id = self.get_parameter('target_frame_id').value
        self.enable_pixel_undistort = bool(self.get_parameter('enable_pixel_undistort').value)
        self.enable_csv_export = bool(self.get_parameter('enable_csv_export').value)
        self.csv_output_path = str(self.get_parameter('csv_output_path').value)

        # 相机内参
        self.fx = 615.0
        self.fy = 615.0
        self.cx = 320.0
        self.cy = 240.0
        self.camera_info_received = False
        self.camera_matrix = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.dist_coeffs = np.zeros((5, 1), dtype=np.float64)

        # ROS I/O
        self.bridge = CvBridge()
        self.rgb_subscription = self.create_subscription(
            Image, self.rgb_topic, self.rgb_callback, qos_profile_sensor_data
        )
        self.camera_info_subscription = self.create_subscription(
            CameraInfo, self.camera_info_topic, self.camera_info_callback, qos_profile_sensor_data
        )
        self.detection_publisher = self.create_publisher(Image, '/detector/detection_image', 10)
        self.detection_info_publisher = self.create_publisher(String, '/detector/detection_info', 10)
        self.target_point_publisher = self.create_publisher(PointStamped, '/detector/target_point', 10)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        # 状态
        self.latest_rgb = None
        self.center_track = deque(maxlen=max(5, self.trajectory_length))
        self.last_tracked_target = None
        self.track_lost_frames = 0
        self.distance_ema_by_class = {}
        self.distance_window_by_class = {}
        self.diameter_state_by_class = {}
        self.xyz_ema_by_class = {}
        self.fps_queue = deque(maxlen=30)
        self.last_time = time.time()
        self.rgb_frame_count = 0
        self.info_frame_count = 0
        self._rgb_ready_logged = False
        self._camera_info_logged = False
        self.status_timer = self.create_timer(2.0, self.status_timer_callback)
        self.last_target_found = None
        self.last_status_log_time = 0.0
        self.status_log_interval_sec = 1.0

        # CSV 导出（Excel 可直接打开）
        self.csv_file = None
        self.csv_writer = None
        self._init_csv_export()

        # 模型加载
        self.detector = self.load_model()
        if self.detector is None:
            raise RuntimeError('YOLO 模型加载失败，无法启动单目测距节点。')

        self.get_logger().info(f'单目测距节点启动成功: {self.get_name()}')
        self.get_logger().info(
            f'靶圆真实直径={self.target_real_diameter_mm:.1f}mm, '
            f'像素直径模式={self.diameter_pixel_mode}, '
            f'距离修正=(x{self.mono_distance_scale:.4f}+{self.mono_distance_offset_mm:.1f}mm), '
            f'圆精修={self.mono_use_circle_refine}'
        )
        self.get_logger().info(
            f'距离稳态: median_window={self.mono_distance_median_window}, '
            f'outlier_reject={self.mono_distance_outlier_reject_mm:.0f}mm, '
            f'ratio={self.mono_distance_outlier_reject_ratio:.2f}'
        )
        self.get_logger().info(
            f'直径来源策略: mode={self.mono_diameter_source_mode}, lock={self.mono_diameter_source_lock}, '
            f'circle_hold={self.mono_circle_hold_frames}帧, '
            f'circle/bbox比值范围=[{self.mono_circle_bbox_ratio_min:.2f},{self.mono_circle_bbox_ratio_max:.2f}]'
        )
        self.get_logger().info(f'YOLO推理分辨率={self.yolo_infer_imgsz} (auto={self.yolo_infer_imgsz_auto})')
        self.get_logger().info(
            f'订阅话题: rgb={self.rgb_topic}, camera_info={self.camera_info_topic} (QoS=sensor_data)'
        )

    def load_model(self):
        if self.model_type != 'yolo':
            self.get_logger().error(f'不支持的模型类型: {self.model_type}')
            return None

        try:
            from ultralytics import YOLO

            candidate_paths = []
            if os.path.isabs(self.model_path):
                candidate_paths.append(self.model_path)
            else:
                candidate_paths.extend(
                    [
                        self.model_path,
                        os.path.join(os.getcwd(), self.model_path),
                        os.path.join(os.path.dirname(__file__), self.model_path),
                        os.path.join(os.path.dirname(__file__), '..', self.model_path),
                        os.path.join('/home/hjj/ros2_D435_project/project_ws', self.model_path),
                    ]
                )

            resolved = next((p for p in candidate_paths if os.path.exists(p)), None)
            if resolved is None:
                self.get_logger().error(f'未找到模型文件: {self.model_path} | 尝试路径: {candidate_paths}')
                return None

            model = YOLO(resolved)
            self.get_logger().info(f'YOLO 检测模型加载成功: {resolved}')
            return model
        except Exception as exc:
            self.get_logger().error(f'YOLO 模型加载失败: {exc}')
            return None

    def _auto_update_yolo_imgsz(self, width, height):
        if not self.yolo_infer_imgsz_auto:
            return
        short_side = max(1, min(int(width), int(height)))
        ratio = min(max(self.yolo_infer_imgsz_ratio, 0.2), 1.5)
        target = int(round(short_side * ratio / 32.0) * 32)
        low = max(320, min(self.yolo_infer_imgsz_min, self.yolo_infer_imgsz_max))
        high = max(low, max(self.yolo_infer_imgsz_min, self.yolo_infer_imgsz_max))
        target = max(low, min(target, high))
        if target != self.yolo_infer_imgsz:
            old = self.yolo_infer_imgsz
            self.yolo_infer_imgsz = target
            self.get_logger().info(
                f'YOLO推理分辨率自动联动: {old} -> {self.yolo_infer_imgsz} (camera={width}x{height})'
            )

    def camera_info_callback(self, msg: CameraInfo):
        self.fx = float(msg.k[0])
        self.fy = float(msg.k[4])
        self.cx = float(msg.k[2])
        self.cy = float(msg.k[5])
        self.camera_matrix = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.array(msg.d, dtype=np.float64).reshape(-1, 1) if msg.d else np.zeros((5, 1), dtype=np.float64)
        self.camera_info_received = True
        self.info_frame_count += 1
        if not self._camera_info_logged:
            self._camera_info_logged = True
            self.get_logger().info(
                f'已接收 camera_info: fx={self.fx:.2f}, fy={self.fy:.2f}, cx={self.cx:.2f}, cy={self.cy:.2f}, '
                f'size={msg.width}x{msg.height}'
            )
        self._auto_update_yolo_imgsz(msg.width, msg.height)

    def rgb_callback(self, rgb_msg):
        try:
            self.latest_rgb = self.bridge.imgmsg_to_cv2(rgb_msg, 'bgr8')
            self.rgb_frame_count += 1
            if not self._rgb_ready_logged:
                self._rgb_ready_logged = True
                h, w = self.latest_rgb.shape[:2]
                self.get_logger().info(f'已接收 RGB 首帧: {w}x{h}')
            self.process_frame()
        except Exception as exc:
            self.get_logger().error(f'RGB回调处理失败: {exc}')

    def status_timer_callback(self):
        if self.rgb_frame_count == 0:
            self.get_logger().warn(f'尚未接收 RGB 图像，请检查话题: {self.rgb_topic}')
            return
        if not self.camera_info_received:
            self.get_logger().warn(
                f'已收到 RGB({self.rgb_frame_count}帧) 但未收到 camera_info，请检查: {self.camera_info_topic} '
                '以及 RealSense 是否正在发布内参。'
            )

    def _system_time_str_ms(self):
        """返回当前系统时间字符串，精确到毫秒。"""
        return datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

    def _init_csv_export(self):
        """初始化 CSV 导出文件。"""
        if not self.enable_csv_export:
            return

        try:
            out_path = self.csv_output_path.strip() if self.csv_output_path else ''
            if not out_path:
                out_path = '/home/hjj/ros2_D435_project/project_ws/exports/mono/detection_export.csv'

            # 每次启动生成独立 CSV，便于按测试会话追踪。
            if out_path.lower().endswith('.csv'):
                out_dir = os.path.dirname(out_path)
                base_name = os.path.splitext(os.path.basename(out_path))[0] or 'detection_export'
            else:
                out_dir = out_path
                base_name = 'detection_export'

            required_subdir = 'mono'
            norm_dir_name = os.path.basename(os.path.normpath(out_dir)) if out_dir else ''
            if norm_dir_name != required_subdir:
                out_dir = os.path.join(out_dir if out_dir else '.', required_subdir)

            if out_dir:
                os.makedirs(out_dir, exist_ok=True)

            time_str = datetime.now().strftime('%Y%m%d_%H%M%S')
            session_csv_path = os.path.join(out_dir, f'{base_name}_{time_str}.csv')

            self.csv_file = open(session_csv_path, 'w', newline='', encoding='utf-8-sig')
            self.csv_writer = csv.writer(self.csv_file)

            self.csv_writer.writerow([
                'system_time_ms',
                'event_type',
                'class_name',
                'confidence',
                'distance_mm',
                'cam_x_m',
                'cam_y_m',
                'cam_z_m',
                'yaw_deg',
                'pitch_deg',
                'screen_position',
                'message',
            ])
            self.csv_file.flush()
            self.csv_output_path = session_csv_path
            self.get_logger().info(f'CSV导出已启用(本次会话新文件): {session_csv_path}')
        except Exception as exc:
            self.csv_file = None
            self.csv_writer = None
            self.get_logger().error(f'初始化CSV导出失败: {exc}')

    def _append_csv_row(self, event_type, message, info=None, screen_position=''):
        """写入一条 CSV 记录。"""
        if self.csv_writer is None or self.csv_file is None:
            return

        try:
            class_name = ''
            confidence = ''
            distance_mm = ''
            cam_x = ''
            cam_y = ''
            cam_z = ''
            yaw_deg = ''
            pitch_deg = ''

            if info is not None:
                class_name = info.get('class_name', '')
                conf_val = info.get('confidence', '')
                confidence = f'{float(conf_val):.6f}' if conf_val != '' else ''
                depth_val = info.get('target_depth', '')
                distance_mm = f'{float(depth_val):.3f}' if depth_val != '' else ''

                x_val = info.get('cam_x', '')
                y_val = info.get('cam_y', '')
                z_val = info.get('cam_z', '')
                cam_x = f'{float(x_val):.6f}' if x_val != '' else ''
                cam_y = f'{float(y_val):.6f}' if y_val != '' else ''
                cam_z = f'{float(z_val):.6f}' if z_val != '' else ''

                yaw_val = info.get('yaw_deg', '')
                pitch_val = info.get('pitch_deg', '')
                yaw_deg = f'{float(yaw_val):.6f}' if yaw_val != '' else ''
                pitch_deg = f'{float(pitch_val):.6f}' if pitch_val != '' else ''

            self.csv_writer.writerow([
                self._system_time_str_ms(),
                event_type,
                class_name,
                confidence,
                distance_mm,
                cam_x,
                cam_y,
                cam_z,
                yaw_deg,
                pitch_deg,
                screen_position,
                message,
            ])
            self.csv_file.flush()
        except Exception as exc:
            self.get_logger().error(f'写入CSV失败: {exc}')

    def destroy_node(self):
        """关闭节点前释放 CSV 文件句柄。"""
        try:
            if self.csv_file is not None:
                self.csv_file.flush()
                self.csv_file.close()
                self.csv_file = None
                self.csv_writer = None
        except Exception as exc:
            self.get_logger().warn(f'关闭CSV文件失败: {exc}')
        return super().destroy_node()

    def process_frame(self):
        if self.latest_rgb is None:
            return

        detections = self.detect_objects(self.latest_rgb)
        measurement_info = self.measure_distance(detections)
        best_detection = self.select_stable_target(measurement_info)

        if self.target_classes and len(detections) == 0:
            now = time.time()
            if now - self.last_status_log_time >= self.status_log_interval_sec:
                target_names = ', '.join(self.target_classes)
                log_msg = f'未找到指定物品: {target_names} | 系统时间={self._system_time_str_ms()}'
                self.get_logger().info(log_msg)
                self._append_csv_row('target_not_found', log_msg)
                self.last_status_log_time = now
            self.last_target_found = False

        if best_detection is not None:
            tx = int(round(best_detection['center'].x))
            ty = int(round(best_detection['center'].y))
            tx = max(0, min(tx, self.latest_rgb.shape[1] - 1))
            ty = max(0, min(ty, self.latest_rgb.shape[0] - 1))
            self.center_track.append((tx, ty))

        output_image = self.draw_detections(self.latest_rgb, detections, measurement_info)

        image_msg = self.bridge.cv2_to_imgmsg(output_image, 'bgr8')
        image_msg.header.stamp = self.get_clock().now().to_msg()
        self.detection_publisher.publish(image_msg)

        info_msg = String()
        info_msg.data = self.format_detection_info(measurement_info)
        self.detection_info_publisher.publish(info_msg)

        if best_detection is not None:
            target_msg = PointStamped()
            target_msg.header.stamp = self.get_clock().now().to_msg()
            target_msg.header.frame_id = self.target_frame_id
            target_msg.point.x = best_detection['cam_x']
            target_msg.point.y = best_detection['cam_y']
            target_msg.point.z = best_detection['cam_z']
            self.target_point_publisher.publish(target_msg)

            tf_msg = TransformStamped()
            tf_msg.header.stamp = self.get_clock().now().to_msg()
            tf_msg.header.frame_id = self.target_frame_id
            tf_msg.child_frame_id = 'target_point'
            tf_msg.transform.translation.x = best_detection['cam_x']
            tf_msg.transform.translation.y = best_detection['cam_y']
            tf_msg.transform.translation.z = best_detection['cam_z']
            tf_msg.transform.rotation.x = 0.0
            tf_msg.transform.rotation.y = 0.0
            tf_msg.transform.rotation.z = 0.0
            tf_msg.transform.rotation.w = 1.0
            self.tf_broadcaster.sendTransform(tf_msg)

            self.last_target_found = True
            screen_position = self.get_screen_position(best_detection['center'].x, best_detection['center'].y)
            log_msg = (
                f"系统时间={self._system_time_str_ms()} | "
                f"找到指定物品: {best_detection['class_name']} | "
                f"D={best_detection['target_depth']:.0f}mm | "
                f"source={best_detection.get('diameter_source', 'bbox')} | "
                f"xyz=({best_detection['cam_x']:.3f}, {best_detection['cam_y']:.3f}, {best_detection['cam_z']:.3f})m | "
                f"yaw/pitch=({best_detection['yaw_deg']:.2f}, {best_detection['pitch_deg']:.2f})deg | "
                f"画面位置={screen_position}"
            )
            self.get_logger().info(log_msg)
            self._append_csv_row(
                'target_found_best',
                f"找到指定物品: {best_detection['class_name']}",
                info=best_detection,
                screen_position=screen_position,
            )

            for info in measurement_info:
                per_pos = self.get_screen_position(info['center'].x, info['center'].y)
                self._append_csv_row(
                    'detection_info',
                    f"检测结果: {info.get('class_name', '')}",
                    info=info,
                    screen_position=per_pos,
                )
        elif self.target_classes and len(detections) > 0:
            target_names = ', '.join(self.target_classes)
            warn_msg = f'已检测到指定物品({target_names})，但当前帧单目距离无效，无法输出D/xyz'
            self.get_logger().warn(warn_msg)
            self._append_csv_row('target_distance_invalid', warn_msg)

        self.update_fps()

    def get_screen_position(self, pixel_x: float, pixel_y: float):
        if pixel_x < self.cx and pixel_y < self.cy:
            return '左上'
        if pixel_x >= self.cx and pixel_y < self.cy:
            return '右上'
        if pixel_x < self.cx and pixel_y >= self.cy:
            return '左下'
        return '右下'

    def detect_objects(self, image):
        detections = []
        if self.detector is None:
            return detections

        img_h, img_w = image.shape[:2]
        image_area = max(1.0, float(img_h * img_w))
        try:
            results = self.detector(
                image,
                imgsz=max(320, self.yolo_infer_imgsz),
                conf=self.confidence_threshold,
                iou=self.nms_threshold,
                verbose=False,
            )
            for result in results:
                if result.boxes is None:
                    continue
                for box in result.boxes:
                    detection = {
                        'bbox': box.xyxy[0].cpu().numpy(),
                        'confidence': float(box.conf[0]),
                        'class_id': int(box.cls[0]),
                        'class_name': result.names[int(box.cls[0])],
                    }
                    x1, y1, x2, y2 = map(float, detection['bbox'])
                    box_w = max(0.0, x2 - x1)
                    box_h = max(0.0, y2 - y1)
                    box_area = box_w * box_h
                    if (box_area / image_area) < self.detector_min_box_area_ratio:
                        continue
                    if (box_area / image_area) > self.target_max_box_area_ratio:
                        continue
                    if box_h <= 1e-6:
                        continue
                    box_aspect = box_w / box_h
                    if box_aspect < self.target_min_box_aspect or box_aspect > self.target_max_box_aspect:
                        continue
                    if self.target_classes and detection['class_name'] not in self.target_classes:
                        continue
                    detections.append(detection)
        except Exception as exc:
            self.get_logger().error(f'YOLO 检测失败: {exc}')

        return detections

    def _bbox_iou(self, box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        if union <= 1e-9:
            return 0.0
        return float(inter / union)

    def select_stable_target(self, measurement_info):
        if not measurement_info:
            self.track_lost_frames += 1
            if self.track_lost_frames > max(0, self.target_track_hold_frames):
                self.last_tracked_target = None
            return None

        if self.last_tracked_target is None:
            best = max(measurement_info, key=lambda x: x['confidence'])
            self.last_tracked_target = {
                'center': (float(best['center'].x), float(best['center'].y)),
                'bbox': tuple(float(v) for v in best['bbox']),
                'class_name': best['class_name'],
            }
            self.track_lost_frames = 0
            return best

        last_cx, last_cy = self.last_tracked_target['center']
        last_bbox = self.last_tracked_target['bbox']
        img_diag = max(1.0, math.hypot(self.latest_rgb.shape[1], self.latest_rgb.shape[0]))

        scored = []
        for info in measurement_info:
            cx = float(info['center'].x)
            cy = float(info['center'].y)
            dist = math.hypot(cx - last_cx, cy - last_cy)
            iou = self._bbox_iou(tuple(float(v) for v in info['bbox']), last_bbox)
            norm_dist = dist / img_diag
            score = float(info['confidence']) + 0.40 * iou - 0.70 * norm_dist
            if dist > self.target_track_max_jump_px and iou < self.target_track_min_iou:
                score -= 0.35
            scored.append((score, info))

        best = max(scored, key=lambda x: x[0])[1]
        self.last_tracked_target = {
            'center': (float(best['center'].x), float(best['center'].y)),
            'bbox': tuple(float(v) for v in best['bbox']),
            'class_name': best['class_name'],
        }
        self.track_lost_frames = 0
        return best

    def _bbox_pixel_diameter(self, x1, y1, x2, y2):
        box_w = max(1.0, float(x2 - x1))
        box_h = max(1.0, float(y2 - y1))
        if self.diameter_pixel_mode == 'min':
            return min(box_w, box_h)
        if self.diameter_pixel_mode == 'max':
            return max(box_w, box_h)
        return 0.5 * (box_w + box_h)

    def _circle_refined_diameter(self, x1, y1, x2, y2):
        """在检测框内部用 Hough 圆提取更接近真实靶圆的像素直径。"""
        if self.latest_rgb is None:
            return None, None, None

        h, w = self.latest_rgb.shape[:2]
        xi1 = max(0, min(int(x1), w - 1))
        yi1 = max(0, min(int(y1), h - 1))
        xi2 = max(0, min(int(x2), w - 1))
        yi2 = max(0, min(int(y2), h - 1))
        if xi2 <= xi1 or yi2 <= yi1:
            return None, None, None

        roi = self.latest_rgb[yi1:yi2, xi1:xi2]
        if roi.size == 0:
            return None, None, None

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        roi_h, roi_w = gray.shape[:2]
        min_side = max(1, min(roi_w, roi_h))
        min_ratio = min(max(self.mono_circle_refine_min_radius_ratio, 0.05), 0.45)
        max_ratio = min(max(self.mono_circle_refine_max_radius_ratio, 0.2), 0.8)
        if max_ratio <= min_ratio:
            max_ratio = min(0.8, min_ratio + 0.2)

        min_r = max(2, int(round(min_side * min_ratio)))
        max_r = max(min_r + 1, int(round(min_side * max_ratio)))

        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(10.0, float(min_side) * 0.35),
            param1=max(10.0, self.mono_circle_refine_param1),
            param2=max(5.0, self.mono_circle_refine_param2),
            minRadius=min_r,
            maxRadius=max_r,
        )
        if circles is None:
            return None, None, None

        circles = np.round(circles[0, :]).astype(int)
        if circles.shape[0] == 0:
            return None, None, None

        roi_cx = 0.5 * (roi_w - 1)
        roi_cy = 0.5 * (roi_h - 1)
        best = min(circles, key=lambda c: (c[0] - roi_cx) ** 2 + (c[1] - roi_cy) ** 2)
        c_x, c_y, c_r = int(best[0]), int(best[1]), int(best[2])
        if c_r <= 1:
            return None, None, None

        diam_px = float(2 * c_r)
        center_u = float(xi1 + c_x)
        center_v = float(yi1 + c_y)
        return diam_px, center_u, center_v

    def _focal_for_diameter(self):
        if self.diameter_pixel_mode == 'min':
            return min(self.fx, self.fy)
        if self.diameter_pixel_mode == 'max':
            return max(self.fx, self.fy)
        return 0.5 * (self.fx + self.fy)

    def choose_pixel_diameter(self, class_name, bbox_diameter, refined_diameter, refined_u, refined_v):
        """带滞回的直径来源选择，避免 circle/bbox 帧间频繁切换。"""
        mode = self.mono_diameter_source_mode

        if mode == 'bbox':
            return float(bbox_diameter), None, None, 'bbox_fixed'

        state = self.diameter_state_by_class.get(class_name)
        if state is None:
            state = {
                'mode': 'bbox',
                'miss': 0,
                'last_circle_d': None,
                'last_circle_u': None,
                'last_circle_v': None,
            }
            self.diameter_state_by_class[class_name] = state

        ratio_min = min(self.mono_circle_bbox_ratio_min, self.mono_circle_bbox_ratio_max)
        ratio_max = max(self.mono_circle_bbox_ratio_min, self.mono_circle_bbox_ratio_max)

        circle_valid = False
        if refined_diameter is not None and refined_diameter > 1.0 and bbox_diameter > 1.0:
            rb = float(refined_diameter) / float(bbox_diameter)
            circle_valid = (rb >= ratio_min) and (rb <= ratio_max)

        if circle_valid:
            state['mode'] = 'circle'
            state['miss'] = 0
            state['last_circle_d'] = float(refined_diameter)
            state['last_circle_u'] = float(refined_u)
            state['last_circle_v'] = float(refined_v)
            return float(refined_diameter), float(refined_u), float(refined_v), 'circle'

        if mode == 'circle':
            if self.mono_diameter_source_lock and state['last_circle_d'] is not None:
                hold_frames = max(0, self.mono_circle_hold_frames)
                if state['miss'] < hold_frames:
                    state['miss'] += 1
                    return (
                        float(state['last_circle_d']),
                        float(state['last_circle_u']),
                        float(state['last_circle_v']),
                        'circle_hold',
                    )
            # circle 模式下若无可用圆，直接跳过本帧，避免回退 bbox 引入源切换
            return 0.0, None, None, 'circle_miss'

        # 圆不可用时，短时保留最近圆直径，防止 source 在 circle/bbox 间打架
        if self.mono_diameter_source_lock and state['mode'] == 'circle':
            hold_frames = max(0, self.mono_circle_hold_frames)
            if state['last_circle_d'] is not None and state['miss'] < hold_frames:
                state['miss'] += 1
                return (
                    float(state['last_circle_d']),
                    float(state['last_circle_u']),
                    float(state['last_circle_v']),
                    'circle_hold',
                )

        state['mode'] = 'bbox'
        state['miss'] = 0
        return float(bbox_diameter), None, None, 'bbox'

    def smooth_distance_mm(self, class_name, raw_distance_mm):
        # 先做短窗口中值，抑制单帧直径噪声
        window_len = max(1, int(self.mono_distance_median_window))
        win = self.distance_window_by_class.get(class_name)
        if win is None or win.maxlen != window_len:
            win = deque(maxlen=window_len)
            self.distance_window_by_class[class_name] = win
        win.append(float(raw_distance_mm))
        filtered_distance_mm = float(np.median(np.array(win, dtype=np.float64)))

        alpha = min(max(self.distance_temporal_alpha, 0.05), 1.0)
        if class_name not in self.distance_ema_by_class:
            self.distance_ema_by_class[class_name] = filtered_distance_mm
            return filtered_distance_mm

        last = self.distance_ema_by_class[class_name]
        outlier_mm = max(0.0, self.mono_distance_outlier_reject_mm)
        outlier_ratio = max(0.0, self.mono_distance_outlier_reject_ratio)
        gate = max(outlier_mm, abs(last) * outlier_ratio)
        if abs(filtered_distance_mm - last) > gate:
            # 离群值直接丢弃，保持上一帧，避免4-6米级跳变
            return last

        if abs(filtered_distance_mm - last) > self.distance_jump_reset_mm:
            self.distance_ema_by_class[class_name] = filtered_distance_mm
            return filtered_distance_mm

        smoothed = alpha * filtered_distance_mm + (1.0 - alpha) * last
        self.distance_ema_by_class[class_name] = smoothed
        return smoothed

    def smooth_xyz_coords(self, class_name, cam_x, cam_y, cam_z):
        alpha = min(max(self.distance_temporal_alpha, 0.05), 1.0)
        if class_name not in self.xyz_ema_by_class:
            self.xyz_ema_by_class[class_name] = (cam_x, cam_y, cam_z)
            return cam_x, cam_y, cam_z

        last_x, last_y, last_z = self.xyz_ema_by_class[class_name]
        delta = math.sqrt((cam_x - last_x) ** 2 + (cam_y - last_y) ** 2 + (cam_z - last_z) ** 2)
        if delta > self.distance_jump_reset_mm / 1000.0:
            self.xyz_ema_by_class[class_name] = (cam_x, cam_y, cam_z)
            return cam_x, cam_y, cam_z

        smooth_x = alpha * cam_x + (1.0 - alpha) * last_x
        smooth_y = alpha * cam_y + (1.0 - alpha) * last_y
        smooth_z = alpha * cam_z + (1.0 - alpha) * last_z
        self.xyz_ema_by_class[class_name] = (smooth_x, smooth_y, smooth_z)
        return smooth_x, smooth_y, smooth_z

    def pixel_to_camera_xyz(self, u: float, v: float, depth_m: float):
        if self.enable_pixel_undistort and self.camera_info_received:
            points = np.array([[[u, v]]], dtype=np.float64)
            undistorted = cv2.undistortPoints(points, self.camera_matrix, self.dist_coeffs, P=self.camera_matrix)
            u = float(undistorted[0, 0, 0])
            v = float(undistorted[0, 0, 1])

        x = (u - self.cx) / self.fx * depth_m
        y = (v - self.cy) / self.fy * depth_m
        z = depth_m
        return x, y, z

    def camera_xyz_to_yaw_pitch_deg(self, x: float, y: float, z: float):
        yaw_deg = math.degrees(math.atan2(x, z))
        pitch_deg = math.degrees(math.atan2(y, math.sqrt(x * x + z * z)))
        return yaw_deg, pitch_deg

    def measure_distance(self, detections):
        measurement_info = []
        if not detections:
            return measurement_info

        if not self.camera_info_received:
            self.get_logger().warn('尚未接收 camera_info，暂不能进行单目几何测距。')
            return measurement_info

        focal_px = max(1e-6, self._focal_for_diameter())
        real_diameter_mm = max(1e-6, self.target_real_diameter_mm)

        for detection in detections:
            x1, y1, x2, y2 = map(float, detection['bbox'])
            pixel_diameter = self._bbox_pixel_diameter(x1, y1, x2, y2)
            center_u = 0.5 * (x1 + x2)
            center_v = 0.5 * (y1 + y2)
            refined_d = None
            refined_u = None
            refined_v = None
            if self.mono_use_circle_refine and self.mono_diameter_source_mode in ('circle', 'auto'):
                refined_d, refined_u, refined_v = self._circle_refined_diameter(x1, y1, x2, y2)

            pixel_diameter, lock_u, lock_v, diameter_source = self.choose_pixel_diameter(
                detection['class_name'], pixel_diameter, refined_d, refined_u, refined_v
            )
            if lock_u is not None and lock_v is not None:
                center_u = lock_u
                center_v = lock_v
            if pixel_diameter <= 1.0:
                continue

            raw_distance_mm = (real_diameter_mm * focal_px) / pixel_diameter
            distance_mm = raw_distance_mm * self.mono_distance_scale + self.mono_distance_offset_mm
            distance_mm = max(self.mono_distance_min_mm, min(distance_mm, self.mono_distance_max_mm))
            distance_mm = self.smooth_distance_mm(detection['class_name'], distance_mm)
            distance_m = distance_mm / 1000.0

            cam_x, cam_y, cam_z = self.pixel_to_camera_xyz(center_u, center_v, distance_m)
            cam_x, cam_y, cam_z = self.smooth_xyz_coords(detection['class_name'], cam_x, cam_y, cam_z)
            yaw_deg, pitch_deg = self.camera_xyz_to_yaw_pitch_deg(cam_x, cam_y, cam_z)

            measurement_info.append(
                {
                    'class_name': detection['class_name'],
                    'confidence': detection['confidence'],
                    'bbox': np.array([x1, y1, x2, y2], dtype=np.float32),
                    'pixel_diameter': pixel_diameter,
                    'diameter_source': diameter_source,
                    'target_depth_raw': raw_distance_mm,
                    'target_depth': distance_mm,
                    'avg_depth': distance_mm,
                    'min_depth': distance_mm,
                    'max_depth': distance_mm,
                    'median_depth': distance_mm,
                    'pixel_count': int(max(1.0, pixel_diameter * pixel_diameter * math.pi * 0.25)),
                    'cam_x': cam_x,
                    'cam_y': cam_y,
                    'cam_z': cam_z,
                    'yaw_deg': yaw_deg,
                    'pitch_deg': pitch_deg,
                    'center': Point(x=center_u, y=center_v, z=distance_m),
                }
            )

        return measurement_info

    def draw_detections(self, image, detections, measurement_info):
        output = image.copy()

        if len(self.center_track) >= 2:
            points = list(self.center_track)
            n = len(points)
            for i in range(1, n):
                p1 = points[i - 1]
                p2 = points[i]
                alpha = i / float(max(1, n - 1))
                color = (0, int(120 + 135 * alpha), int(120 + 135 * alpha))
                thickness = 1 if alpha < 0.6 else 2
                cv2.line(output, p1, p2, color, thickness, cv2.LINE_AA)
            end_x, end_y = points[-1]
            cv2.circle(output, (end_x, end_y), 6, (0, 255, 255), 2)

        colors = [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 0),
            (255, 0, 255),
            (0, 255, 255),
        ]

        for i, detection in enumerate(detections):
            color = colors[i % len(colors)]
            x1, y1, x2, y2 = map(int, detection['bbox'])
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

            label = f"{detection['class_name']}: {detection['confidence']:.2f}"
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            text_h = text_size[1] + 4
            label_y = max(text_h + 5, y1 - 5)
            label_x = max(5, x1)

            cv2.rectangle(
                output,
                (label_x - 3, label_y - text_h - 2),
                (label_x + text_size[0] + 3, label_y + 2),
                (0, 0, 0),
                -1,
            )
            cv2.rectangle(
                output,
                (label_x - 3, label_y - text_h - 2),
                (label_x + text_size[0] + 3, label_y + 2),
                color,
                2,
            )
            cv2.putText(output, label, (label_x, label_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            if i < len(measurement_info):
                info = measurement_info[i]
                line1 = (
                    f"D:{info['target_depth']:.0f}mm "
                    f"diam_px:{info['pixel_diameter']:.1f}({info.get('diameter_source', 'bbox')}) "
                    f"xyz:({info['cam_x']:.3f},{info['cam_y']:.3f},{info['cam_z']:.3f})m"
                )
                line2 = f"yaw/pitch:({info['yaw_deg']:.2f},{info['pitch_deg']:.2f})deg"
                depth_y = min(output.shape[0] - 5, y2 + 20)
                cv2.putText(output, line1, (x1, depth_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                cv2.putText(
                    output,
                    line2,
                    (x1, min(output.shape[0] - 5, depth_y + 16)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                )

        return output

    def format_detection_info(self, measurement_info):
        info_str = '===== 检测结果(单目几何测距) ======'
        info_str += f'\n系统时间: {self._system_time_str_ms()}'
        info_str += f'\n检测到 {len(measurement_info)} 个物体\n'
        for i, info in enumerate(measurement_info):
            info_str += f'\n物体 {i + 1}:\n'
            info_str += f"  类别: {info['class_name']}\n"
            info_str += f"  置信度: {info['confidence']:.2%}\n"
            info_str += (
                f"  像素直径: {info['pixel_diameter']:.2f}px "
                f"(source={info.get('diameter_source', 'bbox')})\n"
            )
            info_str += f"  目标距离(单目): {info['target_depth']:.1f}mm\n"
            info_str += f"  中心位置: ({info['center'].x:.0f}, {info['center'].y:.0f}), 距离: {info['center'].z:.3f}m\n"
            info_str += (
                f"  {self.target_frame_id} XYZ: ({info['cam_x']:.4f}, {info['cam_y']:.4f}, {info['cam_z']:.4f}) m "
                '[X右/Y下/Z前]\n'
            )
            info_str += f"  偏航/俯仰: ({info['yaw_deg']:.2f}, {info['pitch_deg']:.2f}) deg  [右偏+/下俯+]"
        return info_str

    def update_fps(self):
        current_time = time.time()
        frame_time = current_time - self.last_time
        self.last_time = current_time
        if frame_time > 0:
            self.fps_queue.append(frame_time)


def main(args=None):
    os.environ.setdefault('RCL_LOG_LEVEL', 'INFO')
    rclpy.init(args=args)
    node = MonocularTargetDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
