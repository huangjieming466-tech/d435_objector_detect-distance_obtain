#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from geometry_msgs.msg import Point, PointStamped, TransformStamped
import tf2_ros
from cv_bridge import CvBridge
from message_filters import Subscriber as MFSubscriber, ApproximateTimeSynchronizer
import cv2
import numpy as np
from collections import deque
import time
import math
from datetime import datetime
import csv


class FusionStandaloneDetectorNode(Node):
    """
    物体检测节点
    订阅RGB图像和深度图像，进行物体检测和深度测量
    """
    
    def __init__(self):
        super().__init__('d435_detector_fusion_standalone_node')
        
        # 声明参数
        self.declare_parameter('rgb_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('model_type', 'yolo')
        self.declare_parameter('model_path', 'target+test.pt')
        self.declare_parameter('yolo_infer_imgsz', 1280)
        self.declare_parameter('yolo_infer_imgsz_auto', False)
        self.declare_parameter('yolo_infer_imgsz_ratio', 0.75)
        self.declare_parameter('yolo_infer_imgsz_min', 640)
        self.declare_parameter('yolo_infer_imgsz_max', 1280)
        self.declare_parameter('confidence_threshold', 0.4)  # 降低阈值以检测更多物体
        self.declare_parameter('nms_threshold', 0.45)
        self.declare_parameter('target_classes', ['target'])  # 只检测指定类别，空列表表示检测所有
        self.declare_parameter('detector_min_box_area_ratio', 0.0015)
        self.declare_parameter('target_max_box_area_ratio', 0.14)
        self.declare_parameter('target_min_box_aspect', 0.5)
        self.declare_parameter('target_max_box_aspect', 1.85)
        self.declare_parameter('target_min_depth_mm', 900.0)
        self.declare_parameter('target_track_max_jump_px', 140.0)
        self.declare_parameter('target_track_min_iou', 0.02)
        self.declare_parameter('target_track_hold_frames', 4)
        self.declare_parameter('depth_patch_radius', 2)
        self.declare_parameter('depth_min_mm', 50.0)
        self.declare_parameter('depth_max_mm', 20000.0)
        self.declare_parameter('depth_center_roi_ratio', 0.45)
        self.declare_parameter('depth_estimate_percentile', 50.0)
        self.declare_parameter('depth_linear_scale', 1.0214)
        self.declare_parameter('depth_linear_offset_mm', 34.1)
        self.declare_parameter('depth_bias_mm', 0.0)
        self.declare_parameter('depth_temporal_alpha', 0.35)
        self.declare_parameter('depth_jump_reset_mm', 250.0)
        self.declare_parameter('sync_tolerance_ms', 40.0)
        self.declare_parameter('sync_queue_size', 20)
        self.declare_parameter('trajectory_length', 45)
        self.declare_parameter('camera_info_topic', '/camera/camera/color/camera_info')
        self.declare_parameter('target_frame_id', 'camera_color_optical_frame')
        self.declare_parameter('enable_pixel_undistort', True)
        self.declare_parameter('target_real_diameter_mm', 200.0)
        self.declare_parameter('mono_diameter_pixel_mode', 'mean')
        self.declare_parameter('mono_distance_scale', 1.0)
        self.declare_parameter('mono_distance_offset_mm', 0.0)
        self.declare_parameter('mono_distance_min_mm', 210.0)
        self.declare_parameter('mono_distance_max_mm', 30000.0)
        self.declare_parameter('mono_distance_jump_reset_mm', 500.0)
        self.declare_parameter('fusion_near_mm', 4500.0)
        self.declare_parameter('fusion_far_mm', 7000.0)
        self.declare_parameter('fusion_depth_weight_min', 0.15)
        self.declare_parameter('fusion_depth_weight_max', 0.95)
        self.declare_parameter('fusion_weight_curve_gamma', 1.6)
        self.declare_parameter('enable_csv_export', True)
        self.declare_parameter('csv_output_path', '/home/hjj/ros2_D435_project/project_ws/exports/fusion/detection_export.csv')
        
        # 获取参数
        self.rgb_topic = self.get_parameter('rgb_topic').value
        self.depth_topic = self.get_parameter('depth_topic').value
        self.model_type = self.get_parameter('model_type').value
        self.model_path = self.get_parameter('model_path').value
        self.yolo_infer_imgsz = int(self.get_parameter('yolo_infer_imgsz').value)
        self.yolo_infer_imgsz_auto = bool(self.get_parameter('yolo_infer_imgsz_auto').value)
        self.yolo_infer_imgsz_ratio = float(self.get_parameter('yolo_infer_imgsz_ratio').value)
        self.yolo_infer_imgsz_min = int(self.get_parameter('yolo_infer_imgsz_min').value)
        self.yolo_infer_imgsz_max = int(self.get_parameter('yolo_infer_imgsz_max').value)
        self.confidence_threshold = self.get_parameter('confidence_threshold').value
        self.nms_threshold = self.get_parameter('nms_threshold').value
        self.target_classes = self.get_parameter('target_classes').value
        self.detector_min_box_area_ratio = float(
            self.get_parameter('detector_min_box_area_ratio').value
        )
        self.target_max_box_area_ratio = float(
            self.get_parameter('target_max_box_area_ratio').value
        )
        self.target_min_box_aspect = float(self.get_parameter('target_min_box_aspect').value)
        self.target_max_box_aspect = float(self.get_parameter('target_max_box_aspect').value)
        self.target_min_depth_mm = float(self.get_parameter('target_min_depth_mm').value)
        self.target_track_max_jump_px = float(self.get_parameter('target_track_max_jump_px').value)
        self.target_track_min_iou = float(self.get_parameter('target_track_min_iou').value)
        self.target_track_hold_frames = int(self.get_parameter('target_track_hold_frames').value)
        self.depth_patch_radius = int(self.get_parameter('depth_patch_radius').value)
        self.depth_min_mm = float(self.get_parameter('depth_min_mm').value)
        self.depth_max_mm = float(self.get_parameter('depth_max_mm').value)
        self.depth_center_roi_ratio = float(self.get_parameter('depth_center_roi_ratio').value)
        self.depth_estimate_percentile = float(self.get_parameter('depth_estimate_percentile').value)
        self.depth_linear_scale = float(self.get_parameter('depth_linear_scale').value)
        self.depth_linear_offset_mm = float(self.get_parameter('depth_linear_offset_mm').value)
        self.depth_bias_mm = float(self.get_parameter('depth_bias_mm').value)
        self.depth_temporal_alpha = float(self.get_parameter('depth_temporal_alpha').value)
        self.depth_jump_reset_mm = float(self.get_parameter('depth_jump_reset_mm').value)
        self.sync_tolerance_ms = float(self.get_parameter('sync_tolerance_ms').value)
        self.sync_queue_size = int(self.get_parameter('sync_queue_size').value)
        self.trajectory_length = int(self.get_parameter('trajectory_length').value)
        self.camera_info_topic = self.get_parameter('camera_info_topic').value
        self.target_frame_id = self.get_parameter('target_frame_id').value
        self.enable_pixel_undistort = bool(self.get_parameter('enable_pixel_undistort').value)
        self.target_real_diameter_mm = float(self.get_parameter('target_real_diameter_mm').value)
        self.mono_diameter_pixel_mode = str(self.get_parameter('mono_diameter_pixel_mode').value).lower().strip()
        self.mono_distance_scale = float(self.get_parameter('mono_distance_scale').value)
        self.mono_distance_offset_mm = float(self.get_parameter('mono_distance_offset_mm').value)
        self.mono_distance_min_mm = float(self.get_parameter('mono_distance_min_mm').value)
        self.mono_distance_max_mm = float(self.get_parameter('mono_distance_max_mm').value)
        self.mono_distance_jump_reset_mm = float(self.get_parameter('mono_distance_jump_reset_mm').value)
        self.fusion_near_mm = float(self.get_parameter('fusion_near_mm').value)
        self.fusion_far_mm = float(self.get_parameter('fusion_far_mm').value)
        self.fusion_depth_weight_min = float(self.get_parameter('fusion_depth_weight_min').value)
        self.fusion_depth_weight_max = float(self.get_parameter('fusion_depth_weight_max').value)
        self.fusion_weight_curve_gamma = float(self.get_parameter('fusion_weight_curve_gamma').value)
        self.enable_csv_export = bool(self.get_parameter('enable_csv_export').value)
        self.csv_output_path = str(self.get_parameter('csv_output_path').value)
        if self.mono_diameter_pixel_mode not in ('mean', 'min', 'max'):
            self.get_logger().warn('mono_diameter_pixel_mode 非法，回退为 mean')
            self.mono_diameter_pixel_mode = 'mean'
        self.get_logger().info(f'目标检测类别: {self.target_classes if self.target_classes else "全部"}')
        self.get_logger().info(
            f'深度估计配置: center_roi_ratio={self.depth_center_roi_ratio:.2f}, '
            f'percentile={self.depth_estimate_percentile:.1f}, '
            f'linear=(x{self.depth_linear_scale:.6f}+{self.depth_linear_offset_mm:.2f}mm), '
            f'bias={self.depth_bias_mm:.1f}mm'
        )
        self.get_logger().info(
            f'RGB-Depth 同步器: ApproximateTimeSynchronizer '
            f'(slop={self.sync_tolerance_ms:.1f}ms, queue={self.sync_queue_size})'
        )
        self.get_logger().info(f'轨迹保留帧数: {self.trajectory_length}')
        self.get_logger().info(f'检测模型: {self.model_path}')
        self.get_logger().info(
            f'YOLO推理分辨率(imgsz): {self.yolo_infer_imgsz} '
            f'(auto={self.yolo_infer_imgsz_auto}, ratio={self.yolo_infer_imgsz_ratio:.2f}, '
            f'范围=[{self.yolo_infer_imgsz_min},{self.yolo_infer_imgsz_max}])'
        )
        self.get_logger().info(f'目标点发布坐标系: {self.target_frame_id}')
        self.get_logger().info(
            f'目标稳态跟踪: min_box_ratio={self.detector_min_box_area_ratio:.5f}, '
            f'max_jump={self.target_track_max_jump_px:.1f}px, '
            f'min_iou={self.target_track_min_iou:.3f}, hold={self.target_track_hold_frames}帧'
        )
        self.get_logger().info(
            f'近处干扰抑制: min_depth={self.target_min_depth_mm:.0f}mm, '
            f'max_box_ratio={self.target_max_box_area_ratio:.3f}, '
            f'box_aspect=[{self.target_min_box_aspect:.2f}, {self.target_max_box_aspect:.2f}]'
        )

        # 相机内参（深度对齐到彩色后，使用 color/camera_info 做像素到三维坐标转换）
        self.fx = 615.0
        self.fy = 615.0
        self.cx = 320.0
        self.cy = 240.0
        self.camera_info_received = False
        self.camera_info_width = None
        self.camera_info_height = None
        self.camera_matrix = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64
        )
        self.dist_coeffs = np.zeros((5, 1), dtype=np.float64)
        self.distortion_model = 'unknown'
        self.get_logger().info(
            f'相机内参初始化为 D435 640x480 默认值: fx={self.fx:.2f} fy={self.fy:.2f} cx={self.cx:.2f} cy={self.cy:.2f}'
            f'\n  等待从 {self.camera_info_topic} 接收真实内参...')
        self.get_logger().info(
            f'像素去畸变开关: {self.enable_pixel_undistort}\n'
            f'  去畸变策略: aligned_depth_to_color 与 YOLO bbox 同处有畸变彩色坐标系，\n'
            f'  Z 深度直接用原始 bbox 坐标采样；去畸变仅在反投影计算 XY 前（pixel_to_camera_xyz）执行')
        
        # 创建订阅者
        self.rgb_sub_sync = MFSubscriber(self, Image, self.rgb_topic)
        self.depth_sub_sync = MFSubscriber(self, Image, self.depth_topic)
        self.rgb_depth_sync = ApproximateTimeSynchronizer(
            [self.rgb_sub_sync, self.depth_sub_sync],
            queue_size=max(2, self.sync_queue_size),
            slop=max(0.0, self.sync_tolerance_ms) / 1000.0,
            allow_headerless=False
        )
        self.rgb_depth_sync.registerCallback(self.synced_rgb_depth_callback)
        self.camera_info_subscription = self.create_subscription(
            CameraInfo,
            self.camera_info_topic,
            self.camera_info_callback,
            10
        )
        
        # 创建发布者
        self.detection_publisher = self.create_publisher(
            Image,
            '/detector/detection_image',
            10
        )
        self.detection_info_publisher = self.create_publisher(
            String,
            '/detector/detection_info',
            10
        )
        self.target_point_publisher = self.create_publisher(
            PointStamped,
            '/detector/target_point',
            10
        )
        
        # TF广播器，用于发布目标点的变换
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        
        # 创建OpenCV桥
        self.bridge = CvBridge()
        
        # 存储最新的图像数据
        self.latest_rgb = None
        self.latest_depth = None
        self.latest_rgb_stamp_sec = None
        self.latest_depth_stamp_sec = None
        
        # 初始化物体检测器
        print("正在加载 YOLO 模型...")
        try:
            self.detector = self.load_model()
            if self.detector is None:
                raise RuntimeError('模型未加载成功，请检查 model_path 和权重文件路径')
            print("✓ 物体检测模型加载成功")
            self.get_logger().info('物体检测模型加载成功')
            if self.detector is not None and self.target_classes:
                names = getattr(self.detector, 'names', {})
                if isinstance(names, dict):
                    model_classes = set(names.values())
                elif isinstance(names, (list, tuple)):
                    model_classes = set(names)
                else:
                    model_classes = set()
                missing = [c for c in self.target_classes if c not in model_classes]
                if missing:
                    self.get_logger().warn(
                        f'目标类别不在当前模型标签中: {missing}，可能无法被检测到。'
                        f'可用类别数量: {len(model_classes)}'
                    )
        except Exception as e:
            print(f"✗ 物体检测模型加载失败: {str(e)}")
            self.get_logger().error(f'物体检测模型加载失败: {str(e)}')
            self.detector = None
        
        # 记录FPS
        self.fps_queue = deque(maxlen=30)
        self.last_time = time.time()
        self.last_target_found = None
        self.last_status_log_time = 0.0
        self.status_log_interval_sec = 1.0
        self.depth_ema_by_class = {}
        self.xyz_ema_by_class = {}  # 存储 XYZ 坐标的 EMA 平滑值
        self.mono_ema_by_class = {}
        self.center_track = deque(maxlen=max(5, self.trajectory_length))
        self.last_tracked_target = None
        self.track_lost_frames = 0

        # CSV 导出（Excel 可直接打开）
        self.csv_file = None
        self.csv_writer = None
        self._init_csv_export()

        self.get_logger().info(
            '融合测距已启用: '
            f'near={self.fusion_near_mm:.0f}mm, far={self.fusion_far_mm:.0f}mm, '
            f'depth_weight=[{self.fusion_depth_weight_min:.2f},{self.fusion_depth_weight_max:.2f}], '
            f'gamma={self.fusion_weight_curve_gamma:.2f}'
        )
        self.get_logger().info(
            '单目参数: '
            f'D_real={self.target_real_diameter_mm:.1f}mm, '
            f'pixel_mode={self.mono_diameter_pixel_mode}, '
            f'mono_corr=(x{self.mono_distance_scale:.4f}+{self.mono_distance_offset_mm:.1f}mm)'
        )
        
        print("\n✓ 订阅话题:")
        print(f"  RGB: {self.rgb_topic}")
        print(f"  深度: {self.depth_topic}")
        print(f"  相机信息: {self.camera_info_topic}\n")
        
    def load_model(self):
        """加载物体检测模型"""
        if self.model_type == 'yolo':
            return self.load_yolo_model()
        else:
            self.get_logger().warn(f'不支持的模型类型: {self.model_type}')
            return None
    
    def load_yolo_model(self):
        """加载YOLOv8检测模型"""
        try:
            # 兼容 SPD 权重：某些自定义模型在反序列化时需要
            # ultralytics.nn.modules.block.space_to_depth 符号。
            self._ensure_spd_compat()
            from ultralytics import YOLO
            
            # 加载YOLO检测模型
            
            candidate_paths = []
            if os.path.isabs(self.model_path):
                candidate_paths.append(self.model_path)
            else:
                candidate_paths.append(self.model_path)
                candidate_paths.append(os.path.join(os.getcwd(), self.model_path))
                candidate_paths.append(os.path.join(os.path.dirname(__file__), self.model_path))
                candidate_paths.append(os.path.join(os.path.dirname(__file__), '..', self.model_path))
                candidate_paths.append(os.path.join('/home/hjj/ros2_D435_project/project_ws', self.model_path))

            resolved = next((p for p in candidate_paths if os.path.exists(p)), None)
            if resolved is None:
                self.get_logger().error(
                    f'未找到模型文件: {self.model_path} | 尝试路径: {candidate_paths}'
                )
                return None

            model = YOLO(resolved)
            self.get_logger().info(f'YOLO 检测模型加载成功: {resolved}')
            return model
        except ImportError:
            self.get_logger().error('ultralytics库未安装，请运行: pip install ultralytics')
            return None
        except Exception as e:
            err = str(e)
            if 'space_to_depth' in err:
                self.get_logger().error(
                    'YOLO模型与当前ultralytics版本不兼容（缺少 space_to_depth）。'
                    '请更换兼容权重（如 target_v8_p2.pt / target.pt），'
                    '或使用训练该模型时的原始代码与版本。'
                )
            self.get_logger().error(
                f'YOLO模型加载失败: {err} | model_path={self.model_path} | cwd={os.getcwd()}'
            )
            return None

    def _ensure_spd_compat(self):
        """为带 SPD 自定义层的权重注入兼容符号。"""
        try:
            import torch
            import torch.nn as nn
            import ultralytics.nn.modules.block as ublock

            if hasattr(ublock, 'space_to_depth'):
                return

            class space_to_depth(nn.Module):
                # 注意：类名保持小写，匹配旧权重里记录的符号名。
                def __init__(self, dimension=1):
                    super().__init__()
                    self.d = dimension

                def forward(self, x):
                    return torch.cat([
                        x[..., ::2, ::2],
                        x[..., 1::2, ::2],
                        x[..., ::2, 1::2],
                        x[..., 1::2, 1::2],
                    ], dim=self.d)

            ublock.space_to_depth = space_to_depth
            self.get_logger().info('已注入 SPD 兼容层: ultralytics.nn.modules.block.space_to_depth')
        except Exception as e:
            self.get_logger().warn(f'SPD兼容层注入失败，将按原流程加载: {e}')
    
    def synced_rgb_depth_callback(self, rgb_msg, depth_msg):
        """RGB与Depth同步回调（ApproximateTimeSynchronizer）"""
        try:
            self.latest_rgb = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
            self.latest_depth = self.bridge.imgmsg_to_cv2(depth_msg)
            self.latest_rgb_stamp_sec = self._stamp_to_sec(rgb_msg.header.stamp)
            self.latest_depth_stamp_sec = self._stamp_to_sec(depth_msg.header.stamp)
            dt_ms = abs(self.latest_rgb_stamp_sec - self.latest_depth_stamp_sec) * 1000.0
            self.get_logger().debug(f'同步帧到达: Δt={dt_ms:.1f}ms')
            self.process_frames()
        except Exception as e:
            self.get_logger().error(f'同步RGB/Depth处理错误: {str(e)}')

    def _stamp_to_sec(self, stamp):
        """将 ROS2 时间戳转换为秒（float）"""
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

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
                out_path = '/home/hjj/ros2_D435_project/project_ws/exports/fusion/detection_export.csv'

            # 每次启动生成独立 CSV，便于按测试会话追踪。
            if out_path.lower().endswith('.csv'):
                out_dir = os.path.dirname(out_path)
                base_name = os.path.splitext(os.path.basename(out_path))[0] or 'detection_export'
            else:
                out_dir = out_path
                base_name = 'detection_export'

            required_subdir = 'fusion'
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
                'rgb_stamp_sec',
                'depth_stamp_sec',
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
                f'{self.latest_rgb_stamp_sec:.6f}' if self.latest_rgb_stamp_sec is not None else '',
                f'{self.latest_depth_stamp_sec:.6f}' if self.latest_depth_stamp_sec is not None else '',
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

    def _auto_update_yolo_imgsz(self, width, height):
        """按相机分辨率自动联动 YOLO 推理分辨率。"""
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
                f'YOLO推理分辨率自动联动: {old} -> {self.yolo_infer_imgsz} '
                f'(camera={width}x{height})'
            )
    
    def camera_info_callback(self, msg: CameraInfo):
        """获取相机内参"""
        k_changed = (
            abs(float(msg.k[0]) - float(self.fx)) > 1e-6 or
            abs(float(msg.k[4]) - float(self.fy)) > 1e-6 or
            abs(float(msg.k[2]) - float(self.cx)) > 1e-6 or
            abs(float(msg.k[5]) - float(self.cy)) > 1e-6
        )
        size_changed = (
            self.camera_info_width != msg.width or
            self.camera_info_height != msg.height
        )
        should_update = (not self.camera_info_received) or k_changed or size_changed

        if should_update:
            old_w = self.camera_info_width
            old_h = self.camera_info_height
            self.fx = msg.k[0]
            self.fy = msg.k[4]
            self.cx = msg.k[2]
            self.cy = msg.k[5]
            self.camera_info_width = msg.width
            self.camera_info_height = msg.height
            self.camera_matrix = np.array(msg.k, dtype=np.float64).reshape(3, 3)
            if len(msg.d) > 0:
                self.dist_coeffs = np.array(msg.d, dtype=np.float64).reshape(-1, 1)
            else:
                self.dist_coeffs = np.zeros((5, 1), dtype=np.float64)
            self.distortion_model = msg.distortion_model if msg.distortion_model else 'unknown'
            self.camera_info_received = True
            update_reason = '首次接收'
            if old_w is not None and old_h is not None:
                if size_changed:
                    update_reason = f'分辨率变化 {old_w}x{old_h} -> {msg.width}x{msg.height}'
                elif k_changed:
                    update_reason = '内参变化'
            self.get_logger().info(
                f'✓ 相机内参已更新({update_reason}):\n'
                f'  fx={self.fx:.2f} (焦距)\n'
                f'  fy={self.fy:.2f}\n'
                f'  cx={self.cx:.2f} (主点X)\n'
                f'  cy={self.cy:.2f} (主点Y)\n'
                f'  分辨率: {msg.width}x{msg.height}\n'
                f'  畸变模型: {self.distortion_model}\n'
                f'  畸变系数数量: {len(msg.d)}')
            
            # 计算在max偏移处的实际距离
            max_pixel_offset_x = max(abs(msg.width/2 - 0), abs(msg.width/2 - msg.width))
            max_pixel_offset_y = max(abs(msg.height/2 - 0), abs(msg.height/2 - msg.height))
            self.get_logger().info(
                f'\n  在1米深度处的XY最大偏移:\n'
                f'    X: {max_pixel_offset_x / self.fx:.4f}m (像素偏移: {max_pixel_offset_x:.0f}px)\n'
                f'    Y: {max_pixel_offset_y / self.fy:.4f}m (像素偏移: {max_pixel_offset_y:.0f}px)')
            self._auto_update_yolo_imgsz(msg.width, msg.height)
        else:
            self.get_logger().debug('已接收过 camera_info，忽略后续更新')

    def process_frames(self):
        """处理图像帧"""
        if self.latest_rgb is None or self.latest_depth is None:
            return
        
        try:
            # 执行物体检测
            detections = self.detect_objects(self.latest_rgb)

            # 测量深度
            detection_info = self.measure_depth(detections)

            best_detection = self.select_stable_target(detection_info)
            if best_detection is not None:
                track_x = int(round(best_detection['center'].x))
                track_y = int(round(best_detection['center'].y))
                track_x = max(0, min(track_x, self.latest_rgb.shape[1] - 1))
                track_y = max(0, min(track_y, self.latest_rgb.shape[0] - 1))
                self.center_track.append((track_x, track_y))

            # 未检测到指定物品时，仅在状态变化时输出一次
            if self.target_classes and len(detections) == 0:
                now = time.time()
                if now - self.last_status_log_time >= self.status_log_interval_sec:
                    target_names = ', '.join(self.target_classes)
                    log_msg = f'未找到指定物品: {target_names} | 系统时间={self._system_time_str_ms()}'
                    self.get_logger().info(log_msg)
                    self._append_csv_row('target_not_found', log_msg)
                    self.last_status_log_time = now
                self.last_target_found = False
            
            # 绘制检测结果
            output_image = self.draw_detections(self.latest_rgb, detections, detection_info)
            
            # 发布结果
            detection_msg = self.bridge.cv2_to_imgmsg(output_image, "bgr8")
            detection_msg.header.stamp = self.get_clock().now().to_msg()
            self.detection_publisher.publish(detection_msg)
            
            # 发布检测信息
            info_msg = String()
            info_msg.data = self.format_detection_info(detection_info)
            self.detection_info_publisher.publish(info_msg)
            
            # 发布目标点（最高置信度的检测）
            if best_detection is not None:
                self.last_target_found = True
                screen_position = self.get_screen_position(
                    best_detection['center'].x,
                    best_detection['center'].y
                )

                log_msg = (
                    f"系统时间={self._system_time_str_ms()} | "
                    f"找到指定物品: {best_detection['class_name']} | "
                    f"D={best_detection['target_depth']:.0f}mm | "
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

                for info in detection_info:
                    per_pos = self.get_screen_position(info['center'].x, info['center'].y)
                    self._append_csv_row(
                        'detection_info',
                        f"检测结果: {info.get('class_name', '')}",
                        info=info,
                        screen_position=per_pos,
                    )

                target_msg = PointStamped()
                target_msg.header.stamp = self.get_clock().now().to_msg()
                target_msg.header.frame_id = self.target_frame_id
                target_msg.point.x = best_detection['cam_x']
                target_msg.point.y = best_detection['cam_y']
                target_msg.point.z = best_detection['cam_z']
                self.target_point_publisher.publish(target_msg)
                
                # 同时广播TF（从目标点所属光学坐标系到target_point）
                tf_msg = TransformStamped()
                tf_msg.header.stamp = self.get_clock().now().to_msg()
                tf_msg.header.frame_id = self.target_frame_id
                tf_msg.child_frame_id = 'target_point'
                tf_msg.transform.translation.x = best_detection['cam_x']
                tf_msg.transform.translation.y = best_detection['cam_y']
                tf_msg.transform.translation.z = best_detection['cam_z']
                # 无旋转（四元数恒等元素：w=1, x=y=z=0）
                tf_msg.transform.rotation.x = 0.0
                tf_msg.transform.rotation.y = 0.0
                tf_msg.transform.rotation.z = 0.0
                tf_msg.transform.rotation.w = 1.0
                self.tf_broadcaster.sendTransform(tf_msg)
            elif self.target_classes and len(detections) > 0:
                # 检测到了目标，但深度无效（例如 ROI 内无有效深度）
                target_names = ', '.join(self.target_classes)
                warn_msg = f'已检测到指定物品({target_names})，但当前帧深度无效，无法输出D/xyz'
                self.get_logger().warn(warn_msg)
                self._append_csv_row('target_depth_invalid', warn_msg)
            
            # 计算并显示FPS
            self.update_fps()
            
        except Exception as e:
            self.get_logger().error(f'处理帧时出错: {str(e)}')
    
    def detect_objects(self, image):
        """检测图像中的物体"""
        detections = []
        
        if self.detector is None:
            # 如果没有加载模型，返回空结果
            self.get_logger().warn('检测器未加载')
            return detections
        
        try:
            # 执行YOLO检测
            img_h, img_w = image.shape[:2]
            image_area = max(1.0, float(img_h * img_w))
            results = self.detector(
                image,
                imgsz=max(320, self.yolo_infer_imgsz),
                conf=self.confidence_threshold,
                iou=self.nms_threshold,
                verbose=False
            )
            
            for result in results:
                # 获取检测框
                if result.boxes is not None:
                    for idx, box in enumerate(result.boxes):
                            detection = {
                                'bbox': box.xyxy[0].cpu().numpy(),
                                'confidence': float(box.conf[0]),
                                'class_id': int(box.cls[0]),
                                'class_name': result.names[int(box.cls[0])]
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
                            # 过滤类别：如果设置了 target_classes，只保留指定类别
                            if self.target_classes and detection['class_name'] not in self.target_classes:
                                continue
                            detections.append(detection)
                        
        except Exception as e:
            self.get_logger().error(f'物体检测失败: {str(e)}')
        
        return detections

    def _bbox_iou(self, box_a, box_b):
        """计算两个 bbox 的 IoU。"""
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

    def select_stable_target(self, detection_info):
        """按时序连续性选择目标，降低杂物抢占导致的跳变。"""
        if not detection_info:
            self.track_lost_frames += 1
            if self.track_lost_frames > max(0, self.target_track_hold_frames):
                self.last_tracked_target = None
            return None

        # 优先过滤近处干扰（无候选时自动回退到原集合，避免完全丢目标）
        candidate_infos = detection_info
        if self.target_min_depth_mm > 0.0:
            far_infos = [
                info for info in detection_info
                if float(info.get('target_depth', 0.0)) >= self.target_min_depth_mm
            ]
            if far_infos:
                candidate_infos = far_infos

        max_ratio = min(max(self.target_max_box_area_ratio, 0.0), 1.0)
        if 0.0 < max_ratio < 1.0 and self.latest_rgb is not None:
            img_h, img_w = self.latest_rgb.shape[:2]
            img_area = max(1.0, float(img_h * img_w))
            size_ok_infos = []
            for info in candidate_infos:
                bx1, by1, bx2, by2 = [float(v) for v in info['bbox']]
                area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
                if (area / img_area) <= max_ratio:
                    size_ok_infos.append(info)
            if size_ok_infos:
                candidate_infos = size_ok_infos

        # 首帧：按置信度选
        if self.last_tracked_target is None:
            best = max(candidate_infos, key=lambda x: x['confidence'])
            self.last_tracked_target = {
                'center': (float(best['center'].x), float(best['center'].y)),
                'bbox': tuple(float(v) for v in best['bbox']),
                'class_name': best['class_name']
            }
            self.track_lost_frames = 0
            return best

        last_cx, last_cy = self.last_tracked_target['center']
        last_bbox = self.last_tracked_target['bbox']
        img_diag = math.hypot(self.latest_rgb.shape[1], self.latest_rgb.shape[0])
        img_diag = max(1.0, img_diag)

        scored = []
        for info in candidate_infos:
            cx = float(info['center'].x)
            cy = float(info['center'].y)
            dist = math.hypot(cx - last_cx, cy - last_cy)
            iou = self._bbox_iou(tuple(float(v) for v in info['bbox']), last_bbox)
            norm_dist = dist / img_diag

            # 评分：高置信、与上帧重叠大、中心位移小
            score = float(info['confidence']) + 0.40 * iou - 0.70 * norm_dist
            if dist > self.target_track_max_jump_px and iou < self.target_track_min_iou:
                score -= 0.35
            scored.append((score, info))

        best = max(scored, key=lambda x: x[0])[1]
        self.last_tracked_target = {
            'center': (float(best['center'].x), float(best['center'].y)),
            'bbox': tuple(float(v) for v in best['bbox']),
            'class_name': best['class_name']
        }
        self.track_lost_frames = 0
        return best

    def pixel_to_camera_xyz(self, u: float, v: float, depth_m: float):
        """将像素坐标（有畸变彩色坐标系）+ 深度反投影到相机光学坐标系 XYZ（单位：米）。
        光学坐标系约定（标准 OpenCV/RealSense）：X右、Y下、Z前。
        aligned_depth_to_color 与 YOLO bbox 同处有畸变彩色坐标系，Z 采样不需要提前去畸变。
        此处在反投影前对 rep_u/rep_v 做去畸变，仅影响 XY 的准确性。
        """
        if self.enable_pixel_undistort and self.camera_info_received:
            points = np.array([[[u, v]]], dtype=np.float64)
            undistorted = cv2.undistortPoints(
                points,
                self.camera_matrix,
                self.dist_coeffs,
                P=self.camera_matrix
            )
            u_ud = float(undistorted[0, 0, 0])
            v_ud = float(undistorted[0, 0, 1])
            self.get_logger().debug(
                f'反投影去畸变: ({u:.1f},{v:.1f})->({u_ud:.1f},{v_ud:.1f}) '
                f'偏移={math.sqrt((u_ud-u)**2+(v_ud-v)**2):.2f}px'
            )
            u, v = u_ud, v_ud

        x = (u - self.cx) / self.fx * depth_m
        y = (v - self.cy) / self.fy * depth_m
        z = depth_m
        return x, y, z

    def camera_xyz_to_yaw_pitch_deg(self, x: float, y: float, z: float):
        """由相机光学坐标系XYZ计算偏航角/俯仰角（单位：度）。
        yaw: 右偏为正；pitch: 按光学坐标轴定义，Y向下为正（所以上仰为负、下俯为正）。
        """
        yaw_deg = math.degrees(math.atan2(x, z))
        pitch_deg = math.degrees(math.atan2(y, math.sqrt(x * x + z * z)))
        return yaw_deg, pitch_deg
    
    def get_screen_position(self, pixel_x: float, pixel_y: float):
        """根据像素位置判断目标在画面中的四象限位置"""
        if pixel_x < self.cx and pixel_y < self.cy:
            return '左上'
        if pixel_x >= self.cx and pixel_y < self.cy:
            return '右上'
        if pixel_x < self.cx and pixel_y >= self.cy:
            return '左下'
        return '右下'

    def sample_depth_patch(self, center_x, center_y):
        """采样中心点附近patch的中位数深度（单位：mm）"""
        if self.latest_depth is None:
            return None

        h, w = self.latest_depth.shape
        if center_x < 0 or center_x >= w or center_y < 0 or center_y >= h:
            return None

        radius = max(0, self.depth_patch_radius)
        x1 = max(0, center_x - radius)
        x2 = min(w, center_x + radius + 1)
        y1 = max(0, center_y - radius)
        y2 = min(h, center_y + radius + 1)

        patch = self.latest_depth[y1:y2, x1:x2]
        if patch.size == 0:
            return None

        valid_depths = patch[np.isfinite(patch)]
        valid_depths = valid_depths[
            (valid_depths >= self.depth_min_mm) &
            (valid_depths <= self.depth_max_mm)
        ]
        if len(valid_depths) == 0:
            return None

        return float(np.median(valid_depths))

    def robust_depth_from_bbox(self, x1, y1, x2, y2, center_x, center_y):
        """使用同一统计集合计算深度与代表像素，提升XY/Z一致性。"""
        if self.latest_depth is None:
            return None, np.array([], dtype=np.float32), None, None

        depth_roi = self.latest_depth[y1:y2, x1:x2]
        if depth_roi.size == 0:
            return None, np.array([], dtype=np.float32), None, None

        valid_mask = np.isfinite(depth_roi)
        valid_mask &= (depth_roi >= self.depth_min_mm)
        valid_mask &= (depth_roi <= self.depth_max_mm)

        valid_depths = depth_roi[valid_mask]
        if len(valid_depths) == 0:
            return None, valid_depths, None, None

        full_ys, full_xs = np.where(valid_mask)
        full_u = (full_xs + x1).astype(np.float64)
        full_v = (full_ys + y1).astype(np.float64)
        full_d = valid_depths.astype(np.float64)

        roi_h, roi_w = depth_roi.shape
        ratio = min(max(self.depth_center_roi_ratio, 0.2), 1.0)
        center_w = max(3, int(roi_w * ratio))
        center_h = max(3, int(roi_h * ratio))
        cx_local = int(center_x - x1)
        cy_local = int(center_y - y1)
        cx1 = max(0, cx_local - center_w // 2)
        cx2 = min(roi_w, cx1 + center_w)
        cy1 = max(0, cy_local - center_h // 2)
        cy2 = min(roi_h, cy1 + center_h)

        center_roi = depth_roi[cy1:cy2, cx1:cx2]
        center_valid_mask = np.isfinite(center_roi)
        center_valid_mask &= (center_roi >= self.depth_min_mm)
        center_valid_mask &= (center_roi <= self.depth_max_mm)

        center_d = center_roi[center_valid_mask].astype(np.float64)
        if len(center_d) >= 9:
            center_ys, center_xs = np.where(center_valid_mask)
            pool_u = (center_xs + x1 + cx1).astype(np.float64)
            pool_v = (center_ys + y1 + cy1).astype(np.float64)
            depth_pool = center_d
        else:
            pool_u = full_u
            pool_v = full_v
            depth_pool = full_d

        q1 = float(np.percentile(depth_pool, 25))
        q3 = float(np.percentile(depth_pool, 75))
        iqr = q3 - q1
        if iqr > 0.0:
            low = q1 - 1.5 * iqr
            high = q3 + 1.5 * iqr
            keep = (depth_pool >= low) & (depth_pool <= high)
            filtered = depth_pool[keep]
            if len(filtered) >= 5:
                depth_pool = filtered
                pool_u = pool_u[keep]
                pool_v = pool_v[keep]

        percentile = min(max(self.depth_estimate_percentile, 5.0), 95.0)
        depth_est = float(np.percentile(depth_pool, percentile))
        rep_u = float(np.median(pool_u)) if len(pool_u) > 0 else float(center_x)
        rep_v = float(np.median(pool_v)) if len(pool_v) > 0 else float(center_y)
        return depth_est, valid_depths, rep_u, rep_v

    def smooth_depth_mm(self, class_name, raw_depth_mm):
        """按类别做深度EMA平滑，降低单帧抖动误差"""
        if raw_depth_mm is None:
            return None

        alpha = min(max(self.depth_temporal_alpha, 0.05), 1.0)
        if class_name not in self.depth_ema_by_class:
            self.depth_ema_by_class[class_name] = raw_depth_mm
            return raw_depth_mm

        last = self.depth_ema_by_class[class_name]
        if abs(raw_depth_mm - last) > self.depth_jump_reset_mm:
            self.depth_ema_by_class[class_name] = raw_depth_mm
            return raw_depth_mm

        smoothed = alpha * raw_depth_mm + (1.0 - alpha) * last
        self.depth_ema_by_class[class_name] = smoothed
        return smoothed

    def smooth_xyz_coords(self, class_name, cam_x, cam_y, cam_z):
        """按类别做XYZ坐标EMA平滑，降低单帧抖动误差"""
        if cam_x is None or cam_y is None or cam_z is None:
            return cam_x, cam_y, cam_z

        alpha = min(max(self.depth_temporal_alpha, 0.05), 1.0)
        if class_name not in self.xyz_ema_by_class:
            self.xyz_ema_by_class[class_name] = (cam_x, cam_y, cam_z)
            return cam_x, cam_y, cam_z

        last_x, last_y, last_z = self.xyz_ema_by_class[class_name]
        # 跳跃检测：距离变化过大则重置
        delta = math.sqrt((cam_x - last_x)**2 + (cam_y - last_y)**2 + (cam_z - last_z)**2)
        if delta > self.depth_jump_reset_mm / 1000.0:  # 转换为米
            self.xyz_ema_by_class[class_name] = (cam_x, cam_y, cam_z)
            return cam_x, cam_y, cam_z

        smooth_x = alpha * cam_x + (1.0 - alpha) * last_x
        smooth_y = alpha * cam_y + (1.0 - alpha) * last_y
        smooth_z = alpha * cam_z + (1.0 - alpha) * last_z
        self.xyz_ema_by_class[class_name] = (smooth_x, smooth_y, smooth_z)
        return smooth_x, smooth_y, smooth_z

    def _bbox_pixel_diameter(self, x1, y1, x2, y2):
        box_w = max(1.0, float(x2 - x1))
        box_h = max(1.0, float(y2 - y1))
        if self.mono_diameter_pixel_mode == 'min':
            return min(box_w, box_h)
        if self.mono_diameter_pixel_mode == 'max':
            return max(box_w, box_h)
        return 0.5 * (box_w + box_h)

    def _focal_for_mono(self):
        if self.mono_diameter_pixel_mode == 'min':
            return min(float(self.fx), float(self.fy))
        if self.mono_diameter_pixel_mode == 'max':
            return max(float(self.fx), float(self.fy))
        return 0.5 * (float(self.fx) + float(self.fy))

    def _smooth_mono_distance_mm(self, class_name, raw_mm):
        alpha = min(max(self.depth_temporal_alpha, 0.05), 1.0)
        if class_name not in self.mono_ema_by_class:
            self.mono_ema_by_class[class_name] = raw_mm
            return raw_mm

        last = self.mono_ema_by_class[class_name]
        if abs(raw_mm - last) > self.mono_distance_jump_reset_mm:
            self.mono_ema_by_class[class_name] = raw_mm
            return raw_mm

        smoothed = alpha * raw_mm + (1.0 - alpha) * last
        self.mono_ema_by_class[class_name] = smoothed
        return smoothed

    def _depth_weight_from_distance(self, distance_mm):
        near_mm = min(self.fusion_near_mm, self.fusion_far_mm)
        far_mm = max(self.fusion_near_mm, self.fusion_far_mm)
        w_min = min(self.fusion_depth_weight_min, self.fusion_depth_weight_max)
        w_max = max(self.fusion_depth_weight_min, self.fusion_depth_weight_max)

        if far_mm - near_mm < 1e-6:
            return w_max

        t = (float(distance_mm) - near_mm) / (far_mm - near_mm)
        t = max(0.0, min(1.0, t))
        gamma = max(0.2, float(self.fusion_weight_curve_gamma))
        t = math.pow(t, gamma)
        return w_max - (w_max - w_min) * t
    
    def measure_depth(self, detections):
        """融合测距：depth + mono。"""
        depth_info = []
        if len(detections) == 0:
            return depth_info

        if self.latest_depth is None:
            self.get_logger().warn('深度图像未收到')
            return depth_info

        focal_px = max(1e-6, self._focal_for_mono())
        real_diameter_mm = max(1e-6, self.target_real_diameter_mm)

        for idx, detection in enumerate(detections):
            try:
                bbox = detection['bbox']
                x1, y1, x2, y2 = map(int, bbox)

                h, w = self.latest_depth.shape
                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                x2 = max(0, min(x2, w - 1))
                y2 = max(0, min(y2, h - 1))

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                depth_raw_mm = None
                depth_mm = None
                valid_depths = np.array([], dtype=np.float32)
                rep_u = float(center_x)
                rep_v = float(center_y)

                d_raw, valid_depths, ru, rv = self.robust_depth_from_bbox(
                    x1, y1, x2, y2, center_x, center_y
                )
                if d_raw is None:
                    d_raw = self.sample_depth_patch(center_x, center_y)
                    ru, rv = float(center_x), float(center_y)

                if d_raw is not None:
                    depth_raw_mm = float(d_raw)
                    rep_u = float(ru)
                    rep_v = float(rv)
                    depth_mm = self.smooth_depth_mm(detection['class_name'], depth_raw_mm)
                    depth_mm = (
                        depth_mm * self.depth_linear_scale +
                        self.depth_linear_offset_mm +
                        self.depth_bias_mm
                    )
                    depth_mm = max(self.depth_min_mm, min(depth_mm, self.depth_max_mm))

                mono_raw_mm = None
                mono_mm = None
                pixel_diameter = self._bbox_pixel_diameter(x1, y1, x2, y2)
                if pixel_diameter > 1.0:
                    mono_raw_mm = (real_diameter_mm * focal_px) / pixel_diameter
                    mono_mm = mono_raw_mm * self.mono_distance_scale + self.mono_distance_offset_mm
                    mono_mm = max(self.mono_distance_min_mm, min(mono_mm, self.mono_distance_max_mm))
                    mono_mm = self._smooth_mono_distance_mm(detection['class_name'], mono_mm)

                if depth_mm is not None and mono_mm is not None:
                    w_depth = self._depth_weight_from_distance(depth_mm)
                    fused_mm = w_depth * depth_mm + (1.0 - w_depth) * mono_mm
                    dist_source = f'fusion(wd={w_depth:.2f})'
                elif depth_mm is not None:
                    fused_mm = depth_mm
                    w_depth = 1.0
                    dist_source = 'depth_only'
                elif mono_mm is not None:
                    fused_mm = mono_mm
                    w_depth = 0.0
                    dist_source = 'mono_only'
                else:
                    self.get_logger().warn(f'物体 {idx + 1} ({detection["class_name"]}) 无法获得有效距离')
                    continue

                fused_mm = max(self.depth_min_mm, min(fused_mm, self.depth_max_mm))
                depth_m = fused_mm / 1000.0

                cam_x, cam_y, cam_z = self.pixel_to_camera_xyz(rep_u, rep_v, depth_m)
                cam_x, cam_y, cam_z = self.smooth_xyz_coords(detection['class_name'], cam_x, cam_y, cam_z)
                yaw_deg, pitch_deg = self.camera_xyz_to_yaw_pitch_deg(cam_x, cam_y, cam_z)

                if len(valid_depths) > 0:
                    avg_depth = float(np.mean(valid_depths))
                    min_depth = float(np.min(valid_depths))
                    max_depth = float(np.max(valid_depths))
                    median_depth = float(np.median(valid_depths))
                    pixel_count = len(valid_depths)
                else:
                    avg_depth = fused_mm
                    min_depth = fused_mm
                    max_depth = fused_mm
                    median_depth = fused_mm
                    pixel_count = 1

                depth_info.append(
                    {
                        'class_name': detection['class_name'],
                        'confidence': detection['confidence'],
                        'bbox': np.array([x1, y1, x2, y2], dtype=np.float32),
                        'target_depth_raw': depth_raw_mm if depth_raw_mm is not None else mono_raw_mm,
                        'target_depth': fused_mm,
                        'avg_depth': avg_depth,
                        'min_depth': min_depth,
                        'max_depth': max_depth,
                        'median_depth': median_depth,
                        'pixel_count': pixel_count,
                        'cam_x': cam_x,
                        'cam_y': cam_y,
                        'cam_z': cam_z,
                        'yaw_deg': yaw_deg,
                        'pitch_deg': pitch_deg,
                        'center': Point(x=rep_u, y=rep_v, z=depth_m),
                        'depth_est_mm': depth_mm,
                        'mono_est_mm': mono_mm,
                        'fusion_depth_weight': w_depth,
                        'distance_source': dist_source,
                    }
                )
            except Exception as exc:
                self.get_logger().error(f'物体 {idx + 1} 融合测距失败: {exc}')

        return depth_info
    
    def draw_detections(self, image, detections, depth_info):
        """在图像上绘制检测结果"""
        output = image.copy()

        # 绘制采样点轨迹（由旧到新，亮度逐渐增强）
        if len(self.center_track) >= 2:
            points = list(self.center_track)
            n = len(points)
            for i in range(1, n):
                p1 = points[i - 1]
                p2 = points[i]
                alpha = i / float(n - 1)
                color = (0, int(120 + 135 * alpha), int(120 + 135 * alpha))
                thickness = 1 if alpha < 0.6 else 2
                cv2.line(output, p1, p2, color, thickness, cv2.LINE_AA)

            # 轨迹末端高亮
            end_x, end_y = points[-1]
            cv2.circle(output, (end_x, end_y), 6, (0, 255, 255), 2)
        
        # 定义颜色列表（用于不同的物体）
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255),
            (128, 0, 0), (0, 128, 0), (0, 0, 128),
            (128, 128, 0), (128, 0, 128), (0, 128, 128)
        ]
        
        for i, detection in enumerate(detections):
            try:
                color = colors[i % len(colors)]
                bbox = detection['bbox']
                x1, y1, x2, y2 = map(int, bbox)
                
                # 绘制边界框
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
                
                # 从detection直接获取类名和置信度（确保总是显示）
                class_name = detection['class_name']
                confidence = detection['confidence']
                
                # 构建标签文本
                label = f"{class_name}: {confidence:.2f}"
                
                # 获取文本大小
                text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                text_h = text_size[1] + 4
                
                # 标签位置：框上方，确保在图像范围内
                label_y = max(text_h + 5, y1 - 5)
                label_x = max(5, x1)
                
                # 绘制标签背景（黑色底）
                cv2.rectangle(output, 
                             (label_x - 3, label_y - text_h - 2), 
                             (label_x + text_size[0] + 3, label_y + 2), 
                             (0, 0, 0), -1)
                # 绘制彩色边框
                cv2.rectangle(output, 
                             (label_x - 3, label_y - text_h - 2), 
                             (label_x + text_size[0] + 3, label_y + 2), 
                             color, 2)
                
                # 绘制标签文本（白色）
                cv2.putText(
                    output,
                    label,
                    (label_x, label_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1
                )
                
                # 如果有对应的深度信息，绘制深度和XYZ
                if i < len(depth_info):
                    info = depth_info[i]
                    sample_x = int(round(info['center'].x))
                    sample_y = int(round(info['center'].y))
                    sample_x = max(0, min(sample_x, output.shape[1] - 1))
                    sample_y = max(0, min(sample_y, output.shape[0] - 1))

                    # 标记用于深度/XYZ计算的采样像素点（十字 + 圆）
                    cv2.drawMarker(
                        output,
                        (sample_x, sample_y),
                        (0, 255, 255),
                        markerType=cv2.MARKER_CROSS,
                        markerSize=12,
                        thickness=2,
                        line_type=cv2.LINE_AA
                    )
                    cv2.circle(output, (sample_x, sample_y), 4, (0, 255, 255), 1)

                    line1 = f"D:{info['target_depth']:.0f}mm  xyz:({info['cam_x']:.3f},{info['cam_y']:.3f},{info['cam_z']:.3f})m"
                    line2 = f"yaw/pitch:({info['yaw_deg']:.2f},{info['pitch_deg']:.2f})deg"

                    depth_y = min(output.shape[0] - 5, y2 + 20)
                    cv2.putText(
                        output,
                        line1,
                        (x1, depth_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1
                    )
                    cv2.putText(
                        output,
                        line2,
                        (x1, min(output.shape[0] - 5, depth_y + 16)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1
                    )
                    
            except Exception as e:
                self.get_logger().error(f'绘制检测结果失败: {str(e)}')
        
        return output
    
    def format_detection_info(self, detection_info):
        """格式化检测信息为字符串"""
        info_str = '===== 检测结果(融合测距) ======'
        info_str += f'\n系统时间: {self._system_time_str_ms()}'
        info_str += f'\n检测到 {len(detection_info)} 个物体\n'
        for i, info in enumerate(detection_info):
            info_str += f'\n物体 {i + 1}:\n'
            info_str += f"  类别: {info['class_name']}\n"
            info_str += f"  置信度: {info['confidence']:.2%}\n"
            info_str += f"  目标深度(融合): {info['target_depth']:.1f}mm\n"
            info_str += f"  深度支路估计: {info.get('depth_est_mm', float('nan')):.1f}mm\n"
            info_str += f"  单目支路估计: {info.get('mono_est_mm', float('nan')):.1f}mm\n"
            info_str += f"  融合深度权重: {info.get('fusion_depth_weight', 0.0):.2f}\n"
            info_str += f"  融合来源: {info.get('distance_source', 'unknown')}\n"
            info_str += f"  中心位置: ({info['center'].x:.0f}, {info['center'].y:.0f}), 深度: {info['center'].z:.3f}m\n"
            info_str += f"  {self.target_frame_id} XYZ: ({info['cam_x']:.4f}, {info['cam_y']:.4f}, {info['cam_z']:.4f}) m  [X右/Y下/Z前]\n"
            info_str += f"  偏航/俯仰: ({info['yaw_deg']:.2f}, {info['pitch_deg']:.2f}) deg  [右偏+/下俯+]"
        return info_str
    
    def update_fps(self):
        """更新并计算FPS"""
        current_time = time.time()
        frame_time = current_time - self.last_time
        self.last_time = current_time
        
        if frame_time > 0:
            self.fps_queue.append(frame_time)


def main(args=None):
    """主函数"""
    # 设置 ROS 日志级别为 INFO（默认是 WARN）
    os.environ.setdefault('RCL_LOG_LEVEL', 'INFO')
    
    print("\n" + "="*60)
    print("启动 D435 融合测距独立节点...")
    print("="*60 + "\n")
    
    rclpy.init(args=args)
    
    node = FusionStandaloneDetectorNode()
    print(f"\n✓ 节点已创建: {node.get_name()}\n")
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\n\n收到中断信号，正在关闭...")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print("✓ 节点已关闭\n")


if __name__ == '__main__':
    main()
