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


class ObjectDetectorNode(Node):
    """
    物体检测节点
    订阅RGB图像和深度图像，进行物体检测和深度测量
    """
    
    def __init__(self):
        super().__init__('d435_detector_node')
        
        # 声明参数
        self.declare_parameter('rgb_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('model_type', 'concentric')
        self.declare_parameter('confidence_threshold', 0.45)
        self.declare_parameter('nms_threshold', 0.4)
        self.declare_parameter('target_classes', ['target_point'])  # 只检测指定类别，空列表表示检测所有
        self.declare_parameter('depth_patch_radius', 2)
        self.declare_parameter('depth_min_mm', 10.0)
        self.declare_parameter('depth_max_mm', 200000.0)
        self.declare_parameter('depth_center_roi_ratio', 0.45)
        self.declare_parameter('depth_estimate_percentile', 50.0)
        self.declare_parameter('depth_linear_scale', 1.0191)
        self.declare_parameter('depth_linear_offset_mm', -3.0)
        self.declare_parameter('depth_bias_mm', 0.0)
        self.declare_parameter('depth_temporal_alpha', 0.35)
        self.declare_parameter('depth_jump_reset_mm', 250.0)
        self.declare_parameter('sync_tolerance_ms', 40.0)
        self.declare_parameter('sync_queue_size', 20)
        self.declare_parameter('trajectory_length', 45)
        self.declare_parameter('concentric_blur_ksize', 7)
        self.declare_parameter('concentric_adapt_block_size', 51)
        self.declare_parameter('concentric_adapt_C', 2.0)
        self.declare_parameter('concentric_morph_iterations', 2)
        self.declare_parameter('concentric_min_area', 120.0)
        self.declare_parameter('concentric_min_circularity', 0.60)
        self.declare_parameter('concentric_min_rings', 2)
        self.declare_parameter('concentric_min_rings_small_target', 2)
        self.declare_parameter('concentric_small_target_major_px', 70.0)
        self.declare_parameter('concentric_max_center_deviation_ratio', 0.25)
        self.declare_parameter('concentric_scale_factors', [1.0, 1.4])
        self.declare_parameter('concentric_fast_mode', True)
        self.declare_parameter('concentric_max_candidate_contours', 6)
        self.declare_parameter('concentric_subpix_max_points', 96)
        self.declare_parameter('concentric_enable_subpix', True)
        self.declare_parameter('concentric_early_exit_confidence', 0.82)
        self.declare_parameter('concentric_min_confidence_gate', 0.58)
        self.declare_parameter('concentric_min_aspect', 0.72)
        self.declare_parameter('concentric_min_ring_spacing_ratio', 1.06)
        self.declare_parameter('concentric_max_ring_spacing_ratio', 2.8)
        self.declare_parameter('concentric_min_local_contrast', 10.0)
        self.declare_parameter('concentric_center_top_rings', 3)
        self.declare_parameter('concentric_center_alpha', 0.35)
        self.declare_parameter('concentric_center_max_step_px', 12.0)
        self.declare_parameter('concentric_center_low_conf_threshold', 0.72)
        self.declare_parameter('camera_info_topic', '/camera/camera/color/camera_info')
        self.declare_parameter('target_frame_id', 'camera_color_optical_frame')
        self.declare_parameter('enable_pixel_undistort', True)
        
        # 获取参数
        self.rgb_topic = self.get_parameter('rgb_topic').value
        self.depth_topic = self.get_parameter('depth_topic').value
        self.model_type = self.get_parameter('model_type').value
        self.confidence_threshold = self.get_parameter('confidence_threshold').value
        self.nms_threshold = self.get_parameter('nms_threshold').value
        self.target_classes = self.get_parameter('target_classes').value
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
        self.concentric_blur_ksize = int(self.get_parameter('concentric_blur_ksize').value)
        self.concentric_adapt_block_size = int(self.get_parameter('concentric_adapt_block_size').value)
        self.concentric_adapt_C = float(self.get_parameter('concentric_adapt_C').value)
        self.concentric_morph_iterations = int(self.get_parameter('concentric_morph_iterations').value)
        self.concentric_min_area = float(self.get_parameter('concentric_min_area').value)
        self.concentric_min_circularity = float(self.get_parameter('concentric_min_circularity').value)
        self.concentric_min_rings = int(self.get_parameter('concentric_min_rings').value)
        self.concentric_min_rings_small_target = int(
            self.get_parameter('concentric_min_rings_small_target').value
        )
        self.concentric_small_target_major_px = float(
            self.get_parameter('concentric_small_target_major_px').value
        )
        self.concentric_max_center_deviation_ratio = float(self.get_parameter('concentric_max_center_deviation_ratio').value)
        self.concentric_scale_factors = [
            float(v) for v in self.get_parameter('concentric_scale_factors').value
        ]
        self.concentric_fast_mode = bool(self.get_parameter('concentric_fast_mode').value)
        self.concentric_max_candidate_contours = int(
            self.get_parameter('concentric_max_candidate_contours').value
        )
        self.concentric_subpix_max_points = int(
            self.get_parameter('concentric_subpix_max_points').value
        )
        self.concentric_enable_subpix = bool(
            self.get_parameter('concentric_enable_subpix').value
        )
        self.concentric_early_exit_confidence = float(
            self.get_parameter('concentric_early_exit_confidence').value
        )
        self.concentric_min_confidence_gate = float(
            self.get_parameter('concentric_min_confidence_gate').value
        )
        self.concentric_min_aspect = float(
            self.get_parameter('concentric_min_aspect').value
        )
        self.concentric_min_ring_spacing_ratio = float(
            self.get_parameter('concentric_min_ring_spacing_ratio').value
        )
        self.concentric_max_ring_spacing_ratio = float(
            self.get_parameter('concentric_max_ring_spacing_ratio').value
        )
        self.concentric_min_local_contrast = float(
            self.get_parameter('concentric_min_local_contrast').value
        )
        self.concentric_center_top_rings = int(
            self.get_parameter('concentric_center_top_rings').value
        )
        self.concentric_center_alpha = float(
            self.get_parameter('concentric_center_alpha').value
        )
        self.concentric_center_max_step_px = float(
            self.get_parameter('concentric_center_max_step_px').value
        )
        self.concentric_center_low_conf_threshold = float(
            self.get_parameter('concentric_center_low_conf_threshold').value
        )
        if 1.0 not in self.concentric_scale_factors:
            self.concentric_scale_factors.append(1.0)
        self.concentric_scale_factors = sorted(
            [s for s in self.concentric_scale_factors if s >= 1.0]
        )
        if self.concentric_fast_mode and len(self.concentric_scale_factors) > 2:
            self.concentric_scale_factors = self.concentric_scale_factors[:2]
        self.camera_info_topic = self.get_parameter('camera_info_topic').value
        self.target_frame_id = self.get_parameter('target_frame_id').value
        self.enable_pixel_undistort = bool(self.get_parameter('enable_pixel_undistort').value)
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
        self.get_logger().info(
            f'同心圆检测参数: blur_ksize={self.concentric_blur_ksize}, '
            f'adapt_block={self.concentric_adapt_block_size}, C={self.concentric_adapt_C:.1f}, '
            f'morph_iter={self.concentric_morph_iterations}, '
            f'min_area={self.concentric_min_area:.0f}, '
            f'min_circ={self.concentric_min_circularity:.2f}, '
            f'min_rings={self.concentric_min_rings}, '
            f'min_rings_small={self.concentric_min_rings_small_target}, '
            f'small_major<{self.concentric_small_target_major_px:.0f}px, '
            f'max_dev_ratio={self.concentric_max_center_deviation_ratio:.2f}, '
            f'scales={self.concentric_scale_factors}, '
            f'fast_mode={self.concentric_fast_mode}, '
            f'k_contours={self.concentric_max_candidate_contours}, '
            f'subpix_pts={self.concentric_subpix_max_points}, '
            f'early_exit={self.concentric_early_exit_confidence:.2f}, '
            f'conf_gate>={self.concentric_min_confidence_gate:.2f}, '
            f'aspect>={self.concentric_min_aspect:.2f}, '
            f'spacing=[{self.concentric_min_ring_spacing_ratio:.2f},{self.concentric_max_ring_spacing_ratio:.2f}], '
            f'contrast>={self.concentric_min_local_contrast:.1f}, '
            f'center_top={self.concentric_center_top_rings}, '
            f'center_alpha={self.concentric_center_alpha:.2f}, '
            f'center_step={self.concentric_center_max_step_px:.1f}px'
        )
        self.get_logger().info(f'目标点发布坐标系: {self.target_frame_id}')

        # 相机内参（深度对齐到彩色后，使用 color/camera_info 做像素到三维坐标转换）
        self.fx = 615.0
        self.fy = 615.0
        self.cx = 320.0
        self.cy = 240.0
        self.camera_info_received = False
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
        
        # 初始化传统同心圆检测器
        print("正在初始化同心圆传统检测器...")
        self.detector = 'concentric_opencv'
        print("✓ 同心圆检测器初始化成功")
        self.get_logger().info('同心圆传统检测器初始化成功')
        
        # 记录FPS
        self.fps_queue = deque(maxlen=30)
        self.last_time = time.time()
        self.last_target_found = None
        self.last_status_log_time = 0.0
        self.status_log_interval_sec = 1.0
        self.depth_ema_by_class = {}
        self.xyz_ema_by_class = {}  # 存储 XYZ 坐标的 EMA 平滑值
        self.center_ema_xy = None  # 圆心时序稳定器状态
        self.center_track = deque(maxlen=max(5, self.trajectory_length))
        
        print("\n✓ 订阅话题:")
        print(f"  RGB: {self.rgb_topic}")
        print(f"  深度: {self.depth_topic}")
        print(f"  相机信息: {self.camera_info_topic}\n")
        
    def _build_binary(self, gray_blur, thresh_inv: bool):
        """自适应二值化 + 形态学操作（闭运算填补间隙，开运算去除噪点）。"""
        block = self.concentric_adapt_block_size
        if block % 2 == 0:
            block += 1
        block = max(3, block)
        mode = cv2.THRESH_BINARY_INV if thresh_inv else cv2.THRESH_BINARY
        binary = cv2.adaptiveThreshold(
            gray_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, mode,
            block, int(self.concentric_adapt_C)
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        iters = max(1, self.concentric_morph_iterations)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=iters)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=max(1, iters - 1))
        return binary

    def _extract_ring_groups(self, contours, hierarchy, min_rings):
        """层级筛选：按面积/圆度过滤轮廓，再按父子关系归组，返回嵌套环组列表。"""
        if hierarchy is None or len(contours) < min_rings:
            return []
        hier = hierarchy[0]  # (N, 4): [next, prev, child, parent]

        valid_set: set = set()
        for i, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            if area < self.concentric_min_area:
                continue
            peri = cv2.arcLength(cnt, True)
            if peri < 1e-6:
                continue
            circ = 4.0 * math.pi * area / (peri * peri)
            if circ < self.concentric_min_circularity:
                continue
            valid_set.add(i)

        if len(valid_set) < min_rings:
            return []

        # 每个有效轮廓归属其最顶层有效祖先
        def find_valid_root(idx):
            root = idx
            cur = hier[idx][3]  # parent index
            while cur != -1:
                if cur in valid_set:
                    root = cur
                cur = hier[cur][3]
            return root

        groups: dict = {}
        for idx in valid_set:
            root = find_valid_root(idx)
            groups.setdefault(root, set()).add(idx)

        return [list(v) for v in groups.values() if len(v) >= min_rings]

    def _fit_ellipses_subpix(self, gray, contours, indices):
        """亚像素椭圆拟合：cornerSubPix 精化轮廓点后用 fitEllipseAMS，返回椭圆参数列表。"""
        h, w = gray.shape
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
        results = []
        max_pts = max(20, self.concentric_subpix_max_points)
        for idx in indices:
            cnt = contours[idx]
            if len(cnt) < 5:
                continue
            pts = cnt[:, 0, :].astype(np.float32)
            # 点数受限，避免 cornerSubPix 和拟合耗时过长
            if len(pts) > max_pts:
                step = max(1, len(pts) // max_pts)
                pts = pts[::step]
            if len(pts) < 5:
                continue

            # 亚像素精化：将整像素轮廓点移至真实边缘亚像素位置
            pts_col = pts.reshape(-1, 1, 2)
            if self.concentric_enable_subpix:
                try:
                    refined = cv2.cornerSubPix(gray, pts_col.copy(), (3, 3), (-1, -1), criteria)
                    pts = np.clip(
                        refined.reshape(-1, 2),
                        [0.0, 0.0], [float(w - 1), float(h - 1)]
                    ).astype(np.float32)
                except Exception:
                    pts = np.clip(pts, [0.0, 0.0], [float(w - 1), float(h - 1)])
            else:
                pts = np.clip(pts, [0.0, 0.0], [float(w - 1), float(h - 1)])

            pts_col = pts.reshape(-1, 1, 2)
            if len(pts_col) < 5:
                continue
            if self.concentric_fast_mode:
                try:
                    ellipse = cv2.fitEllipse(pts_col)
                except Exception:
                    try:
                        ellipse = cv2.fitEllipseAMS(pts_col)
                    except Exception:
                        continue
            else:
                try:
                    ellipse = cv2.fitEllipseAMS(pts_col)
                except Exception:
                    try:
                        ellipse = cv2.fitEllipse(pts_col)
                    except Exception:
                        continue
            cx_e = float(ellipse[0][0])
            cy_e = float(ellipse[0][1])
            ma = max(float(ellipse[1][0]), float(ellipse[1][1]))
            mi = min(float(ellipse[1][0]), float(ellipse[1][1]))
            if ma < 1.0:
                continue
            aspect = mi / ma  # 接近1.0 = 近圆
            area = float(cv2.contourArea(cnt))
            results.append({'cx': cx_e, 'cy': cy_e, 'aspect': aspect, 'area': area, 'major': ma})
        return results

    def _stabilize_center(self, cx, cy, confidence):
        """圆心时序稳定：低置信场景限制单帧位移，并做EMA平滑。"""
        alpha = min(max(self.concentric_center_alpha, 0.05), 1.0)
        max_step = max(2.0, self.concentric_center_max_step_px)
        low_conf = confidence < self.concentric_center_low_conf_threshold

        if self.center_ema_xy is None:
            self.center_ema_xy = (float(cx), float(cy))
            return float(cx), float(cy)

        last_x, last_y = self.center_ema_xy
        dx = float(cx) - last_x
        dy = float(cy) - last_y
        dist = math.hypot(dx, dy)

        # 干扰出现时通常会引入突发偏移；低置信下做位移限幅。
        if low_conf and dist > max_step:
            scale = max_step / max(dist, 1e-6)
            cx = last_x + dx * scale
            cy = last_y + dy * scale

        smooth_x = alpha * float(cx) + (1.0 - alpha) * last_x
        smooth_y = alpha * float(cy) + (1.0 - alpha) * last_y
        self.center_ema_xy = (smooth_x, smooth_y)
        return smooth_x, smooth_y

    def detect_concentric_pattern(self, image):
        """基于自适应二值化→形态学→轮廓层级筛选→亚像素椭圆拟合→多环加权平均的同心圆检测。"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ksize = self.concentric_blur_ksize
        if ksize % 2 == 0:
            ksize += 1
        ksize = max(3, ksize)
        gray_blur = cv2.GaussianBlur(gray, (ksize, ksize), 1.5)

        best = None
        # 多尺度检测：通过上采样增强远距离小目标的轮廓可分辨性
        for scale in self.concentric_scale_factors:
            if scale > 1.0:
                scaled_gray = cv2.resize(
                    gray,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_LINEAR
                )
                scaled_blur = cv2.GaussianBlur(scaled_gray, (ksize, ksize), 1.5)
            else:
                scaled_gray = gray
                scaled_blur = gray_blur

            # 正/反两种二值化方向：覆盖深色环和浅色环两种情形，取更优结果
            for thresh_inv in (True, False):
                binary = self._build_binary(scaled_blur, thresh_inv)
                chain_mode = cv2.CHAIN_APPROX_SIMPLE if self.concentric_fast_mode else cv2.CHAIN_APPROX_NONE
                contours, hierarchy = cv2.findContours(
                    binary, cv2.RETR_TREE, chain_mode
                )
                groups = self._extract_ring_groups(
                    contours, hierarchy, max(1, self.concentric_min_rings_small_target)
                )

                for group_indices in groups:
                    if self.concentric_max_candidate_contours > 0 and len(group_indices) > self.concentric_max_candidate_contours:
                        group_indices = sorted(
                            group_indices,
                            key=lambda idx: cv2.contourArea(contours[idx]),
                            reverse=True
                        )[:self.concentric_max_candidate_contours]

                    ellipses = self._fit_ellipses_subpix(scaled_gray, contours, group_indices)
                    if len(ellipses) < max(1, self.concentric_min_rings_small_target):
                        continue

                    # 同心性验证：各椭圆中心偏差不超过最大半长轴的比例阈值
                    centers = np.array([[e['cx'], e['cy']] for e in ellipses], dtype=np.float64)
                    max_major = max(e['major'] for e in ellipses)
                    if max_major < 2.0:
                        continue
                    dev_limit = self.concentric_max_center_deviation_ratio * (max_major / 2.0)

                    # 用中位数中心+内点融合，降低单个坏椭圆导致的圆心偏移
                    med_ctr = np.median(centers, axis=0)
                    dists = np.linalg.norm(centers - med_ctr, axis=1)
                    inlier_mask = dists <= max(2.0, dev_limit)
                    if np.count_nonzero(inlier_mask) < max(1, self.concentric_min_rings_small_target):
                        continue
                    ellipses_in = [e for i, e in enumerate(ellipses) if inlier_mask[i]]
                    centers_in = np.array([[e['cx'], e['cy']] for e in ellipses_in], dtype=np.float64)

                    max_dev = float(np.max(np.linalg.norm(centers_in - centers_in.mean(axis=0), axis=1)))
                    if max_dev > max(2.0, dev_limit):
                        continue

                    # 根据目标尺度动态要求环数：小目标允许更少环数
                    required_rings = self.concentric_min_rings
                    max_major_orig = max_major / scale
                    if max_major_orig < self.concentric_small_target_major_px:
                        required_rings = min(required_rings, self.concentric_min_rings_small_target)
                    required_rings = max(1, required_rings)
                    if len(ellipses_in) < required_rings:
                        continue

                    # 几何一致性：平均圆度阈值 + 相邻环半径比阈值
                    aspect_vals = np.array([e['aspect'] for e in ellipses_in], dtype=np.float64)
                    if float(np.mean(aspect_vals)) < self.concentric_min_aspect:
                        continue
                    radii = sorted([e['major'] * 0.5 for e in ellipses_in])
                    if len(radii) >= 2:
                        ratios = []
                        for i in range(len(radii) - 1):
                            ratios.append(radii[i + 1] / max(1e-6, radii[i]))
                        if len(ratios) > 0:
                            min_ratio = float(np.min(ratios))
                            max_ratio = float(np.max(ratios))
                            if min_ratio < self.concentric_min_ring_spacing_ratio:
                                continue
                            if max_ratio > self.concentric_max_ring_spacing_ratio:
                                continue

                    # 多环加权平均圆心（权重 = 面积 × 圆度 / (1+离群距离)）
                    dists_in = np.linalg.norm(centers_in - med_ctr, axis=1)
                    w_arr = np.array(
                        [
                            e['area'] * max(0.1, e['aspect']) / (1.0 + d)
                            for e, d in zip(ellipses_in, dists_in)
                        ],
                        dtype=np.float64
                    )
                    if w_arr.sum() < 1e-9:
                        continue
                    w_arr /= w_arr.sum()
                    final_cx_scaled = float(np.dot(w_arr, [e['cx'] for e in ellipses_in]))
                    final_cy_scaled = float(np.dot(w_arr, [e['cy'] for e in ellipses_in]))

                    # 圆心估计优先使用外层大环，降低近处干扰导致的中心偏移
                    top_n = max(1, self.concentric_center_top_rings)
                    ell_sorted = sorted(ellipses_in, key=lambda e: e['major'], reverse=True)
                    ell_big = ell_sorted[:min(top_n, len(ell_sorted))]
                    wb = np.array(
                        [max(1.0, e['major'] * e['major']) * max(0.1, e['aspect']) for e in ell_big],
                        dtype=np.float64
                    )
                    wb /= max(np.sum(wb), 1e-9)
                    cx_big = float(np.dot(wb, [e['cx'] for e in ell_big]))
                    cy_big = float(np.dot(wb, [e['cy'] for e in ell_big]))

                    # 融合全体与大环中心（大环占更高权重）
                    final_cx_scaled = 0.35 * final_cx_scaled + 0.65 * cx_big
                    final_cy_scaled = 0.35 * final_cy_scaled + 0.65 * cy_big

                    # 映射回原图坐标
                    final_cx = final_cx_scaled / scale
                    final_cy = final_cy_scaled / scale

                    # 置信度：环数越多、圆度越高越可信
                    n_rings = len(ellipses_in)
                    avg_aspect = float(np.mean([e['aspect'] for e in ellipses_in]))
                    confidence = min(0.99, 0.25 * min(n_rings, 6) / 6.0 + 0.60 * avg_aspect + 0.15)

                    if confidence < max(self.confidence_threshold, self.concentric_min_confidence_gate):
                        continue

                    # 时序稳态化必须在 bbox 计算之前，确保 bbox 中心与采样圆心一致
                    final_cx, final_cy = self._stabilize_center(final_cx, final_cy, confidence)

                    # bbox 以稳定后的圆心 + 最大环半长轴为边界
                    h_img, w_img = image.shape[:2]
                    half = max_major_orig / 2.0
                    x1 = int(max(0.0, final_cx - half))
                    y1 = int(max(0.0, final_cy - half))
                    x2 = int(min(float(w_img - 1), final_cx + half))
                    y2 = int(min(float(h_img - 1), final_cy + half))
                    if x2 <= x1 or y2 <= y1:
                        continue

                    # 局部对比度过滤（稳定后的 ROI）
                    roi_gray = gray[y1:y2, x1:x2]
                    if roi_gray.size == 0:
                        continue
                    if float(np.std(roi_gray)) < self.concentric_min_local_contrast:
                        continue

                    score = confidence + 0.002 * n_rings + 0.003 * (scale - 1.0)
                    candidate = {
                        'bbox': np.array([x1, y1, x2, y2], dtype=np.float32),
                        'center_px': (final_cx, final_cy),  # 稳定后的真实圆心，用于深度采样
                        'confidence': confidence,
                        'class_id': 0,
                        'class_name': 'target_point',
                        'score': score,
                    }
                    if best is None or candidate['score'] > best['score']:
                        best = candidate
                    if self.concentric_fast_mode and confidence >= self.concentric_early_exit_confidence:
                        candidate.pop('score', None)
                        return candidate

        if best is None:
            return None
        best.pop('score', None)
        return best
    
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
    
    def camera_info_callback(self, msg: CameraInfo):
        """获取相机内参"""
        if not self.camera_info_received:
            self.fx = msg.k[0]
            self.fy = msg.k[4]
            self.cx = msg.k[2]
            self.cy = msg.k[5]
            self.camera_matrix = np.array(msg.k, dtype=np.float64).reshape(3, 3)
            if len(msg.d) > 0:
                self.dist_coeffs = np.array(msg.d, dtype=np.float64).reshape(-1, 1)
            else:
                self.dist_coeffs = np.zeros((5, 1), dtype=np.float64)
            self.distortion_model = msg.distortion_model if msg.distortion_model else 'unknown'
            self.camera_info_received = True
            self.get_logger().info(
                f'✓ 成功接收相机内参:\n'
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

            best_detection = max(detection_info, key=lambda x: x['confidence']) if detection_info else None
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
                    self.get_logger().info(f'未找到指定物品: {target_names}')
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

                self.get_logger().info(
                    f"找到指定物品: {best_detection['class_name']} | "
                    f"D={best_detection['target_depth']:.0f}mm | "
                    f"xyz=({best_detection['cam_x']:.3f}, {best_detection['cam_y']:.3f}, {best_detection['cam_z']:.3f})m | "
                    f"yaw/pitch=({best_detection['yaw_deg']:.2f}, {best_detection['pitch_deg']:.2f})deg | "
                    f"画面位置={screen_position}"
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
                self.get_logger().warn(f'已检测到指定物品({target_names})，但当前帧深度无效，无法输出D/xyz')
            
            # 计算并显示FPS
            self.update_fps()
            
        except Exception as e:
            self.get_logger().error(f'处理帧时出错: {str(e)}')
    
    def detect_objects(self, image):
        """检测图像中的物体"""
        detections = []

        try:
            detection = self.detect_concentric_pattern(image)
            if detection is not None:
                if detection['confidence'] < self.confidence_threshold:
                    return detections
                if (not self.target_classes) or (detection['class_name'] in self.target_classes):
                    detections.append(detection)

        except Exception as e:
            self.get_logger().error(f'同心圆检测失败: {str(e)}')
        
        return detections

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
        """圆形掩膜采样深度，避免 bbox 角落背景污染深度估计。
        采样策略（优先级递降）：
          1. 圆形内中心 ROI（depth_center_roi_ratio 比例半径）
          2. 外环 ROI（0.35–0.92× 圆半径，深色油墨少、IR 反射好）
          3. 完整圆形掩膜 ROI（排除角落背景）
        """
        if self.latest_depth is None:
            return None, np.array([], dtype=np.float32), None, None

        depth_h, depth_w = self.latest_depth.shape
        # 限制 bbox 到图像范围，x2/y2 作为 exclusive 上界
        x1c = max(0, x1)
        y1c = max(0, y1)
        x2c = min(depth_w, x2 + 1)   # +1 使 slice 包含 x2 列
        y2c = min(depth_h, y2 + 1)

        depth_roi = self.latest_depth[y1c:y2c, x1c:x2c]
        if depth_roi.size == 0:
            return None, np.array([], dtype=np.float32), None, None

        roi_h, roi_w = depth_roi.shape
        cx_local = float(center_x - x1c)
        cy_local = float(center_y - y1c)

        # 圆半径 = bbox 短边的一半（bbox 应为正方形，保险起见取短边）
        circle_r = min(roi_w, roi_h) / 2.0

        # 像素坐标网格（相对 ROI）
        yy, xx = np.mgrid[0:roi_h, 0:roi_w].astype(np.float32)
        dist2 = (xx - cx_local) ** 2 + (yy - cy_local) ** 2

        # 有效深度基础掩膜
        base_valid = np.isfinite(depth_roi)
        base_valid &= (depth_roi >= self.depth_min_mm)
        base_valid &= (depth_roi <= self.depth_max_mm)

        # 完整圆形掩膜（排除角落背景，圆外一律不采样）
        circle_mask = dist2 <= (circle_r * 0.98) ** 2

        def _collect(mask):
            m = base_valid & mask
            if not np.any(m):
                return None, None, None
            ys, xs = np.where(m)
            u = (xs + x1c).astype(np.float64)
            v = (ys + y1c).astype(np.float64)
            d = depth_roi[ys, xs].astype(np.float64)
            return u, v, d

        # 策略1：中心圆形 ROI（内圆，half_r = circle_r * center_roi_ratio）
        ratio = min(max(self.depth_center_roi_ratio, 0.15), 0.92)
        inner_r = circle_r * ratio
        inner_mask = dist2 <= inner_r ** 2
        pool_u, pool_v, depth_pool = _collect(inner_mask)

        # 策略2：外环 ROI（0.35–0.92× 圆半径，深色油墨环区域以外）
        if depth_pool is None or len(depth_pool) < 9:
            ring_mask = (dist2 >= (circle_r * 0.35) ** 2) & (dist2 <= (circle_r * 0.92) ** 2)
            pool_u, pool_v, depth_pool = _collect(ring_mask)

        # 策略3：完整圆形掩膜 ROI（保底，但不含角落背景）
        if depth_pool is None or len(depth_pool) < 9:
            pool_u, pool_v, depth_pool = _collect(circle_mask)

        # 全部失败则返回 None
        if depth_pool is None or len(depth_pool) == 0:
            # valid_depths for display only（圆形范围内）
            uu, vv, dd = _collect(circle_mask)
            vd = dd if dd is not None else np.array([], dtype=np.float32)
            return None, vd, None, None

        # valid_depths 供上层统计展示（完整圆形范围内的所有有效点）
        _, _, valid_depths_all = _collect(circle_mask)
        valid_depths = valid_depths_all if valid_depths_all is not None else depth_pool

        # IQR 离群过滤
        q1 = float(np.percentile(depth_pool, 25))
        q3 = float(np.percentile(depth_pool, 75))
        iqr = q3 - q1
        if iqr > 0.0:
            keep = (depth_pool >= q1 - 1.5 * iqr) & (depth_pool <= q3 + 1.5 * iqr)
            if np.count_nonzero(keep) >= 5:
                depth_pool = depth_pool[keep]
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
    
    def measure_depth(self, detections):
        """测量检测到的物体的深度"""
        depth_info = []
        
        if self.latest_depth is None:
            self.get_logger().warn('深度图像未收到')
            return depth_info
        
        if len(detections) == 0:
            return depth_info
        
        for idx, detection in enumerate(detections):
            try:
                # 使用边界框测量深度
                bbox = detection['bbox']
                x1, y1, x2, y2 = map(int, bbox)
                
                # 确保坐标在图像范围内
                h, w = self.latest_depth.shape
                x1 = max(0, min(x1, w-1))
                y1 = max(0, min(y1, h-1))
                x2 = max(0, min(x2, w-1))
                y2 = max(0, min(y2, h-1))
                
                # 优先使用检测时存储的真实圆心（稳定化后），避免 bbox 边缘截断导致的中心偏移
                if 'center_px' in detection:
                    center_x = int(round(detection['center_px'][0]))
                    center_y = int(round(detection['center_px'][1]))
                else:
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                center_x = max(0, min(center_x, w - 1))
                center_y = max(0, min(center_y, h - 1))

                # aligned_depth_to_color 与检测 bbox 都在有畸变的彩色坐标系下，
                # 直接用原始坐标查深度图即可，无需提前去畸变。
                # 去畸变在反投影计算 XY 时（pixel_to_camera_xyz）才做。
                target_depth_raw, valid_depths, rep_u, rep_v = self.robust_depth_from_bbox(
                    x1, y1, x2, y2, center_x, center_y
                )
                if target_depth_raw is None:
                    target_depth_raw = self.sample_depth_patch(center_x, center_y)
                    rep_u = float(center_x)
                    rep_v = float(center_y)
                    if target_depth_raw is None:
                        self.get_logger().warn(f'物体 {idx+1} ({detection["class_name"]}) ROI内无有效深度')
                        continue

                # 线性补偿 + 固定偏置补偿（单位均为 mm），不做时域深度平滑
                # Z 的时域平滑统一由 smooth_xyz_coords 完成，避免二次滤波
                target_depth = (
                    target_depth_raw * self.depth_linear_scale +
                    self.depth_linear_offset_mm +
                    self.depth_bias_mm
                )
                target_depth = max(self.depth_min_mm, min(target_depth, self.depth_max_mm))

                if len(valid_depths) > 0:
                    avg_depth = float(np.mean(valid_depths))
                    min_depth = float(np.min(valid_depths))
                    max_depth = float(np.max(valid_depths))
                    median_depth = float(np.median(valid_depths))
                    pixel_count = len(valid_depths)
                else:
                    avg_depth = target_depth
                    min_depth = target_depth
                    max_depth = target_depth
                    median_depth = target_depth
                    pixel_count = 1

                # 将深度从像素值转换为米（D435：16位深度，单位为mm）
                target_depth_m = target_depth / 1000.0

                # XY/Z 取自同一深度池（rep_u/rep_v 为池内中位像素），三轴采样一致
                cam_x, cam_y, cam_z = self.pixel_to_camera_xyz(
                    rep_u, rep_v, target_depth_m)

                # 统一对 XYZ 做时域平滑（Z 只在此处平滑一次，不在 smooth_depth_mm 重复平滑）
                cam_x, cam_y, cam_z = self.smooth_xyz_coords(
                    detection['class_name'], cam_x, cam_y, cam_z)
                
                yaw_deg, pitch_deg = self.camera_xyz_to_yaw_pitch_deg(cam_x, cam_y, cam_z)

                depth_info.append({
                    'class_name': detection['class_name'],
                    'confidence': detection['confidence'],
                    'target_depth_raw': target_depth_raw,  # 原始鲁棒深度（未平滑）单位mm
                    'target_depth': target_depth,       # 目标深度（同一统计集合）单位mm
                    'avg_depth': avg_depth,             # 平均深度 mm
                    'min_depth': min_depth,             # 最小深度 mm
                    'max_depth': max_depth,             # 最大深度 mm
                    'median_depth': median_depth,       # 中位数深度 mm
                    'pixel_count': pixel_count,         # 有效像素数
                    'cam_x': cam_x,                    # 目标光学坐标系 X（右）单位m
                    'cam_y': cam_y,                    # 目标光学坐标系 Y（下）单位m
                    'cam_z': cam_z,                    # 目标光学坐标系 Z（前）单位m
                    'yaw_deg': yaw_deg,                # 偏航角（右偏为正）单位deg
                    'pitch_deg': pitch_deg,            # 俯仰角（上仰为正）单位deg
                    'center': Point(x=rep_u, y=rep_v, z=target_depth_m)
                })

            except Exception as e:
                self.get_logger().error(f'物体 {idx+1} 深度测量失败: {str(e)}')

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
        info_str = f"===== 检测结果 ======"
        info_str += f"\n检测到 {len(detection_info)} 个物体\n"
        for i, info in enumerate(detection_info):
            info_str += f"\n物体 {i+1}:\n"
            info_str += f"  类别: {info['class_name']}\n"
            info_str += f"  置信度: {info['confidence']:.2%}\n"
            info_str += f"  目标深度（中心/中位数）: {info['target_depth']:.1f}mm\n"
            info_str += f"  平均深度: {info['avg_depth']:.1f}mm\n"
            info_str += f"  中位数深度: {info['median_depth']:.1f}mm\n"
            info_str += f"  深度范围: {info['min_depth']:.1f}-{info['max_depth']:.1f}mm\n"
            info_str += f"  有效像素数: {info['pixel_count']}\n"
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
    print("启动 D435 同心圆检测节点...")
    print("="*60 + "\n")
    
    rclpy.init(args=args)
    
    node = ObjectDetectorNode()
    print(f"\n✓ 节点已创建: {node.get_name()}\n")
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\n\n收到中断信号，正在关闭...")
    finally:
        node.destroy_node()
        rclpy.shutdown()
        print("✓ 节点已关闭\n")


if __name__ == '__main__':
    main()
