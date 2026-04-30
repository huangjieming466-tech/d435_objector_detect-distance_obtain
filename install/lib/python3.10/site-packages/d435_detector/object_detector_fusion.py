#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Point

from d435_detector.object_detector import ObjectDetectorNode


class FusionObjectDetectorNode(ObjectDetectorNode):
    """深度+单目融合测距节点。

    复用原有 YOLO 检测、话题发布、TF 发布与目标跟踪链路，
    仅替换距离估计逻辑：近距更信任深度，远距更信任单目几何测距。
    """

    def __init__(self):
        super().__init__()

        # 融合参数（新增）
        self.declare_parameter('target_real_diameter_mm', 150.0)
        self.declare_parameter('mono_diameter_pixel_mode', 'mean')  # mean|min|max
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

        self.target_real_diameter_mm = float(self.get_parameter('target_real_diameter_mm').value)
        self.mono_diameter_pixel_mode = str(self.get_parameter('mono_diameter_pixel_mode').value).lower().strip()
        if self.mono_diameter_pixel_mode not in ('mean', 'min', 'max'):
            self.get_logger().warn('mono_diameter_pixel_mode 非法，回退为 mean')
            self.mono_diameter_pixel_mode = 'mean'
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

        self.mono_ema_by_class = {}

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
        # gamma>1: 在中距离段让深度权重下降更慢，适合 D435 在 4~6m 仍较稳定的场景。
        gamma = max(0.2, float(self.fusion_weight_curve_gamma))
        t = math.pow(t, gamma)
        # 近处 t=0 -> 深度权重大；远处 t=1 -> 深度权重小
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

                # 深度测距分支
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

                # 单目测距分支
                mono_raw_mm = None
                mono_mm = None
                pixel_diameter = self._bbox_pixel_diameter(x1, y1, x2, y2)
                if pixel_diameter > 1.0:
                    mono_raw_mm = (real_diameter_mm * focal_px) / pixel_diameter
                    mono_mm = mono_raw_mm * self.mono_distance_scale + self.mono_distance_offset_mm
                    mono_mm = max(self.mono_distance_min_mm, min(mono_mm, self.mono_distance_max_mm))
                    mono_mm = self._smooth_mono_distance_mm(detection['class_name'], mono_mm)

                # 融合
                if depth_mm is not None and mono_mm is not None:
                    seed_mm = depth_mm
                    w_depth = self._depth_weight_from_distance(seed_mm)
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

    def format_detection_info(self, detection_info):
        info_str = '===== 检测结果(融合测距) ======'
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
            info_str += (
                f"  {self.target_frame_id} XYZ: ({info['cam_x']:.4f}, {info['cam_y']:.4f}, {info['cam_z']:.4f}) m "
                '[X右/Y下/Z前]\n'
            )
            info_str += f"  偏航/俯仰: ({info['yaw_deg']:.2f}, {info['pitch_deg']:.2f}) deg  [右偏+/下俯+]"
        return info_str


def main(args=None):
    os.environ.setdefault('RCL_LOG_LEVEL', 'INFO')

    print('\n' + '=' * 60)
    print('启动 D435 融合测距检测节点...')
    print('=' * 60 + '\n')

    rclpy.init(args=args)
    node = FusionObjectDetectorNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print('\n\n收到中断信号，正在关闭...')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print('✓ 节点已关闭\n')


if __name__ == '__main__':
    main()
