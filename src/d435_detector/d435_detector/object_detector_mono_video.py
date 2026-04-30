#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import math
import os
from datetime import datetime

import cv2
from ultralytics import YOLO


def system_time_ms():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


def focal_from_hfov(width, hfov_deg):
    hfov_rad = math.radians(max(1.0, min(179.0, hfov_deg)))
    return width / (2.0 * math.tan(hfov_rad / 2.0))


def pixel_to_camera_xyz(u, v, depth_m, fx, fy, cx, cy):
    x = (u - cx) / fx * depth_m
    y = (v - cy) / fy * depth_m
    z = depth_m
    return x, y, z


def yaw_pitch_deg(x, y, z):
    yaw = math.degrees(math.atan2(x, z))
    pitch = math.degrees(math.atan2(y, math.sqrt(x * x + z * z)))
    return yaw, pitch


def bbox_pixel_diameter(x1, y1, x2, y2, mode):
    box_w = max(1.0, float(x2 - x1))
    box_h = max(1.0, float(y2 - y1))
    if mode == 'min':
        return min(box_w, box_h)
    if mode == 'max':
        return max(box_w, box_h)
    return 0.5 * (box_w + box_h)


def main():
    parser = argparse.ArgumentParser(description='Video-based monocular distance estimation with YOLO.')
    parser.add_argument('--video_path', type=str, required=True, help='Input video path')
    parser.add_argument('--model_path', type=str, default='target+test.pt', help='YOLO model path')
    parser.add_argument('--target_class', type=str, default='target', help='Target class name')
    parser.add_argument('--conf', type=float, default=0.30, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='NMS IoU threshold')
    parser.add_argument('--imgsz', type=int, default=1280, help='YOLO inference size')

    parser.add_argument('--target_real_diameter_mm', type=float, default=200.0, help='Real target diameter in mm')
    parser.add_argument('--diameter_pixel_mode', type=str, default='mean', choices=['mean', 'min', 'max'])
    parser.add_argument('--mono_distance_scale', type=float, default=1.0)
    parser.add_argument('--mono_distance_offset_mm', type=float, default=0.0)

    parser.add_argument('--fx', type=float, default=920.6, help='Camera fx; <=0 uses hfov fallback')
    parser.add_argument('--fy', type=float, default=919.4, help='Camera fy; <=0 uses fx')
    parser.add_argument('--cx', type=float, default=647.9, help='Camera cx; <=0 uses image center')
    parser.add_argument('--cy', type=float, default=363.4, help='Camera cy; <=0 uses image center')
    parser.add_argument('--hfov_deg', type=float, default=69.0, help='Used when fx not provided')

    parser.add_argument('--save_video', action='store_true', help='Save annotated video')
    parser.add_argument('--output_video_path', type=str, default='mono_video_result.mp4')
    parser.add_argument('--save_csv', action='store_true', help='Save CSV output')
    parser.add_argument('--output_csv_path', type=str, default='mono_video_result.csv')
    parser.add_argument('--display', action='store_true', help='Display realtime window')
    args = parser.parse_args()

    if not os.path.exists(args.video_path):
        raise FileNotFoundError(f'Video not found: {args.video_path}')

    model = YOLO(args.model_path)

    cap = cv2.VideoCapture(args.video_path)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {args.video_path}')

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1e-6:
        fps = 30.0

    fx = args.fx if args.fx > 0 else focal_from_hfov(width, args.hfov_deg)
    fy = args.fy if args.fy > 0 else fx
    cx = args.cx if args.cx > 0 else width / 2.0
    cy = args.cy if args.cy > 0 else height / 2.0

    writer = None
    if args.save_video:
        out_dir = os.path.dirname(args.output_video_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.output_video_path, fourcc, fps, (width, height))

    csv_file = None
    csv_writer = None
    if args.save_csv:
        out_dir = os.path.dirname(args.output_csv_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        csv_file = open(args.output_csv_path, 'w', newline='', encoding='utf-8-sig')
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            'system_time_ms',
            'frame_idx',
            'event_type',
            'class_name',
            'confidence',
            'distance_mm',
            'cam_x_m',
            'cam_y_m',
            'cam_z_m',
            'yaw_deg',
            'pitch_deg',
            'bbox_x1',
            'bbox_y1',
            'bbox_x2',
            'bbox_y2',
            'pixel_diameter',
            'message',
        ])

    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1
            results = model(
                frame,
                imgsz=max(320, args.imgsz),
                conf=args.conf,
                iou=args.iou,
                verbose=False,
            )

            found = 0
            for result in results:
                if result.boxes is None:
                    continue
                names = result.names
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = names[cls_id]
                    if args.target_class and cls_name != args.target_class:
                        continue

                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(float, box.xyxy[0].cpu().numpy())
                    px_d = bbox_pixel_diameter(x1, y1, x2, y2, args.diameter_pixel_mode)
                    if px_d <= 1.0:
                        continue

                    dist_mm = (args.target_real_diameter_mm * fx) / px_d
                    dist_mm = dist_mm * args.mono_distance_scale + args.mono_distance_offset_mm
                    dist_m = dist_mm / 1000.0

                    u = 0.5 * (x1 + x2)
                    v = 0.5 * (y1 + y2)
                    cam_x, cam_y, cam_z = pixel_to_camera_xyz(u, v, dist_m, fx, fy, cx, cy)
                    yaw, pitch = yaw_pitch_deg(cam_x, cam_y, cam_z)

                    found += 1

                    xi1 = int(clamp(round(x1), 0, width - 1))
                    yi1 = int(clamp(round(y1), 0, height - 1))
                    xi2 = int(clamp(round(x2), 0, width - 1))
                    yi2 = int(clamp(round(y2), 0, height - 1))
                    cv2.rectangle(frame, (xi1, yi1), (xi2, yi2), (0, 255, 0), 2)
                    text1 = f'{cls_name} {conf:.2f} D={dist_mm:.0f}mm'
                    text2 = f'xyz=({cam_x:.3f},{cam_y:.3f},{cam_z:.3f}) yaw/pitch=({yaw:.2f},{pitch:.2f})'
                    cv2.putText(frame, text1, (xi1, max(20, yi1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                    cv2.putText(frame, text2, (xi1, min(height - 5, yi2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

                    log_msg = (
                        f'{system_time_ms()} | frame={frame_idx} | {cls_name} | '
                        f'D={dist_mm:.0f}mm | xyz=({cam_x:.3f},{cam_y:.3f},{cam_z:.3f})m | '
                        f'yaw/pitch=({yaw:.2f},{pitch:.2f})deg'
                    )
                    print(log_msg)

                    if csv_writer is not None:
                        csv_writer.writerow([
                            system_time_ms(),
                            frame_idx,
                            'target_found',
                            cls_name,
                            f'{conf:.6f}',
                            f'{dist_mm:.3f}',
                            f'{cam_x:.6f}',
                            f'{cam_y:.6f}',
                            f'{cam_z:.6f}',
                            f'{yaw:.6f}',
                            f'{pitch:.6f}',
                            f'{x1:.2f}',
                            f'{y1:.2f}',
                            f'{x2:.2f}',
                            f'{y2:.2f}',
                            f'{px_d:.3f}',
                            log_msg,
                        ])

            if found == 0 and csv_writer is not None:
                csv_writer.writerow([
                    system_time_ms(),
                    frame_idx,
                    'target_not_found',
                    '',
                    '',
                    '',
                    '',
                    '',
                    '',
                    '',
                    '',
                    '',
                    '',
                    '',
                    '',
                    '',
                    'no target in current frame',
                ])

            if csv_file is not None:
                csv_file.flush()

            if writer is not None:
                writer.write(frame)

            if args.display:
                cv2.imshow('mono_video_distance', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if csv_file is not None:
            csv_file.flush()
            csv_file.close()
        if args.display:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
