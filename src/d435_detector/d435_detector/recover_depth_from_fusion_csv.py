#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import math
from pathlib import Path


def depth_weight(distance_mm, near_mm, far_mm, w_min, w_max, gamma):
    near = min(float(near_mm), float(far_mm))
    far = max(float(near_mm), float(far_mm))
    w_lo = min(float(w_min), float(w_max))
    w_hi = max(float(w_min), float(w_max))
    g = max(0.2, float(gamma))

    if abs(far - near) < 1e-9:
        return w_hi

    t = (float(distance_mm) - near) / (far - near)
    t = max(0.0, min(1.0, t))
    t = math.pow(t, g)
    return w_hi - (w_hi - w_lo) * t


def fused_from_depth(depth_mm, mono_mm, near_mm, far_mm, w_min, w_max, gamma):
    w = depth_weight(depth_mm, near_mm, far_mm, w_min, w_max, gamma)
    return w * depth_mm + (1.0 - w) * mono_mm


def invert_depth_from_fused(
    mono_mm,
    fused_mm,
    near_mm,
    far_mm,
    w_min,
    w_max,
    gamma,
    depth_min_mm,
    depth_max_mm,
):
    lo = float(depth_min_mm)
    hi = float(depth_max_mm)
    target = float(fused_mm)
    mono = float(mono_mm)

    def fn(depth_val):
        return fused_from_depth(depth_val, mono, near_mm, far_mm, w_min, w_max, gamma) - target

    f_lo = fn(lo)
    f_hi = fn(hi)

    if f_lo == 0.0:
        return lo
    if f_hi == 0.0:
        return hi

    if f_lo * f_hi < 0.0:
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            f_mid = fn(mid)
            if abs(f_mid) < 1e-6:
                return mid
            if f_lo * f_mid <= 0.0:
                hi = mid
                f_hi = f_mid
            else:
                lo = mid
                f_lo = f_mid
        return 0.5 * (lo + hi)

    # 无法严格夹逼时，做离散最小误差搜索，保证有结果。
    best_d = lo
    best_err = abs(f_lo)
    steps = 2000
    span = hi - lo
    for i in range(1, steps + 1):
        d = lo + span * (i / steps)
        err = abs(fn(d))
        if err < best_err:
            best_err = err
            best_d = d
    return best_d


def read_csv_rows(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return reader.fieldnames or [], rows


def filter_by_event(rows, event_col, event_value):
    if not event_value:
        return rows
    out = []
    for r in rows:
        if str(r.get(event_col, "")).strip() == event_value:
            out.append(r)
    return out


def to_float(row, key, default=None):
    val = row.get(key, "")
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def main():
    parser = argparse.ArgumentParser(
        description="根据融合算法反算深度分支距离，并导出新CSV"
    )
    parser.add_argument("--mono_csv", required=True, help="纯单目CSV路径")
    parser.add_argument("--fusion_csv", required=True, help="融合CSV路径")
    parser.add_argument("--output_csv", required=True, help="输出CSV路径")

    parser.add_argument("--mono_distance_col", default="distance_mm")
    parser.add_argument("--mono_x_col", default="cam_x_m")
    parser.add_argument("--mono_y_col", default="cam_y_m")
    parser.add_argument("--mono_z_col", default="cam_z_m")
    parser.add_argument("--fusion_distance_col", default="distance_mm")

    parser.add_argument("--mono_event_col", default="event_type")
    parser.add_argument("--mono_event_value", default="target_found")
    parser.add_argument("--fusion_event_col", default="event_type")
    parser.add_argument("--fusion_event_value", default="target_found_best")

    parser.add_argument(
        "--pair_mode",
        default="ratio",
        choices=["index", "ratio"],
        help="index=严格按最短长度逐行配对; ratio=按两序列进度比例配对(推荐帧数不等时使用)",
    )

    parser.add_argument("--near_mm", type=float, default=4500.0)
    parser.add_argument("--far_mm", type=float, default=7000.0)
    parser.add_argument("--w_min", type=float, default=0.15)
    parser.add_argument("--w_max", type=float, default=0.95)
    parser.add_argument("--gamma", type=float, default=1.6)
    parser.add_argument("--depth_min_mm", type=float, default=50.0)
    parser.add_argument("--depth_max_mm", type=float, default=20000.0)

    args = parser.parse_args()

    mono_fields, mono_rows = read_csv_rows(args.mono_csv)
    fusion_fields, fusion_rows = read_csv_rows(args.fusion_csv)

    mono_rows = filter_by_event(mono_rows, args.mono_event_col, args.mono_event_value)
    fusion_rows = filter_by_event(fusion_rows, args.fusion_event_col, args.fusion_event_value)

    if not mono_rows:
        raise RuntimeError("单目CSV在过滤后为空，请检查 event 过滤条件")
    if not fusion_rows:
        raise RuntimeError("融合CSV在过滤后为空，请检查 event 过滤条件")

    mono_count = len(mono_rows)
    fusion_count = len(fusion_rows)
    if mono_count == 0 or fusion_count == 0:
        raise RuntimeError("两份CSV无法配对")

    def map_fusion_index(mono_idx):
        if args.pair_mode == "index":
            return min(mono_idx, fusion_count - 1)
        if mono_count <= 1 or fusion_count <= 1:
            return 0
        # 按序列进度进行映射：i_mono/(N_m-1) -> i_fusion/(N_f-1)
        pos = float(mono_idx) / float(mono_count - 1)
        j = int(round(pos * float(fusion_count - 1)))
        return max(0, min(j, fusion_count - 1))

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    new_cols = [
        "mono_distance_mm_orig",
        "mono_cam_x_m_orig",
        "mono_cam_y_m_orig",
        "mono_cam_z_m_orig",
        "fusion_distance_mm",
        "depth_distance_mm_est",
        "depth_weight_from_est",
        "mono_weight_from_est",
        "depth_cam_x_m_est",
        "depth_cam_y_m_est",
        "depth_cam_z_m_est",
        "pair_index",
        "invert_note",
    ]
    out_fields = list(mono_fields)
    for c in new_cols:
        if c not in out_fields:
            out_fields.append(c)

    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()

        for i in range(mono_count):
            mono_row = dict(mono_rows[i])
            j = map_fusion_index(i)
            fusion_row = fusion_rows[j]

            mono_mm = to_float(mono_row, args.mono_distance_col)
            fused_mm = to_float(fusion_row, args.fusion_distance_col)

            if mono_mm is None or fused_mm is None:
                mono_row["mono_distance_mm_orig"] = mono_row.get(args.mono_distance_col, "")
                mono_row["mono_cam_x_m_orig"] = mono_row.get(args.mono_x_col, "")
                mono_row["mono_cam_y_m_orig"] = mono_row.get(args.mono_y_col, "")
                mono_row["mono_cam_z_m_orig"] = mono_row.get(args.mono_z_col, "")
                mono_row["fusion_distance_mm"] = ""
                mono_row["depth_distance_mm_est"] = ""
                mono_row["depth_weight_from_est"] = ""
                mono_row["mono_weight_from_est"] = ""
                mono_row["depth_cam_x_m_est"] = ""
                mono_row["depth_cam_y_m_est"] = ""
                mono_row["depth_cam_z_m_est"] = ""
                mono_row["pair_index"] = f"mono:{i}->fusion:{j}"
                mono_row["invert_note"] = "缺少distance_mm，无法反算"
                writer.writerow(mono_row)
                continue

            depth_mm_est = invert_depth_from_fused(
                mono_mm=mono_mm,
                fused_mm=fused_mm,
                near_mm=args.near_mm,
                far_mm=args.far_mm,
                w_min=args.w_min,
                w_max=args.w_max,
                gamma=args.gamma,
                depth_min_mm=args.depth_min_mm,
                depth_max_mm=args.depth_max_mm,
            )

            w_depth = depth_weight(
                depth_mm_est,
                args.near_mm,
                args.far_mm,
                args.w_min,
                args.w_max,
                args.gamma,
            )
            w_mono = 1.0 - w_depth

            ratio = depth_mm_est / max(1e-6, mono_mm)

            mono_x = to_float(mono_row, args.mono_x_col)
            mono_y = to_float(mono_row, args.mono_y_col)
            mono_z = to_float(mono_row, args.mono_z_col)

            depth_x = mono_x * ratio if mono_x is not None else None
            depth_y = mono_y * ratio if mono_y is not None else None
            depth_z = mono_z * ratio if mono_z is not None else depth_mm_est / 1000.0

            # 保留单目原值
            mono_row["mono_distance_mm_orig"] = mono_row.get(args.mono_distance_col, "")
            mono_row["mono_cam_x_m_orig"] = mono_row.get(args.mono_x_col, "")
            mono_row["mono_cam_y_m_orig"] = mono_row.get(args.mono_y_col, "")
            mono_row["mono_cam_z_m_orig"] = mono_row.get(args.mono_z_col, "")

            # 用深度反算值覆盖主列
            mono_row[args.mono_distance_col] = f"{depth_mm_est:.6f}"
            if depth_x is not None:
                mono_row[args.mono_x_col] = f"{depth_x:.6f}"
            if depth_y is not None:
                mono_row[args.mono_y_col] = f"{depth_y:.6f}"
            if depth_z is not None:
                mono_row[args.mono_z_col] = f"{depth_z:.6f}"

            # 重新计算 yaw/pitch
            if depth_x is not None and depth_z is not None and depth_z != 0:
                mono_row["yaw_deg"] = f"{math.degrees(math.atan2(depth_x, depth_z)):.4f}"
            if depth_y is not None and depth_z is not None and depth_z != 0:
                mono_row["pitch_deg"] = f"{math.degrees(math.atan2(depth_y, depth_z)):.4f}"

            mono_row["fusion_distance_mm"] = f"{fused_mm:.6f}"
            mono_row["depth_distance_mm_est"] = f"{depth_mm_est:.6f}"
            mono_row["depth_weight_from_est"] = f"{w_depth:.6f}"
            mono_row["mono_weight_from_est"] = f"{w_mono:.6f}"
            mono_row["depth_cam_x_m_est"] = f"{depth_x:.6f}" if depth_x is not None else ""
            mono_row["depth_cam_y_m_est"] = f"{depth_y:.6f}" if depth_y is not None else ""
            mono_row["depth_cam_z_m_est"] = f"{depth_z:.6f}" if depth_z is not None else ""
            mono_row["pair_index"] = f"mono:{i}->fusion:{j}"
            mono_row["invert_note"] = (
                "按索引配对反算" if args.pair_mode == "index" else "按帧进度比例配对反算"
            )

            writer.writerow(mono_row)

    print(f"[OK] 反算完成，输出: {out_path}")
    print(
        f"[INFO] 配对模式: {args.pair_mode} | 输出行数: {mono_count} | "
        f"mono_rows={mono_count} fusion_rows={fusion_count}"
    )


if __name__ == "__main__":
    main()
