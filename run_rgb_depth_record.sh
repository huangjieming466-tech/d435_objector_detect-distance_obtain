#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${1:-$HOME/d435_recordings}"
FILE_PREFIX="${FILE_PREFIX:-d435}"
RECORD_FPS="${RECORD_FPS:-30.0}"

cleanup() {
  if [[ -n "${RECORDER_PID:-}" ]]; then
    kill "${RECORDER_PID}" 2>/dev/null || true
  fi
  if [[ -n "${CAMERA_PID:-}" ]]; then
    kill "${CAMERA_PID}" 2>/dev/null || true
  fi
}

trap cleanup EXIT INT TERM

mkdir -p "${OUTPUT_DIR}"

source /opt/ros/humble/setup.bash

if [[ -f "${WORKSPACE_DIR}/install/setup.bash" ]]; then
  source "${WORKSPACE_DIR}/install/setup.bash"
fi

echo "[1/2] 启动 RealSense D435 驱动..."
ros2 launch realsense2_camera rs_launch.py \
  depth_module.depth_profile:=640x480x30 \
  rgb_camera.color_profile:=640x480x30 \
  enable_sync:=true \
  align_depth.enable:=true &
CAMERA_PID=$!

sleep 5

echo "[2/2] 启动 RGB/Depth 录制节点..."
ros2 run d435_detector rgb_depth_recorder_node --ros-args \
  -p output_dir:="${OUTPUT_DIR}" \
  -p file_prefix:="${FILE_PREFIX}" \
  -p fps:="${RECORD_FPS}"
