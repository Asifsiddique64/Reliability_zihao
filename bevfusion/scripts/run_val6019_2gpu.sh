#!/bin/bash
set -eo pipefail

# Run all 12 val6019 inferences sequentially, each with 2 GPUs.
# Run this script from BEVFusion repo root, or set BEVFUSION_ROOT below.

BEVFUSION_ROOT="/home/asif64/BEVFUSION/bevfusion"
RESULT_DIR="/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/results"
PKL_ROOT="/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/pkls"
NUSC_ROOT="/scratch/Nuscenes"

CAM_CFG="configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml"
CAM_CKPT="pretrained/camera-only-det.pth"

FUS_CFG="configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml"
FUS_CKPT="pretrained/bevfusion-det.pth"

# Update to your lidar-only checkpoint path if different.
LID_CFG="configs/nuscenes/det/transfusion/secfpn/lidar/voxelnet_0p075.yaml"
LID_CKPT="pretrained/lidar-only-det.pth"



# echo "Starting camera-only runs (np=2)..."
# for name in \
#   val6019_camera_only_original \
#   val6019_camera_only_fog \
#   val6019_camera_only_frost \
#   val6019_camera_only_glass_blur \
#   val6019_camera_only_impulse_noise \
#   val6019_camera_only_low_illumination \
#   val6019_camera_only_motion_blur \
#   val6019_camera_only_snow
#  do
#   echo "=== [$name] ==="
#   torchpack dist-run -np 2 python tools/test.py "$CAM_CFG" "$CAM_CKPT" \
#     --eval bbox \
#     --out "$RESULT_DIR/${name}_result.pkl" \
#     --cfg-options \
#       data.test.dataset_root="$NUSC_ROOT" \
#       data.test.ann_file="$PKL_ROOT/camera_only/${name}.pkl"
#  done

# echo "Starting fusion runs (np=2)..."
# for name in \
#   val6019_fusion_cam-fog_lidar-fog_sev1 \
#   val6019_fusion_cam-fog_lidar-fog_sev2 \
#   val6019_fusion_cam-fog_lidar-fog_sev3 \
#   val6019_fusion_cam-original_lidar-original
#  do
#   echo "=== [$name] ==="
#   torchpack dist-run -np 2 python tools/test.py "$FUS_CFG" "$FUS_CKPT" \
#     --eval bbox \
#     --out "$RESULT_DIR/${name}_result.pkl" \
#     --cfg-options \
#       data.test.dataset_root="$NUSC_ROOT" \
#       data.test.ann_file="$PKL_ROOT/fusion/${name}.pkl"
#  done

echo "Starting lidar-only runs (np=2)..."
for name in \
  val_eval_6019_lidar_original \
  val_eval_6019_lidar_fog_sev1 \
  val_eval_6019_lidar_fog_sev2 \
  val_eval_6019_lidar_fog_sev3
 do
  echo "=== [$name] ==="
  torchpack dist-run -np 2 python tools/test.py "$LID_CFG" "$LID_CKPT" \
    --eval bbox \
    --out "$RESULT_DIR/${name}_result.pkl" \
    --cfg-options \
      data.test.dataset_root="$NUSC_ROOT" \
      data.test.ann_file="$PKL_ROOT/lidar_only/${name}.pkl"
 done

echo "All runs completed. Outputs in: $RESULT_DIR"
