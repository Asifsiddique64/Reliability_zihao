#!/usr/bin/env bash
# Run from: BEVFUSION/bevfusion (same as your 25% command).
set -euo pipefail

ANN_DIR=/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/pkls/camera_only
OUT_DIR=/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/results/bevfusion/camera/compressed

echo ">>> Clean val — 40% structured pruned (tp_cam_only_backbone_40pct_full_model.pt + Cam_40_5epo/epoch_5.pth)"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml \
  pretrained/Pruned/camera/tp_cam_only_backbone_40pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Cam_40_5epo/epoch_5.pth \
  --out "${OUT_DIR}/bevfusion_cam_original_40pct.pkl" \
  --camera-indices 0 1 2 3 \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ "data.test.ann_file=${ANN_DIR}/val6019_camera_only_original.pkl"

echo ">>> Clean val — 50% structured pruned (tp_cam_only_backbone_50pct_full_model.pt + Cam_50_5epo_1elr5/epoch_5.pth), image 240x700"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml \
  pretrained/Pruned/camera/tp_cam_only_backbone_50pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Cam_50_5epo_1elr5/epoch_5.pth \
  --out "${OUT_DIR}/bevfusion_cam_original_50pct.pkl" \
  --camera-indices 0 1 2 3 \
  --image-size 240 700 \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ "data.test.ann_file=${ANN_DIR}/val6019_camera_only_original.pkl"

# --- Corrupted ann sets: compression level 1 = 25% / 5 cams; 2 = 40% / 4 cams; 3 = 50% / 4 cams @ 240x700 ---

echo ">>> SNOW ann — compression level 1 — 25% (tp_cam_only_backbone_25pct_full_model.pt + Cam_25_5epo/epoch_5.pth)"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml \
  pretrained/Pruned/camera/tp_cam_only_backbone_25pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Cam_25_5epo/epoch_5.pth \
  --out "${OUT_DIR}/bevfusion_cam_snow_compression_L1_25pct.pkl" \
  --camera-indices 0 1 2 3 4 \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ "data.test.ann_file=${ANN_DIR}/val6019_camera_only_snow.pkl"

echo ">>> SNOW ann — compression level 2 — 40% (tp_cam_only_backbone_40pct_full_model.pt + Cam_40_5epo/epoch_5.pth)"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml \
  pretrained/Pruned/camera/tp_cam_only_backbone_40pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Cam_40_5epo/epoch_5.pth \
  --out "${OUT_DIR}/bevfusion_cam_snow_compression_L2_40pct.pkl" \
  --camera-indices 0 1 2 3 \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ "data.test.ann_file=${ANN_DIR}/val6019_camera_only_snow.pkl"

echo ">>> SNOW ann — compression level 3 — 50% (tp_cam_only_backbone_50pct_full_model.pt + Cam_50_5epo_1elr5/epoch_5.pth)"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml \
  pretrained/Pruned/camera/tp_cam_only_backbone_50pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Cam_50_5epo_1elr5/epoch_5.pth \
  --out "${OUT_DIR}/bevfusion_cam_snow_compression_L3_50pct.pkl" \
  --camera-indices 0 1 2 3 \
  --image-size 240 700 \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ "data.test.ann_file=${ANN_DIR}/val6019_camera_only_snow.pkl"

echo ">>> MOTION BLUR ann — compression level 1 — 25% (tp_cam_only_backbone_25pct_full_model.pt + Cam_25_5epo/epoch_5.pth)"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml \
  pretrained/Pruned/camera/tp_cam_only_backbone_25pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Cam_25_5epo/epoch_5.pth \
  --out "${OUT_DIR}/bevfusion_cam_motion_blur_compression_L1_25pct.pkl" \
  --camera-indices 0 1 2 3 4 \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ "data.test.ann_file=${ANN_DIR}/val6019_camera_only_motion_blur.pkl"

echo ">>> MOTION BLUR ann — compression level 2 — 40% (tp_cam_only_backbone_40pct_full_model.pt + Cam_40_5epo/epoch_5.pth)"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml \
  pretrained/Pruned/camera/tp_cam_only_backbone_40pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Cam_40_5epo/epoch_5.pth \
  --out "${OUT_DIR}/bevfusion_cam_motion_blur_compression_L2_40pct.pkl" \
  --camera-indices 0 1 2 3 \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ "data.test.ann_file=${ANN_DIR}/val6019_camera_only_motion_blur.pkl"

echo ">>> MOTION BLUR ann — compression level 3 — 50% (tp_cam_only_backbone_50pct_full_model.pt + Cam_50_5epo_1elr5/epoch_5.pth)"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml \
  pretrained/Pruned/camera/tp_cam_only_backbone_50pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Cam_50_5epo_1elr5/epoch_5.pth \
  --out "${OUT_DIR}/bevfusion_cam_motion_blur_compression_L3_50pct.pkl" \
  --camera-indices 0 1 2 3 \
  --image-size 240 700 \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ "data.test.ann_file=${ANN_DIR}/val6019_camera_only_motion_blur.pkl"

echo ">>> FOG ann — compression level 1 — 25% (tp_cam_only_backbone_25pct_full_model.pt + Cam_25_5epo/epoch_5.pth)"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml \
  pretrained/Pruned/camera/tp_cam_only_backbone_25pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Cam_25_5epo/epoch_5.pth \
  --out "${OUT_DIR}/bevfusion_cam_fog_compression_L1_25pct.pkl" \
  --camera-indices 0 1 2 3 4 \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ "data.test.ann_file=${ANN_DIR}/val6019_camera_only_fog.pkl"

echo ">>> FOG ann — compression level 2 — 40% (tp_cam_only_backbone_40pct_full_model.pt + Cam_40_5epo/epoch_5.pth)"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml \
  pretrained/Pruned/camera/tp_cam_only_backbone_40pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Cam_40_5epo/epoch_5.pth \
  --out "${OUT_DIR}/bevfusion_cam_fog_compression_L2_40pct.pkl" \
  --camera-indices 0 1 2 3 \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ "data.test.ann_file=${ANN_DIR}/val6019_camera_only_fog.pkl"

echo ">>> FOG ann — compression level 3 — 50% (tp_cam_only_backbone_50pct_full_model.pt + Cam_50_5epo_1elr5/epoch_5.pth)"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml \
  pretrained/Pruned/camera/tp_cam_only_backbone_50pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Cam_50_5epo_1elr5/epoch_5.pth \
  --out "${OUT_DIR}/bevfusion_cam_fog_compression_L3_50pct.pkl" \
  --camera-indices 0 1 2 3 \
  --image-size 240 700 \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ "data.test.ann_file=${ANN_DIR}/val6019_camera_only_fog.pkl"

echo ">>> LOW ILLUMINATION ann — compression level 1 — 25% (tp_cam_only_backbone_25pct_full_model.pt + Cam_25_5epo/epoch_5.pth)"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml \
  pretrained/Pruned/camera/tp_cam_only_backbone_25pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Cam_25_5epo/epoch_5.pth \
  --out "${OUT_DIR}/bevfusion_cam_low_illumination_compression_L1_25pct.pkl" \
  --camera-indices 0 1 2 3 4 \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ "data.test.ann_file=${ANN_DIR}/val6019_camera_only_low_illumination.pkl"

echo ">>> LOW ILLUMINATION ann — compression level 2 — 40% (tp_cam_only_backbone_40pct_full_model.pt + Cam_40_5epo/epoch_5.pth)"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml \
  pretrained/Pruned/camera/tp_cam_only_backbone_40pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Cam_40_5epo/epoch_5.pth \
  --out "${OUT_DIR}/bevfusion_cam_low_illumination_compression_L2_40pct.pkl" \
  --camera-indices 0 1 2 3 \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ "data.test.ann_file=${ANN_DIR}/val6019_camera_only_low_illumination.pkl"

echo ">>> LOW ILLUMINATION ann — compression level 3 — 50% (tp_cam_only_backbone_50pct_full_model.pt + Cam_50_5epo_1elr5/epoch_5.pth)"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml \
  pretrained/Pruned/camera/tp_cam_only_backbone_50pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Cam_50_5epo_1elr5/epoch_5.pth \
  --out "${OUT_DIR}/bevfusion_cam_low_illumination_compression_L3_50pct.pkl" \
  --camera-indices 0 1 2 3 \
  --image-size 240 700 \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ "data.test.ann_file=${ANN_DIR}/val6019_camera_only_low_illumination.pkl"
