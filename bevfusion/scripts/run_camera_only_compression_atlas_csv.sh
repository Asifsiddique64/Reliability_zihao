#!/usr/bin/env bash
# Run from: BEVFUSION/bevfusion. Pairs each result pkl from run_camera_only_compression.sh with its ann pkl.
set -euo pipefail

ANN_DIR=/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/pkls/camera_only
RESULTS_DIR=/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/results/bevfusion/camera/compressed
ATLAS_DIR=/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/atlas_csvs/bevfusion/camera/compressed

echo ">>> ATLAS CSV — clean original + 25% results"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_original_25pct.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_original.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_cam_original_25pct_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — clean original + 40% results"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_original_40pct.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_original.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_cam_original_40pct_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — clean original + 50% results"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_original_50pct.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_original.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_cam_original_50pct_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — snow L1 / 25pct"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_snow_compression_L1_25pct.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_snow.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_cam_snow_compression_L1_25pct_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — snow L2 / 40pct"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_snow_compression_L2_40pct.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_snow.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_cam_snow_compression_L2_40pct_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — snow L3 / 50pct"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_snow_compression_L3_50pct.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_snow.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_cam_snow_compression_L3_50pct_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — motion_blur L1 / 25pct"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_motion_blur_compression_L1_25pct.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_motion_blur.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_cam_motion_blur_compression_L1_25pct_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — motion_blur L2 / 40pct"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_motion_blur_compression_L2_40pct.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_motion_blur.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_cam_motion_blur_compression_L2_40pct_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — motion_blur L3 / 50pct"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_motion_blur_compression_L3_50pct.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_motion_blur.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_cam_motion_blur_compression_L3_50pct_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — fog L1 / 25pct"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_fog_compression_L1_25pct.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_fog.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_cam_fog_compression_L1_25pct_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — fog L2 / 40pct"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_fog_compression_L2_40pct.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_fog.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_cam_fog_compression_L2_40pct_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — fog L3 / 50pct"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_fog_compression_L3_50pct.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_fog.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_cam_fog_compression_L3_50pct_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — low_illumination L1 / 25pct"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_low_illumination_compression_L1_25pct.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_low_illumination.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_cam_low_illumination_compression_L1_25pct_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — low_illumination L2 / 40pct"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_low_illumination_compression_L2_40pct.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_low_illumination.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_cam_low_illumination_compression_L2_40pct_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — low_illumination L3 / 50pct"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_low_illumination_compression_L3_50pct.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_low_illumination.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_cam_low_illumination_compression_L3_50pct_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005
