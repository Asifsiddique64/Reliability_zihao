#!/usr/bin/env bash
# Run from: BEVFUSION/bevfusion. Pairs each result pkl from run_val6019_camera_new_eval.sh with its ann pkl.
set -euo pipefail

ANN_DIR=/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/pkls/camera_only
RESULTS_DIR=/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/results/bevfusion/camera_new
ATLAS_DIR=/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/atlas_csvs/bevfusion/camera_new

mkdir -p "${ATLAS_DIR}"

# echo ">>> ATLAS CSV — fog_new"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/val6019_camera_only_fog_new_result.pkl" \
#   --ann-file "${ANN_DIR}/val6019_camera_only_fog_new.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${ATLAS_DIR}/val6019_camera_only_fog_new_atlas.csv" \
#   --model-tag bevfusion_camera \
#   --include-camera-filename \
#   --iou-threshold 0.005

echo ">>> ATLAS CSV — frost_new"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/val6019_camera_only_frost_new_result.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_frost_new.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/val6019_camera_only_frost_new_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — glass_blur_new"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/val6019_camera_only_glass_blur_new_result.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_glass_blur_new.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/val6019_camera_only_glass_blur_new_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — impulse_noise_new"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/val6019_camera_only_impulse_noise_new_result.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_impulse_noise_new.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/val6019_camera_only_impulse_noise_new_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — low_illumination_new"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/val6019_camera_only_low_illumination_new_result.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_low_illumination_new.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/val6019_camera_only_low_illumination_new_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — motion_blur_new"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/val6019_camera_only_motion_blur_new_result.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_motion_blur_new.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/val6019_camera_only_motion_blur_new_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> ATLAS CSV — snow_new"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/val6019_camera_only_snow_new_result.pkl" \
  --ann-file "${ANN_DIR}/val6019_camera_only_snow_new.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/val6019_camera_only_snow_new_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo "All done. Outputs in: ${ATLAS_DIR}"
