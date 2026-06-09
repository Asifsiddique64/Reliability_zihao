#!/usr/bin/env bash
# Run from: BEVFUSION/bevfusion.
# LiDAR-only decoder-pruned voxelnet: *_full_model.pt + runs/Lid_* fine-tunes, then Atlas CSV (iou 0.005).
# Active runs: lidar-new_sv1 + sv2 only. Previous lidar-original + sv3 preserved below as comments.
set -euo pipefail

CONFIG=configs/nuscenes/det/transfusion/secfpn/lidar/voxelnet_0p075.yaml

ANN_DIR=/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/pkls/lidar_only
RESULTS_DIR=/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/results/bevfusion/lidar_new/compressed

# =====================================================================
# 10% decoder pruned — sv1 / sv2
# =====================================================================

echo ">>> [eval] lidar decoder 10% | ann lidar-new_sv1"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  "${CONFIG}" \
  pretrained/Pruned/lidar/tp6_lidar_decoder_only_10pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Lid_10_5epo_2/epoch_5.pth \
  --out "${RESULTS_DIR}/bevfusion_lidar_decoder_10pct_lidar-new_sv1.pkl" \
  --cfg-options \
    data.test.dataset_root=/scratch/Nuscenes \
    "data.test.ann_file=${ANN_DIR}/val_eval_6019_lidar_new_sv1.pkl" \
    model.encoders.lidar.voxelize.max_num_points=8 \
    model.heads.object.num_proposals=180

echo ">>> [atlas] lidar decoder 10% | lidar-new_sv1"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_lidar_decoder_10pct_lidar-new_sv1.pkl" \
  --ann-file "${ANN_DIR}/val_eval_6019_lidar_new_sv1.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${RESULTS_DIR}/bevfusion_lidar_decoder_10pct_lidar-new_sv1_atlas.csv" \
  --model-tag bevfusion_lidar \
  --include-lidar-filename \
  --iou-threshold 0.005

echo ">>> [eval] lidar decoder 10% | ann lidar-new_sv2"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  "${CONFIG}" \
  pretrained/Pruned/lidar/tp6_lidar_decoder_only_10pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Lid_10_5epo_2/epoch_5.pth \
  --out "${RESULTS_DIR}/bevfusion_lidar_decoder_10pct_lidar-new_sv2.pkl" \
  --cfg-options \
    data.test.dataset_root=/scratch/Nuscenes \
    "data.test.ann_file=${ANN_DIR}/val_eval_6019_lidar_new_sv2.pkl" \
    model.encoders.lidar.voxelize.max_num_points=8 \
    model.heads.object.num_proposals=180

echo ">>> [atlas] lidar decoder 10% | lidar-new_sv2"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_lidar_decoder_10pct_lidar-new_sv2.pkl" \
  --ann-file "${ANN_DIR}/val_eval_6019_lidar_new_sv2.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${RESULTS_DIR}/bevfusion_lidar_decoder_10pct_lidar-new_sv2_atlas.csv" \
  --model-tag bevfusion_lidar \
  --include-lidar-filename \
  --iou-threshold 0.005

# =====================================================================
# 25% decoder pruned — sv1 / sv2
# =====================================================================

echo ">>> [eval] lidar decoder 25% | ann lidar-new_sv1"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  "${CONFIG}" \
  pretrained/Pruned/lidar/tp6_lidar_decoder_only_25pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Lid_25_5epo_2/epoch_5.pth \
  --out "${RESULTS_DIR}/bevfusion_lidar_decoder_25pct_lidar-new_sv1.pkl" \
  --cfg-options \
    data.test.dataset_root=/scratch/Nuscenes \
    "data.test.ann_file=${ANN_DIR}/val_eval_6019_lidar_new_sv1.pkl" \
    model.encoders.lidar.voxelize.max_num_points=4 \
    model.heads.object.num_proposals=160

echo ">>> [atlas] lidar decoder 25% | lidar-new_sv1"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_lidar_decoder_25pct_lidar-new_sv1.pkl" \
  --ann-file "${ANN_DIR}/val_eval_6019_lidar_new_sv1.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${RESULTS_DIR}/bevfusion_lidar_decoder_25pct_lidar-new_sv1_atlas.csv" \
  --model-tag bevfusion_lidar \
  --include-lidar-filename \
  --iou-threshold 0.005

echo ">>> [eval] lidar decoder 25% | ann lidar-new_sv2"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  "${CONFIG}" \
  pretrained/Pruned/lidar/tp6_lidar_decoder_only_25pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Lid_25_5epo_2/epoch_5.pth \
  --out "${RESULTS_DIR}/bevfusion_lidar_decoder_25pct_lidar-new_sv2.pkl" \
  --cfg-options \
    data.test.dataset_root=/scratch/Nuscenes \
    "data.test.ann_file=${ANN_DIR}/val_eval_6019_lidar_new_sv2.pkl" \
    model.encoders.lidar.voxelize.max_num_points=4 \
    model.heads.object.num_proposals=160

echo ">>> [atlas] lidar decoder 25% | lidar-new_sv2"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_lidar_decoder_25pct_lidar-new_sv2.pkl" \
  --ann-file "${ANN_DIR}/val_eval_6019_lidar_new_sv2.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${RESULTS_DIR}/bevfusion_lidar_decoder_25pct_lidar-new_sv2_atlas.csv" \
  --model-tag bevfusion_lidar \
  --include-lidar-filename \
  --iou-threshold 0.005

# =====================================================================
# 50% decoder pruned — sv1 / sv2
# =====================================================================

echo ">>> [eval] lidar decoder 50% | ann lidar-new_sv1"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  "${CONFIG}" \
  pretrained/Pruned/lidar/tp95_lidar_decoder_only_50pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Lid_50_20epo_1e5lr/epoch_20.pth \
  --out "${RESULTS_DIR}/bevfusion_lidar_decoder_50pct_lidar-new_sv1.pkl" \
  --cfg-options \
    data.test.dataset_root=/scratch/Nuscenes \
    "data.test.ann_file=${ANN_DIR}/val_eval_6019_lidar_new_sv1.pkl" \
    model.encoders.lidar.voxelize.max_num_points=1 \
    model.heads.object.num_proposals=150

echo ">>> [atlas] lidar decoder 50% | lidar-new_sv1"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_lidar_decoder_50pct_lidar-new_sv1.pkl" \
  --ann-file "${ANN_DIR}/val_eval_6019_lidar_new_sv1.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${RESULTS_DIR}/bevfusion_lidar_decoder_50pct_lidar-new_sv1_atlas.csv" \
  --model-tag bevfusion_lidar \
  --include-lidar-filename \
  --iou-threshold 0.005

echo ">>> [eval] lidar decoder 50% | ann lidar-new_sv2"
python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  "${CONFIG}" \
  pretrained/Pruned/lidar/tp95_lidar_decoder_only_50pct_full_model.pt \
  --structured-pruned \
  --checkpoint runs/Lid_50_20epo_1e5lr/epoch_20.pth \
  --out "${RESULTS_DIR}/bevfusion_lidar_decoder_50pct_lidar-new_sv2.pkl" \
  --cfg-options \
    data.test.dataset_root=/scratch/Nuscenes \
    "data.test.ann_file=${ANN_DIR}/val_eval_6019_lidar_new_sv2.pkl" \
    model.encoders.lidar.voxelize.max_num_points=1 \
    model.heads.object.num_proposals=150

echo ">>> [atlas] lidar decoder 50% | lidar-new_sv2"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_lidar_decoder_50pct_lidar-new_sv2.pkl" \
  --ann-file "${ANN_DIR}/val_eval_6019_lidar_new_sv2.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${RESULTS_DIR}/bevfusion_lidar_decoder_50pct_lidar-new_sv2_atlas.csv" \
  --model-tag bevfusion_lidar \
  --include-lidar-filename \
  --iou-threshold 0.005

#
# =====================================================================
# PRESERVED (commented): lidar-original + lidar-new_sv3 — uncomment to re-run
# =====================================================================
#
# --- 10% / original ---
# echo ">>> [eval] lidar decoder 10% | ann lidar-original"
# python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/lidar/tp6_lidar_decoder_only_10pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint runs/Lid_10_5epo_2/epoch_5.pth \
#   --out "${RESULTS_DIR}/bevfusion_lidar_decoder_10pct_lidar-original.pkl" \
#   --cfg-options \
#     data.test.dataset_root=/scratch/Nuscenes \
#     "data.test.ann_file=${ANN_DIR}/val_eval_6019_lidar_original.pkl" \
#     model.encoders.lidar.voxelize.max_num_points=8 \
#     model.heads.object.num_proposals=180
# echo ">>> [atlas] lidar decoder 10% | lidar-original"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_lidar_decoder_10pct_lidar-original.pkl" \
#   --ann-file "${ANN_DIR}/val_eval_6019_lidar_original.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${RESULTS_DIR}/bevfusion_lidar_decoder_10pct_lidar-original_atlas.csv" \
#   --model-tag bevfusion_lidar \
#   --include-lidar-filename \
#   --iou-threshold 0.005

# --- 10% / sv3 ---
# echo ">>> [eval] lidar decoder 10% | ann lidar-new_sv3"
# python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/lidar/tp6_lidar_decoder_only_10pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint runs/Lid_10_5epo_2/epoch_5.pth \
#   --out "${RESULTS_DIR}/bevfusion_lidar_decoder_10pct_lidar-new_sv3.pkl" \
#   --cfg-options \
#     data.test.dataset_root=/scratch/Nuscenes \
#     "data.test.ann_file=${ANN_DIR}/val_eval_6019_lidar_new_sv3.pkl" \
#     model.encoders.lidar.voxelize.max_num_points=8 \
#     model.heads.object.num_proposals=180
# echo ">>> [atlas] lidar decoder 10% | lidar-new_sv3"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_lidar_decoder_10pct_lidar-new_sv3.pkl" \
#   --ann-file "${ANN_DIR}/val_eval_6019_lidar_new_sv3.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${RESULTS_DIR}/bevfusion_lidar_decoder_10pct_lidar-new_sv3_atlas.csv" \
#   --model-tag bevfusion_lidar \
#   --include-lidar-filename \
#   --iou-threshold 0.005

# --- 25% / original ---
# echo ">>> [eval] lidar decoder 25% | ann lidar-original"
# python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/lidar/tp6_lidar_decoder_only_25pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint runs/Lid_25_5epo_2/epoch_5.pth \
#   --out "${RESULTS_DIR}/bevfusion_lidar_decoder_25pct_lidar-original.pkl" \
#   --cfg-options \
#     data.test.dataset_root=/scratch/Nuscenes \
#     "data.test.ann_file=${ANN_DIR}/val_eval_6019_lidar_original.pkl" \
#     model.encoders.lidar.voxelize.max_num_points=4 \
#     model.heads.object.num_proposals=160
# echo ">>> [atlas] lidar decoder 25% | lidar-original"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_lidar_decoder_25pct_lidar-original.pkl" \
#   --ann-file "${ANN_DIR}/val_eval_6019_lidar_original.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${RESULTS_DIR}/bevfusion_lidar_decoder_25pct_lidar-original_atlas.csv" \
#   --model-tag bevfusion_lidar \
#   --include-lidar-filename \
#   --iou-threshold 0.005

# --- 25% / sv3 ---
# echo ">>> [eval] lidar decoder 25% | ann lidar-new_sv3"
# python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/lidar/tp6_lidar_decoder_only_25pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint runs/Lid_25_5epo_2/epoch_5.pth \
#   --out "${RESULTS_DIR}/bevfusion_lidar_decoder_25pct_lidar-new_sv3.pkl" \
#   --cfg-options \
#     data.test.dataset_root=/scratch/Nuscenes \
#     "data.test.ann_file=${ANN_DIR}/val_eval_6019_lidar_new_sv3.pkl" \
#     model.encoders.lidar.voxelize.max_num_points=4 \
#     model.heads.object.num_proposals=160
# echo ">>> [atlas] lidar decoder 25% | lidar-new_sv3"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_lidar_decoder_25pct_lidar-new_sv3.pkl" \
#   --ann-file "${ANN_DIR}/val_eval_6019_lidar_new_sv3.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${RESULTS_DIR}/bevfusion_lidar_decoder_25pct_lidar-new_sv3_atlas.csv" \
#   --model-tag bevfusion_lidar \
#   --include-lidar-filename \
#   --iou-threshold 0.005

# --- 50% / original ---
# echo ">>> [eval] lidar decoder 50% | ann lidar-original"
# python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/lidar/tp95_lidar_decoder_only_50pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint runs/Lid_50_20epo_1e5lr/epoch_20.pth \
#   --out "${RESULTS_DIR}/bevfusion_lidar_decoder_50pct_lidar-original.pkl" \
#   --cfg-options \
#     data.test.dataset_root=/scratch/Nuscenes \
#     "data.test.ann_file=${ANN_DIR}/val_eval_6019_lidar_original.pkl" \
#     model.encoders.lidar.voxelize.max_num_points=1 \
#     model.heads.object.num_proposals=150
# echo ">>> [atlas] lidar decoder 50% | lidar-original"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_lidar_decoder_50pct_lidar-original.pkl" \
#   --ann-file "${ANN_DIR}/val_eval_6019_lidar_original.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${RESULTS_DIR}/bevfusion_lidar_decoder_50pct_lidar-original_atlas.csv" \
#   --model-tag bevfusion_lidar \
#   --include-lidar-filename \
#   --iou-threshold 0.005

# --- 50% / sv3 ---
# echo ">>> [eval] lidar decoder 50% | ann lidar-new_sv3"
# python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/lidar/tp95_lidar_decoder_only_50pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint runs/Lid_50_20epo_1e5lr/epoch_20.pth \
#   --out "${RESULTS_DIR}/bevfusion_lidar_decoder_50pct_lidar-new_sv3.pkl" \
#   --cfg-options \
#     data.test.dataset_root=/scratch/Nuscenes \
#     "data.test.ann_file=${ANN_DIR}/val_eval_6019_lidar_new_sv3.pkl" \
#     model.encoders.lidar.voxelize.max_num_points=1 \
#     model.heads.object.num_proposals=150
# echo ">>> [atlas] lidar decoder 50% | lidar-new_sv3"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_lidar_decoder_50pct_lidar-new_sv3.pkl" \
#   --ann-file "${ANN_DIR}/val_eval_6019_lidar_new_sv3.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${RESULTS_DIR}/bevfusion_lidar_decoder_50pct_lidar-new_sv3_atlas.csv" \
#   --model-tag bevfusion_lidar \
#   --include-lidar-filename \
#   --iou-threshold 0.005
