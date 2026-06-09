#!/usr/bin/env bash
# Run from: BEVFUSION/bevfusion.
# eval_input_pruning_structured.py (--structured-pruned): tp_cam_neck *_full_model.pt + FusCN fine-tunes.
# L1/L2/L3 matches compression table (cams | dbound spacing | voxel max_num_points).
# Multi-GPU: torchpack dist-run -np 2 and --launcher pytorch.
set -euo pipefail

CONFIG=configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml

ANN_DIR=/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/pkls/fusion
RESULTS_DIR=/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/results/bevfusion/fusion_new/compressed/
ATLAS_DIR=/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/atlas_csvs/bevfusion/fusion_new/compressed/

FT25=runs/FusCN_25_5epo_1e5lr/epoch_5.pth
FT50=runs/FusCN_50_5epo_1e5lr/epoch_5.pth
FT75=runs/FusCN_75_5epo_1e5lr/epoch_5.pth


# # =====================================================================
# # cam-original_lidar-original
# # =====================================================================
# echo ">>> [eval] BEV fusion L1 (25%) + table params | cam-original_lidar-original"
# torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/fusion/tp_cam_neck_25pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint "${FT25}" \
#   --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-original_lidar-original.pkl" \
#   --camera-indices 0 1 2 3 \
#   --launcher pytorch \
#   --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
#     "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-original_lidar-original.pkl" \
#     model.encoders.lidar.voxelize.max_num_points=8

# echo ">>> [atlas] L1 | cam-original_lidar-original"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-original_lidar-original.pkl" \
#   --ann-file "${ANN_DIR}/val6019_fusion_cam-original_lidar-original.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-original_lidar-original_atlas.csv" \
#   --model-tag bevfusion_fusion \
#   --include-camera-filename \
#   --include-lidar-filename \
#   --iou-threshold 0.005

# echo ">>> [eval] BEV fusion L2 (50%) + table params | cam-original_lidar-original"
# torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/fusion/tp_cam_neck_50pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint "${FT50}" \
#   --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-original_lidar-original.pkl" \
#   --camera-indices 0 1 \
#   --launcher pytorch \
#   --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
#     "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-original_lidar-original.pkl" \
#     'model.encoders.camera.vtransform.dbound=[1.0,60.0,4.0]' \
#     model.encoders.lidar.voxelize.max_num_points=4

# echo ">>> [atlas] L2 | cam-original_lidar-original"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-original_lidar-original.pkl" \
#   --ann-file "${ANN_DIR}/val6019_fusion_cam-original_lidar-original.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-original_lidar-original_atlas.csv" \
#   --model-tag bevfusion_fusion \
#   --include-camera-filename \
#   --include-lidar-filename \
#   --iou-threshold 0.005

# echo ">>> [eval] BEV fusion L3 (75%) + table params | cam-original_lidar-original"
# torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/fusion/tp_cam_neck_75pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint "${FT75}" \
#   --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-original_lidar-original.pkl" \
#   --camera-indices 0 \
#   --launcher pytorch \
#   --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
#     "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-original_lidar-original.pkl" \
#     'model.encoders.camera.vtransform.dbound=[1.0,60.0,20.0]' \
#     model.encoders.lidar.voxelize.max_num_points=1

# echo ">>> [atlas] L3 | cam-original_lidar-original"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-original_lidar-original.pkl" \
#   --ann-file "${ANN_DIR}/val6019_fusion_cam-original_lidar-original.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-original_lidar-original_atlas.csv" \
#   --model-tag bevfusion_fusion \
#   --include-camera-filename \
#   --include-lidar-filename \
#   --iou-threshold 0.005


# # =====================================================================
# # cam-fog_lidar-new_sv3
# # =====================================================================
# echo ">>> [eval] BEV fusion L1 (25%) + table params | cam-fog_lidar-new_sv3"
# torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/fusion/tp_cam_neck_25pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint "${FT25}" \
#   --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-fog_lidar-new_sv3.pkl" \
#   --camera-indices 0 1 2 3 \
#   --launcher pytorch \
#   --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
#     "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv3.pkl" \
#     model.encoders.lidar.voxelize.max_num_points=8

# echo ">>> [atlas] L1 | cam-fog_lidar-new_sv3"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-fog_lidar-new_sv3.pkl" \
#   --ann-file "${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv3.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-fog_lidar-new_sv3_atlas.csv" \
#   --model-tag bevfusion_fusion \
#   --include-camera-filename \
#   --include-lidar-filename \
#   --iou-threshold 0.005

# echo ">>> [eval] BEV fusion L2 (50%) + table params | cam-fog_lidar-new_sv3"
# torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/fusion/tp_cam_neck_50pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint "${FT50}" \
#   --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-fog_lidar-new_sv3.pkl" \
#   --camera-indices 0 1 \
#   --launcher pytorch \
#   --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
#     "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv3.pkl" \
#     'model.encoders.camera.vtransform.dbound=[1.0,60.0,4.0]' \
#     model.encoders.lidar.voxelize.max_num_points=4

# echo ">>> [atlas] L2 | cam-fog_lidar-new_sv3"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-fog_lidar-new_sv3.pkl" \
#   --ann-file "${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv3.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-fog_lidar-new_sv3_atlas.csv" \
#   --model-tag bevfusion_fusion \
#   --include-camera-filename \
#   --include-lidar-filename \
#   --iou-threshold 0.005

# echo ">>> [eval] BEV fusion L3 (75%) + table params | cam-fog_lidar-new_sv3"
# torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/fusion/tp_cam_neck_75pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint "${FT75}" \
#   --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-fog_lidar-new_sv3.pkl" \
#   --camera-indices 0 \
#   --launcher pytorch \
#   --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
#     "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv3.pkl" \
#     'model.encoders.camera.vtransform.dbound=[1.0,60.0,20.0]' \
#     model.encoders.lidar.voxelize.max_num_points=1

# echo ">>> [atlas] L3 | cam-fog_lidar-new_sv3"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-fog_lidar-new_sv3.pkl" \
#   --ann-file "${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv3.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-fog_lidar-new_sv3_atlas.csv" \
#   --model-tag bevfusion_fusion \
#   --include-camera-filename \
#   --include-lidar-filename \
#   --iou-threshold 0.005


# =====================================================================
# cam-fog_lidar-new_sv1
# =====================================================================
echo ">>> [eval] BEV fusion L1 (25%) + table params | cam-fog_lidar-new_sv1"
torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  "${CONFIG}" \
  pretrained/Pruned/fusion/tp_cam_neck_25pct_full_model.pt \
  --structured-pruned \
  --checkpoint "${FT25}" \
  --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-fog_lidar-new_sv1.pkl" \
  --camera-indices 0 1 2 3 \
  --launcher pytorch \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
    "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv1.pkl" \
    model.encoders.lidar.voxelize.max_num_points=8

echo ">>> [atlas] L1 | cam-fog_lidar-new_sv1"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-fog_lidar-new_sv1.pkl" \
  --ann-file "${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv1.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-fog_lidar-new_sv1_atlas.csv" \
  --model-tag bevfusion_fusion \
  --include-camera-filename \
  --include-lidar-filename \
  --iou-threshold 0.005

echo ">>> [eval] BEV fusion L2 (50%) + table params | cam-fog_lidar-new_sv1"
torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  "${CONFIG}" \
  pretrained/Pruned/fusion/tp_cam_neck_50pct_full_model.pt \
  --structured-pruned \
  --checkpoint "${FT50}" \
  --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-fog_lidar-new_sv1.pkl" \
  --camera-indices 0 1 \
  --launcher pytorch \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
    "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv1.pkl" \
    'model.encoders.camera.vtransform.dbound=[1.0,60.0,4.0]' \
    model.encoders.lidar.voxelize.max_num_points=4

echo ">>> [atlas] L2 | cam-fog_lidar-new_sv1"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-fog_lidar-new_sv1.pkl" \
  --ann-file "${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv1.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-fog_lidar-new_sv1_atlas.csv" \
  --model-tag bevfusion_fusion \
  --include-camera-filename \
  --include-lidar-filename \
  --iou-threshold 0.005

echo ">>> [eval] BEV fusion L3 (75%) + table params | cam-fog_lidar-new_sv1"
torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  "${CONFIG}" \
  pretrained/Pruned/fusion/tp_cam_neck_75pct_full_model.pt \
  --structured-pruned \
  --checkpoint "${FT75}" \
  --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-fog_lidar-new_sv1.pkl" \
  --camera-indices 0 \
  --launcher pytorch \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
    "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv1.pkl" \
    'model.encoders.camera.vtransform.dbound=[1.0,60.0,20.0]' \
    model.encoders.lidar.voxelize.max_num_points=1

echo ">>> [atlas] L3 | cam-fog_lidar-new_sv1"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-fog_lidar-new_sv1.pkl" \
  --ann-file "${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv1.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-fog_lidar-new_sv1_atlas.csv" \
  --model-tag bevfusion_fusion \
  --include-camera-filename \
  --include-lidar-filename \
  --iou-threshold 0.005


# =====================================================================
# cam-fog_lidar-new_sv2
# =====================================================================
echo ">>> [eval] BEV fusion L1 (25%) + table params | cam-fog_lidar-new_sv2"
torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  "${CONFIG}" \
  pretrained/Pruned/fusion/tp_cam_neck_25pct_full_model.pt \
  --structured-pruned \
  --checkpoint "${FT25}" \
  --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-fog_lidar-new_sv2.pkl" \
  --camera-indices 0 1 2 3 \
  --launcher pytorch \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
    "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv2.pkl" \
    model.encoders.lidar.voxelize.max_num_points=8

echo ">>> [atlas] L1 | cam-fog_lidar-new_sv2"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-fog_lidar-new_sv2.pkl" \
  --ann-file "${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv2.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-fog_lidar-new_sv2_atlas.csv" \
  --model-tag bevfusion_fusion \
  --include-camera-filename \
  --include-lidar-filename \
  --iou-threshold 0.005

echo ">>> [eval] BEV fusion L2 (50%) + table params | cam-fog_lidar-new_sv2"
torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  "${CONFIG}" \
  pretrained/Pruned/fusion/tp_cam_neck_50pct_full_model.pt \
  --structured-pruned \
  --checkpoint "${FT50}" \
  --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-fog_lidar-new_sv2.pkl" \
  --camera-indices 0 1 \
  --launcher pytorch \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
    "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv2.pkl" \
    'model.encoders.camera.vtransform.dbound=[1.0,60.0,4.0]' \
    model.encoders.lidar.voxelize.max_num_points=4

echo ">>> [atlas] L2 | cam-fog_lidar-new_sv2"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-fog_lidar-new_sv2.pkl" \
  --ann-file "${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv2.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-fog_lidar-new_sv2_atlas.csv" \
  --model-tag bevfusion_fusion \
  --include-camera-filename \
  --include-lidar-filename \
  --iou-threshold 0.005

echo ">>> [eval] BEV fusion L3 (75%) + table params | cam-fog_lidar-new_sv2"
torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
  "${CONFIG}" \
  pretrained/Pruned/fusion/tp_cam_neck_75pct_full_model.pt \
  --structured-pruned \
  --checkpoint "${FT75}" \
  --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-fog_lidar-new_sv2.pkl" \
  --camera-indices 0 \
  --launcher pytorch \
  --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
    "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv2.pkl" \
    'model.encoders.camera.vtransform.dbound=[1.0,60.0,20.0]' \
    model.encoders.lidar.voxelize.max_num_points=1

echo ">>> [atlas] L3 | cam-fog_lidar-new_sv2"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-fog_lidar-new_sv2.pkl" \
  --ann-file "${ANN_DIR}/val6019_fusion_cam-fog_lidar-new_sv2.pkl" \
  --dataset-root /scratch/Nuscenes \
  --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-fog_lidar-new_sv2_atlas.csv" \
  --model-tag bevfusion_fusion \
  --include-camera-filename \
  --include-lidar-filename \
  --iou-threshold 0.005


# =====================================================================
# cam-low_illumination_lidar-main-original
# =====================================================================
# echo ">>> [eval] BEV fusion L1 (25%) + table params | cam-low_illumination_lidar-main-original"
# torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/fusion/tp_cam_neck_25pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint "${FT25}" \
#   --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-low_illumination_lidar-main-original.pkl" \
#   --camera-indices 0 1 2 3 \
#   --launcher pytorch \
#   --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
#     "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-low_illumination_lidar-main-original.pkl" \
#     model.encoders.lidar.voxelize.max_num_points=8

# echo ">>> [atlas] L1 | cam-low_illumination_lidar-main-original"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-low_illumination_lidar-main-original.pkl" \
#   --ann-file "${ANN_DIR}/val6019_fusion_cam-low_illumination_lidar-main-original.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-low_illumination_lidar-main-original_atlas.csv" \
#   --model-tag bevfusion_fusion \
#   --include-camera-filename \
#   --include-lidar-filename \
#   --iou-threshold 0.005

# echo ">>> [eval] BEV fusion L2 (50%) + table params | cam-low_illumination_lidar-main-original"
# torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/fusion/tp_cam_neck_50pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint "${FT50}" \
#   --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-low_illumination_lidar-main-original.pkl" \
#   --camera-indices 0 1 \
#   --launcher pytorch \
#   --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
#     "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-low_illumination_lidar-main-original.pkl" \
#     'model.encoders.camera.vtransform.dbound=[1.0,60.0,4.0]' \
#     model.encoders.lidar.voxelize.max_num_points=4

# echo ">>> [atlas] L2 | cam-low_illumination_lidar-main-original"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-low_illumination_lidar-main-original.pkl" \
#   --ann-file "${ANN_DIR}/val6019_fusion_cam-low_illumination_lidar-main-original.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-low_illumination_lidar-main-original_atlas.csv" \
#   --model-tag bevfusion_fusion \
#   --include-camera-filename \
#   --include-lidar-filename \
#   --iou-threshold 0.005

# echo ">>> [eval] BEV fusion L3 (75%) + table params | cam-low_illumination_lidar-main-original"
# torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/fusion/tp_cam_neck_75pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint "${FT75}" \
#   --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-low_illumination_lidar-main-original.pkl" \
#   --camera-indices 0 \
#   --launcher pytorch \
#   --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
#     "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-low_illumination_lidar-main-original.pkl" \
#     'model.encoders.camera.vtransform.dbound=[1.0,60.0,20.0]' \
#     model.encoders.lidar.voxelize.max_num_points=1

# echo ">>> [atlas] L3 | cam-low_illumination_lidar-main-original"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-low_illumination_lidar-main-original.pkl" \
#   --ann-file "${ANN_DIR}/val6019_fusion_cam-low_illumination_lidar-main-original.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-low_illumination_lidar-main-original_atlas.csv" \
#   --model-tag bevfusion_fusion \
#   --include-camera-filename \
#   --include-lidar-filename \
#   --iou-threshold 0.005


# # =====================================================================
# # cam-motion_blur_lidar-main-original
# # =====================================================================
# echo ">>> [eval] BEV fusion L1 (25%) + table params | cam-motion_blur_lidar-main-original"
# torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/fusion/tp_cam_neck_25pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint "${FT25}" \
#   --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-motion_blur_lidar-main-original.pkl" \
#   --camera-indices 0 1 2 3 \
#   --launcher pytorch \
#   --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
#     "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-motion_blur_lidar-main-original.pkl" \
#     model.encoders.lidar.voxelize.max_num_points=8

# echo ">>> [atlas] L1 | cam-motion_blur_lidar-main-original"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-motion_blur_lidar-main-original.pkl" \
#   --ann-file "${ANN_DIR}/val6019_fusion_cam-motion_blur_lidar-main-original.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-motion_blur_lidar-main-original_atlas.csv" \
#   --model-tag bevfusion_fusion \
#   --include-camera-filename \
#   --include-lidar-filename \
#   --iou-threshold 0.005

# echo ">>> [eval] BEV fusion L2 (50%) + table params | cam-motion_blur_lidar-main-original"
# torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/fusion/tp_cam_neck_50pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint "${FT50}" \
#   --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-motion_blur_lidar-main-original.pkl" \
#   --camera-indices 0 1 \
#   --launcher pytorch \
#   --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
#     "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-motion_blur_lidar-main-original.pkl" \
#     'model.encoders.camera.vtransform.dbound=[1.0,60.0,4.0]' \
#     model.encoders.lidar.voxelize.max_num_points=4

# echo ">>> [atlas] L2 | cam-motion_blur_lidar-main-original"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-motion_blur_lidar-main-original.pkl" \
#   --ann-file "${ANN_DIR}/val6019_fusion_cam-motion_blur_lidar-main-original.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-motion_blur_lidar-main-original_atlas.csv" \
#   --model-tag bevfusion_fusion \
#   --include-camera-filename \
#   --include-lidar-filename \
#   --iou-threshold 0.005

# echo ">>> [eval] BEV fusion L3 (75%) + table params | cam-motion_blur_lidar-main-original"
# torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/fusion/tp_cam_neck_75pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint "${FT75}" \
#   --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-motion_blur_lidar-main-original.pkl" \
#   --camera-indices 0 \
#   --launcher pytorch \
#   --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
#     "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-motion_blur_lidar-main-original.pkl" \
#     'model.encoders.camera.vtransform.dbound=[1.0,60.0,20.0]' \
#     model.encoders.lidar.voxelize.max_num_points=1

# echo ">>> [atlas] L3 | cam-motion_blur_lidar-main-original"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-motion_blur_lidar-main-original.pkl" \
#   --ann-file "${ANN_DIR}/val6019_fusion_cam-motion_blur_lidar-main-original.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-motion_blur_lidar-main-original_atlas.csv" \
#   --model-tag bevfusion_fusion \
#   --include-camera-filename \
#   --include-lidar-filename \
#   --iou-threshold 0.005


# # =====================================================================
# # cam-snow_lidar-main-original
# # =====================================================================
# echo ">>> [eval] BEV fusion L1 (25%) + table params | cam-snow_lidar-main-original"
# torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/fusion/tp_cam_neck_25pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint "${FT25}" \
#   --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-snow_lidar-main-original.pkl" \
#   --camera-indices 0 1 2 3 \
#   --launcher pytorch \
#   --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
#     "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-snow_lidar-main-original.pkl" \
#     model.encoders.lidar.voxelize.max_num_points=8

# echo ">>> [atlas] L1 | cam-snow_lidar-main-original"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-snow_lidar-main-original.pkl" \
#   --ann-file "${ANN_DIR}/val6019_fusion_cam-snow_lidar-main-original.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L1_25pct_cam-snow_lidar-main-original_atlas.csv" \
#   --model-tag bevfusion_fusion \
#   --include-camera-filename \
#   --include-lidar-filename \
#   --iou-threshold 0.005

# echo ">>> [eval] BEV fusion L2 (50%) + table params | cam-snow_lidar-main-original"
# torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/fusion/tp_cam_neck_50pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint "${FT50}" \
#   --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-snow_lidar-main-original.pkl" \
#   --camera-indices 0 1 \
#   --launcher pytorch \
#   --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
#     "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-snow_lidar-main-original.pkl" \
#     'model.encoders.camera.vtransform.dbound=[1.0,60.0,4.0]' \
#     model.encoders.lidar.voxelize.max_num_points=4

# echo ">>> [atlas] L2 | cam-snow_lidar-main-original"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-snow_lidar-main-original.pkl" \
#   --ann-file "${ANN_DIR}/val6019_fusion_cam-snow_lidar-main-original.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L2_50pct_cam-snow_lidar-main-original_atlas.csv" \
#   --model-tag bevfusion_fusion \
#   --include-camera-filename \
#   --include-lidar-filename \
#   --iou-threshold 0.005

# echo ">>> [eval] BEV fusion L3 (75%) + table params | cam-snow_lidar-main-original"
# torchpack dist-run -np 2 python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \
#   "${CONFIG}" \
#   pretrained/Pruned/fusion/tp_cam_neck_75pct_full_model.pt \
#   --structured-pruned \
#   --checkpoint "${FT75}" \
#   --out "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-snow_lidar-main-original.pkl" \
#   --camera-indices 0 \
#   --launcher pytorch \
#   --cfg-options data.test.dataset_root=/scratch/Nuscenes/ \
#     "data.test.ann_file=${ANN_DIR}/val6019_fusion_cam-snow_lidar-main-original.pkl" \
#     'model.encoders.camera.vtransform.dbound=[1.0,60.0,20.0]' \
#     model.encoders.lidar.voxelize.max_num_points=1

# echo ">>> [atlas] L3 | cam-snow_lidar-main-original"
# python3 tools/Atlas/export_atlas_full_val.py \
#   "${RESULTS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-snow_lidar-main-original.pkl" \
#   --ann-file "${ANN_DIR}/val6019_fusion_cam-snow_lidar-main-original.pkl" \
#   --dataset-root /scratch/Nuscenes \
#   --output "${ATLAS_DIR}/bevfusion_fusion_tp_cam_neck_compression_L3_75pct_cam-snow_lidar-main-original_atlas.csv" \
#   --model-tag bevfusion_fusion \
#   --include-camera-filename \
#   --include-lidar-filename \
#   --iou-threshold 0.005
