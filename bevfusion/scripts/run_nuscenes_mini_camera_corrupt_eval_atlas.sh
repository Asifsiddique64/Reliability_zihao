#!/usr/bin/env bash
# Run BEVFusion camera-only inference + ATLAS CSV for nuScenes mini corruption variants.
# Run from: BEVFUSION/bevfusion
set -eo pipefail

PKL_ROOT="/scratch/Modified_datasets/nuscenes_mini_corrupt/camera"
RESULTS_DIR="/scratch/Modified_datasets/nuscenes_mini_corrupt/results/bevfusion/camera"
ATLAS_DIR="/scratch/Modified_datasets/nuscenes_mini_corrupt/atlas_csvs/bevfusion/camera"

CAM_CFG="configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml"
CAM_CKPT="pretrained/camera-only-det.pth"

mkdir -p "${RESULTS_DIR}" "${ATLAS_DIR}"

# ── inference ──────────────────────────────────────────────────────────────────

echo ">>> [inference] original"
torchpack dist-run -np 1 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/bevfusion_cam_mini_original_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${PKL_ROOT}/original" \
    data.test.ann_file="${PKL_ROOT}/original/nuscenes_infos_val.pkl"

echo ">>> [inference] fog sev3"
torchpack dist-run -np 1 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/bevfusion_cam_mini_fog_sev3_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${PKL_ROOT}/fog/severity_3" \
    data.test.ann_file="${PKL_ROOT}/fog/severity_3/nuscenes_infos_val.pkl"

echo ">>> [inference] fog sev5"
torchpack dist-run -np 1 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/bevfusion_cam_mini_fog_sev5_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${PKL_ROOT}/fog/severity_5" \
    data.test.ann_file="${PKL_ROOT}/fog/severity_5/nuscenes_infos_val.pkl"

echo ">>> [inference] snow sev3"
torchpack dist-run -np 1 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/bevfusion_cam_mini_snow_sev3_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${PKL_ROOT}/snow/severity_3" \
    data.test.ann_file="${PKL_ROOT}/snow/severity_3/nuscenes_infos_val.pkl"

echo ">>> [inference] snow sev5"
torchpack dist-run -np 1 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/bevfusion_cam_mini_snow_sev5_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${PKL_ROOT}/snow/severity_5" \
    data.test.ann_file="${PKL_ROOT}/snow/severity_5/nuscenes_infos_val.pkl"

echo ">>> [inference] frost sev3"
torchpack dist-run -np 1 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/bevfusion_cam_mini_frost_sev3_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${PKL_ROOT}/frost/severity_3" \
    data.test.ann_file="${PKL_ROOT}/frost/severity_3/nuscenes_infos_val.pkl"

echo ">>> [inference] frost sev5"
torchpack dist-run -np 1 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/bevfusion_cam_mini_frost_sev5_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${PKL_ROOT}/frost/severity_5" \
    data.test.ann_file="${PKL_ROOT}/frost/severity_5/nuscenes_infos_val.pkl"

echo ">>> [inference] motion_blur sev3"
torchpack dist-run -np 1 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/bevfusion_cam_mini_motion_blur_sev3_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${PKL_ROOT}/motion_blur/severity_3" \
    data.test.ann_file="${PKL_ROOT}/motion_blur/severity_3/nuscenes_infos_val.pkl"

echo ">>> [inference] motion_blur sev5"
torchpack dist-run -np 1 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/bevfusion_cam_mini_motion_blur_sev5_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${PKL_ROOT}/motion_blur/severity_5" \
    data.test.ann_file="${PKL_ROOT}/motion_blur/severity_5/nuscenes_infos_val.pkl"

echo ">>> [inference] glass_blur sev3"
torchpack dist-run -np 1 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/bevfusion_cam_mini_glass_blur_sev3_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${PKL_ROOT}/glass_blur/severity_3" \
    data.test.ann_file="${PKL_ROOT}/glass_blur/severity_3/nuscenes_infos_val.pkl"

echo ">>> [inference] glass_blur sev5"
torchpack dist-run -np 1 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/bevfusion_cam_mini_glass_blur_sev5_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${PKL_ROOT}/glass_blur/severity_5" \
    data.test.ann_file="${PKL_ROOT}/glass_blur/severity_5/nuscenes_infos_val.pkl"

echo ">>> [inference] impulse_noise sev3"
torchpack dist-run -np 1 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/bevfusion_cam_mini_impulse_noise_sev3_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${PKL_ROOT}/impulse_noise/severity_3" \
    data.test.ann_file="${PKL_ROOT}/impulse_noise/severity_3/nuscenes_infos_val.pkl"

echo ">>> [inference] impulse_noise sev5_extra2"
torchpack dist-run -np 1 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/bevfusion_cam_mini_impulse_noise_sev5_extra2_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${PKL_ROOT}/impulse_noise/severity_5_extra2" \
    data.test.ann_file="${PKL_ROOT}/impulse_noise/severity_5_extra2/nuscenes_infos_val.pkl"

echo ">>> [inference] low_illumination sev5"
torchpack dist-run -np 1 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/bevfusion_cam_mini_low_illumination_sev5_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${PKL_ROOT}/low_illumination/severity_5" \
    data.test.ann_file="${PKL_ROOT}/low_illumination/severity_5/nuscenes_infos_val.pkl"

echo ">>> [inference] low_illumination sev5_extra3"
torchpack dist-run -np 1 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/bevfusion_cam_mini_low_illumination_sev5_extra3_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${PKL_ROOT}/low_illumination/severity_5_extra3" \
    data.test.ann_file="${PKL_ROOT}/low_illumination/severity_5_extra3/nuscenes_infos_val.pkl"

# ── atlas ──────────────────────────────────────────────────────────────────────

echo ">>> [atlas] original"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_mini_original_result.pkl" \
  --ann-file "${PKL_ROOT}/original/nuscenes_infos_val.pkl" \
  --dataset-root "${PKL_ROOT}/original" \
  --output "${ATLAS_DIR}/bevfusion_cam_mini_original_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> [atlas] fog sev3"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_mini_fog_sev3_result.pkl" \
  --ann-file "${PKL_ROOT}/fog/severity_3/nuscenes_infos_val.pkl" \
  --dataset-root "${PKL_ROOT}/fog/severity_3" \
  --output "${ATLAS_DIR}/bevfusion_cam_mini_fog_sev3_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> [atlas] fog sev5"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_mini_fog_sev5_result.pkl" \
  --ann-file "${PKL_ROOT}/fog/severity_5/nuscenes_infos_val.pkl" \
  --dataset-root "${PKL_ROOT}/fog/severity_5" \
  --output "${ATLAS_DIR}/bevfusion_cam_mini_fog_sev5_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> [atlas] snow sev3"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_mini_snow_sev3_result.pkl" \
  --ann-file "${PKL_ROOT}/snow/severity_3/nuscenes_infos_val.pkl" \
  --dataset-root "${PKL_ROOT}/snow/severity_3" \
  --output "${ATLAS_DIR}/bevfusion_cam_mini_snow_sev3_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> [atlas] snow sev5"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_mini_snow_sev5_result.pkl" \
  --ann-file "${PKL_ROOT}/snow/severity_5/nuscenes_infos_val.pkl" \
  --dataset-root "${PKL_ROOT}/snow/severity_5" \
  --output "${ATLAS_DIR}/bevfusion_cam_mini_snow_sev5_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> [atlas] frost sev3"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_mini_frost_sev3_result.pkl" \
  --ann-file "${PKL_ROOT}/frost/severity_3/nuscenes_infos_val.pkl" \
  --dataset-root "${PKL_ROOT}/frost/severity_3" \
  --output "${ATLAS_DIR}/bevfusion_cam_mini_frost_sev3_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> [atlas] frost sev5"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_mini_frost_sev5_result.pkl" \
  --ann-file "${PKL_ROOT}/frost/severity_5/nuscenes_infos_val.pkl" \
  --dataset-root "${PKL_ROOT}/frost/severity_5" \
  --output "${ATLAS_DIR}/bevfusion_cam_mini_frost_sev5_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> [atlas] motion_blur sev3"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_mini_motion_blur_sev3_result.pkl" \
  --ann-file "${PKL_ROOT}/motion_blur/severity_3/nuscenes_infos_val.pkl" \
  --dataset-root "${PKL_ROOT}/motion_blur/severity_3" \
  --output "${ATLAS_DIR}/bevfusion_cam_mini_motion_blur_sev3_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> [atlas] motion_blur sev5"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_mini_motion_blur_sev5_result.pkl" \
  --ann-file "${PKL_ROOT}/motion_blur/severity_5/nuscenes_infos_val.pkl" \
  --dataset-root "${PKL_ROOT}/motion_blur/severity_5" \
  --output "${ATLAS_DIR}/bevfusion_cam_mini_motion_blur_sev5_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> [atlas] glass_blur sev3"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_mini_glass_blur_sev3_result.pkl" \
  --ann-file "${PKL_ROOT}/glass_blur/severity_3/nuscenes_infos_val.pkl" \
  --dataset-root "${PKL_ROOT}/glass_blur/severity_3" \
  --output "${ATLAS_DIR}/bevfusion_cam_mini_glass_blur_sev3_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> [atlas] glass_blur sev5"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_mini_glass_blur_sev5_result.pkl" \
  --ann-file "${PKL_ROOT}/glass_blur/severity_5/nuscenes_infos_val.pkl" \
  --dataset-root "${PKL_ROOT}/glass_blur/severity_5" \
  --output "${ATLAS_DIR}/bevfusion_cam_mini_glass_blur_sev5_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> [atlas] impulse_noise sev3"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_mini_impulse_noise_sev3_result.pkl" \
  --ann-file "${PKL_ROOT}/impulse_noise/severity_3/nuscenes_infos_val.pkl" \
  --dataset-root "${PKL_ROOT}/impulse_noise/severity_3" \
  --output "${ATLAS_DIR}/bevfusion_cam_mini_impulse_noise_sev3_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> [atlas] impulse_noise sev5_extra2"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_mini_impulse_noise_sev5_extra2_result.pkl" \
  --ann-file "${PKL_ROOT}/impulse_noise/severity_5_extra2/nuscenes_infos_val.pkl" \
  --dataset-root "${PKL_ROOT}/impulse_noise/severity_5_extra2" \
  --output "${ATLAS_DIR}/bevfusion_cam_mini_impulse_noise_sev5_extra2_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> [atlas] low_illumination sev5"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_mini_low_illumination_sev5_result.pkl" \
  --ann-file "${PKL_ROOT}/low_illumination/severity_5/nuscenes_infos_val.pkl" \
  --dataset-root "${PKL_ROOT}/low_illumination/severity_5" \
  --output "${ATLAS_DIR}/bevfusion_cam_mini_low_illumination_sev5_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo ">>> [atlas] low_illumination sev5_extra3"
python3 tools/Atlas/export_atlas_full_val.py \
  "${RESULTS_DIR}/bevfusion_cam_mini_low_illumination_sev5_extra3_result.pkl" \
  --ann-file "${PKL_ROOT}/low_illumination/severity_5_extra3/nuscenes_infos_val.pkl" \
  --dataset-root "${PKL_ROOT}/low_illumination/severity_5_extra3" \
  --output "${ATLAS_DIR}/bevfusion_cam_mini_low_illumination_sev5_extra3_atlas.csv" \
  --model-tag bevfusion_camera \
  --include-camera-filename \
  --iou-threshold 0.005

echo "All done."
