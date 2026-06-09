#!/usr/bin/env bash
# Run BEVFusion camera-only inference for val6019 _new corruption ann pkls.
# Run from: BEVFUSION/bevfusion
set -eo pipefail

ANN_DIR=/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/pkls/camera_only
RESULTS_DIR=/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/results/bevfusion/camera_new
NUSC_ROOT=/scratch/Nuscenes

CAM_CFG=configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml
CAM_CKPT=pretrained/camera-only-det.pth

mkdir -p "${RESULTS_DIR}"

echo ">>> [inference] fog_new"
torchpack dist-run -np 2 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/val6019_camera_only_fog_new_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${NUSC_ROOT}" \
    data.test.ann_file="${ANN_DIR}/val6019_camera_only_fog_new.pkl"

echo ">>> [inference] frost_new"
torchpack dist-run -np 2 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/val6019_camera_only_frost_new_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${NUSC_ROOT}" \
    data.test.ann_file="${ANN_DIR}/val6019_camera_only_frost_new.pkl"

echo ">>> [inference] glass_blur_new"
torchpack dist-run -np 2 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/val6019_camera_only_glass_blur_new_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${NUSC_ROOT}" \
    data.test.ann_file="${ANN_DIR}/val6019_camera_only_glass_blur_new.pkl"

echo ">>> [inference] impulse_noise_new"
torchpack dist-run -np 2 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/val6019_camera_only_impulse_noise_new_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${NUSC_ROOT}" \
    data.test.ann_file="${ANN_DIR}/val6019_camera_only_impulse_noise_new.pkl"

echo ">>> [inference] low_illumination_new"
torchpack dist-run -np 2 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/val6019_camera_only_low_illumination_new_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${NUSC_ROOT}" \
    data.test.ann_file="${ANN_DIR}/val6019_camera_only_low_illumination_new.pkl"

echo ">>> [inference] motion_blur_new"
torchpack dist-run -np 2 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/val6019_camera_only_motion_blur_new_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${NUSC_ROOT}" \
    data.test.ann_file="${ANN_DIR}/val6019_camera_only_motion_blur_new.pkl"

echo ">>> [inference] snow_new"
torchpack dist-run -np 2 python tools/test.py "${CAM_CFG}" "${CAM_CKPT}" \
  --eval bbox \
  --out "${RESULTS_DIR}/val6019_camera_only_snow_new_result.pkl" \
  --cfg-options \
    data.test.dataset_root="${NUSC_ROOT}" \
    data.test.ann_file="${ANN_DIR}/val6019_camera_only_snow_new.pkl"

echo "All done. Outputs in: ${RESULTS_DIR}"
