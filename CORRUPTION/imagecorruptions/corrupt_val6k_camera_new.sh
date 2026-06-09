#!/usr/bin/env bash
# Generate sev-5 camera corruptions for the val_encoder_eval_6k dataset → corrupt/camera_new
# Run from: /home/asif64/CORRUPTION/imagecorruptions  (conda activate bevfusion)
set -eo pipefail

INPUT="/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/main"
OUTPUT="/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/corrupt/camera_new"
NUSC_PKL="/scratch/Nuscenes/nuscenes_infos_val.pkl"
NUSC_ROOT="/scratch/Nuscenes"
J=8

# ── standard corruptions: severity 5, all 6 cameras ───────────────────────────

echo ">>> fog sev5"
python corrupt_unreliable_encoder_sources.py \
  --input "${INPUT}" \
  --output "${OUTPUT}" \
  --all-cameras \
  --nuscenes-pkl "${NUSC_PKL}" \
  --nuscenes-root "${NUSC_ROOT}" \
  --corruptions fog \
  --severity-map fog=5 \
  -j ${J}

echo ">>> snow sev5"
python corrupt_unreliable_encoder_sources.py \
  --input "${INPUT}" \
  --output "${OUTPUT}" \
  --all-cameras \
  --nuscenes-pkl "${NUSC_PKL}" \
  --nuscenes-root "${NUSC_ROOT}" \
  --corruptions snow \
  --severity-map snow=5 \
  -j ${J}

echo ">>> frost sev5"
python corrupt_unreliable_encoder_sources.py \
  --input "${INPUT}" \
  --output "${OUTPUT}" \
  --all-cameras \
  --nuscenes-pkl "${NUSC_PKL}" \
  --nuscenes-root "${NUSC_ROOT}" \
  --corruptions frost \
  --severity-map frost=5 \
  -j ${J}

echo ">>> motion_blur sev5"
python corrupt_unreliable_encoder_sources.py \
  --input "${INPUT}" \
  --output "${OUTPUT}" \
  --all-cameras \
  --nuscenes-pkl "${NUSC_PKL}" \
  --nuscenes-root "${NUSC_ROOT}" \
  --corruptions motion_blur \
  --severity-map motion_blur=5 \
  -j ${J}

echo ">>> glass_blur sev5"
python corrupt_unreliable_encoder_sources.py \
  --input "${INPUT}" \
  --output "${OUTPUT}" \
  --all-cameras \
  --nuscenes-pkl "${NUSC_PKL}" \
  --nuscenes-root "${NUSC_ROOT}" \
  --corruptions glass_blur \
  --severity-map glass_blur=5 \
  -j ${J}

# ── extra corruptions: sev5 + extra, all 6 cameras ────────────────────────────

echo ">>> impulse_noise sev5_extra2"
python nuscenes_corrupt_extra_severity.py \
  --input "${INPUT}" \
  --output "${OUTPUT}" \
  --all-cameras \
  --nuscenes-pkl "${NUSC_PKL}" \
  --nuscenes-root "${NUSC_ROOT}" \
  --corruptions impulse_noise \
  --extra-level 2 \
  -j ${J}

echo ">>> low_illumination sev5_extra3"
python nuscenes_corrupt_extra_severity.py \
  --input "${INPUT}" \
  --output "${OUTPUT}" \
  --all-cameras \
  --nuscenes-pkl "${NUSC_PKL}" \
  --nuscenes-root "${NUSC_ROOT}" \
  --corruptions low_illumination \
  --extra-level 3 \
  -j ${J}

echo "All done. Outputs under ${OUTPUT}/"
