#!/usr/bin/env python3
"""
Export one BEVFusion results pkl to ATLAS CSV for a full val annotation pkl.

Manual pairing mode:
- You explicitly pass both `result_pkl` and `--ann-file`.
- Optional filename columns can be added:
  - `camera_filename` (from `cams[CAM_KEY].data_path`)
  - `lidar_filename` (from `lidar_path`)

Examples:

Camera-only (SwinT):
python3 tools/Atlas/export_atlas_full_val.py \
  /scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/results/val6019_camera_only_fog_result.pkl \
  --ann-file /scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/pkls/camera_only/val6019_camera_only_fog.pkl \
  --dataset-root /scratch/Nuscenes \
  --output /scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/atlas_csvs/val6019_camera_only_fog_atlas.csv \
  --model-tag camera_only_swint \
  --include-camera-filename

Fusion (BEVFusion):
python3 tools/Atlas/export_atlas_full_val.py \
  /scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/results/val6019_fusion_cam-fog_lidar-fog_sev2_result.pkl \
  --ann-file /scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/pkls/fusion/val6019_fusion_cam-fog_lidar-fog_sev2.pkl \
  --dataset-root /scratch/Nuscenes \
  --output /scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/atlas_csvs/val6019_fusion_cam-fog_lidar-fog_sev2_atlas.csv \
  --model-tag fusion_bevfusion \
  --include-camera-filename \
  --include-lidar-filename

LiDAR-only (voxelnet_0p075):
python3 tools/Atlas/export_atlas_full_val.py \
  /scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/results/val_eval_6019_lidar_fog_sev2_result.pkl \
  --ann-file /scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/pkls/lidar_only/val_eval_6019_lidar_fog_sev2.pkl \
  --dataset-root /scratch/Nuscenes \
  --output /scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/atlas_csvs/val_eval_6019_lidar_fog_sev2_atlas.csv \
  --model-tag lidar_only_voxelnet_0p075 \
  --include-lidar-filename
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

import mmcv
import pandas as pd

_PROJ = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJ))

from tools.Atlas.atlas_core import get_new_atlas  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(
        description="Export one BEVFusion result pkl to ATLAS CSV."
    )
    p.add_argument(
        "result_pkl",
        help="Path to one results pkl from tools/test.py --out.",
    )
    p.add_argument(
        "--ann-file",
        required=True,
        help="Path to one annotation infos pkl (matching the results pkl).",
    )
    p.add_argument(
        "--dataset-root",
        default="data/nuscenes",
        help="NuScenes dataset root (default: data/nuscenes).",
    )
    p.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output CSV file path.",
    )
    p.add_argument(
        "--iou-threshold",
        type=float,
        default=0.25,
        help="IoU threshold for GT-pred matching (default: 0.25).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for row shuffling per sample (default: 42).",
    )
    p.add_argument(
        "--model-tag",
        default=None,
        help="Optional model string to store in leading 'model' column.",
    )
    p.add_argument(
        "--include-camera-filename",
        action="store_true",
        help="Add leading 'camera_filename' column to CSV.",
    )
    p.add_argument(
        "--include-lidar-filename",
        action="store_true",
        help="Add leading 'lidar_filename' column to CSV.",
    )
    p.add_argument(
        "--camera-key",
        default="CAM_FRONT",
        help=(
            "Camera key in info['cams'] used for camera_filename "
            "(default: CAM_FRONT)."
        ),
    )
    return p.parse_args()


def _resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (_PROJ / p).resolve()


def _load_nusc(version: str, dataroot: str):
    from nuscenes.nuscenes import NuScenes

    return NuScenes(version=version, dataroot=dataroot, verbose=False)


def _basename(path_val: str) -> str:
    if not path_val:
        return ""
    return str(path_val).replace("\\", "/").split("/")[-1]


def _get_camera_filename(info: Dict, camera_key: str) -> str:
    cams = info.get("cams", {})
    cam_info = cams.get(camera_key)
    if not cam_info:
        return ""
    data_path = cam_info.get("data_path", "")
    return _basename(data_path)


def _get_lidar_filename(info: Dict) -> str:
    lidar_path = info.get("lidar_path", "")
    return _basename(lidar_path)


def main():
    args = parse_args()

    results_pkl = _resolve_path(args.result_pkl)
    ann_pkl = _resolve_path(args.ann_file)
    output_csv = _resolve_path(args.output)

    if not results_pkl.exists():
        raise FileNotFoundError(f"Results pkl not found: {results_pkl}")
    if not ann_pkl.exists():
        raise FileNotFoundError(f"Ann file not found: {ann_pkl}")

    dataroot = args.dataset_root
    if not Path(dataroot).is_absolute():
        dataroot = str((_PROJ / dataroot).resolve())

    data = mmcv.load(str(ann_pkl))
    # Match export_atlas.py behavior: pair results with timestamp-sorted infos.
    data_infos = list(sorted(data["infos"], key=lambda e: e["timestamp"]))
    version = data.get("metadata", {}).get("version", "v1.0-trainval")

    print(f"Loading NuScenes ({version}) from {dataroot}")
    nusc = _load_nusc(version=version, dataroot=dataroot)

    print(f"Loading detections: {results_pkl}")
    results = mmcv.load(str(results_pkl))
    if not isinstance(results, list):
        raise TypeError(f"Expected results list in {results_pkl}, got {type(results)}")

    n = min(len(results), len(data_infos))
    if len(results) != len(data_infos):
        print(
            f"Warning: results ({len(results)}) != infos ({len(data_infos)}), "
            f"truncating to {n}."
        )
    results = results[:n]
    data_infos = data_infos[:n]

    # Keep same pairing flow as export_atlas.py (after infos sort), then shuffle rows per sample.
    items = list(zip(data_infos, results))
    random.seed(args.seed)
    rows_all: List[Dict] = []

    for info, det in items:
        rows = get_new_atlas(
            data_id=info["token"],
            nusc=nusc,
            data_info=info,
            det_result=det,
            iou_threshold=args.iou_threshold,
        )
        random.shuffle(rows)
        camera_filename = _get_camera_filename(info, args.camera_key)
        lidar_filename = _get_lidar_filename(info)
        if args.include_camera_filename or args.include_lidar_filename or args.model_tag:
            for row in rows:
                if args.include_camera_filename:
                    row["camera_filename"] = camera_filename
                if args.include_lidar_filename:
                    row["lidar_filename"] = lidar_filename
                if args.model_tag is not None:
                    row["model"] = args.model_tag
        rows_all.extend(rows)

    if not rows_all:
        raise RuntimeError("No Atlas rows were generated; check inputs and IoU threshold.")

    columns = ["scene_id", "data_id", "timestamp", "class", "confidence", "gt_bbox", "pred_bbox"]
    leading = []
    if args.model_tag is not None:
        leading.append("model")
    if args.include_camera_filename:
        leading.append("camera_filename")
    if args.include_lidar_filename:
        leading.append("lidar_filename")

    df = pd.DataFrame(rows_all, columns=leading + columns)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(output_csv), index=False)
    print(f"Wrote {len(df)} rows -> {output_csv}")


if __name__ == "__main__":
    main()
