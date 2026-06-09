#!/usr/bin/env python3
"""
Export BEVFusion detection results to condition-aware ATLAS CSV format.

GT-centric: one row per GT car instance. Matches predictions to GT via IoU.
Output: atlas_bevfusion_car_5000.csv

Usage:
    1. Run inference and save results:
       torchpack dist-run -np 2 python tools/test.py \\
           configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \\
           pretrained/bevfusion-det.pth --eval bbox --out results.pkl

    2. Export to ATLAS CSV:
       python tools/Atlas/export_atlas.py results.pkl \\
           --ann-file nuscenes/nuscenes_infos_val.pkl \\
           --output tools/Atlas/atlas_bevfusion_car_5000.csv \\
           --target-count 5000
"""

import argparse
import os
import random
import sys
from pathlib import Path

import mmcv
import pandas as pd

# Add project root
_PROJ = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJ))

from tools.Atlas.atlas_core import get_new_atlas


def parse_args():
    p = argparse.ArgumentParser(
        description="Export BEVFusion detections to condition-aware ATLAS CSV"
    )
    p.add_argument("pkl", help="Path to results pkl from test.py --out")
    p.add_argument(
        "--ann-file",
        default=None,
        help="Path to nuscenes infos pkl (e.g. nuscenes/nuscenes_infos_val.pkl)",
    )
    p.add_argument(
        "--dataset-root",
        default="data/nuscenes",
        help="NuScenes dataset root",
    )
    p.add_argument(
        "--output",
        "-o",
        default="atlas_bevfusion_car_5000.csv",
        help="Output CSV path",
    )
    p.add_argument(
        "--target-count",
        type=int,
        default=5000,
        help="Number of car instances to collect (default: 5000)",
    )
    p.add_argument(
        "--dataroot",
        default=None,
        help="NuScenes dataroot for nuscenes API (for scene_token)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling",
    )
    p.add_argument(
        "--iou-threshold",
        type=float,
        default=0.25,
        help="IoU threshold for GT-pred matching (default: 0.25)",
    )
    return p.parse_args()


def main():
    args = parse_args()

    # Resolve ann_file
    ann_file = args.ann_file
    if ann_file is None:
        ann_file = os.path.join(args.dataset_root, "nuscenes_infos_val.pkl")
    if not os.path.isabs(ann_file):
        for base in [_PROJ, _PROJ / "nuscenes", Path.cwd()]:
            cand = base / ann_file if isinstance(base, Path) else Path(base) / ann_file
            if cand.exists():
                ann_file = str(cand)
                break

    if not os.path.exists(args.pkl):
        raise FileNotFoundError(f"Results pkl not found: {args.pkl}")
    if not os.path.exists(ann_file):
        raise FileNotFoundError(f"Ann file not found: {ann_file}")

    dataroot = args.dataroot or args.dataset_root
    if not os.path.isabs(dataroot):
        dataroot = str(_PROJ / dataroot)

    data = mmcv.load(ann_file)
    data_infos = list(sorted(data["infos"], key=lambda e: e["timestamp"]))
    version = data.get("metadata", {}).get("version", "v1.0-trainval")

    print(f"Loading NuScenes ({version}) from {dataroot}")
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)

    print(f"Loading results from {args.pkl}")
    results = mmcv.load(args.pkl)

    n = min(len(results), len(data_infos))
    results = results[:n]
    data_infos = data_infos[:n]

    random.seed(args.seed)
    target = args.target_count
    collected = []

    for sample_id, (info, det) in enumerate(zip(data_infos, results)):
        if len(collected) >= target:
            break
        rows = get_new_atlas(
            data_id=info["token"],
            nusc=nusc,
            data_info=info,
            det_result=det,
            iou_threshold=args.iou_threshold,
        )
        random.shuffle(rows)
        for r in rows:
            collected.append(r)
            if len(collected) >= target:
                break

    all_rows = collected[:target]

    # Columns in exact order
    columns = ["scene_id", "data_id", "timestamp", "class", "confidence", "gt_bbox", "pred_bbox"]
    df = pd.DataFrame(all_rows, columns=columns)
    out_path = args.output
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"Exported {len(df)} car instances to {out_path}")
    return out_path


if __name__ == "__main__":
    main()
