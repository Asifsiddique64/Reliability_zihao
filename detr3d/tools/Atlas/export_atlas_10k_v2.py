"""
Export DETR3D detection results to condition-aware ATLAS CSV *including*
object-level features (one decoder query embedding per detected car).

This is a v2 of tools/Atlas/export_atlas_10k.py.  The ONLY functional change is
that the per-row ``obj_feat`` vector produced by ``atlas_core.get_new_atlas`` is
kept as a trailing column (the original script explicitly dropped it).

IMPORTANT: the object-level features are only meaningful if the results pkl was
produced with the feature-aligned model.  Generate that pkl with
``tools/Atlas/test_obj_feats_v2.py`` (which uses Detr3D_V2 / Detr3DHeadV2 /
NMSFreeCoderV2).  A pkl from the stock model has no ``obj_feats`` (column will be
empty); a pkl where features were attached in raw query order would NOT line up
with the detections.

Output columns:
  [model], [camera_filename | <filename-column>],
  scene_id, data_id, timestamp, class, confidence, gt_bbox, pred_bbox, obj_feat

Examples
--------
All samples, with model + camera-filename + features:
    cd /home/asif64/DETR3D/detr3d
    PYTHONPATH=$PWD:$PYTHONPATH \\
    python tools/Atlas/export_atlas_10k_v2.py \\
        tools/Atlas/Results/results_detr3d_vovnet_feat.pkl \\
        --ann-file /scratch/Nuscenes/nuscenes_infos_10k.pkl \\
        --dataset-root /scratch/Nuscenes \\
        --model-tag detr3d_vovnet \\
        --include-camera-filename \\
        --camera-key CAM_FRONT \\
        --iou-threshold 0.2 \\
        -o tools/Atlas/Results/atlas_detr3d_vovnet_feat_v2.csv
"""

from __future__ import annotations

import argparse
import os
import pickle
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

_THIS_DIR = Path(__file__).resolve().parent
_PROJ_ROOT = _THIS_DIR.parent.parent

if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from nuscenes.nuscenes import NuScenes  # type: ignore  # noqa: E402

from tools.Atlas.atlas_core import get_new_atlas  # noqa: E402

# Same magic as in tools/test.py / tools/Atlas/test_obj_feats_v2.py streamed dump
_STREAMED_PKL_MAGIC = b"D3D1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export ATLAS CSV with object-level features for nuScenes (DETR3D). "
            "Pass --subset-csv to restrict to a specific token list, or omit "
            "it to export all samples in --ann-file sequentially."
        )
    )
    parser.add_argument(
        "result",
        help="Path to detection result pkl (ideally from test_obj_feats_v2.py).",
    )
    parser.add_argument(
        "--ann-file",
        required=True,
        help="nuscenes_infos pkl path (the same file used to generate the result pkl).",
    )
    parser.add_argument(
        "--dataset-root",
        required=True,
        help="NuScenes dataroot (e.g., /scratch/Nuscenes).",
    )
    parser.add_argument(
        "--version",
        default="v1.0-trainval",
        help="NuScenes version string (default: v1.0-trainval).",
    )
    parser.add_argument(
        "--subset-csv",
        default=None,
        help=(
            "Optional CSV defining a token subset. "
            "If omitted, all samples in --ann-file are exported."
        ),
    )
    parser.add_argument(
        "--subset-column",
        default="sample_token",
        help="Column in --subset-csv that contains sample tokens (default: sample_token).",
    )
    parser.add_argument(
        "--filename-column",
        default=None,
        help=(
            "Optional column in --subset-csv to copy into Atlas rows as a "
            "leading column (e.g., camera_file). Only used when --subset-csv "
            "is provided and the column exists."
        ),
    )
    parser.add_argument(
        "--target-count",
        type=int,
        default=None,
        help="Maximum number of GT car rows to collect (default: all).",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.2,
        help="IoU threshold for matching GT to predictions (default: 0.2).",
    )
    parser.add_argument(
        "--model-tag",
        default=None,
        help="If provided, prepend a 'model' column with this value (e.g., detr3d_vovnet).",
    )
    parser.add_argument(
        "--include-camera-filename",
        action="store_true",
        help=(
            "If set, add a 'camera_filename' column extracted from the ann-file "
            "info['cams'][CAMERA_KEY]['data_path'] for each sample."
        ),
    )
    parser.add_argument(
        "--camera-key",
        default="CAM_FRONT",
        help="Camera key to extract filename from (default: CAM_FRONT).",
    )
    parser.add_argument(
        "--no-obj-feat",
        action="store_true",
        help="Drop the trailing obj_feat column (behave like the original v1 script).",
    )
    parser.add_argument(
        "--require-obj-feat",
        action="store_true",
        help=(
            "Abort if no row has an object-level feature vector "
            "(useful to catch pkls produced without the v2 model)."
        ),
    )
    parser.add_argument(
        "-o",
        "--out",
        required=True,
        help="Output ATLAS CSV path.",
    )
    return parser.parse_args()


def load_results(result_path: str) -> List[Dict[str, Any]]:
    with open(result_path, "rb") as f:
        magic = f.read(4)
    if magic == _STREAMED_PKL_MAGIC:
        with open(result_path, "rb") as f:
            f.read(4)  # magic
            n = struct.unpack("<I", f.read(4))[0]
            data = []
            for _ in range(n):
                size = struct.unpack("<I", f.read(4))[0]
                data.append(pickle.loads(f.read(size)))
    else:
        with open(result_path, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict) and "results" in data:
            data = data["results"]
    if not isinstance(data, list):
        raise TypeError(f"Unexpected result type: {type(data)}")
    return data


def main() -> None:
    args = parse_args()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print(f"Loading detection results from {args.result}")
    det_results = load_results(args.result)

    print(f"Loading ann_file from {args.ann_file}")
    with open(args.ann_file, "rb") as f:
        infos_all = pickle.load(f)
    raw_infos: list = (
        infos_all["infos"]
        if isinstance(infos_all, dict) and "infos" in infos_all
        else infos_all
    )

    # NuScenesDataset.load_annotations() sorts infos by timestamp before feeding
    # them to the model, so det_results[k] <-> sorted_infos[k]. Apply same sort.
    data_infos: list = list(sorted(raw_infos, key=lambda e: e["timestamp"]))
    print(f"Ann-file: {len(data_infos)} infos (sorted by timestamp to match test.py order).")

    print(f"Building NuScenes index from dataroot={args.dataset_root}, version={args.version}")
    nusc = NuScenes(version=args.version, dataroot=args.dataset_root, verbose=False)

    sample_token_to_info_idx: Dict[str, int] = {}
    for idx, info in enumerate(data_infos):
        token = info.get("token") or info.get("sample_token")
        if token is not None:
            sample_token_to_info_idx[token] = idx

    subset_df: Optional[pd.DataFrame] = None
    token_to_subset_row: Dict[str, int] = {}

    if args.subset_csv is not None:
        print(f"Loading subset CSV from {args.subset_csv}")
        subset_df = pd.read_csv(args.subset_csv)
        if args.subset_column not in subset_df.columns:
            raise KeyError(
                f"Column '{args.subset_column}' not found in subset CSV. "
                f"Available: {list(subset_df.columns)}"
            )
        ordered_tokens: List[str] = subset_df[args.subset_column].astype(str).tolist()
        token_to_subset_row = {t: i for i, t in enumerate(ordered_tokens)}
        print(f"Subset CSV: {len(ordered_tokens)} tokens loaded.")
    else:
        ordered_tokens = [
            info.get("token") or info.get("sample_token")
            for info in data_infos
            if info.get("token") or info.get("sample_token")
        ]
        print(f"No --subset-csv provided; exporting all {len(ordered_tokens)} samples from ann-file.")

    n_pairs = min(len(det_results), len(data_infos))
    if len(det_results) != len(data_infos):
        print(
            f"Warning: results ({len(det_results)}) and ann-file infos ({len(data_infos)}) "
            f"differ in length; truncating both to {n_pairs}."
        )

    rows: List[Dict[str, Any]] = []
    num_missing_info = 0
    num_missing_det = 0

    print("Generating ATLAS rows ...")
    for token in tqdm(ordered_tokens):
        if args.target_count is not None and len(rows) >= args.target_count:
            break

        info_idx = sample_token_to_info_idx.get(token)
        if info_idx is None:
            num_missing_info += 1
            continue
        if info_idx >= n_pairs:
            num_missing_det += 1
            continue

        data_info = data_infos[info_idx]
        det_result = det_results[info_idx]

        data_info_local = dict(data_info)
        data_info_local.setdefault("timestamp", data_info.get("timestamp", 0))

        sample_rows = get_new_atlas(
            data_id=token,
            nusc=nusc,
            data_info=data_info_local,
            det_result=det_result,
            iou_threshold=args.iou_threshold,
        )

        if (
            subset_df is not None
            and args.filename_column is not None
            and args.filename_column in subset_df.columns
            and token in token_to_subset_row
        ):
            fname = subset_df.loc[token_to_subset_row[token], args.filename_column]
            fname_str = os.path.basename(str(fname))
            for r in sample_rows:
                r[args.filename_column] = fname_str

        if args.include_camera_filename:
            cams = data_info.get("cams", {})
            cam_info = cams.get(args.camera_key, {})
            raw_path = cam_info.get("data_path") or cam_info.get("filename", "")
            cam_fname = os.path.basename(str(raw_path)) if raw_path else ""
            for r in sample_rows:
                r["camera_filename"] = cam_fname

        rows.extend(sample_rows)

    if args.target_count is not None:
        rows = rows[: args.target_count]

    if not rows:
        print("No ATLAS rows generated. Please check inputs.")
        return

    include_obj_feat = not args.no_obj_feat
    n_with_feat = sum(1 for r in rows if r.get("obj_feat"))
    print(f"Rows: {len(rows)} | rows with non-empty obj_feat: {n_with_feat}")
    if include_obj_feat and n_with_feat == 0:
        msg = (
            "No row has an object-level feature. The results pkl probably has no "
            "'obj_feats' (was it generated with tools/Atlas/test_obj_feats_v2.py?)."
        )
        if args.require_obj_feat:
            raise RuntimeError(msg)
        print("Warning: " + msg)

    df = pd.DataFrame(rows)

    if not include_obj_feat and "obj_feat" in df.columns:
        df = df.drop(columns=["obj_feat"])

    base_columns = [
        "scene_id", "data_id", "timestamp", "class",
        "confidence", "gt_bbox", "pred_bbox",
    ]
    if include_obj_feat:
        base_columns.append("obj_feat")

    leading: List[str] = []
    if args.model_tag is not None:
        df.insert(0, "model", args.model_tag)
        leading.append("model")
    if args.include_camera_filename and "camera_filename" in df.columns:
        leading.append("camera_filename")
    if (
        subset_df is not None
        and args.filename_column is not None
        and args.filename_column in df.columns
    ):
        leading.append(args.filename_column)

    # leading first, then base columns (obj_feat last), then any extras.
    extra = [c for c in df.columns if c not in leading and c not in base_columns]
    final_cols = leading + base_columns + extra
    df = df[[c for c in final_cols if c in df.columns]]

    print(f"Saving ATLAS CSV to {args.out}")
    df.to_csv(args.out, index=False)

    print(
        f"Done. Rows written: {len(df)}, "
        f"missing_info: {num_missing_info}, missing_det: {num_missing_det}"
    )


if __name__ == "__main__":
    main()
