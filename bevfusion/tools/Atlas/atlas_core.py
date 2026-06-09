"""
Condition-aware ATLAS core: get_data, get_new_atlas, and bbox utilities.

Implements GT-centric matching: one Atlas row per GT car, with matched prediction
(confidence, pred_bbox) or (0.00, "") if no match.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
import torch

if TYPE_CHECKING:
    from nuscenes.nuscenes import NuScenes

# Project root for imports
_PROJ_ROOT = Path(__file__).resolve().parent.parent.parent
import sys
sys.path.insert(0, str(_PROJ_ROOT))

from mmdet3d.core.bbox import LiDARInstance3DBoxes
from mmdet3d.core.bbox.structures.base_box3d import BaseInstance3DBoxes

# Car class index in NuScenes
CAR_CLASS_ID = 0  # NuScenesDataset.CLASSES: car is index 0


def wrap_yaw(yaw: float) -> float:
    """Wrap yaw to [-pi, pi)."""
    return float((yaw + np.pi) % (2 * np.pi) - np.pi)


def bbox_to_str(box: np.ndarray, decimals: int = 2) -> str:
    """
    Convert 3D box to Atlas format string: [x, y, z, dx, dy, dz, yaw].
    Box format: (x, y, z, dx, dy, dz, yaw) in LiDAR frame.
    dx=length, dy=width, dz=height.
    """
    vals = [round(float(v), decimals) for v in box[:7]]
    return "[" + ", ".join(str(v) for v in vals) + "]"


def gt_box_to_str(gt_row: np.ndarray) -> str:
    """
    Convert nuScenes GT box to Atlas format.
    GT format in infos: (x, y, z, w, l, h, yaw) - wlh = width, length, height.
    Atlas format: (x, y, z, dx, dy, dz, yaw) with dx=length, dy=width, dz=height.
    """
    x, y, z = gt_row[0], gt_row[1], gt_row[2]
    w, l, h = gt_row[4], gt_row[3], gt_row[5]
    yaw = gt_row[6]
    dx, dy, dz = float(l), float(w), float(h)
    yaw = wrap_yaw(float(yaw))
    return bbox_to_str(np.array([x, y, z, dx, dy, dz, yaw]))


def pred_box_to_str(box3d: BaseInstance3DBoxes, idx: int) -> str:
    """
    Convert model prediction box (LiDARInstance3DBoxes) to Atlas format.
    Model tensor: (x, y, z, width, length, height, yaw, ...) - indices 3,4,5 = w, l, h.
    Atlas format: (x, y, z, dx, dy, dz, yaw) with dx=length, dy=width, dz=height.
    """
    t = box3d.tensor[idx]
    x, y, z = float(t[0]), float(t[1]), float(t[2])
    # Swap: model has (w, l, h) at 3,4,5; Atlas needs dx=length, dy=width, dz=height
    dx = float(t[4])  # length
    dy = float(t[3])  # width
    dz = float(t[5])  # height
    # Convert prediction yaw to the same SECOND/LiDAR convention used by
    # gt_boxes in nuscenes_converter.py: gt_yaw = -nusc_yaw - pi / 2.
    yaw = wrap_yaw(-float(t[6]) - np.pi / 2)
    return bbox_to_str(np.array([x, y, z, dx, dy, dz, yaw]))


def match_gt_to_pred(
    gt_boxes: np.ndarray,
    gt_names: np.ndarray,
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    pred_labels: torch.Tensor,
    class_name: str = "car",
    iou_threshold: float = 0.5,
) -> List[Tuple[int, Optional[int], float]]:
    """
    Match each GT car to best overlapping prediction (IoU >= threshold).
    Returns list of (gt_idx, pred_idx, confidence) per GT car.
    pred_idx=None and confidence=0.0 if no match.
    """
    car_mask = gt_names == class_name
    gt_car_inds = np.where(car_mask)[0]
    pred_car_mask = pred_labels.cpu().numpy() == CAR_CLASS_ID
    pred_car_inds = np.where(pred_car_mask)[0]

    if len(gt_car_inds) == 0:
        return []

    # Match in the native MMDetection3D/nuScenes tensor convention.
    # The infos pkl stores GT as (x, y, z, w, l, h, yaw), which is the same
    # dimension order consumed by NuScenesDataset before wrapping boxes.
    gt_arr = gt_boxes[gt_car_inds]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gt_tensor = torch.from_numpy(gt_arr[:, :7]).float().to(device)

    if len(pred_car_inds) == 0:
        return [(int(i), None, 0.0) for i in gt_car_inds]

    pb = pred_boxes.tensor if hasattr(pred_boxes, "tensor") else pred_boxes
    pred_box_subset = pb[pred_car_inds].float().to(device)
    pred_score_subset = pred_scores[pred_car_inds].to(device)

    gt_boxes_obj = LiDARInstance3DBoxes(gt_tensor, box_dim=7, origin=(0.5, 0.5, 0))
    pred_boxes_obj = LiDARInstance3DBoxes(pred_box_subset, box_dim=pred_box_subset.shape[-1], origin=(0.5, 0.5, 0))

    iou_matrix = gt_boxes_obj.overlaps(gt_boxes_obj, pred_boxes_obj).cpu().numpy()

    results = []
    used_pred = set()
    for i, gt_global_idx in enumerate(gt_car_inds):
        ious = iou_matrix[i]
        best_pred_local = np.argmax(ious)
        best_iou = ious[best_pred_local]
        if best_iou >= iou_threshold and best_pred_local not in used_pred:
            used_pred.add(best_pred_local)
            conf = float(pred_score_subset[best_pred_local].cpu().numpy())
            results.append((int(gt_global_idx), int(pred_car_inds[best_pred_local]), conf))
        else:
            results.append((int(gt_global_idx), None, 0.0))

    return results


def get_data(
    data_id: str,
    nusc: "NuScenes",
    dataroot: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Load raw sensor data and ground-truth annotations for a sample.

    Args:
        data_id: nuScenes sample token.
        nusc: NuScenes API instance.
        dataroot: Override dataroot for paths (default: nusc.dataroot).

    Returns:
        Dict with keys: points (LiDAR), gt_boxes, gt_names, sample_record, lidar_path.
    """
    sample = nusc.get("sample", data_id)
    lidar_token = sample["data"]["LIDAR_TOP"]
    lidar_path_str, gt_boxes_nusc, _ = nusc.get_sample_data(lidar_token)
    lidar_path = Path(lidar_path_str)
    if not lidar_path.exists() and dataroot:
        lidar_path = Path(dataroot) / Path(lidar_path_str).name

    points = np.fromfile(str(lidar_path), dtype=np.float32)
    n = points.shape[0]
    points = points.reshape(-1, 5) if n % 5 == 0 else (points.reshape(-1, 4) if n % 4 == 0 else points.reshape(-1, 5))

    from mmdet3d.datasets.nuscenes_dataset import NuScenesDataset
    gt_boxes = []
    gt_names = []
    for b in gt_boxes_nusc:
        c = b.center
        w, l, h = b.wlh
        yaw = b.orientation.yaw_pitch_roll[0]
        yaw_sec = -yaw - np.pi / 2
        gt_boxes.append([c[0], c[1], c[2], w, l, h, yaw_sec])
        name = NuScenesDataset.NameMapping.get(b.name, b.name)
        gt_names.append(name)
    gt_boxes = np.array(gt_boxes, dtype=np.float32) if gt_boxes else np.zeros((0, 7), dtype=np.float32)
    gt_names = np.array(gt_names)

    return {
        "points": points,
        "gt_boxes": gt_boxes,
        "gt_names": gt_names,
        "sample_record": sample,
        "lidar_path": str(lidar_path),
    }


def get_new_atlas(
    data_id: str,
    nusc: "NuScenes",
    data_info: Dict[str, Any],
    det_result: Optional[Dict[str, Any]] = None,
    model=None,
    dataset=None,
    pipeline=None,
    iou_threshold: float = 0.25,
) -> List[Dict[str, Any]]:
    """
    Produce Atlas-formatted rows for a sample (one per GT car).

    Args:
        data_id: nuScenes sample token.
        nusc: NuScenes API instance (for scene_token).
        data_info: Single info dict from data_infos (with gt_boxes, gt_names, etc.).
        det_result: Precomputed detection dict (boxes_3d, scores_3d, labels_3d).
                    If None, runs inference via model/dataset/pipeline (not implemented for brevity;
                    use precomputed results from test.py --out).
        model, dataset, pipeline: For live inference (optional).
        iou_threshold: IoU threshold for GT-pred matching.

    Returns:
        List of dicts: scene_id, data_id, timestamp, class, confidence, gt_bbox, pred_bbox.
    """
    scene_token = ""
    try:
        sample = nusc.get("sample", data_id)
        scene_token = sample.get("scene_token", "")
    except Exception:
        pass

    gt_boxes = data_info.get("gt_boxes", np.zeros((0, 7)))
    gt_names = data_info.get("gt_names", np.array([]))
    if len(gt_names) == 0 and "gt_names" not in data_info:
        gt_names = np.array([])
    if isinstance(gt_names, (list, tuple)):
        gt_names = np.array(gt_names)

    car_mask = gt_names == "car"
    if not np.any(car_mask):
        return []

    timestamp = data_info.get("timestamp", 0)

    if det_result is None:
        pred_boxes = torch.zeros(0, 7)
        pred_scores = torch.zeros(0)
        pred_labels = torch.zeros(0, dtype=torch.long)
    else:
        pred_boxes = det_result["boxes_3d"]
        pred_scores = det_result["scores_3d"]
        pred_labels = det_result["labels_3d"]
        if hasattr(pred_boxes, "tensor"):
            pred_boxes = pred_boxes.tensor
        pred_boxes = pred_boxes.cpu()
        pred_scores = pred_scores.cpu()
        pred_labels = pred_labels.cpu()

    matches = match_gt_to_pred(
        gt_boxes, gt_names, pred_boxes, pred_scores, pred_labels,
        class_name="car", iou_threshold=iou_threshold,
    )

    rows = []
    for gt_idx, pred_idx, confidence in matches:
        gt_bbox_str = gt_box_to_str(gt_boxes[gt_idx])
        if pred_idx is not None and det_result is not None:
            pred_bbox_str = pred_box_to_str(det_result["boxes_3d"], pred_idx)
        else:
            pred_bbox_str = ""

        rows.append({
            "scene_id": scene_token,
            "data_id": data_id,
            "timestamp": int(timestamp),
            "class": "car",
            "confidence": round(float(confidence), 3),
            "gt_bbox": gt_bbox_str,
            "pred_bbox": pred_bbox_str,
        })

    return rows
