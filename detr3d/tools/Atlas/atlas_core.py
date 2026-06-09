"""
Condition-aware ATLAS core: get_data, get_new_atlas, and bbox utilities.

Implements GT-centric matching: one Atlas row per GT car, with matched prediction
(confidence, pred_bbox) or (0.00, "") if no match.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
import torch

if TYPE_CHECKING:
    from nuscenes.nuscenes import NuScenes

# Project root for imports
_PROJ_ROOT = Path(__file__).resolve().parent.parent.parent
import sys  # noqa: E402

if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from mmdet3d.core.bbox import LiDARInstance3DBoxes  # noqa: E402
from mmdet3d.core.bbox.structures.base_box3d import BaseInstance3DBoxes  # noqa: E402

# Car class index in NuScenes
CAR_CLASS_ID = 0  # NuScenesDataset.CLASSES: car is index 0


def bbox_to_str(box: np.ndarray, decimals: int = 2) -> str:
    """Convert 3D box to Atlas format string [x, y, z, dx, dy, dz, yaw]."""
    vals = [round(float(v), decimals) for v in box[:7]]
    return "[" + ", ".join(str(v) for v in vals) + "]"


def gt_box_to_str(gt_row: np.ndarray) -> str:
    """
    Convert nuScenes GT box to Atlas format.

    DETR3D's nuscenes_converter stores gt_boxes as:
      (x, y, z, w, l, h, yaw)   ← same as standard mmdet3d / BEVFusion
      index 3 = w (width,  y-extent)
      index 4 = l (length, x-extent)
      index 5 = h (height)
      index 6 = yaw in LiDAR convention (stored as -rots - pi/2)

    Atlas format: (x, y, z, dx=length, dy=width, dz=height, yaw).

    IMPORTANT: The raw infos yaw range is [-3*pi/2, pi/2).  The model always
    predicts yaw in (-pi, pi] (via atan2).  For boxes with nuScenes quaternion
    yaw rots ∈ (pi/2, pi], the infos yaw falls below -pi and would appear to
    differ from pred yaw by 2*pi.  We normalize to (-pi, pi] here.
    """
    x, y, z = float(gt_row[0]), float(gt_row[1]), float(gt_row[2])
    # infos convention: index 3 = w (width/y-extent), index 4 = l (length/x-extent)
    dx = float(gt_row[3])  # length (x-extent)
    dy = float(gt_row[4])  # width  (y-extent)
    dz = float(gt_row[5])  # height
    # Normalize yaw to (-pi, pi] to match model prediction convention.
    yaw = float(gt_row[6])
    yaw = yaw - 2 * np.pi * np.floor(yaw / (2 * np.pi) + 0.5)
    return bbox_to_str(np.array([x, y, z, dx, dy, dz, yaw]))


def pred_box_to_str(box3d: BaseInstance3DBoxes, idx: int) -> str:
    """
    Convert model prediction box (LiDARInstance3DBoxes) to Atlas format.

    DETR3D's get_bboxes() explicitly converts z before packing into
    LiDARInstance3DBoxes:
        bboxes[:, 2] = cz - h * 0.5   (z_center → z_bottom)
    So .tensor[:, 2] is z_BOTTOM.  Atlas spec requires z = box center,
    so we convert back:
        z_center = z_bottom + dz / 2

    Tensor indices (DETR3D nuScenes convention):
      index 3 = w (width,  y-extent)
      index 4 = l (length, x-extent)
      index 5 = h (height)
      index 6 = yaw (already in (-pi, pi] from atan2 decoding)

    Atlas format: (x, y, z_center, dx=length, dy=width, dz=height, yaw).
    """
    t = box3d.tensor[idx]
    x, y = float(t[0]), float(t[1])
    dx = float(t[4])  # length (x-extent, index 4 = l)
    dy = float(t[3])  # width  (y-extent, index 3 = w)
    dz = float(t[5])  # height
    z_center = float(t[2]) + dz / 2  # z_bottom → z_center (spec: box center)

    # Yaw convention fix:
    # DETR3D's nuscenes_converter stores dims as [w, l, h] (no reordering).
    # LiDARInstance3DBoxes treats index-3 as x_size.  So during training the
    # model learns yaw = "direction of WIDTH" = true_heading + π/2.
    # Subtract π/2 here to convert back to true car heading for the Atlas.
    yaw_model = float(t[6])
    yaw = yaw_model - np.pi / 2
    yaw = float(yaw - 2 * np.pi * np.floor(yaw / (2 * np.pi) + 0.5))
    return bbox_to_str(np.array([x, y, z_center, dx, dy, dz, yaw]))


def match_gt_to_pred(
    gt_boxes: np.ndarray,
    gt_names: np.ndarray,
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    pred_labels: torch.Tensor,
    class_name: str = "car",
    iou_threshold: float = 0.2,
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

    # GT: (x,y,z_center,w,l,h,yaw_true) from nuScenes pkl.
    gt_arr = gt_boxes[gt_car_inds]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Yaw convention alignment for IoU:
    # DETR3D's pkl stores dims as [w, l, h] (no reordering).  When the training
    # pipeline wraps these into LiDARInstance3DBoxes, index-3 (= w) is treated
    # as x_size.  The model therefore learns to predict yaw = direction of WIDTH
    # = true_heading + π/2.  To compute valid BEV IoU between GT and pred we
    # must rotate the GT yaw by +π/2 so that both boxes use the same
    # "x_size = width" convention; the actual box footprint then matches.
    gt_arr_iou = gt_arr.copy()
    gt_arr_iou[:, 6] = gt_arr[:, 6] + np.pi / 2

    gt_tensor = torch.from_numpy(
        np.concatenate(
            [gt_arr_iou[:, :3], gt_arr_iou[:, [3, 4, 5]], gt_arr_iou[:, 6:7]], axis=1
        )
    ).float().to(device)

    if len(pred_car_inds) == 0:
        return [(int(i), None, 0.0) for i in gt_car_inds]

    pb = pred_boxes.tensor if hasattr(pred_boxes, "tensor") else pred_boxes
    pred_box_subset = pb[pred_car_inds].float().to(device)
    pred_score_subset = pred_scores[pred_car_inds].to(device)

    # GT boxes from the nuScenes pkl store z as the BOX CENTER (b.center from
    # nuscenes_converter, no reordering of dims → (x,y,z_center,w,l,h,yaw)).
    # LiDARInstance3DBoxes canonical form is origin=(0.5,0.5,0) (z = bottom).
    # Passing origin=(0.5,0.5,0.5) tells mmdet3d z is the center so it shifts
    # internally before computing IoU.
    gt_boxes_obj = LiDARInstance3DBoxes(gt_tensor, box_dim=7, origin=(0.5, 0.5, 0.5))
    # Pred boxes: DETR3D get_bboxes() already converts z_center → z_bottom,
    # so pred tensor has z = bottom → origin=(0.5,0.5,0) is correct.
    pred_boxes_obj = LiDARInstance3DBoxes(
        pred_box_subset, box_dim=pred_box_subset.shape[-1], origin=(0.5, 0.5, 0)
    )

    iou_matrix = LiDARInstance3DBoxes.overlaps(gt_boxes_obj, pred_boxes_obj).cpu().numpy()

    results: List[Tuple[int, Optional[int], float]] = []
    used_pred: set = set()
    for i, gt_global_idx in enumerate(gt_car_inds):
        ious = iou_matrix[i]
        # Iterate best → worst so that if the top match is already claimed by
        # an earlier GT, we still try the next valid candidate instead of
        # immediately falling back to confidence=0.
        matched = False
        for best_pred_local in np.argsort(ious)[::-1]:
            if ious[best_pred_local] < iou_threshold:
                break
            if best_pred_local not in used_pred:
                used_pred.add(best_pred_local)
                conf = float(pred_score_subset[best_pred_local].cpu().numpy())
                results.append((int(gt_global_idx), int(pred_car_inds[best_pred_local]), conf))
                matched = True
                break
        if not matched:
            results.append((int(gt_global_idx), None, 0.0))

    return results


def get_data(
    data_id: str,
    nusc: "NuScenes",
    dataroot: Optional[str] = None,
) -> Dict[str, Any]:
    """Load raw data and GT for a nuScenes sample (not used in export path)."""
    sample = nusc.get("sample", data_id)
    lidar_token = sample["data"]["LIDAR_TOP"]
    lidar_path_str, gt_boxes_nusc, _ = nusc.get_sample_data(lidar_token)
    lidar_path = Path(lidar_path_str)
    if not lidar_path.exists() and dataroot:
        lidar_path = Path(dataroot) / Path(lidar_path_str).name

    points = np.fromfile(str(lidar_path), dtype=np.float32)
    n = points.shape[0]
    points = (
        points.reshape(-1, 5)
        if n % 5 == 0
        else (points.reshape(-1, 4) if n % 4 == 0 else points.reshape(-1, 5))
    )

    from mmdet3d.datasets.nuscenes_dataset import NuScenesDataset

    gt_boxes = []
    gt_names = []
    for b in gt_boxes_nusc:
        c = b.center
        w, l, h = b.wlh
        yaw = b.orientation.yaw_pitch_roll[0]
        yaw_sec = -yaw - np.pi / 2
        gt_boxes.append([c[0], c[1], c[2], l, w, h, yaw_sec])
        name = NuScenesDataset.NameMapping.get(b.name, b.name)
        gt_names.append(name)
    gt_boxes = (
        np.array(gt_boxes, dtype=np.float32)
        if gt_boxes
        else np.zeros((0, 7), dtype=np.float32)
    )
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
    iou_threshold: float = 0.2,
) -> List[Dict[str, Any]]:
    """
    Produce Atlas rows for a sample (one per GT car).

    Works with DETR3D/mmdet3d result format:
      - list of dicts with 'boxes_3d','scores_3d','labels_3d'
      - or nested under 'pts_bbox'/'img_bbox'.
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

    # Normalize det_result
    if det_result is None:
        pred_boxes = torch.zeros(0, 7)
        pred_scores = torch.zeros(0)
        pred_labels = torch.zeros(0, dtype=torch.long)
        boxes_for_str = None
        obj_feats = None
    else:
        if "pts_bbox" in det_result:
            det = det_result["pts_bbox"]
        elif "img_bbox" in det_result:
            det = det_result["img_bbox"]
        else:
            det = det_result
        pred_boxes = det["boxes_3d"]
        pred_scores = det["scores_3d"]
        pred_labels = det["labels_3d"]
        boxes_for_str = det["boxes_3d"]
        if hasattr(pred_boxes, "tensor"):
            pred_boxes = pred_boxes.tensor
        pred_boxes = pred_boxes.cpu()
        pred_scores = pred_scores.cpu()
        pred_labels = pred_labels.cpu()
        obj_feats = det.get("obj_feats", None)
        if obj_feats is not None and hasattr(obj_feats, "cpu"):
            obj_feats = obj_feats.cpu().numpy()

    matches = match_gt_to_pred(
        gt_boxes, gt_names, pred_boxes, pred_scores, pred_labels,
        class_name="car", iou_threshold=iou_threshold,
    )

    rows: List[Dict[str, Any]] = []
    for gt_idx, pred_idx, confidence in matches:
        gt_bbox_str = gt_box_to_str(gt_boxes[gt_idx])
        if pred_idx is not None and boxes_for_str is not None:
            pred_bbox_str = pred_box_to_str(boxes_for_str, pred_idx)
            if obj_feats is not None and 0 <= pred_idx < obj_feats.shape[0]:
                obj_feat_vec = obj_feats[pred_idx].tolist()
            else:
                obj_feat_vec = []
        else:
            pred_bbox_str = ""
            obj_feat_vec = []

        rows.append({
            "scene_id": scene_token,
            "data_id": data_id,
            "timestamp": int(timestamp),
            "class": "car",
            "confidence": round(confidence, 3),
            "gt_bbox": gt_bbox_str,
            "pred_bbox": pred_bbox_str,
            "obj_feat": obj_feat_vec,
        })

    return rows

