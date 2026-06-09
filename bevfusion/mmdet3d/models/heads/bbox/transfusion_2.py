from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F

from mmdet3d.core import circle_nms, xywhr2xyxyr
from mmdet3d.ops.iou3d.iou3d_utils import nms_gpu
from mmdet3d.models.builder import HEADS

from .transfusion import TransFusionHead


@HEADS.register_module()
class TransFusionHead2(TransFusionHead):
    """
    TransFusion head variant that can return per-box score components in addition
    to the final score used by the model.

    Output score components (per box):
    - scores_final: existing score used for ranking / NMS (same as original get_bboxes)
    - scores_heatmap: sigmoid(heatmap) term (class-aligned to the selected label)
    - scores_quality: query_heatmap_score term (class-aligned)

    Requires bbox_coder type TransFusionBBoxCoder2 (so decode returns proposal inds).
    """

    @torch.no_grad()
    def get_bboxes_with_components(
        self, preds_dicts, metas, img=None, rescale: bool = False, for_roi: bool = False
    ) -> List[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]]:
        rets = []
        for layer_id, preds_dict in enumerate(preds_dicts):
            batch_size = preds_dict[0]["heatmap"].shape[0]

            # Per-class per-proposal terms
            heatmap_sigmoid = preds_dict[0]["heatmap"][..., -self.num_proposals :].sigmoid()
            one_hot = F.one_hot(self.query_labels, num_classes=self.num_classes).permute(0, 2, 1)
            heatmap_term = heatmap_sigmoid * one_hot

            quality_full = preds_dict[0]["query_heatmap_score"] * one_hot

            # Reduce to per-proposal scalar aligned with the chosen class
            score_heatmap_prop = heatmap_term.max(1, keepdims=False).values  # [B, P]
            score_quality_prop = quality_full.max(1, keepdims=False).values  # [B, P]

            # Final score as used by the original head (heatmap_term * quality_term)
            batch_score = heatmap_term * preds_dict[0]["query_heatmap_score"]

            batch_center = preds_dict[0]["center"][..., -self.num_proposals :]
            batch_height = preds_dict[0]["height"][..., -self.num_proposals :]
            batch_dim = preds_dict[0]["dim"][..., -self.num_proposals :]
            batch_rot = preds_dict[0]["rot"][..., -self.num_proposals :]
            batch_vel = None
            if "vel" in preds_dict[0]:
                batch_vel = preds_dict[0]["vel"][..., -self.num_proposals :]

            temp = self.bbox_coder.decode(
                batch_score,
                batch_rot,
                batch_dim,
                batch_center,
                batch_height,
                batch_vel,
                filter=True,
            )

            if self.test_cfg["dataset"] == "nuScenes":
                self.tasks = [
                    dict(num_class=8, class_names=[], indices=[0, 1, 2, 3, 4, 5, 6, 7], radius=-1),
                    dict(num_class=1, class_names=["pedestrian"], indices=[8], radius=0.175),
                    dict(num_class=1, class_names=["traffic_cone"], indices=[9], radius=0.175),
                ]
            elif self.test_cfg["dataset"] == "Waymo":
                self.tasks = [
                    dict(num_class=1, class_names=["Car"], indices=[0], radius=0.7),
                    dict(num_class=1, class_names=["Pedestrian"], indices=[1], radius=0.7),
                    dict(num_class=1, class_names=["Cyclist"], indices=[2], radius=0.7),
                ]

            ret_layer = []
            for i in range(batch_size):
                boxes3d = temp[i]["bboxes"]
                scores_final = temp[i]["scores"]
                labels = temp[i]["labels"]
                inds = temp[i].get("inds", None)

                if inds is None:
                    raise RuntimeError(
                        "TransFusionHead2 requires bbox_coder to return `inds`. "
                        "Use bbox_coder.type=TransFusionBBoxCoder2 in the config."
                    )

                scores_heatmap = score_heatmap_prop[i][inds]
                scores_quality = score_quality_prop[i][inds]

                # adopt same NMS behavior as the original head
                if self.test_cfg["nms_type"] is not None:
                    keep_mask = torch.zeros_like(scores_final)
                    for task in self.tasks:
                        task_mask = torch.zeros_like(scores_final)
                        for cls_idx in task["indices"]:
                            task_mask += labels == cls_idx
                        task_mask = task_mask.bool()
                        if task["radius"] > 0:
                            if self.test_cfg["nms_type"] == "circle":
                                boxes_for_nms = torch.cat(
                                    [boxes3d[task_mask][:, :2], scores_final[:, None][task_mask]],
                                    dim=1,
                                )
                                task_keep_indices = torch.tensor(
                                    circle_nms(boxes_for_nms.detach().cpu().numpy(), task["radius"])
                                )
                            else:
                                boxes_for_nms = xywhr2xyxyr(
                                    metas[i]["box_type_3d"](boxes3d[task_mask][:, :7], 7).bev
                                )
                                top_scores = scores_final[task_mask]
                                task_keep_indices = nms_gpu(
                                    boxes_for_nms, top_scores, thresh=task["radius"]
                                )
                            task_keep_mask = torch.zeros_like(scores_final[task_mask])
                            task_keep_mask[task_keep_indices] = 1
                            keep_mask[task_mask] = task_keep_mask
                        else:
                            keep_mask[task_mask] = 1

                    keep_mask = keep_mask.bool()
                    boxes3d = boxes3d[keep_mask]
                    scores_final = scores_final[keep_mask]
                    labels = labels[keep_mask]
                    scores_heatmap = scores_heatmap[keep_mask]
                    scores_quality = scores_quality[keep_mask]

                ret_layer.append((boxes3d, scores_final, labels, scores_heatmap, scores_quality))

            rets.append(ret_layer)

        return rets

