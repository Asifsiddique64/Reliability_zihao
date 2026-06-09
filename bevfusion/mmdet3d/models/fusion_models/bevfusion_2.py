from __future__ import annotations

from typing import Any, Dict, List

import torch

from mmdet3d.models import FUSIONMODELS

from .bevfusion import BEVFusion


@FUSIONMODELS.register_module()
class BEVFusion2(BEVFusion):
    """
    BEVFusion variant that exports additional per-box score components during
    inference (saved into results.pkl via tools/test.py --out).

    Additional keys per sample:
      - scores_3d_heatmap: heatmap sigmoid term (class-aligned)
      - scores_3d_quality: query_heatmap_score term (class-aligned)

    The original keys remain:
      - boxes_3d, scores_3d (final), labels_3d
    """

    def forward(
        self,
        points=None,
        img=None,
        radar=None,
        metas=None,
        gt_bboxes_3d=None,
        gt_labels_3d=None,
        gt_masks_bev=None,
        gt_masks_bev_panoptic=None,
        **kwargs,
    ):
        features = []
        for sensor in self.encoders:
            if sensor == "camera":
                feature, auxiliary_losses = self.encoders[sensor](img, radar, metas)
            elif sensor == "radar":
                feature = self.encoders[sensor](radar, metas)
            else:
                feature = self.encoders[sensor](points, metas)
            features.append(feature)

        if self.fuser is not None:
            x = self.fuser(features)
        else:
            assert len(features) == 1, features
            x = features[0]

        batch_size = x.shape[0]

        x = self.decoder["backbone"](x)
        x = self.decoder["neck"](x)

        if self.training:
            # defer to base class training behavior
            return super().forward(
                points=points,
                img=img,
                radar=radar,
                metas=metas,
                gt_bboxes_3d=gt_bboxes_3d,
                gt_labels_3d=gt_labels_3d,
                gt_masks_bev=gt_masks_bev,
                gt_masks_bev_panoptic=gt_masks_bev_panoptic,
                **kwargs,
            )

        outputs: List[Dict[str, Any]] = [{} for _ in range(batch_size)]
        for type, head in self.heads.items():
            if type == "object":
                pred_dict = head(x, metas)
                if hasattr(head, "get_bboxes_with_components"):
                    bboxes = head.get_bboxes_with_components(pred_dict, metas)
                    # same structure as original: rets[layer][batch]
                    # TransFusion uses 1 decoder layer by default.
                    bboxes = bboxes[-1]
                    for k, (boxes, scores, labels, scores_hm, scores_q) in enumerate(bboxes):
                        outputs[k].update(
                            {
                                "boxes_3d": boxes.to("cpu"),
                                "scores_3d": scores.cpu(),
                                "labels_3d": labels.cpu(),
                                "scores_3d_heatmap": scores_hm.cpu(),
                                "scores_3d_quality": scores_q.cpu(),
                            }
                        )
                else:
                    bboxes = head.get_bboxes(pred_dict, metas)
                    for k, (boxes, scores, labels) in enumerate(bboxes):
                        outputs[k].update(
                            {
                                "boxes_3d": boxes.to("cpu"),
                                "scores_3d": scores.cpu(),
                                "labels_3d": labels.cpu(),
                            }
                        )
            elif type == "map":
                logits = head(x)
                for k in range(batch_size):
                    outputs[k].update(
                        {"masks_bev": logits[k].cpu(), "gt_masks_bev": gt_masks_bev[k].cpu()}
                    )
            else:
                raise ValueError(f"unsupported head: {type}")

        return outputs

