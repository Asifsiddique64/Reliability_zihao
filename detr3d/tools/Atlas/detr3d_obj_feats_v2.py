"""
DETR3D v2 model pieces that expose object-level features (decoder query
embeddings) ALIGNED 1:1 with each emitted detection, for Atlas export.

Background
----------
The stock ``Detr3DHead.forward`` already stashes::

    self._obj_feats = hs[-1]            # (bs, num_query, embed_dims)

i.e. one 256-d embedding per query (900) in *raw query order*.  But the final
detections are produced by ``NMSFreeCoder.decode_single`` which:

    1. flattens cls_scores to (num_query * num_classes) and takes ``topk``,
    2. maps back to a query slot ``bbox_index = topk_idx // num_classes``,
    3. applies a ``post_center_range`` (+ optional score) mask.

So the output boxes are reordered & filtered, and the stock detector
(``Detr3D.simple_test_pts``) does not attach features at all.  Indexing raw
``_obj_feats`` by the output-box position (as the Atlas exporter does via
``obj_feats[pred_idx]``) would therefore return the WRONG query's embedding.

This module provides three thin subclasses that fix both problems without
touching any existing project file:

    * ``NMSFreeCoderV2``  - same decode, but also returns ``query_index``
      (the query slot that produced each surviving box, in output order).
    * ``Detr3DHeadV2``    - gathers the matching query embeddings per image
      (in output-box order) and stores them back in ``self._obj_feats`` as a
      list of (num_boxes_i, embed_dims) tensors.
    * ``Detr3D_V2``       - attaches that aligned feature to every detection
      in the result dict under ``obj_feats``.

Usage
-----
Import this module so the classes register, then point the config at them::

    cfg.model.type = 'Detr3D_V2'
    cfg.model.pts_bbox_head.type = 'Detr3DHeadV2'
    cfg.model.pts_bbox_head.bbox_coder.type = 'NMSFreeCoderV2'

See tools/Atlas/test_obj_feats_v2.py for a ready-made driver.
"""

from __future__ import annotations

import torch

from mmdet.core.bbox.builder import BBOX_CODERS
from mmdet.models import DETECTORS, HEADS
from mmdet3d.core import bbox3d2result

from projects.mmdet3d_plugin.core.bbox.coders.nms_free_coder import NMSFreeCoder
from projects.mmdet3d_plugin.core.bbox.util import denormalize_bbox
from projects.mmdet3d_plugin.models.dense_heads.detr3d_head import Detr3DHead
from projects.mmdet3d_plugin.models.detectors.detr3d import Detr3D


@BBOX_CODERS.register_module()
class NMSFreeCoderV2(NMSFreeCoder):
    """NMS-free coder that also reports the source query index per box."""

    def decode_single(self, cls_scores, bbox_preds):
        max_num = self.max_num

        cls_scores = cls_scores.sigmoid()
        scores, indexs = cls_scores.view(-1).topk(max_num)
        labels = indexs % self.num_classes
        bbox_index = indexs // self.num_classes
        bbox_preds = bbox_preds[bbox_index]

        final_box_preds = denormalize_bbox(bbox_preds, self.pc_range)
        final_scores = scores
        final_preds = labels

        # Use a local tensor (do NOT mutate self.post_center_range in place).
        if self.score_threshold is not None:
            thresh_mask = final_scores > self.score_threshold
        if self.post_center_range is not None:
            post_center_range = torch.tensor(
                self.post_center_range, device=scores.device)
            mask = (final_box_preds[..., :3] >=
                    post_center_range[:3]).all(1)
            mask &= (final_box_preds[..., :3] <=
                     post_center_range[3:]).all(1)

            if self.score_threshold:
                mask &= thresh_mask

            boxes3d = final_box_preds[mask]
            scores = final_scores[mask]
            labels = final_preds[mask]
            # Query slot (0..num_query-1) that produced each surviving box.
            query_index = bbox_index[mask]
            predictions_dict = {
                'bboxes': boxes3d,
                'scores': scores,
                'labels': labels,
                'query_index': query_index,
            }
        else:
            raise NotImplementedError(
                'Need to reorganize output as a batch, only '
                'support post_center_range is not None for now!')
        return predictions_dict


@HEADS.register_module()
class Detr3DHeadV2(Detr3DHead):
    """Detr3D head emitting object-level features aligned to detections.

    Requires the bbox_coder to be ``NMSFreeCoderV2`` (so ``decode`` returns a
    ``query_index`` per output box).
    """

    def get_bboxes(self, preds_dicts, img_metas, rescale=False):
        # Raw per-query features saved by Detr3DHead.forward():
        #   (bs, num_query, embed_dims), raw query order.
        raw_obj_feats = getattr(self, '_obj_feats', None)

        decoded = self.bbox_coder.decode(preds_dicts)
        num_samples = len(decoded)
        ret_list = []
        aligned_feats = []
        for i in range(num_samples):
            preds = decoded[i]
            bboxes = preds['bboxes']
            bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5
            bboxes = img_metas[i]['box_type_3d'](bboxes, 9)
            scores = preds['scores']
            labels = preds['labels']
            ret_list.append([bboxes, scores, labels])

            if raw_obj_feats is not None and 'query_index' in preds:
                qidx = preds['query_index']
                # (num_boxes_i, embed_dims), aligned to output box order.
                aligned_feats.append(raw_obj_feats[i][qidx])
            else:
                aligned_feats.append(None)

        # Replace the raw features with the aligned, per-image list.
        if raw_obj_feats is not None:
            self._obj_feats = aligned_feats

        return ret_list


@DETECTORS.register_module()
class Detr3D_V2(Detr3D):
    """Detr3D detector that attaches aligned object-level features to results."""

    def simple_test_pts(self, x, img_metas, rescale=False):
        outs = self.pts_bbox_head(x, img_metas)
        bbox_list = self.pts_bbox_head.get_bboxes(
            outs, img_metas, rescale=rescale)

        obj_feats = getattr(self.pts_bbox_head, '_obj_feats', None)
        bbox_results = []
        for img_id, (bboxes, scores, labels) in enumerate(bbox_list):
            result = bbox3d2result(bboxes, scores, labels)
            if (isinstance(obj_feats, (list, tuple))
                    and img_id < len(obj_feats)
                    and obj_feats[img_id] is not None):
                result['obj_feats'] = obj_feats[img_id].detach().cpu()
            bbox_results.append(result)
        return bbox_results
