"""Load a checkpoint produced by ptq_img_backbone.py (wrapped + converted backbone)."""

from __future__ import annotations

import torch
import torch.nn as nn

from tools.quantization.torch_quant_compat import get_torch_quantization

tq = get_torch_quantization()

from mmdet3d.models import build_model
from mmcv import Config
from mmcv.runner import load_checkpoint

from tools.quantization.import_plugin import apply_custom_imports, apply_plugin_from_cfg
from tools.quantization.backbone_quant_wrap import BackboneQuantWrap


def build_model_for_ptq_inference(
    cfg: Config,
    config_path: str,
    quant_ckpt_path: str,
    *,
    backend: str = "qnnpack",
    map_location: str = "cpu",
) -> nn.Module:
    """
    Build Detr3D, attach the same PTQ backbone wrapper as ptq_img_backbone.py,
    run prepare/convert (required for module types to match), then load weights.

    Use map_location='cpu' for quantized CPU inference.
    """
    apply_custom_imports(cfg)
    apply_plugin_from_cfg(cfg, config_path)

    cfg.model.pretrained = None
    cfg.model.train_cfg = None

    torch.backends.quantized.engine = backend

    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    wrapped = BackboneQuantWrap(model.img_backbone)
    model.img_backbone = wrapped
    wrapped.qconfig = tq.get_default_qconfig(backend)
    tq.prepare(wrapped, inplace=True)
    tq.convert(wrapped, inplace=True)

    ckpt = load_checkpoint(model, quant_ckpt_path, map_location=map_location, strict=True)
    if isinstance(ckpt, dict) and ckpt.get("meta"):
        if hasattr(model, "CLASSES") and "CLASSES" in ckpt["meta"]:
            model.CLASSES = ckpt["meta"]["CLASSES"]
    model.eval()
    return model
