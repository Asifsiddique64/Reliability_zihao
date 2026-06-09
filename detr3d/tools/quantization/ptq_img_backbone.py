#!/usr/bin/env python3
"""
Post-training static INT8 quantization (PyTorch eager) for the *image backbone only*.

DETR3D uses a CNN backbone (VoVNet / ResNet) plus a transformer decoder with custom
3D cross-attention. Full-graph PTQ in PyTorch rarely works on that head without QAT
or deployment-specific tooling. Quantizing the backbone is the usual first step: it
cuts CNN compute and keeps the rest in FP32.

This script does not modify any existing repo files. It wraps `model.img_backbone`
with QuantStub/DeQuantStub, runs a short calibration loop on `cfg.data.test`, then
converts the backbone to quantized modules and saves a checkpoint.

Requirements:
  - Run on CPU for broad backend support (qnnpack / fbgemm).
  - Prefer `--fuse-conv-bn` before PTQ (matches `tools/test.py --fuse-conv-bn`).

Example:
  cd /path/to/detr3d
  python tools/quantization/ptq_img_backbone.py \\
    projects/configs/detr3d/detr3d_vovnet_gridmask_det_final_trainval_cbgs.py \\
    /path/to/ckpt.pth \\
    --out work_dirs/detr3d_backbone_int8.pth \\
    --calib-batches 32 \\
    --fuse-conv-bn

Eval still uses normal tools/test.py with the saved checkpoint; load the same config
and ensure the wrapped backbone is applied if you integrate this into a custom test
entry (otherwise use this script as a reference and wire the wrapper in your own
inference code).

For full-model INT8 on GPU, consider TensorRT or ONNX Runtime with calibration,
or quantization-aware training (QAT) with a reduced scope of layers.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint

# Repo root: .../detr3d
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet.datasets import replace_ImageToTensor

from tools.quantization.backbone_quant_wrap import BackboneQuantWrap
from tools.quantization.import_plugin import apply_custom_imports, apply_plugin_from_cfg
from tools.quantization.torch_quant_compat import get_torch_quantization

tq = get_torch_quantization()


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", help="config file path")
    p.add_argument("checkpoint", help="checkpoint file")
    p.add_argument("--out", required=True, help="output .pth path (state_dict checkpoint)")
    p.add_argument(
        "--backend",
        choices=("qnnpack", "fbgemm"),
        default="qnnpack",
        help="CPU quantized op backend (qnnpack: most Linux/ARM; fbgemm: x86)",
    )
    p.add_argument("--calib-batches", type=int, default=32, help="number of batches for calibration")
    p.add_argument(
        "--fuse-conv-bn",
        action="store_true",
        help="Fuse Conv+BN on the full model before PTQ (recommended)",
    )
    p.add_argument(
        "--cfg-options",
        nargs="+",
        action=DictAction,
        help="override config options, same as tools/test.py",
    )
    return p.parse_args()


def _build_test_loader(cfg: Config):
    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop("samples_per_gpu", 1)
        if samples_per_gpu > 1:
            cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max(ds_cfg.pop("samples_per_gpu", 1) for ds_cfg in cfg.data.test)
        if samples_per_gpu > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=min(4, cfg.data.workers_per_gpu),
        dist=False,
        shuffle=False,
    )
    return data_loader


def _calibrate(model, data_loader, num_batches: int) -> None:
    """Forward passes for observers. Use MMDataParallel(device_ids=[]) so mmcv scatter unwraps DataContainers for CPU."""
    model.eval()
    n = 0
    with torch.no_grad():
        for i, data in enumerate(data_loader):
            if i >= num_batches:
                break
            model(return_loss=False, rescale=False, **data)
            n += 1
    if n == 0:
        raise RuntimeError("Calibration saw zero batches; check cfg.data.test.")


def main():
    args = _parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    apply_custom_imports(cfg)
    apply_plugin_from_cfg(cfg, args.config)

    cfg.model.pretrained = None
    cfg.model.train_cfg = None

    # CPU quantized kernels: must use torch.backends, not torch.ao.quantization.backends
    torch.backends.quantized.engine = args.backend

    data_loader = _build_test_loader(cfg)

    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    # PTQ expects FP32; do not wrap_fp16 here.
    load_checkpoint(model, args.checkpoint, map_location="cpu")
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)

    backbone = model.img_backbone
    wrapped = BackboneQuantWrap(backbone)
    model.img_backbone = wrapped

    wrapped.qconfig = tq.get_default_qconfig(args.backend)
    tq.prepare(wrapped, inplace=True)

    print(f"[ptq] Calibrating on up to {args.calib_batches} batches (CPU, backend={args.backend})...")
    model_dp = MMDataParallel(model, device_ids=[])
    _calibrate(model_dp, data_loader, args.calib_batches)

    tq.convert(wrapped, inplace=True)

    out_sd = model.state_dict()
    payload = {
        "state_dict": out_sd,
        "meta": {
            "quantization": "ptq_eager_img_backbone",
            "backend": args.backend,
            "calib_batches": args.calib_batches,
            "source_checkpoint": args.checkpoint,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    torch.save(payload, args.out)
    print(f"[ptq] Saved quantized model checkpoint to {args.out}")
    print(
        "[ptq] Note: inference must use this checkpoint with the same wrapped backbone "
        "(QuantStub/quantized modules). Integrate loading in your runner or test script copy."
    )


if __name__ == "__main__":
    main()
