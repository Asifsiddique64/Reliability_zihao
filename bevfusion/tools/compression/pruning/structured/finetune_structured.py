#!/usr/bin/env python
"""Fine-tune a structured-pruned BEVFusion model to recover accuracy.

The pruned model must be loaded from the **.pt** file (full model), not the .pth
state_dict, because the architecture (channel counts) has changed.

Usage:
    torchpack dist-run -np 8 python tools/compression/pruning/structured/finetune_structured.py \\
        configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \\
        pretrained/tp_cam_backbone_25pct_full_model.pt \\
        --optimizer.lr 2.0e-5 \\
        --optimizer.weight_decay 0.001 \\
        --max_epochs 8

Recommended for fine-tuning (override on command line):
  - --optimizer.lr 2e-5 or 5e-5 (much lower than full training)
  - --optimizer.weight_decay 0.001
  - --max_epochs 8 (or 5–10)
  - --samples_per_gpu 2
  - --data.workers_per_gpu 2
  - --freeze-camera (optional): freeze camera backbone and only train decoder + head
  - --val-mini: use NuScenes mini for validation (faster); training still uses full NuScenes
  - --train-data-fraction 0.25  (or 0.1): use 1/4 or 1/10 of training data (via load_interval)
  - If you see "cuda execution failed with error 2" (OOM in spconv), reduce batch size:
    --data.samples_per_gpu 2  (default is often 6)
"""

import argparse
import gc
import os
import random
import time

import numpy as np
import torch.nn as nn
import torch
from mmcv import Config
from torchpack import distributed as dist
from torchpack.environ import auto_set_run_dir, set_run_dir
from torchpack.utils.config import configs

from mmdet3d.apis import train_model
from mmdet3d.datasets import build_dataset
from mmdet3d.utils import get_root_logger, convert_sync_batchnorm, recursive_eval


# Keys only used by CosineAnnealing / warmup LR hooks — must not be passed to CyclicLrUpdaterHook.
_LR_CONFIG_COSINE_ONLY_KEYS = frozenset(
    (
        "min_lr_ratio",
        "min_lr",
        "warmup",
        "warmup_iters",
        "warmup_ratio",
        "warmup_by_epoch",
    )
)


def _sanitize_lr_config(cfg: Config) -> None:
    """Drop LR keys from parent configs that are invalid for the active policy.

    Torchpack merges YAML dicts deeply; e.g. ``lssfpn/default.yaml`` sets CosineAnnealing
    options while ``swint/default.yaml`` sets ``policy: cyclic``. The merged ``lr_config``
    then still contains ``min_lr_ratio``, which CyclicLrUpdaterHook rejects.
    """
    lc = cfg.get("lr_config")
    if not isinstance(lc, dict):
        return
    policy = str(lc.get("policy", "")).lower()
    if policy == "cyclic":
        for k in _LR_CONFIG_COSINE_ONLY_KEYS:
            lc.pop(k, None)


class NeckWithAdapter(nn.Module):
    """Wraps pruned neck and projects its output back to expected_channels (e.g. 256)."""

    def __init__(self, neck: nn.Module, pruned_out_channels: int, expected_channels: int = 256):
        super().__init__()
        self.neck = neck
        self.adapter = (
            nn.Conv2d(pruned_out_channels, expected_channels, 1)
            if pruned_out_channels != expected_channels
            else None
        )

    def forward(self, x):
        out = self.neck(x)
        if not isinstance(out, (list, tuple)):
            out = [out]
        if self.adapter is not None:
            out = [self.adapter(t) for t in out]
        return tuple(out)


def main():
    dist.init()

    parser = argparse.ArgumentParser(
        description="Fine-tune structured-pruned BEVFusion (load from .pt)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("config", metavar="FILE", help="Config file (same as training)")
    parser.add_argument(
        "pruned_model_pt",
        metavar="PRUNED.PT",
        help="Path to pruned full model saved as .pt (e.g. tp_cam_backbone_25pct_full_model.pt)",
    )
    parser.add_argument("--run-dir", metavar="DIR", help="Run directory")
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip validation after each epoch",
    )
    parser.add_argument(
        "--freeze-camera",
        action="store_true",
        help="Freeze camera encoder and only train decoder + heads",
    )
    parser.add_argument(
        "--val-mini",
        action="store_true",
        help="Use NuScenes mini for validation (faster); training still on full NuScenes",
    )
    parser.add_argument(
        "--samples-per-gpu",
        type=int,
        default=None,
        metavar="N",
        help="Samples per GPU (default: from config). Use 2 or 4 if you get CUDA OOM in spconv.",
    )
    parser.add_argument(
        "--train-data-fraction",
        type=float,
        default=None,
        metavar="F",
        help="Use a fraction of training data, e.g. 0.25 for 1/4 or 0.1 for 1/10 (sets load_interval).",
    )
    args, opts = parser.parse_known_args()

    if args.samples_per_gpu is not None:
        opts = list(opts) + [f"data.samples_per_gpu={args.samples_per_gpu}"]

    if args.train_data_fraction is not None:
        f = args.train_data_fraction
        if not (0 < f <= 1):
            raise ValueError("--train-data-fraction must be in (0, 1], e.g. 0.25 or 0.1")
        load_interval = max(1, int(round(1 / f)))
        opts = list(opts) + [f"data.train.dataset.load_interval={load_interval}"]

    # If --val-mini: point validation to nuscenes_mini so val runs faster
    if args.val_mini:
        opts = list(opts) + [
            "data.val.dataset_root=data/nuscenes_mini/",
            "data.val.ann_file=data/nuscenes_mini/nuscenes_infos_val.pkl",
        ]

    configs.load(args.config, recursive=True)
    configs.update(opts)

    cfg = Config(recursive_eval(configs), filename=args.config)
    _sanitize_lr_config(cfg)

    # Disable load_from so the runner does not load a checkpoint (we already load the model below)
    cfg.load_from = None
    cfg.resume_from = None

    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    torch.cuda.set_device(dist.local_rank())

    if args.run_dir is None:
        args.run_dir = auto_set_run_dir()
    else:
        set_run_dir(args.run_dir)
    cfg.run_dir = args.run_dir

    cfg.dump(os.path.join(cfg.run_dir, "configs.yaml"))

    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    log_file = os.path.join(cfg.run_dir, f"{timestamp}.log")
    logger = get_root_logger(log_file=log_file)
    if args.val_mini:
        logger.info(
            "Validation uses NuScenes mini (data/nuscenes_mini/); training uses full NuScenes."
        )
    if args.train_data_fraction is not None:
        load_interval = max(1, int(round(1 / args.train_data_fraction)))
        logger.info(
            f"Training uses {args.train_data_fraction:.2%} of data (load_interval={load_interval})."
        )
    logger.info(f"Config:\n{cfg.dump()}")

    if cfg.seed is not None:
        logger.info(f"Set random seed to {cfg.seed}, deterministic: {cfg.deterministic}")
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if cfg.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    # Load pruned model from .pt (full model, not state_dict)
    pt_path = args.pruned_model_pt
    if not os.path.isfile(pt_path):
        raise FileNotFoundError(f"Pruned model not found: {pt_path}")
    logger.info(f"Loading pruned model from {pt_path}")
    ckpt = torch.load(pt_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model" in ckpt:
        model = ckpt["model"]
        if ckpt.get("meta"):
            logger.info(f"Pruned model meta: {ckpt['meta']}")
    else:
        model = ckpt
    del ckpt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"Expected nn.Module from {pt_path}, got {type(model)}")

    if args.freeze_camera:
        for name, param in model.named_parameters():
            if "encoders" in name and "camera" in name:
                param.requires_grad = False
        logger.info("Camera encoder frozen; only decoder + heads will be trained.")

    if cfg.get("sync_bn", None):
        if not isinstance(cfg["sync_bn"], dict):
            cfg["sync_bn"] = dict(exclude=[])
        model = convert_sync_batchnorm(model, exclude=cfg["sync_bn"]["exclude"])

    logger.info(f"Model (structured pruned, fine-tuning):\n{model}")

    datasets = [build_dataset(cfg.data.train)]

    train_model(
        model,
        datasets,
        cfg,
        distributed=True,
        validate=not args.no_validate,
        timestamp=timestamp,
    )


if __name__ == "__main__":
    main()
