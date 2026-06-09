#!/usr/bin/env python
"""Train BEVFusion with 30% L1 pruning applied before training.

This script:
- Builds the model and (optionally) loads a checkpoint via --load_from
- Applies L1 unstructured pruning with amount=0.3 to all Conv/Linear weights
- Starts standard training (same flow as tools/train.py)

Example:
  torchpack dist-run -np 2 python tools/compression/pruning/L1/pruning30.py \\
    configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \\
    --model.encoders.camera.backbone.init_cfg.checkpoint pretrained/swint-nuimages-pretrained.pth \\
    --load_from pretrained/lidar-only-det.pth \\
    --no-validate \\
    --max_epochs 10
"""

import argparse
import os
import random
import time
from typing import Tuple

import numpy as np
import torch
from mmcv import Config
from mmcv.runner import load_checkpoint as load_checkpoint_mmcv
from torchpack import distributed as dist
from torchpack.environ import auto_set_run_dir, set_run_dir
from torchpack.utils.config import configs

from mmdet3d.apis import train_model
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import get_root_logger, convert_sync_batchnorm, recursive_eval


def l1_prune_state_dict_inplace(
    state_dict: dict, amount: float = 0.3
) -> Tuple[int, int]:
    """In-place L1 pruning on a state_dict (Conv/Linear .weight, dim>=2).

    Returns:
        pruned_count: number of elements set to zero
        total_params: total number of eligible elements

    This mirrors tools/compression/pruning/L1/prune_checkpoint.py to ensure
    identical pruning behaviour, but operates directly on an in-memory
    state_dict instead of a checkpoint file.
    """
    pruned_count = 0
    total_params = 0

    for key, param in state_dict.items():
        if not key.endswith(".weight"):
            continue
        if param.dim() < 2:
            continue

        param_flat = param.data.abs().flatten()
        numel = param_flat.numel()
        if numel == 0:
            continue

        total_params += numel
        k = max(1, int(numel * amount))
        threshold = torch.kthvalue(param_flat, k).values.item()
        mask = param.data.abs() > threshold
        param.data.mul_(mask.float())
        pruned_count += (numel - mask.sum().item())

    return pruned_count, total_params


def main():
    dist.init()

    parser = argparse.ArgumentParser(
        description="Train BEVFusion with 30% L1 pruning applied before training"
    )
    parser.add_argument("config", metavar="FILE", help="config file")
    parser.add_argument("--run-dir", metavar="DIR", help="run directory")
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip evaluation after each epoch (faster training)",
    )
    parser.add_argument(
        "--prune-amount",
        type=float,
        default=0.3,
        help="Fraction of weights to prune per tensor (default: 0.3)",
    )
    args, opts = parser.parse_known_args()

    configs.load(args.config, recursive=True)
    configs.update(opts)

    cfg = Config(recursive_eval(configs), filename=args.config)

    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    torch.cuda.set_device(dist.local_rank())

    if args.run_dir is None:
        args.run_dir = auto_set_run_dir()
    else:
        set_run_dir(args.run_dir)
    cfg.run_dir = args.run_dir

    # dump config
    cfg.dump(os.path.join(cfg.run_dir, "configs.yaml"))

    # init the logger before other steps
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    log_file = os.path.join(cfg.run_dir, f"{timestamp}.log")
    logger = get_root_logger(log_file=log_file)

    # log some basic info
    logger.info(f"Config:\n{cfg.pretty_text}")

    # set random seeds
    if cfg.seed is not None:
        logger.info(
            f"Set random seed to {cfg.seed}, "
            f"deterministic mode: {cfg.deterministic}"
        )
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if cfg.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    datasets = [build_dataset(cfg.data.train)]

    model = build_model(cfg.model)
    model.init_weights()
    if cfg.get("sync_bn", None):
        if not isinstance(cfg["sync_bn"], dict):
            cfg["sync_bn"] = dict(exclude=[])
        model = convert_sync_batchnorm(model, exclude=cfg["sync_bn"]["exclude"])

    # Optional: load checkpoint before pruning (e.g. lidar-only or pre-trained BEVFusion)
    if cfg.get("load_from"):
        logger.info(f"Loading checkpoint from {cfg.load_from}")
        load_checkpoint_mmcv(model, cfg.load_from, map_location="cpu")
        cfg.load_from = None  # already loaded; do not load again in runner

    # Apply L1 pruning to model parameters before training
    state_dict = model.state_dict()
    pruned, total = l1_prune_state_dict_inplace(
        state_dict, amount=args.prune_amount
    )
    model.load_state_dict(state_dict)
    sparsity_pct = 100 * pruned / total if total > 0 else 0.0
    logger.info(
        f"L1 pruning applied before training: pruned {pruned:,} / {total:,} "
        f"weights ({sparsity_pct:.1f}% sparsity, amount={args.prune_amount:.2f})."
    )

    logger.info(f"Model after pruning:\n{model}")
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

