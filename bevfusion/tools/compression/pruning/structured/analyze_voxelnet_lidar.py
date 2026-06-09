#!/usr/bin/env python
"""Explore BEVFusion lidar-only (voxelnet) models for structured pruning.

This script:
  - Loads a BEVFusion config + checkpoint (typically the lidar/voxelnet config).
  - Reports total parameter count and memory footprint.
  - Breaks down parameters by high-level components
      (e.g. encoders.lidar.backbone, decoder.backbone, heads.object, ...)
  - Prints the heaviest leaf modules (Conv/SparseConv/Linear/etc.) sorted
      by parameter count, with cumulative percentages.
  - Gives rough channel-sparsity suggestions on the lidar backbone to hit
      ~25% and ~50% overall parameter reduction if you prune ONLY that part.

Usage (from repo root), for example:

  python tools/compression/pruning/structured/analyze_voxelnet_lidar.py \\
      configs/nuscenes/det/transfusion/secfpn/lidar/voxelnet_0p075.yaml \\
      pretrained/voxelnet_lidar.pth

You can point it at any BEVFusion checkpoint whose config includes
  encoders:
    lidar:
      voxelize: ...
      backbone:
        type: SparseEncoder
        ...
"""

import argparse
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn

from mmcv import Config
from mmcv.runner import load_checkpoint
from torchpack.utils.config import configs

from mmdet3d.models import build_model
from mmdet3d.utils import recursive_eval


def load_bevfusion_cfg(cfg_path: str, extra_opts: Iterable[str] = None) -> Config:
    """Load a BEVFusion yaml config via torchpack + mmcv."""
    extra_opts = list(extra_opts or [])
    configs.load(cfg_path, recursive=True)
    if extra_opts:
        configs.update(extra_opts)
    cfg = Config(recursive_eval(configs), filename=cfg_path)
    return cfg


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def sizeof_params(num_params: int, dtype_bits: int = 32) -> float:
    """Approximate parameter size in MB."""
    bytes_per_param = dtype_bits // 8
    return num_params * bytes_per_param / (1024**2)


def collect_leaf_param_stats(model: nn.Module) -> List[Tuple[str, str, int]]:
    """Collect parameter counts per *defining* module (no recursion).

    Each parameter tensor is counted exactly once, at the module where it is
    defined (parameters(recurse=False)).
    """
    stats: List[Tuple[str, str, int]] = []
    for name, mod in model.named_modules():
        num = sum(p.numel() for p in mod.parameters(recurse=False))
        if num == 0:
            continue
        stats.append((name or "<root>", mod.__class__.__name__, num))
    return stats


def group_by_prefix(
    stats: List[Tuple[str, str, int]],
    depth: int = 2,
) -> Dict[str, int]:
    """Aggregate parameter counts by name prefix (dot-separated).

    Examples (depth=2):
      - 'encoders.lidar.backbone.conv_input'      -> 'encoders.lidar'
      - 'encoders.lidar.backbone.encoder_layer1'  -> 'encoders.lidar'
      - 'decoder.backbone'                        -> 'decoder.backbone'
      - 'heads.object.heatmap_head'               -> 'heads.object'
    """
    agg: Dict[str, int] = defaultdict(int)
    for name, _cls, n in stats:
        if name == "<root>":
            key = "<root>"
        else:
            parts = name.split(".")
            key = ".".join(parts[:depth])
        agg[key] += n
    return dict(agg)


def print_group_summary(
    grouped: Dict[str, int],
    total_params: int,
    title: str,
    min_fraction: float = 0.01,
) -> None:
    print(f"\n=== {title} ===")
    rows = []
    for k, n in grouped.items():
        frac = n / float(total_params)
        if frac < min_fraction:
            continue
        rows.append((frac, k, n))
    rows.sort(reverse=True)  # largest fraction first

    if not rows:
        print("No groups above threshold.")
        return

    print(f"{'Group':45s} {'Params':>15s} {'Share':>10s}")
    print("-" * 75)
    for frac, k, n in rows:
        print(f"{k:45s} {n:15,d} {frac*100:9.2f}%")


def print_heaviest_leaf_modules(
    stats: List[Tuple[str, str, int]],
    total_params: int,
    top_k: int = 40,
    only_parametric_classes: Tuple[type, ...] = (
        nn.Conv1d,
        nn.Conv2d,
        nn.Conv3d,
        nn.Linear,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
    ),
) -> None:
    """Print the heaviest leaf modules, sorted by parameter count."""
    cls_names = {c.__name__ for c in only_parametric_classes}
    filtered = [
        (name, cls, n)
        for (name, cls, n) in stats
        if cls in cls_names or "Conv" in cls or "Linear" in cls
    ]
    if not filtered:
        print("\nNo parametric leaf modules found.")
        return

    filtered.sort(key=lambda x: x[2], reverse=True)
    print(f"\n=== Heaviest leaf modules (top {top_k}) ===")
    print(f"{'Module':70s} {'Type':18s} {'Params':>15s} {'Share':>10s} {'Cum.':>10s}")
    print("-" * 120)
    cum = 0
    for i, (name, cls, n) in enumerate(filtered[:top_k]):
        cum += n
        print(
            f"{name:70.70s} {cls:18s} {n:15,d} "
            f"{(n/total_params)*100:9.2f}% {(cum/total_params)*100:9.2f}%"
        )


def suggest_backbone_sparsities(
    backbone_params: int,
    total_params: int,
    targets: Iterable[float],
    scope_name: str,
) -> None:
    """Print rough channel-sparsity suggestions for given global targets."""
    frac = backbone_params / float(total_params)
    print(
        f"\n=== Rough pruning suggestions for {scope_name} ===\n"
        f"{scope_name} params: {backbone_params:,} "
        f"({frac*100:.2f}% of total)"
    )
    if frac == 0:
        print("Backbone has 0 params? Nothing to prune.")
        return

    for g in targets:
        if g > 1.0:
            g = g / 100.0
        # If we prune only this backbone, global reduction ~= g_backbone * frac.
        required_sparsity = g / frac
        required_sparsity_clamped = max(0.0, min(required_sparsity, 0.95))
        print(
            f"- Target {g*100:.0f}% global reduction -> "
            f"need ≈ {required_sparsity*100:.1f}% channel sparsity "
            f"in {scope_name} (clamped to {required_sparsity_clamped*100:.1f}%)."
        )


def main():
    parser = argparse.ArgumentParser(
        description="Analyze BEVFusion lidar-only (voxelnet) model for structured pruning.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("config", help="BEVFusion config path (e.g. lidar/voxelnet_0p075.yaml)")
    parser.add_argument("checkpoint", help="Checkpoint .pth/.pt")
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device for model instantiation; analysis is CPU-friendly.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=40,
        help="Number of heaviest leaf modules to print.",
    )
    parser.add_argument(
        "--targets",
        type=float,
        nargs="+",
        default=[0.25, 0.50],
        help="Desired overall param reduction(s) to consider (0–1 or 0–100).",
    )
    args = parser.parse_args()

    print("Device:", args.device)
    print("Config:", args.config)
    print("Checkpoint:", args.checkpoint)
    print("Targets:", args.targets, "(0–1 or 0–100)")

    # Build and load model
    cfg = load_bevfusion_cfg(args.config)
    # Disable training-only hooks in this analysis script
    if hasattr(cfg.model, "pretrained"):
        cfg.model.pretrained = None
    cfg.model.train_cfg = None

    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    _ = load_checkpoint(model, args.checkpoint, map_location="cpu")
    model = model.to(args.device)
    model.eval()

    total_params = n_params(model)
    total_mb = sizeof_params(total_params)
    print(f"\nTotal parameters: {total_params:,} (~{total_mb:.2f} MB at fp32)")

    # Collect per-leaf stats on the whole model
    all_stats = collect_leaf_param_stats(model)

    # High-level grouping across the whole model
    grouped_d2 = group_by_prefix(all_stats, depth=2)
    print_group_summary(
        grouped_d2,
        total_params,
        title="High-level parameter breakdown (depth=2 prefixes)",
        min_fraction=0.005,
    )

    # Focus on lidar encoder (voxelnet) if present
    lidar_backbone_params = None
    if hasattr(model, "encoders") and "lidar" in getattr(model, "encoders", {}):
        lidar_dict = model.encoders["lidar"]
        if isinstance(lidar_dict, nn.ModuleDict) and "backbone" in lidar_dict:
            lidar_backbone = lidar_dict["backbone"]
            lidar_stats = collect_leaf_param_stats(lidar_backbone)
            lidar_params = n_params(lidar_backbone)
            lidar_mb = sizeof_params(lidar_params)
            lidar_backbone_params = lidar_params

            print(
                f"\nLidar backbone (`encoders.lidar.backbone`) params: "
                f"{lidar_params:,} (~{lidar_mb:.2f} MB)"
            )

            # Group within the lidar backbone itself
            lidar_grouped = group_by_prefix(lidar_stats, depth=2)
            print_group_summary(
                lidar_grouped,
                lidar_params,
                title="Lidar backbone internal breakdown (depth=2 prefixes)",
                min_fraction=0.01,
            )

            print_heaviest_leaf_modules(
                lidar_stats,
                lidar_params,
                top_k=args.topk,
            )
        else:
            print("\nModel has `encoders.lidar`, but no `backbone` found under it.")
    else:
        print("\nModel does not define `encoders.lidar`; is this a lidar-only config?")

    # Global heaviest modules across the entire model
    print_heaviest_leaf_modules(all_stats, total_params, top_k=args.topk)

    # Rough pruning guidance for the lidar backbone with user's targets
    if lidar_backbone_params is not None:
        suggest_backbone_sparsities(
            lidar_backbone_params,
            total_params,
            args.targets,
            scope_name="encoders.lidar.backbone",
        )

    print(
        "\nDone.\n"
        "Use this report to decide where to apply structured pruning (e.g. via "
        "torch-pruning) – typically starting with the heaviest Conv/SparseConv "
        "blocks inside `encoders.lidar.backbone`."
    )


if __name__ == "__main__":
    main()

