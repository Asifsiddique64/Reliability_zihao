#!/usr/bin/env python
"""Compare file size and non-zero parameter counts across checkpoints.

Use for comparing non-pruned vs L1/L2 pruned BEVFusion checkpoints.
Only counts .weight parameters (same as L1/L2 pruning scripts).

Usage:
  python tools/compression/pruning/compare_checkpoint_sizes.py pretrained/bevfusion-det.pth
  python tools/compression/pruning/compare_checkpoint_sizes.py pretrained/bevfusion-det.pth pretrained/bevfusion-det_pruned_20pct.pth pretrained/bevfusion-det_pruned_l2_20pct.pth
"""

import argparse
import os

import torch


def get_state_dict(checkpoint):
    if "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


def count_weight_params(state_dict):
    """Return (total_weight_params, non_zero_weight_params)."""
    total = 0
    nonzero = 0
    for key, param in state_dict.items():
        if not key.endswith(".weight"):
            continue
        if param.dim() < 2:
            continue
        t = param.numel()
        total += t
        nonzero += (param != 0).sum().item()
    return total, nonzero


def format_size(nbytes):
    if nbytes >= 1024 ** 3:
        return f"{nbytes / 1024**3:.2f} GB"
    return f"{nbytes / 1024**2:.2f} MB"


def main():
    parser = argparse.ArgumentParser(
        description="Compare checkpoint file sizes and non-zero weight counts",
        epilog=__doc__,
    )
    parser.add_argument(
        "checkpoints",
        nargs="+",
        metavar="CHECKPOINT",
        help="Paths to .pth checkpoints (e.g. original, L1 pruned, L2 pruned)",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="Optional labels for each checkpoint (same order as checkpoints)",
    )
    args = parser.parse_args()

    if args.labels is not None and len(args.labels) != len(args.checkpoints):
        parser.error("Number of --labels must match number of checkpoints")

    default_labels = ["Original", "L1 pruned", "L2 pruned"]
    labels = args.labels if args.labels else [default_labels[i] if i < len(default_labels) else f"Checkpoint {i+1}" for i in range(len(args.checkpoints))]

    rows = []
    for path, label in zip(args.checkpoints, labels):
        if not os.path.isfile(path):
            print(f"Warning: not found: {path}")
            continue
        size_bytes = os.path.getsize(path)
        checkpoint = torch.load(path, map_location="cpu")
        state_dict = get_state_dict(checkpoint)
        total, nonzero = count_weight_params(state_dict)
        sparsity = 100.0 * (1 - nonzero / total) if total > 0 else 0.0
        rows.append((label, path, size_bytes, total, nonzero, sparsity))

    if not rows:
        print("No valid checkpoints.")
        return

    # Print table
    sep = "-" * 80
    print(sep)
    print(f"{'Label':<14} {'File size':>12} {'Total params':>14} {'Non-zero params':>16} {'Sparsity':>10}")
    print(sep)
    for label, path, size_bytes, total, nonzero, sparsity in rows:
        print(f"{label:<14} {format_size(size_bytes):>12} {total:>14,} {nonzero:>16,} {sparsity:>9.1f}%")
    print(sep)

    # Summary comparison (if multiple)
    if len(rows) > 1:
        base_size = rows[0][2]
        base_nonzero = rows[0][4]
        print("\nRelative to first checkpoint:")
        for label, path, size_bytes, total, nonzero, sparsity in rows[1:]:
            size_ratio = size_bytes / base_size if base_size else 0
            nonzero_ratio = nonzero / base_nonzero if base_nonzero else 0
            print(f"  {label}: file size {size_ratio:.2f}x, non-zero params {nonzero_ratio:.2f}x ({sparsity:.1f}% sparse)")


if __name__ == "__main__":
    main()
