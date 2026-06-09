#!/usr/bin/env python
"""Apply L2 unstructured pruning to a trained BEVFusion checkpoint.

Prunes the smallest-magnitude weights (by L2 / squared norm) in Conv2d and
Linear layers. Operates directly on the checkpoint file without requiring
model config. Saves a new pruned .pth file.

Usage:
    python tools/compression/pruning/L2/prune_checkpoint.py \\
        path/to/checkpoint.pth \\
        --amount 0.3 \\
        --out path/to/checkpoint_pruned.pth
"""

import argparse
import os

import torch


def get_state_dict(checkpoint):
    """Extract state_dict from checkpoint (mmcv or raw format)."""
    if "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


def l2_prune_state_dict(state_dict, amount=0.2):
    """Prune state_dict weights by L2 magnitude (squared). Modifies in place."""
    pruned_count = 0
    total_params = 0

    for key, param in state_dict.items():
        if not key.endswith(".weight"):
            continue
        if param.dim() < 2:
            continue

        # L2 magnitude: w^2 (same pruning order as |w| for element-wise)
        param_sq = param.data.pow(2).flatten()
        numel = param_sq.numel()
        if numel == 0:
            continue

        total_params += numel
        k = max(1, int(numel * amount))
        threshold_sq = torch.kthvalue(param_sq, k).values.item()
        # Keep weights with w^2 > threshold_sq, i.e. |w| > sqrt(threshold_sq)
        mask = param.data.pow(2) > threshold_sq
        param.data.mul_(mask.float())
        pruned_count += (numel - mask.sum().item())

    return pruned_count, total_params


def main():
    parser = argparse.ArgumentParser(
        description="L2 prune a BEVFusion checkpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("checkpoint", help="Path to input checkpoint (.pth)")
    parser.add_argument(
        "--amount",
        type=float,
        default=0.2,
        help="Fraction of weights to prune (0-1). Default: 0.2",
    )
    parser.add_argument(
        "--out",
        "-o",
        type=str,
        default=None,
        help="Output path for pruned checkpoint. Default: <checkpoint>_pruned_l2_<amount>.pth",
    )
    args = parser.parse_args()

    ckpt_path = args.checkpoint
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location="cpu")

    state_dict = get_state_dict(checkpoint)
    pruned, total = l2_prune_state_dict(state_dict, amount=args.amount)

    if "state_dict" in checkpoint:
        checkpoint["state_dict"] = state_dict
    else:
        checkpoint = state_dict

    out_path = args.out
    if out_path is None:
        base, ext = os.path.splitext(ckpt_path)
        out_path = f"{base}_pruned_l2_{int(args.amount*100)}pct{ext}"

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(checkpoint, out_path)

    sparsity_pct = 100 * pruned / total if total > 0 else 0
    print(f"Pruned {pruned:,} / {total:,} params ({sparsity_pct:.1f}%)")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
