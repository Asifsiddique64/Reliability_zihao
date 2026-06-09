#!/usr/bin/env python
"""Apply L1 unstructured pruning to a trained BEVFusion checkpoint.

Prunes the smallest-magnitude weights (by L1 norm) in Conv/Linear layers.
Operates directly on the checkpoint file without requiring model config.
Saves a new pruned .pth file **and** stores the binary pruning masks so that
you can re-apply them during fine-tuning to keep pruned weights at zero.

Usage:
    python tools/compression/pruning/L1/prune_checkpoint.py \\
        path/to/checkpoint.pth \\
        --amount 0.3 \\
        --out path/to/checkpoint_pruned.pth

Fine-tuning the pruned model (important):
  - Use load_from: <pruned_checkpoint.pth> (do NOT use resume_from).
  - The training pipeline will auto-detect meta['l1_prune_masks'] and register
    ApplyPruningMasksHook so pruned weights stay zero after each optimizer step.
  - Use a smaller learning rate (e.g. 1/5 to 1/10 of pretrain LR) to avoid
    destabilizing the remaining weights.
  - Without re-applying masks, pruned weights would be updated again and
    accuracy usually gets worse instead of better.
"""

import argparse
import os

import torch


def get_state_dict(checkpoint):
    """Extract state_dict from checkpoint (mmcv or raw format)."""
    if "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


def l1_prune_state_dict(state_dict, amount=0.2):
    """Prune state_dict weights by L1 magnitude.

    Modifies weights in-place and also returns a dict of binary masks
    (1 = kept, 0 = pruned) so that the same sparsity pattern can be
    re-applied during fine-tuning.
    """
    pruned_count = 0
    total_params = 0
    masks = {}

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
        mask = (param.data.abs() > threshold)
        param.data.mul_(mask.float())
        pruned_count += (numel - mask.sum().item())

        # Store mask as uint8 to save space (0 or 1).
        masks[key] = mask.to(torch.uint8)

    return pruned_count, total_params, masks


def main():
    parser = argparse.ArgumentParser(
        description="L1 prune a BEVFusion checkpoint",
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
        help="Output path for pruned checkpoint. Default: <checkpoint>_pruned_<amount>.pth",
    )
    args = parser.parse_args()

    ckpt_path = args.checkpoint
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location="cpu")

    state_dict = get_state_dict(checkpoint)
    pruned, total, masks = l1_prune_state_dict(state_dict, amount=args.amount)

    # Normalize checkpoint format to {state_dict, meta} so masks can be stored.
    if "state_dict" in checkpoint and isinstance(checkpoint, dict):
        checkpoint["state_dict"] = state_dict
        meta = checkpoint.get("meta", {})
    else:
        meta = checkpoint.get("meta", {}) if isinstance(checkpoint, dict) else {}
        checkpoint = {"state_dict": state_dict, "meta": meta}

    # Attach masks under meta so training code can re-apply them each step.
    meta["l1_prune_masks"] = masks
    checkpoint["meta"] = meta

    out_path = args.out
    if out_path is None:
        base, ext = os.path.splitext(ckpt_path)
        out_path = f"{base}_pruned_{int(args.amount*100)}pct{ext}"

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(checkpoint, out_path)

    sparsity_pct = 100 * pruned / total if total > 0 else 0
    print(f"Pruned {pruned:,} / {total:,} params ({sparsity_pct:.1f}%)")
    print(f"Saved to {out_path}")
    print(
        "NOTE: Masks are in checkpoint['meta']['l1_prune_masks']. When fine-tuning,\n"
        "use load_from=<this file> (not resume_from). The trainer will register\n"
        "ApplyPruningMasksHook automatically so pruned weights stay zero. Use a\n"
        "smaller learning rate (e.g. 1/5–1/10 of pretrain LR)."
    )


if __name__ == "__main__":
    main()
