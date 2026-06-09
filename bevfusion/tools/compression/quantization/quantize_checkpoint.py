#!/usr/bin/env python
"""Weight-only INT8 quantization of a BEVFusion checkpoint.

Quantizes Conv2d/Linear weights to int8 (per-tensor, asymmetric). Saves a
custom-format file. Use dequantize_checkpoint.py to convert back to float32
for evaluation or loading in the normal training/test pipeline.

Usage:
    python tools/compression/quantization/quantize_checkpoint.py \\
        path/to/checkpoint.pth \\
        --out path/to/checkpoint_quantized.pt
"""

import argparse
import os

import torch


def get_state_dict(checkpoint):
    """Extract state_dict from checkpoint (mmcv or raw format)."""
    if "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


def quantize_weight_tensor(w, bits=8):
    """Per-tensor asymmetric quantization to int8. Returns q, scale, zero_point."""
    w = w.float()
    w_min = w.min().item()
    w_max = w.max().item()
    if w_min == w_max:
        return torch.zeros_like(w, dtype=torch.uint8), 1.0, 0

    qmin, qmax = 0, (1 << bits) - 1
    scale = (w_max - w_min) / (qmax - qmin)
    scale = max(scale, 1e-8)
    zero_point = round(qmin - w_min / scale)
    zero_point = max(qmin, min(qmax, zero_point))

    q = torch.round(w / scale + zero_point).clamp(qmin, qmax)
    return q.to(torch.uint8), scale, zero_point


def quantize_state_dict(state_dict, bits=8):
    """Quantize .weight tensors; leave other keys as float. Returns quantized bundle."""
    quantized = {}
    rest = {}

    for key, param in state_dict.items():
        if not key.endswith(".weight"):
            rest[key] = param
            continue
        if param.dim() < 2:
            rest[key] = param
            continue

        q, scale, zp = quantize_weight_tensor(param.data, bits=bits)
        quantized[key] = {"q": q, "scale": scale, "zero_point": zp}

    return quantized, rest


def main():
    parser = argparse.ArgumentParser(
        description="Weight-only INT8 quantize a BEVFusion checkpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("checkpoint", help="Path to input checkpoint (.pth)")
    parser.add_argument(
        "--out",
        "-o",
        type=str,
        default=None,
        help="Output path. Default: <checkpoint>_quantized.pt",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=8,
        choices=[8],
        help="Quantization bits (only 8 supported). Default: 8",
    )
    args = parser.parse_args()

    ckpt_path = args.checkpoint
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = get_state_dict(checkpoint)

    quantized, rest = quantize_state_dict(state_dict, bits=args.bits)

    out = {
        "quantized_state": quantized,
        "rest": rest,
        "bits": args.bits,
    }
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        out["meta"] = checkpoint.get("meta", {})

    out_path = args.out
    if out_path is None:
        base, ext = os.path.splitext(ckpt_path)
        out_path = f"{base}_quantized.pt"

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(out, out_path)

    nq = len(quantized)
    nrest = len(rest)
    print(f"Quantized {nq} weight tensors, kept {nrest} other keys as float.")
    print(f"Saved to {out_path}")
    print("Use dequantize_checkpoint.py to get a float32 .pth for evaluation.")


if __name__ == "__main__":
    main()
