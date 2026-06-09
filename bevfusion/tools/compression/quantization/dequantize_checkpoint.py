#!/usr/bin/env python
"""Convert a quantized checkpoint back to float32.

Reads the output of quantize_checkpoint.py and writes a standard checkpoint
with dequantized float32 weights. Use this .pth with load_from or test.py
to evaluate quantization accuracy.

Usage:
    python tools/compression/quantization/dequantize_checkpoint.py \\
        path/to/checkpoint_quantized.pt \\
        --out path/to/checkpoint_dequantized.pth
"""

import argparse
import os

import torch


def dequantize_state(quantized_state, rest, bits=8):
    """Build float32 state_dict from quantized_state + rest."""
    state_dict = {}
    for key, val in rest.items():
        state_dict[key] = val

    for key, pack in quantized_state.items():
        q = pack["q"]
        scale = pack["scale"]
        zp = pack["zero_point"]
        w = (q.float() - zp) * scale
        state_dict[key] = w

    return state_dict


def main():
    parser = argparse.ArgumentParser(
        description="Dequantize a quantized checkpoint to float32",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("quantized_checkpoint", help="Path to quantized .pt file")
    parser.add_argument(
        "--out",
        "-o",
        type=str,
        default=None,
        help="Output path. Default: <input>_dequantized.pth",
    )
    args = parser.parse_args()

    path = args.quantized_checkpoint
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")

    data = torch.load(path, map_location="cpu")
    quantized_state = data["quantized_state"]
    rest = data["rest"]
    bits = data.get("bits", 8)

    state_dict = dequantize_state(quantized_state, rest, bits=bits)

    out = {"state_dict": state_dict}
    if "meta" in data:
        out["meta"] = data["meta"]

    out_path = args.out
    if out_path is None:
        base, ext = os.path.splitext(path)
        out_path = f"{base}_dequantized.pth"

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(out, out_path)

    print(f"Dequantized {len(quantized_state)} tensors.")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
