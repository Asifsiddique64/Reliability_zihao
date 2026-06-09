#!/usr/bin/env python
"""
Export a compact checkpoint that only contains `state_dict` (and optional small meta),
dropping optimizer state and other large training-only fields.

Typical use:

  # From a training run checkpoint (e.g. runs/run-xxxx/latest.pth)
  python tools/export_state_dict.py runs/run-xxxx/latest.pth \
      --out pretrained/tp_global_25pct_finetuned_state_dict.pth

The exported file will usually be much smaller (no optimizer state) and is suitable
for evaluation with tools/test.py or for further processing.
"""

import argparse
import os

import torch


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export compact checkpoint with only state_dict (no optimizer).",
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("ckpt", help="Input checkpoint .pth (e.g. runs/.../latest.pth)")
    parser.add_argument(
        "--out",
        help=(
            "Output path. If not given, appends '_state_dict' before extension, "
            "e.g. latest.pth -> latest_state_dict.pth"
        ),
    )
    args = parser.parse_args()

    in_path = args.ckpt
    if not os.path.isfile(in_path):
        raise FileNotFoundError(f"Checkpoint not found: {in_path}")

    # Derive default output path if not provided.
    if args.out is None:
        base, ext = os.path.splitext(in_path)
        out_path = base + "_state_dict" + (ext or ".pth")
    else:
        out_path = args.out

    print(f"Loading checkpoint from {in_path}")
    ckpt = torch.load(in_path, map_location="cpu")

    # Extract state_dict from common formats:
    #  - {state_dict, meta, optimizer, ...}
    #  - {model: nn.Module, meta: ...}
    #  - plain state_dict
    state_dict = None
    meta = None

    if isinstance(ckpt, dict):
        if "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
            meta = ckpt.get("meta")
        elif "model" in ckpt:
            model = ckpt["model"]
            if hasattr(model, "state_dict"):
                state_dict = model.state_dict()
            meta = ckpt.get("meta")
        else:
            # Maybe this dict is itself a state_dict.
            state_dict = ckpt
    else:
        # e.g. a bare nn.Module
        if hasattr(ckpt, "state_dict"):
            state_dict = ckpt.state_dict()

    if state_dict is None:
        raise TypeError(
            f"Could not extract state_dict from checkpoint of type {type(ckpt)}. "
            "Expected a dict with 'state_dict' or 'model', or a plain nn.Module / state_dict."
        )

    out = {"state_dict": state_dict}
    if isinstance(meta, dict):
        out["meta"] = meta

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(out, out_path)

    in_size_mb = os.path.getsize(in_path) / (1024 * 1024)
    out_size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Saved compact checkpoint to {out_path}")
    print(f"  Input size:  {in_size_mb:.1f} MB")
    print(f"  Output size: {out_size_mb:.1f} MB")


if __name__ == "__main__":
    main()

