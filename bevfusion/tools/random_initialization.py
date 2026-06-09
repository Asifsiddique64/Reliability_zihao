#!/usr/bin/env python
import argparse
import os

import torch
from mmcv import Config
from torchpack.utils.config import configs
from mmdet3d.models import build_model
from mmdet3d.utils import recursive_eval

def main():
    parser = argparse.ArgumentParser(
        description="Dump randomly initialized BEVFusion model."
    )
    parser.add_argument("config", help="Config file, e.g. convfuser.yaml")
    parser.add_argument(
        "--out",
        default="pretrained/bevfusion-random.pt",
        help="Output .pt path for full model",
    )
    args, opts = parser.parse_known_args()

    # Load config the same way as tools/train.py
    configs.load(args.config, recursive=True)
    configs.update(opts)
    cfg = Config(recursive_eval(configs), filename=args.config)

    # Make sure we don't load any pretrained weights
    cfg.model.pretrained = None

    # Build the same way as test.py (with test_cfg) so state_dict matches exactly
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    model.init_weights()  # standard random initialization

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # Save full model (.pt) and a state_dict checkpoint (.pth)
    torch.save({"model": model, "meta": {"random_init": True, "config": args.config}}, args.out)

    # Match pretrained checkpoint format exactly: only "state_dict" (no "meta")
    # so it behaves like the official bevfusion-det.pth for test.py / load_checkpoint
    state_out = os.path.splitext(args.out)[0] + "_state_dict.pth"
    torch.save({"state_dict": model.state_dict()}, state_out)

    print("Saved:")
    print(" -", args.out)
    print(" -", state_out)
    print()
    print("To run inference only (no eval): use the state_dict .pth with test.py and --out; omit --eval.")
    print("  e.g. torchpack dist-run -np 1 python tools/test.py", args.config, state_out, "--out results.pkl")
    print("Running with --eval bbox on a random checkpoint can fail (nuScenes evaluator errors on empty predictions).")

if __name__ == "__main__":
    main()