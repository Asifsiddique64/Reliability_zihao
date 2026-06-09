#!/usr/bin/env python
"""Print BEVFusion feature shapes for the fuser and decoder.

This is a lightweight shape probe: it builds the configured model, creates
dummy BEV tensors matching the config's fuser/grid geometry, then runs only
the fuser and decoder. It avoids dataset loading and CUDA-only BEV pooling.
"""

import argparse

import torch
import torch.nn.functional as F
from mmcv import Config
from torchpack.utils.config import configs

from mmdet3d.models import build_model
from mmdet3d.utils import recursive_eval


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="BEVFusion config path")
    parser.add_argument("--batch-size", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()

    configs.load(args.config, recursive=True)
    cfg = Config(recursive_eval(configs), filename=args.config)
    cfg.model.train_cfg = None

    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    model.eval()

    if model.fuser is None:
        raise RuntimeError("Configured model has no fuser; option 2 is unavailable.")

    grid_size = cfg.model.heads.object.test_cfg.grid_size
    out_size_factor = cfg.model.heads.object.test_cfg.out_size_factor
    bev_h = grid_size[0] // out_size_factor
    bev_w = grid_size[1] // out_size_factor

    in_channels = list(model.fuser.in_channels)
    features = [
        torch.zeros(args.batch_size, channels, bev_h, bev_w)
        for channels in in_channels
    ]

    with torch.no_grad():
        fused = model.fuser(features)
        decoded_backbone = model.decoder["backbone"](fused)
        decoded = model.decoder["neck"](decoded_backbone)
        decoded_feature = decoded[0] if isinstance(decoded, (list, tuple)) else decoded
        fused_vec = F.adaptive_avg_pool2d(fused, output_size=1).flatten(1)
        decoded_vec = F.adaptive_avg_pool2d(decoded_feature, output_size=1).flatten(1)

    print(f"config: {args.config}")
    print(f"grid_size: {list(grid_size)}")
    print(f"out_size_factor: {out_size_factor}")
    print(f"input BEV feature shapes: {[tuple(x.shape) for x in features]}")
    print(f"option 2 pre-decoder fused shape: {tuple(fused.shape)}")
    print(f"option 2 pooled frame vector shape: {tuple(fused_vec.shape)}")
    print(
        "decoder backbone shapes: "
        f"{[tuple(x.shape) for x in decoded_backbone]}"
    )
    print(f"option 1 post-decoder shape: {tuple(decoded_feature.shape)}")
    print(f"option 1 pooled frame vector shape: {tuple(decoded_vec.shape)}")


if __name__ == "__main__":
    main()
