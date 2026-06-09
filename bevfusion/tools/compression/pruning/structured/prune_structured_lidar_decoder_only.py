#!/usr/bin/env python
"""Structured pruning: lidar BEV decoder backbone only.

This script targets the 2D BEV decoder backbone (`decoder.backbone`) of a
BEVFusion lidar-only model (voxelnet encoder) and performs channel-pruning
using torch-pruning.

Design:
  - We leave the decoder's last Conv2d layer unpruned so that the interface
    into the neck + detection head (number of channels) remains unchanged.
  - We prune internal Conv2d blocks in the decoder backbone using magnitude
    importance and structured channel pruning.
  - For each requested global reduction target (e.g. 0.25, 0.50), we compute
    a *decoder-backbone channel sparsity* that would roughly achieve that
    global reduction if we only prune this backbone, based on its share of the
    total parameters. The actual achieved reduction is printed.

Note:
  - With your lidar-only voxelnet model, `decoder.backbone` accounts for ~51.5%
    of total parameters. Pruning only this part can realistically reach ~30–40%
    global reduction with aggressive sparsity. Hitting a precise 50% global
    reduction would also require pruning the detection head and/or lidar
    backbone, which can be added as a follow-up.

Usage (from repo root), e.g. for the lidar-only voxelnet config:

  python bevfusion/tools/compression/pruning/structured/prune_structured_lidar_decoder_only.py \\
      bevfusion/configs/nuscenes/det/transfusion/secfpn/lidar/voxelnet_0p075.yaml \\
      pretrained/lidar-only-det.pth \\
      --out-dir pretrained \\
      --global-targets 0.25 0.50
"""

import argparse
import os
from typing import Iterable, List

import torch
import torch.nn as nn
import torch_pruning as tp
import torch_pruning.dependency as _tp_dep

from mmcv import Config
from mmcv.runner import load_checkpoint
from torchpack.utils.config import configs

from mmdet3d.models import build_model
from mmdet3d.utils import recursive_eval


def load_bevfusion_cfg(cfg_path, extra_opts=None):
    extra_opts = extra_opts or []
    configs.load(cfg_path, recursive=True)
    if extra_opts:
        configs.update(extra_opts)
    cfg = Config(recursive_eval(configs), filename=cfg_path)
    return cfg


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def _apply_trace_workaround():
    """Workaround for occasional KeyError in torch-pruning's dependency tracing."""
    _orig = _tp_dep.DependencyGraph._trace_computational_graph

    def _trace_safe(self, module2node, grad_fn_root, gradfn2module, reused):
        try:
            return _orig(self, module2node, grad_fn_root, gradfn2module, reused)
        except KeyError:
            for item in self.unwrapped_parameters:
                param = item.parameters if hasattr(item, "parameters") else item[0]
                dim = item.pruning_dim if hasattr(item, "pruning_dim") else item[1]
                if param in module2node:
                    module2node[param].pruning_dim = dim
            return module2node

    _tp_dep.DependencyGraph._trace_computational_graph = _trace_safe


def build_synthetic_lidar_points(
    device,
    batch_size: int = 2,
    num_points: int = 20000,
    num_features: int = 5,
) -> List[torch.Tensor]:
    """Build synthetic raw lidar points for BEVFusion voxelization.

    Each element in the list is a (N, C) tensor matching the lidar input format.
    We don't try to match dataset statistics; random values are fine for
    tracing the computational graph and shapes.
    """
    points = []
    for _ in range(batch_size):
        pts = torch.rand(num_points, num_features, device=device)
        points.append(pts)
    return points


def global_target_to_decoder_ratio(
    global_target: float,
    total_params: int,
    decoder_params: int,
    max_sparsity: float = 0.95,
) -> float:
    """Convert desired global reduction to decoder-backbone channel sparsity.

    If we prune ONLY the decoder backbone with channel sparsity s, the total
    parameter reduction is approximately:
        global_reduction ≈ s * (decoder_params / total_params).

    Solve for s and clamp to [0, max_sparsity].
    """
    frac = float(decoder_params) / float(total_params)
    if frac <= 0.0:
        return 0.0
    s = float(global_target) / frac
    s = max(0.0, min(s, max_sparsity))
    return s


def prune_decoder_backbone_once(model, example_bev, ratio: float, device):
    """Prune only decoder backbone; keep its last Conv2d unpruned."""
    decoder_backbone = model.decoder["backbone"]

    ignored_layers = []

    # 1) Identify decoder Conv2d layers whose outputs feed directly into the neck.
    #    We detect them by matching out_channels with the neck's expected
    #    in_channels for each deblock conv in SECOND neck.
    expected_neck_in_channels = set()
    neck = model.decoder["neck"] if "neck" in model.decoder else None
    if neck is not None and hasattr(neck, "deblocks"):
        for deblock in neck.deblocks:
            # Each deblock is typically a Sequential(ConvTranspose2d/Conv2d, BN, ReLU)
            if len(deblock) > 0 and isinstance(deblock[0], nn.Conv2d):
                expected_neck_in_channels.add(int(deblock[0].in_channels))

    # 2) Keep the last Conv2d so the final interface into the neck/head remains unchanged.
    conv_layers = [m for m in decoder_backbone.modules() if isinstance(m, nn.Conv2d)]
    if conv_layers:
        ignored_layers.append(conv_layers[-1])

    # 3) Explicit unwrapped parameters: prune Conv2d weights along dim=0 (out_channels),
    #    BUT ignore any Conv2d whose out_channels matches a neck deblock's in_channels.
    unwrapped_parameters = []
    for mod in decoder_backbone.modules():
        if mod in ignored_layers:
            continue
        weight = getattr(mod, "weight", None)
        out_ch = getattr(mod, "out_channels", None)
        if weight is None or out_ch is None:
            continue
        # If this conv feeds directly into a neck deblock, keep it fixed to avoid
        # channel mismatches (e.g. neck expects 128 channels but gets fewer).
        if int(out_ch) in expected_neck_in_channels:
            ignored_layers.append(mod)
            continue
        if weight.ndim == 0:
            continue
        unwrapped_parameters.append((weight, 0))

    importance = tp.importance.MagnitudeImportance(p=2)
    pruner = tp.pruner.MagnitudePruner(
        decoder_backbone,
        example_inputs=example_bev,
        importance=importance,
        ch_sparsity=ratio,
        iterative_steps=5,
        unwrapped_parameters=unwrapped_parameters,
        ignored_layers=ignored_layers,
    )

    before_total = n_params(model)
    before_dec = n_params(decoder_backbone)

    for _ in range(5):
        pruner.step()

    after_total = n_params(model)
    after_dec = n_params(decoder_backbone)

    total_red = 1.0 - float(after_total) / float(before_total)
    dec_red = 1.0 - float(after_dec) / float(before_dec)

    print(
        f"  Decoder backbone: {before_dec:,} -> {after_dec:,} "
        f"({dec_red*100:.1f}% reduction)"
    )
    print(
        f"  Total params:     {before_total:,} -> {after_total:,} "
        f"({total_red*100:.1f}% reduction)"
    )
    return model, after_total, total_red


def main():
    parser = argparse.ArgumentParser(
        description="Lidar BEV decoder backbone structured pruning (BEVFusion lidar-only).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("config", help="BEVFusion config path (lidar-only voxelnet)")
    parser.add_argument("checkpoint", help="Checkpoint .pth")
    parser.add_argument("--out-dir", default="pretrained", help="Output directory")
    parser.add_argument(
        "--global-targets",
        type=float,
        nargs="+",
        default=[0.25, 0.50],
        help="Desired overall reduction(s), e.g. 0.25 0.50 or 25 50.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device (default: cuda if available else cpu).",
    )
    parser.add_argument(
        "--max-sparsity",
        type=float,
        default=0.95,
        help="Maximum channel sparsity allowed on decoder backbone.",
    )
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    print("Device:", device)
    print("Config:", args.config)
    print("Checkpoint:", args.checkpoint)
    print("Global targets:", args.global_targets, "(0–1 or 0–100)")
    print("Max decoder sparsity:", args.max_sparsity)

    _apply_trace_workaround()

    cfg = load_bevfusion_cfg(args.config)
    if hasattr(cfg.model, "pretrained"):
        cfg.model.pretrained = None
    cfg.model.train_cfg = None

    model_base = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model_base, args.checkpoint, map_location="cpu")
    model_base = model_base.to(device).eval()

    total_params = n_params(model_base)
    print(f"Total params (baseline): {total_params:,}")

    # Sanity checks for lidar encoder and decoder backbone
    if "lidar" not in getattr(model_base, "encoders", {}):
        raise RuntimeError("Model does not define encoders['lidar']; check that this is a lidar-only config.")
    if "backbone" not in model_base.encoders["lidar"]:
        raise RuntimeError("Model.encoders['lidar'] has no 'backbone' submodule.")
    if "backbone" not in getattr(model_base, "decoder", {}):
        raise RuntimeError("Model.decoder has no 'backbone' submodule.")

    decoder_backbone = model_base.decoder["backbone"]
    decoder_params = n_params(decoder_backbone)
    print(f"Decoder backbone params (before pruning): {decoder_params:,}")

    # Build synthetic lidar points and run through voxelization + lidar backbone
    points = build_synthetic_lidar_points(device=device, batch_size=2, num_points=20000, num_features=5)
    with torch.no_grad():
        bev_feats = model_base.extract_features(points, sensor="lidar")
    print("Example BEV features shape from lidar backbone:", tuple(bev_feats.shape))

    # Normalize global targets: allow 25 / 50 as percentages
    global_targets = []
    for g in args.global_targets:
        g = float(g)
        if g > 1.0:
            g = g / 100.0
        g = max(0.0, min(g, 0.99))
        global_targets.append(g)

    pruned_models = {}
    from copy import deepcopy

    for g in global_targets:
        dec_ratio = global_target_to_decoder_ratio(
            g,
            total_params=total_params,
            decoder_params=decoder_params,
            max_sparsity=args.max_sparsity,
        )
        print(
            f"\n=== Target {g*100:.0f}% overall reduction "
            f"(decoder backbone ch_sparsity≈{dec_ratio:.3f}) ==="
        )
        model_p = deepcopy(model_base).to(device).eval()
        model_p, params_after, total_red = prune_decoder_backbone_once(
            model_p, bev_feats, dec_ratio, device
        )
        pruned_models[g] = {
            "model": model_p,
            "params_after": params_after,
            "total_reduction": total_red,
            "decoder_ratio": float(dec_ratio),
        }

    # Save pruned models
    raw_ckpt = torch.load(args.checkpoint, map_location="cpu")
    scope = "decoder.backbone"

    for g, info in pruned_models.items():
        model_p = info["model"]
        total_red = info["total_reduction"]
        decoder_ratio = info["decoder_ratio"]
        tag = f"tp95_lidar_decoder_only_{int(g*100)}pct"

        full_path = os.path.join(args.out_dir, f"{tag}_full_model.pt")
        torch.save(
            {
                "model": model_p,
                "meta": {
                    "structured_pruning": True,
                    "library": "torch-pruning",
                    "scope": scope,
                    "global_target": float(g),
                    "total_param_reduction": float(total_red),
                    "decoder_ch_sparsity": float(decoder_ratio),
                    "config": os.path.abspath(args.config),
                    "source_checkpoint": os.path.abspath(args.checkpoint),
                },
            },
            full_path,
        )

        if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
            out_ckpt = {"state_dict": model_p.state_dict(), "meta": raw_ckpt.get("meta", {})}
        else:
            out_ckpt = {"state_dict": model_p.state_dict()}
        out_ckpt.setdefault("meta", {})
        out_ckpt["meta"]["structured_pruning"] = {
            "scope": scope,
            "global_target": float(g),
            "total_param_reduction": float(total_red),
            "decoder_ch_sparsity": float(decoder_ratio),
        }
        state_path = os.path.join(args.out_dir, f"{tag}_state_dict.pth")
        torch.save(out_ckpt, state_path)
        print(f"Saved {tag}: {full_path}, {state_path}")

    print(
        "Done. Use the .pt full model with your usual evaluation script "
        "(e.g. tools/test.py or eval_pruned_structured.py)."
    )


if __name__ == "__main__":
    main()

