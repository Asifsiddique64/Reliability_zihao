#!/usr/bin/env python
"""Structured pruning: lidar voxelnet backbone only.

This script prunes ONLY the lidar voxel backbone (`encoders.lidar.backbone`,
typically a `SparseEncoder`) on a pretrained BEVFusion lidar-only model.

Design:
  - We leave the final `conv_out` block of the SparseEncoder untouched, so the
    BEV feature channels that feed the 2D decoder + head remain unchanged.
  - We prune internal sparse conv blocks (SubMConv3d / SparseConv3d etc.)
    using magnitude-based structured pruning (torch-pruning).
  - For each requested global reduction target (e.g. 0.25, 0.50), we compute
    a *lidar-backbone channel sparsity* that would roughly achieve that global
    reduction if we only prune this backbone, based on its share of total
    parameters. The actual achieved reduction is printed.

Limitations:
  - Since only the lidar backbone is pruned, the maximum achievable global
    reduction is bounded by its parameter share. In your voxelnet-only model
    (~32% of total params in the lidar backbone), even an extreme 95% channel
    sparsity would yield only ~30% total reduction.
  - Hitting ~25% global reduction is realistic; ~50% will require also pruning
    the 2D decoder and/or detection head, which can be added as a follow-up.

Usage (from repo root), e.g. for the lidar-only voxelnet config:

  python bevfusion/tools/compression/pruning/structured/prune_structured_lidar_voxelnet_only.py \\
      bevfusion/configs/nuscenes/det/transfusion/secfpn/lidar/voxelnet_0p075.yaml \\
      pretrained/lidar-only-det.pth \\
      --out-dir pretrained \\
      --global-targets 0.25 0.50
"""

import argparse
import os
from typing import Iterable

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


def build_synthetic_lidar_inputs(backbone: nn.Module, device, batch_size: int = 2, num_voxels: int = 20000):
    """Build synthetic voxel tensor + coordinates for SparseEncoder.

    The SparseEncoder forward expects:
        voxel_features: (N, C)
        coors: (N, 4) int32 in order (batch_idx, z, y, x)
        batch_size: int
    """
    if not hasattr(backbone, "in_channels") or not hasattr(backbone, "sparse_shape"):
        raise RuntimeError("Lidar backbone must be a SparseEncoder with in_channels and sparse_shape.")

    C = int(backbone.in_channels)
    sparse_shape = backbone.sparse_shape
    if len(sparse_shape) != 3:
        raise RuntimeError(f"Unexpected sparse_shape: {sparse_shape}")

    z_max, y_max, x_max = int(sparse_shape[2]), int(sparse_shape[1]), int(sparse_shape[0])

    voxel_features = torch.randn(num_voxels, C, device=device)

    # (batch_idx, z, y, x) with valid ranges
    batch_idx = torch.randint(0, batch_size, (num_voxels, 1), device=device, dtype=torch.int32)
    z = torch.randint(0, max(z_max, 1), (num_voxels, 1), device=device, dtype=torch.int32)
    y = torch.randint(0, max(y_max, 1), (num_voxels, 1), device=device, dtype=torch.int32)
    x = torch.randint(0, max(x_max, 1), (num_voxels, 1), device=device, dtype=torch.int32)
    coors = torch.cat([batch_idx, z, y, x], dim=1)

    return (voxel_features, coors, batch_size)


def _modules_with_param(module: nn.Module, param_name: str):
    for _, mod in module.named_modules():
        if hasattr(mod, param_name):
            yield mod


def global_target_to_lidar_ratio(
    global_target: float,
    total_params: int,
    lidar_params: int,
    max_sparsity: float = 0.95,
) -> float:
    """Convert desired global reduction to lidar-backbone channel sparsity.

    If we prune ONLY the lidar backbone with channel sparsity s, the total
    parameter reduction is approximately:
        global_reduction ≈ s * (lidar_params / total_params).

    Solve for s and clamp to [0, max_sparsity].
    """
    frac = float(lidar_params) / float(total_params)
    if frac <= 0.0:
        return 0.0
    s = float(global_target) / frac
    s = max(0.0, min(s, max_sparsity))
    return s


def prune_lidar_backbone_once(model, example_inputs, ratio: float, device):
    """Prune only lidar backbone; keep final conv_out unpruned to preserve interface."""
    lidar_backbone = model.encoders["lidar"]["backbone"]

    ignored_layers = []
    # Keep the final conv_out untouched so BEV decoder still sees same channels.
    if hasattr(lidar_backbone, "conv_out"):
        ignored_layers.append(lidar_backbone.conv_out)

    # If SparseEncoder had any positional bias or classification heads, ignore them too
    for m in _modules_with_param(lidar_backbone, "relative_position_bias_table"):
        ignored_layers.append(m)

    # Explicitly tell torch-pruning which dimension to prune for each conv weight.
    # For (Sparse)Conv3d weights shaped [out_channels, in_channels, kz, ky, kx],
    # we prune along dim=0 (out_channels).
    unwrapped_parameters = []
    for mod in lidar_backbone.modules():
        if mod in ignored_layers:
            continue
        weight = getattr(mod, "weight", None)
        out_ch = getattr(mod, "out_channels", None)
        if weight is None or out_ch is None:
            continue
        # Skip degenerate / scalar params
        if weight.ndim == 0:
            continue
        # Prune along the output-channel dimension (0)
        unwrapped_parameters.append((weight, 0))

    importance = tp.importance.MagnitudeImportance(p=2)
    pruner = tp.pruner.MagnitudePruner(
        lidar_backbone,
        example_inputs=example_inputs,  # (voxel_features, coors, batch_size)
        importance=importance,
        ch_sparsity=ratio,
        iterative_steps=5,
        unwrapped_parameters=unwrapped_parameters,
        ignored_layers=ignored_layers,
    )

    before_total = n_params(model)
    before_lidar = n_params(lidar_backbone)

    for _ in range(5):
        pruner.step()

    after_total = n_params(model)
    after_lidar = n_params(lidar_backbone)

    total_red = 1.0 - float(after_total) / float(before_total)
    lidar_red = 1.0 - float(after_lidar) / float(before_lidar)

    print(
        f"  Lidar backbone: {before_lidar:,} -> {after_lidar:,} "
        f"({lidar_red*100:.1f}% reduction)"
    )
    print(
        f"  Total params:  {before_total:,} -> {after_total:,} "
        f"({total_red*100:.1f}% reduction)"
    )
    return model, after_total, total_red


def main():
    parser = argparse.ArgumentParser(
        description="Lidar voxelnet backbone structured pruning (BEVFusion lidar-only).",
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
        help="Maximum channel sparsity allowed on lidar backbone.",
    )
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    print("Device:", device)
    print("Config:", args.config)
    print("Checkpoint:", args.checkpoint)
    print("Global targets:", args.global_targets, "(0–1 or 0–100)")
    print("Max lidar sparsity:", args.max_sparsity)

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

    if "lidar" not in getattr(model_base, "encoders", {}):
        raise RuntimeError("Model does not define encoders['lidar']; check that this is a lidar-only config.")
    if "backbone" not in model_base.encoders["lidar"]:
        raise RuntimeError("Model.encoders['lidar'] has no 'backbone' submodule.")

    lidar_backbone = model_base.encoders["lidar"]["backbone"]
    lidar_params = n_params(lidar_backbone)
    print(f"Lidar backbone params (before pruning): {lidar_params:,}")

    example_lidar = build_synthetic_lidar_inputs(lidar_backbone, device)
    print(
        "Example lidar inputs shapes:",
        f"voxel_features={tuple(example_lidar[0].shape)}, coors={tuple(example_lidar[1].shape)}, batch={example_lidar[2]}",
    )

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
        lidar_ratio = global_target_to_lidar_ratio(
            g,
            total_params=total_params,
            lidar_params=lidar_params,
            max_sparsity=args.max_sparsity,
        )
        print(
            f"\n=== Target {g*100:.0f}% overall reduction "
            f"(lidar backbone ch_sparsity≈{lidar_ratio:.3f}) ==="
        )
        model_p = deepcopy(model_base).to(device).eval()
        model_p, params_after, total_red = prune_lidar_backbone_once(
            model_p, example_lidar, lidar_ratio, device
        )
        pruned_models[g] = {
            "model": model_p,
            "params_after": params_after,
            "total_reduction": total_red,
            "lidar_ratio": float(lidar_ratio),
        }

    # Save pruned models
    raw_ckpt = torch.load(args.checkpoint, map_location="cpu")
    scope = "encoders.lidar.backbone"

    for g, info in pruned_models.items():
        model_p = info["model"]
        total_red = info["total_reduction"]
        lidar_ratio = info["lidar_ratio"]
        tag = f"tp_lidar_voxelnet_only_{int(g*100)}pct"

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
                    "lidar_ch_sparsity": float(lidar_ratio),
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
            "lidar_ch_sparsity": float(lidar_ratio),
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

