#!/usr/bin/env python
"""Structured pruning: camera backbone + lidar encoder backbone.

This script extends the camera-only pruning script to also prune the lidar
encoder backbone.

It prunes:
  - Camera encoder backbone: `encoders["camera"]["backbone"]`
  - Lidar encoder backbone:  `encoders["lidar"]["backbone"]`

Design:
  - For the camera backbone, we follow the camera-only script:
      * Leave the last Conv2d unpruned so multi-scale output channels remain
        (192, 384, 768), keeping the rest of the model compatible.
      * Ignore classification heads and Swin relative_position_bias_table.
  - For the lidar encoder backbone (voxelnet BEV backbone):
      * Leave the last Conv2d unpruned so its interface into the decoder/neck
        remains unchanged.

For each requested global reduction target (e.g. 0.25, 0.50), we:
  - Compute a camera channel sparsity using the mapping in the camera-only
    script (TARGET_TO_CAM_RATIO, with linear extrapolation for intermediates).
  - Compute a lidar-backbone channel sparsity based on the lidar backbone's
    share of total parameters (similar to the lidar-decoder script).

Because both parts are pruned jointly, the achieved *total* reduction will
usually exceed the nominal target (since both contribute). The exact achieved
reduction is printed.

Usage (from repo root), for a camera+lidar BEVFusion config:

  python bevfusion/tools/compression/pruning/structured/prune_structured_camera_lidar_backbones.py \\
      bevfusion/configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \\
      pretrained/bevfusion-det.pth \\
      --out-dir pretrained \\
      --global-targets 0.25 0.50
"""

import argparse
import os
from copy import deepcopy
from typing import List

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


def build_synthetic_image_inputs(backbone: nn.Module, device, num_frames: int = 6):
    first_conv = None
    for mod in backbone.modules():
        if isinstance(mod, nn.Conv2d):
            first_conv = mod
            break
    if first_conv is None:
        raise RuntimeError("No Conv2d in camera backbone.")
    c = first_conv.in_channels
    return torch.randn(num_frames, c, 256, 704, device=device)


def build_synthetic_lidar_points(
    device,
    batch_size: int = 2,
    num_points: int = 20000,
    num_features: int = 5,
) -> List[torch.Tensor]:
    """Build synthetic raw lidar points for BEVFusion voxelization."""
    points = []
    for _ in range(batch_size):
        pts = torch.rand(num_points, num_features, device=device)
        points.append(pts)
    return points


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


def _modules_with_param(module: nn.Module, param_name: str):
    for _, mod in module.named_modules():
        if hasattr(mod, param_name):
            yield mod


# Mapping from target overall reduction (fraction 0..1) -> camera ch_sparsity.
TARGET_TO_CAM_RATIO = {
    0.25: 0.40,  # ~25% total
    0.50: 0.74,  # ~50% total
    0.75: 0.95,  # ~75% total (aggressive; last conv still unpruned)
}


def target_to_cam_ratio(g: float) -> float:
    """Convert target overall reduction (fraction) to camera ch_sparsity. Cap at 0.95."""
    if g in TARGET_TO_CAM_RATIO:
        return TARGET_TO_CAM_RATIO[g]
    # Linear extrapolation from (0.25, 0.40) and (0.50, 0.74); cap at 0.95
    slope = (0.74 - 0.40) / (0.50 - 0.25)
    cam_ratio = 0.40 + (g - 0.25) * slope
    return min(max(cam_ratio, 0.0), 0.95)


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
    """
    frac = float(lidar_params) / float(total_params)
    if frac <= 0.0:
        return 0.0
    s = float(global_target) / frac
    s = max(0.0, min(s, max_sparsity))
    return s


def prune_camera_backbone_once(model, example_inputs, ratio: float, device):
    """Prune only camera backbone; keep last Conv2d unpruned (same interface)."""
    cam_backbone = model.encoders["camera"]["backbone"]

    ignored_layers = []
    conv_layers = [m for m in cam_backbone.modules() if isinstance(m, nn.Conv2d)]
    if conv_layers:
        # Keep last Conv2d so multi-scale output channels (192, 384, 768) unchanged.
        ignored_layers.append(conv_layers[-1])
    for m in _modules_with_param(cam_backbone, "relative_position_bias_table"):
        ignored_layers.append(m)
    for m in cam_backbone.modules():
        if isinstance(m, nn.Linear) and getattr(m, "out_features", None) in (1000, 21841):
            ignored_layers.append(m)

    importance = tp.importance.MagnitudeImportance(p=2)
    pruner = tp.pruner.MagnitudePruner(
        cam_backbone,
        example_inputs=example_inputs,
        importance=importance,
        ch_sparsity=ratio,
        iterative_steps=5,
        ignored_layers=ignored_layers,
    )
    before = n_params(model)
    cam_before = n_params(cam_backbone)
    for _ in range(5):
        pruner.step()
    after = n_params(model)
    cam_after = n_params(cam_backbone)
    total_red = 1.0 - float(after) / float(before)
    cam_red = 1.0 - float(cam_after) / float(cam_before)
    print(f"  Camera backbone: {cam_before:,} -> {cam_after:,} ({cam_red*100:.1f}% reduction)")
    print(f"  Total after camera pruning: {before:,} -> {after:,} ({total_red*100:.1f}% reduction)")
    return model, after, total_red


def prune_lidar_backbone_once(model, example_bev, ratio: float, device, max_sparsity: float):
    """Prune only lidar encoder backbone; keep its last Conv2d unpruned."""
    lidar_backbone = model.encoders["lidar"]["backbone"]

    ignored_layers = []

    # Keep the last Conv2d so the final interface into the decoder/neck remains unchanged.
    conv_layers = [m for m in lidar_backbone.modules() if isinstance(m, nn.Conv2d)]
    if conv_layers:
        ignored_layers.append(conv_layers[-1])

    # Explicit unwrapped parameters: prune Conv2d weights along dim=0 (out_channels).
    unwrapped_parameters = []
    for mod in lidar_backbone.modules():
        if mod in ignored_layers:
            continue
        weight = getattr(mod, "weight", None)
        out_ch = getattr(mod, "out_channels", None)
        if weight is None or out_ch is None:
            continue
        if weight.ndim == 0:
            continue
        unwrapped_parameters.append((weight, 0))

    ratio = max(0.0, min(float(ratio), float(max_sparsity)))

    importance = tp.importance.MagnitudeImportance(p=2)
    pruner = tp.pruner.MagnitudePruner(
        lidar_backbone,
        example_inputs=example_bev,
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
        f"  Total after lidar pruning: {before_total:,} -> {after_total:,} "
        f"({total_red*100:.1f}% reduction)"
    )
    return model, after_total, total_red


def main():
    parser = argparse.ArgumentParser(
        description="Structured pruning: camera backbone + lidar encoder backbone.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("config", help="BEVFusion config path (camera+lidar)")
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
        "--max-lidar-sparsity",
        type=float,
        default=0.95,
        help="Maximum channel sparsity allowed on lidar encoder backbone.",
    )
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    print("Device:", device)
    print("Config:", args.config)
    print("Checkpoint:", args.checkpoint)
    print("Global targets:", args.global_targets, "(0–1 or 0–100)")
    print("Max lidar decoder sparsity:", args.max_lidar_sparsity)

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

    # Sanity checks
    if "camera" not in getattr(model_base, "encoders", {}):
        raise RuntimeError("Model does not define encoders['camera']; check config.")
    if "lidar" not in getattr(model_base, "encoders", {}):
        raise RuntimeError("Model does not define encoders['lidar']; check config.")
    if "backbone" not in model_base.encoders["camera"]:
        raise RuntimeError("Model.encoders['camera'] has no 'backbone' submodule.")
    if "backbone" not in model_base.encoders["lidar"]:
        raise RuntimeError("Model.encoders['lidar'] has no 'backbone' submodule.")
    cam_backbone = model_base.encoders["camera"]["backbone"]
    lidar_backbone = model_base.encoders["lidar"]["backbone"]

    cam_params = n_params(cam_backbone)
    lidar_params = n_params(lidar_backbone)
    print(f"Camera backbone params (before pruning): {cam_params:,}")
    print(f"Lidar encoder backbone params (before pruning): {lidar_params:,}")

    # Build synthetic inputs
    example_cam = build_synthetic_image_inputs(cam_backbone, device, num_frames=6)
    print("Example cam input shape:", tuple(example_cam.shape))

    points = build_synthetic_lidar_points(
        device=device, batch_size=2, num_points=20000, num_features=5
    )
    with torch.no_grad():
        bev_feats = model_base.extract_features(points, sensor="lidar")
    print("Example BEV features shape from lidar encoder backbone:", tuple(bev_feats.shape))

    # Normalize global targets: allow 25 / 50 as percentages
    global_targets = []
    for g in args.global_targets:
        g = float(g)
        if g > 1.0:
            g = g / 100.0
        g = max(0.0, min(g, 0.99))
        global_targets.append(g)

    pruned_models = {}

    for g in global_targets:
        cam_ratio = target_to_cam_ratio(g)
        lidar_ratio = global_target_to_lidar_ratio(
            g,
            total_params=total_params,
            lidar_params=lidar_params,
            max_sparsity=args.max_lidar_sparsity,
        )
        print(
            f"\n=== Target {g*100:.0f}% nominal overall reduction "
            f"(camera ch_sparsity≈{cam_ratio:.3f}, "
            f"lidar backbone ch_sparsity≈{lidar_ratio:.3f}) ==="
        )

        model_p = deepcopy(model_base).to(device).eval()

        # 1) Prune camera backbone
        model_p, _, _ = prune_camera_backbone_once(
            model_p,
            example_cam,
            cam_ratio,
            device,
        )

        # 2) Recompute synthetic BEV features after camera pruning (for safety).
        points_p = build_synthetic_lidar_points(
            device=device, batch_size=2, num_points=20000, num_features=5
        )
        with torch.no_grad():
            bev_feats_p = model_p.extract_features(points_p, sensor="lidar")

        # 3) Prune lidar encoder backbone
        model_p, params_after, total_red = prune_lidar_backbone_once(
            model_p,
            bev_feats_p,
            lidar_ratio,
            device,
            max_sparsity=args.max_lidar_sparsity,
        )

        pruned_models[g] = {
            "model": model_p,
            "params_after": params_after,
            "total_reduction": total_red,
            "cam_ratio": float(cam_ratio),
            "lidar_ratio": float(lidar_ratio),
        }

    # Save pruned models
    raw_ckpt = torch.load(args.checkpoint, map_location="cpu")
    scope = "encoders.camera.backbone + encoders.lidar.backbone"

    for g, info in pruned_models.items():
        model_p = info["model"]
        total_red = info["total_reduction"]
        cam_ratio = info["cam_ratio"]
        lidar_ratio = info["lidar_ratio"]

        tag = f"tp_cam_lidar_backbones_{int(g*100)}pct"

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
                    "cam_ch_sparsity": float(cam_ratio),
                    "lidar_backbone_ch_sparsity": float(lidar_ratio),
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
            "cam_ch_sparsity": float(cam_ratio),
            "lidar_backbone_ch_sparsity": float(lidar_ratio),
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

