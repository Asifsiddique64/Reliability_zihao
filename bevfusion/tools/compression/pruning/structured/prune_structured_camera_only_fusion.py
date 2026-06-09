#!/usr/bin/env python
"""Structured pruning: camera backbone only — targets 25% and 50% overall reduction.

This script matches the working pipeline in structured.ipynb (camera encoder only).
It does NOT prune the decoder/neck/head. Models produced here work with the usual
test pipeline (e.g. load full model from .pt and run tools/test.py or eval_pruned.py).

Why camera-only?
  - Pruning the decoder + neck + head's first conv (as in prune_structured.py /
    structured_full.ipynb) changes the channel count into the TransFusion head. The
    rest of the head (heatmap_head, decoder layers, prediction_heads) expects
    hidden_channel=128; reducing it breaks the forward pass and evaluation.
  - Camera backbone is ~67% of parameters. Keeping the backbone's last Conv2d
    unpruned preserves the multi-scale output shapes (192, 384, 768) so the rest
    of the model sees the same interface. We only prune internal backbone channels.

Targets:
  - ~25% overall param reduction: camera ch_sparsity ≈ 0.38–0.40
  - ~50% overall param reduction: camera ch_sparsity ≈ 0.72–0.75

Usage (from repo root):
  python tools/compression/pruning/structured/prune_structured_camera_only.py \\
      configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \\
      pretrained/bevfusion-det.pth \\
      --out-dir pretrained \\
      --global-targets 0.25 0.50
"""

import argparse
import os

import torch
import torch.nn as nn
import torch_pruning as tp
import torch_pruning.dependency as _tp_dep

from mmcv import Config
from mmcv.runner import load_checkpoint
from torchpack.utils.config import configs
from mmdet3d.utils import recursive_eval
from mmdet3d.models import build_model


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


def _apply_trace_workaround():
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


# Target overall reduction (fraction 0..1) -> camera ch_sparsity (fraction of channels to remove).
# Tuned so that with camera ~67% of total params, we land near 25% and 50% total.
TARGET_TO_CAM_RATIO = {
    0.25: 0.40,   # ~25% total
    0.50: 0.74,   # ~50% total
    0.75: 0.95,   # ~75% total (aggressive; last conv still unpruned)
}


def target_to_cam_ratio(g: float) -> float:
    """Convert target overall reduction (fraction) to camera ch_sparsity. Cap at 0.95."""
    if g in TARGET_TO_CAM_RATIO:
        return TARGET_TO_CAM_RATIO[g]
    # Linear extrapolation from (0.25, 0.40) and (0.50, 0.74); cap at 0.95
    slope = (0.74 - 0.40) / (0.50 - 0.25)
    cam_ratio = 0.40 + (g - 0.25) * slope
    return min(max(cam_ratio, 0.0), 0.95)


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
    for i in range(5):
        pruner.step()
    after = n_params(model)
    cam_after = n_params(cam_backbone)
    total_red = 1.0 - float(after) / float(before)
    cam_red = 1.0 - float(cam_after) / float(cam_before)
    print(f"  Camera: {cam_before:,} -> {cam_after:,} ({cam_red*100:.1f}% reduction)")
    print(f"  Total:  {before:,} -> {after:,} ({total_red*100:.1f}% reduction)")
    return model, after, total_red


def main():
    parser = argparse.ArgumentParser(
        description="Camera-only structured pruning for ~25% and ~50% overall reduction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("config", help="BEVFusion config path")
    parser.add_argument("checkpoint", help="Checkpoint .pth")
    parser.add_argument("--out-dir", default="pretrained", help="Output directory")
    parser.add_argument(
        "--global-targets",
        type=float,
        nargs="+",
        default=[0.25, 0.50],
        help="Target overall reduction(s), e.g. 0.25 0.50",
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    print("Device:", device)
    print("Config:", args.config)
    print("Checkpoint:", args.checkpoint)
    print("Global targets:", args.global_targets, "(use 0.25 0.50 0.75 or 25 50 75)")

    _apply_trace_workaround()

    cfg = load_bevfusion_cfg(args.config)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model_base = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model_base, args.checkpoint, map_location="cpu")
    model_base = model_base.to(device).eval()

    total_params = n_params(model_base)
    print(f"Total params (baseline): {total_params:,}")

    cam_backbone = model_base.encoders["camera"]["backbone"]
    example_cam = build_synthetic_image_inputs(cam_backbone, device, num_frames=6)
    print("Example cam shape:", tuple(example_cam.shape))

    # Normalize targets: allow 0.75 or 75 (treat values > 1 as percentage)
    global_targets = []
    for g in args.global_targets:
        if g > 1.0:
            g = g / 100.0  # e.g. 75 -> 0.75
        global_targets.append(g)

    pruned_models = {}
    for g in global_targets:
        cam_ratio = target_to_cam_ratio(g)
        print(f"\n=== Target {g*100:.0f}% overall reduction (camera ch_sparsity={cam_ratio:.2f}) ===")
        from copy import deepcopy
        model_p = deepcopy(model_base).to(device).eval()
        model_p, params_after, total_red = prune_camera_backbone_once(
            model_p, example_cam, cam_ratio, device
        )
        pruned_models[g] = {"model": model_p, "params_after": params_after, "total_reduction": total_red}

    # Save
    raw_ckpt = torch.load(args.checkpoint, map_location="cpu")
    scope = "encoders.camera.backbone"
    for g, info in pruned_models.items():  # g is in [0, 1] (e.g. 0.25, 0.50, 0.75)
        model_p = info["model"]
        total_red = info["total_reduction"]
        tag = f"tp_cam_only_{int(g*100)}pct"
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
        }
        state_path = os.path.join(args.out_dir, f"{tag}_state_dict.pth")
        torch.save(out_ckpt, state_path)
        print(f"Saved {tag}: {full_path}, {state_path}")

    print("Done. Use the .pt full model with tools/test.py or eval_pruned.py for evaluation.")


if __name__ == "__main__":
    main()
