#!/usr/bin/env python
"""Structured pruning: camera backbone only for *camera-only* BEVFusion checkpoints.

Prunes ``model.encoders["camera"]["backbone"]`` with torch-pruning (magnitude),
keeping the last backbone Conv2d and Swin-specific buffers unpruned so multi-scale
outputs stay compatible with ``GeneralizedLSSFPN`` / SECONDFPN necks.

Use this for configs where ``encoders.lidar`` is null, e.g.:
  configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml

Differs from ``prune_structured_camera_only.py`` by:
  - Reading ``image_size`` from the merged config for synthetic forward inputs
    (instead of hardcoded 256×704).
  - Optional ``--ch-sparsity`` to set backbone channel sparsity directly.
  - Warns if the config still defines a lidar encoder.

Usage (from repo root, PYTHONPATH=bevfusion or ``pip install -e .``):

  python tools/compression/pruning/structured/prune_structured_camera_only_backbone.py \\
      configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml \\
      pretrained/camera-only-det.pth \\
      --out-dir pretrained \\
      --global-targets 0.25 0.50

  # Direct sparsity on the backbone (fraction of channels removed per step schedule):
  python .../prune_structured_camera_only_backbone.py CONFIG CKPT --out-dir out \\
      --ch-sparsity 0.45

Evaluate saved checkpoints with ``eval_pruned_structured.py`` or ``tools/test.py``.
"""

from __future__ import annotations

import argparse
import os
import sys
from copy import deepcopy

import torch
import torch.nn as nn
import torch_pruning as tp
import torch_pruning.dependency as _tp_dep

from mmcv import Config
from mmcv.runner import load_checkpoint
from torchpack.utils.config import configs

from mmdet3d.models import build_model
from mmdet3d.utils import recursive_eval


def load_bevfusion_cfg(cfg_path: str, extra_opts: list | None = None) -> Config:
    extra_opts = extra_opts or []
    configs.load(cfg_path, recursive=True)
    if extra_opts:
        configs.update(extra_opts)
    return Config(recursive_eval(configs), filename=cfg_path)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def build_synthetic_image_inputs(
    backbone: nn.Module,
    device: torch.device | str,
    image_size: tuple[int, int],
    num_frames: int = 6,
) -> torch.Tensor:
    """Fake multi-view batch: (N, C, H, W) as used in extract_camera_features."""
    first_conv = None
    for mod in backbone.modules():
        if isinstance(mod, nn.Conv2d):
            first_conv = mod
            break
    if first_conv is None:
        raise RuntimeError("No Conv2d in camera backbone (unexpected for Swin/ResNet).")
    c = first_conv.in_channels
    h, w = int(image_size[0]), int(image_size[1])
    return torch.randn(num_frames, c, h, w, device=device)


def _apply_trace_workaround() -> None:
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


# Map desired *overall* param reduction -> backbone ch_sparsity (camera is large share of total).
TARGET_TO_CAM_RATIO = {
    0.25: 0.40,
    0.50: 0.74,
    0.75: 0.95,
}


def target_to_cam_ratio(g: float) -> float:
    if g in TARGET_TO_CAM_RATIO:
        return TARGET_TO_CAM_RATIO[g]
    slope = (0.74 - 0.40) / (0.50 - 0.25)
    cam_ratio = 0.40 + (g - 0.25) * slope
    return min(max(cam_ratio, 0.0), 0.95)


def prune_camera_backbone_once(
    model: nn.Module,
    example_inputs: torch.Tensor,
    ratio: float,
    device: torch.device | str,
    iterative_steps: int = 5,
) -> tuple[nn.Module, int, float]:
    """Prune only ``encoders['camera']['backbone']``; keep last Conv2d unpruned."""
    # nn.ModuleDict has no .get() in some PyTorch builds — use membership test.
    if "camera" not in model.encoders:
        raise RuntimeError("Model has no camera encoder.")
    cam_backbone = model.encoders["camera"]["backbone"]

    ignored_layers: list = []
    conv_layers = [m for m in cam_backbone.modules() if isinstance(m, nn.Conv2d)]
    if conv_layers:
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
        iterative_steps=iterative_steps,
        ignored_layers=ignored_layers,
    )
    before = n_params(model)
    cam_before = n_params(cam_backbone)
    for _ in range(iterative_steps):
        pruner.step()
    after = n_params(model)
    cam_after = n_params(cam_backbone)
    total_red = 1.0 - float(after) / float(before)
    cam_red = 1.0 - float(cam_after) / float(cam_before)
    print(f"  Camera backbone: {cam_before:,} -> {cam_after:,} ({cam_red * 100:.1f}% reduction)")
    print(f"  Total model:     {before:,} -> {after:,} ({total_red * 100:.1f}% reduction)")
    return model, after, total_red


def _normalize_global_target(g: float) -> float:
    if g > 1.0:
        return g / 100.0
    return g


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Structured pruning of camera backbone (camera-only BEVFusion)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("config", help="BEVFusion config (camera-only)")
    parser.add_argument("checkpoint", help="Source checkpoint .pth")
    parser.add_argument("--out-dir", default="pretrained", help="Directory for outputs")
    parser.add_argument(
        "--global-targets",
        type=float,
        nargs="*",
        default=None,
        help="Target overall parameter reduction(s), e.g. 0.25 0.50 (ignored if --ch-sparsity set)",
    )
    parser.add_argument(
        "--ch-sparsity",
        type=float,
        default=None,
        help="Direct backbone channel sparsity in [0, 1). If set, runs a single prune with this ratio.",
    )
    parser.add_argument(
        "--iterative-steps",
        type=int,
        default=5,
        help="torch-pruning steps per run (default 5)",
    )
    parser.add_argument(
        "--num-views",
        type=int,
        default=6,
        help="Synthetic batch size (nuScenes cams = 6)",
    )
    parser.add_argument("--device", default=None)
    args, extra_opts = parser.parse_known_args()

    if args.ch_sparsity is not None:
        if not (0.0 <= args.ch_sparsity < 1.0):
            print("--ch-sparsity must be in [0, 1).", file=sys.stderr)
            sys.exit(2)
        run_targets: list[float] = [args.ch_sparsity]
        use_direct_sparsity = True
    else:
        glist = args.global_targets if args.global_targets is not None else [0.25, 0.50]
        run_targets = [_normalize_global_target(g) for g in glist]
        use_direct_sparsity = False

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(args.out_dir, exist_ok=True)

    print("Device:", device)
    print("Config:", args.config)
    print("Checkpoint:", args.checkpoint)

    _apply_trace_workaround()

    cfg = load_bevfusion_cfg(args.config, extra_opts=extra_opts)
    enc = cfg.model.get("encoders") or {}
    if enc.get("lidar") is not None:
        print(
            "Warning: config defines encoders.lidar; this script is intended for camera-only.",
            file=sys.stderr,
        )
    if enc.get("camera") is None:
        print("Error: encoders.camera is missing.", file=sys.stderr)
        sys.exit(1)

    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model_base = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model_base, args.checkpoint, map_location="cpu")
    model_base = model_base.to(device).eval()

    image_size = cfg.get("image_size", [256, 704])
    if isinstance(image_size, (list, tuple)) and len(image_size) >= 2:
        imsz = (int(image_size[0]), int(image_size[1]))
    else:
        imsz = (256, 704)
        print(f"Warning: invalid image_size in cfg, using {imsz}")

    cam_backbone = model_base.encoders["camera"]["backbone"]
    example_cam = build_synthetic_image_inputs(
        cam_backbone, device, imsz, num_frames=args.num_views
    )
    print(f"image_size (config): {imsz}, example input: {tuple(example_cam.shape)}")

    total_params = n_params(model_base)
    print(f"Total params (baseline): {total_params:,}")

    raw_ckpt = torch.load(args.checkpoint, map_location="cpu")
    scope = "encoders.camera.backbone"
    pruned_models: dict[float, dict] = {}

    for t in run_targets:
        if use_direct_sparsity:
            cam_ratio = t
            print(f"\n=== Direct backbone ch_sparsity={cam_ratio:.4f} ===")
        else:
            g = t
            cam_ratio = target_to_cam_ratio(g)
            print(f"\n=== Target ~{g * 100:.0f}% overall reduction (ch_sparsity={cam_ratio:.2f}) ===")

        model_p = deepcopy(model_base).to(device).eval()
        model_p, params_after, total_red = prune_camera_backbone_once(
            model_p,
            example_cam,
            cam_ratio,
            device,
            iterative_steps=args.iterative_steps,
        )
        key = cam_ratio if use_direct_sparsity else g
        pruned_models[key] = {
            "model": model_p,
            "params_after": params_after,
            "total_reduction": total_red,
            "ch_sparsity": cam_ratio,
        }

    for key, info in pruned_models.items():
        model_p = info["model"]
        total_red = info["total_reduction"]
        cam_ratio = info["ch_sparsity"]
        if use_direct_sparsity:
            tag = f"tp_cam_only_backbone_s{int(round(cam_ratio * 100))}"
            g_meta = None
        else:
            tag = f"tp_cam_only_backbone_{int(float(key) * 100)}pct"
            g_meta = float(key)

        full_path = os.path.join(args.out_dir, f"{tag}_full_model.pt")
        torch.save(
            {
                "model": model_p,
                "meta": {
                    "structured_pruning": True,
                    "library": "torch-pruning",
                    "scope": scope,
                    "camera_only": True,
                    "global_target": g_meta,
                    "ch_sparsity": float(cam_ratio),
                    "image_size": list(imsz),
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
            "ch_sparsity": float(cam_ratio),
            "total_param_reduction": float(total_red),
        }
        state_path = os.path.join(args.out_dir, f"{tag}_state_dict.pth")
        torch.save(out_ckpt, state_path)
        print(f"Saved: {full_path}\n       {state_path}")

    print("Done. Evaluate with tools/compression/pruning/structured/eval_pruned_structured.py")


if __name__ == "__main__":
    main()
