#!/usr/bin/env python
"""Structured pruning for BEVFusion: camera backbone + decoder (with head's first conv).

This script reproduces the pipeline from structured_full_updated.ipynb. It prunes
camera backbone, decoder backbone, neck, and the head's shared_conv. The resulting
models have a different channel count into the rest of the TransFusion head
(hidden_channel is reduced), which breaks the normal forward/eval. For 25% and 50%
overall reduction that work with evaluation, use camera-only pruning instead.

For working 25% / 50% reduced models:
  Use prune_structured_camera_only.py (or structured.ipynb). See
  README_25_50_REDUCTION.md in this directory.

Pruned modules (this script):
  - model.encoders["camera"]["backbone"]  (SwinTransformer)
  - model.decoder["backbone"] + decoder["neck"] + heads["object"].shared_conv

Usage:
  python tools/compression/pruning/structured/prune_structured.py CONFIG CKPT \\
      --out-dir pretrained --global-targets 0.25 0.50

Evaluation: Use the .pt full model with eval_pruned.py; the state_dict .pth has
different shapes than the config-built model. Fine-tune with finetune_structured.py.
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
    """Load BEVFusion config via torchpack-style recursive config."""
    extra_opts = extra_opts or []
    configs.load(cfg_path, recursive=True)
    if extra_opts:
        configs.update(extra_opts)
    cfg = Config(recursive_eval(configs), filename=cfg_path)
    return cfg


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def build_synthetic_image_inputs(backbone: nn.Module, device, num_frames: int = 6):
    """Dummy image tensor (N, C, H, W) for camera backbone."""
    first_conv = None
    for mod in backbone.modules():
        if isinstance(mod, nn.Conv2d):
            first_conv = mod
            break
    if first_conv is None:
        raise RuntimeError("No Conv2d in camera backbone.")
    c = first_conv.in_channels
    return torch.randn(num_frames, c, 256, 704, device=device)


def build_synthetic_bev_inputs(backbone: nn.Module, device):
    """Dummy BEV tensor (B, C, H, W) for decoder backbone."""
    first_conv = None
    for mod in backbone.modules():
        if isinstance(mod, nn.Conv2d):
            first_conv = mod
            break
    if first_conv is None:
        raise RuntimeError("No Conv2d in decoder backbone.")
    c = first_conv.in_channels
    return torch.randn(1, c, 200, 200, device=device)


def _apply_trace_workaround():
    """Patch torch-pruning so Swin's relative_position_bias_table does not break tracing."""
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
    """Yield submodules that have a parameter named param_name (e.g. relative_position_bias_table)."""
    for _, mod in module.named_modules():
        if hasattr(mod, param_name):
            yield mod


def prune_backbone_once(backbone: nn.Module, example_inputs: torch.Tensor, ratio: float, name: str, device):
    """Prune a single backbone (camera or decoder) with boundary and Swin tables ignored."""
    ignored_layers = []
    conv_layers = [m for m in backbone.modules() if isinstance(m, nn.Conv2d)]
    if conv_layers:
        ignored_layers.append(conv_layers[0])
        ignored_layers.append(conv_layers[-1])
    for m in _modules_with_param(backbone, "relative_position_bias_table"):
        ignored_layers.append(m)

    importance = tp.importance.MagnitudeImportance(p=2)
    pruner = tp.pruner.MagnitudePruner(
        backbone,
        example_inputs=example_inputs,
        importance=importance,
        ch_sparsity=ratio,
        iterative_steps=5,
        ignored_layers=ignored_layers,
    )
    before = n_params(backbone)
    for i in range(5):
        pruner.step()
    after = n_params(backbone)
    reduction = 1.0 - float(after) / float(before)
    print(f"  [{name}] params before: {before:,}, after: {after:,} (reduction {reduction*100:.1f}%)")
    return reduction


# Target (global reduction) -> (cam_ratio, dec_ratio) to approximate that reduction.
TARGET_CONFIGS = {
    0.25: {"cam_ratio": 0.35, "dec_ratio": 0.30},
    0.50: {"cam_ratio": 0.70, "dec_ratio": 0.60},
}


def build_pruned_model(model, example_cam, example_bev, global_target: float, cam_ratio: float, dec_ratio: float, device, total_params_baseline: int):
    """Clone model, prune camera backbone then decoder (backbone+neck+head_conv). Returns (pruned_model, params_after, total_reduction)."""
    from copy import deepcopy

    model = deepcopy(model)
    model = model.to(device).eval()

    cam_backbone = model.encoders["camera"]["backbone"]
    dec_backbone = model.decoder["backbone"]
    dec_neck = model.decoder["neck"]
    head_conv = model.heads["object"].shared_conv

    print(f"\n=== Building pruned model for global target {global_target} ===")
    print(f"Camera ch_sparsity={cam_ratio:.2f}, decoder ch_sparsity={dec_ratio:.2f}")

    prune_backbone_once(cam_backbone, example_cam, cam_ratio, "camera", device)

    class _DecoderWrapper(nn.Module):
        def __init__(self, backbone, neck, head_conv):
            super().__init__()
            self.backbone = backbone
            self.neck = neck
            self.head_conv = head_conv

        def forward(self, x):
            x = self.backbone(x)
            x = self.neck(x)
            x = x[0] if isinstance(x, (list, tuple)) else x
            return self.head_conv(x)

    dec_wrapper = _DecoderWrapper(dec_backbone, dec_neck, head_conv).to(device).eval()
    ignored_layers = []
    conv_layers = [m for m in dec_backbone.modules() if isinstance(m, nn.Conv2d)]
    if conv_layers:
        ignored_layers.append(conv_layers[0])
        ignored_layers.append(conv_layers[-1])
    importance = tp.importance.MagnitudeImportance(p=2)
    pruner = tp.pruner.MagnitudePruner(
        dec_wrapper,
        example_inputs=example_bev,
        importance=importance,
        ch_sparsity=dec_ratio,
        iterative_steps=5,
        ignored_layers=ignored_layers,
    )
    dec_params_before = n_params(dec_backbone) + n_params(dec_neck)
    for i in range(5):
        pruner.step()
        print(f"  decoder step {i+1}/5 done")
    dec_params_after = n_params(dec_backbone) + n_params(dec_neck)
    dec_red = 1.0 - float(dec_params_after) / float(dec_params_before)
    print(f"[decoder] params before: {dec_params_before:,}, after: {dec_params_after:,} (reduction {dec_red*100:.1f}%)")

    total_after = n_params(model)
    total_red = 1.0 - float(total_after) / float(total_params_baseline)
    print(f"Total params after: {total_after:,} (reduction {total_red*100:.1f}%)")
    return model, total_after, total_red


def main():
    parser = argparse.ArgumentParser(
        description="Structured pruning for BEVFusion (camera + decoder + head first conv)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("config", help="Path to BEVFusion config (e.g. convfuser.yaml)")
    parser.add_argument("checkpoint", help="Path to checkpoint .pth (state_dict or full)")
    parser.add_argument("--out-dir", default="pretrained", help="Output directory for pruned .pt and .pth")
    parser.add_argument(
        "--global-targets",
        type=float,
        nargs="+",
        default=[0.25, 0.50],
        help="Target overall parameter reduction(s), e.g. 0.25 0.50",
    )
    parser.add_argument("--device", default=None, help="Device (default: cuda if available)")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    print("Device:", device)
    print("Config:", args.config)
    print("Checkpoint:", args.checkpoint)
    print("Out dir:", args.out_dir)
    print("Global targets:", args.global_targets)

    _apply_trace_workaround()

    cfg = load_bevfusion_cfg(args.config)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model_base = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model_base, args.checkpoint, map_location="cpu")
    model_base = model_base.to(device).eval()

    total_params = n_params(model_base)
    print(f"Total params (baseline): {total_params:,}")

    cam_backbone_base = model_base.encoders["camera"]["backbone"]
    dec_backbone_base = model_base.decoder["backbone"]
    example_cam = build_synthetic_image_inputs(cam_backbone_base, device, num_frames=6)
    example_bev = build_synthetic_bev_inputs(dec_backbone_base, device)
    print("Example cam shape:", tuple(example_cam.shape))
    print("Example bev shape:", tuple(example_bev.shape))

    pruned_models = {}
    for g in args.global_targets:
        if g not in TARGET_CONFIGS:
            print(f"Warning: no preset for global target {g}; using 0.35 / 0.30")
            cfgs = {"cam_ratio": 0.35, "dec_ratio": 0.30}
        else:
            cfgs = TARGET_CONFIGS[g]
        model_p, params_after, total_red = build_pruned_model(
            model_base,
            example_cam,
            example_bev,
            g,
            cfgs["cam_ratio"],
            cfgs["dec_ratio"],
            device,
            total_params_baseline=total_params,
        )
        pruned_models[g] = {"model": model_p, "params_after": params_after, "total_reduction": total_red}

    # Save
    modules_pruned = [
        "encoders.camera.backbone",
        "decoder.backbone",
        "decoder.neck",
        "heads.object.shared_conv",
    ]
    for g, info in pruned_models.items():
        model_p = info["model"]
        total_red = info["total_reduction"]
        tag = f"tp_global_{int(g*100)}pct"
        full_model_out = os.path.join(args.out_dir, f"{tag}_full_model.pt")
        torch.save(
            {
                "model": model_p,
                "meta": {
                    "structured_pruning": True,
                    "library": "torch-pruning",
                    "global_target": float(g),
                    "total_param_reduction": float(total_red),
                    "modules": modules_pruned,
                    "config": os.path.abspath(args.config),
                    "source_checkpoint": os.path.abspath(args.checkpoint),
                },
            },
            full_model_out,
        )

        raw_ckpt = torch.load(args.checkpoint, map_location="cpu")
        if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
            out_ckpt = {"state_dict": model_p.state_dict(), "meta": raw_ckpt.get("meta", {})}
        else:
            out_ckpt = {"state_dict": model_p.state_dict()}
        out_ckpt.setdefault("meta", {})
        out_ckpt["meta"]["structured_pruning_global"] = {
            "global_target": float(g),
            "total_param_reduction": float(total_red),
            "modules": modules_pruned,
        }
        state_dict_out = os.path.join(args.out_dir, f"{tag}_state_dict.pth")
        torch.save(out_ckpt, state_dict_out)

        print(f"Saved global target {g:.2f}:")
        print(" -", full_model_out)
        print(" -", state_dict_out)
        print(
            "  NOTE: Do not use the state_dict .pth with tools/test.py (config builds unpruned model → shape mismatch)."
        )
        print(
            f"  For evaluation use: python tools/compression/pruning/structured/eval_pruned.py {args.config} {full_model_out} --eval bbox --out results.pkl"
        )

    print("Done.")


if __name__ == "__main__":
    main()
