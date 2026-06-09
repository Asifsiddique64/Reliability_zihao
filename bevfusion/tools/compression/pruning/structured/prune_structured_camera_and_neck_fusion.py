#!/usr/bin/env python
"""Structured pruning: camera backbone + camera neck.

Same as prune_structured_camera_only.py (backbone pruning, last conv kept),
plus pruning the camera neck (GeneralizedLSSFPN). The neck's output channels
may drop (e.g. 256 -> 128); we add an adapter 1x1 conv so vtransform still
receives 256 channels. Use the resulting .pt with eval_pruned.py or test.

Usage (from repo root):
  python tools/compression/pruning/structured/prune_structured_camera_and_neck.py \\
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


def prune_camera_backbone_once(model, example_inputs, ratio: float, device):
    """Prune only camera backbone; keep last Conv2d unpruned."""
    cam_backbone = model.encoders["camera"]["backbone"]
    ignored_layers = []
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
    print(f"  [backbone] camera: {cam_before:,} -> {cam_after:,}; total: {before:,} -> {after:,} ({total_red*100:.1f}%)")
    return model, after, total_red


def _get_neck_example_inputs(backbone: nn.Module, example_images: torch.Tensor, device):
    """Run backbone to get list of multi-scale tensors for the neck."""
    with torch.no_grad():
        out = backbone(example_images)
    if isinstance(out, (list, tuple)):
        return [t.to(device) for t in out if torch.is_tensor(t)]
    return [out.to(device)]


def _neck_output_channels(neck: nn.Module, example_inputs: list) -> int:
    """Return channel dimension of the first output of the neck."""
    with torch.no_grad():
        out = neck(example_inputs)
    if isinstance(out, (list, tuple)) and len(out) > 0:
        return out[0].shape[1]
    return getattr(neck, "out_channels", 256)


class NeckWithAdapter(nn.Module):
    """Wraps pruned neck and projects its output back to expected_channels (e.g. 256)."""

    def __init__(self, neck: nn.Module, pruned_out_channels: int, expected_channels: int = 256):
        super().__init__()
        self.neck = neck
        self.adapter = nn.Conv2d(pruned_out_channels, expected_channels, 1) if pruned_out_channels != expected_channels else None

    def forward(self, x):
        out = self.neck(x)
        if not isinstance(out, (list, tuple)):
            out = [out]
        if self.adapter is not None:
            out = [self.adapter(t) for t in out]
        return tuple(out)


def prune_camera_neck_once(model, example_neck_inputs: list, neck_ratio: float, device, expected_out_channels: int = 256):
    """
    Prune the camera neck. Its output channels may drop; we will add an adapter
    so the rest of the model still sees expected_out_channels (256).
    """
    neck = model.encoders["camera"]["neck"]
    # Ignore no layers so we can prune; neck output may shrink
    ignored_layers = []
    importance = tp.importance.MagnitudeImportance(p=2)
    pruner = tp.pruner.MagnitudePruner(
        neck,
        example_inputs=example_neck_inputs,
        importance=importance,
        ch_sparsity=neck_ratio,
        iterative_steps=3,
        ignored_layers=ignored_layers,
    )
    neck_before = n_params(neck)
    total_before = n_params(model)
    for _ in range(3):
        pruner.step()
    neck_after = n_params(neck)
    total_after = n_params(model)
    out_ch = _neck_output_channels(neck, example_neck_inputs)
    print(f"  [neck] params: {neck_before:,} -> {neck_after:,}; output channels: {out_ch}")

    if out_ch != expected_out_channels:
        wrapper = NeckWithAdapter(neck, out_ch, expected_out_channels)
        model.encoders["camera"]["neck"] = wrapper
        print(f"  [neck] added adapter {out_ch} -> {expected_out_channels}")
    total_red = 1.0 - float(n_params(model)) / float(total_before)
    return model, n_params(model), total_red


def main():
    parser = argparse.ArgumentParser(
        description="Camera backbone + camera neck structured pruning",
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
    parser.add_argument("--neck-ratio", type=float, default=0.30, help="Neck ch_sparsity (default 0.30)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    print("Device:", device)
    print("Config:", args.config)
    print("Checkpoint:", args.checkpoint)
    print("Global targets:", args.global_targets, "| neck_ratio:", args.neck_ratio)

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

    global_targets = []
    for g in args.global_targets:
        if g > 1.0:
            g = g / 100.0
        global_targets.append(g)

    pruned_models = {}
    for g in global_targets:
        cam_ratio = target_to_cam_ratio(g)
        print(f"\n=== Target {g*100:.0f}% (backbone ch_sparsity={cam_ratio:.2f}, neck={args.neck_ratio:.2f}) ===")
        from copy import deepcopy
        model_p = deepcopy(model_base).to(device).eval()

        # 1) Prune backbone (last conv ignored)
        model_p, _, _ = prune_camera_backbone_once(model_p, example_cam, cam_ratio, device)

        # 2) Example inputs for neck = backbone output
        example_neck_inputs = _get_neck_example_inputs(model_p.encoders["camera"]["backbone"], example_cam, device)
        print("  Neck example inputs:", [tuple(t.shape) for t in example_neck_inputs])

        # 3) Prune neck; add adapter if output channels changed
        model_p, params_after, total_red = prune_camera_neck_once(
            model_p, example_neck_inputs, args.neck_ratio, device, expected_out_channels=256
        )
        total_red = 1.0 - float(params_after) / float(total_params)
        print(f"  Total after backbone+neck: {params_after:,} (reduction {total_red*100:.1f}%)")
        pruned_models[g] = {"model": model_p, "params_after": params_after, "total_reduction": total_red}

    raw_ckpt = torch.load(args.checkpoint, map_location="cpu")
    scope = "encoders.camera.backbone,encoders.camera.neck"
    for g, info in pruned_models.items():
        model_p = info["model"]
        total_red = info["total_reduction"]
        tag = f"random_cam_neck_{int(g*100)}pct"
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

    print("Done. Use the .pt full model with eval_pruned.py or tools/test.py for evaluation.")


if __name__ == "__main__":
    main()
