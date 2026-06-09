#!/usr/bin/env python3
"""
Structured pruning utilities for DETR3D (MMDetection3D-style).

This script focuses on *structure-preserving* changes that actually speed up
inference/training:
  - decoder layer pruning (e.g. 6 -> 4)
  - FFN width pruning inside each decoder layer (e.g. 512 -> 256)

It builds both the original and pruned models from config, then transfers
weights (slicing when FFN shapes differ), and saves:
  - a pruned checkpoint (.pth)
  - a lightweight config override (.py) that matches the pruned architecture

Example:
  python tools/prune_detr3d.py \
    projects/configs/detr3d/detr3d_vovnet_gridmask_det_final_trainval_cbgs.py \
    /path/to/ckpt.pth \
    --out-ckpt work_dirs/pruned.pth \
    --out-config work_dirs/pruned_config.py \
    --decoder-layers 4 \
    --ffn-channels 256
"""

from __future__ import annotations

import argparse
import importlib
import os
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from mmcv import Config
from mmdet3d.models import build_model


def _maybe_import_plugin(cfg: Config, config_path: str) -> None:
    # Matches the plugin import logic used in tools/train.py & tools/test.py
    if hasattr(cfg, "plugin") and cfg.plugin:
        if hasattr(cfg, "plugin_dir"):
            plugin_dir = cfg.plugin_dir
            module_dir = os.path.dirname(plugin_dir).split("/")
        else:
            module_dir = os.path.dirname(config_path).split("/")
        module_path = module_dir[0]
        for m in module_dir[1:]:
            module_path = module_path + "." + m
        importlib.import_module(module_path)


def _load_checkpoint_state(ckpt_path: str) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    if isinstance(ckpt, dict) and "model" in ckpt:
        # Some runners save raw model weights under "model"
        return ckpt["model"]
    if isinstance(ckpt, dict):
        # Fall back: assume it's already a state_dict-like mapping
        tensor_vals = [v for v in ckpt.values() if torch.is_tensor(v)]
        if tensor_vals:
            return ckpt  # type: ignore[return-value]
    raise ValueError(f"Unsupported checkpoint format at {ckpt_path}")


def _save_checkpoint_like(
    src_ckpt_path: str, out_ckpt_path: str, new_state_dict: Dict[str, torch.Tensor]
) -> None:
    ckpt = torch.load(src_ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt["state_dict"] = new_state_dict
        torch.save(ckpt, out_ckpt_path)
        return
    torch.save({"state_dict": new_state_dict, "meta": {"pruned_from": src_ckpt_path}}, out_ckpt_path)


@dataclass(frozen=True)
class PruneSpec:
    decoder_layers: int | None
    ffn_channels: int | None


def _make_pruned_cfg(cfg: Config, spec: PruneSpec) -> Config:
    pruned = cfg.copy()
    dec = pruned.model["pts_bbox_head"]["transformer"]["decoder"]
    if spec.decoder_layers is not None:
        dec["num_layers"] = int(spec.decoder_layers)
    if spec.ffn_channels is not None:
        dec["transformerlayers"]["feedforward_channels"] = int(spec.ffn_channels)
    return pruned


def _slice_ffn_linear(
    w_src: torch.Tensor, b_src: torch.Tensor | None, out_shape: Tuple[int, int], *, dim: int
) -> Tuple[torch.Tensor, torch.Tensor | None]:
    """
    Slice a Linear weight/bias to a new shape.

    - For Linear(in_features, out_features): weight is (out_features, in_features).
    - dim=0 slices output features; dim=1 slices input features.
    """
    w = w_src
    if w.dim() != 2:
        raise ValueError(f"Expected 2D weight, got {tuple(w.shape)}")

    out_f, in_f = out_shape
    if dim == 0:
        w_new = w[:out_f, :in_f]
        b_new = None if b_src is None else b_src[:out_f]
        return w_new.contiguous(), None if b_new is None else b_new.contiguous()
    if dim == 1:
        w_new = w[:out_f, :in_f]
        b_new = b_src  # bias matches out_features, so unchanged when only slicing inputs
        if b_new is not None and b_new.numel() != out_f:
            b_new = b_new[:out_f]
        return w_new.contiguous(), None if b_new is None else b_new.contiguous()
    raise ValueError("dim must be 0 or 1")


def _transfer_weights(original_sd: Dict[str, torch.Tensor], pruned_model) -> Dict[str, torch.Tensor]:
    """
    Create a pruned-model-compatible state_dict by copying tensors from the
    original checkpoint, slicing where required (currently: decoder FFN).
    """
    tgt_sd = pruned_model.state_dict()
    out_sd: Dict[str, torch.Tensor] = {}

    for k, tgt in tgt_sd.items():
        if k in original_sd and original_sd[k].shape == tgt.shape:
            out_sd[k] = original_sd[k]
            continue

        # Handle decoder layer pruning: if the key is for a higher layer id,
        # it simply won't exist in tgt_sd, so we don't need to do anything here.
        #
        # Handle FFN width pruning (feedforward_channels changes):
        # mmcv Transformer layer typically stores FFN as:
        #   ...decoder.layers.{i}.ffns.0.layers.0.{weight,bias}   (embed -> ffn)
        #   ...decoder.layers.{i}.ffns.0.layers.3.{weight,bias}   (ffn -> embed)
        # but exact indices can vary across mmcv versions; we use suffix matching.
        if k in original_sd and original_sd[k].dim() == 2 and tgt.dim() == 2:
            src = original_sd[k]
            if src.shape[1] == tgt.shape[1] and src.shape[0] >= tgt.shape[0]:
                # reduce out_features
                out_sd[k] = src[: tgt.shape[0], :].contiguous()
                continue
            if src.shape[0] == tgt.shape[0] and src.shape[1] >= tgt.shape[1]:
                # reduce in_features
                out_sd[k] = src[:, : tgt.shape[1]].contiguous()
                continue
            if src.shape[0] >= tgt.shape[0] and src.shape[1] >= tgt.shape[1]:
                out_sd[k] = src[: tgt.shape[0], : tgt.shape[1]].contiguous()
                continue

        if k in original_sd and original_sd[k].dim() == 1 and tgt.dim() == 1:
            src = original_sd[k]
            if src.shape[0] >= tgt.shape[0]:
                out_sd[k] = src[: tgt.shape[0]].contiguous()
                continue

        # Otherwise: leave it to model init (will be reported as missing)
    return out_sd


def _write_override_config(out_path: str, base_config_path: str, spec: PruneSpec) -> None:
    # Use a small python override rather than dumping a giant cfg pretty_text
    rel_base = base_config_path
    # Keep it relative if the user passed a relative path
    if os.path.isabs(base_config_path):
        # Best-effort: leave absolute; MMConfig supports it, and it avoids guessing repo roots.
        rel_base = base_config_path

    lines = [
        f"_base_ = ['{rel_base}']",
        "",
        "plugin=True",
        "plugin_dir='projects/mmdet3d_plugin/'",
        "",
        "model = dict(",
        "    pts_bbox_head=dict(",
        "        transformer=dict(",
        "            decoder=dict(",
    ]
    if spec.decoder_layers is not None:
        lines.append(f"                num_layers={int(spec.decoder_layers)},")
    if spec.ffn_channels is not None:
        lines.extend(
            [
                "                transformerlayers=dict(",
                f"                    feedforward_channels={int(spec.ffn_channels)},",
                "                ),",
            ]
        )
    lines.extend(
        [
            "            ),",
            "        ),",
            "    ),",
            ")",
            "",
        ]
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Structured pruning for DETR3D.")
    p.add_argument("config", help="Base config used for the checkpoint")
    p.add_argument("checkpoint", help="Checkpoint path to prune")
    p.add_argument("--out-ckpt", required=True, help="Output pruned checkpoint path")
    p.add_argument("--out-config", required=True, help="Output pruned config override (.py)")
    p.add_argument("--decoder-layers", type=int, default=None, help="New decoder layer count (e.g. 4)")
    p.add_argument("--ffn-channels", type=int, default=None, help="New FFN hidden width (e.g. 256)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    spec = PruneSpec(decoder_layers=args.decoder_layers, ffn_channels=args.ffn_channels)

    cfg = Config.fromfile(args.config)
    _maybe_import_plugin(cfg, args.config)

    pruned_cfg = _make_pruned_cfg(cfg, spec)
    _maybe_import_plugin(pruned_cfg, args.config)

    # Build pruned model (we don't need the original model instantiated)
    pruned_cfg.model.pretrained = None
    pruned_cfg.model.train_cfg = None
    model = build_model(pruned_cfg.model, test_cfg=pruned_cfg.get("test_cfg"))
    model.init_weights()

    orig_sd = _load_checkpoint_state(args.checkpoint)
    new_sd = _transfer_weights(orig_sd, model)

    missing, unexpected = model.load_state_dict(new_sd, strict=False)

    print("== Pruning summary ==")
    print(f"decoder_layers={spec.decoder_layers} ffn_channels={spec.ffn_channels}")
    print(f"missing_keys: {len(missing)} unexpected_keys: {len(unexpected)}")
    if len(missing) and len(missing) <= 30:
        print("missing sample:", missing[:30])
    if len(unexpected) and len(unexpected) <= 30:
        print("unexpected sample:", unexpected[:30])

    _save_checkpoint_like(args.checkpoint, args.out_ckpt, model.state_dict())
    _write_override_config(args.out_config, args.config, spec)
    print(f"Saved pruned checkpoint to {args.out_ckpt}")
    print(f"Saved pruned config override to {args.out_config}")


if __name__ == "__main__":
    main()

