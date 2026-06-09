#!/usr/bin/env python3
"""
Model efficiency report for DETR3D (no accuracy).

Prints:
  - Model size on disk (MB)
  - Total parameters (trainable + all)
  - FLOPs (if forward_dummy exists for the built model)
  - End-to-end latency (ms/image) + peak GPU memory
  - Pure GPU inference latency (ms/image) + peak GPU memory

Intended to be used with your existing:
  - dist_test.sh / tools/test.py for accuracy
  - tools/size_checker.py for cross-checking params

Example:
  cd ~/DETR3D/detr3d
  PYTHONPATH=$PWD:$PYTHONPATH \
  python tools/analysis_tools/model_efficiency_report.py \
    projects/configs/detr3d/detr3d_vovnet_gridmask_det_final_trainval_cbgs.py \
    pretrained/detr3d_vovnet_gridmask_det_final_trainval_cbgs.pth \
    --device 0 \
    --samples 200 \
    --workers-per-gpu 0 \
    --flops-modality image \
    --flops-shape 800 1333
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from mmcv import Config
from mmcv import DictAction
from mmcv.parallel import DataContainer

from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_detector


def unwrap_datacontainer(x: Any) -> Any:
    """Convert mmcv.DataContainer to its underlying data (recursively)."""
    if isinstance(x, DataContainer):
        return unwrap_datacontainer(x.data)
    if isinstance(x, dict):
        return {k: unwrap_datacontainer(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        t = [unwrap_datacontainer(v) for v in x]
        return type(x)(t)
    return x


def to_device_recursive(x: Any, device: torch.device) -> Any:
    """Recursively unwrap DataContainer and move tensors to device."""
    x = unwrap_datacontainer(x)
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: to_device_recursive(v, device) for k, v in x.items()}
    if isinstance(x, list):
        return [to_device_recursive(v, device) for v in x]
    if isinstance(x, tuple):
        return tuple(to_device_recursive(v, device) for v in x)
    return x


def normalize_img_for_detr3d_infer(batch: Dict[str, Any]) -> None:
    """Make sure `batch['img']` matches Detr3D.forward_test expectations.

    Expected (return_loss=False):
      - batch['img'] is a list (outer list = test-time augmentation)
      - batch['img'][0] is a tensor of shape (B, N, C, H, W) or (N, C, H, W) where
        extract_img_feat will interpret B correctly (B must be 1 when squeezed).

    Some dataloader/collate combos yield img as a list of view-tensors instead of a
    stacked tensor; this converts those structures.
    """
    if not isinstance(batch, dict) or "img" not in batch:
        return

    img = batch["img"]
    if img is None:
        return

    # If someone passed a tensor directly, wrap it as augmentation list.
    if torch.is_tensor(img):
        batch["img"] = [img]
        return

    if not isinstance(img, list) or len(img) == 0:
        return

    first = img[0]

    # Case 1: img[0] is list of view tensors -> stack to (1, N, C, H, W)
    if isinstance(first, list) and len(first) > 0 and torch.is_tensor(first[0]):
        views = []
        for t in first:
            if not torch.is_tensor(t):
                return
            # Sometimes views come as (1, C, H, W); squeeze the leading singleton.
            if t.dim() == 4 and t.size(0) == 1:
                t = t.squeeze(0)
            views.append(t)
        stacked = torch.stack(views, dim=0)  # (N, C, H, W)
        batch["img"][0] = stacked.unsqueeze(0)  # (1, N, C, H, W)
        return

    # Case 2: img[0] is a tensor but missing batch dimension (N, C, H, W) -> add B=1
    if torch.is_tensor(first) and first.dim() == 4:
        batch["img"][0] = first.unsqueeze(0)  # (1, N, C, H, W)
        return

    # Case 3: img[0] is a tensor with extra singleton dims, e.g. (1,1,1,N,C,H,W).
    # We assume the last 4 dims are (N, C, H, W) and fold the leading dims into B.
    if torch.is_tensor(first) and first.dim() >= 5:
        N = first.shape[-4]
        C = first.shape[-3]
        H = first.shape[-2]
        W = first.shape[-1]
        leading = first.shape[:-4]
        B = 1
        for s in leading:
            B *= int(s)
        batch["img"][0] = first.reshape(B, N, C, H, W)
        return


def normalize_img_metas_for_detr3d_infer(batch: Dict[str, Any]) -> None:
    """Normalize `batch['img_metas']` for Detr3D forward_test.

    Detr3D.forward_test expects `img_metas` to be a list (augs) where
    `img_metas[0]` is a list[dict] (one dict per sample).
    """
    if not isinstance(batch, dict) or "img_metas" not in batch:
        return

    img_metas = batch.get("img_metas")
    if img_metas is None:
        return

    # If dataloader produced a list[dict] (missing aug dimension), wrap it.
    if isinstance(img_metas, list) and len(img_metas) > 0 and isinstance(
        img_metas[0], dict
    ):
        batch["img_metas"] = [img_metas]
        return

    # If dataloader produced a list[list[dict]] inside an aug list incorrectly,
    # e.g. img_metas == [[[dict, ...]]] then collapse to [ [dict, ...] ].
    if isinstance(img_metas, list) and len(img_metas) > 0 and isinstance(
        img_metas[0], list
    ):
        inner = img_metas[0]
        if (
            len(inner) > 0
            and isinstance(inner[0], list)
            and len(inner[0]) > 0
            and isinstance(inner[0][0], dict)
        ):
            batch["img_metas"] = [inner[0]]
            return


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Efficiency report (no accuracy).")
    p.add_argument("config", help="Config file path")
    p.add_argument("checkpoint", help="Checkpoint (.pth) path")
    p.add_argument("--device", type=int, default=0, help="CUDA device id")
    p.add_argument("--samples", type=int, default=200, help="Latency samples")
    p.add_argument("--warmup", type=int, default=5, help="Latency warmup iters")
    p.add_argument("--log-interval", type=int, default=50, help="Latency log interval")
    p.add_argument(
        "--workers-per-gpu",
        type=int,
        default=0,
        help="DataLoader workers (set 0 to avoid multiprocessing pickling issues).",
    )
    p.add_argument(
        "--fuse-conv-bn",
        action="store_true",
        help="Fuse Conv+BN layers before timing and memory measurement.",
    )
    # FLOPs args
    p.add_argument(
        "--flops-modality",
        type=str,
        default="image",
        choices=["point", "image", "multi"],
        help="Input modality for FLOPs counter.",
    )
    p.add_argument(
        "--flops-shape",
        type=int,
        nargs="+",
        default=[800, 1333],
        help="For image: provide H W. For point: provide N C (matches get_flops.py expectations).",
    )
    p.add_argument(
        "--cfg-options",
        nargs="+",
        action=DictAction,
        help="override some settings in the used config (same format as other scripts: key=value)",
    )
    return p.parse_args()


def maybe_import_plugin(cfg: Config, config_path: str) -> None:
    # Same logic as DETR3D tools/train.py and tools/test.py
    if hasattr(cfg, "plugin") and cfg.plugin:
        import importlib

        if hasattr(cfg, "plugin_dir"):
            module_dir = os.path.dirname(cfg.plugin_dir).split("/")
        else:
            module_dir = os.path.dirname(config_path).split("/")

        module_path = module_dir[0]
        for m in module_dir[1:]:
            module_path = module_path + "." + m
        importlib.import_module(module_path)


def human_mb(n_bytes: int) -> str:
    return f"{n_bytes / (1024 ** 2):.2f} MB"


def count_params(module: torch.nn.Module, trainable_only: bool) -> int:
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())


def load_state_into_model(model: torch.nn.Module, checkpoint_path: str) -> None:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"Loaded state_dict: {len(missing)} missing, {len(unexpected)} unexpected keys.")


def get_flops_if_possible(
    model: torch.nn.Module,
    modality: str,
    shape: List[int],
) -> Optional[Tuple[str, str]]:
    try:
        from mmcv.cnn import get_model_complexity_info
    except ImportError as e:
        print(f"[FLOPs] get_model_complexity_info not available: {e}")
        return None

    if not hasattr(model, "forward_dummy"):
        print("[FLOPs] model has no forward_dummy; skipping FLOPs.")
        return None

    if modality == "point":
        if len(shape) != 2:
            raise ValueError("For --flops-modality point, --flops-shape must be [N, C] (2 ints).")
        input_shape = tuple(shape)
    elif modality == "image":
        # get_flops.py convention:
        #  - len(shape)==1: input_shape=(3, S, S)
        #  - len(shape)==2: input_shape=(3, H, W)
        if len(shape) == 1:
            input_shape = (3, shape[0], shape[0])
        elif len(shape) == 2:
            input_shape = (3,) + tuple(shape)
        else:
            raise ValueError("For --flops-modality image, --flops-shape must be [H, W] (2 ints) or [S] (1 int).")
    elif modality == "multi":
        raise NotImplementedError("FLOPs counter not supported for multi-modality in this repo.")
    else:
        raise ValueError(f"Unknown modality: {modality}")

    # MMDet3D FLOPs scripts override forward with forward_dummy.
    model.eval()
    model.forward = model.forward_dummy  # type: ignore[assignment]

    # get_model_complexity_info handles strings like "123.4 GFLOPs"
    flops, params = get_model_complexity_info(model, input_shape)
    # flops/params are strings; return them
    return str(flops), str(params)


@torch.no_grad()
def run_forward_once(model: torch.nn.Module, data: Dict[str, Any]) -> None:
    # DETR3D forward signature (MMDet3D style):
    # model(return_loss=False, rescale=True, **data)
    model(return_loss=False, rescale=True, **data)


def main() -> None:
    args = parse_args()

    cfg = Config.fromfile(args.config)
    maybe_import_plugin(cfg, args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.test.test_mode = True

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")

    # Build model + load checkpoint
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    model.eval()
    model.to(device)
    load_state_into_model(model, args.checkpoint)

    # Checkpoint size on disk
    if os.path.isfile(args.checkpoint):
        ckpt_size_bytes = os.path.getsize(args.checkpoint)
        print(f"\nCheckpoint file: {args.checkpoint}")
        print(f"Model size on disk: {human_mb(ckpt_size_bytes)}")
    else:
        print(f"\nCheckpoint file not found: {args.checkpoint}")

    # Params
    total_trainable = count_params(model, trainable_only=True)
    total_all = count_params(model, trainable_only=False)
    print("\n===== Parameters =====")
    print(f"Trainable params: {total_trainable:,d} ({total_trainable / 1e6:.2f} M)")
    print(f"All params      : {total_all:,d} ({total_all / 1e6:.2f} M)")

    # FLOPs
    print("\n===== FLOPs (optional) =====")
    flops_res = get_flops_if_possible(model, args.flops_modality, args.flops_shape)
    if flops_res is None:
        print("FLOPs: N/A")
    else:
        flops, params = flops_res
        print(f"FLOPs : {flops}")
        print(f"Params: {params}")

    # Optional fuse conv+bn
    if args.fuse_conv_bn:
        from tools.misc.fuse_conv_bn import fuse_module

        model = fuse_module(model)
        model.to(device)
        model.eval()

    # Build test dataloader (used for latency)
    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=args.workers_per_gpu,
        dist=False,
        shuffle=False,
    )

    print("\n===== Latency + Peak GPU Memory =====")
    it = iter(data_loader)

    # Warmup
    for _ in range(args.warmup):
        data = to_device_recursive(next(it), device)
        normalize_img_for_detr3d_infer(data)
        normalize_img_metas_for_detr3d_infer(data)
        torch.cuda.synchronize(device=device) if device.type == "cuda" else None
        run_forward_once(model, data)
        torch.cuda.synchronize(device=device) if device.type == "cuda" else None

    # -------- Pure GPU inference latency (forward only) --------
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device=device)
    pure_times: List[float] = []

    it = iter(data_loader)
    for i in range(args.samples):
        data = to_device_recursive(next(it), device)
        normalize_img_for_detr3d_infer(data)
        normalize_img_metas_for_detr3d_infer(data)

        if device.type == "cuda":
            torch.cuda.synchronize(device=device)
        start = time.perf_counter()
        run_forward_once(model, data)
        if device.type == "cuda":
            torch.cuda.synchronize(device=device)
        pure_times.append(time.perf_counter() - start)

        if (i + 1) % args.log_interval == 0:
            avg_ms = (sum(pure_times) / len(pure_times)) * 1000
            print(f"[pure] {i + 1}/{args.samples}: avg={avg_ms:.2f} ms/image")

    pure_avg_ms = (sum(pure_times) / len(pure_times)) * 1000
    pure_peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(device=device)) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    # -------- End-to-end latency (data fetch + forward) --------
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device=device)
    e2e_times: List[float] = []

    it = iter(data_loader)
    for i in range(args.samples):
        if device.type == "cuda":
            torch.cuda.synchronize(device=device)
        start = time.perf_counter()

        data = to_device_recursive(next(it), device)
        normalize_img_for_detr3d_infer(data)
        normalize_img_metas_for_detr3d_infer(data)

        run_forward_once(model, data)
        if device.type == "cuda":
            torch.cuda.synchronize(device=device)
        e2e_times.append(time.perf_counter() - start)

        if (i + 1) % args.log_interval == 0:
            avg_ms = (sum(e2e_times) / len(e2e_times)) * 1000
            print(f"[e2e]  {i + 1}/{args.samples}: avg={avg_ms:.2f} ms/image")

    e2e_avg_ms = (sum(e2e_times) / len(e2e_times)) * 1000
    e2e_peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(device=device)) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    # Summary
    print("\n===== Final Summary =====")
    print(f"Model size (ckpt): {human_mb(ckpt_size_bytes) if os.path.isfile(args.checkpoint) else 'N/A'}")
    print(f"Total parameters   : {total_trainable:,d} trainable ({total_trainable / 1e6:.2f} M)")
    if flops_res is None:
        print("FLOPs              : N/A")
    else:
        flops, params = flops_res
        print(f"FLOPs              : {flops}")
        print(f"FLOPs Params label: {params}")
    print(f"End-to-end latency: {e2e_avg_ms:.2f} ms / image")
    print(f"Pure GPU latency   : {pure_avg_ms:.2f} ms / image")
    print(f"Peak GPU memory (e2e): {e2e_peak_mem_mb:.1f} MB")
    print(f"Peak GPU memory (pure): {pure_peak_mem_mb:.1f} MB")


if __name__ == "__main__":
    main()

