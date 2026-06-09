#!/usr/bin/env python
"""Evaluate BEVFusion with inference-time input pruning (camera subset + lower resolution).

This script mirrors ``eval_input_pruning.py`` but also supports **structured-pruned** full-model
``.pt`` checkpoints (requires ``NeckWithAdapter`` in this module's globals for ``torch.load``).

**Default (no flag):** Same checkpoint loading as ``eval_input_pruning.py`` — shape filtering when
loading state dicts so mismatches from ``--image-size`` are skipped.

**Structured pruned:** Pass ``--structured-pruned`` when the first argument is a full pruned
``.pt`` (or a ``.pth`` state_dict for the pruned architecture). Loading matches
``structured/eval_pruned_structured.py``: ``strict=False`` without dropping keys by shape (needed
for full weights). Optional ``--checkpoint`` loads a fine-tuned ``.pth`` on top.

Examples — normal unpruned / same as ``eval_input_pruning.py``:

    python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \\
      configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \\
      pretrained/bevfusion-det.pth \\
      --eval bbox \\
      --image-size 192 528 \\
      --camera-indices 0 1 5 \\
      --measure-perf

Examples — structured pruned full ``.pt`` (+ optional fine-tune ``.pth``):

    python tools/compression/pruning/input_pruning/eval_input_pruning_structured.py \\
      configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \\
      pretrained/tp_cam_50pct_full_model.pt \\
      --structured-pruned \\
      --checkpoint runs/run-xxxx/best_object_map_epoch_4.pth \\
      --eval bbox \\
      --image-size 192 528 \\
      --camera-indices 0 1 5
"""

import argparse
import math
import os
import time
import warnings
from collections import defaultdict
from typing import Optional, Tuple

import mmcv
import torch
import torch.nn as nn
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel, scatter
from mmcv.runner import get_dist_info
from mmdet.apis import multi_gpu_test, set_random_seed
from mmdet.datasets import replace_ImageToTensor
from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import recursive_eval
from torchpack import distributed as dist
from torchpack.utils.config import configs

# Register custom pipeline transform.
from tools.compression.pruning.input_pruning import camera_view_selector  # noqa: F401


class NeckWithAdapter(nn.Module):
    """Must stay in this module's globals so ``torch.load`` can unpickle structured-pruning ``.pt`` files.

    Matches ``tools/compression/pruning/structured/prune_structured_camera_and_neck*.py``.
    """

    def __init__(self, neck: nn.Module, pruned_out_channels: int, expected_channels: int = 256):
        super().__init__()
        self.neck = neck
        self.adapter = (
            nn.Conv2d(pruned_out_channels, expected_channels, 1)
            if pruned_out_channels != expected_channels
            else None
        )

    def forward(self, x):
        out = self.neck(x)
        if not isinstance(out, (list, tuple)):
            out = [out]
        if self.adapter is not None:
            out = [self.adapter(t) for t in out]
        return tuple(out)


class ModuleProfiler:
    """Forward hooks for per-module latency / memory / parameter counts (same style as ``tools/test_t1.py``)."""

    def __init__(self):
        self.lat_ms = defaultdict(list)
        self.alloc_diff_mb = defaultdict(list)
        self.peak_diff_mb = defaultdict(list)
        self.module_param_counts = {}
        self.start_times = {}
        self.start_alloc = {}
        self.start_peak = {}

    def pre_hook(self, name):
        def fn(module, inputs):
            if name not in self.module_param_counts:
                self.module_param_counts[name] = sum(p.numel() for p in module.parameters())
            torch.cuda.synchronize()
            self.start_times[name] = time.perf_counter()
            self.start_alloc[name] = torch.cuda.memory_allocated() / (1024**2)
            self.start_peak[name] = torch.cuda.max_memory_allocated() / (1024**2)

        return fn

    def post_hook(self, name):
        def fn(module, inputs, outputs):
            torch.cuda.synchronize()
            lat = (time.perf_counter() - self.start_times[name]) * 1000.0
            alloc = (torch.cuda.memory_allocated() / (1024**2)) - self.start_alloc[name]
            peak = (torch.cuda.max_memory_allocated() / (1024**2)) - self.start_peak[name]
            self.lat_ms[name].append(lat)
            self.alloc_diff_mb[name].append(alloc)
            self.peak_diff_mb[name].append(peak)

        return fn

    def report(self):
        print("\n[perf] ===== Per-module Latency / Memory / Parameter Count =====")
        rows = []
        total_lat = 0.0
        for name in self.lat_ms:
            avg_lat = sum(self.lat_ms[name]) / len(self.lat_ms[name])
            avg_alloc = sum(self.alloc_diff_mb[name]) / len(self.alloc_diff_mb[name])
            avg_peak = sum(self.peak_diff_mb[name]) / len(self.peak_diff_mb[name])
            params_m = self.module_param_counts.get(name, 0) / 1e6
            rows.append((name, avg_lat, avg_alloc, avg_peak, params_m))
            total_lat += avg_lat
        rows.sort(key=lambda x: x[1], reverse=True)
        for name, l, a, p_mem, p_count in rows:
            pct = (100 * l / total_lat) if total_lat > 0 else 0.0
            print(
                f"[perf] {name:24s} | "
                f"lat={l:8.3f} ms | "
                f"params={p_count:7.2f} M | "
                f"alloc_diff={a:7.2f} MB | "
                f"peak_diff={p_mem:7.2f} MB | "
                f"{pct:5.1f}%"
            )
        print(f"[perf] {'SUM':24s} | lat={total_lat:8.3f} ms")


def register_profiling(model: nn.Module):
    """Attach hooks to major submodules when they exist (camera-only configs skip missing paths)."""
    profiler = ModuleProfiler()
    paths = [
        "encoders.camera.backbone",
        "encoders.camera.neck",
        "encoders.camera.vtransform",
        "encoders.lidar.voxelize",
        "encoders.lidar.backbone",
        "fuser",
        "decoder.backbone",
        "decoder.neck",
        "heads.object",
    ]
    handles = []
    for p in paths:
        parts = p.split(".")
        curr = model
        for part in parts:
            curr = getattr(curr, part, None)
            if curr is None:
                break
        if isinstance(curr, nn.Module):
            handles.append(curr.register_forward_pre_hook(profiler.pre_hook(p)))
            handles.append(curr.register_forward_hook(profiler.post_hook(p)))
    return profiler, handles


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate BEVFusion with input pruning (camera subset + lower resolution).",
    )
    parser.add_argument("config", help="config file path")
    parser.add_argument("checkpoint_or_model", help=".pth state_dict checkpoint or .pt full model")
    parser.add_argument("--checkpoint", help="Optional fine-tuned .pth to load on top")
    parser.add_argument(
        "--structured-pruned",
        action="store_true",
        help=(
            "Load like eval_pruned_structured: full pruned .pt or pruned-architecture .pth "
            "with strict=False and no shape-based key dropping (NeckWithAdapter unpickling). "
            "Default: same as eval_input_pruning.py (shape-filtered loads)."
        ),
    )
    parser.add_argument("--out", help="output result file in pickle format")
    parser.add_argument("--fuse-conv-bn", action="store_true")
    parser.add_argument("--format-only", action="store_true")
    parser.add_argument("--eval", type=str, nargs="+", help='evaluation metrics, e.g., "bbox"')
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--show-dir", help="directory where results will be saved")
    parser.add_argument("--gpu-collect", action="store_true")
    parser.add_argument("--tmpdir", help="tmp directory for distributed result collection")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--cfg-options", nargs="+", action=DictAction, help="extra cfg override")
    parser.add_argument("--options", nargs="+", action=DictAction, help="deprecated; use --eval-options")
    parser.add_argument("--eval-options", nargs="+", action=DictAction, help="dataset.evaluate kwargs")
    parser.add_argument("--launcher", choices=["none", "pytorch", "slurm", "mpi"], default="none")
    parser.add_argument("--measure-perf", action="store_true", help="one-batch latency/memory")
    parser.add_argument("--measure-flops", action="store_true", help="optional fvcore FLOPs")
    parser.add_argument("--local_rank", type=int, default=0)

    # Input-pruning controls.
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        metavar=("H", "W"),
        help="Override final image_size used by ImageAug3D, e.g. --image-size 192 528",
    )
    parser.add_argument(
        "--camera-indices",
        type=int,
        nargs="+",
        help="Keep only these camera indices (0-based), e.g. 0 1 5",
    )
    parser.add_argument(
        "--camera-names",
        type=str,
        nargs="+",
        help=(
            "Keep only these camera names, e.g. CAM_FRONT CAM_FRONT_RIGHT CAM_FRONT_LEFT. "
            "Use either --camera-indices or --camera-names, not both."
        ),
    )

    args = parser.parse_args()
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)
    if args.options and args.eval_options:
        raise ValueError("--options and --eval-options cannot be both specified")
    if args.options:
        warnings.warn("--options is deprecated in favor of --eval-options")
        args.eval_options = args.options
    if args.camera_indices is not None and args.camera_names is not None:
        raise ValueError("Use either --camera-indices or --camera-names, not both.")
    return args


def _is_state_dict_checkpoint(ckpt) -> bool:
    if not isinstance(ckpt, dict):
        return False
    if "state_dict" in ckpt:
        return True
    if len(ckpt) == 0:
        return False
    return all(isinstance(v, torch.Tensor) for v in ckpt.values())


def _filter_incompatible_state_dict(model: nn.Module, state_dict: dict):
    """Drop keys whose tensor shape does not match current model."""
    model_sd = model.state_dict()
    filtered = {}
    skipped = []
    for k, v in state_dict.items():
        if k in model_sd and isinstance(v, torch.Tensor) and isinstance(model_sd[k], torch.Tensor):
            if tuple(v.shape) != tuple(model_sd[k].shape):
                skipped.append((k, tuple(v.shape), tuple(model_sd[k].shape)))
                continue
        filtered[k] = v
    return filtered, skipped


def _load_model_and_meta(path: str, cfg=None, structured_pruned: bool = False) -> Tuple[nn.Module, dict]:
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "model" in ckpt:
        model = ckpt["model"]
        meta = ckpt.get("meta", {})
        if not isinstance(model, nn.Module):
            raise TypeError(f"Expected nn.Module in {path} under 'model', got {type(model)}")
        return model, meta
    if isinstance(ckpt, nn.Module):
        return ckpt, {}
    if _is_state_dict_checkpoint(ckpt):
        if cfg is None:
            raise ValueError("State_dict checkpoint requires config to build model first.")
        model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
        state_dict = ckpt.get("state_dict", ckpt)
        tag = "[eval_input_pruning_structured]" if structured_pruned else "[eval_input_pruning]"

        if structured_pruned:
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            if missing or unexpected:
                print(
                    f"{tag} load_state_dict(strict=False): "
                    f"{len(missing)} missing, {len(unexpected)} unexpected keys."
                )
        else:
            state_dict, skipped = _filter_incompatible_state_dict(model, state_dict)
            if skipped:
                print(
                    f"{tag} skipped incompatible params:\n  "
                    + "\n  ".join([f"{k}: ckpt{src} != model{dst}" for k, src, dst in skipped[:10]])
                )
                if len(skipped) > 10:
                    print(f"{tag} ... and {len(skipped) - 10} more")
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            if missing or unexpected:
                print(
                    f"{tag} load_state_dict(strict=False): "
                    f"{len(missing)} missing, {len(unexpected)} unexpected keys."
                )
        meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
        return model, meta
    raise TypeError(f"Unrecognized checkpoint format: {path}")


def _load_finetuned_state_dict(
    model: nn.Module, ckpt_path: str, meta: dict, structured_pruned: bool = False
) -> dict:
    ft = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ft, dict) and "state_dict" in ft:
        state_dict = ft["state_dict"]
        meta_ft = ft.get("meta", {})
    elif isinstance(ft, dict):
        state_dict = {k: v for k, v in ft.items() if isinstance(v, torch.Tensor)}
        meta_ft = ft.get("meta", {})
    else:
        raise TypeError(f"Expected dict checkpoint, got {type(ft)}")
    tag = "[eval_input_pruning_structured]" if structured_pruned else "[eval_input_pruning]"

    if structured_pruned:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print(
                f"{tag} load_state_dict(strict=False): "
                f"{len(missing)} missing, {len(unexpected)} unexpected keys."
            )
    else:
        state_dict, skipped = _filter_incompatible_state_dict(model, state_dict)
        if skipped:
            print(
                f"{tag} skipped incompatible fine-tuned params:\n  "
                + "\n  ".join([f"{k}: ckpt{src} != model{dst}" for k, src, dst in skipped[:10]])
            )
            if len(skipped) > 10:
                print(f"{tag} ... and {len(skipped) - 10} more")
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print(
                f"{tag} load_state_dict(strict=False): "
                f"{len(missing)} missing, {len(unexpected)} unexpected keys."
            )
    return {**meta, **meta_ft}


def _sync_vtransform_from_image_size(
    model: nn.Module, h: int, w: int
) -> Optional[Tuple[Tuple[int, ...], Tuple[int, ...], int, int]]:
    """Align camera vtransform on a loaded full model with eval-time image_size (structured .pt).

    Updating only ``image_size`` / ``feature_size`` is not enough: the ``frustum`` buffer is fixed at
    training resolution in the checkpoint. It must be recomputed with ``create_frustum()`` so its
    spatial dims match ``feature_size`` and match the backbone feature map in ``bev_pool``.
    """
    enc = getattr(model, "encoders", None)
    if enc is None:
        return None
    cam = enc["camera"] if isinstance(enc, nn.ModuleDict) else getattr(enc, "camera", None)
    if cam is None:
        return None
    vt = cam["vtransform"] if isinstance(cam, nn.ModuleDict) else getattr(cam, "vtransform", None)
    if vt is None or not hasattr(vt, "image_size"):
        return None
    fh = max(1, math.ceil(int(h) / 8.0))
    fw = max(1, math.ceil(int(w) / 8.0))
    vt.image_size = [int(h), int(w)]
    if hasattr(vt, "feature_size"):
        vt.feature_size = [fh, fw]
    if not hasattr(vt, "create_frustum") or getattr(vt, "frustum", None) is None:
        return None
    old_shape = tuple(vt.frustum.shape)
    vt.frustum = vt.create_frustum()
    if hasattr(vt, "D"):
        vt.D = int(vt.frustum.shape[0])
    new_shape = tuple(vt.frustum.shape)
    return (old_shape, new_shape, fh, fw)


def _inject_camera_selector(cfg, camera_indices, camera_names):
    if camera_indices is None and camera_names is None:
        return
    selector_cfg = (
        dict(type="SelectCameraViews", camera_indices=camera_indices)
        if camera_indices is not None
        else dict(type="SelectCameraViews", camera_names=camera_names)
    )

    def _inject_into_pipeline(pipeline):
        if pipeline is None:
            return pipeline
        inserted = False
        out = []
        for step in pipeline:
            out.append(step)
            if step.get("type") == "LoadMultiViewImageFromFiles":
                out.append(selector_cfg)
                inserted = True
        if not inserted:
            out.insert(0, selector_cfg)
        return out

    if isinstance(cfg.data.test, dict):
        cfg.data.test.pipeline = _inject_into_pipeline(cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.pipeline = _inject_into_pipeline(ds_cfg.pipeline)

    if "evaluation" in cfg and "pipeline" in cfg.evaluation:
        cfg.evaluation.pipeline = _inject_into_pipeline(cfg.evaluation.pipeline)


def _apply_image_size_override(cfg, image_size):
    if image_size is None:
        return
    h, w = image_size
    cfg.image_size = [int(h), int(w)]
    # Deterministic eval resize: set lower=upper.
    if "augment2d" in cfg and "resize" in cfg.augment2d and len(cfg.augment2d.resize) > 1:
        resize_eval = cfg.augment2d.resize[1]
        if isinstance(resize_eval, (list, tuple)) and len(resize_eval) == 2:
            mean_resize = float(sum(resize_eval) / 2.0)
            cfg.augment2d.resize[1] = [mean_resize, mean_resize]

    # Force-update ImageAug3D final_dim in test/eval pipelines.
    def _patch_pipeline_final_dim(pipeline):
        if pipeline is None:
            return
        for step in pipeline:
            if isinstance(step, dict) and step.get("type") == "ImageAug3D":
                step["final_dim"] = [int(h), int(w)]

    if isinstance(cfg.data.test, dict):
        _patch_pipeline_final_dim(cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            _patch_pipeline_final_dim(ds_cfg.pipeline)
    if "evaluation" in cfg and "pipeline" in cfg.evaluation:
        _patch_pipeline_final_dim(cfg.evaluation.pipeline)

    # Force-update camera vtransform geometry assumptions in built model config.
    cam_cfg = cfg.model.get("encoders", {}).get("camera", {})
    vt_cfg = cam_cfg.get("vtransform", None)
    if isinstance(vt_cfg, dict):
        vt_cfg["image_size"] = [int(h), int(w)]
        # Most BEVFusion camera backbones are stride-8 at vtransform input.
        if "feature_size" in vt_cfg:
            # Use ceil-div to match actual conv feature map shape for small inputs.
            vt_cfg["feature_size"] = [max(1, math.ceil(int(h) / 8.0)), max(1, math.ceil(int(w) / 8.0))]


NUSCENES_FULL_CAMERAS = 6


def _expected_num_views_from_args(args) -> int:
    if args.camera_indices is not None:
        return len(args.camera_indices)
    if args.camera_names is not None:
        return len(args.camera_names)
    return NUSCENES_FULL_CAMERAS


def _dc_data(obj):
    return obj.data if hasattr(obj, "data") else obj


def _num_views_from_img_tensor(t: torch.Tensor) -> int:
    if not isinstance(t, torch.Tensor):
        return 0
    # Single sample after DefaultFormatBundle3D: [N, C, H, W]
    if t.dim() == 4:
        return int(t.shape[0])
    # Batched: [B, N, C, H, W]
    if t.dim() == 5:
        return int(t.shape[1])
    return 0


def _meta_list_len(metas: dict, key: str):
    if not isinstance(metas, dict) or key not in metas:
        return None
    v = metas[key]
    return len(v) if isinstance(v, (list, tuple)) else None


def log_input_pruning_camera_image_counts(dataset, data_loader, args, rank: int) -> None:
    """Print how many camera images / views each sample uses (sanity check)."""
    if rank != 0:
        return
    full = NUSCENES_FULL_CAMERAS
    configured = _expected_num_views_from_args(args)
    num_samples = len(dataset)
    total_images_full = num_samples * full
    total_images_target = num_samples * configured

    try:
        sample = dataset[0]
    except Exception as exc:
        print(
            "[input-pruning] Could not read dataset[0] to verify camera/image counts: "
            f"{exc}"
        )
        sample = None

    n_views = 0
    img_shape = None
    n_fn = n_l2i = n_ci = None
    if sample is not None and "img" in sample:
        t = _dc_data(sample["img"])
        n_views = _num_views_from_img_tensor(t)
        img_shape = tuple(t.shape) if isinstance(t, torch.Tensor) else None
        metas = _dc_data(sample.get("metas"))
        if isinstance(metas, dict):
            n_fn = _meta_list_len(metas, "filename")
            n_l2i = _meta_list_len(metas, "lidar2image")
            n_ci = _meta_list_len(metas, "camera_intrinsics")

    print(
        "[input-pruning] Camera / image count "
        f"(nuScenes full = {full} views; this run CLI target = {configured}):"
    )
    print(
        "[input-pruning] Total images over eval split: "
        f"used={total_images_target} / original={total_images_full} "
        f"(samples={num_samples}, used_views_per_sample={configured}, original_views_per_sample={full})"
    )
    if sample is None:
        return
    print(
        "  [dataset[0]] stacked `img`: "
        f"{n_views} views, shape {img_shape} "
        "(single-sample layout [N,C,H,W])"
    )
    print(
        f"  [dataset[0]] metas list lengths: "
        f"filename={n_fn}, lidar2image={n_l2i}, camera_intrinsics={n_ci}"
    )

    issues = []
    if n_fn is not None and n_fn != n_views:
        issues.append(f"len(filename)={n_fn} != img_views={n_views}")
    if n_l2i is not None and n_l2i != n_views:
        issues.append(f"len(lidar2image)={n_l2i} != img_views={n_views}")
    if n_ci is not None and n_ci != n_views:
        issues.append(f"len(camera_intrinsics)={n_ci} != img_views={n_views}")
    if configured != n_views:
        issues.append(f"CLI target {configured} views != pipeline img_views={n_views}")

    try:
        batch = next(iter(data_loader))
    except Exception as exc:
        print(f"[input-pruning] Could not read first batch for view count: {exc}")
        batch = None

    if batch is not None and "img" in batch:
        bt = _dc_data(batch["img"])
        b_views = _num_views_from_img_tensor(bt)
        bshape = tuple(bt.shape) if isinstance(bt, torch.Tensor) else None
        print(
            f"  [first batch] `img` shape {bshape} → {b_views} views per sample "
            "(expect [B,N,C,H,W])"
        )
        if b_views != n_views:
            issues.append(
                f"first batch views per sample={b_views} != dataset[0] views={n_views}"
            )

    if issues:
        print("[input-pruning] WARNING — mismatch (check SelectCameraViews / pipeline):")
        for msg in issues:
            print(f"  - {msg}")
    else:
        print("[input-pruning] View counts look consistent.")


def measure_performance(
    model: nn.Module,
    data_loader,
    measure_flops: bool = False,
    warmup_iters: int = 10,
    timed_iters: int = 30,
):
    """Performance stats in the same style as ``tools/test_t1.py`` (before inference summary)."""
    if not torch.cuda.is_available():
        print("[perf] CUDA not available; skipping latency/memory/FLOPs measurement.")
        return

    device = torch.cuda.current_device()
    model = model.eval().to(device)

    try:
        data = next(iter(data_loader))
    except StopIteration:
        print("[perf] Empty dataloader; skipping measurement.")
        return

    data_gpu = scatter(data, [device])[0]

    # Warm-up (same pattern as test_t1)
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = model(return_loss=False, rescale=True, **data_gpu)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    prof, handles = register_profiling(model)

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    t0 = time.perf_counter()
    start_event.record()
    with torch.no_grad():
        for _ in range(timed_iters):
            _ = model(return_loss=False, rescale=True, **data_gpu)
    end_event.record()
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    gpu_ms = start_event.elapsed_time(end_event) / timed_iters
    e2e_ms = ((t1 - t0) * 1000.0) / timed_iters
    max_mem = torch.cuda.max_memory_allocated(device) / (1024.0**2)
    res_mem = torch.cuda.memory_reserved(device) / (1024.0**2)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6

    print("\n[perf] ===== Overall performance =====")
    print(f"[perf] End-to-end latency (avg over {timed_iters} iters): {e2e_ms:.2f} ms")
    print(f"[perf] Pure GPU latency   (avg over {timed_iters} iters): {gpu_ms:.2f} ms")
    print(f"[perf] Peak GPU memory: {max_mem:.1f} MB")
    print(f"[perf] Reserved GPU memory: {res_mem:.1f} MB")
    print(f"[perf] Total Model Parameters: {total_params:.2f} Million")

    prof.report()
    for h in handles:
        h.remove()

    if measure_flops:
        try:
            from fvcore.nn import FlopCountAnalysis

            class _Wrapper(nn.Module):
                def __init__(self, m):
                    super().__init__()
                    self.m = m

                def forward(self, batch):
                    return self.m(return_loss=False, rescale=True, **batch)

            wrapped = _Wrapper(model)
            flops_analyzer = FlopCountAnalysis(wrapped, (data_gpu,))
            total_flops = flops_analyzer.total()
            gflops = total_flops / 1e9
            print(f"[perf] Approx FLOPs (single batch forward): {gflops:.2f} GFLOPs")
        except Exception as e:
            print(f"[perf] FLOPs estimation skipped (fvcore missing or error: {e})")


def main():
    args = parse_args()
    distributed = args.launcher != "none"
    if distributed:
        dist.init()
    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        if distributed:
            torch.cuda.set_device(dist.local_rank())
        else:
            torch.cuda.set_device(0)

    assert args.out or args.eval or args.format_only or args.show or args.show_dir, (
        "Please specify at least one operation with --out/--eval/--format-only/--show/--show-dir."
    )
    if args.eval and args.format_only:
        raise ValueError("--eval and --format_only cannot be both specified")
    if args.out is not None and not args.out.endswith((".pkl", ".pickle")):
        raise ValueError("The output file must be .pkl/.pickle")

    configs.load(args.config, recursive=True)
    cfg = Config(recursive_eval(configs), filename=args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    if cfg.get("cudnn_benchmark", False):
        torch.backends.cudnn.benchmark = True

    _apply_image_size_override(cfg, args.image_size)
    _inject_camera_selector(cfg, args.camera_indices, args.camera_names)

    cfg.model.pretrained = None
    cfg.model.train_cfg = None

    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop("samples_per_gpu", 1)
        if samples_per_gpu > 1:
            cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max([ds_cfg.pop("samples_per_gpu", 1) for ds_cfg in cfg.data.test])
        if samples_per_gpu > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=distributed,
        shuffle=False,
    )

    sp = args.structured_pruned
    model, meta = _load_model_and_meta(args.checkpoint_or_model, cfg=cfg, structured_pruned=sp)
    if args.checkpoint is not None:
        meta = _load_finetuned_state_dict(model, args.checkpoint, meta, structured_pruned=sp)

    # Full .pt checkpoints embed frustum at training resolution; --image-size needs a matching frustum.
    frustum_sync = None
    if args.image_size is not None:
        frustum_sync = _sync_vtransform_from_image_size(
            model, int(args.image_size[0]), int(args.image_size[1])
        )

    fp16_cfg = cfg.get("fp16", None)
    if fp16_cfg is not None:
        from mmcv.runner import wrap_fp16_model

        wrap_fp16_model(model)
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)

    if "CLASSES" in meta:
        model.CLASSES = meta["CLASSES"]
    else:
        model.CLASSES = dataset.CLASSES

    rank, _ = get_dist_info()
    if rank == 0:
        mode = "structured-pruned" if sp else "default (shape-filtered)"
        print(f"[eval_input_pruning_structured] checkpoint mode: {mode}")
        if frustum_sync is not None:
            old_s, new_s, sfh, sfw = frustum_sync
            print(
                "[eval_input_pruning_structured] vtransform frustum recomputed for --image-size: "
                f"{old_s} -> {new_s} (feature_size≈[{sfh}, {sfw}] stride-8)"
            )
        if args.image_size is not None:
            print(f"[input-pruning] image_size={tuple(args.image_size)}")
        if args.camera_indices is not None:
            print(f"[input-pruning] camera_indices={args.camera_indices}")
        if args.camera_names is not None:
            print(f"[input-pruning] camera_names={args.camera_names}")
        log_input_pruning_camera_image_counts(dataset, data_loader, args, rank)
        if args.measure_perf:
            measure_performance(model, data_loader, measure_flops=args.measure_flops)

    if args.launcher == "none":
        model = MMDataParallel(model, device_ids=[0])
        outputs = single_gpu_test(model, data_loader)
    else:
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False,
        )
        outputs = multi_gpu_test(model, data_loader, args.tmpdir, args.gpu_collect)

    if rank == 0:
        if args.out:
            print(f"\nwriting results to {args.out}")
            mmcv.dump(outputs, args.out)
        kwargs = {} if args.eval_options is None else args.eval_options
        if args.format_only:
            dataset.format_results(outputs, **kwargs)
        if args.eval:
            eval_kwargs = cfg.get("evaluation", {}).copy()
            for key in ["interval", "tmpdir", "start", "gpu_collect", "save_best", "rule"]:
                eval_kwargs.pop(key, None)
            eval_kwargs.update(dict(metric=args.eval, **kwargs))
            print(dataset.evaluate(outputs, **eval_kwargs))


if __name__ == "__main__":
    main()
