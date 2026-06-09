#!/usr/bin/env python

import argparse
import os
import time
import math
import warnings
from collections import defaultdict
from typing import Tuple, List, Any, Dict, Optional

import mmcv
import torch
import torch.nn as nn
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel, scatter
from mmcv.runner import get_dist_info, load_checkpoint, wrap_fp16_model
from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset, PIPELINES
from mmdet3d.models import build_model
from mmdet.apis import multi_gpu_test, set_random_seed
from mmdet.datasets import replace_ImageToTensor
from mmdet3d.utils import recursive_eval
from torchpack import distributed as dist
from torchpack.utils.config import configs

# --- 1. SelectCameraViews Pipeline Transform ---

@PIPELINES.register_module()
class SelectCameraViews:
    """Keep only selected camera views for inference-time input pruning."""
    CANONICAL_ORDER = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT"]
    META_CAMERA_LIST_KEYS = ["image_paths", "filename", "img", "lidar2camera", "lidar2image", "camera2ego", "camera_intrinsics", "camera2lidar", "img_aug_matrix"]

    def __init__(self, camera_indices: Optional[List[int]] = None, camera_names: Optional[List[str]] = None) -> None:
        if (camera_indices is None) == (camera_names is None):
            raise ValueError("Provide exactly one of camera_indices or camera_names.")
        self.camera_indices = camera_indices
        self.camera_names = camera_names

    def __call__(self, results: Dict[str, Any]) -> Dict[str, Any]:
        n_views = len(results["image_paths"]) if "image_paths" in results else 6
        if self.camera_indices is not None:
            keep_idx = [i for i in self.camera_indices if 0 <= i < n_views]
        else:
            keep_idx = []
            selected_upper = {name.upper() for name in self.camera_names}
            for i, p in enumerate(results.get("image_paths", [])):
                if any(name in str(p).upper() for name in selected_upper):
                    keep_idx.append(i)
        
        for key in self.META_CAMERA_LIST_KEYS:
            if key in results and isinstance(results[key], list):
                results[key] = [results[key][i] for i in keep_idx if i < len(results[key])]
        return results

# --- 2. Required Classes for Pruned Models ---

class NeckWithAdapter(nn.Module):
    def __init__(self, neck: nn.Module, pruned_out_channels: int, expected_channels: int = 256):
        super().__init__()
        self.neck = neck
        self.adapter = nn.Conv2d(pruned_out_channels, expected_channels, 1) if pruned_out_channels != expected_channels else None
    def forward(self, x):
        out = self.neck(x)
        if not isinstance(out, (list, tuple)): out = [out]
        if self.adapter is not None: out = [self.adapter(t) for t in out]
        return tuple(out)

# --- 3. Profiler Logic ---

class ModuleProfiler:
    def __init__(self):
        self.lat_ms = defaultdict(list); self.alloc_diff_mb = defaultdict(list)
        self.peak_diff_mb = defaultdict(list); self.module_param_counts = {}
        self.start_times = {}; self.start_alloc = {}; self.start_peak = {}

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
            self.lat_ms[name].append(lat); self.alloc_diff_mb[name].append(alloc); self.peak_diff_mb[name].append(peak)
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
            print(f"[perf] {name:24s} | lat={l:8.3f} ms | params={p_count:7.2f} M | alloc_diff={a:7.2f} MB | peak_diff={p_mem:7.2f} MB | {(100*l/total_lat):5.1f}%")
        print(f"[perf] {'SUM':24s} | lat={total_lat:8.3f} ms")

# --- 4. Configuration Patching ---

def _inject_camera_selector(cfg, camera_indices, camera_names):
    if camera_indices is None and camera_names is None: return
    selector = dict(type="SelectCameraViews", camera_indices=camera_indices, camera_names=camera_names)
    def _patch(pipeline):
        if pipeline is None: return pipeline
        new_pipeline = []
        for step in pipeline:
            new_pipeline.append(step)
            if step.get("type") == "LoadMultiViewImageFromFiles": new_pipeline.append(selector)
        return new_pipeline
    cfg.data.test.pipeline = _patch(cfg.data.test.pipeline)

def _apply_image_size_override(cfg, image_size):
    if not image_size: return
    h, w = image_size
    cfg.image_size = [h, w]
    def _patch(pipeline):
        for step in pipeline:
            if step.get("type") == "ImageAug3D": step["final_dim"] = [h, w]
    _patch(cfg.data.test.pipeline)
    vt = cfg.model.get("encoders", {}).get("camera", {}).get("vtransform", {})
    if vt:
        vt["image_size"] = [h, w]
        if "feature_size" in vt: vt["feature_size"] = [math.ceil(h / 8), math.ceil(w / 8)]

# --- 5. Main Execution ---

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config"); parser.add_argument("checkpoint_path")
    parser.add_argument("--checkpoint", dest="ft_ckpt", help="Secondary FT state dict")
    parser.add_argument("--eval", nargs="+"); parser.add_argument("--measure-perf", action="store_true")
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("H", "W"))
    parser.add_argument("--camera-indices", type=int, nargs="+")
    parser.add_argument("--camera-names", type=str, nargs="+")
    parser.add_argument("--cfg-options", nargs="+", action=DictAction); parser.add_argument("--out")
    parser.add_argument("--local_rank", type=int, default=0)
    args = parser.parse_args()

    dist.init(); torch.cuda.set_device(dist.local_rank())
    configs.load(args.config, recursive=True)
    cfg = Config(recursive_eval(configs), filename=args.config)
    if args.cfg_options: cfg.merge_from_dict(args.cfg_options)

    # Apply Input Pruning Overrides
    _apply_image_size_override(cfg, args.image_size)
    _inject_camera_selector(cfg, args.camera_indices, args.camera_names)

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=cfg.data.workers_per_gpu, dist=True, shuffle=False)

    # Load Model
    ckpt_data = torch.load(args.checkpoint_path, map_location="cpu")
    if isinstance(ckpt_data, dict) and "model" in ckpt_data:
        model = ckpt_data["model"]; meta = ckpt_data.get("meta", {})
    else:
        model = build_model(cfg.model)
        meta = load_checkpoint(model, args.checkpoint_path, map_location="cpu").get("meta", {})
    if args.ft_ckpt: load_checkpoint(model, args.ft_ckpt, map_location="cpu")

    if cfg.get("fp16"): wrap_fp16_model(model)
    model.CLASSES = meta.get("CLASSES", dataset.CLASSES)

    rank, _ = get_dist_info()
    if rank == 0 and args.measure_perf:
        device = torch.cuda.current_device(); model.eval().to(device)
        data = scatter(next(iter(data_loader)), [device])[0]
        with torch.no_grad():
            for _ in range(10): _ = model(return_loss=False, rescale=True, **data)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(device)
        
        prof = ModuleProfiler()
        paths = ["encoders.camera.backbone", "encoders.camera.neck", "encoders.camera.vtransform", "encoders.lidar.voxelize", "encoders.lidar.backbone", "fuser", "decoder.backbone", "decoder.neck", "heads.object"]
        handles = []
        for p in paths:
            curr = model
            for part in p.split('.'): curr = getattr(curr, part, None)
            if isinstance(curr, nn.Module):
                handles.append(curr.register_forward_pre_hook(prof.pre_hook(p)))
                handles.append(curr.register_forward_hook(prof.post_hook(p)))

        start_evt = torch.cuda.Event(enable_timing=True); end_evt = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter(); start_evt.record()
        with torch.no_grad():
            for _ in range(30): _ = model(return_loss=False, rescale=True, **data)
        end_evt.record(); torch.cuda.synchronize(); t1 = time.perf_counter()

        print(f"\n[perf] ===== Overall performance =====")
        print(f"[perf] End-to-end latency: {((t1-t0)*1000/30):.2f} ms")
        print(f"[perf] Pure GPU latency: {(start_evt.elapsed_time(end_evt)/30):.2f} ms")
        print(f"[perf] Peak GPU memory: {(torch.cuda.max_memory_allocated()/1024**2):.1f} MB")
        print(f"[perf] Total Params: {(sum(p.numel() for p in model.parameters())/1e6):.2f} M")
        prof.report()
        for h in handles: h.remove()

    model = MMDistributedDataParallel(model.cuda(), device_ids=[torch.cuda.current_device()], broadcast_buffers=False)
    outputs = multi_gpu_test(model, data_loader)
    if rank == 0 and args.eval:
        eval_kwargs = cfg.get("evaluation", {}).copy()
        for k in ["interval", "tmpdir", "start", "gpu_collect", "save_best", "rule"]: eval_kwargs.pop(k, None)
        print(dataset.evaluate(outputs, metric=args.eval, **eval_kwargs))

if __name__ == "__main__":
    main()