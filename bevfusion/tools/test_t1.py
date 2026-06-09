#!/usr/bin/env python


"""

Have the capability of both running the full model and the pruned model. Shows detailed performance metrics for each module.

torchpack dist-run -np 1 python tools/test_t1_prune.py configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml pretrained/bevfusion-det.pth --eval bbox --measure-perf --cfg-options data.test.dataset_root=data/nuscenes_mini data.test.ann_file=data/nuscenes_mini/nuscenes_infos_val.pkl

torchpack dist-run -np 1 python tools/test_t1_prune.py configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml pretrained/Pruned/fusion/tp_cam_only_50pct_full_model.pt --checkpoint runs/Cam_50_5epo_1e5lr/sd.pth --eval bbox --measure-perf --cfg-options data.test.dataset_root=data/nuscenes_mini data.test.ann_file=data/nuscenes_mini/nuscenes_infos_val.pkl
"""

import argparse
import os
import time
import warnings
from collections import defaultdict
from typing import Tuple

import mmcv
import torch
import torch.nn as nn
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel, scatter
from mmcv.runner import get_dist_info, load_checkpoint, wrap_fp16_model
from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet.apis import multi_gpu_test, set_random_seed
from mmdet.datasets import replace_ImageToTensor
from mmdet3d.utils import recursive_eval
from torchpack import distributed as dist
from torchpack.utils.config import configs

# --- Required for unpickling pruned models ---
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

# --- Profiler Class with Parameter Counting per Module ---
class ModuleProfiler:
    def __init__(self):
        self.lat_ms = defaultdict(list)
        self.alloc_diff_mb = defaultdict(list)
        self.peak_diff_mb = defaultdict(list)
        self.module_param_counts = {} # Stores actual number of params
        self.start_times = {}
        self.start_alloc = {}
        self.start_peak = {}

    def pre_hook(self, name):
        def fn(module, inputs):
            # Calculate parameter count once per module path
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
            params_m = self.module_param_counts.get(name, 0) / 1e6 # Millions
            rows.append((name, avg_lat, avg_alloc, avg_peak, params_m))
            total_lat += avg_lat
        
        # Sort by slowest module
        rows.sort(key=lambda x: x[1], reverse=True)
        
        for name, l, a, p_mem, p_count in rows:
            print(
                f"[perf] {name:24s} | "
                f"lat={l:8.3f} ms | "
                f"params={p_count:7.2f} M | "
                f"alloc_diff={a:7.2f} MB | "
                f"peak_diff={p_mem:7.2f} MB | "
                f"{(100*l/total_lat):5.1f}%"
            )
        print(f"[perf] {'SUM':24s} | lat={total_lat:8.3f} ms")

def register_profiling(model):
    profiler = ModuleProfiler()
    paths = [
        "encoders.camera.backbone", "encoders.camera.neck", "encoders.camera.vtransform", 
        "encoders.lidar.voxelize", "encoders.lidar.backbone", "fuser", 
        "decoder.backbone", "decoder.neck", "heads.object"
    ]
    handles = []
    for p in paths:
        parts = p.split('.')
        curr = model
        for part in parts:
            curr = getattr(curr, part, None)
            if curr is None: break
        if isinstance(curr, nn.Module):
            handles.append(curr.register_forward_pre_hook(profiler.pre_hook(p)))
            handles.append(curr.register_forward_hook(profiler.post_hook(p)))
    return profiler, handles

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("checkpoint_path")
    parser.add_argument("--checkpoint", dest="ft_ckpt", help="Secondary FT state dict")
    parser.add_argument("--eval", nargs="+")
    parser.add_argument("--measure-perf", action="store_true")
    parser.add_argument("--cfg-options", nargs="+", action=DictAction)
    parser.add_argument("--out")
    parser.add_argument("--local_rank", type=int, default=0)
    args = parser.parse_args()

    dist.init()
    torch.cuda.set_device(dist.local_rank())
    configs.load(args.config, recursive=True)
    cfg = Config(recursive_eval(configs), filename=args.config)
    if args.cfg_options: cfg.merge_from_dict(args.cfg_options)

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=cfg.data.workers_per_gpu, dist=True, shuffle=False)

    # 1. Load Model (Support for Full .pt and State-Dict .pth)
    ckpt_data = torch.load(args.checkpoint_path, map_location="cpu")
    if isinstance(ckpt_data, dict) and "model" in ckpt_data and isinstance(ckpt_data["model"], nn.Module):
        model = ckpt_data["model"]
        meta = ckpt_data.get("meta", {})
    else:
        model = build_model(cfg.model)
        meta = load_checkpoint(model, args.checkpoint_path, map_location="cpu").get("meta", {})

    if args.ft_ckpt:
        load_checkpoint(model, args.ft_ckpt, map_location="cpu")

    if cfg.get("fp16"): wrap_fp16_model(model)
    model.CLASSES = meta.get("CLASSES", dataset.CLASSES)

    # 2. Performance & Parameter Measurement
    rank, _ = get_dist_info()
    if rank == 0 and args.measure_perf:
        device = torch.cuda.current_device()
        model.eval().to(device)
        data = scatter(next(iter(data_loader)), [device])[0]
        
        # Warmup iterations
        with torch.no_grad():
            for _ in range(10): _ = model(return_loss=False, rescale=True, **data)
        
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        
        prof, handles = register_profiling(model)
        
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        iters = 30
        t0 = time.perf_counter()
        start_event.record()
        with torch.no_grad():
            for _ in range(iters):
                _ = model(return_loss=False, rescale=True, **data)
        end_event.record()
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        # Final calculations
        gpu_ms = start_event.elapsed_time(end_event) / iters
        e2e_ms = ((t1 - t0) * 1000.0) / iters
        max_mem = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        res_mem = torch.cuda.memory_reserved(device) / (1024.0 ** 2)
        total_params = sum(p.numel() for p in model.parameters()) / 1e6

        print(f"\n[perf] ===== Overall performance =====")
        print(f"[perf] End-to-end latency (avg over {iters} iters): {e2e_ms:.2f} ms")
        print(f"[perf] Pure GPU latency   (avg over {iters} iters): {gpu_ms:.2f} ms")
        print(f"[perf] Peak GPU memory: {max_mem:.1f} MB")
        print(f"[perf] Reserved GPU memory: {res_mem:.1f} MB")
        print(f"[perf] Total Model Parameters: {total_params:.2f} Million")
        
        prof.report()
        for h in handles: h.remove()

    # 3. Standard DDP Evaluation
    model = MMDistributedDataParallel(model.cuda(), device_ids=[torch.cuda.current_device()], broadcast_buffers=False)
    outputs = multi_gpu_test(model, data_loader)

    if rank == 0:
        if args.out: mmcv.dump(outputs, args.out)
        if args.eval:
            eval_kwargs = cfg.get("evaluation", {}).copy()
            for k in ["interval", "tmpdir", "start", "gpu_collect", "save_best", "rule"]: eval_kwargs.pop(k, None)
            print(dataset.evaluate(outputs, metric=args.eval, **eval_kwargs))

if __name__ == "__main__":
    main()