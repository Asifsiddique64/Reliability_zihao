#!/usr/bin/env python3
"""
Latency + peak memory benchmark for DETR3D (single GPU).

This is intended to complement:
  - dist_test.sh (for accuracy)
  - size_checker.py (for model size + params)
  - get_flops.py (for FLOPs)

Outputs:
  - end-to-end latency (data fetch + forward) in ms/image
  - pure GPU inference latency (forward only, with CUDA sync) in ms/image
  - peak GPU memory usage (torch.cuda.max_memory_allocated) in MB
"""

import argparse
import time

import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint

from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_detector


def parse_args():
    p = argparse.ArgumentParser(description='Benchmark latency + peak memory.')
    p.add_argument('config', help='test config file path')
    p.add_argument('checkpoint', help='checkpoint file')
    p.add_argument('--device', type=int, default=0, help='CUDA device id')
    p.add_argument('--samples', type=int, default=200, help='number of samples to benchmark')
    p.add_argument('--warmup', type=int, default=5, help='warmup iterations')
    p.add_argument('--log-interval', type=int, default=50, help='log interval')
    p.add_argument('--fuse-conv-bn', action='store_true', help='fuse conv and bn')
    return p.parse_args()


@torch.no_grad()
def _run_once(model, data):
    # Match DETR3D test forward signature
    return model(return_loss=False, rescale=True, **data)


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.test.test_mode = True

    # Build dataset/dataloader
    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=cfg.data.get('workers_per_gpu', 0),
        dist=False,
        shuffle=False,
    )

    # Build model and load checkpoint
    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    # (fp16 wrapper isn't applied here; keep it simple/robust)

    load_checkpoint(model, args.checkpoint, map_location='cpu')
    if args.fuse_conv_bn:
        from tools.misc.fuse_conv_bn import fuse_module

        model = fuse_module(model)

    model = MMDataParallel(model, device_ids=[args.device])
    model.eval()

    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # Timed loops
    it = iter(data_loader)

    # Warmup (pure GPU forward only)
    for _ in range(args.warmup):
        data = next(it)
        torch.cuda.synchronize()
        _ = _run_once(model, data)
        torch.cuda.synchronize()

    # -------- Pure GPU inference latency --------
    torch.cuda.reset_peak_memory_stats(device=device)
    pure_times = []

    # Reset iterator for consistent sampling
    it = iter(data_loader)
    for i in range(args.samples):
        data = next(it)
        torch.cuda.synchronize()
        start = time.perf_counter()
        _ = _run_once(model, data)
        torch.cuda.synchronize()
        pure_times.append(time.perf_counter() - start)
        if (i + 1) % args.log_interval == 0:
            avg_ms = (sum(pure_times) / len(pure_times)) * 1000
            print(f'[pure] {i + 1}/{args.samples}: avg={avg_ms:.2f} ms/image')

    pure_avg = (sum(pure_times) / len(pure_times)) * 1000
    peak_mem_mb = torch.cuda.max_memory_allocated(device=device) / (1024 ** 2)

    # -------- End-to-end latency (data fetch + forward) --------
    torch.cuda.reset_peak_memory_stats(device=device)
    e2e_times = []
    it = iter(data_loader)

    for i in range(args.samples):
        torch.cuda.synchronize()
        start = time.perf_counter()
        data = next(it)
        _ = _run_once(model, data)
        torch.cuda.synchronize()
        e2e_times.append(time.perf_counter() - start)
        if (i + 1) % args.log_interval == 0:
            avg_ms = (sum(e2e_times) / len(e2e_times)) * 1000
            print(f'[e2e] {i + 1}/{args.samples}: avg={avg_ms:.2f} ms/image')

    e2e_avg = (sum(e2e_times) / len(e2e_times)) * 1000
    peak_mem_mb_e2e = torch.cuda.max_memory_allocated(device=device) / (1024 ** 2)

    print('\n===== Benchmark Summary (single GPU) =====')
    print(f'Pure GPU avg latency : {pure_avg:.2f} ms / image')
    print(f'End-to-end avg lat. : {e2e_avg:.2f} ms / image')
    print(f'Peak GPU mem (pure) : {peak_mem_mb:.1f} MB')
    print(f'Peak GPU mem (e2e)  : {peak_mem_mb_e2e:.1f} MB')


if __name__ == '__main__':
    main()

