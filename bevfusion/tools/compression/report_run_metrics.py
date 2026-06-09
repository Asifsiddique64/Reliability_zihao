#!/usr/bin/env python
"""
Report metrics for a training run (e.g. runs/run-c1ebcb9f).

Produces:
  - Model size (MB)
  - Total parameters
  - FLOPs (if dataset available for one batch)
  - Detection accuracy (mAP, NDS, car AP from last Epoch(val) in log)
  - End-to-end latency (optional, with --benchmark)
  - Pure GPU inference latency (optional, with --benchmark)
  - Peak GPU memory usage (optional, with --benchmark)

Usage:
  # From run directory (no GPU needed for size, params, accuracy from log)
  python tools/compression/report_run_metrics.py runs/run-c1ebcb9f

  # With benchmark (needs GPU and data)
  python tools/compression/report_run_metrics.py runs/run-c1ebcb9f --benchmark
"""

import argparse
import os
import re
import time

import torch
from mmcv import Config
from mmcv.runner import load_checkpoint


def get_state_dict_from_ckpt(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    return ckpt


def model_size_mb(ckpt_path):
    """Checkpoint file size in MB."""
    return os.path.getsize(ckpt_path) / (1024 * 1024)


def count_parameters(state_dict):
    """Total number of parameters from state_dict."""
    return sum(p.numel() for p in state_dict.values() if isinstance(p, torch.Tensor))


def parse_last_val_metrics(log_path):
    """
    Parse the last Epoch(val) line from the training log.
    Returns dict with keys: mAP, NDS, car_ap_0.5, car_ap_mean, and raw line.
    """
    if not os.path.isfile(log_path):
        return None
    last_val = None
    with open(log_path, "r") as f:
        for line in f:
            if "Epoch(val)" in line:
                last_val = line
    if not last_val:
        return None
    # object/map: 0.2716, object/nds: 0.3389, object/car_ap_dist_0.5: 0.4346, ...
    def find_metric(name):
        m = re.search(rf"{re.escape(name)}\s*:\s*([\d.]+)", last_val)
        return float(m.group(1)) if m else None
    car_0_5 = find_metric("object/car_ap_dist_0.5")
    car_1_0 = find_metric("object/car_ap_dist_1.0")
    car_2_0 = find_metric("object/car_ap_dist_2.0")
    car_4_0 = find_metric("object/car_ap_dist_4.0")
    car_mean = None
    if all(x is not None for x in (car_0_5, car_1_0, car_2_0, car_4_0)):
        car_mean = (car_0_5 + car_1_0 + car_2_0 + car_4_0) / 4.0
    return {
        "mAP": find_metric("object/map"),
        "NDS": find_metric("object/nds"),
        "car_ap_0.5": car_0_5,
        "car_ap_mean": car_mean,
    }


def main():
    parser = argparse.ArgumentParser(description="Report metrics for a BEVFusion training run")
    parser.add_argument("run_dir", nargs="?", default="runs/run-c1ebcb9f", help="Run directory (e.g. runs/run-c1ebcb9f)")
    parser.add_argument("--benchmark", action="store_true", help="Run latency and GPU memory benchmark (requires GPU and data)")
    parser.add_argument("--flops", action="store_true", help="Compute FLOPs (requires dataset for one batch)")
    args = parser.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    if not os.path.isdir(run_dir):
        print(f"Run directory not found: {run_dir}")
        return

    # Find checkpoint and log
    ckpt_path = os.path.join(run_dir, "latest.pth")
    if not os.path.isfile(ckpt_path):
        ckpt_path = os.path.join(run_dir, "epoch_17.pth")  # fallback
    if not os.path.isfile(ckpt_path):
        for f in os.listdir(run_dir):
            if f.endswith(".pth"):
                ckpt_path = os.path.join(run_dir, f)
                break
    log_path = None
    for f in os.listdir(run_dir):
        if f.endswith(".log") and not f.endswith(".json"):
            log_path = os.path.join(run_dir, f)
            break

    config_path = os.path.join(run_dir, "configs.yaml")
    if not os.path.isfile(config_path):
        print(f"Config not found: {config_path}")
        config_path = None

    # --- Model size (MB) ---
    size_mb = model_size_mb(ckpt_path)
    print(f"Model size (MB): {size_mb:.2f}")

    # --- Total parameters ---
    state_dict = get_state_dict_from_ckpt(ckpt_path)
    total_params = count_parameters(state_dict)
    print(f"Total parameters: {total_params:,}")

    # --- FLOPs (optional) ---
    if args.flops and config_path:
        try:
            from mmdet3d.models import build_model
            from mmdet3d.datasets import build_dataloader, build_dataset
            from mmdet3d.models.utils.flops_counter import flops_counter
            cfg = Config.fromfile(config_path)
            cfg.model.pretrained = None
            cfg.model.train_cfg = None
            if isinstance(cfg.data.test, dict):
                cfg.data.test.test_mode = True
            dataset = build_dataset(cfg.data.test)
            data_loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0, dist=False, shuffle=False)
            model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
            load_checkpoint(model, ckpt_path, map_location="cpu")
            model.eval()
            data = next(iter(data_loader))
            # Prepare inputs as dict for model(**data)
            with torch.no_grad():
                macs, params = flops_counter(model, data)
            flops = 2 * macs  # MACs -> FLOPs
            print(f"FLOPs: {flops / 1e9:.2f} G")
        except Exception as e:
            print(f"FLOPs: N/A ({e})")
    else:
        print("FLOPs: (run with --flops and config/data to compute)")

    # --- Detection accuracy from log ---
    metrics = parse_last_val_metrics(log_path) if log_path else None
    if metrics:
        print(f"Detection accuracy (nuScenes, last Epoch(val) in log):")
        print(f"  mAP: {metrics['mAP']:.4f}" if metrics.get('mAP') is not None else "  mAP: N/A")
        print(f"  NDS: {metrics['NDS']:.4f}" if metrics.get('NDS') is not None else "  NDS: N/A")
        print(f"  Car AP (0.5m): {metrics['car_ap_0.5']:.4f}" if metrics.get('car_ap_0.5') is not None else "  Car AP (0.5m): N/A")
        print(f"  Car AP (mean 0.5/1/2/4m): {metrics['car_ap_mean']:.4f}" if metrics.get('car_ap_mean') is not None else "  Car AP (mean): N/A")
    else:
        print("Detection accuracy: (no Epoch(val) found in log)")

    # --- Benchmark (optional) ---
    if args.benchmark and config_path and torch.cuda.is_available():
        try:
            from mmdet3d.models import build_model
            from mmdet3d.datasets import build_dataloader, build_dataset
            cfg = Config.fromfile(config_path)
            cfg.model.pretrained = None
            cfg.model.train_cfg = None
            if isinstance(cfg.data.test, dict):
                cfg.data.test.test_mode = True
            dataset = build_dataset(cfg.data.test)
            data_loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0, dist=False, shuffle=False)
            model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
            load_checkpoint(model, ckpt_path, map_location="cuda")
            model = model.cuda().eval()
            data = next(iter(data_loader))
            # Move data to GPU
            for k, v in data.items():
                if hasattr(v, "cuda"):
                    if isinstance(v, (list, tuple)):
                        data[k] = type(v)(x.cuda() if hasattr(x, "cuda") else x for x in v)
                    elif hasattr(v, "data"):
                        data[k] = type(v)([x.cuda() if hasattr(x, "cuda") else x for x in v.data])
                    else:
                        data[k] = v.cuda()
            # Warmup
            for _ in range(5):
                with torch.no_grad():
                    _ = model(return_loss=False, rescale=True, **data)
            torch.cuda.synchronize()
            # E2E (including data on GPU already)
            n = 20
            t0 = time.perf_counter()
            for _ in range(n):
                with torch.no_grad():
                    _ = model(return_loss=False, rescale=True, **data)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            e2e_ms = (t1 - t0) / n * 1000
            # Pure GPU: same batch, no data move
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                with torch.no_grad():
                    _ = model(return_loss=False, rescale=True, **data)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            gpu_ms = (t1 - t0) / n * 1000
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            print(f"End-to-end latency (ms): {e2e_ms:.2f}")
            print(f"Pure GPU inference latency (ms): {gpu_ms:.2f}")
            print(f"Peak GPU memory (MB): {peak_mb:.1f}")
        except Exception as e:
            print(f"Benchmark failed: {e}")
    else:
        # Peak from training log if available
        if log_path:
            peak_train = None
            with open(log_path, "r") as f:
                for line in f:
                    if "memory:" in line or '"memory":' in line:
                        m = re.search(r"memory[:\s]+(\d+)", line)
                        if m:
                            peak_train = int(m.group(1))
            if peak_train is not None:
                print(f"Peak GPU memory (MB, from training log): {peak_train}")
        print("(Run with --benchmark for E2E latency, GPU latency, and inference peak memory)")


if __name__ == "__main__":
    main()
