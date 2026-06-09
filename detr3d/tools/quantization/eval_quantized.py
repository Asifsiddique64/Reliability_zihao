#!/usr/bin/env python3
"""
Evaluate a PTQ checkpoint (from ptq_img_backbone.py) and report *quantization benefit* metrics.

Detection quality (same as tools/test.py --eval bbox):
  nuScenes: mAP, NDS, and related breakdowns returned by dataset.evaluate().

Efficiency / compression (reported for each run you enable):
  - Wall-clock forward latency per batch (mean, std, p50, p90) after warmup
  - Peak GPU memory (FP32 CUDA path only)
  - Peak process RSS delta (CPU path; Linux best-effort via /proc)
  - Checkpoint file size on disk (bytes)
  - Estimated in-memory state_dict footprint (sum of tensor storage sizes)

Fair comparison note:
  PyTorch eager INT8 (qnnpack/fbgemm) runs on CPU. Your quantized model is timed on CPU.
  Optional `--fp32-ckpt` benchmarks FP32 on GPU by default (typical deployment baseline).
  Use `--fp32-cpu-benchmark` to also time FP32 on CPU for an apples-to-apples speedup vs PTQ.

Example:
  cd /path/to/detr3d
  python3 tools/quantization/eval_quantized.py \\
    projects/configs/detr3d/detr3d_vovnet_gridmask_det_final_trainval_cbgs.py \\
    --quant-ckpt work_dirs/detr3d_backbone_int8.pth \\
    --fp32-ckpt /path/to/original_fp32.pth \\
    --eval bbox \\
    --fuse-conv-bn
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint, wrap_fp16_model

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet.apis import set_random_seed
from mmdet.datasets import replace_ImageToTensor

from tools.quantization.import_plugin import apply_custom_imports, apply_plugin_from_cfg
from tools.quantization.ptq_load import build_model_for_ptq_inference


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", help="config file path")
    p.add_argument("--quant-ckpt", required=True, help="PTQ checkpoint from ptq_img_backbone.py")
    p.add_argument(
        "--fp32-ckpt",
        default=None,
        help="Optional FP32 checkpoint for accuracy comparison and GPU baseline timing",
    )
    p.add_argument(
        "--eval",
        type=str,
        nargs="+",
        default=["bbox"],
        help='Metrics passed to dataset.evaluate(), e.g. "bbox" for nuScenes',
    )
    p.add_argument(
        "--quant-backend",
        choices=("qnnpack", "fbgemm"),
        default="qnnpack",
        help="Must match the backend used when producing --quant-ckpt",
    )
    p.add_argument(
        "--fuse-conv-bn",
        action="store_true",
        help="Fuse Conv+BN when loading the FP32 baseline (recommended, match test.py)",
    )
    p.add_argument(
        "--fp32-cpu-benchmark",
        action="store_true",
        help="Also benchmark FP32 model on CPU (fair vs PTQ CPU latency)",
    )
    p.add_argument("--warmup", type=int, default=3, help="Warmup batches before timing")
    p.add_argument(
        "--benchmark-batches",
        type=int,
        default=50,
        help="Number of batches to time (after warmup); capped by dataloader length",
    )
    p.add_argument("--seed", type=int, default=0, help="random seed")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument(
        "--cfg-options",
        nargs="+",
        action=DictAction,
        help="Override config entries (same as tools/test.py)",
    )
    p.add_argument(
        "--eval-options",
        nargs="+",
        action=DictAction,
        help="Kwargs for dataset.evaluate()",
    )
    p.add_argument(
        "--skip-det-eval",
        action="store_true",
        help="Only run benchmarks / size metrics, skip full-dataset detection eval (faster)",
    )
    return p.parse_args()


def _setup_cfg(config_path: str, cfg_options: Optional[Dict[str, Any]]) -> Config:
    cfg = Config.fromfile(config_path)
    if cfg_options is not None:
        cfg.merge_from_dict(cfg_options)
    apply_custom_imports(cfg)
    apply_plugin_from_cfg(cfg, config_path)
    cfg.model.pretrained = None
    return cfg


def _build_test_loader(cfg: Config):
    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop("samples_per_gpu", 1)
        if samples_per_gpu > 1:
            cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max(ds_cfg.pop("samples_per_gpu", 1) for ds_cfg in cfg.data.test)
        if samples_per_gpu > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=False,
        shuffle=False,
    )
    return dataset, data_loader


def _apply_classes(model, checkpoint_meta, dataset):
    if isinstance(checkpoint_meta, dict) and "CLASSES" in checkpoint_meta:
        model.CLASSES = checkpoint_meta["CLASSES"]
    else:
        model.CLASSES = dataset.CLASSES
    if isinstance(checkpoint_meta, dict) and "PALETTE" in checkpoint_meta:
        model.PALETTE = checkpoint_meta["PALETTE"]
    elif hasattr(dataset, "PALETTE"):
        model.PALETTE = dataset.PALETTE


def _state_dict_storage_bytes(state_dict: Dict[str, torch.Tensor]) -> int:
    total = 0
    for v in state_dict.values():
        if torch.is_tensor(v):
            total += v.element_size() * v.numel()
    return total


def _read_rss_kb() -> Optional[int]:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    return int(parts[1])
    except OSError:
        return None
    return None


def _benchmark_forward(
    model: torch.nn.Module,
    data_loader,
    *,
    warmup: int,
    num_batches: int,
    device: str,
) -> Dict[str, float]:
    """Time model(return_loss=False, rescale=True, **batch)."""
    model.eval()
    device = device.lower()
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_cuda else "cpu")

    it = iter(data_loader)
    # Warmup
    for _ in range(warmup):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(data_loader)
            batch = next(it)
        with torch.no_grad():
            _ = model(return_loss=False, rescale=True, **batch)

    if use_cuda:
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    times_ms: List[float] = []
    it = iter(data_loader)
    for i in range(num_batches):
        try:
            batch = next(it)
        except StopIteration:
            break
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(return_loss=False, rescale=True, **batch)
        if use_cuda:
            torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    out: Dict[str, float] = {
        "batches_timed": float(len(times_ms)),
        "latency_mean_ms": float(np.mean(times_ms)) if times_ms else float("nan"),
        "latency_std_ms": float(np.std(times_ms)) if times_ms else float("nan"),
        "latency_p50_ms": float(np.percentile(times_ms, 50)) if times_ms else float("nan"),
        "latency_p90_ms": float(np.percentile(times_ms, 90)) if times_ms else float("nan"),
    }
    if use_cuda:
        out["peak_gpu_mem_mib"] = torch.cuda.max_memory_allocated(dev) / (1024.0**2)
    else:
        out["peak_gpu_mem_mib"] = float("nan")
    return out


def _benchmark_forward_cpu_rss(
    model: torch.nn.Module,
    data_loader,
    *,
    warmup: int,
    num_batches: int,
) -> Dict[str, float]:
    """CPU timing + RSS delta (best-effort)."""
    rss_before = _read_rss_kb()
    stats = _benchmark_forward(
        model, data_loader, warmup=warmup, num_batches=num_batches, device="cpu"
    )
    rss_after = _read_rss_kb()
    if rss_before is not None and rss_after is not None:
        stats["rss_delta_mib"] = max(0.0, (rss_after - rss_before) / 1024.0)
    else:
        stats["rss_delta_mib"] = float("nan")
    return stats


def _flatten_metrics(d: Dict[str, Any], prefix: str = "") -> Dict[str, float]:
    """Pull numeric leaves for delta reporting (mAP, NDS, etc.)."""
    flat: Dict[str, float] = {}

    def walk(obj: Any, pfx: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                key = f"{pfx}{k}" if not pfx else f"{pfx}/{k}"
                walk(v, key)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                walk(v, f"{pfx}[{i}]")
        elif isinstance(obj, (bool, type(None))):
            return
        elif isinstance(obj, (int, float)):
            try:
                flat[pfx] = float(obj)
            except (TypeError, ValueError):
                pass
        elif isinstance(obj, np.floating):
            flat[pfx] = float(obj)
        elif isinstance(obj, np.integer):
            flat[pfx] = float(obj)

    walk(d, prefix)
    return flat


def _print_section(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def _print_benefit_summary(
    label_a: str,
    perf_a: Dict[str, float],
    ckpt_a: str,
    sd_bytes_a: int,
    label_b: str,
    perf_b: Dict[str, float],
    ckpt_b: str,
    sd_bytes_b: int,
) -> None:
    _print_section("Quantization benefit summary (efficiency)")
    size_a = os.path.getsize(ckpt_a) if os.path.isfile(ckpt_a) else 0
    size_b = os.path.getsize(ckpt_b) if os.path.isfile(ckpt_b) else 0
    print(f"Checkpoint file size:")
    print(f"  {label_a}: {size_a / 1e6:.3f} MB")
    print(f"  {label_b}: {size_b / 1e6:.3f} MB")
    if size_a > 0 and size_b > 0:
        print(f"  -> file size ratio ({label_a}/{label_b}): {size_a / size_b:.3f}x")

    print(f"\nState-dict tensor storage (approx in-memory weights):")
    print(f"  {label_a}: {sd_bytes_a / 1e6:.3f} MB")
    print(f"  {label_b}: {sd_bytes_b / 1e6:.3f} MB")
    if sd_bytes_b > 0:
        print(f"  -> storage ratio ({label_a}/{label_b}): {sd_bytes_a / sd_bytes_b:.3f}x")

    la, lb = perf_a.get("latency_mean_ms", float("nan")), perf_b.get("latency_mean_ms", float("nan"))
    print(f"\nForward latency (mean per batch, same dataloader slice after warmup):")
    print(f"  {label_a}: {la:.2f} ms/batch (p90: {perf_a.get('latency_p90_ms', float('nan')):.2f})")
    print(f"  {label_b}: {lb:.2f} ms/batch (p90: {perf_b.get('latency_p90_ms', float('nan')):.2f})")
    if np.isfinite(la) and np.isfinite(lb) and la > 0 and lb > 0:
        # la / lb = how many times lower latency of label_b vs label_a (higher => B faster)
        print(f"  -> batch latency ratio ({label_a}/{label_b}): {la / lb:.3f}x  (values >1 mean {label_b} is faster)")

    ga, gb = perf_a.get("peak_gpu_mem_mib", float("nan")), perf_b.get("peak_gpu_mem_mib", float("nan"))
    if np.isfinite(ga) and np.isfinite(gb):
        print(f"\nPeak GPU memory (forward benchmark only):")
        print(f"  {label_a}: {ga:.1f} MiB")
        print(f"  {label_b}: {gb:.1f} MiB")
        if gb > 0:
            print(f"  -> GPU memory ratio ({label_a}/{label_b}): {ga / gb:.3f}x")


def main():
    args = _parse_args()
    set_random_seed(args.seed, deterministic=args.deterministic)

    cfg = _setup_cfg(args.config, args.cfg_options)
    cfg.model.train_cfg = None

    dataset, data_loader = _build_test_loader(cfg)
    eval_kwargs = cfg.get("evaluation", {}).copy()
    for key in ("interval", "tmpdir", "start", "gpu_collect", "save_best", "rule"):
        eval_kwargs.pop(key, None)
    if args.eval_options:
        eval_kwargs.update(dict(args.eval_options))

    rows: List[Tuple[str, str, torch.nn.Module, str, Dict[str, float], int]] = []
    # (label, ckpt_path, raw_model_for_sd, parallel_model_for_eval, perf, sd_bytes)

    # ----- FP32 baseline (optional) -----
    fp32_parallel = None
    if args.fp32_ckpt:
        model_fp32 = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
        fp16_cfg = cfg.get("fp16", None)
        if fp16_cfg is not None:
            wrap_fp16_model(model_fp32)
        ckpt = load_checkpoint(model_fp32, args.fp32_ckpt, map_location="cpu")
        meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
        if args.fuse_conv_bn:
            model_fp32 = fuse_conv_bn(model_fp32)
        _apply_classes(model_fp32, meta, dataset)

        sd_bytes_fp32 = _state_dict_storage_bytes(model_fp32.state_dict())

        if torch.cuda.is_available():
            fp32_parallel = MMDataParallel(model_fp32.cuda(), device_ids=[0])
            perf_gpu = _benchmark_forward(
                fp32_parallel,
                data_loader,
                warmup=args.warmup,
                num_batches=args.benchmark_batches,
                device="cuda:0",
            )
            rows.append(
                ("FP32 (CUDA)", args.fp32_ckpt, model_fp32, "cuda", perf_gpu, sd_bytes_fp32)
            )
        else:
            print("[warn] CUDA not available; FP32 baseline will use CPU only.")
            fp32_parallel = MMDataParallel(model_fp32, device_ids=[])
            perf_cpu = _benchmark_forward_cpu_rss(
                fp32_parallel,
                data_loader,
                warmup=args.warmup,
                num_batches=args.benchmark_batches,
            )
            rows.append(
                ("FP32 (CPU)", args.fp32_ckpt, model_fp32, "cpu", perf_cpu, sd_bytes_fp32)
            )

        if args.fp32_cpu_benchmark and torch.cuda.is_available():
            model_fp32_cpu = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
            if fp16_cfg is not None:
                wrap_fp16_model(model_fp32_cpu)
            ckpt_c = load_checkpoint(model_fp32_cpu, args.fp32_ckpt, map_location="cpu")
            meta_c = ckpt_c.get("meta", {}) if isinstance(ckpt_c, dict) else {}
            if args.fuse_conv_bn:
                model_fp32_cpu = fuse_conv_bn(model_fp32_cpu)
            _apply_classes(model_fp32_cpu, meta_c, dataset)
            par_cpu = MMDataParallel(model_fp32_cpu, device_ids=[])
            perf_f32_cpu = _benchmark_forward_cpu_rss(
                par_cpu,
                data_loader,
                warmup=args.warmup,
                num_batches=args.benchmark_batches,
            )
            rows.append(
                (
                    "FP32 (CPU, same ckpt)",
                    args.fp32_ckpt,
                    model_fp32_cpu,
                    "cpu",
                    perf_f32_cpu,
                    _state_dict_storage_bytes(model_fp32_cpu.state_dict()),
                )
            )

    # ----- Quantized (CPU) -----
    model_q = build_model_for_ptq_inference(
        cfg,
        args.config,
        args.quant_ckpt,
        backend=args.quant_backend,
        map_location="cpu",
    )
    quant_blob = torch.load(args.quant_ckpt, map_location="cpu")
    meta_q = quant_blob.get("meta", {}) if isinstance(quant_blob, dict) else {}
    _apply_classes(model_q, meta_q, dataset)
    sd_bytes_q = _state_dict_storage_bytes(model_q.state_dict())
    q_parallel = MMDataParallel(model_q, device_ids=[])
    perf_q = _benchmark_forward_cpu_rss(
        q_parallel,
        data_loader,
        warmup=args.warmup,
        num_batches=args.benchmark_batches,
    )
    rows.append(("PTQ backbone (CPU INT8)", args.quant_ckpt, model_q, "cpu", perf_q, sd_bytes_q))

    _print_section("Benchmarks (forward only; not identical hardware between CUDA INT8-delegated vs CPU)")
    for label, ckpt, _, _, perf, sd_b in rows:
        print(f"\n[{label}]")
        print(f"  checkpoint: {ckpt}")
        print(f"  batches timed: {int(perf['batches_timed'])}")
        print(f"  latency mean: {perf['latency_mean_ms']:.2f} ms  (std {perf['latency_std_ms']:.2f})")
        print(f"  latency p50 / p90: {perf['latency_p50_ms']:.2f} / {perf['latency_p90_ms']:.2f} ms")
        if np.isfinite(perf.get("peak_gpu_mem_mib", float("nan"))):
            print(f"  peak GPU mem: {perf['peak_gpu_mem_mib']:.1f} MiB")
        if np.isfinite(perf.get("rss_delta_mib", float("nan"))):
            print(f"  RSS delta (rough): {perf['rss_delta_mib']:.1f} MiB")
        print(f"  state_dict storage ~ {sd_b / 1e6:.3f} MB")
        print(f"  file size: {os.path.getsize(ckpt) / 1e6:.3f} MB")

    # Benefit table: prefer FP32 CPU vs PTQ if available, else FP32 CUDA vs PTQ (with disclaimer)
    f32_cpu_row = next((r for r in rows if r[0] == "FP32 (CPU, same ckpt)"), None)
    f32_cpu_only_row = next((r for r in rows if r[0] == "FP32 (CPU)"), None)
    f32_any = next((r for r in rows if r[0].startswith("FP32")), None)
    ptq_row = next((r for r in rows if r[0].startswith("PTQ")), None)
    if ptq_row and f32_cpu_row:
        _print_benefit_summary(
            f32_cpu_row[0],
            f32_cpu_row[4],
            f32_cpu_row[1],
            f32_cpu_row[5],
            ptq_row[0],
            ptq_row[4],
            ptq_row[1],
            ptq_row[5],
        )
    elif ptq_row and f32_cpu_only_row:
        _print_benefit_summary(
            f32_cpu_only_row[0],
            f32_cpu_only_row[4],
            f32_cpu_only_row[1],
            f32_cpu_only_row[5],
            ptq_row[0],
            ptq_row[4],
            ptq_row[1],
            ptq_row[5],
        )
    elif ptq_row and f32_any and f32_any[3] == "cuda":
        _print_section("Quantization benefit summary (efficiency)")
        print(
            "Note: FP32 was timed on CUDA and PTQ on CPU — not a fair latency apples-to-apples. "
            "Re-run with --fp32-cpu-benchmark for CPU vs CPU speedup."
        )
        _print_benefit_summary(
            f32_any[0],
            f32_any[4],
            f32_any[1],
            f32_any[5],
            ptq_row[0],
            ptq_row[4],
            ptq_row[1],
            ptq_row[5],
        )

    # ----- Full detection evaluation -----
    if not args.skip_det_eval:
        _print_section("Detection metrics (accuracy)")
        kwargs = dict(metric=args.eval, **eval_kwargs)

        def run_eval(label: str, parallel_model: torch.nn.Module) -> Dict[str, Any]:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            outs = single_gpu_test(parallel_model, data_loader, show=False, out_dir=None)
            return dataset.evaluate(outs, **kwargs)

        if args.fp32_ckpt and fp32_parallel is not None:
            print("\n[FP32]")
            metrics_fp32 = run_eval("fp32", fp32_parallel)
            print(metrics_fp32)

        print("\n[PTQ backbone]")
        metrics_q = run_eval("ptq", q_parallel)
        print(metrics_q)

        if args.fp32_ckpt and fp32_parallel is not None:
            flat_f = _flatten_metrics(metrics_fp32, "fp32")
            flat_q = _flatten_metrics(metrics_q, "ptq")
            common = sorted(set(flat_f.keys()) & set(flat_q.keys()))
            _print_section("Accuracy delta (PTQ - FP32) on common numeric keys")
            if not common:
                print("No overlapping numeric keys; compare printed dicts above.")
            else:
                for k in common:
                    a, b = flat_f[k], flat_q[k]
                    print(f"  {k}: FP32={a:.6f}  PTQ={b:.6f}  delta={b - a:+.6f}")
    else:
        print("\n[skip-det-eval] Skipped full-dataset evaluation.")

    print("\nDone.")


if __name__ == "__main__":
    main()
