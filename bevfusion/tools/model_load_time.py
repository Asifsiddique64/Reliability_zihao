#!/usr/bin/env python3
"""Measure BEVFusion model load time with fair, comparable reporting.

Two comparison modes (use --all to run both):

1) DEPLOYMENT (default) — matches tools/test.py production paths:
   - Pruned: *_full_model.pt  → deserialize pickled nn.Module
   - Full:   camera-only-det.pth → build_model + load_checkpoint

   Fair metric: time until model is inference-ready on GPU, split into:
     cpu_ready  = all CPU-side work (disk + construct + weights on CPU)
     gpu_xfer   = model.cuda()

2) UNIFORM .pth pipeline (--uniform-pth) — same steps for every row:
   - All: build_model(config) + load_checkpoint(*.pth, strict=False)
   - Pruned state_dict into full config (weights only partially apply; for
     timing comparison of the .pth API, not for correct pruned inference).

Usage (from BEVFUSION/bevfusion):
  python tools/model_load_time.py                    # all suites + FINAL SUMMARY table
  python tools/model_load_time.py --all              # + uniform .pth tables
  python tools/model_load_time.py --suite lidar
  python tools/model_load_time.py --all --repeats 3

Each suite includes its original full pretrained .pth (camera-only-det, lidar-only-det,
bevfusion-det). The FINAL SUMMARY at the end lists every pruned + full model in one table.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import os
import random
import time
from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
from mmcv import Config
from mmcv.runner import load_checkpoint

# Register all heads/backbones before unpickling any .pt checkpoint.
import mmdet3d.models  # noqa: F401
from mmdet3d.models import build_model
from mmdet3d.utils import recursive_eval


class NeckWithAdapter(nn.Module):
    """Required in this module's globals for unpickling fusion cam+neck pruned .pt files.

    Must match tools/compression/pruning/structured/prune_structured_camera_and_neck_fusion.py
    (pickle stores class as __main__.NeckWithAdapter when those scripts are run as __main__).
    When this file is executed via ``python tools/model_load_time.py``, this class lives in
    __main__ and satisfies torch.load.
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

LoadStyle = Literal["deployment", "uniform_pth"]


@dataclass(frozen=True)
class BenchmarkSuite:
    """One model family: shared config, full .pth baseline, pruned checkpoints."""

    name: str
    config: str
    full_label: str
    full_checkpoint: str
    # (label, checkpoint path) — pruned use *_full_model.pt for deployment
    models: tuple[tuple[str, str], ...]

    def deployment_targets(self) -> list[tuple[str, str]]:
        return list(self.models) + [(self.full_label, self.full_checkpoint)]

    def uniform_targets(self) -> list[tuple[str, str]]:
        rows = []
        for label, ckpt in self.models:
            if ckpt.endswith("_full_model.pt"):
                ckpt = ckpt.replace("_full_model.pt", "_state_dict.pth")
            rows.append((label, ckpt))
        rows.append((self.full_label, self.full_checkpoint))
        return rows


CAMERA_SUITE = BenchmarkSuite(
    name="camera",
    config="configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml",
    full_label="Camera full (pretrained/camera-only-det.pth)",
    full_checkpoint="pretrained/camera-only-det.pth",
    models=(
        ("Cam 25% pruned", "pretrained/Pruned/camera/tp_cam_only_backbone_25pct_full_model.pt"),
        ("Cam 40% pruned", "pretrained/Pruned/camera/tp_cam_only_backbone_40pct_full_model.pt"),
        ("Cam 50% pruned", "pretrained/Pruned/camera/tp_cam_only_backbone_50pct_full_model.pt"),
    ),
)

LIDAR_SUITE = BenchmarkSuite(
    name="lidar",
    config="configs/nuscenes/det/transfusion/secfpn/lidar/voxelnet_0p075.yaml",
    full_label="Lidar full (pretrained/lidar-only-det.pth)",
    full_checkpoint="pretrained/lidar-only-det.pth",
    models=(
        (
            "Lidar 10% (tp6 decoder)",
            "pretrained/Pruned/lidar/tp6_lidar_decoder_only_10pct_full_model.pt",
        ),
        (
            "Lidar 25% (tp95 decoder)",
            "pretrained/Pruned/lidar/tp95_lidar_decoder_only_25pct_full_model.pt",
        ),
        (
            "Lidar 50% (tp95 decoder)",
            "pretrained/Pruned/lidar/tp95_lidar_decoder_only_50pct_full_model.pt",
        ),
    ),
)

FUSION_SUITE = BenchmarkSuite(
    name="fusion",
    config="configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml",
    full_label="Fusion full (pretrained/bevfusion-det.pth)",
    full_checkpoint="pretrained/bevfusion-det.pth",
    models=(
        ("Fusion cam-neck 25%", "pretrained/Pruned/fusion/tp_cam_neck_25pct_full_model.pt"),
        ("Fusion cam-neck 50%", "pretrained/Pruned/fusion/tp_cam_neck_50pct_full_model.pt"),
        ("Fusion cam-neck 75%", "pretrained/Pruned/fusion/tp_cam_neck_75pct_full_model.pt"),
    ),
)

ALL_SUITES = (CAMERA_SUITE, LIDAR_SUITE, FUSION_SUITE)
SUITE_BY_NAME = {s.name: s for s in ALL_SUITES}
DEFAULT_CFG = CAMERA_SUITE.config


@dataclass
class LoadTimings:
    label: str
    checkpoint: str
    suite: str
    load_style: str
    checkpoint_format: str  # "full_model.pt" or "state_dict.pth"
    load_mode: str
    file_mb: float
    param_count_m: float
    weight_tensor_mb: float  # bytes of tensors in checkpoint (state_dict) or model params
    # Internal breakdown (deployment path may use subset)
    disk_read_s: float
    build_model_s: float
    load_weights_s: float
    gpu_xfer_s: float

    @property
    def cpu_ready_s(self) -> float:
        """Model fully on CPU with weights applied (comparable across all paths)."""
        return self.disk_read_s + self.build_model_s + self.load_weights_s

    @property
    def total_s(self) -> float:
        return self.cpu_ready_s + self.gpu_xfer_s


def _file_mb(path: str) -> float:
    return os.path.getsize(path) / (1024.0**2)


def _param_count_m(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def _checkpoint_format(path: str) -> str:
    if path.endswith("_full_model.pt") or (
        path.endswith(".pt") and "Pruned" in path.replace("\\", "/")
    ):
        return "full_model.pt"
    return "state_dict.pth"


def _tensor_mb_from_checkpoint(raw) -> float:
    """Approximate weight bytes stored in a loaded checkpoint object."""
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], nn.Module):
        return sum(p.numel() * p.element_size() for p in raw["model"].parameters()) / (1024.0**2)
    if isinstance(raw, nn.Module):
        return sum(p.numel() * p.element_size() for p in raw.parameters()) / (1024.0**2)
    state_dict = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    if isinstance(state_dict, dict):
        total = 0
        for v in state_dict.values():
            if isinstance(v, torch.Tensor):
                total += v.numel() * v.element_size()
        return total / (1024.0**2)
    return 0.0


def _companion_state_dict_path(path: str) -> Optional[str]:
    if path.endswith("_full_model.pt"):
        alt = path.replace("_full_model.pt", "_state_dict.pth")
        return alt if os.path.isfile(alt) else None
    return None


def measure_weights_file_io(path: str) -> tuple[float, float, float]:
    """Time torch.load only (no build, no GPU) — isolates weight-file read from disk."""
    t0 = time.perf_counter()
    raw = torch.load(path, map_location="cpu")
    elapsed = time.perf_counter() - t0
    return elapsed, _file_mb(path), _tensor_mb_from_checkpoint(raw)


def _is_full_model_pt(ckpt) -> bool:
    if isinstance(ckpt, nn.Module):
        return True
    return (
        isinstance(ckpt, dict)
        and "model" in ckpt
        and isinstance(ckpt["model"], nn.Module)
    )


def _extract_model_from_pt(ckpt) -> nn.Module:
    if isinstance(ckpt, dict) and "model" in ckpt:
        model = ckpt["model"]
    elif isinstance(ckpt, nn.Module):
        model = ckpt
    else:
        raise TypeError("Expected .pt with nn.Module under 'model' or as top-level.")
    if not isinstance(model, nn.Module):
        raise TypeError(f"Expected nn.Module, got {type(model)}")
    return model


def load_cfg(cfg_path: str) -> Config:
    """Load config in a clean torchpack state (no cross-suite merge pollution)."""
    # Running camera then lidar/fusion in one process leaves decoder keys (e.g.
    # GeneralizedResNet ``blocks``) merged into later builds → SECOND(..., blocks=...).
    config_mod = importlib.import_module("torchpack.utils.config")
    importlib.reload(config_mod)
    configs = config_mod.configs
    configs.load(cfg_path, recursive=True)
    cfg = Config(recursive_eval(configs), filename=cfg_path)
    cfg.model.train_cfg = None
    return cfg


def warmup_gpu() -> float:
    if not torch.cuda.is_available():
        print("[warmup] CUDA not available; skipping GPU warmup.")
        return 0.0
    t0 = time.perf_counter()
    torch.cuda.init()
    _ = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    print(f"[warmup] GPU ready in {elapsed:.3f} s (excluded from per-model totals)")
    return elapsed


def release_gpu(*objects) -> None:
    for obj in objects:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _needs_neck_adapter(checkpoint: str) -> bool:
    return "cam_neck" in checkpoint and checkpoint.endswith(".pt")


def _load_deployment(checkpoint: str, cfg: Config):
    """Production paths as in tools/test.py."""
    disk_read_s = 0.0
    build_model_s = 0.0
    load_weights_s = 0.0

    if _needs_neck_adapter(checkpoint):
        # Fusion structured .pt was pickled with __main__.NeckWithAdapter
        import sys

        sys.modules["__main__"].NeckWithAdapter = NeckWithAdapter

    t0 = time.perf_counter()
    raw = torch.load(checkpoint, map_location="cpu")
    disk_read_s = time.perf_counter() - t0

    if _is_full_model_pt(raw):
        load_mode = ".pt: torch.load → nn.Module (no build, no load_checkpoint)"
        model = _extract_model_from_pt(raw)
        del raw
        # CPU-ready work is entirely inside disk_read (deserialize)
    else:
        load_mode = ".pth: torch.load + build_model + load_checkpoint (test.py)"
        # disk_read already counted first torch.load (test.py does this too)
        t0 = time.perf_counter()
        model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
        build_model_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        load_checkpoint(model, checkpoint, map_location="cpu")
        load_weights_s = time.perf_counter() - t0

    return model, load_mode, disk_read_s, build_model_s, load_weights_s


def _load_uniform_pth(checkpoint: str, cfg: Config):
    """Same pipeline for every model: build from config + load .pth once."""
    load_mode = ".pth uniform: build_model + load_checkpoint only (single disk read)"

    t0 = time.perf_counter()
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    build_model_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    load_checkpoint(model, checkpoint, map_location="cpu")
    load_weights_s = time.perf_counter() - t0

    return model, load_mode, 0.0, build_model_s, load_weights_s


def measure_load(
    label: str,
    checkpoint: str,
    cfg: Config,
    *,
    suite: str,
    load_style: LoadStyle,
) -> LoadTimings:
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(checkpoint)

    if load_style == "deployment":
        model, load_mode, disk_read_s, build_model_s, load_weights_s = _load_deployment(
            checkpoint, cfg
        )
    else:
        model, load_mode, disk_read_s, build_model_s, load_weights_s = _load_uniform_pth(
            checkpoint, cfg
        )

    param_count_m = _param_count_m(model)

    t0 = time.perf_counter()
    if torch.cuda.is_available():
        model.cuda()
        torch.cuda.synchronize()
    gpu_xfer_s = time.perf_counter() - t0

    weight_tensor_mb = (
        sum(p.numel() * p.element_size() for p in model.parameters()) / (1024.0**2)
    )

    result = LoadTimings(
        label=label,
        checkpoint=checkpoint,
        suite=suite,
        load_style=load_style,
        checkpoint_format=_checkpoint_format(checkpoint),
        load_mode=load_mode,
        file_mb=_file_mb(checkpoint),
        param_count_m=param_count_m,
        weight_tensor_mb=weight_tensor_mb,
        disk_read_s=disk_read_s,
        build_model_s=build_model_s,
        load_weights_s=load_weights_s,
        gpu_xfer_s=gpu_xfer_s,
    )
    release_gpu(model)
    return result


def _median_timings(runs: list[LoadTimings]) -> LoadTimings:
    """Median across repeated runs (same label/checkpoint)."""
    base = runs[0]

    def med(attr: str) -> float:
        vals = sorted(getattr(r, attr) for r in runs)
        n = len(vals)
        mid = n // 2
        return vals[mid] if n % 2 else 0.5 * (vals[mid - 1] + vals[mid])

    return LoadTimings(
        label=base.label,
        checkpoint=base.checkpoint,
        suite=base.suite,
        load_style=base.load_style,
        checkpoint_format=base.checkpoint_format,
        load_mode=base.load_mode + f" (median of {len(runs)} runs)",
        file_mb=base.file_mb,
        param_count_m=med("param_count_m"),
        weight_tensor_mb=med("weight_tensor_mb"),
        disk_read_s=med("disk_read_s"),
        build_model_s=med("build_model_s"),
        load_weights_s=med("load_weights_s"),
        gpu_xfer_s=med("gpu_xfer_s"),
    )


def _print_row(t: LoadTimings) -> None:
    print(f"\n=== {t.label} [{t.load_style}] ===")
    print(f"  checkpoint:   {t.checkpoint}")
    print(f"  path:         {t.load_mode}")
    print(f"  format:       {t.checkpoint_format}")
    print(f"  file size:    {t.file_mb:.1f} MB on disk")
    print(f"  weight data:  {t.weight_tensor_mb:.1f} MB (model param tensors)")
    print(f"  parameters:   {t.param_count_m:.2f} M")
    print(f"  disk_read:    {t.disk_read_s:.3f} s")
    print(f"  build_model:  {t.build_model_s:.3f} s")
    print(f"  load_weights: {t.load_weights_s:.3f} s")
    print(f"  cpu_ready:    {t.cpu_ready_s:.3f} s  (disk + build + load_weights)")
    print(f"  gpu_xfer:     {t.gpu_xfer_s:.3f} s")
    print(f"  TOTAL:        {t.total_s:.3f} s  (cpu_ready + gpu_xfer)")


def _suite_baseline(rows: list[LoadTimings]) -> LoadTimings:
    return next((r for r in rows if "full" in r.label.lower()), rows[-1])


def _print_fair_summary(
    rows: list[LoadTimings],
    title: str,
    footnote: str,
    *,
    suite_name: str = "",
) -> None:
    baseline = _suite_baseline(rows)
    base_total = baseline.total_s

    sep = "=" * 175
    print(f"\n{sep}")
    if suite_name:
        print(f"[suite: {suite_name}]")
    print(title)
    print(sep)

    header = (
        f"{'Model':<16} {'Format':<14} {'File(MB)':>8} {'Wt(MB)':>8} {'Params(M)':>9} "
        f"{'disk_read':>10} {'build':>8} {'load_wts':>9} "
        f"{'cpu_ready':>10} {'gpu_xfer':>9} {'TOTAL':>8} {'vs full':>9}"
    )
    print(header)
    print("-" * len(header))

    for t in rows:
        vs = 100.0 * (t.total_s / base_total - 1.0) if base_total > 0 else 0.0
        vs_str = (
            "baseline"
            if "full" in t.label.lower() or t is baseline
            else f"{vs:+.1f}%"
        )
        print(
            f"{t.label:<16} {t.checkpoint_format:<14} {t.file_mb:>8.1f} "
            f"{t.weight_tensor_mb:>8.1f} {t.param_count_m:>9.2f} "
            f"{t.disk_read_s:>9.3f}s {t.build_model_s:>7.3f}s {t.load_weights_s:>8.3f}s "
            f"{t.cpu_ready_s:>9.3f}s {t.gpu_xfer_s:>8.3f}s "
            f"{t.total_s:>7.3f}s {vs_str:>9}"
        )

    print("-" * len(header))
    print("Checkpoints:")
    for t in rows:
        print(f"  {t.label:<16} {t.checkpoint}")
    print(sep)
    print(footnote)


def _print_pruning_load_benefits(rows: list[LoadTimings]) -> None:
    """Where pruning actually wins on load (vs each suite's full state_dict.pth baseline)."""
    deployment = [r for r in rows if r.load_style == "deployment"]
    if not deployment:
        deployment = rows

    baselines = {r.suite: r for r in deployment if "full" in r.label.lower()}
    pruned = [r for r in deployment if r not in baselines.values()]

    sep = "=" * 120
    print(f"\n{sep}")
    print("PRUNING LOAD BENEFITS (deployment — what actually improves)")
    print(sep)
    print(
        "Pruned models use *_full_model.pt (pickled nn.Module with smaller architecture).\n"
        "Full models use *.pth state_dict + build_model + load_checkpoint (different pipeline).\n"
        "TOTAL time is not apples-to-apples across formats; focus on Params, Wt(MB), gpu_xfer,\n"
        "and the companion state_dict weight I/O table below (same torch.load for .pth files)."
    )
    print("-" * len(sep))

    header = (
        f"{'Suite':<8} {'Model':<32} {'Params':>8} {'Δ params':>10} "
        f"{'gpu_xfer':>9} {'Δ gpu':>10} {'TOTAL':>8} {'Δ total*':>10}"
    )
    print(header)
    print("-" * len(header))

    for t in sorted(pruned, key=lambda r: (r.suite, r.label)):
        b = baselines.get(t.suite)
        if not b:
            continue
        dp = 100.0 * (1.0 - t.param_count_m / b.param_count_m) if b.param_count_m else 0
        dg = 100.0 * (1.0 - t.gpu_xfer_s / b.gpu_xfer_s) if b.gpu_xfer_s else 0
        dt = 100.0 * (1.0 - t.total_s / b.total_s) if b.total_s else 0
        print(
            f"{t.suite:<8} {t.label:<32} {t.param_count_m:>7.2f}M {dp:>9.1f}% "
            f"{t.gpu_xfer_s:>8.3f}s {dg:>9.1f}% "
            f"{t.total_s:>7.3f}s {dt:>9.1f}%"
        )

    print("-" * len(header))
    print("* Δ total mixes .pt deserialize vs .pth build+load — use Δ params / Δ gpu for fair claims.")
    print(sep)


def _print_weights_io_comparison(suites: list[BenchmarkSuite]) -> None:
    """Same-step comparison: torch.load only on paired *_state_dict.pth files."""
    sep = "=" * 100
    print(f"\n{sep}")
    print("WEIGHT FILE I/O ONLY — torch.load on *_state_dict.pth (no build, no GPU)")
    print("Fair disk read comparison: pruned vs full state_dict in the same format.")
    print(sep)
    print(f"{'Suite':<8} {'Model':<32} {'File(MB)':>9} {'load(s)':>9} {'vs full':>10}")
    print("-" * len(sep))

    for suite in suites:
        full_sd = suite.full_checkpoint
        t_full, mb_full, _ = measure_weights_file_io(full_sd)
        print(
            f"{suite.name:<8} {'FULL state_dict':<32} {mb_full:>9.1f} {t_full:>8.3f}s {'baseline':>10}"
        )
        for label, pt_path in suite.models:
            sd_path = _companion_state_dict_path(pt_path)
            if not sd_path:
                continue
            t_p, mb_p, _ = measure_weights_file_io(sd_path)
            vs = 100.0 * (1.0 - t_p / t_full) if t_full > 0 else 0
            print(
                f"{suite.name:<8} {label:<32} {mb_p:>9.1f} {t_p:>8.3f}s {vs:>9.1f}%"
            )
    print(sep)


def _print_final_summary(rows: list[LoadTimings], *, load_style: str) -> None:
    """One table: all suites, pruned + original full pretrained checkpoints."""
    if not rows:
        return

    baselines = {}
    for t in rows:
        if "full" in t.label.lower():
            baselines[t.suite] = t.total_s

    sep = "=" * 175
    print(f"\n{sep}")
    print(f"FINAL SUMMARY — all models ({load_style})")
    print(
        "Includes each suite's original full checkpoint from pretrained/: "
        "camera-only-det.pth, lidar-only-det.pth, bevfusion-det.pth"
    )
    print(sep)

    header = (
        f"{'Suite':<8} {'Model':<34} {'Format':<14} {'File':>7} {'Wt':>7} {'Params':>7} "
        f"{'disk':>8} {'build':>7} {'load':>7} "
        f"{'cpu_rdy':>8} {'gpu':>7} {'TOTAL':>7} {'vs full':>10}"
    )
    print(header)
    print("-" * len(header))

    suite_order = {s.name: i for i, s in enumerate(ALL_SUITES)}
    rows_sorted = sorted(
        rows,
        key=lambda r: (suite_order.get(r.suite, 99), 1 if "full" in r.label.lower() else 0, r.label),
    )

    for t in rows_sorted:
        if "full" in t.label.lower():
            vs_str = "baseline"
        elif t.suite in baselines and baselines[t.suite] > 0:
            vs = 100.0 * (t.total_s / baselines[t.suite] - 1.0)
            vs_str = f"{vs:+.1f}%"
        else:
            vs_str = "n/a"

        print(
            f"{t.suite:<8} {t.label:<34} {t.checkpoint_format:<14} "
            f"{t.file_mb:>6.1f}M {t.weight_tensor_mb:>6.1f}M {t.param_count_m:>6.2f}M "
            f"{t.disk_read_s:>7.3f}s {t.build_model_s:>6.3f}s {t.load_weights_s:>6.3f}s "
            f"{t.cpu_ready_s:>7.3f}s {t.gpu_xfer_s:>6.3f}s "
            f"{t.total_s:>6.3f}s {vs_str:>10}"
        )

    print("-" * len(header))
    print("Checkpoints:")
    for t in rows_sorted:
        print(f"  [{t.suite}] {t.label}")
        print(f"         {t.checkpoint}")
    print(sep)


def _run_suite(
    targets: list[tuple[str, str]],
    cfg: Config,
    suite: str,
    load_style: LoadStyle,
    repeats: int,
    shuffle: bool,
) -> list[LoadTimings]:
    order = list(targets)
    if shuffle:
        random.shuffle(order)

    rows: list[LoadTimings] = []
    for label, ckpt in order:
        runs: list[LoadTimings] = []
        for _ in range(repeats):
            try:
                runs.append(
                    measure_load(label, ckpt, cfg, suite=suite, load_style=load_style)
                )
            except Exception as e:
                print(f"\n=== {label} === FAILED: {e}")
                break
        if not runs:
            continue
        t = _median_timings(runs) if repeats > 1 else runs[0]
        rows.append(t)
        _print_row(t)

    # Stable table order: pruned then full
    order_key = {name: i for i, (name, _) in enumerate(targets)}
    rows.sort(key=lambda r: order_key.get(r.label, 999))
    return rows


def parse_args():
    p = argparse.ArgumentParser(description="Fair BEVFusion model load time benchmark.")
    p.add_argument("--config", default=None, help="Override config (default: per suite)")
    p.add_argument("--checkpoint", help="Single checkpoint")
    p.add_argument("--label", default="custom")
    p.add_argument(
        "--suite",
        choices=["camera", "lidar", "fusion", "all"],
        default="all",
        help="Which model family to benchmark (default: all)",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="Run deployment + uniform .pth for selected suite(s)",
    )
    p.add_argument(
        "--deployment-only",
        action="store_true",
        help="Only production paths (.pt pruned, .pth full)",
    )
    p.add_argument(
        "--uniform-pth",
        action="store_true",
        help="Only uniform build_model + load_checkpoint for all .pth files",
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Repeat each model; report median (default 1)",
    )
    p.add_argument(
        "--shuffle",
        action="store_true",
        help="Randomize run order between models (reduces disk cache bias)",
    )
    p.add_argument("--no-warmup", action="store_true")
    return p.parse_args()


def _select_suites(suite_arg: str) -> list[BenchmarkSuite]:
    if suite_arg == "all":
        return list(ALL_SUITES)
    return [SUITE_BY_NAME[suite_arg]]


def _run_suite_for_benchmark(
    suite: BenchmarkSuite,
    cfg_override: Optional[str],
    *,
    run_deployment: bool,
    run_uniform: bool,
    repeats: int,
    shuffle: bool,
) -> tuple[list[LoadTimings], list[LoadTimings]]:
    cfg_path = cfg_override or suite.config
    cfg = load_cfg(cfg_path)
    print(f"\n>>> Suite '{suite.name}' | config: {cfg_path}")
    print(f"    Full baseline: {suite.full_checkpoint}")

    deployment_rows: list[LoadTimings] = []
    uniform_rows: list[LoadTimings] = []

    if run_deployment:
        deployment_rows = _run_suite(
            suite.deployment_targets(),
            cfg,
            suite.name,
            "deployment",
            repeats=repeats,
            shuffle=shuffle,
        )
        if deployment_rows:
            _print_fair_summary(
                deployment_rows,
                f"FAIR SUMMARY — deployment ({suite.name})",
                "cpu_ready = disk_read + build + load_weights. "
                ".pt pruned: deserialize only. Full .pth: build + load_checkpoint.",
                suite_name=suite.name,
            )

    if run_uniform:
        uniform_rows = _run_suite(
            suite.uniform_targets(),
            cfg,
            suite.name,
            "uniform_pth",
            repeats=repeats,
            shuffle=shuffle,
        )
        if uniform_rows:
            _print_fair_summary(
                uniform_rows,
                f"FAIR SUMMARY — uniform .pth ({suite.name})",
                "Every row: build_model + load_checkpoint (same steps). "
                "Pruned .pth into full config: timing only, not valid pruned inference.",
                suite_name=suite.name,
            )

    return deployment_rows, uniform_rows


def main():
    args = parse_args()

    run_deployment = args.deployment_only or not args.uniform_pth
    run_uniform = args.uniform_pth or args.all
    if args.all:
        run_deployment = True
        run_uniform = True
    if args.checkpoint:
        run_deployment = True
        run_uniform = False

    if not args.no_warmup:
        warmup_gpu()

    if args.checkpoint:
        cfg = load_cfg(args.config or DEFAULT_CFG)
        t = measure_load(
            args.label,
            args.checkpoint,
            cfg,
            suite="custom",
            load_style="deployment",
        )
        _print_row(t)
        _print_fair_summary(
            [t],
            "SUMMARY — single checkpoint (deployment)",
            "cpu_ready + gpu_xfer = time to inference-ready on GPU.",
        )
        return

    suites = _select_suites(args.suite)
    all_deployment: list[LoadTimings] = []
    all_uniform: list[LoadTimings] = []

    for suite in suites:
        dep_rows, uni_rows = _run_suite_for_benchmark(
            suite,
            args.config,
            run_deployment=run_deployment,
            run_uniform=run_uniform,
            repeats=args.repeats,
            shuffle=args.shuffle,
        )
        all_deployment.extend(dep_rows)
        all_uniform.extend(uni_rows)

    if len(suites) > 1 or args.suite == "all":
        if all_deployment:
            _print_final_summary(all_deployment, load_style="deployment")
            _print_pruning_load_benefits(all_deployment)
            _print_weights_io_comparison(suites)
        if all_uniform:
            _print_final_summary(all_uniform, load_style="uniform_pth")


if __name__ == "__main__":
    main()
