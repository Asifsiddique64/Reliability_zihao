#!/usr/bin/env python
"""Evaluate a BEVFusion model: .pt (full/pruned) or .pth (state_dict) + optional fine-tuned .pth.

This script mirrors `tools/test.py` but:
  - First argument: .pt (full model, e.g. pruned architecture) or .pth (state_dict;
    model is built from config and weights loaded).
  - Optionally: --checkpoint loads another .pth state_dict on top (e.g. fine-tuned weights).

Usage examples (NuScenes mini, bbox eval):

1) Evaluate pruned baseline (no fine-tuning yet):

    python tools/compression/pruning/structured/eval_pruned_structured.py \
        configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \
        pretrained/tp_cam_50pct_full_model.pt \
        --eval bbox \
        --cfg-options \
            data.test.dataset_root=data/nuscenes_mini \
            data.test.ann_file=data/nuscenes_mini/nuscenes_infos_val.pkl

2) Evaluate fine-tuned structured-pruned model (use FULL .pt + FT state_dict .pth):

    python tools/compression/pruning/structured/eval_pruned_structured.py \
        configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml \
        pretrained/tp_cam_50pct_full_model.pt \
        --checkpoint runs/run-xxxx/best_object_map_epoch_4.pth \
        --eval bbox ...

3) Evaluate using a .pth state_dict (model built from config, same architecture):

    python tools/compression/pruning/structured/eval_pruned_structured.py \
        configs/nuscenes/det/transfusion/secfpn/lidar/voxelnet_0p075.yaml \
        pretrained/lidar-only-det.pth \
        --eval bbox ...
"""

import argparse
import os
import time
import warnings
from typing import Tuple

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


class NeckWithAdapter(nn.Module):
    """Wraps pruned neck and projects its output back to expected_channels (e.g. 256).

    This matches the class used in prune_structured_camera_and_neck.py so that
    torch.load can unpickle cam+neck pruned full-model .pt checkpoints.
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a structured-pruned BEVFusion model (.pt + optional .pth)",
    )
    parser.add_argument("config", help="config file path (same as training)")
    parser.add_argument(
        "checkpoint_or_model",
        help=(
            "Checkpoint or full model: .pt (full pruned model) or .pth (state_dict; "
            "model is built from config and weights loaded)."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        help=(
            "Optional fine-tuned checkpoint (.pth state_dict). "
            "If provided, its weights are loaded into the pruned model before eval."
        ),
    )
    parser.add_argument("--out", help="output result file in pickle format")
    parser.add_argument(
        "--fuse-conv-bn",
        action="store_true",
        help="Whether to fuse conv and bn for slightly faster inference",
    )
    parser.add_argument(
        "--format-only",
        action="store_true",
        help="Format the output results without evaluation (e.g. for submission)",
    )
    parser.add_argument(
        "--eval",
        type=str,
        nargs="+",
        help='evaluation metrics, e.g., "bbox"',
    )
    parser.add_argument("--show", action="store_true", help="show results")
    parser.add_argument("--show-dir", help="directory where results will be saved")
    parser.add_argument(
        "--gpu-collect",
        action="store_true",
        help="whether to use gpu to collect results.",
    )
    parser.add_argument(
        "--tmpdir",
        help="tmp directory used for collecting results from multiple workers",
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="whether to set deterministic options for CUDNN backend.",
    )
    parser.add_argument(
        "--cfg-options",
        nargs="+",
        action=DictAction,
        help=(
            "override some settings in the used config, the key-value pair "
            "in xxx=yyy format will be merged into config file. If the value to "
            'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
            'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
            "Note that the quotation marks are necessary and that no white space "
            "is allowed."
        ),
    )
    parser.add_argument(
        "--options",
        nargs="+",
        action=DictAction,
        help=(
            "custom options for evaluation, the key-value pair in xxx=yyy "
            "format will be kwargs for dataset.evaluate() (deprecated, "
            "use --eval-options instead)."
        ),
    )
    parser.add_argument(
        "--eval-options",
        nargs="+",
        action=DictAction,
        help=(
            "custom options for evaluation, the key-value pair in xxx=yyy "
            "format will be kwargs for dataset.evaluate()."
        ),
    )
    parser.add_argument(
        "--launcher",
        choices=["none", "pytorch", "slurm", "mpi"],
        default="none",
        help="job launcher",
    )
    parser.add_argument(
        "--measure-perf",
        action="store_true",
        help="Measure latency / peak GPU memory / (optionally) FLOPs on a single batch before evaluation.",
    )
    parser.add_argument(
        "--measure-flops",
        action="store_true",
        help="Attempt to estimate FLOPs using fvcore on a single batch (requires fvcore installed).",
    )
    parser.add_argument("--local_rank", type=int, default=0)
    args = parser.parse_args()

    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)

    if args.options and args.eval_options:
        raise ValueError(
            "--options and --eval-options cannot be both specified; "
            "--options is deprecated in favor of --eval-options"
        )
    if args.options:
        warnings.warn("--options is deprecated in favor of --eval-options")
        args.eval_options = args.options

    return args


def _is_state_dict_checkpoint(ckpt) -> bool:
    """True if ckpt looks like a state_dict checkpoint (.pth)."""
    if not isinstance(ckpt, dict):
        return False
    if "state_dict" in ckpt:
        return True
    if len(ckpt) == 0:
        return False
    return all(isinstance(v, torch.Tensor) for v in ckpt.values())


def _load_model_and_meta(path: str, cfg=None) -> Tuple[nn.Module, dict]:
    """Load model from .pt (full model) or .pth (state_dict). Returns (model, meta).

    - .pt: file contains nn.Module (under key 'model' or as top-level). Used for
      pruned models whose architecture changed.
    - .pth: file contains state_dict (under key 'state_dict' or as dict of tensors).
      Model is built from config and weights loaded. Use for unpruned or
      same-architecture checkpoints.
    """
    ckpt = torch.load(path, map_location="cpu")

    # Full model: dict with "model" or top-level is nn.Module
    if isinstance(ckpt, dict) and "model" in ckpt:
        model = ckpt["model"]
        meta = ckpt.get("meta", {})
        if not isinstance(model, nn.Module):
            raise TypeError(f"Expected nn.Module in {path} under 'model', got {type(model)}")
        return model, meta
    if isinstance(ckpt, nn.Module):
        return ckpt, {}

    # State_dict: build from config and load weights
    if _is_state_dict_checkpoint(ckpt):
        if cfg is None:
            raise ValueError(
                "When passing a .pth state_dict checkpoint, config must be available. "
                "This path builds the model from config then loads the state_dict."
            )
        model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
        state_dict = ckpt.get("state_dict", ckpt)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print(
                f"[eval_pruned_structured] load_state_dict(strict=False): "
                f"{len(missing)} missing, {len(unexpected)} unexpected keys."
            )
        meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
        return model, meta

    raise TypeError(
        f"Unrecognized checkpoint format in {path}: expected .pt (full model with "
        "'model' key or nn.Module) or .pth (state_dict)."
    )


def _load_finetuned_state_dict(
    model: nn.Module, ckpt_path: str, meta: dict
) -> dict:
    """Load fine-tuned state_dict into pruned model (strict=False), return merged meta."""
    ft = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ft, dict) and "state_dict" in ft:
        state_dict = ft["state_dict"]
        meta_ft = ft.get("meta", {})
    elif isinstance(ft, dict):
        # Heuristic: treat tensor entries as state_dict
        state_dict = {k: v for k, v in ft.items() if isinstance(v, torch.Tensor)}
        meta_ft = ft.get("meta", {})
    else:
        raise TypeError(
            f"Expected dict checkpoint for fine-tuned state_dict, got {type(ft)}"
        )
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(
            f"[eval_pruned_structured] load_state_dict(strict=False): "
            f"{len(missing)} missing, {len(unexpected)} unexpected keys."
        )
    meta_combined = {**meta, **meta_ft}
    return meta_combined


def measure_performance(model, data_loader, measure_flops: bool = False):
    """Measure end-to-end and pure-GPU latency, peak GPU memory, and optionally FLOPs on one batch."""
    if not torch.cuda.is_available():
        print("[perf] CUDA not available; skipping latency/memory/FLOPs measurement.")
        return

    device = torch.device("cuda")
    model = model.to(device)
    model.eval()

    # Get a single batch
    data_iter = iter(data_loader)
    try:
        data = next(data_iter)
    except StopIteration:
        print("[perf] Empty dataloader; skipping measurement.")
        return

    # Scatter to GPU like single_gpu_test (mmcv.scatter expects GPU indices, not torch.device)
    data_gpu = scatter(data, [torch.cuda.current_device()])[0]

    # Warm-up
    with torch.no_grad():
        _ = model(return_loss=False, rescale=True, **data_gpu)
    torch.cuda.synchronize()

    # Reset memory stats
    torch.cuda.reset_peak_memory_stats(device)

    # Measure latency
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    t0 = time.perf_counter()
    start_event.record()
    with torch.no_grad():
        _ = model(return_loss=False, rescale=True, **data_gpu)
    end_event.record()
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    gpu_ms = start_event.elapsed_time(end_event)
    e2e_ms = (t1 - t0) * 1000.0
    max_mem_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)

    print(f"[perf] End-to-end latency (1 batch): {e2e_ms:.2f} ms")
    print(f"[perf] Pure GPU latency (forward only): {gpu_ms:.2f} ms")
    print(f"[perf] Peak GPU memory: {max_mem_mb:.1f} MB")

    if measure_flops:
        try:
            from fvcore.nn import FlopCountAnalysis

            # Wrap BEVFusion so that FlopCountAnalysis sees an nn.Module that
            # takes a single positional argument (the batch dict).
            class _Wrapper(nn.Module):
                def __init__(self, m):
                    super().__init__()
                    self.m = m

                def forward(self, batch):
                    return self.m(return_loss=False, rescale=True, **batch)

            wrapped = _Wrapper(model)
            flops_analyzer = FlopCountAnalysis(wrapped, (data_gpu,))
            total_flops = flops_analyzer.total()
            # Show GFLOPs for the single batch
            gflops = total_flops / 1e9
            print(f"[perf] Approx FLOPs (single batch forward): {gflops:.2f} GFLOPs")
        except Exception as e:
            print(f"[perf] FLOPs estimation skipped (fvcore missing or error: {e})")


def main():
    args = parse_args()
    dist.init()

    torch.backends.cudnn.benchmark = True
    torch.cuda.set_device(dist.local_rank())

    assert args.out or args.eval or args.format_only or args.show or args.show_dir, (
        "Please specify at least one operation (save/eval/format/show the "
        'results / save the results) with the argument "--out", "--eval", '
        '"--format-only", "--show" or "--show-dir".'
    )

    if args.eval and args.format_only:
        raise ValueError("--eval and --format_only cannot be both specified")

    if args.out is not None and not args.out.endswith((".pkl", ".pickle")):
        raise ValueError("The output file must be a pkl file.")

    # Load config (torchpack-style)
    configs.load(args.config, recursive=True)
    cfg = Config(recursive_eval(configs), filename=args.config)

    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    if cfg.get("cudnn_benchmark", False):
        torch.backends.cudnn.benchmark = True

    # Ensure we don't build/load a model from cfg; we'll use the pruned .pt model instead.
    cfg.model.pretrained = None
    cfg.model.train_cfg = None

    # Build dataset and dataloader (same as tools/test.py)
    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop("samples_per_gpu", 1)
        if samples_per_gpu > 1:
            cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max(
            [ds_cfg.pop("samples_per_gpu", 1) for ds_cfg in cfg.data.test]
        )
        if samples_per_gpu > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    distributed = True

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

    # Load model: .pt (full model) or .pth (state_dict; build from config)
    model, meta = _load_model_and_meta(args.checkpoint_or_model, cfg=cfg)

    # Optionally load fine-tuned weights (.pth state_dict)
    if args.checkpoint is not None:
        meta = _load_finetuned_state_dict(model, args.checkpoint, meta)

    # FP16 / fuse conv-bn as needed
    fp16_cfg = cfg.get("fp16", None)
    if fp16_cfg is not None:
        from mmcv.runner import wrap_fp16_model

        wrap_fp16_model(model)
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)

    # Set classes from checkpoint meta if present, else from dataset
    if "CLASSES" in meta:
        model.CLASSES = meta["CLASSES"]
    else:
        model.CLASSES = dataset.CLASSES

    # Optional one-batch performance measurement (rank 0 only, before wrapping DDP)
    rank, _ = get_dist_info()
    if rank == 0 and args.measure_perf:
        measure_performance(model, data_loader, measure_flops=args.measure_flops)

    if not distributed:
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
            # remove EvalHook-only keys
            for key in [
                "interval",
                "tmpdir",
                "start",
                "gpu_collect",
                "save_best",
                "rule",
            ]:
                eval_kwargs.pop(key, None)
            eval_kwargs.update(dict(metric=args.eval, **kwargs))
            print(dataset.evaluate(outputs, **eval_kwargs))


if __name__ == "__main__":
    main()

