#!/usr/bin/env python3

"""
torchpack dist-run -np 1 python /scratch/bevfusion_test_matched.py \
  configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml \
  pretrained/camera-only-det.pth \
  --eval bbox \
  --matched-eval \
  --cfg-options \
  data.test.ann_file=/scratch/Modified_datasets/unreliable_dataset/val_encoder_eval_6k/pkls/camera_only/val_eval_6k_camera_original.pkl \
  data.test.dataset_root=/scratch/Nuscenes/
"""

import argparse
import os
import warnings

import mmcv
import torch
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import get_dist_info, load_checkpoint, wrap_fp16_model
from mmdet.apis import multi_gpu_test, set_random_seed
from mmdet.datasets import replace_ImageToTensor
from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import recursive_eval
from torchpack import distributed as dist
from torchpack.utils.config import configs


def parse_args():
    parser = argparse.ArgumentParser(description="MMDet test/eval with optional matched-token nuScenes eval")
    parser.add_argument("config", help="test config file path")
    parser.add_argument("checkpoint", help="checkpoint file")
    parser.add_argument("--out", help="output result file in pickle format")
    parser.add_argument("--fuse-conv-bn", action="store_true", help="fuse conv and bn for faster inference")
    parser.add_argument("--format-only", action="store_true", help="format results without evaluation")
    parser.add_argument("--eval", type=str, nargs="+", help='evaluation metrics, e.g. "bbox"')
    parser.add_argument("--show", action="store_true", help="show results")
    parser.add_argument("--show-dir", help="directory where results will be saved")
    parser.add_argument("--gpu-collect", action="store_true", help="use gpu to collect results")
    parser.add_argument("--tmpdir", help="tmp dir for collecting results from multiple workers")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--deterministic", action="store_true", help="set deterministic CUDNN backend options")
    parser.add_argument(
        "--cfg-options",
        nargs="+",
        action=DictAction,
        help="override config settings, e.g. key=value",
    )
    parser.add_argument(
        "--eval-options",
        nargs="+",
        action=DictAction,
        help="custom options passed to dataset.evaluate()",
    )
    parser.add_argument(
        "--options",
        nargs="+",
        action=DictAction,
        help="deprecated alias of --eval-options",
    )
    parser.add_argument("--launcher", choices=["none", "pytorch", "slurm", "mpi"], default="none", help="launcher")
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument(
        "--matched-eval",
        action="store_true",
        help=(
            "For nuScenes only: if token-set mismatch happens (subset ann_file), "
            "filter GT to predicted sample tokens and evaluate on intersection."
        ),
    )
    args = parser.parse_args()

    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)

    if args.options and args.eval_options:
        raise ValueError("--options and --eval-options cannot both be set.")
    if args.options:
        warnings.warn("--options is deprecated in favor of --eval-options")
        args.eval_options = args.options
    return args


def _matched_nuscenes_eval_single(dataset, result_file: str):
    """
    Patch nuScenes eval loader functions so GT is filtered to prediction tokens.
    This avoids the strict token-set assertion for subset evaluation.
    """
    # Imported inside to keep standard path untouched unless needed.
    import nuscenes.eval.detection.evaluate as det_eval_mod

    original_load_prediction = det_eval_mod.load_prediction
    original_load_gt = det_eval_mod.load_gt
    holder = {"pred_tokens": set()}

    def load_prediction_patched(*args, **kwargs):
        pred_boxes, meta = original_load_prediction(*args, **kwargs)
        holder["pred_tokens"] = set(pred_boxes.sample_tokens)
        return pred_boxes, meta

    def load_gt_patched(*args, **kwargs):
        gt_boxes = original_load_gt(*args, **kwargs)
        keep = holder["pred_tokens"]
        if keep:
            gt_boxes.boxes = {k: v for k, v in gt_boxes.boxes.items() if k in keep}
        return gt_boxes

    det_eval_mod.load_prediction = load_prediction_patched
    det_eval_mod.load_gt = load_gt_patched
    try:
        return dataset._evaluate_single(result_file)
    finally:
        det_eval_mod.load_prediction = original_load_prediction
        det_eval_mod.load_gt = original_load_gt


def _matched_nuscenes_eval(dataset, outputs, eval_kwargs):
    result_files, tmp_dir = dataset.format_results(outputs, **eval_kwargs)
    try:
        if isinstance(result_files, dict):
            merged = {}
            for _, file_path in result_files.items():
                merged.update(_matched_nuscenes_eval_single(dataset, file_path))
            return merged
        return _matched_nuscenes_eval_single(dataset, result_files)
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


def main():
    args = parse_args()
    dist.init()
    torch.backends.cudnn.benchmark = True
    torch.cuda.set_device(dist.local_rank())

    assert args.out or args.eval or args.format_only or args.show or args.show_dir, (
        "Specify at least one operation with --out/--eval/--format-only/--show/--show-dir"
    )
    if args.eval and args.format_only:
        raise ValueError("--eval and --format-only cannot both be set")
    if args.out is not None and not args.out.endswith((".pkl", ".pickle")):
        raise ValueError("--out must end with .pkl/.pickle")

    configs.load(args.config, recursive=True)
    cfg = Config(recursive_eval(configs), filename=args.config)
    print(cfg)

    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    if cfg.get("cudnn_benchmark", False):
        torch.backends.cudnn.benchmark = True

    cfg.model.pretrained = None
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

    cfg.model.train_cfg = None
    raw_ckpt = torch.load(args.checkpoint, map_location="cpu")
    if isinstance(raw_ckpt, dict) and "model" in raw_ckpt and isinstance(raw_ckpt["model"], torch.nn.Module):
        model = raw_ckpt["model"]
        checkpoint = raw_ckpt
    else:
        model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
        checkpoint = load_checkpoint(model, args.checkpoint, map_location="cpu")

    fp16_cfg = cfg.get("fp16", None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)

    if "CLASSES" in checkpoint.get("meta", {}):
        model.CLASSES = checkpoint["meta"]["CLASSES"]
    else:
        model.CLASSES = dataset.CLASSES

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

    rank, _ = get_dist_info()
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

            if args.matched_eval:
                try:
                    print(dataset.evaluate(outputs, **eval_kwargs))
                except AssertionError as e:
                    if "Samples in split doesn't match samples in predictions" not in str(e):
                        raise
                    print("\n[matched-eval] Token mismatch detected; evaluating on prediction/GT intersection.")
                    print(_matched_nuscenes_eval(dataset, outputs, kwargs))
            else:
                print(dataset.evaluate(outputs, **eval_kwargs))


if __name__ == "__main__":
    main()
