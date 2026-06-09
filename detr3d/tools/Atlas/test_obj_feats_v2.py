#!/usr/bin/env python3
# Copyright (c) OpenMMLab. All rights reserved.
"""
Run DETR3D inference and save a results pkl that contains object-level features
(decoder query embeddings) ALIGNED 1:1 with each detection.

Thin wrapper around tools/test.py.  Differences:
  * after the plugin is imported, it also imports tools/Atlas/detr3d_obj_feats_v2.py
    (registers Detr3D_V2 / Detr3DHeadV2 / NMSFreeCoderV2), and
  * it forces the model/head/coder types to those v2 classes so the saved
    obj_feats line up with the emitted boxes (see detr3d_obj_feats_v2.py).

Results are written with the same streamed format ("D3D1" magic) that
tools/test.py uses, so they remain large-file friendly and are read directly by
tools/Atlas/export_atlas_10k_v2.py.  No existing project file is modified.

Examples
--------
Single GPU:
  PYTHONPATH=$PWD:$PYTHONPATH \\
  python3 tools/Atlas/test_obj_feats_v2.py \\
      projects/configs/detr3d/detr3d_vovnet_gridmask_det_final_trainval_cbgs.py \\
      pretrained/detr3d_vovnet.pth \\
      --out tools/Atlas/Results/results_detr3d_vovnet_feat.pkl \\
      --cfg-options data.test.ann_file=/scratch/Nuscenes/nuscenes_infos_10k.pkl \\
        data_root=/scratch/Nuscenes data.test.data_root=/scratch/Nuscenes

Distributed (2 GPUs), mirrors your dist_test.sh command:
  bash tools/Atlas/dist_test_obj_feats_v2.sh \\
      projects/configs/detr3d/detr3d_vovnet_gridmask_det_final_trainval_cbgs.py \\
      pretrained/detr3d_vovnet.pth 2 \\
      --out tools/Atlas/Results/results_detr3d_vovnet_feat.pkl \\
      --cfg-options data_root=/scratch/Nuscenes data.test.data_root=/scratch/Nuscenes \\
        data.test.ann_file=/scratch/Nuscenes/nuscenes_infos_10k.pkl \\
        data.samples_per_gpu=1 data.workers_per_gpu=8
"""
import argparse
import gc
import os
import pickle
import struct
import sys

import torch
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                         wrap_fp16_model)

from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet.apis import multi_gpu_test, set_random_seed
from mmdet.datasets import replace_ImageToTensor

# Streamed-pkl magic (must match tools/test.py and export_atlas_10k_v2.py).
_STREAMED_PKL_MAGIC = b'D3D1'

# Make tools/Atlas importable so we can register the v2 classes.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)


def _dump_results_streamed(outputs, path):
    """Write results one-by-one to avoid 2x memory for large obj_feats."""
    with open(path, 'wb') as f:
        f.write(_STREAMED_PKL_MAGIC)
        f.write(struct.pack('<I', len(outputs)))
        for item in outputs:
            b = pickle.dumps(item, protocol=pickle.HIGHEST_PROTOCOL)
            f.write(struct.pack('<I', len(b)))
            f.write(b)


def parse_args():
    parser = argparse.ArgumentParser(
        description='DETR3D test that also saves aligned object-level features')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--out', help='output result file in pickle format')
    parser.add_argument(
        '--fuse-conv-bn', action='store_true',
        help='Whether to fuse conv and bn (slightly faster inference).')
    parser.add_argument(
        '--detector-type', default='Detr3D_V2',
        help='Registered detector type (default: Detr3D_V2).')
    parser.add_argument(
        '--head-type', default='Detr3DHeadV2',
        help='Registered head type (default: Detr3DHeadV2).')
    parser.add_argument(
        '--coder-type', default='NMSFreeCoderV2',
        help='Registered bbox coder type (default: NMSFreeCoderV2).')
    parser.add_argument('--eval', type=str, nargs='+',
                        help='evaluation metrics, e.g. "bbox".')
    parser.add_argument('--format-only', action='store_true')
    parser.add_argument('--show', action='store_true')
    parser.add_argument('--show-dir')
    parser.add_argument('--gpu-collect', action='store_true')
    parser.add_argument('--tmpdir')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    parser.add_argument('--eval-options', nargs='+', action=DictAction)
    parser.add_argument(
        '--launcher', choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none', help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def main():
    args = parse_args()

    assert args.out or args.eval or args.format_only or args.show \
        or args.show_dir, \
        ('Please specify at least one operation (save/eval/format/show) with '
         '"--out", "--eval", "--format-only", "--show" or "--show-dir".')

    if args.out is not None and not args.out.endswith(('.pkl', '.pickle')):
        raise ValueError('The output file must be a pkl file.')

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])

    # import modules from plugin/xx, registry will be updated
    if hasattr(cfg, 'plugin') and cfg.plugin:
        import importlib
        if hasattr(cfg, 'plugin_dir'):
            _module_dir = os.path.dirname(cfg.plugin_dir).split('/')
            _module_path = _module_dir[0]
            for m in _module_dir[1:]:
                _module_path = _module_path + '.' + m
            print(_module_path)
            importlib.import_module(_module_path)
        else:
            _module_dir = os.path.dirname(args.config).split('/')
            _module_path = _module_dir[0]
            for m in _module_dir[1:]:
                _module_path = _module_path + '.' + m
            print(_module_path)
            importlib.import_module(_module_path)

    # Register the aligned v2 classes AFTER the plugin, then point the config at
    # them so the saved obj_feats match the detections.
    import detr3d_obj_feats_v2  # noqa: F401  (registers the v2 classes)
    if args.detector_type:
        print(f'Overriding model.type -> {args.detector_type}')
        cfg.model.type = args.detector_type
    if args.head_type:
        print(f'Overriding pts_bbox_head.type -> {args.head_type}')
        cfg.model.pts_bbox_head.type = args.head_type
    if args.coder_type:
        print(f'Overriding pts_bbox_head.bbox_coder.type -> {args.coder_type}')
        cfg.model.pts_bbox_head.bbox_coder.type = args.coder_type

    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    cfg.model.pretrained = None
    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop('samples_per_gpu', 1)
        if samples_per_gpu > 1:
            cfg.data.test.pipeline = replace_ImageToTensor(
                cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max(
            [ds_cfg.pop('samples_per_gpu', 1) for ds_cfg in cfg.data.test])
        if samples_per_gpu > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)

    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=distributed,
        shuffle=False)

    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)
    if 'CLASSES' in checkpoint.get('meta', {}):
        model.CLASSES = checkpoint['meta']['CLASSES']
    else:
        model.CLASSES = dataset.CLASSES
    if 'PALETTE' in checkpoint.get('meta', {}):
        model.PALETTE = checkpoint['meta']['PALETTE']
    elif hasattr(dataset, 'PALETTE'):
        model.PALETTE = dataset.PALETTE

    if not distributed:
        model = MMDataParallel(model, device_ids=[0])
        outputs = single_gpu_test(model, data_loader, args.show, args.show_dir)
    else:
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False)
        outputs = multi_gpu_test(model, data_loader, args.tmpdir,
                                 args.gpu_collect)

    rank, _ = get_dist_info()
    if rank == 0:
        if args.out:
            print(f'\nwriting results to {args.out}')
            out_dir = os.path.dirname(args.out)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _dump_results_streamed(outputs, args.out)
        kwargs = {} if args.eval_options is None else args.eval_options
        if args.format_only:
            dataset.format_results(outputs, **kwargs)
        if args.eval:
            eval_kwargs = cfg.get('evaluation', {}).copy()
            for key in [
                    'interval', 'tmpdir', 'start', 'gpu_collect', 'save_best',
                    'rule'
            ]:
                eval_kwargs.pop(key, None)
            eval_kwargs.update(dict(metric=args.eval, **kwargs))
            print(dataset.evaluate(outputs, **eval_kwargs))


if __name__ == '__main__':
    main()
