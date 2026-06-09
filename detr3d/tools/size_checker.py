#!/usr/bin/env python3
"""
Inspect an MMDetection3D model: architecture + parameter counts + checkpoint size.

Usage (from DETR3D/detr3d):

PYTHONPATH=$PWD:$PYTHONPATH \
python tools/inspect_model.py \
  projects/configs/detr3d/detr3d_vovnet_gridmask_det_final_trainval_cbgs.py \
  pretrained/detr3d_vovnet_gridmask_det_final_trainval_cbgs.pth
"""

import argparse
import os
from collections import OrderedDict

import torch
from mmcv import Config
from mmdet3d.models import build_model


def parse_args():
    ap = argparse.ArgumentParser(description='Inspect MMDet3D model + checkpoint.')
    ap.add_argument('config', help='Config file path')
    ap.add_argument('checkpoint', help='Checkpoint (.pth) path')
    ap.add_argument(
        '--max-submodules',
        type=int,
        default=30,
        help='Print top-N submodules by parameter count (default: 30)',
    )
    return ap.parse_args()


def maybe_import_plugin(cfg, config_path):
    # Same plugin loading logic as tools/train.py and tools/test.py
    if hasattr(cfg, 'plugin') and cfg.plugin:
        import importlib
        if hasattr(cfg, 'plugin_dir'):
            plugin_dir = cfg.plugin_dir
            module_dir = os.path.dirname(plugin_dir).split('/')
        else:
            module_dir = os.path.dirname(config_path).split('/')
        module_path = module_dir[0]
        for m in module_dir[1:]:
            module_path = module_path + '.' + m
        importlib.import_module(module_path)


def count_params(module, trainable_only=True):
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())


def human_bytes(n_bytes):
    for unit in ['B', 'KB', 'MB', 'GB']:
        if n_bytes < 1024:
            return f'{n_bytes:.2f} {unit}'
        n_bytes /= 1024
    return f'{n_bytes:.2f} TB'


def main():
    args = parse_args()

    # 1. Config + plugin imports
    cfg = Config.fromfile(args.config)
    maybe_import_plugin(cfg, args.config)

    # 2. Build model (without pretrain inside cfg) and load checkpoint
    cfg.model.pretrained = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    model.eval()

    print('==> Loading checkpoint')
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    else:
        state_dict = ckpt

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f'Loaded state_dict: {len(missing)} missing, {len(unexpected)} unexpected keys.')

    # 3. Checkpoint file size
    if os.path.isfile(args.checkpoint):
        fsize = os.path.getsize(args.checkpoint)
        print(f'\nCheckpoint file: {args.checkpoint}')
        print(f'  Size on disk: {human_bytes(fsize)}')
    else:
        print(f'\nCheckpoint file not found on disk: {args.checkpoint}')

    # 4. Overall param counts
    total_trainable = count_params(model, trainable_only=True)
    total_all = count_params(model, trainable_only=False)
    print('\n===== Overall parameters =====')
    print(f'Trainable params: {total_trainable:,d} ({total_trainable/1e6:.2f} M)')
    print(f'All params      : {total_all:,d} ({total_all/1e6:.2f} M)')
    print(f'Approx FP32 weight memory (trainable only): {human_bytes(total_trainable * 4)}')

    # 5. Top-level module breakdown (children of the main model)
    print('\n===== Top-level modules (direct children of model) =====')
    top_counts = OrderedDict()
    for name, module in model.named_children():
        n = count_params(module, trainable_only=True)
        top_counts[name] = n
    for name, n in top_counts.items():
        pct = 100.0 * n / total_trainable if total_trainable > 0 else 0.0
        print(f'{name:20s}: {n/1e6:8.2f} M ({pct:5.1f} % of trainable)')

    # 6. Top-N submodules by param count (model-wide)
    print(f'\n===== Top {args.max_submodules} submodules by trainable params =====')
    sub_list = []
    for name, module in model.named_modules():
        # Skip the root module, we show children separately
        if name == '':
            continue
        n = count_params(module, trainable_only=True)
        if n == 0:
            continue
        sub_list.append((n, name))
    sub_list.sort(reverse=True)
    for n, name in sub_list[: args.max_submodules]:
        pct = 100.0 * n / total_trainable if total_trainable > 0 else 0.0
        print(f'{name:60s}: {n/1e6:8.2f} M ({pct:5.1f} %)')

    # 7. Short architecture summary
    print('\n===== Model architecture (truncated) =====')
    # Only print one level deep to avoid huge dumps
    for name, module in model.named_children():
        print(f'{name}: {module.__class__.__name__}')
        # show its immediate children types
        for sub_name, sub_module in list(module.named_children())[:5]:
            print(f'  └─ {sub_name}: {sub_module.__class__.__name__}')
        if len(list(module.named_children())) > 5:
            print('  └─ ...')

    print('\nDone.')


if __name__ == '__main__':
    main()