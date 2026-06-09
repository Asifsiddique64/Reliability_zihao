#!/usr/bin/env python3
"""
Analyze DETR3D pretrained model to see where parameters live.

Usage (from DETR3D/detr3d):

PYTHONPATH=$PWD:$PYTHONPATH \
python tools/analyze_detr3d_params.py \
  projects/configs/detr3d/detr3d_vovnet_gridmask_det_final_trainval_cbgs.py \
  pretrained/detr3d_vovnet_gridmask_det_final_trainval_cbgs.pth
"""

import argparse
import os
from collections import defaultdict

import torch
from mmcv import Config
from mmdet3d.models import build_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', help='config file')
    parser.add_argument('checkpoint', help='pretrained checkpoint')
    return parser.parse_args()


def maybe_import_plugin(cfg, config_path):
    if hasattr(cfg, 'plugin') and cfg.plugin:
        import importlib
        if hasattr(cfg, 'plugin_dir'):
            module_dir = os.path.dirname(cfg.plugin_dir).split('/')
        else:
            module_dir = os.path.dirname(config_path).split('/')
        module_path = module_dir[0]
        for m in module_dir[1:]:
            module_path = module_path + '.' + m
        importlib.import_module(module_path)


def count_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    maybe_import_plugin(cfg, args.config)

    cfg.model.pretrained = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    model.eval()

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    state_dict = ckpt.get('state_dict', ckpt)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f'Loaded checkpoint: {len(missing)} missing, {len(unexpected)} unexpected keys.')

    total = count_params(model)
    print('\n===== Overall =====')
    print(f'Total trainable params: {total / 1e6:.2f} M')

    blocks = {
        'img_backbone': getattr(model, 'img_backbone', None),
        'img_neck': getattr(model, 'img_neck', None),
        'pts_bbox_head': getattr(model, 'pts_bbox_head', None),
    }

    print('\n===== High-level blocks =====')
    for name, m in blocks.items():
        if m is None:
            continue
        n = count_params(m)
        print(f'{name:15s}: {n / 1e6:8.2f} M ({100.0 * n / total:5.1f} % of total)')

    head = blocks.get('pts_bbox_head', None)
    if head is not None:
        print('\n===== pts_bbox_head breakdown =====')
        sub_counts = defaultdict(int)
        for full_name, module in head.named_modules():
            if full_name.startswith('transformer'):
                key = 'transformer'
            elif full_name.startswith('cls_branches'):
                key = 'cls_branches'
            elif full_name.startswith('reg_branches'):
                key = 'reg_branches'
            else:
                continue
            sub_counts[key] += count_params(module)

        for k, v in sub_counts.items():
            print(f'head.{k:12s}: {v / 1e6:8.2f} M ({100.0 * v / total:5.1f} % of total)')

        if hasattr(head, 'transformer') and hasattr(head.transformer, 'decoder'):
            print('\n===== Transformer decoder layers =====')
            dec = head.transformer.decoder
            layer_params = []
            for i, layer in enumerate(dec.layers):
                n = count_params(layer)
                layer_params.append(n)
                print(f'decoder.layer[{i}]: {n / 1e6:6.2f} M ({100.0 * n / total:5.1f} % of total)')
            if layer_params:
                print(f'Per-layer avg: {sum(layer_params)/len(layer_params)/1e6:.2f} M')

    print('\n===== Top 20 largest submodules =====')
    sub_list = []
    for name, m in model.named_modules():
        if not any(p.requires_grad for p in m.parameters(recurse=False)):
            continue
        n = count_params(m)
        sub_list.append((n, name))
    sub_list.sort(reverse=True)
    for n, name in sub_list[:20]:
        print(f'{name:60s}: {n / 1e6:8.2f} M ({100.0 * n / total:5.1f} %)')


if __name__ == '__main__':
    main()

