#!/usr/bin/env python3
"""
Backbone-slimming utility for DETR3D using smaller VoVNet specs.

This does *architecture-level* pruning of the image backbone by swapping
`img_backbone.spec_name` to a smaller VoVNet variant, re-building the model,
and reloading as many weights as possible from the original checkpoint.

Example:
    # From V-99-eSE (full) -> V-57-eSE (medium)
    python tools/pruning/prune_backbone_spec.py \
        projects/configs/detr3d/detr3d_vovnet_gridmask_det_final_trainval_cbgs.py \
        pretrained/detr3d_vovnet_gridmask_det_final_trainval_cbgs.pth \
        --new-spec V-57-eSE \
        --out-ckpt tools/pruning/detr3d_vovnet57_init.pth \
        --out-config projects/configs/detr3d/detr3d_vovnet57_finetune.py

    # From V-99-eSE (full) -> V-39-eSE (smaller)
    python tools/pruning/prune_backbone_spec.py \
        projects/configs/detr3d/detr3d_vovnet_gridmask_det_final_trainval_cbgs.py \
        pretrained/detr3d_vovnet_gridmask_det_final_trainval_cbgs.pth \
        --new-spec V-39-eSE \
        --out-ckpt tools/pruning/detr3d_vovnet39_init.pth \
        --out-config projects/configs/detr3d/detr3d_vovnet39_finetune.py
"""

import argparse
import os

import torch
from mmcv import Config
from mmdet3d.models import build_model


def parse_args():
    p = argparse.ArgumentParser(description='Swap VoVNet backbone spec for DETR3D.')
    p.add_argument('config', help='Original DETR3D config')
    p.add_argument('checkpoint', help='Original DETR3D checkpoint')
    p.add_argument(
        '--new-spec',
        required=True,
        help='New VoVNet spec_name, e.g. V-57-eSE, V-39-eSE, V-19-eSE',
    )
    p.add_argument(
        '--out-ckpt',
        required=True,
        help='Output checkpoint path for the pruned-backbone model',
    )
    p.add_argument(
        '--out-config',
        required=True,
        help='Output finetune config path (.py) referencing the new backbone',
    )
    return p.parse_args()


def maybe_import_plugin(cfg, config_path):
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


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    maybe_import_plugin(cfg, args.config)

    orig_spec = cfg.model['img_backbone'].get('spec_name', None)
    print(f'Original img_backbone.spec_name: {orig_spec}')
    print(f'New img_backbone.spec_name     : {args.new_spec}')

    pruned_cfg = cfg.copy()
    pruned_cfg.model['img_backbone']['spec_name'] = args.new_spec

    # We do not touch FPN in_channels because all VoVNet{19,39,57,99}_eSE share
    # the same stage_out_ch [256, 512, 768, 1024]. If you pick a "slim" spec
    # with different outputs you would also need to override img_neck.in_channels.

    pruned_cfg.model.pretrained = None
    pruned_cfg.model.train_cfg = cfg.model.get('train_cfg', None)
    pruned_cfg.model.test_cfg = cfg.model.get('test_cfg', None)

    model = build_model(pruned_cfg.model, test_cfg=pruned_cfg.get('test_cfg'))
    model.init_weights()

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    state_dict = ckpt.get('state_dict', ckpt)

    print('Loading original checkpoint into pruned-backbone model (strict=False)...')
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f'  missing keys   : {len(missing)}')
    print(f'  unexpected keys: {len(unexpected)}')
    if missing and len(missing) <= 20:
        print('  sample missing:', missing[:20])

    # Save a new checkpoint wrapping the model.state_dict in the usual format
    out_dir = os.path.dirname(args.out_ckpt)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    new_ckpt = {
        'state_dict': model.state_dict(),
        'meta': {'pruned_backbone_from': args.checkpoint, 'new_spec': args.new_spec},
    }
    torch.save(new_ckpt, args.out_ckpt)
    print(f'Saved pruned-backbone checkpoint to {args.out_ckpt}')

    # Write a small finetune config that just overrides the backbone spec
    cfg_rel = os.path.relpath(args.config, os.path.dirname(args.out_config))
    lines = [
        f"_base_ = ['{cfg_rel}']",
        '',
        'plugin = True',
        "plugin_dir = 'projects/mmdet3d_plugin/'",
        "workflow = [('train', 1)]",
        "dist_params = dict(backend='nccl')",
        "checkpoint_config = dict(interval=1)",
        "log_config = dict(interval=50, hooks=[dict(type='TextLoggerHook')])",
        'resume_from = None',
        'auto_resume = False',
        '',
        'model = dict(',
        '    img_backbone=dict(',
        f"        spec_name='{args.new_spec}',",
        '    ),',
        ')',
        '',
    ]
    os.makedirs(os.path.dirname(args.out_config), exist_ok=True)
    with open(args.out_config, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'Saved finetune config to {args.out_config}')


if __name__ == '__main__':
    main()

