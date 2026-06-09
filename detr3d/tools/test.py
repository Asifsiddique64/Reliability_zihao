# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import gc
import mmcv
import os
import pickle
import struct
import time
import torch
import warnings

# Magic for streamed result format (avoids 2x RAM during dump of large obj_feats)
_STREAMED_PKL_MAGIC = b'D3D1'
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


def _dump_results_streamed(outputs, path):
    """Write results one-by-one to avoid 2x memory (no full-list pickle buffer)."""
    with open(path, 'wb') as f:
        f.write(_STREAMED_PKL_MAGIC)
        f.write(struct.pack('<I', len(outputs)))
        for item in outputs:
            b = pickle.dumps(item, protocol=pickle.HIGHEST_PROTOCOL)
            f.write(struct.pack('<I', len(b)))
            f.write(b)


def parse_args():
    parser = argparse.ArgumentParser(
        description='MMDet test (and eval) a model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--out', help='output result file in pickle format')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Whether to fuse conv and bn, this will slightly increase'
        'the inference speed')
    parser.add_argument(
        '--format-only',
        action='store_true',
        help='Format the output results without perform evaluation. It is'
        'useful when you want to format the result to a specific format and '
        'submit it to the test server')
    parser.add_argument(
        '--eval',
        type=str,
        nargs='+',
        help='evaluation metrics, which depends on the dataset, e.g., "bbox",'
        ' "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC')
    parser.add_argument('--show', action='store_true', help='show results')
    parser.add_argument(
        '--show-dir', help='directory where results will be saved')
    parser.add_argument(
        '--gpu-collect',
        action='store_true',
        help='whether to use gpu to collect results.')
    parser.add_argument(
        '--tmpdir',
        help='tmp directory used for collecting results from multiple '
        'workers, available when gpu-collect is not specified')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function (deprecate), '
        'change to --eval-options instead.')
    parser.add_argument(
        '--eval-options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument(
        '--measure-perf',
        dest='measure_perf',
        action='store_true',
        default=True,
        help='Print one-batch EtE latency, GPU forward time, peak GPU memory, '
        'number of camera images, and input image resolution / img_metas scale '
        '(default: on).')
    parser.add_argument(
        '--no-measure-perf',
        dest='measure_perf',
        action='store_false',
        help='Disable --measure-perf.')
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    if args.options and args.eval_options:
        raise ValueError(
            '--options and --eval-options cannot be both specified, '
            '--options is deprecated in favor of --eval-options')
    if args.options:
        warnings.warn('--options is deprecated in favor of --eval-options')
        args.eval_options = args.options
    return args


def _tensor_from_img_entry(img_entry):
    """Unwrap mmcv DataContainer / nested structure to a torch.Tensor."""
    t = img_entry
    for _ in range(4):
        if t is None:
            return None
        if hasattr(t, 'data'):
            t = t.data
        elif isinstance(t, (list, tuple)) and len(t) > 0:
            t = t[0]
        else:
            break
    return t if isinstance(t, torch.Tensor) else None


def _views_batch_total_from_data(data):
    """Infer (views_per_sample, batch_size, images_in_batch) from collated batch."""
    if 'img' not in data:
        return None, None, None
    img_field = data['img']
    if isinstance(img_field, (list, tuple)):
        t = _tensor_from_img_entry(img_field[0])
    else:
        t = _tensor_from_img_entry(img_field)
    if t is not None:
        if t.dim() == 5:
            b, n = int(t.shape[0]), int(t.shape[1])
            return n, b, b * n
        if t.dim() == 4:
            n = int(t.shape[0])
            return n, 1, n
    # Fallback: infer num cameras from img_metas / lidar2img
    if 'img_metas' in data:
        meta_wrap = data['img_metas']
        entry = meta_wrap[0] if isinstance(meta_wrap, (list, tuple)) else meta_wrap
        metas = entry.data if hasattr(entry, 'data') else entry
        if isinstance(metas, (list, tuple)) and len(metas) > 0:
            m0 = metas[0]
            if isinstance(m0, dict) and 'lidar2img' in m0:
                n = len(m0['lidar2img'])
                b = len(metas)
                return n, b, b * n
    return None, None, None


def _image_scale_report_from_batch(batch):
    """(H, W) per view from the actual image tensor + img_metas lines for logging."""
    hw = None
    if 'img' in batch:
        img_field = batch['img']
        if isinstance(img_field, (list, tuple)):
            t = _tensor_from_img_entry(img_field[0])
        else:
            t = _tensor_from_img_entry(img_field)
        if t is not None and t.dim() >= 3:
            hw = (int(t.shape[-2]), int(t.shape[-1]))

    meta_parts = []
    if 'img_metas' in batch:
        meta_wrap = batch['img_metas']
        entry = meta_wrap[0] if isinstance(meta_wrap, (list, tuple)) else meta_wrap
        metas = entry.data if hasattr(entry, 'data') else entry
        if isinstance(metas, (list, tuple)) and len(metas) > 0:
            m0 = metas[0]
            if isinstance(m0, dict):
                if 'img_shape' in m0:
                    meta_parts.append(f'img_shape={m0["img_shape"]}')
                if 'ori_shape' in m0:
                    meta_parts.append(f'ori_shape={m0["ori_shape"]}')
                if 'scale_factor' in m0:
                    meta_parts.append(f'scale_factor={m0["scale_factor"]}')
    meta_str = '; '.join(meta_parts) if meta_parts else None
    return hw, meta_str


_NUSCENES_CAMERAS_FULL = 6


def print_test_perf_once(model, data_loader, dataset, rank, measure_perf):
    """One-batch timing + image counts (does not remove batches from the full test loop).

    Must run the probe in eval mode: a train-mode forward updates BatchNorm running
    stats and would corrupt the rest of testing (large apparent mAP drop).
    """
    if not measure_perf or rank != 0:
        return
    if not torch.cuda.is_available():
        print('[perf] CUDA not available; skipping latency/memory probe.')
        return
    try:
        batch = next(iter(data_loader))
    except StopIteration:
        print('[perf] Empty dataloader; skipping latency/memory probe.')
        return

    # Match single_gpu_test: eval before any forward (BN must not see train-mode updates).
    model.eval()

    vps, bs, n_img_batch = _views_batch_total_from_data(batch)
    n_samples = len(dataset)
    n_img_used = n_samples * vps if vps is not None else None
    n_img_full = n_samples * _NUSCENES_CAMERAS_FULL

    print(
        '[perf] Images: '
        f'batch_size={bs}, views_per_sample={vps}, '
        f'images_in_this_batch={n_img_batch}'
    )
    if n_img_used is not None:
        print(
            '[perf] Images over full eval set (assume constant views/sample): '
            f'used={n_img_used} / full_nuScenes_baseline={n_img_full} '
            f'(samples={n_samples}, views_per_sample={vps}, '
            f'full_views_per_sample={_NUSCENES_CAMERAS_FULL})'
        )

    h_w, meta_scale = _image_scale_report_from_batch(batch)
    if h_w is not None:
        print(
            '[perf] Image scale: '
            f'input resolution (H, W) per view from tensor = {h_w[0]} x {h_w[1]}'
        )
    if meta_scale:
        print(f'[perf] Image scale (img_metas): {meta_scale}')
    if h_w is None and not meta_scale:
        print('[perf] Image scale: could not infer from batch tensor or img_metas')

    device = torch.device('cuda', torch.cuda.current_device())
    torch.cuda.synchronize(device)
    with torch.no_grad():
        _ = model(return_loss=False, rescale=True, **batch)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    t_wall0 = time.perf_counter()
    start_ev.record()
    with torch.no_grad():
        _ = model(return_loss=False, rescale=True, **batch)
    end_ev.record()
    torch.cuda.synchronize(device)
    t_wall1 = time.perf_counter()

    gpu_ms = start_ev.elapsed_time(end_ev)
    e2e_ms = (t_wall1 - t_wall0) * 1000.0
    mem_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    print(f'[perf] End-to-end latency (1 batch, wall): {e2e_ms:.2f} ms')
    print(f'[perf] GPU forward time (1 batch, CUDA events): {gpu_ms:.2f} ms')
    print(f'[perf] Peak GPU memory (after timed forward): {mem_mb:.1f} MB')


def main():
    args = parse_args()

    assert args.out or args.eval or args.format_only or args.show \
        or args.show_dir, \
        ('Please specify at least one operation (save/eval/format/show the '
         'results / save the results) with the argument "--out", "--eval"'
         ', "--format-only", "--show" or "--show-dir"')

    if args.eval and args.format_only:
        raise ValueError('--eval and --format_only cannot be both specified')

    if args.out is not None and not args.out.endswith(('.pkl', '.pickle')):
        raise ValueError('The output file must be a pkl file.')

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    # import modules from string list.
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])
    
    # import modules from plguin/xx, registry will be updated
    if hasattr(cfg, 'plugin'):
        if cfg.plugin:
            import importlib
            if hasattr(cfg, 'plugin_dir'):
                plugin_dir = cfg.plugin_dir
                _module_dir = os.path.dirname(plugin_dir)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]

                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)
            else:
                # import dir is the dirpath for the config file
                _module_dir = os.path.dirname(args.config)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)

    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    cfg.model.pretrained = None
    # in case the test dataset is concatenated
    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop('samples_per_gpu', 1)
        if samples_per_gpu > 1:
            # Replace 'ImageToTensor' to 'DefaultFormatBundle'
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

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)

    # set random seeds
    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)

    # build the dataloader
    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=distributed,
        shuffle=False)

    # build the model and load checkpoint
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)
    # old versions did not save class info in checkpoints, this walkaround is
    # for backward compatibility
    if 'CLASSES' in checkpoint.get('meta', {}):
        model.CLASSES = checkpoint['meta']['CLASSES']
    else:
        model.CLASSES = dataset.CLASSES
    # palette for visualization in segmentation tasks
    if 'PALETTE' in checkpoint.get('meta', {}):
        model.PALETTE = checkpoint['meta']['PALETTE']
    elif hasattr(dataset, 'PALETTE'):
        # segmentation dataset has `PALETTE` attribute
        model.PALETTE = dataset.PALETTE

    rank, _ = get_dist_info()

    if not distributed:
        model = MMDataParallel(model, device_ids=[0])
        print_test_perf_once(
            model, data_loader, dataset, rank, args.measure_perf)
        outputs = single_gpu_test(model, data_loader, args.show, args.show_dir)
    else:
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False)
        print_test_perf_once(
            model, data_loader, dataset, rank, args.measure_perf)
        outputs = multi_gpu_test(model, data_loader, args.tmpdir,
                                 args.gpu_collect)
    if rank == 0:
        if args.out:
            print(f'\nwriting results to {args.out}')
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            # Streamed dump: one result at a time to avoid OOM (no 2x RAM for full-list pickle)
            _dump_results_streamed(outputs, args.out)
        kwargs = {} if args.eval_options is None else args.eval_options
        if args.format_only:
            dataset.format_results(outputs, **kwargs)
        if args.eval:
            eval_kwargs = cfg.get('evaluation', {}).copy()
            # hard-code way to remove EvalHook args
            for key in [
                    'interval', 'tmpdir', 'start', 'gpu_collect', 'save_best',
                    'rule'
            ]:
                eval_kwargs.pop(key, None)
            eval_kwargs.update(dict(metric=args.eval, **kwargs))
            print(dataset.evaluate(outputs, **eval_kwargs))


if __name__ == '__main__':
    main()
