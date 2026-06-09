#!/usr/bin/env python


import argparse
import os
import time
import warnings
from collections import defaultdict


import mmcv
import torch
import torch.nn as nn
from torchpack.utils.config import configs
from torchpack import distributed as dist
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel, scatter
from mmcv.runner import get_dist_info, load_checkpoint, wrap_fp16_model
from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet.apis import multi_gpu_test, set_random_seed
from mmdet.datasets import replace_ImageToTensor
from mmdet3d.utils import recursive_eval




class ModuleProfiler:
   def __init__(self):
       self.start_times = {}
       self.start_alloc_mb = {}
       self.start_peak_mb = {}
       self.lat_ms = defaultdict(list)
       self.alloc_diff_mb = defaultdict(list)
       self.peak_diff_mb = defaultdict(list)


   def _alloc_mb(self):
       return torch.cuda.memory_allocated() / (1024.0 ** 2)


   def _peak_mb(self):
       return torch.cuda.max_memory_allocated() / (1024.0 ** 2)


   def pre_hook(self, name):
       def fn(module, inputs):
           torch.cuda.synchronize()
           self.start_times[name] = time.perf_counter()
           self.start_alloc_mb[name] = self._alloc_mb()
           self.start_peak_mb[name] = self._peak_mb()
       return fn


   def post_hook(self, name):
       def fn(module, inputs, outputs):
           torch.cuda.synchronize()
           end_time = time.perf_counter()
           end_alloc = self._alloc_mb()
           end_peak = self._peak_mb()


           lat = (end_time - self.start_times[name]) * 1000.0
           alloc_diff = end_alloc - self.start_alloc_mb[name]
           peak_diff = end_peak - self.start_peak_mb[name]


           self.lat_ms[name].append(lat)
           self.alloc_diff_mb[name].append(alloc_diff)
           self.peak_diff_mb[name].append(peak_diff)
       return fn


   def report(self):
       print("\n[perf] ===== Per-module latency / memory =====")
       rows = []
       total_lat = 0.0
       for name in self.lat_ms:
           mean_lat = sum(self.lat_ms[name]) / max(len(self.lat_ms[name]), 1)
           mean_alloc = sum(self.alloc_diff_mb[name]) / max(len(self.alloc_diff_mb[name]), 1)
           mean_peak = sum(self.peak_diff_mb[name]) / max(len(self.peak_diff_mb[name]), 1)
           rows.append((name, mean_lat, mean_alloc, mean_peak))
           total_lat += mean_lat


       rows.sort(key=lambda x: x[1], reverse=True)


       for name, mean_lat, mean_alloc, mean_peak in rows:
           ratio = 100.0 * mean_lat / total_lat if total_lat > 0 else 0.0
           print(
               f"[perf] {name:24s} | "
               f"lat={mean_lat:8.3f} ms | "
               f"alloc_diff={mean_alloc:8.2f} MB | "
               f"peak_diff={mean_peak:8.2f} MB | "
               f"{ratio:5.1f}%"
           )


       print(f"[perf] {'SUM':24s} | lat={total_lat:8.3f} ms")




def _safe_get_module_by_path(root, path):
   cur = root
   for key in path.split("."):
       if cur is None:
           return None


       if isinstance(cur, (dict, nn.ModuleDict)):
           if key not in cur:
               return None
           cur = cur[key]
           continue


       if hasattr(cur, key):
           cur = getattr(cur, key)
           continue


       try:
           cur = cur[key]
           continue
       except Exception:
           return None


   return cur




def register_module_profiling_hooks(model):
   profiler = ModuleProfiler()
   handles = []


   candidate_paths = [
       "encoders.camera.backbone",
       "encoders.camera.neck",
       "encoders.camera.vtransform",
       "encoders.lidar.voxelize",
       "encoders.lidar.backbone",
       "encoders.lidar.neck",
       "fuser",
       "decoder.backbone",
       "decoder.neck",
       "heads.object",
   ]


   hooked = []
   for path in candidate_paths:
       module = _safe_get_module_by_path(model, path)
       if module is None or not isinstance(module, nn.Module):
           continue
       handles.append(module.register_forward_pre_hook(profiler.pre_hook(path)))
       handles.append(module.register_forward_hook(profiler.post_hook(path)))
       hooked.append(path)


   print(f"[perf] Hooked modules: {hooked}")
   return profiler, handles




def measure_performance(model, data_loader, measure_flops=False):
   if not torch.cuda.is_available():
       print("[perf] CUDA not available; skipping latency/memory/FLOPs measurement.")
       return


   device = torch.device("cuda")
   model = model.to(device)
   model.eval()


   data_iter = iter(data_loader)
   try:
       data = next(data_iter)
   except StopIteration:
       print("[perf] Empty dataloader; skipping measurement.")
       return


   data_gpu = scatter(data, [torch.cuda.current_device()])[0]


   profiler, handles = register_module_profiling_hooks(model)


   warmup_iters = 10
   test_iters = 30


   with torch.no_grad():
       for _ in range(warmup_iters):
           _ = model(return_loss=False, rescale=True, **data_gpu)
   torch.cuda.synchronize()


   torch.cuda.reset_peak_memory_stats(device)


   start_event = torch.cuda.Event(enable_timing=True)
   end_event = torch.cuda.Event(enable_timing=True)


   t0 = time.perf_counter()
   start_event.record()
   with torch.no_grad():
       for _ in range(test_iters):
           _ = model(return_loss=False, rescale=True, **data_gpu)
   end_event.record()
   torch.cuda.synchronize()
   t1 = time.perf_counter()


   gpu_ms = start_event.elapsed_time(end_event) / test_iters
   e2e_ms = ((t1 - t0) * 1000.0) / test_iters
   max_mem_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
   reserved_mem_mb = torch.cuda.memory_reserved(device) / (1024.0 ** 2)


   print(f"\n[perf] ===== Overall performance =====")
   print(f"[perf] End-to-end latency (avg over {test_iters} iters): {e2e_ms:.2f} ms")
   print(f"[perf] Pure GPU latency   (avg over {test_iters} iters): {gpu_ms:.2f} ms")
   print(f"[perf] Peak GPU memory: {max_mem_mb:.1f} MB")
   print(f"[perf] Reserved GPU memory: {reserved_mem_mb:.1f} MB")


   profiler.report()


   for h in handles:
       h.remove()


   if measure_flops:
       try:
           from fvcore.nn import FlopCountAnalysis


           class _Wrapper(nn.Module):
               def __init__(self, m):
                   super().__init__()
                   self.m = m


               def forward(self, batch):
                   return self.m(return_loss=False, rescale=True, **batch)


           wrapped = _Wrapper(model)
           flops_analyzer = FlopCountAnalysis(wrapped, (data_gpu,))
           total_flops = flops_analyzer.total()
           gflops = total_flops / 1e9
           print(f"[perf] Approx FLOPs (single batch forward): {gflops:.2f} GFLOPs")
       except Exception as e:
           print(f"[perf] FLOPs estimation skipped (fvcore missing or error: {e})")




def parse_args():
   parser = argparse.ArgumentParser(description="MMDet test (and eval) a model")
   parser.add_argument("config", help="test config file path")
   parser.add_argument("checkpoint", help="checkpoint file")
   parser.add_argument("--out", help="output result file in pickle format")
   parser.add_argument(
       "--fuse-conv-bn",
       action="store_true",
       help="Whether to fuse conv and bn, this will slightly increase"
       "the inference speed",
   )
   parser.add_argument(
       "--format-only",
       action="store_true",
       help="Format the output results without perform evaluation. It is"
       "useful when you want to format the result to a specific format and "
       "submit it to the test server",
   )
   parser.add_argument(
       "--eval",
       type=str,
       nargs="+",
       help='evaluation metrics, which depends on the dataset, e.g., "bbox",'
       ' "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC',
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
       help="tmp directory used for collecting results from multiple "
       "workers, available when gpu-collect is not specified",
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
       help="override some settings in the used config, the key-value pair "
       "in xxx=yyy format will be merged into config file. If the value to "
       'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
       'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
       "Note that the quotation marks are necessary and that no white space "
       "is allowed.",
   )
   parser.add_argument(
       "--options",
       nargs="+",
       action=DictAction,
       help="custom options for evaluation, the key-value pair in xxx=yyy "
       "format will be kwargs for dataset.evaluate() function (deprecate), "
       "change to --eval-options instead.",
   )
   parser.add_argument(
       "--eval-options",
       nargs="+",
       action=DictAction,
       help="custom options for evaluation, the key-value pair in xxx=yyy "
       "format will be kwargs for dataset.evaluate() function",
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
       help="Measure latency / peak GPU memory / module-level profiling on a single batch before evaluation.",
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
           "--options and --eval-options cannot be both specified, "
           "--options is deprecated in favor of --eval-options"
       )
   if args.options:
       warnings.warn("--options is deprecated in favor of --eval-options")
       args.eval_options = args.options
   return args




def main():
   args = parse_args()
   dist.init()


   torch.backends.cudnn.benchmark = True
   torch.cuda.set_device(dist.local_rank())


   assert args.out or args.eval or args.format_only or args.show or args.show_dir, (
       "Please specify at least one operation (save/eval/format/show the "
       'results / save the results) with the argument "--out", "--eval"'
       ', "--format-only", "--show" or "--show-dir"'
   )


   if args.eval and args.format_only:
       raise ValueError("--eval and --format_only cannot be both specified")


   if args.out is not None and not args.out.endswith((".pkl", ".pickle")):
       raise ValueError("The output file must be a pkl file.")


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