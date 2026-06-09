# Copyright (c) OpenMMLab-style plugin loading for standalone tools.
"""Load custom_imports and projects/mmdet3d_plugin from an MMDet3D config."""

from __future__ import annotations

import importlib
import os

from mmcv import Config


def apply_custom_imports(cfg: Config) -> None:
    if cfg.get("custom_imports", None):
        from mmcv.utils import import_modules_from_strings

        import_modules_from_strings(**cfg["custom_imports"])


def apply_plugin_from_cfg(cfg: Config, config_path: str) -> None:
    """Mirror tools/train.py / tools/test.py plugin import so Detr3D is registered."""
    if not (hasattr(cfg, "plugin") and cfg.plugin):
        return
    if hasattr(cfg, "plugin_dir") and cfg.plugin_dir:
        plugin_dir = cfg.plugin_dir
        module_dir = os.path.dirname(plugin_dir).split("/")
    else:
        module_dir = os.path.dirname(config_path).split("/")
    module_path = module_dir[0]
    for m in module_dir[1:]:
        module_path = module_path + "." + m
    importlib.import_module(module_path)
