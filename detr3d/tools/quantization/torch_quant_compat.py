"""
Select a PyTorch quantization namespace that exposes eager-mode symbols.

Some environments expose `torch.ao.quantization` without Stubs like QuantStub.
Prefer `torch.quantization`, which usually provides the full API on 1.x and 2.x.
"""

from __future__ import annotations

import importlib
from types import ModuleType


def get_torch_quantization() -> ModuleType:
    """Return a module that has QuantStub, prepare, convert, get_default_qconfig."""
    for name in ("torch.quantization", "torch.ao.quantization"):
        try:
            tq = importlib.import_module(name)
        except ImportError:
            continue
        if all(hasattr(tq, attr) for attr in ("QuantStub", "prepare", "convert", "get_default_qconfig")):
            return tq
    raise RuntimeError(
        "Could not find a usable torch quantization module with QuantStub/prepare/convert. "
        "Upgrade PyTorch or use a build with eager quantization support."
    )
