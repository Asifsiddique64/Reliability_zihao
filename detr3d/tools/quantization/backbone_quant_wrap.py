"""QuantStub / DeQuantStub wrapper for CNN backbones that return tensors, dicts, or nested lists."""

from __future__ import annotations

import torch
import torch.nn as nn

from tools.quantization.torch_quant_compat import get_torch_quantization

_tq = get_torch_quantization()


class BackboneQuantWrap(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.quant = _tq.QuantStub()
        self.backbone = backbone
        self.dequant = _tq.DeQuantStub()

    def _dequant_structure(self, x):
        if torch.is_tensor(x):
            return self.dequant(x)
        if isinstance(x, dict):
            return {k: self._dequant_structure(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            y = [self._dequant_structure(v) for v in x]
            return type(x)(y)
        return x

    def forward(self, x):
        x = self.quant(x)
        y = self.backbone(x)
        return self._dequant_structure(y)
