"""Quantized linear layer: nn.Linear drop-in, dispatches via the quant router."""

import torch
import torch.nn as nn

from tinyinfra.engine.quant.router import QuantTensor, quant_matmul
from tinyinfra.kernels.quants.w8a8 import quantize_int8


class QuantLinear(nn.Module):
    def __init__(self, qt: QuantTensor):
        super().__init__()
        self.scheme = qt.scheme
        for name in ("qweight", "scales", "zeros", "qzeros"):
            t = getattr(qt, name, None)
            if t is not None:
                self.register_buffer(name, t)
        self.group = qt.group
        self.sym = qt.sym
        if qt.bias is not None:
            self.register_buffer("bias", qt.bias.clone())
        else:
            self.bias = None
        self.in_features = qt.qweight.shape[0] * (8 if self.scheme == "W4A16" else 1)
        self.out_features = qt.qweight.shape[1]
        self._cpu_weight = [None]

    def _dequantized_weight(self):
        # CPU layers dequantize once and cache the result
        if self._cpu_weight[0] is not None:
            return self._cpu_weight[0]
        if self.scheme == "W4A16":
            packed = self.qweight
            w = torch.stack([((packed >> (j * 4)) & 0xF) for j in range(8)], dim=2)
            w = w.permute(0, 2, 1).reshape(-1, packed.shape[1]).float()
            zp = self.qzeros
            z = torch.stack([((zp >> (j * 4)) & 0xF) for j in range(8)], dim=2)
            z = z.reshape(zp.shape[0], -1).float() + 1
        else:
            w = self.qweight.float()
            zeros = self._buffers.get("zeros")
            z = zeros.float() if zeros is not None else 0
        scales = self.scales.float()
        if scales.shape[0] != w.shape[0]:
            scales = scales.repeat_interleave(self.group, dim=0)[: w.shape[0]]
        if isinstance(z, torch.Tensor) and z.shape[0] != w.shape[0]:
            z = z.repeat_interleave(self.group, dim=0)[: w.shape[0]]
        self._cpu_weight[0] = (w - z) * scales
        return self._cpu_weight[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        h = x.reshape(-1, shape[-1])
        # CPU layers run in PyTorch on the dequantized weight
        if x.device.type == "cpu":
            w = self._dequantized_weight()
            if self.scheme == "W8A8":
                x_q, x_scales = quantize_int8(h)
                y = ((x_q.float() @ w) * x_scales.float()[:, None]).to(h.dtype)
                if self.bias is not None:
                    y = y + self.bias
            else:
                y = (h.float() @ w).to(h.dtype)
                if self.bias is not None:
                    y = y + self.bias
            return y.view(*shape[:-1], self.out_features)

        y = quant_matmul(self.scheme, h, self)
        if self.bias is not None:
            y = y + self.bias
        return y.view(*shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return f"scheme={self.scheme}, in={self.in_features}, out={self.out_features}, group={self.group}"
