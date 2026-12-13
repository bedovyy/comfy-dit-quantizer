"""NVFP4: 4-bit codes, per-16 block scales, one per-tensor scale."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from comfy_kitchen import dequantize_nvfp4, quantize_nvfp4
from comfy_kitchen.tensor import QuantizedTensor, TensorCoreNVFP4Layout

from ..scale import resolve
from .base import QuantContext, QuantType, register

F8_MAX = 448.0
F4_MAX = 6.0
BLOCK = 16


def _pad(w: torch.Tensor) -> tuple[torch.Tensor, int]:
    pad = (-w.shape[1]) % BLOCK
    return (F.pad(w, (0, pad)) if pad else w), pad


@register
class NVFP4(QuantType):
    name = "nvfp4"
    comfy_format = "nvfp4"
    algorithms = frozenset({"rtn", "gptq"})
    # Block scales are per 16 columns and picked by the kernel, so the error
    # feedback must not carry a column into another block's scale.
    algo_block = BLOCK

    def _qd(self, w, scale):
        wp, pad = _pad(w)
        q, block_scale = quantize_nvfp4(wp, scale, pad_16x=bool(pad))
        out = dequantize_nvfp4(q, scale, block_scale, w.dtype)
        return out[:, : w.shape[1]] if pad else out

    def quantize_block(self, w, grid, col=None):
        # The column loop passes one column at a time.
        if w.dim() == 1:
            return self._qd(w.unsqueeze(1), grid).squeeze(1)
        return self._qd(w, grid)

    def make_scale(self, w, ctx):
        return resolve(w, ctx.scale, F8_MAX * F4_MAX, self._qd)

    def quantize(self, w, ctx, *, scale=None, prepared=False):
        s = self.make_scale(w, ctx) if scale is None else scale
        q, params = TensorCoreNVFP4Layout.quantize(w, scale=s)
        return QuantizedTensor(q, "TensorCoreNVFP4Layout", params)

    @classmethod
    def load(cls, prefix, get, conf):
        q = get(prefix)
        block_scale = get(f"{prefix}_scale")
        tensor_scale = get(f"{prefix}_scale_2").float()
        k = q.shape[1] * 2
        params = TensorCoreNVFP4Layout.Params(
            scale=tensor_scale,
            block_scale=block_scale,
            orig_dtype=torch.bfloat16,
            orig_shape=(q.shape[0], k),
        )
        return QuantizedTensor(q, "TensorCoreNVFP4Layout", params).dequantize()
