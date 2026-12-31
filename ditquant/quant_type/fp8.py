"""FP8 (E4M3 / E5M2) per-tensor scale."""
from __future__ import annotations

import torch
from comfy_kitchen import dequantize_per_tensor_fp8, quantize_per_tensor_fp8
from comfy_kitchen.tensor import QuantizedTensor, TensorCoreFP8Layout

from ..scale import resolve
from .base import QuantType, load_orig_dtype, normalize_input_scale, register


class _FP8(QuantType):
    dtype: torch.dtype
    maxval: float
    algorithms = frozenset({"rtn", "gptq"})
    supports_input_scale = True
    option_types = {"input_scale": normalize_input_scale}
    option_defaults = {"input_scale": False}

    def make_input_scale(self, amax: float, ctx) -> torch.Tensor | None:
        if amax <= 0.0:
            return None
        return torch.tensor([float(amax) / self.maxval], dtype=torch.float32)

    def _qd(self, w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        zero = scale == 0
        if bool(zero.all()):
            return torch.zeros_like(w)
        s_safe = torch.where(zero, torch.ones_like(scale), scale)
        q = quantize_per_tensor_fp8(w, s_safe, self.dtype)
        out = dequantize_per_tensor_fp8(q, s_safe, w.dtype)
        return torch.where(zero, torch.zeros_like(out), out)

    def make_scale(self, w, ctx, H: torch.Tensor | None = None):
        return resolve(w, ctx.scale, self.maxval, self._qd, H=H)

    def quantize(self, w, ctx, *, scale=None, prepared=False, orig_dtype=None):
        s = self.make_scale(w, ctx) if scale is None else scale
        s_safe = torch.where(s == 0, torch.ones_like(s), s)
        w_in = torch.zeros_like(w) if bool((s == 0).all()) else w
        q, params = TensorCoreFP8Layout.quantize(w_in, scale=s_safe, dtype=self.dtype)
        if orig_dtype is not None and params.orig_dtype != orig_dtype:
            from dataclasses import replace

            params = replace(params, orig_dtype=orig_dtype)
        return QuantizedTensor(q, "TensorCoreFP8Layout", params)

    def quantize_block(self, w, grid, col=None):
        # Per-tensor scale, so the column index is irrelevant — but the loop
        # passes it, and a format that cannot take it cannot run an algorithm.
        return self._qd(w, grid)

    def quantize_all(self, w, grid):
        return self._qd(w, grid)

    @classmethod
    def load(cls, prefix, get, conf):
        q = get(prefix)
        s = get(f"{prefix}_scale").float()
        params = TensorCoreFP8Layout.Params(
            scale=s, orig_dtype=load_orig_dtype(conf), orig_shape=tuple(q.shape)
        )
        return QuantizedTensor(q, "TensorCoreFP8Layout", params).dequantize()


@register
class Float8E4M3(_FP8):
    name = "float8_e4m3fn"
    comfy_format = "float8_e4m3fn"
    dtype = torch.float8_e4m3fn
    maxval = 448.0


@register
class Float8E5M2(_FP8):
    name = "float8_e5m2"
    comfy_format = "float8_e5m2"
    dtype = torch.float8_e5m2
    maxval = 57344.0
