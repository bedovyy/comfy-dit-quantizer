"""ConvRot W4A4: Hadamard-rotated 4-bit weights, per-64 group scales."""
from __future__ import annotations

import torch
from comfy_kitchen.tensor import QuantizedTensor, TensorCoreConvRotW4A4Layout

from .base import QuantType, UnsupportedError, convrot_matrix, register

GROUP = 64
ROT = 256
LOW, HIGH = -8, 7  # signed int4 storage range


def _row_scales(weight_rot: torch.Tensor) -> torch.Tensor:
    from comfy_kitchen.backends.eager.convrot_w4a4 import (
        _quantize_signed_int4_rowwise_unpacked,
    )

    return _quantize_signed_int4_rowwise_unpacked(weight_rot)[1].float()


@register
class ConvRotW4A4(QuantType):
    name = "convrot_w4a4"
    comfy_format = "convrot_w4a4"
    scales = frozenset({"amax", "none"})
    algorithms = frozenset({"rtn", "gptq"})
    option_types = {"convrot_groupsize": int}

    def rotation_block_size(self, ctx):
        return self._rot(ctx)

    def rotation(self, k, ctx):
        rot = self._rot(ctx)
        if k % rot:
            raise UnsupportedError(f"convrot_w4a4: in_features {k} must be divisible by {rot}")
        return convrot_matrix(k, rot)

    def _rot(self, ctx):
        # Experimental knob; 256 is the measured configuration and the value the
        # fused kernels require.
        return int(ctx.opt("convrot_groupsize", ROT))

    def supports_shape(self, n, k, ctx):
        return k % self._rot(ctx) == 0

    def freeze(self, w, ctx, *, rotated: bool = False):
        """Per-row scales of the rotated weight, which is all the grid needs."""
        w_rot = w.float() if rotated else self.rotate_weight(w.float(), ctx)
        return _row_scales(w_rot)

    def quantize_block(self, w, grid, col=None):
        s = grid.reshape(-1)
        return (w.float() / s).round().clamp(LOW, HIGH) * s

    def quantize(self, w, ctx, *, scale=None, prepared=False, orig_dtype=None):
        rot = self._rot(ctx)
        odt = w.dtype if orig_dtype is None else orig_dtype
        if prepared:
            from comfy_kitchen.backends.eager.convrot_w4a4 import _pack_int4_row_major

            # The pipeline already rotated w; pack it on the frozen grid so the
            # stored scale is the one GPTQ compensated against.
            s = scale.reshape(-1, 1)
            q = (w.float() / s).round().clamp(LOW, HIGH).to(torch.int32)
            params = TensorCoreConvRotW4A4Layout.Params(
                scale=scale,
                orig_dtype=odt,
                orig_shape=tuple(w.shape),
                convrot_groupsize=rot,
                quant_group_size=GROUP,
                linear_dtype="int4",
            )
            return QuantizedTensor(
                _pack_int4_row_major(q), "TensorCoreConvRotW4A4Layout", params
            )
        q, params = TensorCoreConvRotW4A4Layout.quantize(
            w, convrot_groupsize=rot, quant_group_size=GROUP
        )
        if orig_dtype is not None and params.orig_dtype != orig_dtype:
            from dataclasses import replace

            params = replace(params, orig_dtype=orig_dtype)
        return QuantizedTensor(q, "TensorCoreConvRotW4A4Layout", params)

    def comfy_conf(self, qt):
        p = getattr(qt, "_params", None)
        return {"format": self.comfy_format, "convrot_groupsize": int(getattr(p, "convrot_groupsize", ROT))}

    @classmethod
    def load(cls, prefix, get, conf):
        q = get(prefix)
        scales = get(f"{prefix}_scale")
        k = q.shape[1] * 2
        params = TensorCoreConvRotW4A4Layout.Params(
            scale=scales,
            orig_dtype=torch.bfloat16,
            orig_shape=(q.shape[0], k),
            convrot_groupsize=int(conf.get("convrot_groupsize", ROT)),
            quant_group_size=GROUP,
            linear_dtype="int4",
        )
        return QuantizedTensor(q, "TensorCoreConvRotW4A4Layout", params).dequantize()
