"""ConvRot W4A4: Hadamard-rotated 4-bit weights, per-64 group scales."""
from __future__ import annotations

import torch
from comfy_kitchen.tensor import QuantizedTensor, TensorCoreConvRotW4A4Layout

from .base import QuantType, register

GROUP = 64
ROT = 256


@register
class ConvRotW4A4(QuantType):
    name = "convrot_w4a4"
    comfy_format = "convrot_w4a4"
    scales = frozenset({"amax", "none"})
    algorithms = frozenset({"rtn"})

    def quantize(self, w, ctx, *, scale=None, prepared=False):
        q, params = TensorCoreConvRotW4A4Layout.quantize(
            w, convrot_groupsize=ROT, quant_group_size=GROUP
        )
        return QuantizedTensor(q, "TensorCoreConvRotW4A4Layout", params)

    def comfy_conf(self, qt):
        return {"format": self.comfy_format, "convrot_groupsize": ROT}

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
