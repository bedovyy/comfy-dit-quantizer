"""MXFP8: 8-bit codes with E8M0 per-32 block scales chosen by the kernel."""
from __future__ import annotations

import torch
from comfy_kitchen.tensor import QuantizedTensor, TensorCoreMXFP8Layout

from .base import QuantType, register

E8M0 = getattr(torch, "float8_e8m0fnu", None)


@register
class MXFP8(QuantType):
    name = "mxfp8"
    comfy_format = "mxfp8"
    # The kernel derives the block scale; "amax" is what it does internally.
    scales = frozenset({"amax", "none"})
    algorithms = frozenset({"rtn"})

    def quantize(self, w, ctx, *, scale=None, prepared=False):
        q, params = TensorCoreMXFP8Layout.quantize(w)
        return QuantizedTensor(q, "TensorCoreMXFP8Layout", params)

    def state_dict(self, qt, prefix=""):
        sd = qt.state_dict(prefix)
        key = f"{prefix}_scale"
        if E8M0 is not None and sd[key].dtype == E8M0:
            sd[key] = sd[key].view(torch.uint8)
        return sd

    @classmethod
    def load(cls, prefix, get, conf):
        q = get(prefix)
        block_scale = get(f"{prefix}_scale")
        if E8M0 is not None and block_scale.dtype != E8M0:
            block_scale = block_scale.view(E8M0)
        params = TensorCoreMXFP8Layout.Params(
            scale=block_scale, orig_dtype=torch.bfloat16, orig_shape=tuple(q.shape)
        )
        return QuantizedTensor(q, "TensorCoreMXFP8Layout", params).dequantize()
