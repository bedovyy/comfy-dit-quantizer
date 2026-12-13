"""W3A8 / W4A8 / W5A8 / W6A8: ConvRot + grouped int8 scales (+ codebook)."""
from __future__ import annotations

import torch
from comfy_kitchen.tensor import AsymW4A8Int8Layout, QuantizedTensor

from .base import QuantType, UnsupportedError, register

GROUP = 16
ROT = 256
FORMATS = {3: "w3a8_int8", 4: "asym_w4a8_int8", 5: "w5a8_int8", 6: "w6a8_int8"}


class _W4A8(QuantType):
    bits: int = 4
    scales = frozenset({"amax", "none"})
    algorithms = frozenset({"rtn"})

    def check(self, ctx):
        super().check(ctx)
        if ctx.opt("symmetric", True) is not True:
            raise UnsupportedError(f"{self.name}: ComfyUI ignores weight_correction, symmetric only")

    def quantize(self, w, ctx, *, scale=None, prepared=False):
        n, k = w.shape
        if k % ROT or k % GROUP:
            raise UnsupportedError(f"{self.name}: in_features {k} must be divisible by {ROT}")
        q, params = AsymW4A8Int8Layout.quantize(
            w,
            group_size=GROUP,
            convrot_groupsize=ROT,
            symmetric=True,
            codebook=self.bits in (3, 4),
            bits=self.bits,
        )
        return QuantizedTensor(q, "AsymW4A8Int8Layout", params)

    def comfy_conf(self, qt):
        return {"format": self.comfy_format, "group_size": GROUP, "convrot_groupsize": ROT}

    @classmethod
    def load(cls, prefix, get, conf):
        q = get(prefix)
        bits = cls.bits
        k = q.shape[1] * 8 // bits
        s_rel = get(f"{prefix}_s_rel")
        if s_rel.dtype == torch.uint8:
            s_rel = s_rel.view(torch.float8_e4m3fn)
        try:
            codebook = get(f"{prefix}_codebook")
        except KeyError:
            codebook = None
        params = AsymW4A8Int8Layout.Params(
            scale=s_rel,
            s_channel=get(f"{prefix}_s_channel"),
            codebook=codebook,
            orig_dtype=torch.bfloat16,
            orig_shape=(q.shape[0], k),
            group_size=int(conf.get("group_size", GROUP)),
            convrot_groupsize=int(conf.get("convrot_groupsize", ROT)),
        )
        return QuantizedTensor(q, "AsymW4A8Int8Layout", params).dequantize()


@register
class W3A8(_W4A8):
    bits = 3
    name = "w3a8"
    comfy_format = FORMATS[3]


@register
class W4A8(_W4A8):
    bits = 4
    name = "w4a8"
    comfy_format = FORMATS[4]


@register
class W5A8(_W4A8):
    bits = 5
    name = "w5a8"
    comfy_format = FORMATS[5]


@register
class W6A8(_W4A8):
    bits = 6
    name = "w6a8"
    comfy_format = FORMATS[6]
