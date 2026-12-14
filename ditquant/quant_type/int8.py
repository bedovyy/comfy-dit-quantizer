"""INT8: tensorwise, rowwise, rowwise+convrot (all stored as comfy `int8_tensorwise`)."""
from __future__ import annotations

import torch
from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout

from ..scale import resolve
from .base import QuantContext, QuantType, UnsupportedError, convrot_matrix, register

MAXV = 127.0


def _qd(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return (w / s).round().clamp_(-128, 127).float() * s


def _flat(scale: torch.Tensor) -> torch.Tensor:
    return scale.reshape(-1) if scale.numel() > 1 else scale.reshape(())


class _INT8(QuantType):
    algorithms = frozenset({"rtn", "gptq"})
    convrot = False
    percentile_p = 0.99999

    def _gs(self, ctx: QuantContext) -> int:
        return int(ctx.opt("convrot_groupsize", 256))

    def _params(self, w, s, ctx):
        return TensorWiseINT8Layout.Params(
            scale=s,
            orig_dtype=w.dtype,
            orig_shape=tuple(w.shape),
            is_weight=True,
            convrot=self.convrot,
            convrot_groupsize=self._gs(ctx),
        )

    def _local(self, w, s, ctx) -> QuantizedTensor:
        q = (w / s).round().clamp_(-128, 127).to(torch.int8)
        return QuantizedTensor(q, "TensorWiseINT8Layout", self._params(w, s, ctx))

    @classmethod
    def load(cls, prefix, get, conf):
        q = get(prefix)
        s = get(f"{prefix}_scale").float()
        params = TensorWiseINT8Layout.Params(
            scale=s,
            orig_dtype=torch.bfloat16,
            orig_shape=tuple(q.shape),
            is_weight=True,
            convrot=bool(conf.get("convrot", False)),
            convrot_groupsize=int(conf.get("convrot_groupsize", 256)),
        )
        return QuantizedTensor(q, "TensorWiseINT8Layout", params).dequantize()


@register
class Int8Tensorwise(_INT8):
    name = "int8_tensorwise"
    comfy_format = "int8_tensorwise"

    def make_scale(self, w, ctx):
        return resolve(w, ctx.scale, MAXV, _qd, p=self.percentile_p)

    def quantize(self, w, ctx, *, scale=None, prepared=False):
        s = self.make_scale(w, ctx) if scale is None else scale
        q, params = TensorWiseINT8Layout.quantize(w, scale=s)
        return QuantizedTensor(q, "TensorWiseINT8Layout", params)

    def quantize_block(self, w, scale, col=None):
        return _qd(w, _flat(scale))


@register
class Int8Rowwise(_INT8):
    name = "int8_rowwise"
    comfy_format = "int8_tensorwise"

    def make_scale(self, w, ctx):
        return resolve(w, ctx.scale, MAXV, _qd, dim=1, p=self.percentile_p).unsqueeze(1)

    def quantize(self, w, ctx, *, scale=None, prepared=False):
        if scale is None and ctx.scale == "amax":
            # ck computes the same absmax/127 scale; keep the fast path.
            q, params = TensorWiseINT8Layout.quantize(w, per_channel=True)
            return QuantizedTensor(q, "TensorWiseINT8Layout", params)
        s = self.make_scale(w, ctx) if scale is None else scale
        return self._local(w, s, ctx)

    def quantize_block(self, w, scale, col=None):
        return _qd(w, _flat(scale))


@register
class Int8Convrot(_INT8):
    name = "int8_convrot"
    comfy_format = "int8_tensorwise"
    convrot = True
    # The rotation already flattens the outliers, so clip almost nothing.
    percentile_p = 0.999995

    def rotation(self, k, ctx):
        gs = self._gs(ctx)
        if k % gs:
            raise UnsupportedError(f"int8_convrot: in_features {k} not divisible by {gs}")
        return convrot_matrix(k, gs)

    def supports_shape(self, n, k, ctx):
        return k % self._gs(ctx) == 0

    def comfy_conf(self, qt):
        gs = getattr(getattr(qt, "_params", None), "convrot_groupsize", 256)
        return {"format": self.comfy_format, "convrot": True, "convrot_groupsize": int(gs)}

    def make_scale(self, w, ctx):
        return resolve(w, ctx.scale, MAXV, _qd, dim=1, p=self.percentile_p).unsqueeze(1)

    def quantize(self, w, ctx, *, scale=None, prepared=False):
        if prepared:
            s = self.make_scale(w, ctx) if scale is None else scale
            return self._local(w, s, ctx)
        if scale is None and ctx.scale == "amax":
            q, params = TensorWiseINT8Layout.quantize(
                w, per_channel=True, convrot=True, convrot_groupsize=self._gs(ctx)
            )
            return QuantizedTensor(q, "TensorWiseINT8Layout", params)
        a = self.rotation(w.shape[1], ctx)
        w = w @ a.to(w.device, w.dtype)
        s = self.make_scale(w, ctx) if scale is None else scale
        return self._local(w, s, ctx)

    def quantize_block(self, w, scale, col=None):
        return _qd(w, _flat(scale))
