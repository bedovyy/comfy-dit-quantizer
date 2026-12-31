"""INT8: one container format (`int8_tensorwise`) with optional rowwise scale and ConvRot.

comfy_kitchen has a single int8 layout: the scale shape decides tensorwise
(scalar) vs rowwise ([N,1]) and `convrot` decides the rotation. The measured
best configuration — rowwise scale + 256-wide ConvRot — is the default here;
the other combinations are experimental policy options.
"""
from __future__ import annotations

import torch
from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout

from ..scale import resolve
from .base import (
    QuantContext,
    QuantType,
    UnsupportedError,
    compute_channel_refit,
    convrot_matrix,
    load_orig_dtype,
    register,
    validate_convrot_groupsize,
)

MAXV = 127.0


def _qd(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    zero = s == 0
    s_safe = torch.where(zero, torch.ones_like(s), s)
    q = (w / s_safe).round().clamp_(-128, 127).float() * s
    return torch.where(zero, torch.zeros_like(q), q)


def _flat(scale: torch.Tensor) -> torch.Tensor:
    return scale.reshape(-1) if scale.numel() > 1 else scale.reshape(())


@register
class Int8Tensorwise(QuantType):
    name = "int8_tensorwise"
    comfy_format = "int8_tensorwise"
    algorithms = frozenset({"rtn", "gptq"})
    option_types = {"per_channel": bool, "convrot": bool, "convrot_groupsize": validate_convrot_groupsize}
    option_defaults = {"per_channel": True, "convrot": True, "convrot_groupsize": 256}

    # Experimental knobs; the defaults are the measured configuration.
    def _per_channel(self, ctx: QuantContext) -> bool:
        return bool(ctx.opt("per_channel", True))

    def _convrot(self, ctx: QuantContext) -> bool:
        return bool(ctx.opt("convrot", True))

    def _gs(self, ctx: QuantContext) -> int:
        return int(ctx.opt("convrot_groupsize", 256))

    def _p(self, ctx: QuantContext) -> float:
        # The rotation already flattens the outliers, so clip almost nothing.
        return 0.999995 if self._convrot(ctx) else 0.99999

    def rotation_block_size(self, ctx):
        return self._gs(ctx) if self._convrot(ctx) else None

    def rotation(self, k, ctx):
        if not self._convrot(ctx):
            return None
        gs = self._gs(ctx)
        if k % gs:
            raise UnsupportedError(f"{self.name}: in_features {k} not divisible by {gs}")
        return convrot_matrix(k, gs)

    def _params(self, w, s, ctx, orig_dtype=None):
        return TensorWiseINT8Layout.Params(
            scale=s,
            orig_dtype=w.dtype if orig_dtype is None else orig_dtype,
            orig_shape=tuple(w.shape),
            is_weight=True,
            convrot=self._convrot(ctx),
            convrot_groupsize=self._gs(ctx),
        )

    def _local(self, w, s, ctx, orig_dtype=None) -> QuantizedTensor:
        sf = s.float()
        zero = sf == 0
        s_safe = torch.where(zero, torch.ones_like(sf), sf)
        q = (w.float() / s_safe).round().clamp_(-128, 127)
        q = torch.where(zero, torch.zeros_like(q), q).to(torch.int8)
        return QuantizedTensor(q, "TensorWiseINT8Layout", self._params(w, s, ctx, orig_dtype=orig_dtype))

    @classmethod
    def load(cls, prefix, get, conf):
        q = get(prefix)
        s = get(f"{prefix}_scale").float()
        params = TensorWiseINT8Layout.Params(
            scale=s,
            orig_dtype=load_orig_dtype(conf),
            orig_shape=tuple(q.shape),
            is_weight=True,
            convrot=bool(conf.get("convrot", False)),
            convrot_groupsize=int(conf.get("convrot_groupsize", 256)),
        )
        return QuantizedTensor(q, "TensorWiseINT8Layout", params).dequantize()

    def make_scale(self, w, ctx, H: torch.Tensor | None = None):
        dim = 1 if self._per_channel(ctx) else None
        s = resolve(w, ctx.scale, MAXV, _qd, dim=dim, p=self._p(ctx), H=H)
        return s.unsqueeze(1) if dim is not None else s

    def quantize(self, w, ctx, *, scale=None, prepared=False, orig_dtype=None):
        odt = w.dtype if orig_dtype is None else orig_dtype
        if prepared:
            s = self.make_scale(w, ctx) if scale is None else scale
            return self._local(w, s, ctx, orig_dtype=odt)
        if scale is None and ctx.scale == "amax":
            # ck computes the same absmax scale; keep its fast paths.
            if self._convrot(ctx):
                q, params = TensorWiseINT8Layout.quantize(
                    w, per_channel=self._per_channel(ctx), convrot=True,
                    convrot_groupsize=self._gs(ctx),
                )
            elif self._per_channel(ctx):
                q, params = TensorWiseINT8Layout.quantize(w, per_channel=True)
            else:
                q, params = TensorWiseINT8Layout.quantize(w, scale=self.make_scale(w, ctx))
            if orig_dtype is not None and params.orig_dtype != orig_dtype:
                from dataclasses import replace

                params = replace(params, orig_dtype=orig_dtype)
            return QuantizedTensor(q, "TensorWiseINT8Layout", params)
        if self._convrot(ctx):
            w = self.rotate_weight(w, ctx)
        s = self.make_scale(w, ctx) if scale is None else scale
        return self._local(w, s, ctx, orig_dtype=odt)

    def quantize_block(self, w, scale, col=None):
        return _qd(w, _flat(scale))

    def quantize_all(self, w, scale):
        return _qd(w, scale)

    def refit_channel(self, w, wq, H, *, mode: str = "ls", dXXT: torch.Tensor | None = None):
        """Per-output-row rescale under `H` (applied by pipeline when scale is rowwise)."""
        return compute_channel_refit(w, wq, H, mode=mode, dXXT=dXXT)

    def comfy_conf(self, qt):
        p = getattr(qt, "_params", None)
        if getattr(p, "convrot", False):
            gs = getattr(p, "convrot_groupsize", 256)
            conf = {"format": self.comfy_format, "convrot": True, "convrot_groupsize": int(gs)}
        else:
            conf = {"format": self.comfy_format}
        return self._attach_ditquant_meta(conf, qt)
