"""ConvRot W4A4: Hadamard-rotated signed 4-bit weights, per-row FP32 scales."""
from __future__ import annotations

import torch
from comfy_kitchen.tensor import QuantizedTensor, TensorCoreConvRotW4A4Layout

from ..scale import resolve
from .base import (
    QuantType,
    UnsupportedError,
    compute_channel_refit,
    convrot_matrix,
    register,
    validate_convrot_groupsize,
    validate_linear_dtype,
)

GROUP = 64
ROT = 256
LOW, HIGH = -8, 7  # signed int4 storage range
MAXV = 7.0


def _qd(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    sf = s.float()
    zero = sf == 0
    s_safe = torch.where(zero, torch.ones_like(sf), sf)
    q = (w.float() / s_safe).round().clamp_(LOW, HIGH) * sf
    return torch.where(zero, torch.zeros_like(q), q)


def _row_scales(weight_rot: torch.Tensor) -> torch.Tensor:
    return (weight_rot.float().abs().amax(dim=-1) / MAXV).clamp(min=1e-10).float()


@register
class ConvRotW4A4(QuantType):
    name = "convrot_w4a4"
    comfy_format = "convrot_w4a4"
    scales = frozenset({"amax", "mse", "percentile", "none"})
    algorithms = frozenset({"rtn", "gptq"})
    option_types = {
        "convrot_groupsize": validate_convrot_groupsize,
        "linear_dtype": validate_linear_dtype,
    }
    option_defaults = {"convrot_groupsize": ROT, "linear_dtype": "int4"}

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

    def _linear_dtype(self, ctx) -> str:
        return validate_linear_dtype(
            ctx.opt("linear_dtype", "int4"),
            f"{self.name}: option 'linear_dtype'",
        )

    def make_scale(self, w, ctx, H: torch.Tensor | None = None):
        if ctx.scale in ("amax", "none"):
            return _row_scales(w)
        return resolve(w.float(), ctx.scale, MAXV, _qd, dim=1, p=0.99999, H=H).clamp(min=1e-10).float()

    def freeze(self, w, ctx, *, rotated: bool = False, H: torch.Tensor | None = None):
        """Per-row scales of the rotated weight, which is all the grid needs."""
        w_rot = w.float() if rotated else self.rotate_weight(w.float(), ctx)
        return self.make_scale(w_rot, ctx, H=H)

    def quantize_block(self, w, grid, col=None):
        s = grid.reshape(-1).float()
        zero = s == 0
        s_safe = torch.where(zero, torch.ones_like(s), s)
        q = (w.float() / s_safe).round().clamp(LOW, HIGH) * s
        return torch.where(zero, torch.zeros_like(q), q)

    def refit_channel(self, w, wq, H, *, mode: str = "ls", dXXT: torch.Tensor | None = None):
        """Per-output-row rescale under the calibration Gram, absorbed into FP32 row scale."""
        return compute_channel_refit(w, wq, H, mode=mode, dXXT=dXXT)

    def _pack_rotated(
        self,
        w_rot: torch.Tensor,
        scale: torch.Tensor,
        rot: int,
        odt: torch.dtype,
        *,
        linear_dtype: str = "int4",
    ) -> QuantizedTensor:
        from comfy_kitchen.backends.eager.convrot_w4a4 import _pack_int4_row_major

        s = scale.reshape(-1, 1).float()
        zero = s == 0
        s_safe = torch.where(zero, torch.ones_like(s), s)
        q = (w_rot.float() / s_safe).round().clamp(LOW, HIGH)
        q = torch.where(zero, torch.zeros_like(q), q).to(torch.int32)
        params = TensorCoreConvRotW4A4Layout.Params(
            scale=scale.reshape(-1).float().contiguous(),
            orig_dtype=odt,
            orig_shape=tuple(w_rot.shape),
            convrot_groupsize=rot,
            quant_group_size=GROUP,
            linear_dtype=linear_dtype,
        )
        return QuantizedTensor(
            _pack_int4_row_major(q), "TensorCoreConvRotW4A4Layout", params
        )

    def quantize(self, w, ctx, *, scale=None, prepared=False, orig_dtype=None):
        rot = self._rot(ctx)
        ldt = self._linear_dtype(ctx)
        odt = w.dtype if orig_dtype is None else orig_dtype
        if prepared:
            # The pipeline already rotated w; pack it on the frozen grid so the
            # stored scale is the one GPTQ compensated against.
            assert scale is not None
            return self._pack_rotated(w, scale, rot, odt, linear_dtype=ldt)
        if scale is not None or ctx.scale in ("mse", "percentile"):
            w_rot = self.rotate_weight(w, ctx)
            s = self.make_scale(w_rot, ctx) if scale is None else scale
            return self._pack_rotated(w_rot, s, rot, odt, linear_dtype=ldt)
        q, params = TensorCoreConvRotW4A4Layout.quantize(
            w, convrot_groupsize=rot, quant_group_size=GROUP, linear_dtype=ldt
        )
        if orig_dtype is not None and params.orig_dtype != orig_dtype:
            from dataclasses import replace

            params = replace(params, orig_dtype=orig_dtype)
        return QuantizedTensor(q, "TensorCoreConvRotW4A4Layout", params)

    def comfy_conf(self, qt):
        p = getattr(qt, "_params", None)
        conf: dict[str, object] = {
            "format": self.comfy_format,
            "convrot_groupsize": int(getattr(p, "convrot_groupsize", ROT)),
        }
        ldt = str(getattr(p, "linear_dtype", "int4"))
        if ldt != "int4":
            conf["linear_dtype"] = ldt
        return self._attach_ditquant_meta(conf, qt)

    @classmethod
    def load(cls, prefix, get, conf):
        from .base import load_orig_dtype

        q = get(prefix)
        scales = get(f"{prefix}_scale")
        k = q.shape[1] * 2
        params_conf = conf.get("params") if isinstance(conf, dict) and isinstance(conf.get("params"), dict) else {}
        raw_ldt = conf.get("linear_dtype", params_conf.get("linear_dtype", "int4")) if isinstance(conf, dict) else "int4"
        ldt = raw_ldt if raw_ldt in ("int4", "int8") else "int4"
        params = TensorCoreConvRotW4A4Layout.Params(
            scale=scales,
            orig_dtype=load_orig_dtype(conf),
            orig_shape=(q.shape[0], k),
            convrot_groupsize=int(conf.get("convrot_groupsize", ROT)),
            quant_group_size=GROUP,
            linear_dtype=ldt,
        )
        return QuantizedTensor(q, "TensorCoreConvRotW4A4Layout", params).dequantize()
