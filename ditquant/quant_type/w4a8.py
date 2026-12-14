"""W3A8 / W4A8 / W5A8 / W6A8: ConvRot + grouped int8 scales (+ codebook)."""
from __future__ import annotations

import torch
from comfy_kitchen.tensor import AsymW4A8Int8Layout, QuantizedTensor

from .base import QuantType, UnsupportedError, convrot_matrix, register

GROUP = 16
ROT = 256
FORMATS = {3: "w3a8_int8", 4: "asym_w4a8_int8", 5: "w5a8_int8", 6: "w6a8_int8"}


def _quantize_weight(w, bits):
    """Run comfy_kitchen's own quantizer and hand back its parts."""
    try:
        from comfy_kitchen.tensor import quantize_w4a8_int8_weight
    except ImportError:  # older ck keeps it next to the layout
        from comfy_kitchen.tensor.w4a8_int8 import quantize_w4a8_int8_weight
    return quantize_w4a8_int8_weight(
        w,
        group_size=GROUP,
        convrot_groupsize=ROT,
        symmetric=True,
        codebook=bits in (3, 4),
        bits=bits,
    )


def _pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    from comfy_kitchen.tensor.w4a8_packed import _pack_codes as pack

    return pack(codes, bits)


def _params(scale, s_channel, correction, codebook, shape):
    return AsymW4A8Int8Layout.Params(
        scale=scale,
        s_channel=s_channel,
        correction=correction,
        codebook=codebook,
        orig_dtype=torch.bfloat16,
        orig_shape=tuple(shape),
        group_size=GROUP,
        convrot_groupsize=ROT,
    )


class _W4A8(QuantType):
    bits: int = 4
    scales = frozenset({"amax", "none"})
    algorithms = frozenset({"rtn", "gptq"})
    # The group scale is fp8 and fitted before the loop, so feedback must stay
    # inside one group or the pushed column meets a scale that never saw it.
    algo_block = GROUP

    def check(self, ctx):
        super().check(ctx)
        if ctx.opt("symmetric", True) is not True:
            raise UnsupportedError(f"{self.name}: ComfyUI ignores weight_correction, symmetric only")
        if ctx.algorithm != "rtn" and self.bits not in (3, 4):
            raise UnsupportedError(f"{self.name}: uniform storage, no codebook to freeze")

    def rotation(self, k, ctx):
        if k % ROT:
            raise UnsupportedError(f"{self.name}: in_features {k} must be divisible by {ROT}")
        return convrot_matrix(k, ROT)

    def supports_shape(self, n, k, ctx):
        return k % ROT == 0

    def freeze(self, w, ctx):
        """Scales and codebook from the untouched weight.

        comfy_kitchen rotates internally, so this runs on the unrotated weight
        and the returned scales already describe the rotated space that GPTQ
        works in. The packer refits the group scale with ALS after it picks
        codes, so the codes we store have to be chosen here as well.
        """
        if self.bits not in (3, 4):
            # 5/6-bit storage is uniform and the kernel keeps no level table; the
            # reconstruction we can build from `s_rel` does not reproduce its own
            # quantization, so these stay out of the algorithm axis rather than
            # run against a grid the checkpoint does not use.
            raise UnsupportedError(f"{self.name}: uniform storage, no codebook to freeze")
        _, s_rel, s_channel, correction, codebook = _quantize_weight(w, self.bits)
        if correction is not None:
            raise UnsupportedError(f"{self.name}: GPTQ does not carry the correction term")
        return {
            "s_rel": s_rel.float(),
            "s_channel": s_channel.float(),
            "codebook": codebook.float(),
            "correction": None,
        }

    @staticmethod
    def _levels(grid, g):
        """The int8 values the codebook decodes to for group g, per row."""
        n = grid["s_rel"].shape[0]
        return (grid["codebook"].view(1, -1) * grid["s_rel"][:, g].view(n, 1)).round().clamp(-127, 127)

    def grid_step(self, grid) -> float | None:
        """One codebook step, in weight units.

        The levels are `round(codebook * s_rel) * s_channel`, so the step is the
        codebook spacing times both scales. Returning `s_channel` alone — as the
        tensor-scale default would — understates it by the whole `s_rel` factor
        (50-100 here), which turns a half-step bound into a no-op.
        """
        if not isinstance(grid, dict):
            return None
        cb, s_rel, s_ch = grid.get("codebook"), grid.get("s_rel"), grid.get("s_channel")
        if cb is None or s_rel is None or s_ch is None:
            return None
        c = cb.flatten().float()
        spacing = float(c.diff().abs().mean()) if c.numel() > 1 else float(c.abs().mean())
        return spacing * float(s_rel.float().abs().mean()) * float(s_ch.float().abs().mean())

    def refit_channel(self, w, wq, H):
        """Least-squares gain per output row, under the calibration Gram.

        `wq` is linear in `s_channel`, so the optimal rescale for row n is
        `(g H w) / (g H g)` with `g` the unit-scale quantized row. It absorbs the
        part of the error that is a per-row gain, and it is stored in fp32, so
        unlike the fp8 group scale it loses nothing.
        """
        if not isinstance(wq, torch.Tensor) or wq.shape != w.shape:
            return None
        g = wq.float()
        wf = w.float()
        Hf = H.float()
        num = (g * (Hf @ wf.T).T).sum(1)
        den = (g * (Hf @ g.T).T).sum(1)
        if not torch.isfinite(den).all() or bool((den <= 0).any()):
            return None
        mul = (num / den).clamp(0.5, 2.0)
        return wq * mul.unsqueeze(1).to(wq.dtype), mul

    def quantize_block(self, w, grid, col=None):
        if col is None:
            raise UnsupportedError(f"{self.name}: GPTQ needs the column index for its group")
        levels = self._levels(grid, col // GROUP)
        s_ch = grid["s_channel"]
        code = (w.float().unsqueeze(1) / s_ch.unsqueeze(1) - levels).abs().argmin(1)
        return levels.gather(1, code.unsqueeze(1)).squeeze(1) * s_ch

    def _codes(self, w, grid):
        """Codebook index per element on the frozen grid (w already rotated)."""
        n, k = w.shape
        s_ch = grid["s_channel"].view(n, 1)
        out = []
        for g in range(k // GROUP):
            levels = self._levels(grid, g)
            target = w[:, g * GROUP : (g + 1) * GROUP].float() / s_ch
            out.append((target.unsqueeze(-1) - levels.unsqueeze(1)).abs().argmin(-1))
        return torch.cat(out, dim=1).to(torch.int32)

    def quantize(self, w, ctx, *, scale=None, prepared=False):
        n, k = w.shape
        if k % ROT or k % GROUP:
            raise UnsupportedError(f"{self.name}: in_features {k} must be divisible by {ROT}")
        if prepared:
            # Store the codes GPTQ chose, on the scales it compensated against.
            # Repacking through ck would refit those scales and void the loop.
            params = _params(
                scale["s_rel"], scale["s_channel"], None, scale["codebook"], w.shape
            )
            return QuantizedTensor(
                _pack_codes(self._codes(w, scale), self.bits), "AsymW4A8Int8Layout", params
            )
        qdata, s_rel, s_channel, correction, codebook = _quantize_weight(w, self.bits)
        return QuantizedTensor(
            qdata, "AsymW4A8Int8Layout", _params(s_rel, s_channel, correction, codebook, w.shape)
        )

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
    # 5-bit storage is uniform and the kernel keeps no level table, so there is
    # nothing to freeze a GPTQ loop against. Declared here so the refusal comes
    # from check() with the supported list, not from deep inside freeze().
    algorithms = frozenset({"rtn"})


@register
class W6A8(_W4A8):
    bits = 6
    name = "w6a8"
    comfy_format = FORMATS[6]
    algorithms = frozenset({"rtn"})
