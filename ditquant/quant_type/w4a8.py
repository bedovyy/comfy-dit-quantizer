"""W3A8 / W4A8 / W5A8 / W6A8: ConvRot + grouped int8 scales (+ codebook).

3/4-bit codes index a stored Lloyd-Max codebook; 5/6-bit storage is uniform
and carries no table. The decoder in comfy_kitchen's eager backend
(`backends/eager/w4a8_int8.py`) reads a uniform code as `q - 2^(bits-1)` on
the integers `-L..L` (L = 2^(bits-1) - 1), multiplies by `s_rel`, rounds to
the int8 grid and applies `s_channel` — the same arithmetic the codebook path
does, so `freeze` builds that table for the algorithm loop while the stored
checkpoint still has no `weight_codebook`.
"""
from __future__ import annotations

import torch
from comfy_kitchen.tensor import AsymW4A8Int8Layout, QuantizedTensor

from .base import QuantType, UnsupportedError, convrot_matrix, register

GROUP = 16
ROT = 256
FORMATS = {3: "w3a8_int8", 4: "asym_w4a8_int8", 5: "w5a8_int8", 6: "w6a8_int8"}


def _uniform_table(bits: int, device) -> torch.Tensor:
    """Levels a uniform code decodes to: the integers -L..L (L = 2^(bits-1) - 1).

    The stored code is the level index + 1 (1..2L+1); comfy_kitchen's decoder
    unpacks it back with `q - 2^(bits-1)`.
    """
    lmax = (1 << (bits - 1)) - 1
    return torch.arange(-lmax, lmax + 1, dtype=torch.float32, device=device)


def _quantize_weight(w, bits, group=GROUP, rot=ROT):
    """Run comfy_kitchen's own quantizer and hand back its parts."""
    try:
        from comfy_kitchen.tensor import quantize_w4a8_int8_weight
    except ImportError:  # older ck keeps it next to the layout
        from comfy_kitchen.tensor.w4a8_int8 import quantize_w4a8_int8_weight
    return quantize_w4a8_int8_weight(
        w,
        group_size=group,
        convrot_groupsize=rot,
        symmetric=True,
        codebook=bits in (3, 4),
        bits=bits,
    )


def _pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    from comfy_kitchen.tensor.w4a8_packed import _pack_codes as pack

    return pack(codes, bits)


def _params(scale, s_channel, correction, codebook, shape, group=GROUP, rot=ROT, dtype=torch.bfloat16):
    return AsymW4A8Int8Layout.Params(
        scale=scale,
        s_channel=s_channel,
        correction=correction,
        codebook=codebook,
        orig_dtype=dtype,
        orig_shape=tuple(shape),
        group_size=group,
        convrot_groupsize=rot,
    )


class _W4A8(QuantType):
    bits: int = 4
    scales = frozenset({"amax", "none"})
    algorithms = frozenset({"rtn", "gptq"})
    option_types = {"group_size": int, "convrot_groupsize": int, "symmetric": bool}
    freeze_needs_unrotated = True

    # Experimental knobs; the defaults are the measured configuration.
    def _group(self, ctx):
        return int(ctx.opt("group_size", GROUP))

    def _rot(self, ctx):
        return int(ctx.opt("convrot_groupsize", ROT))

    def block_limit(self, ctx):
        # The group scale is fp8 and fitted before the loop, so feedback must
        # stay inside one group or the pushed column meets a scale that never
        # saw it.
        return self._group(ctx)

    def check(self, ctx):
        super().check(ctx)
        if ctx.opt("symmetric", True) is not True:
            raise UnsupportedError(f"{self.name}: ComfyUI ignores weight_correction, symmetric only")

    @property
    def uniform(self) -> bool:
        """5/6-bit storage has no codebook: the codes decode to uniform integers."""
        return self.bits not in (3, 4)

    def rotation_block_size(self, ctx):
        return self._rot(ctx)

    def rotation(self, k, ctx):
        rot = self._rot(ctx)
        if k % rot:
            raise UnsupportedError(f"{self.name}: in_features {k} must be divisible by {rot}")
        return convrot_matrix(k, rot)

    def supports_shape(self, n, k, ctx):
        return k % 16 == 0 and k % self._group(ctx) == 0 and k % self._rot(ctx) == 0

    def freeze(self, w, ctx, *, rotated: bool = False):
        """Scales and level table from the untouched weight.

        comfy_kitchen rotates internally, so this runs on the unrotated weight
        and the returned scales already describe the rotated space that GPTQ
        works in. The packer refits the group scale with ALS after it picks
        codes, so the codes we store have to be chosen here as well.

        For 5/6-bit storage the kernel returns no codebook; the level table is
        the uniform integers `-L..L` that its decoder reads (`_uniform_table`).
        """
        group, rot = self._group(ctx), self._rot(ctx)
        _, s_rel, s_channel, correction, codebook = _quantize_weight(w, self.bits, group, rot)
        if correction is not None:
            raise UnsupportedError(f"{self.name}: GPTQ does not carry the correction term")
        if codebook is None:
            codebook = _uniform_table(self.bits, w.device)
        s_ch = s_channel.float()
        inv_s_ch = torch.where(s_ch == 0, torch.zeros_like(s_ch), s_ch.reciprocal())
        return {
            "s_rel": s_rel.float(),
            "s_channel": s_ch,
            "codebook": codebook.float(),
            "correction": None,
            "group_size": group,
            "_inv_s_channel": inv_s_ch,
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
        group = int(grid.get("group_size", GROUP))
        g = col // group
        if grid.get("_cache_g") == g:
            levels = grid["_cache_levels"]
        else:
            levels = self._levels(grid, g)
            grid["_cache_g"] = g
            grid["_cache_levels"] = levels
        s_ch = grid["s_channel"]
        inv_s_ch = grid.get("_inv_s_channel")
        if inv_s_ch is None:
            scaled = w.float() / s_ch
        else:
            scaled = w.float() * inv_s_ch
        code = (scaled.unsqueeze(1) - levels).abs().argmin(1)
        return levels.gather(1, code.unsqueeze(1)).squeeze(1) * s_ch

    def _codes(self, w, grid):
        """Level index per element on the frozen grid (w already rotated).

        Uniform 5/6-bit tables index the integers -L..L; the stored code is the
        index + 1, which `quantize` applies when it packs.
        """
        n, k = w.shape
        group = int(grid.get("group_size", GROUP))
        groups = k // group
        s_ch = grid["s_channel"].float().view(n, 1)
        inv_s_ch = torch.where(s_ch == 0, torch.zeros_like(s_ch), s_ch.reciprocal())
        cb = grid["codebook"].float().view(1, 1, -1)
        s_rel = grid["s_rel"].float()
        n_levels = cb.shape[-1]
        # Vectorize across groups while capping temporary `[n, cg, group, L]` at ~64 MiB.
        cg = max(1, min(groups, (64 << 20) // max(1, n * group * n_levels * 4)))
        out = []
        for g0 in range(0, groups, cg):
            g1 = min(g0 + cg, groups)
            span = g1 - g0
            levels = (cb * s_rel[:, g0:g1].unsqueeze(-1)).round().clamp_(-127, 127)
            target = (
                w[:, g0 * group : g1 * group].float() * inv_s_ch
            ).reshape(n, span, group, 1)
            codes = (target - levels.unsqueeze(2)).abs().argmin(-1).reshape(n, span * group)
            out.append(codes)
        return torch.cat(out, dim=1).to(torch.int32)

    def quantize(self, w, ctx, *, scale=None, prepared=False, orig_dtype=None):
        n, k = w.shape
        odt = w.dtype if orig_dtype is None else orig_dtype
        group, rot = self._group(ctx), self._rot(ctx)
        if k % rot or k % group:
            raise UnsupportedError(f"{self.name}: in_features {k} must be divisible by {rot}")
        if prepared:
            # Store the codes GPTQ chose, on the scales it compensated against.
            # Repacking through ck would refit those scales and void the loop.
            # The uniform table is ours (the kernel decodes `q - 2^(bits-1)` on its
            # own), so 5/6-bit checkpoints carry no `weight_codebook`; their stored
            # code is the level index + 1.
            assert isinstance(scale, dict)
            codebook = None if self.uniform else scale["codebook"]
            params = _params(scale["s_rel"], scale["s_channel"], None, codebook, w.shape, group, rot, odt)
            codes = self._codes(w, scale)
            if self.uniform:
                codes = codes + 1
            return QuantizedTensor(
                _pack_codes(codes, self.bits), "AsymW4A8Int8Layout", params
            )
        qdata, s_rel, s_channel, correction, codebook = _quantize_weight(w, self.bits, group, rot)
        return QuantizedTensor(
            qdata,
            "AsymW4A8Int8Layout",
            _params(s_rel, s_channel, correction, codebook, w.shape, group, rot, odt),
        )

    def comfy_conf(self, qt):
        p = getattr(qt, "_params", None)
        return {
            "format": self.comfy_format,
            "group_size": int(getattr(p, "group_size", GROUP)),
            "convrot_groupsize": int(getattr(p, "convrot_groupsize", ROT)),
        }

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
    name = comfy_format = FORMATS[3]


@register
class W4A8(_W4A8):
    bits = 4
    name = comfy_format = FORMATS[4]


@register
class W5A8(_W4A8):
    bits = 5
    name = comfy_format = FORMATS[5]


@register
class W6A8(_W4A8):
    bits = 6
    name = comfy_format = FORMATS[6]
