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

from ..ptq.kernels.w4a8_fit import w4a8_fit_group_triton
from .base import (
    QuantType,
    UnsupportedError,
    compute_channel_refit,
    convrot_matrix,
    register,
    validate_convrot_groupsize,
    validate_positive_int,
)

GROUP = 16
ROT = 256
FORMATS = {3: "w3a8_int8", 4: "asym_w4a8_int8", 5: "w5a8_int8", 6: "w6a8_int8"}
_E4M3_MAX_FINITE_BITS = 0x7E
_CHANNEL_HEADROOM = 1.02


def _uniform_table(bits: int, device) -> torch.Tensor:
    """Levels a uniform code decodes to: the integers -L..L (L = 2^(bits-1) - 1).

    The stored code is the level index + 1 (1..2L+1); comfy_kitchen's decoder
    unpacks it back with `q - 2^(bits-1)`.
    """
    lmax = (1 << (bits - 1)) - 1
    return torch.arange(-lmax, lmax + 1, dtype=torch.float32, device=device)


def _default_codebook(bits: int, device) -> torch.Tensor:
    """Level table in ascending order: Lloyd-Max codebook for 3/4-bit, uniform -L..L for 5/6-bit."""
    if bits in (3, 4):
        from comfy_kitchen.tensor.w4a8_packed import default_w4a8_codebook

        return default_w4a8_codebook(1 << bits, device=device).float().contiguous()
    return _uniform_table(bits, device)


def _nearest_sorted_idx(x: torch.Tensor, levels_1d: torch.Tensor) -> torch.Tensor:
    """Nearest index into ascending 1-D `levels_1d` for every element of `x`."""
    pos = torch.searchsorted(levels_1d, x.contiguous())
    last = levels_1d.numel() - 1
    lo = (pos - 1).clamp(0, last)
    hi = pos.clamp(0, last)
    d_lo = (x - levels_1d[lo]).abs()
    d_hi = (x - levels_1d[hi]).abs()
    return torch.where(d_hi < d_lo, hi, lo).to(torch.long)


@torch.no_grad()
def _pick_group_s_rel_fp8(
    group_w: torch.Tensor,
    s_channel: torch.Tensor,
    level_table: torch.Tensor,
    *,
    uniform: bool,
    lmax: int = 0,
    col_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit FP8 E4M3 `s_rel` via 2-step (optionally `D_jj`-weighted) ALS + +-1 ULP E4M3 search.

    Accepts either a single group `[N, G]` (on-the-fly during PTQ) or batched
    groups `[N, M, G]` (initial freeze / `actorder` / `rtn_frozen`). Returns
    `(s_rel_fp8, s_rel_f32)` with shape `[N]` or `[N, M]`.
    """
    batched = group_w.ndim == 3
    if batched:
        n, m, g = group_w.shape
        w2 = group_w.float().reshape(n * m, g)
        sch = s_channel.float().reshape(n, 1).expand(n, m).reshape(n * m)
    else:
        w2 = group_w.float()
        sch = s_channel.float().reshape(-1)
        g = w2.shape[-1]

    d = (
        col_weight.to(device=w2.device, dtype=torch.float32).reshape(1, g)
        if col_weight is not None
        else None
    )

    amax = w2.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    if uniform:
        g_scale = (amax / float(lmax)).clamp(min=1e-8)
        q = ((w2 / g_scale).round().clamp(-lmax, lmax) + lmax).to(torch.long)
        for _ in range(2):
            ql = level_table[q]
            wd = w2 if d is None else (w2 * d)
            qd = ql if d is None else (ql * d)
            g_scale = (
                (wd * ql).sum(-1, keepdim=True)
                / (qd * ql).sum(-1, keepdim=True).clamp(min=1e-8)
            ).clamp(min=1e-8)
            q = ((w2 / g_scale).round().clamp(-lmax, lmax) + lmax).to(torch.long)
    else:
        g_scale = amax
        q = _nearest_sorted_idx(w2 / g_scale, level_table)
        for _ in range(2):
            ql = level_table[q]
            wd = w2 if d is None else (w2 * d)
            qd = ql if d is None else (ql * d)
            g_scale = (
                (wd * ql).sum(-1, keepdim=True)
                / (qd * ql).sum(-1, keepdim=True).clamp(min=1e-8)
            ).clamp(min=1e-8)
            q = _nearest_sorted_idx(w2 / g_scale, level_table)

    # Zero groups map cleanly to 0 scale without uint8 underflow.
    is_zero = w2.abs().amax(dim=-1) == 0
    s_rel_f32 = (g_scale.squeeze(-1) / sch.clamp(min=1e-12)).clamp(min=0.0, max=448.0)
    s_rel_f32 = torch.where(is_zero, torch.zeros_like(s_rel_f32), s_rel_f32)
    s_rel_fp8 = s_rel_f32.to(torch.float8_e4m3fn)
    raw_i = s_rel_fp8.view(torch.uint8).to(torch.int16)
    cands = [
        s_rel_fp8.float(),
        (raw_i - 1).clamp(min=0, max=_E4M3_MAX_FINITE_BITS).to(torch.uint8).view(torch.float8_e4m3fn).float(),
        (raw_i + 1).clamp(min=0, max=_E4M3_MAX_FINITE_BITS).to(torch.uint8).view(torch.float8_e4m3fn).float(),
    ]

    target = (w2 / sch.clamp(min=1e-12).unsqueeze(-1)).contiguous()
    best_s = cands[0]
    best_err = torch.full((w2.shape[0],), float("inf"), device=w2.device, dtype=torch.float32)
    last = level_table.numel() - 1
    for c in cands:
        lv = (level_table.view(1, -1) * c.unsqueeze(-1)).round_().clamp_(-127.0, 127.0).contiguous()
        pos = torch.searchsorted(lv, target)
        lo = (pos - 1).clamp(0, last)
        hi = pos.clamp(0, last)
        v_lo = torch.gather(lv, 1, lo)
        v_hi = torch.gather(lv, 1, hi)
        rec = torch.where((target - v_hi).abs() < (target - v_lo).abs(), v_hi, v_lo)
        sq = (rec - target).pow_(2)
        err = sq.sum(dim=-1) if d is None else (sq * d).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, c, best_s)

    best_fp8 = best_s.to(torch.float8_e4m3fn)
    best_f32 = best_fp8.float()
    if batched:
        return best_fp8.reshape(n, m), best_f32.reshape(n, m)
    return best_fp8, best_f32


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
    option_types = {
        "group_size": validate_positive_int,
        "convrot_groupsize": validate_convrot_groupsize,
        "symmetric": bool,
    }
    option_defaults = {"group_size": GROUP, "convrot_groupsize": ROT}
    option_hidden = frozenset({"symmetric"})
    freeze_needs_unrotated = False

    # Experimental knobs; the defaults are the measured configuration.
    def _group(self, ctx):
        return int(ctx.opt("group_size", GROUP))

    def actorder_group_size(self, ctx):
        return self._group(ctx)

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

    def freeze(self, w, ctx, *, rotated: bool = False, H: torch.Tensor | None = None):
        """Initialize per-channel headroom scale, codebook, and FP8 E4M3 group scales.

        Operates directly on the FP32 rotated weight (no redundant upfront
        comfy_kitchen RTN quantization). Adds 2% `s_channel` headroom so
        LDLQ/GPTQ-shifted weights stay inside [-127, 127], and enables
        on-the-fly per-group `s_rel` FP8 +-1 ULP refitting (`fit_group`) when
        the column loop runs without `actorder`.
        """
        group = self._group(ctx)
        w_rot = w if rotated else self.rotate_weight(w, ctx)
        wf = w_rot.float()
        n, k = wf.shape
        codebook = _default_codebook(self.bits, wf.device)
        s_ch = (wf.abs().amax(dim=1) * _CHANNEL_HEADROOM / 127.0).clamp(min=1e-8)
        inv_s_ch = s_ch.reciprocal()
        lmax = (1 << (self.bits - 1)) - 1 if self.uniform else 0
        s_rel_fp8, s_rel_f32 = _pick_group_s_rel_fp8(
            wf.reshape(n, k // group, group),
            s_ch,
            codebook,
            uniform=self.uniform,
            lmax=lmax,
        )
        return {
            "s_rel": s_rel_f32.contiguous(),
            "s_rel_fp8": s_rel_fp8.contiguous(),
            "s_channel": s_ch.contiguous(),
            "codebook": codebook,
            "correction": None,
            "group_size": group,
            "_inv_s_channel": inv_s_ch.contiguous(),
            "_on_the_fly": True,
        }

    def on_the_fly_group_size(self, grid) -> int | None:
        if isinstance(grid, dict) and grid.get("_on_the_fly"):
            return int(grid.get("group_size", GROUP))
        return None

    def fit_group(
        self,
        w_group: torch.Tensor,
        grid,
        g: int,
        col_weight: torch.Tensor | None = None,
    ) -> None:
        lmax = (1 << (self.bits - 1)) - 1 if self.uniform else 0
        if "s_rel_fp8" in grid and w4a8_fit_group_triton(
            w_group,
            grid["s_channel"],
            grid["codebook"],
            grid["s_rel"],
            grid["s_rel_fp8"],
            g,
            uniform=self.uniform,
            lmax=lmax,
            col_weight=col_weight,
        ):
            grid.pop("_cache_g", None)
            grid.pop("_cache_levels", None)
            return
        s_fp8, s_f32 = _pick_group_s_rel_fp8(
            w_group,
            grid["s_channel"],
            grid["codebook"],
            uniform=self.uniform,
            lmax=lmax,
            col_weight=col_weight,
        )
        grid["s_rel"][:, g] = s_f32
        if "s_rel_fp8" in grid:
            grid["s_rel_fp8"][:, g] = s_fp8
        grid.pop("_cache_g", None)
        grid.pop("_cache_levels", None)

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

    def refit_channel(self, w, wq, H, *, mode: str = "ls", dXXT: torch.Tensor | None = None):
        """Per-output-row rescale under the calibration Gram, absorbed into FP32 `s_channel`."""
        return compute_channel_refit(w, wq, H, mode=mode, dXXT=dXXT)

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
            s_f = s_ch.float()
            s_safe = torch.where(s_f == 0, torch.ones_like(s_f), s_f)
            scaled = torch.where(s_f == 0, torch.zeros_like(w, dtype=torch.float32), w.float() / s_safe)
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
            # Store s_rel as float8_e4m3fn so ComfyUI's fast W4A8 decode GEMV
            # kernel activates (float32 s_rel falls back to slow generic path).
            s_rel_out = (
                scale["s_rel_fp8"]
                if "s_rel_fp8" in scale
                else scale["s_rel"].to(torch.float8_e4m3fn)
            )
            params = _params(s_rel_out, scale["s_channel"], None, codebook, w.shape, group, rot, odt)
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
        conf = {
            "format": self.comfy_format,
            "group_size": int(getattr(p, "group_size", GROUP)),
            "convrot_groupsize": int(getattr(p, "convrot_groupsize", ROT)),
        }
        return self._attach_ditquant_meta(conf, qt)

    @classmethod
    def load(cls, prefix, get, conf):
        from .base import load_orig_dtype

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
            orig_dtype=load_orig_dtype(conf),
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
