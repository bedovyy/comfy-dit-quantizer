"""NVFP4: 4-bit codes, per-16 block scales, one per-tensor scale.

The kernel derives the per-16 block scales from the weight, so `freeze` fixes
them from the untouched weight and the GPTQ loop rounds onto that frozen grid
(`quantize_block`); `quantize(..., prepared=True)` packs the codes the loop
chose on the same scales. Without that the loop would round each column against
a scale derived from the column alone (a per-element scale), and the packed
checkpoint would use a different grid than the loop compensated against.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from comfy_kitchen import dequantize_nvfp4, quantize_nvfp4
from comfy_kitchen.float_utils import (
    F4_E2M1_MAX,
    F8_E4M3_MAX,
    _f32_to_floatx_unpacked,
    pack_uint4,
    roundup,
    to_blocked,
)
from comfy_kitchen.tensor import QuantizedTensor, TensorCoreNVFP4Layout

from ..scale import resolve
from .base import QuantType, UnsupportedError, register

F8_MAX = 448.0
F4_MAX = 6.0
BLOCK = 16

# E2M1 decode table in code order (sign in bit 3), same as comfy_kitchen's
# `E2M1_LUT`; `test_frozen_grid_reproduces_the_kernel` checks the pairing with
# `_f32_to_floatx_unpacked` against the kernel's own quantizer.
_E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
)


def _pad(w: torch.Tensor) -> tuple[torch.Tensor, int]:
    pad = (-w.shape[1]) % BLOCK
    return (F.pad(w, (0, pad)) if pad else w), pad


def _padded(w: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Zero-pad to the 16x16 alignment the layout stores (rows and columns)."""
    n, k = w.shape
    n_pad, k_pad = roundup(n, BLOCK), roundup(k, BLOCK)
    if (n_pad, k_pad) == (n, k):
        return w, n_pad, k_pad
    return F.pad(w, (0, k_pad - k, 0, n_pad - n)), n_pad, k_pad


def _block_scales(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """The kernel's per-16 fp8 block scales of `w` under tensor scale `s`.

    Mirrors `comfy_kitchen.backends.eager.quantization.quantize_nvfp4`:
    block scale = amax_16 / 6 / s, clamped to fp8 e4m3; a zero block gets 0.
    Shape `[n_pad, k_pad // 16]`, float8_e4m3fn.
    """
    wp, n_pad, k_pad = _padded(w)
    shape = (n_pad, k_pad // BLOCK)
    if float(s.float()) == 0.0:
        # An all-zero weight gives scale 0; 0/0 below would be NaN and the
        # `total == 0` masks would not catch it (NaN == 0 is False).
        return torch.zeros(shape, dtype=torch.float8_e4m3fn, device=w.device)
    amax = wp.reshape(n_pad, k_pad // BLOCK, BLOCK).abs().amax(-1).float()
    raw = (amax / F4_E2M1_MAX) / s.float()
    return torch.clamp(raw, max=F8_E4M3_MAX).to(torch.float8_e4m3fn)


def _codes(x: torch.Tensor) -> torch.Tensor:
    """E2M1 codes for values already divided by their total scale."""
    return _f32_to_floatx_unpacked(x.clamp(-F4_E2M1_MAX, F4_E2M1_MAX), 2, 1)


def _e2m1_deq(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact branchless GPU FP4 E2M1 round-to-nearest-even (dequantized value).

    Matches `_E2M1[_codes(x).long()]` across all 7 midpoints (ties to even:
    0.25->0.0, 0.75->1.0, 1.25->1.0, 1.75->2.0, 2.5->2.0, 3.5->4.0, 5.0->4.0)
    without host-to-device LUT copies or `_f32_to_floatx_unpacked`'s ~25 kernels.
    """
    ax = x.abs()
    q = torch.where(ax > 0.25, 0.5, 0.0)
    q = torch.where(ax >= 0.75, 1.0, q)
    q = torch.where(ax > 1.25, 1.5, q)
    q = torch.where(ax >= 1.75, 2.0, q)
    q = torch.where(ax > 2.50, 3.0, q)
    q = torch.where(ax >= 3.50, 4.0, q)
    q = torch.where(ax > 5.00, 6.0, q)
    return torch.copysign(q, x)


@register
class NVFP4(QuantType):
    name = "nvfp4"
    comfy_format = "nvfp4"
    algorithms = frozenset({"rtn", "gptq"})
    # Block scales are per 16 columns; a block-local (carry off) loop must stay
    # inside one block or a pushed column meets a scale that never saw it.
    algo_block = BLOCK

    def _qd(self, w, scale):
        wp, pad = _pad(w)
        q, block_scale = quantize_nvfp4(wp, scale, pad_16x=bool(pad))
        out = dequantize_nvfp4(q, scale, block_scale, w.dtype)
        return out[:, : w.shape[1]] if pad else out

    def make_scale(self, w, ctx):
        return resolve(w, ctx.scale, F8_MAX * F4_MAX, self._qd)

    def freeze(self, w, ctx, *, rotated: bool = False):
        """Tensor scale and per-16 fp8 block scales from the untouched weight."""
        s = self.make_scale(w, ctx).float()
        bs = _block_scales(w, s)
        total = s * bs[: w.shape[0]].float()
        inv = torch.where(total == 0, torch.zeros_like(total), total.reciprocal())
        return {"scale": s, "block_scale": bs, "_total": total, "_inv": inv}

    def grid_step(self, grid):
        # The grid is a dict now: without this the trust region would silently
        # turn off (base returns None for non-tensor grids).
        if not isinstance(grid, dict):
            return None
        if "_total" in grid:
            return float(grid["_total"].abs().mean())
        return float((grid["scale"].float() * grid["block_scale"].float()).abs().mean())

    def quantize_block(self, w, grid, col=None):
        if col is None:
            raise UnsupportedError("nvfp4: GPTQ needs the column index for its block")
        b = col // BLOCK
        if "_total" in grid and "_inv" in grid:
            total = grid["_total"][:, b]
            inv = grid["_inv"][:, b]
            return _e2m1_deq(w.float() * inv) * total
        # Fallback when a caller constructs the grid dict manually without cached reciprocals.
        bs = grid["block_scale"][: w.shape[0], b].float()
        total = grid["scale"].float() * bs
        inv = torch.where(total == 0, torch.zeros_like(total), total.reciprocal())
        return _e2m1_deq(w.float() * inv) * total

    def _pack(self, w, s, block_scale, orig_dtype=None) -> QuantizedTensor:
        """Pack the codes for values already on the frozen block grid."""
        wp, n_pad, k_pad = _padded(w)
        total = s.float() * block_scale.float()  # [n_pad, k_pad // 16]
        zero = total == 0
        safe = torch.where(zero, torch.ones_like(total), total)
        x = wp.float().reshape(n_pad, k_pad // BLOCK, BLOCK) / safe.unsqueeze(-1)
        x = torch.where(zero.unsqueeze(-1), torch.zeros_like(x), x).reshape(n_pad, k_pad)
        qdata = pack_uint4(_codes(x), hi_first=True)
        params = TensorCoreNVFP4Layout.Params(
            scale=s,
            block_scale=to_blocked(block_scale.to(torch.float8_e4m3fn), flatten=False),
            orig_dtype=w.dtype if orig_dtype is None else orig_dtype,
            orig_shape=tuple(w.shape),
        )
        return QuantizedTensor(qdata, "TensorCoreNVFP4Layout", params)

    def quantize(self, w, ctx, *, scale=None, prepared=False, orig_dtype=None):
        odt = w.dtype if orig_dtype is None else orig_dtype
        if prepared:
            if not isinstance(scale, dict):
                raise UnsupportedError("nvfp4: prepared=True expects the grid from freeze()")
            return self._pack(w, scale["scale"], scale["block_scale"], orig_dtype=odt)
        s = self.make_scale(w, ctx) if scale is None else scale
        if not torch.is_tensor(s):
            s = torch.tensor(s, dtype=torch.float32, device=w.device)
        if float(s.float()) == 0.0:
            # All-zero weight: the kernel would divide 0/0 (scale 0); pack the
            # zero codes on zero block scales instead.
            return self._pack(w, s.float(), _block_scales(w, s), orig_dtype=odt)
        q, params = TensorCoreNVFP4Layout.quantize(w, scale=s)
        if orig_dtype is not None and params.orig_dtype != orig_dtype:
            from dataclasses import replace

            params = replace(params, orig_dtype=orig_dtype)
        return QuantizedTensor(q, "TensorCoreNVFP4Layout", params)

    @classmethod
    def load(cls, prefix, get, conf):
        q = get(prefix)
        block_scale = get(f"{prefix}_scale")
        tensor_scale = get(f"{prefix}_scale_2").float()
        k = q.shape[1] * 2
        params = TensorCoreNVFP4Layout.Params(
            scale=tensor_scale,
            block_scale=block_scale,
            orig_dtype=torch.bfloat16,
            orig_shape=(q.shape[0], k),
        )
        return QuantizedTensor(q, "TensorCoreNVFP4Layout", params).dequantize()
