"""NVFP4: 4-bit E2M1 codes, per-16 FP8 E4M3 block scales, one per-tensor FP32 scale.

By default (`four_over_six=True`, `scale_sweep=True`), normalizes the global
tensor scale with `E4M3_MAX_46 = 256.0` (Four-Over-Six headroom so even the
hottest block can select E2M1 max=4 at 1.5× scale = 384 <= 448) and sweeps all
126 valid positive FP8 E4M3 block scales in a single fused Triton kernel:
- RTN / no Hessian: minimizes per-block MSE (`nvfp4_sweep_mse`).
- PTQ (`ldlq` / `gptq` / `gptaq`): initializes with Local-Hessian `dw^T H_b dw`
  (`nvfp4_sweep_hessian`) and refits each 16-column block on-the-fly under exact
  diagonal post-feedback weights `D_jj` (`nvfp4_sweep_diag`, `L_jj^2` for LDLQ
  or `1/U_jj^2` for GPTQ) right before quantizing it (when `actorder` is off).

Produces 100% stock `TensorCoreNVFP4Layout` checkpoints with zero ComfyUI /
`comfy_kitchen` runtime changes. Set rule options `four_over_six: false` and
`scale_sweep: false` to reproduce the legacy naive `amax_16 / 6 / s` baseline.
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

from ..ptq.kernels.nvfp4_sweep import (
    extract_diag_blocks,
    nvfp4_sweep_diag,
    nvfp4_sweep_hessian,
    nvfp4_sweep_mse,
)
from ..scale import resolve
from .base import QuantType, UnsupportedError, normalize_input_scale, register

F8_MAX = 448.0
F8_MAX_46 = 256.0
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


def _block_scales(
    w: torch.Tensor,
    s: torch.Tensor,
    *,
    scale_sweep: bool = False,
    H_blocks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-16 FP8 E4M3 block scales of `w` under tensor scale `s`.

    Shape `[n_pad, k_pad // 16]`, `float8_e4m3fn`.
    """
    wp, n_pad, k_pad = _padded(w)
    shape = (n_pad, k_pad // BLOCK)
    if float(s.float()) == 0.0:
        return torch.zeros(shape, dtype=torch.float8_e4m3fn, device=w.device)
    if scale_sweep:
        if H_blocks is not None:
            return nvfp4_sweep_hessian(wp, s, H_blocks, block_size=BLOCK)
        return nvfp4_sweep_mse(wp, s, block_size=BLOCK)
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
    supports_input_scale = True
    supports_awq = True
    option_types = {
        "four_over_six": bool,
        "scale_sweep": bool,
        "input_scale": normalize_input_scale,
        "awq": bool,
    }
    option_defaults = {
        "four_over_six": True,
        "scale_sweep": True,
        "input_scale": False,
        "awq": False,
    }
    # Block scales are per 16 columns; a block-local (carry off) loop must stay
    # inside one block or a pushed column meets a scale that never saw it.
    algo_block = BLOCK

    def _four_over_six(self, ctx) -> bool:
        return bool(ctx.opt("four_over_six", True))

    def _scale_sweep(self, ctx) -> bool:
        return bool(ctx.opt("scale_sweep", True))

    def actorder_group_size(self, ctx) -> int | None:
        return BLOCK if self._scale_sweep(ctx) else None

    def _maxval(self, ctx) -> float:
        return (F8_MAX_46 if self._four_over_six(ctx) else F8_MAX) * F4_MAX

    def make_input_scale(self, amax: float, ctx) -> torch.Tensor | None:
        if amax <= 0.0:
            return None
        # ComfyUI's quantize_nvfp4 divides activation blocks by F8_MAX * F4_MAX (448 * 6 = 2688).
        return torch.tensor([float(amax) / (F8_MAX * F4_MAX)], dtype=torch.float32)

    def _qd(self, w, scale):
        wp, pad = _pad(w)
        q, block_scale = quantize_nvfp4(wp, scale, pad_16x=bool(pad))
        out = dequantize_nvfp4(q, scale, block_scale, w.dtype)
        return out[:, : w.shape[1]] if pad else out

    def make_scale(self, w, ctx, H: torch.Tensor | None = None):
        return resolve(w, ctx.scale, self._maxval(ctx), self._qd, H=H)

    def freeze_needs_hessian(self, ctx) -> bool:
        return self._scale_sweep(ctx) or ctx.scale == "mse"

    def freeze(self, w, ctx, *, rotated: bool = False, H: torch.Tensor | None = None):
        """Tensor scale and per-16 FP8 block scales (126-candidate MSE / Local-Hessian sweep)."""
        sweep = self._scale_sweep(ctx)
        H_blocks = extract_diag_blocks(H, BLOCK) if (H is not None and sweep) else None
        h_for_scale = None
        if ctx.scale == "mse" and H is not None:
            if H.ndim == 3:
                h_for_scale = H.diagonal(dim1=1, dim2=2).reshape(-1)[: w.shape[1]]
            elif H.ndim == 2:
                h_for_scale = H.diagonal().clamp_min(1e-12)
            elif H.ndim == 1:
                h_for_scale = H
        s = self.make_scale(w, ctx, H=h_for_scale).float()
        bs = _block_scales(w, s, scale_sweep=sweep, H_blocks=H_blocks)
        total = (s * bs[: w.shape[0]].float()).contiguous()
        inv = torch.where(total == 0, torch.zeros_like(total), total.reciprocal()).contiguous()
        return {
            "scale": s,
            "block_scale": bs.contiguous(),
            "_total": total,
            "_inv": inv,
            "_on_the_fly": sweep,
        }

    def on_the_fly_group_size(self, grid) -> int | None:
        if isinstance(grid, dict) and grid.get("_on_the_fly"):
            return BLOCK
        return None

    def fit_group(
        self,
        w_group: torch.Tensor,
        grid,
        g: int,
        col_weight: torch.Tensor | None = None,
    ) -> None:
        s = grid["scale"]
        if float(s.float()) == 0.0:
            return
        n = w_group.shape[0]
        if col_weight is not None:
            bs_g = nvfp4_sweep_diag(w_group, s, col_weight)
        else:
            bs_g = nvfp4_sweep_mse(w_group, s, block_size=BLOCK).squeeze(1)
        tot_g = s.float() * bs_g.float()
        inv_g = torch.where(tot_g == 0, torch.zeros_like(tot_g), tot_g.reciprocal())
        grid["block_scale"][:n, g] = bs_g
        grid["_total"][:, g] = tot_g
        grid["_inv"][:, g] = inv_g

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
        s = s.to(device=w.device, dtype=torch.float32)
        if float(s) == 0.0:
            # All-zero weight: the kernel would divide 0/0 (scale 0); pack the
            # zero codes on zero block scales instead.
            return self._pack(w, s, _block_scales(w, s, scale_sweep=False), orig_dtype=odt)
        if self._scale_sweep(ctx):
            bs = _block_scales(w, s, scale_sweep=True)
            return self._pack(w, s, bs, orig_dtype=odt)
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
