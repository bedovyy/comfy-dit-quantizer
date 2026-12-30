"""Fused Triton kernel for on-the-fly W3A8/W4A8/W5A8/W6A8 per-group FP8 E4M3 `s_rel` fitting.

Replaces ~25 PyTorch kernel launches per 16-column group with a single fused
Triton launch that performs 2-step `D_jj`-weighted ALS followed by +-1 ULP
FP8 E4M3 through-grid search and writes both `s_rel` (fp32) and `s_rel_fp8`
(float8_e4m3fn) directly into the grid's column slice in-place.
"""
from __future__ import annotations

from functools import lru_cache

import torch

from . import (
    HAS_TRITON,
    is_triton_compile_error,
    mark_triton_kernel_failed,
    tl,
    triton,
    triton_available,
    triton_kernel_failed,
)

_E4M3_MAX_FINITE_BITS = 126  # 0x7E


@lru_cache(maxsize=8)
def _fp8_nonneg_table(device_str: str) -> torch.Tensor:
    """127-entry FP32 table indexed by non-negative FP8 E4M3 uint8 bits 0..126."""
    bits = torch.arange(0, _E4M3_MAX_FINITE_BITS + 1, dtype=torch.uint8, device=device_str)
    return bits.view(torch.float8_e4m3fn).float().contiguous()


if HAS_TRITON:

    @triton.jit
    def _w4a8_fit_group_kernel(
        w_ptr,          # [N, G] float (strided)
        sch_ptr,        # [N] fp32
        d_ptr,          # [G] fp32 positive column weights
        cb_ptr,         # [N_LEVELS] fp32 level table
        fp8_tbl_ptr,    # [127] fp32 values for E4M3 bits 0..126
        out_f32_ptr,    # [N, num_groups] fp32 s_rel (write column G_IDX)
        out_u8_ptr,     # [N, num_groups] uint8 view of s_rel_fp8 (write column G_IDX)
        N,
        G_IDX,
        N_LEVELS,
        LMAX,
        stride_wn,
        stride_wg,
        stride_f32_n,
        stride_f32_g,
        stride_u8_n,
        stride_u8_g,
        HAS_D: tl.constexpr,
        UNIFORM: tl.constexpr,
        G_SIZE: tl.constexpr,
        L_PAD: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = rn < N
        rg = tl.arange(0, G_SIZE)
        rl = tl.arange(0, L_PAD)
        mask_l = rl < N_LEVELS

        w_tile = tl.load(
            w_ptr + rn[:, None] * stride_wn + rg[None, :] * stride_wg,
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        sch = tl.load(sch_ptr + rn, mask=mask_n, other=1.0).to(tl.float32)
        sch_safe = tl.maximum(sch, 1e-12)
        cb = tl.load(cb_ptr + rl, mask=mask_l, other=0.0).to(tl.float32)

        if HAS_D:
            d_vec = tl.load(d_ptr + rg).to(tl.float32)
        else:
            d_vec = tl.full([G_SIZE], 1.0, dtype=tl.float32)

        w_abs = tl.abs(w_tile)
        row_amax = tl.max(w_abs, axis=1)
        is_zero = row_amax == 0.0
        amax = tl.maximum(row_amax, 1e-8)

        # 2-step weighted ALS in registers
        if UNIFORM:
            lmax_f = LMAX.to(tl.float32)
            g_scale = tl.maximum(amax / lmax_f, 1e-8)
            for _ in tl.static_range(2):
                q = tl.minimum(
                    tl.maximum(tl.extra.libdevice.rint(tl.div_rn(w_tile, g_scale[:, None])), -lmax_f),
                    lmax_f,
                )
                num = tl.sum(d_vec[None, :] * w_tile * q, axis=1)
                den = tl.maximum(tl.sum(d_vec[None, :] * q * q, axis=1), 1e-8)
                g_scale = tl.maximum(tl.div_rn(num, den), 1e-8)
        else:
            g_scale = amax
            for _ in tl.static_range(2):
                num = tl.zeros([BLOCK_N], dtype=tl.float32)
                den = tl.zeros([BLOCK_N], dtype=tl.float32)
                for j in tl.static_range(G_SIZE):
                    wj = tl.sum(tl.where(rg[None, :] == j, w_tile, 0.0), axis=1)
                    dj = tl.sum(tl.where(rg == j, d_vec, 0.0), axis=0)
                    nj = tl.div_rn(wj, g_scale)
                    dists = tl.where(mask_l[None, :], tl.abs(nj[:, None] - cb[None, :]), 1e30)
                    idx = tl.argmin(dists, axis=1)
                    ql = tl.sum(tl.where(rl[None, :] == idx[:, None], cb[None, :], 0.0), axis=1)
                    num += dj * wj * ql
                    den += dj * ql * ql
                g_scale = tl.maximum(tl.div_rn(num, tl.maximum(den, 1e-8)), 1e-8)

        # Initial FP8 E4M3 bit pattern (0..126) via 7-step binary search on the
        # sorted 127-entry FP8 LUT — avoids `tl.float8e4nv` so this kernel runs
        # natively on SM 8.0/8.6 (RTX 30xx/A100) and RDNA3 as well as newer GPUs.
        s_rel_f32 = tl.where(is_zero, 0.0, tl.minimum(tl.maximum(tl.div_rn(g_scale, sch_safe), 0.0), 448.0))
        lo = tl.zeros([BLOCK_N], dtype=tl.int32)
        hi = tl.full([BLOCK_N], 126, dtype=tl.int32)
        for _ in tl.static_range(7):
            mid = (lo + hi) >> 1
            mid_val = tl.load(fp8_tbl_ptr + mid)
            go_right = mid_val < s_rel_f32
            lo = tl.where(go_right, mid + 1, lo)
            hi = tl.where(go_right, hi, mid)
        lo_prev = tl.maximum(lo - 1, 0)
        v_hi = tl.load(fp8_tbl_ptr + lo)
        v_lo = tl.load(fp8_tbl_ptr + lo_prev)
        raw_i = tl.where(tl.abs(s_rel_f32 - v_lo) <= tl.abs(v_hi - s_rel_f32), lo_prev, lo)
        raw_i = tl.where(is_zero, 0, tl.minimum(tl.maximum(raw_i, 0), 126))

        target = tl.div_rn(w_tile, sch_safe[:, None])

        best_err = tl.full([BLOCK_N], float("inf"), dtype=tl.float32)
        best_bits = raw_i
        best_val = tl.load(fp8_tbl_ptr + raw_i)

        # Evaluate 3 exact FP8 E4M3 neighbours: raw_i, raw_i - 1, raw_i + 1
        for k_off in tl.static_range(3):
            delta = 0 if k_off == 0 else (-1 if k_off == 1 else 1)
            c_bits = tl.minimum(tl.maximum(raw_i + delta, 0), 126)
            c_val = tl.load(fp8_tbl_ptr + c_bits)
            lv = tl.minimum(
                tl.maximum(tl.extra.libdevice.rint(cb[None, :] * c_val[:, None]), -127.0),
                127.0,
            )
            err = tl.zeros([BLOCK_N], dtype=tl.float32)
            for j in tl.static_range(G_SIZE):
                tj = tl.sum(tl.where(rg[None, :] == j, target, 0.0), axis=1)
                dj = tl.sum(tl.where(rg == j, d_vec, 0.0), axis=0)
                dists = tl.where(mask_l[None, :], tl.abs(tj[:, None] - lv), 1e30)
                md = tl.min(dists, axis=1)
                err += dj * md * md
            better = err < best_err
            best_err = tl.where(better, err, best_err)
            best_bits = tl.where(better, c_bits, best_bits)
            best_val = tl.where(better, c_val, best_val)

        final_bits = tl.where(is_zero, 0, best_bits).to(tl.uint8)
        final_val = tl.where(is_zero, 0.0, best_val)
        tl.store(out_f32_ptr + rn * stride_f32_n + G_IDX * stride_f32_g, final_val, mask=mask_n)
        tl.store(out_u8_ptr + rn * stride_u8_n + G_IDX * stride_u8_g, final_bits, mask=mask_n)


def w4a8_fit_group_triton(
    w_group: torch.Tensor,
    s_channel: torch.Tensor,
    level_table: torch.Tensor,
    out_s_rel_f32: torch.Tensor,
    out_s_rel_fp8: torch.Tensor,
    g_idx: int,
    *,
    uniform: bool,
    lmax: int = 0,
    col_weight: torch.Tensor | None = None,
) -> bool:
    """Fused Triton per-group W4A8 FP8 `s_rel` fit writing in-place to column `g_idx`.

    Returns True if executed on Triton, False if caller should use the PyTorch fallback.
    """
    n, g_size = w_group.shape
    n_levels = level_table.numel()
    if (
        triton_kernel_failed("w4a8_fit")
        or not triton_available(w_group.device)
        or g_size not in (8, 16, 32, 64)
        or n_levels > 64
        or out_s_rel_f32.device != w_group.device
        or out_s_rel_fp8.device != w_group.device
    ):
        return False

    l_pad = max(8, 1 << (n_levels - 1).bit_length())
    block_n = 16
    fp8_tbl = _fp8_nonneg_table(str(w_group.device))
    dev = w_group.device
    sch = (
        s_channel
        if (s_channel.device == dev and s_channel.dtype == torch.float32 and s_channel.is_contiguous())
        else s_channel.to(device=dev, dtype=torch.float32).contiguous()
    )
    cb = (
        level_table
        if (level_table.device == dev and level_table.dtype == torch.float32 and level_table.is_contiguous())
        else level_table.to(device=dev, dtype=torch.float32).contiguous()
    )
    has_d = col_weight is not None
    d_t = (
        (
            col_weight
            if (col_weight.device == dev and col_weight.dtype == torch.float32 and col_weight.is_contiguous())
            else col_weight.to(device=dev, dtype=torch.float32).contiguous()
        )
        if has_d
        else cb
    )
    out_u8 = out_s_rel_fp8.view(torch.uint8)
    grid = (triton.cdiv(n, block_n),)
    try:
        _w4a8_fit_group_kernel[grid](
            w_group,
            sch,
            d_t,
            cb,
            fp8_tbl,
            out_s_rel_f32,
            out_u8,
            n,
            g_idx,
            n_levels,
            int(lmax),
            w_group.stride(0),
            w_group.stride(1),
            out_s_rel_f32.stride(0),
            out_s_rel_f32.stride(1),
            out_u8.stride(0),
            out_u8.stride(1),
            HAS_D=has_d,
            UNIFORM=uniform,
            G_SIZE=g_size,
            L_PAD=l_pad,
            BLOCK_N=block_n,
            num_warps=4,
        )
    except Exception as exc:
        if not is_triton_compile_error(exc):
            raise
        mark_triton_kernel_failed("w4a8_fit")
        from ..algo.base import report_runtime_fallback

        report_runtime_fallback(
            "triton_compile",
            f"w4a8_fit Triton kernel failed ({type(exc).__name__}) -> fallback: PyTorch",
            max_immediate=1,
        )
        return False
    return True
