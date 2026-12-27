"""Fused single-pass Triton kernel for AWQ per-channel activation statistics.

Computes per-column `sum(|X|)` (float64) and `max(|X|)` (float32) in one read
of `X` and updates `act_sum` / `act_amax` in place without allocating an
`[M, K]` `x.abs()` buffer, so callers divide by total tokens once at finish()
for an exact token-weighted mean even when sequence length M varies across calls.
"""
from __future__ import annotations

import torch

from . import HAS_TRITON, tl, triton, triton_available

if HAS_TRITON:

    @triton.jit
    def _awq_col_abs_stats_kernel(
        X_ptr,
        Sum_ptr,
        Max_ptr,
        M,
        K,
        stride_xm,
        stride_xk,
        IS_FIRST: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_k = tl.program_id(0)
        rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = rk < K
        rk64 = rk.to(tl.int64)

        acc_sum = tl.zeros((BLOCK_K,), dtype=tl.float32)
        acc_max = tl.zeros((BLOCK_K,), dtype=tl.float32)

        for m0 in range(0, M, BLOCK_M):
            rm = m0 + tl.arange(0, BLOCK_M)
            mask = (rm[:, None] < M) & mask_k[None, :]
            ptrs = (
                X_ptr
                + rm[:, None].to(tl.int64) * stride_xm
                + rk64[None, :] * stride_xk
            )
            vals = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
            av = tl.abs(vals)
            acc_sum += tl.sum(av, axis=0)
            acc_max = tl.maximum(acc_max, tl.max(av, axis=0))

        c_sum = acc_sum.to(tl.float64)
        if IS_FIRST:
            tl.store(Sum_ptr + rk64, c_sum, mask=mask_k)
            tl.store(Max_ptr + rk64, acc_max, mask=mask_k)
        else:
            prev_s = tl.load(Sum_ptr + rk64, mask=mask_k, other=0.0)
            prev_m = tl.load(Max_ptr + rk64, mask=mask_k, other=0.0)
            tl.store(Sum_ptr + rk64, prev_s + c_sum, mask=mask_k)
            tl.store(Max_ptr + rk64, tl.maximum(prev_m, acc_max), mask=mask_k)


def awq_col_abs_stats_accum(
    x: torch.Tensor,
    act_sum: torch.Tensor,
    act_amax: torch.Tensor,
    *,
    is_first: bool = False,
) -> None:
    """Accumulate raw `sum(|x|, dim=0)` into FP64 `act_sum` and `max(|x|, dim=0)` into FP32 `act_amax`.

    `x` is a 2-D `[M, K]` activation tensor; `act_sum` (FP64) and `act_amax`
    (FP32) are 1-D contiguous vectors of length `K`. On CUDA with Triton
    enabled, executes in one fused read of `x` with zero temporary GPU allocations.
    """
    m, k = x.shape
    if m == 0 or k == 0:
        return

    if (
        x.is_cuda
        and act_sum.device == x.device
        and act_amax.device == x.device
        and act_sum.dtype == torch.float64
        and act_amax.dtype == torch.float32
        and act_sum.is_contiguous()
        and act_amax.is_contiguous()
        and triton_available(x.device)
    ):
        block_k = 64 if k >= 2048 else 32
        block_m = 64
        grid = ((k + block_k - 1) // block_k,)
        _awq_col_abs_stats_kernel[grid](
            x,
            act_sum,
            act_amax,
            m,
            k,
            x.stride(0),
            x.stride(1),
            IS_FIRST=is_first,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            num_warps=4,
        )
        return

    # CPU or no-Triton fallback (chunked for large matrices to bound temp memory).
    chunk_rows = max(1, (16 * 1024 * 1024) // max(1, k))
    if m <= chunk_rows:
        xa = x.abs()
        c_sum = xa.sum(dim=0, dtype=torch.float64)
        c_max = xa.amax(dim=0).float()
    else:
        c_sum = torch.zeros(k, dtype=torch.float64, device=x.device)
        c_max = torch.zeros(k, dtype=torch.float32, device=x.device)
        for m0 in range(0, m, chunk_rows):
            xa = x[m0 : m0 + chunk_rows].abs()
            c_sum.add_(xa.sum(dim=0, dtype=torch.float64))
            torch.maximum(c_max, xa.amax(dim=0).float(), out=c_max)

    if c_sum.device != act_sum.device:
        c_sum = c_sum.to(act_sum.device)
        c_max = c_max.to(act_amax.device)
    if is_first:
        act_sum.copy_(c_sum.to(act_sum.dtype))
        act_amax.copy_(c_max)
    else:
        act_sum.add_(c_sum.to(act_sum.dtype))
        torch.maximum(act_amax, c_max, out=act_amax)
