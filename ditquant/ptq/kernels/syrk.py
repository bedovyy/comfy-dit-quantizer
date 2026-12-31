"""Packed lower-triangle Hessian SYRK and GPU triangle pack/unpack kernels.

Accumulates `H += alpha * X^T X` directly into `[n_tiles, 128, 128]` FP32
lower-triangular tiles (~2*K^2 bytes vs 4*K^2 dense), reading BF16/FP16
activations natively without temporary FP32 casts and preserving IEEE FP32
precision for FP32 activations.
"""
from __future__ import annotations

import math

import torch

from . import HAS_TRITON, tl, triton

SYRK_TILE = 128
MIN_PACKED_K = 128


def packed_tile_count(k: int, tile: int = SYRK_TILE) -> int:
    t = (k + tile - 1) // tile
    return t * (t + 1) // 2


def packed_tile_bytes(k: int, tile: int = SYRK_TILE) -> int:
    """VRAM bytes for packed lower-triangle FP32 tiles (or dense K*K for small K)."""
    if k < MIN_PACKED_K:
        return k * k * 4
    return packed_tile_count(k, tile) * tile * tile * 4


if HAS_TRITON:

    @triton.jit
    def _pid_to_tril_tile(pid):
        """Map linear lower-triangular tile id in `[0, T*(T+1)//2)` -> `(tm, tn)`, `tm >= tn`."""
        tm = tl.floor((tl.sqrt(8.0 * pid.to(tl.float64) + 1.0) - 1.0) * 0.5).to(tl.int32)
        tri = (tm * (tm + 1)) // 2
        tm = tl.where(tri > pid, tm - 1, tm)
        tri = (tm * (tm + 1)) // 2
        tm = tl.where(tri + tm + 1 <= pid, tm + 1, tm)
        tri = (tm * (tm + 1)) // 2
        return tm, pid - tri

    @triton.jit
    def _syrk_packed_tiles_kernel(
        X_ptr,
        H_tiles_ptr,
        M,
        K,
        T_TILES,
        stride_xm,
        stride_xk,
        ALPHA,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        INPUT_PREC: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tm_raw, tn_raw = _pid_to_tril_tile(pid)
        if GROUP_M > 1:
            # 2D L2 cache swizzling within each GROUP_M-row horizontal strip of the
            # lower triangle: rectangular tiles iterate column-major so adjacent
            # programs share X[:, tn] in L2; the h*(h+1)/2 diagonal corner uses
            # a local triangle mapping. Bijection with zero wasted programs.
            strip = tm_raw // GROUP_M
            r0 = strip * GROUP_M
            h = tl.minimum(GROUP_M, T_TILES - r0)
            strip_start = (r0 * (r0 + 1)) // 2
            local = pid - strip_start
            rect_n = r0 * h
            in_rect = local < rect_n
            tri_local = tl.maximum(local - rect_n, 0)
            dtm, dtn = _pid_to_tril_tile(tri_local)
            tm = tl.where(in_rect, r0 + (local % h), r0 + dtm)
            tn = tl.where(in_rect, local // h, r0 + dtn)
            tile_idx = (tm * (tm + 1)) // 2 + tn
        else:
            tm, tn = tm_raw, tn_raw
            tile_idx = pid

        rm = tm * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = tn * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = rm < K
        mask_n = rn < K
        rm64 = rm.to(tl.int64)
        rn64 = rn.to(tl.int64)
        acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)

        for k0 in range(0, M, BLOCK_K):
            rk = k0 + tl.arange(0, BLOCK_K)
            mask_k = rk < M
            rk64 = rk.to(tl.int64)
            a = tl.load(
                X_ptr + rk64[None, :] * stride_xm + rm64[:, None] * stride_xk,
                mask=mask_k[None, :] & mask_m[:, None],
                other=0.0,
            )
            b = tl.load(
                X_ptr + rk64[:, None] * stride_xm + rn64[None, :] * stride_xk,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b, acc, input_precision=INPUT_PREC, out_dtype=tl.float32)

        tile_offset = tile_idx.to(tl.int64) * (BLOCK_M * BLOCK_M)
        offs = (
            tl.arange(0, BLOCK_M)[:, None].to(tl.int64) * BLOCK_M
            + tl.arange(0, BLOCK_M)[None, :].to(tl.int64)
        )
        ptrs = H_tiles_ptr + tile_offset + offs
        prev = tl.load(ptrs)
        tl.store(ptrs, prev + ALPHA * acc)

    @triton.jit
    def _tiles_to_dense_kernel(
        Tiles_ptr,
        Out_ptr,
        K,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tm, tn = _pid_to_tril_tile(pid)

        tile_offset = pid.to(tl.int64) * (BLOCK_M * BLOCK_M)
        im = tl.arange(0, BLOCK_M)
        in_ = tl.arange(0, BLOCK_M)
        tile = tl.load(
            Tiles_ptr
            + tile_offset
            + im[:, None].to(tl.int64) * BLOCK_M
            + in_[None, :].to(tl.int64)
        )
        rm = (tm * BLOCK_M + im).to(tl.int64)
        rn = (tn * BLOCK_M + in_).to(tl.int64)
        mask_mn = (rm[:, None] < K) & (rn[None, :] < K)

        if tm == tn:
            is_lower = im[:, None] >= in_[None, :]
            sym = tl.where(is_lower, tile, tl.trans(tile))
            tl.store(Out_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on, sym, mask=mask_mn)
        else:
            tl.store(Out_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on, tile, mask=mask_mn)
            mask_nm = (rn[:, None] < K) & (rm[None, :] < K)
            tl.store(
                Out_ptr + rn[:, None] * stride_om + rm[None, :] * stride_on,
                tl.trans(tile),
                mask=mask_nm,
            )

    @triton.jit
    def _tiles_to_tril_1d_kernel(
        Tiles_ptr,
        Out_ptr,
        K,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tm, tn = _pid_to_tril_tile(pid)

        tile_offset = pid.to(tl.int64) * (BLOCK_M * BLOCK_M)
        im = tl.arange(0, BLOCK_M)
        in_ = tl.arange(0, BLOCK_M)
        tile = tl.load(
            Tiles_ptr
            + tile_offset
            + im[:, None].to(tl.int64) * BLOCK_M
            + in_[None, :].to(tl.int64)
        )
        rm = (tm * BLOCK_M + im).to(tl.int64)
        rn = (tn * BLOCK_M + in_).to(tl.int64)
        mask = (rm[:, None] < K) & (rn[None, :] < K) & (rm[:, None] >= rn[None, :])
        dst_idx = (rm[:, None] * (rm[:, None] + 1)) // 2 + rn[None, :]
        tl.store(Out_ptr + dst_idx, tile, mask=mask)

    @triton.jit
    def _pack_corr16_tril_1d_kernel(
        In_ptr,
        InvSd_ptr,
        Diag_ptr,
        Out_ptr,
        K,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tm, tn = _pid_to_tril_tile(pid)

        im = tl.arange(0, BLOCK_M)
        in_ = tl.arange(0, BLOCK_M)
        rm = (tm * BLOCK_M + im).to(tl.int64)
        rn = (tn * BLOCK_M + in_).to(tl.int64)
        mask = (rm[:, None] < K) & (rn[None, :] < K) & (rm[:, None] >= rn[None, :])
        idx = (rm[:, None] * (rm[:, None] + 1)) // 2 + rn[None, :]

        val = tl.load(In_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        inv_m = tl.load(InvSd_ptr + rm, mask=rm < K, other=0.0).to(tl.float32)
        inv_n = tl.load(InvSd_ptr + rn, mask=rn < K, other=0.0).to(tl.float32)
        corr = val * (inv_m[:, None] * inv_n[None, :])
        corr = tl.where(corr == corr, corr, 0.0)
        corr = tl.minimum(tl.maximum(corr, -1.0), 1.0)
        scaled = corr * 32767.0
        q = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5))
        if tm == tn:
            dm = tl.load(Diag_ptr + rm, mask=rm < K, other=0.0).to(tl.float32)
            is_diag = rm[:, None] == rn[None, :]
            q = tl.where(is_diag, tl.where(dm[:, None] > 0.0, 32767.0, 0.0), q)
        tl.store(Out_ptr + idx, q.to(tl.int16), mask=mask)

    @triton.jit
    def _unpack_tril_1d_kernel(
        In_ptr,
        Scale_ptr,
        Diag_ptr,
        Out_ptr,
        K,
        stride_om,
        stride_on,
        HAS_SCALE: tl.constexpr,
        HAS_DIAG: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tm, tn = _pid_to_tril_tile(pid)

        im = tl.arange(0, BLOCK_M)
        in_ = tl.arange(0, BLOCK_M)
        rm = (tm * BLOCK_M + im).to(tl.int64)
        rn = (tn * BLOCK_M + in_).to(tl.int64)
        mask_mn = (rm[:, None] < K) & (rn[None, :] < K)
        scale = tl.load(Scale_ptr).to(tl.float32) if HAS_SCALE else 1.0

        if tm == tn:
            r_hi = tl.maximum(rm[:, None], rn[None, :])
            r_lo = tl.minimum(rm[:, None], rn[None, :])
            src_idx = (r_hi * (r_hi + 1)) // 2 + r_lo
            val = tl.load(In_ptr + src_idx, mask=mask_mn, other=0.0).to(tl.float32)
            if HAS_DIAG:
                dm = tl.load(Diag_ptr + rm, mask=rm < K, other=0.0).to(tl.float32)
                sdm = tl.sqrt(tl.maximum(dm, 0.0))
                val = val * (1.0 / 32767.0) * (sdm[:, None] * sdm[None, :])
                val = tl.where(rm[:, None] == rn[None, :], dm[:, None], val)
            elif HAS_SCALE:
                val = val * scale
            tl.store(Out_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on, val, mask=mask_mn)
        else:
            src_idx = (rm[:, None] * (rm[:, None] + 1)) // 2 + rn[None, :]
            val = tl.load(In_ptr + src_idx, mask=mask_mn, other=0.0).to(tl.float32)
            if HAS_DIAG:
                dm = tl.load(Diag_ptr + rm, mask=rm < K, other=0.0).to(tl.float32)
                dn = tl.load(Diag_ptr + rn, mask=rn < K, other=0.0).to(tl.float32)
                sdm = tl.sqrt(tl.maximum(dm, 0.0))
                sdn = tl.sqrt(tl.maximum(dn, 0.0))
                val = val * (1.0 / 32767.0) * (sdm[:, None] * sdn[None, :])
            elif HAS_SCALE:
                val = val * scale
            tl.store(Out_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on, val, mask=mask_mn)
            mask_nm = (rn[:, None] < K) & (rm[None, :] < K)
            tl.store(
                Out_ptr + rn[:, None] * stride_om + rm[None, :] * stride_on,
                tl.trans(val),
                mask=mask_nm,
            )

    @triton.jit
    def _syrk_block_diag_tiles_kernel(
        X_ptr,
        H_tiles_ptr,
        M,
        K,
        BLOCK_SIZE,
        TRI_PER_BLK,
        stride_xm,
        stride_xk,
        ALPHA,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        INPUT_PREC: tl.constexpr,
    ):
        pid = tl.program_id(0)
        blk_id = pid // TRI_PER_BLK
        local_tid = pid % TRI_PER_BLK
        ltm, ltn = _pid_to_tril_tile(local_tid)

        blk_start = blk_id * BLOCK_SIZE
        blk_end = tl.minimum(blk_start + BLOCK_SIZE, K)
        rm = blk_start + ltm * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = blk_start + ltn * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = rm < blk_end
        mask_n = rn < blk_end
        rm64 = rm.to(tl.int64)
        rn64 = rn.to(tl.int64)
        acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)

        for k0 in range(0, M, BLOCK_K):
            rk = k0 + tl.arange(0, BLOCK_K)
            mask_k = rk < M
            rk64 = rk.to(tl.int64)
            a = tl.load(
                X_ptr + rk64[None, :] * stride_xm + rm64[:, None] * stride_xk,
                mask=mask_k[None, :] & mask_m[:, None],
                other=0.0,
            )
            b = tl.load(
                X_ptr + rk64[:, None] * stride_xm + rn64[None, :] * stride_xk,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b, acc, input_precision=INPUT_PREC, out_dtype=tl.float32)

        tile_offset = pid.to(tl.int64) * (BLOCK_M * BLOCK_M)
        offs = (
            tl.arange(0, BLOCK_M)[:, None].to(tl.int64) * BLOCK_M
            + tl.arange(0, BLOCK_M)[None, :].to(tl.int64)
        )
        ptrs = H_tiles_ptr + tile_offset + offs
        prev = tl.load(ptrs)
        tl.store(ptrs, prev + ALPHA * acc)

    @triton.jit
    def _block_tiles_to_tril_1d_kernel(
        Tiles_ptr,
        Out_ptr,
        K,
        BLOCK_SIZE,
        TRI_PER_BLK,
        TRI_B_LEN,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        blk_id = pid // TRI_PER_BLK
        local_tid = pid % TRI_PER_BLK
        ltm, ltn = _pid_to_tril_tile(local_tid)

        blk_start = blk_id * BLOCK_SIZE
        blk_len = tl.minimum(BLOCK_SIZE, K - blk_start)
        tile_offset = pid.to(tl.int64) * (BLOCK_M * BLOCK_M)
        im = tl.arange(0, BLOCK_M)
        in_ = tl.arange(0, BLOCK_M)
        tile = tl.load(
            Tiles_ptr
            + tile_offset
            + im[:, None].to(tl.int64) * BLOCK_M
            + in_[None, :].to(tl.int64)
        )
        lm = (ltm * BLOCK_M + im).to(tl.int64)
        ln = (ltn * BLOCK_M + in_).to(tl.int64)
        mask = (lm[:, None] < blk_len) & (ln[None, :] < blk_len) & (lm[:, None] >= ln[None, :])
        base_off = blk_id.to(tl.int64) * TRI_B_LEN
        dst_idx = base_off + (lm[:, None] * (lm[:, None] + 1)) // 2 + ln[None, :]
        tl.store(Out_ptr + dst_idx, tile, mask=mask)


def syrk_packed_tiles(
    x: torch.Tensor,
    h_tiles: torch.Tensor,
    *,
    alpha: float = 1.0,
    tile: int = SYRK_TILE,
    ieee_fp32: bool = True,
) -> None:
    """Accumulate `h_tiles += alpha * tril_tiles(x^T @ x)` in FP32 on GPU.

    - BF16/FP16 inputs read natively without FP32 activation casting.
    - FP32 inputs use IEEE FP32 when `ieee_fp32=True` (default, preserving full
      23-bit mantissa accuracy for FP32 layers) or TF32 otherwise.
    """
    m, k = x.shape
    n_tiles = h_tiles.shape[0]
    t_tiles = (k + tile - 1) // tile
    is_fp32 = x.dtype == torch.float32
    is_rocm = getattr(torch.version, "hip", None) is not None
    block_k = 32 if is_fp32 else 64
    input_prec = "ieee" if (not is_fp32 or ieee_fp32) else "tf32"
    # Empirical tuning: 4 warps/3 stages maximizes BF16/FP16 occupancy on NVIDIA
    # CUDA; 8 warps/2 stages avoids LDS spills on AMD RDNA4 (ROCm).
    num_warps = 8 if (tile >= 128 and (is_fp32 or is_rocm)) else 4
    num_stages = 2 if (is_fp32 or is_rocm) else 3
    group_m = 8 if (tile >= 128 and t_tiles > 4) else 1
    _syrk_packed_tiles_kernel[(n_tiles,)](
        x,
        h_tiles,
        m,
        k,
        t_tiles,
        x.stride(0),
        x.stride(1),
        float(alpha),
        BLOCK_M=tile,
        BLOCK_K=block_k,
        INPUT_PREC=input_prec,
        GROUP_M=group_m,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def tiles_to_dense(h_tiles: torch.Tensor, k: int, tile: int = SYRK_TILE) -> torch.Tensor:
    """Mirror packed lower-triangular tiles `[n_tiles, tile, tile]` into dense `[k, k]`."""
    out = torch.empty((k, k), dtype=torch.float32, device=h_tiles.device)
    _tiles_to_dense_kernel[(h_tiles.shape[0],)](
        h_tiles,
        out,
        k,
        out.stride(0),
        out.stride(1),
        BLOCK_M=tile,
        num_warps=4,
    )
    return out


def tiles_to_tril_1d(h_tiles: torch.Tensor, k: int, tile: int = SYRK_TILE) -> torch.Tensor:
    """Extract exact row-major lower triangle `[k*(k+1)//2]` directly on GPU."""
    out = torch.empty((k * (k + 1) // 2,), dtype=torch.float32, device=h_tiles.device)
    _tiles_to_tril_1d_kernel[(h_tiles.shape[0],)](
        h_tiles,
        out,
        k,
        BLOCK_M=tile,
        num_warps=4,
    )
    return out


def pack_corr16_tril_1d_gpu(
    v: torch.Tensor, k: int | None = None, tile: int = 64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack 1-D FP32 lower triangle `v` on GPU into `(corr_int16, diag_fp32)`.

    Separates the exact IEEE FP32 diagonal `d = diag(H)` from the unit-bounded
    correlation matrix `C_ij = H_ij / sqrt(d_i d_j) in [-1, 1]` quantized to
    signed int16 (`round(C * 32767)`). Cuts storage by 50% vs FP32 without
    global-scale underflow on high-dynamic-range channels.
    """
    n = v.numel()
    if k is None:
        k = (math.isqrt(8 * n + 1) - 1) // 2
    if k * (k + 1) // 2 != n:
        raise ValueError(f"packed triangle of {n} elements has no integer size")
    if k == 0:
        return (
            torch.empty((0,), dtype=torch.int16, device=v.device),
            torch.empty((0,), dtype=torch.float32, device=v.device),
        )
    idx_d = torch.arange(k, device=v.device, dtype=torch.int64)
    diag = v[(idx_d * (idx_d + 3)) // 2].to(torch.float32).contiguous()
    sd = diag.clamp_min(0.0).sqrt()
    inv_sd = torch.where(sd > 0.0, 1.0 / sd.clamp_min(1e-38), torch.zeros_like(sd)).contiguous()
    out = torch.empty((n,), dtype=torch.int16, device=v.device)
    n_tiles = packed_tile_count(k, tile)
    _pack_corr16_tril_1d_kernel[(n_tiles,)](
        v,
        inv_sd,
        diag,
        out,
        k,
        BLOCK_M=tile,
        num_warps=4,
    )
    return out, diag


def unpack_tril_1d_gpu(
    v: torch.Tensor,
    scale: torch.Tensor | None = None,
    tile: int = 64,
    *,
    diag: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unpack 1-D lower triangle `v` on GPU into symmetric dense FP32 `[k, k]`.

    Supports raw FP32 (`scale=None, diag=None`), global-scaled FP16 (`scale`),
    and diagonal-separated INT16 correlation (`diag`, exact IEEE FP32 diagonal).
    """
    n = v.numel()
    k = (math.isqrt(8 * n + 1) - 1) // 2
    if k * (k + 1) // 2 != n:
        raise ValueError(f"packed triangle of {n} elements has no integer size")
    if k == 0:
        return torch.empty((0, 0), dtype=torch.float32, device=v.device)
    out = torch.empty((k, k), dtype=torch.float32, device=v.device)
    n_tiles = packed_tile_count(k, tile)
    has_diag = diag is not None
    has_scale = (scale is not None) and not has_diag
    scale_t = scale.to(device=v.device, dtype=torch.float32) if has_scale else v
    diag_t = diag.to(device=v.device, dtype=torch.float32).contiguous() if has_diag else v
    _unpack_tril_1d_kernel[(n_tiles,)](
        v,
        scale_t,
        diag_t,
        out,
        k,
        out.stride(0),
        out.stride(1),
        HAS_SCALE=has_scale,
        HAS_DIAG=has_diag,
        BLOCK_M=tile,
        num_warps=4,
    )
    return out


def syrk_block_diag_tiles(
    x: torch.Tensor,
    h_tiles: torch.Tensor,
    *,
    block_size: int,
    alpha: float = 1.0,
    ieee_fp32: bool = True,
) -> None:
    """Accumulate block-diagonal lower-tri tiles `h_tiles += alpha * bdiag_tril(x^T @ x)` on GPU."""
    from ..block_diag import block_diag_tile_size

    m, k = x.shape
    tile = block_diag_tile_size(block_size)
    t_per_blk = (block_size + tile - 1) // tile
    tri_per_blk = t_per_blk * (t_per_blk + 1) // 2
    n_tiles = h_tiles.shape[0]
    is_fp32 = x.dtype == torch.float32
    is_rocm = getattr(torch.version, "hip", None) is not None
    block_k = 32 if is_fp32 else 64
    input_prec = "ieee" if (not is_fp32 or ieee_fp32) else "tf32"
    num_warps = 4
    num_stages = 2 if (is_fp32 or is_rocm) else 3
    _syrk_block_diag_tiles_kernel[(n_tiles,)](
        x,
        h_tiles,
        m,
        k,
        block_size,
        tri_per_blk,
        x.stride(0),
        x.stride(1),
        float(alpha),
        BLOCK_M=tile,
        BLOCK_K=block_k,
        INPUT_PREC=input_prec,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def block_tiles_to_tril_1d(
    h_tiles: torch.Tensor,
    k: int,
    block_size: int,
) -> torch.Tensor:
    """Extract bijective 1-D FP32 block lower triangles directly on GPU."""
    from ..block_diag import block_diag_tile_size, block_tril_len

    tile = block_diag_tile_size(block_size)
    t_per_blk = (block_size + tile - 1) // tile
    tri_per_blk = t_per_blk * (t_per_blk + 1) // 2
    tri_b_len = block_size * (block_size + 1) // 2
    out = torch.empty((block_tril_len(k, block_size),), dtype=torch.float32, device=h_tiles.device)
    _block_tiles_to_tril_1d_kernel[(h_tiles.shape[0],)](
        h_tiles,
        out,
        k,
        block_size,
        tri_per_blk,
        tri_b_len,
        BLOCK_M=tile,
        num_warps=4,
    )
    return out
