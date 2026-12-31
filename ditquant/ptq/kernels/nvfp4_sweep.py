"""Fused Triton kernels for NVFP4 126-candidate FP8 E4M3 block-scale sweep
(plain MSE and Local/Compensated Hessian `dw^T H_b dw`) plus block-Hessian helpers.

Every positive finite FP8 E4M3 value (`uint8` 1..126, `2^-9 .. 448.0`) is
evaluated directly against `scale_k = s_global * b_k`, so the winning FP8 bit
pattern round-trips with zero casting error under both standard (`448.0`) and
Four-Over-Six (`256.0`) global scale normalizations.
"""
from __future__ import annotations

from functools import lru_cache

import torch

from . import HAS_TRITON, tl, triton, triton_available

_NUM_FP8_POS = 126  # uint8 1..126 (0 is zero, 127 is NaN in float8_e4m3fn)
_MSE_BLOCKS_PER_PROGRAM = 64
_MSE_NUM_WARPS = 8
_HESS_ROWS_PER_PROGRAM = 32
_HESS_NUM_WARPS = 4


@lru_cache(maxsize=8)
def fp8_e4m3_positive_values(device_str: str) -> torch.Tensor:
    """All 126 positive finite FP8 E4M3 values in ascending order, FP32 on `device_str`."""
    bits = torch.arange(1, _NUM_FP8_POS + 1, dtype=torch.uint8, device=device_str)
    return bits.view(torch.float8_e4m3fn).float().contiguous()


def extract_diag_blocks(H: torch.Tensor, block_size: int = 16) -> torch.Tensor:
    """Extract `[K_pad // block_size, block_size, block_size]` diagonal blocks of `[K, K]` `H`.

    Replaces any all-zero diagonal block with identity so dead/padded columns
    fall back cleanly to unweighted MSE instead of picking arbitrary scales.
    """
    if hasattr(H, "extract_diag_blocks"):
        return H.extract_diag_blocks(block_size)
    if H.ndim == 3 and H.shape[1] == block_size and H.shape[2] == block_size:
        return H.float().contiguous()
    k = H.shape[0]
    rem = (-k) % block_size
    n_blocks = (k + rem) // block_size
    out = torch.zeros((n_blocks, block_size, block_size), dtype=torch.float32, device=H.device)
    full = k // block_size
    if full > 0:
        # Zero-copy strided view of diagonal blocks on the full prefix.
        s0, s1 = H.stride(0), H.stride(1)
        diag_view = H.as_strided(
            size=(full, block_size, block_size),
            stride=(block_size * (s0 + s1), s0, s1),
        )
        out[:full].copy_(diag_view.float())
    if rem:
        tail = k - full * block_size
        out[full, :tail, :tail].copy_(H[full * block_size :, full * block_size :].float())
        eye_pad = torch.eye(block_size - tail, dtype=torch.float32, device=H.device)
        out[full, tail:, tail:] = eye_pad
    # Guard dead (all-zero) blocks so loss is never identically zero across candidates.
    zero_blk = out.abs().amax(dim=(1, 2)) == 0
    if bool(zero_blk.any()):
        out[zero_blk] = torch.eye(block_size, dtype=torch.float32, device=H.device)
    return out


def compensated_block_hessian_gptq(U_gg: torch.Tensor) -> torch.Tensor:
    """Effective block Hessian `(U_gg^T U_gg)^-1 = U_gg^-1 U_gg^-T` after later-column GPTQ compensation.

    Retained as the mathematical Schur-complement oracle for `tests/test_nvfp4_and_w4a4.py`.
    """
    b = U_gg.shape[0]
    eye = torch.eye(b, dtype=torch.float32, device=U_gg.device)
    try:
        u_inv = torch.linalg.solve_triangular(U_gg.float(), eye, upper=True)
        h_comp = u_inv @ u_inv.T
        if bool(torch.isfinite(h_comp).all()):
            return h_comp
    except RuntimeError:
        pass
    return eye


def compensated_block_hessian_ldlq(Lu_gg: torch.Tensor, diag_g: torch.Tensor) -> torch.Tensor:
    """Effective block Hessian `L_gg L_gg^T` after earlier-column LDLQ compensation (no inversion).

    Retained as the mathematical Schur-complement oracle for `tests/test_nvfp4_and_w4a4.py`.
    """
    L_gg = Lu_gg.float() * diag_g.float().unsqueeze(0)
    h_comp = L_gg @ L_gg.T
    if bool(torch.isfinite(h_comp).all()) and float(h_comp.abs().max()) > 0.0:
        return h_comp
    return torch.eye(Lu_gg.shape[0], dtype=torch.float32, device=Lu_gg.device)


if HAS_TRITON:

    @triton.jit
    def _e2m1_round_mag(ax):
        """Bit-exact IEEE round-to-nearest-even magnitude quantization to FP4 E2M1."""
        q = tl.where(ax > 0.25, 0.5, 0.0)
        q = tl.where(ax >= 0.75, 1.0, q)
        q = tl.where(ax > 1.25, 1.5, q)
        q = tl.where(ax >= 1.75, 2.0, q)
        q = tl.where(ax > 2.50, 3.0, q)
        q = tl.where(ax >= 3.50, 4.0, q)
        q = tl.where(ax > 5.00, 6.0, q)
        return q

    @triton.jit
    def _nvfp4_sweep_mse_kernel(
        w_ptr,            # [N_BLOCKS * BLOCK_SIZE] float
        cand_ptr,         # [NUM_CANDIDATES] fp32 positive FP8 values
        s_global_ptr,     # scalar fp32
        out_bits_ptr,     # [N_BLOCKS] uint8 FP8 E4M3 bit pattern
        N_BLOCKS,
        BLOCK_SIZE: tl.constexpr,
        NUM_CANDIDATES: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        b_idx = pid * BLOCKS_PER_PROGRAM + tl.arange(0, BLOCKS_PER_PROGRAM)
        b_mask = b_idx < N_BLOCKS

        offs = b_idx[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
        w_abs = tl.abs(tl.load(w_ptr + offs, mask=b_mask[:, None], other=0.0).to(tl.float32))
        is_zero = tl.max(w_abs, axis=1) == 0.0

        s_glob = tl.load(s_global_ptr).to(tl.float32)
        best_loss = tl.full([BLOCKS_PER_PROGRAM], float("inf"), dtype=tl.float32)
        best_idx = tl.zeros([BLOCKS_PER_PROGRAM], dtype=tl.int32)

        for k in tl.range(NUM_CANDIDATES):
            b_val = tl.load(cand_ptr + k).to(tl.float32)
            tot = s_glob * b_val
            tot_safe = tl.where(tot == 0.0, 1.0, tot)
            ax = tl.div_rn(w_abs, tot_safe)
            q_mag = _e2m1_round_mag(ax)
            diff = w_abs - q_mag * tot_safe
            loss = tl.sum(diff * diff, axis=1)
            better = loss < best_loss
            best_loss = tl.where(better, loss, best_loss)
            best_idx = tl.where(better, k, best_idx)

        bits = tl.where(is_zero | (s_glob == 0.0), 0, best_idx + 1).to(tl.uint8)
        tl.store(out_bits_ptr + b_idx, bits, mask=b_mask)

    @triton.jit
    def _nvfp4_sweep_diag_all_kernel(
        w_ptr,            # [COUT * N_CIN_BLOCKS * BLOCK_SIZE] float (row-major)
        d_ptr,            # [N_CIN_BLOCKS * BLOCK_SIZE] fp32 positive column weights
        cand_ptr,         # [NUM_CANDIDATES] fp32 positive FP8 values
        s_global_ptr,     # scalar fp32
        out_bits_ptr,     # [COUT * N_CIN_BLOCKS] uint8 FP8 E4M3 bit pattern
        N_BLOCKS,
        N_CIN_BLOCKS,
        BLOCK_SIZE: tl.constexpr,
        NUM_CANDIDATES: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        b_idx = pid * BLOCKS_PER_PROGRAM + tl.arange(0, BLOCKS_PER_PROGRAM)
        b_mask = b_idx < N_BLOCKS
        cin_blk = b_idx % N_CIN_BLOCKS

        elem = tl.arange(0, BLOCK_SIZE)[None, :]
        w_offs = b_idx[:, None] * BLOCK_SIZE + elem
        d_offs = cin_blk[:, None] * BLOCK_SIZE + elem
        w_abs = tl.abs(tl.load(w_ptr + w_offs, mask=b_mask[:, None], other=0.0).to(tl.float32))
        d_vec = tl.load(d_ptr + d_offs, mask=b_mask[:, None], other=1.0).to(tl.float32)
        is_zero = tl.max(w_abs, axis=1) == 0.0

        s_glob = tl.load(s_global_ptr).to(tl.float32)
        best_loss = tl.full([BLOCKS_PER_PROGRAM], float("inf"), dtype=tl.float32)
        best_idx = tl.zeros([BLOCKS_PER_PROGRAM], dtype=tl.int32)

        for k in tl.range(NUM_CANDIDATES):
            b_val = tl.load(cand_ptr + k).to(tl.float32)
            tot = s_glob * b_val
            tot_safe = tl.where(tot == 0.0, 1.0, tot)
            ax = tl.div_rn(w_abs, tot_safe)
            q_mag = _e2m1_round_mag(ax)
            diff = w_abs - q_mag * tot_safe
            loss = tl.sum(d_vec * diff * diff, axis=1)
            better = loss < best_loss
            best_loss = tl.where(better, loss, best_loss)
            best_idx = tl.where(better, k, best_idx)

        bits = tl.where(is_zero | (s_glob == 0.0), 0, best_idx + 1).to(tl.uint8)
        tl.store(out_bits_ptr + b_idx, bits, mask=b_mask)

    @triton.jit
    def _nvfp4_sweep_diag_kernel(
        w_ptr,            # [COUT, BLOCK_SIZE] float (arbitrary 2D strides)
        d_ptr,            # [BLOCK_SIZE] fp32 positive column weights D_jj
        cand_ptr,         # [NUM_CANDIDATES] fp32 positive FP8 values
        s_global_ptr,     # scalar fp32
        out_bits_ptr,     # [COUT] or [COUT_PAD, N_GROUPS] uint8 FP8 E4M3 bit pattern
        out_tot_ptr,      # [COUT, N_GROUPS] fp32 (used when WRITE_TOT_INV)
        out_inv_ptr,      # [COUT, N_GROUPS] fp32 (used when WRITE_TOT_INV)
        COUT,
        G_IDX,
        stride_wn,
        stride_wk,
        stride_bn,
        stride_bg,
        stride_tn,
        stride_tg,
        stride_in,
        stride_ig,
        WRITE_TOT_INV: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        NUM_CANDIDATES: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM).to(tl.int64)
        r_mask = rows < COUT

        elem = tl.arange(0, BLOCK_SIZE)
        offs = rows[:, None] * stride_wn + elem.to(tl.int64)[None, :] * stride_wk
        w_abs = tl.abs(tl.load(w_ptr + offs, mask=r_mask[:, None], other=0.0).to(tl.float32))
        is_zero = tl.max(w_abs, axis=1) == 0.0
        d_vec = tl.load(d_ptr + elem).to(tl.float32)[None, :]

        s_glob = tl.load(s_global_ptr).to(tl.float32)
        best_loss = tl.full([ROWS_PER_PROGRAM], float("inf"), dtype=tl.float32)
        best_idx = tl.zeros([ROWS_PER_PROGRAM], dtype=tl.int32)

        for k in tl.range(NUM_CANDIDATES):
            b_val = tl.load(cand_ptr + k).to(tl.float32)
            tot = s_glob * b_val
            tot_safe = tl.where(tot == 0.0, 1.0, tot)
            ax = tl.div_rn(w_abs, tot_safe)
            q_mag = _e2m1_round_mag(ax)
            diff = w_abs - q_mag * tot_safe
            loss = tl.sum(d_vec * diff * diff, axis=1)
            better = loss < best_loss
            best_loss = tl.where(better, loss, best_loss)
            best_idx = tl.where(better, k, best_idx)

        zero_out = is_zero | (s_glob == 0.0)
        bits = tl.where(zero_out, 0, best_idx + 1).to(tl.uint8)
        tl.store(out_bits_ptr + rows * stride_bn + G_IDX * stride_bg, bits, mask=r_mask)
        if WRITE_TOT_INV:
            b_best = tl.where(zero_out, 0.0, tl.load(cand_ptr + best_idx).to(tl.float32))
            tot_best = s_glob * b_best
            inv_best = tl.where(tot_best == 0.0, 0.0, tl.div_rn(1.0, tot_best))
            tl.store(out_tot_ptr + rows * stride_tn + G_IDX * stride_tg, tot_best, mask=r_mask)
            tl.store(out_inv_ptr + rows * stride_in + G_IDX * stride_ig, inv_best, mask=r_mask)

    @triton.jit
    def _nvfp4_sweep_hessian_kernel(
        w_ptr,            # [COUT * N_CIN_BLOCKS * BLOCK_SIZE] float (row-major)
        h_ptr,            # [N_CIN_BLOCKS * BLOCK_SIZE * BLOCK_SIZE] fp32
        cand_ptr,         # [NUM_CANDIDATES] fp32 positive FP8 values
        s_global_ptr,     # scalar fp32
        out_bits_ptr,     # [COUT * N_CIN_BLOCKS] uint8 FP8 E4M3 bit pattern
        COUT,
        N_CIN_BLOCKS,
        BLOCK_SIZE: tl.constexpr,
        NUM_CANDIDATES: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cin_blk = pid % N_CIN_BLOCKS
        rows = (pid // N_CIN_BLOCKS) * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
        r_mask = rows < COUT
        blk_idx = rows * N_CIN_BLOCKS + cin_blk

        elem = tl.arange(0, BLOCK_SIZE)
        w = tl.load(
            w_ptr + blk_idx[:, None] * BLOCK_SIZE + elem[None, :],
            mask=r_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        w_abs = tl.abs(w)
        w_sign = tl.where(w < 0.0, -1.0, 1.0)
        is_zero = tl.max(w_abs, axis=1) == 0.0

        h_tile = tl.load(
            h_ptr
            + cin_blk * (BLOCK_SIZE * BLOCK_SIZE)
            + elem[:, None] * BLOCK_SIZE
            + elem[None, :]
        ).to(tl.float32)

        s_glob = tl.load(s_global_ptr).to(tl.float32)
        best_loss = tl.full([ROWS_PER_PROGRAM], float("inf"), dtype=tl.float32)
        best_idx = tl.zeros([ROWS_PER_PROGRAM], dtype=tl.int32)

        for k in tl.range(NUM_CANDIDATES):
            b_val = tl.load(cand_ptr + k).to(tl.float32)
            tot = s_glob * b_val
            tot_safe = tl.where(tot == 0.0, 1.0, tot)
            ax = tl.div_rn(w_abs, tot_safe)
            q_mag = _e2m1_round_mag(ax)
            dw = w_sign * (w_abs - q_mag * tot_safe)
            hdw = tl.dot(dw, h_tile, allow_tf32=False)
            loss = tl.sum(hdw * dw, axis=1)
            better = loss < best_loss
            best_loss = tl.where(better, loss, best_loss)
            best_idx = tl.where(better, k, best_idx)

        bits = tl.where(is_zero | (s_glob == 0.0), 0, best_idx + 1).to(tl.uint8)
        tl.store(out_bits_ptr + blk_idx, bits, mask=r_mask)


def _e2m1_round_mag_pt(ax: torch.Tensor) -> torch.Tensor:
    q = torch.where(ax > 0.25, 0.5, 0.0)
    q = torch.where(ax >= 0.75, 1.0, q)
    q = torch.where(ax > 1.25, 1.5, q)
    q = torch.where(ax >= 1.75, 2.0, q)
    q = torch.where(ax > 2.50, 3.0, q)
    q = torch.where(ax >= 3.50, 4.0, q)
    q = torch.where(ax > 5.00, 6.0, q)
    return q


def _nvfp4_sweep_mse_pytorch(w: torch.Tensor, s_global: torch.Tensor, block_size: int) -> torch.Tensor:
    n, k = w.shape
    m = k // block_size
    cands = fp8_e4m3_positive_values(str(w.device))
    s_glob = s_global.detach().to(device=w.device, dtype=torch.float32).reshape(())
    if float(s_glob) == 0.0:
        return torch.zeros((n, m), dtype=torch.float8_e4m3fn, device=w.device)

    w_abs = w.float().abs().reshape(n * m, block_size)
    is_zero = w_abs.amax(dim=1) == 0.0
    best_loss = torch.full((n * m,), float("inf"), dtype=torch.float32, device=w.device)
    best_idx = torch.zeros((n * m,), dtype=torch.int32, device=w.device)
    # Chunk candidates to bound temporary memory.
    for k0 in range(0, _NUM_FP8_POS, 21):
        k1 = min(k0 + 21, _NUM_FP8_POS)
        tots = (s_glob * cands[k0:k1]).view(1, -1, 1)  # [1, C, 1]
        tot_zero = tots == 0.0
        tot_safe = torch.where(tot_zero, torch.ones_like(tots), tots)
        ax = w_abs.unsqueeze(1) / tot_safe  # [NM, C, B]
        q_mag = torch.where(tot_zero, torch.zeros_like(ax), _e2m1_round_mag_pt(ax))
        loss = (w_abs.unsqueeze(1) - q_mag * tots).pow_(2).sum(dim=-1)  # [NM, C]
        min_loss, argmin = loss.min(dim=1)
        better = min_loss < best_loss
        best_loss = torch.where(better, min_loss, best_loss)
        best_idx = torch.where(better, argmin.to(torch.int32) + k0, best_idx)

    bits = torch.where(is_zero, torch.zeros_like(best_idx), best_idx + 1).to(torch.uint8)
    return bits.view(torch.float8_e4m3fn).reshape(n, m)


def _nvfp4_sweep_hessian_pytorch(
    w: torch.Tensor, s_global: torch.Tensor, h_blocks: torch.Tensor, block_size: int
) -> torch.Tensor:
    n, k = w.shape
    m = k // block_size
    cands = fp8_e4m3_positive_values(str(w.device))
    s_glob = s_global.detach().to(device=w.device, dtype=torch.float32).reshape(())
    if float(s_glob) == 0.0:
        return torch.zeros((n, m), dtype=torch.float8_e4m3fn, device=w.device)

    wf = w.float().reshape(n, m, block_size)
    w_abs = wf.abs()
    w_sign = torch.where(wf < 0.0, -1.0, 1.0)
    is_zero = w_abs.amax(dim=-1) == 0.0
    hb = h_blocks.to(device=w.device, dtype=torch.float32)  # [m, B, B]

    best_loss = torch.full((n, m), float("inf"), dtype=torch.float32, device=w.device)
    best_idx = torch.zeros((n, m), dtype=torch.int32, device=w.device)
    for idx in range(_NUM_FP8_POS):
        tot = s_glob * cands[idx]
        if float(tot) == 0.0:
            q_mag = torch.zeros_like(w_abs)
        else:
            q_mag = _e2m1_round_mag_pt(w_abs / tot)
        dw = w_sign * (w_abs - q_mag * tot)  # [n, m, B]
        hdw = torch.einsum("nmb,mbc->nmc", dw, hb)
        loss = (hdw * dw).sum(dim=-1)  # [n, m]
        better = loss < best_loss
        best_loss = torch.where(better, loss, best_loss)
        best_idx = torch.where(better, torch.full_like(best_idx, idx), best_idx)

    bits = torch.where(is_zero, torch.zeros_like(best_idx), best_idx + 1).to(torch.uint8)
    return bits.view(torch.float8_e4m3fn)


def nvfp4_sweep_mse(
    w: torch.Tensor, s_global: torch.Tensor, block_size: int = 16
) -> torch.Tensor:
    """Return `[N, K // block_size]` FP8 E4M3 block scales minimizing NVFP4 MSE."""
    n, k = w.shape
    if k % block_size != 0:
        raise ValueError(f"K={k} must be divisible by block_size={block_size}")
    m = k // block_size
    if not triton_available(w.device):
        return _nvfp4_sweep_mse_pytorch(w, s_global, block_size)

    w_flat = w.contiguous().view(-1)
    s_glob = s_global.detach().to(device=w.device, dtype=torch.float32).reshape(1)
    cands = fp8_e4m3_positive_values(str(w.device))
    n_blocks = n * m
    out_bits = torch.empty(n_blocks, dtype=torch.uint8, device=w.device)
    grid = (triton.cdiv(n_blocks, _MSE_BLOCKS_PER_PROGRAM),)
    _nvfp4_sweep_mse_kernel[grid](
        w_flat,
        cands,
        s_glob,
        out_bits,
        n_blocks,
        BLOCK_SIZE=block_size,
        NUM_CANDIDATES=_NUM_FP8_POS,
        BLOCKS_PER_PROGRAM=_MSE_BLOCKS_PER_PROGRAM,
        num_warps=_MSE_NUM_WARPS,
    )
    return out_bits.view(torch.float8_e4m3fn).reshape(n, m)


def _nvfp4_sweep_diag_pytorch(
    w_group: torch.Tensor, s_global: torch.Tensor, col_weight: torch.Tensor
) -> torch.Tensor:
    n, b = w_group.shape
    cands = fp8_e4m3_positive_values(str(w_group.device))
    s_glob = s_global.detach().to(device=w_group.device, dtype=torch.float32).reshape(())
    if float(s_glob) == 0.0:
        return torch.zeros((n,), dtype=torch.float8_e4m3fn, device=w_group.device)

    w_abs = w_group.float().abs()
    is_zero = w_abs.amax(dim=1) == 0.0
    d = col_weight.to(device=w_group.device, dtype=torch.float32).view(1, 1, b)
    best_loss = torch.full((n,), float("inf"), dtype=torch.float32, device=w_group.device)
    best_idx = torch.zeros((n,), dtype=torch.int32, device=w_group.device)
    for k0 in range(0, _NUM_FP8_POS, 21):
        k1 = min(k0 + 21, _NUM_FP8_POS)
        tots = (s_glob * cands[k0:k1]).view(1, -1, 1)
        tot_zero = tots == 0.0
        tot_safe = torch.where(tot_zero, torch.ones_like(tots), tots)
        ax = w_abs.unsqueeze(1) / tot_safe
        q_mag = torch.where(tot_zero, torch.zeros_like(ax), _e2m1_round_mag_pt(ax))
        loss = (d * (w_abs.unsqueeze(1) - q_mag * tots).pow_(2)).sum(dim=-1)
        min_loss, argmin = loss.min(dim=1)
        better = min_loss < best_loss
        best_loss = torch.where(better, min_loss, best_loss)
        best_idx = torch.where(better, argmin.to(torch.int32) + k0, best_idx)

    bits = torch.where(is_zero, torch.zeros_like(best_idx), best_idx + 1).to(torch.uint8)
    return bits.view(torch.float8_e4m3fn)


def nvfp4_sweep_diag(
    w_group: torch.Tensor,
    s_global: torch.Tensor,
    col_weight: torch.Tensor,
) -> torch.Tensor:
    """Return `[N]` FP8 E4M3 block scales minimizing `sum_j d_j (w_j - q_j)^2` for one `[N, B]` group.

    Matches the exact scalar LDLQ (`d_j = L_jj^2`) / GPTQ (`d_j = 1 / U_jj^2`)
    compensated objective after intra-block column feedback eliminates off-diagonal
    cross terms, at ~5x higher throughput than the full `16x16` `tl.dot` sweep.
    """
    n, b = w_group.shape
    if not triton_available(w_group.device):
        return _nvfp4_sweep_diag_pytorch(w_group, s_global, col_weight)

    d_vec = (
        col_weight
        if (col_weight.device == w_group.device and col_weight.dtype == torch.float32 and col_weight.is_contiguous())
        else col_weight.to(device=w_group.device, dtype=torch.float32).contiguous()
    )
    s_glob = s_global.detach().to(device=w_group.device, dtype=torch.float32).reshape(1)
    cands = fp8_e4m3_positive_values(str(w_group.device))
    out_bits = torch.empty(n, dtype=torch.uint8, device=w_group.device)
    grid = (triton.cdiv(n, _MSE_BLOCKS_PER_PROGRAM),)
    _nvfp4_sweep_diag_kernel[grid](
        w_group,
        d_vec,
        cands,
        s_glob,
        out_bits,
        cands,
        cands,
        n,
        0,
        w_group.stride(0),
        w_group.stride(1),
        1,
        0,
        1,
        0,
        1,
        0,
        WRITE_TOT_INV=False,
        BLOCK_SIZE=b,
        NUM_CANDIDATES=_NUM_FP8_POS,
        ROWS_PER_PROGRAM=_MSE_BLOCKS_PER_PROGRAM,
        num_warps=_MSE_NUM_WARPS,
    )
    return out_bits.view(torch.float8_e4m3fn)


def nvfp4_sweep_diag_inplace(
    w_group: torch.Tensor,
    s_global: torch.Tensor,
    col_weight: torch.Tensor,
    out_block_scale: torch.Tensor,
    out_total: torch.Tensor,
    out_inv: torch.Tensor,
    g_idx: int,
) -> bool:
    """Fused single-kernel NVFP4 group scale sweep writing `block_scale`, `_total`, `_inv` in-place.

    Reads strided `w_group` directly with zero `.contiguous()` copy and zero
    intermediate tensor allocations. Returns False on CPU / no-Triton.
    """
    if not triton_available(w_group.device):
        return False
    if (
        out_block_scale.device != w_group.device
        or out_total.device != w_group.device
        or out_inv.device != w_group.device
        or out_total.dtype != torch.float32
        or out_inv.dtype != torch.float32
    ):
        return False
    n, b = w_group.shape
    d_vec = (
        col_weight
        if (col_weight.device == w_group.device and col_weight.dtype == torch.float32 and col_weight.is_contiguous())
        else col_weight.to(device=w_group.device, dtype=torch.float32).contiguous()
    )
    s_glob = (
        s_global
        if (s_global.device == w_group.device and s_global.dtype == torch.float32 and s_global.numel() == 1)
        else s_global.detach().to(device=w_group.device, dtype=torch.float32).reshape(1)
    )
    cands = fp8_e4m3_positive_values(str(w_group.device))
    out_u8 = out_block_scale.view(torch.uint8)
    grid = (triton.cdiv(n, _MSE_BLOCKS_PER_PROGRAM),)
    _nvfp4_sweep_diag_kernel[grid](
        w_group,
        d_vec,
        cands,
        s_glob,
        out_u8,
        out_total,
        out_inv,
        n,
        g_idx,
        w_group.stride(0),
        w_group.stride(1),
        out_u8.stride(0),
        out_u8.stride(1),
        out_total.stride(0),
        out_total.stride(1),
        out_inv.stride(0),
        out_inv.stride(1),
        WRITE_TOT_INV=True,
        BLOCK_SIZE=b,
        NUM_CANDIDATES=_NUM_FP8_POS,
        ROWS_PER_PROGRAM=_MSE_BLOCKS_PER_PROGRAM,
        num_warps=_MSE_NUM_WARPS,
    )
    return True


def _nvfp4_sweep_diag_all_pytorch(
    w: torch.Tensor,
    s_global: torch.Tensor,
    col_weight: torch.Tensor,
    block_size: int = 16,
) -> torch.Tensor:
    n, k = w.shape
    m = k // block_size
    cands = fp8_e4m3_positive_values(str(w.device))
    s_glob = s_global.detach().to(device=w.device, dtype=torch.float32).reshape(())
    if float(s_glob) == 0.0:
        return torch.zeros((n, m), dtype=torch.float8_e4m3fn, device=w.device)
    d = col_weight.to(device=w.device, dtype=torch.float32).reshape(1, m, 1, block_size)
    out = torch.empty((n, m), dtype=torch.uint8, device=w.device)
    row_chunk = max(1, min(n, (32 << 20) // max(1, m * block_size * 21 * 4)))
    for r0 in range(0, n, row_chunk):
        r1 = min(r0 + row_chunk, n)
        w_abs = w[r0:r1].float().abs().reshape(r1 - r0, m, block_size)
        is_zero = w_abs.amax(dim=-1) == 0.0
        best_loss = torch.full((r1 - r0, m), float("inf"), dtype=torch.float32, device=w.device)
        best_idx = torch.zeros((r1 - r0, m), dtype=torch.int32, device=w.device)
        for k0 in range(0, _NUM_FP8_POS, 21):
            k1 = min(k0 + 21, _NUM_FP8_POS)
            tots = (s_glob * cands[k0:k1]).view(1, 1, -1, 1)
            tot_zero = tots == 0.0
            tot_safe = torch.where(tot_zero, torch.ones_like(tots), tots)
            ax = w_abs.unsqueeze(2) / tot_safe
            q_mag = torch.where(tot_zero, torch.zeros_like(ax), _e2m1_round_mag_pt(ax))
            loss = (d * (w_abs.unsqueeze(2) - q_mag * tots).pow_(2)).sum(dim=-1)
            min_loss, argmin = loss.min(dim=2)
            better = min_loss < best_loss
            best_loss = torch.where(better, min_loss, best_loss)
            best_idx = torch.where(better, argmin.to(torch.int32) + k0, best_idx)
        bits = torch.where(is_zero, torch.zeros_like(best_idx), best_idx + 1).to(torch.uint8)
        out[r0:r1] = bits
    return out.view(torch.float8_e4m3fn)


def nvfp4_sweep_diag_all(
    w: torch.Tensor,
    s_global: torch.Tensor,
    col_weight: torch.Tensor,
    block_size: int = 16,
) -> torch.Tensor:
    """Return `[N, K // block_size]` FP8 E4M3 scales minimizing `sum_j d_j (w_j - q_j)^2` across all blocks.

    Runs in one fused O(block_size)-per-candidate Triton launch with zero 3-D
    `[K // 16, 16, 16]` matrix allocation (replacing `diag_embed` + 2-D `nvfp4_sweep_hessian`).
    """
    n, k = w.shape
    if k % block_size != 0:
        raise ValueError(f"K={k} must be divisible by block_size={block_size}")
    m = k // block_size
    d = col_weight.to(device=w.device, dtype=torch.float32).reshape(-1)
    if d.numel() < k:
        d = torch.cat([d, torch.zeros(k - d.numel(), dtype=torch.float32, device=w.device)])
    d = d[:k].contiguous()
    # Guard all-zero blocks identically to `extract_diag_blocks` (fall back to unweighted MSE).
    d_blk = d.view(m, block_size)
    zero_blk = d_blk.abs().amax(dim=1) == 0.0
    if bool(zero_blk.any()):
        d_blk = d_blk.clone()
        d_blk[zero_blk] = 1.0
        d = d_blk.reshape(k).contiguous()

    if not triton_available(w.device):
        return _nvfp4_sweep_diag_all_pytorch(w, s_global, d, block_size)

    w_flat = w.contiguous().view(-1)
    s_glob = s_global.detach().to(device=w.device, dtype=torch.float32).reshape(1)
    cands = fp8_e4m3_positive_values(str(w.device))
    n_blocks = n * m
    out_bits = torch.empty(n_blocks, dtype=torch.uint8, device=w.device)
    grid = (triton.cdiv(n_blocks, _MSE_BLOCKS_PER_PROGRAM),)
    _nvfp4_sweep_diag_all_kernel[grid](
        w_flat,
        d,
        cands,
        s_glob,
        out_bits,
        n_blocks,
        m,
        BLOCK_SIZE=block_size,
        NUM_CANDIDATES=_NUM_FP8_POS,
        BLOCKS_PER_PROGRAM=_MSE_BLOCKS_PER_PROGRAM,
        num_warps=_MSE_NUM_WARPS,
    )
    return out_bits.view(torch.float8_e4m3fn).reshape(n, m)


def nvfp4_sweep_hessian(
    w: torch.Tensor,
    s_global: torch.Tensor,
    h_blocks: torch.Tensor,
    block_size: int = 16,
) -> torch.Tensor:
    """Return `[N, K // block_size]` FP8 E4M3 block scales minimizing `dw^T H_b dw`."""
    n, k = w.shape
    if k % block_size != 0:
        raise ValueError(f"K={k} must be divisible by block_size={block_size}")
    m = k // block_size
    if h_blocks.shape != (m, block_size, block_size):
        raise ValueError(
            f"h_blocks must have shape {(m, block_size, block_size)}, got {tuple(h_blocks.shape)}"
        )
    if not triton_available(w.device):
        return _nvfp4_sweep_hessian_pytorch(w, s_global, h_blocks, block_size)

    w_flat = w.contiguous().view(-1)
    h_flat = h_blocks.to(device=w.device, dtype=torch.float32).contiguous().view(-1)
    s_glob = s_global.detach().to(device=w.device, dtype=torch.float32).reshape(1)
    cands = fp8_e4m3_positive_values(str(w.device))
    out_bits = torch.empty(n * m, dtype=torch.uint8, device=w.device)
    grid = (triton.cdiv(n, _HESS_ROWS_PER_PROGRAM) * m,)
    _nvfp4_sweep_hessian_kernel[grid](
        w_flat,
        h_flat,
        cands,
        s_glob,
        out_bits,
        n,
        m,
        BLOCK_SIZE=block_size,
        NUM_CANDIDATES=_NUM_FP8_POS,
        ROWS_PER_PROGRAM=_HESS_ROWS_PER_PROGRAM,
        num_warps=_HESS_NUM_WARPS,
    )
    return out_bits.view(torch.float8_e4m3fn).reshape(n, m)
