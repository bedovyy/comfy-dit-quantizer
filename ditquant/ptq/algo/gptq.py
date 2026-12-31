"""GPTQ (Frantar et al. 2022) over a fixed quantization grid.

The grid is fixed before the loop: `scale` comes from the caller and
`qtype.quantize_block` only maps values onto it, so the error feedback stays
consistent with what the checkpoint will store.
"""
from __future__ import annotations

import torch

from ..block_diag import BlockDiagHessian, DiagHessian
from ..kernels.ptq_block import launch_ptq_block, perm_to_int32
from .base import (
    Algorithm,
    BlockDiagFactor,
    DiagFactor,
    factor_block_slices,
    hessian_factor,
    hessian_factor_block_diag,
    index_list,
    make_diag_factor,
    prepare_actorder,
    prepare_triton_desc,
    resolve_otfg,
    run_diag_factor,
    run_with_perm,
    sync_triton_grid,
    use_fp64_factor,
)


def _loop(
    W: torch.Tensor,
    U: torch.Tensor | BlockDiagFactor,
    qtype,
    grid,
    block: int,
    carry: bool,
    index: torch.Tensor | list[int] | None = None,
    *,
    group_order: list[int] | None = None,
    layer: str = "",
) -> torch.Tensor:
    """Unified blocked GPTQ loop over dense `[K, K]` or compact `BlockDiagFactor`.

    Dense `U` runs as a single block slice `(0, K, U)`; `BlockDiagFactor`
    processes each diagonal block independently with zero cross-block updates.
    """
    k = W.shape[1]
    U = U.to(device=W.device, dtype=W.dtype)
    otfg = resolve_otfg(qtype, grid, k, index, group_order, U, layer=layer)
    block_slices = factor_block_slices(U, k)
    single_block = len(block_slices) == 1

    if otfg is not None:
        # Panel-blocked on-the-fly group-scale fitting: keep outer panel wide
        # (e.g. 128 cols) for Tensor Core cross-panel addmm_, while refitting
        # each `otfg`-wide group's FP8 scale right when the loop reaches it.
        panel = max(otfg, (block // otfg) * otfg)
        desc = prepare_triton_desc(qtype, grid, W.shape[0], W.device, otfg, is_otfg=True, layer=layer)
        # Exact scalar GPTQ per-column compensated weight: D_jj = 1 / U_jj^2.
        d_col = U.diagonal().float().clamp_min(1e-8).pow(-2).contiguous()
        for b_start, b_end, U_b in block_slices:
            mb = b_end - b_start
            W_blk = W if single_block else W[:, b_start:b_end]
            for i0 in range(0, mb, panel):
                i1 = min(i0 + panel, mb)
                m = i1 - i0
                W1 = W_blk[:, i0:i1].contiguous()
                Err1 = torch.empty_like(W1)
                U1 = U_b[i0:i1, i0:i1].contiguous()
                U1_diag = None if desc is not None else U1.diagonal().clamp_min(1e-8)
                for g_off in range(0, m, otfg):
                    g_end = min(g_off + otfg, m)
                    abs_off = b_start + i0 + g_off
                    g_idx = abs_off // otfg
                    orig_g = group_order[g_idx] if group_order is not None else g_idx
                    qtype.fit_group(
                        W1[:, g_off:g_end],
                        grid,
                        orig_g,
                        col_weight=d_col[abs_off : abs_off + (g_end - g_off)],
                    )
                    ran_triton = False
                    if desc is not None:
                        sync_triton_grid(desc, grid)
                        if launch_ptq_block(
                            desc,
                            mode=0,
                            W1=W1[:, g_off:g_end],
                            Err1=Err1[:, g_off:g_end],
                            U1=U1[g_off:g_end, g_off:g_end],
                            i0=orig_g * otfg,
                            layer=layer,
                        ):
                            ran_triton = True
                        else:
                            desc = None
                            U1_diag = U1.diagonal().clamp_min(1e-8)
                    if not ran_triton:
                        for j in range(g_off, g_end):
                            col = W1[:, j]
                            q = qtype.quantize_block(col, grid, orig_g * otfg + (j - g_off))
                            err = (col - q) / U1_diag[j]
                            Err1[:, j] = err
                            if j + 1 < g_end:
                                W1[:, j + 1 : g_end].addmm_(
                                    err.unsqueeze(1), U1[j : j + 1, j + 1 : g_end], alpha=-1.0
                                )
                            W1[:, j] = q
                    if g_end < m:
                        W1[:, g_end:].addmm_(
                            Err1[:, g_off:g_end], U1[g_off:g_end, g_end:], alpha=-1.0
                        )
                W_blk[:, i0:i1] = W1
                if carry and i1 < mb:
                    W_blk[:, i1:].addmm_(Err1, U_b[i0:i1, i1:], alpha=-1.0)
        return W

    desc = prepare_triton_desc(qtype, grid, W.shape[0], W.device, block, is_otfg=False, layer=layer)
    perm_i32 = perm_to_int32(index, W.device) if desc is not None else None
    idx_fallback = None if (desc is not None or index is None) else index_list(index, k)
    for b_start, b_end, U_b in block_slices:
        mb = b_end - b_start
        W_blk = W if single_block else W[:, b_start:b_end]
        for i0 in range(0, mb, block):
            i1 = min(i0 + block, mb)
            W1 = W_blk[:, i0:i1].contiguous() if desc is not None else W_blk[:, i0:i1].clone()
            Err1 = torch.empty_like(W1)
            U1 = U_b[i0:i1, i0:i1].contiguous() if desc is not None else U_b[i0:i1, i0:i1]
            col_idx = None if perm_i32 is None else perm_i32[b_start + i0 : b_start + i1]
            if desc is not None and launch_ptq_block(
                desc, mode=0, W1=W1, Err1=Err1, U1=U1, i0=b_start + i0, col_idx=col_idx, layer=layer
            ):
                W_blk[:, i0:i1] = W1
            else:
                desc = None
                if idx_fallback is None and index is not None:
                    idx_fallback = index_list(index, k)
                m = i1 - i0
                U1_diag = U1.diagonal().clamp_min(1e-8)
                for j in range(m):
                    col = W1[:, j]
                    at = (b_start + i0 + j) if idx_fallback is None else idx_fallback[b_start + i0 + j]
                    q = qtype.quantize_block(col, grid, at)
                    err = (col - q) / U1_diag[j]
                    Err1[:, j] = err
                    if j + 1 < m:
                        W1[:, j + 1 :].addmm_(err.unsqueeze(1), U1[j : j + 1, j + 1 :], alpha=-1.0)
                    W1[:, j] = q
                W_blk[:, i0:i1] = W1
            if carry and i1 < mb:
                W_blk[:, i1:].addmm_(Err1, U_b[i0:i1, i1:], alpha=-1.0)
    return W


class GPTQ(Algorithm):
    name = "gptq"
    family = "gptq"

    def __init__(
        self,
        *,
        block: int = 128,
        damp: float = 0.01,
        carry: bool = True,
        actorder: bool | str = False,
        actorder_group: int | None = None,
        compute_dtype: str = "auto",
        weight_dtype: torch.dtype | None = None,
    ):
        self.block = block
        self.damp = damp
        self.carry = carry
        self.actorder = actorder
        self.actorder_group = actorder_group
        self.compute_dtype = compute_dtype
        self.weight_dtype = weight_dtype

    def prepare(self, w, H, extra=None):
        k = w.shape[1]
        if H.shape != (k, k):
            raise ValueError(f"Hessian {tuple(H.shape)} does not match in_features {k}")
        if isinstance(H, DiagHessian):
            return make_diag_factor(H, self.damp, for_ldlq=False, layer=self.layer), None
        fp64 = use_fp64_factor(self.weight_dtype or w.dtype, self.compute_dtype)
        H_p, perm = prepare_actorder(
            H, self.actorder, self.actorder_group, descending=True, layer=self.layer
        )
        if isinstance(H_p, BlockDiagHessian):
            return hessian_factor_block_diag(H_p, self.damp, force_fp64=fp64, layer=self.layer), perm
        return hessian_factor(H_p, self.damp, force_fp64=fp64, layer=self.layer), perm

    def run(self, w, grid, qtype, state):
        U, perm = state
        W = w.detach().float().clone()
        if isinstance(U, DiagFactor):
            return run_diag_factor(W, U, qtype, grid).to(w.dtype)
        out = run_with_perm(
            W,
            perm,
            lambda W_in, idx, g_order: _loop(
                W_in, U, qtype, grid, self.block, self.carry, idx, group_order=g_order, layer=self.layer
            ),
        )
        return out.to(w.dtype)


def gptq(
    w: torch.Tensor,
    H: torch.Tensor,
    qtype,
    grid,
    *,
    block: int = 128,
    damp: float = 0.01,
    carry: bool = True,
    quiet: bool = False,
    compute_dtype: str = "auto",
) -> torch.Tensor:
    """One-shot GPTQ: the class above, prepare and run in one call."""
    W = w.detach().float().clone()
    k = W.shape[1]
    if H.shape != (k, k):
        raise ValueError(f"Hessian {tuple(H.shape)} does not match in_features {k}")
    U = hessian_factor(H, damp, force_fp64=use_fp64_factor(w.dtype, compute_dtype))
    return _loop(W, U, qtype, grid, block, carry).to(w.dtype)
