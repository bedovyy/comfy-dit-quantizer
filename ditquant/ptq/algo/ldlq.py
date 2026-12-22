"""LDLQ (QuIP, Chee et al. 2023).

Follows the reference implementation in `Cornell-RelaxML/quip-sharp`
(`lib/algo/quip.py:LDLQ`): the columns are quantized **last to first**, and each
column's rounding error is fed back into the columns still ahead of it through
the block-normalized Cholesky factor of H.

    hatW_k = Q( W_k + (W_{k+1:} - hatW_{k+1:}) @ L[k+1:, k] )

QuIP uses a block-LDL with the block size of its codebook (4 for D4); our
`quantize_block` handles one column at a time, so the block size here is 1 and
the factor is the unit lower-triangular one.

`actorder` sorts the columns by ascending diag(H) before the loop: the loop
walks last-to-first, so the heaviest columns end up last in the permuted order
and are quantized first. The index handed to `quantize_block` stays the original
column, so a format's per-column scale still lines up.
"""
from __future__ import annotations

import torch

from .base import Algorithm, _damped_cholesky, use_fp64_factor
from ..kernels.ptq_block import launch_ptq_block, perm_to_int32, prepare_triton_format


def _unit_lower(H: torch.Tensor, damp: float, tries: int = 5, *, force_fp64: bool = False):
    """Unit lower-triangular factor of H = L D L^T (damped like GPTQ's factor)."""
    L = _damped_cholesky(H, damp, tries, force_fp64=force_fp64)
    # Clone diagonal before in-place division: `torch.diagonal(L)` views `L`.
    diag = torch.diagonal(L).clone()
    L.div_(diag.unsqueeze(0))
    return L


def _loop(
    W: torch.Tensor,
    Lu: torch.Tensor,
    index: torch.Tensor | list[int] | None,
    qtype,
    grid,
    block: int = 128,
) -> torch.Tensor:
    """Blocked QuIP LDLQ loop: quantize last column first, feed (W - hatW) back.

    Mathematically identical to the unblocked loop: `T` accumulates
    `sum_{j > k} (W_j - Q_j) * Lu[j, k]` block by block via BLAS-3 `addmm_`,
    while within each block columns update their predecessors in-block.
    `W` stays the original throughout; the error propagated is `W - Q`, not
    `T - Q`, matching QuIP's derivation.
    """
    n = W.shape[1]
    Lu = Lu.to(device=W.device, dtype=W.dtype)
    desc = prepare_triton_format(qtype, grid, W.shape[0], W.device) if block <= 128 else None
    if desc is not None:
        perm_i32 = perm_to_int32(index, W.device)
        T = W.clone()
        Q = torch.empty_like(W)
        for i1 in range(n, 0, -block):
            i0 = max(0, i1 - block)
            T1 = T[:, i0:i1].contiguous()
            W1 = W[:, i0:i1].contiguous()
            Q1 = torch.empty_like(T1)
            E1 = torch.empty_like(T1)
            Lu1 = Lu[i0:i1, i0:i1].contiguous()
            col_idx = None if perm_i32 is None else perm_i32[i0:i1]
            launch_ptq_block(
                desc,
                mode=1,
                W1=T1,
                Worig1=W1,
                Q1=Q1,
                Err1=E1,
                U1=Lu1,
                i0=i0,
                col_idx=col_idx,
            )
            Q[:, i0:i1] = Q1
            if i0 > 0:
                T[:, :i0].addmm_(E1, Lu[i0:i1, :i0])
        return Q

    idx = (
        list(range(n))
        if index is None
        else (index.tolist() if torch.is_tensor(index) else list(index))
    )
    T = W.clone()
    Q = torch.empty_like(W)
    for i1 in range(n, 0, -block):
        i0 = max(0, i1 - block)
        m = i1 - i0
        T1 = T[:, i0:i1]
        W1 = W[:, i0:i1]
        Lu1 = Lu[i0:i1, i0:i1]
        E1 = torch.empty_like(T1)
        for j in range(m - 1, -1, -1):
            q = qtype.quantize_block(T1[:, j], grid, idx[i0 + j])
            Q[:, i0 + j] = q
            err = W1[:, j] - q
            E1[:, j] = err
            if j > 0:
                T1[:, :j].addmm_(err.unsqueeze(1), Lu1[j : j + 1, :j])
        if i0 > 0:
            T[:, :i0].addmm_(E1, Lu[i0:i1, :i0])
    return Q


class LDLQ(Algorithm):
    name = "ldlq"
    family = "gptq"

    def __init__(
        self,
        *,
        block: int = 128,
        damp: float = 0.01,
        actorder: bool = False,
        compute_dtype: str = "auto",
        weight_dtype: torch.dtype | None = None,
    ):
        self.block = block
        self.damp = damp
        self.actorder = actorder
        self.compute_dtype = compute_dtype
        self.weight_dtype = weight_dtype

    def prepare(self, w, H, extra=None):
        k = w.shape[1]
        if H.shape != (k, k):
            raise ValueError(f"Hessian {tuple(H.shape)} does not match in_features {k}")
        perm = None
        if self.actorder:
            # The loop walks last-to-first, so the heaviest columns go last in
            # the permuted order and are quantized first: their rounding error
            # is what spreads, onto the columns that matter less. (Descending
            # here puts the least important column first and is backwards.)
            perm = torch.argsort(torch.diagonal(H), descending=False)
            H = H[perm][:, perm]
        fp64 = use_fp64_factor(self.weight_dtype or w.dtype, self.compute_dtype)
        return _unit_lower(H, self.damp, force_fp64=fp64).float(), perm

    def run(self, w, grid, qtype, state):
        Lu, perm = state
        W = w.detach().float().clone()
        Lu = Lu.to(device=W.device, dtype=W.dtype)
        if perm is not None:
            index = perm.to(W.device)
            W = W[:, index]
            Q = _loop(W, Lu, index, qtype, grid, block=self.block)
            out = torch.empty_like(Q)
            out[:, index] = Q
            Q = out
        else:
            Q = _loop(W, Lu, None, qtype, grid, block=self.block)
        return Q.to(w.dtype)
