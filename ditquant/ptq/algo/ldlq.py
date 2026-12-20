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

from .base import Algorithm, _damped_cholesky


def _unit_lower(H: torch.Tensor, damp: float, tries: int = 5):
    """Unit lower-triangular factor of H = L D L^T (damped like GPTQ's factor)."""
    L = _damped_cholesky(H, damp, tries)
    return L / torch.diagonal(L).unsqueeze(0)


def _loop(W: torch.Tensor, Lu: torch.Tensor, index: torch.Tensor, qtype, grid) -> torch.Tensor:
    """QuIP's LDLQ loop: quantize last column first, feed (W - hatW) back.

    `W` stays the original throughout; the error that is propagated is the
    original weight minus what was stored, not the corrected target. That is
    what the reference implementation does and it is what its derivation
    assumes.
    """
    n = W.shape[1]
    Q = torch.empty_like(W)
    for k in range(n - 1, -1, -1):
        target = W[:, k].clone()
        if k + 1 < n:
            target += (W[:, k + 1 :] - Q[:, k + 1 :]) @ Lu[k + 1 :, k]
        Q[:, k] = qtype.quantize_block(target, grid, int(index[k]))
    return Q


class LDLQ(Algorithm):
    name = "ldlq"
    family = "gptq"

    def __init__(self, *, damp: float = 0.01, actorder: bool = False):
        # No `block`: the loop is one column at a time by construction, and
        # accepting a block size it never reads only looked like an option.
        self.damp = damp
        self.actorder = actorder

    def prepare(self, w, H, extra=None):
        k = w.shape[1]
        if H.shape != (k, k):
            raise ValueError(f"Hessian {tuple(H.shape)} does not match in_features {k}")
        H = H.double()
        perm = None
        if self.actorder:
            # The loop walks last-to-first, so the heaviest columns go last in
            # the permuted order and are quantized first: their rounding error
            # is what spreads, onto the columns that matter less. (Descending
            # here puts the least important column first and is backwards.)
            perm = torch.argsort(torch.diagonal(H), descending=False)
            H = H[perm][:, perm]
        return _unit_lower(H, self.damp), perm

    def run(self, w, grid, qtype, state):
        Lu, perm = state
        W = w.detach().float().clone()
        Lu = Lu.to(W.dtype)
        n = W.shape[1]
        index = torch.arange(n, device=W.device) if perm is None else perm.to(W.device)
        if perm is not None:
            W = W[:, index]
        Q = _loop(W, Lu, index, qtype, grid)
        if perm is not None:
            out = torch.empty_like(Q)
            out[:, index] = Q
            Q = out
        return Q.to(w.dtype)
