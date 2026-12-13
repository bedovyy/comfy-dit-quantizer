"""GPTQ (Frantar et al. 2022) over a fixed quantization grid.

The grid is fixed before the loop: `scale` comes from the caller and
`qtype.quantize_block` only maps values onto it, so the error feedback stays
consistent with what the checkpoint will store.
"""
from __future__ import annotations

import torch

from .base import Algorithm


def _inverse(H: torch.Tensor, damp: float, tries: int = 5) -> torch.Tensor:
    """Cholesky inverse with escalating damping.

    H can be near singular (wide dynamic range, correlated activations), and a
    perturbation as small as bf16 rounding is enough to make the damped matrix
    indefinite. pinv is not a fallback: its off-diagonals blow up and the
    column updates diverge into garbage. Damping harder instead, and say so.
    """
    k = H.shape[0]
    eye = torch.eye(k, dtype=H.dtype, device=H.device)
    base = float(torch.diagonal(H).mean())
    for i in range(tries):
        try:
            d = H + eye * (damp * base * 10.0**i)
            return torch.cholesky_inverse(torch.linalg.cholesky(d)).float()
        except Exception:
            continue
    raise RuntimeError("Hessian stays indefinite after damping; recalibrate or raise damp")


def _loop(W: torch.Tensor, Hinv: torch.Tensor, qtype, grid, block: int, carry: bool) -> torch.Tensor:
    k = W.shape[1]
    for i0 in range(0, k, block):
        i1 = min(i0 + block, k)
        W1 = W[:, i0:i1].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i0:i1, i0:i1]
        for j in range(i1 - i0):
            col = W1[:, j]
            q = qtype.quantize_block(col, grid, i0 + j)
            Err1[:, j] = (col - q) / Hinv1[j, j].clamp_min(1e-8)
            if j + 1 < i1 - i0:
                W1[:, j + 1 :] -= Err1[:, j].unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)
            W1[:, j] = q
        W[:, i0:i1] = W1
        # Carrying the block's error into every later column lowers the layer's
        # own L2 error (w4a8 1.58 -> 1.06%), but measured worse end to end
        # (int8 39.5 -> 33.8 dB, mxfp8 30.8 -> 28.1): the corrections accumulate
        # past the frozen amax and clamp. Off unless asked for.
        if carry and i1 < k:
            W[:, i1:] -= Err1 @ Hinv[i0:i1, i1:]
    return W


class GPTQ(Algorithm):
    name = "gptq"
    family = "gptq"

    def __init__(self, *, block: int = 128, damp: float = 0.01, carry: bool = False):
        self.block = block
        self.damp = damp
        self.carry = carry

    def prepare(self, w, H, extra=None):
        k = w.shape[1]
        if H.shape != (k, k):
            raise ValueError(f"Hessian {tuple(H.shape)} does not match in_features {k}")
        return _inverse(H.double(), self.damp)

    def run(self, w, grid, qtype, state):
        return _loop(w.detach().float().clone(), state, qtype, grid, self.block, self.carry).to(w.dtype)


def gptq(
    w: torch.Tensor,
    H: torch.Tensor,
    qtype,
    grid,
    *,
    block: int = 128,
    damp: float = 0.01,
    carry: bool = False,
    quiet: bool = False,
) -> torch.Tensor:
    """One-shot GPTQ: the class above, prepare and run in one call."""
    W = w.detach().float().clone()
    k = W.shape[1]
    if H.shape != (k, k):
        raise ValueError(f"Hessian {tuple(H.shape)} does not match in_features {k}")
    Hinv = _inverse(H.double(), damp)
    return _loop(W, Hinv, qtype, grid, block, carry).to(w.dtype)
