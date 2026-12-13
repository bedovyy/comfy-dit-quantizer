"""GPTQ (Frantar et al. 2022) over a fixed quantization grid.

The grid is fixed before the loop: `scale` comes from the caller and
`qtype.quantize_block` only maps values onto it, so the error feedback stays
consistent with what the checkpoint will store.
"""
from __future__ import annotations

import torch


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


def _flatten(scale: torch.Tensor) -> torch.Tensor:
    return scale.reshape(-1) if scale.numel() > 1 else scale.reshape(())


def gptq(
    w: torch.Tensor,
    H: torch.Tensor,
    qtype,
    scale: torch.Tensor,
    *,
    block: int = 128,
    damp: float = 0.01,
    quiet: bool = False,
) -> torch.Tensor:
    W = w.detach().float().clone()
    k = W.shape[1]
    if H.shape != (k, k):
        raise ValueError(f"Hessian {tuple(H.shape)} does not match in_features {k}")

    H = H.double()
    Hinv = _inverse(H, damp)
    diag_inv = torch.diagonal(Hinv).clone()

    s = _flatten(scale).float()
    for i0 in range(0, k, block):
        i1 = min(i0 + block, k)
        W1 = W[:, i0:i1].clone()
        for j in range(i0, i1):
            col = W1[:, j - i0]
            q = qtype.quantize_block(col, s)
            err = (col - q) / diag_inv[j].clamp_min(1e-8)
            if j + 1 < i1:
                W1[:, j - i0 + 1 :] -= err.unsqueeze(1) * Hinv[j, j + 1 : i1].unsqueeze(0)
            W1[:, j - i0] = q
        W[:, i0:i1] = W1
    return W.to(w.dtype)
