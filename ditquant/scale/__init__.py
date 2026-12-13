"""Scale search strategies. Return fp32 tensors on the weight's device.

`quant_dequant(x, scale)` must map x to the dequantized values using a
broadcastable scale (0-dim for tensorwise, [N, 1] for rowwise).
"""
from __future__ import annotations

import torch

# Grid around the amax scale. Coarse on purpose: the MSE curve is shallow.
RATIOS = tuple(0.50 + 0.025 * i for i in range(21))  # 0.50 .. 1.00


def amax(w: torch.Tensor, maxval: float, dim: int | None = None) -> torch.Tensor:
    return (w.abs().amax(dim=dim) / maxval).float()


def percentile(
    w: torch.Tensor,
    maxval: float,
    dim: int | None = None,
    p: float = 0.99999,
    n_samples: int = 1 << 20,
) -> torch.Tensor:
    a = w.abs()
    if dim is None:
        flat = a.flatten().float()
        if flat.numel() > n_samples:
            idx = torch.randperm(flat.numel(), device=flat.device)[:n_samples]
            flat = flat[idx]
        return torch.quantile(flat, p) / maxval
    if a.shape[1] > n_samples:
        idx = torch.randperm(a.shape[1], device=a.device)[:n_samples]
        a = a[:, idx]
    return (torch.quantile(a.float(), p, dim=dim) / maxval).float()


def mse(
    w: torch.Tensor,
    maxval: float,
    quant_dequant,
    dim: int | None = None,
) -> torch.Tensor:
    base = amax(w, maxval, dim)
    if dim is None:
        best, best_err = base, float("inf")
        for r in RATIOS:
            s = base * r
            err = (w - quant_dequant(w, s)).float().pow(2).mean().item()
            if err < best_err:
                best, best_err = s, err
        return best
    errs = []
    for r in RATIOS:
        s = (base * r).unsqueeze(-1)
        errs.append((w - quant_dequant(w, s)).float().pow(2).mean(dim=dim))
    idx = torch.stack(errs).argmin(0)
    ratios = torch.tensor(RATIOS, device=w.device, dtype=torch.float32)[idx]
    return (base * ratios).float()


def resolve(
    w: torch.Tensor,
    method: str,
    maxval: float,
    quant_dequant=None,
    dim: int | None = None,
    p: float = 0.99999,
) -> torch.Tensor:
    if method == "amax":
        return amax(w, maxval, dim)
    if method == "percentile":
        return percentile(w, maxval, dim, p)
    if method == "mse":
        if quant_dequant is None:
            raise ValueError("mse scale requires a quant_dequant callback")
        return mse(w, maxval, quant_dequant, dim)
    raise ValueError(f"unknown scale method {method!r}")
