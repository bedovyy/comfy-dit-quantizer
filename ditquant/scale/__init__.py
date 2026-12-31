"""Scale search strategies. Return fp32 tensors on the weight's device.

`quant_dequant(x, scale)` must map x to the dequantized values using a
broadcastable scale (0-dim for tensorwise, [N, 1] for rowwise).
When a calibration Hessian `H` is provided to `mse(..., H=H)`, candidates are
scored by the layer output objective `tr((W - W_q) H (W - W_q)^T)` (the same
proxy objective AWQ-clip minimizes) instead of unweighted weight L2.
"""
from __future__ import annotations

import math

import torch

# Grid around the amax scale: 0.40..1.00 in 2.5% steps (extends below 0.50 so
# 4-bit rowwise formats like convrot_w4a4 can clip heavy-outlier rows cleanly).
RATIOS = tuple(0.40 + 0.025 * i for i in range(25))  # 0.40 .. 1.00
_H_MSE_ROW_CHUNK = 4096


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
            gen = torch.Generator(device=flat.device).manual_seed(0)
            idx = torch.randperm(flat.numel(), generator=gen, device=flat.device)[:n_samples]
            flat = flat[idx]
        return torch.quantile(flat, p) / maxval
    if a.shape[1] > n_samples:
        gen = torch.Generator(device=a.device).manual_seed(0)
        idx = torch.randperm(a.shape[1], generator=gen, device=a.device)[:n_samples]
        a = a[:, idx]
    return (torch.quantile(a.float(), p, dim=dim) / maxval).float()


def _hessian_row_errors(dW: torch.Tensor, Hf) -> torch.Tensor:
    """Compute per-row `dW_i H dW_i^T` in row chunks to cap temporary VRAM."""
    n = dW.shape[0]
    is_bd = hasattr(Hf, "matmul_right")
    if n <= _H_MSE_ROW_CHUNK:
        prod = Hf.matmul_right(dW) if is_bd else (dW @ Hf)
        return (prod * dW).sum(dim=1)
    out = torch.empty(n, dtype=torch.float32, device=dW.device)
    for r0 in range(0, n, _H_MSE_ROW_CHUNK):
        r1 = min(r0 + _H_MSE_ROW_CHUNK, n)
        chunk = dW[r0:r1]
        prod = Hf.matmul_right(chunk) if is_bd else (chunk @ Hf)
        out[r0:r1] = (prod * chunk).sum(dim=1)
    return out


def mse(
    w: torch.Tensor,
    maxval: float,
    quant_dequant,
    dim: int | None = None,
    H: torch.Tensor | None = None,
) -> torch.Tensor:
    base = amax(w, maxval, dim)
    wf = w.float()
    # Support both 1-D diagonal weights `[K]` (exact post-LDLQ/GPTQ compensated
    # column weights D_jj, O(N*K) with zero GEMM) and full 2-D `[K, K]` Hessians
    # (exact RTN / AWQ-clip output objective tr(dW H dW^T)).
    d_vec = None
    Hf = None
    if H is not None and w.ndim == 2:
        if H.ndim == 1 and H.shape[0] == w.shape[1]:
            cand = H.to(device=w.device, dtype=torch.float32)
            if bool(torch.isfinite(cand).all()) and float(cand.max()) > 0.0:
                d_vec = cand.clamp_min(0.0).view(1, -1)
        elif H.ndim == 2 and H.shape == (w.shape[1], w.shape[1]):
            cand = H.to(device=w.device, dtype=torch.float32)
            if hasattr(cand, "matmul_right"):
                diag = cand.diagonal()
                if bool(torch.isfinite(diag).all()) and float(diag.abs().max()) > 0.0:
                    Hf = cand
            elif bool(torch.isfinite(cand).all()) and float(cand.abs().max()) > 0.0:
                Hf = cand

    if dim is None:
        errs = []
        for r in RATIOS:
            s = base * r
            dW = wf - quant_dequant(w, s).float()
            if d_vec is not None:
                errs.append((dW.pow(2) * d_vec).sum())
            elif Hf is not None:
                errs.append(_hessian_row_errors(dW, Hf).sum())
            else:
                errs.append(dW.pow(2).mean())
        stacked = torch.stack(errs)
        safe = torch.where(torch.isfinite(stacked), stacked, torch.full_like(stacked, float("inf")))
        best_val, best_idx = safe.min(dim=0)
        pair = torch.stack([best_val, best_idx.to(best_val.dtype)]).tolist()
        if math.isfinite(pair[0]):
            return (base * RATIOS[int(pair[1])]).float()
        return base.float()

    errs = []
    for r in RATIOS:
        s = (base * r).unsqueeze(-1)
        dW = wf - quant_dequant(w, s).float()
        if d_vec is not None:
            e = (dW.pow(2) * d_vec).sum(dim=dim)
        elif Hf is not None:
            e = _hessian_row_errors(dW, Hf)
        else:
            e = dW.pow(2).mean(dim=dim)
        errs.append(torch.where(torch.isfinite(e), e, torch.full_like(e, float("inf"))))
    stacked = torch.stack(errs)
    idx = stacked.argmin(0)
    # If every candidate ratio produced a non-finite weighted error for some rows,
    # fall back to unweighted MSE strictly for those rows instead of mixing units.
    if Hf is not None or d_vec is not None:
        all_bad = torch.isinf(stacked).all(dim=0)
        if bool(all_bad.any()):
            fb_errs = []
            w_bad = w[all_bad]
            wf_bad = wf[all_bad]
            base_bad = base[all_bad]
            for r in RATIOS:
                s = (base_bad * r).unsqueeze(-1)
                dW = wf_bad - quant_dequant(w_bad, s).float()
                e_fb = dW.pow(2).mean(dim=dim)
                fb_errs.append(torch.where(torch.isfinite(e_fb), e_fb, torch.full_like(e_fb, float("inf"))))
            fb_stacked = torch.stack(fb_errs)
            fb_idx = fb_stacked.argmin(0)
            # If still all non-finite, keep base scale (ratio 1.0 = last entry).
            fb_all_bad = torch.isinf(fb_stacked).all(dim=0)
            fb_idx = torch.where(fb_all_bad, torch.full_like(fb_idx, len(RATIOS) - 1), fb_idx)
            idx = idx.clone()
            idx[all_bad] = fb_idx
    ratios = torch.tensor(RATIOS, device=w.device, dtype=torch.float32)[idx]
    return (base * ratios).float()


def resolve(
    w: torch.Tensor,
    method: str,
    maxval: float,
    quant_dequant=None,
    dim: int | None = None,
    p: float = 0.99999,
    H: torch.Tensor | None = None,
) -> torch.Tensor:
    if method == "amax":
        return amax(w, maxval, dim)
    if method == "percentile":
        return percentile(w, maxval, dim, p)
    if method == "mse":
        if quant_dequant is None:
            raise ValueError("mse scale requires a quant_dequant callback")
        return mse(w, maxval, quant_dequant, dim, H=H)
    raise ValueError(f"unknown scale method {method!r}")
