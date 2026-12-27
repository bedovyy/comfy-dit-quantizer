"""Reconstruction metrics. fp32 math, chunked so a 20GB model never doubles."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

CHUNK = 4096


@dataclass(frozen=True)
class Metrics:
    mse: float
    rmse: float
    sqnr: float
    cos: float
    rel_max: float
    rel_fro: float
    bits: float
    # Relative output error over the calibration activations; 0 when no Hessian
    # was available. Weight-space SQNR says how wrong the weight is, this says
    # how wrong the layer's output is on the inputs the model actually feeds it.
    w_err: float = 0.0

    def row(self) -> str:
        out = (
            f"sqnr={self.sqnr:6.2f}dB cos={self.cos:.6f} "
            f"rel_max={self.rel_max:.4f} rel_fro={self.rel_fro:.5f} bits={self.bits:.2f}"
        )
        if self.w_err:
            out += f" w_err={self.w_err:.5f}"
        return out


def compare(orig: torch.Tensor, deq: torch.Tensor, bits: float) -> Metrics:
    err = sig = max_err = max_abs = dot = norm_b = 0.0
    for i in range(0, orig.shape[0], CHUNK):
        a = orig[i : i + CHUNK].float()
        b = deq[i : i + CHUNK].float()
        d = a - b
        # Batch all 6 scalar reductions into one device->host sync per chunk
        # instead of 7 separate `.item()` stalls, and compute a^2 once.
        c_err, c_sig, c_max_err, c_max_abs, c_dot, c_norm_b = torch.stack((
            d.pow(2).sum(),
            a.pow(2).sum(),
            d.abs().max(),
            a.abs().max(),
            (a * b).sum(),
            b.pow(2).sum(),
        )).tolist()
        err += c_err
        sig += c_sig
        if c_max_err > max_err:
            max_err = c_max_err
        if c_max_abs > max_abs:
            max_abs = c_max_abs
        dot += c_dot
        norm_b += c_norm_b
    n = orig.numel()
    mse = err / n if n > 0 else 0.0
    sqnr = (
        10.0 * math.log10(sig / err)
        if err > 0 and sig > 0
        else (0.0 if err > 0 else float("inf"))
    )
    cos = dot / math.sqrt(sig * norm_b) if sig > 0 and norm_b > 0 else (1.0 if err == 0 else 0.0)
    return Metrics(
        mse=mse,
        rmse=math.sqrt(mse),
        sqnr=sqnr,
        cos=cos,
        rel_max=max_err / max_abs if max_abs else 0.0,
        rel_fro=math.sqrt(err / sig) if sig else 0.0,
        bits=bits,
    )


def weighted(orig: torch.Tensor, deq: torch.Tensor, H: torch.Tensor) -> float:
    """Relative output error over the calibration activations.

    ``||dW X|| / ||W X||`` with ``H = X^T X``, so ``||dW X||^2 = tr(dW H dW^T)``.
    This is the objective the Hessian algorithms minimise, which makes it the
    right quantity for ranking layers: an input channel the model never drives
    contributes nothing, however badly its weights were rounded.

    One (out x in) @ (in x in) matmul per layer, a few milliseconds at these
    shapes, so it rides along with the build instead of needing its own pass.
    """
    w = orig.float()
    d = w - deq.float()
    hf = H if (H.device == w.device and H.dtype == torch.float32) else H.to(w.device, torch.float32)
    num, den = torch.stack((
        torch.sum((d @ hf) * d),
        torch.sum((w @ hf) * w),
    )).tolist()
    return math.sqrt(max(0.0, num) / den) if den > 0 else 0.0


def measure(orig: torch.Tensor, deq: torch.Tensor, bits: float, H=None) -> Metrics:
    """Weight-space metrics, plus the activation-weighted error when H is known."""
    m = compare(orig, deq, bits)
    if H is None:
        return m
    return replace(m, w_err=weighted(orig, deq, H))


def storage_bits(qt, numel: int) -> float:
    total = sum(t.numel() * t.element_size() for t in qt.state_dict().values())
    return 8.0 * total / numel if numel else 0.0


def summary(rows: list[tuple[str, Metrics]], worst: int = 5) -> str:
    if not rows:
        return "no quantized layers"
    n = len(rows)
    fin_sqnrs = [m.sqnr for _, m in rows if math.isfinite(m.sqnr)]
    mean_sqnr = sum(fin_sqnrs) / len(fin_sqnrs) if fin_sqnrs else float("inf")
    mean_bits = sum(m.bits for _, m in rows) / n
    cos = min(m.cos for _, m in rows)
    w_errs = [m.w_err for _, m in rows if m.w_err and m.w_err > 0]
    w_part = ""
    if w_errs:
        w_part = f" mean_w_err={sum(w_errs)/len(w_errs):.2%} max_w_err={max(w_errs):.2%}"
    out = [f"layers={n} mean_sqnr={mean_sqnr:.2f}dB min_cos={cos:.6f}{w_part} mean_bits={mean_bits:.2f}"]
    for name, m in sorted(rows, key=lambda r: r[1].sqnr)[:worst]:
        out.append(f"  worst {name}: {m.row()}")
    return "\n".join(out)
