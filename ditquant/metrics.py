"""Reconstruction metrics. fp32 math, chunked so a 20GB model never doubles."""
from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch

CHUNK = 4096


@contextmanager
def _tf32(device: torch.device):
    """Allow TF32 for diagnostic weighted-error matmuls without affecting weights."""
    if device.type != "cuda":
        yield
        return
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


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


@dataclass(frozen=True)
class PendingMetrics:
    """Unresolved GPU/CPU scalar summary for deferred single-sync metric collection."""

    stats: torch.Tensor  # [8] float32: [err, sig, max_err, max_abs, dot, norm_b, w_num, w_den]
    numel: int
    bits: float
    has_h: bool


def _metrics_from_scalars(
    vals: list[float], numel: int, bits: float, has_h: bool
) -> Metrics:
    err, sig, max_err, max_abs, dot, norm_b, w_num, w_den = vals
    mse = err / numel if numel > 0 else 0.0
    sqnr = (
        10.0 * math.log10(sig / err)
        if err > 0 and sig > 0
        else (0.0 if err > 0 else float("inf"))
    )
    cos = dot / math.sqrt(sig * norm_b) if sig > 0 and norm_b > 0 else (1.0 if err == 0 else 0.0)
    w_err = math.sqrt(max(0.0, w_num) / w_den) if (has_h and w_den > 0) else 0.0
    return Metrics(
        mse=mse,
        rmse=math.sqrt(mse),
        sqnr=sqnr,
        cos=cos,
        rel_max=max_err / max_abs if max_abs else 0.0,
        rel_fro=math.sqrt(err / sig) if sig else 0.0,
        bits=bits,
        w_err=w_err,
    )


def measure_async(
    orig: torch.Tensor, deq: torch.Tensor, bits: float, H=None
) -> PendingMetrics:
    """Accumulate weight-space and optional Hessian-weighted metrics on device with zero CPU syncs."""
    dev = orig.device
    numel = orig.numel()
    if numel == 0:
        return PendingMetrics(
            stats=torch.zeros(8, device=dev, dtype=torch.float32),
            numel=0,
            bits=bits,
            has_h=False,
        )

    nrows = orig.shape[0]
    err_t: torch.Tensor | None = None
    sig_t: torch.Tensor | None = None
    max_err_t: torch.Tensor | None = None
    max_abs_t: torch.Tensor | None = None
    dot_t: torch.Tensor | None = None
    norm_b_t: torch.Tensor | None = None
    w_num_t: torch.Tensor | None = None
    w_den_t: torch.Tensor | None = None
    hf = (
        None
        if H is None
        else (H if (H.device == dev and H.dtype == torch.float32) else H.to(dev, torch.float32))
    )
    use_matmul_right = hf is not None and hasattr(hf, "matmul_right")

    for i in range(0, nrows, CHUNK):
        a = orig[i : i + CHUNK].float()
        b = deq[i : i + CHUNK].float()
        d = a - b
        c_err = d.pow(2).sum()
        c_sig = a.pow(2).sum()
        c_max_err = torch.linalg.vector_norm(d, ord=float("inf"))
        c_max_abs = torch.linalg.vector_norm(a, ord=float("inf"))
        c_dot = (a * b).sum()
        c_norm_b = b.pow(2).sum()
        if err_t is None:
            err_t, sig_t, max_err_t, max_abs_t, dot_t, norm_b_t = (
                c_err, c_sig, c_max_err, c_max_abs, c_dot, c_norm_b,
            )
        else:
            err_t = err_t + c_err
            sig_t = sig_t + c_sig
            max_err_t = torch.maximum(max_err_t, c_max_err)
            max_abs_t = torch.maximum(max_abs_t, c_max_abs)
            dot_t = dot_t + c_dot
            norm_b_t = norm_b_t + c_norm_b
        if hf is not None:
            with _tf32(dev):
                if use_matmul_right:
                    c_wnum = torch.sum(hf.matmul_right(d) * d)
                    c_wden = torch.sum(hf.matmul_right(a) * a)
                else:
                    c_wnum = torch.sum((d @ hf) * d)
                    c_wden = torch.sum((a @ hf) * a)
            w_num_t = c_wnum if w_num_t is None else (w_num_t + c_wnum)
            w_den_t = c_wden if w_den_t is None else (w_den_t + c_wden)

    assert err_t is not None and sig_t is not None and max_err_t is not None
    assert max_abs_t is not None and dot_t is not None and norm_b_t is not None

    if hf is not None:
        assert w_num_t is not None and w_den_t is not None
        w_num, w_den, has_h = w_num_t, w_den_t, True
    else:
        zero = torch.zeros((), device=dev, dtype=torch.float32)
        w_num, w_den, has_h = zero, zero, False

    stats = torch.stack((err_t, sig_t, max_err_t, max_abs_t, dot_t, norm_b_t, w_num, w_den))
    return PendingMetrics(stats=stats, numel=numel, bits=bits, has_h=has_h)


def resolve_metrics(
    pending: list[tuple[str, PendingMetrics]],
) -> list[tuple[str, Metrics]]:
    """Materialize a batch of `PendingMetrics` in a single device->host transfer."""
    if not pending:
        return []
    first_dev = pending[0][1].stats.device
    if all(p.stats.device == first_dev for _, p in pending):
        rows_vals = torch.stack([p.stats for _, p in pending]).to("cpu").tolist()
    else:
        rows_vals = [p.stats.to("cpu").tolist() for _, p in pending]
    return [
        (name, _metrics_from_scalars(vals, p.numel, p.bits, p.has_h))
        for (name, p), vals in zip(pending, rows_vals)
    ]


def compare(orig: torch.Tensor, deq: torch.Tensor, bits: float) -> Metrics:
    p = measure_async(orig, deq, bits, H=None)
    return _metrics_from_scalars(p.stats.to("cpu").tolist(), p.numel, p.bits, False)


def weighted(orig: torch.Tensor, deq: torch.Tensor, H: torch.Tensor) -> float:
    """Relative output error over the calibration activations.

    ``||dW X|| / ||W X||`` with ``H = X^T X``, so ``||dW X||^2 = tr(dW H dW^T)``.
    This is the objective the Hessian algorithms minimise, which makes it the
    right quantity for ranking layers: an input channel the model never drives
    contributes nothing, however badly its weights were rounded.

    One (out x in) @ (in x in) matmul per layer, a few milliseconds at these
    shapes, so it rides along with the build instead of needing its own pass.
    """
    dev = orig.device
    nrows = orig.shape[0]
    if nrows == 0:
        return 0.0
    hf = H if (H.device == dev and H.dtype == torch.float32) else H.to(dev, torch.float32)
    use_matmul_right = hasattr(hf, "matmul_right")
    num_t: torch.Tensor | None = None
    den_t: torch.Tensor | None = None
    with _tf32(dev):
        for i in range(0, nrows, CHUNK):
            w_c = orig[i : i + CHUNK].float()
            d_c = w_c - deq[i : i + CHUNK].float()
            if use_matmul_right:
                c_num = torch.sum(hf.matmul_right(d_c) * d_c)
                c_den = torch.sum(hf.matmul_right(w_c) * w_c)
            else:
                c_num = torch.sum((d_c @ hf) * d_c)
                c_den = torch.sum((w_c @ hf) * w_c)
            num_t = c_num if num_t is None else (num_t + c_num)
            den_t = c_den if den_t is None else (den_t + c_den)
    assert num_t is not None and den_t is not None
    num, den = torch.stack((num_t, den_t)).tolist()
    return math.sqrt(max(0.0, num) / den) if den > 0 else 0.0


def measure(orig: torch.Tensor, deq: torch.Tensor, bits: float, H=None) -> Metrics:
    """Weight-space metrics, plus the activation-weighted error when H is known."""
    p = measure_async(orig, deq, bits, H=H)
    return _metrics_from_scalars(p.stats.to("cpu").tolist(), p.numel, p.bits, p.has_h)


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
