"""Reconstruction metrics. fp32 math, chunked so a 20GB model never doubles."""
from __future__ import annotations

import math
from dataclasses import dataclass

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

    def row(self) -> str:
        return (
            f"sqnr={self.sqnr:6.2f}dB cos={self.cos:.6f} "
            f"rel_max={self.rel_max:.4f} rel_fro={self.rel_fro:.5f} bits={self.bits:.2f}"
        )


def compare(orig: torch.Tensor, deq: torch.Tensor, bits: float) -> Metrics:
    err = sig = max_err = max_abs = dot = norm_a = norm_b = 0.0
    for i in range(0, orig.shape[0], CHUNK):
        a = orig[i : i + CHUNK].float()
        b = deq[i : i + CHUNK].float()
        d = a - b
        err += d.pow(2).sum().item()
        sig += a.pow(2).sum().item()
        max_err = max(max_err, d.abs().max().item())
        max_abs = max(max_abs, a.abs().max().item())
        dot += (a * b).sum().item()
        norm_a += a.pow(2).sum().item()
        norm_b += b.pow(2).sum().item()
    n = orig.numel()
    mse = err / n
    sqnr = 10.0 * math.log10(sig / err) if err > 0 and sig > 0 else float("inf")
    cos = dot / math.sqrt(norm_a * norm_b) if norm_a > 0 and norm_b > 0 else 1.0
    return Metrics(
        mse=mse,
        rmse=math.sqrt(mse),
        sqnr=sqnr,
        cos=cos,
        rel_max=max_err / max_abs if max_abs else 0.0,
        rel_fro=math.sqrt(err / sig) if sig else 0.0,
        bits=bits,
    )


def storage_bits(qt, numel: int) -> float:
    total = sum(t.numel() * t.element_size() for t in qt.state_dict().values())
    return 8.0 * total / numel if numel else 0.0


def summary(rows: list[tuple[str, Metrics]], worst: int = 5) -> str:
    if not rows:
        return "no quantized layers"
    n = len(rows)
    mean_sqnr = sum(m.sqnr for _, m in rows) / n
    mean_bits = sum(m.bits for _, m in rows) / n
    cos = min(m.cos for _, m in rows)
    out = [f"layers={n} mean_sqnr={mean_sqnr:.2f}dB min_cos={cos:.6f} mean_bits={mean_bits:.2f}"]
    for name, m in sorted(rows, key=lambda r: r[1].sqnr)[:worst]:
        out.append(f"  worst {name}: {m.row()}")
    return "\n".join(out)
