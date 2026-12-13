"""The algorithm seam: what a quantization algorithm has to provide.

A format (`ditquant/quant_type/`) owns storage: how a column lands on a grid and
how the result is packed. An algorithm owns the search over the grid: what order
to quantize in and how to spread the error. The two only meet at
`qtype.quantize_block(col, grid, index)`, so an algorithm never has to know
whether it is writing int8, mxfp8 or a packed 4-bit code.

Splitting `prepare` from `run` exists so a second algorithm can reuse the
per-layer state (a Cholesky factor, a correction matrix) across the column loop
without redoing it, and so the calibration extras it needs are declared up front
in `needs` instead of being discovered mid-loop.
"""
from __future__ import annotations

from typing import Any

import torch


def inverse(H: torch.Tensor, damp: float, tries: int = 5) -> torch.Tensor:
    """Cholesky inverse with escalating damping.

    H can be near singular (wide dynamic range, correlated activations), and a
    perturbation as small as bf16 rounding is enough to make the damped matrix
    indefinite. pinv is not a fallback: its off-diagonals blow up and the column
    updates diverge into garbage. Damping harder instead, and say so.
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


class Algorithm:
    name: str = ""
    #: Capability the format must have. Algorithms that drive the same
    #: `quantize_block` interface share one family, so a format declares the
    #: family once instead of every algorithm by name.
    family: str = ""
    #: What calibration has to hand over besides the weight and the grid.
    needs: frozenset[str] = frozenset({"hessian"})

    def prepare(self, w, H, extra: dict[str, Any] | None = None) -> Any:
        """Per-layer state that does not depend on the quantization grid."""
        raise NotImplementedError

    def run(self, w, grid, qtype, state) -> Any:
        """Quantize `w` onto `grid`, returning the quantized-then-dequantized weight."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
