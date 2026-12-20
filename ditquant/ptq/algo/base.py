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

import math
from typing import Any

import torch


def hessian_factor(H: torch.Tensor, damp: float, tries: int = 5) -> torch.Tensor:
    """The object GPTQ's column loop indexes: `U` upper triangular, `UᵀU = H⁻¹`.

    The reference chain is three steps, and stopping at the second one is not a
    detail. `cholesky_inverse` returns the dense symmetric `H⁻¹`; GPTQ needs its
    upper Cholesky factor, because the loop reads `U[j, j]` as the pivot and
    `U[j, j+1:]` as the coefficients that spread column `j`'s error forward.
    Those are conditional coefficients along a triangular system, not the
    entries of `H⁻¹`, and the two disagree by more than a rounding error: with
    the dense inverse the update is not the least-squares step at all.

    The official implementation is
    ``cholesky(H) -> cholesky_inverse -> cholesky(upper=True)`` and GPTQModel
    documents the result as "the GPT-QModel Hessian factor U with U^T U = H^-1"
    (`utils/mlx_linalg.py:inverse_cholesky_factor`). The same three steps appear
    in llm-compressor (`modifiers/gptq/helpers.py:factorize_hessian`).

    Using the dense inverse is nearly invisible at 8-bit, where the compensation
    is small next to the step, and destroys accuracy at 4-bit, where it is not.

    Damping escalates because H can be near singular: a perturbation as small as
    bf16 rounding is enough to make the damped matrix indefinite. pinv is not a
    fallback, its off-diagonals blow up and the updates diverge into garbage.
    """
    L = _damped_cholesky(H, damp, tries)
    return torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True).float()


def hessian_inverse(H: torch.Tensor, damp: float, tries: int = 5) -> torch.Tensor:
    """`H⁻¹` itself, for callers that need a square root rather than a factor.

    GPTAQ builds its correction from `L` with `H⁻¹ = L Lᵀ`, which only makes
    sense for the symmetric inverse; its column loop still needs
    `hessian_factor`. Ask for both through `hessian_pair` to factorize once.
    """
    return torch.cholesky_inverse(_damped_cholesky(H, damp, tries)).float()


def hessian_pair(H: torch.Tensor, damp: float, tries: int = 5):
    """`(U, H⁻¹)` from a single damped factorization."""
    L = _damped_cholesky(H, damp, tries)
    Hinv = torch.cholesky_inverse(L)
    return torch.linalg.cholesky(Hinv, upper=True).float(), Hinv.float()


def _damped_cholesky(H: torch.Tensor, damp: float, tries: int) -> torch.Tensor:
    # No dead-column handling here, deliberately: a column of X that is zero in
    # every sample zeroes that row of H, so the row of the triangular factor
    # above the diagonal is zero as well and the loop's `err * U[j, :]` is zero
    # whatever err is. Measured on 591 dead columns: neutralising the diagonal
    # moved 0 of 280 layers. gptqmodel zeroes those weights because its loop
    # indexes the dense inverse, where a zero row still couples.
    k = H.shape[0]
    eye = torch.eye(k, dtype=H.dtype, device=H.device)
    base = float(torch.diagonal(H).mean())
    if not math.isfinite(base):
        # NaN/Inf is a corrupt Hessian, not a dead layer: fail loudly rather
        # than let the zero check below turn it into a silent RTN fallback.
        raise RuntimeError("Hessian has non-finite entries; check the calibration bundle")
    if base <= 0.0:
        # An all-zero Hessian means the layer never saw a nonzero activation:
        # the objective is flat, any quantization is optimal. The identity
        # factor makes every loop reduce to plain rounding (RTN) instead of a
        # damped Cholesky of a zero matrix, which cannot succeed.
        return eye
    for i in range(tries):
        try:
            return torch.linalg.cholesky(H + eye * (damp * base * 10.0**i))
        except torch.linalg.LinAlgError:
            continue
    raise RuntimeError("Hessian stays indefinite after damping; recalibrate or raise damp")


class Algorithm:
    name: str = ""
    #: Set by the pipeline before `run`, for trace output only.
    layer: str = ""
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
