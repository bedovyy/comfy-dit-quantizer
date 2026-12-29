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
import threading
from contextlib import contextmanager
from typing import Any

import torch

_TF32_LOCK = threading.RLock()


@contextmanager
def no_tf32(device: torch.device | str | None):
    """Disable CUDA matmul TF32 for exact IEEE FP32 Hessian rotation and Cholesky."""
    dev = torch.device(device) if device is not None else torch.device("cpu")
    if dev.type != "cuda":
        yield
        return
    with _TF32_LOCK:
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            yield
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev


def _is_fast_fp64_gpu(device: torch.device | str | None) -> bool:
    """True on datacenter GPUs with full/half-rate FP64 (A100 SM80, H100 SM90)."""
    if device is None:
        return False
    dev = torch.device(device)
    if dev.type != "cuda" or getattr(torch.version, "hip", None) is not None:
        return False
    try:
        major, minor = torch.cuda.get_device_capability(dev)
    except Exception:
        return False
    return (major, minor) in {(8, 0), (9, 0)}


def _freivalds_ok(
    A: torch.Tensor | None,
    L: torch.Tensor,
    inv: torch.Tensor | None = None,
    *,
    base: float = 1.0,
    tol: float = 1e-3,
    v: torch.Tensor | None = None,
) -> tuple[bool, torch.Tensor | None]:
    """Cheap O(K^2) randomized residual check for FP32 Cholesky / triangular inverse.

    Verifies:
    1. Scale-invariant diagonal floor: min(|diag(L)|) >= 1e-6 * sqrt(base).
    2. If `A` is given: ||L L^T v - A v|| / ||A v|| <= tol.
    3. If `inv` is given: ||L (inv v) - v|| / ||v|| <= tol.
    Returns `(ok, v)` so callers can reuse `v` between steps 2 and 3.
    """
    k = L.shape[0]
    if k == 0:
        return True, v
    if A is not None:
        diag_abs = L.diagonal().abs()
        floor = 1e-6 * math.sqrt(max(base, 1e-30))
        if not bool(torch.isfinite(diag_abs).all()) or float(diag_abs.min().item()) < floor:
            return False, None
    if v is None:
        gen = torch.Generator(device=L.device).manual_seed(0)
        v = torch.randn((k, 4), dtype=L.dtype, device=L.device, generator=gen)
    if A is not None:
        rhs = A @ v
        lhs = L @ (L.T @ v)
        rel = float((lhs - rhs).norm().item() / max(float(rhs.norm().item()), 1e-12))
        del lhs, rhs
        if not math.isfinite(rel) or rel > tol:
            return False, None
    if inv is not None:
        inv_res = float((L @ (inv @ v) - v).norm().item() / max(float(v.norm().item()), 1e-12))
        if not math.isfinite(inv_res) or inv_res > tol:
            return False, None
    return True, v


def use_fp64_factor(weight_dtype: torch.dtype, compute_dtype: str = "auto") -> bool:
    """Whether Hessian factorization should run directly in float64."""
    return compute_dtype == "fp32" or (
        compute_dtype == "auto" and weight_dtype == torch.float32
    )


_RUNTIME_FALLBACK_COUNTS: dict[str, int] = {}
_RUNTIME_FALLBACK_SAMPLES: dict[str, list[str]] = {}
_RUNTIME_FALLBACK_QUIET: bool = False
_RUNTIME_FALLBACK_MAX_IMMEDIATE = 3


def reset_runtime_fallbacks(*, quiet: bool = False) -> None:
    """Clear per-run runtime fallback counters and set quiet flag."""
    global _RUNTIME_FALLBACK_QUIET
    _RUNTIME_FALLBACK_COUNTS.clear()
    _RUNTIME_FALLBACK_SAMPLES.clear()
    _RUNTIME_FALLBACK_QUIET = bool(quiet)


def report_runtime_fallback(
    kind: str,
    detail: str,
    *,
    layer: str = "",
    max_immediate: int = _RUNTIME_FALLBACK_MAX_IMMEDIATE,
) -> None:
    """Record a mid-run fallback and log immediately (capped per kind to avoid spam)."""
    count = _RUNTIME_FALLBACK_COUNTS.get(kind, 0) + 1
    _RUNTIME_FALLBACK_COUNTS[kind] = count
    if layer:
        samples = _RUNTIME_FALLBACK_SAMPLES.setdefault(kind, [])
        if len(samples) < 3 and layer not in samples:
            samples.append(layer)
    if _RUNTIME_FALLBACK_QUIET:
        return
    if count <= max_immediate:
        from ..progress import write

        prefix = f"{layer}: " if layer else ""
        write(f"fallback: {prefix}{detail}")
    elif count == max_immediate + 1:
        from ..progress import write

        write(f"fallback: ({kind}) suppressing further per-layer messages; summary at end")


def runtime_fallback_summary() -> str | None:
    """One-line summary of all mid-run fallbacks recorded since reset, or None."""
    if not _RUNTIME_FALLBACK_COUNTS:
        return None
    parts = []
    for kind, count in _RUNTIME_FALLBACK_COUNTS.items():
        samples = _RUNTIME_FALLBACK_SAMPLES.get(kind) or []
        ex = f" (e.g. {samples[0]})" if samples else ""
        parts.append(f"{kind}={count}{ex}")
    return "fallbacks: " + ", ".join(parts)


def actorder_perm(
    H: torch.Tensor,
    actorder: bool | str,
    group_size: int | None = None,
    *,
    descending: bool,
) -> torch.Tensor | None:
    """Compute column permutation for global (`True`) or group-preserving (`"group"`) actorder.

    In `"group"` mode with a valid *group_size* dividing `K`, columns are first
    ordered by scale-group importance (`sum(diag(H))` per group) and then by
    `diag(H)` within each group. Every contiguous `group_size`-wide slice of the
    permuted matrix belongs to one original group, so `fit_group` remains active
    and writes refitted scales directly to the original group slots via
    `perm._group_order`. Ungrouped formats (`group_size is None`) fall back to
    standard global actorder.
    """
    if not actorder:
        return None
    diag = torch.diagonal(H)
    k = diag.numel()
    if actorder == "group" and group_size is not None and group_size > 1 and k % group_size == 0:
        ng = k // group_size
        diag_g = diag.reshape(ng, group_size)
        g_order = torch.argsort(diag_g.sum(dim=1), descending=descending)
        inner = torch.argsort(diag_g[g_order], dim=1, descending=descending)
        perm = (g_order[:, None] * group_size + inner).reshape(-1)
        perm._group_order = g_order.tolist()
        perm._group_size = int(group_size)
        return perm
    return torch.argsort(diag, descending=descending)


def factor_hessian_input(
    H: torch.Tensor, weight_dtype: torch.dtype, compute_dtype: str = "auto"
) -> torch.Tensor:
    """Choose the working dtype handed to Hessian factorization (compat helper)."""
    return H.double() if use_fp64_factor(weight_dtype, compute_dtype) else H.float()


def _diag_base(H: torch.Tensor) -> float:
    base = float(H.diagonal().double().mean())
    if not math.isfinite(base):
        # NaN/Inf is a corrupt Hessian, not a dead layer: fail loudly rather
        # than let the zero check turn it into a silent RTN fallback.
        raise RuntimeError("Hessian has non-finite entries; check the calibration bundle")
    return base


def _indefinite_hessian_error(
    H: torch.Tensor, damp: float, base: float, tries: int, *, layer: str = ""
) -> RuntimeError:
    """Build a diagnostic RuntimeError when damped Cholesky fails at every damping try."""
    prefix = f"{layer}: " if layer else ""
    max_damp = damp * (10.0 ** max(0, tries - 1))
    details = f"up to {max_damp:g}*mean_diag"
    try:
        k = int(H.shape[0])
        diag = H.diagonal().double()
        d_min = float(diag.min().item()) if diag.numel() else 0.0
        d_max = float(diag.max().item()) if diag.numel() else 0.0
        max_abs = float(H.abs().max().item()) if H.numel() else 0.0
        nonfinite = int((~torch.isfinite(H)).sum().item())
        details += (
            f"; K={k}, mean_diag={base:.3e}, min_diag={d_min:.3e}, "
            f"max_diag={d_max:.3e}, max_abs={max_abs:.3e}"
        )
        if nonfinite:
            details += f", nonfinite={nonfinite}"
    except Exception:
        pass
    return RuntimeError(
        f"{prefix}Hessian stays indefinite after damping ({details}); "
        "recalibrate (try hessian_dtype: fp32) or raise damp"
    )


def _try_cholesky(
    H: torch.Tensor,
    damp: float,
    base: float,
    tries: int,
    dtype: torch.dtype,
    *,
    verify_residual: bool = False,
    layer: str = "",
) -> torch.Tensor | None:
    """In-place damped Cholesky in `dtype`, returning None if non-SPD/ill-conditioned."""
    ctx = no_tf32(H.device) if dtype == torch.float32 else no_tf32("cpu")
    with ctx:
        A = H.to(dtype=dtype, copy=True)
        diag = A.diagonal().clone()
        for i in range(tries):
            if i > 0:
                A.diagonal().copy_(diag)
            A.diagonal().add_(damp * base * (10.0**i))
            L, info = torch.linalg.cholesky_ex(A)
            if int(info) == 0 and bool(torch.isfinite(L).all()):
                if verify_residual and dtype != torch.float64:
                    ok, _ = _freivalds_ok(A, L, base=base)
                    if not ok:
                        del L
                        continue
                del A, diag
                if i > 0:
                    eff_damp = damp * (10.0**i)
                    report_runtime_fallback(
                        "damp_escalated",
                        f"Cholesky required damp escalation {damp:g} -> {eff_damp:g} ({10**i}x)",
                        layer=layer,
                    )
                return L
        del A, diag
        return None


def _try_upper_factor(
    H: torch.Tensor,
    damp: float,
    base: float,
    tries: int,
    dtype: torch.dtype,
    *,
    verify_residual: bool = False,
    layer: str = "",
) -> torch.Tensor | None:
    """Compute upper-triangular `U` with `UᵀU = (H + λI)⁻¹` via flip-Cholesky.

    Let J be row/col reversal (`flip(0, 1)`). If `L_rev L_revᵀ = J H J`, then
    `U = J L_rev⁻¹ J` is upper triangular with positive diagonal and satisfies
    `UᵀU = J (L_rev⁻¹)ᵀ L_rev⁻¹ J = J (J H J)⁻¹ J = H⁻¹`.

    Compared to the classic 3-step `cholesky -> cholesky_inverse -> cholesky`
    chain, this replaces two Cholesky factorizations + dense inverse with one
    Cholesky + one in-place `solve_triangular`, cutting peak VRAM from ~51*K²
    to ~13*K² (fp32) or ~24*K² (fp64) while producing the mathematically
    identical factor.
    """
    k = H.shape[0]
    ctx = no_tf32(H.device) if dtype == torch.float32 else no_tf32("cpu")
    with ctx:
        A = H.flip(0, 1).to(dtype=dtype, copy=True)
        diag = A.diagonal().clone()
        L = None
        v_probe = None
        used_try = 0
        for i in range(tries):
            if i > 0:
                A.diagonal().copy_(diag)
            A.diagonal().add_(damp * base * (10.0**i))
            L_try, info = torch.linalg.cholesky_ex(A)
            if int(info) == 0 and bool(torch.isfinite(L_try).all()):
                if verify_residual and dtype != torch.float64:
                    ok, v_probe = _freivalds_ok(A, L_try, base=base)
                    if not ok:
                        del L_try
                        continue
                L = L_try
                used_try = i
                break
        del A, diag
        if L is None:
            return None
        B = torch.eye(k, dtype=dtype, device=H.device)
        torch.linalg.solve_triangular(L, B, upper=False, out=B)
        if verify_residual and dtype != torch.float64:
            ok, _ = _freivalds_ok(None, L, B, base=base, v=v_probe)
            del v_probe
            if not ok:
                del L, B
                return None
        del L
        U = B.flip(0, 1)
        del B
        if not bool(torch.isfinite(U).all()):
            return None
        if used_try > 0:
            eff_damp = damp * (10.0**used_try)
            report_runtime_fallback(
                "damp_escalated",
                f"Cholesky required damp escalation {damp:g} -> {eff_damp:g} ({10**used_try}x)",
                layer=layer,
            )
        return U


def _upper_inverse_factor(
    H: torch.Tensor, damp: float, tries: int = 5, *, force_fp64: bool = False, layer: str = ""
) -> torch.Tensor:
    """Upper-triangular `U` with `UᵀU = H⁻¹` in working precision (fp32 or fp64)."""
    k = H.shape[0]
    base = _diag_base(H)
    if base <= 0.0:
        report_runtime_fallback(
            "zero_hessian",
            "zero Hessian diagonal -> fallback: identity factor (RTN equivalent)",
            layer=layer,
        )
        return torch.eye(k, dtype=torch.float64 if force_fp64 else H.dtype, device=H.device)
    tried_fp32 = False
    if not force_fp64 and H.dtype != torch.float64 and not _is_fast_fp64_gpu(H.device):
        # Try fp32 at the base damping only with Freivalds O(K^2) verification:
        # if fp32 loses SPD or accuracy on an ill-conditioned layer, fall back
        # to fp64 at the same base damping instead of raising damping 10x prematurely.
        tried_fp32 = True
        U = _try_upper_factor(H, damp, base, 1, torch.float32, verify_residual=True, layer=layer)
        if U is not None:
            return U
    if tried_fp32:
        report_runtime_fallback(
            "cholesky_fp64",
            "FP32 Cholesky ill-conditioned -> fallback: FP64 factorization",
            layer=layer,
        )
    U = _try_upper_factor(H, damp, base, tries, torch.float64, layer=layer)
    if U is None:
        raise _indefinite_hessian_error(H, damp, base, tries, layer=layer)
    return U


def hessian_factor(
    H: torch.Tensor, damp: float, tries: int = 5, *, force_fp64: bool = False, layer: str = ""
) -> torch.Tensor:
    """The object GPTQ's column loop indexes: `U` upper triangular, `UᵀU = H⁻¹`.

    The reference chain is three steps (`cholesky(H) -> cholesky_inverse ->
    cholesky(upper=True)`), and stopping at the second one is not a detail:
    `cholesky_inverse` returns the dense symmetric `H⁻¹`, whereas GPTQ needs
    its upper Cholesky factor `U` (`U[j, j]` as pivot, `U[j, j+1:]` as forward
    conditional coefficients). We compute the mathematically identical `U` via
    flip-Cholesky + in-place `solve_triangular`, avoiding the dense inverse and
    cutting both runtime and peak VRAM.

    When `H` is float64 or `force_fp64=True`, factorization runs directly in
    float64 (without pre-allocating a separate float64 copy of `H`); otherwise
    it tries float32 at base damping first and falls back to float64 with
    damping escalation on failure.

    Damping escalates because H can be near singular: a perturbation as small as
    bf16 rounding is enough to make the damped matrix indefinite. pinv is not a
    fallback, its off-diagonals blow up and the updates diverge into garbage.
    """
    return _upper_inverse_factor(H, damp, tries, force_fp64=force_fp64, layer=layer).float()


def hessian_inverse(
    H: torch.Tensor, damp: float, tries: int = 5, *, force_fp64: bool = False, layer: str = ""
) -> torch.Tensor:
    """`H⁻¹` itself, for callers that need the symmetric inverse rather than `U`.

    Derived as `UᵀU` from the same single factorization as `hessian_factor` so
    `hessian_pair` agrees with both helpers bit-for-bit.
    """
    U = _upper_inverse_factor(H, damp, tries, force_fp64=force_fp64, layer=layer)
    return (U.T @ U).float()


def hessian_pair(
    H: torch.Tensor, damp: float, tries: int = 5, *, force_fp64: bool = False, layer: str = ""
):
    """`(U, H⁻¹)` from a single damped factorization."""
    U = _upper_inverse_factor(H, damp, tries, force_fp64=force_fp64, layer=layer)
    return U.float(), (U.T @ U).float()


def _damped_cholesky(
    H: torch.Tensor, damp: float, tries: int, *, force_fp64: bool = False, layer: str = ""
) -> torch.Tensor:
    # No dead-column handling here, deliberately: a column of X that is zero in
    # every sample zeroes that row of H, so the row of the triangular factor
    # above the diagonal is zero as well and the loop's `err * U[j, :]` is zero
    # whatever err is. Measured on 591 dead columns: neutralising the diagonal
    # moved 0 of 280 layers. gptqmodel zeroes those weights because its loop
    # indexes the dense inverse, where a zero row still couples.
    k = H.shape[0]
    base = _diag_base(H)
    if base <= 0.0:
        # An all-zero Hessian means the layer never saw a nonzero activation:
        # the objective is flat, any quantization is optimal. The identity
        # factor makes every loop reduce to plain rounding (RTN) instead of a
        # damped Cholesky of a zero matrix, which cannot succeed.
        report_runtime_fallback(
            "zero_hessian",
            "zero Hessian diagonal -> fallback: identity factor (RTN equivalent)",
            layer=layer,
        )
        return torch.eye(k, dtype=torch.float64 if force_fp64 else H.dtype, device=H.device)
    tried_fp32 = False
    if not force_fp64 and H.dtype != torch.float64 and not _is_fast_fp64_gpu(H.device):
        tried_fp32 = True
        L = _try_cholesky(H, damp, base, 1, torch.float32, verify_residual=True, layer=layer)
        if L is not None:
            return L
    if tried_fp32:
        report_runtime_fallback(
            "cholesky_fp64",
            "FP32 Cholesky ill-conditioned -> fallback: FP64 factorization",
            layer=layer,
        )
    L = _try_cholesky(H, damp, base, tries, torch.float64, layer=layer)
    if L is None:
        raise _indefinite_hessian_error(H, damp, base, tries, layer=layer)
    return L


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
