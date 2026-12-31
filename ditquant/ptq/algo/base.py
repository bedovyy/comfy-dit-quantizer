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
from dataclasses import dataclass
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


def _check_diag_base(base: float, *, layer: str = "") -> bool:
    """Validate `base = mean(diag(H))`; return True iff `base == 0.0` (dead layer).

    A true Gram matrix `H = X^T X` is PSD, so `mean(diag(H))` can never be
    negative or non-finite unless the Hessian is corrupted or overflowed.
    Silently treating `base < 0` as a dead layer would mask corrupt bundles.
    """
    prefix = f"{layer}: " if layer else ""
    if not math.isfinite(base):
        raise RuntimeError(
            f"{prefix}Hessian diagonal is non-finite (mean_diag={base}); "
            "recalibrate (try hessian_dtype: fp32)"
        )
    if base < 0.0:
        raise RuntimeError(
            f"{prefix}Hessian diagonal mean is negative (mean_diag={base:.3e}); "
            "Hessian appears corrupted — recalibrate"
        )
    return base == 0.0


def _upper_inverse_factor(
    H: torch.Tensor, damp: float, tries: int = 5, *, force_fp64: bool = False, layer: str = ""
) -> torch.Tensor:
    """Upper-triangular `U` with `UᵀU = H⁻¹` in working precision (fp32 or fp64)."""
    k = H.shape[0]
    base = _diag_base(H)
    if _check_diag_base(base, layer=layer):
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
    if _check_diag_base(base, layer=layer):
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


@dataclass
class DiagFactor:
    """Zero-Cholesky diagonal factor for `DiagHessian` (unrotated formats).

    Because all off-diagonal entries of `H = diag(d)` are identically zero,
    exact LDLQ (`Lu = I`, `diag = sqrt(d_eff)`) and GPTQ (`U = diag(1/sqrt(d_eff))`)
    have zero column-to-column feedback; every column/group quantizes in a
    single vectorized pass with `d_eff`-weighted scales.
    """

    d_eff: torch.Tensor
    _ldlq_diag: torch.Tensor | None = None

    def diagonal(self) -> torch.Tensor:
        return self.d_eff.clamp_min(1e-16).rsqrt()

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> DiagFactor:
        d = self.d_eff.to(device=device, dtype=torch.float32)
        ld = (
            None
            if self._ldlq_diag is None
            else self._ldlq_diag.to(device=device, dtype=torch.float32)
        )
        return DiagFactor(d, _ldlq_diag=ld)


def make_diag_factor(
    H_diag,
    damp: float,
    *,
    for_ldlq: bool,
    layer: str = "",
) -> DiagFactor:
    """Build a zero-Cholesky `DiagFactor` matching damped `diag(d)` identically."""
    d = H_diag.diagonal().float()
    base = float(d.mean().item()) if d.numel() > 0 else 0.0
    if base <= 0.0:
        report_runtime_fallback(
            "zero_hessian",
            "zero Hessian diagonal -> fallback: identity factor (RTN equivalent)",
            layer=layer,
        )
        d_eff = torch.ones_like(d)
    else:
        d_eff = d.clamp_min(0.0) + float(damp) * base
    ld = d_eff.clamp_min(0.0).sqrt() if for_ldlq else None
    return DiagFactor(d_eff=d_eff, _ldlq_diag=ld)


def run_diag_factor(
    W: torch.Tensor,
    factor: DiagFactor,
    qtype,
    grid,
) -> torch.Tensor:
    """Exact zero-feedback quantization pass for `DiagFactor` (no column loop)."""
    d_eff = factor.d_eff.to(device=W.device, dtype=torch.float32).clamp_min(1e-12)
    otfg = (
        qtype.on_the_fly_group_size(grid)
        if hasattr(qtype, "on_the_fly_group_size")
        else None
    )
    if otfg is not None and otfg > 0:
        if isinstance(grid, dict) and grid.get("_diag_fitted"):
            pass  # Already swept once under `d_eff` in `freeze()`.
        elif hasattr(qtype, "fit_all_diag"):
            qtype.fit_all_diag(W, grid, d_eff)
        elif W.shape[1] % otfg == 0:
            n_groups = W.shape[1] // otfg
            for g in range(n_groups):
                s0 = g * otfg
                qtype.fit_group(W[:, s0 : s0 + otfg], grid, g, col_weight=d_eff[s0 : s0 + otfg])
    return qtype.quantize_all(W, grid)


def factor_block_slices(
    factor: torch.Tensor | BlockDiagFactor, k: int
) -> list[tuple[int, int, torch.Tensor]]:
    """Uniform `(start, end, factor_block)` slices for both dense `[K, K]` and `BlockDiagFactor`."""
    if isinstance(factor, BlockDiagFactor):
        B = factor.block_size
        slices: list[tuple[int, int, torch.Tensor]] = [
            (bi * B, (bi + 1) * B, factor.blocks[bi]) for bi in range(factor.n_full)
        ]
        if factor.tail is not None:
            slices.append((factor.n_full * B, k, factor.tail))
        return slices
    return [(0, k, factor)]


def resolve_otfg(
    qtype,
    grid: Any,
    k: int,
    index: torch.Tensor | list[int] | None,
    group_order: list[int] | None,
    factor: torch.Tensor | BlockDiagFactor,
    *,
    layer: str = "",
) -> int | None:
    """Validate on-the-fly `fit_group` width across dense and block-diagonal factors."""
    otfg = (
        qtype.on_the_fly_group_size(grid)
        if ((index is None or group_order is not None) and hasattr(qtype, "on_the_fly_group_size"))
        else None
    )
    if otfg is None:
        return None
    if isinstance(factor, BlockDiagFactor):
        B = factor.block_size
        bad = (
            otfg <= 0
            or k % otfg != 0
            or B % otfg != 0
            or (factor.tail is not None and factor.tail.shape[0] % otfg != 0)
        )
        if bad:
            report_runtime_fallback(
                "fit_group_shape",
                f"in_features={k} / hessian_block={B} not divisible by fit_group={otfg} -> fallback: on-the-fly fit_group off",
                layer=layer,
            )
            return None
    elif otfg <= 0 or k % otfg != 0:
        report_runtime_fallback(
            "fit_group_shape",
            f"in_features={k} not divisible by fit_group={otfg} -> fallback: on-the-fly fit_group off",
            layer=layer,
        )
        return None
    if group_order is not None and len(group_order) * otfg != k:
        report_runtime_fallback(
            "fit_group_shape",
            f"group_order size {len(group_order)}*{otfg} != {k} -> fallback: on-the-fly fit_group off",
            layer=layer,
        )
        return None
    return otfg


def prepare_triton_desc(
    qtype,
    grid: Any,
    n_rows: int,
    device: torch.device,
    width: int,
    *,
    is_otfg: bool = False,
    layer: str = "",
) -> dict | None:
    """Prepare mutable `grid` tensors (when `is_otfg`) and fused Triton PTQ descriptor."""
    from ..kernels.ptq_block import prepare_triton_format

    if is_otfg and isinstance(grid, dict):
        for key in ("s_rel", "_total", "_inv"):
            if key in grid and torch.is_tensor(grid[key]):
                grid[key] = grid[key].to(device=device, dtype=torch.float32).contiguous()
    desc = prepare_triton_format(qtype, grid, n_rows, device) if width <= 128 else None
    if desc is None and device.type == "cuda":
        kind = "group_size" if is_otfg else "block"
        reason = f"{kind}={width} > 128" if width > 128 else "Triton unavailable/unsupported"
        report_runtime_fallback(
            "triton_ptq",
            f"Triton PTQ kernel skipped ({reason}) -> fallback: PyTorch column loop",
            layer=layer,
            max_immediate=1,
        )
    return desc


def sync_triton_grid(desc: dict, grid: Any) -> None:
    """Refresh mutable Triton descriptor pointers after `qtype.fit_group` updates `grid`."""
    if not isinstance(grid, dict):
        return
    if desc.get("kind") == "w4a8" and "s_rel" in grid:
        desc["s_rel"] = grid["s_rel"]
    elif desc.get("qtype") == 1 and "_total" in grid and "_inv" in grid:
        desc["s1"] = grid["_total"]
        desc["s2"] = grid["_inv"]


def index_list(index: torch.Tensor | list[int] | None, k: int) -> list[int]:
    """Host `list[int]` column map (avoids per-column GPU->CPU syncs in PyTorch fallbacks)."""
    if index is None:
        return list(range(k))
    return index.tolist() if torch.is_tensor(index) else list(index)


def prepare_actorder(
    H,
    actorder: bool | str,
    actorder_group: int | None,
    *,
    descending: bool,
    layer: str = "",
):
    """Apply `actorder` uniformly to `BlockDiagHessian` or dense `[K, K]` `H`. Returns `(H_perm, perm)`."""
    from ..block_diag import BlockDiagHessian

    k = H.shape[0]
    if isinstance(H, BlockDiagHessian):
        if (
            actorder == "group"
            and actorder_group is not None
            and actorder_group > 1
            and (H.block_size % actorder_group != 0 or H.rem % actorder_group != 0)
        ):
            report_runtime_fallback(
                "actorder_group_shape",
                f"in_features={k} / hessian_block={H.block_size} not divisible by group={actorder_group} -> fallback: within-block actorder (fit_group off)",
                layer=layer,
            )
        return actorder_perm_block_diag(H, actorder, actorder_group, descending=descending)
    perm = actorder_perm(H, actorder, actorder_group, descending=descending)
    if (
        actorder == "group"
        and actorder_group is not None
        and actorder_group > 1
        and k % actorder_group != 0
    ):
        report_runtime_fallback(
            "actorder_group_shape",
            f"in_features={k} not divisible by group={actorder_group} -> fallback: global actorder (fit_group off)",
            layer=layer,
        )
    if perm is not None:
        H = H[perm][:, perm]
    return H, perm


def run_with_perm(W: torch.Tensor, perm: torch.Tensor | None, loop_fn) -> torch.Tensor:
    """Permute columns of `W` by `perm`, invoke `loop_fn(W_in, idx, group_order)`, and unpermute."""
    if perm is None:
        return loop_fn(W, None, None)
    g_order = getattr(perm, "_group_order", None)
    idx = perm.to(W.device)
    permuted = loop_fn(W[:, idx].clone(), idx, g_order)
    out = torch.empty_like(permuted)
    out[:, idx] = permuted
    return out


@dataclass
class BlockDiagFactor:
    """Compact block-diagonal triangular factor (`Lu` for LDLQ or `U` for GPTQ)."""

    blocks: torch.Tensor
    tail: torch.Tensor | None
    block_size: int
    k: int
    _ldlq_diag: torch.Tensor | None = None

    @property
    def n_full(self) -> int:
        return int(self.blocks.shape[0])

    def diagonal(self) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        if self.n_full > 0:
            parts.append(self.blocks.diagonal(dim1=-2, dim2=-1).reshape(-1))
        if self.tail is not None:
            parts.append(self.tail.diagonal())
        if not parts:
            return torch.empty((0,), dtype=self.blocks.dtype, device=self.blocks.device)
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> BlockDiagFactor:
        b = self.blocks.to(device=device, dtype=dtype)
        t = None if self.tail is None else self.tail.to(device=device, dtype=dtype)
        d = (
            None
            if self._ldlq_diag is None
            else self._ldlq_diag.to(device=device, dtype=torch.float32)
        )
        return BlockDiagFactor(b, t, self.block_size, self.k, _ldlq_diag=d)


def actorder_perm_block_diag(
    H_bd,
    actorder: bool | str,
    group_size: int | None = None,
    *,
    descending: bool,
):
    """Within-block column permutation for a `BlockDiagHessian`.

    Because cross-block entries of `H_bd` are identically zero, columns in
    different blocks never couple in Cholesky/LDLQ/GPTQ; sorting within each
    block is mathematically equivalent to global `actorder` while keeping
    `H_bd` compactly block-diagonal.

    Returns `(H_permuted, global_perm)` (or `(H_bd, None)` when `not actorder`).
    """
    if not actorder:
        return H_bd, None
    from ..block_diag import BlockDiagHessian

    B = H_bd.block_size
    n_full = H_bd.n_full
    rem = H_bd.rem
    dev = H_bd.device
    use_group = (
        actorder == "group"
        and group_size is not None
        and group_size > 1
        and B % group_size == 0
        and rem % group_size == 0
    )

    perm_parts: list[torch.Tensor] = []
    group_order_parts: list[int] = []
    if n_full > 0:
        diag_b = H_bd.blocks.diagonal(dim1=-2, dim2=-1)  # [n_full, B]
        if use_group:
            g = int(group_size)
            mg = B // g
            dg = diag_b.reshape(n_full, mg, g)
            g_loc = torch.argsort(dg.sum(dim=2), dim=1, descending=descending)  # [n_full, mg]
            dg_ord = dg.gather(1, g_loc[:, :, None].expand(-1, -1, g))
            inner = torch.argsort(dg_ord, dim=2, descending=descending)
            local_p = (g_loc[:, :, None] * g + inner).reshape(n_full, B)
            blk_g_off = torch.arange(n_full, device=dev, dtype=torch.int64)[:, None] * mg
            group_order_parts.extend((g_loc + blk_g_off).reshape(-1).tolist())
        else:
            local_p = torch.argsort(diag_b, dim=1, descending=descending)
        row_idx = local_p[:, :, None].expand(-1, -1, B)
        col_idx = local_p[:, None, :].expand(-1, B, -1)
        blocks_p = H_bd.blocks.gather(1, row_idx).gather(2, col_idx)
        blk_off = torch.arange(n_full, device=dev, dtype=torch.int64)[:, None] * B
        perm_parts.append((local_p + blk_off).reshape(-1))
    else:
        blocks_p = H_bd.blocks

    tail_p = None
    if H_bd.tail is not None:
        diag_t = H_bd.tail.diagonal()
        if use_group:
            g = int(group_size)
            mt = rem // g
            dt = diag_t.reshape(mt, g)
            g_loc_t = torch.argsort(dt.sum(dim=1), descending=descending)
            inner_t = torch.argsort(dt[g_loc_t], dim=1, descending=descending)
            loc_t = (g_loc_t[:, None] * g + inner_t).reshape(-1)
            base_g = n_full * (B // g)
            group_order_parts.extend((g_loc_t + base_g).tolist())
        else:
            loc_t = torch.argsort(diag_t, descending=descending)
        tail_p = H_bd.tail[loc_t][:, loc_t]
        perm_parts.append(loc_t + n_full * B)

    global_perm = perm_parts[0] if len(perm_parts) == 1 else torch.cat(perm_parts, dim=0)
    if use_group:
        global_perm._group_order = group_order_parts
        global_perm._group_size = int(group_size)
    return BlockDiagHessian(blocks_p, tail_p, B, H_bd.k), global_perm


def _batched_freivalds_ok(
    A: torch.Tensor | None,
    L: torch.Tensor,
    B_inv: torch.Tensor | None = None,
    *,
    base: float,
    v: torch.Tensor | None = None,
    tol: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-block Freivalds residual check for batched `[M, B, B]` factors. Returns `(ok[M], v)`."""
    m, b, _ = L.shape
    if v is None:
        gen = torch.Generator(device=L.device).manual_seed(0)
        v = torch.randn((m, b, 2), dtype=L.dtype, device=L.device, generator=gen)
    if B_inv is None:
        assert A is not None
        lhs = torch.bmm(L, torch.bmm(L.transpose(-1, -2), v))
        rhs = torch.bmm(A, v)
        num = (lhs - rhs).float().norm(dim=(1, 2))
        den = rhs.float().norm(dim=(1, 2)).clamp_min(base * math.sqrt(b))
    else:
        lhs = torch.bmm(L, torch.bmm(B_inv, v))
        num = (lhs - v).float().norm(dim=(1, 2))
        den = v.float().norm(dim=(1, 2)).clamp_min(1.0)
    ok = torch.isfinite(num) & (num <= tol * den)
    return ok, v


def _damped_cholesky_block_diag(
    H_bd,
    damp: float,
    tries: int = 5,
    *,
    force_fp64: bool = False,
    layer: str = "",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Batched damped Cholesky for a `BlockDiagHessian` with global `base = mean(diag(H))`."""
    B = H_bd.block_size
    n_full = H_bd.n_full
    dev = H_bd.device
    base = _diag_base(H_bd)
    out_dt = torch.float64 if force_fp64 else H_bd.dtype
    if _check_diag_base(base, layer=layer):
        report_runtime_fallback(
            "zero_hessian",
            "zero Hessian diagonal -> fallback: identity factor (RTN equivalent)",
            layer=layer,
        )
        eye_b = torch.eye(B, dtype=out_dt, device=dev).unsqueeze(0).expand(n_full, B, B).clone()
        eye_t = (
            torch.eye(H_bd.rem, dtype=out_dt, device=dev) if H_bd.tail is not None else None
        )
        return eye_b, eye_t

    L_blocks: torch.Tensor
    if n_full == 0:
        L_blocks = torch.empty((0, B, B), dtype=out_dt, device=dev)
    else:
        use_fp32_first = (
            not force_fp64
            and H_bd.dtype != torch.float64
            and not _is_fast_fp64_gpu(dev)
        )
        failed_idx: list[int] = list(range(n_full))
        L_blocks = torch.empty((n_full, B, B), dtype=torch.float32, device=dev)
        if use_fp32_first:
            with no_tf32(dev):
                A32 = H_bd.blocks.to(dtype=torch.float32, copy=True)
                A32.diagonal(dim1=-2, dim2=-1).add_(damp * base)
                L32, info = torch.linalg.cholesky_ex(A32)
                ok = (info == 0) & torch.isfinite(L32).all(dim=(1, 2))
                if bool(ok.any()):
                    ok_f, _ = _batched_freivalds_ok(A32, L32, base=base)
                    ok = ok & ok_f
                del A32
                if bool(ok.all()):
                    L_blocks = L32
                    failed_idx = []
                else:
                    L_blocks = L32
                    failed_idx = torch.nonzero(~ok, as_tuple=False).reshape(-1).tolist()
                    report_runtime_fallback(
                        "cholesky_fp64",
                        f"FP32 block Cholesky ill-conditioned ({len(failed_idx)}/{n_full} blocks) -> fallback: FP64 factorization",
                        layer=layer,
                    )
        if failed_idx:
            # Factor remaining (or all, when force_fp64) blocks in batched FP64 at base damp first.
            sub = H_bd.blocks if len(failed_idx) == n_full else H_bd.blocks[failed_idx]
            A64 = sub.to(dtype=torch.float64, copy=True)
            A64.diagonal(dim1=-2, dim2=-1).add_(damp * base)
            L64, info64 = torch.linalg.cholesky_ex(A64)
            ok64 = (info64 == 0) & torch.isfinite(L64).all(dim=(1, 2))
            del A64
            if len(failed_idx) == n_full and bool(ok64.all()):
                L_blocks = L64 if force_fp64 else L64.float()
            else:
                if force_fp64:
                    L_blocks = L64
                else:
                    for pos, b_idx in enumerate(failed_idx):
                        if bool(ok64[pos]):
                            L_blocks[b_idx] = L64[pos].float()
                still_bad = [
                    failed_idx[pos] for pos in range(len(failed_idx)) if not bool(ok64[pos])
                ]
                del L64
                for b_idx in still_bad:
                    Lb = _try_cholesky(
                        H_bd.blocks[b_idx], damp, base, tries, torch.float64, layer=layer
                    )
                    if Lb is None:
                        raise _indefinite_hessian_error(
                            H_bd.blocks[b_idx], damp, base, tries, layer=layer
                        )
                    L_blocks[b_idx] = Lb if force_fp64 else Lb.float()

    L_tail: torch.Tensor | None = None
    if H_bd.tail is not None:
        L_tail = _try_cholesky(
            H_bd.tail,
            damp,
            base,
            1 if (not force_fp64 and not _is_fast_fp64_gpu(dev)) else tries,
            torch.float32 if (not force_fp64 and not _is_fast_fp64_gpu(dev)) else torch.float64,
            verify_residual=not force_fp64,
            layer=layer,
        )
        if L_tail is None:
            L_tail = _try_cholesky(H_bd.tail, damp, base, tries, torch.float64, layer=layer)
            if L_tail is None:
                raise _indefinite_hessian_error(H_bd.tail, damp, base, tries, layer=layer)
        if not force_fp64:
            L_tail = L_tail.float()
    return L_blocks, L_tail


def hessian_factor_block_diag(
    H_bd,
    damp: float,
    tries: int = 5,
    *,
    force_fp64: bool = False,
    layer: str = "",
) -> BlockDiagFactor:
    """Batched upper-triangular inverse factor `U` (`U^T U = (H + λI)^-1`) for `BlockDiagHessian`."""
    B = H_bd.block_size
    n_full = H_bd.n_full
    dev = H_bd.device
    base = _diag_base(H_bd)
    if _check_diag_base(base, layer=layer):
        report_runtime_fallback(
            "zero_hessian",
            "zero Hessian diagonal -> fallback: identity factor (RTN equivalent)",
            layer=layer,
        )
        eye_b = torch.eye(B, dtype=torch.float32, device=dev).unsqueeze(0).expand(n_full, B, B).clone()
        eye_t = (
            torch.eye(H_bd.rem, dtype=torch.float32, device=dev) if H_bd.tail is not None else None
        )
        return BlockDiagFactor(eye_b, eye_t, B, H_bd.k)

    U_blocks: torch.Tensor
    if n_full == 0:
        U_blocks = torch.empty((0, B, B), dtype=torch.float32, device=dev)
    else:
        use_fp32_first = (
            not force_fp64
            and H_bd.dtype != torch.float64
            and not _is_fast_fp64_gpu(dev)
        )
        failed_idx: list[int] = list(range(n_full))
        U_blocks = torch.empty((n_full, B, B), dtype=torch.float32, device=dev)
        if use_fp32_first:
            with no_tf32(dev):
                A32 = H_bd.blocks.flip(-2, -1).to(dtype=torch.float32, copy=True)
                A32.diagonal(dim1=-2, dim2=-1).add_(damp * base)
                L32, info = torch.linalg.cholesky_ex(A32)
                ok = (info == 0) & torch.isfinite(L32).all(dim=(1, 2))
                v_probe = None
                if bool(ok.any()):
                    ok_f, v_probe = _batched_freivalds_ok(A32, L32, base=base)
                    ok = ok & ok_f
                del A32
                if bool(ok.any()):
                    # Replace non-SPD L slices with identity so batched solve_triangular doesn't NaN out good slices.
                    all_ok = bool(ok.all())
                    L_safe = L32 if all_ok else L32.clone()
                    if not all_ok:
                        L_safe[~ok] = torch.eye(B, dtype=torch.float32, device=dev)
                    B_eye = torch.eye(B, dtype=torch.float32, device=dev).unsqueeze(0).expand(n_full, B, B).clone()
                    torch.linalg.solve_triangular(L_safe, B_eye, upper=False, out=B_eye)
                    ok_inv, _ = _batched_freivalds_ok(None, L_safe, B_eye, base=base, v=v_probe)
                    ok = ok & ok_inv & torch.isfinite(B_eye).all(dim=(1, 2))
                    U32 = B_eye.flip(-2, -1)
                    del L_safe, B_eye
                    U_blocks = U32
                    failed_idx = [] if bool(ok.all()) else torch.nonzero(~ok, as_tuple=False).reshape(-1).tolist()
                else:
                    failed_idx = list(range(n_full))
                del L32
                if failed_idx:
                    report_runtime_fallback(
                        "cholesky_fp64",
                        f"FP32 block Cholesky ill-conditioned ({len(failed_idx)}/{n_full} blocks) -> fallback: FP64 factorization",
                        layer=layer,
                    )
        if failed_idx:
            sub = H_bd.blocks if len(failed_idx) == n_full else H_bd.blocks[failed_idx]
            A64 = sub.flip(-2, -1).to(dtype=torch.float64, copy=True)
            A64.diagonal(dim1=-2, dim2=-1).add_(damp * base)
            L64, info64 = torch.linalg.cholesky_ex(A64)
            ok64 = (info64 == 0) & torch.isfinite(L64).all(dim=(1, 2))
            del A64
            if bool(ok64.any()):
                L_safe = L64.clone()
                if not bool(ok64.all()):
                    L_safe[~ok64] = torch.eye(B, dtype=torch.float64, device=dev)
                B_eye = torch.eye(B, dtype=torch.float64, device=dev).unsqueeze(0).expand(len(failed_idx), B, B).clone()
                torch.linalg.solve_triangular(L_safe, B_eye, upper=False, out=B_eye)
                U64 = B_eye.flip(-2, -1)
                ok64 = ok64 & torch.isfinite(U64).all(dim=(1, 2))
                del L_safe, B_eye
            else:
                U64 = None
            del L64
            if U64 is not None and len(failed_idx) == n_full and bool(ok64.all()):
                U_blocks = U64.float()
            else:
                if U64 is not None:
                    for pos, b_idx in enumerate(failed_idx):
                        if bool(ok64[pos]):
                            U_blocks[b_idx] = U64[pos].float()
                still_bad = [
                    failed_idx[pos] for pos in range(len(failed_idx)) if not bool(ok64[pos])
                ]
                del U64
                for b_idx in still_bad:
                    Ub = _try_upper_factor(
                        H_bd.blocks[b_idx], damp, base, tries, torch.float64, layer=layer
                    )
                    if Ub is None:
                        raise _indefinite_hessian_error(
                            H_bd.blocks[b_idx], damp, base, tries, layer=layer
                        )
                    U_blocks[b_idx] = Ub.float()

    U_tail: torch.Tensor | None = None
    if H_bd.tail is not None:
        U_tail = _try_upper_factor(
            H_bd.tail,
            damp,
            base,
            1 if (not force_fp64 and not _is_fast_fp64_gpu(dev)) else tries,
            torch.float32 if (not force_fp64 and not _is_fast_fp64_gpu(dev)) else torch.float64,
            verify_residual=not force_fp64,
            layer=layer,
        )
        if U_tail is None:
            U_tail = _try_upper_factor(H_bd.tail, damp, base, tries, torch.float64, layer=layer)
            if U_tail is None:
                raise _indefinite_hessian_error(H_bd.tail, damp, base, tries, layer=layer)
        U_tail = U_tail.float()
    return BlockDiagFactor(U_blocks, U_tail, B, H_bd.k)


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
