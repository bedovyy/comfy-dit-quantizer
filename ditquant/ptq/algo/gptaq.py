"""GPTAQ (arXiv 2504.02692) via exact Target-Shifted Asymmetric PTQ.

GPTQ fits `‖ŴX̃ − WX̃‖` — comparing the quantized layer to itself on the
perturbed input. GPTAQ fits `‖ŴX̃ − WX‖` instead: same quantized-side input `X̃`,
but the target is the full-precision output `WX`.

Writing `H = X̃X̃ᵀ` and `C = ΔXXᵀ = (X − X̃)ᵀX̃`, completing the square gives:

    ‖ŴX̃ − WX‖² = tr((Ŵ − W*) H (Ŵ − W*)ᵀ) + const,   W* = W + α · W C H⁻¹

Because `UᵀU = H⁻¹` is already factored once for GPTQ, shifting `W → W*` runs
with zero extra Cholesky factorization and zero `[K, K]` correction matrix `P`:
- For `N < K` (e.g. MLP down-proj), `((W @ C) @ Uᵀ) @ U` avoids allocating any
  `[K, K]` shift buffer (`-256 MiB` at `K=8192`) and runs 2-4x faster.
- For `N >= K`, `W @ ((C @ Uᵀ) @ U)` keeps the inner product on the smaller dim.
- Per-row L2 norm capping (`max_rel_shift=0.35` when `trust=True`) prevents
  over-shifting on badly conditioned rows without crushing well-conditioned rows.
- Works seamlessly with `actorder=True` (since orthogonal column permutations
  commute with `W C H⁻¹`) and with on-the-fly group-scale formats (`w4a8`).

Compared to the paper's `P = α · triu(C L, diag=1) Lᵀ` loop, shifting `W → W*`
includes column 0 and diagonal terms too — solving the exact unconstrained
minimizer of the paper's own objective `‖ŴX̃ − WX‖²` — and keeps the objective
guard (`fixed_obj < plain_obj`) so poorly conditioned layers safely fall back.
"""
from __future__ import annotations

import math
import os

import torch

from .base import (
    Algorithm,
    hessian_factor,
    no_tf32,
    prepare_actorder,
    report_runtime_fallback,
    use_fp64_factor,
)
from .gptq import _loop as _gptq_loop

# Per-build counters for the two decisions that sit between alpha and the
# output: the objective guard (accept fixed vs plain) and the trust-region cap.
STATS = {"skipped": 0, "accepted": 0, "rejected": 0, "capped": 0, "candidates": 0}
DEFAULT_MAX_REL_SHIFT = 0.35


def reset_stats() -> None:
    for k in STATS:
        STATS[k] = 0


def stats_line() -> str | None:
    tried = STATS["accepted"] + STATS["rejected"]
    if not tried and not STATS["skipped"]:
        return None
    total = tried + STATS["skipped"]
    acc = 100.0 * STATS["accepted"] / tried if tried else 0.0
    cap = 100.0 * STATS["capped"] / STATS["candidates"] if STATS["candidates"] else 0.0
    return (
        f"gptaq guard: layers={total} accepted={STATS['accepted']} "
        f"rejected={STATS['rejected']} ({acc:.0f}% accepted), "
        f"skipped={STATS['skipped']} (no delta), "
        f"trust_capped={STATS['capped']}/{STATS['candidates']} ({cap:.0f}%)"
    )


def asymmetric_target_shift(
    w: torch.Tensor,
    U: torch.Tensor,
    dXXT: torch.Tensor,
    *,
    alpha: float = 1.0,
    max_rel_shift: float | None = DEFAULT_MAX_REL_SHIFT,
    grid_step: float | None = None,
    grid_step_mult: float = 0.5,
    double: bool = False,
    layer: str = "",
) -> tuple[torch.Tensor, bool]:
    """Compute `W* = W + alpha * W @ dXXT @ (UᵀU)` with optional per-row L2 cap.

    Reuses GPTQ's factored `U` (`UᵀU = H⁻¹`) directly: zero second Cholesky and
    zero `[K, K]` shift matrix when `N < K`. When `grid_step` is provided, each
    row's RMS shift is also bounded by `grid_step_mult * grid_step` so high-bit
    formats (`int8`, `w6a8`) stay near the quantization grid without overfitting
    small calibration sets. Returns `(W_star_fp32, any_capped)`.
    """
    wf = w.detach().float()
    if alpha == 0.0 or not bool(dXXT.abs().any()):
        return wf.clone(), False

    n, k = wf.shape
    solve_dtype = torch.float64 if double else torch.float32
    ctx = no_tf32(wf.device) if solve_dtype == torch.float32 else no_tf32("cpu")
    with ctx:
        U_d = U.to(device=wf.device, dtype=solve_dtype)
        C_d = dXXT.to(device=wf.device, dtype=solve_dtype)
        W_d = wf.to(dtype=solve_dtype)
        if n < k:
            # Avoid [K, K] shift buffer: ((W @ C) @ U^T) @ U keeps only [N, K].
            delta = ((W_d @ C_d) @ U_d.T) @ U_d
        else:
            shift_mat = (C_d @ U_d.T) @ U_d
            delta = W_d @ shift_mat
            del shift_mat
        del U_d, C_d, W_d

    if not bool(torch.isfinite(delta).all()):
        if not double:
            report_runtime_fallback(
                "gptaq_shift_fp64",
                "FP32 asymmetric shift non-finite -> fallback: FP64 retry",
                layer=layer,
            )
            return asymmetric_target_shift(
                w,
                U,
                dXXT,
                alpha=alpha,
                max_rel_shift=max_rel_shift,
                grid_step=grid_step,
                grid_step_mult=grid_step_mult,
                double=True,
                layer=layer,
            )
        report_runtime_fallback(
            "gptaq_shift_skipped",
            "FP64 asymmetric shift non-finite -> fallback: unshifted GPTQ target",
            layer=layer,
        )
        return wf.clone(), False

    delta_f = delta.float()
    if alpha != 1.0:
        delta_f.mul_(alpha)

    capped = False
    cap_t = None
    if max_rel_shift is not None and max_rel_shift > 0.0:
        w_norm = torch.linalg.vector_norm(wf, dim=1, keepdim=True)
        cap_t = w_norm * float(max_rel_shift)
    if grid_step is not None and grid_step > 0.0 and grid_step_mult > 0.0:
        g_cap = float(grid_step) * float(grid_step_mult) * math.sqrt(k)
        if cap_t is None:
            cap_t = torch.full((n, 1), g_cap, device=wf.device, dtype=torch.float32)
        else:
            cap_t = cap_t.clamp_max(g_cap)
    if cap_t is not None:
        d_norm = torch.linalg.vector_norm(delta_f, dim=1, keepdim=True)
        over = d_norm > cap_t
        if bool(over.any()):
            capped = True
            scale = torch.where(over, cap_t / d_norm.clamp_min(1e-12), torch.ones_like(d_norm))
            delta_f.mul_(scale)

    return wf + delta_f, capped


def _clone_grid(grid):
    """Shallow-clone mutable dict grids so candidate branches don't clobber group scales."""
    if not isinstance(grid, dict):
        return grid
    out = dict(grid)
    for k in ("s_rel", "s_rel_fp8", "block_scale", "_total", "_inv"):
        if k in out and torch.is_tensor(out[k]):
            out[k] = out[k].clone()
    out.pop("_cache_g", None)
    out.pop("_cache_levels", None)
    return out


def _copy_grid_back(dst, src) -> None:
    if not isinstance(dst, dict) or not isinstance(src, dict):
        return
    for k in ("s_rel", "s_rel_fp8", "block_scale", "_total", "_inv"):
        if k in dst and k in src and torch.is_tensor(dst[k]) and torch.is_tensor(src[k]):
            dst[k].copy_(src[k])
    dst.pop("_cache_g", None)
    dst.pop("_cache_levels", None)


class GPTAQ(Algorithm):
    name = "gptaq"
    family = "gptq"
    needs = frozenset({"hessian", "delta"})

    def __init__(
        self,
        *,
        block: int = 128,
        damp: float = 0.01,
        alpha: float = 0.25,
        trust: bool = True,
        carry: bool = True,
        actorder: bool | str = False,
        actorder_group: int | None = None,
        max_rel_shift: float = DEFAULT_MAX_REL_SHIFT,
        compute_dtype: str = "auto",
        weight_dtype: torch.dtype | None = None,
    ):
        self.block = block
        self.damp = damp
        self.alpha = alpha
        self.trust = trust
        self.carry = carry
        self.actorder = actorder
        self.actorder_group = actorder_group
        self.max_rel_shift = max_rel_shift
        self.compute_dtype = compute_dtype
        self.weight_dtype = weight_dtype

    def prepare(self, w, H, extra=None):
        from ..block_diag import BlockDiagHessian, DiagHessian

        if isinstance(H, (BlockDiagHessian, DiagHessian)):
            raise ValueError(
                "gptaq requires a full dense Hessian; block-diagonal/diag Hessians are not supported"
            )
        k = w.shape[1]
        if H.shape != (k, k):
            raise ValueError(f"Hessian {tuple(H.shape)} does not match in_features {k}")
        if not extra or "dXXT" not in extra:
            raise ValueError("gptaq needs the (X - X~)^T X~ cross product; calibrate with stages")
        dXXT = extra["dXXT"]
        if dXXT is not None and dXXT.shape != (k, k):
            raise ValueError(f"dXXT {tuple(dXXT.shape)} does not match in_features {k}")
        H_work, perm = prepare_actorder(
            H, self.actorder, self.actorder_group, descending=True, layer=self.layer
        )
        use_double = use_fp64_factor(self.weight_dtype or w.dtype, self.compute_dtype)
        U = hessian_factor(H_work, self.damp, force_fp64=use_double, layer=self.layer)
        return U, perm, H, dXXT, use_double, extra.get("grid_step")

    def _run_branch(self, W_in, U, perm, qtype, grid, group_order=None):
        if perm is None:
            return _gptq_loop(W_in, U, qtype, grid, self.block, self.carry, layer=self.layer)
        idx = perm.to(W_in.device)
        permuted = _gptq_loop(
            W_in, U, qtype, grid, self.block, self.carry, idx, group_order=group_order, layer=self.layer
        )
        full = torch.empty_like(permuted)
        full[:, idx] = permuted
        return full

    def run(self, w, grid, qtype, state):
        U, perm, H, dXXT, use_double, grid_step = state
        g_order = getattr(perm, "_group_order", None) if perm is not None else None
        base = w.detach().float()
        if self.alpha == 0.0 or dXXT is None or not bool(dXXT.abs().any()):
            STATS["skipped"] += 1
            W_in = base[:, perm.to(base.device)].clone() if perm is not None else base.clone()
            return self._run_branch(W_in, U, perm, qtype, grid, group_order=g_order).to(w.dtype)

        if perm is not None:
            idx = perm.to(base.device)
            base_work = base[:, idx].clone()
            dXXT_dev = dXXT if dXXT.device == base.device else dXXT.to(base.device)
            tmp = dXXT_dev.index_select(0, idx)
            if dXXT_dev is not dXXT:
                del dXXT_dev
            dXXT_work = tmp.index_select(1, idx)
            del tmp
        else:
            base_work = base.clone()
            dXXT_work = dXXT

        cap = self.max_rel_shift if self.trust else None
        step = grid_step if self.trust else None
        if self.trust:
            STATS["candidates"] += 1
        shifted, capped = asymmetric_target_shift(
            base_work,
            U,
            dXXT_work,
            alpha=self.alpha,
            max_rel_shift=cap,
            grid_step=step,
            double=use_double,
            layer=self.layer,
        )
        if dXXT_work is not dXXT:
            del dXXT_work
        if capped:
            STATS["capped"] += 1

        on_the_fly = (
            (perm is None or g_order is not None)
            and hasattr(qtype, "on_the_fly_group_size")
            and qtype.on_the_fly_group_size(grid) is not None
        )
        grid_plain = _clone_grid(grid) if on_the_fly else grid
        grid_fixed = _clone_grid(grid) if on_the_fly else grid

        plain = self._run_branch(base_work, U, perm, qtype, grid_plain, group_order=g_order)
        del base_work
        fixed = self._run_branch(shifted, U, perm, qtype, grid_fixed, group_order=g_order)
        del shifted

        plain_obj, fixed_obj = _objectives_pair(base, plain, fixed, H, dXXT)
        accept = fixed_obj < plain_obj
        trace = os.environ.get("DITQUANT_TRACE", "")
        if trace and trace in self.layer:
            print(
                f"TRACE {self.layer} plain={plain_obj:.6e} fixed={fixed_obj:.6e} "
                f"delta={fixed_obj - plain_obj:.6e} accept={accept}",
                flush=True,
            )
        if accept:
            STATS["accepted"] += 1
            if on_the_fly:
                _copy_grid_back(grid, grid_fixed)
            return fixed.to(w.dtype)
        STATS["rejected"] += 1
        if on_the_fly:
            _copy_grid_back(grid, grid_plain)
        return plain.to(w.dtype)


def _objectives_pair(wf: torch.Tensor, plain: torch.Tensor, fixed: torch.Tensor, H, dXXT) -> tuple[float, float]:
    """Evaluate `objective()` for two candidates while computing `Hf` and `wf @ dXXT` once."""
    Hf = H.to(device=wf.device, dtype=torch.float32)
    wd = wf @ dXXT.to(device=wf.device, dtype=torch.float32)

    def _eval(wq: torch.Tensor) -> float:
        d = wq.to(device=wf.device, dtype=torch.float32) - wf
        quad = float((d * (d @ Hf)).sum())
        cross = float((d * wd).sum())
        return quad - 2.0 * cross

    return _eval(plain), _eval(fixed)


def objective(w, wq, H, dXXT) -> float:
    """`‖ŴX̃ − WX‖²`, up to the constant `‖W(X̃−X)‖²`.

    Expanding gives `tr(ΔHΔᵀ) + 2tr(Δ X̃(X̃−X)ᵀ Wᵀ)` with `Δ = Ŵ − W`, and the
    second factor is just `ΔXXᵀᵀ`, so no `X̃` has to be kept around.
    """
    d = (wq - w).float()
    quad = float((d * (H.float() @ d.T).T).sum())
    cross = float((d * (w.float() @ dXXT.float())).sum())
    return quad - 2.0 * cross
