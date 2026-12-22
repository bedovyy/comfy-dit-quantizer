"""GPTAQ (arXiv 2504.02692): GPTQ calibrated against the input it will really see.

GPTQ fits `‖ŴX̃ − WX̃‖` — it compares the quantized layer to itself on the
perturbed input. GPTAQ fits `‖ŴX̃ − WX‖` instead: same input, but the target is
what the full-precision layer would have produced. The extra term is linear in
the error, so the column loop needs one more matrix:

    E = Ŵ − W,  Δ = X̃ − X
    ‖ŴX̃ − WX‖² = tr(E X̃X̃ᵀ Eᵀ) + 2 tr(E X̃Δᵀ Wᵀ) + const

`X̃X̃ᵀ` is the usual Hessian. The cross term turns into a correction matrix,
using `L` with `H⁻¹ = L Lᵀ`:

    P = alpha · triu(ΔXXᵀ L) Lᵀ,   ΔXXᵀ = (X − X̃)ᵀ X̃

and the update gains `+ w · P[i, i:]` next to `− err · Hinv[i, i:]`.

Two things this needs that GPTQ does not:

* the input to correct from, captured at the block's entry
  (`hooks.NativeCapture`) -- not the full-precision input, see below;
* a non-zero `Δ`, which means earlier layers must already be quantized. At
  block granularity Δ is exactly zero and GPTAQ collapses into GPTQ, so the
  block has to be quantized in dependency stages.

The correction is applied twice per block: once inside the block, column by
column, and once to the columns after it -- `+ cols @ P[i0:i1, i1:]` next to
GPTQ's `- Err @ U[i0:i1, i1:]`. Only the second term is GPTQ; dropping the first
stops the correction at every block edge.

What `X` means here: this implementation measures `X~ - X` between the block's
entry and each stage's input, so upstream quantization is already baked into
both and the correction covers drift within the block. The paper measures it
against the full-precision input, which would need every layer's activations
kept for the whole model -- tens of GB at 280 layers. `hooks.NativeCapture`
documents the trade.

`alpha` scales the correction. The paper does not define it; the reference
implementation (GPTAQ repo, `fasterquant(..., alpha=0.25)`) and gptqmodel
(`GPTAQConfig.alpha = 0.25`) both default to 0.25, an empirical choice rather
than a solution of the objective. The normal equations give `E* = W C H⁻¹`, so
1.0 is the exact correction and the default here. On a synthetic problem with
the input noise scaled like real quantization error, 1.0 lowered the true
objective to 0.986x of plain GPTQ while 0.25 made it *worse* (1.005x); end to
end at w4a4, 1.0 beat 0.25 by +0.36 dB. On anima int8 the best value was 0.5,
so treat it as a model-dependent knob: `calibration.alpha` overrides it.
"""
from __future__ import annotations

import os

import torch

from .base import Algorithm, hessian_factor, use_fp64_factor
from ..kernels.ptq_block import launch_ptq_block, prepare_triton_format

# Per-build counters for the two decisions that sit between alpha and the
# output: the objective guard (accept fixed vs plain) and the trust-region cap.
# Read by the pipeline at the end of a sequential build; without them an alpha
# sweep cannot tell an alpha effect from a guard or cap effect.
STATS = {"skipped": 0, "accepted": 0, "rejected": 0, "capped": 0, "candidates": 0}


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


def _sqrt_of_inverse(U: torch.Tensor, *, double: bool = True) -> torch.Tensor:
    """L with Hinv = L Lᵀ, from the loop's upper factor `UᵀU = H⁻¹`: `L = Uᵀ`.

    The old version ran a second `cholesky(Hinv.double())` here; that is the
    same matrix as `Uᵀ` and only cost another O(K³) factorization per layer.
    """
    return U.double().T if double else U.float().T


def correction(
    dXXT: torch.Tensor, U: torch.Tensor, alpha: float, *, double: bool = False
) -> torch.Tensor:
    """P, the matrix the column loop adds on top of GPTQ's update."""
    if not double:
        L = _sqrt_of_inverse(U, double=False)
        P = alpha * ((dXXT.float() @ L).triu(diagonal=1) @ L.T)
        if bool(torch.isfinite(P).all()):
            return P
    L = _sqrt_of_inverse(U, double=True)
    return (alpha * ((dXXT.double() @ L).triu(diagonal=1) @ L.T)).float()


def _loop(W, U, P, qtype, grid, block: int, carry: bool = False) -> torch.Tensor:
    """GPTQ's block loop plus GPTAQ's correction; `P=None` is plain GPTQ."""
    k = W.shape[1]
    desc = prepare_triton_format(qtype, grid, W.shape[0], W.device) if block <= 128 else None
    if desc is not None:
        for i0 in range(0, k, block):
            i1 = min(i0 + block, k)
            W1 = W[:, i0:i1].contiguous()
            Err1 = torch.empty_like(W1)
            U1 = U[i0:i1, i0:i1].contiguous()
            if P is None:
                launch_ptq_block(desc, mode=0, W1=W1, Err1=Err1, U1=U1, i0=i0)
                Cols1 = None
            else:
                Cols1 = torch.empty_like(W1)
                P1 = P[i0:i1, i0:i1].contiguous()
                launch_ptq_block(
                    desc, mode=2, W1=W1, Err1=Err1, Cols1=Cols1, U1=U1, P1=P1, i0=i0
                )
            W[:, i0:i1] = W1
            if carry and i1 < k:
                W[:, i1:].addmm_(Err1, U[i0:i1, i1:], alpha=-1.0)
                if Cols1 is not None:
                    W[:, i1:].addmm_(Cols1, P[i0:i1, i1:])
        return W

    for i0 in range(0, k, block):
        i1 = min(i0 + block, k)
        m = i1 - i0
        W1 = W[:, i0:i1].clone()
        Err1 = torch.empty_like(W1)
        # The value each column had when the loop reached it -- the same operand
        # the in-block update uses, and the one gptqmodel captures for its tail.
        # `W1` no longer holds it once a column has been replaced by its grid
        # point, and using those grid points instead changes the answer.
        cols = torch.empty_like(W1) if P is not None else None
        U1 = U[i0:i1, i0:i1]
        U1_diag = U1.diagonal().clamp_min(1e-8)
        P1 = None if P is None else P[i0:i1, i0:i1]
        for j in range(m):
            col = W1[:, j]
            if cols is not None:
                cols[:, j] = col
            q = qtype.quantize_block(col, grid, i0 + j)
            err = (col - q) / U1_diag[j]
            Err1[:, j] = err
            if j + 1 < m:
                # GPTQ's feedback, then GPTAQ's push back toward the FP output.
                W1[:, j + 1 :].addmm_(err.unsqueeze(1), U1[j : j + 1, j + 1 :], alpha=-1.0)
                if P1 is not None:
                    W1[:, j + 1 :].addmm_(col.unsqueeze(1), P1[j : j + 1, j + 1 :])
            W1[:, j] = q
        W[:, i0:i1] = W1
        if carry and i1 < k:
            # Both halves of the in-block update belong to every column after the
            # block: the error it propagates and the correction it applies. With
            # only the first, P stops at every block edge -- and `carry` is on by
            # default, so that was the default path.
            W[:, i1:].addmm_(Err1, U[i0:i1, i1:], alpha=-1.0)
            if P is not None:
                W[:, i1:].addmm_(cols, P[i0:i1, i1:])
    return W


class GPTAQ(Algorithm):
    name = "gptaq"
    family = "gptq"
    needs = frozenset({"hessian", "delta"})

    def __init__(
        self,
        *,
        block: int = 128,
        damp: float = 0.01,
        alpha: float = 1.0,
        trust: bool = True,
        carry: bool = True,
        compute_dtype: str = "auto",
        weight_dtype: torch.dtype | None = None,
    ):
        self.block = block
        self.damp = damp
        self.alpha = alpha
        self.trust = trust
        self.carry = carry
        self.compute_dtype = compute_dtype
        self.weight_dtype = weight_dtype

    def prepare(self, w, H, extra=None):
        k = w.shape[1]
        if H.shape != (k, k):
            raise ValueError(f"Hessian {tuple(H.shape)} does not match in_features {k}")
        if not extra or "dXXT" not in extra:
            raise ValueError("gptaq needs the (X - X~)^T X~ cross product; calibrate with stages")
        dXXT = extra["dXXT"]
        if dXXT.shape != (k, k):
            raise ValueError(f"dXXT {tuple(dXXT.shape)} does not match in_features {k}")
        # One factorization feeds both the loop's upper factor and the
        # correction: U with UᵀU = H⁻¹, and its transpose is the L of the paper.
        use_double = use_fp64_factor(self.weight_dtype or w.dtype, self.compute_dtype)
        U = hessian_factor(H, self.damp, force_fp64=use_double)
        P = correction(dXXT, U, self.alpha, double=use_double)
        return U, self._trust_region(w, P, extra.get("grid_step")), H, dXXT

    def _trust_region(self, w, P, step):
        """Cap the correction at half a quantization step.

        The correction is meant to change which grid point a weight lands on, not
        to move the weight. When the upstream shift is large enough that `X~` is
        badly conditioned, the objective's minimiser sits far outside the grid
        and the column loop diverges — measured as -12 dB sqnr on block 15
        before this cap existed. Scaling P down keeps the direction and bounds
        the damage to the order of the error it is trying to fix.
        """
        if step is None or not self.trust:
            return P
        STATS["candidates"] += 1
        push = float(w.float().abs().max()) * float(P.abs().max())
        limit = 0.5 * step
        if push > limit > 0:
            STATS["capped"] += 1
            return P * (limit / push)
        return P

    def run(self, w, grid, qtype, state):
        U, P, H, dXXT = state
        base = w.detach().float().clone()
        if not bool(P.abs().any()):
            STATS["skipped"] += 1
            return _loop(base, U, None, qtype, grid, self.block, self.carry).to(w.dtype)
        plain = _loop(base.clone(), U, None, qtype, grid, self.block, self.carry)
        fixed = _loop(base.clone(), U, P, qtype, grid, self.block, self.carry)
        # Accept the correction only if it lowers the objective it came from.
        # The derivation assumes `Δ` is small and `H` is well conditioned; where
        # that fails the correction is not an improvement but a different error,
        # and the only honest test is the objective itself.
        plain_obj = objective(w, plain, H, dXXT)
        fixed_obj = objective(w, fixed, H, dXXT)
        # Only the comparison is meaningful: `objective` drops the constant
        # `‖WΔ‖²`, which every candidate shares, so the absolute value can be
        # negative and is not a sign of a broken estimate.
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
            return fixed.to(w.dtype)
        STATS["rejected"] += 1
        return plain.to(w.dtype)


def objective(w, wq, H, dXXT) -> float:
    """`‖ŴX̃ − WX‖²`, up to the constant `‖W(X̃−X)‖²`.

    Expanding gives `tr(ΔHΔᵀ) + 2tr(Δ X̃(X̃−X)ᵀ Wᵀ)` with `Δ = Ŵ − W`, and the
    second factor is just `ΔXXᵀᵀ`, so no `X̃` has to be kept around.
    """
    d = (wq - w).float()
    quad = float((d * (H.float() @ d.T).T).sum())
    cross = float((d * (w.float() @ dXXT.float())).sum())
    return quad - 2.0 * cross
