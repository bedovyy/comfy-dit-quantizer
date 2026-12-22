"""The Hessian factor GPTQ indexes must be the triangular one, not H⁻¹.

GPTQ's column loop reads `Hinv[j, j]` as a pivot and `Hinv[j, j+1:]` as the
coefficients that spread column `j`'s error forward. Those only mean anything for
`U` with `UᵀU = H⁻¹` and `U` upper triangular, which is what
``cholesky(H) -> cholesky_inverse -> cholesky(upper=True)`` produces. Stopping at
`cholesky_inverse` hands the loop the dense symmetric inverse instead, and the
update stops being the least-squares step.

The failure is quiet at 8-bit, where the compensation is small next to the grid
step, and loud at 4-bit. These tests pin both halves: the object's shape, and the
fact that the dense inverse loses the objective it is supposed to minimise.
"""
from __future__ import annotations

import torch

from ditquant.ptq.algo.base import hessian_factor, hessian_inverse, hessian_pair
from ditquant.ptq.algo.gptq import GPTQ, _loop


class Uniform4Bit:
    """Per-row uniform int4, the shape of grid every 4-bit format here uses."""

    def quantize_block(self, w, grid, col=None):
        s = grid.reshape(-1)
        return (w.float() / s).round().clamp(-8, 7) * s


def _problem(k: int = 64, n: int = 512, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    # Correlated inputs: without them GPTQ has nothing to compensate and the
    # test would pass for the wrong reason.
    shared = torch.randn(n, 1, generator=g) * 3.0
    X = shared @ torch.randn(1, k, generator=g) + torch.randn(n, k, generator=g)
    H = (X.T @ X / n).double()
    W = torch.randn(32, k, generator=g) * 0.02
    grid = W.abs().amax(dim=1).clamp_min(1e-8) / 7.0
    return W, H, grid


def _objective(w, wq, H):
    e = (wq - w).double()
    return float((e * (H @ e.T).T).sum())


def test_factor_is_upper_triangular_and_squares_to_the_inverse():
    _, H, _ = _problem()
    U = hessian_factor(H, damp=0.01)
    assert torch.allclose(torch.triu(U), U, atol=1e-8), "U must be upper triangular"
    Hinv = hessian_inverse(H, damp=0.01)
    assert torch.allclose(U.T.double() @ U.double(), Hinv.double(), rtol=1e-5, atol=1e-8)
    D = H + torch.eye(H.shape[0], dtype=H.dtype) * (0.01 * float(torch.diagonal(H).mean()))
    want = torch.linalg.inv(D)
    assert float((Hinv.double() - want).norm() / want.norm()) < 1e-4


def test_pair_agrees_with_the_two_single_purpose_helpers():
    _, H, _ = _problem()
    U, Hinv = hessian_pair(H, damp=0.01)
    assert torch.allclose(U, hessian_factor(H, damp=0.01), atol=1e-9)
    assert torch.allclose(Hinv, hessian_inverse(H, damp=0.01), atol=1e-9)


def test_triangular_factor_wins_the_objective_and_the_dense_inverse_does_not():
    W, H, grid = _problem()
    q = Uniform4Bit()

    rtn = _loop(W.clone(), torch.eye(H.shape[0]).double(), q, grid, block=W.shape[1], carry=False)
    got_rtn = _objective(W, rtn, H)

    U = hessian_factor(H, damp=0.01)
    gptq = _loop(W.clone(), U, q, grid, block=W.shape[1], carry=False)
    got_factor = _objective(W, gptq, H)

    dense = hessian_inverse(H, damp=0.01)
    broken = _loop(W.clone(), dense, q, grid, block=W.shape[1], carry=False)
    got_dense = _objective(W, broken, H)

    assert got_factor < got_rtn * 0.9, (
        f"GPTQ with the triangular factor should clearly beat RTN: "
        f"{got_factor:.4e} vs {got_rtn:.4e}"
    )
    assert got_dense > got_factor * 1.5, (
        f"the dense inverse should lose to the factor by a wide margin: "
        f"{got_dense:.4e} vs {got_factor:.4e}"
    )


def test_prepare_returns_the_triangular_factor():
    W, H, _ = _problem()
    state, perm = GPTQ(block=W.shape[1]).prepare(W, H)
    assert perm is None
    assert torch.allclose(torch.triu(state), state, atol=1e-8)


def test_act_order_permutes_and_restores_columns():
    W, H, grid = _problem()
    q = Uniform4Bit()
    plain = GPTQ(block=W.shape[1]).run(W, grid, q, GPTQ(block=W.shape[1]).prepare(W, H))
    ao = GPTQ(block=W.shape[1], actorder=True)
    got = ao.run(W, grid, q, ao.prepare(W, H))
    assert got.shape == W.shape
    # Every column must still be a point on its own row's grid: a permutation
    # that leaks into the stored order would break the per-column scale.
    s = grid.reshape(-1, 1)
    steps = (got.float() / s).round()
    assert torch.allclose(steps * s, got.float(), atol=1e-5)
    assert not torch.allclose(got, plain), "act-order should change which columns move"


def test_act_order_lowers_the_objective_on_a_correlated_hessian():
    W, H, grid = _problem()
    q = Uniform4Bit()
    plain = GPTQ(block=W.shape[1]).run(W, grid, q, GPTQ(block=W.shape[1]).prepare(W, H))
    ao = GPTQ(block=W.shape[1], actorder=True)
    got = ao.run(W, grid, q, ao.prepare(W, H))
    assert _objective(W, got, H) < _objective(W, plain, H)



def test_a_zero_hessian_gets_the_identity_factor_instead_of_raising():
    """A dead layer has a flat objective; the loops must reduce to RTN."""
    H = torch.zeros(8, 8, dtype=torch.float64)
    U = hessian_factor(H, damp=0.01)
    assert torch.allclose(U, torch.eye(8))
    assert torch.allclose(hessian_inverse(H, damp=0.01), torch.eye(8))


def test_a_non_finite_hessian_raises_instead_of_falling_back_to_rtn():
    H = torch.full((4, 4), float("nan"), dtype=torch.float64)
    try:
        hessian_factor(H, damp=0.01)
    except RuntimeError as exc:
        assert "non-finite" in str(exc)
    else:
        raise AssertionError("a NaN Hessian was accepted")


def test_ldlq_actorder_improves_the_objective_on_a_correlated_hessian():
    """The reverse loop must quantize the heaviest column first (ascending)."""
    from ditquant.ptq.algo.ldlq import LDLQ, _loop as ldlq_loop, _unit_lower

    W, H, grid = _problem()
    q = Uniform4Bit()
    k = W.shape[1]

    def run(perm=None):
        if perm is None:
            alg = LDLQ(damp=0.01, actorder=False)
            Lu, _ = alg.prepare(W, H, None)
            return alg.run(W, grid, q, (Lu, None))
        Lu = _unit_lower(H[perm][:, perm], 0.01).to(W.dtype)
        out = ldlq_loop(W[:, perm].clone(), Lu, perm, q, grid)
        full = torch.empty_like(out)
        full[:, perm] = out
        return full

    asc = torch.argsort(torch.diagonal(H), descending=False)
    desc = torch.argsort(torch.diagonal(H), descending=True)
    off, got, worse = run(), run(asc), run(desc)
    assert _objective(W, got, H) < _objective(W, off, H)
    assert _objective(W, got, H) < _objective(W, worse, H)


def test_fp32_first_factor_matches_fp64_and_falls_back_on_indefinite():
    from ditquant.ptq.algo.base import factor_hessian_input

    _, H, _ = _problem()
    U64 = hessian_factor(H.double(), damp=0.01)
    U32 = hessian_factor(H.float(), damp=0.01)
    rel = float((U32 - U64).abs().max() / U64.abs().max())
    assert rel < 1e-3

    # Slightly indefinite matrix at base damping: fp32 i=0 fails, fp64 damping
    # escalation rescues it without crashing.
    H_bad = H.float().clone()
    H_bad[0, 1] += float(H_bad.diagonal().mean()) * 0.5
    H_bad[1, 0] = H_bad[0, 1]
    U_rescued = hessian_factor(H_bad, damp=0.01, tries=5)
    assert torch.isfinite(U_rescued).all()
    assert torch.allclose(torch.triu(U_rescued), U_rescued, atol=1e-6)

    # Precision policy helper preserves FP64 for FP32 weights under auto.
    assert factor_hessian_input(H.float(), torch.bfloat16, "auto").dtype == torch.float32
    assert factor_hessian_input(H.float(), torch.float32, "auto").dtype == torch.float64
    assert factor_hessian_input(H.float(), torch.bfloat16, "fp32").dtype == torch.float64
    assert factor_hessian_input(H.float(), torch.float32, "bf16").dtype == torch.float32


def test_blocked_ldlq_matches_unblocked_reference():
    from ditquant.ptq.algo.ldlq import _loop as ldlq_loop, _unit_lower

    W, H, grid = _problem(k=64)
    q = Uniform4Bit()
    Lu = _unit_lower(H, 0.01).float()
    idx = torch.arange(W.shape[1])

    # Unblocked reference (exact formula from QuIP)
    ref = torch.empty_like(W)
    for k in range(W.shape[1] - 1, -1, -1):
        target = W[:, k].clone()
        if k + 1 < W.shape[1]:
            target += (W[:, k + 1 :] - ref[:, k + 1 :]) @ Lu[k + 1 :, k]
        ref[:, k] = q.quantize_block(target, grid, k)

    b16 = ldlq_loop(W.clone(), Lu, idx, q, grid, block=16)
    b4 = ldlq_loop(W.clone(), Lu, idx, q, grid, block=4)
    assert torch.allclose(b16, ref, atol=1e-5)
    assert torch.allclose(b4, ref, atol=1e-5)
