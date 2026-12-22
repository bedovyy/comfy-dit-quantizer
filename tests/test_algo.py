"""The algorithm seam: registry, family mapping, and split prepare/run."""
import torch

from ditquant.ptq import algo
from ditquant.ptq.algo.gptq import GPTQ, gptq
from ditquant.quant_type.base import QuantContext, QuantType, algorithm_family


class _FakeInt8:
    """Minimal stand-in for a QuantType: symmetric int8 per row, no packing."""

    def quantize_block(self, col, grid, index=None):
        scale = grid
        return (col.float() / scale).round().clamp(-127, 127) * scale


def _problem(seed=0, n=64, k=48):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(n, k, generator=g, dtype=torch.float32)
    x = torch.randn(256, k, generator=g, dtype=torch.float32)
    return w, x.T @ x


def test_registry_returns_the_named_algorithm():
    assert algo.get("gptq").name == "gptq"
    assert "gptq" in algo.names()


def test_registry_rejects_an_unknown_name():
    try:
        algo.get("does-not-exist")
    except KeyError as exc:
        assert "does-not-exist" in str(exc)
    else:
        raise AssertionError("expected a KeyError")


def test_split_prepare_and_run_match_the_one_shot_call():
    w, H = _problem()
    qtype = _FakeInt8()
    grid = 0.05

    one_shot = gptq(w, H, qtype, grid)
    split = algo.get("gptq").run(w, grid, qtype, algo.get("gptq").prepare(w, H))

    assert torch.equal(one_shot, split)


def test_prepare_does_not_depend_on_the_grid():
    w, H = _problem()
    a = GPTQ()
    first, perm_a = a.prepare(w, H)
    second, perm_b = a.prepare(w, H)
    assert torch.equal(first, second)
    assert perm_a is None and perm_b is None


def test_every_gptq_family_algorithm_maps_to_the_gptq_capability():
    assert algorithm_family("gptq") == "gptq"
    assert algorithm_family("ldlq") == "gptq"
    assert algorithm_family("gptaq") == "gptq"
    assert algorithm_family("rtn") == "rtn"


def test_a_format_accepts_a_family_member_it_never_heard_of():
    class _Int8(QuantType):
        name = "fake_int8"
        algorithms = frozenset({"rtn", "gptq"})

    _Int8().check(QuantContext(scale="amax", algorithm="ldlq"))
    try:
        _Int8().check(QuantContext(scale="amax", algorithm="made_up"))
    except Exception as exc:
        assert "made_up" in str(exc)
    else:
        raise AssertionError("expected the format to reject an unknown algorithm")


# -- LDLQ -------------------------------------------------------------------

from ditquant.ptq.algo.ldlq import LDLQ


def _objective(W, Wq, H):
    d = (W - Wq).float()
    return torch.einsum("ij,jk,ik->", d, H, d).item()


def test_ldlq_lands_where_gptq_lands():
    """Same family, different procedure: at most one grid step apart."""
    w, H = _problem(n=64, k=48)
    qtype = _FakeInt8()
    grid = 0.05

    a = gptq(w, H, qtype, grid, block=16)
    algo_ldlq = LDLQ()
    b = algo_ldlq.run(w, grid, qtype, algo_ldlq.prepare(w, H))

    assert float((a - b).abs().max()) <= grid * 1.001
    ratio = _objective(w, b, H) / _objective(w, a, H)
    assert 0.75 < ratio < 1.35, ratio


class _PerColumnGrid:
    """quantize_block reads a per-column scale, so a wrong index shows up."""

    def __init__(self, scales):
        self.scales = scales

    def quantize_block(self, col, grid, index=None):
        s = grid[index]
        return (col.float() / s).round().clamp(-127, 127) * s


def test_actorder_keeps_each_column_on_its_own_scale():
    w, H = _problem(n=64, k=48)
    scales = torch.linspace(0.01, 0.08, w.shape[1])
    qtype = _PerColumnGrid(scales)

    plain = LDLQ()
    base = _objective(w, plain.run(w, scales, qtype, plain.prepare(w, H)), H)

    ordered = LDLQ(actorder=True)
    got = _objective(w, ordered.run(w, scales, qtype, ordered.prepare(w, H)), H)

    # A mis-indexed scale would put columns on a grid up to 8x too coarse.
    assert got < base * 4, (got, base)


def test_actorder_is_a_permutation_not_a_different_answer():
    w, H = _problem(n=32, k=32)
    qtype = _FakeInt8()
    grid = 0.05
    plain = LDLQ()
    ordered = LDLQ(actorder=True)
    a = plain.run(w, grid, qtype, plain.prepare(w, H))
    b = ordered.run(w, grid, qtype, ordered.prepare(w, H))
    assert float((a - b).abs().max()) <= grid * 2


# -- GPTAQ ------------------------------------------------------------------

from ditquant.ptq.algo.gptaq import GPTAQ


def _perturbed(n=48, k=40, tokens=1024, noise=0.25):
    g = torch.Generator().manual_seed(0)
    w = torch.randn(n, k, generator=g) * 0.3
    x = torch.randn(tokens, k, generator=g)
    xt = x + torch.randn(tokens, k, generator=g) * noise
    H = xt.T @ xt
    dXXT = (x - xt).T @ xt
    return w, x, xt, H, dXXT


def test_gptaq_refuses_to_run_without_the_cross_product():
    w, _x, _xt, H, _d = _perturbed()
    try:
        GPTAQ().prepare(w, H, None)
    except ValueError as exc:
        assert "cross product" in str(exc)
    else:
        raise AssertionError("gptaq accepted a missing dXXT")


def test_gptaq_objective_is_shifted_by_the_constant_it_drops():
    """`objective` returns the error minus `‖WΔ‖²`, so it can go negative.

    The constant is the same for every candidate, which is why the guard only
    compares values. At `blocks.1.mlp.layer2` the measured pair was
    `plain=6.8`, `fixed=-4471` -- a large negative number, not a broken estimate.
    """
    from ditquant.ptq.algo.gptaq import objective

    w = torch.rand(8, 8, generator=torch.Generator().manual_seed(0)) * 0.3
    H = torch.eye(8)
    dXXT = torch.full((8, 8), 50.0)
    wq = w + 0.05
    assert objective(w, wq, H, dXXT) < 0.0
    assert objective(w, w, H, dXXT) == 0.0  # no error, no objective


def test_gptaq_with_a_zero_cross_product_is_gptq():
    """No input error means no correction, so the two loops must agree exactly."""
    w, _x, _xt, H, _d = _perturbed()
    qtype = _FakeInt8()
    grid = 0.05
    a = gptq(w, H, qtype, grid, block=16)
    algo = GPTAQ(block=16)
    b = algo.run(w, grid, qtype, algo.prepare(w, H, {"dXXT": torch.zeros_like(H)}))
    assert torch.equal(a, b)


def test_gptaq_lowers_the_error_against_the_original_output():
    w, x, xt, H, dXXT = _perturbed()
    qtype = _FakeInt8()
    grid = 0.05

    def asym(wq):
        return ((wq @ xt.T) - (w @ x.T)).pow(2).mean().item()

    base = asym(gptq(w, H, qtype, grid, block=16))
    algo = GPTAQ(block=16)
    got = asym(algo.run(w, grid, qtype, algo.prepare(w, H, {"dXXT": dXXT})))
    assert got < base, (got, base)


def test_gptaq_carries_the_correction_past_the_block_edge():
    """Where the block boundaries fall must not change the answer.

    GPTQ's update is invariant to the block size, and GPTAQ's only stays that
    way if the correction reaches the columns after each block too. The quantizer
    here is the identity, so the loop is purely linear: a missing tail term is
    the only way the two block sizes can disagree.
    """

    class _Passthrough:
        def quantize_block(self, col, grid, index=None):
            return col

    w, _x, _xt, H, dXXT = _perturbed(n=16, k=32, tokens=512)
    grid = 0.05
    one = GPTAQ(block=32)
    many = GPTAQ(block=8)
    a = one.run(w, grid, _Passthrough(), one.prepare(w, H, {"dXXT": dXXT}))
    b = many.run(w, grid, _Passthrough(), many.prepare(w, H, {"dXXT": dXXT}))
    assert float((a - b).abs().max()) < 1e-4 * float(w.abs().max())

    # And the correction has to be doing something, or the check above is empty.
    none = one.prepare(w, H, {"dXXT": torch.zeros_like(H)})
    assert float((a - one.run(w, grid, _Passthrough(), none)).abs().max()) > 1e-3


def test_gptaq_target_shift_is_exact_and_block_invariant():
    """Target-shifted GPTAQ matches `W* = W + W C H^-1` and stays block-invariant.

    With a constant-bias quantizer, every column moves off its shifted input and
    nothing sits on a rounding boundary; changing the block size must still
    produce the exact same output.
    """
    from ditquant.ptq.algo.gptaq import asymmetric_target_shift
    from ditquant.ptq.algo.gptq import _loop as gptq_loop

    class _Biased:
        bias = 0.1

        def quantize_block(self, col, grid, index=None):
            return col + self.bias

    w, _x, _xt, H, dXXT = _perturbed(n=8, k=16, tokens=256)
    grid = 0.05
    algo = GPTAQ(block=4, trust=False)
    U, _perm, _h, _d, _dbl, _step = algo.prepare(w, H, {"dXXT": dXXT})
    w_star, capped = asymmetric_target_shift(w, U, dXXT, alpha=1.0, max_rel_shift=None)
    assert not capped
    # Exact unconstrained minimizer: W + W @ dXXT @ (U^T U).
    expected = w.float() + w.float() @ dXXT.float() @ (U.float().T @ U.float())
    assert torch.allclose(w_star, expected, atol=1e-5, rtol=1e-5)

    whole = gptq_loop(w_star.clone(), U, _Biased(), grid, w.shape[1], True)
    blocked = gptq_loop(w_star.clone(), U, _Biased(), grid, 4, True)
    assert float((whole - blocked).abs().max()) < 1e-4 * float(w.abs().max())


def test_ldlq_actorder_puts_the_heaviest_column_last_in_the_permuted_order():
    """The loop walks last-to-first, so ascending diag(H) quantizes it first."""
    from ditquant.ptq.algo.ldlq import LDLQ

    w, _ = _problem()
    k = w.shape[1]
    H = torch.diag(torch.arange(1, k + 1, dtype=torch.float32))
    _, perm = LDLQ(actorder=True).prepare(w, H, None)
    assert torch.equal(perm, torch.arange(k)), "actorder must be ascending for the reverse loop"
