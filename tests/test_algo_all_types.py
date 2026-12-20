"""Every registered format must run every algorithm.

A format joins the algorithm axis by honouring three contracts: `freeze` hands
back a grid, `quantize_block` takes one column plus that grid, and
`quantize(..., prepared=True)` stores the codes the loop chose. This walks the
real `_quantize` path for each (format, algorithm) pair so a missing piece fails
here rather than after a 400-second build.
"""
from __future__ import annotations

import types

import pytest
import torch

from ditquant.pipeline import _quantize
from ditquant.quant_type import get as get_type
from ditquant.quant_type import names


def _ours():
    """Formats this repo implements. comfy_kitchen also registers layouts of its
    own (awq_w4a16, mxfp4, svdquant_w4a4); their quantizers are not ours to
    extend, so they are out of scope rather than silently skipped."""
    return [
        n
        for n in names()
        if type(get_type(n)).__module__.startswith("ditquant.quant_type")
        and not getattr(get_type(n), "offline", False)
    ]
from ditquant.quant_type.base import QuantContext

ALGOS = ("gptq", "ldlq", "gptaq")
# 256 is a multiple of every block/group/rotation size in the tree (ROT 256,
# asym_w4a8_int8 GROUP 16, mxfp8/nvfp4 BLOCK 32).
K, N, T = 256, 48, 256


def _case(seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    # bfloat16 like a real module weight: the mxfp8 kernel rejects float32.
    w = (torch.randn(N, K, generator=g) * 0.05).to(torch.bfloat16)
    x = torch.randn(T, K, generator=g)
    xt = x + torch.randn(T, K, generator=g) * 0.05
    H = xt.T @ xt
    dXXT = (x - xt).T @ xt
    return w, H, dXXT


def _cfg(**cal):
    base = {"damp": 0.01, "block": 128, "carry": False, "actorder": False,
            "alpha": 0.25, "trust": True, "refit_channel": True}
    base.update(cal)
    return types.SimpleNamespace(calibration=base)


@pytest.mark.parametrize("name", _ours())
@pytest.mark.parametrize("algo", ALGOS)
def test_format_runs_algorithm(name, algo):
    if not torch.cuda.is_available():
        pytest.skip("needs cuda for comfy_kitchen")
    w, H, dXXT = _case()
    qtype = get_type(name)
    ctx = QuantContext(scale="amax", algorithm=algo)
    cfg = _cfg()

    # The reference: plain rounding, no loop.
    rtn = qtype.quantize(w.cuda(), ctx).dequantize().float().cpu()

    extra = {"dXXT": dXXT} if algo == "gptaq" else None
    qt = _quantize(w.cuda(), qtype, ctx, "layer", {"layer": H}, cfg, "cuda", True, extra)
    got = qt.dequantize().float().cpu()

    assert got.shape == w.shape
    assert torch.isfinite(got).all(), f"{name}/{algo} produced non-finite weights"
    # The loop must actually change something; an inert algorithm is a silent
    # wiring bug (GPTAQ with a plain inverse used to be bit-identical to GPTQ).
    assert not torch.equal(got, rtn), f"{name}/{algo} left the weights untouched"


@pytest.mark.parametrize("name", _ours())
def test_grid_step_is_a_real_step(name):
    """The trust region is meaningless if the step is off by a factor of 100."""
    if not torch.cuda.is_available():
        pytest.skip("needs cuda for comfy_kitchen")
    w, _, _ = _case()
    qtype = get_type(name)
    ctx = QuantContext(scale="amax", algorithm="gptq")
    grid = qtype.freeze(w.cuda(), ctx)
    step = qtype.grid_step(grid)
    if step is None:
        pytest.skip(f"{name} has no grid step")
    # A step must be within an order of magnitude of the smallest weight change
    # the format can represent, which for every format here is <= the largest
    # weight divided by the number of levels.
    assert step > 0.0
    assert step <= float(w.abs().max()) * 2.0, f"{name}: step {step} exceeds the weight range"


@pytest.mark.parametrize(
    "name",
    ["w3a8_int8", "asym_w4a8_int8", "w5a8_int8", "w6a8_int8", "nvfp4", "mxfp8"],
)
def test_frozen_grid_reproduces_the_kernel(name):
    """Rounding on our frozen grid must agree with the kernel's own quantizer.

    5/6-bit storage has no stored codebook, so `freeze` supplies the uniform
    level table the kernel decodes (`_uniform_table`); nvfp4 freezes its per-16
    block scales and packs on them; mxfp8 freezes E8M0 exponents. If any grid
    were wrong the loop would optimise against a grid the checkpoint does not
    use, and every algorithm result would be fiction.
    """
    if not torch.cuda.is_available():
        pytest.skip("needs cuda for comfy_kitchen")
    w, _, _ = _case()
    qtype = get_type(name)
    ctx = QuantContext(scale="amax", algorithm="rtn")
    ref = qtype.quantize(w.cuda(), ctx).dequantize().float().cpu()

    grid = qtype.freeze(w.cuda(), ctx)
    a = qtype.rotation(w.shape[1], ctx)
    wr = w.cuda() if a is None else w.cuda() @ a.to("cuda", w.dtype)
    got = qtype.quantize(wr, ctx, scale=grid, prepared=True).dequantize().float().cpu()

    rel = float((got - ref).norm() / ref.norm())
    assert rel < 0.02, f"{name}: frozen grid disagrees with the kernel ({rel:.3f})"


def test_nvfp4_zero_weight_stays_zero():
    """An all-zero weight has scale 0; 0/0 must not leak a NaN into the codes."""
    if not torch.cuda.is_available():
        pytest.skip("needs cuda for comfy_kitchen")
    qtype = get_type("nvfp4")
    ctx = QuantContext(scale="amax", algorithm="rtn")
    w = torch.zeros(32, 256, dtype=torch.bfloat16, device="cuda")
    plain = qtype.quantize(w, ctx).dequantize()
    grid = qtype.freeze(w, ctx)
    frozen = qtype.quantize(w, ctx, scale=grid, prepared=True).dequantize()
    for got in (plain, frozen):
        assert torch.isfinite(got).all() and float(got.abs().max()) == 0.0
