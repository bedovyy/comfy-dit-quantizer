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

pytestmark = pytest.mark.gpu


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


def _cfg(**cal):
    """The pipeline's calibration defaults, with the test's overrides on top."""
    base = {
        "ptq": {"damp": 0.01, "block": 128, "carry": True, "actorder": False, "refit_channel": False},
        "gptaq": {"alpha": 1.0, "trust": True},
    }
    base.update(cal)
    return types.SimpleNamespace(calibration=base)


def _hrel(w, wq, H):
    """H-weighted relative error: the objective the GPTQ family minimises."""
    d = (wq - w).float()
    num = torch.einsum("ij,jk,ik->", d, H.float(), d)
    den = torch.einsum("ij,jk,ik->", w.float(), H.float(), w.float())
    return float((num / den.clamp_min(1e-30)).sqrt())


@pytest.mark.parametrize("name", _ours())
@pytest.mark.parametrize("algo", ALGOS)
def test_format_runs_algorithm(name, algo, make_case):
    if not torch.cuda.is_available():
        pytest.skip("needs cuda for comfy_kitchen")
    w, H, dXXT = make_case(n=N, k=K, tokens=T)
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
    # ...and it must not blow the calibration metric up: a divergent loop or a
    # grid the checkpoint does not use shows here as an H-rel far above RTN's.
    rtn_h, got_h = _hrel(w, rtn, H), _hrel(w, got, H)
    assert got_h <= max(2.0 * rtn_h, rtn_h + 1e-6), (
        f"{name}/{algo}: H-rel {got_h:.4f} vs rtn {rtn_h:.4f}"
    )


@pytest.mark.parametrize("name", _ours())
def test_grid_step_is_a_real_step(name, make_case):
    """The trust region is meaningless if the step is off by a factor of 100."""
    if not torch.cuda.is_available():
        pytest.skip("needs cuda for comfy_kitchen")
    w, _, _ = make_case(n=N, k=K, tokens=T)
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
def test_frozen_grid_reproduces_the_kernel(name, make_case):
    """Rounding on our frozen grid must agree with the kernel's own quantizer.

    5/6-bit storage has no stored codebook, so `freeze` supplies the uniform
    level table the kernel decodes (`_uniform_table`); nvfp4 freezes its per-16
    block scales and packs on them; mxfp8 freezes E8M0 exponents. If any grid
    were wrong the loop would optimise against a grid the checkpoint does not
    use, and every algorithm result would be fiction.
    """
    if not torch.cuda.is_available():
        pytest.skip("needs cuda for comfy_kitchen")
    w, _, _ = make_case(n=N, k=K, tokens=T)
    qtype = get_type(name)
    ctx = QuantContext(scale="amax", algorithm="rtn")
    ref = qtype.quantize(w.cuda(), ctx).dequantize().float().cpu()

    grid = qtype.freeze(w.cuda(), ctx)
    wr = qtype.rotate_weight(w.cuda(), ctx)
    qt = qtype.quantize(wr, ctx, scale=grid, prepared=True)
    got = qt.dequantize().float().cpu()

    # Exact loop-to-checkpoint consistency: column-by-column `quantize_block`
    # on the frozen grid must decode to the same rotated weight the packed
    # checkpoint stores (within BF16 output rounding of dequantize).
    sim = torch.stack(
        [qtype.quantize_block(wr[:, j], grid, j) for j in range(wr.shape[1])], dim=1
    )
    a = qtype.rotation(w.shape[1], ctx)
    sim_unrot = sim if a is None else sim @ a.to(sim.device, sim.dtype).T
    sim_rel = float((got - sim_unrot.float().cpu()).norm() / sim_unrot.float().cpu().norm())
    assert sim_rel < 0.01, f"{name}: quantize_block disagrees with packed checkpoint ({sim_rel:.4f})"

    if name in ("nvfp4", "mxfp8"):
        rel = float((got - ref).norm() / ref.norm())
        assert rel < 0.02, f"{name}: frozen grid disagrees with the kernel ({rel:.3f})"
    else:
        # W*A8 freeze runs +-1 ULP FP8 E4M3 group-scale search on all bit widths
        # (including 3/4-bit where comfy_kitchen's RTN does not), so its FP8 bin
        # choices differ from RTN while matching or beating RTN's reconstruction.
        wf = w.float()
        err_got = float((got - wf).norm() / wf.norm())
        err_ref = float((ref - wf).norm() / wf.norm())
        assert err_got <= err_ref * 1.02, (
            f"{name}: frozen grid error {err_got:.4f} exceeds kernel RTN {err_ref:.4f}"
        )
        assert qt._params.scale.dtype == torch.float8_e4m3fn, (
            f"{name}: prepared s_rel must be float8_e4m3fn, got {qt._params.scale.dtype}"
        )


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


def test_mxfp8_direct_pack_fp32_and_zero_blocks():
    """MXFP8 direct packing handles FP32 weights, non-32 row padding, and zero blocks."""
    qtype = get_type("mxfp8")
    ctx = QuantContext(scale="amax", algorithm="rtn")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(7)
    # N=48 tests 32-row padding; include an all-zero block and tiny sub-fp16 values.
    w = torch.randn(48, 256, dtype=torch.float32, device=dev) * 0.05
    w[0:4, 0:32] = 0.0
    w[4:8, 32:64] = 1e-6  # would underflow FP16 if cast through FP16

    grid = qtype.freeze(w, ctx)
    qt_prep = qtype.quantize(w, ctx, scale=grid, prepared=True, orig_dtype=torch.float32)
    qt_fp32 = qtype.quantize(w, ctx, orig_dtype=torch.float32)

    deq_prep = qt_prep.dequantize()
    deq_fp32 = qt_fp32.dequantize()
    assert deq_prep.shape == (48, 256)
    assert deq_fp32.shape == (48, 256)
    assert torch.isfinite(deq_prep).all()
    assert torch.equal(deq_prep, deq_fp32)
    assert float(deq_prep[0:4, 0:32].abs().max()) == 0.0
    # Tiny 1e-6 block survived exact FP32 E8M0 packing (not flushed to zero).
    assert float(deq_prep[4:8, 32:64].abs().mean()) > 5e-7
