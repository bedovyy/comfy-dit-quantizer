"""Tests for P2-a (W4A8 on-the-fly FP8 group scales) and P2-b-1 (Target-Shifted GPTAQ)."""
from __future__ import annotations

import types

import pytest
import torch

from ditquant.pipeline import _quantize
from ditquant.ptq.algo.base import hessian_factor
from ditquant.ptq.algo.gptaq import GPTAQ, asymmetric_target_shift
from ditquant.quant_type import get as get_type
from ditquant.quant_type.base import QuantContext
from ditquant.quant_type.w4a8 import _default_codebook, _pick_group_s_rel_fp8


def _correlated_case(n=48, k=256, tokens=512, seed=7, noise=0.08):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 0.04).to(torch.bfloat16)
    # Correlated activations (strong low-rank + isotropic) so error feedback matters.
    u = torch.randn(tokens, 8, generator=g) * 2.0
    v = torch.randn(8, k, generator=g)
    x = u @ v + torch.randn(tokens, k, generator=g) * 0.5
    xt = x + torch.randn(tokens, k, generator=g) * noise
    H = (xt.T @ xt) / tokens
    dXXT = ((x - xt).T @ xt) / tokens
    return w, x, xt, H, dXXT


def _hrel(w, wq, H):
    d = (wq - w).float()
    num = torch.einsum("ij,jk,ik->", d, H.float(), d)
    den = torch.einsum("ij,jk,ik->", w.float(), H.float(), w.float())
    return float((num / den.clamp_min(1e-30)).sqrt())


# ---- P2-a: W4A8 on-the-fly group s_rel + FP8 storage ----


def test_p2a_pick_group_s_rel_handles_zero_and_large_groups_without_underflow():
    """All-zero rows/groups must yield 0 FP8 scale (no uint8 underflow or NaN)."""
    w = torch.randn(16, 4, 16) * 0.05
    w[0, :, :] = 0.0  # entire row zero
    w[1, 2, :] = 0.0  # single group zero
    w[2, 0, :] = 1e3  # extreme outlier pushing FP8 to 448 clamp
    s_ch = (w.abs().amax(dim=(1, 2)) * 1.02 / 127.0).clamp(min=1e-8)

    for bits, uniform, lmax in [(4, False, 0), (6, True, 31)]:
        cb = _default_codebook(bits, w.device)
        s_fp8, s_f32 = _pick_group_s_rel_fp8(w, s_ch, cb, uniform=uniform, lmax=lmax)
        assert s_fp8.dtype == torch.float8_e4m3fn
        assert s_f32.dtype == torch.float32
        assert torch.isfinite(s_f32).all()
        assert torch.equal(s_fp8.float(), s_f32)
        assert float(s_f32[0].abs().max()) == 0.0
        assert float(s_f32[1, 2]) == 0.0


@pytest.mark.gpu
@pytest.mark.parametrize("policy", ["w3a8_int8", "asym_w4a8_int8", "w5a8_int8", "w6a8_int8"])
@pytest.mark.parametrize("algo_name", ["ldlq", "gptq", "gptaq"])
def test_p2a_w4a8_stores_fp8_s_rel_and_beats_rtn(policy, algo_name):
    if not torch.cuda.is_available():
        pytest.skip("needs cuda for comfy_kitchen")
    w, _x, _xt, H, dXXT = _correlated_case()
    qt = get_type(policy)
    ctx = QuantContext(scale="amax", algorithm=algo_name)
    cfg = types.SimpleNamespace(
        calibration={
            "damp": 0.01,
            "block": 128,
            "carry": True,
            "actorder": False,
            "alpha": 0.5,
            "trust": True,
            "refit_channel": False,
            "compute_dtype": "auto",
        }
    )
    extra = {"dXXT": dXXT} if algo_name == "gptaq" else None
    packed = _quantize(w.cuda(), qt, ctx, "layer", {"layer": H}, cfg, "cuda", True, extra)

    # Critical storage contract: s_rel MUST be float8_e4m3fn so ComfyUI fast GEMV activates.
    assert packed._params.scale.dtype == torch.float8_e4m3fn

    got = packed.dequantize().float().cpu()
    rtn = qt.quantize(w.cuda(), QuantContext(scale="amax", algorithm="rtn")).dequantize().float().cpu()
    assert torch.isfinite(got).all()
    if algo_name in ("ldlq", "gptq"):
        assert _hrel(w, got, H) < _hrel(w, rtn, H), (
            f"{policy}/{algo_name}: H-rel {_hrel(w, got, H):.4f} >= RTN {_hrel(w, rtn, H):.4f}"
        )


@pytest.mark.gpu
@pytest.mark.parametrize("algo_name", ["ldlq", "gptq"])
def test_p2a_on_the_fly_refit_improves_over_frozen_s_rel(algo_name):
    """On-the-fly group s_rel refitting must lower H-weighted error vs static frozen s_rel."""
    if not torch.cuda.is_available():
        pytest.skip("needs cuda for comfy_kitchen")
    w, _x, _xt, H, _d = _correlated_case(n=64, k=256, tokens=512, seed=11)
    qt = get_type("asym_w4a8_int8")
    ctx = QuantContext(scale="amax", algorithm=algo_name)

    wr = qt.rotate_weight(w.cuda(), ctx).float()
    Hr = qt.rotate_matrix(H.cuda(), ctx)
    from ditquant.ptq import algo as algo_mod

    alg = algo_mod.get(algo_name, damp=0.01, block=128, carry=True, actorder=False)
    state = alg.prepare(wr, Hr)

    # Frozen baseline (_on_the_fly=False)
    grid_frozen = qt.freeze(wr, ctx, rotated=True)
    grid_frozen["_on_the_fly"] = False
    wq_frozen = alg.run(wr, grid_frozen, qt, state)
    out_frozen = qt.quantize(wq_frozen, ctx, scale=grid_frozen, prepared=True).dequantize().float().cpu()

    # On-the-fly P2-a (_on_the_fly=True)
    grid_otfg = qt.freeze(wr, ctx, rotated=True)
    assert grid_otfg["_on_the_fly"] is True
    wq_otfg = alg.run(wr, grid_otfg, qt, state)
    out_otfg = qt.quantize(wq_otfg, ctx, scale=grid_otfg, prepared=True).dequantize().float().cpu()

    h_frozen = _hrel(w, out_frozen, H)
    h_otfg = _hrel(w, out_otfg, H)
    assert h_otfg <= h_frozen, f"{algo_name}: on-the-fly {h_otfg:.5f} > frozen {h_frozen:.5f}"


@pytest.mark.gpu
@pytest.mark.parametrize("policy", ["asym_w4a8_int8", "w6a8_int8"])
@pytest.mark.parametrize("algo_name", ["ldlq", "gptq", "gptaq"])
def test_p2a_triton_otfg_matches_pytorch_fallback(policy, algo_name, monkeypatch):
    """Triton fused 16-col on-the-fly path matches PyTorch fallback."""
    if not torch.cuda.is_available():
        pytest.skip("needs cuda")
    w, _x, _xt, H, dXXT = _correlated_case(n=32, k=256, tokens=256, seed=3)
    qt = get_type(policy)
    ctx = QuantContext(scale="amax", algorithm=algo_name)
    cfg = types.SimpleNamespace(
        calibration={
            "damp": 0.01,
            "block": 128,
            "carry": True,
            "actorder": False,
            "alpha": 0.5,
            "trust": True,
            "refit_channel": False,
            "compute_dtype": "auto",
        }
    )
    extra = {"dXXT": dXXT} if algo_name == "gptaq" else None

    monkeypatch.delenv("DITQUANT_DISABLE_TRITON", raising=False)
    q_tri = _quantize(w.cuda(), qt, ctx, "layer", {"layer": H}, cfg, "cuda", True, extra).dequantize().float().cpu()

    monkeypatch.setenv("DITQUANT_DISABLE_TRITON", "1")
    q_ref = _quantize(w.cuda(), qt, ctx, "layer", {"layer": H}, cfg, "cuda", True, extra).dequantize().float().cpu()

    h_tri, h_ref = _hrel(w, q_tri, H), _hrel(w, q_ref, H)
    assert abs(h_tri - h_ref) <= max(1e-3, 0.02 * h_ref), (h_tri, h_ref)


# ---- P2-b-1: Target-Shifted Asymmetric PTQ (GPTAQ) ----


@pytest.mark.parametrize("shape", [(16, 48), (64, 32)])
def test_p2b1_target_shift_matches_exact_normal_equation_both_shapes(shape):
    """Both N < K (no [K,K] shift matrix) and N >= K match `W + alpha * W C H^-1`."""
    n, k = shape
    g = torch.Generator().manual_seed(42)
    w = torch.randn(n, k, generator=g) * 0.2
    x = torch.randn(256, k, generator=g)
    xt = x + torch.randn(256, k, generator=g) * 0.1
    H = xt.T @ xt
    C = (x - xt).T @ xt
    U = hessian_factor(H, damp=0.01)
    Hinv = U.T @ U

    w_star, capped = asymmetric_target_shift(w, U, C, alpha=0.75, max_rel_shift=None)
    assert not capped
    expected = w + 0.75 * (w @ C @ Hinv)
    assert torch.allclose(w_star, expected, atol=1e-5, rtol=1e-5)


def test_p2b1_target_shift_caps_only_exceeding_rows_and_honors_grid_step():
    """Per-row L2 cap clamps exploding rows without crushing well-behaved rows."""
    g = torch.Generator().manual_seed(5)
    n, k = 8, 24
    w = torch.randn(n, k, generator=g) * 0.1
    H = torch.eye(k)
    U = torch.eye(k)
    C = torch.eye(k) * 0.8  # would shift every row by 0.8 * ||w_i||
    # Make row 0 tiny so grid_step cap doesn't bind it while relative cap does.
    w[0] *= 0.01

    w_star, capped = asymmetric_target_shift(w, U, C, alpha=1.0, max_rel_shift=0.35, grid_step=0.02)
    assert capped
    delta = w_star - w
    row_rel = delta.norm(dim=1) / w.norm(dim=1)
    assert float(row_rel.max()) <= 0.35 + 1e-5
    rms = delta.norm(dim=1) / (k ** 0.5)
    assert float(rms.max()) <= 0.5 * 0.02 + 1e-5


def test_p2b1_gptaq_supports_actorder_and_lowers_asymmetric_error():
    """Target-shifted GPTAQ works with `actorder=True` and lowers `||W_q X~ - W X||`."""
    g = torch.Generator().manual_seed(13)
    n, k, tokens = 48, 40, 1024
    w = torch.randn(n, k, generator=g) * 0.3
    x = torch.randn(tokens, k, generator=g)
    # Give columns different variances so actorder produces a non-trivial permutation.
    col_scale = torch.linspace(0.5, 3.0, k)
    x = x * col_scale
    xt = x + torch.randn(tokens, k, generator=g) * 0.25 * col_scale
    H = xt.T @ xt
    dXXT = (x - xt).T @ xt

    class _FakeInt8:
        def quantize_block(self, col, grid, index=None):
            return (col.float() / grid).round().clamp(-127, 127) * grid

    grid = 0.05
    alg_plain = GPTAQ(block=16, actorder=True, alpha=0.0)
    alg_shift = GPTAQ(block=16, actorder=True, alpha=1.0, trust=True)

    wq_plain = alg_plain.run(w, grid, _FakeInt8(), alg_plain.prepare(w, H, {"dXXT": dXXT}))
    wq_shift = alg_shift.run(w, grid, _FakeInt8(), alg_shift.prepare(w, H, {"dXXT": dXXT}))

    asym_plain = ((wq_plain @ xt.T) - (w @ x.T)).pow(2).mean().item()
    asym_shift = ((wq_shift @ xt.T) - (w @ x.T)).pow(2).mean().item()
    assert asym_shift < asym_plain, (asym_shift, asym_plain)
