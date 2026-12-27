"""Tests for NVFP4 4/6 + 126-candidate Triton MSE/Hessian sweep + OTF H_comp, and ConvRot W4A4 MSE."""
from __future__ import annotations

import types

import pytest
import torch

from ditquant.pipeline import _quantize
from ditquant.ptq.algo.base import hessian_factor
from ditquant.ptq.algo.ldlq import _unit_lower
from ditquant.ptq.kernels.nvfp4_sweep import (
    _nvfp4_sweep_diag_pytorch,
    _nvfp4_sweep_hessian_pytorch,
    _nvfp4_sweep_mse_pytorch,
    compensated_block_hessian_gptq,
    compensated_block_hessian_ldlq,
    extract_diag_blocks,
    nvfp4_sweep_diag,
    nvfp4_sweep_hessian,
    nvfp4_sweep_mse,
)
from ditquant.quant_type import get as get_type
from ditquant.quant_type.base import QuantContext


def _correlated_case(n=64, k=512, tokens=1024, seed=21):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 0.04).to(torch.bfloat16)
    # Power-law activation spectrum resembling real DiT layers.
    spec = 1.0 / (1.0 + torch.arange(k, dtype=torch.float32) / 16.0).sqrt()
    x = torch.randn(tokens, k, generator=g) * spec
    H = (x.T @ x) / tokens
    return w, H


def _hrel(w, wq, H):
    d = (wq - w).float()
    num = torch.einsum("ij,jk,ik->", d, H.float(), d)
    den = torch.einsum("ij,jk,ik->", w.float(), H.float(), w.float())
    return float((num / den.clamp_min(1e-30)).sqrt())


def test_compensated_block_hessians_match_exact_schur_complement():
    """Both GPTQ (U_gg^-1 U_gg^-T) and LDLQ (L_gg L_gg^T) match exact Schur complements."""
    g = torch.Generator().manual_seed(0)
    k = 64
    X = torch.randn(512, k, generator=g) @ (torch.randn(k, k, generator=g) * 0.1) + torch.randn(512, k, generator=g)
    H = (X.T @ X) / 512.0
    damp = 0.01 * H.diagonal().mean()
    Hd = H + torch.eye(k) * damp

    U = hessian_factor(H, 0.01)
    H_rem_g = Hd[16:, 16:]
    schur_g = H_rem_g[:16, :16] - H_rem_g[:16, 16:] @ torch.linalg.inv(H_rem_g[16:, 16:]) @ H_rem_g[16:, :16]
    got_g = compensated_block_hessian_gptq(U[16:32, 16:32])
    assert torch.allclose(got_g, schur_g, atol=1e-4, rtol=1e-4)

    Lu = _unit_lower(H, 0.01)
    H_rem_l = Hd[:48, :48]
    schur_l = H_rem_l[32:48, 32:48] - H_rem_l[32:48, :32] @ torch.linalg.inv(H_rem_l[:32, :32]) @ H_rem_l[:32, 32:48]
    got_l = compensated_block_hessian_ldlq(Lu[32:48, 32:48], Lu._ldlq_diag[32:48])
    assert torch.allclose(got_l, schur_l, atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
def test_nvfp4_triton_sweeps_match_pytorch_and_handle_zeros():
    if not torch.cuda.is_available():
        pytest.skip("needs cuda")
    w, H = _correlated_case(n=64, k=256)
    w = w.cuda()
    w[0, :] = 0.0  # all-zero row
    w[1, 16:32] = 0.0  # all-zero block
    H = H.cuda()
    s = w.abs().amax().float() / (256.0 * 6.0)
    Hb = extract_diag_blocks(H, 16)

    tri_m = nvfp4_sweep_mse(w, s)
    ref_m = _nvfp4_sweep_mse_pytorch(w, s, 16)
    assert torch.equal(tri_m, ref_m)
    assert float(tri_m[0].float().abs().max()) == 0.0
    assert float(tri_m[1, 1].float()) == 0.0

    tri_h = nvfp4_sweep_hessian(w, s, Hb)
    ref_h = _nvfp4_sweep_hessian_pytorch(w, s, Hb, 16)
    assert torch.equal(tri_h, ref_h)
    assert float(tri_h[0].float().abs().max()) == 0.0
    assert float(tri_h[1, 1].float()) == 0.0

    dv = H.diagonal()[:16].clamp_min(1e-6)
    tri_d = nvfp4_sweep_diag(w[:, :16], s, dv)
    ref_d = _nvfp4_sweep_diag_pytorch(w[:, :16], s, dv)
    assert torch.equal(tri_d, ref_d)
    assert float(tri_d[0].float()) == 0.0


@pytest.mark.gpu
def test_nvfp4_four_over_six_and_sweep_beat_legacy_on_rtn_and_ldlq():
    if not torch.cuda.is_available():
        pytest.skip("needs cuda")
    w, H = _correlated_case(n=64, k=256, seed=31)
    qt = get_type("nvfp4")
    cfg = types.SimpleNamespace(
        calibration={
            "compute_dtype": "auto",
            "ptq": {"damp": 0.01, "block": 128, "carry": True, "actorder": False, "refit_channel": False},
            "gptaq": {"alpha": 1.0, "trust": True},
        }
    )

    # RTN: 4/6 + 126-sweep beats legacy naive amax_16/6/s
    ctx_old_rtn = QuantContext(scale="amax", algorithm="rtn", options={"four_over_six": False, "scale_sweep": False})
    ctx_new_rtn = QuantContext(scale="amax", algorithm="rtn", options={"four_over_six": True, "scale_sweep": True})
    q_old_rtn = qt.quantize(w.cuda(), ctx_old_rtn).dequantize().float().cpu()
    q_new_rtn = qt.quantize(w.cuda(), ctx_new_rtn).dequantize().float().cpu()
    assert float((q_new_rtn - w.float()).norm()) < float((q_old_rtn - w.float()).norm())

    # LDLQ: 4/6 + Local-Hessian sweep + OTF H_comp beats legacy frozen LDLQ
    ctx_old_ptq = QuantContext(scale="amax", algorithm="ldlq", options={"four_over_six": False, "scale_sweep": False})
    ctx_new_ptq = QuantContext(scale="amax", algorithm="ldlq", options={"four_over_six": True, "scale_sweep": True})
    q_old_ptq = _quantize(w.cuda(), qt, ctx_old_ptq, "L", {"L": H}, cfg, "cuda", True).dequantize().float().cpu()
    q_new_ptq = _quantize(w.cuda(), qt, ctx_new_ptq, "L", {"L": H}, cfg, "cuda", True).dequantize().float().cpu()
    assert _hrel(w, q_new_ptq, H) < _hrel(w, q_old_ptq, H)
    assert float((q_new_ptq - w.float()).norm()) < float((q_old_ptq - w.float()).norm())


@pytest.mark.gpu
def test_convrot_w4a4_mse_beats_amax_on_rtn_and_ldlq():
    if not torch.cuda.is_available():
        pytest.skip("needs cuda")
    w, H = _correlated_case(n=64, k=256, seed=41)
    qt = get_type("convrot_w4a4")
    cfg = types.SimpleNamespace(
        calibration={
            "compute_dtype": "auto",
            "ptq": {"damp": 0.01, "block": 128, "carry": True, "actorder": False, "refit_channel": False},
            "gptaq": {"alpha": 1.0, "trust": True},
        }
    )

    q_amax_rtn = qt.quantize(w.cuda(), QuantContext(scale="amax", algorithm="rtn")).dequantize().float().cpu()
    q_mse_rtn = qt.quantize(w.cuda(), QuantContext(scale="mse", algorithm="rtn")).dequantize().float().cpu()
    assert float((q_mse_rtn - w.float()).norm()) < float((q_amax_rtn - w.float()).norm())

    q_amax_ldlq = _quantize(w.cuda(), qt, QuantContext(scale="amax", algorithm="ldlq"), "L", {"L": H}, cfg, "cuda", True).dequantize().float().cpu()
    q_mse_ldlq = _quantize(w.cuda(), qt, QuantContext(scale="mse", algorithm="ldlq"), "L", {"L": H}, cfg, "cuda", True).dequantize().float().cpu()
    assert _hrel(w, q_mse_ldlq, H) < _hrel(w, q_amax_ldlq, H)


def test_nvfp4_scales_and_four_over_six_requires_scale_sweep():
    """nvfp4 restricts scale to amax/none and falls back to 448 when scale_sweep is False."""
    from ditquant.config import parse
    from ditquant.quant_type.base import UnsupportedError
    from ditquant.quant_type.nvfp4 import F4_MAX, F8_MAX, F8_MAX_46

    qt = get_type("nvfp4")
    assert qt.scales == frozenset({"amax", "none"})

    # Fail-fast rejection of mse / percentile at check() and config.parse()
    for bad in ("mse", "percentile"):
        with pytest.raises(UnsupportedError, match="unavailable"):
            qt.check(QuantContext(scale=bad))
        with pytest.raises(UnsupportedError, match="unavailable"):
            parse({"scale": bad, "rules": [{"match": [""], "policy": "nvfp4"}]}, "t")

    # Both amax and none succeed and compute the identical global scale
    w = torch.randn(16, 32, generator=torch.Generator().manual_seed(7))
    ctx_amax = QuantContext(scale="amax")
    ctx_none = QuantContext(scale="none")
    qt.check(ctx_amax)
    qt.check(ctx_none)
    assert torch.equal(qt.make_scale(w, ctx_amax), qt.make_scale(w, ctx_none))

    # four_over_six=True only lowers maxval to 256*6 when scale_sweep=True
    assert qt._maxval(QuantContext(options={"scale_sweep": True, "four_over_six": True})) == F8_MAX_46 * F4_MAX
    assert qt._maxval(QuantContext(options={"scale_sweep": True, "four_over_six": False})) == F8_MAX * F4_MAX
    assert qt._maxval(QuantContext(options={"scale_sweep": False, "four_over_six": True})) == F8_MAX * F4_MAX
    assert qt._maxval(QuantContext(options={"scale_sweep": False})) == F8_MAX * F4_MAX
    assert qt.freeze_needs_hessian(QuantContext(options={"scale_sweep": True})) is True
    assert qt.freeze_needs_hessian(QuantContext(options={"scale_sweep": False})) is False

