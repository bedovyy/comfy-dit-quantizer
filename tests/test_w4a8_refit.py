"""Tests for Triton-fused W4A8 fit_group (D_jj-weighted) and refit_channel modes."""
from __future__ import annotations

import types

import pytest
import torch

from ditquant.config import ConfigError, normalize_refit_channel, parse
from ditquant.pipeline import _quantize
from ditquant.ptq.kernels.w4a8_fit import w4a8_fit_group_triton
from ditquant.quant_type import get as get_type
from ditquant.quant_type.base import QuantContext, compute_channel_refit
from ditquant.quant_type.w4a8 import _default_codebook, _pick_group_s_rel_fp8


def test_refit_channel_config_validation():
    assert normalize_refit_channel(False) is None
    assert normalize_refit_channel(None) is None
    assert normalize_refit_channel(True) == "ls"
    assert normalize_refit_channel("ls") == "ls"
    assert normalize_refit_channel("energy") == "energy"
    assert normalize_refit_channel("unit_gain") == "unit_gain"

    for mode in (False, True, "ls", "energy", "unit_gain"):
        cfg = parse({"calibration": {"ptq": {"refit_channel": mode}}}, "t")
        assert cfg.calibration["ptq"]["refit_channel"] == mode

    for bad in ("yes", "mse", 1):
        with pytest.raises(ConfigError, match="refit_channel"):
            parse({"calibration": {"ptq": {"refit_channel": bad}}}, "t")


def test_compute_channel_refit_modes_satisfy_exact_identities():
    """ls minimizes H-MSE, energy matches <q,q>_H == <w,w>_H, unit_gain matches <q,w>_H == <w,w>_H."""
    g = torch.Generator().manual_seed(7)
    n, k = 32, 64
    w = torch.randn(n, k, generator=g) * 0.2
    # Simulate shrunk noisy quantization (0.85x scale + orthogonal noise).
    wq = 0.85 * w + torch.randn(n, k, generator=g) * 0.04
    X = torch.randn(256, k, generator=g)
    H = (X.T @ X) / 256.0

    def inner(a, b):
        return (a * (H @ b.T).T).sum(dim=1)

    ww = inner(w, w)
    wq_ls, mul_ls = compute_channel_refit(w, wq, H, mode="ls")
    wq_en, mul_en = compute_channel_refit(w, wq, H, mode="energy")
    wq_ug, mul_ug = compute_channel_refit(w, wq, H, mode="unit_gain")

    # Energy match: <q_en, q_en>_H == <w, w>_H
    assert torch.allclose(inner(wq_en, wq_en), ww, atol=1e-4, rtol=1e-4)
    # Unit gain: <q_ug, w>_H == <w, w>_H
    assert torch.allclose(inner(wq_ug, w), ww, atol=1e-4, rtol=1e-4)
    # Ordering: ls <= energy <= unit_gain (geometric mean identity)
    assert bool((mul_ls <= mul_en + 1e-5).all())
    assert bool((mul_en <= mul_ug + 1e-5).all())
    # LS has strictly lowest H-weighted MSE among the three.
    err_ls = inner(wq_ls - w, wq_ls - w).sum()
    err_en = inner(wq_en - w, wq_en - w).sum()
    err_ug = inner(wq_ug - w, wq_ug - w).sum()
    assert err_ls <= err_en <= err_ug


@pytest.mark.gpu
@pytest.mark.parametrize("bits,uniform,lmax", [(3, False, 0), (4, False, 0), (5, True, 15), (6, True, 31)])
def test_w4a8_fit_group_triton_matches_pytorch_with_col_weight(bits, uniform, lmax):
    if not torch.cuda.is_available():
        pytest.skip("needs cuda")
    g = torch.Generator().manual_seed(bits * 17)
    wg = (torch.randn(128, 16, generator=g) * 0.05).cuda()
    wg[0] = 0.0
    sch = (wg.abs().amax(dim=1) * 1.02 / 127.0).clamp(min=1e-8)
    cb = _default_codebook(bits, wg.device)
    cw = (torch.rand(16, generator=g) * 5.0 + 0.1).cuda()

    ref_fp8, ref_f32 = _pick_group_s_rel_fp8(wg, sch, cb, uniform=uniform, lmax=lmax, col_weight=cw)
    out_f32 = torch.zeros(128, 4, device="cuda", dtype=torch.float32)
    out_fp8 = torch.zeros(128, 4, device="cuda", dtype=torch.float8_e4m3fn)
    ok = w4a8_fit_group_triton(wg, sch, cb, out_f32, out_fp8, 2, uniform=uniform, lmax=lmax, col_weight=cw)
    assert ok
    assert float(out_f32[0, 2]) == 0.0
    assert float((out_fp8[:, 2] == ref_fp8).float().mean()) >= 0.99
    assert torch.allclose(out_f32[:, 2], ref_f32, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("policy", ["asym_w4a8_int8", "convrot_w4a4", "int8_tensorwise"])
@pytest.mark.parametrize("mode", ["ls", "energy", "unit_gain"])
def test_pipeline_refit_channel_modes_run_across_rowwise_formats(policy, mode):
    if not torch.cuda.is_available():
        pytest.skip("needs cuda")
    g = torch.Generator().manual_seed(55)
    w = (torch.randn(48, 256, generator=g) * 0.04).to(torch.bfloat16).cuda()
    x = torch.randn(512, 256, generator=g).cuda()
    H = (x.T @ x) / 512.0
    qt = get_type(policy)
    ctx = QuantContext(scale="amax", algorithm="ldlq")
    cfg = types.SimpleNamespace(
        calibration={
            "compute_dtype": "auto",
            "ptq": {"damp": 0.01, "block": 128, "carry": True, "actorder": False, "refit_channel": mode},
            "gptaq": {"alpha": 1.0, "trust": True},
        }
    )
    out = _quantize(w, qt, ctx, "L", {"L": H}, cfg, "cuda", True).dequantize().float()
    assert out.shape == w.shape and torch.isfinite(out).all()


def test_refit_channel_reuses_state_cache_bit_exact_on_siblings():
    """Sibling layers with identical canonical H reuse Cholesky state + H_rot under refit_channel."""
    torch.manual_seed(99)
    n, k = 64, 256
    w1 = (torch.randn(n, k) * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(n, k) * 0.05).to(torch.bfloat16)
    x = torch.randn(512, k)
    H = (x.T @ x) / 512.0

    class _CountingHess:
        def __init__(self, mat):
            self.mat = mat
            self.loads = 0

        def canonical(self, layer):
            return "shared_owner"

        def get(self, layer):
            self.loads += 1
            return self.mat.clone()

    qt = get_type("int8_tensorwise")
    ctx = QuantContext(scale="mse", algorithm="ldlq", options={"convrot": True, "per_channel": True})
    cfg = types.SimpleNamespace(
        calibration={
            "compute_dtype": "auto",
            "ptq": {"damp": 0.01, "block": 64, "carry": True, "actorder": True, "refit_channel": "ls"},
            "gptaq": {"alpha": 1.0, "trust": True},
        }
    )

    hess_cached = _CountingHess(H)
    cache: dict = {}
    q1_cached = _quantize(
        w1, qt, ctx, "b.0.q", hess_cached, cfg, torch.device("cpu"), True,
        state_cache=cache, canon_key="shared_owner", cache_state=True,
    )
    q2_cached = _quantize(
        w2, qt, ctx, "b.0.k", hess_cached, cfg, torch.device("cpu"), True,
        state_cache=cache, canon_key="shared_owner", cache_state=False,
    )
    # Second sibling must hit state_cache (only 1 Hessian load, not 2) and store H_rot.
    assert hess_cached.loads == 1
    assert "H_rot" in cache

    hess_ref = _CountingHess(H)
    q1_ref = _quantize(
        w1, qt, ctx, "b.0.q", hess_ref, cfg, torch.device("cpu"), True,
        state_cache=None, canon_key="shared_owner", cache_state=False,
    )
    q2_ref = _quantize(
        w2, qt, ctx, "b.0.k", hess_ref, cfg, torch.device("cpu"), True,
        state_cache=None, canon_key="shared_owner", cache_state=False,
    )
    assert hess_ref.loads == 2

    assert torch.equal(q1_cached.dequantize(), q1_ref.dequantize())
    assert torch.equal(q2_cached.dequantize(), q2_ref.dequantize())
