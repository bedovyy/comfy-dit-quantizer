"""Stage 3 tests: Hessian-weighted `scale: mse` (tr(dW H dW^T)) and dead-layer auto-guard."""
from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from ditquant.pipeline import _quantize
from ditquant.ptq.calibration import verify_bundle
from ditquant.ptq.hooks import HessianCollector
from ditquant.quant_type import get as get_type
from ditquant.quant_type.base import QuantContext
from ditquant.scale import mse as scale_mse


def test_hessian_weighted_mse_beats_unweighted_mse_under_anisotropic_H():
    """On anisotropic activations, H-weighted MSE strictly lowers `tr(dW H dW^T)` vs L2 MSE."""
    g = torch.Generator().manual_seed(9)
    n, k = 32, 64
    w = torch.randn(n, k, generator=g) * 0.05
    # Put outliers in low-importance columns (cols 32..63) while high-importance
    # columns (cols 0..31) have smaller magnitudes: unweighted MSE protects the
    # outliers (large scale), while H-weighted MSE clips them to protect cols 0..31.
    w[:, 32:] *= 4.0
    col_var = torch.cat([torch.full((32,), 50.0), torch.full((32,), 0.01)])
    H = torch.diag(col_var)

    def qd(x, s):
        return (x.float() / s.float()).round().clamp(-8, 7) * s.float()

    s_l2 = scale_mse(w, 7.0, qd, dim=1, H=None)
    s_h = scale_mse(w, 7.0, qd, dim=1, H=H)
    s_d = scale_mse(w, 7.0, qd, dim=1, H=col_var)
    assert torch.allclose(s_h, s_d)

    d_l2 = w - qd(w, s_l2.unsqueeze(-1))
    d_h = w - qd(w, s_h.unsqueeze(-1))
    err_l2 = float(((d_l2 @ H) * d_l2).sum())
    err_h = float(((d_h @ H) * d_h).sum())
    assert err_h < err_l2 * 0.7, (err_h, err_l2)

    # Scalar (dim=None) path too (e.g. FP8 / tensorwise INT8)
    s_l2_sc = scale_mse(w, 7.0, qd, dim=None, H=None)
    s_h_sc = scale_mse(w, 7.0, qd, dim=None, H=H)
    d_l2_s = w - qd(w, s_l2_sc)
    d_h_s = w - qd(w, s_h_sc)
    assert float(((d_h_s @ H) * d_h_s).sum()) < float(((d_l2_s @ H) * d_l2_s).sum()) * 0.7


@pytest.mark.gpu
def test_convrot_w4a4_hmse_beats_unweighted_mse_and_amax_under_ldlq():
    if not torch.cuda.is_available():
        pytest.skip("needs cuda")
    g = torch.Generator().manual_seed(17)
    n, k = 64, 256
    w = (torch.randn(n, k, generator=g) * 0.04).to(torch.bfloat16).cuda()
    spec = torch.cat([torch.full((64,), 10.0), torch.full((192,), 0.2)]).cuda()
    x = torch.randn(512, k, device="cuda") * spec
    H = (x.T @ x) / 512.0

    qt = get_type("convrot_w4a4")
    cfg = types.SimpleNamespace(
        calibration={
            "compute_dtype": "auto",
            "ptq": {"damp": 0.01, "block": 128, "carry": True, "actorder": False, "refit_channel": False},
            "gptaq": {"alpha": 1.0, "trust": True},
        }
    )

    def hrel(wq):
        d = (wq - w).float()
        return float(((d @ H * d).sum() / (w.float() @ H * w.float()).sum()).sqrt())

    q_amax = _quantize(w, qt, QuantContext(scale="amax", algorithm="ldlq"), "L", {"L": H}, cfg, "cuda", True).dequantize().float()
    q_hmse = _quantize(w, qt, QuantContext(scale="mse", algorithm="ldlq"), "L", {"L": H}, cfg, "cuda", True).dequantize().float()
    assert hrel(q_hmse) < hrel(q_amax), (hrel(q_hmse), hrel(q_amax))


def test_dead_layer_guard_keeps_unexercised_branch_and_fails_when_all_dead():
    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.live = nn.Linear(16, 16, bias=False)
            self.dormant = nn.Linear(16, 16, bias=False)

        def forward(self, x):
            return self.live(x)  # dormant branch never executed

    m = _Model()
    patcher = types.SimpleNamespace(model=m)
    shapes = {"live": (16, 16), "dormant": (16, 16)}

    # 1. Default allow_unseen=False still fails loudly
    c1 = HessianCollector(shapes, device="cpu")
    c1.attach(patcher)
    m(torch.randn(8, 16))
    with pytest.raises(RuntimeError, match="no activations captured"):
        c1.finish()

    # 2. allow_unseen=True drops only the dormant layer and records it
    c2 = HessianCollector(shapes, device="cpu")
    c2.attach(patcher)
    m(torch.randn(8, 16))
    H_packed = c2.finish_packed("fp32", allow_unseen=True)
    assert "live" in H_packed and "dormant" not in H_packed
    assert c2.unseen_layers == ["dormant"]

    # 3. If ALL layers are unseen (broken hook/sampler), still fails even with allow_unseen=True
    c3 = HessianCollector(shapes, device="cpu")
    c3.attach(patcher)
    with pytest.raises(RuntimeError, match="no activations captured"):
        c3.finish_packed("fp32", allow_unseen=True)

    # 4. verify_bundle accepts a manifest whose dormant layer is in `unseen`
    identity = {
        "source": {"sha256_16": "abc"},
        "arch": "arch1",
        "clip": None,
        "shapes": shapes,
    }
    meta = {
        "source": {"sha256_16": "abc"},
        "arch": "arch1",
        "clip": None,
        "layers": ["live"],
        "unseen": ["dormant"],
    }
    verify_bundle(meta, identity, quiet=True)
