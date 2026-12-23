"""Weight metrics and the activation-weighted error (no model needed)."""
import math

import pytest
import torch

from ditquant.metrics import compare, measure, weighted


def test_identical():
    torch.manual_seed(0)
    w = torch.randn(128, 64)
    m = compare(w, w.clone(), 8.0)
    assert m.cos == 1.0
    assert m.rel_fro == 0.0
    assert m.sqnr == float("inf")


def test_magnitude_error():
    w = torch.ones(64, 32)
    m = compare(w, w * 0.5, 4.0)
    assert m.rel_fro == pytest.approx(0.5, abs=1e-5)
    # cos only sees direction, so a uniform rescale leaves it at 1
    assert m.cos == 1.0


def test_direction_error():
    w = torch.randn(64, 32)
    m = compare(w, w + torch.randn_like(w), 4.0)
    assert m.cos < 1.0
    assert m.rel_fro > 0.0


def test_bits_passthrough():
    w = torch.randn(16, 8)
    assert compare(w, w, 4.5).bits == 4.5


def test_chunked_input():
    w = torch.randn(5000, 4)
    m = compare(w, w + 0.1, 8.0)
    assert m.rel_fro > 0.0
    assert m.cos < 1.0


# -- the activation-weighted error must equal the thing it claims to measure --


def test_weighted_matches_a_direct_forward_pass():
    torch.manual_seed(0)
    X = torch.randn(64, 32) * 0.5          # 64 activations of 32 inputs
    W = torch.randn(16, 32) * 0.1
    H = X.T @ X
    noise = torch.randn_like(W) * 0.01
    got = weighted(W, W + noise, H)
    want = ((noise @ X.T).norm() / (W @ X.T).norm()).item()
    assert math.isclose(got, want, rel_tol=1e-5)


def test_an_error_in_a_dead_channel_is_free():
    """A column the model never drives must not count, however wrong it is."""
    torch.manual_seed(0)
    X = torch.randn(32, 8)
    X[:, 3] = 0.0                           # input 3 never fires
    H = X.T @ X
    W = torch.randn(4, 8) * 0.1
    bad = W.clone()
    bad[:, 3] += 5.0                        # ...yet its weight is badly wrong
    assert weighted(W, bad, H) == pytest.approx(0.0, abs=1e-12)


def test_a_live_channel_is_not_free():
    torch.manual_seed(0)
    X = torch.randn(32, 8)
    H = X.T @ X
    W = torch.randn(4, 8) * 0.1
    bad = W.clone()
    bad[:, 0] += 0.5
    assert weighted(W, bad, H) > 0.1


def test_measure_leaves_w_err_at_zero_without_a_hessian():
    torch.manual_seed(0)
    W = torch.randn(8, 8)
    m = measure(W, W + 0.01, 8.0)
    assert m.w_err == 0.0
    assert "w_err" not in m.row()


def test_measure_reports_w_err_when_a_hessian_is_given():
    torch.manual_seed(0)
    X = torch.randn(16, 8)
    W = torch.randn(4, 8)
    m = measure(W, W + 0.01, 8.0, X.T @ X)
    assert m.w_err > 0
    assert "w_err=" in m.row()


def test_summary_includes_w_err_only_when_calibrated():
    from ditquant.metrics import summary

    torch.manual_seed(0)
    X = torch.randn(16, 8)
    W = torch.randn(4, 8)
    rtn_m = measure(W, W + 0.01, 8.0)
    cal_m = measure(W, W + 0.01, 8.0, X.T @ X)

    rtn_s = summary([("l0", rtn_m)])
    cal_s = summary([("l0", cal_m)])
    assert "w_err" not in rtn_s
    assert "mean_w_err=" in cal_s and "max_w_err=" in cal_s


def test_weighted_handles_fp16_nullspace_negative_roundoff():
    """Slightly negative tr(d H d^T) from FP16 Hessian round-off must clamp to 0.0."""
    W = torch.ones(4, 4)
    deq = W.clone()
    deq[:, 0] += 0.1
    # Indefinite tiny negative eigenvalue on channel 0 (simulates FP16 unpack noise).
    H = torch.diag(torch.tensor([-1e-6, 1.0, 1.0, 1.0]))
    assert weighted(W, deq, H) == 0.0
