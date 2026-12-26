"""Scale search strategies: amax never clips, mse never loses to amax."""
import pytest
import torch

from ditquant import scale


def qd(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Symmetric int8 round trip with an already broadcastable scale."""
    return (x / s).round().clamp(-127, 127) * s


@pytest.fixture
def w():
    torch.manual_seed(0)
    return torch.randn(64, 128)


def test_amax_never_clips(w):
    s = scale.amax(w, 127.0, dim=1)
    assert torch.all(w.abs().amax(1) / s <= 127.0 + 1e-3)


def test_percentile_not_above_amax(w):
    s = scale.amax(w, 127.0, dim=1)
    p = scale.percentile(w, 127.0, dim=1)
    assert torch.all(p <= s + 1e-6)


def test_mse_not_worse_than_amax(w):
    s_amax = scale.amax(w, 127.0, dim=1).unsqueeze(-1)
    s_mse = scale.mse(w, 127.0, qd, dim=1).unsqueeze(-1)
    e_amax = (w - qd(w, s_amax)).pow(2).mean()
    e_mse = (w - qd(w, s_mse)).pow(2).mean()
    assert float(e_mse) <= float(e_amax) + 1e-9


def test_resolve_dispatch(w):
    assert scale.resolve(w, "amax", 127.0, dim=1).shape == (64,)


def test_resolve_rejects_unknown(w):
    with pytest.raises(ValueError):
        scale.resolve(w, "median", 127.0)


def test_percentile_is_deterministic_on_large_tensors():
    torch.manual_seed(7)
    w = torch.randn(1024, 1100)  # > 1 << 20 elements triggers subsampling
    s1 = scale.percentile(w, 127.0)
    s2 = scale.percentile(w, 127.0)
    assert torch.equal(s1, s2)

