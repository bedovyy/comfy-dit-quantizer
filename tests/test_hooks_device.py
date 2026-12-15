"""Where the Hessian accumulators live, and why it matters.

They used to always live on the host, so every layer pushed a k x k block over
PCIe on every forward pass and waited for it. On Anima that was 24.4s per
forward against 1.2s with the same accumulators on the GPU.
"""
import pytest
import torch

from ditquant.ptq import hooks


class _Net(torch.nn.Module):
    def __init__(self, k=8):
        super().__init__()
        self.lin = torch.nn.Linear(k, k, bias=False)

    def forward(self, x):
        return self.lin(x)


class _Pass(torch.nn.Module):
    """Accepts any width, so a mismatched input reaches the hook intact."""

    def forward(self, x):
        return x


class _Model:
    """Only the shape `resolve_modules` walks."""

    def __init__(self, k=8, module=None):
        self.model = module if module is not None else _Net(k)

    def to(self, device):
        self.model.to(device)
        return self


def test_the_host_path_still_computes_x_transpose_x():
    torch.manual_seed(0)
    x = torch.randn(16, 8)
    model = _Model()
    collector = hooks.HessianCollector({"lin": (8, 8)}, device="cpu")
    collector.attach(model)
    model.model(x)

    H = collector.finish()
    assert torch.allclose(H["lin"], x.T @ x)
    assert H["lin"].device.type == "cpu"
    assert collector.tokens["lin"] == 16


def test_an_input_of_the_wrong_width_is_not_recorded():
    holder = torch.nn.Module()
    holder.lin = _Pass()
    collector = hooks.HessianCollector({"lin": (8, 8)}, device="cpu")
    collector.attach(_Model(module=holder))
    holder.lin(torch.randn(4, 3))

    with pytest.raises(RuntimeError, match="no activations"):
        collector.finish()


def test_a_tight_host_budget_is_enforced_only_on_the_host(monkeypatch):
    monkeypatch.setattr(hooks, "_fits_vram", lambda need: False)
    with pytest.raises(RuntimeError, match="hessian"):
        hooks.HessianCollector({"lin": (64, 64)}, max_bytes=1024)


def test_without_cuda_the_accumulators_stay_on_the_host():
    collector = hooks.HessianCollector({"lin": (8, 8)})
    assert collector.device.type == ("cuda" if torch.cuda.is_available() else "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_gpu_path_ignores_the_host_budget(monkeypatch):
    monkeypatch.setattr(hooks, "_fits_vram", lambda need: True)
    collector = hooks.HessianCollector({"lin": (8, 8)}, max_bytes=1024)
    assert collector.device.type == "cuda"
    assert collector.H["lin"].device.type == "cuda"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_both_devices_agree_and_finish_returns_the_host():
    torch.manual_seed(0)
    x = torch.randn(32, 16)
    got = {}
    for device in ("cpu", "cuda"):
        model = _Model(16).to(device)
        collector = hooks.HessianCollector({"lin": (16, 16)}, device=device)
        collector.attach(model)
        model.model(x.to(device))
        got[device] = collector.finish()["lin"]
        assert got[device].device.type == "cpu"

    assert torch.allclose(got["cpu"], got["cuda"], rtol=1e-5, atol=1e-4)


def test_the_delta_is_taken_before_finish_clears_it():
    """`finish()` drops the accumulators, so the caller has to take them first.

    Sequential gptaq used to read `collector.dXXT` after `finish()`, which is
    None by then -- the whole correction was a TypeError away from working.
    """
    collector = hooks.HessianCollector({"lin": (4, 4)}, device="cpu",
                                       native={"lin": [torch.zeros(2, 4)]})
    collector.dXXT["lin"] += 2.0
    collector.tokens["lin"] = 2

    delta = collector.take_delta()
    assert float(delta["lin"].sum()) == 2.0 * 16
    assert collector.dXXT is None

    collector.finish()
    assert collector.take_delta() == {}


def test_one_pass_accumulates_h_and_delta_on_the_same_input():
    """GPTAQ's H is X_q^T X_q from the same pass that yields the delta.

    The collector is given the reference input captured in an earlier pass;
    a single forward then has to fill both H and dXXT on the input the layer
    really sees.
    """
    torch.manual_seed(0)
    x = torch.randn(16, 8)
    ref = x + 0.1 * torch.randn(16, 8)
    model = _Model(8)
    collector = hooks.HessianCollector(
        {"lin": (8, 8)}, device="cpu", native={"lin": [ref]}, delta_only=False
    )
    collector.attach(model)
    model.model(x)

    delta = collector.take_delta()["lin"]
    H = collector.finish()["lin"]
    assert torch.allclose(H, x.T @ x)
    assert torch.allclose(delta, (ref - x).T @ x)
