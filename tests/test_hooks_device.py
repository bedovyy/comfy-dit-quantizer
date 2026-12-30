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
        self.lin = torch.torch.nn.Linear(k, k, bias=False)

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


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_gpu_path_ignores_the_host_budget(monkeypatch):
    monkeypatch.setattr(hooks, "_fits_vram", lambda need: True)
    collector = hooks.HessianCollector({"lin": (8, 8)}, max_bytes=1024)
    assert collector.device.type == "cuda"
    assert collector.H["lin"].device.type == "cuda"


@pytest.mark.gpu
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

    # TF32 (hooks._tf32) rounds the GPU products to 10-bit mantissas; the
    # error is measured against the matrix scale because small entries cancel
    # down from large products.
    scale = float(got["cpu"].abs().max())
    assert torch.allclose(got["cpu"], got["cuda"], rtol=5e-4, atol=5e-4 * scale)


def test_small_chunks_give_the_same_hessian():
    torch.manual_seed(0)
    x = torch.randn(32, 8)
    model = _Model()
    # 4 bytes * 8 wide = 32 bytes a row; 64 bytes is two rows per chunk.
    collector = hooks.HessianCollector({"lin": (8, 8)}, device="cpu", chunk_bytes=64)
    collector.attach(model)
    model.model(x)

    H = collector.finish()
    assert torch.allclose(H["lin"], x.T @ x, rtol=1e-5, atol=1e-4)
    assert collector.tokens["lin"] == 32


def test_the_delta_survives_chunking():
    torch.manual_seed(0)
    x = torch.randn(16, 8)
    ref = x + 0.1 * torch.randn(16, 8)
    model = _Model(8)
    collector = hooks.HessianCollector(
        {"lin": (8, 8)}, device="cpu", native={"lin": [ref]}, chunk_bytes=32
    )
    collector.attach(model)
    model.model(x)

    delta = collector.take_delta()["lin"]
    H = collector.finish()["lin"]
    assert torch.allclose(H, x.T @ x, rtol=1e-5, atol=1e-4)
    assert torch.allclose(delta, (ref - x).T @ x, rtol=1e-5, atol=1e-4)


def test_tf32_is_on_only_inside_the_matmul(monkeypatch):
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    with hooks._tf32(torch.device("cuda")):
        assert torch.backends.cuda.matmul.allow_tf32 is True
    assert torch.backends.cuda.matmul.allow_tf32 is False
    with hooks._tf32(torch.device("cpu")):
        assert torch.backends.cuda.matmul.allow_tf32 is False


def test_dynamic_vram_lets_the_accumulators_use_most_of_the_free_vram(monkeypatch):
    monkeypatch.setattr(hooks, "_free_vram", lambda: 30 << 30)
    monkeypatch.setattr(hooks, "_dynamic_vram", lambda: False)
    assert hooks.gpu_budget() == 15 << 30
    # Weights that will be loaded during sampling come out before the half.
    assert hooks.gpu_budget(reserve=10 << 30) == 10 << 30
    assert not hooks._fits_vram(20 << 30)

    monkeypatch.setattr(hooks, "_dynamic_vram", lambda: True)
    assert hooks.gpu_budget() == (30 << 30) - hooks.ACCUMULATOR_RESERVE
    assert hooks._fits_vram(20 << 30)

    monkeypatch.setattr(hooks, "_free_vram", lambda: None)
    assert hooks.gpu_budget() is None
    assert not hooks._fits_vram(1)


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


def test_pause_malloc_graph_wraps_hook_allocations(monkeypatch):
    """Hook body must pause ComfyUI's aimdo malloc_graph when active."""
    import sys
    import types
    from contextlib import contextmanager

    events: list[str] = []

    @contextmanager
    def fake_pause():
        events.append("pause")
        try:
            yield
        finally:
            events.append("resume")

    fake_mp = types.ModuleType("comfy.model_prefetch")
    fake_mp.pause_malloc_graph = fake_pause
    fake_comfy = sys.modules.get("comfy") or types.ModuleType("comfy")
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_prefetch", fake_mp)
    monkeypatch.setattr(fake_comfy, "model_prefetch", fake_mp, raising=False)

    model = _Model(8)
    collector = hooks.HessianCollector({"lin": (8, 8)}, device="cpu")
    collector.attach(model)
    model.model(torch.randn(4, 8))
    collector.finish()
    assert events == ["pause", "resume"]

    events.clear()
    cap = hooks.NativeCapture({"lin": (8, 8)})
    cap.attach(model)
    model.model(torch.randn(4, 8))
    cap.finish()
    assert events == ["pause", "resume"]


def test_free_vram_counts_cached_blocks_and_evictable_vbars(monkeypatch):
    """Multi-pass DynamicVRAM calibration must count evictable VBARs as free."""
    import sys
    import types

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (3 << 30, 32 << 30))
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda: {
            "reserved_bytes.all.current": 5 << 30,
            "active_bytes.all.current": 3 << 30,
        },
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    fake_mv = types.ModuleType("comfy_aimdo.model_vbar")
    fake_mv.vbars_analyze = lambda dev=None: 20 << 30
    fake_aimdo = sys.modules.get("comfy_aimdo") or types.ModuleType("comfy_aimdo")
    monkeypatch.setitem(sys.modules, "comfy_aimdo", fake_aimdo)
    monkeypatch.setitem(sys.modules, "comfy_aimdo.model_vbar", fake_mv)
    monkeypatch.setattr(fake_aimdo, "model_vbar", fake_mv, raising=False)

    # Without DynamicVRAM: raw free (3 GiB) + PyTorch cached slack (2 GiB) = 5 GiB
    monkeypatch.setattr(hooks, "_dynamic_vram", lambda: False)
    assert hooks._free_vram() == 5 << 30

    # With DynamicVRAM: also includes evictable VBAR pages (+20 GiB = 25 GiB)
    monkeypatch.setattr(hooks, "_dynamic_vram", lambda: True)
    assert hooks._free_vram() == 25 << 30


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_inference_mode_dedup_zero_probe_and_divergence_amax():
    """Steady-state inference_mode dedup skips GPU probes while preserving exact H and input_amax on divergence."""
    import types

    class _SharedSiblings(torch.nn.Module):
        def __init__(self, k=64):
            super().__init__()
            self.q = torch.nn.Linear(k, k, bias=False)
            self.k = torch.nn.Linear(k, k, bias=False)
            self.v = torch.nn.Linear(k, k, bias=False)

        def forward(self, x, alt_k=None):
            return self.q(x) + self.k(x if alt_k is None else alt_k) + self.v(x)

    torch.manual_seed(7)
    net = _SharedSiblings(64).cuda().to(torch.bfloat16).eval()
    patcher = types.SimpleNamespace(model=net)
    shapes = {"q": (64, 64), "k": (64, 64), "v": (64, 64)}

    col_dedup = hooks.HessianCollector(shapes, device="cuda", dedup=True)
    col_ref = hooks.HessianCollector(shapes, device="cuda", dedup=False)
    col_dedup.attach(patcher)
    col_ref.attach(patcher)

    batches = [torch.randn(32, 64, device="cuda", dtype=torch.bfloat16) * (i + 1) for i in range(5)]
    alt_k = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16) * 9.0
    with torch.inference_mode():
        for i, x in enumerate(batches):
            net(x, alt_k=(alt_k if i == 3 else None))

    H_dedup = col_dedup.finish()
    H_ref = col_ref.finish()
    for name in shapes:
        assert torch.allclose(H_dedup[name], H_ref[name], atol=1e-5, rtol=1e-5)
        assert col_dedup.input_amax[name] == pytest.approx(col_ref.input_amax[name], rel=1e-6)


def test_cpu_dedup_divergence_and_zero_token_amax():
    """CPU regression test for alias divergence input_amax and 0-token step handling."""
    import types

    class _SharedSiblings(torch.nn.Module):
        def __init__(self, k=32):
            super().__init__()
            self.q = torch.nn.Linear(k, k, bias=False)
            self.k = torch.nn.Linear(k, k, bias=False)
            self.v = torch.nn.Linear(k, k, bias=False)

        def forward(self, x, alt_k=None):
            return self.q(x) + self.k(x if alt_k is None else alt_k) + self.v(x)

    torch.manual_seed(13)
    net = _SharedSiblings(32).eval()
    patcher = types.SimpleNamespace(model=net)
    shapes = {"q": (32, 32), "k": (32, 32), "v": (32, 32)}

    col_d = hooks.HessianCollector(shapes, device="cpu", dedup=True)
    col_r = hooks.HessianCollector(shapes, device="cpu", dedup=False)
    col_d.attach(patcher)
    col_r.attach(patcher)

    x0 = torch.randn(16, 32)
    x1 = torch.randn(16, 32) * 3.0
    x_empty = torch.empty(0, 32)
    x_empty_alt = torch.empty(0, 32)
    x2_alt = torch.randn(16, 32) * 7.0
    with torch.inference_mode():
        net(x0)
        net(x1)
        # 0-token step where alias receives a distinct 0-token tensor must not lose x1 amax
        net(x_empty, alt_k=x_empty_alt)
        net(x0, alt_k=x2_alt)

    Hd = col_d.finish()
    Hr = col_r.finish()
    for name in shapes:
        assert torch.allclose(Hd[name], Hr[name], atol=1e-5, rtol=1e-5)
        assert col_d.input_amax[name] == pytest.approx(col_r.input_amax[name], rel=1e-6)
