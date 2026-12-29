"""Tests for FP32 rotation/return precision, Triton determinism, force_forward refcounting, alias bundles, Cholesky cache, and Freivalds FP64 fallback."""
from __future__ import annotations

import pytest
import torch

from ditquant.config import Config
from ditquant.pipeline import _group_by_canonical, _quantize
from ditquant.ptq import calibration, cumulative, hessian, hooks, kernels, stages
from ditquant.ptq.algo import base as algo_base
from ditquant.ptq.algo.gptaq import GPTAQ
from ditquant.ptq.algo.gptq import GPTQ
from ditquant.ptq.algo.ldlq import LDLQ
from ditquant.quant_type import QuantContext, get as get_qtype


class _Wrap:
    def __init__(self, model):
        self.model = model


# -- P0-a: FP32 rotation & return without BF16 round-trip ----------------------


def test_fp32_rotation_and_orig_dtype_preserved():
    g = torch.Generator().manual_seed(7)
    w_bf16 = (torch.randn(64, 256, generator=g) * 0.05).bfloat16()
    X = torch.randn(256, 256, generator=g) * 0.1
    H = X.T @ X

    cfg = Config(default="int8_tensorwise", algorithm="ldlq")
    qtype = get_qtype("int8_tensorwise")
    ctx = QuantContext(scale="amax", algorithm="ldlq")

    qt = _quantize(w_bf16, qtype, ctx, "blk.0.q", {"blk.0.q": H}, cfg, torch.device("cpu"), quiet=True)
    # Output params must preserve original checkpoint dtype (BF16), not FP32.
    assert qt._params.orig_dtype == torch.bfloat16
    assert qt.dequantize().dtype == torch.bfloat16

    # Compare against explicit FP32 reference: must match bit-for-bit.
    wr = qtype.rotate_weight(w_bf16, ctx)
    assert wr.dtype == torch.float32
    grid = qtype.freeze(wr, ctx, rotated=True)
    Hr = qtype.rotate_matrix(H, ctx)
    algo = LDLQ(weight_dtype=torch.bfloat16)
    wq_ref = algo.run(wr, grid, qtype, algo.prepare(wr, Hr))
    q_ref = (wq_ref / grid).round().clamp(-128, 127).to(torch.int8)
    assert torch.equal(qt._qdata, q_ref)


# -- P0-b: Triton PTQ kernel determinism (no cross-warp global race) -----------


@pytest.mark.gpu
@pytest.mark.skipif(not kernels.triton_available("cuda"), reason="needs CUDA + Triton")
def test_triton_ptq_block_is_bit_deterministic():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    w = torch.randn(256, 512, device=dev, dtype=torch.float32) * 0.05
    X = torch.randn(512, 512, device=dev, dtype=torch.float32) * 0.2
    H = X.T @ X
    dXXT = (torch.randn(512, 512, device=dev) * 0.01).T @ X

    qtype = get_qtype("int8_tensorwise")
    ctx = QuantContext(scale="amax", algorithm="gptq")
    grid = qtype.freeze(w, ctx, rotated=True)

    # GPTQ determinism
    g_alg = GPTQ(block=128, damp=0.01, carry=True)
    g_st = g_alg.prepare(w, H)
    g1 = g_alg.run(w, grid, qtype, g_st)
    g2 = g_alg.run(w, grid, qtype, g_st)
    assert torch.equal(g1, g2)

    # LDLQ determinism
    l_alg = LDLQ(block=128, damp=0.01)
    l_st = l_alg.prepare(w, H)
    l1 = l_alg.run(w, grid, qtype, l_st)
    l2 = l_alg.run(w, grid, qtype, l_st)
    assert torch.equal(l1, l2)

    # GPTAQ determinism
    a_alg = GPTAQ(block=128, damp=0.01, carry=True)
    a_st = a_alg.prepare(w, H, {"dXXT": dXXT, "grid_step": qtype.grid_step(grid)})
    a1 = a_alg.run(w, grid, qtype, a_st)
    a2 = a_alg.run(w, grid, qtype, a_st)
    assert torch.equal(a1, a2)


# -- P1-a: comfy_force_forward ref-counted hook safety -------------------------


def test_force_forward_refcounted_across_overlapping_hooks():
    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin1 = torch.nn.Linear(16, 16, bias=False)
            self.lin2 = torch.nn.Linear(16, 16, bias=False)
            self.lin2.comfy_force_forward = False

        def forward(self, x):
            return self.lin1(x) + self.lin2(x)

    raw = _Model()
    wrapped = _Wrap(raw)
    shapes = {"lin1": (16, 16), "lin2": (16, 16)}

    cap = hooks.NativeCapture(shapes)
    probe = stages.StageProbe(shapes)
    col = hooks.HessianCollector(shapes, device="cpu")

    assert not hasattr(raw.lin1, "comfy_force_forward")
    assert raw.lin2.comfy_force_forward is False

    cap.attach(wrapped)
    probe.attach(wrapped)
    col.attach(wrapped)
    assert raw.lin1.comfy_force_forward is True
    assert raw.lin2.comfy_force_forward is True

    # Detaching two of three still keeps force_forward enabled for the third.
    cap.detach()
    probe.detach()
    assert raw.lin1.comfy_force_forward is True
    assert raw.lin2.comfy_force_forward is True

    # Detaching the last restores exact prior state (absent on lin1, False on lin2).
    col.detach()
    assert not hasattr(raw.lin1, "comfy_force_forward")
    assert raw.lin2.comfy_force_forward is False


# -- P1-b: Alias-deduped bundles & Phase 1 Cholesky cache ----------------------


def test_bundle_alias_dedup_and_cholesky_cache(tmp_path, monkeypatch):
    class _Block(torch.nn.Module):
        def __init__(self, k=256):
            super().__init__()
            self.q = torch.nn.Linear(k, k, bias=False)
            self.k = torch.nn.Linear(k, k, bias=False)
            self.v = torch.nn.Linear(k, k, bias=False)
            self.o = torch.nn.Linear(k, k, bias=False)

        def forward(self, x):
            return self.o(self.q(x) + self.k(x) + self.v(x))

    torch.manual_seed(5)
    mod = _Wrap(_Block(256))
    x = torch.randn(32, 256)
    shapes = {n: (256, 256) for n in ("q", "k", "v", "o")}

    col = hooks.HessianCollector(shapes, device="cpu", dedup=True)
    col.attach(mod)
    mod.model(x)
    packed = col.finish_packed(dtype="fp32")

    p_bundle = tmp_path / "aliased.safetensors"
    hessian.save_bundle(p_bundle, dict(packed), {"layers": sorted(shapes)}, dtype="fp32")

    with hessian.load_bundle(p_bundle) as b:
        # Only 2 unique tensors stored on disk (one for q/k/v, one for o).
        assert len(b._stored) == 2
        assert len(b) == 4
        assert b.canonical("k") == b.canonical("q") == b.canonical("v")
        assert b.canonical("o") != b.canonical("q")
        assert torch.equal(b["q"], b["k"])
        assert torch.equal(b["q"], b["v"])

        # Grouping puts q/k/v consecutively even when o sits alphabetically between k and q.
        keys = ["k.weight", "o.weight", "q.weight", "v.weight"]
        ordered, counts = _group_by_canonical(keys, b)
        assert counts[b.canonical("k")] == 3
        assert ordered[:3] == ["k.weight", "q.weight", "v.weight"]
        assert ordered[3] == "o.weight"

        # Verify Phase 1 state_cache hits on k/q/v and calls LDLQ.prepare only once for the trio.
        calls = 0
        orig_prepare = LDLQ.prepare

        def counted_prepare(self, w, H, extra=None):
            nonlocal calls
            calls += 1
            return orig_prepare(self, w, H, extra)

        monkeypatch.setattr(LDLQ, "prepare", counted_prepare)

        cfg = Config(default="int8_tensorwise", algorithm="ldlq")
        qtype = get_qtype("int8_tensorwise")
        ctx = QuantContext(scale="amax", algorithm="ldlq")
        state_cache = {}
        outs_cached = {}
        for idx, layer in enumerate(("k", "q", "v", "o")):
            w = getattr(mod.model, layer).weight.detach().bfloat16()
            canon = b.canonical(layer)
            has_more = idx < 2
            outs_cached[layer] = _quantize(
                w, qtype, ctx, layer, b, cfg, torch.device("cpu"), quiet=True,
                state_cache=state_cache, canon_key=canon, cache_state=has_more,
            )
            if not has_more:
                state_cache.clear()

        assert calls == 2  # 1 for shared {k, q, v}, 1 for o!

        # Output must be bit-identical to uncached quantization.
        for layer in ("k", "q", "v", "o"):
            w = getattr(mod.model, layer).weight.detach().bfloat16()
            uncached = _quantize(w, qtype, ctx, layer, b, cfg, torch.device("cpu"), quiet=True)
            assert torch.equal(outs_cached[layer]._qdata, uncached._qdata)


def test_sum_bundles_and_merge_preserve_and_split_aliases(tmp_path):
    # Bundle 1 & 2 both alias a -> b; sum should preserve shared storage.
    v1 = torch.arange(1, 11, dtype=torch.float32)
    v2 = torch.arange(11, 21, dtype=torch.float32)
    p1 = tmp_path / "b1.safetensors"
    p2 = tmp_path / "b2.safetensors"
    pt1 = hessian.PackedTriangle(data=v1, scale=None, k=4)
    pt2 = hessian.PackedTriangle(data=v2, scale=None, k=4)
    hessian.save_bundle(p1, {"a": pt1, "b": pt1}, {"layers": ["a", "b"]}, dtype="fp32")
    hessian.save_bundle(p2, {"a": pt2, "b": pt2}, {"layers": ["a", "b"]}, dtype="fp32")

    summed = calibration._sum_bundles([p1, p2])
    assert summed["a"].data.data_ptr() == summed["b"].data.data_ptr()

    # Merge with a diverging update splits storage cleanly without mutating the sibling.
    div = {
        "a": hessian.PackedTriangle(data=torch.ones(10), scale=None, k=4),
        "b": hessian.PackedTriangle(data=torch.full((10,), 2.0), scale=None, k=4),
    }
    merged = cumulative.merge(summed, div)
    assert merged["a"].data.data_ptr() != merged["b"].data.data_ptr()
    assert torch.allclose(merged["a"].data, v1 + v2 + 1.0)
    assert torch.allclose(merged["b"].data, v1 + v2 + 2.0)


# -- P1-c: Freivalds Cholesky residual verification ----------------------------


def test_freivalds_rejects_bad_factor_and_triggers_fp64_fallback(monkeypatch):
    g = torch.Generator().manual_seed(11)
    X = torch.randn(64, 32, generator=g)
    H = (X.T @ X).float()

    # Good factor passes Freivalds
    A = H.clone()
    base = algo_base._diag_base(H)
    A.diagonal().add_(0.01 * base)
    L = torch.linalg.cholesky(A)
    ok, v = algo_base._freivalds_ok(A, L, base=base)
    assert ok and v is not None

    # Corrupted factor fails Freivalds
    L_bad = L.clone()
    L_bad[5, 2] += 10.0
    ok_bad, _ = algo_base._freivalds_ok(A, L_bad, base=base)
    assert not ok_bad

    # When FP32 Freivalds rejects, _damped_cholesky falls back to FP64 cleanly.
    orig_freiv = algo_base._freivalds_ok
    calls = {"fp32_reject": 0}

    def reject_once(A_in, L_in, inv=None, **kw):
        if L_in.dtype == torch.float32:
            calls["fp32_reject"] += 1
            return False, None
        return orig_freiv(A_in, L_in, inv=inv, **kw)

    monkeypatch.setattr(algo_base, "_freivalds_ok", reject_once)
    L_out = algo_base._damped_cholesky(H, damp=0.01, tries=5, force_fp64=False)
    assert calls["fp32_reject"] == 1
    assert L_out.dtype == torch.float64


def test_indefinite_hessian_error_reports_layer_and_diagnostics():
    # Diagonal is positive (mean=1.0), off-diagonal dominates beyond 100x damping.
    H = torch.eye(4, dtype=torch.float32)
    H[1, 0] = H[0, 1] = 1e6
    with pytest.raises(RuntimeError) as exc:
        algo_base._damped_cholesky(H, damp=0.01, tries=5, force_fp64=True, layer="layers.12.proj.o")
    msg = str(exc.value)
    assert "layers.12.proj.o:" in msg
    assert "Hessian stays indefinite after damping" in msg
    assert "K=4" in msg
    assert "mean_diag=" in msg
    assert "max_abs=1.000e+06" in msg
    assert "hessian_dtype: fp32" in msg

    # Off-diagonal NaN (finite diagonal passes _diag_base) flags nonfinite count.
    H_nan = torch.eye(4, dtype=torch.float32)
    H_nan[2, 1] = H_nan[1, 2] = float("nan")
    with pytest.raises(RuntimeError) as exc_nan:
        algo_base._upper_inverse_factor(
            H_nan, damp=0.01, tries=3, force_fp64=True, layer="layers.7.proj.qkv"
        )
    msg_nan = str(exc_nan.value)
    assert "layers.7.proj.qkv:" in msg_nan
    assert "nonfinite=2" in msg_nan
