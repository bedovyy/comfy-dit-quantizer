"""PTQ kernel and dedup tests: Triton packed SYRK, FP32 precision safety,
shared-input Copy-on-Divergence dedup, packed bundle/merge & GPU unpack,
and Triton fused GPTQ / LDLQ / GPTAQ block kernels."""
from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from ditquant.pipeline import _quantize  # noqa: E402
from ditquant.ptq import calibration, cumulative, hessian, hooks, kernels  # noqa: E402
from ditquant.quant_type import get as get_type  # noqa: E402
from ditquant.quant_type.base import QuantContext  # noqa: E402


class _Wrap:
    def __init__(self, m):
        self.model = m


# -- Shared-input Copy-on-Divergence deduplication (CPU & GPU) ------------------


def test_shared_input_dedup_aliases_qkv_and_matches_exact():
    class _QKV(torch.nn.Module):
        def __init__(self, k=32):
            super().__init__()
            self.q = torch.nn.Linear(k, k, bias=False)
            self.k = torch.nn.Linear(k, k, bias=False)
            self.v = torch.nn.Linear(k, k, bias=False)
            self.o = torch.nn.Linear(k, k, bias=False)

        def forward(self, x):
            return self.o(self.q(x) + self.k(x) + self.v(x))

    torch.manual_seed(0)
    mod = _Wrap(_QKV(32))
    shapes = {"q": (32, 32), "k": (32, 32), "v": (32, 32), "o": (32, 32)}
    col = hooks.HessianCollector(shapes, device="cpu", dedup=True)
    col.attach(mod)
    xs = [torch.randn(16, 32) for _ in range(3)]
    for x in xs:
        mod.model(x)
    assert col.aliased_layers == 2
    assert col.dedup_hits == 6  # k and v skipped across all 3 steps
    assert len(col.H) == 2      # only q and o allocated accumulators!
    H = col.finish()
    ref_x = sum(x.T @ x for x in xs)
    for name in ("q", "k", "v"):
        assert torch.allclose(H[name], ref_x, atol=1e-5)
    # Finished dense tensors are independent copies (mutating one does not mutate another)
    H["q"].zero_()
    assert float(H["k"].abs().max()) > 0.0


def test_shared_input_copy_on_divergence_when_inputs_split_later():
    """If k shares x on step 0 and receives a different input on step 1, CoD
    splits k out cleanly without corrupting either q or k."""
    class _Branch(torch.nn.Module):
        def __init__(self, k=16):
            super().__init__()
            self.a = torch.nn.Linear(k, k, bias=False)
            self.b = torch.nn.Linear(k, k, bias=False)

        def forward(self, x, y=None):
            return self.a(x) + self.b(x if y is None else y)

    torch.manual_seed(1)
    mod = _Wrap(_Branch(16))
    shapes = {"a": (16, 16), "b": (16, 16)}
    col = hooks.HessianCollector(shapes, device="cpu", dedup=True)
    col.attach(mod)

    x0 = torch.randn(12, 16)
    x1 = torch.randn(12, 16)
    y1 = torch.randn(12, 16)
    mod.model(x0)         # step 0: shared -> b aliases a
    assert col.aliased_layers == 1
    mod.model(x1, y1)     # step 1: diverged -> CoD detaches b
    assert col.aliased_layers == 0
    H = col.finish()

    assert torch.allclose(H["a"], x0.T @ x0 + x1.T @ x1, atol=1e-5)
    assert torch.allclose(H["b"], x0.T @ x0 + y1.T @ y1, atol=1e-5)


def test_shared_input_handles_skipped_alias_and_inplace_mutation():
    class _Skip(torch.nn.Module):
        def __init__(self, k=16):
            super().__init__()
            self.a = torch.nn.Linear(k, k, bias=False)
            self.b = torch.nn.Linear(k, k, bias=False)

        def forward(self, x, run_b=True, mutate=False):
            out = self.a(x)
            if mutate:
                x.add_(1.0)
            if run_b:
                out = out + self.b(x)
            return out

    torch.manual_seed(2)
    # 1. Skipped step on alias b: a runs steps 0, 1, 2; b runs steps 0, 2 only.
    mod = _Wrap(_Skip(16))
    col = hooks.HessianCollector({"a": (16, 16), "b": (16, 16)}, device="cpu", dedup=True)
    col.attach(mod)
    x0, x1, x2 = torch.randn(8, 16), torch.randn(8, 16), torch.randn(8, 16)
    mod.model(x0, run_b=True)
    mod.model(x1, run_b=False)
    mod.model(x2, run_b=True)
    H = col.finish()
    assert torch.allclose(H["a"], x0.T @ x0 + x1.T @ x1 + x2.T @ x2, atol=1e-5)
    assert torch.allclose(H["b"], x0.T @ x0 + x2.T @ x2, atol=1e-5)

    # 2. In-place mutation of x between a and b: _version changes -> no false alias!
    col2 = hooks.HessianCollector({"a": (16, 16), "b": (16, 16)}, device="cpu", dedup=True)
    col2.attach(mod)
    xm = torch.randn(8, 16)
    before = xm.clone()
    mod.model(xm, run_b=True, mutate=True)
    assert col2.aliased_layers == 0
    H2 = col2.finish()
    assert torch.allclose(H2["a"], before.T @ before, atol=1e-5)
    assert torch.allclose(H2["b"], (before + 1.0).T @ (before + 1.0), atol=1e-5)

    # 3. Same checks inside torch.inference_mode() (no _version counter!)
    with torch.inference_mode():
        col3 = hooks.HessianCollector({"a": (16, 16), "b": (16, 16)}, device="cpu", dedup=True)
        col3.attach(mod)
        xi = torch.randn(8, 16)
        mod.model(xi, run_b=True, mutate=False)
        assert col3.aliased_layers == 1
        H3 = col3.finish()
        assert torch.allclose(H3["a"], xi.T @ xi, atol=1e-5)
        assert torch.allclose(H3["b"], xi.T @ xi, atol=1e-5)

        col4 = hooks.HessianCollector({"a": (16, 16), "b": (16, 16)}, device="cpu", dedup=True)
        col4.attach(mod)
        xi2 = torch.randn(8, 16)
        before2 = xi2.clone()
        mod.model(xi2, run_b=True, mutate=True)
        assert col4.aliased_layers == 0
        H4 = col4.finish()
        assert torch.allclose(H4["a"], before2.T @ before2, atol=1e-5)
        assert torch.allclose(H4["b"], (before2 + 1.0).T @ (before2 + 1.0), atol=1e-5)

    # 4. Alias skips the FINAL step before finish() / finish_packed() -> rewind still flushes.
    for use_packed in (False, True):
        col5 = hooks.HessianCollector({"a": (16, 16), "b": (16, 16)}, device="cpu", dedup=True)
        col5.attach(mod)
        mod.model(x0, run_b=True)
        assert col5.aliased_layers == 1
        assert col5.pending_rewinds == 0  # released once all aliases caught up
        mod.model(x1, run_b=False)
        assert col5.pending_rewinds == 1  # held only while alias lags
        if use_packed:
            P = col5.finish_packed("fp32")
            Ha = hessian.unpack(P["a"].data)
            Hb = hessian.unpack(P["b"].data)
        else:
            H5 = col5.finish()
            Ha, Hb = H5["a"], H5["b"]
        assert torch.allclose(Ha, x0.T @ x0 + x1.T @ x1, atol=1e-5)
        assert torch.allclose(Hb, x0.T @ x0, atol=1e-5)

    # 5. Non-contiguous 3-D shared input deduplicates AND releases rewind immediately.
    col6 = hooks.HessianCollector({"a": (16, 16), "b": (16, 16)}, device="cpu", dedup=True)
    col6.attach(mod)
    x3d = torch.randn(2, 16, 4).transpose(1, 2)  # non-contiguous [2, 4, 16]
    assert not x3d.is_contiguous()
    mod.model(x3d, run_b=True)
    assert col6.aliased_layers == 1
    assert col6.pending_rewinds == 0
    H6 = col6.finish()
    xf = x3d.reshape(-1, 16)
    assert torch.allclose(H6["a"], xf.T @ xf, atol=1e-5)
    assert torch.allclose(H6["b"], xf.T @ xf, atol=1e-5)


# -- Packed finish_packed, save_bundle (with shared aliases), 1-D merge ---------


def test_finish_packed_and_packed_merge_roundtrip(tmp_path):
    class _Pair(torch.nn.Module):
        def __init__(self, k=32):
            super().__init__()
            self.q = torch.nn.Linear(k, k, bias=False)
            self.k = torch.nn.Linear(k, k, bias=False)

        def forward(self, x):
            return self.q(x) + self.k(x)

    torch.manual_seed(3)
    mod = _Wrap(_Pair(32))
    x1 = torch.randn(24, 32)
    x2 = torch.randn(24, 32)

    col1 = hooks.HessianCollector({"q": (32, 32), "k": (32, 32)}, device="cpu", dedup=True)
    col1.attach(mod)
    mod.model(x1)
    p1 = col1.finish_packed(dtype="fp16")
    assert isinstance(p1["q"], hessian.PackedTriangle)
    # q and k share underlying storage before save_bundle; save_bundle must clone safely!
    b1 = tmp_path / "b1.safetensors"
    hessian.save_bundle(b1, dict(p1), {"layers": ["q", "k"]}, dtype="fp16")

    col2 = hooks.HessianCollector({"q": (32, 32), "k": (32, 32)}, device="cpu", dedup=True)
    col2.attach(mod)
    mod.model(x2)
    p2 = col2.finish_packed(dtype="fp32")
    b2 = tmp_path / "b2.safetensors"
    hessian.save_bundle(b2, dict(p2), {"layers": ["q", "k"]}, dtype="fp32")

    # 1-D packed _sum_bundles + cumulative.merge with dense 2-D tensor
    summed = calibration._sum_bundles([b1, b2])
    assert isinstance(summed["q"], hessian.PackedTriangle)
    extra_dense = {"q": torch.eye(32), "k": torch.eye(32)}
    merged = cumulative.merge(summed, extra_dense)
    out_p = tmp_path / "merged.safetensors"
    hessian.save_bundle(out_p, merged, {"layers": ["q", "k"]}, dtype="fp32")

    got = hessian.load_bundle(out_p)
    want = x1.T @ x1 + x2.T @ x2 + torch.eye(32)
    for name in ("q", "k"):
        rel = float((got[name] - want).abs().max() / want.abs().max())
        assert rel < 2e-3


# -- GPU Triton SYRK, GPU unpack, FP32 precision safety, fused PTQ kernels ------


@pytest.mark.gpu
@pytest.mark.skipif(not kernels.triton_available("cuda"), reason="needs CUDA + Triton")
def test_triton_packed_syrk_fp32_precision_and_bf16_warning(capsys):
    class _Lin(torch.nn.Module):
        def __init__(self, k=256, dtype=torch.float32):
            super().__init__()
            self.lin = torch.nn.Linear(k, 16, bias=False, dtype=dtype)

        def forward(self, x):
            return self.lin(x)

    torch.manual_seed(10)
    k = 300  # non-multiple of 128 to exercise boundary masking
    x_fp32 = torch.randn(512, k, device="cuda", dtype=torch.float32) * 0.5
    ref = (x_fp32.double().T @ x_fp32.double()).float().cpu()

    # compute_dtype="auto" on FP32 activations keeps full IEEE FP32 precision
    mod = _Wrap(_Lin(k, dtype=torch.float32).cuda())
    col_auto = hooks.HessianCollector({"lin": (16, k)}, device="cuda", compute_dtype="auto")
    col_auto.attach(mod)
    mod.model(x_fp32)
    got_auto = col_auto.finish()["lin"]
    rel_auto = float((got_auto - ref).abs().max() / ref.abs().max())
    assert rel_auto < 1e-5, f"FP32 SYRK lost precision under auto: {rel_auto:.2e}"
    assert capsys.readouterr().err == ""

    # compute_dtype="bf16" on FP32 activations casts to bf16 and warns once
    col_bf16 = hooks.HessianCollector({"lin": (16, k)}, device="cuda", compute_dtype="bf16")
    col_bf16.attach(mod)
    mod.model(x_fp32)
    got_bf16 = col_bf16.finish()["lin"]
    err = capsys.readouterr().err
    assert "FP32 activations cast to bf16" in err
    assert torch.isfinite(got_bf16).all()


@pytest.mark.gpu
@pytest.mark.skipif(not kernels.triton_available("cuda"), reason="needs CUDA + Triton")
def test_bundle_get_on_device_gpu_unpack_matches_cpu_exact(tmp_path):
    torch.manual_seed(5)
    for k in (128, 300, 512):
        a = torch.randn(64, k)
        H = a.T @ a
        for dt in ("fp16", "fp32"):
            p = tmp_path / f"b_{k}_{dt}.safetensors"
            hessian.save_bundle(p, {"layer": H.clone()}, {"layers": ["layer"]}, dtype=dt)
            b = hessian.load_bundle(p)
            cpu_h = b["layer"]
            gpu_h = b.get_on_device("layer", "cuda").cpu()
            assert torch.allclose(gpu_h, cpu_h, atol=1e-6, rtol=1e-6)


@pytest.mark.gpu
@pytest.mark.skipif(not kernels.triton_available("cuda"), reason="needs CUDA + Triton")
@pytest.mark.parametrize(
    "policy",
    [
        "int8_tensorwise",
        "convrot_w4a4",
        "nvfp4",
        "mxfp8",
        "float8_e4m3fn",
        "float8_e5m2",
        "asym_w4a8_int8",
        "w6a8_int8",
    ],
)
@pytest.mark.parametrize("algo_name", ["gptq", "ldlq", "gptaq"])
def test_triton_fused_ptq_matches_pytorch_fallback(policy, algo_name, monkeypatch):
    g = torch.Generator(device="cpu").manual_seed(99)
    n, k = 48, 256
    w = (torch.randn(n, k, generator=g) * 0.04).to(device="cuda", dtype=torch.bfloat16)
    X = (torch.randn(512, 4, generator=g) * 2.0 @ torch.randn(4, k, generator=g)
         + torch.randn(512, k, generator=g)).cuda()
    Xt = X + torch.randn(512, k, generator=g).cuda() * 0.08
    H = (Xt.T @ Xt) / 512.0
    dXXT = ((X - Xt).T @ Xt) / 512.0

    qt = get_type(policy)
    ctx = QuantContext(scale="amax", algorithm=algo_name)
    cfg = types.SimpleNamespace(calibration={
        "compute_dtype": "auto",
        "ptq": {"damp": 0.01, "block": 96, "carry": True, "actorder": algo_name != "gptaq", "refit_channel": False},
        "gptaq": {"alpha": 1.0, "trust": True},
    })
    extra = {"dXXT": dXXT} if algo_name == "gptaq" else None

    # Triton path
    monkeypatch.delenv("DITQUANT_DISABLE_TRITON", raising=False)
    q_tri = _quantize(w, qt, ctx, "layer", {"layer": H}, cfg, "cuda", True, extra).dequantize().float()

    # PyTorch fallback path
    monkeypatch.setenv("DITQUANT_DISABLE_TRITON", "1")
    q_ref = _quantize(w, qt, ctx, "layer", {"layer": H}, cfg, "cuda", True, extra).dequantize().float()

    def _hrel(wq):
        d = wq - w.float()
        num = torch.einsum("ij,jk,ik->", d, H.float(), d)
        den = torch.einsum("ij,jk,ik->", w.float(), H.float(), w.float())
        return float((num / den.clamp_min(1e-30)).sqrt())

    # Objective agreement within tight tolerance (occasional 1-ULP tie-flip at
    # half-step boundaries due to FMA vs separate mul/add is benign).
    rel_tri, rel_ref = _hrel(q_tri), _hrel(q_ref)
    assert abs(rel_tri - rel_ref) <= max(1e-3, 0.02 * rel_ref), (
        f"{policy}/{algo_name}: triton h_rel={rel_tri:.5f} vs pytorch={rel_ref:.5f}"
    )


@pytest.mark.gpu
@pytest.mark.skipif(not kernels.triton_available("cuda"), reason="needs CUDA + Triton")
@pytest.mark.parametrize("k", [300, 1024])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_syrk_packed_tiles_l2_swizzle_matches_mm(k, dtype):
    from ditquant.ptq.kernels.syrk import (
        SYRK_TILE,
        packed_tile_count,
        syrk_packed_tiles,
        tiles_to_tril_1d,
    )

    torch.manual_seed(11)
    x = torch.randn(320, k, device="cuda", dtype=dtype)
    h_tiles = torch.zeros(
        (packed_tile_count(k, SYRK_TILE), SYRK_TILE, SYRK_TILE),
        device="cuda",
        dtype=torch.float32,
    )
    syrk_packed_tiles(x, h_tiles)
    acc = tiles_to_tril_1d(h_tiles, k)

    ref_full = x.float().T @ x.float()
    rows, cols = torch.tril_indices(k, k, device="cuda")
    ref_packed = ref_full[rows, cols]
    tol = 5e-2 if dtype == torch.bfloat16 else 1e-3
    rel = (acc - ref_packed).abs().max() / ref_packed.abs().max().clamp_min(1e-12)
    assert float(rel) < tol


@pytest.mark.gpu
@pytest.mark.skipif(not kernels.triton_available("cuda"), reason="needs CUDA + Triton")
def test_nvfp4_sweep_diag_inplace_strided_matches_contiguous():
    from ditquant.ptq.kernels.nvfp4_sweep import nvfp4_sweep_diag, nvfp4_sweep_diag_inplace

    torch.manual_seed(17)
    n, k = 96, 128
    panel = (torch.randn(n, k, device="cuda") * 0.1).contiguous()
    s = torch.tensor(panel.abs().amax().item() / (256.0 * 6.0), device="cuda", dtype=torch.float32)
    d_full = (torch.rand(k, device="cuda") + 0.1).contiguous()

    bs_out = torch.zeros(n, k // 16, device="cuda", dtype=torch.float8_e4m3fn)
    tot_out = torch.zeros(n, k // 16, device="cuda", dtype=torch.float32)
    inv_out = torch.zeros(n, k // 16, device="cuda", dtype=torch.float32)

    for g in range(k // 16):
        w_view = panel[:, g * 16 : (g + 1) * 16]
        d_view = d_full[g * 16 : (g + 1) * 16]
        nvfp4_sweep_diag_inplace(w_view, s, d_view, bs_out, tot_out, inv_out, g)
        bs_ref = nvfp4_sweep_diag(w_view.contiguous(), s, d_view.contiguous())
        assert torch.equal(bs_out[:, g].view(torch.uint8), bs_ref.view(torch.uint8))
        tot_ref = s.float() * bs_ref.float()
        inv_ref = torch.where(tot_ref == 0, torch.zeros_like(tot_ref), tot_ref.reciprocal())
        assert torch.allclose(tot_out[:, g], tot_ref, atol=0.0, rtol=0.0)
        assert torch.allclose(inv_out[:, g], inv_ref, atol=1e-6, rtol=1e-6)


@pytest.mark.gpu
@pytest.mark.skipif(not kernels.triton_available("cuda"), reason="needs CUDA + Triton")
def test_w4a8_fit_triton_binary_search_matches_pytorch(monkeypatch):
    from ditquant.ptq.kernels.w4a8_fit import w4a8_fit_group_triton

    torch.manual_seed(23)
    n, k = 160, 256
    w = (torch.randn(n, k, device="cuda") * 0.08).contiguous()
    d = (torch.rand(k, device="cuda") + 0.05).contiguous()
    qt = get_type("asym_w4a8_int8")
    ctx = QuantContext(scale="amax", algorithm="ldlq")

    monkeypatch.delenv("DITQUANT_DISABLE_TRITON", raising=False)
    grid_tri = qt.freeze(w, ctx)
    ran_triton = w4a8_fit_group_triton(
        w[:, :64],
        grid_tri["s_channel"],
        grid_tri["codebook"],
        grid_tri["s_rel"],
        grid_tri["s_rel_fp8"],
        0,
        uniform=qt.uniform,
        lmax=0,
        col_weight=d[:64],
    )
    assert ran_triton is True
    qt.fit_group(w[:, 64:128], grid_tri, 1, col_weight=d[64:128])

    monkeypatch.setenv("DITQUANT_DISABLE_TRITON", "1")
    grid_ref = qt.freeze(w, ctx)
    qt.fit_group(w[:, :64], grid_ref, 0, col_weight=d[:64])
    qt.fit_group(w[:, 64:128], grid_ref, 1, col_weight=d[64:128])

    assert torch.equal(grid_tri["s_rel_fp8"].view(torch.uint8), grid_ref["s_rel_fp8"].view(torch.uint8))
    assert torch.allclose(grid_tri["s_rel"], grid_ref["s_rel"], atol=1e-6, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not kernels.triton_available("cuda"), reason="needs CUDA + Triton")
@pytest.mark.parametrize("k", [1, 63, 64, 65, 130, 513])
def test_corr16_triton_pack_unpack_matches_cpu_exact(tmp_path, k):
    from ditquant.ptq.hessian import (
        load_bundle,
        pack,
        pack_corr16_tril_1d,
        save_bundle,
        unpack_corr16_dense,
    )

    torch.manual_seed(42 + k)
    scales = torch.logspace(-2, 2, k, dtype=torch.float32)
    if k > 2:
        scales[0] = 0.0
    x = torch.randn(max(16, k * 2), k, dtype=torch.float32) * scales[None, :]
    H = (x.T @ x) / max(16, k * 2)
    if k > 2:
        # Simulate tiny negative diagonal noise after Copy-on-Divergence rewind.
        H[0, 0] = -1e-9
    v_cpu = pack(H)

    c_cpu, d_cpu = pack_corr16_tril_1d(v_cpu, k)
    c_gpu, d_gpu = kernels.pack_corr16_tril_1d_gpu(v_cpu.cuda(), k)
    assert torch.equal(d_gpu.cpu(), d_cpu)
    # Allow at most 1 LSB rounding difference from FMA vs non-FMA float multiply.
    assert int((c_gpu.cpu().int() - c_cpu.int()).abs().max()) <= 1

    dense_cpu = unpack_corr16_dense(c_cpu, d_cpu)
    dense_gpu = kernels.unpack_tril_1d_gpu(c_cpu.cuda(), diag=d_cpu.cuda()).cpu()
    assert torch.equal(dense_gpu.diagonal(), d_cpu)
    assert torch.allclose(dense_gpu, dense_cpu, atol=1e-5, rtol=1e-5)

    # Full Bundle.get_on_device and read_raw_host -> unpack_raw_to_device round-trip on GPU.
    p = tmp_path / f"corr16_{k}.safetensors"
    save_bundle(p, {"L": H}, {"layers": ["L"]}, dtype="corr16")
    with load_bundle(p) as b:
        h_dev = b.get_on_device("L", "cuda").cpu()
        raw = b.read_raw_host("L")
        h_raw = b.unpack_raw_to_device(raw, "cuda").cpu()
        assert torch.allclose(h_dev, dense_cpu, atol=1e-5, rtol=1e-5)
        assert torch.equal(h_dev, h_raw)
