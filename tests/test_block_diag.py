"""Comprehensive tests for Block-Diagonal Hessian (`calibration.global.hessian_block`).

Verifies:
1. Bijective 1-D packed block lower-triangle sizing for divisible, small, and tail-remainder `K`.
2. `BlockDiagHessian` exact algebraic parity with dense masked `H`:
   - `matmul_right`, `diagonal`, `trace`, `scale_channels`, `extract_diag_blocks(16)`
   - `rotate_convrot` across `g == B`, `g < B`, `g > B`, and tail-remainder cases
3. `fp32` and `corr16` packing/unpacking, Bundle save/load/alias/merge/cumulative round-trips,
   including `read_raw_host -> unpack_raw_to_device` and `get_on_device`.
4. `HessianCollector` with `hessian_block` (CPU fallback AND CUDA Triton SYRK) matches
   exact block slices of `X^T X`, including Copy-on-Divergence sibling dedup & `stream_packed_to`.
5. Batched `LDLQ` and `GPTQ` on `BlockDiagHessian` match dense `LDLQ`/`GPTQ` on `H.to_dense()`
   across `actorder=False`, `actorder=True`, `actorder="group"`, `fp32`/`bf16`, `refit_channel`,
   and multiple formats (`int8_tensorwise`, `convrot_w4a4`, `nvfp4`, `asym_w4a8_int8`, `mxfp8`).
6. Config validation, CLI `--hessian-block` parsing, cache-key isolation, and `memory.py` sizing.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from ditquant import config as cfgmod
from ditquant.cli import _overrides, build_parser
from ditquant.metrics import measure, weighted
from ditquant.ptq.algo.gptq import GPTQ
from ditquant.ptq.algo.ldlq import LDLQ
from ditquant.ptq.block_diag import (
    BlockDiagHessian,
    DiagHessian,
    block_diag_dense_bytes,
    block_diag_tile_bytes,
    block_tril_k_from_len,
    block_tril_len,
    diag_bytes,
    from_dense,
    pack_block_tril_1d,
    pack_corr16_block_tril_1d,
    shrink_hessian,
    unpack_corr16_block_tril_1d,
)
from ditquant.ptq.dedup import estimate_hessian_gpu_bytes
from ditquant.ptq.hessian import (
    PackedTriangle,
    fold_bundle_into,
    load_bundle,
    save_bundle,
    stream_merge_bundles,
)
from ditquant.ptq.hooks import HessianCollector
from ditquant.quant_type import QuantContext
from ditquant.quant_type import get as get_type
from ditquant.quant_type.base import compute_channel_refit, rotate_matrix
from ditquant.safetensors_meta import (
    hessian_settings_key,
    hessian_settings_parts,
    normalize_hessian_block,
)


def _rand_spd_dense(k: int, seed: int = 0, device: str = "cpu") -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((max(k * 2, 128), k), generator=gen, dtype=torch.float32)
    h = (x.T @ x) / x.shape[0]
    h.diagonal().add_(0.1)
    return h.to(device)


def test_block_tril_length_bijection():
    for B in (32, 64, 128, 256, 512):
        for k in (0, 1, 16, 31, 32, 64, 96, 127, 128, 200, 256, 300, 512, 768, 1024, 2048, 8192):
            n = block_tril_len(k, B)
            assert block_tril_k_from_len(n, B) == k, f"bijection failed for k={k}, B={B}"


def test_block_diag_linear_algebra_parity():
    for k, B in ((256, 256), (512, 256), (512, 128), (300, 128), (96, 256)):
        H_full = _rand_spd_dense(k, seed=k + B)
        H_bd = from_dense(H_full, B)
        H_dense = H_bd.to_dense()

        assert H_bd.shape == (k, k)
        assert torch.allclose(H_bd.diagonal(), H_dense.diagonal())
        assert torch.allclose(H_bd.trace(), H_dense.trace())

        gen = torch.Generator().manual_seed(42)
        W = torch.randn((37, k), generator=gen)
        assert torch.allclose(H_bd.matmul_right(W), W @ H_dense, atol=1e-4, rtol=1e-4)

        pqs = torch.rand((k,), generator=gen) + 0.5
        H_sc = H_bd.scale_channels(pqs)
        ref_sc = H_dense * pqs[:, None] * pqs[None, :]
        assert torch.allclose(H_sc.to_dense(), ref_sc, atol=1e-5, rtol=1e-5)

        if k % 16 == 0:
            from ditquant.ptq.kernels.nvfp4_sweep import extract_diag_blocks

            assert torch.allclose(H_bd.extract_diag_blocks(16), extract_diag_blocks(H_dense, 16))

        # metrics + compute_channel_refit parity
        Wq = W + 0.05 * torch.randn_like(W)
        assert weighted(W, Wq, H_bd) == pytest.approx(weighted(W, Wq, H_dense), rel=1e-4, abs=1e-5)
        m_bd = measure(W, Wq, 4.0, H_bd)
        m_dn = measure(W, Wq, 4.0, H_dense)
        assert m_bd.w_err == pytest.approx(m_dn.w_err, rel=1e-4, abs=1e-5)

        for mode in ("ls", "energy", "unit_gain"):
            r_bd = compute_channel_refit(W, Wq, H_bd, mode=mode)
            r_dn = compute_channel_refit(W, Wq, H_dense, mode=mode)
            assert r_bd is not None and r_dn is not None
            assert torch.allclose(r_bd[1], r_dn[1], atol=1e-4, rtol=1e-4)


def test_block_diag_convrot_commutation_and_promotion():
    # g == B (exact commutation), g < B (sub-block), g > B (promotion)
    for k, B, g in ((512, 256, 256), (512, 256, 64), (512, 128, 256), (256, 64, 64)):
        H_bd = from_dense(_rand_spd_dense(k, seed=k + B + g), B)
        H_dense = H_bd.to_dense()
        rot_bd = H_bd.rotate_convrot(g)
        rot_ref = rotate_matrix(H_dense, g)
        assert isinstance(rot_bd, BlockDiagHessian)
        assert rot_bd.block_size == max(B, g)
        assert torch.allclose(rot_bd.to_dense(), rot_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("dtype", ["fp32", "corr16"])
def test_block_diag_bundle_roundtrip_and_merge(tmp_path, dtype):
    # Include divisible, small (<B), tail-remainder, and aliased sibling layers.
    B = 64
    h1 = from_dense(_rand_spd_dense(128, seed=1), B)
    h2 = from_dense(_rand_spd_dense(100, seed=2), B)  # tail rem = 36
    h3 = from_dense(_rand_spd_dense(48, seed=3), B)   # k < B

    v1 = pack_block_tril_1d(h1.blocks, h1.tail, h1.k, B)
    v2 = pack_block_tril_1d(h2.blocks, h2.tail, h2.k, B)
    v3 = pack_block_tril_1d(h3.blocks, h3.tail, h3.k, B)

    # Check corr16 dead-channel / negative tiny diag safety too
    h_dead = h1.to_dense().clone()
    h_dead[5, :] = 0.0
    h_dead[:, 5] = 0.0
    h_dead[5, 5] = -1e-9
    vd = pack_block_tril_1d(from_dense(h_dead, B).blocks, None, 128, B)
    c_i16, diag_f32 = pack_corr16_block_tril_1d(vd, B, 128)
    assert torch.isfinite(diag_f32).all()
    u_dead = unpack_corr16_block_tril_1d(c_i16, diag_f32, B)
    assert torch.isfinite(u_dead).all()

    pt1 = PackedTriangle(data=v1, k=128, block_size=B)
    pt2 = PackedTriangle(data=v2, k=100, block_size=B)
    pt3 = PackedTriangle(data=v3, k=48, block_size=B)

    meta = {"layers": ["a", "a_alias", "b", "c"], "hessian_block": B}
    p1 = tmp_path / f"b1_{dtype}.safetensors"
    save_bundle(p1, {"a": pt1, "a_alias": pt1, "b": pt2, "c": pt3}, meta, dtype=dtype)

    tol = 1e-6 if dtype == "fp32" else 5e-4
    with load_bundle(p1) as bun:
        assert bun.meta["layout"] == "block_triangle"
        assert bun.meta["hessian_block"] == B
        assert bun.canonical("a_alias") == "a"
        # Dense __getitem__ backward compat
        assert torch.allclose(bun["a"], h1.to_dense(), atol=tol, rtol=tol)
        assert torch.allclose(bun["b"], h2.to_dense(), atol=tol, rtol=tol)
        assert torch.allclose(bun["c"], h3.to_dense(), atol=tol, rtol=tol)
        # Compact get_on_device & read_raw_host -> unpack_raw_to_device
        for name, ref in (("a", h1), ("a_alias", h1), ("b", h2), ("c", h3)):
            bd = bun.get_on_device(name, "cpu")
            assert isinstance(bd, BlockDiagHessian)
            assert torch.allclose(bd.to_dense(), ref.to_dense(), atol=tol, rtol=tol)
            raw = bun.read_raw_host(name)
            bd2 = bun.unpack_raw_to_device(raw, "cpu")
            assert isinstance(bd2, BlockDiagHessian)
            assert torch.allclose(bd2.to_dense(), ref.to_dense(), atol=tol, rtol=tol)

    # Stream merge two bundles (simulating cumulative extend / multi-GPU shard fold)
    p2 = tmp_path / f"b2_{dtype}.safetensors"
    save_bundle(
        p2,
        {
            "a": PackedTriangle(data=v1.clone(), k=128, block_size=B),
            "a_alias": PackedTriangle(data=v1.clone(), k=128, block_size=B),
            "b": PackedTriangle(data=v2.clone(), k=100, block_size=B),
            "c": PackedTriangle(data=v3.clone(), k=48, block_size=B),
        },
        meta,
        dtype=dtype,
    )
    merged = tmp_path / f"merged_{dtype}.safetensors"
    stream_merge_bundles([p1, p2], merged, meta, dtype=dtype)
    with load_bundle(merged) as bm:
        assert bm.meta["layout"] == "block_triangle"
        assert bm.meta["hessian_block"] == B
        assert torch.allclose(bm["a"], 2.0 * h1.to_dense(), atol=tol * 3, rtol=tol * 3)
        assert torch.allclose(bm["b"], 2.0 * h2.to_dense(), atol=tol * 3, rtol=tol * 3)
        assert torch.allclose(bm["c"], 2.0 * h3.to_dense(), atol=tol * 3, rtol=tol * 3)

    # fold_bundle_into parity
    acc: dict[str, PackedTriangle] = {}
    fold_bundle_into(acc, p1)
    fold_bundle_into(acc, p2)
    assert acc["a"].block_size == B
    assert torch.allclose(acc["a"].unpack(), 2.0 * h1.to_dense(), atol=tol * 3, rtol=tol * 3)


def test_collector_block_diag_cpu_and_dedup(tmp_path):
    class ToyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(160, 64, bias=False)
            self.k = nn.Linear(160, 64, bias=False)  # shares input with q
            self.out = nn.Linear(64, 64, bias=False)
            self.tail_lin = nn.Linear(100, 64, bias=False)  # non-divisible by B=64

        def forward(self, x, x_tail):
            return self.out(self.q(x) + self.k(x)) + self.tail_lin(x_tail)

    mod = ToyBlock()
    patcher = SimpleNamespace(model=mod)
    shapes = {
        "q": (64, 160),
        "k": (64, 160),
        "out": (64, 64),
        "tail_lin": (64, 100),
    }
    B = 64
    c_bd = HessianCollector(shapes, device="cpu", dedup=True, hessian_block=B)
    c_full = HessianCollector(shapes, device="cpu", dedup=True)
    c_bd.attach(patcher)
    c_full.attach(patcher)

    gen = torch.Generator().manual_seed(7)
    with torch.inference_mode():
        for _ in range(3):
            x = torch.randn((4, 17, 160), generator=gen)
            xt = torch.randn((4, 17, 100), generator=gen)
            mod(x, xt)

    assert c_bd.aliased_layers >= 1
    out_bd = c_bd.finish()
    out_full = c_full.finish()
    for name in shapes:
        ref = from_dense(out_full[name], B).to_dense()
        assert torch.allclose(out_bd[name], ref, atol=1e-4, rtol=1e-4), f"mismatch on {name}"


@pytest.mark.gpu
def test_collector_block_diag_cuda_triton_and_stream(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from ditquant.streaming import StreamingSafetensorsWriter

    class ToyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(512, 128, bias=False)
            self.k_proj = nn.Linear(512, 128, bias=False)
            self.mlp = nn.Linear(300, 128, bias=False)  # non-divisible tail

        def forward(self, x, xm):
            return self.q_proj(x) + self.k_proj(x) + self.mlp(xm)

    mod = ToyNet().to(device="cuda", dtype=torch.bfloat16)
    patcher = SimpleNamespace(model=mod)
    shapes = {"q_proj": (128, 512), "k_proj": (128, 512), "mlp": (128, 300)}
    B = 256
    c_bd = HessianCollector(shapes, device="cuda", dedup=True, hessian_block=B)
    c_full = HessianCollector(shapes, device="cuda", dedup=True)
    c_bd.attach(patcher)
    c_full.attach(patcher)

    gen = torch.Generator(device="cuda").manual_seed(11)
    with torch.inference_mode():
        for _ in range(3):
            x = torch.randn((2, 64, 512), generator=gen, device="cuda", dtype=torch.bfloat16)
            xm = torch.randn((2, 64, 300), generator=gen, device="cuda", dtype=torch.bfloat16)
            mod(x, xm)

    assert c_bd.aliased_layers == 1
    out_full = c_full.finish()

    # Stream straight from GPU Triton tiles into corr16 bundle
    bundle_p = tmp_path / "streamed_b256_corr16.safetensors"
    aliases: dict[str, str] = {}
    layers_written: set[str] = set()
    with StreamingSafetensorsWriter(bundle_p, expected_tensors=16) as writer:
        c_bd.stream_packed_to(
            writer,
            dtype="corr16",
            aliases_out=aliases,
            layers_out=layers_written,
        )
        import json

        rec = json.dumps(
            {
                "layout": "block_triangle",
                "dtype": "corr16",
                "hessian_block": B,
                "layers": sorted(layers_written),
                "aliases": aliases,
            }
        )
        writer.finalize(bundle_p, metadata={"ditquant": rec})

    with load_bundle(bundle_p) as bun:
        assert bun.meta["hessian_block"] == B
        for name in shapes:
            ref = from_dense(out_full[name], B).to_dense()
            got = bun.get_on_device(name, "cuda").to_dense().cpu()
            assert torch.allclose(got, ref, atol=2e-2, rtol=1e-2), f"CUDA Triton mismatch on {name}"


@pytest.mark.parametrize("algo_cls", [LDLQ, GPTQ])
@pytest.mark.parametrize("actorder", [False, True, "group"])
def test_solver_block_diag_matches_dense_cpu(algo_cls, actorder):
    # Test int8_tensorwise (fixed-grid) and float8_e4m3fn on CPU with tail block too!
    k, n, B = 160, 48, 64  # 2 full blocks (64) + tail (32)
    gen = torch.Generator().manual_seed(99)
    W = torch.randn((n, k), generator=gen, dtype=torch.bfloat16)
    H_bd = from_dense(_rand_spd_dense(k, seed=101), B)
    H_dense = H_bd.to_dense()

    qtype = get_type("float8_e4m3fn")
    ctx = QuantContext(scale="amax", algorithm=algo_cls.name)
    grid = qtype.freeze(W.float(), ctx)

    ao_g = 16 if actorder == "group" else None
    a_bd = algo_cls(block=32, damp=0.01, actorder=actorder, actorder_group=ao_g)
    a_dn = algo_cls(block=32, damp=0.01, actorder=actorder, actorder_group=ao_g)

    st_bd = a_bd.prepare(W.float(), H_bd)
    st_dn = a_dn.prepare(W.float(), H_dense)

    q_bd = a_bd.run(W.float(), grid, qtype, st_bd)
    q_dn = a_dn.run(W.float(), grid, qtype, st_dn)
    # Mathematically identical up to tiny floating-point Cholesky rounding
    diff = (q_bd - q_dn).abs().max().item()
    assert diff < 5e-3, f"{algo_cls.name} actorder={actorder}: max diff {diff}"


@pytest.mark.gpu
@pytest.mark.parametrize("algo_cls", [LDLQ, GPTQ])
@pytest.mark.parametrize(
    "policy,scale,opts,actorder",
    [
        ("int8_tensorwise", "mse", {"convrot": True, "convrot_groupsize": 256}, True),
        ("convrot_w4a4", "mse", {"convrot_groupsize": 256}, True),
        ("nvfp4", "amax", {"four_over_six": True, "scale_sweep": True}, "group"),
        ("asym_w4a8_int8", "amax", {"convrot_groupsize": 256}, "group"),
        ("mxfp8", "amax", {}, True),
    ],
)
def test_solver_block_diag_matches_dense_gpu_formats(algo_cls, policy, scale, opts, actorder):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    k, n, B = 512, 128, 256
    gen = torch.Generator(device="cpu").manual_seed(123)
    W = torch.randn((n, k), generator=gen, dtype=torch.bfloat16).to("cuda")
    H_bd = from_dense(_rand_spd_dense(k, seed=456), B).to("cuda")
    H_dense = H_bd.to_dense()

    qtype = get_type(policy)
    ctx = QuantContext(scale=scale, algorithm=algo_cls.name, options=opts)
    w_rot = qtype.rotate_weight(W, ctx).float()
    H_bd_r = qtype.rotate_matrix(H_bd, ctx)
    H_dn_r = qtype.rotate_matrix(H_dense, ctx)

    ao_g = qtype.actorder_group_size(ctx) if actorder == "group" else None
    a_bd = algo_cls(block=128, damp=0.01, actorder=actorder, actorder_group=ao_g)
    a_dn = algo_cls(block=128, damp=0.01, actorder=actorder, actorder_group=ao_g)

    st_bd = a_bd.prepare(w_rot, H_bd_r)
    st_dn = a_dn.prepare(w_rot, H_dn_r)

    if policy == "nvfp4":
        g_bd = qtype.freeze(w_rot, ctx, rotated=True, H=H_bd_r.extract_diag_blocks(16))
        g_dn = qtype.freeze(w_rot, ctx, rotated=True, H=H_bd_r.extract_diag_blocks(16))
    elif qtype.freeze_needs_unrotated:
        g_bd = qtype.freeze(W, ctx)
        g_dn = qtype.freeze(W, ctx)
    else:
        d_bd = (
            st_bd[0]._ldlq_diag.pow(2).clamp_min(1e-12)
            if algo_cls is LDLQ
            else st_bd[0].diagonal().clamp_min(1e-8).pow(-2)
        )
        if st_bd[1] is not None:
            inv = torch.empty_like(d_bd)
            inv[st_bd[1].to(d_bd.device)] = d_bd
            d_bd = inv
        g_bd = qtype.freeze(w_rot, ctx, rotated=True, H=d_bd if scale == "mse" else None)
        g_dn = qtype.freeze(w_rot, ctx, rotated=True, H=d_bd if scale == "mse" else None)

    q_bd = a_bd.run(w_rot, g_bd, qtype, st_bd)
    q_dn = a_dn.run(w_rot, g_dn, qtype, st_dn)
    # Verify near-identical reconstruction (exact code parity except rare tie-break flips)
    rel_diff = (q_bd - q_dn).norm().item() / max(q_dn.norm().item(), 1e-8)
    assert rel_diff < 2e-2, f"{algo_cls.name} {policy}: rel_diff={rel_diff:.4e}"


def test_config_cli_cache_key_and_vram_estimate():
    assert normalize_hessian_block(None) is None
    assert normalize_hessian_block("full") is None
    assert normalize_hessian_block("0") is None
    assert normalize_hessian_block(256) == 256
    assert normalize_hessian_block("128") == 128
    with pytest.raises(ValueError):
        normalize_hessian_block(16)
    with pytest.raises(ValueError):
        normalize_hessian_block(100)
    with pytest.raises(ValueError):
        normalize_hessian_block(True)

    cfg = cfgmod.parse({
        "algorithm": "ldlq",
        "rules": [{"match": ["q_proj"], "policy": "int8_tensorwise"}],
        "calibration": {"global": {"hessian_block": 256}},
    })
    assert cfgmod.calibration_settings(cfg)["hessian_block"] == 256

    with pytest.raises(cfgmod.ConfigError):
        cfgmod.parse({
            "algorithm": "ldlq",
            "rules": [{"match": ["q_proj"], "policy": "int8_tensorwise"}],
            "calibration": {"global": {"hessian_block": 50}},
        })

    # CLI override
    args = build_parser().parse_args(["--policy", "int8_tensorwise", "-a", "ldlq", "--hessian-block", "256", "a", "b"])
    c2 = _overrides(cfgmod.single_policy("int8_tensorwise", "amax", "ldlq"), args)
    assert cfgmod.calibration_settings(c2)["hessian_block"] == 256

    args_full = build_parser().parse_args(["--policy", "int8_tensorwise", "-a", "ldlq", "--hessian-block", "full", "a", "b"])
    c3 = _overrides(c2, args_full)
    assert cfgmod.calibration_settings(c3)["hessian_block"] is None

    # Cache key isolation: full vs block=256 vs block=128 never collide, and full stays unchanged
    p_full = hessian_settings_parts("sha", "arch", None, 8, 1024, 1.0, 39, "euler", "simple", "")
    p_none = hessian_settings_parts("sha", "arch", None, 8, 1024, 1.0, 39, "euler", "simple", "", hessian_block=None)
    p_256 = hessian_settings_parts("sha", "arch", None, 8, 1024, 1.0, 39, "euler", "simple", "", hessian_block=256)
    p_128 = hessian_settings_parts("sha", "arch", None, 8, 1024, 1.0, 39, "euler", "simple", "", hessian_block=128)
    assert hessian_settings_key(p_full) == hessian_settings_key(p_none)
    assert len({hessian_settings_key(p_full), hessian_settings_key(p_256), hessian_settings_key(p_128)}) == 3

    # Anima-like GPU VRAM estimate drops >10x with hessian_block=256
    anima_shapes = {
        **{f"blocks.{i}.mlp.layer2": (2048, 8192) for i in range(28)},
        **{f"blocks.{i}.mlp.layer1": (8192, 2048) for i in range(28)},
        **{f"blocks.{i}.self_attn.{p}": (2048, 2048) for i in range(28) for p in ("q_proj", "k_proj", "v_proj", "output_proj")},
    }
    full_vram = estimate_hessian_gpu_bytes(anima_shapes, packed=True, dedup=True)
    b256_vram = estimate_hessian_gpu_bytes(anima_shapes, packed=True, dedup=True, hessian_block=256)
    assert b256_vram < full_vram / 12
    assert b256_vram < 400 * (1 << 20)
    assert block_diag_tile_bytes(8192, 256) < block_diag_dense_bytes(8192, 256)


def test_hessian_shrinkage_math_and_non_destructive():
    for k, B in ((128, 64), (100, 64)):
        H_full = _rand_spd_dense(k, seed=k + 7)
        H_bd = from_dense(H_full, B)
        H_bd_dense_orig = H_bd.to_dense().clone()
        H_full_orig = H_full.clone()

        assert shrink_hessian(H_bd, 0.0) is H_bd
        assert shrink_hessian(H_full, 0.0) is H_full

        gen = torch.Generator().manual_seed(9)
        pqs = torch.rand((k,), generator=gen) + 0.5

        for lam in (0.05, 0.15, 0.5, 1.0):
            s_bd = shrink_hessian(H_bd, lam)
            s_bd_dn = shrink_hessian(H_bd_dense_orig, lam)
            s_full = shrink_hessian(H_full, lam)

            assert isinstance(s_bd, BlockDiagHessian)
            # Non-destructive
            assert torch.equal(H_bd.to_dense(), H_bd_dense_orig)
            assert torch.equal(H_full, H_full_orig)
            # Exact diagonal invariance
            assert torch.equal(s_bd.diagonal(), H_bd.diagonal())
            assert torch.equal(s_full.diagonal(), H_full.diagonal())
            # Exact dense parity
            assert torch.allclose(s_bd.to_dense(), s_bd_dn, atol=1e-6, rtol=1e-6)
            # PSD preservation
            assert torch.linalg.eigvalsh(s_full).min().item() >= -1e-6
            assert torch.linalg.eigvalsh(s_bd.to_dense()).min().item() >= -1e-6
            # Commutes with diagonal AWQ scaling
            assert torch.allclose(
                s_bd.scale_channels(pqs).to_dense(),
                shrink_hessian(H_bd.scale_channels(pqs), lam).to_dense(),
                atol=1e-5,
                rtol=1e-5,
            )
            if lam == 1.0:
                assert torch.allclose(s_full, torch.diag(H_full.diagonal()), atol=0.0)
                assert torch.allclose(s_bd.to_dense(), torch.diag(H_bd.diagonal()), atol=0.0)


def test_hessian_shrinkage_config_cli_layer_runner_and_webui():
    from pathlib import Path

    from ditquant import provenance
    from ditquant.layer_runner import _quantize
    from webui.services.config_cli import build_flag_args, inspect_config_text

    # Valid config + provenance
    cfg0 = cfgmod.parse({
        "algorithm": "ldlq",
        "rules": [{"match": ["q"], "policy": "int8_tensorwise", "options": {"convrot": True, "convrot_groupsize": 64}}],
        "calibration": {"ptq": {"hessian_shrinkage": 0.0}},
    })
    cfg15 = cfgmod.parse({
        "algorithm": "ldlq",
        "rules": [{"match": ["q"], "policy": "int8_tensorwise", "options": {"convrot": True, "convrot_groupsize": 64}}],
        "calibration": {"ptq": {"hessian_shrinkage": 0.15}},
    })
    assert cfgmod.calibration_settings(cfg0)["hessian_shrinkage"] == 0.0
    assert cfgmod.calibration_settings(cfg15)["hessian_shrinkage"] == pytest.approx(0.15)

    import json as _json

    p0 = _json.loads(provenance.build(cfg0)["ditquant"])
    p15 = _json.loads(provenance.build(cfg15)["ditquant"])
    assert "hessian_shrinkage" not in p0["calibration"]
    assert p15["calibration"]["hessian_shrinkage"] == pytest.approx(0.15)
    assert "hessian_shrinkage: 0.15" in provenance.build(cfg15)["ditquant_config"]

    for bad in (-0.01, 1.01, float("nan"), float("inf"), True, "0.15"):
        with pytest.raises(cfgmod.ConfigError):
            cfgmod.parse({
                "algorithm": "ldlq",
                "rules": [{"match": ["q"], "policy": "int8_tensorwise"}],
                "calibration": {"ptq": {"hessian_shrinkage": bad}},
            })

    # CLI override
    args = build_parser().parse_args(
        ["--policy", "int8_tensorwise", "-a", "ldlq", "--hessian-shrinkage", "0.15", "a", "b"]
    )
    c_cli = _overrides(cfgmod.single_policy("int8_tensorwise", "amax", "ldlq"), args)
    assert cfgmod.calibration_settings(c_cli)["hessian_shrinkage"] == pytest.approx(0.15)

    # Layer runner applies shrinkage BEFORE ConvRot rotation, respects state_cache, and leaves H_preloaded intact
    gen = torch.Generator().manual_seed(55)
    W = torch.randn((32, 128), generator=gen, dtype=torch.bfloat16)
    H_bd = from_dense(_rand_spd_dense(128, seed=77), 64)
    H_orig_dense = H_bd.to_dense().clone()
    qtype = get_type("int8_tensorwise")
    ctx = cfg15.context(cfg15.rules[0])

    state_cache: dict = {}
    q_via_cfg = _quantize(
        W, qtype, ctx, "q", None, cfg15, torch.device("cpu"), True,
        H_preloaded=H_bd, state_cache=state_cache, canon_key="q", cache_state=True,
    )
    assert torch.equal(H_bd.to_dense(), H_orig_dense)
    q_manual = _quantize(
        W, qtype, ctx, "q", None, cfg0, torch.device("cpu"), True,
        H_preloaded=shrink_hessian(H_bd, 0.15), state_cache={}, canon_key="q", cache_state=False,
    )
    assert torch.equal(q_via_cfg.dequantize(), q_manual.dequantize())

    # Switching shrink_lam on same state_cache must NOT reuse stale cached state
    q_zero_same_cache = _quantize(
        W, qtype, ctx, "q", None, cfg0, torch.device("cpu"), True,
        H_preloaded=H_bd, state_cache=state_cache, canon_key="q", cache_state=True,
    )
    q_zero_fresh = _quantize(
        W, qtype, ctx, "q", None, cfg0, torch.device("cpu"), True,
        H_preloaded=H_bd, state_cache={}, canon_key="q", cache_state=False,
    )
    assert torch.equal(q_zero_same_cache.dequantize(), q_zero_fresh.dequantize())

    # WebUI schema & CLI argv builder
    repo_root = Path(__file__).resolve().parents[1]
    res_ok = inspect_config_text(
        repo_root,
        "algorithm: ldlq\nrules: [{match: ['q'], policy: int8_tensorwise}]\ncalibration:\n  ptq:\n    hessian_shrinkage: 0.15\n",
    )
    assert res_ok["ok"] and not res_ok["schema_errors"]
    assert res_ok["calibration_effective"]["hessian_shrinkage"] == pytest.approx(0.15)
    res_bad = inspect_config_text(
        repo_root,
        "algorithm: ldlq\nrules: [{match: ['q'], policy: int8_tensorwise}]\ncalibration:\n  ptq:\n    hessian_shrinkage: 1.5\n",
    )
    assert any("hessian_shrinkage" in e for e in res_bad["schema_errors"])
    assert "--hessian-shrinkage" in build_flag_args({"hessian_shrinkage": 0.15})


def test_diag_hessian_algebra_bundle_and_collector(tmp_path):
    # 1. Normalization & cache-key isolation
    assert normalize_hessian_block("diag") == "diag"
    assert normalize_hessian_block("DIAG") == "diag"
    assert normalize_hessian_block("1d") == "diag"
    assert normalize_hessian_block(1) == "diag"
    assert normalize_hessian_block("1") == "diag"
    p_full = hessian_settings_parts("sha", "arch", None, 8, 1024, 1.0, 39, "euler", "simple", "")
    p_256 = hessian_settings_parts("sha", "arch", None, 8, 1024, 1.0, 39, "euler", "simple", "", hessian_block=256)
    p_diag = hessian_settings_parts("sha", "arch", None, 8, 1024, 1.0, 39, "euler", "simple", "", hessian_block="diag")
    assert len({hessian_settings_key(p_full), hessian_settings_key(p_256), hessian_settings_key(p_diag)}) == 3

    # CLI & config
    args = build_parser().parse_args(["--policy", "int8_tensorwise", "-a", "ldlq", "--hessian-block", "diag", "a", "b"])
    c_cli = _overrides(cfgmod.single_policy("int8_tensorwise", "amax", "ldlq"), args)
    assert cfgmod.calibration_settings(c_cli)["hessian_block"] == "diag"

    # 2. Algebraic parity with torch.diag(d)
    gen = torch.Generator().manual_seed(31)
    d = torch.rand((256,), generator=gen, dtype=torch.float32) + 0.1
    H_d = DiagHessian(d)
    H_dense = torch.diag(d)
    W = torch.randn((40, 256), generator=gen)
    Wq = W + 0.05 * torch.randn_like(W)
    pqs = torch.rand((256,), generator=gen) + 0.5

    assert H_d.shape == (256, 256)
    assert torch.equal(H_d.diagonal(), d)
    assert torch.allclose(H_d.trace(), d.sum())
    assert torch.allclose(H_d.matmul_right(W), W @ H_dense, atol=1e-5, rtol=1e-5)
    assert torch.allclose(H_d.scale_channels(pqs).to_dense(), H_dense * pqs[:, None] * pqs[None, :], atol=1e-5)
    assert H_d.shrink(0.15) is H_d
    assert torch.allclose(H_d.rotate_convrot(64).to_dense(), rotate_matrix(H_dense, 64), atol=1e-4, rtol=1e-4)
    assert isinstance(H_d.rotate_convrot(64), BlockDiagHessian)
    assert weighted(W, Wq, H_d) == pytest.approx(weighted(W, Wq, H_dense), rel=1e-4, abs=1e-5)
    for mode in ("ls", "energy", "unit_gain"):
        r1 = compute_channel_refit(W, Wq, H_d, mode=mode)
        r2 = compute_channel_refit(W, Wq, H_dense, mode=mode)
        assert r1 is not None and r2 is not None
        assert torch.allclose(r1[1], r2[1], atol=1e-4, rtol=1e-4)

    # 3. 1D collector + CoD dedup parity with diag(X^T X)
    class ToyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(128, 64, bias=False)
            self.k = nn.Linear(128, 64, bias=False)
            self.out = nn.Linear(64, 64, bias=False)

        def forward(self, x):
            return self.out(self.q(x) + self.k(x))

    mod = ToyNet()
    patcher = SimpleNamespace(model=mod)
    shapes = {"q": (64, 128), "k": (64, 128), "out": (64, 64)}
    c_diag = HessianCollector(shapes, device="cpu", dedup=True, hessian_block="diag")
    c_full = HessianCollector(shapes, device="cpu", dedup=True)
    c_diag.attach(patcher)
    c_full.attach(patcher)
    with torch.inference_mode():
        for _ in range(3):
            mod(torch.randn((4, 16, 128), generator=gen))

    assert c_diag.aliased_layers == 1
    packed_d = c_diag.finish_packed(dtype="corr16")  # corr16 still stores exact FP32 diag
    out_full = c_full.finish()
    for name in shapes:
        assert packed_d[name].block_size == "diag"
        assert torch.allclose(packed_d[name].data, out_full[name].diagonal(), atol=1e-4, rtol=1e-4)

    # 4. Save/load/merge round-trip for layout="diag"
    meta = {"layers": sorted(shapes), "hessian_block": "diag"}
    p1 = tmp_path / "d1.safetensors"
    p2 = tmp_path / "d2.safetensors"
    merged = tmp_path / "dm.safetensors"
    save_bundle(p1, {k: PackedTriangle(data=v.data.clone(), k=v.k, block_size="diag") for k, v in packed_d.items()}, meta, dtype="corr16")
    save_bundle(p2, {k: PackedTriangle(data=v.data.clone(), k=v.k, block_size="diag") for k, v in packed_d.items()}, meta, dtype="fp32")
    stream_merge_bundles([p1, p2], merged, meta, dtype="corr16")

    with load_bundle(merged) as bm:
        assert bm.meta["layout"] == "diag"
        assert bm.meta["dtype"] == "fp32"
        assert bm.meta["hessian_block"] == "diag"
        for name in shapes:
            hd = bm.get_on_device(name, "cpu")
            assert isinstance(hd, DiagHessian)
            assert torch.allclose(hd.diag, 2.0 * out_full[name].diagonal(), atol=1e-4, rtol=1e-4)
            raw = bm.read_raw_host(name)
            hd2 = bm.unpack_raw_to_device(raw, "cpu")
            assert isinstance(hd2, DiagHessian)
            assert torch.allclose(hd2.diag, hd.diag)
            assert torch.allclose(bm[name], torch.diag(hd.diag))

    # 5. Memory estimate is tiny (< 5 MiB for full Anima-sized model!)
    anima_shapes = {
        **{f"blocks.{i}.mlp.layer2": (2048, 8192) for i in range(28)},
        **{f"blocks.{i}.mlp.layer1": (8192, 2048) for i in range(28)},
        **{f"blocks.{i}.self_attn.{p}": (2048, 2048) for i in range(28) for p in ("q_proj", "k_proj", "v_proj", "output_proj")},
    }
    diag_vram = estimate_hessian_gpu_bytes(anima_shapes, packed=True, dedup=True, hessian_block="diag")
    assert diag_vram < 3 * (1 << 20)
    assert diag_bytes(8192) == 32768


@pytest.mark.parametrize("algo_cls", [LDLQ, GPTQ])
@pytest.mark.parametrize(
    "policy,scale,opts",
    [
        ("float8_e4m3fn", "mse", {}),
        ("int8_tensorwise", "mse", {"convrot": False, "per_channel": True}),
        ("int8_tensorwise", "amax", {"convrot": True, "convrot_groupsize": 64}),
        ("mxfp8", "amax", {}),
        ("nvfp4", "amax", {"four_over_six": True, "scale_sweep": True}),
    ],
)
def test_diag_hessian_solver_matches_dense_diag(algo_cls, policy, scale, opts):
    from ditquant.layer_runner import _quantize

    k, n = 128, 32
    gen = torch.Generator().manual_seed(88)
    W = torch.randn((n, k), generator=gen, dtype=torch.bfloat16)
    d = torch.rand((k,), generator=gen, dtype=torch.float32) * 10.0 + 0.05
    H_d = DiagHessian(d)
    H_dense = torch.diag(d)

    # Exact parity under actorder=False (under ConvRot, diag(B^T diag(d) B) is
    # constant within each block so actorder=True breaks exact ties on 1e-7 noise).
    cfg = cfgmod.parse({
        "algorithm": algo_cls.name,
        "scale": scale,
        "rules": [{"match": ["q"], "policy": policy, "options": opts}],
        "calibration": {"ptq": {"damp": 0.01, "actorder": False}},
    })
    qtype = get_type(policy)
    ctx = cfg.context(cfg.rules[0])

    q_diag = _quantize(W, qtype, ctx, "q", None, cfg, torch.device("cpu"), True, H_preloaded=H_d)
    q_dense = _quantize(W, qtype, ctx, "q", None, cfg, torch.device("cpu"), True, H_preloaded=H_dense)
    rel = (q_diag.dequantize().float() - q_dense.dequantize().float()).norm().item() / max(
        q_dense.dequantize().float().norm().item(), 1e-8
    )
    assert rel < 1e-3, f"{algo_cls.name} {policy}: rel_diff={rel:.4e}"

    # Also verify actorder=True produces matching Hessian-weighted objective
    cfg_ao = cfgmod.parse({
        "algorithm": algo_cls.name,
        "scale": scale,
        "rules": [{"match": ["q"], "policy": policy, "options": opts}],
        "calibration": {"ptq": {"damp": 0.01, "actorder": True}},
    })
    q_diag_ao = _quantize(W, qtype, ctx, "q", None, cfg_ao, torch.device("cpu"), True, H_preloaded=H_d)
    q_dense_ao = _quantize(W, qtype, ctx, "q", None, cfg_ao, torch.device("cpu"), True, H_preloaded=H_dense)
    e_diag = weighted(W.float(), q_diag_ao.dequantize().float(), H_dense)
    e_dense = weighted(W.float(), q_dense_ao.dequantize().float(), H_dense)
    assert e_diag == pytest.approx(e_dense, rel=3e-2, abs=1e-4)


@pytest.mark.gpu
def test_diag_hessian_cuda_collector_and_nvfp4_fast_path(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from ditquant.layer_runner import _quantize
    from ditquant.streaming import StreamingSafetensorsWriter

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(512, 128, bias=False)
            self.k = nn.Linear(512, 128, bias=False)

        def forward(self, x):
            return self.q(x) + self.k(x)

    mod = Net().to(device="cuda", dtype=torch.bfloat16)
    patcher = SimpleNamespace(model=mod)
    shapes = {"q": (128, 512), "k": (128, 512)}
    c_diag = HessianCollector(shapes, device="cuda", dedup=True, hessian_block="diag")
    c_full = HessianCollector(shapes, device="cuda", dedup=True)
    c_diag.attach(patcher)
    c_full.attach(patcher)
    gen = torch.Generator(device="cuda").manual_seed(17)
    with torch.inference_mode():
        for _ in range(3):
            mod(torch.randn((2, 64, 512), generator=gen, device="cuda", dtype=torch.bfloat16))
    out_full = c_full.finish()

    bundle_p = tmp_path / "cuda_diag.safetensors"
    aliases: dict[str, str] = {}
    layers_w: set[str] = set()
    with StreamingSafetensorsWriter(bundle_p, expected_tensors=8) as w:
        c_diag.stream_packed_to(w, dtype="fp32", aliases_out=aliases, layers_out=layers_w)
        import json as _json

        rec = _json.dumps(
            {"layout": "diag", "dtype": "fp32", "hessian_block": "diag", "layers": sorted(layers_w), "aliases": aliases}
        )
        w.finalize(bundle_p, metadata={"ditquant": rec})

    with load_bundle(bundle_p) as bun:
        hd = bun.get_on_device("q", "cuda")
        assert isinstance(hd, DiagHessian)
        assert torch.allclose(hd.diag.cpu(), out_full["q"].diagonal(), atol=5e-2, rtol=1e-2)

        # Verify CUDA NVFP4 zero-Cholesky fast path matches dense LDLQ(diag(d))
        W = torch.randn((128, 512), device="cuda", dtype=torch.bfloat16)
        cfg = cfgmod.parse({
            "algorithm": "ldlq",
            "rules": [{"match": ["q"], "policy": "nvfp4", "options": {"four_over_six": True, "scale_sweep": True}}],
            "calibration": {"ptq": {"actorder": "group"}},
        })
        qtype = get_type("nvfp4")
        ctx = cfg.context(cfg.rules[0])
        q_fast = _quantize(W, qtype, ctx, "q", None, cfg, torch.device("cuda"), True, H_preloaded=hd)
        q_ref = _quantize(W, qtype, ctx, "q", None, cfg, torch.device("cuda"), True, H_preloaded=hd.to_dense())
        rel = (q_fast.dequantize().float() - q_ref.dequantize().float()).norm().item() / max(
            q_ref.dequantize().float().norm().item(), 1e-8
        )
        assert rel < 1e-2, f"CUDA NVFP4 diag fast path mismatch: {rel:.4e}"


def test_cumulative_merge_preserves_block_size_and_diag():
    from ditquant.ptq import cumulative

    # Block-diagonal (including tail k=100, and k=0 inferred via block_tril_k_from_len)
    B = 64
    h1 = from_dense(_rand_spd_dense(100, seed=1), B)
    h2 = from_dense(_rand_spd_dense(100, seed=2), B)
    v1 = pack_block_tril_1d(h1.blocks, h1.tail, 100, B)
    v2 = pack_block_tril_1d(h2.blocks, h2.tail, 100, B)
    pt1 = PackedTriangle(data=v1, k=0, block_size=B)
    pt2 = PackedTriangle(data=v2, k=0, block_size=B)
    merged = cumulative.merge({"a": pt1, "a_alias": pt1}, {"a": pt2, "a_alias": pt2})
    assert merged["a"].block_size == B
    assert merged["a"].k == 100
    assert merged["a"].data.data_ptr() == merged["a_alias"].data.data_ptr()
    assert torch.allclose(merged["a"].unpack(), h1.to_dense() + h2.to_dense(), atol=1e-5)

    # 1-D diag merge (note: merge mutates `d1` in-place when refcount == 1)
    d1 = torch.linspace(1.0, 4.0, 64)
    d2 = torch.linspace(2.0, 5.0, 64)
    expected_d = d1 + d2
    md = cumulative.merge(
        {"x": PackedTriangle(data=d1, k=0, block_size="diag")},
        {"x": PackedTriangle(data=d2, k=0, block_size="diag")},
    )
    assert md["x"].block_size == "diag"
    assert md["x"].k == 64
    assert torch.allclose(md["x"].unpack(), torch.diag(expected_d))

    # Mismatched block_size must raise
    with pytest.raises(ValueError, match="different hessian_block"):
        cumulative.merge(
            {"x": PackedTriangle(data=v1.clone(), k=100, block_size=B)},
            {"x": PackedTriangle(data=d1.clone(), k=64, block_size="diag")},
        )


def test_nvfp4_sweep_diag_all_and_single_sweep_in_layer_runner(monkeypatch):
    from ditquant.layer_runner import _quantize
    from ditquant.ptq.kernels.nvfp4_sweep import nvfp4_sweep_diag_all, nvfp4_sweep_hessian

    # 1. Exact CPU (and CUDA when available) parity with 2-D nvfp4_sweep_hessian(diag_embed(d))
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        gen = torch.Generator(device="cpu").manual_seed(202)
        w = torch.randn((48, 128), generator=gen, dtype=torch.float32).to(dev)
        w[3] = 0.0  # zero-row edge case
        d = (torch.rand((128,), generator=gen, dtype=torch.float32) * 5.0 + 0.05).to(dev)
        d[16:32] = 0.0  # dead block -> falls back to unweighted MSE (eye)
        s = w.abs().amax() / (256.0 * 6.0)
        h_blk = DiagHessian(d).extract_diag_blocks(16)
        bs_1d = nvfp4_sweep_diag_all(w, s, d, block_size=16)
        bs_2d = nvfp4_sweep_hessian(w, s, h_blk, block_size=16)
        assert torch.equal(bs_1d.view(torch.uint8), bs_2d.view(torch.uint8)), f"mismatch on {dev}"

    # 2. Verify layer_runner runs ONLY ONE 1-D sweep (0 fit_all_diag calls) on owner + cached sibling
    qtype = get_type("nvfp4")
    fit_calls = []
    orig_fit_all = qtype.fit_all_diag

    def _spy_fit(*args, **kwargs):
        fit_calls.append(1)
        return orig_fit_all(*args, **kwargs)

    monkeypatch.setattr(qtype, "fit_all_diag", _spy_fit)
    cfg = cfgmod.parse({
        "algorithm": "ldlq",
        "rules": [{"match": ["q", "k"], "policy": "nvfp4", "options": {"four_over_six": True, "scale_sweep": True}}],
        "calibration": {"ptq": {"actorder": "group"}},
    })
    ctx = cfg.context(cfg.rules[0])
    gen = torch.Generator().manual_seed(7)
    W1 = torch.randn((32, 128), generator=gen, dtype=torch.bfloat16)
    W2 = torch.randn((32, 128), generator=gen, dtype=torch.bfloat16)
    H_d = DiagHessian(torch.rand((128,), generator=gen) + 0.1)
    cache: dict = {}
    q1 = _quantize(W1, qtype, ctx, "q", None, cfg, torch.device("cpu"), True, H_preloaded=H_d, state_cache=cache, canon_key="q", cache_state=True)
    q2_cached = _quantize(W2, qtype, ctx, "k", None, cfg, torch.device("cpu"), True, H_preloaded=H_d, state_cache=cache, canon_key="q", cache_state=True)
    q2_fresh = _quantize(W2, qtype, ctx, "k", None, cfg, torch.device("cpu"), True, H_preloaded=H_d, state_cache={}, canon_key="k", cache_state=False)
    assert fit_calls == [], "nvfp4 + DiagHessian must not run duplicate fit_all_diag sweep"
    assert torch.equal(q2_cached.dequantize(), q2_fresh.dequantize())
    assert q1.dequantize().shape == W1.shape


def test_diag_convrot_scale_mse_avoids_djj_collapse():
    from ditquant.layer_runner import _quantize

    # Strong outlier channel inside a 64-wide ConvRot block creates high D_jj dynamic range;
    # verify layer_runner uses H_rot.diagonal() instead of D_jj for both owner & cached sibling.
    gen = torch.Generator().manual_seed(19)
    W = torch.randn((32, 128), generator=gen, dtype=torch.bfloat16)
    d = torch.full((128,), 0.01, dtype=torch.float32)
    d[0] = 500.0
    d[64] = 50.0
    H_d = DiagHessian(d)

    cfg = cfgmod.parse({
        "algorithm": "ldlq",
        "scale": "mse",
        "rules": [{"match": ["q", "k"], "policy": "int8_tensorwise", "options": {"convrot": True, "convrot_groupsize": 64}}],
        "calibration": {"ptq": {"damp": 0.01, "actorder": False}},
    })
    qtype = get_type("int8_tensorwise")
    ctx = cfg.context(cfg.rules[0])

    # Manual reference using H_rot.diagonal()
    w_rot = qtype.rotate_weight(W, ctx).float()
    H_rot = qtype.rotate_matrix(H_d, ctx)
    algo = LDLQ(block=128, damp=0.01, actorder=False)
    st = algo.prepare(w_rot, H_rot)
    g_hdiag = qtype.freeze(w_rot, ctx, rotated=True, H=H_rot.diagonal().clamp_min(1e-12))
    q_ref = qtype.quantize(algo.run(w_rot, g_hdiag, qtype, st), ctx, scale=g_hdiag, prepared=True, orig_dtype=W.dtype)

    cache: dict = {}
    q_owner = _quantize(W, qtype, ctx, "q", None, cfg, torch.device("cpu"), True, H_preloaded=H_d, state_cache=cache, canon_key="q", cache_state=True)
    q_sibling = _quantize(W, qtype, ctx, "k", None, cfg, torch.device("cpu"), True, H_preloaded=H_d, state_cache=cache, canon_key="q", cache_state=True)
    assert torch.equal(q_owner.dequantize(), q_ref.dequantize())
    assert torch.equal(q_sibling.dequantize(), q_ref.dequantize())


def test_auto_oas_shrinkage_dual_scope_nvfp4_and_timing(monkeypatch):
    import json as _json
    from pathlib import Path

    from ditquant import provenance
    from ditquant.layer_runner import _quantize
    from ditquant.ptq.block_diag import auto_shrink_hessian
    from ditquant.timing import estimate_quantize_time
    from webui.services.config_cli import inspect_config_text

    # 1. OAS per-block adaptivity: noisy near-diagonal block shrinks MORE than strongly correlated block
    gen = torch.Generator().manual_seed(303)
    B = 64
    x_weak = torch.randn((256, B), generator=gen)
    h_weak = (x_weak.T @ x_weak) / 256.0
    z = torch.randn((256, 3), generator=gen)
    w_strong = torch.randn((3, B), generator=gen)
    x_strong = z @ w_strong + 0.1 * torch.randn((256, B), generator=gen)
    h_strong = (x_strong.T @ x_strong) / 256.0
    H_bd = BlockDiagHessian(torch.stack([h_weak, h_strong], dim=0), None, B, 2 * B)
    orig_blocks = H_bd.blocks.clone()

    s_4p = auto_shrink_hessian(H_bd, n_prompts=4)
    s_64p = auto_shrink_hessian(H_bd, n_prompts=64)
    assert torch.equal(H_bd.blocks, orig_blocks)  # non-destructive
    assert torch.equal(s_4p.diagonal(), H_bd.diagonal())  # exact diagonal invariance
    assert torch.linalg.eigvalsh(s_4p.to_dense()).min().item() >= -1e-6

    # Measure effective off-diagonal retention (1 - lam_b) per block
    off_mask = ~torch.eye(B, dtype=torch.bool)
    ret_weak_4 = (s_4p.blocks[0][off_mask].abs().mean() / h_weak[off_mask].abs().mean()).item()
    ret_strong_4 = (s_4p.blocks[1][off_mask].abs().mean() / h_strong[off_mask].abs().mean()).item()
    ret_weak_64 = (s_64p.blocks[0][off_mask].abs().mean() / h_weak[off_mask].abs().mean()).item()
    assert ret_weak_4 < ret_strong_4, "weakly correlated block should shrink more than structured block"
    assert ret_weak_4 < ret_weak_64, "fewer prompts should shrink more than 64 prompts"

    # Commutes with positive diagonal AWQ scaling `pqs`
    pqs = torch.rand((2 * B,), generator=gen) + 0.5
    assert torch.allclose(
        auto_shrink_hessian(H_bd.scale_channels(pqs), n_prompts=8).to_dense(),
        auto_shrink_hessian(H_bd, n_prompts=8).scale_channels(pqs).to_dense(),
        atol=1e-4,
        rtol=1e-4,
    )
    # DiagHessian is a no-op
    hd = DiagHessian(torch.ones(64))
    assert shrink_hessian(hd, "auto", n_prompts=8) is hd

    # Partial dead columns (e.g. 24 dead channels inside a 64-wide structured block)
    # must compute OAS on `p_act = 40`, NOT clamp `off2` to 1e-6 and force max_lam=0.5.
    h_partial_dead = h_strong.clone()
    h_partial_dead[:24, :] = 0.0
    h_partial_dead[:, :24] = 0.0
    from ditquant.ptq.block_diag import _oas_block_lambda

    lam_pdead = float(_oas_block_lambda(h_partial_dead, n_eff=256.0, max_lam=0.5).item())
    lam_live_sub = float(_oas_block_lambda(h_strong[24:, 24:], n_eff=256.0, max_lam=0.5).item())
    assert lam_pdead == pytest.approx(lam_live_sub, abs=1e-5)
    assert lam_pdead < 0.2

    # Sequential mode `auto` shrinkage reads `per_block` when `hess` is a plain dict (no `.meta`)
    seen_np = []
    import ditquant.ptq.block_diag as bdmod

    orig_shrink = bdmod.shrink_hessian

    def _spy_shrink(H, lam, *, n_prompts=None):
        seen_np.append(n_prompts)
        return orig_shrink(H, lam, n_prompts=n_prompts)

    monkeypatch.setattr(bdmod, "shrink_hessian", _spy_shrink)
    cfg_seq_auto = cfgmod.parse({
        "algorithm": "ldlq",
        "rules": [{"match": ["q"], "policy": "float8_e4m3fn"}],
        "calibration": {
            "mode": "sequential",
            "sequential": {"per_block": 3},
            "ptq": {"hessian_shrinkage": "auto"},
        },
    })
    W_sq = torch.randn((16, B), generator=gen, dtype=torch.bfloat16)
    _quantize(
        W_sq,
        get_type("float8_e4m3fn"),
        cfg_seq_auto.context(cfg_seq_auto.rules[0]),
        "q",
        {"q": h_strong.clone()},
        cfg_seq_auto,
        torch.device("cpu"),
        True,
    )
    assert seen_np == [3]
    monkeypatch.setattr(bdmod, "shrink_hessian", orig_shrink)

    # 2. Config, CLI, provenance, WebUI schema checks for "auto" & invalid hessian_block
    cfg_auto = cfgmod.parse({
        "algorithm": "ldlq",
        "rules": [{"match": ["q"], "policy": "nvfp4"}],
        "calibration": {"ptq": {"hessian_shrinkage": "auto"}},
    })
    assert cfgmod.calibration_settings(cfg_auto)["hessian_shrinkage"] == "auto"
    assert _json.loads(provenance.build(cfg_auto)["ditquant"])["calibration"]["hessian_shrinkage"] == "auto"
    args_a = build_parser().parse_args(["--policy", "nvfp4", "-a", "ldlq", "--hessian-shrinkage", "auto", "a", "b"])
    assert cfgmod.calibration_settings(_overrides(cfgmod.single_policy("nvfp4", "amax", "ldlq"), args_a))["hessian_shrinkage"] == "auto"

    repo_root = Path(__file__).resolve().parents[1]
    ok_auto = inspect_config_text(repo_root, "algorithm: ldlq\nrules: [{match: ['q'], policy: nvfp4}]\ncalibration:\n  ptq:\n    hessian_shrinkage: auto\n")
    assert ok_auto["ok"] and not ok_auto["schema_errors"]
    bad_hb = inspect_config_text(repo_root, "algorithm: ldlq\nrules: [{match: ['q'], policy: nvfp4}]\ncalibration:\n  global:\n    hessian_block: 50\n")
    assert any("hessian_block" in e for e in bad_hb["schema_errors"])

    # 3. Dual-scope NVFP4 shrinkage: freeze() receives UNSHRUNK 16x16 blocks while prepare() gets SHRUNK H
    qtype = get_type("nvfp4")
    seen_freeze_H = []
    orig_freeze = qtype.freeze

    def _spy_freeze(w, ctx, *, rotated=False, H=None):
        seen_freeze_H.append(H.clone() if H is not None else None)
        return orig_freeze(w, ctx, rotated=rotated, H=H)

    monkeypatch.setattr(qtype, "freeze", _spy_freeze)
    cfg_s = cfgmod.parse({
        "algorithm": "ldlq",
        "rules": [{"match": ["q"], "policy": "nvfp4", "options": {"four_over_six": True, "scale_sweep": True}}],
        "calibration": {"ptq": {"hessian_shrinkage": 0.3, "actorder": True}},
    })
    W = torch.randn((32, 2 * B), generator=gen, dtype=torch.bfloat16)
    _quantize(W, qtype, cfg_s.context(cfg_s.rules[0]), "q", None, cfg_s, torch.device("cpu"), True, H_preloaded=H_bd)
    assert len(seen_freeze_H) == 1 and seen_freeze_H[0] is not None
    assert torch.allclose(seen_freeze_H[0], H_bd.extract_diag_blocks(16), atol=1e-6)

    # 4. Timing estimator reflects hessian_block speedups
    common = dict(mode="global", algorithm="ldlq", model_bytes=4 << 30, total_params=2_000_000_000, sum_k3=1e13, n_prompts=8, steps=8, cfg_val=1.0, needs_hessian=True)
    t_full = estimate_quantize_time(**common, hessian_block=None).mid_s
    t_b256 = estimate_quantize_time(**common, hessian_block=256).mid_s
    t_diag = estimate_quantize_time(**common, hessian_block="diag").mid_s
    assert t_diag < t_b256 < t_full


def test_projected_bundle_and_find_projectable_bundle(tmp_path):
    """Idea B: Full / wider-B cached bundles project cleanly to narrower B or diag with 0s calibration."""
    from ditquant.ptq.block_diag import project_dense_to_block_diag, project_hessian
    from ditquant.ptq.calibration import find_projectable_bundle
    from ditquant.ptq.cumulative import prompt_hash
    from ditquant.ptq.hessian import Bundle, PackedTriangle, ProjectedBundle, pack, save_bundle
    from ditquant.safetensors_meta import hashes_hash16

    gen = torch.Generator().manual_seed(404)
    K = 320  # non-multiple of 128 -> 2 full blocks (128) + tail (64)
    X = torch.randn((512, K), generator=gen)
    H_full = (X.T @ X).float()
    H_full = 0.5 * (H_full + H_full.T)

    # 1. Pure tensor projections
    bd128 = project_dense_to_block_diag(H_full, 128)
    assert isinstance(bd128, BlockDiagHessian)
    assert bd128.block_size == 128 and bd128.k == K
    assert torch.allclose(bd128.blocks[0], H_full[:128, :128])
    assert torch.allclose(bd128.blocks[1], H_full[128:256, 128:256])
    assert bd128.tail is not None and torch.allclose(bd128.tail, H_full[256:, 256:])

    diag_from_full = project_hessian(H_full, "diag")
    assert isinstance(diag_from_full, DiagHessian)
    assert torch.allclose(diag_from_full.diag, H_full.diagonal().clamp_min(0.0))

    bd64_from_128 = project_hessian(bd128, 64)
    assert isinstance(bd64_from_128, BlockDiagHessian)
    assert torch.allclose(bd64_from_128.to_dense(), project_dense_to_block_diag(H_full, 64).to_dense())

    diag_from_128 = project_hessian(bd128, "diag")
    assert isinstance(diag_from_128, DiagHessian)
    assert torch.allclose(diag_from_128.diag, H_full.diagonal().clamp_min(0.0))

    with pytest.raises(ValueError):
        project_hessian(bd128, 96)  # 128 % 96 != 0

    # 2. ProjectedBundle over saved Full fp32 and corr16 bundles (sync + async raw prefetch paths)
    prompts = ["p0", "p1", "p2", "p3"]
    phashes = [prompt_hash(p) for p in prompts]
    base_meta = {
        "source": {"name": "model.safetensors", "bytes": 1234, "sha256_16": "a" * 16},
        "arch": "b" * 16,
        "clip": None,
        "steps": 8,
        "resolution": 1024,
        "aspect_ratios": ["1:1"],
        "cfg": 1.0,
        "seed": 39,
        "sampler": "euler",
        "scheduler": "simple",
        "negative": "",
        "compute_dtype": "auto",
        "prompts": hashes_hash16(phashes),
        "n_prompts": len(prompts),
        "prompt_hashes": phashes,
        "extras": None,
        "layers": ["blocks.0.attn.q", "blocks.0.attn.k"],
    }

    p_fp32 = tmp_path / "full_fp32.safetensors"
    pt_shared = PackedTriangle(pack(H_full), None, k=K)
    save_bundle(
        p_fp32,
        {"blocks.0.attn.q": pt_shared, "blocks.0.attn.k": pt_shared},
        {**base_meta, "dtype": "fp32", "hessian_block": None},
        dtype="fp32",
    )
    p_c16 = tmp_path / "full_corr16.safetensors"
    pt_shared2 = PackedTriangle(pack(H_full), None, k=K)
    save_bundle(
        p_c16,
        {"blocks.0.attn.q": pt_shared2, "blocks.0.attn.k": pt_shared2},
        {**base_meta, "dtype": "corr16", "hessian_block": None},
        dtype="corr16",
    )

    with Bundle(p_fp32) as bf:
        pb128 = ProjectedBundle(bf, 128)
        assert pb128.canonical("blocks.0.attn.k") == pb128.canonical("blocks.0.attn.q")
        got_sync = pb128.get("blocks.0.attn.q")
        got_async = pb128.unpack_raw_to_device(pb128.read_raw_host("blocks.0.attn.q"), torch.device("cpu"))
        assert isinstance(got_sync, BlockDiagHessian) and isinstance(got_async, BlockDiagHessian)
        assert torch.allclose(got_sync.to_dense(), bd128.to_dense(), atol=1e-5)
        assert torch.allclose(got_async.to_dense(), bd128.to_dense(), atol=1e-5)

        pb_diag = ProjectedBundle(bf, "diag")
        d_async = pb_diag.unpack_raw_to_device(pb_diag.read_raw_host("blocks.0.attn.q"), torch.device("cpu"))
        assert isinstance(d_async, DiagHessian)
        assert torch.allclose(d_async.diag, diag_from_full.diag, atol=1e-5)

    # corr16 -> diag fast path reads ONLY the 1D H_diag tensor (no int16 tril unpack)
    with Bundle(p_c16) as bc:
        pb_c16_diag = ProjectedBundle(bc, "diag")
        raw_fast = pb_c16_diag.read_raw_host("blocks.0.attn.q")
        assert len(raw_fast) == 4 and raw_fast[2] is False and raw_fast[3] == "diag"
        d_fast = pb_c16_diag.unpack_raw_to_device(raw_fast, torch.device("cpu"))
        assert isinstance(d_fast, DiagHessian)
        assert torch.allclose(d_fast.diag, H_full.diagonal().clamp_min(0.0), atol=1e-4, rtol=1e-4)

    # 3. find_projectable_bundle matches exact prompt coverage and rejects mismatched prompts/steps
    hdir = tmp_path / "hcache"
    hdir.mkdir()
    p4_file = tmp_path / "p4.txt"
    p4_file.write_text("\n".join(prompts) + "\n", encoding="utf-8")
    p5_file = tmp_path / "p5.txt"
    p5_file.write_text("\n".join([*prompts, "p_unseen"]) + "\n", encoding="utf-8")
    from ditquant.safetensors_meta import (
        hessian_exact_key,
        hessian_settings_key,
        hessian_settings_parts,
    )

    def _make_ident(hb, *, steps=8, phs=phashes):
        pts = hessian_settings_parts(
            "a" * 16, "b" * 16, None, steps, 1024, 1.0, 39, "euler", "simple", "", "auto",
            aspect_ratios=["1:1"], hessian_block=hb,
        )
        sk = hessian_settings_key(pts)
        ph = hashes_hash16(phs)
        return {
            **base_meta,
            "steps": steps,
            "hessian_block": hb,
            "prompts": ph,
            "n_prompts": len(phs),
            "prompt_hashes": phs,
            "shapes": {"blocks.0.attn.q": [K, K], "blocks.0.attn.k": [K, K]},
            "settings_key": sk,
            "key": hessian_exact_key(pts, ph),
        }

    full_ident = _make_ident(None)
    cum_full = hdir / f"{'a' * 16}-{full_ident['settings_key']}-cum.safetensors"
    pt_cum = PackedTriangle(pack(H_full), None, k=K)
    save_bundle(
        cum_full,
        {"blocks.0.attn.q": pt_cum, "blocks.0.attn.k": pt_cum},
        {**base_meta, "dtype": "corr16", "hessian_block": None},
        dtype="corr16",
    )

    cfg_b256 = cfgmod.parse({
        "algorithm": "ldlq",
        "rules": [{"match": [""], "policy": "int8_tensorwise"}],
        "calibration": {
            "prompts": str(p4_file),
            "global": {"hessian_block": 256, "hessian_dtype": "corr16"},
        },
    })
    cfg_b256_f32 = cfgmod.parse({
        "algorithm": "ldlq",
        "rules": [{"match": [""], "policy": "int8_tensorwise"}],
        "calibration": {
            "prompts": str(p4_file),
            "global": {"hessian_block": 256, "hessian_dtype": "fp32"},
        },
    })
    cfg_diag = cfgmod.parse({
        "algorithm": "ldlq",
        "rules": [{"match": [""], "policy": "int8_tensorwise"}],
        "calibration": {
            "prompts": str(p4_file),
            "global": {"hessian_block": "diag", "hessian_dtype": "fp32"},
        },
    })
    cfg_diag_5p = cfgmod.parse({
        "algorithm": "ldlq",
        "rules": [{"match": [""], "policy": "int8_tensorwise"}],
        "calibration": {
            "prompts": str(p5_file),
            "global": {"hessian_block": "diag", "hessian_dtype": "fp32"},
        },
    })

    want_b256 = _make_ident(256)
    hit_b256 = find_projectable_bundle(cfg_b256, "model.safetensors", want_b256, hdir, dtype="corr16")
    assert hit_b256 is not None and hit_b256[0] == cum_full and hit_b256[1] is None

    # Full corr16 cannot satisfy dtype="fp32" for B=256, but CAN project to diag (H_diag is exact FP32!)
    assert find_projectable_bundle(cfg_b256_f32, "model.safetensors", want_b256, hdir, dtype="fp32") is None
    want_diag = _make_ident("diag")
    hit_diag = find_projectable_bundle(cfg_diag, "model.safetensors", want_diag, hdir, dtype="fp32")
    assert hit_diag is not None and hit_diag[0] == cum_full

    # Different prompts or steps -> returns None (does NOT silently project an unrelated bundle)
    want_diff_steps = _make_ident("diag", steps=4)
    assert find_projectable_bundle(cfg_diag, "model.safetensors", want_diff_steps, hdir, dtype="fp32") is None
    want_extra_prompt = _make_ident("diag", phs=[*phashes, prompt_hash("p_unseen")])
    assert find_projectable_bundle(cfg_diag_5p, "model.safetensors", want_extra_prompt, hdir, dtype="fp32") is None

