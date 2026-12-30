"""Hessian bundle storage: triangular packing, manifest, overlay."""
import pytest
import torch

from ditquant.ptq.hessian import (
    Overlay,
    load_bundle,
    pack,
    read_manifest,
    save_bundle,
    unpack,
)


def test_roundtrip_exact_for_symmetric():
    torch.manual_seed(0)
    for k in (1, 2, 3, 7, 16, 33):
        a = torch.randn(k, k)
        H = a + a.t()  # exactly symmetric
        v = pack(H)
        assert v.numel() == k * (k + 1) // 2
        assert torch.equal(unpack(v), H), f"k={k}"


def test_roundtrip_close_for_covariance():
    # BLAS covariances are symmetric only to float noise; the mirror step
    # keeps the lower half and reuses it for the upper half.
    torch.manual_seed(0)
    for k in (7, 33):
        a = torch.randn(64, k)
        H = a.t() @ a
        assert torch.allclose(unpack(pack(H)), H, atol=1e-6)


def test_size_is_half():
    assert pack(torch.eye(64)).numel() * 2 == 64 * 65


def test_fp16_roundtrip():
    torch.manual_seed(0)
    a = torch.randn(256, 256)
    H = a.t() @ a
    s = H.abs().max()
    back = unpack(pack(H / s).to(torch.float16)).float() * s
    assert torch.allclose(back, H, rtol=2e-3, atol=1e-3)


def test_rejects_bad_length():
    with pytest.raises(ValueError):
        unpack(torch.zeros(9))  # 9 is not a triangular number


def test_default_bundle_is_fp32_and_fp16_opt_in(tmp_path):
    torch.manual_seed(0)
    a = torch.randn(64, 64)
    ref = a.t() @ a
    path = tmp_path / "b.safetensors"
    save_bundle(path, {"layer": ref.clone()}, {"layers": ["layer"]})
    assert [p.name for p in tmp_path.iterdir()] == ["b.safetensors"]
    b = load_bundle(path)
    assert b.meta["dtype"] == "fp32"
    assert b.meta["layout"] == "triangle"
    # Triangle layout mirrors the lower half exactly in FP32.
    sym_ref = torch.tril(ref) + torch.tril(ref, -1).t()
    assert torch.equal(b["layer"], sym_ref)

    p16 = tmp_path / "b16.safetensors"
    save_bundle(p16, {"layer": ref.clone()}, {"layers": ["layer"]}, dtype="fp16")
    b16 = load_bundle(p16)
    assert b16.meta["dtype"] == "fp16"
    assert b16.meta["layout"] == "triangle"
    got16 = b16["layer"]
    assert float((got16 - ref).abs().max() / ref.abs().max()) < 5e-3


def test_manifest_is_readable_without_torch(tmp_path):
    path = tmp_path / "b.safetensors"
    save_bundle(path, {"a": torch.eye(4)}, {"layers": ["a"], "steps": 8})
    meta = read_manifest(path)
    assert meta["layers"] == ["a"]
    assert meta["steps"] == 8
    assert meta["layout"] == "triangle"


def test_a_failed_write_leaves_no_file(tmp_path):
    path = tmp_path / "b.safetensors"
    with pytest.raises(TypeError):
        save_bundle(path, {"a": torch.eye(4)}, {"layers": [object()]})
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_missing_layer_returns_none(tmp_path):
    path = tmp_path / "b.safetensors"
    save_bundle(path, {"a": torch.eye(4)}, {"layers": ["a"]})
    b = load_bundle(path)
    assert b.get("b") is None
    assert "a" in b


def test_a_bundle_can_hold_no_hessians(tmp_path):
    path = tmp_path / "b.safetensors"
    save_bundle(path, {}, {"layers": [], "nonlinear": ["blocks.0.table"]})
    b = load_bundle(path)
    assert len(b) == 0
    assert b.meta["nonlinear"] == ["blocks.0.table"]


def test_overlay_reads_extras_before_the_base(tmp_path):
    base_path = tmp_path / "base.safetensors"
    extra_path = tmp_path / "extras.safetensors"
    save_bundle(base_path, {"a": torch.eye(4), "b": torch.eye(4)}, {"layers": ["a", "b"]})
    save_bundle(extra_path, {"c": torch.eye(4)}, {"layers": ["c"], "extras": "x"})
    base = load_bundle(base_path)
    overlay = Overlay(base, load_bundle(extra_path))
    assert len(overlay) == 3
    assert "c" in overlay
    assert overlay.get("c") is not None
    assert overlay.get("a") is not None
    assert overlay.get("z") is None
    assert overlay.keys() == ["a", "b", "c"]
    assert overlay.meta == base.meta


def test_corr16_roundtrip_preserves_high_dynamic_range_and_zero_channels(tmp_path):
    """corr16 keeps exact FP32 diagonal and 15-bit off-diagonal correlation across 1e8 scale span."""
    from ditquant.ptq import cumulative
    from ditquant.ptq.hessian import (
        PackedTriangle,
        pack,
        pack_corr16_tril_1d,
        unpack_corr16_dense,
        unpack_corr16_tril_1d,
    )

    torch.manual_seed(17)
    k = 131  # non-multiple of tile size (64/128)
    # Construct PSD Hessian whose diagonal spans 1e-4 to 1e+4 (1e8 dynamic range) + a dead channel.
    scales = torch.logspace(-2, 2, k, dtype=torch.float32)
    scales[0] = 0.0
    scales[k // 2] = 0.0
    x = torch.randn(512, k, dtype=torch.float32) * scales[None, :]
    H = (x.T @ x) / 512.0
    # Simulate tiny negative diagonal residual (-1e-9) from Copy-on-Divergence rewind.
    H[k // 2, k // 2] = -1e-9

    tril_f32 = pack(H)
    c_i16, diag_f32 = pack_corr16_tril_1d(tril_f32, k)
    assert c_i16.dtype == torch.int16
    assert diag_f32.dtype == torch.float32
    assert torch.equal(diag_f32, H.diagonal())
    assert int(c_i16[0]) == 0  # dead channel diagonal stays 0

    # 1-D tril decode and dense decode must agree and preserve exact diagonal & tiny channels.
    tril_dec = unpack_corr16_tril_1d(c_i16, diag_f32)
    dense_dec = unpack_corr16_dense(c_i16, diag_f32)
    assert torch.allclose(unpack(tril_dec), dense_dec, atol=1e-6, rtol=1e-6)
    assert torch.equal(dense_dec.diagonal(), H.diagonal())
    assert float(dense_dec[0].abs().max()) == 0.0
    assert torch.equal(dense_dec[k // 2, k // 2], H[k // 2, k // 2])
    off_row = dense_dec[k // 2].clone()
    off_row[k // 2] = 0.0
    assert float(off_row.abs().max()) == 0.0
    assert torch.isfinite(dense_dec).all()

    # Normalized correlation error is bounded by 0.5 / 32767 (~1.53e-5) across ALL scale regimes!
    sd = H.diagonal().clamp_min(0).sqrt()
    inv_sd = torch.where(sd > 0, 1.0 / sd.clamp_min(1e-38), torch.zeros_like(sd))
    corr_ref = H * inv_sd[:, None] * inv_sd[None, :]
    corr_dec = dense_dec * inv_sd[:, None] * inv_sd[None, :]
    assert float((corr_ref - corr_dec).abs().max()) < 2.5e-5

    # Bundle round-trip with shared-storage alias dedup + read_raw_host / unpack_raw_to_device + merge.
    pt = PackedTriangle(data=c_i16, diag=diag_f32, k=k)
    pt_alias = PackedTriangle(data=c_i16, diag=diag_f32, k=k)
    bundle_path = tmp_path / "corr16.safetensors"
    save_bundle(bundle_path, {"a": pt, "b": pt_alias, "c": H.clone()}, {"layers": ["a", "b", "c"]}, dtype="corr16")

    b = load_bundle(bundle_path)
    assert b.meta["dtype"] == "corr16"
    assert b.meta.get("aliases") == {"b": "a"}
    assert b.canonical("b") == "a"
    assert torch.equal(b["a"], b["b"])
    assert torch.equal(b["a"], dense_dec)
    assert torch.equal(b["c"], dense_dec)
    assert torch.allclose(b.get_tril_fp32("a"), tril_dec, atol=1e-6, rtol=1e-6)

    raw = b.read_raw_host("b")
    assert raw is not None and raw[0].dtype == torch.int16 and raw[1] is not None and raw[2] is True
    unpacked_cpu = b.unpack_raw_to_device(raw, "cpu")
    assert torch.equal(unpacked_cpu, dense_dec)

    # Cumulative merge of corr16 PackedTriangle + fp32 PackedTriangle produces exact sum.
    merged = cumulative.merge(
        {"a": PackedTriangle(data=c_i16, diag=diag_f32, k=k)},
        {"a": PackedTriangle(data=tril_f32.clone(), k=k)},
    )
    assert torch.allclose(merged["a"].unpack(), dense_dec + H, atol=1e-4, rtol=1e-4)
    b.close()


def test_hessian_dtype_corr16_config_cli_and_bundle_rank():
    from pathlib import Path

    from ditquant import cli
    from ditquant import config as cfgmod
    from ditquant.ptq.calibration import _bundle_dtype_ok
    from webui.services import env as web_env
    from webui.services import inspect as web_inspect

    cfg = cfgmod.parse({
        "algorithm": "ldlq",
        "rules": [{"match": ["blocks."], "policy": "int8_tensorwise"}],
        "calibration": {"mode": "global", "global": {"hessian_dtype": "corr16"}},
    })
    assert cfgmod.calibration_settings(cfg)["hessian_dtype"] == "corr16"

    # Legacy "fp16" in config or CLI maps transparently to "corr16"; WebUI exposes ["fp32", "corr16"].
    cfg_legacy = cfgmod.parse({
        "algorithm": "ldlq",
        "rules": [{"match": ["blocks."], "policy": "int8_tensorwise"}],
        "calibration": {"mode": "global", "global": {"hessian_dtype": "fp16"}},
    })
    assert cfg_legacy.calibration["global"]["hessian_dtype"] == "corr16"
    assert cfgmod.calibration_settings(cfg_legacy)["hessian_dtype"] == "corr16"

    args = cli.build_parser().parse_args(["--hessian-dtype", "corr16", "configs/all-fp8.yaml", "s.safetensors", "d.safetensors"])
    assert args.hessian_dtype == "corr16"
    args_legacy = cli.build_parser().parse_args(["--hessian-dtype", "fp16", "configs/all-fp8.yaml", "s.safetensors", "d.safetensors"])
    assert args_legacy.hessian_dtype == "corr16"
    assert web_env.get_schema(Path(__file__).resolve().parent.parent)["hessian_dtypes"] == ["fp32", "corr16"]

    # Precision hierarchy: fp32 >= corr16 >= fp16 must agree across core and WebUI.
    cases = [
        ("fp32", "fp32", True),
        ("fp32", "corr16", True),
        ("fp32", "fp16", True),
        ("corr16", "fp32", False),
        ("corr16", "corr16", True),
        ("corr16", "fp16", True),
        ("fp16", "fp32", False),
        ("fp16", "corr16", False),
        ("fp16", "fp16", True),
    ]
    for have, want, expected in cases:
        assert _bundle_dtype_ok({"dtype": have}, want) is expected
        assert web_inspect._bundle_dtype_matches({"dtype": have}, want) is expected
