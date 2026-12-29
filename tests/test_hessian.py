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
