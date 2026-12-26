"""Unit tests for optional calibrated static `input_scale` (NVFP4 / FP8)."""
from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from ditquant import cli, config
from ditquant.checkpoint import Writer
from ditquant.ptq.calibration import _merge_input_amax
from ditquant.ptq.hessian import Overlay, load_bundle, save_bundle
from ditquant.ptq.hooks import HessianCollector, InputAmaxCollector
from ditquant.quant_type import QuantContext, UnsupportedError
from ditquant.quant_type import get as get_type
from ditquant.source import Source


def test_normalize_input_scale_and_rule_options_validation():
    assert config.normalize_input_scale(False) is None
    assert config.normalize_input_scale(None) is None
    assert config.normalize_input_scale(True) == 1.0
    assert config.normalize_input_scale("max") == 1.0
    assert config.normalize_input_scale(1.25) == pytest.approx(1.25)
    assert config.normalize_input_scale(2) == pytest.approx(2.0)

    for bad in ("p99", 0, -1.0, float("nan"), float("inf"), [1.0]):
        with pytest.raises(UnsupportedError):
            config.normalize_input_scale(bad)

    # input_scale belongs in rules[].options on formats that support it, NOT calibration:
    with pytest.raises(config.ConfigError, match="input_scale"):
        config.parse(
            {
                "rules": [{"match": [""], "policy": "nvfp4"}],
                "calibration": {"input_scale": 1.25},
            }
        )

    for pol in ("nvfp4", "float8_e4m3fn", "float8_e5m2"):
        cfg = config.parse(
            {"rules": [{"match": [""], "policy": pol, "options": {"input_scale": 1.25}}]}
        )
        qt = get_type(pol)
        assert qt.input_scale_multiplier(cfg.context(cfg.rules[0])) == pytest.approx(1.25)

    for pol in ("int8_tensorwise", "convrot_w4a4", "asym_w4a8_int8", "mxfp8"):
        with pytest.raises(UnsupportedError, match="input_scale"):
            config.parse(
                {"rules": [{"match": [""], "policy": pol, "options": {"input_scale": True}}]}
            )


def test_no_global_input_scale_or_awq_cli_flags():
    p = cli.build_parser()
    for bad_flag in ("--input-scale", "--no-input-scale", "--awq"):
        with pytest.raises(SystemExit):
            p.parse_args([bad_flag, "a.safetensors", "b.safetensors"])


def test_quant_type_make_input_scale_contract():
    ctx = QuantContext()
    nv = get_type("nvfp4")
    assert nv.supports_input_scale is True
    s_nv = nv.make_input_scale(2688.0, ctx)
    assert s_nv is not None and s_nv.shape == (1,) and s_nv.dtype == torch.float32
    assert float(s_nv.item()) == pytest.approx(1.0)
    assert nv.make_input_scale(0.0, ctx) is None

    fp8 = get_type("float8_e4m3fn")
    assert fp8.supports_input_scale is True
    assert float(fp8.make_input_scale(448.0, ctx).item()) == pytest.approx(1.0)

    fp8_e5 = get_type("float8_e5m2")
    assert fp8_e5.supports_input_scale is True
    assert float(fp8_e5.make_input_scale(57344.0, ctx).item()) == pytest.approx(1.0)

    for name in ("int8_tensorwise", "convrot_w4a4", "asym_w4a8_int8", "w6a8_int8", "mxfp8"):
        qt = get_type(name)
        assert qt.supports_input_scale is False
        assert qt.make_input_scale(10.0, ctx) is None


def test_hessian_and_input_amax_collectors_match_exact_amax():
    class ToyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(32, 32, bias=False)
            self.k = nn.Linear(32, 32, bias=False)  # shares input with q (dedup path)
            self.out = nn.Linear(32, 32, bias=False)
            self.dead = nn.Linear(32, 32, bias=False)

        def forward(self, x):
            a = self.q(x)
            b = self.k(x)
            return self.out(a + b)

    m = ToyBlock().eval()
    patcher = types.SimpleNamespace(model=m)
    shapes = {
        "q": (32, 32),
        "k": (32, 32),
        "out": (32, 32),
        "dead": (32, 32),
    }

    torch.manual_seed(0)
    xs = [torch.randn(16, 32) * scale for scale in (0.5, 3.0, 1.2)]

    hc = HessianCollector(shapes, device="cpu", dedup=True)
    hc.attach(patcher)
    ic = InputAmaxCollector(shapes)
    ic.attach(patcher)
    with torch.no_grad():
        for x in xs:
            m(x)
    H = hc.finish_packed(dtype="fp32", allow_unseen=True)
    amax_ic = ic.finish(allow_unseen=True)

    assert "dead" not in H and hc.unseen_layers == ["dead"]
    assert "dead" not in amax_ic and ic.unseen_layers == ["dead"]

    expected_qk = max(float(x.abs().amax().item()) for x in xs)
    for name in ("q", "k"):
        assert hc.input_amax[name] == pytest.approx(expected_qk, rel=1e-6)
        assert amax_ic[name] == pytest.approx(expected_qk, rel=1e-6)
    assert hc.input_amax["out"] == pytest.approx(amax_ic["out"], rel=1e-6)


def test_bundle_roundtrip_overlay_and_merge_input_amax(tmp_path):
    p_base = tmp_path / "base.safetensors"
    p_extra = tmp_path / "extra.safetensors"
    save_bundle(
        p_base,
        {"a": torch.eye(8)},
        {"layers": ["a"], "input_amax": {"a": 4.5}},
        dtype="fp32",
    )
    save_bundle(
        p_extra,
        {"b": torch.eye(8)},
        {"layers": ["b"], "input_amax": {"b": 9.25}},
        dtype="fp32",
    )
    with load_bundle(p_base) as b, load_bundle(p_extra) as e:
        assert b.input_amax("a") == pytest.approx(4.5)
        assert b.input_amax("missing") is None
        ov = Overlay(b, e)
        assert ov.input_amax("a") == pytest.approx(4.5)
        assert ov.input_amax("b") == pytest.approx(9.25)

    assert _merge_input_amax([{"a": 2.0, "b": 5.0}, {"a": 3.5, "b": 1.0}]) == {
        "a": 3.5,
        "b": 5.0,
    }
    # Missing input_amax in any merged piece must return None (never partial/underestimated)
    assert _merge_input_amax([{"a": 2.0}, None]) is None
    assert _merge_input_amax([{"a": 2.0}, {}]) is None


def test_writer_extra_tensors_and_source_sidecar_skip(tmp_path):
    nv = get_type("nvfp4")
    ctx = QuantContext()
    w = torch.randn(32, 32, dtype=torch.bfloat16)
    qt = nv.quantize(w, ctx)
    in_s = nv.make_input_scale(13.44, ctx)

    out = tmp_path / "nvfp4_with_inscale.safetensors"
    with Writer("comfy_quant", rename={"net.": "model.diffusion_model."}) as writer:
        writer.add_quantized("net.blocks.0.proj", qt, nv, extra_tensors={"input_scale": in_s})
        assert writer.verify() == []
        writer.save(out)

    with Source(out) as s:
        assert "model.diffusion_model.blocks.0.proj.input_scale" in s.keys
        assert float(s.get("model.diffusion_model.blocks.0.proj.input_scale").item()) == pytest.approx(
            13.44 / 2688.0, rel=1e-6
        )
        # `.input_scale` must be treated as a quant sidecar, not a plain weight
        assert list(s.weights()) == ["model.diffusion_model.blocks.0.proj.weight"]


def test_rtn_input_scale_reuses_hessian_bundle_header_and_amax_json(tmp_path, write_checkpoint, monkeypatch):
    """RTN + input_scale reuses input_amax from Hessian bundle headers or -amax.json without ComfyUI."""
    from ditquant.ptq import calibration as calmod
    from ditquant.ptq import cumulative as cummod
    from ditquant.ptq import hessian as hmod

    g = torch.Generator().manual_seed(17)
    src = write_checkpoint(
        {
            "blocks.0.attn.q.weight": (torch.randn(16, 64, generator=g) * 0.05).bfloat16(),
            "blocks.0.attn.k.weight": (torch.randn(16, 64, generator=g) * 0.05).bfloat16(),
        }
    )
    prompts_file = tmp_path / "p.txt"
    prompts_file.write_text("prompt alpha\nprompt beta\n", encoding="utf-8")
    cfg = config.parse(
        {
            "algorithm": "rtn",
            "calibration": {"prompts": str(prompts_file), "negative": ""},
            "rules": [{"match": [""], "policy": "float8_e4m3fn", "options": {"input_scale": 1.25}}],
        },
        "t",
    )
    hdir = tmp_path / "hess"
    hdir.mkdir()
    monkeypatch.delenv("COMFYUI_PATH", raising=False)

    # 1. Exact Hessian bundle containing input_amax -> instant header-only hit
    ident = calmod.bundle_identity(cfg, str(src))
    H_dummy = {"blocks.0.attn.q": torch.eye(64), "blocks.0.attn.k": torch.eye(64)}
    exact_meta = {
        "source": ident["source"],
        "arch": ident["arch"],
        "clip": ident["clip"],
        "prompts": ident["prompts"],
        "steps": ident["steps"],
        "resolution": ident["resolution"],
        "cfg": ident["cfg"],
        "seed": ident["seed"],
        "sampler": ident["sampler"],
        "scheduler": ident["scheduler"],
        "negative": ident["negative"],
        "compute_dtype": ident["compute_dtype"],
        "input_amax": {"blocks.0.attn.q": 12.5, "blocks.0.attn.k": 9.25},
    }
    exact_p = calmod.bundle_path(hdir, ident)
    hmod.save_bundle(exact_p, dict(H_dummy), exact_meta)

    found, unseen, sources, _ = calmod.lookup_cached_input_amax(
        cfg, str(src), hdir, {"blocks.0.attn.q": (16, 64), "blocks.0.attn.k": (16, 64)}
    )
    assert found == {"blocks.0.attn.q": pytest.approx(12.5), "blocks.0.attn.k": pytest.approx(9.25)}
    assert not unseen and sources == [exact_p.name]

    # 2. Cumulative bundle (exact prompt multiset) also works when exact bundle is absent
    exact_p.unlink()
    cum_p = cummod.cumulative_path(hdir, ident)
    cum_meta = dict(
        exact_meta,
        prompts=cummod.hashes_hash(ident["prompt_hashes"]),
        prompt_hashes=ident["prompt_hashes"],
        input_amax={"blocks.0.attn.q": 14.0},
    )
    hmod.save_bundle(cum_p, {"blocks.0.attn.q": torch.eye(64)}, cum_meta)
    found_c, _, sources_c, _ = calmod.lookup_cached_input_amax(
        cfg, str(src), hdir, {"blocks.0.attn.q": (16, 64)}
    )
    assert found_c == {"blocks.0.attn.q": pytest.approx(14.0)}
    assert sources_c == [cum_p.name]

    # 3. Lightweight -amax.json sidecar written by RTN runs hits cleanly on subsequent runs
    cum_p.unlink()
    amax_p = calmod.input_amax_cache_path(hdir, ident)
    calmod._save_input_amax_cache(
        amax_p, cfg, ident, 2, {"blocks.0.attn.q": 7.5, "blocks.0.attn.k": 8.0}, ["blocks.0.unused"]
    )
    found_j, unseen_j, sources_j, _ = calmod.lookup_cached_input_amax(
        cfg, str(src), hdir, {"blocks.0.attn.q": (16, 64), "blocks.0.unused": (16, 64)}
    )
    assert found_j == {"blocks.0.attn.q": pytest.approx(7.5)}
    assert unseen_j == {"blocks.0.unused"} and sources_j == [amax_p.name]


def test_async_png_writer_default_compress_level_and_cuda_malloc_check(tmp_path, monkeypatch):
    """AsyncPngWriter defaults to lossless compress_level=4 and is_cuda_malloc_async detects allocator."""
    import numpy as np
    from PIL import Image

    from ditquant.cuda_env import is_cuda_malloc_async
    from tools._pixel_metrics import AsyncPngWriter

    writer = AsyncPngWriter()
    assert writer._compress_level == 4
    out_png = tmp_path / "img.png"
    pix = torch.linspace(0.0, 1.0, 3 * 32 * 32, dtype=torch.float32).reshape(1, 3, 32, 32)
    with writer:
        writer.submit(pix, out_png)
    assert out_png.is_file()
    arr = np.asarray(Image.open(out_png))
    expected = (pix[0].permute(1, 2, 0).mul(255.0).round().to(torch.uint8)).numpy()
    assert np.array_equal(arr, expected)

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "backend:cudaMallocAsync")
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    assert is_cuda_malloc_async() is True
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    assert is_cuda_malloc_async() is False
