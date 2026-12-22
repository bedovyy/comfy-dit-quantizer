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
from ditquant.quant_type import QuantContext, get as get_type
from ditquant.source import Source


def test_normalize_input_scale_and_config_validation():
    assert config.normalize_input_scale(False) is None
    assert config.normalize_input_scale(None) is None
    assert config.normalize_input_scale(True) == 1.0
    assert config.normalize_input_scale("max") == 1.0
    assert config.normalize_input_scale(1.25) == pytest.approx(1.25)
    assert config.normalize_input_scale(2) == pytest.approx(2.0)

    for bad in ("p99", 0, -1.0, float("nan"), float("inf"), [1.0]):
        with pytest.raises(config.ConfigError):
            config.normalize_input_scale(bad)

    cfg = config.parse(
        {
            "rules": [{"match": [""], "policy": "nvfp4"}],
            "calibration": {"input_scale": 1.25},
        }
    )
    assert config.calibration_settings(cfg)["input_scale"] == pytest.approx(1.25)


def test_cli_input_scale_override():
    p = cli.build_parser()
    base = config.single_policy("nvfp4", algorithm="ldlq")
    args_on = p.parse_args(["--input-scale", "a.safetensors", "b.safetensors"])
    cfg_on = cli._overrides(base, args_on)
    assert cfg_on.calibration["input_scale"] is True

    args_off = p.parse_args(["--no-input-scale", "a.safetensors", "b.safetensors"])
    cfg_off = cli._overrides(cfg_on, args_off)
    assert cfg_off.calibration["input_scale"] is False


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
