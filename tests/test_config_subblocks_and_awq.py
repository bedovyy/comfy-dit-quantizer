"""Unit tests for calibration sub-blocks, rules[].options (awq/input_scale), and NVFP4 AWQ-Lite."""
from __future__ import annotations

import json
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ditquant import cli, config, provenance
from ditquant.checkpoint import Writer
from ditquant.pipeline import _quantize, algorithm_block
from ditquant.ptq.awq import AWQStats, alpha_grid, search_awq_pre_quant_scale
from ditquant.ptq.calibration import _with_hessian_dtype
from ditquant.ptq.hooks import AWQCollector
from ditquant.quant_type import QuantContext, UnsupportedError, get as get_type
from ditquant.source import Source


# -- Calibration sub-blocks & backward-compatible flat aliases --


def test_calibration_subblocks_flatten_correctly():
    cfg = config.parse(
        {
            "algorithm": "ldlq",
            "calibration": {
                "mode": "global",
                "steps": 4,
                "global": {"hessian_dir": "/tmp/h", "hessian_dtype": "fp32", "groups": 2},
                "sequential": {"per_block": 3},
                "ptq": {
                    "damp": 0.05,
                    "actorder": True,
                    "block": 64,
                    "carry": False,
                    "refit_channel": "energy",
                    "rtn_frozen": True,
                },
                "gptaq": {"alpha": 0.5, "trust": False},
                "awq": {"alpha_step": 0.2, "tokens_per_step": 64, "max_calls": 8},
            },
            "rules": [{"match": [""], "policy": "nvfp4", "options": {"awq": True, "input_scale": True}}],
        }
    )
    cal = config.calibration_settings(cfg)
    assert cal["hessian_dir"] == "/tmp/h"
    assert cal["hessian_dtype"] == "fp32"
    assert cal["groups"] == 2
    assert cal["per_block"] == 3
    assert cal["damp"] == pytest.approx(0.05)
    assert cal["actorder"] is True
    assert cal["block"] == 64
    assert cal["carry"] is False
    assert cal["refit_channel"] == "energy"
    assert cal["rtn_frozen"] is True
    assert cal["alpha"] == pytest.approx(0.5)
    assert cal["trust"] is False
    assert cal["awq"] == {"alpha_step": 0.2, "tokens_per_step": 64, "max_calls": 8}

    # pipeline.algorithm_block must honor nested calibration.ptq.block / carry!
    nv = get_type("nvfp4")
    ctx = cfg.context(cfg.rules[0])
    # carry=False caps NVFP4 block_limit to 16
    assert algorithm_block(cfg, nv, ctx) == 16
    cfg_carry = config.parse(
        {
            "calibration": {"ptq": {"block": 64, "carry": True}},
            "rules": [{"match": [""], "policy": "nvfp4"}],
        }
    )
    assert algorithm_block(cfg_carry, nv, cfg_carry.context(cfg_carry.rules[0])) == 64


def test_flat_subblock_keys_are_rejected():
    cases = [
        ("hessian_dir", "/tmp/h"),
        ("hessian_dtype", "fp32"),
        ("groups", 2),
        ("per_block", 4),
        ("damp", 0.05),
        ("actorder", True),
        ("block", 64),
        ("carry", False),
        ("refit_channel", "ls"),
        ("rtn_frozen", True),
        ("alpha", 0.5),
        ("trust", False),
    ]
    for key, val in cases:
        with pytest.raises(config.ConfigError, match=key):
            config.parse({"calibration": {key: val}})


def test_subblock_value_validation():
    bad_cals = [
        {"global": {"hessian_dtype": "bf16"}},
        {"global": {"groups": 0}},
        {"global": {"groups": True}},
        {"ptq": {"damp": -0.1}},
        {"ptq": {"block": 0}},
        {"ptq": {"actorder": "yes"}},
        {"ptq": {"refit_channel": "bogus"}},
        {"gptaq": {"alpha": -1.0}},
        {"gptaq": {"trust": 1}},
        {"awq": {"alpha_step": 0.0}},
        {"awq": {"alpha_step": 1.5}},
        {"awq": {"tokens_per_step": 0}},
        {"awq": {"max_calls": -2}},
        {"awq": {"bogus": 1}},
        {"awq": "yes"},
    ]
    for cal in bad_cals:
        with pytest.raises(config.ConfigError):
            config.parse({"calibration": cal})


def test_cli_overrides_update_nested_subblocks(tmp_path):
    cfg_path = tmp_path / "nested.yaml"
    cfg_path.write_text(
        "algorithm: ldlq\n"
        "calibration:\n"
        "  global:\n"
        "    hessian_dtype: fp16\n"
        "    groups: 2\n"
        "  ptq:\n"
        "    actorder: false\n"
        "rules:\n"
        "  - {match: [''], policy: nvfp4}\n",
        encoding="utf-8",
    )
    src = tmp_path / "m.safetensors"
    src.write_bytes(b"")
    args = cli.build_parser().parse_args(
        [
            str(cfg_path),
            str(src),
            str(tmp_path / "out.safetensors"),
            "--hessian-dtype",
            "fp32",
            "-g",
            "4",
            "--actorder",
        ]
    )
    got = cli._load(args)[0]
    cal = config.calibration_settings(got)
    assert cal["hessian_dtype"] == "fp32"
    assert cal["groups"] == 4
    assert cal["actorder"] is True

    switched = _with_hessian_dtype(got, "fp16")
    config._check_calibration(switched.calibration)
    assert config.calibration_settings(switched)["hessian_dtype"] == "fp16"


def test_awq_rule_option_only_on_nvfp4():
    cfg = config.parse(
        {"rules": [{"match": [""], "policy": "nvfp4", "options": {"awq": True}}]}
    )
    nv = get_type("nvfp4")
    assert nv.supports_awq is True
    assert nv.uses_awq(cfg.context(cfg.rules[0])) is True

    with pytest.raises(UnsupportedError, match="awq"):
        config.parse({"rules": [{"match": [""], "policy": "nvfp4", "options": {"awq": "yes"}}]})

    for other in ("float8_e4m3fn", "float8_e5m2", "int8_tensorwise", "convrot_w4a4", "mxfp8"):
        assert get_type(other).supports_awq is False
        with pytest.raises(UnsupportedError, match="awq"):
            config.parse(
                {"rules": [{"match": [""], "policy": other, "options": {"awq": True}}]}
            )


def test_provenance_records_nested_calibration_and_rule_options(tmp_path):
    src = tmp_path / "m.safetensors"
    src.write_bytes(b"abc")
    cfg = config.parse(
        {
            "algorithm": "ldlq",
            "calibration": {
                "global": {"hessian_dtype": "fp32"},
                "ptq": {"damp": 0.02, "actorder": True, "refit_channel": "energy"},
            },
            "rules": [
                {
                    "match": ["blocks"],
                    "policy": "nvfp4",
                    "options": {"awq": True, "input_scale": 1.1},
                }
            ],
        }
    )
    payload = json.loads(provenance.build(cfg, src)["ditquant"])
    assert payload["settings"]["actorder"] is True
    assert payload["settings"]["rules"][0]["options"] == {"awq": True, "input_scale": 1.1}
    assert payload["calibration"]["hessian_dtype"] == "fp32"
    assert payload["calibration"]["damp"] == pytest.approx(0.02)
    assert payload["calibration"]["refit_channel"] == "energy"


# -- AWQCollector & AWQ-Lite search --


def test_awq_collector_stats_reservoir_and_unseen():
    class ToyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(32, 16, bias=False)
            self.dead = nn.Linear(32, 16, bias=False)

        def forward(self, x):
            return self.lin(x)

    m = ToyNet().eval()
    patcher = types.SimpleNamespace(model=m)
    col = AWQCollector(
        {"lin": (16, 32), "dead": (16, 32)},
        tokens_per_step=8,
        max_calls=4,
    )
    col.attach(patcher)
    torch.manual_seed(0)
    xs = [torch.randn(20, 32) * (i + 1) for i in range(7)]
    with torch.no_grad():
        for x in xs:
            m(x)
    stats = col.finish(allow_unseen=True)

    assert "dead" not in stats and col.unseen_layers == ["dead"]
    st = stats["lin"]
    assert isinstance(st, AWQStats)
    assert st.act_scale.shape == (32,)
    assert st.act_amax_ch.shape == (32,)
    # Bounded by max_calls * tokens_per_step = 4 * 8 = 32 rows
    assert st.x_sub.shape == (32, 32)
    assert st.x_sub.dtype == torch.bfloat16

    expected_mean = sum(x.abs().mean(dim=0) for x in xs) / len(xs)
    expected_amax = torch.stack([x.abs().amax(dim=0) for x in xs], dim=0).amax(dim=0)
    assert torch.allclose(st.act_scale, expected_mean, rtol=1e-5, atol=1e-5)
    assert torch.allclose(st.act_amax_ch, expected_amax, rtol=1e-5, atol=1e-5)
    assert col.input_amax["lin"] == pytest.approx(float(expected_amax.max().item()), rel=1e-6)


def test_alpha_grid_endpoints():
    assert alpha_grid(0.1) == [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    assert alpha_grid(0.5) == [0.0, 0.5, 1.0]
    assert alpha_grid(0.3) == [0.0, 0.3, 0.6, 0.9, 1.0]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs cuda for comfy_kitchen")
def test_awq_search_and_quantize_with_pre_quant_scale_improves_outlier_layer(tmp_path):
    torch.manual_seed(42)
    n, k = 64, 128
    device = torch.device("cuda")
    # Strong activation outlier on channels 0..3 (30x larger than remaining channels)
    x = torch.randn(256, k, device=device, dtype=torch.bfloat16)
    x[:, :4] *= 30.0
    w = (torch.randn(n, k, device=device) * 0.05).to(torch.bfloat16)

    stats = AWQStats(
        act_scale=x.abs().mean(dim=0, dtype=torch.float32).cpu(),
        act_amax_ch=x.abs().amax(dim=0).float().cpu(),
        x_sub=x.cpu(),
    )
    nv = get_type("nvfp4")
    ctx = QuantContext(scale="amax", algorithm="ldlq", options={"awq": True, "input_scale": True})

    pqs, best_alpha = search_awq_pre_quant_scale(
        w, stats, nv, ctx, alpha_step=0.1, input_scale_mult=1.0
    )
    assert pqs.shape == (k,) and pqs.dtype == torch.bfloat16
    assert best_alpha > 0.0

    # Verify _quantize with pre_quant_scale works for BOTH rtn and ldlq without mutating H
    H = (x.float().T @ x.float()).contiguous()
    H_orig = H.clone()
    cfg = config.parse(
        {
            "algorithm": "ldlq",
            "calibration": {"ptq": {"damp": 0.01}},
            "rules": [{"match": [""], "policy": "nvfp4", "options": {"awq": True, "input_scale": True}}],
        }
    )
    qt_base = _quantize(w, nv, ctx, "layer", {"layer": H}, cfg, device, True, H_preloaded=H)
    qt_awq = _quantize(
        w, nv, ctx, "layer", {"layer": H}, cfg, device, True, H_preloaded=H, pre_quant_scale=pqs
    )
    assert torch.equal(H, H_orig)  # H_preloaded must never be mutated in-place!

    # Effective weight reconstruction error in output space should improve under W4A4
    import comfy_kitchen as ck

    y_ref = F.linear(x, w).float()
    # Baseline W4A4
    s_in0 = (stats.act_amax_ch.max() / 2688.0).to(device).reshape(1)
    xq0, bsx0 = ck.quantize_nvfp4(x, s_in0)
    y0 = F.linear(ck.dequantize_nvfp4(xq0, s_in0, bsx0, torch.bfloat16), qt_base.dequantize()).float()
    # AWQ W4A4
    xs = (x * pqs[None, :]).contiguous()
    s_in1 = ((stats.act_amax_ch.to(device) * pqs.float()).amax() / 2688.0).reshape(1)
    xq1, bsx1 = ck.quantize_nvfp4(xs, s_in1)
    y1 = F.linear(ck.dequantize_nvfp4(xq1, s_in1, bsx1, torch.bfloat16), qt_awq.dequantize()).float()
    mse0 = float((y0 - y_ref).pow(2).mean().item())
    mse1 = float((y1 - y_ref).pow(2).mean().item())
    assert mse1 < mse0

    # Verify Writer saves .pre_quant_scale + Source skips it as sidecar + dequantize restores W
    out = tmp_path / "awq.safetensors"
    with Writer("comfy_quant") as writer:
        writer.add_quantized(
            "blocks.0.proj",
            qt_awq,
            nv,
            extra_tensors={"pre_quant_scale": pqs, "input_scale": s_in1.cpu()},
        )
        assert writer.verify() == []
        writer.save(out)

    with Source(out) as s:
        assert "blocks.0.proj.pre_quant_scale" in s.keys
        assert "blocks.0.proj.input_scale" in s.keys
        assert list(s.weights()) == ["blocks.0.proj.weight"]
        deq_restored = s.dequantize("blocks.0.proj")
        deq_expected = (qt_awq.dequantize().cpu().float() * pqs.cpu().float()[None, :]).to(
            deq_restored.dtype
        )
        assert torch.allclose(deq_restored.float(), deq_expected.float(), rtol=1e-3, atol=1e-3)


def test_cli_clip_and_clip_type_overrides(capsys):
    import json
    from ditquant import cli

    rc = cli.main([
        "configs/all-mxfp8-ldlq.yaml",
        "--clip", "qwen_3_4b.safetensors",
        "--clip-type", "flux2",
        "--validate-only",
    ])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["ok"] is True
    assert out["config"]["calibration"]["clip"] == {
        "path": "qwen_3_4b.safetensors",
        "type": "flux2",
    }

    # Passing --clip-type without --clip on a config that omits clip.path must fail cleanly
    rc2 = cli.main([
        "configs/all-mxfp8-ldlq.yaml",
        "--clip-type", "flux2",
        "--validate-only",
    ])
    out2 = json.loads(capsys.readouterr().out)
    assert rc2 == 2 and out2["ok"] is False
    assert any("clip" in e.lower() for e in out2["errors"])
