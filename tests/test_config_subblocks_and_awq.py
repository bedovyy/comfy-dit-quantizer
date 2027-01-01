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
from ditquant.quant_type import QuantContext, UnsupportedError
from ditquant.quant_type import get as get_type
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

    # Legacy "fp16" maps transparently to "corr16".
    switched = _with_hessian_dtype(got, "fp16")
    config._check_calibration(switched.calibration)
    assert config.calibration_settings(switched)["hessian_dtype"] == "corr16"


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
    import contextlib

    import comfy_kitchen as ck

    is_rocm = getattr(torch.version, "hip", None) is not None
    nv_ctx = (
        (lambda: ck.use_backend("eager"))
        if (is_rocm and hasattr(ck, "use_backend"))
        else contextlib.nullcontext
    )
    y_ref = F.linear(x, w).float()
    # Baseline W4A4
    s_in0 = (stats.act_amax_ch.max() / 2688.0).to(device).reshape(1)
    with nv_ctx():
        xq0, bsx0 = ck.quantize_nvfp4(x, s_in0)
    y0 = F.linear(ck.dequantize_nvfp4(xq0, s_in0, bsx0, torch.bfloat16), qt_base.dequantize()).float()
    # AWQ W4A4
    xs = (x * pqs[None, :]).contiguous()
    s_in1 = ((stats.act_amax_ch.to(device) * pqs.float()).amax() / 2688.0).reshape(1)
    with nv_ctx():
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


def test_awq_collector_shared_input_dedup_and_copy_on_divergence():
    class SharedNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq = nn.Linear(32, 16, bias=False)
            self.wk = nn.Linear(32, 16, bias=False)
            self.wv = nn.Linear(32, 16, bias=False)
            self.wo = nn.Linear(16, 32, bias=False)

        def forward(self, x, *, diverge_k=None, skip_v=False):
            q = self.wq(x)
            k = self.wk(x if diverge_k is None else diverge_k)
            v = self.wv(x) if not skip_v else torch.zeros_like(q)
            return self.wo(q + k + v)

    m = SharedNet().eval()
    patcher = types.SimpleNamespace(model=m)
    shapes = {"wq": (16, 32), "wk": (16, 32), "wv": (16, 32), "wo": (32, 16)}

    torch.manual_seed(7)
    xs = [torch.randn(24, 32) * (i + 1) for i in range(8)]
    alt = torch.randn(24, 32) * 5.0

    # Pure shared-input case (no divergence): wq/wk/wv must alias and share exact tensors.
    col_ref = AWQCollector(shapes, tokens_per_step=8, max_calls=4, dedup=False)
    col_ded = AWQCollector(shapes, tokens_per_step=8, max_calls=4, dedup=True)
    col_ref.attach(patcher)
    col_ded.attach(patcher)
    with torch.inference_mode():
        for x in xs:
            m(x)
    assert col_ded.aliased_layers == 2
    st_ref = col_ref.finish()
    st_ded = col_ded.finish()
    assert st_ded["wk"].act_scale.data_ptr() == st_ded["wq"].act_scale.data_ptr()
    assert st_ded["wv"].x_sub.data_ptr() == st_ded["wq"].x_sub.data_ptr()
    for name in shapes:
        assert torch.allclose(st_ded[name].act_scale, st_ref[name].act_scale, rtol=1e-5, atol=1e-5)
        assert torch.allclose(st_ded[name].act_amax_ch, st_ref[name].act_amax_ch, rtol=1e-5, atol=1e-5)
        assert torch.equal(st_ded[name].x_sub, st_ref[name].x_sub)

    # Copy-on-Divergence: wk gets a different tensor on step 3, wv skips step 5.
    col_ref2 = AWQCollector(shapes, tokens_per_step=8, max_calls=4, dedup=False)
    col_ded2 = AWQCollector(shapes, tokens_per_step=8, max_calls=4, dedup=True)
    col_ref2.attach(patcher)
    col_ded2.attach(patcher)
    with torch.inference_mode():
        for i, x in enumerate(xs):
            m(x, diverge_k=(alt if i == 3 else None), skip_v=(i == 5))
    st_ref2 = col_ref2.finish()
    st_ded2 = col_ded2.finish()
    for name in shapes:
        assert torch.allclose(st_ded2[name].act_scale, st_ref2[name].act_scale, rtol=1e-5, atol=1e-5)
        assert torch.allclose(st_ded2[name].act_amax_ch, st_ref2[name].act_amax_ch, rtol=1e-5, atol=1e-5)
        assert torch.equal(st_ded2[name].x_sub, st_ref2[name].x_sub)


def test_awq_cache_roundtrip_dedup_and_seed_isolation(tmp_path):
    from safetensors import safe_open

    from ditquant.ptq.awq import load_awq_cache, save_awq_cache
    from ditquant.ptq.calibration import (
        _awq_manifest,
        _seed_candidates,
        awq_cache_path,
        verify_awq_cache,
    )
    from ditquant.ptq.hessian import read_manifest

    cfg = config.parse(
        {
            "algorithm": "ldlq",
            "calibration": {
                "steps": 8,
                "cfg": 1.0,
                "negative": "worst quality",
                "awq": {"alpha_step": 0.1, "tokens_per_step": 16, "max_calls": 4},
            },
            "rules": [{"match": [""], "policy": "nvfp4", "options": {"awq": True}}],
        }
    )
    ident = {
        "key": "abc123def456",
        "settings_key": "set123456789",
        "source": {"name": "toy.safetensors", "bytes": 123, "sha256_16": "0123456789abcdef"},
        "arch": "arch000011112222",
        "clip": None,
        "compute_dtype": "auto",
        "steps": 8,
        "resolution": 1024,
        "cfg": 1.0,
        "seed": 39,
        "sampler": "euler",
        "scheduler": "simple",
        "negative": "worst quality",
        "prompts": "pr00001111222233",
        "prompt_hashes": ["h1", "h2"],
    }
    awq_cfg = config.calibration_settings(cfg)["awq"]

    torch.manual_seed(7)
    x_shared = torch.randn(64, 32, dtype=torch.bfloat16) * 2.0
    x_shared[:, 0] = 0.0  # dead channel -> zero act_amax_ch must not produce NaN
    x_uniq = torch.randn(64, 32, dtype=torch.bfloat16) * 1.5
    shared = AWQStats(
        act_scale=x_shared.abs().mean(dim=0, dtype=torch.float32),
        act_amax_ch=x_shared.abs().amax(dim=0).float(),
        x_sub=x_shared,
    )
    uniq = AWQStats(
        act_scale=x_uniq.abs().mean(dim=0, dtype=torch.float32),
        act_amax_ch=x_uniq.abs().amax(dim=0).float(),
        x_sub=x_uniq,
    )
    stats = {
        "blocks.0.attn.wq": shared,
        "blocks.0.attn.wk": shared,
        "blocks.0.attn.wo": uniq,
    }
    path = awq_cache_path(tmp_path, ident, awq_cfg)
    assert path.name.endswith("-awq.safetensors")

    meta = _awq_manifest(cfg, ident, n_prompts=2, unseen=["blocks.0.dead"])
    save_awq_cache(path, stats, meta)

    # Shared-input aliases must only be written once on disk, with 1-byte int8 x_sub.
    with safe_open(str(path), framework="pt") as sf:
        keys = set(sf.keys())
        assert sf.get_tensor("blocks.0.attn.wk.x_sub").dtype == torch.int8
        assert sf.get_tensor("blocks.0.attn.wo.x_sub").dtype == torch.int8
    assert "blocks.0.attn.wk.act_scale" in keys
    assert "blocks.0.attn.wq.act_scale" not in keys
    assert "blocks.0.attn.wo.act_scale" in keys

    disk_meta = read_manifest(path)
    assert disk_meta["dtype"] == "awq_int8"
    assert verify_awq_cache(disk_meta, ident, awq_cfg, set(stats) | {"blocks.0.dead"})
    # Changing alpha_step alone still hits the cache.
    assert verify_awq_cache(disk_meta, ident, {**awq_cfg, "alpha_step": 0.2}, set(stats))
    # Changing max_calls, steps, or requesting an uncovered layer invalidates cache.
    assert not verify_awq_cache(disk_meta, ident, {**awq_cfg, "max_calls": 8}, set(stats))
    assert not verify_awq_cache(disk_meta, {**ident, "steps": 16}, awq_cfg, set(stats))
    assert not verify_awq_cache(disk_meta, ident, awq_cfg, set(stats) | {"blocks.1.missing"})

    loaded, _ = load_awq_cache(path, needed_layers=set(stats))
    assert set(loaded) == set(stats)
    assert loaded["blocks.0.attn.wq"].x_sub.data_ptr() == loaded["blocks.0.attn.wk"].x_sub.data_ptr()
    for k, ref_st in stats.items():
        assert torch.equal(loaded[k].act_scale, ref_st.act_scale)
        assert torch.equal(loaded[k].act_amax_ch, ref_st.act_amax_ch)
        assert loaded[k].x_sub.dtype == torch.bfloat16
        assert torch.isfinite(loaded[k].x_sub).all()
        tol = (ref_st.act_amax_ch / 127.0)[None, :] + 2e-2
        assert ((loaded[k].x_sub.float() - ref_st.x_sub.float()).abs() <= tol).all()
    assert (loaded["blocks.0.attn.wk"].x_sub[:, 0] == 0).all()

    # Cold-streaming AWQBundle: 1-owner cache, sibling reuse, zero-x_sub get_amax.
    from ditquant.ptq.awq import AWQBundle, merge_awq_stats

    with AWQBundle(path, needed_layers=set(stats)) as bundle:
        assert bundle.canonical("blocks.0.attn.wq") == "blocks.0.attn.wk"
        assert bundle.canonical("blocks.0.attn.wk") == "blocks.0.attn.wk"
        assert bundle.canonical("blocks.0.attn.wo") == "blocks.0.attn.wo"
        amax_wq = bundle.get_amax("blocks.0.attn.wq")
        assert amax_wq == pytest.approx(float(shared.act_amax_ch.max().item()))
        assert bundle._cached_stats is None  # get_amax must not load x_sub
        st_wq = bundle.get("blocks.0.attn.wq")
        st_wk = bundle.get("blocks.0.attn.wk")
        assert st_wq is st_wk
        assert torch.equal(st_wq.x_sub, loaded["blocks.0.attn.wq"].x_sub)
        st_wo = bundle.get("blocks.0.attn.wo")
        assert bundle._cached_owner == "blocks.0.attn.wo"
        assert torch.equal(st_wo.x_sub, loaded["blocks.0.attn.wo"].x_sub)

    # Multi-GPU merge preserves shared-input alias identity so disk dedup stays intact.
    merged = merge_awq_stats([(loaded, 2), (loaded, 2)], max_rows=64)
    assert merged["blocks.0.attn.wq"] is merged["blocks.0.attn.wk"]
    assert merged["blocks.0.attn.wq"] is not merged["blocks.0.attn.wo"]

    # Legacy BF16 cache format remains writable and bit-exact readable.
    bf16_path = tmp_path / "legacy-awq.safetensors"
    save_awq_cache(bf16_path, stats, meta, x_sub_dtype="bf16")
    assert bf16_path.stat().st_size > path.stat().st_size
    assert read_manifest(bf16_path)["dtype"] == "awq"
    loaded_bf16, _ = load_awq_cache(bf16_path, needed_layers=set(stats))
    for k, ref_st in stats.items():
        assert torch.equal(loaded_bf16[k].x_sub, ref_st.x_sub)

    # tools/patch_checkpoint.py inspects awq_int8 caches cleanly via act_amax_ch.
    from tools import patch_checkpoint

    binfo = patch_checkpoint._load_bundle_info(path)
    assert binfo.kind == "awq"
    assert set(stats) <= binfo.layers

    # Hessian cumulative seed scan must completely ignore `-awq.safetensors` files.
    assert _seed_candidates(ident, ["p1", "p2"], tmp_path) == []


def test_prepare_bundle_piggybacks_awq_and_caches(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from ditquant.ptq import calibration as calmod
    from ditquant.ptq.hessian import PackedTriangle

    src = tmp_path / "toy.safetensors"
    save_file({"blocks.0.proj.weight": torch.randn(16, 32, dtype=torch.bfloat16)}, str(src))
    pfile = tmp_path / "prompts.txt"
    pfile.write_text("cat\ndog\n", encoding="utf-8")

    cfg = config.parse(
        {
            "algorithm": "ldlq",
            "calibration": {
                "prompts": str(pfile),
                "steps": 4,
                "cfg": 1.0,
                "awq": {"tokens_per_step": 8, "max_calls": 2},
            },
            "rules": [{"match": [""], "policy": "nvfp4", "options": {"awq": True}}],
        }
    )
    ident = calmod.bundle_identity(cfg, str(src))
    awq_shapes = {"blocks.0.proj": (16, 32)}
    collect_calls: list[dict] = []

    def fake_collect(cfg_, src_, shapes_, ident_, **kwargs):
        collect_calls.append({"awq_shapes": kwargs.get("awq_shapes")})
        if kwargs.get("awq_shapes") and kwargs.get("awq_out") is not None:
            kwargs["awq_out"]["blocks.0.proj"] = AWQStats(
                act_scale=torch.ones(32, dtype=torch.float32),
                act_amax_ch=torch.full((32,), 3.0, dtype=torch.float32),
                x_sub=torch.ones(16, 32, dtype=torch.bfloat16),
            )
        tril = torch.ones(32 * 33 // 2, dtype=torch.float16)
        H = {"blocks.0.proj": PackedTriangle(data=tril, scale=torch.tensor([1.0]), k=32)}
        meta = calmod._manifest(cfg_, ident_, H, [], n_prompts=2)
        return H, meta

    monkeypatch.setattr(calmod, "_collect", fake_collect)
    hdir = tmp_path / "hessians"
    awq_out: dict = {}
    bundle_p = calmod.prepare_bundle(
        cfg, str(src), ident, hdir, quiet=True, awq_shapes=awq_shapes, awq_out=awq_out
    )
    assert bundle_p.is_file()
    assert len(collect_calls) == 1 and collect_calls[0]["awq_shapes"] is not None
    assert "blocks.0.proj" in awq_out
    awq_p = calmod.awq_cache_path(hdir, ident, config.calibration_settings(cfg)["awq"])
    assert awq_p.is_file()

    # Subsequent calibrate_awq hits the piggybacked cache without touching ComfyEnv.
    monkeypatch.setattr(calmod.paths, "comfyui_root", lambda: tmp_path)
    stats, unseen = calmod.calibrate_awq(
        cfg, str(src), awq_shapes, hessian_dir=hdir, identity=ident, quiet=True
    )
    assert unseen == [] and "blocks.0.proj" in stats
    assert torch.equal(stats["blocks.0.proj"].act_amax_ch, awq_out["blocks.0.proj"].act_amax_ch)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs cuda")
def test_triton_awq_stats_kernel_and_cuda_collector_match_cpu():
    from ditquant.ptq.kernels import awq_col_abs_stats_accum

    torch.manual_seed(0)
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        k = 2112  # non-power-of-two width to exercise tail masking
        xs = [torch.randn(517, k, device="cuda", dtype=dt) * (i + 1) for i in range(4)]
        # Also exercise a strided view
        xs[2] = torch.randn(1034, k, device="cuda", dtype=dt)[::2]

        s_gpu = torch.empty(k, device="cuda", dtype=torch.float64)
        m_gpu = torch.empty(k, device="cuda", dtype=torch.float32)
        s_ref = torch.zeros(k, device="cuda", dtype=torch.float64)
        m_ref = torch.zeros(k, device="cuda", dtype=torch.float32)
        for i, x in enumerate(xs):
            awq_col_abs_stats_accum(x, s_gpu, m_gpu, is_first=(i == 0))
            xa = x.abs()
            s_ref = s_ref + xa.sum(dim=0, dtype=torch.float64)
            m_ref = torch.maximum(m_ref, xa.amax(dim=0).float())
        assert torch.allclose(s_gpu, s_ref, rtol=1e-4, atol=1e-3)
        assert torch.allclose(m_gpu, m_ref, rtol=1e-5, atol=1e-5)

    # Full CUDA AWQCollector with dedup + CoD + async pinned staging vs CPU dedup=False
    class CudaSharedNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq = nn.Linear(128, 64, bias=False)
            self.wk = nn.Linear(128, 64, bias=False)
            self.wv = nn.Linear(128, 64, bias=False)

        def forward(self, x, alt_k=None):
            return self.wq(x) + self.wk(x if alt_k is None else alt_k) + self.wv(x)

    net = CudaSharedNet().cuda().to(torch.bfloat16).eval()
    patcher = types.SimpleNamespace(model=net)
    shapes = {"wq": (64, 128), "wk": (64, 128), "wv": (64, 128)}
    col_cuda = AWQCollector(shapes, tokens_per_step=16, max_calls=3, dedup=True)
    col_ref = AWQCollector(shapes, tokens_per_step=16, max_calls=3, dedup=False)
    col_cuda.attach(patcher)
    col_ref.attach(patcher)

    batches = [torch.randn(40, 128, device="cuda", dtype=torch.bfloat16) * (i + 1) for i in range(6)]
    alt_k = torch.randn(40, 128, device="cuda", dtype=torch.bfloat16) * 7.0
    with torch.inference_mode():
        for i, x in enumerate(batches):
            net(x, alt_k=(alt_k if i == 3 else None))
    st_cuda = col_cuda.finish()
    st_ref = col_ref.finish()
    for name in shapes:
        assert torch.allclose(st_cuda[name].act_scale, st_ref[name].act_scale, rtol=1e-4, atol=1e-4)
        assert torch.allclose(st_cuda[name].act_amax_ch, st_ref[name].act_amax_ch, rtol=1e-5, atol=1e-5)
        assert torch.equal(st_cuda[name].x_sub, st_ref[name].x_sub)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs cuda")
def test_search_awq_subsampled_two_stage_matches_full():
    torch.manual_seed(123)
    n, k = 2048, 128
    device = torch.device("cuda")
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

    pqs_fast, a_fast = search_awq_pre_quant_scale(
        w, stats, nv, ctx, alpha_step=0.1, input_scale_mult=1.0, max_rows=1024, two_stage=True
    )
    pqs_full, a_full = search_awq_pre_quant_scale(
        w, stats, nv, ctx, alpha_step=0.1, input_scale_mult=1.0, max_rows=0, two_stage=False
    )
    assert pqs_fast.shape == (k,) and pqs_fast.dtype == torch.bfloat16
    assert a_fast > 0.0 and a_full > 0.0
    assert abs(a_fast - a_full) <= 0.2

    # Exhaustive fallback when len(alphas) < 7 (e.g. alpha_step=0.25 -> 5 points)
    pqs_coarse, a_coarse = search_awq_pre_quant_scale(
        w, stats, nv, ctx, alpha_step=0.25, input_scale_mult=1.0, max_rows=1024, two_stage=True
    )
    assert pqs_coarse.shape == (k,) and a_coarse > 0.0


def test_search_awq_subsampled_two_stage_cpu():
    """Non-GPU CI test for max_rows subsampling, exact O(K) global scale, and 2-stage alpha search."""
    torch.manual_seed(321)
    n, k = 128, 64
    x = torch.randn(64, k, dtype=torch.bfloat16)
    x[:, :4] *= 25.0
    w = (torch.randn(n, k) * 0.05).to(torch.bfloat16)
    stats = AWQStats(
        act_scale=x.abs().mean(dim=0, dtype=torch.float32),
        act_amax_ch=x.abs().amax(dim=0).float(),
        x_sub=x,
    )
    nv = get_type("nvfp4")
    ctx = QuantContext(scale="amax", algorithm="ldlq", options={"awq": True, "input_scale": True})

    pqs_fast, a_fast = search_awq_pre_quant_scale(
        w, stats, nv, ctx, alpha_step=0.1, input_scale_mult=1.0, max_rows=64, two_stage=True
    )
    pqs_full, a_full = search_awq_pre_quant_scale(
        w, stats, nv, ctx, alpha_step=0.1, input_scale_mult=1.0, max_rows=0, two_stage=False
    )
    assert pqs_fast.shape == (k,) and pqs_fast.dtype == torch.bfloat16
    assert a_fast > 0.0 and a_full > 0.0
    assert abs(a_fast - a_full) <= 0.2


def test_search_awq_min_rel_gain_gate_prunes_marginal_layers():
    """Marginal (<min_rel_gain MSE drop) isotropic layers return alpha=0 and all-ones pqs."""
    torch.manual_seed(77)
    n, k = 64, 64
    x = torch.randn(64, k, dtype=torch.bfloat16)
    w = (torch.randn(n, k) * 0.05).to(torch.bfloat16)
    stats = AWQStats(
        act_scale=x.abs().mean(dim=0, dtype=torch.float32),
        act_amax_ch=x.abs().amax(dim=0).float(),
        x_sub=x,
    )
    nv = get_type("nvfp4")
    ctx = QuantContext(scale="amax", algorithm="ldlq", options={"awq": True, "input_scale": 1.25})

    # Isotropic channels without true outliers stay at alpha=0 under the gate
    pqs_gated, a_gated = search_awq_pre_quant_scale(
        w, stats, nv, ctx, alpha_step=0.1, input_scale_mult=1.25, max_rows=0, two_stage=False, min_rel_gain=0.10
    )
    assert a_gated == 0.0
    assert torch.equal(pqs_gated, torch.ones(k, dtype=torch.bfloat16))

    # Strong outliers (>>3% MSE drop) pass the default 3% gate cleanly
    x_out = x.clone()
    x_out[:, :4] *= 30.0
    stats_out = AWQStats(
        act_scale=x_out.abs().mean(dim=0, dtype=torch.float32),
        act_amax_ch=x_out.abs().amax(dim=0).float(),
        x_sub=x_out,
    )
    pqs_out, a_out = search_awq_pre_quant_scale(
        w, stats_out, nv, ctx, alpha_step=0.1, input_scale_mult=1.25, max_rows=0, two_stage=False
    )
    assert a_out > 0.0
    assert not torch.equal(pqs_out, torch.ones(k, dtype=torch.bfloat16))


def test_awq_and_amax_cache_paths_ignore_hessian_block(tmp_path):
    """AWQ and input_amax cache filenames must be shared across full, B=256, and diag."""
    from safetensors.torch import save_file

    from ditquant.ptq import calibration as calmod

    src = tmp_path / "toy.safetensors"
    save_file({"blocks.0.proj.weight": torch.randn(16, 32, dtype=torch.bfloat16)}, str(src))
    pfile = tmp_path / "prompts.txt"
    pfile.write_text("cat\ndog\n", encoding="utf-8")

    idents = {}
    for hb in (None, 256, "diag"):
        cal_dict: dict = {"prompts": str(pfile), "steps": 4, "cfg": 1.0}
        if hb is not None:
            cal_dict["global"] = {"hessian_block": hb}
        cfg = config.parse(
            {
                "algorithm": "ldlq",
                "calibration": cal_dict,
                "rules": [{"match": [""], "policy": "nvfp4", "options": {"awq": True}}],
            }
        )
        idents[hb] = calmod.bundle_identity(cfg, str(src))

    hdir = tmp_path / "hessians"
    awq_cfg = {"tokens_per_step": 32, "max_calls": 16}

    # Hessian bundle paths must differ across full / 256 / diag.
    bundle_paths = {calmod.bundle_path(hdir, idents[hb]) for hb in (None, 256, "diag")}
    assert len(bundle_paths) == 3

    # AWQ and input_amax cache paths must be identical across all three modes,
    # and match the legacy full-Hessian activation key.
    awq_paths = {calmod.awq_cache_path(hdir, idents[hb], awq_cfg) for hb in (None, 256, "diag")}
    amax_paths = {calmod.input_amax_cache_path(hdir, idents[hb]) for hb in (None, 256, "diag")}
    assert len(awq_paths) == 1
    assert len(amax_paths) == 1
    assert idents[None]["activation_key"] == idents[None]["key"]
    assert idents[256]["activation_key"] == idents[None]["key"]
    assert idents["diag"]["activation_key"] == idents[None]["key"]


def test_awq_collector_phase_offset_avoids_column_zero_aliasing():
    """Successive AWQ calls must rotate spatial phase offsets instead of repeating x[::stride]."""

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 4, bias=False)

        def forward(self, x):
            return self.proj(x)

    m = Tiny().to(torch.bfloat16).eval()
    patcher = types.SimpleNamespace(model=m)
    col = AWQCollector({"proj": (4, 8)}, tokens_per_step=8, max_calls=4, dedup=False)
    col.attach(patcher)

    # 64 tokens, cap=8 -> stride=8. Each row encodes its exact row index in column 0.
    row_ids = torch.arange(64, dtype=torch.bfloat16)[:, None].expand(64, 8).contiguous()
    with torch.inference_mode():
        for _ in range(4):
            m(row_ids)
    st = col.finish()["proj"]
    assert st.x_sub.shape == (32, 8)
    picked = st.x_sub[:, 0].to(torch.int64).tolist()
    # 4 calls at stride=8 with prime step 17 -> residues (0, 1, 2, 3) mod 8
    residues = {r % 8 for r in picked}
    assert residues == {0, 1, 2, 3}
    assert len(set(picked)) == 32
