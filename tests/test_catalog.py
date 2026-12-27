"""The CLI's name lists must match the registries that own the implementations.

`catalog` exists so `--help` works without torch. The cost of that split is a
second place that knows the policy names, so these tests make drift a failure
instead of a help text that quietly omits a format.
"""
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from ditquant import catalog  # noqa: E402
from ditquant.config import DTYPES as CONFIG_DTYPES  # noqa: E402
from ditquant.ptq.algo import names as algorithm_names  # noqa: E402
from ditquant.quant_type import names as type_names  # noqa: E402
from ditquant.quant_type.base import SCALES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_policies_match_the_registry():
    assert set(catalog.POLICIES) | set(catalog.RESERVED) == set(type_names())


def test_reserved_names_refuse_to_run():
    """A name in RESERVED that quietly quantized would be worse than a missing one."""
    from ditquant.quant_type import QuantContext, get
    from ditquant.quant_type.base import UnsupportedError

    for name in catalog.RESERVED:
        with pytest.raises(UnsupportedError):
            get(name).check(QuantContext())


def test_producible_names_are_not_reserved():
    assert not set(catalog.POLICIES) & set(catalog.RESERVED)


def test_algorithms_match_the_registry():
    # rtn is not registered: it is the absence of an algorithm.
    assert set(catalog.ALGORITHMS) == set(algorithm_names()) | {"rtn"}


def test_scales_match_the_registry():
    assert tuple(catalog.SCALES) == tuple(SCALES)


def test_dtypes_match_the_config_mapping():
    assert set(catalog.DTYPES) == set(CONFIG_DTYPES)


def test_importing_the_cli_does_not_pull_in_torch():
    """--help is what someone reads before installing anything."""
    code = "import sys, ditquant.cli; assert 'torch' not in sys.modules, 'torch was imported'"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_help_prints_every_policy_count():
    """The list is truncated on purpose; the count has to be right."""
    out = subprocess.run([sys.executable, str(ROOT / "main.py"), "quantize", "--help"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert f"({len(catalog.POLICIES)} total)" in out.stdout


def test_main_top_level_help_does_not_import_torch():
    out = subprocess.run([sys.executable, str(ROOT / "main.py"), "--help"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    for cmd in ("quantize", "webui", "compare"):
        assert cmd in out.stdout


def test_format_option_specs_match_the_registry():
    """Catalog option metadata must match every QuantType's live option_schema()."""
    from ditquant.quant_type import get

    assert set(catalog.FORMAT_OPTION_SPECS) == set(catalog.POLICIES)
    for name in catalog.POLICIES:
        assert catalog.FORMAT_OPTION_SPECS[name] == get(name).option_schema(), name


def test_format_shape_rules_cover_all_policies_and_match_quant_types():
    """Single-source FORMAT_SHAPE_RULES must cover every policy and drive QuantType.supports_shape."""
    from ditquant.quant_type import QuantContext, get

    assert set(catalog.FORMAT_SHAPE_RULES) == set(catalog.POLICIES)
    for name in catalog.POLICIES:
        qt = get(name)
        for k in (16, 32, 48, 64, 128, 256, 512):
            ctx = QuantContext()
            assert qt.supports_shape(16, k, ctx) is catalog.supports_policy_shape(name, (16, k), ctx.options)

    # Option-dependent alignment checks
    int8_qt = get("int8_tensorwise")
    assert int8_qt.supports_shape(16, 48, QuantContext(options={"convrot": False})) is True
    assert int8_qt.supports_shape(16, 48, QuantContext(options={"convrot": True})) is False
    assert int8_qt.supports_shape(16, 64, QuantContext(options={"convrot": True, "convrot_groupsize": 64})) is True

    w4_qt = get("asym_w4a8_int8")
    assert w4_qt.supports_shape(16, 64, QuantContext(options={"group_size": 32, "convrot_groupsize": 64})) is True
    assert w4_qt.supports_shape(16, 48, QuantContext(options={"group_size": 16, "convrot_groupsize": 16})) is True
    assert w4_qt.supports_shape(16, 48, QuantContext(options={"group_size": 32, "convrot_groupsize": 16})) is False


def test_all_shipped_configs_validate():
    """Every YAML preset shipped under configs/ must pass v2 schema validation."""
    from ditquant import config

    yamls = sorted((ROOT / "configs").glob("*.yaml"))
    assert yamls, "expected preset YAML files in configs/"
    for path in yamls:
        cfg = config.load(path)
        assert cfg.source == str(path)


def test_format_capabilities_match_quant_types():
    """Single-source FORMAT_CAPABILITIES must match live QuantType hooks across all policies."""
    from ditquant.quant_type import QuantContext, get
    from ditquant.quant_type.base import QuantType

    assert set(catalog.FORMAT_CAPABILITIES) == set(catalog.POLICIES)
    for name in catalog.POLICIES:
        qt = get(name)
        ctx = QuantContext()
        assert set(catalog.FORMAT_CAPABILITIES[name]["scales"]) == set(qt.scales), name
        assert catalog.policy_fit_group_size(name, ctx.options) == qt.actorder_group_size(ctx), name
        assert catalog.policy_block_limit(name, ctx.options) == qt.block_limit(ctx), name
        has_refit = type(qt).refit_channel is not QuantType.refit_channel
        assert catalog.policy_supports_refit_channel(name, ctx.options) is has_refit, name

    # Option-dependent parity
    nv_no_sweep = QuantContext(options={"scale_sweep": False})
    assert catalog.policy_fit_group_size("nvfp4", nv_no_sweep.options) is None
    assert get("nvfp4").actorder_group_size(nv_no_sweep) is None
    assert catalog.policy_supports_refit_channel("int8_tensorwise", {"per_channel": False}) is False
    assert catalog.policy_supports_refit_channel("int8_tensorwise", {"per_channel": True}) is True
    w4_g32 = QuantContext(options={"group_size": 32})
    assert catalog.policy_fit_group_size("asym_w4a8_int8", w4_g32.options) == 32
    assert get("asym_w4a8_int8").actorder_group_size(w4_g32) == 32
    assert catalog.policy_block_limit("asym_w4a8_int8", w4_g32.options) == 32
    assert get("asym_w4a8_int8").block_limit(w4_g32) == 32


def test_analyze_config_fallbacks_covers_feature_overlaps():
    """analyze_config_fallbacks detects predictable config/option fallbacks cleanly."""
    # 1. actorder="group" on MXFP8 -> full fallback to true (global)
    fb = catalog.analyze_config_fallbacks(
        {"algorithm": "ldlq", "rules": [{"match": [""], "policy": "mxfp8"}]},
        {"actorder": "group"},
    )
    assert [x["code"] for x in fb] == ["actorder_group_fallback"]
    assert fb[0]["scope"] == "all" and fb[0]["fallback"] == "fallback: true"

    # 2. Mixed nvfp4 + mxfp8 with actorder="group" -> partial fallback
    fb_mix = catalog.analyze_config_fallbacks(
        {
            "algorithm": "ldlq",
            "rules": [
                {"match": ["attn"], "policy": "nvfp4"},
                {"match": [""], "policy": "mxfp8"},
            ],
        },
        {"actorder": "group"},
    )
    assert [x["code"] for x in fb_mix] == ["actorder_group_fallback"]
    assert fb_mix[0]["scope"] == "partial"

    # 3. actorder=True on nvfp4 disables fit_group; refit_channel on nvfp4 -> fallback: off
    fb_nv = catalog.analyze_config_fallbacks(
        {"algorithm": "ldlq", "rules": [{"match": [""], "policy": "nvfp4"}]},
        {"actorder": True, "refit_channel": "ls"},
    )
    codes = {x["code"]: x for x in fb_nv}
    assert "actorder_disables_fit_group" in codes
    assert codes["refit_channel_unsupported"]["fallback"] == "fallback: off"

    # 4. carry=False caps block on gptq+nvfp4 (and does NOT falsely trigger Triton >128)
    fb_cap = catalog.analyze_config_fallbacks(
        {"algorithm": "gptq", "rules": [{"match": [""], "policy": "nvfp4"}]},
        {"carry": False, "block": 256},
    )
    assert [x["code"] for x in fb_cap] == ["block_capped"]
    assert fb_cap[0]["fallback"] == "fallback: block=16"

    # 5. block=256 on int8_tensorwise -> PyTorch loop fallback; carry=False on ldlq -> ignored
    fb_blk = catalog.analyze_config_fallbacks(
        {"algorithm": "ldlq", "rules": [{"match": [""], "policy": "int8_tensorwise"}]},
        {"carry": False, "block": 256},
    )
    assert {x["code"] for x in fb_blk} == {"carry_ignored_ldlq", "block_triton_fallback"}

    # 6. convrot=False + convrot_groupsize -> ignored; rtn_frozen on PTQ -> ignored; gptaq alpha=0 -> gptq
    fb_misc = catalog.analyze_config_fallbacks(
        {
            "algorithm": "gptaq",
            "rules": [{"match": [""], "policy": "int8_tensorwise", "options": {"convrot": False, "convrot_groupsize": 64}}],
        },
        {"rtn_frozen": True, "alpha": 0.0},
    )
    assert {x["code"] for x in fb_misc} == {
        "convrot_groupsize_ignored",
        "rtn_frozen_ignored",
        "gptaq_alpha_zero",
    }

    # 7. nvfp4 scale_sweep=False + explicit four_over_six=True -> fallback to 448;
    #    scale_sweep=False alone silently falls back to legacy 448 without noisy warning.
    fb_46 = catalog.analyze_config_fallbacks(
        {
            "algorithm": "rtn",
            "rules": [{"match": [""], "policy": "nvfp4", "options": {"scale_sweep": False, "four_over_six": True}}],
        },
        {},
    )
    assert [x["code"] for x in fb_46] == ["nvfp4_four_over_six_requires_sweep"]
    assert "448" in fb_46[0]["fallback"]
    fb_46_quiet = catalog.analyze_config_fallbacks(
        {
            "algorithm": "rtn",
            "rules": [{"match": [""], "policy": "nvfp4", "options": {"scale_sweep": False}}],
        },
        {},
    )
    assert fb_46_quiet == []
