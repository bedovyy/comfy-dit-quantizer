"""Unit tests for `tools/plan_mixed.py` (dual-profile mixed-precision auto-planner)."""
from __future__ import annotations

import pytest

from ditquant.config import parse as parse_config
from ditquant.policy import Plan
from tools.plan_mixed import (
    _compact_match_list,
    _select_probe_indices,
    allocate_profile,
    build_yaml_config,
    select_fastest_4bit_format,
)


def _mk_row(
    layer: str,
    *,
    numel: int = 1024 * 1024,
    ms: dict[str, float | None],
    score: dict[str, float | None],
    bits: dict[str, float | None] | None = None,
) -> dict:
    default_bits = {
        "bf16": 16.0,
        "int8_tensorwise": 8.05,
        "convrot_w4a4": 4.05,
        "nvfp4": 4.5,
    }
    if bits is not None:
        default_bits.update(bits)
    return {
        "layer": layer,
        "N": 1024,
        "K": 1024,
        "numel": numel,
        "ms": ms,
        "score": score,
        "bits": {k: default_bits.get(k) for k in ms},
    }


def test_select_fastest_4bit_blackwell_rdna4_and_fallback() -> None:
    # Blackwell: nvfp4 native fast_matmul beats int8 and w4a4
    rows_5090 = [
        _mk_row("layers.0.proj.ffn_up", ms={"bf16": 1.0, "int8_tensorwise": 0.6, "nvfp4": 0.4, "convrot_w4a4": 0.7}, score={"bf16": 0.0, "int8_tensorwise": 1.0, "nvfp4": 5.0, "convrot_w4a4": 8.0}),
        _mk_row("layers.0.proj.ffn_dn", ms={"bf16": 1.0, "int8_tensorwise": 0.6, "nvfp4": 0.45, "convrot_w4a4": 0.75}, score={"bf16": 0.0, "int8_tensorwise": 1.0, "nvfp4": 5.0, "convrot_w4a4": 8.0}),
    ]
    fmt, note = select_fastest_4bit_format(rows_5090, nvfp4_fast_matmul=True)
    assert fmt == "nvfp4"
    assert "nvfp4" in note

    # RDNA4: nvfp4_fast_matmul=False -> must NEVER pick nvfp4; picks convrot_w4a4 on wide-N win
    rows_r9700 = [
        _mk_row("layers.0.mlp.layer1", ms={"bf16": 1.5, "int8_tensorwise": 0.97, "convrot_w4a4": 0.87, "nvfp4": 0.1}, score={"bf16": 0.0, "int8_tensorwise": 1.0, "convrot_w4a4": 10.0, "nvfp4": 5.0}),
        _mk_row("layers.0.mlp.layer2", ms={"bf16": 1.5, "int8_tensorwise": 0.97, "convrot_w4a4": 1.09, "nvfp4": 0.1}, score={"bf16": 0.0, "int8_tensorwise": 1.0, "convrot_w4a4": 10.0, "nvfp4": 5.0}),
    ]
    fmt, note = select_fastest_4bit_format(rows_r9700, nvfp4_fast_matmul=False)
    assert fmt == "convrot_w4a4"
    assert "convrot_w4a4" in note

    # Fallback: neither 4-bit beats int8 on any shape
    rows_no4 = [
        _mk_row("layers.0.mlp.layer1", ms={"bf16": 1.0, "int8_tensorwise": 0.6, "convrot_w4a4": 0.7}, score={"bf16": 0.0, "int8_tensorwise": 1.0, "convrot_w4a4": 10.0}),
    ]
    fmt, note = select_fastest_4bit_format(rows_no4, nvfp4_fast_matmul=False)
    assert fmt is None
    assert "falling back" in note


def test_allocate_quality_free_speed_and_budget() -> None:
    rows = [
        # cross_kv: BF16 is strictly faster than INT8 -> always promoted even at max_slowdown=0.0
        _mk_row("net.blocks.0.cross_attn.k_proj", ms={"bf16": 0.03, "int8_tensorwise": 0.10}, score={"bf16": 0.0, "int8_tensorwise": 2.0}),
        # High sensitivity / low latency delta -> should be promoted first within budget
        _mk_row("net.blocks.0.self_attn.q_proj", ms={"bf16": 1.10, "int8_tensorwise": 1.00}, score={"bf16": 0.0, "int8_tensorwise": 100.0}),
        # Low sensitivity / high latency delta -> stays int8
        _mk_row("net.blocks.0.mlp.layer1", ms={"bf16": 4.00, "int8_tensorwise": 2.00}, score={"bf16": 0.0, "int8_tensorwise": 10.0}),
    ]
    # Free-speed baseline = 0.03 + 1.00 + 2.00 = 3.03 ms
    alloc0, sum0 = allocate_profile(rows, profile="quality", max_slowdown=0.0)
    assert alloc0["net.blocks.0.cross_attn.k_proj"] == "bf16"
    assert alloc0["net.blocks.0.self_attn.q_proj"] == "int8_tensorwise"
    assert alloc0["net.blocks.0.mlp.layer1"] == "int8_tensorwise"
    assert sum0["pred_gemm_ms"]["planned"] == pytest.approx(3.03, abs=1e-2)

    # 5% slowdown budget = 3.03 * 1.05 = 3.1815 ms -> +0.10 ms for q_proj fits!
    alloc5, sum5 = allocate_profile(rows, profile="quality", max_slowdown=0.05)
    assert alloc5["net.blocks.0.cross_attn.k_proj"] == "bf16"
    assert alloc5["net.blocks.0.self_attn.q_proj"] == "bf16"
    assert alloc5["net.blocks.0.mlp.layer1"] == "int8_tensorwise"
    assert sum5["pred_gemm_ms"]["planned"] == pytest.approx(3.13, abs=1e-2)
    assert sum5["pred_gemm_ms"]["slowdown_vs_peak_pct"] <= 5.0


def test_allocate_speed_non_monotonic_rdna4_and_bpw_cap() -> None:
    rows = [
        # Wide-N MLP up: w4a4 fastest (0.87 < 0.97 < 1.50)
        _mk_row("net.blocks.0.mlp.layer1", numel=1000, ms={"bf16": 1.50, "int8_tensorwise": 0.97, "convrot_w4a4": 0.87}, score={"bf16": 0.0, "int8_tensorwise": 1.0, "convrot_w4a4": 50.0}),
        _mk_row("net.blocks.1.mlp.layer1", numel=1000, ms={"bf16": 1.50, "int8_tensorwise": 0.97, "convrot_w4a4": 0.87}, score={"bf16": 0.0, "int8_tensorwise": 1.0, "convrot_w4a4": 5.0}),
        # Large-K MLP down: int8 fastest (0.97 < 1.09 < 1.50)
        _mk_row("net.blocks.0.mlp.layer2", numel=1000, ms={"bf16": 1.50, "int8_tensorwise": 0.97, "convrot_w4a4": 1.09}, score={"bf16": 0.0, "int8_tensorwise": 1.0, "convrot_w4a4": 20.0}),
        # Non-monotonic cross_kv: bf16 < w4a4 < int8 -> free-speed picks bf16 directly!
        _mk_row("net.blocks.0.cross_attn.k_proj", numel=1000, ms={"bf16": 0.08, "int8_tensorwise": 0.25, "convrot_w4a4": 0.20}, score={"bf16": 0.0, "int8_tensorwise": 2.0, "convrot_w4a4": 10.0}),
    ]
    alloc, summary = allocate_profile(rows, profile="speed", max_slowdown=0.05, nvfp4_fast_matmul=False)
    assert summary["low4_format"] == "convrot_w4a4"
    assert alloc["net.blocks.0.cross_attn.k_proj"] == "bf16"
    assert alloc["net.blocks.0.mlp.layer2"] == "int8_tensorwise"
    # Peak = 0.87 + 0.87 + 0.97 + 0.08 = 2.79 ms -> 5% budget = +0.1395 ms -> blocks.0.mlp.layer1 (+0.10ms) upgrades w4a4->int8!
    assert alloc["net.blocks.0.mlp.layer1"] == "int8_tensorwise"
    assert alloc["net.blocks.1.mlp.layer1"] == "convrot_w4a4"
    assert summary["pred_gemm_ms"]["peak_free_speed"] < summary["pred_gemm_ms"]["convrot_w4a4"]
    assert summary["pred_gemm_ms"]["peak_free_speed"] < summary["pred_gemm_ms"]["int8_tensorwise"]

    # Tight target_bpw cap prevents the sensitivity promotion
    alloc_cap, _ = allocate_profile(rows, profile="speed", max_slowdown=0.20, nvfp4_fast_matmul=False, target_bpw=8.1)
    assert alloc_cap["net.blocks.0.mlp.layer1"] == "convrot_w4a4"


def test_compact_match_list_and_prefix_collision_safety() -> None:
    all_layers = {
        "layers.0.proj",
        "layers.0.proj_out",
        "layers.1.proj",
        "layers.1.proj_out",
        "layers.2.proj",
        "layers.2.proj_out",
    }
    # Selecting only layers.0.proj (a substring of layers.0.proj_out!) must use anchored regex
    pats = _compact_match_list({"layers.0.proj"}, all_layers)
    assert pats == [r"/layers\.0\.proj$/"]

    # Full block collapse when both layers in block 0 are selected
    pats_blk = _compact_match_list({"layers.0.proj", "layers.0.proj_out"}, all_layers)
    assert pats_blk == ["layers.0."]


@pytest.mark.parametrize("algorithm", ["ldlq", "rtn"])
@pytest.mark.parametrize("profile", ["quality", "speed"])
def test_build_yaml_config_validates_and_resolves_exact_allocation(algorithm: str, profile: str) -> None:
    rows = []
    for b in range(4):
        rows.append(_mk_row(f"layers.{b}.proj.qkv", ms={"bf16": 2.0, "int8_tensorwise": 1.0, "nvfp4": 0.6, "convrot_w4a4": 1.1}, score={"bf16": 0.0, "int8_tensorwise": 2.0, "nvfp4": 20.0 if b == 0 else 4.0, "convrot_w4a4": 30.0}))
        rows.append(_mk_row(f"layers.{b}.proj.ffn_down", ms={"bf16": 2.0, "int8_tensorwise": 0.9, "nvfp4": 0.95, "convrot_w4a4": 1.1}, score={"bf16": 0.0, "int8_tensorwise": 1.0, "nvfp4": 10.0, "convrot_w4a4": 20.0}))
        rows.append(_mk_row(f"layers.{b}.proj.tiny", ms={"bf16": 0.05, "int8_tensorwise": 0.15, "nvfp4": 0.20, "convrot_w4a4": 0.20}, score={"bf16": 0.0, "int8_tensorwise": 1.0, "nvfp4": 5.0, "convrot_w4a4": 8.0}))

    alloc, summary = allocate_profile(rows, profile=profile, max_slowdown=0.10, nvfp4_fast_matmul=True)
    raw, text = build_yaml_config(
        alloc,
        summary,
        algorithm=algorithm,
        avoid_layers={"extra_head.proj.tiny"},
        clip_path="clip.safetensors",
        clip_type="moss_image",
        vae_path="vae.safetensors",
        resolutions=[1024, 1536],
        aspect_ratios=["1:1", "2:3"],
        cfg_scale=1.0,
        steps=16,
        gpu_name="Test GPU",
        model_name="test.safetensors",
    )
    cfg = parse_config(raw)
    plan = Plan(cfg)
    for ln, want in alloc.items():
        qt, _ctx, _named = plan.resolve(ln)
        assert ("bf16" if qt is None else qt.name) == want
    if algorithm == "rtn":
        assert "calibration" not in raw
        assert "algorithm" not in raw
    else:
        assert raw["algorithm"] == "ldlq"
        assert raw["calibration"]["resolution"] == [1024, 1536]
        assert raw["calibration"]["aspect_ratios"] == ["1:1", "2:3"]
        assert raw["calibration"]["cfg"] == 1.0
        assert raw["calibration"]["steps"] == 16
        if profile == "speed":
            assert raw["calibration"]["ptq"]["actorder"] == "group"
    assert "# Auto-planned by `main.py plan" in text


def test_select_probe_indices() -> None:
    assert _select_probe_indices(0, 4) == []
    assert _select_probe_indices(3, 4) == [0, 1, 2]
    assert _select_probe_indices(8, 4) == [0, 2, 5, 7]
    assert _select_probe_indices(16, 4) == [0, 5, 10, 15]
    assert _select_probe_indices(16, 1) == [8]


def test_plan_format_scale_and_override_triton_backend_restores(monkeypatch) -> None:
    import sys
    import types

    from tools.plan_mixed import _override_triton_backend, _plan_format_scale

    assert _plan_format_scale("int8_tensorwise") == "mse"
    assert _plan_format_scale("convrot_w4a4") == "mse"
    assert _plan_format_scale("nvfp4") == "amax"

    fake_args = types.SimpleNamespace(enable_triton_backend=False)
    fake_cli = types.SimpleNamespace(args=fake_args)
    monkeypatch.setitem(sys.modules, "comfy", types.SimpleNamespace(cli_args=fake_cli))
    monkeypatch.setitem(sys.modules, "comfy.cli_args", fake_cli)

    with _override_triton_backend(True):
        assert fake_args.enable_triton_backend is True
    assert fake_args.enable_triton_backend is False


def test_quantize_for_plan_with_hessian_runs_ldlq_and_convrot() -> None:
    """_quantize_for_plan must delegate cleanly to layer_runner._quantize with rotated H (no AttributeError)."""
    import torch

    from ditquant.quant_type import QuantContext
    from ditquant.quant_type import get as get_qt
    from tools.plan_mixed import _fmt_specs, _plan_format_scale, _quantize_for_plan

    torch.manual_seed(0)
    w = torch.randn(16, 256, dtype=torch.float32) * 0.05
    x = torch.randn(64, 256, dtype=torch.float32)
    H = (x.T @ x) / 64.0 + 1e-2 * torch.eye(256)
    specs = _fmt_specs(use_nvfp4_input_scale=False)

    for fmt in ("int8_tensorwise", "convrot_w4a4", "nvfp4"):
        pol, opts = specs[fmt]
        qt = get_qt(pol)
        ctx = QuantContext(scale=_plan_format_scale(fmt), algorithm="ldlq", options=dict(opts))
        q_ptq = _quantize_for_plan(w, torch.bfloat16, qt, ctx, H, fmt=fmt, algorithm="ldlq", layer=f"blocks.0.{fmt}")
        deq = q_ptq.dequantize().float()
        assert tuple(deq.shape) == (16, 256)
        assert torch.isfinite(deq).all()

        # Also verify H=None RTN path works for FP32 source without truncation crash
        q_rtn = _quantize_for_plan(w, torch.float32, qt, ctx, None, fmt=fmt, algorithm="ldlq", layer=f"blocks.0.{fmt}")
        assert tuple(q_rtn.dequantize().shape) == (16, 256)


def test_fused_linear_input_act_tags_and_interception() -> None:
    import types

    import torch

    from tools.plan_mixed import (
        _format_shape_key,
        _intercept_linear_input_act,
        _make_fused_tag,
        _parse_fused_tag,
        _unpack_shape_key,
    )

    cases = [
        ((None, False, False), ""),
        (("situ", False, False), "situ"),
        (("swiglu", False, True), "swiglu+res"),
        (("gelu_tanh", False, False), "gelu_tanh"),
        (("rms_norm", True, False), "rms_norm+w"),
        (("rms_norm", True, True), "rms_norm+w+res"),
        ((None, False, True), "res"),
    ]
    for (act, has_w, has_res), want in cases:
        tag = _make_fused_tag(act, has_act_weight=has_w, has_residual=has_res)
        assert tag == want
        assert _parse_fused_tag(tag) == (act, has_w, has_res)

    # Unknown activation falls back safely to empty tag (plain linear benchmark).
    assert _make_fused_tag("unknown_future_act", has_residual=True) == ""
    assert _format_shape_key((4096, 3072, 8192)) == "4096x8192->3072"
    assert _format_shape_key((4096, 3072, 8192, "")) == "4096x8192->3072"
    assert _format_shape_key((4096, 3072, 8192, "situ")) == "4096x8192->3072[situ]"
    assert _unpack_shape_key((4096, 3072, 8192)) == (4096, 3072, 8192, "")

    # Verify _intercept_linear_input_act records tags only during fused calls and restores cleanly.
    lin_fused = torch.nn.Linear(8, 4, bias=False)
    lin_plain = torch.nn.Linear(8, 4, bias=False)
    seen: list[tuple[str, str]] = []
    active: dict[int, str] = {}

    lin_fused.register_forward_hook(lambda m, _i, _o: seen.append(("fused", active.get(id(m), ""))))
    lin_plain.register_forward_hook(lambda m, _i, _o: seen.append(("plain", active.get(id(m), ""))))

    def _orig_lia(linear, x, input_act, act_weight=None, act_eps=0.0, residual=None, residual_scale=None):
        if input_act in ("situ", "swiglu"):
            a, b = x.chunk(2, dim=-1)
            x = a * b
        out = linear(x)
        return out if residual is None else residual + out

    fake_ops = types.SimpleNamespace(linear_input_act=_orig_lia)
    with _intercept_linear_input_act(fake_ops, active):
        fake_ops.linear_input_act(lin_fused, torch.randn(2, 16), "situ")
        lin_fused(torch.randn(2, 8))
        fake_ops.linear_input_act(
            lin_fused,
            torch.randn(2, 16),
            "swiglu",
            residual=torch.zeros(2, 4),
            residual_scale=torch.ones(4),
        )
        lin_plain(torch.randn(2, 8))
    assert fake_ops.linear_input_act is _orig_lia
    assert active == {}
    assert seen == [
        ("fused", "situ"),
        ("fused", ""),
        ("fused", "swiglu+res"),
        ("plain", ""),
    ]

    # Exception inside wrapped call still cleans up active map and restores comfy_ops.
    def _boom_lia(linear, x, input_act, **kw):
        raise RuntimeError("boom")

    fake_ops2 = types.SimpleNamespace(linear_input_act=_boom_lia)
    with pytest.raises(RuntimeError, match="boom"):
        with _intercept_linear_input_act(fake_ops2, active):
            fake_ops2.linear_input_act(lin_fused, torch.randn(2, 16), "situ")
    assert fake_ops2.linear_input_act is _boom_lia
    assert active == {}


def test_build_yaml_config_normalizes_and_omits_default_prompts(tmp_path, monkeypatch) -> None:
    from pathlib import Path

    from tools.plan_mixed import _portable_prompts_path

    repo = Path(__file__).resolve().parents[1]
    # Absolute repo paths normalize to portable relative POSIX paths.
    assert _portable_prompts_path(str(repo / "prompts" / "default-64.txt")) == "prompts/default-64.txt"
    assert _portable_prompts_path(str(repo / "prompts" / "illustration-64.txt")) == "prompts/illustration-64.txt"
    assert _portable_prompts_path(str(repo / "user" / "prompts" / "custom.txt")) == "user/prompts/custom.txt"

    # External DITQUANT_USER_DIR prompt maps to user/prompts/<name>.
    ext_user = tmp_path / "ext_user"
    (ext_user / "prompts").mkdir(parents=True)
    ext_p = ext_user / "prompts" / "my.txt"
    ext_p.write_text("hello\n", encoding="utf-8")
    monkeypatch.setenv("DITQUANT_USER_DIR", str(ext_user))
    assert _portable_prompts_path(str(ext_p)) == "user/prompts/my.txt"

    # build_yaml_config omits default-64.txt even when given as an absolute path,
    # and emits portable relative paths for non-default presets.
    rows = [
        _mk_row("layers.0.proj.qkv", ms={"bf16": 2.0, "int8_tensorwise": 1.0}, score={"bf16": 0.0, "int8_tensorwise": 1.0}),
    ]
    alloc, summary = allocate_profile(rows, profile="quality", max_slowdown=0.05)
    raw_def, _ = build_yaml_config(
        alloc,
        summary,
        algorithm="ldlq",
        prompts_path=str(repo / "prompts" / "default-64.txt"),
    )
    assert "prompts" not in raw_def["calibration"]

    raw_ill, _ = build_yaml_config(
        alloc,
        summary,
        algorithm="ldlq",
        prompts_path=str(repo / "prompts" / "illustration-64.txt"),
    )
    assert raw_ill["calibration"]["prompts"] == "prompts/illustration-64.txt"


def test_convrot_w4a4_activation_error_scoring_matches_true_w4a4_mse() -> None:
    """_score_layer_format + _convrot_w4_act_err accurately captures 4-bit activation noise and rescales bundle H."""
    import comfy_kitchen.backends.eager.convrot_w4a4 as ck_w4e
    import comfy_kitchen.tensor.convrot_w4a4 as ck_w4t
    import torch

    from ditquant.quant_type import QuantContext
    from ditquant.quant_type import get as get_qt
    from tools.plan_mixed import _convrot_w4_act_err, _score_layer_format

    torch.manual_seed(7)
    m, n, k = 128, 64, 256
    w = (torch.randn(n, k, dtype=torch.bfloat16) * 0.04).contiguous()
    x_smooth = (torch.randn(m, k, dtype=torch.bfloat16) * 0.5).contiguous()
    x_outlier = x_smooth.clone()
    x_outlier[:, :4] *= 15.0
    x_outlier[::8, :] *= 4.0

    qt = get_qt("convrot_w4a4")
    q = qt.quantize(w, QuantContext(scale="mse", algorithm="rtn", options={"convrot_groupsize": 256}), orig_dtype=torch.bfloat16)
    wq_f = q.dequantize().float()
    w_f = w.float()
    qw, ws = ck_w4t.TensorCoreConvRotW4A4Layout.get_plain_tensors(q)

    y_ref = x_outlier.float() @ w_f.T
    y_w4a4 = ck_w4e.convrot_w4a4_linear(x_outlier, qw, ws, convrot_groupsize=256, linear_dtype="int4").float()
    om = torch.ones(n, dtype=torch.float32)
    true_score = float((y_ref - y_w4a4).pow(2).mean(dim=0).sum().item())

    x_f = x_outlier.float()
    ain = x_f.pow(2).mean(dim=0)
    # Simulate an unnormalized cumulative Hessian bundle (1000x token sum)
    H_bundle = (x_f.T @ x_f) * 1000.0
    ae_out = _convrot_w4_act_err(x_outlier, 256)
    assert ae_out is not None and ae_out.shape == (k,)

    score_wonly = _score_layer_format(w_f, wq_f, om, ain, H_bundle)
    score_w4a4 = _score_layer_format(w_f, wq_f, om, ain, H_bundle, act_err_rot=ae_out, convrot_groupsize=256)

    # Weight-only severely underestimates W4A4 error; full W4A4 score matches true eager W4A4 closely.
    assert score_wonly < true_score * 0.6
    assert score_w4a4 == pytest.approx(true_score, rel=0.15)
    # Bundle H rescaling keeps score invariant to raw token count multiplier.
    score_w4a4_1x = _score_layer_format(w_f, wq_f, om, ain, x_f.T @ x_f, act_err_rot=ae_out, convrot_groupsize=256)
    assert score_w4a4 == pytest.approx(score_w4a4_1x, rel=1e-5)

    # Outlier activations produce much higher W4A4 activation error than smooth activations.
    ae_smooth = _convrot_w4_act_err(x_smooth, 256)
    assert ae_smooth is not None
    assert float(ae_out.mean()) > float(ae_smooth.mean()) * 5.0

    # Non-divisible K returns None safely.
    assert _convrot_w4_act_err(torch.randn(16, 128), 256) is None

    # Native INT4 note surfaces in select_fastest_4bit_format / allocate_profile
    rows = [
        _mk_row("layers.0.mlp.up", ms={"bf16": 1.5, "int8_tensorwise": 1.0, "convrot_w4a4": 0.9}, score={"bf16": 0.0, "int8_tensorwise": 1.0, "convrot_w4a4": 50.0}),
    ]
    fmt, note = select_fastest_4bit_format(rows, nvfp4_fast_matmul=False, convrot_w4a4_int4_act=True)
    assert fmt == "convrot_w4a4"
    assert "4-bit activation error" in note and "linear_dtype: int8" in note


def test_should_isolate_clip_env_and_default(monkeypatch) -> None:
    from tools.plan_mixed import _should_isolate_clip

    monkeypatch.delenv("DITQUANT_PLAN_ISOLATE_CLIP", raising=False)
    assert _should_isolate_clip(True) is False
    assert _should_isolate_clip(False) is True

    monkeypatch.setenv("DITQUANT_PLAN_ISOLATE_CLIP", "1")
    assert _should_isolate_clip(True) is True
    assert _should_isolate_clip(False) is True

    monkeypatch.setenv("DITQUANT_PLAN_ISOLATE_CLIP", "0")
    assert _should_isolate_clip(True) is False
    assert _should_isolate_clip(False) is False


def test_backward_cast_guard_defers_vbar_unpin_and_clones_shared_buffer(monkeypatch) -> None:
    import sys
    import types

    import torch

    from tools.plan_mixed import _backward_cast_guard

    w_vbar = torch.randn(4, 4)
    w_spill = torch.randn(4, 4)
    w_offload = torch.randn(4, 4)
    w_gpu = torch.randn(4, 4)
    b_shared = torch.randn(4)
    unpinned: list[object] = []
    compiler_cleaned: list[bool] = []

    def orig_cast(s, *args, **kwargs):
        return s._ret

    def orig_uncast(st):
        unpinned.append(st)

    def orig_make_prefetch(*_a, **_kw):
        return ["active-queue"]

    fake_ops = types.SimpleNamespace(cast_bias_weight=orig_cast)
    fake_mm = types.SimpleNamespace(uncast_weights=orig_uncast)
    fake_cli_args = types.SimpleNamespace(args=types.SimpleNamespace(disable_comfy_compiler=False))
    fake_mp = types.SimpleNamespace(
        cleanup_malloc_graph=lambda: compiler_cleaned.append(True),
        make_prefetch_queue=orig_make_prefetch,
    )
    fake_comfy = types.SimpleNamespace(cli_args=fake_cli_args, model_prefetch=fake_mp)
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.cli_args", fake_cli_args)
    monkeypatch.setitem(sys.modules, "comfy.model_prefetch", fake_mp)

    tok = object()
    st_vbar = (None, torch.device("cpu"), tok)
    st_spill = (None, None, None)
    st_offload = (object(), w_offload, b_shared)
    st_gpu = (None, w_gpu, b_shared)

    s_vbar = types.SimpleNamespace(_v=object(), _ret=(w_vbar, None, st_vbar))
    s_spill = types.SimpleNamespace(_v=object(), _ret=(w_spill, b_shared, st_spill))
    s_offload = types.SimpleNamespace(_ret=(w_offload, b_shared, st_offload))
    s_gpu = types.SimpleNamespace(_ret=(w_gpu, b_shared, st_gpu))

    with _backward_cast_guard(fake_ops, fake_mm), torch.enable_grad():
        # Inference malloc_graph compiler and prefetch queue are disabled during backward.
        assert fake_cli_args.args.disable_comfy_compiler is True
        assert fake_mp.make_prefetch_queue([], None, {}) is None
        assert compiler_cleaned == [True]

        # 1. Live VBAR pin: no clone, uncast is deferred until guard exit.
        w1, b1, st1 = fake_ops.cast_bias_weight(s_vbar, offloadable=True)
        assert w1 is w_vbar and b1 is None and st1 is st_vbar
        fake_mm.uncast_weights(st1)
        assert unpinned == []

        # 2. VBAR spilled to shared cast buffer: cloned so scratch overwrite is safe.
        w2, b2, st2 = fake_ops.cast_bias_weight(s_spill, offloadable=True)
        assert w2 is not w_spill and torch.equal(w2, w_spill)
        assert b2 is not b_shared and torch.equal(b2, b_shared)
        fake_mm.uncast_weights(st2)
        assert unpinned == [st_spill]

        # 3. Non-dynamic low-VRAM offload into shared cast buffer: cloned.
        w3, b3, _ = fake_ops.cast_bias_weight(s_offload, offloadable=True)
        assert w3 is not w_offload and torch.equal(w3, w_offload)
        assert b3 is not b_shared and torch.equal(b3, b_shared)

        # 4. Already resident on target device: zero clone, zero defer.
        w4, b4, _ = fake_ops.cast_bias_weight(s_gpu, offloadable=True)
        assert w4 is w_gpu and b4 is b_shared

    # Deferred VBAR unpin ran on exit and originals are restored.
    assert st_vbar in unpinned
    assert fake_ops.cast_bias_weight is orig_cast
    assert fake_mm.uncast_weights is orig_uncast
    assert fake_cli_args.args.disable_comfy_compiler is False
    assert fake_mp.make_prefetch_queue is orig_make_prefetch


def test_backward_cast_guard_checkpoint_skips_fwd_defer_and_flushes_recompute(monkeypatch) -> None:
    import sys
    import types

    import torch

    from tools.plan_mixed import _backward_cast_guard

    w_outer = torch.randn(4, 4)
    w_ckpt_fwd = torch.randn(4, 4)
    w_spill = torch.randn(4, 4)
    w_recomp = torch.randn(4, 4)
    unpinned: list[object] = []

    def orig_cast(s, *args, **kwargs):
        return s._ret

    def orig_uncast(st):
        unpinned.append(st)

    fake_ops = types.SimpleNamespace(cast_bias_weight=orig_cast)
    fake_mm = types.SimpleNamespace(uncast_weights=orig_uncast)
    fake_cli_args = types.SimpleNamespace(args=types.SimpleNamespace(disable_comfy_compiler=False))
    fake_mp = types.SimpleNamespace(
        cleanup_malloc_graph=lambda: None,
        make_prefetch_queue=lambda *_a, **_kw: [],
    )
    fake_comfy = types.SimpleNamespace(cli_args=fake_cli_args, model_prefetch=fake_mp)
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.cli_args", fake_cli_args)
    monkeypatch.setitem(sys.modules, "comfy.model_prefetch", fake_mp)

    st_outer = (None, torch.device("cpu"), "outer")
    st_ckpt_fwd = (None, torch.device("cpu"), "ckpt-fwd")
    st_spill = (None, None, "spill")
    st_recomp = (None, torch.device("cpu"), "recomp")

    s_outer = types.SimpleNamespace(_v=object(), _ret=(w_outer, None, st_outer))
    s_ckpt_fwd = types.SimpleNamespace(_v=object(), _ret=(w_ckpt_fwd, None, st_ckpt_fwd))
    s_spill = types.SimpleNamespace(_v=object(), _ret=(w_spill, None, st_spill))
    s_recomp = types.SimpleNamespace(_v=object(), _ret=(w_recomp, None, st_recomp))

    state = {"in_backward": False}
    with _backward_cast_guard(fake_ops, fake_mm, state=state) as guard, torch.enable_grad():
        # Outer non-checkpointed layer: deferred until probe exit.
        fake_ops.cast_bias_weight(s_outer, offloadable=True)
        fake_mm.uncast_weights(st_outer)
        assert unpinned == []

        # Checkpointed block initial forward: no clone on spill, immediate unpin on VBAR.
        guard.ckpt_fwd_depth += 1
        try:
            w_s, _, _ = fake_ops.cast_bias_weight(s_spill, offloadable=True)
            assert w_s is w_spill
            fake_ops.cast_bias_weight(s_ckpt_fwd, offloadable=True)
            fake_mm.uncast_weights(st_ckpt_fwd)
            assert unpinned == [st_ckpt_fwd]
        finally:
            guard.ckpt_fwd_depth -= 1

        # Backward recompute of a checkpointed block: deferred to recompute_deferred,
        # flushed as soon as the block finishes backward without touching outer pins.
        state["in_backward"] = True
        fake_ops.cast_bias_weight(s_recomp, offloadable=True)
        fake_mm.uncast_weights(st_recomp)
        assert st_recomp not in unpinned

        guard.flush_recompute(torch.device("cpu"))
        assert st_recomp in unpinned
        assert st_outer not in unpinned

    # Outer pin is released on guard exit.
    assert st_outer in unpinned


def test_discard_non_dynamic_patcher_skips_cpu_offload() -> None:
    import types

    from tools.plan_mixed import _discard_non_dynamic_patcher

    calls: list[tuple[str, object]] = []

    class _FakeLoaded:
        def __init__(self, m, name):
            self.model = m
            self.name = name

        def model_unload(self, unpatch_weights=True):
            calls.append((self.name, unpatch_weights))

    p_main = types.SimpleNamespace(
        clone_base_uuid="u1",
        is_dynamic=lambda: False,
        get_nested_additional_models=lambda: [],
        cleanup=lambda: calls.append(("cleanup", True)),
    )
    p_other = types.SimpleNamespace(clone_base_uuid="u2", is_dynamic=lambda: False)
    p_dyn = types.SimpleNamespace(clone_base_uuid="u3", is_dynamic=lambda: True)

    mm = types.SimpleNamespace(
        current_loaded_models=[
            _FakeLoaded(p_main, "main"),
            _FakeLoaded(p_other, "other"),
            _FakeLoaded(p_dyn, "dyn"),
        ]
    )

    # Dynamic patcher is untouched (handled by standard env.unload()).
    _discard_non_dynamic_patcher(mm, p_dyn)
    assert len(mm.current_loaded_models) == 3

    # Non-dynamic patcher unloads with unpatch_weights=False (no GPU->CPU copy) and leaves peers intact.
    _discard_non_dynamic_patcher(mm, p_main)
    assert calls == [("main", False), ("cleanup", True)]
    assert [lm.name for lm in mm.current_loaded_models] == ["other", "dyn"]


def test_to_plain_cpu_and_release_host_memory(tmp_path) -> None:
    import torch

    from tools.plan_mixed import _release_host_memory, _to_plain_cpu

    with torch.inference_mode():
        t = torch.randn(2, 3)
        payload = {"conds": [[t, {"pooled": t + 1.0}]], "neg": [[t * 0.0, {}]]}
    plain = _to_plain_cpu(payload)
    assert not plain["conds"][0][0].is_inference()
    pt = tmp_path / "conds.pt"
    torch.save(plain, pt)
    reloaded = torch.load(pt, map_location="cpu", weights_only=True)
    assert torch.equal(reloaded["conds"][0][0], plain["conds"][0][0])
    _release_host_memory()


def test_recommend_calibration_recipe_vram_tiers_and_formats() -> None:
    """Auto-Plan `--algorithm auto` selects Pareto-optimal recipes across VRAM tiers, formats, and bundles."""
    from tools.plan_mixed import recommend_calibration_recipe

    gib = 1 << 30
    shapes_small = {f"blocks.{i}.self_attn.q_proj": (2048, 2048) for i in range(16)}
    shapes_small.update({f"blocks.{i}.mlp.layer2": (2048, 8192) for i in range(16)})
    alloc_int8 = {k: "int8_tensorwise" for k in shapes_small}
    alloc_nvfp4 = {k: "nvfp4" for k in shapes_small}
    alloc_w4a4 = {k: "convrot_w4a4" for k in shapes_small}

    # 1. 8 GB GPU + 7.2 GiB model -> 0-SYRK diag knee (4p x 4s, no AWQ on nvfp4, amax on pure int8)
    r_8g_int8 = recommend_calibration_recipe(
        profile="quality",
        alloc=alloc_int8,
        model_bytes=int(7.2 * gib),
        layer_shapes=shapes_small,
        vram_total_bytes=8 * gib,
        steps=8,
    )
    assert r_8g_int8["algorithm"] == "ldlq"
    assert r_8g_int8["hessian_block"] == "diag"
    assert r_8g_int8["hessian_dtype"] == "fp32"
    assert r_8g_int8["max_prompts"] == 4
    assert r_8g_int8["calib_steps"] == 4
    assert r_8g_int8["scale_override"] == "amax"

    # Under diag + 4-bit convrot_w4a4, keep scale: mse (do NOT override to amax) and nvfp4_awq=False
    r_8g_w4 = recommend_calibration_recipe(
        profile="speed",
        alloc=alloc_w4a4,
        model_bytes=int(7.2 * gib),
        layer_shapes=shapes_small,
        vram_total_bytes=8 * gib,
        steps=8,
        convrot_w4a4_int4_act=True,
    )
    assert r_8g_w4["hessian_block"] == "diag"
    assert r_8g_w4["scale_override"] is None
    assert r_8g_w4["nvfp4_awq"] is False

    # 2. 12 GB GPU + 3.9 GiB model -> B=256 + corr16 + OAS auto fast knee (8p x 4s)
    r_12g = recommend_calibration_recipe(
        profile="quality",
        alloc=alloc_int8,
        model_bytes=int(3.9 * gib),
        layer_shapes=shapes_small,
        vram_total_bytes=12 * gib,
        steps=8,
    )
    assert r_12g["hessian_block"] == 256
    assert r_12g["hessian_dtype"] == "corr16"
    assert r_12g["hessian_shrinkage"] == "auto"
    assert (r_12g["max_prompts"], r_12g["calib_steps"]) == (8, 4)

    # 3. 32 GB Blackwell + NVFP4 speed -> B=256 + corr16 + OAS auto 8p x 8s with AWQ enabled
    r_5090_nv = recommend_calibration_recipe(
        profile="speed",
        alloc=alloc_nvfp4,
        model_bytes=int(3.9 * gib),
        layer_shapes=shapes_small,
        vram_total_bytes=32 * gib,
        steps=8,
    )
    assert r_5090_nv["hessian_block"] == 256
    assert r_5090_nv["hessian_shrinkage"] == "auto"
    assert r_5090_nv["actorder"] == "group"
    assert r_5090_nv["nvfp4_awq"] is True
    assert (r_5090_nv["max_prompts"], r_5090_nv["calib_steps"]) == (8, 8)

    # 4. 24 GB Ampere + native INT4 W4A4 -> saturates at B=256 8p x 4s
    r_3090_i4 = recommend_calibration_recipe(
        profile="speed",
        alloc=alloc_w4a4,
        model_bytes=int(3.9 * gib),
        layer_shapes=shapes_small,
        vram_total_bytes=24 * gib,
        steps=8,
        convrot_w4a4_int4_act=True,
    )
    assert r_3090_i4["hessian_block"] == 256
    assert (r_3090_i4["max_prompts"], r_3090_i4["calib_steps"]) == (8, 4)

    # 5. 32 GB RDNA4 + W4A8 convrot_w4a4 -> 16p x 8s high-quality knee (beats Full 32p)
    r_r9700_i8 = recommend_calibration_recipe(
        profile="speed",
        alloc=alloc_w4a4,
        model_bytes=int(3.9 * gib),
        layer_shapes=shapes_small,
        vram_total_bytes=32 * gib,
        steps=8,
        convrot_w4a4_int4_act=False,
    )
    assert r_r9700_i8["hessian_block"] == 256
    assert (r_r9700_i8["max_prompts"], r_r9700_i8["calib_steps"]) == (16, 8)

    # 6. High-step CFG=5 model (30 steps) on 32 GB -> caps calib_steps at 8
    r_cfg = recommend_calibration_recipe(
        profile="quality",
        alloc=alloc_int8,
        model_bytes=int(9.5 * gib),
        layer_shapes=shapes_small,
        vram_total_bytes=32 * gib,
        steps=30,
        cfg_scale=5.0,
    )
    assert r_cfg["hessian_block"] == 256
    assert r_cfg["calib_steps"] == 8

    # 7. Low-step + multi-bucket floor: CFG speed profile (4s) across 6 buckets bumps 8p -> 12p
    r_cfg_mb = recommend_calibration_recipe(
        profile="speed",
        alloc=alloc_nvfp4,
        model_bytes=int(3.9 * gib),
        layer_shapes=shapes_small,
        vram_total_bytes=32 * gib,
        steps=20,
        cfg_scale=5.0,
        n_buckets=6,
    )
    assert r_cfg_mb["hessian_block"] == 256
    assert (r_cfg_mb["max_prompts"], r_cfg_mb["calib_steps"]) == (12, 4)

    # 8-step turbo across 6 buckets already runs 64 forward passes at 8p x 8s -> stays 8p
    r_turbo_mb = recommend_calibration_recipe(
        profile="speed",
        alloc=alloc_nvfp4,
        model_bytes=int(3.9 * gib),
        layer_shapes=shapes_small,
        vram_total_bytes=32 * gib,
        steps=8,
        cfg_scale=1.0,
        n_buckets=6,
    )
    assert (r_turbo_mb["max_prompts"], r_turbo_mb["calib_steps"]) == (8, 8)

    # Native INT4 W4A4 saturates at 8p x 4s even across 6 buckets
    r_i4_mb = recommend_calibration_recipe(
        profile="speed",
        alloc=alloc_w4a4,
        model_bytes=int(3.9 * gib),
        layer_shapes=shapes_small,
        vram_total_bytes=24 * gib,
        steps=8,
        convrot_w4a4_int4_act=True,
        n_buckets=6,
    )
    assert (r_i4_mb["max_prompts"], r_i4_mb["calib_steps"]) == (8, 4)

    # 8. Cached bundle reuse inherits exact layout/dtype/prompts
    r_bun = recommend_calibration_recipe(
        profile="quality",
        alloc=alloc_int8,
        model_bytes=int(3.9 * gib),
        layer_shapes=shapes_small,
        vram_total_bytes=32 * gib,
        steps=8,
        bundle_meta={"layout": "block_triangle", "hessian_block": 256, "dtype": "corr16", "n_prompts": 16, "steps": 8},
    )
    assert r_bun["tier"] == "bundle_reuse"
    assert r_bun["hessian_block"] == 256
    assert r_bun["max_prompts"] == 16
    assert r_bun["hessian_shrinkage"] == "auto"


def test_build_yaml_config_with_auto_calibration_recipe() -> None:
    """build_yaml_config writes concrete calibration_recipe fields that round-trip through parse_config."""
    from tools.plan_mixed import recommend_calibration_recipe

    gib = 1 << 30
    rows = []
    shapes = {}
    for b in range(2):
        for role, ms_nv in (("qkv", 0.5), ("ffn_down", 0.8), ("tiny", 0.25)):
            ln = f"layers.{b}.proj.{role}"
            shapes[ln] = (1024, 1024)
            rows.append(
                _mk_row(
                    ln,
                    ms={"bf16": 0.05 if role == "tiny" else 2.0, "int8_tensorwise": 0.15 if role == "tiny" else 1.0, "nvfp4": ms_nv, "convrot_w4a4": 1.1},
                    score={"bf16": 0.0, "int8_tensorwise": 1.0, "nvfp4": 5.0, "convrot_w4a4": 8.0},
                )
            )
    alloc, summary = allocate_profile(rows, profile="speed", max_slowdown=0.05, nvfp4_fast_matmul=True)
    rec = recommend_calibration_recipe(
        profile="speed",
        alloc=alloc,
        model_bytes=int(3.9 * gib),
        layer_shapes=shapes,
        vram_total_bytes=32 * gib,
        steps=8,
    )
    raw, text = build_yaml_config(
        alloc,
        summary,
        algorithm="auto",
        clip_path="clip.safetensors",
        clip_type="qwen_image",
        gpu_name="Test RTX 5090",
        model_name="anima.safetensors",
        calibration_recipe=rec,
    )
    assert raw["algorithm"] == "ldlq"
    assert raw["calibration"]["max_prompts"] == 8
    assert raw["calibration"]["steps"] == 8
    assert raw["calibration"]["global"]["hessian_block"] == 256
    assert raw["calibration"]["global"]["hessian_dtype"] == "corr16"
    assert raw["calibration"]["ptq"]["hessian_shrinkage"] == "auto"
    assert raw["calibration"]["ptq"]["actorder"] == "group"
    assert any(
        r.get("policy") == "nvfp4"
        and (r.get("options") or {}).get("awq") is True
        and (r.get("options") or {}).get("input_scale") == 1.25
        for r in raw["rules"]
    )
    assert "# Auto-calibration:" in text
    parsed = parse_config(raw)
    assert parsed.algorithm == "ldlq"


def test_allow_torchmetrics_legacy_load_scopes_only_to_torchmetrics(tmp_path, monkeypatch) -> None:
    """_allow_torchmetrics_legacy_load sets weights_only=False ONLY for files inside torchmetrics."""
    import sys
    import types

    import torch

    from tools._pixel_metrics import _allow_torchmetrics_legacy_load

    fake_tm_dir = tmp_path / "fake_torchmetrics"
    fake_tm_dir.mkdir()
    fake_tm = types.ModuleType("torchmetrics")
    fake_tm.__file__ = str(fake_tm_dir / "__init__.py")
    monkeypatch.setitem(sys.modules, "torchmetrics", fake_tm)

    seen: list[tuple[str, object]] = []

    def _fake_load(f, *args, **kwargs):
        seen.append((str(f), kwargs.get("weights_only", "<unset>")))
        return {}

    monkeypatch.setattr(torch, "load", _fake_load)
    with _allow_torchmetrics_legacy_load():
        torch.load(str(fake_tm_dir / "models" / "alex.pth"), map_location="cpu")
        torch.load(str(tmp_path / "external_user_file.pt"), map_location="cpu")
        torch.load(str(fake_tm_dir / "models" / "alex.pth"), map_location="cpu", weights_only=True)
    # Restored after exit
    assert torch.load is _fake_load
    assert seen[0][1] is False
    assert seen[1][1] == "<unset>"
    assert seen[2][1] is True


def test_estimate_format_bpw_matches_storage_bits() -> None:
    """_estimate_format_bpw matches actual storage_bits(q, n*k) for every plan format."""
    import torch

    from ditquant.metrics import storage_bits
    from ditquant.quant_type import QuantContext
    from ditquant.quant_type import get as get_qt
    from tools.plan_mixed import _estimate_format_bpw, _fmt_specs

    specs = _fmt_specs(use_nvfp4_input_scale=False)
    for n, k in ((256, 256), (1024, 1024), (2048, 4096)):
        w = torch.randn(n, k, dtype=torch.bfloat16)
        assert _estimate_format_bpw("bf16", n, k, 16.0) == 16.0
        assert _estimate_format_bpw("bf16", n, k, 32.0) == 32.0
        for fmt in ("int8_tensorwise", "convrot_w4a4", "nvfp4"):
            pol, opts = specs[fmt]
            qt = get_qt(pol)
            ctx = QuantContext(scale="amax", algorithm="rtn", options=dict(opts))
            q = qt.quantize(w, ctx)
            assert _estimate_format_bpw(fmt, n, k, 16.0) == pytest.approx(
                round(storage_bits(q, n * k), 4), abs=1e-4
            )


@pytest.mark.parametrize("profile", ["quality", "speed"])
@pytest.mark.parametrize("nvfp4_fast", [True, False])
def test_max_slowdown_zero_fast_path_matches_full_fisher_allocation(
    profile: str, nvfp4_fast: bool
) -> None:
    """At max_slowdown=0 (no BPW/VRAM cap), zeroed fast-path scores give identical allocations to real Fisher scores."""
    rows_real = [
        _mk_row(
            "blocks.0.attn.q",
            ms={"bf16": 2.0, "int8_tensorwise": 1.0, "nvfp4": 0.6, "convrot_w4a4": 0.9},
            score={"bf16": 0.0, "int8_tensorwise": 4.2, "nvfp4": 55.0, "convrot_w4a4": 80.0},
        ),
        _mk_row(
            "blocks.0.cross_attn.k",
            ms={"bf16": 0.05, "int8_tensorwise": 0.18, "nvfp4": 0.22, "convrot_w4a4": 0.14},
            score={"bf16": 0.0, "int8_tensorwise": 1.5, "nvfp4": 12.0, "convrot_w4a4": 30.0},
        ),
        _mk_row(
            "blocks.0.mlp.down",
            ms={"bf16": 2.5, "int8_tensorwise": 0.95, "nvfp4": 1.05, "convrot_w4a4": 1.15},
            score={"bf16": 0.0, "int8_tensorwise": 2.1, "nvfp4": 19.0, "convrot_w4a4": 40.0},
        ),
    ]
    rows_fast = [
        {**r, "score": {k: (0.0 if v is not None else None) for k, v in r["score"].items()}}
        for r in rows_real
    ]
    alloc_real, sum_real = allocate_profile(
        rows_real, profile=profile, max_slowdown=0.0, nvfp4_fast_matmul=nvfp4_fast
    )
    alloc_fast, sum_fast = allocate_profile(
        rows_fast, profile=profile, max_slowdown=0.0, nvfp4_fast_matmul=nvfp4_fast
    )
    assert alloc_fast == alloc_real
    assert sum_fast["free_promoted"] == sum_real["free_promoted"]
    assert sum_fast["sensitivity_promoted"] == {}
    assert sum_real["sensitivity_promoted"] == {}
    assert sum_fast["pred_gemm_ms"] == sum_real["pred_gemm_ms"]


def test_recommend_calibration_recipe_video_knee_and_nvfp4_guards() -> None:
    """Video models cap calib_frames at 39f, preserve user resolutions, keep 8s under B=256, disable static input_scale/AWQ, and never use diag for NVFP4."""
    from tools.plan_mixed import _resolve_plan_prompts, recommend_calibration_recipe

    gib = 1 << 30
    shapes = {f"blocks.{i}.mlp.fc1": (2048, 2048) for i in range(16)}
    alloc_int8 = {k: "int8_tensorwise" for k in shapes}
    alloc_nvfp4 = {k: "nvfp4" for k in shapes}

    # 1. Offloaded 20B video model (37.5 GiB on 32 GB RTX 5090, 120f, 20s) -> 39f x 8s B=256, dynamic NVFP4
    r_vid_nv = recommend_calibration_recipe(
        profile="speed",
        alloc=alloc_nvfp4,
        model_bytes=int(37.5 * gib),
        layer_shapes=shapes,
        vram_total_bytes=32 * gib,
        steps=20,
        frames=120,
    )
    assert r_vid_nv["hessian_block"] == 256
    assert r_vid_nv["calib_frames"] == 39
    assert (r_vid_nv["max_prompts"], r_vid_nv["calib_steps"]) == (8, 8)
    assert r_vid_nv["nvfp4_awq"] is False
    assert r_vid_nv["nvfp4_input_scale"] is False
    assert "39f" in r_vid_nv["summary"]

    # 2. Shorter video (21f Wan) keeps 21f without inflating
    r_wan = recommend_calibration_recipe(
        profile="quality",
        alloc=alloc_int8,
        model_bytes=int(14.0 * gib),
        layer_shapes=shapes,
        vram_total_bytes=24 * gib,
        steps=20,
        frames=21,
    )
    assert r_wan["hessian_block"] == 256
    assert r_wan["calib_frames"] == 21
    assert r_wan["calib_steps"] == 8

    # 2b. Video multi-bucket floor: 6 buckets on 32 GB bumps 8p -> 12p (>=2 prompts/bucket)
    r_vid_mb = recommend_calibration_recipe(
        profile="quality",
        alloc=alloc_int8,
        model_bytes=int(37.5 * gib),
        layer_shapes=shapes,
        vram_total_bytes=32 * gib,
        steps=20,
        frames=120,
        n_buckets=6,
    )
    assert (r_vid_mb["max_prompts"], r_vid_mb["calib_steps"]) == (12, 8)

    # 2c. Video prompt auto-selection when --prompts is omitted
    assert _resolve_plan_prompts(None, frames=None, clip_type="minimax") is None
    assert _resolve_plan_prompts(None, frames=120, clip_type="minimax") == "prompts/minimax-h3-default-32.txt"
    assert _resolve_plan_prompts(None, frames=81, clip_type="wan") == "prompts/video-default-32.txt"
    assert _resolve_plan_prompts("prompts/custom.txt", frames=120, clip_type="minimax") == "prompts/custom.txt"

    # 3. Unrotated NVFP4 never falls back to 1D diag even on tight 8 GB GPU
    r_8g_nv = recommend_calibration_recipe(
        profile="speed",
        alloc=alloc_nvfp4,
        model_bytes=int(7.2 * gib),
        layer_shapes=shapes,
        vram_total_bytes=8 * gib,
        steps=8,
    )
    assert r_8g_nv["hessian_block"] == 256
    assert r_8g_nv["hessian_shrinkage"] == "auto"

    # 4. build_yaml_config emits capped calib_frames=39, preserves user resolution (e.g. 1024px / 768p), and omits static input_scale/awq for video NVFP4
    rows = [
        _mk_row(
            ln,
            ms={"bf16": 2.0, "int8_tensorwise": 1.0, "nvfp4": 0.6},
            score={"bf16": 0.0, "int8_tensorwise": 1.0, "nvfp4": 5.0},
        )
        for ln in shapes
    ]
    alloc, summary = allocate_profile(rows, profile="speed", max_slowdown=0.05, nvfp4_fast_matmul=True)
    raw, _text = build_yaml_config(
        alloc,
        summary,
        algorithm="auto",
        clip_path="clip.safetensors",
        clip_type="minimax",
        resolutions=[1024],
        frames=120,
        steps=20,
        resolution_multiple=32,
        prompts_path="prompts/minimax-h3-default-32.txt",
        calibration_recipe=r_vid_nv,
    )
    assert raw["calibration"]["frames"] == 39
    assert "resolution" not in raw["calibration"]  # preserves user 1024 default without downgrading to 640
    assert raw["calibration"]["steps"] == 8
    assert raw["calibration"]["resolution_multiple"] == 32
    assert raw["calibration"]["prompts"] == "prompts/minimax-h3-default-32.txt"
    nv_rules = [r for r in raw["rules"] if r.get("policy") == "nvfp4"]
    assert nv_rules and all("options" not in r for r in nv_rules)
    parsed = parse_config(raw)
    assert parsed.calibration["frames"] == 39
    assert "resolution" not in parsed.calibration  # inherits default 1024px without downgrading to 640px

    # Non-default user resolution (e.g. 640px) is also preserved verbatim
    raw_640, _ = build_yaml_config(
        alloc,
        summary,
        algorithm="auto",
        clip_path="clip.safetensors",
        clip_type="minimax",
        resolutions=[640],
        frames=120,
        steps=20,
        resolution_multiple=32,
        calibration_recipe=r_vid_nv,
    )
    assert raw_640["calibration"]["resolution"] == 640


def test_nvfp4_act_err_and_score_layer_format_plain_act_noise() -> None:
    """_nvfp4_act_err returns finite per-channel E2M1 activation MSE and lifts _score_layer_format."""
    import torch

    from tools.plan_mixed import _nvfp4_act_err, _score_layer_format

    torch.manual_seed(0)
    x = torch.randn(64, 32, dtype=torch.float32) * 3.0
    ae = _nvfp4_act_err(x, scale_mult=1.0)
    assert ae is not None
    assert tuple(ae.shape) == (32,)
    assert torch.isfinite(ae).all() and float(ae.mean()) > 0.0

    w = torch.randn(16, 32, dtype=torch.float32) * 0.05
    wq = w + torch.randn_like(w) * 0.002
    om = torch.ones(16, dtype=torch.float32)
    ain = x.pow(2).mean(dim=0)
    s_no_act = _score_layer_format(w, wq, om, ain)
    s_with_act = _score_layer_format(w, wq, om, ain, act_err_plain=ae)
    assert s_with_act > s_no_act







