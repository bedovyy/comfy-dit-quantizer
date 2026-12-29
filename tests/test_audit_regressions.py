"""Regression tests for bugs identified and fixed during the pre-release audit."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn

from ditquant import catalog, config, metrics, sequential
from ditquant.layer_runner import _quantize
from ditquant.ptq import calibration, cumulative, hessian
from ditquant.ptq.algo.gptaq import objective as gptaq_objective
from ditquant.ptq.hooks import AWQCollector, HessianCollector
from ditquant.ptq.kernels.nvfp4_sweep import (
    _nvfp4_sweep_diag_pytorch,
    _nvfp4_sweep_hessian_pytorch,
    _nvfp4_sweep_mse_pytorch,
)
from ditquant.quant_type import get as get_type
from ditquant.quant_type.base import compute_channel_refit
from ditquant.streaming import StreamingSafetensorsWriter
from tools.compare_latents import (
    _sanitize_json as compare_sanitize_json,
)
from tools.compare_latents import (
    aggregate_latents,
    aggregate_pixels,
    compute_pairwise,
)
from tools.compare_latents import metrics as latent_metrics
from webui.server import Handler
from webui.services.config_cli import build_compare_argv, build_flag_args
from webui.services.env import BridgeConfig


# ---------------------------------------------------------------------------
# 1. Zero row / zero tensor 0/0 = NaN guards
# ---------------------------------------------------------------------------
def test_int8_zero_row_no_nan_rtn_and_ptq():
    torch.manual_seed(0)
    w = torch.randn(8, 32, dtype=torch.float32)
    w[3].zero_()  # all-zero output channel -> per-channel scale = 0.0
    H = torch.eye(32, dtype=torch.float32) * 4.0

    for algo in ("rtn", "gptq", "ldlq"):
        cfg = config.parse(
            {
                "algorithm": algo,
                "scale": "amax",
                "rules": [{"match": [""], "policy": "int8_tensorwise", "options": {"convrot": False}}],
            }
        )
        qtype = get_type("int8_tensorwise")
        ctx = cfg.context(cfg.rules[0])
        qt = _quantize(
            w.clone(),
            qtype,
            ctx,
            "blocks.0.proj",
            {"blocks.0.proj": H} if algo != "rtn" else None,
            cfg,
            torch.device("cpu"),
            quiet=True,
            H_preloaded=H if algo != "rtn" else None,
        )
        deq = qt.dequantize()
        assert torch.isfinite(deq).all(), f"{algo} produced non-finite values on zero row"
        assert float(deq[3].abs().max()) == 0.0


@pytest.mark.parametrize("policy", ["float8_e4m3fn", "float8_e5m2"])
def test_fp8_zero_tensor_no_nan(policy):
    w = torch.zeros(4, 16, dtype=torch.bfloat16)
    H = torch.eye(16, dtype=torch.float32)
    for algo in ("rtn", "gptq"):
        cfg = config.parse(
            {
                "algorithm": algo,
                "scale": "amax",
                "rules": [{"match": [""], "policy": policy}],
            }
        )
        qtype = get_type(policy)
        ctx = cfg.context(cfg.rules[0])
        qt = _quantize(
            w.clone(),
            qtype,
            ctx,
            "blocks.0.proj",
            {"blocks.0.proj": H} if algo != "rtn" else None,
            cfg,
            torch.device("cpu"),
            quiet=True,
            H_preloaded=H if algo != "rtn" else None,
        )
        deq = qt.dequantize()
        assert torch.isfinite(deq).all()
        assert float(deq.abs().max()) == 0.0


def test_nvfp4_sweep_pytorch_subnormal_underflow_no_nan():
    w = torch.full((4, 32), 1e-35, dtype=torch.float32)
    s_glob = torch.tensor(1e-37, dtype=torch.float32)  # s_glob * cands[0] underflows to 0.0
    h_blocks = torch.eye(16, dtype=torch.float32).unsqueeze(0).expand(2, 16, 16).contiguous()
    col_w = torch.ones(16, dtype=torch.float32)

    out_mse = _nvfp4_sweep_mse_pytorch(w, s_glob, 16)
    out_hess = _nvfp4_sweep_hessian_pytorch(w, s_glob, h_blocks, 16)
    out_diag = _nvfp4_sweep_diag_pytorch(w[:, :16], s_glob, col_w)

    assert torch.isfinite(out_mse.float()).all()
    assert torch.isfinite(out_hess.float()).all()
    assert torch.isfinite(out_diag.float()).all()


# ---------------------------------------------------------------------------
# 2. GPTAQ + refit_channel objective alignment & advisory
# ---------------------------------------------------------------------------
def test_gptaq_asymmetric_refit_channel_improves_gptaq_objective():
    torch.manual_seed(42)
    n, k = 8, 32
    x_fp = torch.randn(64, k)
    x_q = x_fp * 0.8 + 0.1 * torch.randn(64, k)  # systematic 0.8x gain drift
    H = x_q.T @ x_q
    dXXT = (x_fp - x_q).T @ x_q
    w = torch.randn(n, k)
    wq = w + 0.02 * torch.randn(n, k)

    wq_sym, _ = compute_channel_refit(w, wq, H, mode="ls", dXXT=None)
    wq_asym, mul_asym = compute_channel_refit(w, wq, H, mode="ls", dXXT=dXXT)

    obj_orig = gptaq_objective(w, wq, H, dXXT)
    obj_sym = gptaq_objective(w, wq_sym, H, dXXT)
    obj_asym = gptaq_objective(w, wq_asym, H, dXXT)

    assert obj_asym < obj_orig
    assert obj_asym < obj_sym
    # Expect scale multiplier > 1.0 to compensate for x_q = 0.8 * x_fp.
    assert float(mul_asym.mean()) > 1.1


def test_catalog_advisory_gptaq_refit_energy_fallback():
    raw = {
        "algorithm": "gptaq",
        "rules": [{"match": ["blocks."], "policy": "int8_tensorwise"}],
    }
    adv = catalog.analyze_config_fallbacks(raw, {"refit_channel": "energy"})
    codes = [a["code"] for a in adv]
    assert "gptaq_refit_mode" in codes


# ---------------------------------------------------------------------------
# 3. AWQCollector exact token-weighted mean(|X|) across variable M
# ---------------------------------------------------------------------------
def test_awq_collector_token_weighted_mean_and_alias():
    class DualLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(8, 4, bias=False)
            self.k = nn.Linear(8, 4, bias=False)

        def forward(self, x):
            return self.q(x) + self.k(x)

    m = DualLinear()
    patcher = SimpleNamespace(model=m)
    col = AWQCollector({"q": (4, 8), "k": (4, 8)}, dedup=True)
    col.attach(patcher)
    with torch.no_grad():
        # 2 tokens of 1.0, then 8 tokens of 6.0 -> true token-weighted mean = (2 + 48)/10 = 5.0
        # (unweighted call mean would wrongly give (1 + 6)/2 = 3.5).
        m(torch.full((2, 8), 1.0))
        m(torch.full((8, 8), 6.0))
    stats = col.finish()
    assert torch.allclose(stats["q"].act_scale, torch.full((8,), 5.0), atol=1e-5)
    assert torch.allclose(stats["k"].act_scale, torch.full((8,), 5.0), atol=1e-5)
    assert float(stats["q"].act_amax_ch.max()) == pytest.approx(6.0)


# ---------------------------------------------------------------------------
# 4. GPTAQ dropped dXXT warning and clean fallback
# ---------------------------------------------------------------------------
def test_hessian_collector_dxxt_drop_falls_back_to_gptq(capsys):
    class SingleLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(8, 4, bias=False)

        def forward(self, x):
            return self.lin(x)

    mod = SingleLinear()
    ref_x = torch.randn(4, 8)
    col = HessianCollector({"lin": (4, 8)}, native={"lin": [ref_x]}, device="cpu", dedup=False)
    col.attach(SimpleNamespace(model=mod))
    with torch.no_grad():
        mod(torch.randn(4, 8))  # matches native[0]
        mod(torch.randn(4, 8))  # missing native[1] -> dropped
    delta = col.take_delta()
    col.finish()
    assert "lin" not in delta
    err = capsys.readouterr().err
    assert "GPTAQ dXXT dropped" in err


# ---------------------------------------------------------------------------
# 5. cumulative.merge shared storage protection & Overlay.__len__
# ---------------------------------------------------------------------------
def test_cumulative_merge_does_not_corrupt_unmodified_alias():
    shared_vec = torch.ones(6, dtype=torch.float32)  # k=3 lower triangle
    pt = hessian.PackedTriangle(data=shared_vec, scale=None, k=3)
    base = {"a": pt, "b": pt}
    new = {"a": hessian.PackedTriangle(data=torch.full((6,), 5.0), scale=None, k=3)}

    merged = cumulative.merge(base, new)
    assert torch.allclose(merged["a"].data, torch.full((6,), 6.0))
    assert torch.allclose(merged["b"].data, torch.ones(6))


def test_overlay_len_counts_union():
    class _FakeBundle:
        def __init__(self, layers):
            self._layers = set(layers)

        def __len__(self):
            return len(self._layers)

    ov = hessian.Overlay(_FakeBundle(["a", "b"]), _FakeBundle(["b", "c"]))
    assert len(ov) == 3


# ---------------------------------------------------------------------------
# 6. layer_runner state_cache key & gptaq + scale: mse
# ---------------------------------------------------------------------------
def test_layer_runner_state_cache_mixed_amax_and_mse_gptaq():
    torch.manual_seed(7)
    w_q = torch.randn(8, 32)
    w_k = torch.randn(8, 32)
    x = torch.randn(64, 32)
    H = x.T @ x + 0.1 * torch.eye(32)
    dXXT = 0.05 * torch.randn(32, 32)
    cfg = config.parse(
        {
            "algorithm": "gptaq",
            "calibration": {"mode": "sequential", "ptq": {"actorder": False}},
            "rules": [
                {"match": ["q_proj"], "policy": "int8_tensorwise", "scale": "amax", "options": {"convrot": False}},
                {"match": ["k_proj"], "policy": "int8_tensorwise", "scale": "mse", "options": {"convrot": False}},
            ],
        }
    )
    qtype = get_type("int8_tensorwise")
    state_cache: dict = {}
    _quantize(
        w_q.clone(),
        qtype,
        cfg.context(cfg.rules[0]),
        "blocks.0.q_proj",
        {"blocks.0.q_proj": H},
        cfg,
        torch.device("cpu"),
        quiet=True,
        extra={"dXXT": dXXT},
        H_preloaded=H,
        state_cache=state_cache,
        canon_key="blocks.0.q_proj",
        cache_state=True,
    )
    qt_cached = _quantize(
        w_k.clone(),
        qtype,
        cfg.context(cfg.rules[1]),
        "blocks.0.k_proj",
        {"blocks.0.k_proj": H},
        cfg,
        torch.device("cpu"),
        quiet=True,
        extra={"dXXT": dXXT},
        H_preloaded=H,
        state_cache=state_cache,
        canon_key="blocks.0.q_proj",
        cache_state=False,
    )
    qt_fresh = _quantize(
        w_k.clone(),
        qtype,
        cfg.context(cfg.rules[1]),
        "blocks.0.k_proj",
        {"blocks.0.k_proj": H},
        cfg,
        torch.device("cpu"),
        quiet=True,
        extra={"dXXT": dXXT},
        H_preloaded=H,
        state_cache=None,
    )
    assert torch.allclose(qt_cached.dequantize(), qt_fresh.dequantize(), atol=1e-5)


# ---------------------------------------------------------------------------
# 7. Sequential topological group ordering
# ---------------------------------------------------------------------------
def test_sequential_topo_order_probe_reorders_multi_family():
    assert not sequential._needs_topo_order(["blocks.0000", "blocks.0001"])
    assert sequential._needs_topo_order(["net.blocks.0000", "net.llm_adapter.blocks.0000"])
    assert sequential._needs_topo_order(["blocks.0000", "~img_in"])

    class MultiFamilyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.img_in = nn.Linear(8, 8, bias=False)
            self.llm_adapter = nn.Module()
            self.llm_adapter.blocks = nn.ModuleList([nn.Linear(8, 8, bias=False)])
            self.blocks = nn.ModuleList([nn.Linear(8, 8, bias=False)])

        def forward(self, x):
            x = self.img_in(x)
            x = self.llm_adapter.blocks[0](x)
            return self.blocks[0](x)

    net = MultiFamilyNet()
    groups = {
        "blocks.0000": [("blocks.0", "blocks.0.weight", None, None, (8, 8))],
        "llm_adapter.blocks.0000": [
            ("llm_adapter.blocks.0", "llm_adapter.blocks.0.weight", None, None, (8, 8))
        ],
        "~img_in": [("img_in", "img_in.weight", None, None, (8, 8))],
    }
    alpha_order = sorted(groups)
    assert alpha_order == ["blocks.0000", "llm_adapter.blocks.0000", "~img_in"]

    with mock.patch("ditquant.ptq.inputs.sample", side_effect=lambda m, *a, **kw: m.model(torch.randn(2, 8))):
        topo = sequential._probe_group_order(
            alpha_order,
            groups,
            SimpleNamespace(model=net),
            None,
            None,
            torch.zeros(1),
            {"seed": 0, "sampler": "euler", "scheduler": "simple"},
        )
    assert topo == ["~img_in", "llm_adapter.blocks.0000", "blocks.0000"]


# ---------------------------------------------------------------------------
# 8. Calibration fp32 dtype reuse guard & host RAM estimation
# ---------------------------------------------------------------------------
def test_calibration_estimate_bytes_and_dtype_guard(tmp_path, monkeypatch):
    shapes = {"a": (16, 64), "b": (32, 128)}
    assert calibration._estimate_bytes(shapes, dtype="fp32") == 2 * calibration._estimate_bytes(
        shapes, dtype="fp16"
    )
    assert not calibration._bundle_dtype_ok({"dtype": "fp16"}, "fp32")
    assert calibration._bundle_dtype_ok({"dtype": "fp32"}, "fp32")
    assert calibration._bundle_dtype_ok({"dtype": "fp32"}, "fp16")
    assert calibration._bundle_dtype_ok({"dtype": "fp16"}, "fp16")

    # Regression: a smaller fp32 run must NOT overwrite a larger fp16 cumulative master.
    from safetensors.torch import save_file

    src = tmp_path / "toy.safetensors"
    save_file({"blocks.0.proj.weight": torch.randn(16, 32, dtype=torch.bfloat16)}, str(src))
    p_all = tmp_path / "p4.txt"
    p_all.write_text("p1\np2\np3\np4\n", encoding="utf-8")
    hdir = tmp_path / "hess"
    hdir.mkdir()

    cfg4 = config.parse(
        {
            "algorithm": "ldlq",
            "rules": [{"match": ["blocks."], "policy": "int8_tensorwise"}],
            "calibration": {
                "mode": "global",
                "prompts": str(p_all),
                "max_prompts": 4,
                "global": {"hessian_dir": str(hdir), "hessian_dtype": "fp16"},
            },
        }
    )
    ident4 = calibration.bundle_identity(cfg4, str(src))
    cum_path = cumulative.cumulative_path(hdir, ident4)
    cum_meta = {
        **{k: v for k, v in ident4.items() if k != "shapes"},
        "dtype": "fp16",
        "layers": ["blocks.0.proj"],
        "n_prompts": 4,
    }
    hessian.save_bundle(
        cum_path,
        {"blocks.0.proj": torch.eye(32)},
        meta=cum_meta,
        dtype="fp16",
    )
    orig_cum_bytes = cum_path.read_bytes()

    # Now request only 2 prompts (not a superset -> gap is None) in fp32.
    cfg2 = config.parse(
        {
            "algorithm": "ldlq",
            "rules": [{"match": ["blocks."], "policy": "int8_tensorwise"}],
            "calibration": {
                "mode": "global",
                "prompts": str(p_all),
                "max_prompts": 2,
                "global": {"hessian_dir": str(hdir), "hessian_dtype": "fp32"},
            },
        }
    )
    ident2 = calibration.bundle_identity(cfg2, str(src))
    exact_path = calibration.bundle_path(hdir, ident2)

    def _fake_collect(cfg_arg, src_arg, shapes_arg, ident_arg, **kw):
        h_out = {
            k: hessian.PackedTriangle(data=hessian.pack(torch.eye(s[-1])), scale=None, k=s[-1])
            for k, s in shapes_arg.items()
        }
        m_out = {
            **{k: v for k, v in ident_arg.items() if k != "shapes"},
            "dtype": "fp32",
            "layers": sorted(shapes_arg),
            "n_prompts": len(kw.get("prompts") or []),
            "nonlinear": [],
            "unseen": [],
        }
        return h_out, m_out

    monkeypatch.setattr(calibration, "_collect", _fake_collect)
    out_path = calibration.prepare_bundle(cfg2, str(src), ident2, hdir, quiet=True)
    assert out_path == exact_path
    assert cum_path.read_bytes() == orig_cum_bytes
    assert hessian.read_manifest(out_path).get("dtype") == "fp32"


# ---------------------------------------------------------------------------
# 9. StreamingSafetensorsWriter preserves first error
# ---------------------------------------------------------------------------
def test_streaming_writer_preserves_first_async_error(tmp_path):
    dst = tmp_path / "out.safetensors"
    calls = 0

    def _boom(_f, _ptr, _n):
        nonlocal calls
        calls += 1
        raise OSError(28, "No space left on device") if calls == 1 else RuntimeError("secondary")

    with mock.patch("ditquant.streaming._write_exact", side_effect=_boom):
        with pytest.raises(OSError, match="No space left on device"):
            with StreamingSafetensorsWriter(dst, async_write=True) as w:
                w.write_tensor("t1", torch.ones(4, 4))
                w.write_tensor("t2", torch.ones(4, 4))
                w.finalize()
    assert calls == 1


# ---------------------------------------------------------------------------
# 10. WebUI 0 == False, JSON NaN, single_policy, metrics & compare edge cases
# ---------------------------------------------------------------------------
def test_webui_zero_value_flags_preserved(tmp_path):
    argv = build_flag_args({"fail_under": 0, "calib_steps": 0, "per_block": 0, "mode": "sequential"})
    assert "--fail-under" in argv and "sqnr=0" in argv
    assert "--calib-steps" in argv and "0" in argv
    assert "--per-block" in argv

    cfg = BridgeConfig(
        repo_root=Path(__file__).resolve().parent.parent,
        comfyui=tmp_path,
        models_dir=tmp_path,
        results_dir=tmp_path,
    )
    m1 = tmp_path / "ref.safetensors"
    m2 = tmp_path / "q.safetensors"
    m1.write_bytes(b"")
    m2.write_bytes(b"")
    c_argv, _out, err = build_compare_argv(
        cfg,
        {
            "models": ["ref.safetensors", "q.safetensors"],
            "input": "dit-natural-64.json",
            "seed": 0,
            "cfg": 0,
        },
    )
    assert err is None and c_argv is not None
    assert "--seed" in c_argv and c_argv[c_argv.index("--seed") + 1] == "0"
    assert "--cfg" in c_argv and c_argv[c_argv.index("--cfg") + 1] == "0"


def test_webui_json_sanitizes_nan_and_inf():
    clean = Handler._sanitize_json({"x": float("nan"), "y": float("inf"), "z": [1.0, float("-inf")]})
    assert clean == {"x": None, "y": None, "z": [1.0, None]}
    encoded = json.dumps(clean, allow_nan=False)
    assert json.loads(encoded) == clean


def test_single_policy_validates_scale_and_algorithm():
    with pytest.raises(config.ConfigError, match="scale"):
        config.single_policy("int8_tensorwise", scale="bogus")
    with pytest.raises(config.ConfigError, match="algorithm"):
        config.single_policy("int8_tensorwise", algorithm="bogus")


def test_metrics_and_compare_edge_cases():
    m_empty = metrics.compare(torch.empty(0), torch.empty(0), 8.0)
    assert m_empty.mse == 0.0 and math.isinf(m_empty.sqnr)

    s = metrics.summary(
        [
            ("a", metrics.Metrics(0.0, 0.0, float("inf"), 1.0, 0.0, 0.0, 8.0)),
            ("b", metrics.Metrics(0.01, 0.1, 30.0, 0.99, 0.1, 0.05, 8.0)),
        ]
    )
    assert "mean_sqnr=30.00dB" in s

    lm = latent_metrics(torch.zeros(8), torch.ones(8))
    assert lm["snr_db"] == -math.inf

    # aggregate_latents + compute_pairwise + strict JSON must stay finite when ±inf appears.
    rows = [
        {
            "model": "m1",
            "sample": "s0",
            "step": 4,
            "snr_db": math.inf,
            "cos": 1.0,
            "var_ratio": 1.0,
            "rel_rmse": 0.0,
            "mse": 0.0,
            "mae": 0.0,
            "max": 0.0,
            "outlier_pct": 0.0,
        },
        {
            "model": "m1",
            "sample": "s1",
            "step": 4,
            "snr_db": 20.0,
            "cos": 0.99,
            "var_ratio": 1.0,
            "rel_rmse": 0.1,
            "mse": 0.01,
            "mae": 0.05,
            "max": 0.1,
            "outlier_pct": 0.0,
        },
        {
            "model": "m2",
            "sample": "s0",
            "step": 4,
            "snr_db": math.inf,
            "cos": 1.0,
            "var_ratio": 1.0,
            "rel_rmse": 0.0,
            "mse": 0.0,
            "mae": 0.0,
            "max": 0.0,
            "outlier_pct": 0.0,
        },
        {
            "model": "m2",
            "sample": "s1",
            "step": 4,
            "snr_db": 22.0,
            "cos": 0.995,
            "var_ratio": 1.0,
            "rel_rmse": 0.08,
            "mse": 0.006,
            "mae": 0.04,
            "max": 0.08,
            "outlier_pct": 0.0,
        },
    ]
    agg = aggregate_latents(rows, ["orig", "m1", "m2"])
    assert agg[0]["snr_db"] == pytest.approx(20.0)
    assert agg[1]["snr_db"] == pytest.approx(22.0)
    pw = compute_pairwise(rows, [], ["orig", "m1", "m2"])
    assert pw[0]["metrics"]["snr_db"]["mean_delta"] == pytest.approx(2.0)
    assert pw[0]["metrics"]["snr_db"]["wins"] == 1
    assert pw[0]["metrics"]["snr_db"]["n"] == 2
    sanitized = compare_sanitize_json({"x": math.inf, "y": -math.inf, "z": float("nan"), "ok": 1.5})
    assert json.loads(json.dumps(sanitized, allow_nan=False)) == {
        "x": None,
        "y": None,
        "z": None,
        "ok": 1.5,
    }
    px_agg = aggregate_pixels(
        [
            {"model": "m1", "px_psnr": math.inf, "px_lpips": 0.0},
            {"model": "m1", "px_psnr": 25.0, "px_lpips": 0.1},
        ],
        ["orig", "m1"],
        ["px_psnr", "px_lpips"],
    )
    assert px_agg[0]["px_psnr"] == pytest.approx(25.0)
    assert px_agg[0]["px_lpips"] == pytest.approx(0.05)


def test_convrot_w4a4_mse_zero_row_and_w4a8_zero_channel_no_nan():
    torch.manual_seed(0)
    w = torch.randn(8, 256, dtype=torch.float32)
    w[2].zero_()
    qtype = get_type("convrot_w4a4")
    cfg = config.parse(
        {"algorithm": "rtn", "scale": "mse", "rules": [{"match": [""], "policy": "convrot_w4a4"}]}
    )
    ctx = cfg.context(cfg.rules[0])
    s = qtype.make_scale(w, ctx)
    assert torch.isfinite(s).all()
    assert float(s[2]) == pytest.approx(1e-10)
    assert torch.isfinite(qtype.quantize_block(w[:, 0], torch.zeros(8))).all()

    w4a8 = get_type("asym_w4a8_int8")
    grid = {
        "group_size": 16,
        "s_channel": torch.tensor([1.0, 0.0, 2.0, 1.0]),
        "s_rel": torch.ones(4, 1),
        "codebook": torch.linspace(-1.0, 1.0, 16),
    }
    qb = w4a8.quantize_block(torch.randn(4), grid, col=0)
    assert torch.isfinite(qb).all() and float(qb[1]) == 0.0


@pytest.mark.gpu
def test_gpu_triton_zero_row_and_awq_token_weighted():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda")
    torch.manual_seed(0)
    w = torch.randn(16, 64, device=dev, dtype=torch.float32)
    w[5].zero_()
    H = torch.eye(64, device=dev, dtype=torch.float32) * 4.0

    for algo in ("gptq", "ldlq"):
        cfg = config.parse(
            {
                "algorithm": algo,
                "scale": "amax",
                "rules": [{"match": [""], "policy": "int8_tensorwise", "options": {"convrot": False}}],
            }
        )
        qtype = get_type("int8_tensorwise")
        qt = _quantize(
            w.clone(),
            qtype,
            cfg.context(cfg.rules[0]),
            "blocks.0.proj",
            {"blocks.0.proj": H},
            cfg,
            dev,
            quiet=True,
            H_preloaded=H,
        )
        deq = qt.dequantize()
        assert torch.isfinite(deq).all()
        assert float(deq[5].abs().max()) == 0.0

    # GPU Triton AWQCollector token-weighted mean across variable M
    class _Single(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(64, 16, bias=False, device=dev)

        def forward(self, x):
            return self.lin(x)

    mod = _Single()
    col = AWQCollector({"lin": (16, 64)}, dedup=False)
    col.attach(SimpleNamespace(model=mod))
    with torch.no_grad():
        mod(torch.full((10, 64), 2.0, device=dev))
        mod(torch.full((30, 64), 6.0, device=dev))
    stats = col.finish()
    # (10*2 + 30*6) / 40 = 200 / 40 = 5.0
    assert torch.allclose(stats["lin"].act_scale, torch.full((64,), 5.0), atol=1e-4)


# ---------------------------------------------------------------------------
# 11. Calibration validation, --fail-under/--metrics off, Ctrl-C 130, pixel fallback
# ---------------------------------------------------------------------------
def test_calibration_validates_max_ram_gb_prompts_and_hessian_dir(tmp_path):
    base = {"rules": [{"match": [""], "policy": "int8_tensorwise"}]}
    for bad_ram in (0, -4, "8", True, float("nan"), float("inf")):
        with pytest.raises(config.ConfigError, match="max_ram_gb"):
            config.parse({**base, "calibration": {"max_ram_gb": bad_ram}})
    for bad_prompts in (123, ["a.txt"], "", "   ", True):
        with pytest.raises(config.ConfigError, match="calibration.prompts"):
            config.parse({**base, "calibration": {"prompts": bad_prompts}})
    for bad_hdir in (123, ["dir"], "", "   ", False):
        with pytest.raises(config.ConfigError, match="hessian_dir"):
            config.parse({**base, "calibration": {"global": {"hessian_dir": bad_hdir}}})

    # Non-string prompts in YAML file must raise ConfigError (not TypeError in Path())
    bad_yaml = tmp_path / "bad_prompts.yaml"
    bad_yaml.write_text("rules:\n  - match: ['']\n    policy: int8_tensorwise\ncalibration:\n  prompts: 42\n", encoding="utf-8")
    with pytest.raises(config.ConfigError, match="calibration.prompts"):
        config.load(bad_yaml)


def test_cli_rejects_fail_under_with_metrics_off(tmp_path):
    from ditquant import cli as climod

    cfg_p = tmp_path / "c.yaml"
    cfg_p.write_text("rules:\n  - match: ['']\n    policy: int8_tensorwise\n", encoding="utf-8")
    assert climod.main([str(cfg_p), "--validate-only", "--metrics", "off", "--fail-under", "sqnr=30"]) == 2
    assert climod.main([str(cfg_p), "--validate-only", "--prompts", ""]) == 2
    assert climod.main([str(cfg_p), "--validate-only", "--hessian-dir", ""]) == 2


def test_main_dispatcher_returns_130_on_keyboard_interrupt(monkeypatch):
    import ditquant.__main__ as mainmod

    class _FakeMod:
        @staticmethod
        def main(_argv):
            raise KeyboardInterrupt

    monkeypatch.setattr(mainmod.importlib, "import_module", lambda _name: _FakeMod)
    assert mainmod.main(["inspect-models"]) == 130


def test_pixel_metric_engine_falls_back_to_pure_torch_without_torchmetrics(monkeypatch, capsys):
    from tools import _pixel_metrics as pm

    orig_init = pm.PixelMetricEngine.__init__

    def _no_torchmetrics(self, keys, device):
        if any(k in pm.PERCEPTUAL_METRICS or k in pm.TORCHMETRICS_METRICS for k in keys):
            raise ModuleNotFoundError("No module named 'torchmetrics'", name="torchmetrics")
        return orig_init(self, keys, device)

    monkeypatch.setattr(pm.PixelMetricEngine, "__init__", _no_torchmetrics)
    keys, eng = pm.build_engine_with_fallback(pm.ALL_PIXEL_METRICS, "cpu")
    assert keys == ["px_psnr", "px_cos"]
    err = capsys.readouterr().err
    assert err.count("note:") == 1
    assert "torchmetrics" in err
    a = torch.rand(1, 3, 64, 64)
    b = (a + 0.05).clamp(0, 1)
    scores = eng.score(a, b)
    assert "px_psnr" in scores and "px_cos" in scores and scores["px_psnr"] > 10.0


# ---------------------------------------------------------------------------
# 10. Static-audit regressions (multi-bucket hashes, FP8 Triton guard,
#     sequential requantize, FP16 load, padded orig_shape/dtype, fast SHA est)
# ---------------------------------------------------------------------------
def test_multibucket_prompt_hashes_bind_bucket_and_preserve_single_res():
    from ditquant.safetensors_meta import (
        missing_prompt_indices,
        prompt_hash16,
        prompt_hashes_for_buckets,
    )

    prompts = ["cat", "dog", "bird", "fish"]
    # Single bucket stays identical to legacy prompt_hash16
    assert prompt_hashes_for_buckets(prompts, [(1024, 1024)]) == [prompt_hash16(p) for p in prompts]

    # Multi-bucket: prefix extension matches, but inserting/reordering shifts buckets -> no stale hit
    buckets = [(1024, 1024), (1536, 1536)]
    h2 = prompt_hashes_for_buckets(prompts[:2], buckets)
    h4 = prompt_hashes_for_buckets(prompts, buckets)
    assert missing_prompt_indices(h2, h4) == [2, 3]

    reordered = ["inserted", "cat", "dog"]
    h_reord = prompt_hashes_for_buckets(reordered, buckets)
    assert missing_prompt_indices(h2, h_reord) is None


def test_multibucket_identity_prepare_verify_and_input_amax_roundtrip(tmp_path, monkeypatch):
    """Multi-bucket bundle_identity -> prepare_bundle -> verify_bundle -> cache hit & input_amax must agree."""
    from safetensors.torch import save_file

    src = tmp_path / "toy_multi.safetensors"
    save_file({"blocks.0.proj.weight": torch.randn(16, 32, dtype=torch.bfloat16)}, str(src))
    p_file = tmp_path / "prompts.txt"
    p_file.write_text("cat\ndog\nbird\nfish\n", encoding="utf-8")
    hdir = tmp_path / "hess"
    hdir.mkdir()

    cfg = config.parse(
        {
            "algorithm": "ldlq",
            "rules": [{"match": ["blocks."], "policy": "int8_tensorwise"}],
            "calibration": {
                "mode": "global",
                "prompts": str(p_file),
                "resolution": [1024, 1536],
                "aspect_ratios": ["1:1", "2:3"],
                "global": {"hessian_dir": str(hdir), "hessian_dtype": "fp32"},
            },
        }
    )
    ident = calibration.bundle_identity(cfg, str(src))
    calls = []

    def _fake_collect(collect_cfg, _src, shapes, identity, **kw):
        calls.append(list(kw.get("prompts") or ()))
        H = {k: torch.eye(sh[1], dtype=torch.float32) for k, sh in shapes.items()}
        meta = calibration._manifest(
            collect_cfg,
            identity,
            H,
            [],
            len(kw.get("prompts") or ()),
            input_amax={"blocks.0.proj": 4.25},
        )
        return H, meta

    monkeypatch.setattr(calibration, "_collect", _fake_collect)

    # 1. Cold build writes multi-bucket cumulative bundle; verify_bundle must pass cleanly
    bundle_p = calibration.prepare_bundle(cfg, str(src), ident, hdir, quiet=True)
    assert bundle_p.name.endswith("-cum.safetensors")
    assert len(calls) == 1
    meta = hessian.read_manifest(bundle_p)
    calibration.verify_bundle(meta, ident, quiet=True)

    # 2. Warm reuse hits cache without re-collecting and passes verify_bundle
    bundle_p2 = calibration.prepare_bundle(cfg, str(src), ident, hdir, quiet=True)
    assert bundle_p2 == bundle_p
    assert len(calls) == 1

    # 3. lookup_cached_input_amax also hits the multi-bucket cumulative bundle
    amax_map, unseen, sources, _ = calibration.lookup_cached_input_amax(
        cfg, str(src), hdir, {"blocks.0.proj": (16, 32)}
    )
    assert amax_map == {"blocks.0.proj": pytest.approx(4.25)}
    assert unseen == set()
    assert bundle_p.name in sources


def test_triton_fp8_arch_guard_rejects_ampere_and_rdna3(monkeypatch):
    from ditquant.ptq import kernels
    from ditquant.ptq.kernels import ptq_block

    monkeypatch.setattr(kernels, "triton_available", lambda dev=None: True)
    # Ampere SM 8.6 -> no native FP8
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 6))
    assert not kernels.triton_fp8_supported("cuda")
    qt_fp8 = SimpleNamespace(name="float8_e4m3fn")
    assert ptq_block.prepare_triton_format(qt_fp8, torch.ones(1), 16, torch.device("cuda")) is None

    # Ada SM 8.9 -> supported
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 9))
    assert kernels.triton_fp8_supported("cuda")

    # ROCm RDNA3 gfx1100 vs RDNA4 gfx1201
    monkeypatch.setattr(torch.version, "hip", "6.3.0", raising=False)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda dev=None: SimpleNamespace(gcnArchName="gfx1100", major=11)
    )
    assert not kernels.triton_fp8_supported("cuda")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda dev=None: SimpleNamespace(gcnArchName="gfx1201", major=12)
    )
    assert kernels.triton_fp8_supported("cuda")


def test_sequential_drop_nonlinear_dequantizes_requantized_source(tmp_path):
    from ditquant.checkpoint import Writer
    from ditquant.quant_type import QuantContext, get as get_type
    from ditquant.source import Source

    torch.manual_seed(0)
    w_orig = torch.randn(16, 16, dtype=torch.bfloat16)
    qt_type = get_type("int8_tensorwise")
    qt = qt_type.quantize(w_orig, QuantContext(options={"convrot": False}), orig_dtype=torch.bfloat16)

    src_p = tmp_path / "qsrc.safetensors"
    with Writer("comfy_quant") as wr:
        wr.add_quantized("blocks.0.emb", qt, qt_type)
        wr.save(src_p)

    class _FakeModel:
        def __init__(self):
            self.model = nn.Module()
            self.model.blocks = nn.ModuleList([nn.Module()])
            self.model.blocks[0].emb = nn.Embedding(16, 16)

    cfg = config.parse({"rules": [{"match": ["blocks."], "policy": "int8_tensorwise"}]})
    out_wr = Writer("comfy_quant")
    with Source(src_p) as s:
        groups = {"blocks.0000": [("blocks.0.emb", "blocks.0.emb.weight", qt_type, QuantContext(), (16, 16))]}
        rem = sequential._drop_nonlinear(groups, _FakeModel(), s, out_wr, cfg, quiet=True)
    assert rem == {}
    saved = out_wr.tensors["blocks.0.emb.weight"]
    assert saved.dtype == torch.bfloat16
    assert torch.allclose(saved.float(), w_orig.float(), atol=0.05)


def test_load_diffusion_model_preserves_fp16_checkpoint(tmp_path, monkeypatch):
    import sys
    import types
    from safetensors.torch import save_file
    from ditquant.ptq import comfy_env

    fp16_p = tmp_path / "m_fp16.safetensors"
    save_file({"blocks.0.w.weight": torch.zeros(16, 16, dtype=torch.float16)}, str(fp16_p))

    calls = []
    fake_sd = types.SimpleNamespace(
        load_diffusion_model=lambda path, model_options=None: calls.append((path, model_options))
    )
    monkeypatch.setitem(sys.modules, "comfy", types.SimpleNamespace(sd=fake_sd))
    monkeypatch.setitem(sys.modules, "comfy.sd", fake_sd)

    env = comfy_env.ComfyEnv.__new__(comfy_env.ComfyEnv)
    env.resolve = lambda kind, p: Path(p)
    env.load_diffusion_model(fp16_p, dtype="auto")
    assert calls[-1][1] == {"dtype": torch.float16}


def test_padded_nvfp4_and_mxfp8_preserve_orig_shape_and_orig_dtype(tmp_path):
    from ditquant.checkpoint import Writer
    from ditquant.quant_type import QuantContext, get as get_type
    from ditquant.source import Source
    from tools import inspect_models as im

    torch.manual_seed(1)
    # Non-multiple of 16 (rows and cols) for NVFP4, non-multiple of 32 (rows) for MXFP8, FP32 source
    w_nv = torch.randn(20, 24, dtype=torch.float32)
    w_mx = torch.randn(20, 32, dtype=torch.float16)

    nv = get_type("nvfp4")
    mx = get_type("mxfp8")
    qt_nv = nv.quantize(w_nv, QuantContext(scale="amax", options={"scale_sweep": False}), orig_dtype=torch.float32)
    qt_mx = mx.quantize(w_mx, QuantContext(scale="amax"), orig_dtype=torch.float16)

    ckpt_p = tmp_path / "padded.safetensors"
    with Writer("comfy_quant") as wr:
        wr.add_quantized("blocks.0.nv", qt_nv, nv, conf_extra={"ditquant": {"input_scale": 1.0}})
        wr.add_quantized("blocks.0.mx", qt_mx, mx)
        wr.save(ckpt_p)

    with Source(ckpt_p) as s:
        assert s.conf["blocks.0.nv"]["ditquant"]["input_scale"] == 1.0
        assert s.conf["blocks.0.nv"]["ditquant"]["orig_shape"] == [20, 24]
        assert s.conf["blocks.0.nv"]["ditquant"]["orig_dtype"] == "fp32"
        deq_nv = s.dequantize("blocks.0.nv")
        assert tuple(deq_nv.shape) == (20, 24)
        assert deq_nv.dtype == torch.float32

        deq_mx = s.dequantize("blocks.0.mx")
        assert tuple(deq_mx.shape) == (20, 32)
        assert deq_mx.dtype == torch.float16

    # inspect-models must report unpadded logical_shape (no false shape_mismatch vs ref)
    assert im._logical_shape([32, 16], "nvfp4", "U8", {"ditquant": {"orig_shape": [20, 24]}}) == [20, 24]


def test_estimate_time_does_not_hash_uncached_file_and_timing_counts_layers_blocks(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from ditquant import memory, policy, provenance, timing

    ckpt = tmp_path / "moss_toy.safetensors"
    save_file(
        {
            "layers.0.proj.qkv.weight": torch.zeros(16, 16, dtype=torch.bfloat16),
            "layers.1.proj.qkv.weight": torch.zeros(16, 16, dtype=torch.bfloat16),
            "layers.2.proj.qkv.weight": torch.zeros(16, 16, dtype=torch.bfloat16),
        },
        str(ckpt),
    )

    hstats = timing.header_shape_stats([ckpt])
    assert hstats["n_blocks"] == 3

    provenance._REGISTERED_SHA.clear()
    monkeypatch.setattr(
        provenance,
        "compute_file_sha16",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("estimate_time must not synchronously hash")),
    )
    cfg = config.parse({"rules": [{"match": ["layers."], "policy": "int8_tensorwise"}]})
    est = memory.estimate_time(cfg, [str(ckpt)], policy.Plan(cfg))
    assert est.mid_s > 0.0
    assert not provenance.has_cached_sha16(ckpt)



