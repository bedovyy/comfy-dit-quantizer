"""Tests for offline Static-Dynamic Channel Balancing (SwiGLU / GeGLU MLPs)."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from ditquant import config as cfgmod
from ditquant import pipeline
from ditquant.ptq.block_diag import DiagHessian, from_dense
from ditquant.ptq.channel_balance import (
    apply_down_weight_scale,
    apply_up_bias_scale,
    apply_up_weight_scale,
    compute_channel_balance_scale,
    detect_gated_mlp_pairs,
    scale_hessian_diag_conj,
)
from ditquant.ptq.hessian import save_bundle
from ditquant.quant_type import QuantContext
from ditquant.quant_type import get as get_qtype
from ditquant.source import Source


def test_detect_gated_mlp_pairs_strict_matching():
    shapes = {
        # Fused SwiGLU (MiniMax H3) -> match second half [512:1024]
        "blocks.0.mlp.fc1": (1024, 256),
        "blocks.0.mlp.fc2": (256, 512),
        # Non-gated GELU MLP -> MUST NOT match (fc1.out == fc2.in, not 2*fc2.in)
        "blocks.1.mlp.fc1": (512, 256),
        "blocks.1.mlp.fc2": (256, 512),
        # Unfused SwiGLU (Flux / Qwen) -> match full up_proj [0:512]
        "blocks.2.mlp.gate_proj": (512, 256),
        "blocks.2.mlp.up_proj": (512, 256),
        "blocks.2.mlp.down_proj": (256, 512),
        # MossYume SiTU (non-linear tanh on ffn_up) -> MUST NOT match
        "blocks.3.ffn_gate": (512, 256),
        "blocks.3.ffn_up": (512, 256),
        "blocks.3.ffn_down": (256, 512),
        # Wan VSR fused gate_up_proj / down -> match second half
        "blocks.4.ffn.gate_up_proj": (1024, 256),
        "blocks.4.ffn.down": (256, 512),
    }
    pairs = detect_gated_mlp_pairs(shapes)
    by_up = {p.up_layer: p for p in pairs}
    assert set(by_up) == {
        "blocks.0.mlp.fc1",
        "blocks.2.mlp.up_proj",
        "blocks.4.ffn.gate_up_proj",
    }
    assert (by_up["blocks.0.mlp.fc1"].up_start, by_up["blocks.0.mlp.fc1"].up_end) == (512, 1024)
    assert by_up["blocks.0.mlp.fc1"].down_layer == "blocks.0.mlp.fc2"
    assert (by_up["blocks.2.mlp.up_proj"].up_start, by_up["blocks.2.mlp.up_proj"].up_end) == (0, 512)
    assert by_up["blocks.2.mlp.up_proj"].down_layer == "blocks.2.mlp.down_proj"
    assert (by_up["blocks.4.ffn.gate_up_proj"].up_start, by_up["blocks.4.ffn.gate_up_proj"].up_end) == (512, 1024)


def test_swiglu_forward_invariance_fused_and_unfused_with_bias():
    torch.manual_seed(0)
    H_dim, F_dim = 128, 256
    x = torch.randn(32, H_dim)
    s = torch.exp(torch.linspace(-1.5, 1.5, F_dim))

    # 1. Fused SwiGLU (fc1 [2F, H], fc2 [H, F])
    w1 = torch.randn(2 * F_dim, H_dim) * 0.1
    b1 = torch.randn(2 * F_dim) * 0.05
    w2 = torch.randn(H_dim, F_dim) * 0.1
    b2 = torch.randn(H_dim) * 0.05

    h = F.linear(x, w1, b1)
    gate, up = h.chunk(2, dim=-1)
    y_ref = F.linear(F.silu(gate) * up, w2, b2)

    w1_cb = apply_up_weight_scale(w1, s, F_dim, 2 * F_dim)
    b1_cb = apply_up_bias_scale(b1, s, F_dim, 2 * F_dim)
    w2_cb = apply_down_weight_scale(w2, s)
    h_cb = F.linear(x, w1_cb, b1_cb)
    gate_cb, up_cb = h_cb.chunk(2, dim=-1)
    y_cb = F.linear(F.silu(gate_cb) * up_cb, w2_cb, b2)

    rel_err = (y_ref - y_cb).norm() / y_ref.norm()
    assert rel_err.item() < 1e-5

    # 2. Unfused SwiGLU (gate_proj, up_proj, down_proj with bias)
    wg = torch.randn(F_dim, H_dim) * 0.1
    wu = torch.randn(F_dim, H_dim) * 0.1
    bu = torch.randn(F_dim) * 0.05
    y_ref2 = F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu, bu), w2, b2)
    wu_cb = apply_up_weight_scale(wu, s, 0, F_dim)
    bu_cb = apply_up_bias_scale(bu, s, 0, F_dim)
    y_cb2 = F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu_cb, bu_cb), w2_cb, b2)
    assert ((y_ref2 - y_cb2).norm() / y_ref2.norm()).item() < 1e-5


def test_fc1_int8_rowwise_code_invariance():
    torch.manual_seed(1)
    H_dim, F_dim = 256, 512
    w1 = (torch.randn(2 * F_dim, H_dim) * 0.05).bfloat16()
    s = torch.exp(torch.linspace(-1.8, 1.8, F_dim))
    qt = get_qtype("int8_tensorwise")
    ctx = QuantContext(scale="amax", algorithm="rtn", options={"per_channel": True, "convrot": True, "convrot_groupsize": 256})

    q_before = qt.quantize(w1.float(), ctx, orig_dtype=torch.bfloat16)
    w1_cb = apply_up_weight_scale(w1.float(), s, F_dim, 2 * F_dim)
    q_after = qt.quantize(w1_cb, ctx, orig_dtype=torch.bfloat16)

    # Gate half is bit-identical; up half preserves int8 codes (up to fp32 .5 tie flips)
    # and scales rowwise weight_scale by exact 1/s with identical relative quantization error.
    assert torch.equal(q_before._qdata[:F_dim], q_after._qdata[:F_dim])
    diff_up = (q_before._qdata[F_dim:].int() - q_after._qdata[F_dim:].int()).abs()
    assert int(diff_up.max().item()) <= 1
    assert float((diff_up > 0).float().mean().item()) < 1e-3
    s_before = q_before._params.scale.reshape(-1)
    s_after = q_after._params.scale.reshape(-1)
    assert torch.allclose(s_before[:F_dim], s_after[:F_dim], rtol=1e-6, atol=1e-7)
    assert torch.allclose(s_after[F_dim:], s_before[F_dim:] / s, rtol=1e-5, atol=1e-7)


def test_hessian_conjugation_exact_dense_block_and_diag():
    torch.manual_seed(2)
    # Use K=300 with B=256 so both full block AND non-empty tail (rem=44) are tested.
    N, K, B = 64, 300, 256
    X = torch.randn(N, K)
    s = torch.exp(torch.linspace(-1.2, 1.2, K))
    inv_s = 1.0 / s
    X_scaled = X * inv_s[None, :]

    H_dense = X.T @ X
    H_dense_ref = X_scaled.T @ X_scaled
    H_dense_cb = scale_hessian_diag_conj(H_dense, inv_s)
    assert torch.allclose(H_dense_cb, H_dense_ref, rtol=1e-4, atol=1e-4)

    H_bd = from_dense(H_dense, B)
    H_bd_ref = from_dense(H_dense_ref, B)
    H_bd_cb = scale_hessian_diag_conj(H_bd, inv_s)
    assert torch.allclose(H_bd_cb.blocks, H_bd_ref.blocks, rtol=1e-4, atol=1e-4)
    assert H_bd_cb.tail is not None and H_bd_ref.tail is not None
    assert torch.allclose(H_bd_cb.tail, H_bd_ref.tail, rtol=1e-4, atol=1e-4)

    H_diag = DiagHessian(H_dense.diagonal().clone())
    H_diag_cb = scale_hessian_diag_conj(H_diag, inv_s)
    assert torch.allclose(H_diag_cb.diagonal(), H_dense_ref.diagonal(), rtol=1e-4, atol=1e-4)


def test_synthetic_swiglu_outlier_reduces_per_tensor_int8_error():
    """A 200x static channel outlier in SwiGLU output must be strongly attenuated."""
    torch.manual_seed(3)
    N, H_dim, F_dim = 256, 256, 512
    # Create activations with strong static channel outliers in 4 channels
    X = torch.randn(N, F_dim)
    X[:, [0, 7, 256, 300]] *= 200.0
    W2 = torch.randn(H_dim, F_dim) * 0.05
    Y_ref = X @ W2.T

    H = X.T @ X
    s = compute_channel_balance_scale(H.diagonal(), W2, alpha=0.5, max_scale=16.0, mode="rms")
    assert s[0].item() > 5.0 and s[256].item() > 5.0

    qt = get_qtype("int8_tensorwise")
    ctx = QuantContext(scale="amax", algorithm="rtn", options={"per_channel": True, "convrot": True, "convrot_groupsize": 256})

    def _sim_w8a8_convrot(x_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
        w_rot = qt.rotate_weight(w_in, ctx)
        q_w = qt.quantize(w_rot, ctx, prepared=True)
        # Simulate dynamic per-tensor INT8 activation quantization in rotated space
        x_rot = qt.rotate_weight(x_in, ctx)
        a_scale = x_rot.abs().amax() / 127.0
        x_rot_q = (x_rot / a_scale).round().clamp(-128, 127) * a_scale
        w_rot_q = qt.rotate_weight(q_w.dequantize().float(), ctx)
        return x_rot_q @ w_rot_q.T

    err_base = ((Y_ref - _sim_w8a8_convrot(X, W2)).norm() / Y_ref.norm()).item()
    err_cb = ((Y_ref - _sim_w8a8_convrot(X / s[None, :], W2 * s[None, :])).norm() / Y_ref.norm()).item()
    assert err_cb < err_base * 0.5


def test_config_validation_channel_balance():
    assert cfgmod.normalize_channel_balance(False) is None
    assert cfgmod.normalize_channel_balance(None) is None
    assert cfgmod.normalize_channel_balance(True) == {"alpha": 0.5, "max_scale": 16.0, "mode": "rms"}
    assert cfgmod.normalize_channel_balance(0.65) == {"alpha": 0.65, "max_scale": 16.0, "mode": "rms"}
    assert cfgmod.normalize_channel_balance({"alpha": 0.6, "max_scale": 8.0, "mode": "amax"}) == {
        "alpha": 0.6,
        "max_scale": 8.0,
        "mode": "amax",
    }
    assert cfgmod.normalize_channel_balance({"enabled": False, "alpha": 0.6}) is None

    with pytest.raises(cfgmod.ConfigError):
        cfgmod.normalize_channel_balance(0.0)
    with pytest.raises(cfgmod.ConfigError):
        cfgmod.normalize_channel_balance(1.5)
    with pytest.raises(cfgmod.ConfigError):
        cfgmod.normalize_channel_balance({"mode": "bad"})

    # Sequential mode rejects channel_balance upfront
    seq_cfg = cfgmod.parse(
        {
            "default": "int8_tensorwise",
            "algorithm": "ldlq",
            "calibration": {"mode": "sequential", "ptq": {"channel_balance": True}},
        }
    )
    with pytest.raises(cfgmod.ConfigError, match="mode: global only"):
        pipeline.validate_plan(seq_cfg)


def test_pipeline_end_to_end_swiglu_channel_balance(tmp_path):
    """Run full global pipeline on a synthetic SwiGLU checkpoint with cached B=256 Hessian."""
    torch.manual_seed(42)
    H_dim, F_dim = 256, 512
    x_in = torch.randn(64, H_dim)
    # Create fc1 whose up-half produces strong static channel outliers
    w1 = torch.randn(2 * F_dim, H_dim) * 0.05
    w1[F_dim + 3] *= 60.0
    w1[F_dim + 260] *= 60.0
    w2 = torch.randn(H_dim, F_dim) * 0.05

    src = tmp_path / "toy_swiglu.safetensors"
    save_file(
        {
            "blocks.0.mlp.fc1.weight": w1.bfloat16(),
            "blocks.0.mlp.fc2.weight": w2.bfloat16(),
        },
        str(src),
    )

    # Exact forward activations & Hessians for fc1 and fc2
    h1 = F.linear(x_in, w1.bfloat16().float())
    gate, up = h1.chunk(2, dim=-1)
    x_fc2 = F.silu(gate) * up
    H_fc1 = x_in.T @ x_in
    H_fc2 = x_fc2.T @ x_fc2

    # Build a valid B=256 corr16 bundle matching the config's bundle identity
    from ditquant.ptq import calibration as calmod

    def _make_cfg(cb_enabled: bool):
        return cfgmod.parse(
            {
                "container": "comfy_quant",
                "default": "int8_tensorwise",
                "scale": "mse",
                "algorithm": "ldlq",
                "calibration": {
                    "mode": "global",
                    "prompts": "prompts/default-64.txt",
                    "max_prompts": 1,
                    "steps": 4,
                    "resolution": 512,
                    "global": {"hessian_dir": str(tmp_path / "hess"), "hessian_block": 256, "hessian_dtype": "corr16"},
                    "ptq": {"actorder": True, "channel_balance": cb_enabled},
                },
            }
        )

    cfg_off = _make_cfg(False)
    cfg_on = _make_cfg(True)
    ident = calmod.bundle_identity(cfg_off, str(src))
    bpath = calmod.bundle_path(tmp_path / "hess", ident)
    h_map = {"blocks.0.mlp.fc1": H_fc1, "blocks.0.mlp.fc2": H_fc2}
    meta = calmod._manifest(cfg_off, ident, h_map, [], 1, unseen=[])
    meta["hessian_block"] = 256
    save_bundle(bpath, h_map, meta, dtype="corr16")

    dst_off = tmp_path / "out_off.safetensors"
    dst_on = tmp_path / "out_on.safetensors"
    assert pipeline.run(cfg_off, [str(src)], str(dst_off), metrics_mode="summary", quiet=True) == 0
    assert pipeline.run(cfg_on, [str(src)], str(dst_on), metrics_mode="summary", quiet=True) == 0

    qt = get_qtype("int8_tensorwise")
    ctx = QuantContext(scale="amax", algorithm="rtn", options={"per_channel": True, "convrot": True, "convrot_groupsize": 256})

    def _eval_ckpt(path):
        with Source(path) as s:
            # Verify orig_dtype stays bfloat16 (never leaked to float32)
            assert s.conf["blocks.0.mlp.fc1"].get("orig_dtype") in (None, "bfloat16")
            assert s.conf["blocks.0.mlp.fc2"].get("orig_dtype") in (None, "bfloat16")
            # Check provenance embedded YAML preserves channel_balance when enabled
            cfg_yaml = s.meta.get("ditquant_config", "")
            w1_q = s.dequantize("blocks.0.mlp.fc1").float()
            w2_q = s.dequantize("blocks.0.mlp.fc2").float()
        # Simulate full W8A8 forward (with dynamic per-tensor INT8 + ConvRot-256 on fc2)
        h_q = F.linear(x_in, w1_q)
        g_q, u_q = h_q.chunk(2, dim=-1)
        mid = F.silu(g_q) * u_q
        mid_rot = qt.rotate_weight(mid, ctx)
        a_scale = mid_rot.abs().amax() / 127.0
        mid_rot_q = (mid_rot / a_scale).round().clamp(-128, 127) * a_scale
        w2_rot_q = qt.rotate_weight(w2_q, ctx)
        y_q = mid_rot_q @ w2_rot_q.T
        y_exact_mid = mid @ w2_q.T
        return y_q, y_exact_mid, cfg_yaml

    y_ref = x_fc2 @ w2.bfloat16().float().T
    y_off, y_off_wonly, _ = _eval_ckpt(dst_off)
    y_on, y_on_wonly, cfg_yaml_on = _eval_ckpt(dst_on)

    err_off = ((y_ref - y_off).norm() / y_ref.norm()).item()
    err_on = ((y_ref - y_on).norm() / y_ref.norm()).item()
    err_on_w = ((y_ref - y_on_wonly).norm() / y_ref.norm()).item()
    assert err_on_w < 0.02
    assert err_on < err_off * 0.6
    assert "channel_balance" in cfg_yaml_on


def test_up_policy_scale_guard_all_registered_formats():
    from ditquant.ptq.channel_balance import _up_policy_scale_guard

    ctx_def = QuantContext()
    for name in ("w6a8_int8", "w5a8_int8", "asym_w4a8_int8", "w3a8_int8", "convrot_w4a4", "mxfp8"):
        assert _up_policy_scale_guard(get_qtype(name), ctx_def) == "rowwise"
    assert _up_policy_scale_guard(get_qtype("int8_tensorwise"), ctx_def) == "rowwise"
    assert (
        _up_policy_scale_guard(
            get_qtype("int8_tensorwise"), QuantContext(options={"per_channel": False})
        )
        == "incompatible"
    )
    assert _up_policy_scale_guard(get_qtype("nvfp4"), ctx_def) == "nvfp4"
    assert _up_policy_scale_guard(get_qtype("float8_e4m3fn"), ctx_def) == "incompatible"


def test_per_channel_nvfp4_min_scale_floor_preserves_fc1_amax():
    torch.manual_seed(7)
    H_dim, F_dim = 64, 128
    w1 = torch.randn(2 * F_dim, H_dim) * 0.05
    # Make one gate row dominate M_fc1, leaving headroom on quiet up rows
    w1[0, 0] = 1.0
    w2 = torch.randn(H_dim, F_dim) * 0.05
    hd = torch.exp(torch.linspace(-4.0, 4.0, F_dim))

    m_up = float(w1.abs().amax().item())
    r_up = w1[F_dim:].abs().amax(dim=1)
    s_min = (r_up / m_up).clamp(min=1.0 / 16.0, max=1.0)
    s = compute_channel_balance_scale(hd, w2, alpha=0.5, max_scale=16.0, mode="rms", min_scale_floor=s_min)
    # Bidirectional: quiet channels truly get s < 1.0 (not clamped flat at 1.0)
    assert float((s < 0.8).float().mean().item()) > 0.25
    # Yet W_fc1 global max does NOT increase by even 1 ULP
    w1_cb = apply_up_weight_scale(w1, s, F_dim, 2 * F_dim)
    assert float(w1_cb.abs().amax().item()) <= m_up * (1.0 + 1e-6)

