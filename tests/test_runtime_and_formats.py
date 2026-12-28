"""Runtime and format fast-path tests: allocator, ComfyEnv cleanup, FP32 precision,
block-diagonal ConvRot, NVFP4/MXFP8/W4A8 fast paths, hashing, compare_latents."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402

from ditquant import cli, cuda_env, metrics, provenance  # noqa: E402
from ditquant.config import ConfigError, parse  # noqa: E402
from ditquant.ptq import comfy_env, hessian  # noqa: E402
from ditquant.quant_type.base import (  # noqa: E402
    QuantContext,
    convrot_block,
    convrot_matrix,
    rotate_matrix,
    rotate_weight,
)
from ditquant.quant_type.nvfp4 import _E2M1, _codes, _e2m1_deq  # noqa: E402
from ditquant.quant_type.w4a8 import W4A8  # noqa: E402
from tools import compare_latents as cl  # noqa: E402


# -- cuda_env -------------------------------------------------------------------


def test_cuda_allocator_respects_disable_and_existing_backend(monkeypatch):
    monkeypatch.setattr(cuda_env, "_torch_version_noimport", lambda: "2.15.0+cu132")
    monkeypatch.setattr(cuda_env, "_gpu_supported", lambda: True)
    # Simulate pre-torch state via a filtered copy of sys.modules check.
    fake_mods = {k: v for k, v in sys.modules.items() if k != "torch"}
    monkeypatch.setattr(cuda_env.sys, "modules", fake_mods)

    monkeypatch.setenv("DITQUANT_DISABLE_CUDA_MALLOC", "1")
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    assert cuda_env.configure_cuda_allocator() is False
    assert "PYTORCH_CUDA_ALLOC_CONF" not in cuda_env.os.environ

    monkeypatch.delenv("DITQUANT_DISABLE_CUDA_MALLOC", raising=False)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "backend:native")
    assert cuda_env.configure_cuda_allocator() is False
    assert cuda_env.os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "backend:native"

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    assert cuda_env.configure_cuda_allocator() is True
    assert cuda_env.os.environ["PYTORCH_CUDA_ALLOC_CONF"] == (
        "expandable_segments:True,backend:cudaMallocAsync"
    )


def test_cuda_allocator_is_noop_after_torch_import(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("DITQUANT_DISABLE_CUDA_MALLOC", raising=False)
    # `torch` is already imported in this process.
    assert "torch" in sys.modules
    assert cuda_env.configure_cuda_allocator() is False


# -- ComfyEnv FP32 detection and aimdo cleanup ----------------------------------


def test_checkpoint_dominant_dtype_distinguishes_fp32_bf16_and_quant(tmp_path):
    fp32 = tmp_path / "m_fp32.safetensors"
    save_file({"blocks.0.w.weight": torch.zeros(16, 16, dtype=torch.float32)}, str(fp32))
    assert comfy_env._checkpoint_dominant_dtype(fp32) == "fp32"

    bf16 = tmp_path / "m_bf16.safetensors"
    save_file({"blocks.0.w.weight": torch.zeros(16, 16, dtype=torch.bfloat16)}, str(bf16))
    assert comfy_env._checkpoint_dominant_dtype(bf16) == "bf16"

    quant = tmp_path / "m_quant.safetensors"
    save_file(
        {
            "blocks.0.w.weight": torch.zeros(16, 16, dtype=torch.int8),
            "blocks.0.w.comfy_quant": torch.zeros(4, dtype=torch.uint8),
        },
        str(quant),
    )
    assert comfy_env._checkpoint_dominant_dtype(quant) is None


def test_load_diffusion_model_respects_fp32_and_warns_on_bf16(tmp_path, monkeypatch, capsys):
    fp32 = tmp_path / "m_fp32.safetensors"
    bf16 = tmp_path / "m_bf16.safetensors"
    save_file({"blocks.0.w.weight": torch.zeros(16, 16, dtype=torch.float32)}, str(fp32))
    save_file({"blocks.0.w.weight": torch.zeros(16, 16, dtype=torch.bfloat16)}, str(bf16))

    calls = []
    fake_sd = types.SimpleNamespace(
        load_diffusion_model=lambda path, model_options=None: calls.append((path, model_options))
    )
    monkeypatch.setitem(sys.modules, "comfy", types.SimpleNamespace(sd=fake_sd))
    monkeypatch.setitem(sys.modules, "comfy.sd", fake_sd)

    env = comfy_env.ComfyEnv.__new__(comfy_env.ComfyEnv)
    env.resolve = lambda kind, p: Path(p)

    env.load_diffusion_model(fp32, dtype="auto")
    assert calls[-1][1] == {"dtype": torch.float32}

    env.load_diffusion_model(bf16, dtype="auto")
    assert calls[-1][1] == {"dtype": torch.bfloat16}

    env.load_diffusion_model(fp32, dtype="bf16")
    assert calls[-1][1] == {"dtype": torch.bfloat16}
    err = capsys.readouterr().err
    assert "FP32 checkpoint" in err and "compute_dtype=bf16" in err


def test_comfy_env_unload_and_exit_clean_aimdo_state(monkeypatch):
    events = []
    pins = {"cuda:0": {"active": True}}
    fake_model = types.SimpleNamespace(
        is_dynamic=lambda: True,
        load_device="cuda:0",
        model=types.SimpleNamespace(dynamic_pins=pins),
    )
    fake_cm = types.SimpleNamespace(
        reset_cast_buffers=lambda: events.append("reset_cast_buffers"),
        loaded_models=lambda: [fake_model],
        cleanup_ephemeral_models=lambda: events.append("cleanup_ephemeral_models"),
        unload_all_models=lambda: events.append("unload_all_models"),
        soft_empty_cache=lambda: events.append("soft_empty_cache"),
    )
    fake_mm = types.SimpleNamespace(aimdo_enabled=True)
    fake_pref = types.SimpleNamespace(
        cleanup_prefetch_queues=lambda: events.append("cleanup_prefetch_queues")
    )
    fake_mv = types.SimpleNamespace(
        lib=object(), vbars_reset_watermark_limits=lambda: events.append("reset_watermarks")
    )
    fake_hb = types.SimpleNamespace(
        lib=object(), cleanup_file_reader=lambda: events.append("cleanup_file_reader")
    )
    monkeypatch.setitem(
        sys.modules, "comfy", types.SimpleNamespace(memory_management=fake_mm, model_prefetch=fake_pref)
    )
    monkeypatch.setitem(sys.modules, "comfy.memory_management", fake_mm)
    monkeypatch.setitem(sys.modules, "comfy.model_prefetch", fake_pref)
    monkeypatch.setitem(
        sys.modules, "comfy_aimdo", types.SimpleNamespace(model_vbar=fake_mv, host_buffer=fake_hb)
    )
    monkeypatch.setitem(sys.modules, "comfy_aimdo.model_vbar", fake_mv)
    monkeypatch.setitem(sys.modules, "comfy_aimdo.host_buffer", fake_hb)

    env = comfy_env.ComfyEnv.__new__(comfy_env.ComfyEnv)
    env._cm = fake_cm
    env.path = Path("/nonexistent")
    env.__exit__(None, None, None)

    assert pins["cuda:0"]["active"] is False
    assert events == [
        "cleanup_prefetch_queues",
        "reset_cast_buffers",
        "reset_watermarks",
        "cleanup_ephemeral_models",
        "unload_all_models",
        "soft_empty_cache",
        "cleanup_file_reader",
    ]


# -- ConvRot block-diagonal equivalence -----------------------------------------


def test_block_diagonal_convrot_matches_dense_matrix():
    for dtype in (torch.bfloat16, torch.float32):
        g = torch.Generator().manual_seed(0)
        w = torch.randn(32, 512, generator=g, dtype=dtype)
        H = torch.randn(512, 512, generator=g, dtype=torch.float32)
        A = convrot_matrix(512, 256)

        wr_ref = w.float() @ A.float()
        wr_fast = rotate_weight(w, 256)
        assert wr_fast.dtype == torch.float32
        assert torch.allclose(wr_fast, wr_ref, atol=1e-4, rtol=1e-4)

        Hr_ref = A.T @ H @ A
        Hr_fast = rotate_matrix(H, 256)
        assert torch.allclose(Hr_fast, Hr_ref, atol=1e-4, rtol=1e-4)

        assert convrot_block(256).shape == (256, 256)


# -- NVFP4 E2M1 bit-exactness & W4A8 chunked codes ------------------------------


def test_nvfp4_branchless_e2m1_is_bit_exact():
    mids = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 9.0])
    eps = torch.tensor([0.0, 1e-7, -1e-7, 1e-6, -1e-6])
    pts = torch.cat([
        (mids[:, None] + eps[None, :]).reshape(-1),
        -(mids[:, None] + eps[None, :]).reshape(-1),
        torch.tensor([-0.0, 0.0]),
        torch.randn(50_000, generator=torch.Generator().manual_seed(7)) * 3.0,
    ])
    ref = _E2M1[_codes(pts).long()]
    got = _e2m1_deq(pts)
    assert torch.equal(ref, got)


def test_w4a8_cached_quantize_block_and_chunked_codes_match_reference():
    g = torch.Generator().manual_seed(42)
    n, k, group = 32, 128, 16
    w = torch.randn(n, k, generator=g) * 0.05
    s_rel = torch.rand(n, k // group, generator=g) * 10.0 + 1.0
    s_ch = torch.rand(n, generator=g) * 0.01 + 1e-4
    cb = torch.linspace(-1.0, 1.0, 16)
    grid = {
        "s_rel": s_rel,
        "s_channel": s_ch,
        "codebook": cb,
        "group_size": group,
        "_inv_s_channel": s_ch.reciprocal(),
    }
    qt = W4A8()
    # Compare chunked _codes against original per-group loop
    ref_out = []
    for gi in range(k // group):
        levels = qt._levels(grid, gi)
        target = w[:, gi * group : (gi + 1) * group].float() / s_ch.view(n, 1)
        ref_out.append((target.unsqueeze(-1) - levels.unsqueeze(1)).abs().argmin(-1))
    ref_codes = torch.cat(ref_out, dim=1).to(torch.int32)
    got_codes = qt._codes(w, grid)
    assert torch.equal(got_codes, ref_codes)

    # Check quantize_block caching across consecutive groups
    for col in (0, 1, 15, 16, 17, 31):
        levels = qt._levels(grid, col // group)
        ref_c = (w[:, col].unsqueeze(1) / s_ch.unsqueeze(1) - levels).abs().argmin(1)
        ref_q = levels.gather(1, ref_c.unsqueeze(1)).squeeze(1) * s_ch
        got_q = qt.quantize_block(w[:, col], grid, col)
        assert torch.allclose(got_q, ref_q, atol=1e-6)


# -- file_sha16 cache & metrics batching ----------------------------------------


def test_file_sha16_caches_by_stat_and_invalidates_on_change(tmp_path, monkeypatch):
    p = tmp_path / "blob.bin"
    p.write_bytes(b"hello world")
    provenance._sha16_cached.cache_clear()

    d1 = provenance.file_sha16(p)
    assert d1 == hessian.file_sha16(p)
    info = provenance._sha16_cached.cache_info()
    assert info.misses == 1 and info.hits == 1

    # Modify file size so stat key changes and cache recomputes.
    p.write_bytes(b"hello world!!!")
    d2 = provenance.file_sha16(p)
    assert d2 != d1
    assert provenance._sha16_cached.cache_info().misses == 2


def test_metrics_compare_and_weighted_exact():
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = torch.tensor([[1.0, 2.0], [3.0, 5.0]])
    m = metrics.compare(a, b, bits=8.0)
    assert m.mse == pytest.approx(0.25)
    assert m.rel_max == pytest.approx(0.25)
    assert m.rel_fro == pytest.approx((1.0 / 30.0) ** 0.5)
    H = torch.eye(2)
    assert metrics.weighted(a, b, H) == pytest.approx((1.0 / 30.0) ** 0.5)


# -- config & CLI compute_dtype -------------------------------------------------


def test_compute_dtype_validation_and_cli_override(tmp_path, capsys):
    cfg = parse({"calibration": {"compute_dtype": "fp32"}}, "t")
    assert cfg.calibration["compute_dtype"] == "fp32"

    with pytest.raises(ConfigError, match="compute_dtype"):
        parse({"calibration": {"compute_dtype": "fp8"}}, "t")

    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text("rules:\n  - {match: ['mlp'], policy: int8_tensorwise}\n", encoding="utf-8")
    rc = cli.main([str(cfg_file), "--compute-dtype", "bf16", "--validate-only"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["calibration"]["compute_dtype"] == "bf16"


# -- compare_latents fixes ------------------------------------------------------


def test_compare_latents_tiled_decode_latches_after_first_oom():
    class _OomOnceVAE:
        def __init__(self):
            self.untiled = 0
            self.tiled = 0

        def decode(self, lat):
            self.untiled += 1
            raise torch.OutOfMemoryError("mock oom")

        def decode_tiled(self, lat, tile_x=64, tile_y=64, overlap=16):
            self.tiled += 1
            return torch.zeros(1, 16, 16, 3)

    vae = _OomOnceVAE()
    lat = torch.zeros(1, 4, 8, 8)
    cl._decode(vae, lat, torch.device("cpu"))
    cl._decode(vae, lat, torch.device("cpu"))
    cl._decode(vae, lat, torch.device("cpu"))
    assert vae.untiled == 1
    assert vae.tiled == 3


def test_compare_latents_decode_pixels_places_tensor_on_target_device():
    class _CpuVAE:
        def decode(self, lat):
            return torch.rand(1, 16, 16, 3, device="cpu")

    target = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    pix = cl.decode_pixels(_CpuVAE(), torch.zeros(1, 4, 4, 4), target)
    assert pix.shape == (1, 3, 16, 16)
    assert pix.device.type == target.type


def test_compare_latents_main_caches_negatives_ref_decodes_and_images(tmp_path, monkeypatch):
    """Verify: (1) shared negative prompt encoded once, (2) ref decoded once per
    (sample, step) across multiple models, (3) --pixels + --images decodes each
    frame only once."""
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps({
            "clip": {"path": "clip.safetensors", "type": "flux"},
            "vae": {"path": "vae.safetensors"},
            "samples": [
                {"name": "s0", "prompt": "cat", "negative": "", "seed": 0, "steps": 2, "width": 64, "height": 64},
                {"name": "s1", "prompt": "dog", "negative": "", "seed": 1, "steps": 2, "width": 64, "height": 64},
            ],
        }),
        encoding="utf-8",
    )
    img_dir = tmp_path / "imgs"
    out_json = tmp_path / "out.json"

    encode_calls = []
    decode_calls = []

    class _FakeVAE:
        def decode(self, lat):
            tag = float(lat.flatten()[0].item())
            decode_calls.append(round(tag, 3))
            # Return distinct non-zero 256x256 BHWC image on CPU
            img = torch.full((1, 256, 256, 3), 0.25 + 0.1 * tag, dtype=torch.float32)
            img[:, :128, :, 0] += 0.15
            return img.clamp(0, 1)

    class _FakeEnv:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_clip(self, path, ctype):
            return object()

        def unload_clip(self, clip):
            pass

        def load_diffusion_model(self, path):
            return Path(path).stem

        def load_vae(self, path):
            return _FakeVAE()

        def unload(self):
            pass

    model_vals = {"orig": 1.0, "m1": 2.0, "m2": 3.0}

    def fake_encode(clip, text):
        encode_calls.append(text)
        return f"cond:{text}"

    def fake_run_sample(model, pos, neg, s, bars=None):
        v = model_vals[model] + (0.01 if s["name"] == "s1" else 0.0)
        return {0: torch.full((1, 4, 8, 8), v), 1: torch.full((1, 4, 8, 8), v + 0.5)}

    def fake_build_metrics(keys, device):
        from tools import _pixel_metrics as pm

        base = [k for k in keys if k not in ("px_lpips", "px_lpips_patch", "px_dists")]
        return pm.build_engine_with_fallback(base, device)

    monkeypatch.setattr(cl, "ComfyEnv", _FakeEnv)
    monkeypatch.setattr(cl.inputs, "encode", fake_encode)
    monkeypatch.setattr(cl, "run_sample", fake_run_sample)
    monkeypatch.setattr(cl, "_build_pixel_metrics_with_fallback", fake_build_metrics)

    rc = cl.main([
        "orig.safetensors", "m1.safetensors", "m2.safetensors",
        "--input", str(spec_path),
        "--comfyui", str(tmp_path),
        "--pixels", "all",
        "--images", str(img_dir),
        "--json", str(out_json),
        "-q",
    ])
    assert rc == 0
    # 2 unique positives ("cat", "dog") + 1 shared negative ("") = 3 encode calls (was 4).
    assert encode_calls == ["cat", "", "dog"]
    # 3 models x 2 samples x 2 steps = 12 unique frames; each must be decoded ONCE
    # (before Phase 1: 4 per sample-step for pixels + 12 for images = 28 decodes!).
    assert len(decode_calls) == 12
    assert len(list(img_dir.glob("*.png"))) == 12
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data["pixel_rows"]) == 8  # 2 quant models x 2 samples x 2 steps
