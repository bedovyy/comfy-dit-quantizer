"""Unit tests for Step 1 generic video & audio-video (`NestedTensor`) support."""
from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import pytest
import torch

from ditquant import cli, config, provenance
from ditquant.ptq import inputs
from ditquant.ptq import latents as latmod
from ditquant.safetensors_meta import (
    hessian_settings_key,
    hessian_settings_parts,
    hessian_settings_parts_from_dict,
    normalize_frames,
)
from tools import compare_cache, compare_latents, plan_mixed, sampling
from webui.services import config_cli
from webui.services import env as wenv
from webui.services import inspect as winspect


# ---------------------------------------------------------------------------
# 1. `ditquant.ptq.latents`: temporal math, NestedLatent, pack/unpack
# ---------------------------------------------------------------------------
class _Wan21Format:
    latent_dimensions = 3
    latent_channels = 16
    spacial_downscale_ratio = 8
    temporal_downscale_ratio = 4


class _LTXVFormat:
    latent_dimensions = 3
    latent_channels = 128
    spacial_downscale_ratio = 32
    temporal_downscale_ratio = 8


class MiniMaxH3AV:
    latent_dimensions = 3
    latent_channels = 32
    spacial_downscale_ratio = 16
    temporal_downscale_ratio = 4

    @staticmethod
    def fix_empty_latent(latent: torch.Tensor) -> latmod.NestedLatent:
        frames_per_token = (1, 4, 4, 4, 4)
        video = latent[:, :24].clone()
        frame_count = sum(frames_per_token[i % 5] for i in range(video.shape[2]))
        audio_t = round(frame_count * (5.0 / 3.0))
        audio = latent.new_zeros((latent.shape[0], 32, 2, audio_t))
        return latmod.NestedLatent((video, audio))


class _Image2DFormat:
    latent_dimensions = 2
    latent_channels = 16
    spacial_downscale_ratio = 8


@pytest.mark.parametrize(
    "fmt, frames, expected_t",
    [
        (_Wan21Format(), 5, 2),
        (_Wan21Format(), 17, 5),
        (_Wan21Format(), 21, 6),
        (_Wan21Format(), 81, 21),
        (_LTXVFormat(), 9, 2),
        (_LTXVFormat(), 25, 4),
        (MiniMaxH3AV(), 5, 2),
        (MiniMaxH3AV(), 10, 7),   # snaps up to 22 (17*1 + 5)
        (MiniMaxH3AV(), 22, 7),
        (MiniMaxH3AV(), 39, 12),
        (MiniMaxH3AV(), 124, 37),
    ],
)
def test_video_latent_t(fmt, frames, expected_t):
    assert latmod.video_latent_t(fmt, frames) == expected_t


def test_pack_and_unpack_plain_vs_nested_roundtrip():
    plain = torch.randn(1, 16, 6, 8, 8)
    packed_plain = latmod.pack_step_tensors(8, plain, torch.float16)
    assert list(packed_plain.keys()) == ["s008"]
    unpacked_plain = latmod.unpack_step_tensors(packed_plain)
    assert torch.is_tensor(unpacked_plain[8])
    assert unpacked_plain[8].dtype == torch.float32
    assert torch.allclose(unpacked_plain[8], plain.half().float())

    vid = torch.randn(1, 24, 7, 8, 8)
    aud = torch.randn(1, 32, 2, 37)
    nt = latmod.NestedLatent((vid, aud))
    assert latmod.is_nested(nt)
    assert latmod.primary(nt).shape == vid.shape
    packed_nt = latmod.pack_step_tensors(8, nt, torch.float16)
    assert set(packed_nt.keys()) == {"s008", "s008__s1"}
    assert latmod.step_key_number("s008") == 8
    assert latmod.step_key_number("s008__s1") == 8
    assert latmod.step_key_number("other") is None

    unpacked_nt = latmod.unpack_step_tensors(packed_nt)
    assert latmod.is_nested(unpacked_nt[8])
    assert len(unpacked_nt[8].tensors) == 2
    assert unpacked_nt[8].tensors[0].shape == vid.shape
    assert unpacked_nt[8].tensors[1].shape == aud.shape
    assert torch.allclose(unpacked_nt[8].tensors[0], vid.half().float())
    assert torch.allclose(unpacked_nt[8].tensors[1], aud.half().float())


def test_empty_latent_routing(monkeypatch):
    calls: list[tuple[tuple[int, ...], int | None]] = []

    def _fake_fix(model, x, sp_override=None):
        calls.append((tuple(x.shape), sp_override))
        lf = model.get_model_object("latent_format")
        if hasattr(lf, "fix_empty_latent"):
            return lf.fix_empty_latent(x)
        return x

    fake_comfy = types.ModuleType("comfy")
    fake_sample = types.ModuleType("comfy.sample")
    fake_sample.fix_empty_latent_channels = _fake_fix
    fake_comfy.sample = fake_sample
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.sample", fake_sample)

    class _MockModel:
        def __init__(self, lf):
            self._lf = lf

        def get_model_object(self, name):
            assert name == "latent_format"
            return self._lf

    # 1) Image path (frames=None) -> exact legacy [1, 4, H/8, W/8] with sp=8
    m_img = _MockModel(_Image2DFormat())
    z_img = inputs.empty_latent(m_img, (1024, 768))
    assert z_img.shape == (1, 4, 96, 128)
    assert calls[-1] == ((1, 4, 96, 128), 8)

    # 2) 2D image model with frames=21 falls back cleanly to 2D image latent
    z_img2 = inputs.empty_latent(m_img, (512, 512), frames=21)
    assert z_img2.shape == (1, 4, 64, 64)
    assert calls[-1] == ((1, 4, 64, 64), 8)

    # 3) Wan 3D video model with frames=21 -> [1, 16, 6, H/8, W/8], no sp override
    m_wan = _MockModel(_Wan21Format())
    z_wan = inputs.empty_latent(m_wan, (832, 480), frames=21)
    assert z_wan.shape == (1, 16, 6, 60, 104)
    assert calls[-1] == ((1, 16, 6, 60, 104), None)

    # 4) MiniMaxH3AV with frames=22 -> NestedLatent((video [1,24,7,48,84], audio [1,32,2,37]))
    m_av = _MockModel(MiniMaxH3AV())
    z_av = inputs.empty_latent(m_av, (1344, 768), frames=22)
    assert latmod.is_nested(z_av)
    assert z_av.tensors[0].shape == (1, 24, 7, 48, 84)
    assert z_av.tensors[1].shape == (1, 32, 2, 37)
    assert calls[-1] == ((1, 32, 7, 48, 84), None)


# ---------------------------------------------------------------------------
# 2. Normalization, config, CLI, provenance, Hessian cache keys
# ---------------------------------------------------------------------------
def test_normalize_frames_and_hessian_key_compat():
    for v in (None, False, 0, 1, "", "0", "1", "none", "image", "off"):
        assert normalize_frames(v) is None
    assert normalize_frames(21) == 21
    assert normalize_frames("22") == 22
    for bad in (-1, True, 1.5, "abc"):
        with pytest.raises(ValueError):
            normalize_frames(bad)

    base_args = ("sha16", "arch16", None, 8, 1024, 1.0, 39, "euler", "simple", "")
    p_none = hessian_settings_parts(*base_args)
    p_one = hessian_settings_parts(*base_args, frames=1)
    p_vid = hessian_settings_parts(*base_args, frames=21)
    assert p_none == p_one
    assert "frames=" not in "|".join(p_none)
    assert p_vid == p_none + ["frames=21"]
    assert hessian_settings_key(p_none) != hessian_settings_key(p_vid)

    rec = {
        "source": {"sha256_16": "sha16"},
        "arch": "arch16",
        "steps": 8,
        "resolution": 1024,
        "cfg": 1.0,
        "seed": 39,
        "sampler": "euler",
        "scheduler": "simple",
        "frames": 21,
    }
    assert hessian_settings_parts_from_dict(rec) == p_vid


def test_config_cli_provenance_frames():
    raw_img = {
        "algorithm": "ldlq",
        "rules": [{"match": [""], "policy": "int8_tensorwise"}],
        "calibration": {"steps": 8},
    }
    cfg_img = config.parse(raw_img)
    cal_img = config.calibration_settings(cfg_img)
    assert cal_img["frames"] is None
    assert "frames" not in inputs.sampling(cal_img)

    raw_vid = {
        "algorithm": "ldlq",
        "rules": [{"match": [""], "policy": "int8_tensorwise"}],
        "calibration": {"steps": 8, "frames": 22},
    }
    cfg_vid = config.parse(raw_vid)
    cal_vid = config.calibration_settings(cfg_vid)
    assert cal_vid["frames"] == 22
    assert inputs.sampling(cal_vid)["frames"] == 22

    with pytest.raises(config.ConfigError):
        config.parse({"algorithm": "ldlq", "calibration": {"frames": -3}})

    # CLI override `--calib-frames`
    ns = cli.build_parser().parse_args(["cfg.yaml", "in.st", "out.st", "--calib-frames", "21"])
    cal_ovr = cli._calibration_overrides(cfg_img, ns)
    assert cal_ovr["frames"] == 21

    # Provenance omits frames when None and emits when set
    import json

    prov_img = provenance.build(cfg_img, None, calibration={"mode": "global"})
    assert "frames" not in json.loads(prov_img["ditquant"])["calibration"]
    assert "frames:" not in prov_img["ditquant_config"]
    prov_vid = provenance.build(cfg_vid, None, calibration={"mode": "global"})
    assert json.loads(prov_vid["ditquant"])["calibration"]["frames"] == 22
    assert "frames: 22" in prov_vid["ditquant_config"]


# ---------------------------------------------------------------------------
# 3. Compare cache, Compare metrics, Sampling CLI, Decode middle frame
# ---------------------------------------------------------------------------
def test_compare_cache_and_metrics_nested(tmp_path: Path):
    base_s = {
        "prompt": "a cat running",
        "negative": "",
        "seed": 42,
        "steps": 8,
        "cfg": 1.0,
        "width": 832,
        "height": 480,
        "sampler": "euler",
        "scheduler": "simple",
    }
    k_img = compare_cache.sample_cache_key(base_s, "clip1")
    k_img1 = compare_cache.sample_cache_key({**base_s, "frames": 1}, "clip1")
    k_vid = compare_cache.sample_cache_key({**base_s, "frames": 21}, "clip1")
    assert k_img == k_img1
    assert k_vid != k_img

    # Sampling CLI `--frames` override
    ap = argparse.ArgumentParser()
    sampling.add_sampling_overrides(ap)
    args = ap.parse_args(["--frames", "22"])
    out_s = sampling.apply_overrides([dict(base_s)], args)
    assert out_s[0]["frames"] == 22

    # Cache round-trip with NestedLatent
    vid = torch.randn(1, 24, 7, 8, 8)
    aud = torch.randn(1, 32, 2, 37)
    nt_ref = latmod.NestedLatent((vid, aud))
    nt_cand = latmod.NestedLatent((vid + 0.05 * torch.randn_like(vid), aud + 0.1 * torch.randn_like(aud)))
    compare_cache.save_cached_latents(tmp_path, "mid1", k_vid, {8: nt_ref})
    reloaded = compare_cache.load_cached_latents(tmp_path, "mid1", k_vid)
    assert reloaded is not None
    assert latmod.is_nested(reloaded[8])
    assert reloaded[8].tensors[0].shape == vid.shape
    assert reloaded[8].tensors[1].shape == aud.shape

    m_nested = compare_latents.metrics(nt_ref, nt_cand)
    assert "snr_db" in m_nested and "audio_snr_db" in m_nested and "audio_rel_rmse" in m_nested
    m_plain = compare_latents.metrics(vid, vid + 0.05 * torch.randn_like(vid))
    assert "snr_db" in m_plain and "audio_snr_db" not in m_plain


def test_decode_pixels_middle_frame():
    class _FakeVAE:
        def decode(self, z):
            # [B=1, T=5, H=8, W=8, C=3], frame i filled with i / 4.0
            frames = [torch.full((1, 1, 8, 8, 3), i / 4.0) for i in range(5)]
            return torch.cat(frames, dim=1)

    nt = latmod.NestedLatent((torch.zeros(1, 24, 5, 8, 8), torch.zeros(1, 32, 2, 10)))
    pix = compare_latents.decode_pixels(_FakeVAE(), nt, torch.device("cpu"))
    assert pix.shape == (1, 3, 8, 8)
    # Middle frame index = 5 // 2 = 2 -> value 2 / 4 = 0.5
    assert torch.allclose(pix, torch.full_like(pix, 0.5))

    # Multi-frame decode skips frame 0 (e.g. I2V/Ref2V anchor) and keeps frames [1, 2, 3, 4]
    stack, indices = compare_latents.decode_pixel_frames(_FakeVAE(), nt, torch.device("cpu"))
    assert indices == [1, 2, 3, 4]
    assert stack.shape == (4, 3, 8, 8)
    for idx, fnum in enumerate(indices):
        assert torch.allclose(stack[idx], torch.full((3, 8, 8), fnum / 4.0))


@pytest.mark.parametrize(
    "t, expected",
    [
        (1, [0]),
        (2, [1]),
        (3, [1, 2]),
        (4, [1, 2, 3]),
        (5, [1, 2, 3, 4]),
        (17, [4, 8, 12, 16]),
        (21, [5, 10, 15, 20]),
        (22, [5, 10, 16, 21]),
        (39, [10, 19, 28, 38]),
        (81, [20, 40, 60, 80]),
        (124, [31, 62, 92, 123]),
    ],
)
def test_select_video_frame_indices_skips_frame_zero(t, expected):
    got = latmod.select_video_frame_indices(t, max_frames=4, skip_first=True)
    assert got == expected
    if t >= 2:
        assert 0 not in got
        assert got[-1] == t - 1


def test_default_compare_frames_adaptive_and_superset_of_4_and_8():
    assert latmod.DEFAULT_COMPARE_FRAMES == 8
    assert latmod.auto_compare_frame_count(22) == 8
    assert latmod.auto_compare_frame_count(32) == 8
    assert latmod.auto_compare_frame_count(96) == 16
    assert latmod.auto_compare_frame_count(120) == 16
    assert latmod.auto_compare_frame_count(200) == 24
    assert latmod.select_video_frame_indices(5) == [1, 2, 3, 4]
    assert latmod.select_video_frame_indices(9) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert latmod.select_video_frame_indices(22) == [3, 5, 8, 10, 13, 16, 18, 21]
    assert len(latmod.select_video_frame_indices(96)) == 16
    assert len(latmod.select_video_frame_indices(120)) == 16
    # Upgrading 4 -> 8 -> 16 frames preserves every old index for all clip lengths
    for t in (17, 21, 22, 39, 81, 96, 120, 124):
        f4 = set(latmod.select_video_frame_indices(t, max_frames=4, skip_first=True))
        f8 = set(latmod.select_video_frame_indices(t, max_frames=8, skip_first=True))
        f16 = set(latmod.select_video_frame_indices(t, max_frames=16, skip_first=True))
        assert len(f8) == 8 and len(f16) == 16
        assert 0 not in f8 and 0 not in f16
        assert f4.issubset(f8) and f8.issubset(f16)


def test_multiframe_cache_and_batched_pixel_metrics(tmp_path: Path):
    from tools._pixel_metrics import PixelMetricEngine, save_png_atomic, tensor_to_uint8_hwc

    # Image (single-frame) keeps legacy path without __fNNN
    img_rel = compare_cache.image_rel_path("m1", "v1", "sk1", 8)
    assert img_rel == "m1/images/v1__sk1__s008.png"

    # Multi-frame video writes __fNNN paths and find_cached_image_frames discovers them in order
    frames_a = torch.stack([torch.full((3, 16, 16), v) for v in (0.2, 0.4, 0.6, 0.8)], dim=0)
    frames_b = (frames_a + torch.tensor([0.02, 0.04, 0.06, 0.08]).view(4, 1, 1, 1)).clamp(0, 1)
    saved_rels = []
    for i, fidx in enumerate((5, 10, 15, 20)):
        rel = compare_cache.image_rel_path("m1", "v1", "sk1", 8, frame_idx=fidx)
        assert rel.endswith(f"__s008__f{fidx:03d}.png")
        save_png_atomic(tensor_to_uint8_hwc(frames_a[i : i + 1]), tmp_path / rel)
        saved_rels.append(rel)

    hits = compare_cache.find_cached_image_frames(tmp_path, "m1", "v1", "sk1", 8)
    assert [f for f, _, _ in hits] == [5, 10, 15, 20]
    assert [r for _, r, _ in hits] == saved_rels

    # extract_result_cache_refs preserves all multi-frame refs for GC
    refs = compare_cache.extract_result_cache_refs({
        "images_storage": "cache",
        "images": {"orig": {"s0": saved_rels}},
    })
    assert refs == set(saved_rels)

    reloaded = compare_cache.load_image_stack([p for _, _, p in hits], torch.device("cpu"))
    assert reloaded.shape == (4, 3, 16, 16)

    # Batched multi-frame PixelMetricEngine matches mean of per-frame PSNR & Cos
    eng = PixelMetricEngine(["px_psnr", "px_cos"], torch.device("cpu"))
    batched = eng.score(frames_a, frames_b)
    per_frame = [eng.score(frames_a[i : i + 1], frames_b[i : i + 1]) for i in range(4)]
    assert abs(batched["px_psnr"] - sum(p["px_psnr"] for p in per_frame) / 4.0) < 1e-4
    assert abs(batched["px_cos"] - sum(p["px_cos"] for p in per_frame) / 4.0) < 1e-6


# ---------------------------------------------------------------------------
# 4. Auto-Plan NestedTensor autograd + YAML emission
# ---------------------------------------------------------------------------
def test_plan_mixed_nested_hutchinson_and_yaml():
    v = torch.randn(1, 24, 2, 4, 4)
    a = torch.randn(1, 32, 2, 8)
    nt = latmod.NestedLatent((v, a))
    (nt_grad,), _, marked = plan_mixed._mark_floats_requires_grad((nt,), {})
    assert marked and latmod.is_nested(nt_grad)
    assert all(t.requires_grad for t in nt_grad.tensors)

    out = latmod.NestedLatent((nt_grad.tensors[0] * 2.0, nt_grad.tensors[1] * 3.0))
    gen = torch.Generator(device="cpu").manual_seed(123)
    loss = plan_mixed._hutchinson_loss(out, gen, torch.device("cpu"))
    loss.backward()
    assert nt_grad.tensors[0].grad is not None and nt_grad.tensors[0].grad.abs().sum() > 0
    assert nt_grad.tensors[1].grad is not None and nt_grad.tensors[1].grad.abs().sum() > 0

    fake_summary = {
        "profile": "quality",
        "num_layers": 1,
        "max_slowdown": 0.05,
        "est_file_gib": 1.0,
        "achieved_quant_bpw": 8.0,
        "pred_gemm_ms": {"bf16": 10.0, "planned": 5.0, "peak_free_speed": 5.0, "speedup_vs_bf16": 2.0},
        "histogram": {"int8_tensorwise": 1},
    }
    _, y_img = plan_mixed.build_yaml_config(
        {"blocks.0.attn.qkv": "int8_tensorwise"},
        fake_summary,
        algorithm="ldlq",
        clip_path="c.st",
        resolutions=[1024],
        aspect_ratios=["1:1"],
        frames=None,
    )
    assert "frames:" not in y_img
    _, y_vid = plan_mixed.build_yaml_config(
        {"blocks.0.attn.qkv": "int8_tensorwise"},
        fake_summary,
        algorithm="ldlq",
        clip_path="c.st",
        resolutions=[832],
        aspect_ratios=["16:9"],
        frames=22,
    )
    assert "frames: 22" in y_vid


# ---------------------------------------------------------------------------
# 5. WebUI validation & CLI argv builders
# ---------------------------------------------------------------------------
def test_webui_frames_validation_and_argv(tmp_path: Path):
    repo = Path(__file__).resolve().parents[1]
    ok_info = config_cli.inspect_config_text(
        repo, "algorithm: ldlq\ncalibration:\n  frames: 22\n"
    )
    assert ok_info["ok"] and not ok_info["schema_errors"]
    assert ok_info["calibration_effective"]["frames"] == 22

    bad_info = config_cli.inspect_config_text(
        repo, "algorithm: ldlq\ncalibration:\n  frames: -5\n"
    )
    assert bad_info["ok"] and any("frames" in e for e in bad_info["schema_errors"])

    q_argv = config_cli.build_flag_args({"calib_frames": 22})
    assert "--calib-frames" in q_argv and "22" in q_argv

    comfy_dir = tmp_path / "comfy"
    comfy_dir.mkdir()
    mod_p = tmp_path / "wan.safetensors"
    # minimal valid safetensors header (unquantized)
    import json
    import struct

    hb = json.dumps({"blocks.0.attn.weight": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 32]}}).encode()
    mod_p.write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00" * 32)
    bcfg = wenv.BridgeConfig(repo_root=repo, models_dir=tmp_path, results_dir=tmp_path, comfyui=comfy_dir)

    cmp_argv = config_cli._compare_option_args(bcfg, {"frames": 21}, None)
    assert "--frames" in cmp_argv and "21" in cmp_argv

    plan_argv, err = config_cli.build_plan_argv(
        bcfg,
        {"model": str(mod_p), "clip": "umt5.safetensors", "frames": 22, "probe_frames": 5},
        json_out=tmp_path / "plan.json",
    )
    assert err is None and plan_argv is not None
    assert "--frames" in plan_argv and "22" in plan_argv
    assert "--probe-frames" in plan_argv and "5" in plan_argv

    _, bad_err = config_cli.build_plan_argv(
        bcfg,
        {"model": str(mod_p), "clip": "umt5.safetensors", "frames": -2},
        json_out=tmp_path / "plan.json",
    )
    assert bad_err is not None and "frames" in bad_err["error"]

    # Apply Cached label includes `22f` and preserves `negative` even when cfg == 1.0
    applied = winspect._build_apply_settings(
        {
            "dtype": "corr16",
            "hessian_block": 256,
            "n_prompts": 8,
            "steps": 8,
            "frames": 22,
            "cfg": 1.0,
            "negative": "worst quality",
        },
        [],
    )
    assert applied is not None
    assert applied["frames"] == 22
    assert applied["negative"] == "worst quality"
    assert "22f" in applied["label"]


# ---------------------------------------------------------------------------
# 6. Built-in video prompt & sample presets (MiniMax H3 + universal video)
# ---------------------------------------------------------------------------
def test_builtin_video_prompts_and_samples():
    from ditquant.sample_input import load_prompts

    repo = Path(__file__).resolve().parents[1]
    h3_cal = load_prompts("prompts/minimax-h3-default-32.txt")
    vid_cal = load_prompts("prompts/video-default-32.txt")
    assert len(h3_cal) == 32
    assert len(vid_cal) == 32

    # WebUI prompt loader decodes `\n\n` identically to CLI `load_prompts`
    h3_ui = winspect._load_prompt_lines(repo, "prompts/minimax-h3-default-32.txt")
    assert h3_ui == h3_cal

    for p in h3_cal:
        assert p.startswith("integrated_multimodal_description: [Shot 1] ")
        assert "\n\noverall_soundscape: " in p
        assert "\n\nnon_diegetic_music: " in p

    for p in vid_cal:
        for forbidden in ("[Shot", "integrated_multimodal_description:", "overall_soundscape:", "non_diegetic_music:", "<d>", "(S1)"):
            assert forbidden not in p

    h3_spec, h3_samps = compare_latents.load_spec("samples/minimax-h3-default-32.json")
    vid_spec, vid_samps = compare_latents.load_spec("samples/video-default-32.json")
    assert h3_spec["frames"] == 96 and len(h3_samps) == 32
    assert vid_spec["frames"] == 81 and len(vid_samps) == 32
    assert all(s["frames"] == 96 for s in h3_samps)
    assert all(s["frames"] == 81 for s in vid_samps)

    # Sample #1 in both specs is Hatsune Miku anime V-sign 5s prompt
    assert h3_samps[0]["name"] == "anime-00" and "Hatsune Miku" in h3_samps[0]["prompt"]
    assert vid_samps[0]["name"] == "anime-00" and "Hatsune Miku" in vid_samps[0]["prompt"]

    for s in h3_samps:
        p = s["prompt"]
        assert p.startswith("integrated_multimodal_description: [Shot 1] ")
        assert "\n\noverall_soundscape: " in p
        assert "\n\nnon_diegetic_music: " in p

    for s in vid_samps:
        p = s["prompt"]
        for forbidden in ("[Shot", "integrated_multimodal_description:", "overall_soundscape:", "non_diegetic_music:", "<d>", "(S1)"):
            assert forbidden not in p

    # Disjoint between calibration prompts/ and evaluation samples/
    assert set(h3_cal).isdisjoint({s["prompt"] for s in h3_samps})
    assert set(vid_cal).isdisjoint({s["prompt"] for s in vid_samps})


def test_plan_mixed_sample_calls_pass_seed():
    """Every direct `cs.sample(...)` in `tools/plan_mixed.py` must pass `seed=` (MiniMax H3 requires int seed)."""
    import ast

    repo = Path(__file__).resolve().parents[1]
    src = (repo / "tools" / "plan_mixed.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    sample_calls = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "sample"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "cs"
        ):
            sample_calls.append(node)
    assert len(sample_calls) >= 2
    for call in sample_calls:
        kw_names = {kw.arg for kw in call.keywords}
        assert "seed" in kw_names, f"cs.sample call at line {call.lineno} missing seed="


def test_webui_error_modal_stacks_above_feature_modals():
    """`#errorModal` and confirm dialogs must sit above `.modal-backdrop` (`#autoPlanModal`) and fullscreen A/B."""
    import re

    repo = Path(__file__).resolve().parents[1]
    css = (repo / "webui" / "static" / "style.css").read_text(encoding="utf-8")

    def _z(selector_pat: str) -> int:
        m = re.search(selector_pat + r"[^{]*\{[^}]*z-index:\s*(\d+)\s*;", css, re.S)
        assert m is not None, f"z-index rule not found for {selector_pat}"
        return int(m.group(1))

    z_ab_fs = _z(r"#abSection\.ab-fullscreen")
    z_modal = _z(r"\.modal-backdrop\b")
    z_confirm = _z(r"#overwriteModal")
    z_err = _z(r"#errorModal\b")
    assert z_ab_fs < z_modal < z_confirm < z_err

    modals_js = (repo / "webui" / "static" / "js" / "modals.js").read_text(encoding="utf-8")
    assert '"autoPlanModal"' in modals_js


# ---------------------------------------------------------------------------
# 7. Stages 2 & 3: Video MP4, audio metrics, timing frames, and HTTP Range
# ---------------------------------------------------------------------------
def test_video_media_metrics_and_mp4_roundtrip(tmp_path: Path):
    import shutil

    from tools import compare_cache as cc
    from tools import video_media as vmed

    # Temporal consistency metrics
    torch.manual_seed(0)
    ref_v = torch.linspace(0.1, 0.9, 10).view(10, 1, 1, 1).expand(10, 3, 32, 32).clone()
    cand_same = ref_v.clone()
    m_same = vmed.temporal_video_metrics(ref_v, cand_same)
    assert m_same["px_temp_err"] == 0.0
    assert m_same["px_temp_psnr"] == 99.0

    # Add flicker on alternating frames -> temporal error rises, tPSNR drops
    cand_flicker = ref_v.clone()
    cand_flicker[1::2] = (cand_flicker[1::2] + 0.15).clamp(0, 1)
    m_fl = vmed.temporal_video_metrics(ref_v, cand_flicker)
    assert m_fl["px_temp_err"] > 0.1
    assert m_fl["px_temp_psnr"] < 20.0

    # Audio waveform + multi-res STFT metrics
    t = torch.linspace(0.0, 0.5, 16000)
    wav_ref = torch.stack([0.5 * torch.sin(2 * 3.14159 * 440.0 * t), 0.4 * torch.sin(2 * 3.14159 * 660.0 * t)])
    m_aud_id = vmed.audio_waveform_metrics(wav_ref, wav_ref.clone())
    assert m_aud_id["aud_snr_db"] == 99.0
    assert m_aud_id["aud_stft_l1"] < 1e-5
    assert m_aud_id["aud_cos"] > 0.9999

    wav_noisy = (wav_ref + 0.05 * torch.randn_like(wav_ref)).clamp(-1, 1)
    m_aud_n = vmed.audio_waveform_metrics(wav_ref, wav_noisy)
    assert 5.0 < m_aud_n["aud_snr_db"] < 35.0
    assert m_aud_n["aud_stft_l1"] > 0.05
    assert 0.5 < m_aud_n["aud_cos"] < 1.0

    # MP4 encode + audio mux + compare_cache video ref extraction
    if shutil.which("ffmpeg"):
        mp4_path = tmp_path / "abc1234567890def" / "images" / "vae1__skey__s020.mp4"
        meta = vmed.encode_video_mp4(ref_v, mp4_path, fps=24.0, audio_wav=wav_ref, audio_sr=32000)
        assert meta["frames"] == 10 and meta["fps"] == 24.0 and meta["has_audio"] is True
        assert cc.is_valid_mp4_file(mp4_path)
        rel = "abc1234567890def/images/vae1__skey__s020.mp4"
        refs = cc.extract_result_cache_refs({
            "images_storage": "cache",
            "videos": {"orig": {"s0": {"file": rel, "fps": 24.0, "frames": 10, "has_audio": True}}},
        })
        assert rel in refs


def test_video_timing_scales_with_frames_and_matches_cache(tmp_path: Path):
    from ditquant import timing as tmod

    rf_img = tmod.resolution_factor(832, 480, frames=None)
    rf_22 = tmod.resolution_factor(832, 480, frames=22)
    rf_120 = tmod.resolution_factor(1024, 1024, frames=120)
    assert rf_22 > 5.0 * rf_img
    # 1024px*120f vs 832x480*22f should be ~25-40x (RTX 5090 measured ~31x)
    ratio = rf_120 / rf_22
    assert 20.0 < ratio < 45.0

    est_img = tmod.estimate_compare_time(
        models=[{"name": "m", "size_bytes": 4 << 30, "uncached_samples": 4, "cached_samples": 0, "steps": 20, "width": 832, "height": 480, "cfg": 1.0}],
        gpu_name="RTX 5090",
        history_path=tmp_path / "hist.json",
    )
    est_vid = tmod.estimate_compare_time(
        models=[{"name": "m", "size_bytes": 4 << 30, "uncached_samples": 4, "cached_samples": 0, "steps": 20, "width": 832, "height": 480, "frames": 96, "cfg": 1.0}],
        gpu_name="RTX 5090",
        history_path=tmp_path / "hist.json",
    )
    assert est_vid.mid_s > 10.0 * est_img.mid_s


def test_compare_audio_vae_argv_and_http_range_serving(tmp_path: Path):
    import http.client
    import threading
    from http.server import ThreadingHTTPServer

    from webui import server as wserver

    repo = Path(__file__).resolve().parents[1]
    bcfg = wenv.BridgeConfig(
        repo_root=repo,
        models_dir=tmp_path,
        results_dir=tmp_path / "results",
        compare_cache_dir=tmp_path / "cache",
        comfyui=tmp_path / "comfy",
    )
    (tmp_path / "results").mkdir()
    (tmp_path / "cache" / "0123456789abcdef" / "images").mkdir(parents=True)
    (tmp_path / "comfy").mkdir()
    argv = config_cli._compare_option_args(bcfg, {"vae": "v.safetensors", "audio_vae": "a.safetensors", "frames": 96}, None)
    assert "--audio-vae" in argv and "a.safetensors" in argv
    assert "--frames" in argv and "96" in argv

    # Verify HTTP Range 206 Partial Content for cached MP4 files
    sample_bytes = b"\x00\x00\x00\x18ftypisom" + bytes(range(256))
    mp4 = tmp_path / "cache" / "0123456789abcdef" / "images" / "v__s__s020.mp4"
    mp4.write_bytes(sample_bytes)

    prev_bridge = getattr(wserver.CFG, "_bridge", None)
    wserver.CFG._bridge = bcfg
    srv = ThreadingHTTPServer(("127.0.0.1", 0), wserver.Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        rel = "0123456789abcdef/images/v__s__s020.mp4"
        conn.request("GET", f"/api/compare/image?run=r&file={rel}", headers={"Range": "bytes=4-19"})
        resp = conn.getresponse()
        body = resp.read()
        assert resp.status == 206
        assert resp.getheader("Accept-Ranges") == "bytes"
        assert resp.getheader("Content-Type") == "video/mp4"
        assert resp.getheader("Content-Range") == f"bytes 4-19/{len(sample_bytes)}"
        assert body == sample_bytes[4:20]
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        wserver.CFG._bridge = prev_bridge


def test_resolution_multiple_16_32_64_across_stack(tmp_path: Path):
    import argparse

    from ditquant import config as cfgmod
    from ditquant import safetensors_meta as sm
    from tools import sampling as tsamp

    assert sm.resolution_buckets(640, ["16:9"], multiple=64) == [(832, 512)]
    assert sm.resolution_buckets(640, ["16:9"], multiple=32) == [(864, 480)]
    assert sm.resolution_buckets(640, ["16:9"], multiple=16) == [(848, 480)]
    # Cache key stays 100% backward-compatible for default 64 and for 1:1
    assert sm.canonical_resolution_key(640, ["16:9"], multiple=64) == "640@16:9"
    assert sm.canonical_resolution_key(640, ["16:9"], multiple=32) == "640@16:9%32"
    assert sm.canonical_resolution_key(640, ["1:1"], multiple=32) == "640"

    # Config parsing accepts 16/32/64 and rejects invalid multiples
    cfg = cfgmod.parse({
        "algorithm": "ldlq",
        "rules": [{"match": [""], "policy": "int8_tensorwise"}],
        "calibration": {"resolution": 640, "aspect_ratios": ["16:9"], "resolution_multiple": 32},
    })
    assert cfg.calibration["resolution_multiple"] == 32
    with pytest.raises(cfgmod.ConfigError):
        cfgmod.parse({
            "algorithm": "ldlq",
            "rules": [{"match": [""], "policy": "int8_tensorwise"}],
            "calibration": {"resolution_multiple": 24},
        })

    # tools/sampling.py applies --resolution-multiple
    ap = argparse.ArgumentParser()
    tsamp.add_sampling_overrides(ap)
    ns = ap.parse_args(["--resolution", "640", "--aspect-ratios", "16:9", "--resolution-multiple", "32"])
    samples = [{"name": "s0", "width": 1024, "height": 1024, "steps": 8, "cfg": 1.0}]
    tsamp.apply_overrides(samples, ns)
    assert (samples[0]["width"], samples[0]["height"]) == (864, 480)

    # WebUI CLI builder passes --resolution-multiple when != 64
    repo = Path(__file__).resolve().parents[1]
    bcfg = wenv.BridgeConfig(
        repo_root=repo,
        models_dir=tmp_path,
        results_dir=tmp_path / "results",
        compare_cache_dir=tmp_path / "cache",
        comfyui=tmp_path / "comfy",
    )
    argv_32 = config_cli._compare_option_args(
        bcfg, {"resolution": "640", "aspect_ratios": ["16:9"], "resolution_multiple": 32}, None
    )
    assert "--resolution-multiple" in argv_32 and "32" in argv_32
    argv_64 = config_cli._compare_option_args(
        bcfg, {"resolution": "640", "aspect_ratios": ["16:9"], "resolution_multiple": 64}, None
    )
    assert "--resolution-multiple" not in argv_64


def test_minimax_h3_presets_rich_audio_and_typography():
    import json

    from ditquant.sample_input import load_prompts

    repo = Path(__file__).resolve().parents[1]
    prompts = load_prompts(repo / "prompts" / "minimax-h3-default-32.txt")
    spec = json.loads((repo / "samples" / "minimax-h3-default-32.json").read_text(encoding="utf-8"))
    sample_prompts = [s["prompt"] for s in spec["samples"]]

    assert len(prompts) == 32
    assert len(sample_prompts) == 32
    assert set(prompts).isdisjoint(set(sample_prompts))
    assert "Hatsune Miku" in sample_prompts[0]
    for group in (prompts, sample_prompts):
        assert sum("violin" in p.lower() for p in group) >= 10
        assert sum("<d>[" in p for p in group) >= 8
        assert sum("subtitle" in p.lower() or "reading \"" in p.lower() or 'reading "' in p.lower() for p in group) >= 14
        assert sum("non_diegetic_music: N/A" not in p for p in group) >= 26


def test_resolution_multiple_persisted_in_manifests_yaml_and_hints(tmp_path: Path):
    import json

    import safetensors.torch as st
    import yaml

    from ditquant import config as cfgmod
    from ditquant import memory as memmod
    from ditquant import provenance as prov
    from ditquant import safetensors_meta as sm
    from ditquant.ptq import calibration as calmod

    prompts_file = tmp_path / "prompts.txt"
    prompts_file.write_text("a sunlit harbor\na snowy mountain\n", encoding="utf-8")
    cfg = cfgmod.parse({
        "algorithm": "ldlq",
        "scale": "mse",
        "rules": [{"match": [""], "policy": "int8_tensorwise"}],
        "calibration": {
            "mode": "global",
            "prompts": str(prompts_file),
            "steps": 8,
            "cfg": 1.0,
            "resolution": 640,
            "aspect_ratios": ["2:3", "16:9"],
            "resolution_multiple": 32,
            "frames": 39,
            "global": {"hessian_block": 256, "hessian_dtype": "corr16"},
        },
    })

    # 1. Embedded ditquant_config YAML must preserve resolution_multiple=32
    yml_text = prov.build_config_yaml(cfg)
    parsed_yml = yaml.safe_load(yml_text)
    assert parsed_yml["calibration"]["resolution_multiple"] == 32
    assert parsed_yml["calibration"]["frames"] == 39

    # 2. Bundle, AWQ, and input_amax manifests all persist resolution_multiple=32 and match _identity()
    fake_src = tmp_path / "model.safetensors"
    st.save_file({"blocks.0.attn.qkv_proj.weight": torch.zeros((64, 64), dtype=torch.bfloat16)}, str(fake_src))
    ident = calmod._identity(cfg, str(fake_src), None, {"blocks.0.attn.qkv_proj": (64, 64)})
    assert ident["resolution_multiple"] == 32

    meta = calmod._manifest(cfg, ident, {"blocks.0.attn.qkv_proj": None}, [], 2)
    assert meta["resolution_multiple"] == 32
    assert sm.hessian_settings_key_from_manifest(meta) == ident["settings_key"]
    assert calmod._manifest_matches_amax_settings(meta, ident) is True

    # Mismatched alignment multiple (64 vs 32) must be rejected by amax & AWQ verification
    meta_64 = {k: v for k, v in meta.items() if k != "resolution_multiple"}
    assert sm.hessian_settings_key_from_manifest(meta_64) != ident["settings_key"]
    assert calmod._manifest_matches_amax_settings(meta_64, ident) is False

    awq_meta = calmod._awq_manifest(cfg, ident, 2)
    awq_meta["layers"] = ["blocks.0.attn.qkv_proj"]
    assert awq_meta["resolution_multiple"] == 32
    assert calmod.verify_awq_cache(awq_meta, ident, cfgmod.calibration_settings(cfg)["awq"], {"blocks.0.attn.qkv_proj"}) is True
    awq_meta_64 = {k: v for k, v in awq_meta.items() if k != "resolution_multiple"}
    assert calmod.verify_awq_cache(awq_meta_64, ident, cfgmod.calibration_settings(cfg)["awq"], {"blocks.0.attn.qkv_proj"}) is False

    amax_p = tmp_path / "amax.json"
    calmod._save_input_amax_cache(amax_p, cfg, ident, 2, {"blocks.0.attn.qkv_proj": 4.0}, [])
    saved_amax = json.loads(amax_p.read_text(encoding="utf-8"))
    assert saved_amax["resolution_multiple"] == 32
    assert calmod._manifest_matches_amax_settings(saved_amax, ident) is True

    # 3. WebUI read_model_hints extracts resolution_multiple from checkpoint metadata
    quant_ckpt = tmp_path / "quant.safetensors"
    dq_meta = {
        "calibration": {
            "steps": 8,
            "cfg": 1.0,
            "resolution": 640,
            "aspect_ratios": ["2:3", "16:9"],
            "resolution_multiple": 32,
            "frames": 39,
            "sampler": "euler",
            "scheduler": "simple",
        }
    }
    st.save_file(
        {"w": torch.zeros((4, 4), dtype=torch.bfloat16)},
        str(quant_ckpt),
        metadata={"ditquant": json.dumps(dq_meta)},
    )
    bcfg = wenv.BridgeConfig(
        repo_root=Path(__file__).resolve().parents[1],
        models_dir=tmp_path,
        results_dir=tmp_path,
    )
    hints = wenv.read_model_hints(bcfg, [quant_ckpt.name])
    assert hints["sampling"]["resolution_multiple"] == 32
    assert hints["sampling"]["frames"] == 39

    # 4. Video activation margin scales cleanly with latent frames while preserving 1024px image value
    assert memmod._activation_margin(1024, frames=None) == 2 * memmod.GIB
    assert memmod._activation_margin(640, frames=39) > 3 * memmod._activation_margin(640, frames=None)


def test_chunked_temporal_video_metrics_matches_full_tensor():
    from tools import video_media as vmed

    g = torch.Generator().manual_seed(7)
    ref = torch.rand((37, 3, 24, 32), generator=g, dtype=torch.float16)
    cand = (ref + 0.04 * torch.randn((37, 3, 24, 32), generator=g, dtype=torch.float16)).clamp(0, 1)

    m_full = vmed.temporal_video_metrics(ref, cand, chunk_frames=100)
    m_chunk = vmed.temporal_video_metrics(ref, cand, chunk_frames=5)
    assert abs(m_full["px_temp_err"] - m_chunk["px_temp_err"]) < 1e-6
    assert abs(m_full["px_temp_psnr"] - m_chunk["px_temp_psnr"]) < 1e-5




