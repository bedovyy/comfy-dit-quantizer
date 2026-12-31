"""Unit tests for optimized evaluation tools (`_pixel_metrics`, compare_latents, compare_images, compare_weights, contact_sheet)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from ditquant.checkpoint import Writer
from ditquant.ptq.hessian import save_bundle
from ditquant.quant_type import QuantContext
from ditquant.quant_type import get as get_type
from tools import _pixel_metrics as pm
from tools import compare_images as ci
from tools import compare_latents as cl
from tools import compare_weights as cw
from tools import contact_sheet as cs


def test_pixel_engine_base_metrics_and_ref_cache_parity():
    pytest.importorskip("torchmetrics")
    torch.manual_seed(0)
    a = torch.rand(1, 3, 256, 256)
    b1 = (a + 0.03 * torch.randn_like(a)).clamp(0, 1)
    b2 = (a + 0.12 * torch.randn_like(a)).clamp(0, 1)

    keys = ("px_psnr", "px_ssim", "px_ms_ssim", "px_cos")
    eng = pm.PixelMetricEngine(keys, "cpu")
    ref = eng.encode_ref(a)

    s1_cached = eng.score(a, b1, ref=ref)
    s1_fresh = eng.score(a, b1)
    for k in keys:
        assert s1_cached[k] == pytest.approx(s1_fresh[k], rel=1e-6, abs=1e-6)

    s2_cached = eng.score(a, b2, ref=ref)
    assert s1_cached["px_psnr"] > s2_cached["px_psnr"]
    assert s1_cached["px_ms_ssim"] > s2_cached["px_ms_ssim"]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs cuda")
def test_pixel_engine_perceptual_matches_torchmetrics_and_catches_local_patch():
    pytest.importorskip("torchmetrics")
    from torchmetrics.image import (
        DeepImageStructureAndTextureSimilarity as Dists,
    )
    from torchmetrics.image import (
        LearnedPerceptualImagePatchSimilarity as Lpips,
    )

    dev = torch.device("cuda")
    keys, eng = pm.build_engine_with_fallback(pm.ALL_PIXEL_METRICS, dev)
    if "px_lpips" not in keys or "px_dists" not in keys:
        pytest.skip("perceptual weights unavailable offline")

    torch.manual_seed(7)
    a = torch.rand(1, 3, 256, 256, device=dev)
    # Uniform mild noise vs localized severe corruption in one 64x64 patch (face-like region)
    b_mild = (a + 0.05 * torch.randn_like(a)).clamp(0, 1)
    b_local = a.clone()
    b_local[:, :, 32:96, 32:96] = 1.0 - a[:, :, 32:96, 32:96]

    ref = eng.encode_ref(a)
    got_mild = eng.score(a, b_mild, ref=ref)
    got_local = eng.score(a, b_local, ref=ref)

    # Exact parity against vanilla torchmetrics LPIPS & DISTS
    with pm._allow_torchmetrics_legacy_load(), torch.inference_mode():
        tm_lp = Lpips(net_type="alex", normalize=True).to(dev).eval()
        tm_lp.net.to(dev)
        tm_di = Dists().to(dev).eval()
        ref_lp = float(tm_lp(b_mild, a))
        ref_di = float(tm_di(b_mild, a))
    assert got_mild["px_lpips"] == pytest.approx(ref_lp, abs=1e-5)
    assert got_mild["px_dists"] == pytest.approx(ref_di, abs=1e-5)

    # Localized corruption must spike px_lpips_patch strongly above global px_lpips
    assert got_local["px_lpips_patch"] > got_local["px_lpips"] * 2.0


def test_async_png_writer_writes_exact_rgb(tmp_path):
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[:16, :, 0] = 200
    arr[16:, :, 2] = 120
    t_bchw = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    t_bhwc = torch.from_numpy(arr.astype(np.float32) / 255.0).unsqueeze(0)

    p1, p2 = tmp_path / "a.png", tmp_path / "b.png"
    with pm.AsyncPngWriter(max_workers=2) as w:
        w.submit(t_bchw, p1)
        w.submit(t_bhwc, p2)

    assert np.array_equal(np.asarray(Image.open(p1)), arr)
    assert np.array_equal(np.asarray(Image.open(p2)), arr)


def test_compare_latents_images_steps_auto_saves_final_only_with_pixels_final(tmp_path, monkeypatch):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps({
            "clip": {"path": "clip.safetensors", "type": "flux"},
            "vae": {"path": "vae.safetensors"},
            "samples": [
                {"name": "s0", "prompt": "cat", "negative": "", "seed": 0, "steps": 4, "width": 64, "height": 64},
            ],
        }),
        encoding="utf-8",
    )
    img_dir = tmp_path / "imgs"
    out_json = tmp_path / "out.json"
    lat_cache = tmp_path / "lats.pt"
    decode_calls = []

    class _FakeVAE:
        def decode(self, lat):
            decode_calls.append(float(lat.flatten()[0].item()))
            v = (float(lat.flatten()[0].item()) % 5.0) * 0.15 + 0.1
            return torch.full((1, 176, 176, 3), v, dtype=torch.float32).clamp(0, 1)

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

    def fake_run_sample(model, pos, neg, s, bars=None):
        base = 1.0 if model == "orig" else 2.0
        return {st: torch.full((1, 4, 8, 8), base + 0.1 * st) for st in range(4)}

    def fake_build_metrics(keys, device):
        base = [k for k in keys if k not in pm.PERCEPTUAL_METRICS]
        return pm.build_engine_with_fallback(base, device)

    monkeypatch.setattr(cl, "ComfyEnv", _FakeEnv)
    monkeypatch.setattr(cl.inputs, "encode", lambda c, t: t)
    monkeypatch.setattr(cl, "run_sample", fake_run_sample)
    monkeypatch.setattr(cl, "_build_pixel_metrics_with_fallback", fake_build_metrics)

    rc = cl.main([
        "orig.safetensors", "q1.safetensors",
        "--input", str(spec_path),
        "--comfyui", str(tmp_path),
        "--pixels", "final",
        "--images", str(img_dir),
        "--latents", str(lat_cache),
        "--json", str(out_json),
        "-q",
    ])
    assert rc == 0
    # 2 models x 1 sample x ONLY final step (1 of 4 steps!) = 2 decodes & 2 PNGs (not 8!)
    assert len(decode_calls) == 2
    assert len(list(img_dir.glob("*.png"))) == 2
    assert lat_cache.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "sampling_sec_per_img" in payload


def test_compare_images_gpu_engine_end_to_end(tmp_path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rng = np.random.default_rng(0)
    ref = rng.integers(30, 220, size=(176, 176, 3), dtype=np.uint8)
    m1 = np.clip(ref.astype(np.int16) + rng.integers(-8, 9, size=ref.shape), 0, 255).astype(np.uint8)
    m2 = np.clip(ref.astype(np.int16) + rng.integers(-35, 36, size=ref.shape), 0, 255).astype(np.uint8)

    for step in (0, 3):
        Image.fromarray(ref).save(img_dir / f"orig__s0__s{step:03d}.png")
        Image.fromarray(m1).save(img_dir / f"good__s0__s{step:03d}.png")
        Image.fromarray(m2).save(img_dir / f"bad__s0__s{step:03d}.png")

    out_json = tmp_path / "img_res.json"
    rc = ci.main([str(img_dir), "--at", "final", "--no-perceptual", "--json", str(out_json)])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["steps"] == [3]
    by_m = {r["model"]: r for r in data["pixel_summary"]}
    assert by_m["good"]["px_psnr"] > by_m["bad"]["px_psnr"]
    has_ms = "px_ms_ssim" in by_m["good"]
    if has_ms:
        assert by_m["good"]["px_ms_ssim"] > by_m["bad"]["px_ms_ssim"]
    # Pairwise head-to-head must be populated from pixel_rows even without latent final_rows
    assert len(data["pairwise"]) == 1
    assert ("px_ms_ssim" if has_ms else "px_psnr") in data["pairwise"][0]["metrics"]
    # contact_sheet must also accept compare_images JSON directly
    sheet_png = tmp_path / "from_ci.png"
    assert cs.main([
        "--json", str(out_json), "--images", str(img_dir),
        "--worst", "1", "--sort-by", "ms_ssim" if has_ms else "psnr", "--diff", "--width", "64", "--out", str(sheet_png),
    ]) == 0
    assert sheet_png.is_file()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs cuda for comfy_kitchen")
def test_compare_weights_accounts_for_awq_pre_quant_scale(tmp_path):
    from safetensors.torch import save_file

    torch.manual_seed(3)
    w = (torch.randn(64, 128) * 0.05).to(torch.bfloat16)
    pqs = torch.linspace(0.5, 2.0, 128, dtype=torch.bfloat16)
    w_scaled = (w.float() / pqs.float()[None, :]).cuda()

    orig_path = tmp_path / "orig.safetensors"
    save_file({"blocks.0.proj.weight": w}, str(orig_path))

    nv = get_type("nvfp4")
    qt = nv.quantize(w_scaled, QuantContext(), orig_dtype=torch.bfloat16)
    ckpt_path = tmp_path / "awq_nvfp4.safetensors"
    with Writer("comfy_quant") as writer:
        writer.add_quantized("blocks.0.proj", qt, nv, extra_tensors={"pre_quant_scale": pqs})
        writer.save(ckpt_path)

    bundle_path = tmp_path / "h.safetensors"
    H = torch.eye(128, dtype=torch.float32)
    save_bundle(bundle_path, {"blocks.0.proj": H}, {"layers": ["blocks.0.proj"]}, dtype="fp32")

    out_json = tmp_path / "w_res.json"
    rc = cw.main([str(orig_path), str(bundle_path), str(ckpt_path), "--json", str(out_json)])
    assert rc == 0
    res = json.loads(out_json.read_text(encoding="utf-8"))[str(ckpt_path)]
    # Without pre_quant_scale folding, NMSE would be ~0.40+; with it, NVFP4 4/6 is ~0.006!
    assert res["mean_nmse"] < 0.02


def test_contact_sheet_worst_selection_and_diff_panel(tmp_path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for s in ("s0", "s1", "s2"):
        for m, col in (("orig", (120, 120, 120)), ("m1", (120, 140, 100))):
            Image.new("RGB", (64, 64), col).save(img_dir / f"{m}__{s}__s003.png")

    meta = {
        "reference": "orig",
        "models": [{"name": "orig", "path": "orig.st"}, {"name": "m1", "path": "m1.st"}],
        "samples": [{"name": s, "steps": 4} for s in ("s0", "s1", "s2")],
        "final_rows": [
            {"model": "m1", "sample": "s0", "snr_db": 14.0},
            {"model": "m1", "sample": "s1", "snr_db": 4.0},
            {"model": "m1", "sample": "s2", "snr_db": 9.0},
        ],
        "pixel_rows": [
            {"model": "m1", "sample": "s0", "step": 3, "px_lpips": 0.08, "px_dists": 0.03},
            {"model": "m1", "sample": "s1", "step": 3, "px_lpips": 0.42, "px_dists": 0.18},
            {"model": "m1", "sample": "s2", "step": 3, "px_lpips": 0.21, "px_dists": 0.09},
        ],
    }
    res_json = tmp_path / "results.json"
    res_json.write_text(json.dumps(meta), encoding="utf-8")

    out_png = tmp_path / "sheet.png"
    rc = cs.main([
        "--run", str(tmp_path),
        "--worst", "2",
        "--diff",
        "--width", "64",
        "--out", str(out_png),
    ])
    assert rc == 0
    im = Image.open(out_png)
    # 3 columns: orig + m1 + m1_diff = 3 * 64 = 192px wide; 2 worst rows (s1, s2)
    assert im.size == (192, 2 * (64 + cs.LABEL_H))


def test_compare_images_and_contact_sheet_accept_webp_and_mixed_formats(tmp_path):
    """compare_images and contact_sheet must transparently read lossless WebP and mixed PNG/WebP dirs."""
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rng = np.random.default_rng(1)
    ref = rng.integers(30, 220, size=(176, 176, 3), dtype=np.uint8)
    good = np.clip(ref.astype(np.int16) + rng.integers(-6, 7, size=ref.shape), 0, 255).astype(np.uint8)
    bad = np.clip(ref.astype(np.int16) + rng.integers(-30, 31, size=ref.shape), 0, 255).astype(np.uint8)

    # Mix PNG for ref and lossless WebP for candidates
    pm.save_image_atomic(ref, img_dir / "orig__s0__s003.png")
    pm.save_image_atomic(good, img_dir / "good__s0__s003.webp")
    pm.save_image_atomic(bad, img_dir / "bad__s0__s003.webp")

    out_json = tmp_path / "img_webp.json"
    rc = ci.main([str(img_dir), "--at", "final", "--no-perceptual", "--json", str(out_json)])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    by_m = {r["model"]: r for r in data["pixel_summary"]}
    assert by_m["good"]["px_psnr"] > by_m["bad"]["px_psnr"]

    sheet_png = tmp_path / "sheet_webp.png"
    assert cs.main([
        "--json", str(out_json), "--images", str(img_dir),
        "--worst", "1", "--sort-by", "psnr", "--diff", "--width", "64", "--out", str(sheet_png),
    ]) == 0
    assert sheet_png.is_file()

