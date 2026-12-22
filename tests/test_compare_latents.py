"""tools/compare_latents.py: sampling overrides, metadata inheritance, metrics."""
import json
import math
from argparse import Namespace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tools import compare_latents as cl  # noqa: E402


# -- sampling settings: the spec carries defaults, the command line may retune them --


def _args(**kw):
    base = dict(steps=None, cfg=None, sampler=None, size=None, calib_prompts=None)
    base.update(kw)
    return Namespace(**base)


def _samples():
    return [{"name": "a", "prompt": "p", "steps": 30, "cfg": 4.5,
             "sampler": "euler", "width": 1024, "height": 1024}]


def test_without_flags_the_spec_stands():
    s = cl.apply_overrides(_samples(), _args())[0]
    assert (s["steps"], s["cfg"], s["sampler"], s["width"]) == (30, 4.5, "euler", 1024)


def test_flags_retune_every_sample():
    s = cl.apply_overrides(_samples(), _args(steps=4, cfg=1.0, sampler="dpmpp_2m", size=768))[0]
    assert (s["steps"], s["cfg"], s["sampler"]) == (4, 1.0, "dpmpp_2m")
    assert (s["width"], s["height"]) == (768, 768)


def test_a_leaking_prompt_set_is_reported(tmp_path, capsys):
    calib = tmp_path / "calib.txt"
    calib.write_text("# a comment\nshared prompt\nother prompt\n", encoding="utf-8")
    samples = [{"name": "leaky", "prompt": "shared prompt"},
               {"name": "clean", "prompt": "unseen prompt"}]
    cl.check_leak(samples, str(calib))
    err = capsys.readouterr().err
    assert "1 of 2" in err and "leaky" in err and "clean" not in err


def test_a_disjoint_set_is_silent(tmp_path, capsys):
    calib = tmp_path / "calib.txt"
    calib.write_text("only this one\n", encoding="utf-8")
    cl.check_leak([{"name": "a", "prompt": "something else"}], str(calib))
    assert capsys.readouterr().err == ""


def test_no_json_flag_means_no_file():
    assert cl.result_path(Namespace(json=None)) is None


def test_an_explicit_path_is_used_verbatim(tmp_path):
    exact = tmp_path / "mine.json"
    assert cl.result_path(Namespace(json=str(exact))) == exact


def test_an_existing_file_is_not_overwritten(tmp_path):
    """Losing last week's numbers to a rerun is the failure this guards."""
    p = tmp_path / "results.json"
    p.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="--force"):
        cl.ensure_writable(p, force=False)
    cl.ensure_writable(p, force=True)  # explicit permission passes


def test_a_fresh_path_is_writable(tmp_path):
    cl.ensure_writable(tmp_path / "new.json", force=False)  # no raise


def test_the_overwrite_check_happens_before_any_work(tmp_path):
    """A refused target must fail at once, not after an hour of sampling."""
    existing = tmp_path / "taken.json"
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="--force"):
        cl.main([
            "--input", str(tmp_path / "missing.json"),   # would fail later
            "--comfyui", str(tmp_path),
            "--json", str(existing),
            "a.safetensors", "b.safetensors",
        ])


# -- a comparison inherits the model's encoder and VAE instead of repeating them --


def _write_meta(path: Path, meta: dict | None) -> Path:
    from safetensors.torch import save_file

    save_file({"w": torch.zeros(2, 2)}, str(path), metadata=meta or {})
    return path


def test_metadata_is_read_back(tmp_path):
    payload = {"calibration": {"clip": {"name": "qwen_3_4b.safetensors"},
                               "clip_type": "flux2"}}
    p = _write_meta(tmp_path / "m.safetensors", {"format": "pt",
                                                 "ditquant": json.dumps(payload)})
    assert cl.checkpoint_metadata(p)["calibration"]["clip_type"] == "flux2"


def test_a_plain_checkpoint_has_no_metadata(tmp_path):
    p = _write_meta(tmp_path / "m.safetensors", None)
    assert cl.checkpoint_metadata(p) == {}


def test_the_clip_and_vae_are_inherited_from_the_checkpoint(tmp_path):
    payload = {"calibration": {
        "clip": {"name": "qwen_3_4b.safetensors"},
        "clip_type": "flux2",
        "vae": {"name": "flux2-vae.safetensors"},
    }}
    p = _write_meta(tmp_path / "m.safetensors", {"ditquant": json.dumps(payload)})
    clip, vae = cl.inherited_model_facts([("orig", str(p)), ("q", str(p))])
    assert clip == {"path": "qwen_3_4b.safetensors", "type": "flux2"}
    assert vae == {"path": "flux2-vae.safetensors"}


def test_an_older_checkpoint_simply_inherits_nothing(tmp_path):
    p = _write_meta(tmp_path / "m.safetensors", {"format": "pt"})
    assert cl.inherited_model_facts([("orig", str(p))]) == ({}, {})


def test_the_first_checkpoint_that_knows_wins(tmp_path):
    """The reference may be unquantized; the quantized one carries the record."""
    plain = _write_meta(tmp_path / "orig.safetensors", None)
    known = _write_meta(tmp_path / "q.safetensors",
                        {"ditquant": json.dumps({"calibration": {
                            "clip": {"name": "qwen_3_06b_base.safetensors"},
                            "clip_type": "qwen_image"}})})
    clip, _ = cl.inherited_model_facts([("orig", str(plain)), ("q", str(known))])
    assert clip["type"] == "qwen_image"


# -- latent and pixel metrics --


def test_identity():
    a = torch.randn(1, 16, 1, 8, 8)
    m = cl.metrics(a, a.clone())
    assert m["mse"] == 0.0
    assert m["max"] == 0.0
    assert m["cos"] == pytest.approx(1.0, abs=1e-5)
    assert m["var_ratio"] == pytest.approx(1.0, abs=1e-5)


def test_known_offset():
    a = torch.ones(64)
    b = a + 0.5
    m = cl.metrics(a, b)
    assert m["mse"] == pytest.approx(0.25, abs=1e-6)
    assert m["mae"] == pytest.approx(0.5, abs=1e-6)
    assert m["max"] == pytest.approx(0.5, abs=1e-6)
    assert m["rel_rmse"] == pytest.approx(0.5, abs=1e-6)
    assert m["snr_db"] == pytest.approx(10.0 * math.log10(4.0), abs=1e-3)


def test_var_ratio_detects_shrinkage():
    a = torch.randn(1024)
    m = cl.metrics(a, a * 0.5)
    assert m["var_ratio"] == pytest.approx(0.25, abs=1e-4)
    assert m["rel_rmse"] == pytest.approx(0.5, abs=1e-5)


def test_outlier_pct_is_relative_to_peak():
    a = torch.zeros(1000)
    a[0] = 10.0
    b = a.clone()
    b[1] = 1.0  # 10% of the peak -> counted as an outlier
    m = cl.metrics(a, b)
    assert m["outlier_pct"] == pytest.approx(0.1, abs=1e-6)


def test_pixel_metrics_are_ordered_and_bounded():
    """The pixel block has to rank a closer image above a further one.

    Only the weight-free metrics are checked here: lpips and dists download
    pretrained weights on first use, which a test run should not depend on.
    """
    keys = ("px_psnr", "px_ssim", "px_ms_ssim", "px_cos")
    fns = cl.build_pixel_metrics(keys, "cpu")
    torch.manual_seed(0)
    a = torch.rand(1, 3, 256, 256)
    near = (a + 0.01 * torch.randn_like(a)).clamp(0, 1)
    far = (a + 0.1 * torch.randn_like(a)).clamp(0, 1)

    close = cl.pixel_metrics(a, near, fns)
    away = cl.pixel_metrics(a, far, fns)
    assert set(close) == set(keys)
    for k in ("px_psnr", "px_ssim", "px_ms_ssim", "px_cos"):
        assert close[k] > away[k], k
    assert 0.0 < away["px_ssim"] < close["px_ssim"] <= 1.0


def test_quantile_interpolation_and_edge_cases():
    assert cl._quantile([], 0.1) == 0.0
    assert cl._quantile([7.5], 0.1) == 7.5
    assert cl._quantile([10.0, 20.0, 30.0, 40.0, 50.0], 0.0) == 10.0
    assert cl._quantile([50.0, 10.0, 30.0, 40.0, 20.0], 0.5) == 30.0
    assert cl._quantile([10.0, 20.0, 30.0, 40.0, 50.0], 0.1) == pytest.approx(14.0)


def test_aggregate_and_pairwise_tail_metrics():
    final_rows = [
        {"model": "rtn", "sample": "s0", "mse": 0.1, "mae": 0.2, "max": 1.0, "rel_rmse": 0.2, "snr_db": 5.0, "cos": 0.90, "var_ratio": 0.95, "outlier_pct": 1.0},
        {"model": "rtn", "sample": "s1", "mse": 0.05, "mae": 0.1, "max": 0.5, "rel_rmse": 0.1, "snr_db": 15.0, "cos": 0.98, "var_ratio": 0.99, "outlier_pct": 0.1},
        {"model": "ldlq", "sample": "s0", "mse": 0.04, "mae": 0.1, "max": 0.4, "rel_rmse": 0.1, "snr_db": 12.0, "cos": 0.97, "var_ratio": 1.00, "outlier_pct": 0.2},
        {"model": "ldlq", "sample": "s1", "mse": 0.06, "mae": 0.12, "max": 0.6, "rel_rmse": 0.12, "snr_db": 14.0, "cos": 0.98, "var_ratio": 1.00, "outlier_pct": 0.1},
    ]
    pixel_rows = [
        {"model": "rtn", "sample": "s0", "step": 4, "px_psnr": 20.0, "px_ssim": 0.85, "px_ms_ssim": 0.80, "px_lpips": 0.15, "px_dists": 0.06},
        {"model": "rtn", "sample": "s1", "step": 4, "px_psnr": 26.0, "px_ssim": 0.95, "px_ms_ssim": 0.96, "px_lpips": 0.05, "px_dists": 0.02},
        {"model": "ldlq", "sample": "s0", "step": 4, "px_psnr": 25.0, "px_ssim": 0.93, "px_ms_ssim": 0.94, "px_lpips": 0.06, "px_dists": 0.03},
        {"model": "ldlq", "sample": "s1", "step": 4, "px_psnr": 25.5, "px_ssim": 0.94, "px_ms_ssim": 0.95, "px_lpips": 0.04, "px_dists": 0.02},
    ]
    names = ["orig", "rtn", "ldlq"]

    lat_sum = {r["model"]: r for r in cl.aggregate_latents(final_rows, names)}
    assert lat_sum["rtn"]["snr_min"] == 5.0
    assert lat_sum["rtn"]["snr_p10"] == pytest.approx(6.0)
    assert lat_sum["rtn"]["var_ratio"] == pytest.approx(0.97)
    assert lat_sum["ldlq"]["snr_min"] == 12.0

    px_keys = ["px_psnr", "px_ssim", "px_ms_ssim", "px_lpips", "px_dists"]
    px_sum = {r["model"]: r for r in cl.aggregate_pixels(pixel_rows, names, px_keys)}
    assert px_sum["rtn"]["px_lpips_max"] == 0.15
    assert px_sum["rtn"]["px_dists_max"] == 0.06
    assert px_sum["rtn"]["px_ms_ssim_min"] == 0.80
    assert px_sum["ldlq"]["px_lpips_max"] == 0.06
    assert px_sum["ldlq"]["px_ms_ssim_min"] == 0.94

    pw = cl.compute_pairwise(final_rows, pixel_rows, names)
    assert len(pw) == 1
    assert pw[0]["baseline"] == "rtn"
    assert pw[0]["model"] == "ldlq"
    m = pw[0]["metrics"]
    assert m["snr_db"]["wins"] == 1 and m["snr_db"]["n"] == 2
    assert m["snr_db"]["mean_delta"] == pytest.approx(3.0)
    assert m["px_lpips"]["wins"] == 2 and m["px_lpips"]["mean_delta"] == pytest.approx(-0.05)
    assert m["px_dists"]["wins"] == 1 and m["px_dists"]["mean_delta"] == pytest.approx(-0.015)
    assert m["px_ms_ssim"]["wins"] == 1 and m["px_ms_ssim"]["mean_delta"] == pytest.approx(0.065)
