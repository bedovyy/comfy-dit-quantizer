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
    s = cl.apply_overrides(
        _samples(), _args(steps=4, cfg=1.0, sampler="dpmpp_2m", scheduler="beta", size=768)
    )[0]
    assert (s["steps"], s["cfg"], s["sampler"], s["scheduler"]) == (4, 1.0, "dpmpp_2m", "beta")
    assert (s["width"], s["height"]) == (768, 768)


def test_compare_cache_key_scheduler_compat():
    from tools.compare_cache import sample_cache_key

    base = {"prompt": "p", "negative": "", "seed": 0, "steps": 8, "cfg": 1.0, "sampler": "euler", "width": 512, "height": 512}
    # Omitting scheduler and passing default "simple" must yield identical cache keys
    assert sample_cache_key(base) == sample_cache_key({**base, "scheduler": "simple"})
    # Non-default scheduler must isolate into a distinct cache key
    assert sample_cache_key(base) != sample_cache_key({**base, "scheduler": "beta"})


def test_compare_cache_key_attention_isolation_and_cli_parsing():
    from tools.compare_cache import normalize_attention_key, sample_cache_key

    base = {"prompt": "p", "negative": "", "seed": 0, "steps": 8, "cfg": 1.0, "sampler": "euler", "width": 512, "height": 512}
    # Default / sdpa / pytorch must remain 100% compatible with existing SDPA caches
    k_default = sample_cache_key(base)
    assert sample_cache_key(base, attention="default") == k_default
    assert sample_cache_key(base, attention="sdpa") == k_default
    assert sample_cache_key(base, attention="pytorch") == k_default
    # Non-default backends isolate into distinct cache keys; ck aliases match
    k_ck = sample_cache_key(base, attention="ck")
    k_flash = sample_cache_key(base, attention="flash")
    k_sage = sample_cache_key(base, attention="sage")
    assert len({k_default, k_ck, k_flash, k_sage}) == 4
    assert sample_cache_key(base, attention="ck_int8") == k_ck
    assert normalize_attention_key("comfy_kitchen_int8") == "ck"

    # CLI parser accepts --attention choices cleanly
    parsed = cl._build_parser().parse_args(["orig.st", "q.st", "--input", "s.json", "--attention", "ck"])
    assert parsed.attention == "ck"
    parsed_def = cl._build_parser().parse_args(["orig.st", "q.st", "--input", "s.json"])
    assert parsed_def.attention == "default"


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
    from tools import _pixel_metrics as pm

    keys, fns = pm.build_engine_with_fallback(("px_psnr", "px_ssim", "px_ms_ssim", "px_cos"), "cpu")
    torch.manual_seed(0)
    a = torch.rand(1, 3, 256, 256)
    near = (a + 0.01 * torch.randn_like(a)).clamp(0, 1)
    far = (a + 0.1 * torch.randn_like(a)).clamp(0, 1)

    close = cl.pixel_metrics(a, near, fns)
    away = cl.pixel_metrics(a, far, fns)
    assert set(close) == set(keys)
    assert {"px_psnr", "px_cos"} <= set(keys)
    for k in keys:
        assert close[k] > away[k], k
    if "px_ssim" in keys:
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
    assert lat_sum["rtn"]["snr_se"] == pytest.approx(5.0)
    assert lat_sum["rtn"]["var_ratio"] == pytest.approx(0.97)
    assert lat_sum["ldlq"]["snr_min"] == 12.0
    assert lat_sum["ldlq"]["snr_se"] == pytest.approx(1.0)

    px_keys = ["px_psnr", "px_ssim", "px_ms_ssim", "px_lpips", "px_dists"]
    px_sum = {r["model"]: r for r in cl.aggregate_pixels(pixel_rows, names, px_keys)}
    assert px_sum["rtn"]["px_lpips_max"] == 0.15
    assert px_sum["rtn"]["px_lpips_se"] == pytest.approx(0.05)
    assert px_sum["rtn"]["px_psnr_se"] == pytest.approx(3.0)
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
    assert m["snr_db"]["se_delta"] == pytest.approx(4.0)
    assert m["snr_db"]["t_stat"] == pytest.approx(0.75)
    assert m["px_lpips"]["wins"] == 2 and m["px_lpips"]["mean_delta"] == pytest.approx(-0.05)
    assert m["px_lpips"]["se_delta"] == pytest.approx(0.04)
    assert m["px_lpips"]["t_stat"] == pytest.approx(-1.25)
    assert m["px_dists"]["wins"] == 1 and m["px_dists"]["mean_delta"] == pytest.approx(-0.015)
    assert m["px_ms_ssim"]["wins"] == 1 and m["px_ms_ssim"]["mean_delta"] == pytest.approx(0.065)

    # Custom baseline flips the comparison cleanly
    pw_rev = cl.compute_pairwise(final_rows, pixel_rows, names, baseline="ldlq")
    assert len(pw_rev) == 1 and pw_rev[0]["baseline"] == "ldlq" and pw_rev[0]["model"] == "rtn"
    assert pw_rev[0]["metrics"]["snr_db"]["mean_delta"] == pytest.approx(-3.0)
    assert pw_rev[0]["metrics"]["snr_db"]["t_stat"] == pytest.approx(-0.75)


def test_pairwise_zero_variance_does_not_emit_nonfinite_t_stat(capsys):
    final_rows = [
        {"model": "a", "sample": "s0", "mse": 0.1, "mae": 0.1, "max": 0.1, "rel_rmse": 0.1, "snr_db": 10.0, "cos": 0.9, "var_ratio": 1.0, "outlier_pct": 0.0},
        {"model": "a", "sample": "s1", "mse": 0.1, "mae": 0.1, "max": 0.1, "rel_rmse": 0.1, "snr_db": 12.0, "cos": 0.9, "var_ratio": 1.0, "outlier_pct": 0.0},
        {"model": "b", "sample": "s0", "mse": 0.1, "mae": 0.1, "max": 0.1, "rel_rmse": 0.1, "snr_db": 11.0, "cos": 0.9, "var_ratio": 1.0, "outlier_pct": 0.0},
        {"model": "b", "sample": "s1", "mse": 0.1, "mae": 0.1, "max": 0.1, "rel_rmse": 0.1, "snr_db": 13.0, "cos": 0.9, "var_ratio": 1.0, "outlier_pct": 0.0},
    ]
    pw = cl.compute_pairwise(final_rows, [], ["orig", "a", "b"])
    snr = pw[0]["metrics"]["snr_db"]
    assert snr["mean_delta"] == pytest.approx(1.0)
    assert snr["se_delta"] == pytest.approx(0.0)
    assert "t_stat" not in snr
    cl.print_pairwise(pw)
    out = capsys.readouterr().out
    assert "±0.00 dB" in out


def test_symmetric_preset_names_and_legacy_aliases():
    from ditquant import sample_input as si

    expected_stems = [
        "anime-danbooru-64",
        "anime-natural-64",
        "default-64",
        "illustration-64",
        "photo-64",
        "sdxl-short-64",
    ]
    for stem in expected_stems:
        assert si.resolve_prompts_path(f"{stem}.txt").is_file()
        assert si.resolve_sample_path(f"{stem}.json").is_file()

    # Legacy filenames transparently resolve to their renamed 1:1 presets
    assert si.resolve_prompts_path("danbooru-64.txt").name == "anime-danbooru-64.txt"
    assert si.resolve_prompts_path("prompts/danbooru-64.txt").name == "anime-danbooru-64.txt"
    assert si.resolve_sample_path("dit-natural-64.json").name == "default-64.json"
    assert si.resolve_sample_path("samples/dit-natural-64.json").name == "default-64.json"
    assert si.resolve_sample_path("sdxl-mixed-64.json").name == "sdxl-short-64.json"
    assert si.resolve_sample_path("samples/sdxl-mixed-64.json").name == "sdxl-short-64.json"


def test_run_sample_reports_one_based_steps(monkeypatch):
    """0-based ComfyUI sampler callbacks (0..7) must be exported as 1-based steps (1..8)."""
    monkeypatch.setattr(cl.inputs, "empty_latent", lambda model, size: torch.zeros(1, 4, 4, 4))

    def fake_sample(model, pos, neg, latent, steps, seed, callback=None, **kwargs):
        for i in range(steps):
            callback(i, None, torch.full((1, 4, 4, 4), float(i)), steps)
        return torch.full((1, 4, 4, 4), 99.0)

    monkeypatch.setattr(cl.inputs, "sample", fake_sample)
    sample = {
        "name": "s0", "prompt": "p", "negative": "", "seed": 1,
        "steps": 8, "cfg": 1.0, "sampler": "euler", "width": 64, "height": 64,
    }
    out = cl.run_sample(None, None, None, sample)
    assert sorted(out.keys()) == [1, 2, 3, 4, 5, 6, 7, 8]
    # Final step holds the sampler return value, not the pre-denoise callback tensor.
    assert float(out[8].mean()) == pytest.approx(99.0)
    assert float(out[1].mean()) == pytest.approx(0.0)


# -- shared content-addressed compare_cache & refcount GC --


def test_compare_cache_keys_roundtrip_and_refcounts(tmp_path):
    from PIL import Image
    from tools import compare_cache as cc

    sample_a = {
        "name": "s0", "prompt": "a red fox", "negative": "blurry",
        "seed": 42, "steps": 8, "cfg": 1.0, "sampler": "euler", "width": 512, "height": 512,
    }
    sample_renamed = {**sample_a, "name": "fox-renamed"}
    sample_seed = {**sample_a, "seed": 43}
    clip_a = {"path": "/models/clip/qwen_3_06b_base.safetensors", "type": "qwen_image"}
    clip_bare = {"path": "qwen_3_06b_base.safetensors", "type": "qwen_image"}
    clip_b = {"path": "qwen_3_4b.safetensors", "type": "flux2"}

    # Renaming the sample or changing CLIP directory keeps the exact same key;
    # changing seed or CLIP changes the key.
    k_a = cc.sample_cache_key(sample_a, clip_a)
    assert k_a == cc.sample_cache_key(sample_renamed, clip_bare)
    assert k_a != cc.sample_cache_key(sample_seed, clip_a)
    assert k_a != cc.sample_cache_key(sample_a, clip_b)

    # VAE ID normalizes basename and separates PNGs from latents.
    v1 = cc.vae_cache_id({"path": "/a/b/qwen_image_vae.safetensors"})
    v2 = cc.vae_cache_id({"path": "qwen_image_vae.safetensors"})
    v3 = cc.vae_cache_id({"path": "flux2-vae.safetensors"})
    assert v1 == v2 and v1 != v3 and cc.vae_cache_id({}) == "novae"

    # Latent save/load: default keeps final step in fp32; keep_all_steps keeps every step.
    cache_dir = tmp_path / "compare_cache"
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    steps = {1: torch.ones(1, 4, 8, 8), 8: torch.full((1, 4, 8, 8), 3.25)}
    rel_lat, _ = cc.save_cached_latents(cache_dir, "aaaa1111bbbb2222", k_a, steps, keep_all_steps=False)
    loaded_final = cc.load_cached_latents(cache_dir, "aaaa1111bbbb2222", k_a)
    assert loaded_final is not None and list(loaded_final.keys()) == [8]
    assert float(loaded_final[8].mean()) == pytest.approx(3.25)
    # Requesting all steps against a final-only entry misses so caller upgrades it.
    assert cc.load_cached_latents(
        cache_dir, "aaaa1111bbbb2222", k_a, need_all_steps=True, expected_steps=2
    ) is None

    cc.save_cached_latents(cache_dir, "aaaa1111bbbb2222", k_a, steps, keep_all_steps=True)
    loaded_all = cc.load_cached_latents(
        cache_dir, "aaaa1111bbbb2222", k_a, need_all_steps=True, expected_steps=2
    )
    assert loaded_all is not None and sorted(loaded_all.keys()) == [1, 8]

    # Refcount test: Run 1 uses sample_a (shared); Run 2 uses sample_a + sample_seed.
    k_b = cc.sample_cache_key(sample_seed, clip_a)
    rel_lat_b, _ = cc.save_cached_latents(cache_dir, "aaaa1111bbbb2222", k_b, steps)
    rel_img_a = cc.image_rel_path("aaaa1111bbbb2222", v1, k_a, 8)
    rel_img_b = cc.image_rel_path("aaaa1111bbbb2222", v1, k_b, 8)
    for rel in (rel_img_a, rel_img_b):
        p = cache_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (12, 34, 56)).save(p)
    cc.update_model_meta(cache_dir, "aaaa1111bbbb2222", name="demo-model", size_bytes=1234)

    (res_dir / "run1.json").write_text(json.dumps({
        "images_storage": "cache",
        "images": {"orig": {"s0": [rel_img_a]}},
        "cache_refs": [rel_lat, rel_img_a],
    }), encoding="utf-8")
    (res_dir / "run2.json").write_text(json.dumps({
        "images_storage": "cache",
        "images": {"orig": {"s0": [rel_img_a], "s1": [rel_img_b]}},
        "cache_refs": [rel_lat, rel_img_a, rel_lat_b, rel_img_b],
    }), encoding="utf-8")

    # Deleting run2 only orphans sample_seed (k_b), keeping sample_a (k_a) shared with run1!
    prev = cc.preview_delete_orphans(res_dir, cache_dir, ["run2"])
    assert set(prev["orphan_files"]) == {rel_lat_b, rel_img_b}
    assert prev["latent_count"] == 1 and prev["image_count"] == 1
    assert prev["orphan_models"] == []

    # Deleting both runs orphans everything and marks the model unused.
    prev_both = cc.preview_delete_orphans(res_dir, cache_dir, ["run1", "run2"])
    assert set(prev_both["orphan_files"]) == {rel_lat, rel_img_a, rel_lat_b, rel_img_b}
    assert prev_both["orphan_models"] == ["aaaa1111bbbb2222"]


def test_compare_latents_full_cache_hit_skips_comfyenv_and_vae(tmp_path, monkeypatch):
    """When all latents and PNGs exist in --cache-dir, ComfyEnv must never be entered."""
    from PIL import Image
    from tools import compare_cache as cc

    from safetensors.torch import save_file

    orig_p = tmp_path / "orig.safetensors"
    cand_p = tmp_path / "cand.safetensors"
    save_file({"w": torch.zeros(2, 2)}, str(orig_p))
    save_file({"w": torch.ones(2, 2)}, str(cand_p))
    spec_p = tmp_path / "spec.json"
    sample = {
        "name": "s0", "prompt": "a red fox", "negative": "",
        "seed": 1, "steps": 4, "cfg": 1.0, "sampler": "euler", "width": 64, "height": 64,
    }
    spec_p.write_text(json.dumps({
        "clip": {"path": "qwen_3_06b_base.safetensors", "type": "qwen_image"},
        "vae": {"path": "qwen_image_vae.safetensors"},
        "samples": [sample],
    }), encoding="utf-8")

    cache_dir = tmp_path / "compare_cache"
    clip_spec = {"path": "qwen_3_06b_base.safetensors", "type": "qwen_image"}
    vae_spec = {"path": "qwen_image_vae.safetensors"}
    skey = cc.sample_cache_key(sample, clip_spec)
    vid = cc.vae_cache_id(vae_spec)

    id_orig = cc.model_cache_id(orig_p)
    id_cand = cc.model_cache_id(cand_p)
    assert id_orig != id_cand
    cc.save_cached_latents(cache_dir, id_orig, skey, {4: torch.ones(1, 4, 8, 8)})
    cc.save_cached_latents(cache_dir, id_cand, skey, {4: torch.full((1, 4, 8, 8), 1.05)})
    cc.update_model_meta(
        cache_dir, id_orig, name="orig", size_bytes=orig_p.stat().st_size,
        sample_timings={skey: {"name": "s0", "sec": 1.25, "warmup": False, "steps": 4}},
    )
    cc.update_model_meta(
        cache_dir, id_cand, name="cand", size_bytes=cand_p.stat().st_size,
        sample_timings={skey: {"name": "s0", "sec": 0.75, "warmup": False, "steps": 4}},
    )
    for mid, color in ((id_orig, (100, 120, 140)), (id_cand, (105, 122, 138))):
        img_p = cache_dir / cc.image_rel_path(mid, vid, skey, 4)
        img_p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), color).save(img_p)

    # Explode if ComfyEnv is ever constructed — proving 100% cache hit skips ComfyUI + VAE!
    def _forbid_comfy(*a, **kw):
        raise AssertionError("ComfyEnv should not be loaded on 100% cache hit")

    monkeypatch.setattr(cl, "ComfyEnv", _forbid_comfy)
    monkeypatch.setattr(
        cl,
        "_build_pixel_metrics_with_fallback",
        lambda keys, dev: (["px_psnr", "px_cos"], cl.build_pixel_metrics(["px_psnr", "px_cos"], "cpu")),
    )

    out_json = tmp_path / "run.json"
    rc = cl.main([
        str(orig_p), str(cand_p),
        "--input", str(spec_p),
        "--comfyui", str(tmp_path / "unused_comfy"),
        "--cache-dir", str(cache_dir),
        "--pixels", "final",
        "--images", "cache",
        "--json", str(out_json),
        "-q",
    ])
    assert rc == 0
    res = json.loads(out_json.read_text(encoding="utf-8"))
    assert res["images_storage"] == "cache"
    assert res["models"][0]["sha16"] == id_orig
    assert res["models"][1]["sha16"] == id_cand
    assert res["timing"]["orig"]["steady_mean_sec"] == pytest.approx(1.25)
    assert res["timing"]["cand"]["steady_mean_sec"] == pytest.approx(0.75)
    assert res["timing"]["orig"]["cached"] is True
    assert len(res["cache_refs"]) == 4  # 2 latents + 2 PNGs
    assert len(res["pixel_summary"]) == 1 and res["pixel_summary"][0]["px_psnr"] > 20.0


def test_compare_cache_persistent_sha_index_hits_and_invalidates(tmp_path, monkeypatch):
    from ditquant import provenance as prov
    from tools import compare_cache as cc

    cache_dir = tmp_path / "compare_cache"
    m1 = tmp_path / "m1.safetensors"
    m2 = tmp_path / "m2.safetensors"
    m1.write_bytes(b"alpha-checkpoint-bytes")
    m2.write_bytes(b"beta-checkpoint-bytes")

    # 1. Cold pass populates _sha_index.json and matches direct file_sha16 exactly
    ids1 = cc.resolve_model_cache_ids(cache_dir, [("orig", str(m1)), ("cand", str(m2))])
    assert (cache_dir / "_sha_index.json").is_file()
    assert ids1["orig"] == prov.file_sha16(m1)
    assert ids1["cand"] == prov.file_sha16(m2)

    # 2. Warm pass hits _sha_index.json WITHOUT calling file_sha16 at all (simulating fresh subprocess!)
    def _forbid_hash(*a, **kw):
        raise AssertionError("file_sha16 must not be called on persistent _sha_index.json hit")

    monkeypatch.setattr(prov, "file_sha16", _forbid_hash)
    ids2 = cc.resolve_model_cache_ids(
        cache_dir,
        [("orig", str(m1)), ("cand", str(m2))],
        loader_ids={"cand": "node:ComfyUI-FITQ"},
    )
    assert ids2["orig"] == ids1["orig"]
    assert ids2["cand"] == cc._mix_loader_id(ids1["cand"], "node:ComfyUI-FITQ")
    assert cc.model_cache_id(m1, cache_dir=cache_dir) == ids1["orig"]

    # _sha_index.json is invisible to list_compare_cache / GC
    listing = cc.list_compare_cache(tmp_path / "results", cache_dir)
    assert listing["models"] == []

    # 3. Modifying a file (size/mtime change) invalidates its index entry and recomputes
    monkeypatch.undo()
    m1.write_bytes(b"alpha-checkpoint-bytes-modified!")
    ids3 = cc.resolve_model_cache_ids(cache_dir, [("orig", str(m1))])
    assert ids3["orig"] != ids1["orig"]
    assert ids3["orig"] == prov.file_sha16(m1)


def test_compare_non_default_attention_logs_clearly_even_on_cache_hit(tmp_path, monkeypatch, capsys):
    """Non-default --attention must announce itself in startup logs and summary output."""
    torch = pytest.importorskip("torch")
    from tools import compare_cache as cc
    from tools import compare_latents as cl

    cache_dir = tmp_path / "compare_cache"
    orig_p = tmp_path / "orig.safetensors"
    cand_p = tmp_path / "cand.safetensors"
    orig_p.write_bytes(b"orig-ckpt-attn")
    cand_p.write_bytes(b"cand-ckpt-attn")

    sample = {
        "name": "s0", "prompt": "cat", "negative": "",
        "seed": 1, "steps": 1, "cfg": 1.0, "sampler": "euler", "scheduler": "simple",
        "width": 64, "height": 64,
    }
    spec_p = tmp_path / "spec.json"
    spec_p.write_text(json.dumps({"samples": [sample]}), encoding="utf-8")

    skey_ck = cc.sample_cache_key(sample, {}, attention="ck")
    id_orig = cc.model_cache_id(orig_p)
    id_cand = cc.model_cache_id(cand_p)
    cc.save_cached_latents(cache_dir, id_orig, skey_ck, {1: torch.ones(1, 4, 8, 8)})
    cc.save_cached_latents(cache_dir, id_cand, skey_ck, {1: torch.full((1, 4, 8, 8), 1.05)})

    def _forbid_comfy(*a, **kw):
        raise AssertionError("ComfyEnv should not be loaded on 100% cache hit")

    monkeypatch.setattr(cl, "ComfyEnv", _forbid_comfy)
    out_json = tmp_path / "run_ck.json"
    rc = cl.main([
        str(orig_p), str(cand_p),
        "--input", str(spec_p),
        "--comfyui", str(tmp_path / "unused_comfy"),
        "--cache-dir", str(cache_dir),
        "--attention", "ck",
        "--json", str(out_json),
    ])
    assert rc == 0
    captured = capsys.readouterr()
    combined = captured.out + "\n" + captured.err
    assert "[attention] non-default attention backend selected: --attention ck" in combined
    assert "[attention] non-default attention backend: ck_int8" in combined
    assert "attn=ck_int8" in captured.out
    res = json.loads(out_json.read_text(encoding="utf-8"))
    assert res["attention"] == "ck_int8"


def test_atomic_png_write_corrupt_detection_and_stale_tmp_sweep(tmp_path):
    """Atomic PNG writes leave no temp files; truncated PNGs are rejected; stale tmps prune cleanly."""
    import os
    import time

    import numpy as np
    from tools import compare_cache as cc
    from tools._pixel_metrics import AsyncPngWriter, save_png_atomic

    arr = np.full((32, 32, 3), 128, dtype=np.uint8)
    p1 = tmp_path / "a.png"
    save_png_atomic(arr, p1)
    assert cc.is_valid_png_file(p1)
    assert list(tmp_path.glob(".*.tmp.*")) == []

    p2 = tmp_path / "b.png"
    with AsyncPngWriter(max_workers=2) as w:
        w.submit(torch.full((1, 3, 32, 32), 0.5), p2)
    assert cc.is_valid_png_file(p2)
    assert list(tmp_path.glob(".*.tmp.*")) == []

    # 0-byte, non-PNG, and mid-write truncated PNG must fail validation
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    assert not cc.is_valid_png_file(empty)

    garbage = tmp_path / "garbage.png"
    garbage.write_bytes(b"not a png file at all " * 5)
    assert not cc.is_valid_png_file(garbage)

    raw = p1.read_bytes()
    trunc = tmp_path / "trunc.png"
    trunc.write_bytes(raw[: len(raw) // 2])
    assert not cc.is_valid_png_file(trunc)

    # Prune sweeps stale .*.tmp.* (>1h old) but leaves fresh active .*.tmp.* intact
    cache_dir = tmp_path / "cache"
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    mdir = cache_dir / "0123456789abcdef"
    (mdir / "images").mkdir(parents=True)
    stale_tmp = mdir / "images" / ".foo.png.tmp.999.1"
    fresh_tmp = mdir / "images" / ".bar.png.tmp.999.2"
    stale_tmp.write_bytes(b"stale")
    fresh_tmp.write_bytes(b"fresh")
    old_ts = time.time() - 7200.0
    os.utime(stale_tmp, (old_ts, old_ts))

    cc.delete_compare_cache(results_dir, cache_dir, prune_unused=True)
    assert not stale_tmp.exists()
    assert fresh_tmp.exists()


def test_compare_corrupt_cached_png_redecodes_and_heals_cache(tmp_path, monkeypatch):
    """A truncated cached PNG must trigger VAE decode, self-heal on disk, and not crash PIL."""
    from PIL import Image
    from tools import compare_cache as cc
    from tools import compare_latents as cl

    cache_dir = tmp_path / "compare_cache"
    orig_p = tmp_path / "orig.safetensors"
    cand_p = tmp_path / "cand.safetensors"
    orig_p.write_bytes(b"orig-corrupt-png")
    cand_p.write_bytes(b"cand-corrupt-png")

    sample = {
        "name": "s0", "prompt": "a dog", "negative": "",
        "seed": 1, "steps": 1, "cfg": 1.0, "sampler": "euler", "scheduler": "simple",
        "width": 64, "height": 64,
    }
    vae_spec = {"path": "fake_vae.safetensors"}
    spec_p = tmp_path / "spec.json"
    spec_p.write_text(json.dumps({"vae": vae_spec, "samples": [sample]}), encoding="utf-8")

    skey = cc.sample_cache_key(sample, {})
    vid = cc.vae_cache_id(vae_spec)
    id_orig = cc.model_cache_id(orig_p)
    id_cand = cc.model_cache_id(cand_p)
    cc.save_cached_latents(cache_dir, id_orig, skey, {1: torch.ones(1, 4, 8, 8)})
    cc.save_cached_latents(cache_dir, id_cand, skey, {1: torch.full((1, 4, 8, 8), 1.05)})

    # Valid PNG for orig, truncated/corrupt PNG for cand
    p_orig = cache_dir / cc.image_rel_path(id_orig, vid, skey, 1)
    p_cand = cache_dir / cc.image_rel_path(id_cand, vid, skey, 1)
    p_orig.parent.mkdir(parents=True, exist_ok=True)
    p_cand.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (100, 120, 140)).save(p_orig)
    p_cand.write_bytes(p_orig.read_bytes()[:40])  # truncated before IEND
    assert cc.is_valid_png_file(p_orig)
    assert not cc.is_valid_png_file(p_cand)

    decoded_calls: list[int] = []

    class _FakeVAE:
        def decode(self, lat):
            decoded_calls.append(1)
            return torch.full((1, 64, 64, 3), 0.45, dtype=torch.float32)

    class _FakeEnv:
        attention_backend = "pytorch"

        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def unload(self):
            pass

        def load_vae(self, path):
            return _FakeVAE()

    comfy_dir = tmp_path / "comfy"
    comfy_dir.mkdir()
    monkeypatch.setattr(cl, "ComfyEnv", _FakeEnv)
    monkeypatch.setattr(
        cl,
        "_build_pixel_metrics_with_fallback",
        lambda keys, dev: (["px_psnr", "px_cos"], cl.build_pixel_metrics(["px_psnr", "px_cos"], "cpu")),
    )

    out_json = tmp_path / "healed.json"
    rc = cl.main([
        str(orig_p), str(cand_p),
        "--input", str(spec_p),
        "--comfyui", str(comfy_dir),
        "--cache-dir", str(cache_dir),
        "--pixels", "final",
        "--images", "cache",
        "--json", str(out_json),
        "-q",
    ])
    assert rc == 0
    assert len(decoded_calls) == 1  # only the corrupt cand PNG was re-decoded
    assert cc.is_valid_png_file(p_cand)  # self-healed atomically on disk
    res = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(res["pixel_summary"]) == 1 and res["pixel_summary"][0]["px_psnr"] > 10.0


def test_compare_incremental_meta_timings_survive_mid_model_cancel(tmp_path, monkeypatch):
    """Per-sample meta.json writes preserve timing records if cancelled mid-model."""
    import time

    from tools import compare_cache as cc
    from tools import compare_latents as cl

    cache_dir = tmp_path / "compare_cache"
    orig_p = tmp_path / "orig.safetensors"
    cand_p = tmp_path / "cand.safetensors"
    orig_p.write_bytes(b"orig-inc-meta")
    cand_p.write_bytes(b"cand-inc-meta")

    s0 = {
        "name": "s0", "prompt": "p0", "negative": "",
        "seed": 1, "steps": 2, "cfg": 1.0, "sampler": "euler", "scheduler": "simple",
        "width": 64, "height": 64,
    }
    s1 = {**s0, "name": "s1", "prompt": "p1", "seed": 2}
    spec_p = tmp_path / "spec.json"
    spec_p.write_text(json.dumps({"samples": [s0, s1]}), encoding="utf-8")

    class _FakeEnv:
        attention_backend = "pytorch"

        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def unload(self):
            pass

        def load_diffusion_model(self, path, loader=None):
            return {"path": str(path)}

    call_log: list[str] = []
    fail_on_second = [True]

    def _fake_run_sample(model, pos, neg, s, bars):
        call_log.append(f"{Path(model['path']).stem}:{s['name']}")
        if fail_on_second[0] and s["name"] == "s1":
            raise KeyboardInterrupt("simulated cancel mid-model")
        time.sleep(0.005)
        val = 1.0 if "orig" in model["path"] else 1.05
        return {1: torch.full((1, 4, 8, 8), val), 2: torch.full((1, 4, 8, 8), val)}

    comfy_dir = tmp_path / "comfy"
    comfy_dir.mkdir()
    monkeypatch.setattr(cl, "ComfyEnv", _FakeEnv)
    monkeypatch.setattr(cl, "run_sample", _fake_run_sample)

    # First run: cancelled during orig's s1 after s0 completed
    with pytest.raises(KeyboardInterrupt):
        cl.main([
            str(orig_p), str(cand_p),
            "--input", str(spec_p),
            "--comfyui", str(comfy_dir),
            "--cache-dir", str(cache_dir),
            "-q",
        ])

    id_orig = cc.model_cache_id(orig_p)
    skey0 = cc.sample_cache_key(s0, {})
    meta_after_cancel = cc.read_model_meta(cache_dir, id_orig)
    assert skey0 in meta_after_cancel.get("samples", {})
    assert meta_after_cancel["samples"][skey0]["name"] == "s0"
    assert meta_after_cancel["samples"][skey0]["warmup"] is True

    # Second run resumes: orig:s0 must be skipped via cache, and timing combines s0 + s1
    call_log.clear()
    fail_on_second[0] = False
    out_json = tmp_path / "resumed.json"
    rc = cl.main([
        str(orig_p), str(cand_p),
        "--input", str(spec_p),
        "--comfyui", str(comfy_dir),
        "--cache-dir", str(cache_dir),
        "--json", str(out_json),
        "-q",
    ])
    assert rc == 0
    assert "orig:s0" not in call_log
    assert call_log == ["orig:s1", "cand:s0", "cand:s1"]
    res = json.loads(out_json.read_text(encoding="utf-8"))
    assert res["timing"]["orig"]["n_samples"] == 2
    assert set(res["timing"]["orig"]["per_sample"].keys()) == {"s0", "s1"}


def test_compare_webp_env_atomic_validation_and_cross_format_cache(tmp_path, monkeypatch):
    """DITQUANT_COMPARE_WEBP=1 writes lossless WebP while reusing existing PNG/WebP caches seamlessly."""
    import numpy as np
    from PIL import Image
    from tools import compare_cache as cc
    from tools._pixel_metrics import AsyncPngWriter, save_image_atomic

    monkeypatch.delenv(cc.WEBP_ENV, raising=False)
    assert cc.use_webp_images() is False
    assert cc.compare_image_ext() == ".png"

    monkeypatch.setenv(cc.WEBP_ENV, "1")
    assert cc.use_webp_images() is True
    assert cc.compare_image_ext() == ".webp"

    # Bit-exact lossless WebP save + load + structural validation
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)
    wp = tmp_path / "sample.webp"
    save_image_atomic(arr, wp)
    assert cc.is_valid_image_file(wp)
    assert np.array_equal(np.asarray(Image.open(wp).convert("RGB")), arr)

    t_loaded = cc.load_image_tensor(wp, torch.device("cpu"))
    arr_loaded = t_loaded[0].permute(1, 2, 0).mul(255.0).round().to(torch.uint8).numpy()
    assert np.array_equal(arr_loaded, arr)

    # AsyncPngWriter also writes valid lossless WebP when suffix is .webp
    wp_async = tmp_path / "async.webp"
    t_in = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with AsyncPngWriter(max_workers=2) as w:
        w.submit(t_in, wp_async)
    assert cc.is_valid_image_file(wp_async)
    assert np.array_equal(np.asarray(Image.open(wp_async).convert("RGB")), arr)

    # Reject 0-byte, garbage, truncated WebP, and PNG-bytes-in-.webp
    (tmp_path / "empty.webp").write_bytes(b"")
    assert not cc.is_valid_image_file(tmp_path / "empty.webp")

    (tmp_path / "garbage.webp").write_bytes(b"RIFF\x10\x00\x00\x00XXXX" + b"0" * 16)
    assert not cc.is_valid_image_file(tmp_path / "garbage.webp")

    raw_wp = wp.read_bytes()
    (tmp_path / "trunc.webp").write_bytes(raw_wp[: len(raw_wp) // 2])
    assert not cc.is_valid_image_file(tmp_path / "trunc.webp")

    png_p = tmp_path / "real.png"
    save_image_atomic(arr, png_p)
    wrong_ext = tmp_path / "png_inside.webp"
    wrong_ext.write_bytes(png_p.read_bytes())
    assert not cc.is_valid_image_file(wrong_ext)

    # Cross-format cache hit + preference + GC/listing for both .png and .webp
    cache_dir = tmp_path / "compare_cache"
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    mid, vid, skey = "0123456789abcdef", "aabbccdd", "112233445566"

    png_rel = cc.image_rel_path(mid, vid, skey, 7, ext=".png")
    save_image_atomic(arr, cache_dir / png_rel)

    # Even with DITQUANT_COMPARE_WEBP=1, existing cached PNG hits without re-decoding
    hit_rel, hit_path = cc.find_cached_image_rel(cache_dir, mid, vid, skey, 7)
    assert hit_rel == png_rel and hit_path == cache_dir / png_rel

    # If a WebP also exists, WebP mode prefers .webp while default mode prefers .png
    webp_rel = cc.image_rel_path(mid, vid, skey, 7, ext=".webp")
    save_image_atomic(arr, cache_dir / webp_rel)
    assert cc.find_cached_image_rel(cache_dir, mid, vid, skey, 7)[0] == webp_rel
    monkeypatch.delenv(cc.WEBP_ENV, raising=False)
    assert cc.find_cached_image_rel(cache_dir, mid, vid, skey, 7)[0] == png_rel

    # When only .webp exists, default PNG mode still hits cached .webp
    (cache_dir / png_rel).unlink()
    assert cc.find_cached_image_rel(cache_dir, mid, vid, skey, 7)[0] == webp_rel

    # list_compare_cache and prune_unused handle .webp and .png alike
    png_rel2 = cc.image_rel_path(mid, vid, skey, 8, ext=".png")
    save_image_atomic(arr, cache_dir / png_rel2)
    listing = cc.list_compare_cache(results_dir, cache_dir)
    assert listing["count"] == 1
    assert listing["models"][0]["image_count"] == 2
    assert listing["unused_files"] == 2

    pruned = cc.delete_compare_cache(results_dir, cache_dir, prune_unused=True)
    assert pruned["ok"] and pruned["deleted_files"] == 2
    assert cc.list_compare_cache(results_dir, cache_dir)["count"] == 0


def test_compare_latents_webp_env_reuses_png_and_writes_webp(tmp_path, monkeypatch):
    """With DITQUANT_COMPARE_WEBP=1, compare hits existing cached PNGs and writes new images as WebP."""
    import numpy as np
    from tools import compare_cache as cc
    from tools import compare_latents as cl
    from tools import _pixel_metrics as pm

    monkeypatch.setenv(cc.WEBP_ENV, "1")
    cache_dir = tmp_path / "compare_cache"
    orig_p = tmp_path / "orig.safetensors"
    cand_p = tmp_path / "cand.safetensors"
    orig_p.write_bytes(b"orig-webp-test")
    cand_p.write_bytes(b"cand-webp-test")

    sample = {
        "name": "s0", "prompt": "a forest", "negative": "",
        "seed": 3, "steps": 1, "cfg": 1.0, "sampler": "euler", "scheduler": "simple",
        "width": 64, "height": 64,
    }
    vae_spec = {"path": "fake_vae.safetensors"}
    spec_p = tmp_path / "spec.json"
    spec_p.write_text(json.dumps({"vae": vae_spec, "samples": [sample]}), encoding="utf-8")

    skey = cc.sample_cache_key(sample, {})
    vid = cc.vae_cache_id(vae_spec)
    id_orig = cc.model_cache_id(orig_p)
    id_cand = cc.model_cache_id(cand_p)
    cc.save_cached_latents(cache_dir, id_orig, skey, {1: torch.ones(1, 4, 8, 8)})
    cc.save_cached_latents(cache_dir, id_cand, skey, {1: torch.full((1, 4, 8, 8), 1.05)})

    # Seed orig with an older .png cache entry; leave cand uncached
    orig_png_rel = cc.image_rel_path(id_orig, vid, skey, 1, ext=".png")
    pm.save_image_atomic(np.full((64, 64, 3), 120, dtype=np.uint8), cache_dir / orig_png_rel)

    decode_calls = 0

    class _FakeVAE:
        def decode(self, lat):
            nonlocal decode_calls
            decode_calls += 1
            return torch.full((1, 64, 64, 3), 0.5, dtype=torch.float32)

    class _FakeEnv:
        attention_backend = "pytorch"

        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def load_vae(self, path):
            return _FakeVAE()

        def unload(self):
            pass

    monkeypatch.setattr(cl, "ComfyEnv", _FakeEnv)
    monkeypatch.setattr(
        cl,
        "_build_pixel_metrics_with_fallback",
        lambda keys, dev: (["px_psnr", "px_cos"], pm.PixelMetricEngine(["px_psnr", "px_cos"], dev)),
    )

    comfy_dir = tmp_path / "comfy"
    comfy_dir.mkdir()
    out_json = tmp_path / "webp_run.json"
    rc = cl.main([
        str(orig_p), str(cand_p),
        "--input", str(spec_p),
        "--comfyui", str(comfy_dir),
        "--cache-dir", str(cache_dir),
        "--pixels", "final",
        "--images", "cache",
        "--json", str(out_json),
        "-q",
    ])
    assert rc == 0
    # Only cand needed VAE decode; orig reused its cached .png
    assert decode_calls == 1
    res = json.loads(out_json.read_text(encoding="utf-8"))
    orig_img = res["images"]["orig"]["s0"][0]
    cand_img = res["images"]["cand"]["s0"][0]
    assert orig_img == orig_png_rel and orig_img.endswith(".png")
    assert cand_img.endswith(".webp")
    assert cc.is_valid_image_file(cache_dir / cand_img)
    assert orig_img in res["cache_refs"] and cand_img in res["cache_refs"]


def test_compare_resolution_and_aspect_ratio_buckets_preserve_spec_indices(tmp_path):
    """--resolution / --aspect-ratios assign buckets by original spec index (cache-invariant)."""
    from ditquant.safetensors_meta import bucket_for_prompt, resolution_buckets

    spec_p = tmp_path / "spec.json"
    spec_p.write_text(json.dumps({
        "steps": 8,
        "width": 1024,
        "height": 1024,
        "samples": [{"name": f"s{i}", "prompt": f"p{i}", "seed": i} for i in range(12)],
    }), encoding="utf-8")
    m0 = tmp_path / "orig.safetensors"
    m1 = tmp_path / "cand.safetensors"
    m0.write_bytes(b"")
    m1.write_bytes(b"")

    buckets = resolution_buckets([1024, 1536], ["1:1", "2:3", "3:2"])
    assert len(buckets) == 6

    # Full run vs --samples subset: every sample keeps the exact same (w, h)
    args_all = cl._build_parser().parse_args([
        str(m0), str(m1), "--input", str(spec_p),
        "--resolution", "1024,1536", "--aspect-ratios", "1:1,2:3,3:2",
    ])
    full_samples, *_ = cl._resolve_run_inputs(args_all)
    for i, s in enumerate(full_samples):
        assert (s["width"], s["height"]) == bucket_for_prompt(buckets, i)

    args_sub = cl._build_parser().parse_args([
        str(m0), str(m1), "--input", str(spec_p),
        "--samples", "s5,s11,s2",
        "--resolution", "1024,1536", "--aspect-ratios", "1:1,2:3,3:2",
    ])
    sub_samples, *_ = cl._resolve_run_inputs(args_sub)
    assert [(s["name"], s["width"], s["height"]) for s in sub_samples] == [
        ("s5", *bucket_for_prompt(buckets, 5)),
        ("s11", *bucket_for_prompt(buckets, 11)),
        ("s2", *bucket_for_prompt(buckets, 2)),
    ]

    # --aspect-ratios alone derives base size from spec (1024)
    args_ar_only = cl._build_parser().parse_args([
        str(m0), str(m1), "--input", str(spec_p),
        "--aspect-ratios", "1:1,2:3,3:2",
    ])
    ar_samples, *_ = cl._resolve_run_inputs(args_ar_only)
    b1024 = resolution_buckets([1024], ["1:1", "2:3", "3:2"])
    for i, s in enumerate(ar_samples):
        assert (s["width"], s["height"]) == bucket_for_prompt(b1024, i)

    # Mutual exclusion with --width / --height / --size
    args_bad = cl._build_parser().parse_args([
        str(m0), str(m1), "--input", str(spec_p),
        "--width", "1024", "--resolution", "1024,1536",
    ])
    with pytest.raises(SystemExit, match="cannot be combined"):
        cl._resolve_run_inputs(args_bad)


def test_decode_falls_back_to_tiled_on_aimdo_systemerror():
    """comfy_aimdo's ctypes log callback can wrap a CUDA OOM into SystemError."""

    class _FakeVAE:
        def __init__(self, exc):
            self.exc = exc
            self.tiled_calls = 0

        def decode(self, _lat):
            raise self.exc

        def decode_tiled(self, lat, **_kw):
            self.tiled_calls += 1
            return torch.zeros(1, 3, 8, 8)

    lat = torch.zeros(1, 4, 2, 2)
    vae_aimdo = _FakeVAE(SystemError("error return without exception set"))
    out = cl._decode(vae_aimdo, lat, torch.device("cpu"))
    assert out.shape == (1, 3, 8, 8)
    assert vae_aimdo.tiled_calls == 1
    # Latched: second call skips untiled decode directly.
    cl._decode(vae_aimdo, lat, torch.device("cpu"))
    assert vae_aimdo.tiled_calls == 2

    # Unrelated SystemError must still propagate.
    vae_other = _FakeVAE(SystemError("unrelated internal error"))
    with pytest.raises(SystemError, match="unrelated"):
        cl._decode(vae_other, lat, torch.device("cpu"))


def test_disambiguate_model_names_prefixes_colliding_parents_only(tmp_path):
    from tools import compare_cache as cc

    d_auto = tmp_path / "autotest"
    d_final = tmp_path / "final"
    d_run_a = tmp_path / "runA" / "final"
    d_run_b = tmp_path / "runB" / "final"
    for d in (d_auto, d_final, d_run_a, d_run_b):
        d.mkdir(parents=True)

    p_rtn = d_auto / "m-rtn.safetensors"
    p_auto_q = d_auto / "m-ldlq.safetensors"
    p_final_q = d_final / "m-ldlq.safetensors"
    p_orig_cand = d_auto / "orig.safetensors"
    for p in (p_rtn, p_auto_q, p_final_q, p_orig_cand):
        p.write_bytes(b"")

    got = cc.disambiguate_model_names(
        [p_rtn, p_final_q, p_auto_q, p_orig_cand], reserved={"orig"}
    )
    assert got == [
        "m-rtn",
        "final/m-ldlq",
        "autotest/m-ldlq",
        "autotest/orig",
    ]

    # Deeper collision (same immediate parent name) steps up to grandparent.
    p_a = d_run_a / "same.safetensors"
    p_b = d_run_b / "same.safetensors"
    p_a.write_bytes(b"")
    p_b.write_bytes(b"")
    assert cc.disambiguate_model_names([p_a, p_b]) == ["runA/final/same", "runB/final/same"]

    # Identical path passed twice stays short with `#2` suffix rather than expanding to root.
    assert cc.disambiguate_model_names([p_rtn, p_rtn]) == ["m-rtn", "m-rtn #2"]

    # End-to-end `_resolve_run_inputs` accepts colliding candidate filenames without error.
    spec_p = tmp_path / "spec.json"
    spec_p.write_text(json.dumps({"samples": [{"name": "s0", "prompt": "cat"}]}), encoding="utf-8")
    p_ref = tmp_path / "ref.safetensors"
    p_ref.write_bytes(b"")
    args = cl._build_parser().parse_args([
        str(p_ref), str(p_final_q), str(p_auto_q), str(p_rtn),
        "--input", str(spec_p),
    ])
    _samples, models, names, *_ = cl._resolve_run_inputs(args)
    assert names == ["orig", "final/m-ldlq", "autotest/m-ldlq", "m-rtn"]
    assert [m[0] for m in models] == names


def test_multi_input_balanced_selection_cache_invariance_and_domain_summary(tmp_path, monkeypatch):
    """Repeated --input merges specs evenly via water-filling, preserves per-file bucket cache keys, and emits domain_summary."""
    from tools import compare_cache as cc

    # 1. Water-filling balanced quotas across uneven spec lengths
    assert cl.balanced_quotas([64, 32], 50) == [25, 25]
    assert cl.balanced_quotas([64, 10], 50) == [40, 10]
    assert cl.balanced_quotas([64, 64, 64], 50) == [17, 17, 16]
    assert cl.balanced_quotas([64, 32], 120) == [64, 32]
    assert cl.balanced_quotas([64], 16) == [16]

    # 2. Multi-input load_specs preserves per-file orig_idx -> identical bucket cache keys!
    spec_a = tmp_path / "danbooru.json"
    spec_b = tmp_path / "natural.json"
    spec_a.write_text(
        json.dumps({
            "steps": 4, "width": 1024, "height": 1024,
            "samples": [{"name": f"portrait-{i:02d}", "prompt": f"anime {i}", "seed": i} for i in range(6)],
        }),
        encoding="utf-8",
    )
    spec_b.write_text(
        json.dumps({
            "steps": 4, "width": 1024, "height": 1024,
            "samples": [{"name": f"portrait-{i:02d}", "prompt": f"photo {i}", "seed": i} for i in range(4)],
        }),
        encoding="utf-8",
    )
    p_ref = tmp_path / "ref.safetensors"
    p_cand = tmp_path / "cand.safetensors"
    p_ref.write_bytes(b"ref-multi")
    p_cand.write_bytes(b"cand-multi")

    # Single-file cache key for natural portrait-01 under multi-AR buckets
    args_single = cl._build_parser().parse_args([
        str(p_ref), str(p_cand), "--input", str(spec_b),
        "--resolution", "1024,1536", "--aspect-ratios", "1:1,2:3,3:2",
    ])
    samps_single = cl._resolve_run_inputs(args_single)[0]
    key_single_b1 = cc.sample_cache_key(samps_single[1], {})

    # Multi-file run with --max-samples 5 -> balanced [3, 2]
    args_multi = cl._build_parser().parse_args([
        str(p_ref), str(p_cand),
        "--input", str(spec_a), "--input", str(spec_b),
        "--max-samples", "5",
        "--resolution", "1024,1536", "--aspect-ratios", "1:1,2:3,3:2",
    ])
    samps_multi = cl._resolve_run_inputs(args_multi)[0]
    assert [s["name"] for s in samps_multi] == [
        "danbooru/portrait-00", "danbooru/portrait-01", "danbooru/portrait-02",
        "natural/portrait-00", "natural/portrait-01",
    ]
    assert [s["source"] for s in samps_multi] == ["danbooru", "danbooru", "danbooru", "natural", "natural"]
    # Exact cache-key invariance vs single-file run!
    assert cc.sample_cache_key(samps_multi[4], {}) == key_single_b1

    # Random order also balances evenly (3 + 2)
    args_rand = cl._build_parser().parse_args([
        str(p_ref), str(p_cand),
        "--input", str(spec_a), "--input", str(spec_b),
        "--max-samples", "5", "--sample-order", "random", "--seed", "7",
    ])
    samps_rand = cl._resolve_run_inputs(args_rand)[0]
    assert sum(1 for s in samps_rand if s["source"] == "danbooru") == 3
    assert sum(1 for s in samps_rand if s["source"] == "natural") == 2

    # End-to-end compare writes `inputs` and `domain_summary` for >=2 sources
    class _FakeEnv:
        attention_backend = "pytorch"

        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def unload(self):
            pass

        def load_diffusion_model(self, path, loader=None):
            return {"path": str(path)}

    def _fake_run(model, pos, neg, s, bars):
        # Give danbooru smaller delta than natural so per-domain SNR differs cleanly
        is_ref = "ref" in model["path"]
        delta = 0.0 if is_ref else (0.05 if s.get("source") == "danbooru" else 0.25)
        t = torch.full((1, 4, 8, 8), 1.0 + delta)
        return {4: t}

    comfy_dir = tmp_path / "comfy"
    comfy_dir.mkdir()
    out_json = tmp_path / "multi_res.json"
    monkeypatch.setattr(cl, "ComfyEnv", _FakeEnv)
    monkeypatch.setattr(cl, "run_sample", _fake_run)
    rc = cl.main([
        str(p_ref), str(p_cand),
        "--input", str(spec_a), "--input", str(spec_b),
        "--max-samples", "4",
        "--comfyui", str(comfy_dir),
        "--json", str(out_json),
        "-q",
    ])
    assert rc == 0
    res = json.loads(out_json.read_text(encoding="utf-8"))
    assert res["inputs"] == ["danbooru.json", "natural.json"]
    ds = res["domain_summary"]
    assert [(d["source"], d["n_samples"]) for d in ds] == [("danbooru", 2), ("natural", 2)]
    assert ds[0]["summary"][0]["snr_db"] > ds[1]["summary"][0]["snr_db"]


