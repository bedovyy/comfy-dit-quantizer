"""Tests for two-tier runtime estimation & local timing history (`ditquant/timing.py`)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

from ditquant import timing as tm
from tools import patch_checkpoint as pc


def _write_st(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str] | None = None) -> Path:
    hdr: dict = {}
    if metadata:
        hdr["__metadata__"] = dict(metadata)
    off = 0
    chunks: list[bytes] = []
    for key, (dtype, shape, raw) in tensors.items():
        hdr[key] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    raw_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + b"".join(chunks))
    return path


def test_format_duration_and_range():
    assert tm.format_duration(0.2) == "< 1s"
    assert tm.format_duration(18.4) == "18s"
    assert tm.format_duration(130) == "2m 10s"
    assert tm.format_duration(900) == "15m"
    assert tm.format_duration(4500) == "1h 15m"
    assert tm.format_range(16.0, 22.0, 18.0, "calibrated") == "~18s"
    assert "–" in tm.format_range(10.0, 40.0, 20.0, "rough")


def test_patch_time_estimate_cold_and_calibrated(tmp_path):
    hpath = tmp_path / "timing_history.json"

    # Cold start: 20 GiB checkpoint streaming is rough, slow, and prompts confirm_save
    cold = tm.estimate_patch_time(
        est_output_bytes=20 * tm.GIB,
        downcast_f32_bytes=128 * tm.MIB,
        awq_inject_layers=64,
        has_changes=True,
        history_path=hpath,
    )
    assert cold.confidence == "rough"
    assert cold.slow is True
    assert cold.confirm_save is True
    assert {s.name for s in cold.stages} == {"io", "downcast", "awq_inject"}
    assert cold.low_s < cold.mid_s < cold.high_s

    # Record measured fast NVMe (~2000 MB/s) + downcast (~1500 MB/s) -> narrows & speeds up!
    tm.record_disk_io(2 * tm.GIB, 1.0, kind="copy", history_path=hpath)
    tm.record_disk_io(2 * tm.GIB, 1.0, kind="copy", history_path=hpath)
    tm.record_downcast(128 * tm.MIB, 0.08, history_path=hpath)

    cal = tm.estimate_patch_time(
        est_output_bytes=20 * tm.GIB,
        downcast_f32_bytes=128 * tm.MIB,
        has_changes=True,
        history_path=hpath,
    )
    assert cal.confidence == "calibrated"
    assert cal.mid_s < cold.mid_s * 0.4
    assert "disk I/O history" in cal.source

    # Even a small checkpoint triggers confirm_save when AWQ input_scale inject is present
    small_awq = tm.estimate_patch_time(
        est_output_bytes=64 * tm.MIB,
        awq_inject_layers=12,
        has_changes=True,
        history_path=hpath,
    )
    assert small_awq.confirm_save is True


def test_quantize_time_estimate_modes_caches_and_history(tmp_path):
    hpath = tmp_path / "timing_history.json"
    common = dict(
        model_bytes=16 * tm.GIB,
        total_params=8_000_000_000,
        sum_k3=1e12,
        n_passes=2,
        n_blocks=30,
        n_prompts=32,
        steps=8,
        cfg_val=1.0,
        resolution=1024,
        has_nvfp4=True,
        gpu_name="NVIDIA GeForce RTX 5090",
        vram_free_bytes=28 * tm.GIB,
        vram_total_bytes=32 * tm.GIB,
        source_sha="deadbeef00112233",
        history_path=hpath,
    )

    # 1. Global LDLQ miss vs hit
    est_miss = tm.estimate_quantize_time(
        mode="global", algorithm="ldlq", needs_hessian=True, hessian_cached=False, **common
    )
    est_hit = tm.estimate_quantize_time(
        mode="global", algorithm="ldlq", needs_hessian=True, hessian_cached=True, **common
    )
    assert est_miss.confidence == "rough"
    assert est_miss.mid_s > est_hit.mid_s * 3.0
    assert any(s.name == "calibration" for s in est_miss.stages)
    assert not any(s.name == "calibration" for s in est_hit.stages)

    # 2. Global LDLQ cache hit + AWQ miss triggers separate awq_pass; AWQ hit skips it
    est_awq_miss = tm.estimate_quantize_time(
        mode="global", algorithm="ldlq", needs_hessian=True, hessian_cached=True,
        uses_awq=True, awq_cached=False, **common
    )
    est_awq_hit = tm.estimate_quantize_time(
        mode="global", algorithm="ldlq", needs_hessian=True, hessian_cached=True,
        uses_awq=True, awq_cached=True, **common
    )
    assert any(s.name == "awq_pass" for s in est_awq_miss.stages)
    assert not any(s.name == "awq_pass" for s in est_awq_hit.stages)
    assert est_awq_miss.mid_s > est_awq_hit.mid_s

    # 3. Sequential GPTAQ overflow sharply increases estimate and adds warning note
    est_gptaq_ok = tm.estimate_quantize_time(
        mode="sequential", algorithm="gptaq", needs_hessian=True, per_block=4, gptaq_overflow=False, **common
    )
    est_gptaq_ovf = tm.estimate_quantize_time(
        mode="sequential", algorithm="gptaq", needs_hessian=True, per_block=4, gptaq_overflow=True, **common
    )
    assert est_gptaq_ovf.mid_s > est_gptaq_ok.mid_s * 4.0
    assert any("max_ram_gb" in n for n in est_gptaq_ovf.notes)

    # 4. Recording real calibration forward step calibrates future estimates for this SHA
    tm.record_forward_step(
        model_bytes=16 * tm.GIB,
        resolution=1024,
        sec_per_step=1.25,
        source_sha="deadbeef00112233",
        offload=False,
        phase="calib",
        history_path=hpath,
    )
    tm.record_quant_solver(
        algorithm="ldlq", fmt_family="nvfp4", total_params=8_000_000_000, elapsed_s=40.0, history_path=hpath
    )
    tm.record_disk_io(8 * tm.GIB, 4.0, kind="write", history_path=hpath)

    est_cal = tm.estimate_quantize_time(
        mode="global", algorithm="ldlq", needs_hessian=True, hessian_cached=False, **common
    )
    assert est_cal.confidence == "calibrated"
    assert "model history" in est_cal.source
    # 32p * 8s * 2 passes * 1.25s = 640s calibration stage
    cal_st = next(s for s in est_cal.stages if s.name == "calibration")
    assert 600.0 <= cal_st.mid_s <= 700.0


def test_compare_time_estimate_cache_hits_and_results_fallback(tmp_path):
    hpath = tmp_path / "timing_history.json"
    res_dir = tmp_path / "results"
    res_dir.mkdir()

    # Seed one existing saved compare result JSON -> fallback picks up exact steady_sec_per_img!
    (res_dir / "20261226-demo.json").write_text(
        json.dumps({
            "models": [{"name": "orig", "sha16": "aaaa1111bbbb2222"}],
            "samples": [{"name": "s0", "steps": 8, "width": 1024, "height": 1024, "cfg": 1.0}],
            "timing": {"orig": {"steady_sec_per_img": 4.0}},
        }),
        encoding="utf-8",
    )

    est_uncached = tm.estimate_compare_time(
        models=[
            {"name": "orig", "sha16": "aaaa1111bbbb2222", "size_bytes": 4 * tm.GIB, "uncached_samples": 16, "cached_samples": 0, "steps": 8, "width": 1024, "height": 1024, "cfg": 1.0},
            {"name": "cand", "sha16": "cccc3333dddd4444", "size_bytes": 2 * tm.GIB, "uncached_samples": 16, "cached_samples": 0, "steps": 8, "width": 1024, "height": 1024, "cfg": 1.0},
        ],
        results_dir=res_dir,
        history_path=hpath,
    )
    assert est_uncached.confidence == "partial"  # orig calibrated from results/*.json, cand rough

    # All samples cached -> near-instant, calibrated
    est_cached = tm.estimate_compare_time(
        models=[
            {"name": "orig", "sha16": "aaaa1111bbbb2222", "size_bytes": 4 * tm.GIB, "uncached_samples": 0, "cached_samples": 16, "steps": 8, "width": 1024, "height": 1024, "cfg": 1.0},
            {"name": "cand", "sha16": "cccc3333dddd4444", "size_bytes": 2 * tm.GIB, "uncached_samples": 0, "cached_samples": 16, "steps": 8, "width": 1024, "height": 1024, "cfg": 1.0},
        ],
        results_dir=res_dir,
        history_path=hpath,
    )
    assert est_cached.confidence == "calibrated"
    assert est_cached.mid_s < est_uncached.mid_s * 0.25

    # record_compare_model cross-pollinates into forward_by_sha for quantize too!
    tm.record_compare_model(
        model_name="cand",
        model_bytes=2 * tm.GIB,
        steady_sec_per_img=2.4,
        steps=8,
        width=1024,
        height=1024,
        cfg=1.0,
        model_sha="cccc3333dddd4444",
        offload=False,
        history_path=hpath,
    )
    est_both = tm.estimate_compare_time(
        models=[
            {"name": "orig", "sha16": "aaaa1111bbbb2222", "size_bytes": 4 * tm.GIB, "uncached_samples": 8, "cached_samples": 0, "steps": 8, "width": 1024, "height": 1024, "cfg": 1.0},
            {"name": "cand", "sha16": "cccc3333dddd4444", "size_bytes": 2 * tm.GIB, "uncached_samples": 8, "cached_samples": 0, "steps": 8, "width": 1024, "height": 1024, "cfg": 1.0},
        ],
        results_dir=res_dir,
        history_path=hpath,
    )
    assert est_both.confidence == "calibrated"


def test_patch_plan_and_dry_run_include_timing(tmp_path, capsys):
    cq = json.dumps({"format": "nvfp4"}).encode("utf-8")
    src = _write_st(
        tmp_path / "m.safetensors",
        {
            "blocks.0.q.weight": ("U8", [16, 16], bytes(256)),
            "blocks.0.q.weight_scale": ("F8_E4M3", [16, 2], bytes(32)),
            "blocks.0.q.weight_scale_2": ("F32", [1], struct.pack("<f", 0.2)),
            "blocks.0.q.comfy_quant": ("U8", [len(cq)], cq),
        },
    )
    plan = pc.plan_patch(src, [{"op": "full_precision_mm", "value": True}])
    assert "timing" in plan and "display" in plan["timing"]

    assert pc.main([str(src), "--full-precision-mm", "true", "--dry-run"]) == 0
    assert "time est:" in capsys.readouterr().out


def test_cli_validate_only_includes_timing_block(tmp_path, capsys):
    from ditquant import cli as dq_cli

    src = _write_st(
        tmp_path / "toy.safetensors",
        {"blocks.0.attn.q.weight": ("BF16", [16, 32], bytes(16 * 32 * 2))},
    )
    rc = dq_cli.main(["configs/all-int8-convrot.yaml", str(src), "--validate-only"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["ok"] is True
    assert "timing" in out and out["timing"]["display"]
    assert any(s["name"] == "quantize" for s in out["timing"]["stages"])

