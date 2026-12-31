"""Regression tests for fixes from the static analysis audit."""
from __future__ import annotations

import http.client
import json
import math
import os
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ditquant.config import ConfigError
from ditquant.config import load as load_config
from ditquant.metrics import measure, measure_async, resolve_metrics, weighted
from ditquant.ptq import cumulative
from ditquant.ptq.algo.base import (
    _damped_cholesky,
    _damped_cholesky_block_diag,
    hessian_factor,
    hessian_factor_block_diag,
)
from ditquant.ptq.algo.gptaq import GPTAQ, _objectives_pair, objective
from ditquant.ptq.block_diag import (
    BlockDiagHessian,
    DiagHessian,
    project_dense_to_block_diag,
)
from ditquant.ptq.dedup import _tensor_probe
from ditquant.ptq.hessian import write_tril_fp32
from ditquant.ptq.hooks import override_linear_weights
from ditquant.ptq.stages import _tensor_fingerprint
from ditquant.scale import mse as mse_scale
from ditquant.streaming import StreamingSafetensorsWriter


def test_negative_and_nonfinite_hessian_diagonals_raise():
    neg = -torch.eye(8, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="negative"):
        hessian_factor(neg, damp=0.01)
    with pytest.raises(RuntimeError, match="negative"):
        _damped_cholesky(neg, damp=0.01, tries=3)

    nan_h = torch.full((8, 8), float("nan"), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="non-finite"):
        _damped_cholesky(nan_h, damp=0.01, tries=3)

    bd_neg = BlockDiagHessian(-torch.eye(4).unsqueeze(0), None, 4, 4)
    with pytest.raises(RuntimeError, match="negative"):
        _damped_cholesky_block_diag(bd_neg, damp=0.01, tries=3)
    with pytest.raises(RuntimeError, match="negative"):
        hessian_factor_block_diag(bd_neg, damp=0.01, tries=3)


def test_cumulative_merge_2d_dense_fp16_promotes_to_fp32():
    # Two FP16 matrices summing to 80000 (> FP16 max 65504) must not overflow to inf.
    a = torch.full((4, 4), 40000.0, dtype=torch.float16)
    b = torch.full((4, 4), 40000.0, dtype=torch.float16)
    merged = cumulative.merge({"l0": a}, {"l0": b})
    out = merged["l0"]
    assert out.dtype == torch.float32
    assert bool(torch.isfinite(out).all())
    assert torch.allclose(out, torch.full((4, 4), 80000.0))


def test_scale_mse_ignores_overflowing_hessian_candidate_instead_of_picking_it():
    # Build a weight & huge Hessian where small ratio overflows one candidate (mocked via quant_dequant).
    w = torch.randn(4, 8, dtype=torch.float32)
    H = torch.eye(8, dtype=torch.float32) * 1e6

    call_idx = {"i": 0}

    def qd(wt: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        idx = call_idx["i"]
        call_idx["i"] += 1
        out = (wt / s.clamp_min(1e-8)).round().clamp(-127, 127) * s
        if idx == 0:
            # Make candidate 0 produce Inf on row 0 only; must NOT be chosen by argmin!
            out = out.clone()
            out[0, 0] = float("inf")
        return out

    s = mse_scale(w, 127.0, qd, dim=1, H=H)
    base = w.abs().amax(dim=1) / 127.0
    # Candidate 0 has ratio 0.50; row 0 must NOT pick ratio 0.50!
    assert not torch.isclose(s[0], base[0] * 0.50, rtol=1e-4)
    assert bool(torch.isfinite(s).all())


def test_tensor_probe_detects_middle_inplace_mutation():
    x = torch.zeros(32, 64, dtype=torch.float32)
    p0 = _tensor_probe(x)
    # Mutate strictly in the middle of the tensor (far from first/last 8 elements).
    mid_idx = (x.numel() // 15) * 7
    x.reshape(-1)[mid_idx] = 42.0
    p1 = _tensor_probe(x)
    assert not torch.equal(p0, p1)


def test_gptaq_rejects_block_diag_and_pair_objective_matches():
    w = torch.randn(8, 16)
    bd = BlockDiagHessian(torch.eye(8).unsqueeze(0).repeat(2, 1, 1), None, 8, 16)
    dg = DiagHessian(torch.ones(16))
    algo = GPTAQ(damp=0.01)
    with pytest.raises(ValueError, match="full dense Hessian"):
        algo.prepare(w, bd, extra={"dXXT": torch.zeros(16, 16)})
    with pytest.raises(ValueError, match="full dense Hessian"):
        algo.prepare(w, dg, extra={"dXXT": torch.zeros(16, 16)})

    H = torch.randn(16, 16)
    H = H.T @ H + torch.eye(16)
    dXXT = torch.randn(16, 16) * 0.1
    plain = w + torch.randn_like(w) * 0.05
    fixed = w + torch.randn_like(w) * 0.03
    p_obj, f_obj = _objectives_pair(w.float(), plain, fixed, H, dXXT)
    assert p_obj == pytest.approx(objective(w, plain, H, dXXT), rel=1e-5, abs=1e-5)
    assert f_obj == pytest.approx(objective(w, fixed, H, dXXT), rel=1e-5, abs=1e-5)


def test_write_tril_fp32_rejects_nonfinite_for_fp16(tmp_path: Path):
    dst = tmp_path / "bad.safetensors"
    v = torch.tensor([1.0, float("inf"), 2.0], dtype=torch.float32)
    with StreamingSafetensorsWriter(dst, async_write=False) as w:
        with pytest.raises(ValueError, match="non-finite"):
            write_tril_fp32(w, "l0", v, dtype="fp16", k=2)
    with StreamingSafetensorsWriter(dst, async_write=False) as w:
        with pytest.raises(ValueError, match="non-finite"):
            write_tril_fp32(w, "l0", v, dtype="fp16", k=2, block_size=2)


def test_nvfp4_freeze_rejects_nonfinite_weights():
    from ditquant.quant_type.base import QuantContext
    from ditquant.quant_type.nvfp4 import NVFP4

    qt = NVFP4()
    ctx = QuantContext(scale="amax", algorithm="rtn", options={})
    w_nan = torch.zeros(16, 16, dtype=torch.float32)
    w_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        qt.freeze(w_nan, ctx)
    w_inf = torch.zeros(16, 16, dtype=torch.float32)
    w_inf[0, 0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        qt.freeze(w_inf, ctx)


def test_metrics_chunked_weighted_matches_dense_reference():
    # Exceed CHUNK=4096 rows to exercise multi-chunk H-weighted accumulation.
    torch.manual_seed(0)
    orig = torch.randn(4500, 16, dtype=torch.bfloat16)
    deq = orig + torch.randn(4500, 16, dtype=torch.bfloat16) * 0.05
    A = torch.randn(16, 16)
    H = A.T @ A + torch.eye(16)

    w_f = orig.float()
    d_f = w_f - deq.float()
    ref_num = float(torch.sum((d_f @ H) * d_f))
    ref_den = float(torch.sum((w_f @ H) * w_f))
    ref_werr = math.sqrt(ref_num / ref_den)

    assert weighted(orig, deq, H) == pytest.approx(ref_werr, rel=1e-5)
    m_sync = measure(orig, deq, 8.0, H=H)
    _, m_async = resolve_metrics([("l0", measure_async(orig, deq, 8.0, H=H))])[0]
    assert m_sync.w_err == pytest.approx(ref_werr, rel=1e-5)
    assert m_async.w_err == pytest.approx(ref_werr, rel=1e-5)


def test_project_dense_to_block_diag_slices_before_fp32_cast():
    H = torch.randn(12, 12, dtype=torch.float16)
    H = 0.5 * (H + H.T)
    bd = project_dense_to_block_diag(H, 4)
    assert bd.blocks.dtype == torch.float32
    assert bd.blocks.shape == (3, 4, 4)
    for i in range(3):
        assert torch.equal(bd.blocks[i], H[i * 4 : (i + 1) * 4, i * 4 : (i + 1) * 4].float())


def test_override_linear_weights_avoids_instance_forward_cycle():
    lin = torch.nn.Linear(4, 4, bias=False)
    assert "forward" not in lin.__dict__
    orig_w = lin.weight.detach().clone()
    with override_linear_weights({"l": lin}, {"l": orig_w}):
        assert "forward" in lin.__dict__
        _ = lin(torch.randn(2, 4))
    assert "forward" not in lin.__dict__


def test_streaming_writer_rejects_duplicate_key(tmp_path: Path):
    dst = tmp_path / "dup.safetensors"
    with StreamingSafetensorsWriter(dst, async_write=False) as w:
        w.write_tensor("a", torch.zeros(2, 2))
        with pytest.raises(ValueError, match="duplicate tensor key"):
            w.write_tensor("a", torch.ones(2, 2))


def test_config_load_non_mapping_raises_config_error(tmp_path: Path):
    p = tmp_path / "list.yaml"
    p.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(p)


def test_stage_probe_fingerprint_batched_scalars():
    x = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    fp1 = _tensor_fingerprint(x)
    x[4, 4] += 5.0
    fp2 = _tensor_fingerprint(x)
    assert fp1[:4] == fp2[:4]
    assert fp1[4:] != fp2[4:]


def test_sequential_mode_enforces_requantize_guard(tmp_path: Path):
    from ditquant.config import parse
    from ditquant.pipeline import run

    # Create a tiny already-quantized safetensors file (has _quantization_metadata)
    src = tmp_path / "already_quant.safetensors"
    with StreamingSafetensorsWriter(src, async_write=False) as w:
        w.write_tensor("layers.0.proj.weight", torch.zeros(4, 4, dtype=torch.bfloat16))
        w.finalize(metadata={"_quantization_metadata": json.dumps({"layers": {"layers.0.proj": {"format": "int8_tensorwise"}}})})

    cfg = parse({
        "algorithm": "ldlq",
        "rules": [{"match": [""], "policy": "int8_tensorwise"}],
        "calibration": {"mode": "sequential", "clip": {"path": "dummy.safetensors"}},
    })
    with pytest.raises(ConfigError, match="already quantized"):
        run(cfg, [str(src)], str(tmp_path / "out.safetensors"), requantize=False, quiet=True)


def test_plan_mixed_feasibility_demotion_and_multihop_push_next():
    from tools.plan_mixed import allocate_profile

    # 1. Step 1 free-speed promotes all layers to bf16 (16 bpw), exceeding target_bpw=9.0 -> must demote!
    rows_dem = [
        {
            "layer": "blk.0.cheap",
            "N": 10, "K": 100, "numel": 1000,
            "ms": {"bf16": 0.10, "int8_tensorwise": 0.12},
            "bits": {"bf16": 16.0, "int8_tensorwise": 8.0},
            "score": {"bf16": 0.0, "int8_tensorwise": 1.0},
        },
        {
            "layer": "blk.1.sensitive",
            "N": 10, "K": 100, "numel": 1000,
            "ms": {"bf16": 0.10, "int8_tensorwise": 0.12},
            "bits": {"bf16": 16.0, "int8_tensorwise": 8.0},
            "score": {"bf16": 0.0, "int8_tensorwise": 100.0},
        },
    ]
    alloc, summary = allocate_profile(rows_dem, profile="quality", max_slowdown=0.0, target_bpw=12.0)
    assert summary["achieved_quant_bpw"] <= 12.0 + 1e-6
    assert alloc["blk.1.sensitive"] == "bf16"
    assert alloc["blk.0.cheap"] == "int8_tensorwise"

    # 2. Multi-hop _push_next: int8 score >= low4 score (dgain <= 0), must still consider bf16 (score=0)!
    rows_hop = [
        {
            "layer": "blk.0.weird",
            "N": 10, "K": 100, "numel": 1000,
            "ms": {"nvfp4": 0.50, "int8_tensorwise": 0.80, "bf16": 0.60},
            "bits": {"nvfp4": 4.5, "int8_tensorwise": 8.0, "bf16": 16.0},
            "score": {"nvfp4": 50.0, "int8_tensorwise": 55.0, "bf16": 0.0},
        },
        {
            "layer": "blk.1.big",
            "N": 10, "K": 100, "numel": 1000,
            "ms": {"nvfp4": 4.50, "int8_tensorwise": 6.00, "bf16": 10.00},
            "bits": {"nvfp4": 4.5, "int8_tensorwise": 8.0, "bf16": 16.0},
            "score": {"nvfp4": 1.0, "int8_tensorwise": 0.5, "bf16": 0.0},
        },
    ]
    alloc_h, _ = allocate_profile(rows_hop, profile="speed", max_slowdown=0.05, nvfp4_fast_matmul=True)
    # 5% of 5.0ms = +0.25ms -> blk.0.weird (+0.10ms to bf16) must promote directly to bf16!
    assert alloc_h["blk.0.weird"] == "bf16"

    # 3. Non-monotonic demotion (bf16 faster than nvfp4) raises used_ms above base_fast_ms:
    # budget_ms must update to the feasible baseline so Step 2 can still promote a sensitive small layer.
    rows_nm = [
        # Large layer where bf16 is faster than nvfp4 -> Step 1 free-promotes to bf16,
        # but target_bpw forces demotion to nvfp4 (raising latency 0.50 -> 1.00 ms).
        {
            "layer": "blk.0.large_nm",
            "N": 100, "K": 100, "numel": 10000,
            "ms": {"nvfp4": 1.00, "int8_tensorwise": 1.10, "bf16": 0.50},
            "bits": {"nvfp4": 4.5, "int8_tensorwise": 8.0, "bf16": 16.0},
            "score": {"nvfp4": 1.0, "int8_tensorwise": 0.5, "bf16": 0.0},
        },
        # Small sensitive layer: fits both remaining bit budget and 5% slowdown of feasible 2.0ms baseline.
        {
            "layer": "blk.1.small_sens",
            "N": 10, "K": 10, "numel": 100,
            "ms": {"nvfp4": 1.00, "int8_tensorwise": 1.05, "bf16": 1.08},
            "bits": {"nvfp4": 4.5, "int8_tensorwise": 8.0, "bf16": 16.0},
            "score": {"nvfp4": 100.0, "int8_tensorwise": 10.0, "bf16": 0.0},
        },
    ]
    alloc_nm, sum_nm = allocate_profile(
        rows_nm, profile="speed", max_slowdown=0.05, nvfp4_fast_matmul=True, target_bpw=5.0
    )
    assert sum_nm["achieved_quant_bpw"] <= 5.0 + 1e-6
    assert alloc_nm["blk.0.large_nm"] == "nvfp4"
    assert alloc_nm["blk.1.small_sens"] == "bf16"


def test_windows_signal_proc_uses_ctrl_break_then_force_taskkill(monkeypatch):
    from webui import jobs as jobs_mod

    events: list[tuple] = []

    class _FakeProc:
        pid = 4321

        def poll(self):
            return None

        def send_signal(self, sig):
            events.append(("send_signal", sig))

        def terminate(self):
            events.append(("terminate",))

        def kill(self):
            events.append(("kill",))

    def _fake_run(cmd, **_kw):
        events.append(("run", cmd))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(jobs_mod.os, "name", "nt")
    monkeypatch.setattr(jobs_mod.signal, "CTRL_BREAK_EVENT", 1, raising=False)
    monkeypatch.setattr(jobs_mod.subprocess, "run", _fake_run)

    proc = _FakeProc()
    # force=False sends CTRL_BREAK_EVENT and does NOT call terminate() (would orphan children!)
    jobs_mod.JobManager._signal_proc(proc, force=False)
    assert events == [("send_signal", 1)]

    # force=True kills the entire tree via taskkill /F /T /PID
    events.clear()
    jobs_mod.JobManager._signal_proc(proc, force=True)
    assert events == [("run", ["taskkill", "/F", "/T", "/PID", "4321"])]

    # When CTRL_BREAK_EVENT raises OSError, falls back to taskkill /F /T (not parent-only terminate)
    events.clear()

    def _fail_sig(_sig):
        raise OSError("no console")

    proc.send_signal = _fail_sig
    jobs_mod.JobManager._signal_proc(proc, force=False)
    assert events == [("run", ["taskkill", "/F", "/T", "/PID", "4321"])]


def test_compare_latents_aggregate_preserves_neg_inf_and_counts_nonfinite():
    from tools.compare_latents import aggregate_latents

    rows = [
        {"model": "cand", "mse": 0.01, "mae": 0.05, "max": 0.2, "rel_rmse": 0.1, "snr_db": 20.0, "cos": 0.99, "var_ratio": 1.0, "outlier_pct": 0.0},
        {"model": "cand", "mse": 0.0, "mae": 0.0, "max": 0.0, "rel_rmse": 0.0, "snr_db": float("inf"), "cos": 1.0, "var_ratio": 1.0, "outlier_pct": 0.0},
        {"model": "cand", "mse": float("inf"), "mae": float("inf"), "max": float("inf"), "rel_rmse": float("inf"), "snr_db": float("-inf"), "cos": 0.0, "var_ratio": 1.0, "outlier_pct": 100.0},
    ]
    agg = aggregate_latents(rows, ["orig", "cand"])
    assert len(agg) == 1
    assert agg[0]["snr_min"] == float("-inf")
    assert agg[0]["nonfinite_samples"] == 1


def test_compare_cache_concurrent_meta_and_min_age(tmp_path: Path):
    from tools import compare_cache as cc

    cache_dir = tmp_path / "cache"
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    sha = "0123456789abcdef"

    # Concurrent threads updating distinct samples must not lose updates.
    errs: list[Exception] = []

    def worker(i: int) -> None:
        try:
            cc.update_model_meta(cache_dir, sha, name="m", sample_timings={f"k{i:02d}": {"sec": float(i)}})
        except Exception as exc:
            errs.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs
    meta = cc.read_model_meta(cache_dir, sha)
    assert len(meta["samples"]) == 12

    # min_age_sec skips freshly written unreferenced files while pruning old ones.
    lat_dir = cache_dir / sha / "latents"
    lat_dir.mkdir(parents=True, exist_ok=True)
    old_f = lat_dir / "old.safetensors"
    new_f = lat_dir / "new.safetensors"
    old_f.write_bytes(b"old")
    new_f.write_bytes(b"new")
    old_ts = time.time() - 300.0
    os.utime(old_f, (old_ts, old_ts))

    cc.delete_compare_cache(results_dir, cache_dir, prune_unused=True, min_age_sec=60.0)
    assert not old_f.exists()
    assert new_f.exists()


def test_webui_dns_rebinding_host_guard_and_active_compare_prune_block(tmp_path: Path, monkeypatch):
    from webui import server as srv_mod

    (tmp_path / "configs").mkdir()
    (tmp_path / "prompts").mkdir()
    (tmp_path / "samples").mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / "hessians").mkdir()
    (tmp_path / "compare_cache").mkdir()
    (tmp_path / "user").mkdir()

    cfg = srv_mod.bridge.BridgeConfig(
        repo_root=tmp_path,
        models_dir=tmp_path / "models",
        results_dir=tmp_path / "results",
        comfyui=None,
        work_dir=tmp_path,
        user_dir=tmp_path / "user",
        hessians_dir=tmp_path / "hessians",
        compare_cache_dir=tmp_path / "compare_cache",
    )
    monkeypatch.setattr(srv_mod, "_bridge_cfg", lambda: cfg)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        # 1. DNS rebinding Host header on GET -> 421
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/env", headers={"Host": f"evil.tld:{port}"})
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 421
        conn.close()

        # 2. DNS rebinding Host header on POST (even with matching Origin + same-origin) -> 421
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/api/compare-cache/delete",
            body=json.dumps({"prune_unused": True}),
            headers={
                "Host": f"evil.tld:{port}",
                "Origin": f"http://evil.tld:{port}",
                "Sec-Fetch-Site": "same-origin",
                "Content-Type": "application/json",
            },
        )
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 421
        conn.close()

        # 3. Legitimate localhost Host -> 200
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/env", headers={"Host": f"localhost:{port}"})
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 200
        conn.close()

        # 4. Active compare job blocks BOTH prune_unused and shas deletion -> 409
        fake_job = SimpleNamespace(status="running", kind="compare")
        monkeypatch.setattr(srv_mod.JOBS, "_current", fake_job)
        for body in ({"prune_unused": True}, {"shas": ["0123456789abcdef"]}):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(
                "POST",
                "/api/compare-cache/delete",
                body=json.dumps(body),
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Sec-Fetch-Site": "same-origin",
                    "Content-Type": "application/json",
                },
            )
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 409
            conn.close()

        # 5. Active quantize/plan job blocks /api/hessians/delete -> 409
        for active_kind in ("quantize", "plan"):
            monkeypatch.setattr(srv_mod.JOBS, "_current", SimpleNamespace(status="running", kind=active_kind))
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(
                "POST",
                "/api/hessians/delete",
                body=json.dumps({"all": True}),
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Sec-Fetch-Site": "same-origin",
                    "Content-Type": "application/json",
                },
            )
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 409
            conn.close()

        # 6. Non-finite / negative / bool min_age_sec rejected -> 400
        monkeypatch.setattr(srv_mod.JOBS, "_current", None)
        for bad_age in ("NaN", "Infinity", -5, True):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(
                "POST",
                "/api/compare-cache/delete",
                body=json.dumps({"prune_unused": True, "min_age_sec": bad_age}),
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Sec-Fetch-Site": "same-origin",
                    "Content-Type": "application/json",
                },
            )
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 400
            conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_sigterm_as_interrupt_registers_sigbreak_and_terminate_workers_uses_shared_deadline(monkeypatch):
    import subprocess

    from ditquant import gpu_env

    # 1. Verify SIGBREAK is registered alongside SIGTERM when present (Windows)
    installed: dict[int, object] = {}
    orig_handlers = {15: "orig_term", 21: "orig_break"}

    def _fake_getsignal(sig):
        return installed.get(sig, orig_handlers[sig])

    def _fake_signal(sig, handler):
        installed[sig] = handler

    monkeypatch.setattr(gpu_env.signal, "SIGTERM", 15, raising=False)
    monkeypatch.setattr(gpu_env.signal, "SIGBREAK", 21, raising=False)
    monkeypatch.setattr(gpu_env.signal, "getsignal", _fake_getsignal)
    monkeypatch.setattr(gpu_env.signal, "signal", _fake_signal)

    with gpu_env.sigterm_as_interrupt():
        assert callable(installed[15])
        assert callable(installed[21])
        with pytest.raises(SystemExit) as exc:
            installed[21](21, None)
        assert exc.value.code == 143
    assert installed[15] == "orig_term"
    assert installed[21] == "orig_break"

    # 2. Verify terminate_workers uses a shared deadline (not N * grace_sec)
    waits: list[float] = []
    killed: list[int] = []

    class _SlowProc:
        def __init__(self, pid):
            self.pid = pid
            self._alive = True

        def poll(self):
            return None if self._alive else 0

        def terminate(self):
            pass

        def kill(self):
            killed.append(self.pid)
            self._alive = False

        def wait(self, timeout=None):
            waits.append(float(timeout or 0.0))
            if self._alive:
                time.sleep(min(0.05, float(timeout or 0.0)))
                raise subprocess.TimeoutExpired("p", timeout or 0.0)
            return 0

    monkeypatch.setattr(gpu_env.os, "name", "nt")
    t0 = time.monotonic()
    gpu_env.terminate_workers([_SlowProc(1), _SlowProc(2), _SlowProc(3), _SlowProc(4)], grace_sec=0.1)
    elapsed = time.monotonic() - t0
    assert killed == [1, 2, 3, 4]
    assert elapsed < 0.5  # shared deadline, not 4x sequential!
