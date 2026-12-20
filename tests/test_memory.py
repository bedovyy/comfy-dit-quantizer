"""Memory estimate, warnings and peak tracking (CPU-only tests)."""
import json
import struct
import sys

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402

from ditquant import memory  # noqa: E402
from ditquant.config import parse  # noqa: E402
from ditquant.policy import Plan  # noqa: E402


def _model(tmp_path, name="model.safetensors", tensors=None):
    tensors = tensors or {
        "blocks.0.mlp.layer1.weight": torch.zeros(16, 64, dtype=torch.bfloat16),
        "blocks.0.mlp.layer2.weight": torch.zeros(8, 32, dtype=torch.bfloat16),
        "blocks.0.adaln_modulation.1.weight": torch.zeros(8, 64, dtype=torch.bfloat16),
        "blocks.0.mlp.layer1.bias": torch.zeros(16, dtype=torch.bfloat16),
    }
    p = tmp_path / name
    save_file(tensors, str(p))
    return p


def _cfg(**extra):
    raw = {
        "rules": [{"match": ["mlp"], "policy": "int8_tensorwise",
                   "options": {"convrot": False}}],
        **extra,
    }
    return parse(raw, "t")


def _header_only(tmp_path, shape=(8, 8192), name="big.safetensors"):
    """safetensors header without tensor data: enough for the estimate."""
    nbytes = shape[0] * shape[1] * 2
    header = {"blocks.0.mlp.layer1.weight": {"dtype": "BF16", "shape": list(shape),
                                             "data_offsets": [0, nbytes]}}
    raw = json.dumps(header).encode("utf-8")
    p = tmp_path / name
    p.write_bytes(struct.pack("<Q", len(raw)) + raw)
    return p


# -- probe_hardware -------------------------------------------------------------


def test_probe_hardware_returns_sane_numbers():
    hw = memory.probe_hardware()
    if hw.ram_avail is not None:
        assert hw.ram_avail > 0
        assert hw.ram_total is not None and hw.ram_total >= hw.ram_avail
    if hw.vram_total is not None:
        assert 0 <= hw.vram_free <= hw.vram_total


def test_probe_hardware_reads_proc_meminfo(monkeypatch):
    monkeypatch.setattr(memory, "_proc_meminfo", lambda: (5 << 30, 16 << 30))
    hw = memory.probe_hardware()
    assert hw.ram_avail == 5 << 30
    assert hw.ram_total == 16 << 30


def test_probe_hardware_falls_back_to_sysconf(monkeypatch):
    monkeypatch.setattr(memory, "_proc_meminfo", lambda: None)
    monkeypatch.setattr(memory, "_sysconf_ram", lambda: (3 << 30, 8 << 30))
    hw = memory.probe_hardware()
    assert (hw.ram_avail, hw.ram_total) == (3 << 30, 8 << 30)


def test_host_ram_uses_windows_api_when_on_windows(monkeypatch):
    monkeypatch.setattr(memory, "_proc_meminfo", lambda: None)
    monkeypatch.setattr(memory.sys, "platform", "win32")
    monkeypatch.setattr(memory, "_windows_ram", lambda: (7 << 30, 32 << 30))
    assert memory._host_ram() == (7 << 30, 32 << 30)


# -- estimate_memory ------------------------------------------------------------


def test_rtn_is_cheaper_than_calibrated(tmp_path):
    src = _model(tmp_path)
    plan_rtn = Plan(_cfg())
    est_rtn = memory.estimate_memory(_cfg(), [str(src)], plan_rtn)
    assert est_rtn.mode == "rtn"
    assert est_rtn.vram_est == 2048 * 4      # max layer bytes * 4
    assert est_rtn.ram_est == 3616           # the whole model, host-assembled
    assert est_rtn.k_max == 64

    cfg_global = _cfg(algorithm="gptq")
    est_global = memory.estimate_memory(cfg_global, [str(src)], Plan(cfg_global))
    cfg_seq = _cfg(algorithm="gptq", calibration={"mode": "sequential"})
    est_seq = memory.estimate_memory(cfg_seq, [str(src)], Plan(cfg_seq))

    assert est_global.mode == "global" and est_seq.mode == "sequential"
    assert est_rtn.vram_est < est_global.vram_est
    assert est_rtn.vram_est < est_seq.vram_est
    assert est_rtn.ram_est < est_global.ram_est
    assert est_rtn.ram_est < est_seq.ram_est


def test_global_estimate_terms(tmp_path):
    src = _model(tmp_path)
    cfg = _cfg(algorithm="gptq")
    est = memory.estimate_memory(cfg, [str(src)], Plan(cfg))
    model_bytes = 3616
    sum_k2 = 64 * 64 + 32 * 32
    assert est.sum_k2 == sum_k2
    assert est.k_max == 64
    assert est.n_passes == 1
    # host: model + fp16 hessian (1 * sum_k2) + int64 triangle index cache (4 * k^2)
    assert est.ram_est == model_bytes + sum_k2 + 4 * 64 * 64
    margin = memory._activation_margin(1024)
    assert margin == 2 << 30
    # VRAM: weights + one pass of fp32 accumulators + activation margin
    assert est.vram_est in (model_bytes + 4 * sum_k2 + margin, 4 * sum_k2 + margin)
    assert any("activation margin" in n for n in est.notes)


def test_a_larger_k_raises_the_estimate(tmp_path):
    small = _model(tmp_path, "small.safetensors")
    big = _header_only(tmp_path)
    cfg = _cfg(algorithm="gptq")
    est_small = memory.estimate_memory(cfg, [str(small)], Plan(cfg))
    est_big = memory.estimate_memory(cfg, [str(big)], Plan(cfg))
    assert est_big.k_max == 8192
    assert est_small.k_max == 64
    # phase-1 float64 buffers: 48 * k^2 dominate once k is large
    assert est_big.vram_est >= 48 * 8192 * 8192
    assert est_big.ram_est > est_small.ram_est
    assert est_big.vram_est > est_small.vram_est


def test_a_cached_bundle_skips_the_calibration_terms(tmp_path):
    from ditquant.ptq import calibration

    src = _model(tmp_path)
    cfg = _cfg(algorithm="gptq")
    plan = Plan(cfg)
    hdir = tmp_path / "hess"
    hdir.mkdir()
    identity = calibration.bundle_identity(cfg, str(src))
    calibration.bundle_path(hdir, identity).write_bytes(b"")

    uncached = memory.estimate_memory(cfg, [str(src)], plan)
    cached = memory.estimate_memory(cfg, [str(src)], plan, hessian_dir=str(hdir))
    assert cached.n_passes == 0
    assert cached.vram_est == 48 * 64 * 64
    assert cached.ram_est == 3616 + 4 * 64 * 64
    assert cached.vram_est < uncached.vram_est
    assert cached.ram_est < uncached.ram_est
    assert any("cache hit" in n for n in cached.notes)


def test_gptaq_sequential_adds_a_capture_estimate(tmp_path):
    src = _model(tmp_path)
    cfg_plain = _cfg(algorithm="gptq", calibration={"mode": "sequential"})
    cfg_delta = _cfg(algorithm="gptaq", calibration={"mode": "sequential"})
    plain = memory.estimate_memory(cfg_plain, [str(src)], Plan(cfg_plain))
    delta = memory.estimate_memory(cfg_delta, [str(src)], Plan(cfg_delta))
    assert delta.ram_est > plain.ram_est
    assert any("capture" in n for n in delta.notes)


# -- check_memory ---------------------------------------------------------------


def test_check_memory_is_silent_when_there_is_room():
    est = memory.MemoryEstimate(mode="global", vram_est=1 << 30, ram_est=1 << 30)
    hw = memory.HardwareMem(vram_free=16 << 30, vram_total=24 << 30,
                            ram_avail=32 << 30, ram_total=64 << 30)
    assert memory.check_memory(est, hw) == []


def test_check_memory_warns_with_the_mitigations():
    est = memory.MemoryEstimate(mode="global", vram_est=10 << 30, ram_est=10 << 30)
    hw = memory.HardwareMem(vram_free=2 << 30, vram_total=8 << 30,
                            ram_avail=2 << 30, ram_total=16 << 30)
    warns = memory.check_memory(est, hw)
    assert len(warns) == 2
    assert "-g" in warns[0] and "--mode global" in warns[0]
    assert "--hessian-dtype fp16" in warns[1] and "per_block" in warns[1]
    assert "max_gb" in warns[1]


def test_check_memory_ignores_unknown_hardware():
    est = memory.MemoryEstimate(mode="rtn", vram_est=10 << 30, ram_est=10 << 30)
    assert memory.check_memory(est, memory.HardwareMem()) == []


# -- PeakTracker / formatting ---------------------------------------------------


def test_peak_tracker_reports_a_positive_rss_peak():
    t = memory.PeakTracker()
    snap = t.snapshot()
    assert set(snap) == {"vram_alloc", "vram_reserved", "ram_peak"}
    if sys.platform in ("linux", "darwin", "win32"):
        assert snap["ram_peak"] is not None and snap["ram_peak"] > 0
    assert snap["vram_alloc"] is None or snap["vram_alloc"] >= 0
    assert snap["vram_reserved"] is None or snap["vram_reserved"] >= 0
    t.reset()
    assert t.ram() == snap["ram_peak"]


def test_format_estimate_and_peak():
    est = memory.MemoryEstimate(mode="global", vram_est=2 << 30, ram_est=1 << 30)
    hw = memory.HardwareMem(vram_free=4 << 30, vram_total=8 << 30,
                            ram_avail=3 << 30, ram_total=16 << 30)
    assert memory.format_estimate(est, hw) == (
        "memory est: VRAM ~2.0 / 4.0 GiB free, RAM ~1.0 / 3.0 GiB avail"
    )
    peak = {"vram_alloc": 3 << 30, "vram_reserved": 4 << 30, "ram_peak": 2 << 30,
            "est_vram": 2 << 30, "est_ram": 1 << 30}
    assert memory.format_peak(peak) == (
        "peak memory: VRAM 3.0 GiB alloc (4.0 GiB reserved) | RAM 2.0 GiB "
        "(est VRAM ~2.0, RAM ~1.0 GiB)"
    )
    # no CUDA: VRAM reads n/a, the rest still prints
    assert memory.format_peak({"vram_alloc": None, "vram_reserved": None,
                               "ram_peak": 2 << 30, "est_vram": 2 << 30,
                               "est_ram": 1 << 30}).startswith("peak memory: VRAM n/a | RAM 2.0 GiB")


# -- CLI: --validate-only memory block -----------------------------------------


def test_validate_only_reports_the_memory_block(tmp_path, capsys):
    from ditquant import cli

    src = _model(tmp_path)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "rules:\n  - {match: ['mlp'], policy: int8_tensorwise, options: {convrot: false}}\n",
        encoding="utf-8",
    )
    rc = cli.main([str(cfg), str(src), "--validate-only"])
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out)
    assert payload["ok"] is True
    mem = payload["memory"]
    assert mem["estimate"]["mode"] == "rtn"
    assert mem["estimate"]["vram_est_bytes"] > 0
    assert mem["estimate"]["ram_est_bytes"] > 0
    assert mem["estimate"]["k_max"] == 64
    assert isinstance(mem["warnings"], list)
    assert {"vram_free_gib", "vram_total_gib", "ram_avail_gib", "ram_total_gib"} <= set(
        mem["hardware"]
    )


def test_validate_only_without_a_source_has_no_memory_block(tmp_path, capsys):
    from ditquant import cli

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("rules:\n  - {match: ['mlp'], policy: int8_tensorwise}\n", encoding="utf-8")
    rc = cli.main([str(cfg), "--validate-only"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "memory" not in payload
