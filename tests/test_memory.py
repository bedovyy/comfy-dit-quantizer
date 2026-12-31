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
    assert est_rtn.ram_est == 3616           # streaming buffer capped at model_bytes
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
    from ditquant.ptq.kernels import triton_available

    src = _model(tmp_path)
    cfg = _cfg(algorithm="gptq")
    est = memory.estimate_memory(cfg, [str(src)], Plan(cfg))
    model_bytes = 3616
    sum_k2 = 64 * 64 + 32 * 32
    assert est.sum_k2 == sum_k2
    assert est.k_max == 64
    assert est.n_passes == 1
    # host: streaming staging buffer (min(model_bytes, 3*max_layer)) + fp32 hessian + index cache
    idx_cache = 0 if triton_available("cuda") else 4 * 64 * 64
    assert est.ram_est == model_bytes + 2 * sum_k2 + idx_cache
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
    # phase-1 buffers scale with k^2 (`PHASE1_BYTES_PER_K2 * k^2` for bf16/fp16)
    assert est_big.vram_est >= memory.PHASE1_BYTES_PER_K2 * 8192 * 8192
    assert est_big.ram_est > est_small.ram_est
    assert est_big.vram_est > est_small.vram_est


def test_fp32_layers_or_compute_dtype_fp32_use_fp64_phase1_bound(tmp_path):
    fp32_src = _model(tmp_path, "fp32.safetensors", tensors={
        "blocks.0.mlp.layer1.weight": torch.zeros(16, 64, dtype=torch.float32),
    })
    bf16_src = _model(tmp_path, "bf16.safetensors")
    hdir = tmp_path / "hess"
    hdir.mkdir()
    from ditquant.ptq import calibration

    cfg_auto = _cfg(algorithm="gptq")
    for src, want_mult in ((bf16_src, memory.PHASE1_BYTES_PER_K2),
                           (fp32_src, memory.PHASE1_FP64_BYTES_PER_K2)):
        ident = calibration.bundle_identity(cfg_auto, str(src))
        calibration.bundle_path(hdir, ident).write_bytes(b"")
        est = memory.estimate_memory(cfg_auto, [str(src)], Plan(cfg_auto), hessian_dir=str(hdir))
        assert est.vram_est == want_mult * 64 * 64

    cfg_fp32 = _cfg(algorithm="gptq", calibration={"compute_dtype": "fp32"})
    ident_fp32 = calibration.bundle_identity(cfg_fp32, str(bf16_src))
    calibration.bundle_path(hdir, ident_fp32).write_bytes(b"")
    est_fp32 = memory.estimate_memory(cfg_fp32, [str(bf16_src)], Plan(cfg_fp32), hessian_dir=str(hdir))
    assert est_fp32.vram_est == memory.PHASE1_FP64_BYTES_PER_K2 * 64 * 64

    cfg_bf16 = _cfg(algorithm="gptq", calibration={"compute_dtype": "bf16"})
    ident_bf16 = calibration.bundle_identity(cfg_bf16, str(fp32_src))
    calibration.bundle_path(hdir, ident_bf16).write_bytes(b"")
    est_bf16 = memory.estimate_memory(cfg_bf16, [str(fp32_src)], Plan(cfg_bf16), hessian_dir=str(hdir))
    assert est_bf16.vram_est == memory.PHASE1_BYTES_PER_K2 * 64 * 64


def test_a_cached_bundle_skips_the_calibration_terms(tmp_path):
    from ditquant.ptq import calibration

    src = _model(tmp_path)
    cfg = _cfg(algorithm="gptq")
    plan = Plan(cfg)
    hdir = tmp_path / "hess"
    hdir.mkdir()
    identity = calibration.bundle_identity(cfg, str(src))
    calibration.bundle_path(hdir, identity).write_bytes(b"")

    from ditquant.ptq.kernels import triton_available

    uncached = memory.estimate_memory(cfg, [str(src)], plan)
    cached = memory.estimate_memory(cfg, [str(src)], plan, hessian_dir=str(hdir))
    idx_cache = 0 if triton_available("cuda") else 4 * 64 * 64
    assert cached.n_passes == 0
    assert cached.vram_est == memory.PHASE1_BYTES_PER_K2 * 64 * 64
    assert cached.ram_est == 3616 + idx_cache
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
    est = memory.MemoryEstimate(mode="sequential", vram_est=10 << 30, ram_est=10 << 30)
    hw = memory.HardwareMem(vram_free=2 << 30, vram_total=8 << 30,
                            ram_avail=2 << 30, ram_total=16 << 30)
    warns = memory.check_memory(est, hw)
    assert len(warns) == 2
    assert "--mode global" in warns[0] and "per_block" in warns[0]
    assert "--hessian-dtype fp16" in warns[1] and "per_block" in warns[1]
    assert "max_ram_gb" in warns[1]


def test_vram_warning_in_global_mode_names_the_pass_count():
    est = memory.MemoryEstimate(mode="global", vram_est=10 << 30, ram_est=1 << 30,
                                n_passes=20)
    hw = memory.HardwareMem(vram_free=2 << 30, vram_total=8 << 30,
                            ram_avail=64 << 30, ram_total=128 << 30)
    warns = memory.check_memory(est, hw)
    assert len(warns) == 1
    assert "currently 20" in warns[0]
    assert "--mode global" not in warns[0]


def test_vram_warning_leads_with_other_processes_when_free_is_below_the_model():
    est = memory.MemoryEstimate(mode="global", vram_est=10 << 30, ram_est=1 << 30,
                                model_bytes=8 << 30)
    hw = memory.HardwareMem(vram_free=2 << 30, vram_total=8 << 30,
                            ram_avail=64 << 30, ram_total=128 << 30)
    warns = memory.check_memory(est, hw)
    assert warns[0].startswith("estimated VRAM")
    assert "other GPU processes" in warns[0]
    assert warns[0].index("other GPU processes") < warns[0].index("-g")


def test_vram_warning_in_rtn_mode_does_not_suggest_mode_flags():
    est = memory.MemoryEstimate(mode="rtn", vram_est=10 << 30, ram_est=1 << 30)
    hw = memory.HardwareMem(vram_free=2 << 30, vram_total=8 << 30,
                            ram_avail=64 << 30, ram_total=128 << 30)
    warns = memory.check_memory(est, hw)
    assert len(warns) == 1
    assert "check for other GPU processes" in warns[0]
    assert "--mode global" not in warns[0]
    assert "per_block" not in warns[0]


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


def test_host_ram_available_skips_the_cuda_probe(monkeypatch):
    from ditquant.ptq import calibration

    monkeypatch.setattr(memory, "_host_ram", lambda: (11 << 30, 32 << 30))
    assert memory.host_ram_available() == 11 << 30

    def boom():
        raise AssertionError("probe_hardware must not be called for RAM only")

    monkeypatch.setattr(memory, "probe_hardware", boom)
    assert calibration._available_bytes() == 11 << 30


def test_estimate_memory_accepts_mode_and_per_block_overrides(tmp_path):
    src = _model(tmp_path)
    cfg = _cfg(algorithm="gptaq")          # the config itself says global
    assert memory.estimate_memory(cfg, [str(src)], Plan(cfg)).mode == "global"
    auto = memory.estimate_memory(cfg, [str(src)], Plan(cfg), mode="sequential")
    pb1 = memory.estimate_memory(cfg, [str(src)], Plan(cfg), mode="sequential", per_block=1)
    assert auto.mode == "sequential" and pb1.mode == "sequential"
    assert pb1.ram_est < auto.ram_est      # the capture estimate shrinks with per_block
    assert any("capture" in n for n in pb1.notes)


def test_validate_only_estimates_every_source(tmp_path, capsys):
    from ditquant import cli

    s1 = _model(tmp_path, "s1.safetensors")
    s2 = _model(tmp_path, "s2.safetensors", tensors={
        "blocks.0.mlp.layer1.weight": torch.zeros(16, 64, dtype=torch.bfloat16),
    })
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "rules:\n  - {match: ['mlp'], policy: int8_tensorwise, options: {convrot: false}}\n",
        encoding="utf-8",
    )
    cfg_obj = _cfg()
    want = memory.estimate_memory(cfg_obj, [str(s1), str(s2)], Plan(cfg_obj)).model_bytes
    assert want > memory.estimate_memory(cfg_obj, [str(s1)], Plan(cfg_obj)).model_bytes

    # no DST: both positionals are sources
    assert cli.main([str(cfg), str(s1), str(s2), "--validate-only"]) == 0
    got = json.loads(capsys.readouterr().out)["memory"]["estimate"]["model_bytes"]
    assert got == want
    # a trailing DST placeholder is ignored
    assert cli.main([str(cfg), str(s1), str(s2), str(tmp_path / "out.safetensors"),
                     "--validate-only"]) == 0
    got2 = json.loads(capsys.readouterr().out)["memory"]["estimate"]["model_bytes"]
    assert got2 == want


def test_validate_only_ignores_an_existing_output_as_dst(tmp_path, capsys):
    from ditquant import cli

    s1 = _model(tmp_path, "s1.safetensors")
    # a previous output of this tool carries the ditquant record
    s2 = tmp_path / "out.safetensors"
    save_file({"blocks.0.mlp.layer1.weight": torch.zeros(16, 64, dtype=torch.bfloat16)},
              str(s2), metadata={"ditquant": json.dumps({"version": "x"})})
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "rules:\n  - {match: ['mlp'], policy: int8_tensorwise, options: {convrot: false}}\n",
        encoding="utf-8",
    )
    only = memory.estimate_memory(_cfg(), [str(s1)], Plan(_cfg())).model_bytes
    assert cli.main([str(cfg), str(s1), str(s2), "--validate-only"]) == 0
    assert json.loads(capsys.readouterr().out)["memory"]["estimate"]["model_bytes"] == only
    # an in-place DST (same path as the source) is not counted twice either
    assert cli.main([str(cfg), str(s1), str(s1), "--validate-only"]) == 0
    assert json.loads(capsys.readouterr().out)["memory"]["estimate"]["model_bytes"] == only


def test_estimate_accounts_for_awq_input_scale_and_clip(tmp_path, monkeypatch):
    from ditquant.ptq import calibration
    from ditquant.ptq.awq import AWQStats, save_awq_cache

    src = _model(
        tmp_path,
        tensors={
            "blocks.0.attn.wq.weight": torch.zeros(64, 64, dtype=torch.bfloat16),
            "blocks.0.attn.wk.weight": torch.zeros(64, 64, dtype=torch.bfloat16),
            "blocks.0.mlp.down.weight": torch.zeros(64, 64, dtype=torch.bfloat16),
        },
    )
    cfg_rtn_awq = parse(
        {
            "algorithm": "rtn",
            "rules": [{"match": [""], "policy": "nvfp4", "options": {"awq": True}}],
            "calibration": {"awq": {"tokens_per_step": 16, "max_calls": 4}},
        },
        "t",
    )
    cfg_ldlq_awq = parse(
        {
            "algorithm": "ldlq",
            "rules": [
                {"match": [""], "policy": "nvfp4", "options": {"awq": True, "input_scale": 1.25}}
            ],
            "calibration": {"awq": {"tokens_per_step": 16, "max_calls": 4}},
        },
        "t",
    )

    # Simulate an 8 GiB CLIP encoder
    monkeypatch.setattr(memory, "_clip_bytes", lambda _cfg: 8 << 30)

    # 1. RTN + AWQ without cache must include CLIP/model VRAM and AWQ host RAM
    est_rtn = memory.estimate_memory(cfg_rtn_awq, [str(src)], Plan(cfg_rtn_awq))
    assert est_rtn.mode == "rtn"
    assert est_rtn.vram_est >= 9 << 30  # 8 GiB CLIP + 1 GiB headroom
    assert est_rtn.ram_est > est_rtn.model_bytes
    assert any("awq calibration pass" in n for n in est_rtn.notes)
    assert any("clip encoder" in n for n in est_rtn.notes)

    # 2. Global LDLQ + AWQ with cached Hessian ONLY (AWQ cache miss): must STILL include AWQ pass + CLIP VRAM + AWQ RAM!
    hdir = tmp_path / "hess"
    hdir.mkdir()
    ident = calibration.bundle_identity(cfg_ldlq_awq, str(src))
    calibration.bundle_path(hdir, ident).write_bytes(b"")
    est_miss = memory.estimate_memory(
        cfg_ldlq_awq, [str(src)], Plan(cfg_ldlq_awq), hessian_dir=str(hdir)
    )
    assert est_miss.vram_est >= 9 << 30
    assert est_miss.ram_est > est_miss.model_bytes
    assert any("awq calibration pass" in n for n in est_miss.notes)

    # 3. Once AWQ cache is ALSO present, VRAM drops back to Phase-1 only while RAM still includes AWQ stats buffer
    awq_cfg = {
        "tokens_per_step": 16,
        "max_calls": 4,
    }
    awq_path = calibration.awq_cache_path(hdir, ident, awq_cfg)
    st = AWQStats(
        act_scale=torch.ones(64, dtype=torch.float32),
        act_amax_ch=torch.ones(64, dtype=torch.float32),
        x_sub=torch.ones(64, 64, dtype=torch.bfloat16),
    )
    stats = {
        "blocks.0.attn.wq": st,
        "blocks.0.attn.wk": st,
        "blocks.0.mlp.down": st,
    }
    save_awq_cache(awq_path, stats, calibration._awq_manifest(cfg_ldlq_awq, ident, n_prompts=64))

    est_hit = memory.estimate_memory(
        cfg_ldlq_awq, [str(src)], Plan(cfg_ldlq_awq), hessian_dir=str(hdir)
    )
    assert est_hit.vram_est == memory.PHASE1_BYTES_PER_K2 * 64 * 64
    assert est_hit.ram_est > est_hit.model_bytes
    assert est_hit.ram_est < est_miss.ram_est
    assert any("awq cache hit" in n for n in est_hit.notes)

    # 4. Global LDLQ + input_scale (no AWQ) with legacy cached Hessian lacking `input_amax`: must include input_scale pass!
    cfg_in = parse(
        {
            "algorithm": "ldlq",
            "rules": [{"match": [""], "policy": "nvfp4", "options": {"input_scale": 1.25}}],
        },
        "t",
    )
    est_in = memory.estimate_memory(cfg_in, [str(src)], Plan(cfg_in), hessian_dir=str(hdir))
    assert est_in.vram_est >= 9 << 30
    assert any("input_scale calibration pass" in n for n in est_in.notes)


def test_global_streaming_estimate_uses_single_layer_host_buffer(tmp_path):
    """When `hessian_dir` is set (uncached), global calibration streams per-layer to disk."""
    tensors = {
        f"blocks.{i}.mlp.down.weight": torch.zeros(16, 64, dtype=torch.bfloat16)
        for i in range(8)
    }
    src = _model(tmp_path, "multi.safetensors", tensors=tensors)
    hdir = tmp_path / "empty_hess"
    hdir.mkdir()
    cfg = _cfg(algorithm="ldlq")
    plan = Plan(cfg)

    est_mem = memory.estimate_memory(cfg, [str(src)], plan, hessian_dir=None)
    est_stream = memory.estimate_memory(cfg, [str(src)], plan, hessian_dir=str(hdir))
    assert est_stream.ram_est < est_mem.ram_est
    assert any("hessian stream buffer" in n for n in est_stream.notes)
