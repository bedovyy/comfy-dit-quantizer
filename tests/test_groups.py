"""Group splitting for calibration (no model needed)."""
from unittest import mock

from ditquant.ptq.calibration import _estimate_bytes, _passes, _split


def test_fp16_triangle_is_k_squared():
    assert _estimate_bytes({"a": (1, 8), "b": (1, 4)}) == 64 + 16


def test_empty():
    assert _estimate_bytes({}) == 0


def test_keeps_every_layer():
    shapes = {"a": (1, 8192), "b": (1, 8192), "c": (1, 2048), "d": (1, 1024), "e": (1, 256)}
    groups = _split(shapes, 2)
    assert sum(len(g) for g in groups) == 5
    assert sorted(n for g in groups for n in g) == sorted(shapes)


def test_balances_by_k_squared():
    shapes = {"a": (1, 8192), "b": (1, 8192), "c": (1, 2048), "d": (1, 2048)}
    groups = _split(shapes, 2)
    weight = [sum(k[-1] * k[-1] for k in g.values()) for g in groups]
    assert max(weight) / min(weight) <= 1.05


def test_never_returns_empty_group():
    groups = _split({"a": (1, 64)}, 4)
    assert len(groups) == 1


def test_requested_count_is_honoured(tmp_path):
    src = tmp_path / "m.safetensors"
    src.write_bytes(b"")
    logs: list[str] = []
    groups = _passes({"a": (1, 4096), "b": (1, 2048), "c": (1, 2048)}, str(src), 2, logs.append)
    assert len(groups) == 2
    assert sum(len(g) for g in groups) == 3
    assert logs and "2 passes" in logs[0]


def test_one_pass_when_not_requested(tmp_path):
    src = tmp_path / "m.safetensors"
    src.write_bytes(b"")
    groups = _passes({"a": (1, 64)}, str(src), None, lambda m: None)
    assert groups == [{"a": (1, 64)}]


def test_splits_to_fit_the_gpu_budget(tmp_path):
    # Six 32768-wide layers against an 8 GiB GPU budget:
    # - dense fp32 accumulators (4*K^2 = 24 GiB) -> 3 passes
    # - Triton packed lower-triangle tiles (~2*K^2 = 12 GiB) -> 2 passes
    src = tmp_path / "m.safetensors"
    src.write_bytes(b"")
    shapes = {f"l{i}": (1, 32768) for i in range(6)}

    logs_dense: list[str] = []
    with mock.patch("ditquant.ptq.calibration.gpu_budget", lambda reserve=0: 8 << 30), \
            mock.patch("ditquant.ptq.calibration._available_bytes", lambda: 1 << 40), \
            mock.patch("ditquant.ptq.calibration.triton_available", lambda *a, **k: False):
        groups = _passes(shapes, str(src), None, logs_dense.append)
    assert len(groups) == 3
    assert sum(len(g) for g in groups) == 6
    assert logs_dense and "3 passes" in logs_dense[0]
    assert "GPU budget" in logs_dense[0]

    logs_packed: list[str] = []
    with mock.patch("ditquant.ptq.calibration.gpu_budget", lambda reserve=0: 8 << 30), \
            mock.patch("ditquant.ptq.calibration._available_bytes", lambda: 1 << 40), \
            mock.patch("ditquant.ptq.calibration.triton_available", lambda *a, **k: True):
        groups_p = _passes(shapes, str(src), None, logs_packed.append)
    assert len(groups_p) == 2
    assert sum(len(g) for g in groups_p) == 6
    assert logs_packed and "2 passes" in logs_packed[0]


def test_sibling_units_and_split_keep_shared_inputs_together(tmp_path):
    from ditquant.ptq.dedup import estimate_hessian_gpu_bytes, sibling_units

    shapes: dict[str, tuple[int, ...]] = {}
    for b in range(4):
        shapes[f"blocks.{b}.attn.wq"] = (6144, 6144)
        shapes[f"blocks.{b}.attn.wk"] = (1536, 6144)
        shapes[f"blocks.{b}.attn.wv"] = (1536, 6144)
        shapes[f"blocks.{b}.attn.gate"] = (6144, 6144)
        shapes[f"blocks.{b}.attn.wo"] = (6144, 6144)
        shapes[f"blocks.{b}.mlp.gate"] = (16384, 6144)
        shapes[f"blocks.{b}.mlp.up"] = (16384, 6144)
        shapes[f"blocks.{b}.mlp.down"] = (6144, 16384)

    units = sibling_units(shapes)
    unit_sets = [set(u) for u in units]
    for b in range(4):
        assert {
            f"blocks.{b}.attn.wq",
            f"blocks.{b}.attn.wk",
            f"blocks.{b}.attn.wv",
            f"blocks.{b}.attn.gate",
        } in unit_sets
        assert {f"blocks.{b}.mlp.gate", f"blocks.{b}.mlp.up"} in unit_sets
        assert {f"blocks.{b}.attn.wo"} in unit_sets
        assert {f"blocks.{b}.mlp.down"} in unit_sets

    # 2-pass split must keep every shared-input sibling group in the same pass.
    groups = _split(shapes, 2)
    assert len(groups) == 2
    assert sum(len(g) for g in groups) == len(shapes)
    for b in range(4):
        attn_grp = {
            f"blocks.{b}.attn.wq",
            f"blocks.{b}.attn.wk",
            f"blocks.{b}.attn.wv",
            f"blocks.{b}.attn.gate",
        }
        mlp_grp = {f"blocks.{b}.mlp.gate", f"blocks.{b}.mlp.up"}
        assert any(attn_grp <= set(g) for g in groups)
        assert any(mlp_grp <= set(g) for g in groups)

    # Dedup-aware GPU estimate is substantially below raw undeduped sum.
    raw_bytes = estimate_hessian_gpu_bytes(shapes, packed=True, dedup=False)
    dedup_bytes = estimate_hessian_gpu_bytes(shapes, packed=True, dedup=True)
    assert dedup_bytes < raw_bytes * 0.80

    # Budget between dedup_bytes and raw_bytes fits in 1 pass instead of 2.
    src = tmp_path / "m.safetensors"
    src.write_bytes(b"")
    mid_budget = (dedup_bytes + raw_bytes) // 2
    with mock.patch("ditquant.ptq.calibration.gpu_budget", lambda reserve=0: mid_budget), \
            mock.patch("ditquant.ptq.calibration._available_bytes", lambda: 1 << 40), \
            mock.patch("ditquant.ptq.calibration.triton_available", lambda *a, **k: True):
        one_pass = _passes(shapes, str(src), None, lambda _m: None)
    assert len(one_pass) == 1


def test_requested_one_forces_single_pass_with_warning_if_over_budget(tmp_path):
    src = tmp_path / "m.safetensors"
    src.write_bytes(b"")
    shapes = {f"l{i}": (1, 32768) for i in range(6)}  # 24 GiB dense / 12 GiB packed

    # Explicit groups=1 must NOT auto-split even when accumulators exceed GPU budget,
    # and should emit an OOM-risk warning.
    logs: list[str] = []
    with mock.patch("ditquant.ptq.calibration.gpu_budget", lambda reserve=0: 8 << 30), \
            mock.patch("ditquant.ptq.calibration._available_bytes", lambda: 1 << 40), \
            mock.patch("ditquant.ptq.calibration.triton_available", lambda *a, **k: False):
        groups = _passes(shapes, str(src), 1, logs.append)
    assert len(groups) == 1
    assert set(groups[0]) == set(shapes)
    assert any("forced to 1 pass" in m and "OOM risk" in m for m in logs)

    # When it fits, groups=1 forces 1 pass quietly without warning.
    logs_ok: list[str] = []
    with mock.patch("ditquant.ptq.calibration.gpu_budget", lambda reserve=0: 32 << 30), \
            mock.patch("ditquant.ptq.calibration._available_bytes", lambda: 1 << 40), \
            mock.patch("ditquant.ptq.calibration.triton_available", lambda *a, **k: True):
        groups_ok = _passes(shapes, str(src), 1, logs_ok.append)
    assert len(groups_ok) == 1
    assert logs_ok == []


def test_missing_triton_warning_is_os_aware_and_respects_disable_flag(monkeypatch):
    from ditquant.ptq import kernels

    monkeypatch.delenv("DITQUANT_DISABLE_TRITON", raising=False)
    monkeypatch.setattr(kernels, "HAS_TRITON", False)

    # CPU runs stay silent.
    assert kernels.missing_triton_warning("cpu") is None

    # Windows suggests triton-windows; Linux suggests triton.
    monkeypatch.setattr(kernels.sys, "platform", "win32")
    w_win = kernels.missing_triton_warning("cuda")
    assert w_win is not None and "pip install triton-windows" in w_win

    monkeypatch.setattr(kernels.sys, "platform", "linux")
    w_lin = kernels.missing_triton_warning("cuda")
    assert w_lin is not None and "pip install triton`" in w_lin

    # Explicit DITQUANT_DISABLE_TRITON=1 suppresses the install prompt.
    monkeypatch.setenv("DITQUANT_DISABLE_TRITON", "1")
    assert kernels.missing_triton_warning("cuda") is None

    # Installed Triton returns None.
    monkeypatch.delenv("DITQUANT_DISABLE_TRITON", raising=False)
    monkeypatch.setattr(kernels, "HAS_TRITON", True)
    assert kernels.missing_triton_warning("cuda") is None


def test_passes_streaming_does_not_split_for_host_ram_on_large_models(tmp_path):
    """Streaming global calibration must not explode into dozens of passes on 25 GiB models."""
    src = tmp_path / "krea2.safetensors"
    src.write_bytes(b"")
    # 28 blocks x K=16384 (~14 GiB packed GPU / ~28 GiB host bundle) with only 24 GiB RAM free.
    shapes = {f"blocks.{i}.mlp.down": (6144, 16384) for i in range(28)}
    fake_stat = type("S", (), {"st_size": 25 << 30})()

    with mock.patch("ditquant.ptq.calibration.gpu_budget", lambda reserve=0, **_kw: 28 << 30), \
            mock.patch("ditquant.ptq.calibration._available_bytes", lambda: 24 << 30), \
            mock.patch("ditquant.ptq.calibration.triton_available", lambda *a, **k: True), \
            mock.patch("pathlib.Path.stat", return_value=fake_stat):
        # Streaming to disk: fits GPU budget in 1 pass regardless of host RAM vs checkpoint size.
        stream_groups = _passes(
            shapes, str(src), None, lambda _m: None,
            reserve=0, dtype="fp32", streaming=True, model_loaded=True,
        )
        assert len(stream_groups) == 1

        # Non-streaming with model already loaded (or DynamicVRAM reserve=0): does NOT
        # subtract the 25 GiB checkpoint size again from available RAM.
        dyn_groups = _passes(
            shapes, str(src), None, lambda _m: None,
            reserve=0, dtype="corr16", streaming=False, model_loaded=True,
        )
        assert len(dyn_groups) == 1

        # Non-streaming non-dynamic before model load (reserve > 0): still accounts for model RAM.
        nondyn_groups = _passes(
            shapes, str(src), None, lambda _m: None,
            reserve=25 << 30, dtype="corr16", streaming=False, model_loaded=False,
        )
        assert len(nondyn_groups) > 1


def test_inputs_sample_runs_aimdo_cleanup_on_success_and_error(monkeypatch):
    import sys
    import types

    import torch

    from ditquant.ptq import inputs

    cleaned: list[str] = []
    should_fail = [False]

    def fake_prepare_noise(lat, seed):
        return torch.zeros_like(lat)

    def fake_sample(*_a, **_kw):
        if should_fail[0]:
            raise RuntimeError("boom")
        return torch.zeros(1, 4, 2, 2)

    fake_sample_mod = types.SimpleNamespace(prepare_noise=fake_prepare_noise, sample=fake_sample)
    fake_cmm = types.SimpleNamespace(aimdo_enabled=True)
    fake_pref = types.SimpleNamespace(cleanup_prefetch_queues=lambda: cleaned.append("ok"))
    fake_comfy = types.SimpleNamespace(
        sample=fake_sample_mod,
        memory_management=fake_cmm,
        model_prefetch=fake_pref,
    )
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.sample", fake_sample_mod)
    monkeypatch.setitem(sys.modules, "comfy.memory_management", fake_cmm)
    monkeypatch.setitem(sys.modules, "comfy.model_prefetch", fake_pref)

    inputs.sample(None, None, None, torch.zeros(1, 4, 2, 2), 1)
    assert cleaned == ["ok"]

    should_fail[0] = True
    try:
        inputs.sample(None, None, None, torch.zeros(1, 4, 2, 2), 1)
    except RuntimeError as exc:
        assert "boom" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")
    assert cleaned == ["ok", "ok"]
