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
