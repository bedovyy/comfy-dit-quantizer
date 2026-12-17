"""The tools' command lines, and where they look for a run's files."""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / "tools"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"tool_{name}", TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _help(name: str) -> str:
    done = subprocess.run(
        [sys.executable, str(TOOLS / f"{name}.py"), "--help"],
        capture_output=True, text=True,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_tools_resolves_to_this_repo():
    """`tools` must be this directory, not another one of the same name.

    As a namespace package it lost to any regular `tools` package earlier on
    sys.path, which is how `from tools.sampling import ...` broke outside the
    ComfyUI venv.
    """
    import tools

    assert Path(tools.__file__).resolve().parent == TOOLS


def test_contact_sheet_reads_both_run_layouts(tmp_path):
    pytest.importorskip("PIL")
    sheet = _load("contact_sheet")
    args = argparse.Namespace(run=None, json=None, images=None)

    # A manual run: <dir>/results.json with <dir>/images beside it.
    manual = tmp_path / "run"
    (manual / "images").mkdir(parents=True)
    (manual / "results.json").write_text("{}")
    args.run = str(manual)
    assert sheet.resolve_run(args) == (manual / "results.json", manual / "images")

    # The WebUI's T2: <prefix>.json with <prefix>.images beside it.
    prefix = tmp_path / "2026-run"
    (tmp_path / "2026-run.images").mkdir()
    (tmp_path / "2026-run.json").write_text("{}")
    args.run = str(prefix)
    assert sheet.resolve_run(args) == (tmp_path / "2026-run.json", tmp_path / "2026-run.images")

    # --json alone: the WebUI's <stem>.images if it exists, else the sibling
    # images/ that a manual run leaves next to its results.json.
    args.run = None
    args.json = str(manual / "results.json")
    assert sheet.resolve_run(args) == (manual / "results.json", manual / "images")
    (tmp_path / "2026-run.images").mkdir(exist_ok=True)
    args.json = str(tmp_path / "2026-run.json")
    assert sheet.resolve_run(args) == (tmp_path / "2026-run.json", tmp_path / "2026-run.images")

    # Explicit paths win over both.
    args.json = str(tmp_path / "elsewhere.json")
    args.images = str(tmp_path / "pics")
    assert sheet.resolve_run(args) == (tmp_path / "elsewhere.json", tmp_path / "pics")


def test_contact_sheet_says_what_it_could_not_find(tmp_path):
    pytest.importorskip("PIL")
    sheet = _load("contact_sheet")
    args = argparse.Namespace(run=str(tmp_path / "nope"), json=None, images=None)
    with pytest.raises(SystemExit, match="no results.json"):
        sheet.resolve_run(args)


def test_compare_images_reports_steps_rather_than_sampling_them():
    """`--steps` means sampling steps everywhere else; this tool indexes them."""
    pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    text = _help("compare_images")
    assert "--at" in text
    assert "--steps" not in text


def test_check_comfy_load_takes_comfyui_as_a_flag():
    text = _help("check_comfy_load")
    assert "--comfyui" in text
    assert "ckpts [ckpts ...]" in text


def test_quant_fixtures_can_read_a_config(tmp_path):
    text = _help("quant_fixtures")
    assert "--config" in text
    assert "--algorithm" in text


def test_quant_fixtures_check_replays_the_manifest(tmp_path, monkeypatch):
    """The fixture is the manifest, not the CLI defaults.

    Written with damp=0.5, so a --check that quietly used the default (0.01)
    would report CHANGED on every layer.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    fixtures = _load("quant_fixtures")
    settings = {**fixtures.DEFAULTS, "damp": 0.5}

    torch.manual_seed(0)
    # int8_tensorwise wants in_features divisible by 256, and H must be non-trivial
    # or damp would have nothing to change.
    w = torch.randn(256, 256) * 0.02
    a = torch.randn(256, 256) * 0.1
    H = a.T @ a + torch.eye(256)
    qt = fixtures._run(w, H, **settings)

    out = tmp_path / "fx"
    out.mkdir()
    for part, tensor in (("w", w), ("H", H), ("qt", qt)):
        save_file({part: tensor}, str(out / f"layer.{part}.safetensors"))

    manifest = {"layers": {"layer": {"shape": [256, 256], "settings": settings, "sha": {}}}}
    (out / "manifest.json").write_text(json.dumps(manifest))

    monkeypatch.setattr(sys, "argv", ["quant_fixtures.py", "--check", "--out", str(out)])
    assert fixtures.main() == 0, "the manifest's settings must be replayed"

    # An explicit flag still wins over the manifest.
    monkeypatch.setattr(
        sys, "argv", ["quant_fixtures.py", "--check", "--out", str(out), "--damp", "0.01"]
    )
    assert fixtures.main() == 1, "--damp 0.01 must not match a fixture built with 0.5"


def test_quant_fixtures_reads_a_manifest_without_per_layer_settings(tmp_path, monkeypatch):
    """Fixtures written before the settings were recorded still check out."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    fixtures = _load("quant_fixtures")
    legacy = {"algo": "gptq", "scale": "amax", "policy": "int8_tensorwise",
              "block": 128, "damp": 0.01, "alpha": 1.0}
    settings = {**fixtures.DEFAULTS, **legacy}

    torch.manual_seed(1)
    w = torch.randn(256, 256) * 0.02
    H = torch.eye(256)
    qt = fixtures._run(w, H, **settings)

    out = tmp_path / "old"
    out.mkdir()
    for part, tensor in (("w", w), ("H", H), ("qt", qt)):
        save_file({part: tensor}, str(out / f"layer.{part}.safetensors"))
    (out / "manifest.json").write_text(
        json.dumps({"config": legacy, "layers": {"layer": {"shape": [256, 256], "sha": {}}}})
    )

    monkeypatch.setattr(sys, "argv", ["quant_fixtures.py", "--check", "--out", str(out)])
    assert fixtures.main() == 0


def test_quant_fixtures_refuses_gptaq():
    """gptaq needs a delta cross-product that a fixture cannot carry."""
    pytest.importorskip("torch")
    fixtures = _load("quant_fixtures")
    with pytest.raises(SystemExit, match="delta cross-product"):
        fixtures.settings_for("layer", None, {"algo": "gptaq"})
