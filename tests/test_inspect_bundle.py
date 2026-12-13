"""tools/inspect_bundle.py against synthetic bundle dirs.

The tool is loaded by file path (it is stdlib-only) so this test never
imports ditquant or torch.
"""
from __future__ import annotations

import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "inspect_bundle.py"
Q = "model.diffusion_model.blocks.5.self_attn.q_proj"
K = "model.diffusion_model.blocks.5.self_attn.k_proj"


def _load():
    spec = importlib.util.spec_from_file_location("inspect_bundle", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


inspect = _load()


def _manifest(**over):
    """Manifest as save_bundle writes it; 'algorithm' deliberately absent."""
    meta = {
        "fingerprint": "45f2a751d7f47c8a",
        "source": "/ai/data/sd/models/diffusion_models/anima-turbo-v1.2b.safetensors",
        "prompts": "c438f05ce9884808",
        "n_prompts": 16,
        "steps": 8,
        "resolution": 1024,
        "damp": 0.01,
        "created": "2026-12-13T03:14:21",
        "layout": "triangle",
        "dtype": "fp16",
        "layers": [Q, K],
    }
    meta.update(over)
    return meta


def _bundle(path: Path, meta: dict) -> Path:
    """manifest.json + dummy layer files with plausible names."""
    path.mkdir(parents=True)
    (path / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    for layer in meta.get("layers", []):
        (path / f"{layer}.safetensors").write_bytes(b"not a real tensor file")
    return path


def _fake_safetensors(path: Path, names: list[str]) -> None:
    """Minimal real header so the stdlib parser gets exercised too."""
    header = json.dumps({n: {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]} for n in names})
    blob = header.encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\x00\x00")


def test_layer_count_and_missing_key_defaults(tmp_path):
    meta = _manifest()
    del meta["damp"]  # algorithm is already absent from _manifest()
    bundle = _bundle(tmp_path / "b", meta)
    info = inspect.collect(bundle)
    assert info["layers"] == 2
    # Absent in this manifest: algorithm falls back to gptq, damp shows as None.
    assert info["algorithm"] == "gptq"
    assert info["damp"] is None
    assert info["corrections"] is False
    assert info["size_bytes"] > 0


def test_text_output_is_an_aligned_block(tmp_path):
    bundle = _bundle(tmp_path / "b", _manifest(damp=0.02))
    info = inspect.collect(bundle)
    out = inspect.render(info)
    width = max(len(k) for k in info)
    assert len(out.splitlines()) == len(info)
    assert f"{'algorithm':<{width}}  gptq" in out
    assert f"{'layers':<{width}}  2" in out
    assert f"{'corrections':<{width}}  absent" in out


def test_json_output_matches_text_fields(tmp_path, capsys):
    bundle = _bundle(tmp_path / "b", _manifest())
    assert inspect.main([str(bundle), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["layers"] == 2
    assert data["algorithm"] == "gptq"
    assert data["fingerprint"] == "45f2a751d7f47c8a"


def test_real_header_exposes_layers_and_corrections(tmp_path):
    # No "layers" key: count comes from ".H" tensors, ".corr" flags corrections.
    meta = _manifest()
    del meta["layers"]
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    _fake_safetensors(tmp_path / "b" / "h.safetensors", [f"{Q}.H", f"{K}.H", f"{Q}.corr"])
    info = inspect.collect(tmp_path / "b")
    assert info["layers"] == 2
    assert info["corrections"] is True


def test_missing_directory_exits_nonzero(tmp_path, capsys):
    assert inspect.main([str(tmp_path / "nope")]) == 1
    assert "no such directory" in capsys.readouterr().err


def test_missing_manifest_exits_nonzero(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    assert inspect.main([str(tmp_path / "empty")]) == 1
    assert "manifest.json" in capsys.readouterr().err


def test_cli_end_to_end_no_torch_needed(tmp_path):
    bundle = _bundle(tmp_path / "b", _manifest())
    for extra in ([], ["--json"]):
        run = subprocess.run(
            [sys.executable, str(TOOL), str(bundle), *extra],
            capture_output=True,
            text=True,
        )
        assert run.returncode == 0, run.stderr
    missing = subprocess.run(
        [sys.executable, str(TOOL), str(tmp_path / "gone")],
        capture_output=True,
        text=True,
    )
    assert missing.returncode == 1
    assert "error:" in missing.stderr
