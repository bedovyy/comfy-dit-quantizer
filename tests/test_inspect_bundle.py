"""tools/inspect_bundle.py against synthetic bundle files.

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
    """Manifest as save_bundle writes it."""
    meta = {
        "source": {
            "name": "anima-turbo-v1.2b.safetensors",
            "bytes": 3_100_000_000,
            "sha256_16": "45f2a751d7f47c8a",
        },
        "selection": "0f1e2d3c4b5a6978",
        "mode": "global",
        "clip": {"name": "qwen_3_06b_base.safetensors", "sha256_16": "aa11bb22cc33dd44"},
        "attention": "sdpa",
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


def _bundle(path: Path, meta: dict, names: list[str] | None = None) -> Path:
    """One safetensors file: metadata plus one dummy entry per layer tensor."""
    names = names if names is not None else [f"{n}.H" for n in meta.get("layers", [])]
    header: dict = {"__metadata__": {inspect.MANIFEST_KEY: json.dumps(meta)}}
    for name in names:
        header[name] = {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}
    blob = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\x00\x00" * max(1, len(names)))
    return path


def test_layer_count_and_absent_keys(tmp_path):
    meta = _manifest()
    del meta["damp"]
    bundle = _bundle(tmp_path / "b.safetensors", meta)
    info = inspect.collect(bundle)
    assert info["layers"] == 2
    # Absent from this manifest: damp shows as None, not as an error.
    assert info["damp"] is None
    assert info["corrections"] is False
    assert info["size_bytes"] > 0


def test_text_output_is_an_aligned_block(tmp_path):
    bundle = _bundle(tmp_path / "b.safetensors", _manifest(damp=0.02))
    info = inspect.collect(bundle)
    out = inspect.render(info)
    width = max(len(k) for k in info)
    assert len(out.splitlines()) == len(info)
    assert f"{'mode':<{width}}  global" in out
    assert f"{'layers':<{width}}  2" in out
    assert f"{'corrections':<{width}}  absent" in out


def test_json_output_matches_text_fields(tmp_path, capsys):
    bundle = _bundle(tmp_path / "b.safetensors", _manifest())
    assert inspect.main([str(bundle), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["layers"] == 2
    assert data["source"] == "anima-turbo-v1.2b.safetensors"
    assert data["source_sha"] == "45f2a751d7f47c8a"


def test_real_header_exposes_layers_and_corrections(tmp_path):
    # No "layers" key: count comes from ".H" tensors, ".corr" flags corrections.
    meta = _manifest()
    del meta["layers"]
    bundle = _bundle(
        tmp_path / "b.safetensors", meta, [f"{Q}.H", f"{K}.H", f"{Q}.corr"]
    )
    info = inspect.collect(bundle)
    assert info["layers"] == 2
    assert info["corrections"] is True


def test_missing_file_exits_nonzero(tmp_path, capsys):
    assert inspect.main([str(tmp_path / "nope.safetensors")]) == 1
    assert "not a file" in capsys.readouterr().err


def test_file_without_metadata_exits_nonzero(tmp_path, capsys):
    empty = tmp_path / "empty.safetensors"
    header = json.dumps({"a.H": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}})
    blob = header.encode("utf-8")
    empty.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\x00\x00")
    assert inspect.main([str(empty)]) == 1
    assert "ditquant" in capsys.readouterr().err


def test_cli_end_to_end_no_torch_needed(tmp_path):
    bundle = _bundle(tmp_path / "b.safetensors", _manifest())
    for extra in ([], ["--json"]):
        run = subprocess.run(
            [sys.executable, str(TOOL), str(bundle), *extra],
            capture_output=True,
            text=True,
        )
        assert run.returncode == 0, run.stderr
    missing = subprocess.run(
        [sys.executable, str(TOOL), str(tmp_path / "gone.safetensors")],
        capture_output=True,
        text=True,
    )
    assert missing.returncode == 1
    assert "error:" in missing.stderr
