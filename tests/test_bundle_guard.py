"""A bundle is checked against the run before its Hessians are used."""
import json
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ditquant.config import ConfigError, parse
from ditquant.ptq.calibration import (
    bundle_identity,
    bundle_path,
    verify_bundle,
)

LAYERS = [
    "net.blocks.0.self_attn.q_proj",
    "net.blocks.0.mlp.layer1",
    "net.blocks.1.self_attn.q_proj",
]


def _checkpoint(path: Path, layers=LAYERS, shape=(256, 256)) -> Path:
    n = shape[0] * shape[1] * 2  # F16
    header, offset = {}, 0
    for layer in layers:
        header[f"{layer}.weight"] = {
            "dtype": "F16",
            "shape": list(shape),
            "data_offsets": [offset, offset + n],
        }
        offset += n
    blob = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\x00" * offset)
    return path


def _cfg(**cal):
    return parse(
        {
            "algorithm": "ldlq",
            "rules": [{"match": ["q_proj", ".mlp"], "policy": "int8_convrot"}],
            "calibration": cal,
        },
        "t",
    )


def _identity(src: Path, cfg=None) -> dict:
    return bundle_identity(cfg or _cfg(), str(src))


def _meta(src: Path, cfg=None) -> dict:
    """The manifest save_bundle would write, plus its layer list."""
    ident = _identity(src, cfg)
    return {**ident, "layers": sorted(ident["shapes"])}


def test_a_matching_bundle_passes(tmp_path, capsys):
    src = _checkpoint(tmp_path / "m.safetensors")
    verify_bundle(_meta(src), _identity(src))
    assert capsys.readouterr().err == ""


def test_another_checkpoint_is_refused(tmp_path):
    src = _checkpoint(tmp_path / "m.safetensors")
    other = _checkpoint(tmp_path / "other.safetensors")
    # same names, different bytes
    other.write_bytes(other.read_bytes()[:-8] + b"\x01" * 8)
    with pytest.raises(ConfigError, match="different checkpoint"):
        verify_bundle(_meta(src), _identity(other))


def test_a_missing_layer_is_refused(tmp_path):
    src = _checkpoint(tmp_path / "m.safetensors")
    meta = _meta(src)
    meta["layers"] = meta["layers"][:-1]
    with pytest.raises(ConfigError, match="no Hessian"):
        verify_bundle(meta, _identity(src))


def test_an_extra_layer_is_only_noted(tmp_path, capsys):
    src = _checkpoint(tmp_path / "m.safetensors")
    meta = _meta(src)
    meta["layers"] = meta["layers"] + ["net.blocks.9.self_attn.q_proj"]
    verify_bundle(meta, _identity(src))
    assert "unused by this config" in capsys.readouterr().err


def test_a_changed_shape_is_refused(tmp_path):
    """Same names, different shapes: the set matches, the matrices do not."""
    src = _checkpoint(tmp_path / "m.safetensors")
    meta = _meta(src)
    meta["selection"] = "0" * 16
    with pytest.raises(ConfigError, match="shape differs"):
        verify_bundle(meta, _identity(src))


def test_an_old_bundle_without_a_source_hash_is_only_noted(tmp_path, capsys):
    src = _checkpoint(tmp_path / "m.safetensors")
    verify_bundle({"layers": sorted(LAYERS)}, _identity(src))
    assert "no source hash" in capsys.readouterr().err


def test_an_empty_manifest_is_ignored(tmp_path):
    src = _checkpoint(tmp_path / "m.safetensors")
    verify_bundle({}, _identity(src))


def test_other_prompts_are_a_note_not_an_error(tmp_path, capsys):
    src = _checkpoint(tmp_path / "m.safetensors")
    meta = _meta(src)
    meta["prompts"] = "0" * 16
    verify_bundle(meta, _identity(src))
    assert "prompts=" in capsys.readouterr().err


def test_the_key_names_the_settings_that_change_the_matrices(tmp_path):
    src = _checkpoint(tmp_path / "m.safetensors")
    base = _identity(src)["key"]

    # Tuning how the numbers are used must not cost a re-measurement.
    for cal in ({"damp": 0.05}, {"max_gb": 24}, {"groups": 4}, {"hessian_dtype": "fp32"}):
        assert _identity(src, _cfg(**cal))["key"] == base, cal

    # Changing what is measured must.
    for cal in ({"steps": 16}, {"resolution": 1024}):
        assert _identity(src, _cfg(**cal))["key"] != base, cal


def test_the_key_follows_the_bytes_not_the_name(tmp_path):
    src = _checkpoint(tmp_path / "m.safetensors")
    copy = tmp_path / "renamed.safetensors"
    copy.write_bytes(src.read_bytes())
    assert _identity(copy)["key"] == _identity(src)["key"]


def test_a_bundle_is_named_by_model_and_key(tmp_path):
    src = _checkpoint(tmp_path / "m.safetensors")
    ident = _identity(src)
    path = bundle_path(tmp_path / "cache", ident)
    assert path.parent == tmp_path / "cache"
    assert path.name == f"{ident['source']['sha256_16']}-{ident['key']}.safetensors"
