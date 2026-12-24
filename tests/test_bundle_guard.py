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
    overlay_identity,
    verify_bundle,
)

LAYERS = [
    "net.blocks.0.self_attn.q_proj",
    "net.blocks.0.mlp.layer1",
    "net.blocks.1.self_attn.q_proj",
]
DENIED = "net.blocks.0.adaln_modulation.1"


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
            "rules": [{"match": ["q_proj", ".mlp"], "policy": "int8_tensorwise"}],
            "calibration": cal,
        },
        "t",
    )


def _cfg_extras(**cal):
    return parse(
        {
            "algorithm": "ldlq",
            "rules": [{"match": ["adaln_modulation"], "policy": "int8_tensorwise"}],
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


def test_a_changed_shape_is_refused(tmp_path):
    """A manifest whose architecture hash does not match the run is refused."""
    src = _checkpoint(tmp_path / "m.safetensors")
    meta = _meta(src)
    meta["arch"] = "0" * 16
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
    for cal in (
        {"ptq": {"damp": 0.05}},
        {"max_ram_gb": 24},
        {"global": {"groups": 4}},
        {"global": {"hessian_dtype": "fp32"}},
    ):
        assert _identity(src, _cfg(**cal))["key"] == base, cal

    # Changing what is measured must.
    for cal in (
        {"steps": 16},
        {"resolution": 768},
        {"cfg": 1.0},
        {"sampler": "dpmpp_2m"},
        {"scheduler": "karras"},
        {"negative": "bad"},
    ):
        assert _identity(src, _cfg(**cal))["key"] != base, cal


def test_the_key_ignores_the_rules_and_the_algorithm(tmp_path):
    """One base bundle serves every config of the model, whatever it quantizes."""
    src = _checkpoint(tmp_path / "m.safetensors")
    base = _identity(src)["key"]
    narrow = parse(
        {"algorithm": "gptq",
         "rules": [{"match": ["q_proj"], "policy": "int8_tensorwise"}]},
        "t",
    )
    assert _identity(src, narrow)["key"] == base
    assert _identity(src, narrow)["shapes"] == {"net.blocks.0.self_attn.q_proj":
                                               (256, 256), "net.blocks.1.self_attn.q_proj":
                                               (256, 256)}


def test_the_clip_type_is_part_of_the_key(tmp_path):
    src = _checkpoint(tmp_path / "m.safetensors")
    clip = {"path": "qwen_3_06b_base.safetensors"}
    a = _identity(src, _cfg(clip={**clip, "type": "qwen_image"}))
    b = _identity(src, _cfg(clip={**clip, "type": "flux2"}))
    assert a["key"] != b["key"]
    with pytest.raises(ConfigError, match="measured with"):
        verify_bundle({**a, "layers": sorted(a["shapes"])}, b)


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


def test_a_config_that_names_a_denied_layer_gets_an_overlay(tmp_path):
    src = _checkpoint(tmp_path / "m.safetensors", LAYERS + [DENIED])
    assert overlay_identity(_cfg(), str(src)) is None

    extra = overlay_identity(_cfg_extras(), str(src))
    assert extra is not None
    assert extra["shapes"] == {DENIED: (256, 256)}
    assert extra["key"] == bundle_identity(_cfg(), str(src))["key"]
    assert extra["extras"]

    path = bundle_path(tmp_path / "cache", extra)
    base_path = bundle_path(tmp_path / "cache", bundle_identity(_cfg(), str(src)))
    assert path.name == base_path.name.replace(
        ".safetensors", f"-x{extra['extras']}.safetensors"
    )

    meta = {**extra, "layers": [DENIED], "base_key": extra["key"], "extras": extra["extras"]}
    verify_bundle(meta, extra)

    meta["base_key"] = "0" * 12
    with pytest.raises(ConfigError, match="another base bundle"):
        verify_bundle(meta, extra)


def test_an_overlay_must_record_its_extras_and_base_key(tmp_path):
    src = _checkpoint(tmp_path / "m.safetensors", LAYERS + [DENIED])
    extra = overlay_identity(_cfg_extras(), str(src))
    assert extra is not None
    manifest = {k: v for k, v in extra.items() if k not in ("shapes", "extras")}
    good = {**manifest, "layers": [DENIED], "base_key": extra["key"], "extras": extra["extras"]}
    verify_bundle(good, extra)
    with pytest.raises(ConfigError, match="extra-layer set differs"):
        verify_bundle({**good, "extras": "0" * 16}, extra)
    with pytest.raises(ConfigError, match="extra-layer set differs"):
        verify_bundle({k: v for k, v in good.items() if k != "extras"}, extra)
    with pytest.raises(ConfigError, match="another base bundle"):
        verify_bundle({k: v for k, v in good.items() if k != "base_key"}, extra)


def test_a_layer_the_model_does_not_run_as_a_linear_is_not_missing(tmp_path):
    table = "net.blocks.0.mlp.table"
    src = _checkpoint(tmp_path / "m.safetensors", LAYERS + [table])
    meta = _meta(src)  # the config quantizes `table` too
    assert table in meta["shapes"]
    meta["layers"] = [layer for layer in meta["layers"] if layer != table]
    with pytest.raises(ConfigError, match="no Hessian"):
        verify_bundle(meta, _identity(src))
    meta["nonlinear"] = [table]
    verify_bundle(meta, _identity(src))


def test_the_key_moves_when_the_base_set_definition_does(tmp_path, monkeypatch):
    """A code change to the default rules lands on a new file, not an error."""
    from ditquant.ptq import calibration

    src = _checkpoint(tmp_path / "m.safetensors")
    before = _identity(src)["key"]
    real = calibration._base_targets
    monkeypatch.setattr(
        calibration, "_base_targets",
        lambda s: {k: v for k, v in real(s).items() if "mlp" not in k},
    )
    assert _identity(src)["key"] != before


def test_the_key_moves_when_the_classifier_version_does(tmp_path, monkeypatch):
    from ditquant.ptq import calibration

    src = _checkpoint(tmp_path / "m.safetensors")
    before = _identity(src)["key"]
    monkeypatch.setattr(calibration, "BASE_RULES_VERSION", "rules-2")
    assert _identity(src)["key"] != before


def test_a_bundle_with_no_hessians_is_valid_when_every_target_is_nonlinear(tmp_path):
    table = "net.blocks.0.mlp.table"
    src = _checkpoint(tmp_path / "m.safetensors", LAYERS + [table])
    cfg = parse({"algorithm": "ldlq", "default": "keep",
                 "rules": [{"match": ["table"], "policy": "int8_tensorwise"}]}, "t")
    ident = bundle_identity(cfg, str(src))
    assert ident["shapes"] == {table: (256, 256)}
    verify_bundle({**ident, "layers": [], "nonlinear": [table]}, ident)
    # An empty layer list is still checked: only `nonlinear` excuses a target.
    with pytest.raises(ConfigError, match="no Hessian"):
        verify_bundle({**ident, "layers": []}, ident)
