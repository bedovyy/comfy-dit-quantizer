"""Every calibrated algorithm is a calibration target, not just gptq."""
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ditquant.config import parse
from ditquant.ptq.calibration import (
    _base_targets,
    _targets,
    bundle_identity,
    overlay_identity,
)

LAYERS = [
    "net.blocks.0.self_attn.q_proj",
    "net.blocks.0.mlp.layer1",
    "net.blocks.1.self_attn.q_proj",
]


def _checkpoint(path: Path, layers=LAYERS, shape=(256, 256)) -> Path:
    """A real safetensors header with zero-filled 2-D weights."""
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


def _cfg(algorithm: str, **rule):
    body = {"match": ["q_proj"], "policy": "int8_tensorwise", **rule}
    return parse({"algorithm": algorithm, "rules": [body]}, "t")


def test_ldlq_layers_are_targets(tmp_path):
    src = _checkpoint(tmp_path / "m.safetensors")
    got = _targets(_cfg("ldlq"), str(src))
    assert sorted(got) == ["net.blocks.0.self_attn.q_proj", "net.blocks.1.self_attn.q_proj"]


def test_gptaq_layers_are_targets(tmp_path):
    src = _checkpoint(tmp_path / "m.safetensors")
    assert len(_targets(_cfg("gptaq"), str(src))) == 2


def test_rtn_has_no_targets(tmp_path):
    src = _checkpoint(tmp_path / "m.safetensors")
    assert _targets(_cfg("rtn"), str(src)) == {}


def test_a_rule_may_name_the_algorithm(tmp_path):
    """The algorithm can come from the rule instead of the root."""
    src = _checkpoint(tmp_path / "m.safetensors")
    cfg = parse(
        {"algorithm": "rtn",
         "rules": [{"match": ["q_proj"], "policy": "int8_tensorwise", "algorithm": "ldlq"}]},
        "t",
    )
    assert len(_targets(cfg, str(src))) == 2


def test_the_base_set_does_not_depend_on_the_config(tmp_path):
    """It is the checkpoint's structural defaults -- every config can use it."""
    src = _checkpoint(tmp_path / "m.safetensors")
    assert sorted(_base_targets(str(src))) == sorted(LAYERS)


def test_rtn_config_still_shares_the_base_identity(tmp_path):
    src = _checkpoint(tmp_path / "m.safetensors")
    rtn = _cfg("rtn")
    assert bundle_identity(rtn, str(src))["shapes"] == {}
    assert bundle_identity(rtn, str(src))["key"] == bundle_identity(_cfg("ldlq"), str(src))["key"]


def test_a_named_denied_layer_is_an_extra_not_a_base_layer(tmp_path):
    src = _checkpoint(tmp_path / "m.safetensors", LAYERS + ["net.blocks.0.adaln_modulation.1"])
    denied = "net.blocks.0.adaln_modulation.1"
    assert denied not in _base_targets(str(src))

    cfg = parse({"algorithm": "ldlq",
                 "rules": [{"match": ["adaln_modulation"], "policy": "int8_tensorwise"}]}, "t")
    extra = overlay_identity(cfg, str(src))
    assert extra is not None
    assert extra["shapes"] == {denied: (256, 256)}
    assert extra["key"] == bundle_identity(cfg, str(src))["key"]
    assert overlay_identity(_cfg("ldlq"), str(src)) is None


def test_split_targets_separates_base_and_extras(tmp_path):
    from ditquant.ptq.calibration import split_targets

    denied = "net.blocks.0.adaln_modulation.1"
    src = _checkpoint(tmp_path / "m.safetensors", LAYERS + [denied])
    cfg = parse({"algorithm": "ldlq", "rules": [
        {"match": ["q_proj", ".mlp"], "policy": "int8_tensorwise"},
        {"match": ["adaln_modulation"], "policy": "int8_tensorwise"},
    ]}, "t")
    base, extras = split_targets(cfg, str(src))
    assert sorted(base) == sorted(LAYERS)
    assert sorted(extras) == [denied]


def test_a_rule_override_to_rtn_leaves_nothing_to_calibrate(tmp_path):
    """Root gptq + every calibrated rule rtn/keep: no Hessian is needed."""
    from ditquant.ptq.calibration import split_targets

    src = _checkpoint(tmp_path / "m.safetensors")
    cfg = parse({"algorithm": "gptq", "default": "keep",
                 "rules": [{"match": ["blocks."], "policy": "int8_tensorwise",
                            "algorithm": "rtn"}]}, "t")
    assert split_targets(cfg, str(src)) == ({}, {})


def test_an_extras_only_config_has_no_base_targets(tmp_path):
    from ditquant.ptq.calibration import split_targets

    denied = "net.blocks.0.adaln_modulation.1"
    src = _checkpoint(tmp_path / "m.safetensors", LAYERS + [denied])
    cfg = parse({"algorithm": "ldlq", "default": "keep",
                 "rules": [{"match": ["adaln_modulation"], "policy": "int8_tensorwise"}]}, "t")
    base, extras = split_targets(cfg, str(src))
    assert base == {}
    assert sorted(extras) == [denied]
