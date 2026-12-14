"""Every calibrated algorithm is a calibration target, not just gptq."""
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ditquant.config import parse
from ditquant.ptq.calibration import _targets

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
    body = {"match": ["q_proj"], "policy": "int8_convrot", **rule}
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
         "rules": [{"match": ["q_proj"], "policy": "int8_convrot", "algorithm": "ldlq"}]},
        "t",
    )
    assert len(_targets(cfg, str(src))) == 2
