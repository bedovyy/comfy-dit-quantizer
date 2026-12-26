"""Checkpoint writer/reader round trip, metadata containers and requantize."""
import json

import torch

from ditquant.checkpoint import Writer, encode_conf
from ditquant.source import Source


class _FakeType:
    """Duck-typed QuantType: just enough for Writer.add_quantized."""

    def state_dict(self, qt, prefix):
        return {prefix: qt["q"], f"{prefix}_scale": qt["s"]}

    def comfy_conf(self, qt):
        return {"format": "fake"}


def _quantized():
    return {"q": torch.zeros(4, 8, dtype=torch.int8), "s": torch.ones(4, 1)}


def test_comfy_quant_container_roundtrip(tmp_path):
    w = Writer("comfy_quant")
    plain = torch.randn(4, 4)
    w.add_plain("plain.weight", plain)
    w.add_quantized("blocks.0.mlp", _quantized(), _FakeType())
    out = tmp_path / "q.safetensors"
    w.save(out, metadata={"ditquant": json.dumps({"version": "x"})})

    with Source(out) as s:
        assert s.conf["blocks.0.mlp"] == {"format": "fake"}
        assert torch.equal(s.get("plain.weight"), plain)
        keys = list(s.weights())
        assert "blocks.0.mlp.weight" in keys
        assert "blocks.0.mlp.comfy_quant" not in keys
        assert s.meta["ditquant"] == json.dumps({"version": "x"})
        payload = json.loads(bytes(s.get("blocks.0.mlp.comfy_quant").tolist()))
        assert payload == {"format": "fake"}


def test_metadata_container_roundtrip(tmp_path):
    w = Writer("metadata")
    w.add_quantized("blocks.0.mlp", _quantized(), _FakeType())
    out = tmp_path / "q.safetensors"
    w.save(out)
    with Source(out) as s:
        assert s.conf["blocks.0.mlp"] == {"format": "fake"}
        raw = json.loads(s.meta["_quantization_metadata"])
        assert raw["layers"]["blocks.0.mlp"] == {"format": "fake"}


def test_add_quantized_conf_extra_roundtrip(tmp_path):
    """conf_extra merges cleanly into both comfy_quant tensor and metadata containers."""
    for container in ("comfy_quant", "metadata"):
        w = Writer(container)
        w.add_quantized(
            "blocks.0.attn.q",
            _quantized(),
            _FakeType(),
            conf_extra={"ditquant": {"input_scale": 1.0}},
        )
        out = tmp_path / f"extra_{container}.safetensors"
        w.save(out)
        with Source(out) as s:
            assert s.conf["blocks.0.attn.q"] == {
                "format": "fake",
                "ditquant": {"input_scale": 1.0},
            }


def test_verify_catches_a_marker_without_weights():
    w = Writer("comfy_quant")
    w.tensors["blocks.0.mlp.comfy_quant"] = encode_conf({"format": "fake"})
    assert any("comfy_quant without weight" in p for p in w.verify())


def test_a_quantized_source_is_dequantized_before_requantizing(tmp_path):
    """--requantize reads the packed source back as floats first."""
    w = torch.randn(8, 16).bfloat16()
    scale = (w.abs().max() / 448.0).float()
    q = (w.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    path = tmp_path / "src.safetensors"
    from safetensors.torch import save_file

    save_file(
        {
            "blocks.0.mlp.weight": q,
            "blocks.0.mlp.weight_scale": scale.reshape(1),
            "blocks.0.mlp.comfy_quant": encode_conf({"format": "float8_e4m3fn"}),
        },
        str(path),
    )
    with Source(path) as s:
        assert "blocks.0.mlp" in s.conf
        got = s.dequantize("blocks.0.mlp")
    assert got.shape == w.shape
    assert torch.allclose(got.float(), q.float() * scale, rtol=2e-2, atol=1e-2)


def test_source_weights_skips_legacy_scale_sidecars(tmp_path):
    """Legacy `.scale_weight` / `.scale_input` sidecars must not leak through Source.weights()."""
    from safetensors.torch import save_file

    path = tmp_path / "legacy.safetensors"
    save_file(
        {
            "blocks.0.mlp.weight": torch.zeros(8, 16, dtype=torch.bfloat16),
            "blocks.0.mlp.scale_weight": torch.ones(1),
            "blocks.0.mlp.scale_input": torch.ones(1),
        },
        str(path),
    )
    with Source(path) as s:
        keys = list(s.weights())
    assert keys == ["blocks.0.mlp.weight"]

