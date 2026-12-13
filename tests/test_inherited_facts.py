"""A comparison inherits the model's encoder and VAE instead of repeating them.

Keeping a copy of the text encoder in the sample spec is how one run ended up
feeding Anima's encoder to Flux: the spec was copied from another model and the
copy went stale. The checkpoint records what built it, so the spec only needs to
override.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import compare_latents as cl  # noqa: E402


def _write(path: Path, meta: dict | None) -> Path:
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    save_file({"w": torch.zeros(2, 2)}, str(path), metadata=meta or {})
    return path


def test_metadata_is_read_back(tmp_path):
    import json

    payload = {"calibration": {"clip": {"name": "qwen_3_4b.safetensors"},
                               "clip_type": "flux2"}}
    p = _write(tmp_path / "m.safetensors", {"format": "pt",
                                            "ditquant": json.dumps(payload)})
    assert cl.checkpoint_metadata(p)["calibration"]["clip_type"] == "flux2"


def test_a_plain_checkpoint_has_no_metadata(tmp_path):
    p = _write(tmp_path / "m.safetensors", None)
    assert cl.checkpoint_metadata(p) == {}


def test_the_clip_and_vae_are_inherited_from_the_checkpoint(tmp_path):
    import json

    payload = {"calibration": {
        "clip": {"name": "qwen_3_4b.safetensors"},
        "clip_type": "flux2",
        "vae": {"name": "flux2-vae.safetensors"},
    }}
    p = _write(tmp_path / "m.safetensors", {"ditquant": json.dumps(payload)})
    clip, vae = cl.inherited_model_facts([("orig", str(p)), ("q", str(p))])
    assert clip == {"path": "qwen_3_4b.safetensors", "type": "flux2"}
    assert vae == {"path": "flux2-vae.safetensors"}


def test_an_older_checkpoint_simply_inherits_nothing(tmp_path):
    p = _write(tmp_path / "m.safetensors", {"format": "pt"})
    assert cl.inherited_model_facts([("orig", str(p))]) == ({}, {})


def test_the_first_checkpoint_that_knows_wins(tmp_path):
    """The reference may be unquantized; the quantized one carries the record."""
    import json

    plain = _write(tmp_path / "orig.safetensors", None)
    known = _write(tmp_path / "q.safetensors",
                   {"ditquant": json.dumps({"calibration": {
                       "clip": {"name": "qwen_3_06b_base.safetensors"},
                       "clip_type": "qwen_image"}})})
    clip, _ = cl.inherited_model_facts([("orig", str(plain)), ("q", str(known))])
    assert clip["type"] == "qwen_image"
