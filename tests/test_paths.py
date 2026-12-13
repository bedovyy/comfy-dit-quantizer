"""Model file names resolve through ComfyUI's folders, absolute paths unchanged."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ditquant.paths import resolve_model


def test_an_existing_path_wins(tmp_path):
    f = tmp_path / "custom.safetensors"
    f.write_bytes(b"")
    assert resolve_model(f) == f
    assert resolve_model(str(f), comfyui=tmp_path) == f


def test_a_name_is_found_in_the_text_encoder_folder(tmp_path):
    (tmp_path / "models" / "text_encoders").mkdir(parents=True)
    f = tmp_path / "models" / "text_encoders" / "qwen_3_4b.safetensors"
    f.write_bytes(b"")
    assert resolve_model("qwen_3_4b.safetensors", tmp_path, "clip") == f


def test_both_diffusion_folder_names_are_searched(tmp_path):
    for folder in ("diffusion_models", "unet"):
        (tmp_path / "models" / folder).mkdir(parents=True, exist_ok=True)
    legacy = tmp_path / "models" / "unet" / "model.safetensors"
    legacy.write_bytes(b"")
    assert resolve_model("model.safetensors", tmp_path, "diffusion") == legacy


def test_the_environment_variable_is_used_when_no_root_is_passed(tmp_path, monkeypatch):
    (tmp_path / "models" / "vae").mkdir(parents=True)
    f = tmp_path / "models" / "vae" / "flux2-vae.safetensors"
    f.write_bytes(b"")
    monkeypatch.setenv("COMFYUI_PATH", str(tmp_path))
    assert resolve_model("flux2-vae.safetensors", kind="vae") == f


def test_a_missing_name_says_where_it_looked(tmp_path):
    with pytest.raises(FileNotFoundError, match="text_encoders"):
        resolve_model("nope.safetensors", tmp_path, "clip")


def test_no_root_at_all_asks_for_one():
    with pytest.raises(FileNotFoundError, match="COMFYUI_PATH"):
        resolve_model("nope.safetensors")
