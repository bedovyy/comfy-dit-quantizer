"""Model file names resolve through ComfyUI's folders, absolute paths unchanged."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ditquant.paths import folder_map, resolve_model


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


def test_the_destination_is_never_resolved(tmp_path):
    """The output file does not exist yet, so looking it up would always fail."""
    from ditquant import cli

    cfg = tmp_path / "c.yaml"
    cfg.write_text("scale: amax\nrules:\n  - {match: ['q_proj'], policy: int8_tensorwise}\n")
    src = tmp_path / "src.safetensors"
    src.write_bytes(b"")
    dst = tmp_path / "out" / "new.safetensors"

    args = cli.build_parser().parse_args([str(cfg), str(src), str(dst)])
    _, srcs, out = cli._load(args)
    assert srcs == [str(src)]
    assert out == str(dst)



def test_folder_names_can_be_overridden(tmp_path):
    """A box that files its models somewhere else names the folder in the config."""
    (tmp_path / "models" / "mine").mkdir(parents=True)
    f = tmp_path / "models" / "mine" / "x.safetensors"
    f.write_bytes(b"")
    got = resolve_model("x.safetensors", tmp_path, "diffusion", {"diffusion": ["mine"]})
    assert got == f


def test_one_override_leaves_the_other_kinds_alone():
    merged = folder_map({"clip": "text_encoders_v2"})
    assert merged["clip"] == ("text_encoders_v2",)
    assert merged["vae"] == ("vae",)
    assert merged["diffusion"] == ("diffusion_models", "unet")


def test_an_unknown_folder_kind_is_rejected():
    with pytest.raises(KeyError, match="unknown folder kind"):
        folder_map({"weights": ["w"]})


def test_extra_model_paths_are_searched(tmp_path):
    """ComfyUI's own extra_model_paths.yaml adds folders; so do we."""
    base = tmp_path / "shared"
    extra = tmp_path / "elsewhere" / "unet"
    extra.mkdir(parents=True)
    f = extra / "model.safetensors"
    f.write_bytes(b"")
    (tmp_path / "extra_model_paths.yaml").write_text(
        "ai:\n"
        f"  base_path: {base}\n"
        "  diffusion_models: |\n"
        "    diffusion_models\n"
        f"    {extra}\n"
    )
    assert resolve_model("model.safetensors", tmp_path, "diffusion") == f


def test_extra_model_paths_relative_entries_follow_base_path(tmp_path):
    base = tmp_path / "shared"
    (base / "text_encoders").mkdir(parents=True)
    f = base / "text_encoders" / "clip.safetensors"
    f.write_bytes(b"")
    (tmp_path / "extra_model_paths.yaml").write_text(
        f"shared:\n  base_path: {base}\n  text_encoders: text_encoders\n"
    )
    assert resolve_model("clip.safetensors", tmp_path, "clip") == f


def test_a_broken_extra_model_paths_file_is_ignored(tmp_path):
    (tmp_path / "extra_model_paths.yaml").write_text("this: [is not: valid\n")
    (tmp_path / "models" / "vae").mkdir(parents=True)
    f = tmp_path / "models" / "vae" / "v.safetensors"
    f.write_bytes(b"")
    assert resolve_model("v.safetensors", tmp_path, "vae") == f
