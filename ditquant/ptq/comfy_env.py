"""Import ComfyUI in-process without touching its CLI or its files."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from .. import paths


class ComfyEnv:
    def __init__(self, path: str | Path, folders: dict | None = None):
        self.path = Path(path).resolve()
        # Folder names come from the config so a box that files its models
        # elsewhere keeps working; the ComfyUI defaults apply otherwise.
        self.folders = paths.folder_map(folders)
        if not (self.path / "comfy" / "sd.py").is_file():
            raise FileNotFoundError(f"{self.path} does not look like a ComfyUI checkout")

    def __enter__(self):
        sys.path.insert(0, str(self.path))
        import comfy.options

        comfy.options.args_parsing = False
        import folder_paths  # noqa: F401  (registers model folders)

        self._load_extra_paths()
        self._cm = __import__("comfy.model_management", fromlist=["x"])
        return self

    def _load_extra_paths(self) -> None:
        """Read extra_model_paths.yaml the way ComfyUI's main.py does.

        ComfyUI loads it from its own CLI startup, which we never run, so a box
        that keeps its models outside the checkout -- `base_path: /ai/data/sd`
        with `vae: models/VAE` -- would resolve nothing by name even though a
        real ComfyUI session would. Failures are left to raise: a broken file
        should look broken here too, not quietly resolve nothing.
        """
        config = self.path / "extra_model_paths.yaml"
        if not config.is_file():
            return
        from utils.extra_config import load_extra_path_config

        load_extra_path_config(str(config))

    def __exit__(self, *exc):
        self.unload()
        if str(self.path) in sys.path:
            sys.path.remove(str(self.path))
        return False

    # -- path resolution ---------------------------------------------------
    # A config should be portable: `qwen_3_4b.safetensors` means whatever
    # ComfyUI's own `models/text_encoders` says it means, not one box's absolute
    # path. An existing path always wins, so absolute paths keep working.
    def resolve(self, kind: str, value: str | Path,
                folders: dict | None = None) -> Path:
        p = Path(str(value)).expanduser()
        if p.is_file():
            return p
        import folder_paths

        names = paths.folder_map(folders)[kind] if folders else self.folders[kind]
        for folder in names:
            try:
                hit = folder_paths.get_full_path(folder, str(value))
            except KeyError:  # folder not registered in this ComfyUI build
                continue
            if hit and Path(hit).is_file():
                return Path(hit)
        return paths.resolve_model(value, self.path, kind, folders)

    # -- loading -----------------------------------------------------------
    def load_diffusion_model(self, path: str | Path, dtype=torch.bfloat16):
        import comfy.sd

        return comfy.sd.load_diffusion_model(
            str(self.resolve("diffusion", path)), model_options={"dtype": dtype}
        )

    def load_clip(self, path: str | Path, clip_type: str):
        import comfy.sd

        kind = getattr(comfy.sd.CLIPType, clip_type.upper(), None)
        if kind is None:
            raise ValueError(f"unknown CLIP type {clip_type!r}")
        return comfy.sd.load_clip(
            ckpt_paths=[str(self.resolve("clip", path))], clip_type=kind, model_options={}
        )

    def load_vae(self, path: str | Path):
        import comfy.sd
        import comfy.utils

        sd = comfy.utils.load_torch_file(str(self.resolve("vae", path)), safe_load=True)
        return comfy.sd.VAE(sd=sd)

    # -- runtime -----------------------------------------------------------
    def device(self) -> torch.device:
        return self._cm.get_torch_device()

    def unload(self) -> None:
        self._cm.unload_all_models()
        self._cm.soft_empty_cache()


def model_index(comfyui: str | Path, folders: dict | None = None) -> dict:
    """Every model ComfyUI itself would resolve, with the path it resolves to.

    A WebUI needs both halves: the name to show and the absolute path to hand
    back to the CLI. Reading `extra_model_paths.yaml` is ComfyUI's job, so it is
    done here by importing the checkout rather than by re-parsing the file.
    """
    with ComfyEnv(comfyui, folders) as env:
        import folder_paths

        kinds = paths.folder_map(folders)
        models: dict[str, list[dict]] = {}
        roots: set[str] = set()
        for kind, names in kinds.items():
            seen: dict[str, str] = {}
            for folder in names:
                try:
                    listed = folder_paths.get_filename_list(folder)
                except KeyError:  # folder not registered in this ComfyUI build
                    continue
                for entry in listed:
                    full = folder_paths.get_full_path(folder, entry)
                    if full:
                        seen.setdefault(entry, str(Path(full).resolve()))
                for root in folder_paths.folder_names_and_paths.get(folder, ([], set()))[0]:
                    roots.add(str(Path(root).resolve()))
            models[kind] = [{"name": n, "path": p} for n, p in sorted(seen.items())]
        return {
            "comfyui": str(env.path),
            "roots": sorted(roots),
            "models": models,
        }
