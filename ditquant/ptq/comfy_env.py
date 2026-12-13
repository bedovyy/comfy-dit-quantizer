"""Import ComfyUI in-process without touching its CLI or its files."""
from __future__ import annotations

import sys
from pathlib import Path

import torch


class ComfyEnv:
    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        if not (self.path / "comfy" / "sd.py").is_file():
            raise FileNotFoundError(f"{self.path} does not look like a ComfyUI checkout")

    def __enter__(self):
        sys.path.insert(0, str(self.path))
        import comfy.options

        comfy.options.args_parsing = False
        import folder_paths  # noqa: F401  (registers model folders)

        self._cm = __import__("comfy.model_management", fromlist=["x"])
        return self

    def __exit__(self, *exc):
        self.unload()
        if str(self.path) in sys.path:
            sys.path.remove(str(self.path))
        return False

    # -- loading -----------------------------------------------------------
    def load_diffusion_model(self, path: str | Path, dtype=torch.bfloat16):
        import comfy.sd

        return comfy.sd.load_diffusion_model(str(path), model_options={"dtype": dtype})

    def load_clip(self, path: str | Path, clip_type: str):
        import comfy.sd

        kind = getattr(comfy.sd.CLIPType, clip_type.upper(), None)
        if kind is None:
            raise ValueError(f"unknown CLIP type {clip_type!r}")
        return comfy.sd.load_clip(ckpt_paths=[str(path)], clip_type=kind, model_options={})

    def load_vae(self, path: str | Path):
        import comfy.sd
        import comfy.utils

        return comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(path), safe_load=True))

    # -- runtime -----------------------------------------------------------
    def device(self) -> torch.device:
        return self._cm.get_torch_device()

    def unload(self) -> None:
        self._cm.unload_all_models()
        self._cm.soft_empty_cache()
