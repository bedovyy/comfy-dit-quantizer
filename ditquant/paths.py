"""Resolve model file names the way ComfyUI does, without importing ComfyUI.

A shipped config should be portable: `qwen_3_4b.safetensors` has to mean whatever
the user's own `ComfyUI/models/text_encoders` says it means, not one box's
absolute path. An existing path always wins, so absolute paths keep working and
nothing changes for anyone who already writes them.

`ComfyEnv.resolve` prefers ComfyUI's own folder registry (it also honours extra
`extra_model_paths.yaml` entries) and falls back to this plain filesystem search,
which is what the non-ComfyUI paths -- `Source`, RTN -- need.

The folder names are a default, not a rule. A config may override any of them
under `calibration.folders`, which is how a box that files its models somewhere
else (or a second install using different names) stays supported.
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_FOLDERS = {
    "diffusion": ("diffusion_models", "unet"),
    "clip": ("text_encoders", "clip"),
    "vae": ("vae",),
}


def folder_map(overrides: dict | None = None) -> dict[str, tuple[str, ...]]:
    """Defaults with any per-kind overrides applied."""
    merged = {kind: tuple(names) for kind, names in DEFAULT_FOLDERS.items()}
    for kind, names in (overrides or {}).items():
        if kind not in merged:
            raise KeyError(
                f"unknown folder kind {kind!r}; known: {', '.join(sorted(merged))}"
            )
        merged[kind] = (names,) if isinstance(names, str) else tuple(names)
    return merged


def resolve_model(value: str | Path, comfyui: str | Path | None = None,
                  kind: str = "diffusion",
                  folders: dict | None = None) -> Path:
    path = Path(str(value)).expanduser()
    if path.is_file():
        return path

    names = folder_map(folders)[kind]
    roots = []
    for candidate in (comfyui, os.environ.get("COMFYUI_PATH")):
        if candidate:
            roots.append(Path(str(candidate)).expanduser() / "models")

    for root in roots:
        for folder in names:
            hit = root / folder / str(value)
            if hit.is_file():
                return hit

    if roots:
        searched = [str(root / folder) for root in roots for folder in names]
        raise FileNotFoundError(f"cannot find {str(value)!r}; looked in {', '.join(searched)}")
    raise FileNotFoundError(
        f"cannot find {str(value)!r}: not a file, and no ComfyUI root to search. "
        f"Pass an absolute path, set calibration.comfyui_path, or set COMFYUI_PATH."
    )
