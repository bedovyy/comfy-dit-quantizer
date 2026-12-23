"""Resolve model file names the way ComfyUI does, without importing ComfyUI.

A shipped config should be portable: `qwen_3_4b.safetensors` has to mean whatever
the user's own `ComfyUI/models/text_encoders` says it means, not one box's
absolute path. An existing path always wins, so absolute paths keep working and
nothing changes for anyone who already writes them.

`extra_model_paths.yaml` is read here rather than by importing `folder_paths`,
because resolution also serves the RTN path, which must not import torch. The
file is a small, stable format: one section per install, each mapping folder
names to paths, relative to `base_path` when it sets one.

The folder names are a default, not a rule. A config may override any of them
under `calibration.folders`, which is how a box that files its models somewhere
else (or a second install using different names) stays supported.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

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


def extra_model_paths(comfyui: str | Path) -> dict[str, list[Path]]:
    """The folders `extra_model_paths.yaml` adds, keyed by ComfyUI folder name.

    Values may be one path per line, a list, or a single path; a section's
    `base_path` makes relative entries relative to itself, exactly as ComfyUI
    reads them. A file that does not parse is ignored -- it is ComfyUI's file,
    and a broken one must not stop a quantization that never needed it.
    """
    root = Path(str(comfyui)).expanduser()
    cfg = root / "extra_model_paths.yaml"
    if not cfg.is_file():
        return {}
    try:
        raw = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
    found: dict[str, list[Path]] = {}
    for section in raw.values():
        if not isinstance(section, dict):
            continue
        base = section.get("base_path")
        base_path = Path(str(base)).expanduser() if base else root
        for key, value in section.items():
            if key in ("base_path", "is_default"):
                continue
            lines = value if isinstance(value, list) else str(value).splitlines()
            for line in lines:
                text = str(line).strip()
                if not text:
                    continue
                path = Path(text).expanduser()
                found.setdefault(key, []).append(
                    path if path.is_absolute() else base_path / path
                )
    return found


def is_comfyui_checkout(path: str | Path) -> bool:
    """Return True when *path* looks like a real ComfyUI checkout."""
    p = Path(str(path)).expanduser()
    return p.is_dir() and (p / "comfy").is_dir() and (p / "folder_paths.py").is_file()


def comfyui_root(cli: str | Path | None = None) -> Path:
    """The ComfyUI checkout to import model classes from.

    One setting for the whole tool: `--comfyui` for this run, else `COMFYUI_PATH`.
    A config does not carry it -- a machine path in a shared file is how two
    runs end up calibrating against different checkouts without saying so.
    """
    for candidate in (cli, os.environ.get("COMFYUI_PATH")):
        if candidate:
            path = Path(str(candidate)).expanduser()
            if not path.is_dir():
                raise FileNotFoundError(f"ComfyUI checkout not found: {path}")
            return path
    raise FileNotFoundError(
        "no ComfyUI checkout: pass --comfyui or set COMFYUI_PATH "
        "(export COMFYUI_PATH=/path/to/ComfyUI on POSIX, "
        "set COMFYUI_PATH=C:\\path\\to\\ComfyUI on Windows)"
    )


def model_dirs(comfyui: str | Path | None = None, kind: str = "diffusion",
               folders: dict | None = None) -> list[Path]:
    """Every directory a bare model name may live in, in search order."""
    names = folder_map(folders)[kind]
    dirs: list[Path] = []
    for candidate in (comfyui, os.environ.get("COMFYUI_PATH")):
        if not candidate:
            continue
        root = Path(str(candidate)).expanduser()
        extra = extra_model_paths(root)
        for folder in names:
            dirs.append(root / "models" / folder)
            dirs.extend(extra.get(folder, []))
    seen: set[str] = set()
    ordered: list[Path] = []
    for path in dirs:
        if str(path) not in seen:
            seen.add(str(path))
            ordered.append(path)
    return ordered


def resolve_model(value: str | Path, comfyui: str | Path | None = None,
                  kind: str = "diffusion",
                  folders: dict | None = None) -> Path:
    path = Path(str(value)).expanduser()
    if path.is_file():
        return path

    dirs = model_dirs(comfyui, kind, folders)
    for base in dirs:
        hit = base / str(value)
        if hit.is_file():
            return hit

    if dirs:
        raise FileNotFoundError(
            f"cannot find {str(value)!r}; looked in {', '.join(str(d) for d in dirs)}"
        )
    raise FileNotFoundError(
        f"cannot find {str(value)!r}: not a file, and no ComfyUI root to search. "
        f"Pass an absolute path or set COMFYUI_PATH."
    )
