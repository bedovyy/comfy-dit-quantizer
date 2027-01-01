"""Inputs and preset resolution that drive quantization, calibration, and evaluation.

Built-in read-only presets live at `<repo>/{configs,prompts,samples}/`.
User-owned overrides and custom files live at `<user_dir>/{configs,prompts,samples}/`
where `<user_dir>` defaults to `<repo>/user` (or `$DITQUANT_USER_DIR`).
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"
PROMPTS_DIR = REPO_ROOT / "prompts"
SAMPLES_DIR = REPO_ROOT / "samples"
DEFAULT_PROMPTS = PROMPTS_DIR / "default-64.txt"

# Backward-compatible aliases for built-in presets renamed to 1:1 symmetric names.
_LEGACY_PRESET_ALIASES: dict[str, dict[str, str]] = {
    "prompts": {
        "danbooru-64.txt": "anime-danbooru-64.txt",
        "danbooru-64": "anime-danbooru-64.txt",
    },
    "samples": {
        "dit-natural-64.json": "default-64.json",
        "dit-natural-64": "default-64.json",
        "sdxl-mixed-64.json": "sdxl-short-64.json",
        "sdxl-mixed-64": "sdxl-short-64.json",
    },
}


def user_dir(repo_root: Path | None = None) -> Path:
    """Resolve the user directory (`$DITQUANT_USER_DIR` or `<repo>/user`)."""
    env = os.environ.get("DITQUANT_USER_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return ((repo_root or REPO_ROOT) / "user").resolve()


def _candidates(base: Path, rel: Path, exts: tuple[str, ...]) -> list[Path]:
    out = [base / rel]
    if exts and rel.suffix.lower() not in exts:
        for ext in exts:
            out.append(base / f"{rel}{ext}")
    return out


def resolve_asset_path(
    path: str | Path,
    kind: str,
    exts: tuple[str, ...] = (),
    *,
    extra_dirs: tuple[Path, ...] = (),
    repo_root: Path | None = None,
    user_root: Path | None = None,
) -> Path:
    """Resolve a config / prompts / samples path with unified search order:

    1. Explicit path as given (if it exists on disk)
    2. Optional *extra_dirs* (e.g. config parent directory for co-located prompt files)
    3. Explicit `user/<kind>/...` or `user/...` -> `<user_dir>/<kind>/...`
    4. Explicit `<kind>/...` -> `<repo>/<kind>/...`
    5. Bare name -> `<user_dir>/<kind>/...` first, then `<repo>/<kind>/...`
    """
    raw = str(path).strip()
    p = Path(raw).expanduser()
    if p.is_file():
        return p
    if p.is_absolute():
        return p

    root = (repo_root or REPO_ROOT).resolve()
    uroot = (user_root.expanduser().resolve() if user_root is not None else user_dir(root))
    ukind = uroot / kind
    pkind = root / kind

    for d in extra_dirs:
        for cand in _candidates(d, p, exts):
            if cand.is_file():
                return cand

    norm = raw.replace("\\", "/")
    if norm.startswith(f"user/{kind}/"):
        rel = Path(norm[len(f"user/{kind}/"):])
        for cand in _candidates(ukind, rel, exts):
            if cand.is_file():
                return cand
        return ukind / rel

    if norm.startswith("user/"):
        rel = Path(norm[len("user/"):])
        for cand in _candidates(ukind, rel, exts):
            if cand.is_file():
                return cand
        return ukind / rel

    if norm.startswith(f"{kind}/"):
        rel = Path(norm[len(f"{kind}/"):])
        for cand in _candidates(pkind, rel, exts):
            if cand.is_file():
                return cand
        alias = _LEGACY_PRESET_ALIASES.get(kind, {}).get(rel.as_posix())
        if alias and (pkind / alias).is_file():
            return pkind / alias
        return pkind / rel

    for base in (ukind, pkind):
        for cand in _candidates(base, p, exts):
            if cand.is_file():
                return cand

    alias = _LEGACY_PRESET_ALIASES.get(kind, {}).get(norm)
    if alias and (pkind / alias).is_file():
        return pkind / alias

    # Fallback: relative to repo root (e.g. legacy subpaths)
    repo_rel = root / p
    if repo_rel.is_file():
        return repo_rel
    return p


def resolve_config_path(
    path: str | Path,
    *,
    repo_root: Path | None = None,
    user_root: Path | None = None,
) -> Path:
    """Resolve a quantization config path or bare name (`user/configs/` -> `configs/`)."""
    return resolve_asset_path(
        path,
        "configs",
        (".yaml", ".yml", ".json"),
        repo_root=repo_root,
        user_root=user_root,
    )


def resolve_prompts_path(
    path: str | Path | None = None,
    *,
    config_path: Path | None = None,
    repo_root: Path | None = None,
    user_root: Path | None = None,
) -> Path:
    """Resolve a prompt file path or preset name (`user/prompts/` -> `prompts/`)."""
    if path is None:
        return (repo_root or REPO_ROOT) / "prompts" / "default-64.txt" if repo_root else DEFAULT_PROMPTS
    extra = (config_path.parent,) if config_path is not None else ()
    return resolve_asset_path(
        path,
        "prompts",
        (".txt",),
        extra_dirs=extra,
        repo_root=repo_root,
        user_root=user_root,
    )


def resolve_sample_path(
    path: str | Path,
    *,
    repo_root: Path | None = None,
    user_root: Path | None = None,
) -> Path:
    """Resolve a comparison sample spec path or bare name (`user/samples/` -> `samples/`)."""
    return resolve_asset_path(
        path,
        "samples",
        (".json",),
        repo_root=repo_root,
        user_root=user_root,
    )


def decode_prompt_line(line: str) -> str:
    """Trim one prompt line and expand optional `\\n` paragraph escapes (for structured AV prompts)."""
    s = line.strip()
    return s.replace("\\n", "\n") if "\\n" in s else s


def load_prompts(path: str | Path | None = None) -> list[str]:
    """Prompts from a text file; blank lines and '#' comments are skipped."""
    p = resolve_prompts_path(path)
    prompts = [
        decode_prompt_line(line)
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not prompts:
        raise ValueError(f"no prompts found in {str(p)!r}")
    return prompts
