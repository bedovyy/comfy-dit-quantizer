"""Inputs that drive a sampling run.

Prompts for calibration and evaluation now; reference images for edit models
later. Everything here is plain files so a run is reproducible from the repo.
"""
from __future__ import annotations

from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
DEFAULT_PROMPTS = PROMPTS_DIR / "default-64.txt"


def resolve_prompts_path(path: str | Path | None = None) -> Path:
    """Resolve a prompt file path or preset name under `prompts/`."""
    if path is None:
        return DEFAULT_PROMPTS
    p = Path(path).expanduser()
    if p.is_file():
        return p
    if not p.is_absolute():
        for cand in (PROMPTS_DIR / p, PROMPTS_DIR / f"{p}.txt"):
            if cand.is_file():
                return cand
    return p


def load_prompts(path: str | Path | None = None) -> list[str]:
    """Prompts from a text file; blank lines and '#' comments are skipped."""
    p = resolve_prompts_path(path)
    prompts = [
        line.strip()
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not prompts:
        raise ValueError(f"no prompts found in {str(p)!r}")
    return prompts
