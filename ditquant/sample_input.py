"""Inputs that drive a sampling run.

Prompts for calibration and evaluation now; reference images for edit models
later. Everything here is plain files so a run is reproducible from the repo.
"""
from __future__ import annotations

from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
DEFAULT_PROMPTS = DATA_DIR / "prompts.txt"


def load_prompts(path: str | Path | None = None) -> list[str]:
    """Prompts from a text file; blank lines and '#' comments are skipped."""
    p = Path(path) if path is not None else DEFAULT_PROMPTS
    prompts = [
        line.strip()
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not prompts:
        raise ValueError(f"no prompts found in {str(p)!r}")
    return prompts
