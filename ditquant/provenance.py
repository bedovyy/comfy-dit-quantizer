"""What produced this checkpoint, recorded inside it.

A quantized file is easy to lose track of: months later nothing in it says which
base model it came from, which algorithm built it, or what it was calibrated on.
ComfyUI ignores `__metadata__` keys it does not know, so the whole record rides
along as one JSON string under `ditquant`.

Absolute paths are deliberately not recorded -- only the file name and a hash.
A checkpoint is often shared, and a path says as much about the machine that
built it as about the model. The hash identifies the source exactly, which is
what actually matters for reproducing a run.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from . import __version__


def _hash12(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _file(path: str | Path | None) -> dict | None:
    if not path:
        return None
    p = Path(path)
    record = {"name": p.name}
    if p.is_file():
        record["bytes"] = p.stat().st_size
        record["sha256_16"] = _hash12(p)
    return record


def build(cfg, src: str | Path | None = None, extra: dict | None = None) -> dict:
    """Metadata for a freshly quantized checkpoint."""
    cal = dict(cfg.calibration or {})
    clip = dict(cal.get("clip") or {})
    record = {
        "format": "pt",
        "ditquant": json.dumps(
            {
                "version": __version__,
                "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "source": _file(src),
                "settings": {
                    "scale": cfg.scale,
                    "algorithm": cfg.algorithm,
                    "actorder": bool(cal.get("actorder")),
                    "rules": [
                        {"match": list(r.match), "policy": r.policy} for r in cfg.rules
                    ],
                },
                "calibration": {
                    "prompts": _file(cal.get("prompts")),
                    "clip": _file(clip.get("path")),
                    "clip_type": clip.get("type"),
                    "vae": _file((cal.get("vae") or {}).get("path")),
                    "steps": cal.get("steps"),
                    "resolution": cal.get("resolution"),
                    "samples_per_linear": cal.get("samples_per_linear"),
                },
                **({"extra": extra} if extra else {}),
            },
            separators=(",", ":"),
            sort_keys=True,
        ),
    }
    return record
