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
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

from . import __version__

_ATTENTION = {
    "attention_pytorch": "pytorch",
    "attention_flash": "flash",
    "attention_sage": "sage",
    "attention_comfy_kitchen_int8": "ck_int8",
    "attention_xformers": "xformers",
    "attention_sub_quad": "sub_quad",
    "attention_split": "split",
    "attention_basic": "basic",
}


def attention() -> str | None:
    """The attention ComfyUI settled on, if it is loaded at all.

    `comfy.ldm.modules.attention` picks its kernel when it is imported, so this
    reads that decision rather than making one. It is worth recording: on Anima
    the choice moves the Hessians of the layers behind attention by ~4e-3 and
    the final latent by ~3e-2, so two builds of one config disagree unless they
    ran the same backend. A build that never imported ComfyUI records nothing.
    """
    module = sys.modules.get("comfy.ldm.modules.attention")
    name = getattr(getattr(module, "optimized_attention", None), "__name__", None)
    if not name:
        return None
    return _ATTENTION.get(name, name)


@lru_cache(maxsize=256)
def _sha16_cached(realpath: str, size: int, mtime_ns: int) -> str:
    h = hashlib.sha256()
    with open(realpath, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def file_sha16(path: str | Path) -> str:
    """Content identity of a file (first 16 hex chars of SHA-256), cached by stat."""
    p = Path(path)
    st = p.stat()
    return _sha16_cached(os.path.realpath(p), st.st_size, st.st_mtime_ns)


def _sha16(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    return file_sha16(p)


def _file(path: str | Path | None) -> dict | None:
    if not path:
        return None
    p = Path(path)
    record = {"name": p.name}
    if p.is_file():
        record["bytes"] = p.stat().st_size
        record["sha256_16"] = _sha16(p)
    return record


def build(cfg, src: str | Path | None = None, extra: dict | None = None,
          calibration: dict | None = None) -> dict:
    """Metadata for a freshly quantized checkpoint.

    `calibration` overrides the config's calibration block in the record: a
    resolved runtime value (per_block: null -> the prompt count actually used)
    is what a rerun needs, not the "auto" that was written.
    """
    from .config import calibration_settings

    cal = dict(calibration_settings(cfg))
    if calibration:
        cal.update(calibration)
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
                    "attention": attention(),
                    "rules": [
                        {"match": list(r.match), "policy": r.policy} for r in cfg.rules
                    ],
                },
                "calibration": {
                    "prompts": _file(cal.get("prompts")),
                    "max_prompts": cal.get("max_prompts"),
                    "clip": _file(clip.get("path")),
                    "clip_type": clip.get("type"),
                    "vae": _file((cal.get("vae") or {}).get("path")),
                    "steps": cal.get("steps"),
                    "resolution": cal.get("resolution"),
                    "cfg": cal.get("cfg"),
                    "sampler": cal.get("sampler"),
                    "scheduler": cal.get("scheduler"),
                    "negative": cal.get("negative"),
                    "mode": cal.get("mode"),
                    "per_block": cal.get("per_block"),
                    "damp": cal.get("damp"),
                    "block": cal.get("block"),
                    "carry": cal.get("carry"),
                    "trust": cal.get("trust"),
                    "hessian_dtype": cal.get("hessian_dtype"),
                    "compute_dtype": cal.get("compute_dtype"),
                    "alpha": cal.get("alpha"),
                },
                **({"extra": extra} if extra else {}),
            },
            separators=(",", ":"),
            sort_keys=True,
        ),
    }
    return record
