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

import json
import os
import sys
import time
from collections import OrderedDict, namedtuple
from pathlib import Path

from . import __version__
from .safetensors_meta import (
    compute_file_sha16,
    default_sha_index_dir,
    lookup_sha_index,
    read_sha_index,
    record_sha_index,
)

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


_SHA_CACHE_MAX = 256
_REGISTERED_SHA: OrderedDict[tuple[str, int, int], str] = OrderedDict()
_CacheInfo = namedtuple("CacheInfo", ["hits", "misses", "maxsize", "currsize"])
_SHA_STATS = [0, 0]  # [hits, misses]


def _stat_key(path: str | Path) -> tuple[str, int, int]:
    p = Path(path)
    st = p.stat()
    return (os.path.realpath(p), st.st_size, st.st_mtime_ns)


def _mem_put(key: tuple[str, int, int], digest: str) -> None:
    _REGISTERED_SHA[key] = digest
    _REGISTERED_SHA.move_to_end(key)
    while len(_REGISTERED_SHA) > _SHA_CACHE_MAX:
        _REGISTERED_SHA.popitem(last=False)


def clear_sha16_cache() -> None:
    """Clear the bounded in-process SHA-16 LRU cache and reset hit/miss stats."""
    _REGISTERED_SHA.clear()
    _SHA_STATS[0] = 0
    _SHA_STATS[1] = 0


def sha16_cache_info():
    """Return `(hits, misses, maxsize, currsize)` for the in-process SHA-16 LRU cache."""
    return _CacheInfo(_SHA_STATS[0], _SHA_STATS[1], _SHA_CACHE_MAX, len(_REGISTERED_SHA))


class _ShaCacheCompat:
    """Backward-compatible facade for tests calling `_sha16_cached.cache_clear()/cache_info()`."""

    @staticmethod
    def cache_clear() -> None:
        clear_sha16_cache()

    @staticmethod
    def cache_info():
        return sha16_cache_info()


_sha16_cached = _ShaCacheCompat()


def _persist_sha16(key: tuple[str, int, int], digest_hex16: str) -> None:
    idx_dir = default_sha_index_dir()
    if idx_dir is not None:
        try:
            record_sha_index(idx_dir, key, digest_hex16)
        except OSError:
            pass


def lookup_cached_sha16(path: str | Path) -> str | None:
    """Return cached SHA-16 from memory or `_sha_index.json` without reading the file."""
    try:
        key = _stat_key(path)
    except OSError:
        return None
    hit = _REGISTERED_SHA.get(key)
    if hit is not None:
        _REGISTERED_SHA.move_to_end(key)
        return hit
    idx_dir = default_sha_index_dir()
    if idx_dir is not None:
        disk_hit = lookup_sha_index(read_sha_index(idx_dir), key)
        if disk_hit is not None:
            _mem_put(key, disk_hit)
            return disk_hit
    return None


def has_cached_sha16(path: str | Path) -> bool:
    """Return True when *path*'s SHA-16 is already cached in memory or `_sha_index.json`."""
    return lookup_cached_sha16(path) is not None


def register_sha16(path: str | Path, digest_hex16: str) -> None:
    """Record a verified 16-hex-char SHA-256 digest computed during streaming I/O."""
    try:
        key = _stat_key(path)
    except OSError:
        return
    # Never overwrite an already-verified cached digest for the exact same (path, size, mtime_ns).
    if lookup_cached_sha16(path) is not None:
        return
    _mem_put(key, digest_hex16)
    _persist_sha16(key, digest_hex16)


def file_sha16(path: str | Path) -> str:
    """Content identity of a file (first 16 hex chars of SHA-256), cached by stat.

    Checks the in-process LRU cache first, then the shared `_sha_index.json`
    disk index, and finally hashes in 4 MiB chunks with `POSIX_FADV_DONTNEED` so a
    24 GB checkpoint never pollutes Linux page cache.
    """
    key = _stat_key(path)
    hit = _REGISTERED_SHA.get(key)
    if hit is not None:
        _REGISTERED_SHA.move_to_end(key)
        _SHA_STATS[0] += 1
        return hit
    _SHA_STATS[1] += 1
    idx_dir = default_sha_index_dir()
    if idx_dir is not None:
        disk_hit = lookup_sha_index(read_sha_index(idx_dir), key)
        if disk_hit is not None:
            _mem_put(key, disk_hit)
            return disk_hit
    digest = compute_file_sha16(key[0])
    _mem_put(key, digest)
    _persist_sha16(key, digest)
    return digest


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


def build_config_yaml(cfg, *, calibration: dict | None = None) -> str:
    """Serialize a fully-resolved, portable YAML config with all defaults expanded.

    Writing every default explicitly (including per-format rule options and
    calibration sub-blocks) lets a checkpoint be reproduced even if built-in
    defaults change in future versions. Machine-specific paths are stripped to
    portable file names and `global.hessian_dir` is omitted (`null`).
    """
    import yaml

    from .catalog import FORMAT_OPTION_SPECS
    from .config import DTYPES, SPECIAL_POLICIES, calibration_settings, normalize_actorder

    cal = dict(calibration_settings(cfg))
    if calibration:
        cal.update(calibration)

    clip_raw = dict(cal.get("clip") or {})
    clip_out = (
        {
            "path": Path(str(clip_raw["path"])).name,
            **({"type": clip_raw["type"]} if clip_raw.get("type") else {}),
        }
        if clip_raw.get("path")
        else None
    )
    vae_raw = dict(cal.get("vae") or {})
    vae_out = {"path": Path(str(vae_raw["path"])).name} if vae_raw.get("path") else None
    prompts_raw = cal.get("prompts")
    prompts_out = Path(str(prompts_raw)).name if prompts_raw else "default-64.txt"

    downcast = next((k for k, v in DTYPES.items() if v is cfg.downcast_fp32), None)
    rules_out: list[dict] = []
    for r in cfg.rules:
        entry: dict = {"match": list(r.match), "policy": r.policy}
        if r.regex:
            entry["regex"] = True
        if r.policy not in SPECIAL_POLICIES:
            entry["scale"] = r.scale or cfg.scale
            entry["algorithm"] = r.algorithm or cfg.algorithm
            opts = {
                str(spec["key"]): spec["default"]
                for spec in FORMAT_OPTION_SPECS.get(r.policy, ())
            }
            if r.options:
                opts.update(r.options)
            if opts:
                entry["options"] = opts
        rules_out.append(entry)

    per_block_val = cal.get("per_block")

    doc: dict = {
        "container": cfg.container,
        "default": cfg.default,
        "scope": list(cfg.scope),
        "regex": bool(cfg.regex),
        "scale": cfg.scale,
        "algorithm": cfg.algorithm,
        **({"downcast_fp32": downcast} if downcast is not None else {}),
        **({"replace_names": dict(cfg.replace_names)} if cfg.replace_names else {}),
        "rules": rules_out,
        "calibration": {
            "mode": cal.get("mode"),
            "prompts": prompts_out,
            "max_prompts": cal.get("max_prompts"),
            "steps": cal.get("steps"),
            "resolution": cal.get("resolution"),
            "aspect_ratios": list(cal.get("aspect_ratios") or ["1:1"]),
            "cfg": cal.get("cfg"),
            "sampler": cal.get("sampler"),
            "scheduler": cal.get("scheduler"),
            "negative": cal.get("negative"),
            "seed": cal.get("seed"),
            "clip": clip_out,
            "vae": vae_out,
            "max_ram_gb": cal.get("max_ram_gb"),
            "compute_dtype": cal.get("compute_dtype"),
            "global": {
                "hessian_dir": None,
                "hessian_dtype": cal.get("hessian_dtype"),
                "hessian_block": cal.get("hessian_block"),
                "groups": cal.get("groups"),
            },
            "sequential": {
                "per_block": per_block_val,
            },
            "ptq": {
                "damp": cal.get("damp"),
                "hessian_shrinkage": cal.get("hessian_shrinkage"),
                "actorder": normalize_actorder(cal.get("actorder", False)),
                "block": cal.get("block"),
                "carry": cal.get("carry"),
                "refit_channel": cal.get("refit_channel"),
                "rtn_frozen": cal.get("rtn_frozen"),
            },
            "gptaq": {
                "alpha": cal.get("alpha"),
                "trust": cal.get("trust"),
            },
            "awq": dict(cal.get("awq") or {}),
        },
    }
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)


def build(cfg, src: str | Path | None = None, extra: dict | None = None,
          calibration: dict | None = None) -> dict:
    """Metadata for a freshly quantized checkpoint.

    `calibration` overrides the config's calibration block in the record: a
    resolved runtime value (per_block: null -> the prompt count actually used)
    is what a rerun needs, not the "auto" that was written.
    """
    from .config import calibration_settings, normalize_actorder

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
                    "actorder": normalize_actorder(cal.get("actorder", False)),
                    "attention": attention(),
                    "rules": [
                        {
                            "match": list(r.match),
                            "policy": r.policy,
                            **({"regex": True} if r.regex else {}),
                            **({"scale": r.scale} if r.scale is not None else {}),
                            **({"algorithm": r.algorithm} if r.algorithm is not None else {}),
                            **({"options": r.options} if r.options else {}),
                        }
                        for r in cfg.rules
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
                    **(
                        {"aspect_ratios": cal.get("aspect_ratios")}
                        if cal.get("aspect_ratios") not in (None, ["1:1"])
                        else {}
                    ),
                    "cfg": cal.get("cfg"),
                    "seed": cal.get("seed"),
                    "sampler": cal.get("sampler"),
                    "scheduler": cal.get("scheduler"),
                    "negative": cal.get("negative"),
                    "mode": cal.get("mode"),
                    "groups": cal.get("groups"),
                    "per_block": (
                        cal.get("per_block")
                        if (
                            cal.get("mode") == "sequential"
                            or (calibration and "per_block" in calibration)
                        )
                        else None
                    ),
                    "damp": cal.get("damp"),
                    **(
                        {"hessian_shrinkage": cal.get("hessian_shrinkage")}
                        if (
                            cal.get("hessian_shrinkage") == "auto"
                            or float(cal.get("hessian_shrinkage") or 0.0) > 0.0
                        )
                        else {}
                    ),
                    "block": cal.get("block"),
                    "carry": cal.get("carry"),
                    "refit_channel": cal.get("refit_channel"),
                    "trust": cal.get("trust"),
                    "hessian_dtype": cal.get("hessian_dtype"),
                    **(
                        {"hessian_block": cal.get("hessian_block")}
                        if cal.get("hessian_block") is not None
                        else {}
                    ),
                    "compute_dtype": cal.get("compute_dtype"),
                    "alpha": cal.get("alpha"),
                    **({"awq": cal.get("awq")} if cal.get("awq") else {}),
                },
                **({"extra": extra} if extra else {}),
            },
            separators=(",", ":"),
            sort_keys=True,
        ),
        "ditquant_config": build_config_yaml(cfg, calibration=calibration),
    }
    return record
