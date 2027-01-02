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


def _active_features(cfg, cal: dict) -> dict[str, bool]:
    """Identify which calibration/algorithm subsystems actually participated in this build."""
    from .config import SPECIAL_POLICIES

    active_rules = [r for r in cfg.rules if r.policy not in SPECIAL_POLICIES]
    algos = {(r.algorithm or cfg.algorithm) for r in active_rules} or {cfg.algorithm}
    uses_ptq = any(a != "rtn" for a in algos)
    uses_gptq_block = any(a in ("gptq", "gptaq") for a in algos)
    uses_gptaq = "gptaq" in algos
    uses_awq = any(
        r.policy == "nvfp4" and bool((r.options or {}).get("awq")) for r in active_rules
    )
    uses_input_scale = any(
        bool((r.options or {}).get("input_scale")) for r in active_rules
    )
    needs_cal = uses_ptq or uses_awq or uses_input_scale
    mode = str(cal.get("mode") or "global")
    hb = cal.get("hessian_block")
    uses_global = uses_ptq and mode == "global"
    uses_sequential = uses_ptq and mode == "sequential"
    uses_shrinkage = uses_ptq and not (uses_global and hb == "diag")
    try:
        cfg_val = float(cal.get("cfg") if cal.get("cfg") is not None else 5.0)
    except (TypeError, ValueError):
        cfg_val = 5.0
    return {
        "uses_ptq": uses_ptq,
        "uses_gptq_block": uses_gptq_block,
        "uses_gptaq": uses_gptaq,
        "uses_awq": uses_awq,
        "uses_input_scale": uses_input_scale,
        "needs_cal": needs_cal,
        "uses_global": uses_global,
        "uses_sequential": uses_sequential,
        "uses_shrinkage": uses_shrinkage,
        "uses_negative": cfg_val > 1.0,
    }


def build_config_yaml(cfg, *, calibration: dict | None = None) -> str:
    """Serialize a portable YAML config expanding only the active defaults used in this run.

    Writing every active default explicitly (including per-format rule options and
    active calibration sub-blocks) lets a checkpoint be reproduced even if built-in
    defaults change in future versions, while omitting inactive blocks (e.g.
    `sequential` on `global`, `gptaq` on `ldlq`, `awq` when no rule enables AWQ,
    `calibration` on pure data-free `rtn`). Machine-specific paths are stripped to
    portable file names and `global.hessian_dir` is omitted (`null`).
    """
    import yaml

    from .catalog import FORMAT_OPTION_SPECS
    from .config import DTYPES, SPECIAL_POLICIES, calibration_settings, normalize_actorder

    cal = dict(calibration_settings(cfg))
    if calibration:
        cal.update(calibration)
    feat = _active_features(cfg, cal)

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
    }

    if feat["needs_cal"]:
        cal_out: dict = {}
        if feat["uses_ptq"]:
            cal_out["mode"] = cal.get("mode")
        cal_out["prompts"] = prompts_out
        if cal.get("max_prompts") is not None:
            cal_out["max_prompts"] = cal.get("max_prompts")
        cal_out["steps"] = cal.get("steps")
        cal_out["resolution"] = cal.get("resolution")
        cal_out["aspect_ratios"] = list(cal.get("aspect_ratios") or ["1:1"])
        if cal.get("resolution_multiple") not in (None, 64):
            cal_out["resolution_multiple"] = int(cal["resolution_multiple"])
        if cal.get("frames") is not None:
            cal_out["frames"] = int(cal["frames"])
        cal_out["cfg"] = cal.get("cfg")
        cal_out["sampler"] = cal.get("sampler")
        cal_out["scheduler"] = cal.get("scheduler")
        if feat["uses_negative"] and cal.get("negative") is not None:
            cal_out["negative"] = cal.get("negative")
        cal_out["seed"] = cal.get("seed")
        if clip_out is not None:
            cal_out["clip"] = clip_out
        if vae_out is not None:
            cal_out["vae"] = vae_out
        if feat["uses_ptq"] or feat["uses_awq"]:
            cal_out["max_ram_gb"] = cal.get("max_ram_gb")
        if feat["uses_ptq"]:
            cal_out["compute_dtype"] = cal.get("compute_dtype")
        if feat["uses_global"]:
            glob_out: dict = {
                "hessian_dir": None,
                "hessian_dtype": cal.get("hessian_dtype"),
                "hessian_block": cal.get("hessian_block"),
            }
            if cal.get("groups") is not None:
                glob_out["groups"] = cal.get("groups")
            cal_out["global"] = glob_out
        if feat["uses_sequential"]:
            cal_out["sequential"] = {"per_block": cal.get("per_block")}
        if feat["uses_ptq"]:
            ptq_out: dict = {
                "damp": cal.get("damp"),
                "actorder": normalize_actorder(cal.get("actorder", False)),
                "refit_channel": cal.get("refit_channel"),
            }
            if feat["uses_shrinkage"]:
                ptq_out["hessian_shrinkage"] = cal.get("hessian_shrinkage")
            if feat["uses_gptq_block"]:
                ptq_out["block"] = cal.get("block")
                ptq_out["carry"] = cal.get("carry")
            if cal.get("rtn_frozen"):
                ptq_out["rtn_frozen"] = True
            if cal.get("channel_balance"):
                ptq_out["channel_balance"] = dict(cal["channel_balance"])
            cal_out["ptq"] = ptq_out
        if feat["uses_gptaq"]:
            cal_out["gptaq"] = {
                "alpha": cal.get("alpha"),
                "trust": cal.get("trust"),
            }
        if feat["uses_awq"]:
            cal_out["awq"] = dict(cal.get("awq") or {})
        doc["calibration"] = cal_out
    elif clip_out is not None or vae_out is not None:
        # Pure RTN with explicit CLIP/VAE kept only so Compare tools can inherit them.
        cal_min: dict = {}
        if clip_out is not None:
            cal_min["clip"] = clip_out
        if vae_out is not None:
            cal_min["vae"] = vae_out
        doc["calibration"] = cal_min

    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)


def build(cfg, src: str | Path | None = None, extra: dict | None = None,
          calibration: dict | None = None) -> dict:
    """Metadata for a freshly quantized checkpoint.

    `calibration` overrides the config's calibration block in the record: a
    resolved runtime value (per_block: null -> the prompt count actually used)
    is what a rerun needs, not the "auto" that was written. Inactive calibration
    and algorithm fields are omitted so metadata reflects only what ran.
    """
    from .config import calibration_settings, normalize_actorder

    cal = dict(calibration_settings(cfg))
    if calibration:
        cal.update(calibration)
    feat = _active_features(cfg, cal)
    clip = dict(cal.get("clip") or {})
    vae_path = (cal.get("vae") or {}).get("path")

    settings_out: dict = {
        "scale": cfg.scale,
        "algorithm": cfg.algorithm,
        **({"actorder": normalize_actorder(cal.get("actorder", False))} if feat["uses_ptq"] else {}),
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
    }

    cal_rec: dict = {}
    if feat["needs_cal"]:
        cal_rec = {
            "prompts": _file(cal.get("prompts")),
            **({"max_prompts": cal.get("max_prompts")} if cal.get("max_prompts") is not None else {}),
            **({"clip": _file(clip.get("path"))} if clip.get("path") else {}),
            **({"clip_type": clip.get("type")} if clip.get("path") and clip.get("type") else {}),
            **({"vae": _file(vae_path)} if vae_path else {}),
            "steps": cal.get("steps"),
            "resolution": cal.get("resolution"),
            **(
                {"aspect_ratios": cal.get("aspect_ratios")}
                if cal.get("aspect_ratios") not in (None, ["1:1"])
                else {}
            ),
            **(
                {"resolution_multiple": int(cal["resolution_multiple"])}
                if cal.get("resolution_multiple") not in (None, 64)
                else {}
            ),
            **({"frames": int(cal["frames"])} if cal.get("frames") is not None else {}),
            "cfg": cal.get("cfg"),
            "seed": cal.get("seed"),
            "sampler": cal.get("sampler"),
            "scheduler": cal.get("scheduler"),
            **({"negative": cal.get("negative")} if feat["uses_negative"] and cal.get("negative") is not None else {}),
        }
        if feat["uses_ptq"]:
            cal_rec["mode"] = cal.get("mode")
            cal_rec["compute_dtype"] = cal.get("compute_dtype")
            cal_rec["damp"] = cal.get("damp")
            cal_rec["refit_channel"] = cal.get("refit_channel")
            if feat["uses_shrinkage"] and (
                cal.get("hessian_shrinkage") == "auto"
                or float(cal.get("hessian_shrinkage") or 0.0) > 0.0
            ):
                cal_rec["hessian_shrinkage"] = cal.get("hessian_shrinkage")
            if feat["uses_global"]:
                cal_rec["hessian_dtype"] = cal.get("hessian_dtype")
                if cal.get("hessian_block") is not None:
                    cal_rec["hessian_block"] = cal.get("hessian_block")
                if cal.get("groups") is not None:
                    cal_rec["groups"] = cal.get("groups")
            if feat["uses_sequential"] or (calibration and "per_block" in calibration):
                cal_rec["per_block"] = cal.get("per_block")
            if feat["uses_gptq_block"]:
                cal_rec["block"] = cal.get("block")
                cal_rec["carry"] = cal.get("carry")
            if feat["uses_gptaq"]:
                cal_rec["alpha"] = cal.get("alpha")
                cal_rec["trust"] = cal.get("trust")
        if feat["uses_awq"] and cal.get("awq"):
            cal_rec["awq"] = cal.get("awq")
    elif clip.get("path") or vae_path:
        if clip.get("path"):
            cal_rec["clip"] = _file(clip.get("path"))
            if clip.get("type"):
                cal_rec["clip_type"] = clip.get("type")
        if vae_path:
            cal_rec["vae"] = _file(vae_path)

    payload: dict = {
        "version": __version__,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": _file(src),
        "settings": settings_out,
        **({"calibration": cal_rec} if cal_rec else {}),
        **({"extra": extra} if extra else {}),
    }

    record = {
        "format": "pt",
        "ditquant": json.dumps(payload, separators=(",", ":"), sort_keys=True),
        "ditquant_config": build_config_yaml(cfg, calibration=calibration),
    }
    return record
