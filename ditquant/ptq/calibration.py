"""Phase 0: collect H = X^T X with ComfyUI's own model loader, then free VRAM.

This lives outside `ptq/__init__.py` on purpose: the package __init__ runs
before any submodule, so anything it imports comes back to `config` while
`config` is still being built. Keeping the driver in a submodule leaves
`ptq.algo` importable from `config` without a cycle.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

from .. import __version__, paths, provenance
from ..config import Config, ConfigError, calibration_settings, normalize_hessian_dtype
from ..policy import Plan
from ..safetensors_meta import (
    BASE_RULES_VERSION,
    DEFAULT_ASPECT_RATIO,
    DEFAULT_RESOLUTION_MULTIPLE,
    arch_hash16,
    bucket_counts,
    bucket_for_prompt,
    canonical_resolution_key,
    cover_prompt_bundles,
    format_resolution_display,
    hessian_exact_key,
    hessian_settings_key,
    hessian_settings_key_from_manifest,
    hessian_settings_parts_from_dict,
    normalize_frames,
    resolution_buckets,
    shapes_signature16,
)
from ..selection import quantizable, rejected
from ..source import Source
from . import cumulative, inputs
from .comfy_env import ComfyEnv, release_host_memory
from .dedup import estimate_hessian_gpu_bytes, sibling_units
from .hessian import (
    MANIFEST_KEY,
    PackedTriangle,
    file_sha16,
    fold_bundle_into,
    load_bundle,
    read_manifest,
    save_bundle,
    stream_merge_bundles,
    write_tril_fp32,
)
from .hooks import AWQCollector, HessianCollector, InputAmaxCollector, gpu_budget, model_reserve
from .kernels import triton_available


def _estimate_bytes(
    shapes: dict[str, tuple[int, ...]],
    dtype: str = "fp16",
    *,
    hessian_block: int | str | None = None,
) -> int:
    """Packed lower triangle bytes (~2*K^2 fp32 / ~K^2 corr16, or 8x-32x less with hessian_block, or 4*K with 'diag')."""
    if hessian_block == "diag":
        from .block_diag import diag_bytes

        return sum(diag_bytes(shape[-1]) for shape in shapes.values())
    if isinstance(hessian_block, int) and hessian_block > 0:
        from .block_diag import block_tril_len

        bpe = 4 if dtype == "fp32" else 2
        return sum(block_tril_len(shape[-1], hessian_block) * bpe for shape in shapes.values())
    elem = 2 if dtype == "fp32" else 1
    return sum(shape[-1] * shape[-1] for shape in shapes.values()) * elem


def _estimate_gpu_bytes(
    shapes: dict[str, tuple[int, ...]],
    *,
    dedup: bool = True,
    hessian_block: int | str | None = None,
) -> int:
    """GPU FP32 accumulator bytes: packed lower-triangle tiles with Triton, else dense."""
    return estimate_hessian_gpu_bytes(
        shapes,
        packed=triton_available("cuda"),
        dedup=dedup,
        hessian_block=hessian_block,
    )


def _available_bytes() -> int:
    """Available host RAM in bytes, or 0 when the platform cannot say.

    Delegates to `memory.probe_hardware()`, which reads /proc/meminfo first
    (page cache counted as available), then Windows GlobalMemoryStatusEx, then
    POSIX sysconf. 0 means "unknown": `_passes` then does not split for the
    host.
    """
    from .. import memory

    return int(memory.host_ram_available() or 0)


def _split(shapes: dict[str, tuple[int, ...]], n: int) -> list[dict[str, tuple[int, ...]]]:
    """Balance layers across `n` passes by unique `K^2`, keeping shared-input siblings together."""
    if not shapes or n <= 1:
        return [dict(shapes)] if shapes else []
    target_n = min(n, len(shapes))
    units = sibling_units(shapes)
    # If caller explicitly asked for more passes than sibling units exist, split
    # the largest multi-layer units so `-g N` still produces `target_n` passes.
    while len(units) < target_n:
        multi_idx = max(
            (i for i, u in enumerate(units) if len(u) > 1),
            key=lambda i: (len(units[i]), shapes[units[i][0]][-1]),
            default=None,
        )
        if multi_idx is None:
            break
        u = units.pop(multi_idx)
        mid = len(u) // 2
        units.append(u[:mid])
        units.append(u[mid:])

    groups: list[dict[str, tuple[int, ...]]] = [dict() for _ in range(target_n)]
    weight = [0] * target_n
    for unit in sorted(units, key=lambda u: (-shapes[u[0]][-1], -len(u), u[0])):
        i = weight.index(min(weight))
        for name in unit:
            groups[i][name] = shapes[name]
        # Each sibling unit shares one accumulator on GPU, so weight it once.
        weight[i] += shapes[unit[0]][-1] ** 2
    return [g for g in groups if g]


def _passes(
    shapes,
    src,
    requested,
    log,
    reserve: int = 0,
    *,
    dtype: str = "fp32",
    hessian_block: int | str | None = None,
    streaming: bool = False,
    model_loaded: bool = False,
    dynamic: bool | None = None,
) -> list[dict[str, tuple[int, ...]]]:
    """One pass when the Hessians fit, otherwise as many as needed.

    A pass's fp32 accumulators have to fit the GPU budget (`hooks.gpu_budget`:
    most of free VRAM with DynamicVRAM, half of it minus `reserve` without)
    and, when not streaming straight to disk, the host has to hold the bundle
    at `finish()`. Splitting costs one extra sampling run per pass and changes
    nothing else.
    """
    budget = gpu_budget(reserve) if dynamic is None else gpu_budget(reserve, dynamic=dynamic)
    if requested is not None and requested >= 1:
        if requested == 1:
            gpu_need = _estimate_gpu_bytes(shapes, hessian_block=hessian_block)
            if budget is not None and gpu_need > budget:
                log(
                    f"warning: calibration forced to 1 pass by groups=1 "
                    f"({gpu_need / 2**30:.1f} GiB of fp32 accumulators > "
                    f"{budget / 2**30:.1f} GiB GPU budget; OOM risk)"
                )
            return [shapes]
        groups = _split(shapes, requested)
        log(f"calibration: {len(groups)} passes over {len(shapes)} layers (requested)")
        return groups
    need = _estimate_bytes(shapes, dtype=dtype, hessian_block=hessian_block)
    gpu_need = _estimate_gpu_bytes(shapes, hessian_block=hessian_block)
    n_gpu = math.ceil(gpu_need / budget) if budget else 1
    if streaming:
        # `StreamingSafetensorsWriter` flushes each layer directly to disk one
        # layer at a time, so host RAM never buffers the whole bundle.
        n_host = 1
    else:
        avail = _available_bytes()
        if avail:
            # Subtract checkpoint bytes only when the model is not yet loaded
            # AND will sit in host RAM (non-dynamic, `reserve > 0`). Under
            # DynamicVRAM (`reserve == 0`), weights are file-backed mmaps.
            model_ram = Path(src).stat().st_size if (not model_loaded and reserve > 0) else 0
            avail = avail - model_ram - (2 << 30)
            n_host = math.ceil(need / max(avail * 0.8, 512 << 20))
        else:
            n_host = 1  # unknown host RAM: do not split for it
    n = max(n_gpu, n_host)
    if n <= 1:
        return [shapes]
    groups = _split(shapes, n)
    log(
        f"calibration: {len(groups)} passes "
        f"({gpu_need / 2**30:.1f} GiB of fp32 accumulators, "
        f"{(budget or 0) / 2**30:.1f} GiB GPU budget)"
    )
    return groups


def _targets(cfg: Config, src: str) -> dict[str, tuple[int, ...]]:
    plan = Plan(cfg)
    out: dict[str, tuple[int, ...]] = {}
    with Source(src) as s:
        for key in s.weights():
            if not key.endswith(".weight"):
                continue
            layer = key[: -len(".weight")]
            qtype, ctx, named = plan.resolve(layer)
            if qtype is None or ctx is None or ctx.algorithm == "rtn":
                continue
            shape = tuple(s.shape(key))
            if quantizable(qtype, ctx, layer, shape, named) is None:
                out[layer] = shape
    return out


def _base_targets(src: str) -> dict[str, tuple[int, ...]]:
    """The layers any config may ask for without naming a denied one.

    A function of the checkpoint alone: 2-D weights inside an indexed block,
    N >= MIN_OUT, not denylisted (`selection.rejected`).  A base bundle holds
    this set, so every config's default selection is a subset of it and one
    bundle serves them all.  A layer a config names past those defaults (say
    `adaln_modulation`) goes in an overlay of its own (`overlay_identity`).
    """
    out: dict[str, tuple[int, ...]] = {}
    with Source(src) as s:
        for key in s.weights():
            if not key.endswith(".weight"):
                continue
            layer = key[: -len(".weight")]
            shape = tuple(s.shape(key))
            if rejected(layer, shape) is None:
                out[layer] = shape
    return out


def _signature(shapes: dict[str, tuple[int, ...]]) -> str:
    return shapes_signature16(shapes)


def _arch(shapes: dict[str, tuple[int, ...]]) -> str:
    return arch_hash16(shapes, rules_version=BASE_RULES_VERSION)


def split_targets(
    cfg: Config, src: str
) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]:
    """(base targets, extras) for this config.

    Base targets are the layers the config quantizes with a calibrated
    algorithm that the base set holds; extras are the ones past it (overlay).
    Both empty means this config has nothing to calibrate, whatever the root
    algorithm says.
    """
    base = _base_targets(src)
    targets = _targets(cfg, src)
    return (
        {k: v for k, v in targets.items() if k in base},
        {k: v for k, v in targets.items() if k not in base},
    )


def _clip_identity(cfg: Config, comfyui) -> dict | None:
    cal = calibration_settings(cfg)
    clip = cal.get("clip") or {}
    path = clip.get("path")
    if not path:
        return None
    try:
        path = paths.resolve_model(path, comfyui, "clip", cal.get("folders"))
    except FileNotFoundError:
        pass
    record = dict(provenance._file(path) or {})
    record["type"] = clip.get("type", "stable_diffusion")
    return record


def _differs(a: dict, b: dict) -> bool:
    if a.get("name") != b.get("name"):
        return True
    for key in ("bytes", "sha256_16", "type"):
        if a.get(key) is not None and b.get(key) is not None and a[key] != b[key]:
            return True
    return False


def _settings_parts(identity: dict) -> list[str]:
    """Everything in the bundle key except the prompts."""
    return hessian_settings_parts_from_dict(identity)


def _key(parts: list[str], prompts_hash: str) -> str:
    return hessian_exact_key(parts, prompts_hash)


def _identity(cfg: Config, src: str, comfyui, shapes: dict[str, tuple[int, ...]]) -> dict:
    cal = calibration_settings(cfg)
    clip = _clip_identity(cfg, comfyui)
    prompts = inputs.calibration_prompts(cal)
    prompts_hash = cumulative.prompts_hash(prompts)
    source = {
        "name": Path(src).name,
        "bytes": Path(src).stat().st_size,
        "sha256_16": file_sha16(src),
    }
    from ..safetensors_meta import prompt_hashes_for_buckets

    arch = _arch(_base_targets(src))
    sampling = inputs.sampling(cal)
    buckets = resolution_buckets(
        sampling["resolution"],
        sampling.get("aspect_ratios"),
        multiple=sampling.get("resolution_multiple"),
    )
    compute_dtype = str(cal.get("compute_dtype", "auto"))
    hessian_block = cal.get("hessian_block")
    parts = _settings_parts({
        "source": source,
        "arch": arch,
        "clip": clip,
        "compute_dtype": compute_dtype,
        "hessian_block": hessian_block,
        **sampling,
    })
    act_parts = (
        parts
        if hessian_block is None
        else _settings_parts({
            "source": source,
            "arch": arch,
            "clip": clip,
            "compute_dtype": compute_dtype,
            "hessian_block": None,
            **sampling,
        })
    )
    return {
        "key": _key(parts, prompts_hash),
        "activation_key": _key(act_parts, prompts_hash),
        "settings_key": hessian_settings_key(parts),
        "source": source,
        "clip": clip,
        "compute_dtype": compute_dtype,
        "hessian_block": hessian_block,
        **sampling,
        "prompts": prompts_hash,
        "prompt_hashes": prompt_hashes_for_buckets(prompts, buckets),
        "arch": arch,
        "shapes": shapes,
    }


def bundle_identity(cfg: Config, src: str, comfyui=None) -> dict:
    """What this run's base Hessians would describe, and the key that names them.

    The key covers exactly the inputs that change the matrices: the
    checkpoint's bytes, the base layer set and shapes (`arch`, which also
    moves when the default rules in `selection` change), the text encoder
    (file and type), the sampling settings (`steps`, `resolution`, `cfg`,
    `seed`, `sampler`, `scheduler` and the `negative` prompt), and the
    prompts. `damp`, `max_ram_gb`
    and `groups` are not in it -- they change how the numbers are used or how
    memory is spent, not the numbers -- so tuning them reuses the bundle
    instead of re-measuring.  The rules, the policy and the algorithm are not
    in it either: the base set is a function of the checkpoint and the code,
    and layers a config names past it go in an overlay (`overlay_identity`).
    """
    base_shapes, _ = split_targets(cfg, src)
    return _identity(cfg, src, comfyui, base_shapes)


def overlay_identity(cfg: Config, src: str, comfyui=None, identity: dict | None = None) -> dict | None:
    """The extras a config names past the base set, or None when it names none.

    Pass `identity` (the base bundle's) to reuse its hashes instead of reading
    the checkpoint again.
    """
    _, extras = split_targets(cfg, src)
    if not extras:
        return None
    ident = dict(identity) if identity is not None else _identity(cfg, src, comfyui, extras)
    ident["shapes"] = extras
    ident["extras"] = _signature(extras)
    return ident


def _exact_path(hessian_dir: str | Path, identity: dict, key: str) -> Path:
    name = f"{identity['source']['sha256_16']}-{key}"
    if identity.get("extras"):
        name += f"-x{identity['extras']}"
    return Path(hessian_dir) / f"{name}.safetensors"


def bundle_path(hessian_dir: str | Path, identity: dict) -> Path:
    """<dir>/<model>-<key>.safetensors; an extras overlay adds `-x<hash>`."""
    return _exact_path(hessian_dir, identity, identity["key"])


def verify_bundle(meta: dict, identity: dict, quiet: bool = False) -> None:
    """Check a bundle against the run before a single matrix is used.

    A Hessian describes one model's activations and nothing else. The wrong one
    produces finite numbers, a successful build and a worse checkpoint, so
    nothing about it looks like an error. The key in the file name already
    proves identity when the cache found it; this is what catches a file that
    was renamed, truncated or hand-edited.
    """
    if not meta:
        return

    wrong: list[str] = []
    odd: list[str] = []

    covered = cumulative.covered(meta)

    stored_source = (meta.get("source") or {}).get("sha256_16")
    want_source = identity["source"]["sha256_16"]
    if stored_source and stored_source != want_source:
        wrong.append("the bundle describes a different checkpoint")
    elif not stored_source:
        odd.append("the bundle records no source hash")

    if meta.get("arch") not in (None, identity.get("arch")):
        wrong.append("the model's layer set or a layer's shape differs")
    elif not meta.get("arch"):
        odd.append("the bundle records no architecture hash")

    have_hb = meta.get("hessian_block")
    want_hb = identity.get("hessian_block")
    if have_hb != want_hb:
        wrong.append(f"hessian_block mismatch (bundle={have_hb!r}, run={want_hb!r})")

    if identity.get("extras"):
        # A cumulative overlay names the prompt-free base settings it belongs
        # to; an ordinary one names the exact base bundle it was measured for.
        want_base = identity["settings_key"] if covered is not None else identity["key"]
        if meta.get("extras") != identity["extras"]:
            wrong.append("the extra-layer set differs")
        elif meta.get("base_key") != want_base:
            wrong.append("the overlay was measured for another base bundle")

    if covered is not None:
        want_hashes = identity.get("prompt_hashes")
        if want_hashes is not None and cumulative.missing_indices(covered, want_hashes) is None:
            wrong.append("the bundle covers prompts this run does not ask for")

    stored_layers = meta.get("layers")
    if stored_layers is not None:
        known = (
            set(stored_layers)
            | set(meta.get("nonlinear") or [])
            | set(meta.get("unseen") or [])
        )
        missing = sorted(set(identity["shapes"]) - known)
        if missing:
            wrong.append(
                f"{len(missing)} layer(s) this config quantizes have no Hessian "
                f"(e.g. {missing[0]})"
            )

    have_clip, want_clip = meta.get("clip"), identity.get("clip")
    if have_clip and want_clip and _differs(want_clip, have_clip):
        wrong.append(
            f"the bundle was measured with {have_clip.get('name')!r}, "
            f"the config names {want_clip.get('name')!r}"
        )

    for key in ("steps", "cfg", "seed", "sampler", "scheduler", "negative", "prompts"):
        if key == "prompts" and covered is not None:
            # A cumulative bundle's `prompts` hashes its prompt_hashes list;
            # the subset check above is what decides prompt coverage.
            continue
        have, want = meta.get(key), identity.get(key)
        if have is not None and want is not None and have != want:
            odd.append(f"measured with {key}={have}, this run uses {want}")
    if meta.get("resolution") is not None and identity.get("resolution") is not None:
        have_rk = canonical_resolution_key(
            meta.get("resolution"),
            meta.get("aspect_ratios"),
            multiple=meta.get("resolution_multiple"),
        )
        want_rk = canonical_resolution_key(
            identity.get("resolution"),
            identity.get("aspect_ratios"),
            multiple=identity.get("resolution_multiple"),
        )
        if have_rk != want_rk:
            odd.append(f"measured with resolution={have_rk}, this run uses {want_rk}")
    have_f = normalize_frames(meta.get("frames"))
    want_f = normalize_frames(identity.get("frames"))
    if have_f != want_f:
        odd.append(f"measured with frames={have_f or 'image'}, this run uses {want_f or 'image'}")
    cur_attn = provenance.attention()
    have_attn = meta.get("attention")
    if cur_attn and have_attn and have_attn != cur_attn:
        odd.append(f"measured with attention={have_attn}, this run uses {cur_attn}")

    if not quiet:
        for note in odd:
            print(f"note: {note}", file=sys.stderr, flush=True)
    if wrong:
        raise ConfigError(
            "this Hessian bundle does not match the run: "
            + "; ".join(wrong)
            + " -- delete it and calibrate again"
        )


def _bucket_grouped_order(
    buckets: list[tuple[int, int]],
    indices: list[int] | range,
) -> list[int]:
    """Return positions `0..len(indices)-1` grouped by `(w, h)` largest-area first.

    Preserves each prompt's exact `(w, h)` assignment and seed while avoiding
    per-prompt shape thrashing (SDPA / allocator block splitting) across
    multi-resolution and multi-aspect-ratio buckets. Largest-area buckets run
    first so peak activation allocations are reserved up front and reused.
    """
    n = len(indices)
    if len(buckets) <= 1 or n <= 1:
        return list(range(n))

    def _key(pos: int) -> tuple[int, int, int, int]:
        w, h = bucket_for_prompt(buckets, indices[pos])
        return (-w * h, -w, -h, pos)

    return sorted(range(n), key=_key)


def _merge_input_amax(maps: list[dict[str, float] | None]) -> dict[str, float] | None:
    """Elementwise max of per-layer `input_amax` dicts across merged prompt subsets.

    Returns None if any merged piece lacked `input_amax` (e.g. a legacy bundle),
    so the merged bundle never advertises a partial/underestimated amax.
    """
    if not maps or any(not isinstance(m, dict) or not m for m in maps):
        return None
    out: dict[str, float] = {}
    for m in maps:
        assert m is not None
        for k, v in m.items():
            fv = float(v)
            if k not in out or fv > out[k]:
                out[k] = fv
    return out


def _with_hessian_dtype(cfg: Config, out_dtype: str) -> Config:
    """Return a copy of `cfg` with `calibration.global.hessian_dtype = out_dtype`."""
    import dataclasses

    cal = dict(cfg.calibration or {})
    glob = dict(cal.get("global") or {})
    glob["hessian_dtype"] = normalize_hessian_dtype(out_dtype)
    cal["global"] = glob
    return dataclasses.replace(cfg, calibration=cal)


def _activation_key(identity: dict) -> str:
    """Prompt/sampling cache key independent of `hessian_block` (for AWQ & input_amax caches).

    Matches `identity['key']` when `hessian_block is None`, so existing full-Hessian
    AWQ caches stay valid while `full`, `B=256`, and `diag` runs all share one file.
    """
    if identity.get("activation_key"):
        return str(identity["activation_key"])
    if identity.get("hessian_block") is None:
        return str(identity["key"])
    if all(k in identity for k in ("source", "arch", "steps", "resolution", "prompts")):
        parts = _settings_parts({**identity, "hessian_block": None})
        return _key(parts, str(identity["prompts"]))
    return str(identity["key"])


def input_amax_cache_path(hessian_dir: str | Path, identity: dict) -> Path:
    """`<dir>/<model>-<act_key>-amax.json` lightweight cache for RTN `input_scale` runs."""
    return Path(hessian_dir) / f"{identity['source']['sha256_16']}-{_activation_key(identity)}-amax.json"


def _manifest_matches_amax_settings(meta: dict, identity: dict) -> bool:
    """Return True when a Hessian or `-amax.json` manifest matches this run's model & sampling."""
    if not meta:
        return False
    stored_src = (meta.get("source") or {}).get("sha256_16")
    if stored_src != identity["source"]["sha256_16"]:
        return False
    if meta.get("arch") != identity.get("arch"):
        return False
    have_clip, want_clip = meta.get("clip"), identity.get("clip")
    if bool(have_clip) != bool(want_clip):
        return False
    if have_clip and want_clip and _differs(want_clip, have_clip):
        return False
    for key in ("steps", "cfg", "seed", "sampler", "scheduler", "negative"):
        if meta.get(key) != identity.get(key):
            return False
    if (
        meta.get("resolution") is None
        or canonical_resolution_key(
            meta.get("resolution"),
            meta.get("aspect_ratios"),
            multiple=meta.get("resolution_multiple"),
        )
        != canonical_resolution_key(
            identity.get("resolution"),
            identity.get("aspect_ratios"),
            multiple=identity.get("resolution_multiple"),
        )
    ):
        return False
    if normalize_frames(meta.get("frames")) != normalize_frames(identity.get("frames")):
        return False
    return str(meta.get("compute_dtype") or "auto") == str(identity.get("compute_dtype") or "auto")


def lookup_cached_input_amax(
    cfg: Config,
    src: str,
    hessian_dir: str | Path,
    needed_layers: dict[str, tuple[int, ...]] | set[str],
    *,
    identity: dict | None = None,
) -> tuple[dict[str, float], set[str], list[str], dict]:
    """Read cached `input_amax` from matching Hessian bundle headers or `-amax.json` (<2 ms).

    Returns `(found_amax, known_unseen, source_names, identity)` without loading
    ComfyUI or reading any Hessian tensor data.
    """
    needed = set(needed_layers)
    if identity is None:
        try:
            comfyui = paths.comfyui_root()
        except FileNotFoundError:
            comfyui = None
        shapes_map = needed_layers if isinstance(needed_layers, dict) else {}
        identity = _identity(cfg, src, comfyui, _base_targets(src) or shapes_map)

    found: dict[str, float] = {}
    known_unseen: set[str] = set()
    sources: list[str] = []

    def _consume(meta: dict, label: str) -> None:
        raw_amax = meta.get("input_amax")
        added = False
        if isinstance(raw_amax, dict):
            for layer in needed:
                if layer not in found and layer in raw_amax:
                    val = float(raw_amax[layer])
                    if math.isfinite(val) and val >= 0.0:
                        found[layer] = val
                        added = True
        raw_unseen = meta.get("unseen")
        if isinstance(raw_unseen, list):
            for layer in raw_unseen:
                if layer in needed and layer not in found:
                    known_unseen.add(layer)
                    added = True
        if added:
            sources.append(label)

    # 1. Exact Hessian bundle header
    exact_p = bundle_path(hessian_dir, identity)
    if exact_p.is_file():
        meta = read_manifest(exact_p)
        if _manifest_matches_amax_settings(meta, identity) and meta.get("prompts") == identity["prompts"]:
            _consume(meta, exact_p.name)

    # 2. Cumulative Hessian bundle header (exact prompt-multiset match)
    if len(found) + len(known_unseen) < len(needed):
        cum_p = cumulative.cumulative_path(hessian_dir, identity)
        if cum_p.is_file():
            meta = read_manifest(cum_p)
            cov = cumulative.covered(meta)
            if (
                cov is not None
                and _manifest_matches_amax_settings(meta, identity)
                and cumulative.missing_indices(cov, identity["prompt_hashes"]) == []
            ):
                _consume(meta, cum_p.name)

    # 3. Lightweight `<sha>-<exact_key>-amax.json` sidecar written by previous RTN runs
    if len(found) + len(known_unseen) < len(needed):
        amax_p = input_amax_cache_path(hessian_dir, identity)
        if amax_p.is_file():
            try:
                meta = json.loads(amax_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                meta = {}
            if (
                isinstance(meta, dict)
                and meta.get("kind") == "input_amax"
                and _manifest_matches_amax_settings(meta, identity)
                and meta.get("prompts") == identity["prompts"]
            ):
                _consume(meta, amax_p.name)

    return found, known_unseen, sources, identity


def _save_input_amax_cache(
    path: Path,
    cfg: Config,
    identity: dict,
    n_prompts: int,
    amax: dict[str, float],
    unseen: list[str],
) -> None:
    cal = calibration_settings(cfg)
    sampling = inputs.sampling(cal)
    record = {
        "kind": "input_amax",
        "version": __version__,
        "mode": "global",
        "source": identity["source"],
        "arch": identity["arch"],
        "clip": identity["clip"],
        "prompts": identity["prompts"],
        "prompt_hashes": identity.get("prompt_hashes"),
        "n_prompts": n_prompts,
        "steps": sampling["steps"],
        "resolution": sampling["resolution"],
        **({"aspect_ratios": sampling["aspect_ratios"]} if sampling.get("aspect_ratios") != [DEFAULT_ASPECT_RATIO] else {}),
        **({"resolution_multiple": sampling["resolution_multiple"]} if sampling.get("resolution_multiple") not in (None, DEFAULT_RESOLUTION_MULTIPLE) else {}),
        **({"frames": sampling["frames"]} if sampling.get("frames") is not None else {}),
        "cfg": sampling["cfg"],
        "seed": sampling["seed"],
        "sampler": sampling["sampler"],
        "scheduler": sampling["scheduler"],
        "negative": sampling["negative"],
        "compute_dtype": str(cal.get("compute_dtype", "auto")),
        "input_amax": {k: float(v) for k, v in sorted(amax.items())},
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if unseen:
        record["unseen"] = sorted(set(unseen))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(json.dumps(record, separators=(",", ":"), sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def calibrate_input_amax(
    cfg: Config,
    src: str,
    shapes: dict[str, tuple[int, ...]],
    *,
    hessian_dir: str | Path | None = None,
    identity: dict | None = None,
    quiet: bool = False,
) -> tuple[dict[str, float], list[str]]:
    """Collect per-layer activation amax without allocating Hessian accumulators.

    Used for `rtn` runs with `rules[].options.input_scale` enabled and as a fast
    fallback when reusing a cached Hessian bundle that predates `input_amax`.
    When `hessian_dir` is provided, collects all base layers and persists a
    lightweight `<sha>-<exact_key>-amax.json` cache for instant reuse.
    """
    if not shapes:
        return {}, []
    cal = calibration_settings(cfg)
    try:
        comfyui = paths.comfyui_root()
    except FileNotFoundError as exc:
        raise ConfigError(str(exc)) from exc
    prompts = inputs.calibration_prompts(cal)
    sampling = inputs.sampling(cal)
    compute_dtype = str(cal.get("compute_dtype", "auto"))
    log = (lambda m: None) if quiet else (lambda m: print(m, flush=True))

    cache_path: Path | None = None
    if hessian_dir:
        if identity is None:
            identity = _identity(cfg, src, comfyui, _base_targets(src) or shapes)
        cache_path = input_amax_cache_path(hessian_dir, identity)

    collect_shapes = ({**_base_targets(src), **shapes} if cache_path is not None else dict(shapes))

    with ComfyEnv(comfyui, cal.get("folders")) as env:
        negative = None
        positives = None
        if cal.get("clip"):
            clip = env.load_clip(
                cal["clip"]["path"], cal["clip"].get("type", "stable_diffusion")
            )
            encoded_cache: dict[str, object] = {}
            negative = encoded_cache.setdefault(
                sampling["negative"], inputs.encode(clip, sampling["negative"])
            )
            positives = []
            for p in prompts:
                if p not in encoded_cache:
                    encoded_cache[p] = inputs.encode(clip, p)
                positives.append(encoded_cache[p])
            encoded_cache.clear()
            env.unload_clip(clip)
            clip = None

        model = env.load_diffusion_model(src, dtype=compute_dtype, quiet=quiet)
        from .hooks import linear_shapes

        lin_shapes, _ = linear_shapes(model, collect_shapes)
        if not lin_shapes:
            env.discard_model(model)
            del model
            env.unload()
            return {}, []

        collector = InputAmaxCollector(lin_shapes)
        collector.attach(model)
        from .progress import Bars

        buckets = resolution_buckets(
            sampling["resolution"],
            sampling.get("aspect_ratios"),
            multiple=sampling.get("resolution_multiple"),
        )
        bars = Bars(len(prompts), sampling["steps"], desc="input_scale")
        order = _bucket_grouped_order(buckets, range(len(prompts)))
        try:
            with torch.inference_mode():
                for n in order:
                    latent = inputs.empty_latent(
                        model, bucket_for_prompt(buckets, n), frames=sampling.get("frames")
                    )
                    positive = positives[n] if positives is not None else None
                    bars.begin()
                    inputs.sample(
                        model,
                        positive,
                        negative,
                        latent,
                        sampling["steps"],
                        seed=sampling["seed"],
                        cfg=sampling["cfg"],
                        sampler=sampling["sampler"],
                        scheduler=sampling["scheduler"],
                        callback=bars.callback,
                        disable_pbar=True,
                    )
                    bars.end()
                    bars.outer()
                    bars.reset_inner()
            all_amax = collector.finish(allow_unseen=True)
            all_unseen = list(collector.unseen_layers)
        finally:
            bars.close()
        positives = None
        negative = None
        env.discard_model(model)
        del model
        env.unload()

    if cache_path is not None and identity is not None:
        _save_input_amax_cache(cache_path, cfg, identity, len(prompts), all_amax, all_unseen)
        log(f"  input_scale: cached activation amax -> {cache_path.name} ({len(all_amax)} layer(s))")

    needed_set = set(shapes)
    amax = {k: v for k, v in all_amax.items() if k in needed_set}
    unseen = [u for u in all_unseen if u in needed_set]
    if unseen:
        log(f"  input_scale: {len(unseen)} layer(s) unseen during calibration (skipped)")
    return amax, unseen


def awq_cache_path(
    hessian_dir: str | Path, identity: dict, awq_cfg: dict
) -> Path:
    """`<dir>/<model>-<awq_key>-awq.safetensors` keyed by prompts + sampling + AWQ collector params.

    Excludes `hessian_block` so `full`, `B=256`, and `diag` share a single AWQ cache.
    """
    tps = int(awq_cfg.get("tokens_per_step", 32))
    mc = int(awq_cfg.get("max_calls", 16))
    awq_key = hashlib.sha256(f"{_activation_key(identity)}|awq|{tps}|{mc}".encode()).hexdigest()[:12]
    return Path(hessian_dir) / f"{identity['source']['sha256_16']}-{awq_key}-awq.safetensors"


def _awq_manifest(
    cfg: Config,
    identity: dict,
    n_prompts: int,
    unseen: list[str] | None = None,
) -> dict:
    cal = calibration_settings(cfg)
    sampling = inputs.sampling(cal)
    awq_cfg = cal["awq"]
    meta = {
        "kind": "awq",
        "version": __version__,
        "mode": "global",
        "source": identity["source"],
        "arch": identity["arch"],
        "clip": identity["clip"],
        "prompts": identity["prompts"],
        "prompt_hashes": identity.get("prompt_hashes"),
        "n_prompts": n_prompts,
        "steps": sampling["steps"],
        "resolution": sampling["resolution"],
        **({"aspect_ratios": sampling["aspect_ratios"]} if sampling.get("aspect_ratios") != [DEFAULT_ASPECT_RATIO] else {}),
        **({"resolution_multiple": sampling["resolution_multiple"]} if sampling.get("resolution_multiple") not in (None, DEFAULT_RESOLUTION_MULTIPLE) else {}),
        **({"frames": sampling["frames"]} if sampling.get("frames") is not None else {}),
        "cfg": sampling["cfg"],
        "seed": sampling["seed"],
        "sampler": sampling["sampler"],
        "scheduler": sampling["scheduler"],
        "negative": sampling["negative"],
        "compute_dtype": str(cal.get("compute_dtype", "auto")),
        "awq": {
            "tokens_per_step": int(awq_cfg["tokens_per_step"]),
            "max_calls": int(awq_cfg["max_calls"]),
        },
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if unseen:
        meta["unseen"] = sorted(set(unseen))
    return meta


def verify_awq_cache(
    meta: dict,
    identity: dict,
    awq_cfg: dict,
    needed_layers: set[str],
) -> bool:
    """Return True when cached AWQ stats match this run and cover `needed_layers`."""
    if not meta or meta.get("kind") != "awq":
        return False
    stored_src = (meta.get("source") or {}).get("sha256_16")
    if stored_src != identity["source"]["sha256_16"]:
        return False
    if meta.get("arch") != identity.get("arch"):
        return False
    have_clip, want_clip = meta.get("clip"), identity.get("clip")
    if bool(have_clip) != bool(want_clip):
        return False
    if have_clip and want_clip and _differs(want_clip, have_clip):
        return False
    for key in (
        "steps",
        "cfg",
        "seed",
        "sampler",
        "scheduler",
        "negative",
        "prompts",
        "compute_dtype",
    ):
        if meta.get(key) != identity.get(key):
            return False
    if (
        meta.get("resolution") is None
        or canonical_resolution_key(
            meta.get("resolution"),
            meta.get("aspect_ratios"),
            multiple=meta.get("resolution_multiple"),
        )
        != canonical_resolution_key(
            identity.get("resolution"),
            identity.get("aspect_ratios"),
            multiple=identity.get("resolution_multiple"),
        )
    ):
        return False
    if normalize_frames(meta.get("frames")) != normalize_frames(identity.get("frames")):
        return False
    m_awq = meta.get("awq") if isinstance(meta.get("awq"), dict) else {}
    if (
        m_awq.get("tokens_per_step") != int(awq_cfg["tokens_per_step"])
        or m_awq.get("max_calls") != int(awq_cfg["max_calls"])
    ):
        return False
    covered = set(meta.get("layers") or ()) | set(meta.get("unseen") or ())
    return needed_layers <= covered


def calibrate_awq(
    cfg: Config,
    src: str,
    shapes: dict[str, tuple[int, ...]],
    *,
    hessian_dir: str | Path | None = None,
    identity: dict | None = None,
    quiet: bool = False,
    streaming: bool = False,
) -> tuple[Any, list[str]]:
    """Collect (or load cached) per-channel activation stats + token subsamples for NVFP4 AWQ-Lite.

    Runs one calibration pass with zero Hessian VRAM overhead. When `hessian_dir`
    is set, caches the deduplicated base-layer stats under `<hessian_dir>` so
    subsequent runs with different rules reuse them without re-running diffusion.
    When `streaming=True` and a disk cache exists (hit or freshly written),
    returns a cold-streaming `AWQBundle` instead of loading every layer's `x_sub`
    into host RAM at once.
    """
    if not shapes:
        return {}, []
    from .awq import AWQBundle, load_awq_cache, save_awq_cache

    cal = calibration_settings(cfg)
    awq_cfg = cal["awq"]
    try:
        comfyui = paths.comfyui_root()
    except FileNotFoundError as exc:
        raise ConfigError(str(exc)) from exc
    prompts = inputs.calibration_prompts(cal)
    sampling = inputs.sampling(cal)
    compute_dtype = str(cal.get("compute_dtype", "auto"))
    log = (lambda m: None) if quiet else (lambda m: print(m, flush=True))

    cache_path: Path | None = None
    needed_set = set(shapes)
    if hessian_dir:
        if identity is None:
            identity = _identity(cfg, src, comfyui, _base_targets(src) or shapes)
        cache_path = awq_cache_path(hessian_dir, identity, awq_cfg)
        if cache_path.is_file():
            meta = read_manifest(cache_path)
            if verify_awq_cache(meta, identity, awq_cfg, needed_set):
                unseen = sorted(needed_set & set(meta.get("unseen") or ()))
                if streaming:
                    bundle = AWQBundle(cache_path, needed_layers=needed_set)
                    log(
                        f"  awq: streaming cached stats from {cache_path.name} "
                        f"({len(bundle)} layer(s))"
                    )
                    return bundle, unseen
                stats, _ = load_awq_cache(cache_path, needed_layers=needed_set)
                log(
                    f"  awq: reusing cached stats from {cache_path.name} "
                    f"({len(stats)} layer(s))"
                )
                return stats, unseen

    collect_shapes = ({**_base_targets(src), **shapes} if cache_path is not None else dict(shapes))

    with ComfyEnv(comfyui, cal.get("folders")) as env:
        negative = None
        positives = None
        if cal.get("clip"):
            clip = env.load_clip(
                cal["clip"]["path"], cal["clip"].get("type", "stable_diffusion")
            )
            encoded_cache: dict[str, object] = {}
            negative = encoded_cache.setdefault(
                sampling["negative"], inputs.encode(clip, sampling["negative"])
            )
            positives = []
            for p in prompts:
                if p not in encoded_cache:
                    encoded_cache[p] = inputs.encode(clip, p)
                positives.append(encoded_cache[p])
            encoded_cache.clear()
            env.unload_clip(clip)
            clip = None

        model = env.load_diffusion_model(src, dtype=compute_dtype, quiet=quiet)
        from .hooks import linear_shapes

        lin_shapes, _ = linear_shapes(model, collect_shapes)
        if not lin_shapes:
            env.discard_model(model)
            del model
            env.unload()
            return {}, []

        collector = AWQCollector(
            lin_shapes,
            tokens_per_step=int(awq_cfg["tokens_per_step"]),
            max_calls=int(awq_cfg["max_calls"]),
        )
        collector.attach(model)
        from .progress import Bars

        buckets = resolution_buckets(
            sampling["resolution"],
            sampling.get("aspect_ratios"),
            multiple=sampling.get("resolution_multiple"),
        )
        bars = Bars(len(prompts), sampling["steps"], desc="awq")
        order = _bucket_grouped_order(buckets, range(len(prompts)))
        try:
            with torch.inference_mode():
                for n in order:
                    latent = inputs.empty_latent(
                        model, bucket_for_prompt(buckets, n), frames=sampling.get("frames")
                    )
                    positive = positives[n] if positives is not None else None
                    bars.begin()
                    inputs.sample(
                        model,
                        positive,
                        negative,
                        latent,
                        sampling["steps"],
                        seed=sampling["seed"],
                        cfg=sampling["cfg"],
                        sampler=sampling["sampler"],
                        scheduler=sampling["scheduler"],
                        callback=bars.callback,
                        disable_pbar=True,
                    )
                    collector.flush_staged()
                    bars.end()
                    bars.outer()
                    bars.reset_inner()
            aliased = collector.aliased_layers
            all_stats = collector.finish(allow_unseen=True)
            all_unseen = list(collector.unseen_layers)
        finally:
            bars.close()
        positives = None
        negative = None
        env.discard_model(model)
        del model
        env.unload()

    if aliased:
        log(f"  awq shared-input dedup: {aliased}/{len(lin_shapes)} layers aliased")
    if cache_path is not None and identity is not None and all_stats:
        save_awq_cache(
            cache_path,
            all_stats,
            _awq_manifest(cfg, identity, len(prompts), all_unseen),
        )
        log(f"  awq: cached {len(all_stats)} layers -> {cache_path.name}")
        if streaming:
            del all_stats
            release_host_memory()
            unseen = sorted(u for u in all_unseen if u in needed_set)
            if unseen:
                log(f"  awq: {len(unseen)} layer(s) unseen during calibration (skipped)")
            return AWQBundle(cache_path, needed_layers=needed_set), unseen

    stats = {k: v for k, v in all_stats.items() if k in needed_set}
    unseen = sorted(u for u in all_unseen if u in needed_set)
    if unseen:
        log(f"  awq: {len(unseen)} layer(s) unseen during calibration (skipped)")
    return stats, unseen


def _collect(
    cfg: Config,
    src: str,
    shapes: dict[str, tuple[int, ...]],
    identity: dict,
    *,
    quiet: bool = False,
    groups: int | None = None,
    extra: bool = False,
    prompts: list[str] | None = None,
    prompt_indices: list[int] | None = None,
    awq_shapes: dict[str, tuple[int, ...]] | None = None,
    awq_out: dict[str, object] | None = None,
    awq_unseen_out: list[str] | None = None,
    preencoded_conds: dict[str, object] | None = None,
    stream_to: str | Path | None = None,
    stream_dtype: str | None = None,
    merge_paths: list[Path] | None = None,
    meta_overrides: dict | None = None,
    base_amax: dict[str, float] | None = None,
) -> tuple[dict[str, torch.Tensor] | None, dict]:
    """Run the sampler over `shapes` and return `(H, manifest)`.

    When `stream_to` is provided, each pass streams its packed lower triangles
    directly from GPU into a `StreamingSafetensorsWriter` (folding `merge_paths`
    one layer at a time when extending a cumulative bundle) and returns
    `(None, manifest)`, avoiding 1x–2x full-bundle Host RAM residency.
    """
    cal = calibration_settings(cfg)
    try:
        comfyui = paths.comfyui_root()
    except FileNotFoundError as exc:
        raise ConfigError(str(exc)) from exc
    from ..streaming import StreamingSafetensorsWriter
    from .progress import Bars
    from .progress import write as _write

    log = (lambda m: None) if quiet else _write

    sampling = inputs.sampling(cal)
    max_bytes = int(float(cal.get("max_ram_gb", 8)) * 2**30)
    if prompts is None:
        prompts = inputs.calibration_prompts(cal)
    indices = list(prompt_indices) if prompt_indices is not None else list(range(len(prompts)))
    buckets = resolution_buckets(
        sampling["resolution"],
        sampling.get("aspect_ratios"),
        multiple=sampling.get("resolution_multiple"),
    )
    res_disp = format_resolution_display(
        sampling["resolution"],
        sampling.get("aspect_ratios"),
        multiple=sampling.get("resolution_multiple"),
    )
    frames_disp = f", {sampling['frames']} frame(s)" if sampling.get("frames") else ""
    log(
        f"  sampling: cfg {sampling['cfg']}, {sampling['steps']} step(s), "
        f"{sampling['sampler']}/{sampling['scheduler']} at "
        f"{res_disp}{frames_disp}, seed {sampling['seed']}, {len(prompts)} prompt(s)"
    )
    if len(buckets) > 1 or (len(buckets) == 1 and buckets[0][0] != buckets[0][1]):
        b_summary = ", ".join(f"{w}x{h} ({c})" for (w, h), c in bucket_counts(buckets, len(prompts), indices=indices))
        log(f"  buckets ({len(buckets)}): {b_summary}")

    H: dict[str, PackedTriangle] = {}
    compute_dtype = str(cal.get("compute_dtype", "auto"))
    hessian_block = cal.get("hessian_block")
    packed_dtype = (
        "fp32"
        if hessian_block == "diag"
        else normalize_hessian_dtype(str(cal.get("hessian_dtype", "fp32")))
    )
    out_dtype = (
        "fp32"
        if hessian_block == "diag"
        else (normalize_hessian_dtype(str(stream_dtype or packed_dtype)) if stream_to is not None else packed_dtype)
    )
    unseen: list[str] = []
    input_amax: dict[str, float] = {}
    written_layers: set[str] = set()
    streamed_aliases: dict[str, str] = {}
    stream_path = Path(stream_to) if stream_to is not None else None
    merge_list = [Path(p) for p in (merge_paths or ())]
    base_bundles: list = []
    writer: StreamingSafetensorsWriter | None = None

    with ComfyEnv(comfyui, cal.get("folders")) as env:
        # Encode CLIP BEFORE loading the diffusion model so non-dynamic setups
        # never hold an 8–18 GiB text encoder and the DiT in Host RAM at once.
        negative = None
        positives = None
        if preencoded_conds is not None and cal.get("clip"):
            negative = preencoded_conds["negative"]
            cond_map = preencoded_conds["prompts"]
            positives = [cond_map[prompt] for prompt in prompts]
        elif cal.get("clip"):
            clip = env.load_clip(cal["clip"]["path"], cal["clip"].get("type", "stable_diffusion"))
            # The negative is encoded even at cfg 1: the sampler never evaluates
            # it there, but ComfyUI's guider walks both conds when the patcher is
            # dynamic (`cond_has_hooks`), and None is not iterable.
            encoded_cache: dict[str, object] = {}
            negative = encoded_cache.setdefault(
                sampling["negative"], inputs.encode(clip, sampling["negative"])
            )
            positives = []
            for prompt in prompts:
                if prompt not in encoded_cache:
                    encoded_cache[prompt] = inputs.encode(clip, prompt)
                positives.append(encoded_cache[prompt])
            encoded_cache.clear()
            env.unload_clip(clip)
            clip = None

        model = env.load_diffusion_model(src, dtype=compute_dtype, quiet=quiet)
        from .hooks import linear_shapes

        # A 2-D weight in a block can still be an embedding or a table: no
        # GEMM, no meaningful Hessian, and quantizing it fails ComfyUI's load.
        try:
            shapes, nonlinear = linear_shapes(model, shapes)
        except KeyError as exc:
            env.discard_model(model)
            del model
            env.unload()
            raise ConfigError(str(exc)) from exc
        if nonlinear:
            log(f"  keep {len(nonlinear)} layer(s): not a linear module (e.g. {nonlinear[0]})")
        # Every target non-linear: nothing to measure, but the bundle is still
        # written with its `nonlinear` record so those layers stay plain.
        try:
            if stream_path is not None:
                if merge_list:
                    base_bundles = [load_bundle(p) for p in merge_list]
                n_est = max(len(shapes), max((len(b.keys()) for b in base_bundles), default=0))
                expected_t = max(16, n_est * (2 if out_dtype in ("fp16", "corr16") else 1))
                extra_hdr = 65536 + (len(json.dumps(meta_overrides)) if meta_overrides else 0)
                writer = StreamingSafetensorsWriter(
                    stream_path,
                    expected_tensors=expected_t,
                    extra_header_bytes=extra_hdr,
                    async_write=True,
                )

            if shapes:
                awq_lin_shapes: dict[str, tuple[int, ...]] = {}
                if awq_shapes:
                    awq_lin_shapes, _ = linear_shapes(model, awq_shapes)
                passes = _passes(
                    shapes,
                    src,
                    groups if groups is not None else cal.get("groups"),
                    log,
                    reserve=model_reserve(model),
                    dtype=out_dtype,
                    hessian_block=hessian_block,
                    streaming=writer is not None,
                    model_loaded=True,
                )
                if hessian_block == "diag":
                    log("  hessian_block: diag (1D diagonal, 0 SYRK)")
                elif hessian_block is not None:
                    log(f"  hessian_block: {hessian_block} (block-diagonal)")
                # ComfyUI's own per-call bar is off: one bar over prompts, one over
                # the steps of the pass that is running, both reused in place.
                bars = Bars(len(passes) * len(prompts), sampling["steps"], desc="prompts")
                last_device: str | None = None
                awq_cfg = cal["awq"]
                try:
                    for i, group in enumerate(passes):
                        collector = HessianCollector(
                            group,
                            max_bytes=max_bytes,
                            compute_dtype=compute_dtype,
                            hessian_block=hessian_block,
                        )
                        if collector.device.type != last_device:
                            log(f"  hessians on {collector.device.type}")
                            last_device = collector.device.type
                        collector.attach(model)
                        awq_collector: AWQCollector | None = None
                        if i == 0 and awq_lin_shapes:
                            awq_collector = AWQCollector(
                                awq_lin_shapes,
                                tokens_per_step=int(awq_cfg["tokens_per_step"]),
                                max_calls=int(awq_cfg["max_calls"]),
                            )
                            awq_collector.attach(model)
                        show_compact = not quiet and not bars.enabled and not bars.json_progress and len(passes) == 1
                        if not quiet and bars.json_progress and len(passes) == 1:
                            log(f"  prompts: {len(prompts)} x {sampling['steps']} steps")
                        elif show_compact:
                            print(f"  Total prompts: {len(prompts)}", flush=True)
                        order = _bucket_grouped_order(buckets, indices)
                        compact_col = 0
                        done_count = 0
                        try:
                            for step_i, n in enumerate(order):
                                latent = inputs.empty_latent(
                                    model,
                                    bucket_for_prompt(buckets, indices[n]),
                                    frames=sampling.get("frames"),
                                )
                                positive = positives[n] if positives is not None else None
                                bars.begin()
                                inputs.sample(
                                    model,
                                    positive,
                                    negative,
                                    latent,
                                    sampling["steps"],
                                    seed=sampling["seed"],
                                    cfg=sampling["cfg"],
                                    sampler=sampling["sampler"],
                                    scheduler=sampling["scheduler"],
                                    callback=bars.callback,
                                    disable_pbar=True,
                                )
                                if awq_collector is not None:
                                    awq_collector.flush_staged()
                                bars.end()
                                bars.outer()
                                bars.reset_inner()
                                done_count = step_i + 1
                                if show_compact:
                                    if compact_col % 5 == 0:
                                        sys.stdout.write("|")
                                    sys.stdout.write("■")
                                    compact_col += 1
                                    if compact_col % 50 == 0 and done_count < len(prompts):
                                        sys.stdout.write(f" {done_count}/{len(prompts)}\n")
                                        compact_col = 0
                                    sys.stdout.flush()
                        except BaseException:
                            collector.detach()
                            if awq_collector is not None:
                                awq_collector.detach()
                            raise
                        finally:
                            if show_compact and compact_col > 0:
                                sys.stdout.write(f" ({done_count}/{len(prompts)})\n")
                                sys.stdout.flush()
                        aliased = collector.aliased_layers
                        if writer is not None:
                            collector.stream_packed_to(
                                writer,
                                dtype=out_dtype,
                                base_bundles=base_bundles or None,
                                aliases_out=streamed_aliases,
                                layers_out=written_layers,
                                allow_unseen=True,
                            )
                        else:
                            H.update(collector.finish_packed(dtype=packed_dtype, allow_unseen=True))
                        input_amax.update(collector.input_amax)
                        if collector.unseen_layers:
                            unseen.extend(collector.unseen_layers)
                        del collector
                        if awq_collector is not None:
                            awq_aliased = awq_collector.aliased_layers
                            got_awq = awq_collector.finish(allow_unseen=True)
                            if awq_out is not None:
                                awq_out.update(got_awq)
                            if awq_unseen_out is not None:
                                awq_unseen_out.extend(awq_collector.unseen_layers)
                            log(
                                f"  awq piggyback: captured {len(got_awq)} layers on pass 1 "
                                f"(0 extra passes, {awq_aliased}/{len(awq_lin_shapes)} aliased)"
                            )
                            del awq_collector
                        if len(passes) > 1 and torch.cuda.is_available():
                            if env._dynamic and hasattr(env._cm, "reset_cast_buffers"):
                                try:
                                    env._cm.reset_cast_buffers()
                                except Exception:
                                    pass
                            torch.cuda.empty_cache()
                        if aliased and i == 0:
                            log(f"  shared-input dedup: {aliased}/{len(group)} layers aliased")
                        if len(passes) > 1:
                            log(f"  pass {i + 1}/{len(passes)}: {len(group)} layers")
                finally:
                    bars.close()

            # Carry over any base-bundle layers that were unseen in this new prompt slice.
            if writer is not None and base_bundles:
                rem = sorted({layer for b in base_bundles for layer in b.keys()} - written_layers)
                if rem:
                    use_gpu_corr16 = out_dtype == "corr16" and triton_available("cuda")
                    by_sig: dict[tuple[str | None, ...], list[str]] = {}
                    for layer in rem:
                        sig = tuple(b.canonical(layer) if layer in b else None for b in base_bundles)
                        by_sig.setdefault(sig, []).append(layer)
                    for sig, grp in sorted(by_sig.items(), key=lambda kv: kv[1][0]):
                        acc: torch.Tensor | None = None
                        for b, canon in zip(base_bundles, sig):
                            if canon is None:
                                continue
                            vb = b.get_tril_fp32(canon)
                            if acc is None:
                                acc = vb
                            else:
                                acc.add_(vb)
                                del vb
                        assert acc is not None
                        sub_owner = grp[0]
                        write_tril_fp32(
                            writer,
                            sub_owner,
                            acc,
                            dtype=out_dtype,
                            use_gpu_corr16=use_gpu_corr16,
                            block_size=hessian_block,
                        )
                        del acc
                        written_layers.update(grp)
                        for other in grp[1:]:
                            streamed_aliases[other] = sub_owner

            positives = None
            negative = None
            env.discard_model(model)
            del model
            env.unload()

            if writer is not None:
                if base_bundles:
                    unseen = sorted(set(unseen) - written_layers)
                elif unseen:
                    unseen = sorted(set(unseen))
                if unseen:
                    log(f"  keep {len(unseen)} layer(s): never executed during calibration (e.g. {unseen[0]})")
                final_amax = _merge_input_amax([base_amax, input_amax]) if base_amax else input_amax
                meta = _manifest(
                    cfg,
                    identity,
                    written_layers,
                    nonlinear,
                    len(prompts),
                    extra=extra,
                    unseen=unseen,
                    input_amax=final_amax,
                )
                if meta_overrides:
                    meta.update(meta_overrides)
                if streamed_aliases:
                    meta["aliases"] = streamed_aliases
                layout = (
                    "diag"
                    if hessian_block == "diag"
                    else ("block_triangle" if hessian_block is not None else "triangle")
                )
                record = json.dumps(
                    {**meta, "layout": layout, "dtype": out_dtype}, separators=(",", ":")
                )
                # Close base readers before atomic rename (required on Windows for in-place cum extend).
                for b in base_bundles:
                    b.close()
                base_bundles.clear()
                writer.finalize(stream_path, metadata={MANIFEST_KEY: record})
                writer = None
                release_host_memory()
                return None, meta
        except BaseException:
            if writer is not None:
                writer.abort()
            for b in base_bundles:
                b.close()
            base_bundles.clear()
            raise

    if unseen:
        unseen = sorted(set(unseen))
        log(f"  keep {len(unseen)} layer(s): never executed during calibration (e.g. {unseen[0]})")
    return H, _manifest(
        cfg, identity, H, nonlinear, len(prompts), extra=extra, unseen=unseen, input_amax=input_amax
    )


_REAL_COLLECT = _collect


def _accepts_stream_kw(fn) -> bool:
    if fn is _REAL_COLLECT:
        return True
    try:
        import inspect

        sig = inspect.signature(fn)
        return "stream_to" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        return False


def _manifest(
    cfg: Config,
    identity: dict,
    H: dict[str, torch.Tensor],
    nonlinear,
    n_prompts: int,
    *,
    extra: bool = False,
    unseen=None,
    input_amax: dict[str, float] | None = None,
) -> dict:
    """The record a bundle carries for these matrices and settings."""
    cal = calibration_settings(cfg)
    sampling = inputs.sampling(cal)
    meta = {
        "version": __version__,
        "mode": "global",
        "source": identity["source"],
        "layers": sorted(H),
        "arch": identity["arch"],
        "clip": identity["clip"],
        "attention": provenance.attention(),
        "prompts": identity["prompts"],
        "n_prompts": n_prompts,
        "steps": sampling["steps"],
        "resolution": sampling["resolution"],
        **({"aspect_ratios": sampling["aspect_ratios"]} if sampling.get("aspect_ratios") != [DEFAULT_ASPECT_RATIO] else {}),
        **({"resolution_multiple": sampling["resolution_multiple"]} if sampling.get("resolution_multiple") not in (None, DEFAULT_RESOLUTION_MULTIPLE) else {}),
        **({"frames": sampling["frames"]} if sampling.get("frames") is not None else {}),
        "cfg": sampling["cfg"],
        "seed": sampling["seed"],
        "sampler": sampling["sampler"],
        "scheduler": sampling["scheduler"],
        "negative": sampling["negative"],
        "compute_dtype": str(cal.get("compute_dtype", "auto")),
        **({"hessian_block": cal["hessian_block"]} if cal.get("hessian_block") is not None else {}),
        "damp": float(cal.get("damp", 0.01)),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if nonlinear:
        meta["nonlinear"] = list(nonlinear)
    if unseen:
        meta["unseen"] = sorted(set(unseen))
    if input_amax:
        meta["input_amax"] = {k: float(v) for k, v in sorted(input_amax.items())}
    if extra:
        meta["base_key"] = identity["key"]
        meta["extras"] = identity["extras"]
    return meta


def _sum_bundles(paths: list[Path]) -> dict[str, PackedTriangle]:
    """H of several bundles added together as 1-D packed FP32 triangles.

    Folds one canonical layer at a time from each bundle (`1x` Host RAM instead
    of `2x`) while preserving shared-input alias storage whenever layers stay
    consistently aliased across all summed bundles.
    """
    H: dict[str, PackedTriangle] = {}
    alias_history: dict[str, list[str | None]] = {}
    for idx, path in enumerate(paths):
        fold_bundle_into(H, path, alias_history=alias_history, step_idx=idx)
    return H


def _settings_key_from_meta(meta: dict) -> str | None:
    """The prompt-free settings key a manifest implies, or None if incomplete."""
    return hessian_settings_key_from_manifest(meta)


def _prefix_seed(
    identity: dict,
    prompts: list[str],
    hessian_dir: str | Path,
    *,
    buckets: list[tuple[int, int]] | None = None,
) -> tuple[Path, int] | None:
    """Longest existing exact bundle whose prompt list is a prefix of this run's.

    Exact bundles are named by the prompt list's hash, so a prefix is found by
    walking n down and hashing `prompts[:n]` -- no directory scan, no manifest
    read beyond the hit. A bundle whose `prompts`/`n_prompts` disagree with the
    name is ignored rather than trusted.
    """
    from ..safetensors_meta import prompt_hashes_for_buckets

    parts = _settings_parts(identity)
    for n in range(len(prompts) - 1, 0, -1):
        prefix_hash = cumulative.prompts_hash(prompts[:n])
        key = _key(parts, prefix_hash)
        path = _exact_path(hessian_dir, identity, key)
        if not path.is_file():
            continue
        meta = read_manifest(path)
        if meta.get("n_prompts") != n:
            continue
        hashes = cumulative.covered(meta)
        if hashes is not None:
            want_prefix_hashes = prompt_hashes_for_buckets(prompts[:n], buckets)
            legacy_prefix_hashes = [cumulative.prompt_hash(p) for p in prompts[:n]]
            if hashes != want_prefix_hashes and (
                not buckets or len(buckets) <= 1 or hashes != legacy_prefix_hashes
            ):
                continue
        elif meta.get("prompts") != prefix_hash:
            continue
        if identity.get("extras") and meta.get("base_key") not in (None, key):
            continue
        return path, n
    return None


def _bundle_covers_layers(meta: dict, needed_layers: set[str]) -> bool:
    """True when a bundle manifest already contains every layer in *needed_layers*."""
    stored = set(meta.get("layers") or ())
    if not stored:
        return True  # legacy manifest without an explicit layer list
    ignored = set(meta.get("nonlinear") or ()) | set(meta.get("unseen") or ())
    return needed_layers <= (stored | ignored)


_HESSIAN_DTYPE_RANK = {"fp16": 0, "corr16": 1, "fp32": 2}


def _bundle_dtype_ok(meta: dict, want_dtype: str) -> bool:
    """Ensure a higher-precision request does not silently reuse a lower-precision bundle."""
    have = str(meta.get("dtype") or "fp32")
    return _HESSIAN_DTYPE_RANK.get(have, 2) >= _HESSIAN_DTYPE_RANK.get(want_dtype, 2)


def _seed_candidates(
    identity: dict,
    prompts: list[str],
    hessian_dir: str | Path,
    *,
    required_layers: set[str] | None = None,
    want_dtype: str = "fp32",
    buckets: list[tuple[int, int]] | None = None,
) -> list[tuple[Path, list[str]]]:
    """Existing bundles for these settings that record the prompts they cover.

    New bundles carry `prompt_hashes`, so every same-checkpoint file in the
    directory is read header-only (a 280-layer manifest is ~40 KB, ~0.2 ms)
    and filtered by the settings key and extras. A legacy prompt-keyed bundle
    has no per-prompt hashes; only a prefix of this run's list is recognised,
    by the old key formula (`_prefix_seed`).
    """
    from ..safetensors_meta import prompt_hashes_for_buckets

    found: dict[Path, list[str]] = {}
    seed = _prefix_seed(identity, prompts, hessian_dir, buckets=buckets)
    if seed is not None:
        path, n = seed
        smeta = read_manifest(path)
        if _bundle_dtype_ok(smeta, want_dtype) and (
            required_layers is None or _bundle_covers_layers(smeta, required_layers)
        ):
            found[path] = prompt_hashes_for_buckets(prompts[:n], buckets)
    source = identity["source"]["sha256_16"]
    extras = identity.get("extras")
    pattern = f"{source}-*-x{extras}.safetensors" if extras else f"{source}-*.safetensors"
    want = identity["settings_key"]
    for path in sorted(Path(hessian_dir).glob(pattern)):
        if path in found or path.name.endswith("-awq.safetensors"):
            continue
        meta = read_manifest(path)
        if meta.get("kind") == "awq" or not _bundle_dtype_ok(meta, want_dtype):
            continue
        hashes = cumulative.covered(meta)
        if hashes is None or meta.get("extras") != extras:
            continue
        if _settings_key_from_meta(meta) != want:
            continue
        if required_layers is not None and not _bundle_covers_layers(meta, required_layers):
            continue
        found[path] = hashes
    return list(found.items())


def _cover(
    candidates: list[tuple[Path, list[str]]], run_hashes: list[str]
) -> tuple[list[tuple[Path, list[int]]], list[int]]:
    """Pick bundles that together cover as many of this run's prompts as possible."""
    return cover_prompt_bundles(candidates, run_hashes)


def _superior_block_candidates(want_hb: int | str | None) -> list[int | None]:
    """Ordered superior `hessian_block` values that can project losslessly down to *want_hb*."""
    if want_hb is None:
        return []
    if want_hb == "diag":
        return [None, 256, 512, 128, 64, 32]
    if isinstance(want_hb, int):
        # Full K×K always projects to any B; wider multiples of B (e.g. 512 -> 256) do too.
        wider = [b for b in (512, 256, 128, 64) if b > want_hb and b % want_hb == 0]
        return [None, *wider]
    return []


def _has_direct_bundle_hit(
    identity: dict,
    run_hashes: list[str],
    hessian_dir: str | Path,
    *,
    needed_layers: set[str],
    want_dtype: str,
) -> bool:
    """True when an exact or full-coverage cumulative bundle already exists for *identity*."""
    exact = bundle_path(hessian_dir, identity)
    if exact.is_file():
        em = read_manifest(exact)
        if _bundle_dtype_ok(em, want_dtype) and _bundle_covers_layers(em, needed_layers):
            return True
    cum = cumulative.cumulative_path(hessian_dir, identity)
    if cum.is_file():
        cm = read_manifest(cum)
        cov = cumulative.covered(cm)
        gap = cumulative.missing_indices(cov, run_hashes) if cov is not None else None
        if (
            gap == []
            and _bundle_dtype_ok(cm, want_dtype)
            and _bundle_covers_layers(cm, needed_layers)
        ):
            return True
    return False


def find_projectable_bundle(
    cfg: Config,
    src: str,
    identity: dict,
    hessian_dir: str | Path,
    *,
    dtype: str | None = None,
    extra: bool = False,
) -> tuple[Path, int | None] | None:
    """Find a cached superior bundle (`Full` or wider `B`) that covers 100% of this run's prompts.

    Returns `(path, source_hessian_block)` ONLY when no direct hit exists for
    `identity["hessian_block"]` and a superior bundle matches every sampling
    parameter and covers the exact same prompt set (`missing_indices == []`).
    """
    from ..safetensors_meta import prompt_hashes_for_buckets

    want_hb = identity.get("hessian_block")
    sup_candidates = _superior_block_candidates(want_hb)
    if not sup_candidates:
        return None
    hdir = Path(hessian_dir)
    if not hdir.is_dir():
        return None

    cal = calibration_settings(cfg)
    prompts = inputs.calibration_prompts(cal)
    sampling_cfg = inputs.sampling(cal)
    buckets = resolution_buckets(
        sampling_cfg["resolution"],
        sampling_cfg.get("aspect_ratios"),
        multiple=sampling_cfg.get("resolution_multiple"),
    )
    run_hashes = prompt_hashes_for_buckets(prompts, buckets)
    prompts_hash = identity["prompts"]
    needed_layers = set(identity["shapes"])
    direct_dtype = (
        "fp32"
        if want_hb == "diag"
        else normalize_hessian_dtype(str(dtype or cal.get("hessian_dtype", "fp32")))
    )
    if _has_direct_bundle_hit(
        identity, run_hashes, hdir, needed_layers=needed_layers, want_dtype=direct_dtype
    ):
        return None

    # For `diag` projection, `corr16` stores the exact FP32 diagonal (`H_diag`), so
    # `corr16` is lossless; for `B=256` projection, require at least the requested dtype.
    sup_want_dtype = "corr16" if want_hb == "diag" else direct_dtype

    for sup_hb in sup_candidates:
        sup_ident = dict(identity)
        sup_ident["hessian_block"] = sup_hb
        sup_parts = _settings_parts(sup_ident)
        sup_ident["settings_key"] = hessian_settings_key(sup_parts)
        sup_ident["key"] = _key(sup_parts, prompts_hash)

        exact = bundle_path(hdir, sup_ident)
        if exact.is_file():
            em = read_manifest(exact)
            if (
                em.get("hessian_block") == sup_hb
                and _bundle_dtype_ok(em, sup_want_dtype)
                and _bundle_covers_layers(em, needed_layers)
            ):
                return exact, sup_hb

        cum = cumulative.cumulative_path(hdir, sup_ident)
        if cum.is_file():
            cm = read_manifest(cum)
            cov = cumulative.covered(cm)
            gap = cumulative.missing_indices(cov, run_hashes) if cov is not None else None
            if (
                gap == []
                and cm.get("hessian_block") == sup_hb
                and _bundle_dtype_ok(cm, sup_want_dtype)
                and _bundle_covers_layers(cm, needed_layers)
            ):
                return cum, sup_hb
    return None


def prepare_bundle(
    cfg: Config,
    src: str,
    identity: dict,
    hessian_dir: str | Path,
    *,
    quiet: bool = False,
    dtype: str | None = None,
    groups: int | None = None,
    extra: bool = False,
    awq_shapes: dict[str, tuple[int, ...]] | None = None,
    awq_out: dict[str, object] | None = None,
    gpus: list[str] | None = None,
) -> Path:
    """Find or build the bundle for this run's prompts; returns its path.

    Lookup order: the prompt-keyed exact bundle first (unchanged behaviour);
    then the cumulative bundle (`<model>-<settings_key>[-x<extras>]-cum`),
    which is extended in place with the prompts it does not cover yet. When a
    cumulative bundle exists but covers prompts this run does not ask for, its
    H carries terms the run cannot use, so the run measures an exact bundle as
    before and leaves the cumulative file alone. Otherwise the run sums the
    existing bundles whose `prompt_hashes` (or legacy prefix) cover part of
    this run's prompts -- disjointly, greedy -- measures only what is still
    missing (every prompt uses the configured seed, so the noise does not
    depend on its place in the list), and writes the cumulative path.
    """
    from ..safetensors_meta import prompt_hashes_for_buckets

    cal = calibration_settings(cfg)
    log = (lambda m: None) if quiet else (lambda m: print(m, flush=True))
    prompts = inputs.calibration_prompts(cal)
    sampling_cfg = inputs.sampling(cal)
    buckets = resolution_buckets(
        sampling_cfg["resolution"],
        sampling_cfg.get("aspect_ratios"),
        multiple=sampling_cfg.get("resolution_multiple"),
    )
    run_hashes = prompt_hashes_for_buckets(prompts, buckets)
    out_dtype = (
        "fp32"
        if cal.get("hessian_block") == "diag"
        else normalize_hessian_dtype(str(dtype or cal.get("hessian_dtype", "fp32")))
    )
    needed_shapes = dict(identity["shapes"])
    needed_layers = set(needed_shapes)
    # A base bundle always measures the full `_base_targets(src)` set so one
    # cached file serves every config of the model regardless of `keep` rules.
    shapes = needed_shapes if extra else (_base_targets(src) or needed_shapes)
    collect_layers = set(shapes)
    exact = bundle_path(hessian_dir, identity)
    cum = cumulative.cumulative_path(hessian_dir, identity)
    started = time.time()

    if exact.is_file():
        exact_meta = read_manifest(exact)
        if not _bundle_dtype_ok(exact_meta, out_dtype):
            log(f"  note: {exact.name} is {exact_meta.get('dtype')}, rebuilding in {out_dtype} as requested")
        elif _bundle_covers_layers(exact_meta, needed_layers):
            return exact
        else:
            log(
                f"  note: {exact.name} covers {len(exact_meta.get('layers') or ())} layers, "
                f"missing layers needed by this config — rebuilding full base set ({len(shapes)} layers)"
            )

    base_paths: list[Path] = []
    base_amax: dict[str, float] | None = None
    missing = list(range(len(prompts)))
    picked: list[tuple[Path, list[int]]] = []
    target = cum
    if cum.is_file():
        meta = read_manifest(cum)
        covered = cumulative.covered(meta)
        gap = cumulative.missing_indices(covered, run_hashes) if covered is not None else None
        if gap is None:
            log(
                f"  note: {cum.name} is not a usable subset of this run's prompts; "
                "measuring an exact bundle instead"
            )
            target = exact
        elif not _bundle_dtype_ok(meta, out_dtype):
            log(f"  note: {cum.name} is {meta.get('dtype')}, rebuilding in {out_dtype} as requested")
        elif not _bundle_covers_layers(meta, needed_layers):
            log(
                f"  note: {cum.name} covers {len(meta.get('layers') or ())} of {len(shapes)} "
                f"base layers — rebuilding full base set ({len(shapes)} layers)"
            )
        elif not gap:
            verify_bundle(meta, identity, quiet=quiet)
            return cum
        elif not _bundle_covers_layers(meta, collect_layers):
            # Existing cumulative bundle lacks some base layers outside this
            # config; rebuild full base set on extension so it serves all rules.
            log(
                f"  note: {cum.name} is missing base layers — rebuilding full base set ({len(shapes)} layers)"
            )
        else:
            verify_bundle(meta, identity, quiet=quiet)
            log(f"extending {cum.name} with {len(gap)} prompt(s) ({len(run_hashes)} total)")
            base_paths = [cum]
            base_amax = meta.get("input_amax") if isinstance(meta.get("input_amax"), dict) else None
            missing = gap
    if not base_paths:
        picked, missing = _cover(
            _seed_candidates(
                identity,
                prompts,
                hessian_dir,
                required_layers=collect_layers,
                want_dtype=out_dtype,
                buckets=buckets,
            ),
            run_hashes,
        )
        label = "calibrating extras" if extra else "calibrating"
        if picked:
            base_paths = [path for path, _ in picked]
            base_amax = _merge_input_amax([read_manifest(path).get("input_amax") for path, _ in picked])
            parts = [f"{len(idxs)} from {path.name}" for path, idxs in picked]
            if missing:
                parts.append(f"{len(missing)} new")
            log(f"{label} -> {target} ({len(prompts)} prompts: {', '.join(parts)})")
        else:
            log(f"{label} -> {target}")
        if missing:
            log(f"calibration: {len(shapes)} layers, source={src}")

    meta_overrides: dict[str, object] = {
        "prompts": cumulative.hashes_hash(run_hashes),
        "prompt_hashes": run_hashes,
        "n_prompts": len(run_hashes),
    }
    if extra:
        meta_overrides["base_key"] = identity["settings_key"] if target == cum else identity["key"]
        meta_overrides["extras"] = identity["extras"]

    if missing:
        # When merging into an existing bundle (`base_paths` non-empty), the
        # streaming merge sums each layer in FP32 before packing to `out_dtype`;
        # keep FP32 collection when a monkeypatched `_collect` returns a dict.
        want_collect_dtype = out_dtype
        if base_paths and out_dtype == "corr16":
            avail = _available_bytes()
            fp32_need = _estimate_bytes(shapes, dtype="fp32")
            if avail == 0 or avail >= fp32_need + (2 << 30):
                want_collect_dtype = "fp32"
        collect_cfg = cfg
        if want_collect_dtype != cal.get("hessian_dtype", "fp32"):
            collect_cfg = _with_hessian_dtype(cfg, want_collect_dtype)
        # Piggyback AWQ stats on pass 1 when measuring the full prompt list fresh
        # (and no valid AWQ cache already covers the requested AWQ targets).
        piggyback_shapes: dict[str, tuple[int, ...]] | None = None
        piggyback_buf: dict[str, object] | None = None
        piggyback_unseen: list[str] = []
        awq_path: Path | None = None
        if (
            not extra
            and awq_shapes
            and not base_paths
            and not picked
            and len(missing) == len(prompts)
        ):
            awq_path = awq_cache_path(hessian_dir, identity, cal["awq"])
            if not (
                awq_path.is_file()
                and verify_awq_cache(read_manifest(awq_path), identity, cal["awq"], set(awq_shapes))
            ):
                piggyback_shapes = {**shapes, **awq_shapes}
                piggyback_buf = {}
        collect_kw: dict[str, object] = {}
        if len(buckets) > 1:
            collect_kw["prompt_indices"] = missing
        if piggyback_shapes:
            collect_kw["awq_shapes"] = piggyback_shapes
            collect_kw["awq_out"] = piggyback_buf
            collect_kw["awq_unseen_out"] = piggyback_unseen
        if gpus and len(gpus) >= 2 and len(missing) >= 2:
            from ._cal_worker import collect_multigpu

            new_H, meta = collect_multigpu(
                collect_cfg,
                src,
                shapes,
                identity,
                prompts=[prompts[i] for i in missing],
                prompt_indices=missing,
                gpu_ids=list(gpus),
                work_parent_dir=hessian_dir,
                quiet=quiet,
                groups=groups,
                extra=extra,
                awq_shapes=piggyback_shapes,
                awq_out=piggyback_buf,
                awq_unseen_out=piggyback_unseen,
                stream_to=target,
                stream_dtype=out_dtype,
                merge_paths=base_paths or None,
                meta_overrides=meta_overrides,
                base_amax=base_amax,
            )
        else:
            stream_kw: dict[str, object] = {}
            if _accepts_stream_kw(_collect):
                stream_kw = {
                    "stream_to": target,
                    "stream_dtype": out_dtype,
                    "merge_paths": base_paths or None,
                    "meta_overrides": meta_overrides,
                    "base_amax": base_amax,
                }
            new_H, meta = _collect(
                collect_cfg,
                src,
                shapes,
                identity,
                quiet=quiet,
                groups=groups,
                extra=extra,
                prompts=[prompts[i] for i in missing],
                **stream_kw,
                **collect_kw,
            )
        if piggyback_buf:
            from .awq import save_awq_cache

            assert awq_path is not None
            save_awq_cache(
                awq_path,
                piggyback_buf,
                _awq_manifest(cfg, identity, len(prompts), piggyback_unseen),
            )
            log(f"  awq: cached {len(piggyback_buf)} layers -> {awq_path.name}")
            if awq_out is not None:
                awq_out.update(piggyback_buf)
        if new_H is not None:
            # Compatibility fallback when `_collect` is monkeypatched in tests
            # and returns an in-memory dict instead of streaming directly.
            H = cumulative.merge(_sum_bundles(base_paths), new_H) if base_paths else new_H
            new_H = None
            meta = dict(meta)
            if base_paths:
                merged_amax = _merge_input_amax([base_amax, meta.get("input_amax")])
                if merged_amax:
                    meta["input_amax"] = merged_amax
                else:
                    meta.pop("input_amax", None)
            meta.update(meta_overrides)
            save_bundle(target, H, meta, dtype=out_dtype)
            del H
            release_host_memory()
    else:
        assert base_paths
        metas = [read_manifest(path) for path in base_paths]
        nonlinear = sorted({n for m in metas for n in (m.get("nonlinear") or [])})
        unseen_sets = [set(m.get("unseen") or []) for m in metas]
        unseen_merged = sorted(set.intersection(*unseen_sets)) if unseen_sets else []
        merged_amax = _merge_input_amax([m.get("input_amax") for m in metas])
        all_layer_names = sorted({layer for m in metas for layer in (m.get("layers") or [])})
        meta = _manifest(
            cfg,
            identity,
            all_layer_names,
            nonlinear,
            len(run_hashes),
            extra=extra,
            unseen=unseen_merged,
            input_amax=merged_amax,
        )
        meta.update(meta_overrides)
        stream_merge_bundles(base_paths, target, meta, dtype=out_dtype)
        release_host_memory()
    log(f"hessians: {len(meta['layers'])} layers -> {target} in {time.time() - started:.1f}s")
    return target


def calibrate(
    cfg: Config,
    src: str,
    out_path: str | Path,
    quiet: bool = False,
    dtype: str | None = None,
    groups: int | None = None,
    identity: dict | None = None,
    awq_shapes: dict[str, tuple[int, ...]] | None = None,
    awq_out: dict[str, object] | None = None,
    gpus: list[str] | None = None,
) -> dict:
    """Measure the base Hessians and write one bundle file. Returns its identity.

    The base set is every layer a config can ask for by default (`_base_targets`)
    -- one bundle serves every config of that model, whatever rules it has.
    """
    shapes = _base_targets(src)
    if not shapes:
        raise ConfigError("no layer in this checkpoint is a quantizable linear")
    if identity is None:
        identity = bundle_identity(cfg, src)
    log = (lambda m: None) if quiet else (lambda m: print(m, flush=True))
    log(f"calibration: {len(shapes)} layers, source={src}")
    started = time.time()
    cal = calibration_settings(cfg)
    out_dtype = (
        "fp32"
        if cal.get("hessian_block") == "diag"
        else normalize_hessian_dtype(str(dtype or cal.get("hessian_dtype", "fp32")))
    )
    collect_cfg = cfg
    if out_dtype != cal.get("hessian_dtype", "fp32"):
        collect_cfg = _with_hessian_dtype(cfg, out_dtype)
    prompts = inputs.calibration_prompts(cal)
    if gpus and len(gpus) >= 2 and len(prompts) >= 2:
        from ._cal_worker import collect_multigpu

        H, meta = collect_multigpu(
            collect_cfg,
            src,
            shapes,
            identity,
            prompts=prompts,
            prompt_indices=list(range(len(prompts))),
            gpu_ids=list(gpus),
            work_parent_dir=Path(out_path).parent,
            quiet=quiet,
            groups=groups,
            awq_shapes=awq_shapes,
            awq_out=awq_out,
            stream_to=out_path,
            stream_dtype=out_dtype,
        )
    else:
        collect_kw: dict[str, object] = {}
        if awq_shapes:
            collect_kw["awq_shapes"] = awq_shapes
            collect_kw["awq_out"] = awq_out
        if _accepts_stream_kw(_collect):
            collect_kw["stream_to"] = out_path
            collect_kw["stream_dtype"] = out_dtype
        H, meta = _collect(
            collect_cfg,
            src,
            shapes,
            identity,
            quiet=quiet,
            groups=groups,
            **collect_kw,
        )
    if H is not None:
        save_bundle(out_path, H, meta, dtype=out_dtype)
        del H
        release_host_memory()
    log(f"hessians: {len(meta['layers'])} layers -> {out_path} in {time.time() - started:.1f}s")
    return identity


def calibrate_extras(
    cfg: Config,
    src: str,
    out_path: str | Path,
    quiet: bool = False,
    dtype: str | None = None,
    groups: int | None = None,
    identity: dict | None = None,
    gpus: list[str] | None = None,
) -> dict:
    """Measure the layers a config names past the base set; write an overlay."""
    base = _base_targets(src)
    extras = {k: v for k, v in _targets(cfg, src).items() if k not in base}
    if not extras:
        raise ConfigError("no layer outside the base set is a calibration target")
    if identity is None:
        found = overlay_identity(cfg, src)
        if found is None:
            raise ConfigError("no layer outside the base set is a calibration target")
        identity = found
    log = (lambda m: None) if quiet else (lambda m: print(m, flush=True))
    log(f"calibration: {len(extras)} extra layers, source={src}")
    started = time.time()
    cal = calibration_settings(cfg)
    out_dtype = (
        "fp32"
        if cal.get("hessian_block") == "diag"
        else normalize_hessian_dtype(str(dtype or cal.get("hessian_dtype", "fp32")))
    )
    collect_cfg = cfg
    if out_dtype != cal.get("hessian_dtype", "fp32"):
        collect_cfg = _with_hessian_dtype(cfg, out_dtype)
    prompts = inputs.calibration_prompts(cal)
    if gpus and len(gpus) >= 2 and len(prompts) >= 2:
        from ._cal_worker import collect_multigpu

        H, meta = collect_multigpu(
            collect_cfg,
            src,
            extras,
            identity,
            prompts=prompts,
            prompt_indices=list(range(len(prompts))),
            gpu_ids=list(gpus),
            work_parent_dir=Path(out_path).parent,
            quiet=quiet,
            groups=groups,
            extra=True,
            stream_to=out_path,
            stream_dtype=out_dtype,
        )
    else:
        stream_kw_e: dict[str, object] = (
            {"stream_to": out_path, "stream_dtype": out_dtype}
            if _accepts_stream_kw(_collect)
            else {}
        )
        H, meta = _collect(
            collect_cfg,
            src,
            extras,
            identity,
            quiet=quiet,
            groups=groups,
            extra=True,
            **stream_kw_e,
        )
    if H is not None:
        save_bundle(out_path, H, meta, dtype=out_dtype)
        del H
        release_host_memory()
    log(f"hessians: {len(meta['layers'])} layers -> {out_path} in {time.time() - started:.1f}s")
    return identity
