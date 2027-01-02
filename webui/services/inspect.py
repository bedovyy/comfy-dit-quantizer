"""Torch-free safetensors Layer Tree inspection and Hessian cache preview/cleanup."""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from .config_cli import inspect_config_text
from .env import (
    BridgeConfig,
    effective_compare_cache_dir,
    effective_hessians_dir,
    effective_user_dir,
    iter_matching,
    preset_asset_dir,
    resolve_config,
    resolve_model_path,
    resolve_under,
    user_asset_dir,
)


# Hessian cache inspection & cleanup (`--hessians-dir`, default `output/hessians`)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Safetensors header inspection (Layer Tree) & torch-free Hessian Cache Check
# ---------------------------------------------------------------------------
@lru_cache(maxsize=64)
def _read_safetensors_header_cached(realpath: str, size: int, mtime_ns: int) -> dict[str, Any]:
    """Read only the JSON header of a `.safetensors` file (stdlib-only, zero torch)."""
    from ditquant.safetensors_meta import read_safetensors_header_safe

    return read_safetensors_header_safe(realpath, max_bytes=128 * 1024 * 1024)


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    try:
        st = path.stat()
        return _read_safetensors_header_cached(os.path.realpath(path), st.st_size, st.st_mtime_ns)
    except OSError:
        return {}


def inspect_model_layers(cfg: BridgeConfig, model_val: str, config: str | None = None) -> dict[str, Any]:
    """Return every `.weight` tensor's name, shape, dtype & structural reject info (<5ms, zero torch)."""
    p = resolve_model_path(cfg, str(model_val or ""), config)
    if p is None or not p.is_file():
        return {"ok": False, "error": "model file not found"}
    header = _read_safetensors_header(p)
    if not header:
        return {"ok": False, "error": f"could not read safetensors header: {p.name}"}
    root_str = str(cfg.repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from ditquant import selection

    meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    already_quantized = bool(meta.get("_quantization_metadata") or meta.get("ditquant"))
    layers: list[dict[str, Any]] = []
    total_tensors = 0
    base_count = 0
    for key, info in header.items():
        if key == "__metadata__" or not isinstance(info, dict):
            continue
        total_tensors += 1
        if key.endswith(".comfy_quant") or key.endswith(".weight_scale"):
            already_quantized = True
        if not key.endswith(".weight"):
            continue
        layer = key[: -len(".weight")]
        shape = tuple(int(d) for d in (info.get("shape") or ()))
        dtype = str(info.get("dtype") or "")
        rej = selection.rejected(layer, shape)
        if rej is None:
            base_count += 1
        entry: dict[str, Any] = {"n": layer, "s": list(shape), "d": dtype}
        if rej is not None:
            entry["r"] = rej
            if rej in ("denylist", "not-in-indexed-block", "small-N"):
                tokens = sorted(selection.deny_tokens(layer))
                if tokens:
                    entry["t"] = tokens
        layers.append(entry)
    layers.sort(key=lambda x: x["n"])
    try:
        size_bytes = int(p.stat().st_size)
    except OSError:
        size_bytes = 0
    return {
        "ok": True,
        "name": p.name,
        "path": str(p),
        "size_bytes": size_bytes,
        "total_tensors": total_tensors,
        "weight_count": len(layers),
        "base_quantizable": base_count,
        "already_quantized": already_quantized,
        "layers": layers,
    }


def compare_model_metadata(
    cfg: BridgeConfig,
    ref_model: str | None,
    models: list[str],
    *,
    all_tensors: bool = False,
) -> dict[str, Any]:
    """Phase 1 (zero-torch) inspect + compare of checkpoints; delegates to tools/inspect_models.py.

    Model values are resolved under the configured model roots (same as
    `/api/model/layers`), so absolute paths, save-dir-relative paths and plain
    names from `/api/files?kind=models` all work.
    """
    ref_val = str(ref_model or "").strip()
    ckpt_vals = [str(m or "").strip() for m in (models or []) if str(m or "").strip()]
    if not ref_val and not ckpt_vals:
        return {"ok": False, "error": "select at least one model"}
    ref_path: str | None = None
    if ref_val:
        p = resolve_model_path(cfg, ref_val)
        if p is None or not p.is_file():
            return {"ok": False, "error": f"reference model not found: {ref_val}"}
        ref_path = str(p)
    paths: list[str] = []
    for val in ckpt_vals:
        p = resolve_model_path(cfg, val)
        if p is None or not p.is_file():
            return {"ok": False, "error": f"model file not found: {val}"}
        paths.append(str(p))
    root_str = str(cfg.repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from tools import inspect_models

    try:
        return inspect_models.compare_checkpoints(
            ref_path,
            paths,
            all_tensors=bool(all_tensors),
            comfyui_path=cfg.comfyui,
            user_dir=effective_user_dir(cfg),
        )
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}


def detect_compare_loaders(cfg: BridgeConfig, model_vals: list[str]) -> dict[str, Any]:
    """Zero-torch header probe returning auto-detected third-party loaders per model."""
    root_str = str(cfg.repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from tools.custom_loaders import detect_loader

    items: list[dict[str, Any]] = []
    needs_auto = False
    for raw in model_vals or []:
        val = str(raw or "").strip()
        if not val:
            continue
        p = resolve_model_path(cfg, val)
        if p is None or not p.is_file():
            continue
        det = detect_loader(p, comfyui_path=cfg.comfyui, user_dir=effective_user_dir(cfg))
        if det is None:
            items.append({
                "path": str(p),
                "name": p.name,
                "detected": False,
                "format": "native",
                "spec": None,
                "scoped_spec": None,
                "node_dir": None,
                "reason": "native ComfyUI checkpoint",
                "installed": True,
                "error": None,
            })
        else:
            needs_auto = True
            items.append({
                "path": str(p),
                "name": p.name,
                "detected": True,
                "format": det.format_label,
                "spec": det.spec,
                "scoped_spec": det.scoped_spec_for(p),
                "node_dir": det.node_dir,
                "reason": det.reason,
                "installed": det.installed,
                "error": det.error,
            })
    return {"ok": True, "items": items, "needs_auto": needs_auto}


def _read_hessian_manifest(path: Path) -> dict[str, Any]:
    """Read the `ditquant` JSON manifest inside a Hessian bundle (stdlib-only, zero torch)."""
    header = _read_safetensors_header(path)
    raw_meta = (header.get("__metadata__") or {}).get("ditquant") if isinstance(header, dict) else None
    if not raw_meta:
        return {}
    try:
        out = json.loads(raw_meta)
        return out if isinstance(out, dict) else {}
    except ValueError:
        return {}


def _prompt_hash16(text: str) -> str:
    from ditquant.safetensors_meta import prompt_hash16

    return prompt_hash16(text)


def _hessian_settings_parts(
    source_sha: str,
    arch: str,
    clip_rec: dict | None,
    steps: int,
    resolution: int | list[int] | str,
    cfg_val: float,
    seed: int,
    sampler: str,
    scheduler: str,
    negative: str,
    compute_dtype: str,
    aspect_ratios: list[str] | str | None = None,
    frames: int | None = None,
    resolution_multiple: int | None = None,
) -> list[str]:
    from ditquant.safetensors_meta import hessian_settings_parts

    return hessian_settings_parts(
        source_sha,
        arch,
        clip_rec,
        steps,
        resolution,
        cfg_val,
        seed,
        sampler,
        scheduler,
        negative,
        compute_dtype,
        aspect_ratios=aspect_ratios,
        frames=frames,
        resolution_multiple=resolution_multiple,
    )


def _settings_key_from_manifest(meta: dict[str, Any]) -> str | None:
    from ditquant.safetensors_meta import hessian_settings_key_from_manifest

    return hessian_settings_key_from_manifest(meta)


def _covered_hashes_from_manifest(meta: dict[str, Any]) -> list[str] | None:
    from ditquant.safetensors_meta import covered_prompt_hashes

    return covered_prompt_hashes(meta)


def _load_prompt_lines(
    repo_root: Path,
    prompts_path: str | None = None,
    *,
    prompt_text: str | None = None,
    config_path: Path | None = None,
    max_prompts: int | None = None,
    user_dir: Path | None = None,
) -> list[str]:
    """Resolve and parse calibration prompt lines identically to `ditquant.sample_input`."""
    root_str = str(repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from ditquant.sample_input import decode_prompt_line, resolve_prompts_path

    if prompt_text is not None:
        raw_text = prompt_text
    else:
        target = resolve_prompts_path(
            prompts_path,
            config_path=config_path,
            repo_root=repo_root,
            user_root=user_dir,
        )
        if not target.is_file():
            return []
        try:
            raw_text = target.read_text(encoding="utf-8")
        except OSError:
            return []
    lines = [
        decode_prompt_line(ln)
        for ln in raw_text.splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if max_prompts is not None and isinstance(max_prompts, int) and max_prompts > 0:
        lines = lines[:max_prompts]
    return lines


def _known_prompt_presets_by_hashes(cfg: BridgeConfig) -> list[tuple[str, list[str], list[str]]]:
    """Map every user & built-in prompt preset to `(name, lines, plain_hashes)`."""
    udir = effective_user_dir(cfg)
    out: list[tuple[str, list[str], list[str]]] = []
    ubase = user_asset_dir(cfg, "prompts")
    for name in iter_matching(ubase, ("*.txt",)):
        lines = _load_prompt_lines(cfg.repo_root, str(ubase / name), user_dir=udir)
        if lines:
            out.append((f"user/{name}", lines, [_prompt_hash16(p) for p in lines]))
    pbase = preset_asset_dir(cfg, "prompts")
    for name in iter_matching(pbase, ("*.txt",)):
        lines = _load_prompt_lines(cfg.repo_root, str(pbase / name), user_dir=udir)
        if lines:
            out.append((name, lines, [_prompt_hash16(p) for p in lines]))
    return out


def _identify_prompt_preset(
    prompt_hashes: list[str] | None,
    known: list[tuple[str, list[str], list[str]]],
    *,
    buckets: list[tuple[int, int]] | None = None,
) -> str:
    if not prompt_hashes:
        return ""
    from ditquant.safetensors_meta import prompt_hashes_for_buckets

    want = Counter(prompt_hashes)
    n = len(prompt_hashes)
    multi = bool(buckets and len(buckets) > 1)
    for name, lines, plain_phs in known:
        phs_list = (
            (prompt_hashes_for_buckets(lines, buckets), plain_phs)
            if multi
            else (plain_phs,)
        )
        for phs in phs_list:
            if len(phs) == n and Counter(phs) == want:
                return name
            if len(phs) > n and (phs[:n] == prompt_hashes or Counter(phs[:n]) == want):
                return f"{name}[:{n}]"
    return ""


def _rule_matches_layer(layer: str, rule: dict[str, Any], *, default_regex: bool = False) -> bool:
    """Match a raw config rule against *layer* identically to `ditquant.policy.Plan` (zero torch)."""
    pats = rule.get("match")
    if isinstance(pats, str):
        pats = [pats]
    if not isinstance(pats, list):
        return False
    force_re = bool(rule["regex"]) if "regex" in rule else default_regex
    for raw_pat in pats:
        pat = str(raw_pat)
        is_slash = not force_re and len(pat) >= 3 and pat.startswith("/") and pat.endswith("/")
        if force_re or is_slash:
            body = pat[1:-1] if is_slash else pat
            try:
                if re.search(body, layer):
                    return True
            except re.error:
                continue
        elif pat in layer:
            return True
    return False


def _scope_matches_layer(layer: str, scopes: list[str]) -> bool:
    """Zero-torch mirror of `ditquant.policy.Plan.in_scope` (top-level prefix or inline `/regex/`)."""
    if not scopes or "" in scopes:
        return True
    for pat in scopes:
        if len(pat) >= 3 and pat.startswith("/") and pat.endswith("/"):
            try:
                if re.search(pat[1:-1], layer):
                    return True
            except re.error:
                continue
        elif pat.endswith("."):
            if layer.startswith(pat):
                return True
        elif layer == pat or layer.startswith(pat + "."):
            return True
    return False


def _split_calibrated_targets(
    header: dict[str, Any],
    raw_cfg: dict[str, Any] | None,
    eff_algo: str,
    base_targets: dict[str, tuple[int, ...]],
) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]:
    """Zero-torch mirror of `ditquant.ptq.calibration.split_targets` -> `(active_base, extras)`."""
    from ditquant import selection
    from ditquant.catalog import supports_policy_shape

    if not isinstance(raw_cfg, dict):
        return dict(base_targets), {}
    scope_raw = raw_cfg.get("scope")
    if isinstance(scope_raw, str):
        scopes = [scope_raw] if scope_raw else []
    elif isinstance(scope_raw, list):
        scopes = [str(s) for s in scope_raw if str(s)]
    else:
        scopes = []
    default_re = bool(raw_cfg.get("regex", False))
    default_pol = str(raw_cfg.get("default") or "keep")
    rules = raw_cfg.get("rules") if isinstance(raw_cfg.get("rules"), list) else []

    active_base: dict[str, tuple[int, ...]] = {}
    extras: dict[str, tuple[int, ...]] = {}

    for key, tinfo in header.items():
        if key == "__metadata__" or not isinstance(tinfo, dict) or not key.endswith(".weight"):
            continue
        layer = key[: -len(".weight")]
        shape = tuple(int(d) for d in (tinfo.get("shape") or ()))
        if len(shape) != 2:
            continue
        # Mirror Plan.in_scope: empty scope allows all layers; non-empty uses top-level prefix or /regex/.
        if scopes and not _scope_matches_layer(layer, scopes):
            continue

        chosen_pol: str | None = None
        chosen_algo = eff_algo
        chosen_opts: dict[str, Any] | None = None
        named: tuple[str, ...] = ()
        for rule in rules:
            if not isinstance(rule, dict):
                continue
            pol_cand = str(rule.get("policy") or "")
            if not (
                _rule_matches_layer(layer, rule, default_regex=default_re)
                or (pol_cand == "drop" and _rule_matches_layer(key, rule, default_regex=default_re))
            ):
                continue
            chosen_pol = pol_cand
            chosen_algo = str(rule.get("algorithm") or eff_algo)
            chosen_opts = rule.get("options") if isinstance(rule.get("options"), dict) else None
            pats = rule.get("match")
            pat_list = [pats] if isinstance(pats, str) else ([str(p) for p in pats] if isinstance(pats, list) else [])
            named = () if "" in pat_list else tuple(pat_list)
            break

        if chosen_pol is None:
            chosen_pol = default_pol
            chosen_algo = eff_algo

        if chosen_pol in ("keep", "drop", "error", "") or chosen_algo == "rtn":
            continue
        if not supports_policy_shape(chosen_pol, shape, chosen_opts):
            continue

        if layer in base_targets:
            active_base[layer] = shape
            continue

        # Mirror selection.quantizable for layers outside the default base set
        why = selection.rejected(layer, shape)
        if not named:
            continue
        if why == "denylist" and not selection.overrides_deny(layer, named):
            continue
        if (
            why in ("not-in-indexed-block", "small-N")
            and any(selection.DENY.search(part) for part in layer.split("."))
            and not selection.overrides_deny(layer, named)
        ):
            continue
        extras[layer] = shape

    return active_base, extras


_HESSIAN_DTYPE_RANK = {"fp16": 0, "corr16": 1, "fp32": 2}


def _bundle_dtype_matches(meta: dict[str, Any], want_dtype: str) -> bool:
    have = str(meta.get("dtype") or "fp32")
    return _HESSIAN_DTYPE_RANK.get(have, 2) >= _HESSIAN_DTYPE_RANK.get(want_dtype, 2)


def _check_bundle_family(
    hdir: Path,
    source_sha: str,
    settings_key: str,
    exact_key: str,
    parts: list[str],
    prompts: list[str],
    run_hashes: list[str],
    *,
    extras_sig: str | None = None,
    base_layer_count: int = 0,
    want_dtype: str = "fp32",
    buckets: list[tuple[int, int]] | None = None,
) -> dict[str, Any] | None:
    """Check Strategy 1 (exact), Strategy 2 (cumulative), and Strategy 3 (disjoint merge)."""
    from ditquant.safetensors_meta import (
        cover_prompt_bundles,
        covered_prompt_hashes,
        hessian_exact_key,
        hessian_settings_key_from_manifest,
        missing_prompt_indices,
        prompt_hash16,
        prompt_hashes_for_buckets,
        prompts_hash16,
    )

    ext_sfx = f"-x{extras_sig}" if extras_sig else ""
    exact_file = hdir / f"{source_sha}-{exact_key}{ext_sfx}.safetensors"
    cum_file = hdir / f"{source_sha}-{settings_key}{ext_sfx}-cum.safetensors"

    # Strategy 1: Exact bundle
    if exact_file.is_file():
        m = _read_hessian_manifest(exact_file)
        if _bundle_dtype_matches(m, want_dtype):
            blayers = len(m.get("layers") or ())
            return {
                "status": "exact",
                "matched_file": exact_file.name,
                "covered_prompts": len(run_hashes),
                "total_prompts": len(run_hashes),
                "missing_prompts": 0,
                "bundle_layers": blayers,
                "base_layers": base_layer_count,
                "partial_layers": bool(blayers and blayers < base_layer_count),
                "settings_key": settings_key,
                "exact_key": exact_key,
                "hessian_dir": str(hdir),
            }

    # Strategy 2: Cumulative bundle
    if cum_file.is_file():
        m = _read_hessian_manifest(cum_file)
        if _bundle_dtype_matches(m, want_dtype):
            cov = covered_prompt_hashes(m)
            blayers = len(m.get("layers") or ())
            if cov is not None:
                missing = missing_prompt_indices(cov, run_hashes)
                if missing is not None:
                    covered_cnt = len(run_hashes) - len(missing)
                    return {
                        "status": "cumulative" if not missing else "partial",
                        "matched_file": cum_file.name,
                        "covered_prompts": covered_cnt,
                        "total_prompts": len(run_hashes),
                        "missing_prompts": len(missing),
                        "bundle_layers": blayers,
                        "base_layers": base_layer_count,
                        "partial_layers": bool(blayers and blayers < base_layer_count),
                        "settings_key": settings_key,
                        "exact_key": exact_key,
                        "hessian_dir": str(hdir),
                    }

    # Strategy 3: Legacy prefix seed + disjoint multi-bundle merge (mirrors calibration._seed_candidates/_cover)
    if not hdir.is_dir():
        return None
    candidates_map: dict[Path, list[str]] = {}
    for n in range(len(prompts) - 1, 0, -1):
        prefix_hash = prompts_hash16(prompts[:n])
        pkey = hessian_exact_key(parts, prefix_hash)
        ppath = hdir / f"{source_sha}-{pkey}{ext_sfx}.safetensors"
        if not ppath.is_file():
            continue
        pm = _read_hessian_manifest(ppath)
        if not _bundle_dtype_matches(pm, want_dtype) or pm.get("n_prompts") != n:
            continue
        cov_p = covered_prompt_hashes(pm)
        want_prefix_hashes = prompt_hashes_for_buckets(prompts[:n], buckets)
        if cov_p is not None:
            legacy_prefix_hashes = [prompt_hash16(p) for p in prompts[:n]]
            if cov_p != want_prefix_hashes and (
                not buckets or len(buckets) <= 1 or cov_p != legacy_prefix_hashes
            ):
                continue
        elif pm.get("prompts") != prefix_hash:
            continue
        if extras_sig and pm.get("base_key") not in (None, pkey):
            continue
        candidates_map[ppath] = want_prefix_hashes
        break

    pattern = f"{source_sha}-*-x{extras_sig}.safetensors" if extras_sig else f"{source_sha}-*.safetensors"
    for p in sorted(hdir.glob(pattern)):
        if p in candidates_map or p.name.endswith("-awq.safetensors"):
            continue
        m = _read_hessian_manifest(p)
        if (
            not m
            or m.get("kind") == "awq"
            or m.get("extras") != extras_sig
            or not _bundle_dtype_matches(m, want_dtype)
        ):
            continue
        cov = covered_prompt_hashes(m)
        if cov is None:
            continue
        if hessian_settings_key_from_manifest(m) != settings_key:
            continue
        candidates_map[p] = cov

    if not candidates_map:
        return None
    picked, missing = cover_prompt_bundles(list(candidates_map.items()), run_hashes)
    if not picked:
        return None

    names = [p.name for p, _ in picked]
    matched_label = names[0] if len(names) == 1 else f"{len(names)} bundles ({names[0]} + {len(names) - 1} more)"
    layer_counts = [len(_read_hessian_manifest(p).get("layers") or ()) for p, _ in picked]
    min_layers = min(layer_counts) if layer_counts else 0
    covered_cnt = len(run_hashes) - len(missing)
    return {
        "status": "merged" if not missing else "partial",
        "matched_file": matched_label,
        "merged_files": names,
        "covered_prompts": covered_cnt,
        "total_prompts": len(run_hashes),
        "missing_prompts": len(missing),
        "bundle_layers": min_layers,
        "base_layers": base_layer_count,
        "partial_layers": bool(min_layers and min_layers < base_layer_count),
        "settings_key": settings_key,
        "exact_key": exact_key,
        "hessian_dir": str(hdir),
    }


def _build_apply_settings(
    m: dict[str, Any], known_presets: list[tuple[str, list[str], list[str]]]
) -> dict[str, Any] | None:
    """Build one-click UI settings payload from a reusable bundle manifest."""
    from ditquant.safetensors_meta import (
        normalize_frames,
        normalize_resolution_multiple,
        resolution_buckets,
    )

    raw_dt = str(m.get("dtype") or "fp32")
    if raw_dt == "fp16":
        # Legacy fp16 bundles cannot satisfy corr16/fp32 cache reuse.
        return None
    hb_m = m.get("hessian_block")
    hb_lbl = "diag" if hb_m == "diag" else (f"B={hb_m}" if isinstance(hb_m, int) else "Full")
    np_m = m.get("n_prompts")
    st_m = m.get("steps")
    try:
        frames_m = normalize_frames(m.get("frames"))
    except ValueError:
        frames_m = None
    try:
        rm_m = normalize_resolution_multiple(m.get("resolution_multiple"))
    except ValueError:
        rm_m = 64
    dt_m = raw_dt if raw_dt in ("fp32", "corr16") else "fp32"
    phs_m = m.get("prompt_hashes") if isinstance(m.get("prompt_hashes"), list) else None
    b_bk = None
    if m.get("resolution") is not None:
        try:
            b_bk = resolution_buckets(m.get("resolution"), m.get("aspect_ratios"), multiple=rm_m)
        except ValueError:
            b_bk = None
    preset_m = _identify_prompt_preset(phs_m, known_presets, buckets=b_bk)
    # `_identify_prompt_preset` appends `[:N]` for display when the bundle holds a prefix
    # slice of a larger preset file; `max_prompts` already carries `N`, so strip the slice
    # suffix here so `Apply Cached` selects the real prompt file rather than a bogus custom path.
    preset_file_m = re.sub(r"\[:\d+\]$", "", preset_m) if preset_m else ""
    mc = m.get("clip") if isinstance(m.get("clip"), dict) else {}
    cfg_m = m.get("cfg")
    frames_tag = f" {frames_m}f" if frames_m is not None else ""
    return {
        "hessian_block": hb_m,
        "hessian_dtype": dt_m,
        "steps": st_m,
        "resolution": m.get("resolution"),
        "aspect_ratios": m.get("aspect_ratios") or ["1:1"],
        "resolution_multiple": rm_m,
        "frames": frames_m,
        "cfg": cfg_m,
        "seed": m.get("seed"),
        "sampler": m.get("sampler"),
        "scheduler": m.get("scheduler"),
        "negative": m.get("negative") if "negative" in m else None,
        "max_prompts": np_m,
        "prompts": preset_file_m,
        "clip": {"path": mc.get("name"), "type": mc.get("type")} if mc.get("name") else None,
        "compute_dtype": str(m.get("compute_dtype") or "auto"),
        "label": f"{hb_lbl} {np_m or '?'}p×{st_m or '?'}s{frames_tag}",
    }


def _find_best_cached_bundle(
    hdir: Path,
    source_sha: str,
    want_extras: str | None,
    known_presets: list[tuple[str, list[str], list[str]]],
) -> dict[str, Any] | None:
    """Select the highest-coverage reusable bundle (`Full > B=N > diag`, more prompts) for UI chip."""
    if not hdir.is_dir():
        return None
    best_rank: tuple[int, int, int, float] | None = None
    best_rec: dict[str, Any] | None = None
    for p in sorted(hdir.glob(f"{source_sha}-*.safetensors")):
        if p.name.endswith("-awq.safetensors"):
            continue
        m = _read_hessian_manifest(p)
        if not m or m.get("kind") == "awq" or m.get("extras") != want_extras:
            continue
        apply_cfg = _build_apply_settings(m, known_presets)
        if apply_cfg is None:
            continue
        hb_m = m.get("hessian_block")
        struct_r = 3 if hb_m is None else (2 if isinstance(hb_m, int) else 1)
        np_m = int(m.get("n_prompts") or 0)
        st_m = int(m.get("steps") or 0)
        try:
            mt = float(p.stat().st_mtime)
        except OSError:
            mt = 0.0
        rank = (struct_r, np_m, st_m, mt)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_rec = {
                "file": p.name,
                "layers": len(m.get("layers") or ()),
                "apply_settings": apply_cfg,
            }
    return best_rec


def _find_projected_bundle_hit(
    hdir: Path,
    source_sha: str,
    arch: str,
    clip_rec: dict[str, Any] | None,
    *,
    steps: int,
    resolution: Any,
    aspect_ratios: Any,
    resolution_multiple: int | None = None,
    frames: int | None = None,
    cfg_val: float,
    seed: int,
    sampler: str,
    scheduler: str,
    negative: str,
    compute_dtype: str,
    want_hessian_block: int | str,
    want_hessian_dtype: str,
    prompts: list[str],
    prompts_hash: str,
    run_hashes: list[str],
    base_layer_count: int,
    buckets: list[tuple[int, int]],
) -> dict[str, Any] | None:
    """Check whether a superior cached bundle (`Full` or wider divisor `B`) covers 100% of prompts."""
    from ditquant.safetensors_meta import (
        hessian_exact_key,
        hessian_settings_key,
        hessian_settings_parts,
    )

    if want_hessian_block == "diag":
        sup_cands: list[int | None] = [None, 256, 512, 128, 64, 32]
        sup_want_dt = "corr16"
    elif isinstance(want_hessian_block, int):
        wider = [
            b for b in (512, 256, 128, 64)
            if b > want_hessian_block and b % want_hessian_block == 0
        ]
        sup_cands = [None, *wider]
        sup_want_dt = want_hessian_dtype
    else:
        return None

    for sup_hb in sup_cands:
        sup_parts = hessian_settings_parts(
            source_sha,
            arch,
            clip_rec,
            steps,
            resolution,
            cfg_val,
            seed,
            sampler,
            scheduler,
            negative,
            compute_dtype,
            aspect_ratios=aspect_ratios,
            hessian_block=sup_hb,
            frames=frames,
            resolution_multiple=resolution_multiple,
        )
        sup_sk = hessian_settings_key(sup_parts)
        sup_ek = hessian_exact_key(sup_parts, prompts_hash)
        sup_hit = _check_bundle_family(
            hdir,
            source_sha,
            sup_sk,
            sup_ek,
            sup_parts,
            prompts,
            run_hashes,
            extras_sig=None,
            base_layer_count=base_layer_count,
            want_dtype=sup_want_dt,
            buckets=buckets,
        )
        if sup_hit is not None and sup_hit.get("status") in ("exact", "cumulative", "merged"):
            sup_hit["status"] = "projected"
            sup_hit["projected_from"] = "full" if sup_hb is None else f"B={sup_hb}"
            sup_hit["projected_to"] = (
                "diag" if want_hessian_block == "diag" else f"B={want_hessian_block}"
            )
            return sup_hit
    return None


def _diagnose_cache_miss(
    hdir: Path,
    source_sha: str,
    want_extras: str | None,
    *,
    steps: int,
    cfg_val: float,
    want_res_key: str,
    want_res_disp: str,
    want_frames: int | None = None,
    sampler: str,
    scheduler: str,
    seed: int,
    negative: str,
    clip_rec: dict[str, Any] | None,
    compute_dtype: str,
    want_hessian_dtype: str,
    want_hessian_block: int | str | None,
    run_hashes: list[str],
    known_presets: list[tuple[str, list[str], list[str]]],
) -> tuple[int, dict[str, Any] | None]:
    """Rank same-model bundles by closeness to explain why cache lookup missed."""
    from ditquant.safetensors_meta import (
        canonical_resolution_key,
        covered_prompt_hashes,
        format_resolution_display,
        normalize_frames,
    )

    if not hdir.is_dir():
        return 0, None
    want_set = Counter(run_hashes)
    same_model_bundles: list[tuple[int, dict[str, Any]]] = []
    for p in sorted(hdir.glob(f"{source_sha}-*.safetensors")):
        if p.name.endswith("-awq.safetensors"):
            continue
        m = _read_hessian_manifest(p)
        if not m or m.get("kind") == "awq" or m.get("extras") != want_extras:
            continue
        diffs: list[str] = []
        if m.get("steps") is not None and int(m["steps"]) != steps:
            diffs.append(f"steps: cache {m['steps']} vs {steps}")
        if m.get("cfg") is not None and float(m["cfg"]) != cfg_val:
            diffs.append(f"cfg: cache {m['cfg']} vs {cfg_val}")
        if m.get("resolution") is not None:
            try:
                cache_rk = canonical_resolution_key(
                    m.get("resolution"),
                    m.get("aspect_ratios"),
                    multiple=m.get("resolution_multiple"),
                )
                cache_rd = format_resolution_display(
                    m.get("resolution"),
                    m.get("aspect_ratios"),
                    multiple=m.get("resolution_multiple"),
                )
            except ValueError:
                cache_rk = str(m.get("resolution"))
                cache_rd = f"{m.get('resolution')}px"
            if cache_rk != want_res_key:
                diffs.append(f"res: cache {cache_rd} vs {want_res_disp}")
        if m.get("sampler") and str(m["sampler"]) != sampler:
            diffs.append(f"sampler: cache {m['sampler']} vs {sampler}")
        if m.get("scheduler") and str(m["scheduler"]) != scheduler:
            diffs.append(f"scheduler: cache {m['scheduler']} vs {scheduler}")
        if m.get("seed") is not None and int(m["seed"]) != seed:
            diffs.append(f"seed: cache {m['seed']} vs {seed}")
        if str(m.get("negative") or "") != negative:
            diffs.append("negative prompt differs")
        m_clip = m.get("clip") if isinstance(m.get("clip"), dict) else {}
        if clip_rec and (
            m_clip.get("name") != clip_rec.get("name") or m_clip.get("type") != clip_rec.get("type")
        ):
            diffs.append(f"clip: cache {m_clip.get('name')} vs {clip_rec.get('name')}")
        m_cd = str(m.get("compute_dtype") or "auto")
        if m_cd != compute_dtype:
            diffs.append(f"compute_dtype: cache {m_cd} vs {compute_dtype}")
        if not _bundle_dtype_matches(m, want_hessian_dtype):
            diffs.append(f"hessian_dtype: cache {m.get('dtype')} vs {want_hessian_dtype}")
        m_hb = m.get("hessian_block")
        if m_hb != want_hessian_block:
            diffs.append(f"hessian_block: cache {m_hb or 'full'} vs {want_hessian_block or 'full'}")
        try:
            m_frames = normalize_frames(m.get("frames"))
        except ValueError:
            m_frames = None
        if m_frames != want_frames:
            diffs.append(
                f"frames: cache {f'{m_frames}f' if m_frames else 'image'} vs "
                f"{f'{want_frames}f' if want_frames else 'image'}"
            )
        cov = covered_prompt_hashes(m) or (
            m.get("prompt_hashes") if isinstance(m.get("prompt_hashes"), list) else []
        )
        overlap = sum((Counter(cov) & want_set).values()) if cov else 0
        if (not diffs and len(cov) != len(run_hashes)) or (cov and overlap < len(run_hashes)):
            diffs.append(
                f"prompts: {overlap}/{len(run_hashes)} overlap (cache has {m.get('n_prompts', len(cov))})"
            )
        if not diffs:
            diffs.append("different prompt set or arch")
        score = len(diffs) * 100 - overlap
        same_model_bundles.append((
            score,
            {
                "file": p.name,
                "n_prompts": m.get("n_prompts"),
                "layers": len(m.get("layers") or ()),
                "diffs": diffs[:4],
                "apply_settings": _build_apply_settings(m, known_presets),
            },
        ))
    same_model_bundles.sort(key=lambda x: x[0])
    return len(same_model_bundles), (same_model_bundles[0][1] if same_model_bundles else None)


def check_hessian_cache(cfg: BridgeConfig, payload: dict) -> dict[str, Any]:
    """Predict whether the current Quantize config + checkpoint will hit `hessians_dir` (zero torch)."""
    root_str = str(cfg.repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from ditquant import paths as pathsmod
    from ditquant import selection
    from ditquant.safetensors_meta import (
        arch_hash16,
        hessian_exact_key,
        hessian_settings_key,
        hessian_settings_parts,
        prompt_hash16,
        prompts_hash16,
        sha16_cached_or_background,
        shapes_signature16,
    )

    config_name = str(payload.get("config") or "")
    cfg_path = resolve_config(cfg, config_name) if config_name else None
    cfg_text = payload.get("config_text") if isinstance(payload.get("config_text"), str) else None
    suffix = Path(config_name or "config.yaml").suffix or ".yaml"
    if cfg_text is None and cfg_path is not None:
        try:
            cfg_text = cfg_path.read_text(encoding="utf-8")
            suffix = cfg_path.suffix or suffix
        except OSError:
            cfg_text = None
    if not cfg_text:
        return {"status": "none", "reason": "no config loaded"}

    udir = effective_user_dir(cfg)
    info = inspect_config_text(cfg.repo_root, cfg_text, suffix, config_path=cfg_path, user_dir=udir)
    if not info.get("ok"):
        return {"status": "none", "reason": "config has parse errors"}

    flags = dict(payload.get("flags") or {})
    eff_algo = str(flags.get("algorithm") or info.get("algorithm") or "rtn")
    eff_cal = dict(info.get("calibration_effective") or {})
    eff_mode = str(flags.get("mode") or eff_cal.get("mode") or "global")
    needs_hessian = bool(info.get("needs_hessian")) or (eff_algo != "rtn") or bool(flags.get("calibrate_only"))
    if not needs_hessian:
        return {"status": "none", "reason": "RTN does not use Hessian bundles"}
    if eff_mode == "sequential":
        return {"status": "none", "reason": "sequential mode computes Hessians per-block on the fly"}

    srcs = payload.get("src") or []
    if isinstance(srcs, str):
        srcs = [srcs]
    src_path = resolve_model_path(cfg, str(srcs[0]), config_name) if srcs else None
    if src_path is None or not src_path.is_file():
        return {"status": "none", "reason": "select a source model to check Hessian cache"}

    hdir_raw = str(flags.get("hessian_dir") or eff_cal.get("hessian_dir") or "").strip()
    hdir = Path(hdir_raw).expanduser().resolve() if hdir_raw else effective_hessians_dir(cfg)

    header = _read_safetensors_header(src_path)
    base_targets: dict[str, tuple[int, ...]] = {}
    for key, tinfo in header.items():
        if key == "__metadata__" or not isinstance(tinfo, dict) or not key.endswith(".weight"):
            continue
        layer = key[: -len(".weight")]
        shape = tuple(int(d) for d in (tinfo.get("shape") or ()))
        if selection.rejected(layer, shape) is None:
            base_targets[layer] = shape
    arch = arch_hash16(base_targets)
    base_layer_count = len(base_targets)
    active_base, extra_targets = _split_calibrated_targets(header, info.get("raw"), eff_algo, base_targets)
    calibrate_only = bool(flags.get("calibrate_only"))
    if not active_base and not extra_targets and not calibrate_only:
        return {"status": "none", "reason": "no calibrated layers matched"}
    need_base = bool(active_base) or (calibrate_only and not extra_targets)
    extras_sig = shapes_signature16(extra_targets) if extra_targets else None

    prompt_text = payload.get("prompt_text") if isinstance(payload.get("prompt_text"), str) else None
    prompts_arg = flags.get("prompts") or eff_cal.get("prompts")
    max_p = eff_cal.get("max_prompts") if isinstance(eff_cal.get("max_prompts"), int) else None
    prompts = _load_prompt_lines(
        cfg.repo_root,
        str(prompts_arg) if prompts_arg else None,
        prompt_text=prompt_text,
        config_path=cfg_path,
        max_prompts=max_p,
        user_dir=udir,
    )
    run_hashes = [prompt_hash16(p) for p in prompts]
    prompts_hash = prompts_hash16(prompts)

    # Fast-path: check hdir headers before hashing multi-GB checkpoints.
    # If hdir has no non-AWQ bundle matching this file's name or byte size,
    # return "miss" immediately (<2 ms) with zero multi-GB SHA-256 disk reads.
    candidate_bundles: list[tuple[Path, dict[str, Any]]] = []
    if hdir.is_dir():
        try:
            src_size = int(src_path.stat().st_size)
        except OSError:
            src_size = -1
        for p in sorted(hdir.glob("*.safetensors")):
            if p.name.endswith("-awq.safetensors"):
                continue
            m = _read_hessian_manifest(p)
            if not m or m.get("kind") == "awq":
                continue
            if m.get("extras"):
                if m.get("extras") != extras_sig:
                    continue
            elif not need_base:
                continue
            src_meta = m.get("source") if isinstance(m.get("source"), dict) else {}
            m_name = src_meta.get("name")
            m_bytes = src_meta.get("bytes")
            if (m_bytes is None and m_name is None) or m_bytes == src_size or m_name == src_path.name:
                candidate_bundles.append((p, m))
    if not candidate_bundles:
        return {
            "status": "miss",
            "matched_file": None,
            "covered_prompts": 0,
            "total_prompts": len(run_hashes),
            "missing_prompts": len(run_hashes),
            "bundle_layers": 0,
            "base_layers": base_layer_count,
            "overlay_layers": len(extra_targets),
            "settings_key": "",
            "exact_key": "",
            "hessian_dir": str(hdir),
            "same_model_count": 0,
            "closest": None,
        }

    # Resolve source & CLIP SHA-16 via shared `_sha_index.json` (singleflight bg hash for >64 MiB).
    sha_dir = effective_compare_cache_dir(cfg)
    source_sha, src_hashing = sha16_cached_or_background(src_path, sha_dir)

    # Resolve CLIP identity identically to `calibration._clip_identity` (runtime flags override YAML)
    clip_cfg = dict(eff_cal.get("clip") or {}) if isinstance(eff_cal.get("clip"), dict) else {}
    if flags.get("clip"):
        clip_cfg["path"] = str(flags["clip"]).strip()
    if flags.get("clip_type"):
        clip_cfg["type"] = str(flags["clip_type"]).strip()
    clip_rec: dict[str, Any] | None = None
    clip_hashing = False
    if clip_cfg.get("path"):
        cpath: str | Path = str(clip_cfg["path"])
        try:
            cpath = pathsmod.resolve_model(cpath, cfg.comfyui, "clip", eff_cal.get("folders"))
        except FileNotFoundError:
            pass
        cp = Path(cpath)
        if cp.is_file():
            csha, clip_hashing = sha16_cached_or_background(cp, sha_dir)
            if csha is not None:
                clip_rec = {
                    "name": cp.name,
                    "bytes": cp.stat().st_size,
                    "sha256_16": csha,
                    "type": str(clip_cfg.get("type") or "stable_diffusion"),
                }
        else:
            clip_rec = {"name": cp.name, "type": str(clip_cfg.get("type") or "stable_diffusion")}

    if src_hashing or clip_hashing or source_sha is None:
        return {
            "status": "hashing",
            "matched_file": None,
            "covered_prompts": 0,
            "total_prompts": len(run_hashes),
            "missing_prompts": len(run_hashes),
            "bundle_layers": 0,
            "base_layers": base_layer_count,
            "overlay_layers": len(extra_targets),
            "settings_key": "",
            "exact_key": "",
            "hessian_dir": str(hdir),
            "same_model_count": len(candidate_bundles),
            "closest": None,
        }

    from ditquant.safetensors_meta import (
        canonical_resolution_key,
        format_resolution_display,
        normalize_resolution_multiple,
        parse_aspect_ratios_arg,
        parse_resolutions_arg,
        prompt_hashes_for_buckets,
        resolution_buckets,
    )

    steps = int(flags.get("calib_steps") or eff_cal.get("steps") or 8)
    raw_res = flags.get("calib_resolution") or eff_cal.get("resolution") or 1024
    raw_ratios = flags.get("calib_ratios") or eff_cal.get("aspect_ratios")
    raw_mult = flags.get("calib_multiple") or eff_cal.get("resolution_multiple")
    try:
        resolution = parse_resolutions_arg(raw_res) if isinstance(raw_res, str) else raw_res
        aspect_ratios = parse_aspect_ratios_arg(raw_ratios) if isinstance(raw_ratios, str) else raw_ratios
        want_res_mult = normalize_resolution_multiple(raw_mult)
        want_res_key = canonical_resolution_key(resolution, aspect_ratios, multiple=want_res_mult)
        want_res_disp = format_resolution_display(resolution, aspect_ratios, multiple=want_res_mult)
        buckets = resolution_buckets(resolution, aspect_ratios, multiple=want_res_mult)
    except ValueError:
        resolution = 1024
        aspect_ratios = None
        want_res_mult = 64
        want_res_key = "1024"
        want_res_disp = "1024px"
        buckets = [(1024, 1024)]
    run_hashes = prompt_hashes_for_buckets(prompts, buckets)
    cfg_val = float(eff_cal.get("cfg") if eff_cal.get("cfg") is not None else 5.0)
    seed = int(eff_cal.get("seed") if eff_cal.get("seed") is not None else 39)
    sampler = str(eff_cal.get("sampler") or "euler")
    scheduler = str(eff_cal.get("scheduler") or "simple")
    negative = str(eff_cal.get("negative") or "")
    compute_dtype = str(flags.get("compute_dtype") or eff_cal.get("compute_dtype") or "auto")
    want_hessian_dtype = str(flags.get("hessian_dtype") or eff_cal.get("hessian_dtype") or "fp32")
    if want_hessian_dtype == "fp16":
        want_hessian_dtype = "corr16"
    from ditquant.safetensors_meta import normalize_frames, normalize_hessian_block

    raw_hb = flags.get("hessian_block") if "hessian_block" in flags and flags.get("hessian_block") not in (None, "") else eff_cal.get("hessian_block")
    try:
        want_hessian_block = normalize_hessian_block(raw_hb)
    except ValueError:
        want_hessian_block = None

    raw_fr = flags.get("calib_frames") if "calib_frames" in flags and flags.get("calib_frames") not in (None, "") else eff_cal.get("frames")
    try:
        want_frames = normalize_frames(raw_fr)
    except ValueError:
        want_frames = None

    parts = hessian_settings_parts(
        source_sha,
        arch,
        clip_rec,
        steps,
        resolution,
        cfg_val,
        seed,
        sampler,
        scheduler,
        negative,
        compute_dtype,
        aspect_ratios=aspect_ratios,
        hessian_block=want_hessian_block,
        frames=want_frames,
        resolution_multiple=want_res_mult,
    )
    settings_key = hessian_settings_key(parts)
    exact_key = hessian_exact_key(parts, prompts_hash)

    base_res = (
        _check_bundle_family(
            hdir,
            source_sha,
            settings_key,
            exact_key,
            parts,
            prompts,
            run_hashes,
            extras_sig=None,
            base_layer_count=base_layer_count,
            want_dtype=want_hessian_dtype,
            buckets=buckets,
        )
        if need_base
        else None
    )
    ov_res = (
        _check_bundle_family(
            hdir,
            source_sha,
            settings_key,
            exact_key,
            parts,
            prompts,
            run_hashes,
            extras_sig=extras_sig,
            base_layer_count=len(extra_targets),
            want_dtype=want_hessian_dtype,
            buckets=buckets,
        )
        if extras_sig
        else None
    )

    known_presets = _known_prompt_presets_by_hashes(cfg) if hdir.is_dir() else []
    want_extras = None if need_base else extras_sig
    best_cached = _find_best_cached_bundle(hdir, source_sha, want_extras, known_presets)

    if base_res is None and need_base and not calibrate_only and want_hessian_block is not None:
        base_res = _find_projected_bundle_hit(
            hdir,
            source_sha,
            arch,
            clip_rec,
            steps=steps,
            resolution=resolution,
            aspect_ratios=aspect_ratios,
            resolution_multiple=want_res_mult,
            frames=want_frames,
            cfg_val=cfg_val,
            seed=seed,
            sampler=sampler,
            scheduler=scheduler,
            negative=negative,
            compute_dtype=compute_dtype,
            want_hessian_block=want_hessian_block,
            want_hessian_dtype=want_hessian_dtype,
            prompts=prompts,
            prompts_hash=prompts_hash,
            run_hashes=run_hashes,
            base_layer_count=base_layer_count,
            buckets=buckets,
        )

    if not need_base and extras_sig and ov_res is not None:
        ov_res["overlay_layers"] = len(extra_targets)
        ov_res["overlay_status"] = ov_res["status"]
        ov_res["overlay_file"] = ov_res["matched_file"]
        ov_res["overlay_only"] = True
        ov_res["best_cached"] = best_cached
        return ov_res

    if base_res is not None:
        base_res["overlay_layers"] = len(extra_targets)
        base_res["best_cached"] = best_cached
        if extras_sig:
            ov_status = ov_res["status"] if ov_res is not None else "miss"
            base_res["overlay_status"] = ov_status
            if ov_res is not None:
                base_res["overlay_file"] = ov_res["matched_file"]
            if base_res["status"] in ("exact", "cumulative", "merged", "projected") and ov_status not in ("exact", "cumulative", "merged", "projected"):
                base_res["overlay_miss"] = True
                base_res["status"] = "partial"
                base_res["missing_prompts"] = ov_res["missing_prompts"] if ov_res is not None else len(run_hashes)
        return base_res

    same_model_count, closest = _diagnose_cache_miss(
        hdir,
        source_sha,
        want_extras,
        steps=steps,
        cfg_val=cfg_val,
        want_res_key=want_res_key,
        want_res_disp=want_res_disp,
        want_frames=want_frames,
        sampler=sampler,
        scheduler=scheduler,
        seed=seed,
        negative=negative,
        clip_rec=clip_rec,
        compute_dtype=compute_dtype,
        want_hessian_dtype=want_hessian_dtype,
        want_hessian_block=want_hessian_block,
        run_hashes=run_hashes,
        known_presets=known_presets,
    )
    return {
        "status": "miss",
        "matched_file": None,
        "covered_prompts": 0,
        "total_prompts": len(run_hashes),
        "missing_prompts": len(run_hashes),
        "bundle_layers": 0,
        "base_layers": base_layer_count,
        "overlay_layers": len(extra_targets),
        "settings_key": settings_key,
        "exact_key": exact_key,
        "hessian_dir": str(hdir),
        "same_model_count": same_model_count,
        "closest": closest,
        "best_cached": best_cached,
    }


def list_hessian_bundles(cfg: BridgeConfig) -> dict[str, Any]:
    """List cached Hessian `.safetensors` bundles under `effective_hessians_dir(cfg)`."""
    base = effective_hessians_dir(cfg)
    known_presets = _known_prompt_presets_by_hashes(cfg)
    files: list[dict[str, Any]] = []
    total_bytes = 0
    if base.is_dir():
        for rel in iter_matching(base, ("*.safetensors",)):
            p = base / rel
            try:
                st = p.stat()
            except OSError:
                continue
            size = int(st.st_size)
            total_bytes += size
            m = _read_hessian_manifest(p)
            src = m.get("source") if isinstance(m.get("source"), dict) else {}
            layers = m.get("layers") if isinstance(m.get("layers"), list) else []
            phs = m.get("prompt_hashes") if isinstance(m.get("prompt_hashes"), list) else None
            b_buckets = None
            if m.get("resolution") is not None:
                try:
                    from ditquant.safetensors_meta import resolution_buckets

                    b_buckets = resolution_buckets(
                        m.get("resolution"),
                        m.get("aspect_ratios"),
                        multiple=m.get("resolution_multiple"),
                    )
                except ValueError:
                    b_buckets = None
            preset = _identify_prompt_preset(phs, known_presets, buckets=b_buckets)
            files.append({
                "name": rel,
                "size_bytes": size,
                "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime)),
                "mtime_ts": float(st.st_mtime),
                "model": str(src.get("name") or ""),
                "n_prompts": m.get("n_prompts"),
                "steps": m.get("steps"),
                "cfg": m.get("cfg"),
                "resolution": m.get("resolution"),
                "aspect_ratios": m.get("aspect_ratios"),
                "frames": m.get("frames"),
                "sampler": str(m.get("sampler") or ""),
                "dtype": str(m.get("dtype") or ""),
                "hessian_block": m.get("hessian_block"),
                "layers": len(layers) if layers else None,
                "is_cumulative": rel.endswith("-cum.safetensors"),
                "is_overlay": bool(m.get("extras")),
                "is_awq": bool(m.get("kind") == "awq" or rel.endswith("-awq.safetensors")),
                "prompt_preset": preset,
            })
    files.sort(key=lambda it: it["mtime_ts"], reverse=True)
    for it in files:
        it.pop("mtime_ts", None)
    return {
        "dir": str(base),
        "count": len(files),
        "total_bytes": total_bytes,
        "files": files,
    }


def delete_hessian_bundles(
    cfg: BridgeConfig,
    names: list[str] | None = None,
    *,
    delete_all: bool = False,
) -> dict[str, Any]:
    """Safely delete selected or all Hessian bundles under `effective_hessians_dir(cfg)`."""
    base = effective_hessians_dir(cfg)
    targets = iter_matching(base, ("*.safetensors",)) if delete_all else [str(n or "").strip() for n in (names or [])]
    deleted: list[str] = []
    errors: list[str] = []
    freed_bytes = 0
    for rel in targets:
        if not rel or not rel.lower().endswith(".safetensors"):
            errors.append(f"invalid hessian bundle name: {rel!r}")
            continue
        p = resolve_under(base, rel)
        if p is None or not p.is_file():
            errors.append(f"{rel}: not found")
            continue
        try:
            sz = int(p.stat().st_size)
            p.unlink()
            deleted.append(rel)
            freed_bytes += sz
        except OSError as exc:
            errors.append(f"{rel}: {exc}")
    if delete_all and base.is_dir():
        for amax_p in base.glob("*-amax.json"):
            try:
                sz = int(amax_p.stat().st_size)
                amax_p.unlink()
                freed_bytes += sz
            except OSError:
                pass
    return {
        "ok": len(errors) == 0,
        "deleted": deleted,
        "freed_bytes": freed_bytes,
        "errors": errors,
    }
