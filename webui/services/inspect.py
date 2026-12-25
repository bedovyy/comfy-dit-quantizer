"""Torch-free safetensors Layer Tree inspection and Hessian cache preview/cleanup."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any

from .config_cli import _config_calibration_hint, _parse_yaml_or_json, inspect_config_text
from .env import (
    BridgeConfig,
    effective_hessians_dir,
    effective_user_dir,
    iter_matching,
    list_prompts,
    preset_asset_dir,
    resolve_config,
    resolve_model_path,
    resolve_prompt_file,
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
    try:
        with open(realpath, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return {}
            (length,) = struct.unpack("<Q", raw_len)
            if length <= 0 or length > 128 * 1024 * 1024:
                return {}
            header = json.loads(f.read(length))
        return header if isinstance(header, dict) else {}
    except (OSError, struct.error, ValueError):
        return {}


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
            if rej in ("denylist", "not-in-indexed-block"):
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
        return inspect_models.compare_checkpoints(ref_path, paths, all_tensors=bool(all_tensors))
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
    return hashlib.sha256(text.encode()).hexdigest()[:16]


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
    if prompt_text is not None:
        raw_text = prompt_text
    else:
        root_str = str(repo_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        from ditquant.sample_input import resolve_prompts_path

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
        ln.strip()
        for ln in raw_text.splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if max_prompts is not None and isinstance(max_prompts, int) and max_prompts > 0:
        lines = lines[:max_prompts]
    return lines


def _known_prompt_presets_by_hashes(cfg: BridgeConfig) -> list[tuple[str, list[str]]]:
    """Map every user & built-in prompt preset to its per-line prompt hashes."""
    udir = effective_user_dir(cfg)
    out: list[tuple[str, list[str]]] = []
    ubase = user_asset_dir(cfg, "prompts")
    for name in iter_matching(ubase, ("*.txt",)):
        lines = _load_prompt_lines(cfg.repo_root, str(ubase / name), user_dir=udir)
        if lines:
            out.append((f"user/{name}", [_prompt_hash16(p) for p in lines]))
    pbase = preset_asset_dir(cfg, "prompts")
    for name in iter_matching(pbase, ("*.txt",)):
        lines = _load_prompt_lines(cfg.repo_root, str(pbase / name), user_dir=udir)
        if lines:
            out.append((name, [_prompt_hash16(p) for p in lines]))
    return out


def _identify_prompt_preset(
    prompt_hashes: list[str] | None, known: list[tuple[str, list[str]]]
) -> str:
    if not prompt_hashes:
        return ""
    want = Counter(prompt_hashes)
    n = len(prompt_hashes)
    for name, phs in known:
        if len(phs) == n and Counter(phs) == want:
            return name
        if len(phs) > n and phs[:n] == prompt_hashes:
            return f"{name}[:{n}]"
    return ""


def _hessian_settings_parts(
    source_sha: str,
    arch: str,
    clip_rec: dict | None,
    steps: int,
    resolution: int,
    cfg_val: float,
    seed: int,
    sampler: str,
    scheduler: str,
    negative: str,
    compute_dtype: str,
) -> list[str]:
    clip = clip_rec or {}
    parts = [
        source_sha,
        arch,
        str(clip.get("sha256_16") or clip.get("name") or "-"),
        str(clip.get("type") or "-"),
        str(int(steps)),
        str(int(resolution)),
        str(float(cfg_val)),
        str(int(seed)),
        str(sampler),
        str(scheduler),
        str(negative or ""),
    ]
    if compute_dtype and compute_dtype != "auto":
        parts.append(f"compute={compute_dtype}")
    return parts


def _settings_key_from_manifest(meta: dict[str, Any]) -> str | None:
    try:
        src_sha = (meta.get("source") or {}).get("sha256_16")
        arch = meta.get("arch")
        if not src_sha or not arch:
            return None
        parts = _hessian_settings_parts(
            src_sha,
            arch,
            meta.get("clip") if isinstance(meta.get("clip"), dict) else None,
            int(meta["steps"]),
            int(meta["resolution"]),
            float(meta["cfg"]),
            int(meta["seed"]),
            str(meta["sampler"]),
            str(meta["scheduler"]),
            str(meta.get("negative", "") or ""),
            str(meta.get("compute_dtype", "auto")),
        )
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]
    except (KeyError, TypeError, ValueError):
        return None


def _covered_hashes_from_manifest(meta: dict[str, Any]) -> list[str] | None:
    hashes = meta.get("prompt_hashes")
    if isinstance(hashes, list) and all(isinstance(h, str) for h in hashes):
        hhash = hashlib.sha256("\n".join(hashes).encode()).hexdigest()[:16]
        if meta.get("prompts") == hhash:
            return hashes
    return None


def check_hessian_cache(cfg: BridgeConfig, payload: dict) -> dict[str, Any]:
    """Predict whether the current Quantize config + checkpoint will hit `hessians_dir` (zero torch)."""
    root_str = str(cfg.repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from ditquant import paths as pathsmod
    from ditquant import provenance, selection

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
    blob = "\n".join(f"{layer}:{','.join(str(d) for d in dims)}" for layer, dims in sorted(base_targets.items()))
    sig16 = hashlib.sha256(blob.encode()).hexdigest()[:16]
    arch = hashlib.sha256(f"rules-1\n{sig16}".encode()).hexdigest()[:16]
    source_sha = provenance.file_sha16(src_path)

    # Resolve CLIP identity identically to `calibration._clip_identity`
    clip_cfg = eff_cal.get("clip") if isinstance(eff_cal.get("clip"), dict) else {}
    clip_rec: dict[str, Any] | None = None
    if clip_cfg.get("path"):
        cpath: str | Path = str(clip_cfg["path"])
        try:
            cpath = pathsmod.resolve_model(cpath, cfg.comfyui, "clip", eff_cal.get("folders"))
        except FileNotFoundError:
            pass
        clip_rec = dict(provenance._file(cpath) or {})
        clip_rec["type"] = str(clip_cfg.get("type") or "stable_diffusion")

    steps = int(flags.get("calib_steps") or eff_cal.get("steps") or 30)
    resolution = int(flags.get("calib_resolution") or eff_cal.get("resolution") or 1024)
    cfg_val = float(eff_cal.get("cfg") if eff_cal.get("cfg") is not None else 5.0)
    seed = int(eff_cal.get("seed") if eff_cal.get("seed") is not None else 39)
    sampler = str(eff_cal.get("sampler") or "euler")
    scheduler = str(eff_cal.get("scheduler") or "simple")
    negative = str(eff_cal.get("negative") or "")
    compute_dtype = str(flags.get("compute_dtype") or eff_cal.get("compute_dtype") or "auto")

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
    run_hashes = [_prompt_hash16(p) for p in prompts]
    prompts_hash = hashlib.sha256("\n".join(prompts).encode()).hexdigest()[:16]

    parts = _hessian_settings_parts(
        source_sha, arch, clip_rec, steps, resolution, cfg_val, seed, sampler, scheduler, negative, compute_dtype
    )
    settings_key = hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]
    exact_key = hashlib.sha256("|".join(parts + [prompts_hash]).encode()).hexdigest()[:12]

    exact_file = hdir / f"{source_sha}-{exact_key}.safetensors"
    cum_file = hdir / f"{source_sha}-{settings_key}-cum.safetensors"
    base_layer_count = len(base_targets)

    # 1. Exact bundle check
    if exact_file.is_file():
        m = _read_hessian_manifest(exact_file)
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

    # 2. Cumulative bundle check
    if cum_file.is_file():
        m = _read_hessian_manifest(cum_file)
        cov = _covered_hashes_from_manifest(m)
        blayers = len(m.get("layers") or ())
        if cov is not None:
            left = Counter(cov)
            missing_cnt = 0
            for h in run_hashes:
                if left[h] > 0:
                    left[h] -= 1
                else:
                    missing_cnt += 1
            if not any(left.values()):
                covered_cnt = len(run_hashes) - missing_cnt
                return {
                    "status": "cumulative" if missing_cnt == 0 else "partial",
                    "matched_file": cum_file.name,
                    "covered_prompts": covered_cnt,
                    "total_prompts": len(run_hashes),
                    "missing_prompts": missing_cnt,
                    "bundle_layers": blayers,
                    "base_layers": base_layer_count,
                    "partial_layers": bool(blayers and blayers < base_layer_count),
                    "settings_key": settings_key,
                    "exact_key": exact_key,
                    "hessian_dir": str(hdir),
                }

    # 3. Miss — inspect existing bundles for the same source checkpoint to explain why!
    same_model_bundles: list[tuple[int, dict[str, Any]]] = []
    if hdir.is_dir():
        want_set = Counter(run_hashes)
        for p in sorted(hdir.glob(f"{source_sha}-*.safetensors")):
            if p.name.endswith("-awq.safetensors"):
                continue
            m = _read_hessian_manifest(p)
            if not m or m.get("extras") or m.get("kind") == "awq":
                continue
            diffs: list[str] = []
            if m.get("steps") is not None and int(m["steps"]) != steps:
                diffs.append(f"steps: cache {m['steps']} vs {steps}")
            if m.get("cfg") is not None and float(m["cfg"]) != cfg_val:
                diffs.append(f"cfg: cache {m['cfg']} vs {cfg_val}")
            if m.get("resolution") is not None and int(m["resolution"]) != resolution:
                diffs.append(f"res: cache {m['resolution']} vs {resolution}")
            if m.get("sampler") and str(m["sampler"]) != sampler:
                diffs.append(f"sampler: cache {m['sampler']} vs {sampler}")
            if m.get("scheduler") and str(m["scheduler"]) != scheduler:
                diffs.append(f"scheduler: cache {m['scheduler']} vs {scheduler}")
            if m.get("seed") is not None and int(m["seed"]) != seed:
                diffs.append(f"seed: cache {m['seed']} vs {seed}")
            if str(m.get("negative") or "") != negative:
                diffs.append("negative prompt differs")
            m_clip = m.get("clip") if isinstance(m.get("clip"), dict) else {}
            if clip_rec and (m_clip.get("name") != clip_rec.get("name") or m_clip.get("type") != clip_rec.get("type")):
                diffs.append(f"clip: cache {m_clip.get('name')} vs {clip_rec.get('name')}")
            m_cd = str(m.get("compute_dtype") or "auto")
            if m_cd != compute_dtype:
                diffs.append(f"compute_dtype: cache {m_cd} vs {compute_dtype}")
            cov = _covered_hashes_from_manifest(m) or (m.get("prompt_hashes") if isinstance(m.get("prompt_hashes"), list) else [])
            overlap = sum((Counter(cov) & want_set).values()) if cov else 0
            if not diffs and len(cov) != len(run_hashes) or (cov and overlap < len(run_hashes)):
                diffs.append(f"prompts: {overlap}/{len(run_hashes)} overlap (cache has {m.get('n_prompts', len(cov))})")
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
                },
            ))
    same_model_bundles.sort(key=lambda x: x[0])
    return {
        "status": "miss",
        "matched_file": None,
        "covered_prompts": 0,
        "total_prompts": len(run_hashes),
        "missing_prompts": len(run_hashes),
        "bundle_layers": 0,
        "base_layers": base_layer_count,
        "settings_key": settings_key,
        "exact_key": exact_key,
        "hessian_dir": str(hdir),
        "same_model_count": len(same_model_bundles),
        "closest": same_model_bundles[0][1] if same_model_bundles else None,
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
            preset = _identify_prompt_preset(phs, known_presets)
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
                "sampler": str(m.get("sampler") or ""),
                "dtype": str(m.get("dtype") or ""),
                "layers": len(layers) if layers else None,
                "is_cumulative": rel.endswith("-cum.safetensors"),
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
    return {
        "ok": len(errors) == 0,
        "deleted": deleted,
        "freed_bytes": freed_bytes,
        "errors": errors,
    }
