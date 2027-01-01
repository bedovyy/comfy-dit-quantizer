"""Saved comparison runs, images, deletion, and shared compare_cache helpers."""
from __future__ import annotations

import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from .env import BridgeConfig, effective_compare_cache_dir, resolve_under


def _compare_cache_mod(cfg: BridgeConfig):
    root_str = str(cfg.repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from tools import compare_cache as cc

    return cc



# ---------------------------------------------------------------------------
# Compare runs / results / images (supports flat `<run>.json` + `<run>.images/`
# and nested `<run>/results.json` + `<run>/images/`)
# ---------------------------------------------------------------------------
def _find_compare_json(cfg: BridgeConfig, name: str) -> Path | None:
    if not name:
        return None
    flat = resolve_under(cfg.results_dir, f"{name}.json")
    if flat is not None and flat.is_file():
        return flat
    nested = resolve_under(cfg.results_dir, f"{name}/results.json")
    if nested is not None and nested.is_file():
        return nested
    return None


_AUTO_RUN_RE = re.compile(r"^\d{8}-\d{6}-")


def _short_cand_label(cand_name: str, ref_stem: str) -> str:
    """Trim redundant `<ref_stem>-` prefix from quantized candidate labels."""
    if not ref_stem or cand_name == ref_stem:
        return cand_name
    for sep in ("-", "_", "."):
        pref = ref_stem + sep
        if cand_name.startswith(pref) and len(cand_name) > len(pref) + 1:
            return cand_name[len(pref):]
    return cand_name


def _run_sort_ts(created: Any, mtime: float) -> float:
    """Resolve a comparable epoch timestamp from `created` ISO string, else file `mtime`."""
    if isinstance(created, str) and created.strip():
        try:
            return datetime.fromisoformat(created.strip().replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    return mtime


def list_compare_runs(cfg: BridgeConfig) -> list[dict[str, Any]]:
    base = cfg.results_dir
    if not base.is_dir():
        return []
    entries: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for f in sorted(base.glob("*.json"), key=lambda q: q.name, reverse=True):
        entries.append((f.stem, f))
        seen.add(f.stem)
    for d in sorted(base.iterdir(), key=lambda q: q.name, reverse=True):
        if d.is_dir() and d.name not in seen and (d / "results.json").is_file():
            entries.append((d.name, d / "results.json"))

    runs: list[dict[str, Any]] = []
    for run_name, f in entries:
        try:
            mtime = f.stat().st_mtime
            obj = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        imgs = obj.get("images") or {}
        img_count = sum(
            len(files)
            for by_sample in imgs.values()
            if isinstance(by_sample, dict)
            for files in by_sample.values()
            if isinstance(files, list)
        )
        raw_models = obj.get("models") or []
        models = [m.get("name") if isinstance(m, dict) else str(m) for m in raw_models]
        ref_obj = raw_models[0] if raw_models and isinstance(raw_models[0], dict) else {}
        ref_stem = (
            Path(str(ref_obj.get("path") or "")).stem
            if ref_obj.get("path")
            else str(obj.get("reference") or (models[0] if models else ""))
        )
        cand_raw = models[1:] if len(models) > 1 else []
        cand_labels = [_short_cand_label(c, ref_stem) for c in cand_raw]
        is_auto = bool(_AUTO_RUN_RE.match(run_name))
        if is_auto and ref_stem:
            display_title = f"{ref_stem} · {len(cand_raw)} cand" if cand_raw else ref_stem
        else:
            display_title = run_name
        runs.append({
            "name": run_name,
            "display_title": display_title,
            "ref_label": ref_stem,
            "cand_labels": cand_labels,
            "created": obj.get("created"),
            "mtime": mtime,
            "reference": obj.get("reference"),
            "models": models,
            "sample_count": len(obj.get("samples") or []),
            "summary": obj.get("summary") or [],
            "pixel_summary": obj.get("pixel_summary") or [],
            "has_images": bool(img_count),
            "image_count": img_count,
            "sampling_sec_per_img": obj.get("sampling_sec_per_img") or {},
        })
    runs.sort(key=lambda r: (_run_sort_ts(r.get("created"), r.get("mtime") or 0.0), r["name"]), reverse=True)
    return runs


def load_compare_result(cfg: BridgeConfig, name: str) -> tuple[dict | None, str | None]:
    p = _find_compare_json(cfg, name)
    if p is None:
        return None, "result not found"
    try:
        return json.loads(p.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"unreadable result: {exc}"


_COMPARE_IMAGE_EXTS = (".png", ".webp", ".mp4")


def resolve_compare_image(cfg: BridgeConfig, run: str, file: str) -> Path | None:
    if not file:
        return None
    cache_p = resolve_under(effective_compare_cache_dir(cfg), file)
    if cache_p is not None and cache_p.suffix.lower() in _COMPARE_IMAGE_EXTS and cache_p.is_file():
        return cache_p
    if not run:
        return None
    for rel in (f"{run}.images/{file}", f"{run}/images/{file}"):
        p = resolve_under(cfg.results_dir, rel)
        if p is not None and p.suffix.lower() in _COMPARE_IMAGE_EXTS and p.is_file():
            return p
    return None


def preview_delete_compare_runs(cfg: BridgeConfig, names: list[str]) -> dict[str, Any]:
    """Compute cache files that will drop to refcount 0 if *names* are deleted."""
    cc = _compare_cache_mod(cfg)
    clean = [str(n or "").strip() for n in names if str(n or "").strip()]
    return cc.preview_delete_orphans(cfg.results_dir, effective_compare_cache_dir(cfg), clean)


def delete_compare_runs(
    cfg: BridgeConfig,
    names: list[str],
    *,
    delete_orphans: bool = False,
) -> dict[str, Any]:
    """Safely delete one or more saved comparison runs (+ optional newly orphaned cache files)."""
    cc = _compare_cache_mod(cfg)
    cache_dir = effective_compare_cache_dir(cfg)
    clean_names: list[str] = []
    deleted: list[str] = []
    errors: list[str] = []
    for raw_name in names:
        name = str(raw_name or "").strip()
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            errors.append(f"invalid run name: {raw_name!r}")
            continue
        clean_names.append(name)

    candidate_refs: set[str] = set()
    if delete_orphans and clean_names:
        run_to_refs, _, _ = cc.collect_results_refs(cfg.results_dir)
        for name in clean_names:
            candidate_refs |= run_to_refs.get(name, set())

    for name in clean_names:
        removed = False
        flat_json = resolve_under(cfg.results_dir, f"{name}.json")
        flat_imgs = resolve_under(cfg.results_dir, f"{name}.images")
        nested_dir = resolve_under(cfg.results_dir, name)
        try:
            if flat_json is not None and flat_json.is_file():
                flat_json.unlink()
                removed = True
            if flat_imgs is not None and flat_imgs.is_dir():
                shutil.rmtree(flat_imgs)
                removed = True
            if (
                nested_dir is not None
                and nested_dir.is_dir()
                and nested_dir != cfg.results_dir.resolve()
                and (nested_dir / "results.json").is_file()
            ):
                shutil.rmtree(nested_dir)
                removed = True
        except OSError as exc:
            errors.append(f"{name}: {exc}")
            continue
        if removed:
            deleted.append(name)
        else:
            errors.append(f"{name}: run not found")

    cache_deleted_files = 0
    cache_freed_bytes = 0
    if delete_orphans and deleted and candidate_refs:
        # Re-check remaining results on disk so only true refcount==0 files are removed.
        _, remaining_files, _ = cc.collect_results_refs(cfg.results_dir)
        orphan_rels = sorted(candidate_refs - set(remaining_files.keys()))
        if orphan_rels:
            cres = cc.delete_compare_cache(cfg.results_dir, cache_dir, rel_paths=orphan_rels)
            cache_deleted_files = int(cres.get("deleted_files") or 0)
            cache_freed_bytes = int(cres.get("freed_bytes") or 0)
            if cres.get("errors"):
                errors.extend(cres["errors"])

    return {
        "ok": len(errors) == 0,
        "deleted": deleted,
        "errors": errors,
        "cache_deleted_files": cache_deleted_files,
        "cache_freed_bytes": cache_freed_bytes,
    }


def list_compare_cache(cfg: BridgeConfig) -> dict[str, Any]:
    """List cached models in `effective_compare_cache_dir(cfg)` with live run refcounts."""
    cc = _compare_cache_mod(cfg)
    return cc.list_compare_cache(cfg.results_dir, effective_compare_cache_dir(cfg))


def delete_compare_cache(
    cfg: BridgeConfig,
    *,
    shas: list[str] | None = None,
    prune_unused: bool = False,
    min_age_sec: float = 0.0,
) -> dict[str, Any]:
    """Delete selected models or prune all unreferenced compare cache files."""
    cc = _compare_cache_mod(cfg)
    return cc.delete_compare_cache(
        cfg.results_dir,
        effective_compare_cache_dir(cfg),
        shas=shas,
        prune_unused=prune_unused,
        min_age_sec=min_age_sec,
    )


