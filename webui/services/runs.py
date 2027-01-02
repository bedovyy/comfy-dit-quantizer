"""Saved comparison runs, images, deletion, and shared compare_cache helpers."""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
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


def _export_video_mod(cfg: BridgeConfig):
    root_str = str(cfg.repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from tools import export_video as ev

    return ev


def _video_file_rel(res: dict[str, Any], model: str, sample: str) -> tuple[str | None, float]:
    by_m = (res.get("videos") or {}).get(model)
    if not isinstance(by_m, dict):
        return None, 24.0
    info = by_m.get(sample)
    if isinstance(info, dict):
        fps = float(info.get("fps") or 24.0)
        return (str(info.get("file") or "").strip() or None), (fps if math.isfinite(fps) and fps > 0 else 24.0)
    if isinstance(info, str) and info.strip():
        return info.strip(), 24.0
    return None, 24.0


def export_compare_video_to_file(
    cfg: BridgeConfig,
    payload: dict[str, Any],
    dest_dir: Path,
) -> tuple[Path | None, str | None, str | None, str | None, int]:
    """Export a side-by-side H.264 MP4 or lossy Animated WebP directly to a file in *dest_dir*.

    Returns `(out_path, content_type, filename, error_msg, http_status)` so HTTP
    handlers can stream the file without buffering the entire export in RAM.
    """
    run = str(payload.get("run") or "").strip()
    sample = str(payload.get("sample") or "").strip()
    fmt = str(payload.get("format") or "mp4").strip().lower()
    if fmt not in ("mp4", "webp"):
        return None, None, None, f"format must be 'mp4' or 'webp', got {fmt!r}", 400
    if not run or not sample:
        return None, None, None, "run and sample are required", 400

    raw_models = payload.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        return None, None, None, "models must be a non-empty list", 400
    models = [str(m).strip() for m in raw_models if str(m).strip()]
    if not models:
        return None, None, None, "models must be a non-empty list", 400
    if len(models) > 32:
        return None, None, None, "too many models (max 32)", 400

    res, err = load_compare_result(cfg, run)
    if err is not None or res is None:
        return None, None, None, err or "result not found", 404

    diff = bool(payload.get("diff", False))
    from_latent = bool(payload.get("from_latent", False))
    scope = str(payload.get("scope") or ("all" if len(models) > 2 else "ab")).strip().lower()
    audio_model = str(payload.get("audio_model") or "").strip() or None

    try:
        tile_w = int(payload.get("tile_w") or 0)
        tile_h = int(payload.get("tile_h") or 0)
        gap = int(payload.get("gap") if payload.get("gap") is not None else 4)
        step = int(payload.get("step") or 0)
        cols_raw = payload.get("cols")
        cols = int(cols_raw) if cols_raw is not None and str(cols_raw).strip() != "" else None
    except (TypeError, ValueError):
        return None, None, None, "tile_w, tile_h, gap, cols, and step must be integers", 400
    if tile_w < 32 or tile_h < 32 or tile_w > 4096 or tile_h > 4096:
        return None, None, None, "tile_w and tile_h must be between 32 and 4096", 400
    if gap < 0 or gap > 64:
        return None, None, None, "gap must be between 0 and 64", 400
    if cols is not None and (cols < 1 or cols > len(models)):
        return None, None, None, f"cols must be between 1 and {len(models)}", 400

    webp_fps_raw = payload.get("webp_fps")
    webp_fps: float | None = None
    if webp_fps_raw is not None and str(webp_fps_raw).strip().lower() not in ("", "orig", "none", "null"):
        try:
            webp_fps = float(webp_fps_raw)
        except (TypeError, ValueError):
            return None, None, None, "webp_fps must be a positive number or 'orig'", 400
        if not math.isfinite(webp_fps) or webp_fps <= 0 or webp_fps > 120:
            return None, None, None, "webp_fps must be between 1 and 120", 400

    header_png_b64 = payload.get("header_png_b64")
    raw_row_hdrs = payload.get("row_header_pngs_b64")
    row_header_pngs_b64 = raw_row_hdrs if isinstance(raw_row_hdrs, list) else None
    diff_header_png_b64 = payload.get("diff_header_png_b64")
    ref_info_png_b64 = payload.get("ref_info_png_b64")

    ev = _export_video_mod(cfg)
    ref_name = str(res.get("reference") or "").strip()
    if not ref_name:
        r_models = res.get("models") or []
        if r_models:
            first = r_models[0]
            ref_name = str(first.get("name") if isinstance(first, dict) else first).strip()
    ref_idx = models.index(ref_name) if (ref_name and ref_name in models) else None

    # Infer source fps from video metadata if available.
    src_fps = 24.0
    for m in models:
        _, f_fps = _video_file_rel(res, m, sample)
        if f_fps > 0:
            src_fps = f_fps
            break
    if step <= 0:
        ccfg = res.get("compare_config") or {}
        step = int(ccfg.get("steps") or 20)

    ext = "mp4" if fmt == "mp4" else "webp"
    ctype = "video/mp4" if fmt == "mp4" else "image/webp"
    fps_tag = f"_{int(round(webp_fps))}fps" if (fmt == "webp" and webp_fps) else ""
    lat_tag = "_latent" if from_latent else ""
    fname = (
        f"{ev.sanitize_filename_part(run)}_{ev.sanitize_filename_part(sample)}"
        f"_s{step}_{ev.sanitize_filename_part(scope)}"
        f"{'_diff5x' if diff else ''}{fps_tag}{lat_tag}.{ext}"
    )

    if not from_latent:
        model_clips: list[Path] = []
        for m in models:
            rel, _ = _video_file_rel(res, m, sample)
            p = resolve_compare_image(cfg, run, rel) if rel else None
            if p is None:
                return (
                    None,
                    None,
                    None,
                    f"cached MP4 not found for model {m!r} / sample {sample!r}; enable 'Decode from latent' to decode directly from cached latents",
                    404,
                )
            model_clips.append(p)

        ref_clip: Path | None = None
        if diff and ref_idx is None:
            if not ref_name:
                return None, None, None, "reference model unknown; cannot compute 5x diff", 400
            rel, _ = _video_file_rel(res, ref_name, sample)
            ref_clip = resolve_compare_image(cfg, run, rel) if rel else None
            if ref_clip is None:
                return (
                    None,
                    None,
                    None,
                    f"cached reference MP4 not found for {ref_name!r}; cannot compute 5x diff",
                    404,
                )

        audio_clip: Path | None = None
        if fmt == "mp4" and audio_model:
            rel, _ = _video_file_rel(res, audio_model, sample)
            audio_clip = resolve_compare_image(cfg, run, rel) if rel else None

        out_path = Path(dest_dir) / f"out.{ext}"
        try:
            ev.export_composite_from_clips(
                model_clips=model_clips,
                out_path=out_path,
                fmt=fmt,
                tile_w=tile_w,
                tile_h=tile_h,
                gap=gap,
                cols=cols,
                src_fps=src_fps,
                webp_fps=webp_fps,
                header_png_b64=header_png_b64,
                row_header_pngs_b64=row_header_pngs_b64,
                diff=diff,
                ref_idx=ref_idx,
                ref_clip=ref_clip,
                diff_header_png_b64=diff_header_png_b64,
                ref_info_png_b64=ref_info_png_b64,
                audio_clip=audio_clip,
            )
            return out_path, ctype, fname, None, 200
        except ValueError as exc:
            return None, None, None, str(exc), 400
        except Exception as exc:
            return None, None, None, str(exc), 500

    # Lossless latent re-decode path (isolated GPU subprocess)
    if not cfg.comfyui:
        return None, None, None, "Decode from latent requires --comfyui (ComfyUI path not configured)", 400
    vae_info = res.get("vae")
    vae_path = str(vae_info.get("path") if isinstance(vae_info, dict) else (vae_info or "")).strip()
    if not vae_path:
        return None, None, None, "compare result has no recorded VAE path; cannot decode from latent", 400
    audio_vae_info = res.get("audio_vae")
    audio_vae_path = (
        str(audio_vae_info.get("path") if isinstance(audio_vae_info, dict) else (audio_vae_info or "")).strip()
        or None
    )

    cache_dir = effective_compare_cache_dir(cfg)
    cc = _compare_cache_mod(cfg)
    sample_key = ev.resolve_sample_key(res, models[0], sample)
    if not sample_key:
        return None, None, None, f"cannot determine cache sample key for sample {sample!r}", 404

    model_entries: list[dict[str, str]] = []
    for m in models:
        sha16 = ev.resolve_model_sha16(res, m)
        if not sha16:
            return None, None, None, f"missing sha16 cache id for model {m!r}", 404
        lat_p = cc.safe_cache_path(cache_dir, cc.latent_rel_path(sha16, sample_key))
        if lat_p is None or not lat_p.is_file():
            return None, None, None, f"cached latent missing for model {m!r} (may have been pruned)", 404
        model_entries.append({"name": m, "sha16": sha16})

    ref_entry: dict[str, str] | None = None
    if diff and ref_idx is None:
        if not ref_name:
            return None, None, None, "reference model unknown; cannot compute 5x diff", 400
        ref_sha = ev.resolve_model_sha16(res, ref_name)
        if not ref_sha:
            return None, None, None, f"missing sha16 cache id for reference {ref_name!r}", 404
        lat_p = cc.safe_cache_path(cache_dir, cc.latent_rel_path(ref_sha, sample_key))
        if lat_p is None or not lat_p.is_file():
            return None, None, None, f"cached latent missing for reference {ref_name!r}", 404
        ref_entry = {"name": ref_name, "sha16": ref_sha}

    td = Path(dest_dir)
    out_path = td / f"out.{ext}"
    manifest_path = td / "manifest.json"
    manifest = {
        "comfyui": str(cfg.comfyui),
        "vae_path": vae_path,
        "audio_vae_path": audio_vae_path,
        "cache_dir": str(cache_dir),
        "sample_key": sample_key,
        "step": step,
        "models": model_entries,
        "ref_idx": ref_idx,
        "ref_entry": ref_entry,
        "audio_model": audio_model,
        "format": fmt,
        "out_path": str(out_path),
        "src_fps": src_fps,
        "webp_fps": webp_fps,
        "tile_w": tile_w,
        "tile_h": tile_h,
        "gap": gap,
        "cols": cols,
        "diff": diff,
        "header_png_b64": header_png_b64,
        "row_header_pngs_b64": row_header_pngs_b64,
        "diff_header_png_b64": diff_header_png_b64,
        "ref_info_png_b64": ref_info_png_b64,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "tools.export_video", "--decode-manifest", str(manifest_path)],
            cwd=str(cfg.repo_root),
            capture_output=True,
            text=True,
            timeout=600,
        )
    except subprocess.TimeoutExpired:
        return None, None, None, "latent decode video export timed out (>600s)", 504
    if proc.returncode != 0:
        err_txt = (proc.stderr or proc.stdout or "").strip()
        lines = [ln.strip() for ln in err_txt.splitlines() if ln.strip()]
        msg = lines[-1] if lines else f"latent decode failed (exit {proc.returncode})"
        return None, None, None, msg[:600], 500
    if not out_path.is_file() or out_path.stat().st_size == 0:
        return None, None, None, "latent decode produced empty output", 500
    return out_path, ctype, fname, None, 200


def export_compare_video(
    cfg: BridgeConfig,
    payload: dict[str, Any],
) -> tuple[bytes | None, str | None, str | None, str | None, int]:
    """Export a side-by-side H.264 MP4 or lossy Animated WebP and return raw bytes."""
    with tempfile.TemporaryDirectory(prefix="dq_exp_out_") as td_str:
        out_path, ctype, fname, err, status = export_compare_video_to_file(cfg, payload, Path(td_str))
        if err is not None or out_path is None:
            return None, ctype, fname, err, status
        return out_path.read_bytes(), ctype, fname, None, status


