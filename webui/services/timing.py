"""Zero-torch live runtime estimation previews for WebUI Quantize & Compare forms."""
from __future__ import annotations

import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any

from .config_cli import inspect_config_text
from .env import (
    BridgeConfig,
    effective_compare_cache_dir,
    effective_hessians_dir,
    effective_user_dir,
    resolve_config,
    resolve_model_path,
    resolve_sample_spec,
)

_GPU_MIB_RE = re.compile(r"(\d+(?:\.\d+)?)\s*Mi?B", re.I)


def _gpu_vram_bytes(gpu_str: str | None) -> int | None:
    if not gpu_str:
        return None
    m = _GPU_MIB_RE.search(str(gpu_str))
    if not m:
        return None
    try:
        return int(float(m.group(1)) * 1024 * 1024)
    except ValueError:
        return None


def _lookup_fast_sha16(cfg: BridgeConfig, path: Path) -> str | None:
    """Zero-hashing lookup of a checkpoint's sha16 from compare_cache `_sha_index.json`."""
    try:
        root_str = str(cfg.repo_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        from tools import compare_cache as cc

        sig = cc._file_stat_sig(path)
        if sig is None:
            return None
        idx = cc._read_sha_index(effective_compare_cache_dir(cfg))
        return cc._lookup_sha_index(idx, sig)
    except Exception:
        return None


def estimate_quantize_preview(cfg: BridgeConfig, payload: dict) -> dict[str, Any] | None:
    """Zero-torch live time estimate for the WebUI Quantize form (<5ms, no file hashing)."""
    srcs_raw = payload.get("src") or []
    if isinstance(srcs_raw, str):
        srcs_raw = [srcs_raw]
    config_name = str(payload.get("config") or "")
    src_paths: list[Path] = []
    for s in srcs_raw:
        p = resolve_model_path(cfg, str(s), config_name or None)
        if p is not None and p.is_file():
            src_paths.append(p)
    if not src_paths:
        return None

    cfg_path = resolve_config(cfg, config_name) if config_name else None
    cfg_text = payload.get("config_text") if isinstance(payload.get("config_text"), str) else None
    suffix = Path(config_name or "config.yaml").suffix or ".yaml"
    if cfg_text is None and cfg_path is not None and cfg_path.is_file():
        try:
            cfg_text = cfg_path.read_text(encoding="utf-8")
            suffix = cfg_path.suffix or suffix
        except OSError:
            cfg_text = None
    if not cfg_text:
        return None

    udir = effective_user_dir(cfg)
    info = inspect_config_text(cfg.repo_root, cfg_text, suffix, config_path=cfg_path, user_dir=udir)
    if not info.get("ok"):
        return None

    root_str = str(cfg.repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from ditquant.timing import default_history_path, estimate_quantize_time, header_shape_stats

    flags = dict(payload.get("flags") or payload.get("overrides") or {})
    if flags.get("test"):
        return None

    eff_cal = dict(info.get("calibration_effective") or {})
    eff_algo = str(flags.get("algorithm") or info.get("algorithm") or "rtn")
    eff_mode = str(flags.get("mode") or eff_cal.get("mode") or "global")
    eff_scale = str(flags.get("scale") or info.get("scale") or "amax")
    needs_hess = bool(info.get("needs_hessian")) or (eff_algo != "rtn") or bool(flags.get("calibrate_only"))
    uses_awq = bool(info.get("uses_awq"))
    uses_in = bool(info.get("uses_input_scale"))
    has_nvfp4 = "nvfp4" in (info.get("policies") or [])

    hstats = header_shape_stats(src_paths)
    vram_total = _gpu_vram_bytes(cfg.gpu)

    def _is_set(v: Any) -> bool:
        return v is not None and v != "" and v is not False

    def _pick(*vals: Any, default: Any = None) -> Any:
        for v in vals:
            if _is_set(v):
                return v
        return default

    # Approximate pass count for global mode from model size vs VRAM when groups not explicit.
    groups_raw = _pick(flags.get("calibration_groups"), eff_cal.get("groups"))
    if _is_set(groups_raw):
        try:
            n_passes = max(1, int(groups_raw))
        except (ValueError, TypeError):
            n_passes = 1
    else:
        n_passes = 1
        if eff_mode == "global" and needs_hess and vram_total and hstats["model_bytes"] > 0:
            # Conservative heuristic: large 10B+ checkpoints on <=24 GiB cards often need 2 passes.
            if hstats["model_bytes"] > vram_total * 0.65:
                n_passes = 2

    hess_status = str(payload.get("hessian_status") or "").strip().lower()
    hess_cached = hess_status in ("exact", "cumulative", "merged", "projected")
    src_sha = _lookup_fast_sha16(cfg, src_paths[0])
    awq_cached = False
    if uses_awq and src_sha:
        hdir_raw = str(flags.get("hessian_dir") or eff_cal.get("hessian_dir") or "").strip()
        hdir = Path(hdir_raw).expanduser().resolve() if hdir_raw else effective_hessians_dir(cfg)
        if hdir.is_dir() and any(hdir.glob(f"{src_sha}-*-awq.safetensors")):
            awq_cached = True

    from ditquant.safetensors_meta import (
        effective_resolution_stats,
        normalize_hessian_block,
        parse_aspect_ratios_arg,
        parse_resolutions_arg,
    )

    raw_hb = _pick(flags.get("hessian_block"), eff_cal.get("hessian_block"))
    try:
        eff_hb = normalize_hessian_block(raw_hb) if eff_mode == "global" else None
    except ValueError:
        eff_hb = None

    steps_raw = _pick(flags.get("calib_steps"), eff_cal.get("steps"), default=8)
    try:
        steps = max(1, int(steps_raw))
    except (ValueError, TypeError):
        steps = 8
    raw_res = _pick(flags.get("calib_resolution"), eff_cal.get("resolution"), default=1024)
    raw_ratios = _pick(flags.get("calib_ratios"), eff_cal.get("aspect_ratios"))
    try:
        res_val = parse_resolutions_arg(raw_res) if isinstance(raw_res, str) else raw_res
        rat_val = parse_aspect_ratios_arg(raw_ratios) if isinstance(raw_ratios, str) else raw_ratios
        _max_res, res, res_buckets = effective_resolution_stats(res_val, rat_val)
    except ValueError:
        res = 1024
        res_buckets = [(1024, 1024)]
    cfg_val = float(eff_cal.get("cfg") if eff_cal.get("cfg") is not None else 5.0)
    n_prompts = int(_pick(payload.get("prompt_count"), info.get("prompt_count"), default=64))
    per_block_raw = _pick(flags.get("per_block"), eff_cal.get("per_block"))
    try:
        per_block = int(per_block_raw) if _is_set(per_block_raw) else None
    except (ValueError, TypeError):
        per_block = None
    max_ram_gb = float(_pick(eff_cal.get("max_ram_gb"), default=8))
    gptaq_overflow = False
    if eff_mode == "sequential" and eff_algo == "gptaq":
        pb_val = per_block or n_prompts
        tokens = max(1, (res // 16) ** 2)
        elem_b = 4 if hstats["has_fp32"] else 2
        # Approximate block hidden sum ~ 4 * sqrt(total_params / (n_blocks * 4))
        approx_k = max(1024, int((hstats["total_params"] / max(1, hstats["n_blocks"] * 12)) ** 0.5)) * 4
        cap_est = pb_val * steps * tokens * elem_b * approx_k
        gptaq_overflow = cap_est > int(max_ram_gb * (1 << 30))

    awq_step_raw = (eff_cal.get("awq") or {}).get("alpha_step")
    awq_step = float(awq_step_raw) if _is_set(awq_step_raw) else 0.1
    awq_steps = max(2, int(round(1.0 / max(0.01, awq_step))) + 1)

    est = estimate_quantize_time(
        mode=eff_mode,
        algorithm=eff_algo,
        model_bytes=hstats["model_bytes"],
        total_params=hstats["total_params"],
        sum_k3=hstats["sum_k3"],
        n_passes=n_passes,
        n_blocks=hstats["n_blocks"],
        n_prompts=n_prompts,
        per_block=per_block,
        steps=steps,
        cfg_val=cfg_val,
        resolution=res,
        resolution_buckets=res_buckets,
        hessian_cached=hess_cached,
        awq_cached=awq_cached,
        in_amax_cached=hess_cached,
        uses_awq=uses_awq,
        uses_input_scale=uses_in,
        calibrate_only=bool(flags.get("calibrate_only")),
        needs_hessian=needs_hess,
        hessian_block=eff_hb,
        has_nvfp4=has_nvfp4,
        actorder=bool(
            flags.get("actorder") in (True, "true", "group")
            or (flags.get("actorder") in (None, "") and eff_cal.get("actorder"))
        ),
        scale=eff_scale,
        awq_alpha_steps=awq_steps,
        has_fp32_cal=bool(hstats["has_fp32"]),
        gptaq_overflow=gptaq_overflow,
        source_sha=src_sha,
        gpu_name=cfg.gpu,
        vram_total_bytes=vram_total,
        history_path=default_history_path(cfg.work_dir),
    )
    return est.as_dict()


def resolve_compare_selected_samples(
    cfg: BridgeConfig, payload: dict
) -> tuple[dict[str, Any] | None, list[tuple[str, dict[str, Any]]]]:
    """Resolve the exact ordered `(name, sample)` list `compare_latents.select_samples` will run."""
    spec_obj: dict[str, Any] | None = None
    sample_text = payload.get("sample_text") if isinstance(payload.get("sample_text"), str) else None
    if sample_text:
        try:
            parsed = json.loads(sample_text)
            if isinstance(parsed, dict):
                spec_obj = parsed
        except ValueError:
            spec_obj = None
    if spec_obj is None:
        sp = resolve_sample_spec(cfg, str(payload.get("input") or ""))
        if sp is None or not sp.is_file():
            return None, []
        try:
            parsed = json.loads(sp.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                spec_obj = parsed
        except (OSError, ValueError):
            return None, []
    if not spec_obj or not isinstance(spec_obj.get("samples"), list) or not spec_obj["samples"]:
        return spec_obj, []

    indexed: list[tuple[str, dict[str, Any]]] = [
        (str(s.get("name") or f"s{i}"), s)
        for i, s in enumerate(spec_obj["samples"])
        if isinstance(s, dict)
    ]
    if not indexed:
        return spec_obj, []

    selected_names = payload.get("samples_selected")
    if isinstance(selected_names, list) and selected_names:
        by_name = {name: s for name, s in indexed}
        seen: set[str] = set()
        chosen: list[tuple[str, dict[str, Any]]] = []
        for raw_n in selected_names:
            name = str(raw_n).strip()
            if name and name in by_name and name not in seen:
                seen.add(name)
                chosen.append((name, by_name[name]))
        return spec_obj, chosen

    max_s = payload.get("max_samples")
    try:
        limit = int(max_s) if (max_s is not None and max_s != "" and not isinstance(max_s, bool)) else None
    except (ValueError, TypeError):
        limit = None
    if limit is None or limit <= 0 or limit >= len(indexed):
        return spec_obj, list(indexed)

    order = str(payload.get("sample_order") or "sequential").strip().lower()
    if order == "random":
        seed_raw = payload.get("seed")
        try:
            seed_i = (
                int(seed_raw)
                if (seed_raw is not None and seed_raw != "" and not isinstance(seed_raw, bool))
                else 0
            )
        except (ValueError, TypeError):
            seed_i = 0
        return spec_obj, random.Random(seed_i).sample(indexed, limit)
    return spec_obj, indexed[:limit]


def estimate_compare_preview(cfg: BridgeConfig, payload: dict) -> dict[str, Any] | None:
    """Zero-torch cache-aware time estimate for the WebUI Compare form (<10ms, no file hashing)."""
    raw_models = payload.get("models") or []
    if not isinstance(raw_models, list) or len(raw_models) < 2:
        return None
    resolved_models: list[Path] = []
    for m in raw_models:
        p = resolve_model_path(cfg, str(m))
        if p is None or not p.is_file():
            return None
        resolved_models.append(p)

    spec_obj, chosen_pairs = resolve_compare_selected_samples(cfg, payload)
    if not spec_obj or not chosen_pairs:
        return None

    root_str = str(cfg.repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from ditquant.timing import default_history_path, estimate_compare_time
    from tools import compare_cache as cc

    def_steps = int(payload.get("steps") or spec_obj.get("steps") or 8)
    def_w = int(payload.get("width") or spec_obj.get("width") or 1024)
    def_h = int(payload.get("height") or spec_obj.get("height") or 1024)
    def_cfg = float(
        payload["cfg"]
        if payload.get("cfg") not in (None, "")
        else (spec_obj.get("cfg") if spec_obj.get("cfg") is not None else 1.0)
    )
    def_sampler = str(payload.get("sampler") or spec_obj.get("sampler") or "euler")
    def_sched = str(payload.get("scheduler") or spec_obj.get("scheduler") or "simple")
    def_neg = str(spec_obj.get("negative") or "")
    clip_path = str(payload.get("clip") or (spec_obj.get("clip") or {}).get("path") or "").strip()
    clip_type = str(payload.get("clip_type") or (spec_obj.get("clip") or {}).get("type") or "").strip()
    if not clip_path:
        from ditquant.safetensors_meta import read_safetensors_header_safe

        for mp in resolved_models:
            hdr = read_safetensors_header_safe(mp)
            raw_meta = (hdr.get("__metadata__") or {}).get("ditquant") if isinstance(hdr, dict) else None
            if not raw_meta:
                continue
            try:
                dq = json.loads(raw_meta) if isinstance(raw_meta, str) else raw_meta
            except Exception:
                continue
            cal = (dq.get("calibration") or {}) if isinstance(dq, dict) else {}
            c_info = cal.get("clip") or {}
            if isinstance(c_info, dict) and c_info.get("name"):
                clip_path = str(c_info["name"])
                if not clip_type:
                    clip_type = str(cal.get("clip_type") or "stable_diffusion")
                break
    clip_spec = {
        "path": clip_path,
        "type": clip_type or "stable_diffusion",
    }

    from ditquant.safetensors_meta import (
        bucket_for_prompt,
        parse_aspect_ratios_arg,
        parse_resolutions_arg,
        resolution_buckets,
    )

    spec_indices: dict[str, int] = {
        str(s.get("name") or f"s{i}"): i
        for i, s in enumerate(spec_obj.get("samples") or [])
        if isinstance(s, dict)
    }
    raw_res = payload.get("resolution")
    if isinstance(raw_res, (list, tuple)):
        res_str = ",".join(str(x).strip() for x in raw_res if str(x).strip())
    else:
        res_str = str(raw_res or "").strip()
    raw_ar = payload.get("aspect_ratios")
    if isinstance(raw_ar, (list, tuple)):
        ar_str = ",".join(str(x).strip() for x in raw_ar if str(x).strip())
    else:
        ar_str = str(raw_ar or "").strip()
    has_buckets = bool(res_str or ar_str)
    explicit_buckets: list[tuple[int, int]] | None = None
    ratios_list: list[str] | None = None
    if has_buckets:
        try:
            ratios_list = parse_aspect_ratios_arg(ar_str) if ar_str else None
            if res_str:
                explicit_buckets = resolution_buckets(parse_resolutions_arg(res_str), ratios_list)
        except ValueError:
            has_buckets = False

    seed_override = (
        int(payload["seed"])
        if (payload.get("seed") not in (None, "") and not isinstance(payload.get("seed"), bool))
        else None
    )
    norm_samples: list[dict[str, Any]] = []
    sample_keys: list[str] = []
    for idx, (sname, s) in enumerate(chosen_pairs):
        if has_buckets:
            orig_idx = spec_indices.get(sname, idx)
            if explicit_buckets is not None:
                sw, sh = bucket_for_prompt(explicit_buckets, orig_idx)
            else:
                base_w = int(s.get("width") or def_w)
                base_h = int(s.get("height") or def_h)
                base_r = max(16, int(round(math.sqrt(max(1, base_w) * max(1, base_h)))))
                sw, sh = bucket_for_prompt(resolution_buckets([base_r], ratios_list), orig_idx)
        else:
            sw = int(payload.get("width") or s.get("width") or def_w)
            sh = int(payload.get("height") or s.get("height") or def_h)
        ns = {
            "name": sname,
            "prompt": str(s.get("prompt") or ""),
            "negative": str(s.get("negative") if s.get("negative") is not None else def_neg),
            "seed": (
                seed_override + idx
                if seed_override is not None
                else int(s.get("seed") if s.get("seed") is not None else idx)
            ),
            "steps": int(payload.get("steps") or s.get("steps") or def_steps),
            "width": sw,
            "height": sh,
            "cfg": float(
                payload["cfg"]
                if payload.get("cfg") not in (None, "")
                else (s.get("cfg") if s.get("cfg") is not None else def_cfg)
            ),
            "sampler": str(payload.get("sampler") or s.get("sampler") or def_sampler),
            "scheduler": str(payload.get("scheduler") or s.get("scheduler") or def_sched),
        }
        norm_samples.append(ns)
        sample_keys.append(cc.sample_cache_key(ns, clip_spec, attention=payload.get("attention")))

    cache_dir = effective_compare_cache_dir(cfg)
    use_cache = not bool(payload.get("no_cache"))
    sha_index = cc._read_sha_index(cache_dir) if use_cache else {}

    display_names = cc.disambiguate_model_names(resolved_models)
    model_descs: list[dict[str, Any]] = []
    total_hits = 0
    total_pairs = 0
    for mp, disp_name in zip(resolved_models, display_names):
        try:
            sz = int(mp.stat().st_size)
        except OSError:
            sz = 0
        sha = None
        if use_cache:
            sig = cc._file_stat_sig(mp)
            if sig is not None:
                sha = cc._lookup_sha_index(sha_index, sig)
        hits = 0
        if use_cache and sha:
            lat_dir = cache_dir / sha / "latents"
            if lat_dir.is_dir():
                for sk in sample_keys:
                    if (lat_dir / f"{sk}.safetensors").is_file():
                        hits += 1
        unc = len(norm_samples) - hits
        total_hits += hits
        total_pairs += len(norm_samples)
        distinct_wh = {(int(ns["width"]), int(ns["height"])) for ns in norm_samples}
        if len(distinct_wh) == 1:
            est_w, est_h = next(iter(distinct_wh))
        else:
            mean_area = sum(int(ns["width"]) * int(ns["height"]) for ns in norm_samples) / max(1, len(norm_samples))
            est_w = est_h = max(64, int(round(math.sqrt(mean_area))))
        model_descs.append({
            "name": disp_name,
            "size_bytes": sz,
            "sha16": sha or "",
            "uncached_samples": unc,
            "cached_samples": hits,
            "steps": norm_samples[0]["steps"],
            "width": est_w,
            "height": est_h,
            "cfg": norm_samples[0]["cfg"],
            "images_to_decode": unc,
        })

    est = estimate_compare_time(
        models=model_descs,
        pixels_mode=str(payload.get("pixels") or "final"),
        save_images=bool(payload.get("images", True)),
        gpu_name=cfg.gpu,
        vram_total_bytes=_gpu_vram_bytes(cfg.gpu),
        results_dir=cfg.results_dir,
        history_path=default_history_path(cfg.work_dir),
    )
    out = est.as_dict()
    out["cache_hits"] = total_hits
    out["total_pairs"] = total_pairs
    return out
