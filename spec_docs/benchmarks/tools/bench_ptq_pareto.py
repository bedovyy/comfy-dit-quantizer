#!/usr/bin/env python3
"""Pareto speed-vs-quality benchmark runner for `ditquant` PTQ recipes.

Sweeps RTN, 1-D Diag-LDLQ (`diag`), Block-Diagonal LDLQ (`B=256` + OAS `auto`),
and Full `K×K` LDLQ (`32p`/`64p`) on a target GPU, capturing:
  - Cold Phase 0 (calibration) wall time, peak VRAM, and bundle disk size
  - Phase 1 (quantize) wall time and peak VRAM per format
  - 32-sample multi-AR ComfyUI fidelity (`SNR`, `SNR p10`, `LPIPS`, `LPIPS p90`,
    `MS-SSIM`, `PSNR`) and normalized Quality Capture % (`RTN = 0%`, `Full = 100%`)
  - Optional Markdown table and 2-panel Pareto Frontier SVG export

Usage example:
  python spec_docs/benchmarks/tools/bench_ptq_pareto.py \\
      --model /ai/data/sd/models/diffusion_models/anima-turbo-v1.2b.safetensors \\
      --comfyui ~/Servers/ComfyUI \\
      --clip qwen_3_06b_base.safetensors --clip-type qwen_image \\
      --vae qwen_image_vae.safetensors \\
      --formats int8_tensorwise,asym_w4a8_int8,convrot_w4a4_i8,convrot_w4a4_i4 \\
      --compare-gpus 0,1,2,3 \\
      --work-dir /tmp/dq_pareto --json-out /tmp/dq_pareto/results.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[3]
MAIN_PY = REPO / "main.py"


@dataclass(frozen=True)
class RecipeSpec:
    key: str
    label: str
    algorithm: str
    hessian_block: int | str | None = None
    hessian_dtype: str = "corr16"
    hessian_shrinkage: float | str = 0.0
    max_prompts: int = 0
    steps: int = 8
    diag_scale: str = "amax"  # scale override for ConvRot formats under diag
    diag_awq: bool = False  # whether nvfp4 enables AWQ under diag


ALL_RECIPES: dict[str, RecipeSpec] = {
    "rtn": RecipeSpec(
        key="rtn",
        label="RTN (baseline)",
        algorithm="rtn",
    ),
    "diag_4p4s": RecipeSpec(
        key="diag_4p4s",
        label="diag (4p×4s)",
        algorithm="ldlq",
        hessian_block="diag",
        hessian_dtype="fp32",
        hessian_shrinkage=0.0,
        max_prompts=4,
        steps=4,
        diag_scale="amax",
        diag_awq=False,
    ),
    "diag_4p4s_mse": RecipeSpec(
        key="diag_4p4s_mse",
        label="diag (4p×4s, mse/awq)",
        algorithm="ldlq",
        hessian_block="diag",
        hessian_dtype="fp32",
        hessian_shrinkage=0.0,
        max_prompts=4,
        steps=4,
        diag_scale="mse",
        diag_awq=True,
    ),
    "b256_4p4s": RecipeSpec(
        key="b256_4p4s",
        label="B=256 + auto (4p×4s)",
        algorithm="ldlq",
        hessian_block=256,
        hessian_dtype="corr16",
        hessian_shrinkage="auto",
        max_prompts=4,
        steps=4,
    ),
    "b256_8p4s": RecipeSpec(
        key="b256_8p4s",
        label="B=256 + auto (8p×4s)",
        algorithm="ldlq",
        hessian_block=256,
        hessian_dtype="corr16",
        hessian_shrinkage="auto",
        max_prompts=8,
        steps=4,
    ),
    "b256_8p8s": RecipeSpec(
        key="b256_8p8s",
        label="B=256 + auto (8p×8s)",
        algorithm="ldlq",
        hessian_block=256,
        hessian_dtype="corr16",
        hessian_shrinkage="auto",
        max_prompts=8,
        steps=8,
    ),
    "b256_16p8s": RecipeSpec(
        key="b256_16p8s",
        label="B=256 + auto (16p×8s)",
        algorithm="ldlq",
        hessian_block=256,
        hessian_dtype="corr16",
        hessian_shrinkage="auto",
        max_prompts=16,
        steps=8,
    ),
    "full_32p8s": RecipeSpec(
        key="full_32p8s",
        label="Full K×K (32p×8s)",
        algorithm="ldlq",
        hessian_block=None,
        hessian_dtype="corr16",
        hessian_shrinkage=0.0,
        max_prompts=32,
        steps=8,
    ),
    "full_64p8s": RecipeSpec(
        key="full_64p8s",
        label="Full K×K (64p×8s)",
        algorithm="ldlq",
        hessian_block=None,
        hessian_dtype="corr16",
        hessian_shrinkage=0.0,
        max_prompts=64,
        steps=8,
    ),
}

DEFAULT_RECIPE_ORDER = [
    "rtn",
    "diag_4p4s",
    "b256_4p4s",
    "b256_8p4s",
    "b256_8p8s",
    "b256_16p8s",
    "full_32p8s",
    "full_64p8s",
]

FORMAT_SPECS: dict[str, dict[str, Any]] = {
    "int8_tensorwise": {
        "policy": "int8_tensorwise",
        "rtn_scale": "amax",
        "ptq_scale": "mse",
        "actorder": True,
        "options": {},
    },
    "asym_w4a8_int8": {
        "policy": "asym_w4a8_int8",
        "rtn_scale": "none",
        "ptq_scale": "none",
        "actorder": "group",
        "options": {},
    },
    "convrot_w4a4_i8": {
        "policy": "convrot_w4a4",
        "rtn_scale": "amax",
        "ptq_scale": "mse",
        "actorder": True,
        "options": {"linear_dtype": "int8"},
    },
    "convrot_w4a4_i4": {
        "policy": "convrot_w4a4",
        "rtn_scale": "amax",
        "ptq_scale": "mse",
        "actorder": True,
        "options": {"linear_dtype": "int4"},
    },
    "nvfp4": {
        "policy": "nvfp4",
        "rtn_scale": "amax",
        "ptq_scale": "amax",
        "actorder": "group",
        "options": {"awq": True, "input_scale": True},
        "rtn_options": {},
    },
}


def _quantile(values: list[float], q: float) -> float:
    s = sorted(v for v in values if math.isfinite(v))
    if not s:
        return float("nan")
    if len(s) == 1:
        return s[0]
    pos = max(0.0, min(1.0, q)) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def _bundle_key_for_recipe(r: RecipeSpec) -> str:
    """Recipes sharing identical Phase 0 calibration share one clean cold bundle."""
    if r.algorithm == "rtn":
        return "rtn"
    hb = "full" if r.hessian_block is None else str(r.hessian_block)
    return f"{hb}_{r.hessian_dtype}_{r.max_prompts}p_{r.steps}s"


def _build_cfg_dict(
    fmt_key: str,
    recipe: RecipeSpec,
    *,
    clip: str,
    clip_type: str,
    vae: str,
    prompts: str,
    resolution: list[int],
    aspect_ratios: list[str],
    cfg_scale: float,
    seed: int,
    max_ram_gb: float,
) -> dict[str, Any]:
    fs = FORMAT_SPECS[fmt_key]
    is_rtn = recipe.algorithm == "rtn"
    is_diag = recipe.hessian_block == "diag"

    if is_rtn:
        scale = fs["rtn_scale"]
    elif is_diag and fs["policy"] in ("int8_tensorwise", "convrot_w4a4"):
        scale = recipe.diag_scale
    else:
        scale = fs["ptq_scale"]

    rule: dict[str, Any] = {"match": [""], "policy": fs["policy"]}
    if is_rtn:
        opts = dict(fs.get("rtn_options", fs["options"]))
    elif is_diag and fs["policy"] == "nvfp4":
        opts = {"awq": True, "input_scale": True} if recipe.diag_awq else {"input_scale": True}
    else:
        opts = dict(fs["options"])
    if opts:
        rule["options"] = opts

    doc: dict[str, Any] = {
        "scale": scale,
        "algorithm": recipe.algorithm,
        "rules": [rule],
    }
    if not is_rtn:
        res_val: int | list[int] = resolution[0] if len(resolution) == 1 else list(resolution)
        cal: dict[str, Any] = {
            "mode": "global",
            "prompts": prompts,
            "max_prompts": recipe.max_prompts,
            "steps": recipe.steps,
            "resolution": res_val,
            "aspect_ratios": list(aspect_ratios),
            "cfg": cfg_scale,
            "sampler": "euler",
            "scheduler": "simple",
            "seed": seed,
            "max_ram_gb": max_ram_gb,
            "clip": {"path": clip, "type": clip_type},
            "global": {
                "hessian_dtype": recipe.hessian_dtype,
                "hessian_block": recipe.hessian_block,
            },
            "ptq": {
                "actorder": fs["actorder"],
                "hessian_shrinkage": recipe.hessian_shrinkage,
            },
        }
        if vae:
            cal["vae"] = {"path": vae}
        doc["calibration"] = cal
    return doc


def _parse_peak_vram_gib(stdout: str, metrics_json: Path | None) -> tuple[float | None, float | None]:
    """Return `(vram_alloc_gib, vram_reserved_gib)` from metrics JSON or stdout."""
    if metrics_json is not None and metrics_json.is_file():
        try:
            data = json.loads(metrics_json.read_text(encoding="utf-8"))
            peak = (data.get("memory") or {}).get("peak") or {}
            alloc = peak.get("vram_alloc")
            res = peak.get("vram_reserved")
            if alloc is not None:
                return round(alloc / (1 << 30), 3), (round(res / (1 << 30), 3) if res is not None else None)
        except Exception:
            pass
    m = re.search(r"VRAM\s+([0-9.]+)\s+GiB\s+alloc(?:\s*\(([0-9.]+)\s+GiB\s+reserved\))?", stdout)
    if m:
        a = float(m.group(1))
        r = float(m.group(2)) if m.group(2) else None
        return a, r
    return None, None


def _run_cmd(
    argv: list[str],
    *,
    env: dict[str, str],
    tag: str,
) -> tuple[float, str]:
    print(f"\n[{tag}] $ {' '.join(argv)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        argv,
        cwd=str(REPO),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        print(proc.stdout[-4000:], flush=True)
        raise RuntimeError(f"[{tag}] failed with exit code {proc.returncode}")
    # Print compact tail
    tail = [ln for ln in proc.stdout.splitlines() if ln.strip()][-12:]
    for ln in tail:
        print(f"  {ln}", flush=True)
    print(f"[{tag}] done in {elapsed:.2f}s", flush=True)
    return elapsed, proc.stdout


def _dir_safetensors_bytes(d: Path) -> tuple[int, int]:
    """Return `(hessian_bytes, awq_bytes)` for files inside `d`."""
    hess_b = 0
    awq_b = 0
    if d.is_dir():
        for p in d.glob("*.safetensors"):
            sz = p.stat().st_size
            if p.name.endswith("-awq.safetensors"):
                awq_b += sz
            else:
                hess_b += sz
    return hess_b, awq_b


def _probe_gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {"gpu_name": "unknown", "vram_total_gib": None, "gpu_count": 0}
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu_count"] = int(torch.cuda.device_count())
            info["gpu_name"] = str(torch.cuda.get_device_name(0))
            _, tot = torch.cuda.mem_get_info(0)
            info["vram_total_gib"] = round(tot / (1 << 30), 2)
    except Exception:
        pass
    return info


def _extract_compare_metrics(cmp_json: Path, recipe_keys: list[str]) -> dict[str, dict[str, Any]]:
    data = json.loads(cmp_json.read_text(encoding="utf-8"))
    lat_sum = {r["model"]: r for r in data.get("summary") or []}
    pix_sum = {r["model"]: r for r in data.get("pixel_summary") or []}
    pix_rows = data.get("pixel_rows") or []

    lpips_by_m: dict[str, list[float]] = {}
    for row in pix_rows:
        m = row.get("model")
        if m and "px_lpips" in row:
            lpips_by_m.setdefault(m, []).append(float(row["px_lpips"]))

    out: dict[str, dict[str, Any]] = {}
    for rk in recipe_keys:
        ls = lat_sum.get(rk) or {}
        ps = pix_sum.get(rk) or {}
        lp_vals = lpips_by_m.get(rk) or []
        out[rk] = {
            "snr_db": round(float(ls["snr_db"]), 3) if "snr_db" in ls else None,
            "snr_p10": round(float(ls["snr_p10"]), 3) if "snr_p10" in ls else None,
            "snr_min": round(float(ls["snr_min"]), 3) if "snr_min" in ls else None,
            "psnr": round(float(ps["px_psnr"]), 3) if "px_psnr" in ps else None,
            "ms_ssim": round(float(ps["px_ms_ssim"]), 4) if "px_ms_ssim" in ps else None,
            "ms_ssim_min": round(float(ps["px_ms_ssim_min"]), 4) if "px_ms_ssim_min" in ps else None,
            "lpips": round(float(ps["px_lpips"]), 4) if "px_lpips" in ps else None,
            "lpips_p90": round(_quantile(lp_vals, 0.90), 4) if lp_vals else None,
            "lpips_max": round(float(ps["px_lpips_max"]), 4) if "px_lpips_max" in ps else None,
            "dists": round(float(ps["px_dists"]), 4) if "px_dists" in ps else None,
        }

    # Compute normalized Capture % (RTN = 0%, Full 64p or Full 32p = 100%)
    ref_key = "full_64p8s" if "full_64p8s" in out else ("full_32p8s" if "full_32p8s" in out else None)
    base_key = "rtn" if "rtn" in out else None
    if ref_key and base_key:
        b_snr = out[base_key].get("snr_db")
        r_snr = out[ref_key].get("snr_db")
        b_lp = out[base_key].get("lpips")
        r_lp = out[ref_key].get("lpips")
        for m in out.values():
            if b_snr is not None and r_snr is not None and abs(r_snr - b_snr) > 1e-6 and m.get("snr_db") is not None:
                m["snr_capture_pct"] = round(100.0 * (m["snr_db"] - b_snr) / (r_snr - b_snr), 1)
            if b_lp is not None and r_lp is not None and abs(b_lp - r_lp) > 1e-6 and m.get("lpips") is not None:
                m["lpips_capture_pct"] = round(100.0 * (b_lp - m["lpips"]) / (b_lp - r_lp), 1)
    return out


def format_markdown_summary(report: dict[str, Any]) -> str:
    lines: list[str] = []
    gpu = report.get("gpu", {}).get("gpu_name", "GPU")
    lines.append(f"### Pareto Sweep Summary — {gpu} (`{Path(report['model']).name}`)")
    lines.append("")
    cal_map = report.get("calibrations") or {}
    for fmt_key, fdata in (report.get("formats") or {}).items():
        lines.append(f"#### Format: `{fmt_key}`")
        lines.append("")
        lines.append("| Recipe | Cold Time (Cal + Q) | Phase 0 VRAM / Disk | SNR (p10) | LPIPS (p90) | MS-SSIM | Capture (SNR / LPIPS) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        builds = fdata.get("builds") or {}
        metrics = fdata.get("metrics") or {}
        for rk in report.get("recipes") or []:
            if rk not in builds:
                continue
            b = builds[rk]
            m = metrics.get(rk) or {}
            ck = b.get("bundle_key")
            cal_s = b.get("cal_s", 0.0)
            q_s = b.get("quant_s", 0.0)
            tot_s = b.get("cold_total_s", cal_s + q_s)
            p0_vram = (cal_map.get(ck) or {}).get("vram_alloc_gib") if ck and ck != "rtn" else 0.0
            disk_mb = (b.get("bundle_bytes", 0) or 0) / (1024 * 1024)
            vram_str = f"{p0_vram:.2f} GiB" if p0_vram else "0"
            disk_str = f"{disk_mb:.1f} MiB" if disk_mb >= 1.0 else ("0" if disk_mb == 0 else f"{disk_mb:.2f} MiB")
            snr_s = f"{m['snr_db']:.2f} ({m['snr_p10']:.2f})" if m.get("snr_db") is not None else "—"
            lp_s = f"{m['lpips']:.4f} ({m['lpips_p90']:.4f})" if m.get("lpips") is not None and m.get("lpips_p90") is not None else "—"
            ms_s = f"{m['ms_ssim']:.4f}" if m.get("ms_ssim") is not None else "—"
            cap_snr = f"{m['snr_capture_pct']:.0f}%" if m.get("snr_capture_pct") is not None else "—"
            cap_lp = f"{m['lpips_capture_pct']:.0f}%" if m.get("lpips_capture_pct") is not None else "—"
            lbl = ALL_RECIPES[rk].label if rk in ALL_RECIPES else rk
            lines.append(
                f"| `{lbl}` | `{tot_s:.1f}s` (`{cal_s:.1f}+{q_s:.1f}`) | `{vram_str}` / `{disk_str}` "
                f"| {snr_s} | {lp_s} | {ms_s} | `{cap_snr}` / `{cap_lp}` |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Full path to source BF16/FP16 safetensors model")
    ap.add_argument("--comfyui", default=os.environ.get("COMFYUI_PATH", ""), help="ComfyUI checkout path")
    ap.add_argument("--clip", required=True, help="CLIP / text encoder filename")
    ap.add_argument("--clip-type", default="qwen_image", help="ComfyUI CLIP type")
    ap.add_argument("--vae", default="", help="VAE filename (required for compare --pixels)")
    ap.add_argument("--prompts", default="prompts/default-64.txt", help="Calibration prompt file")
    ap.add_argument("--sample-spec", default="samples/anime-danbooru-64.json", help="Eval sample spec JSON")
    ap.add_argument("--max-samples", type=int, default=32, help="Eval samples per compare run (default: 32)")
    ap.add_argument("--resolution", default="1024", help="Calibration & eval resolution(s), e.g. 1024")
    ap.add_argument("--aspect-ratios", default="1:1,2:3,3:2", help="Aspect ratios, e.g. 1:1,2:3,3:2")
    ap.add_argument("--cfg", type=float, default=1.0, help="Sampling CFG scale (default: 1.0)")
    ap.add_argument("--eval-steps", type=int, default=8, help="Eval denoising steps (default: 8)")
    ap.add_argument("--seed", type=int, default=39, help="Base seed (default: 39)")
    ap.add_argument("--max-ram-gb", type=float, default=16.0, help="Host RAM cap (GiB)")
    ap.add_argument(
        "--formats",
        default="int8_tensorwise,asym_w4a8_int8,convrot_w4a4_i8,convrot_w4a4_i4",
        help="Comma-separated format keys from FORMAT_SPECS",
    )
    ap.add_argument(
        "--recipes",
        default=",".join(DEFAULT_RECIPE_ORDER),
        help="Comma-separated recipe keys from ALL_RECIPES",
    )
    ap.add_argument("--timings-only", action="store_true", help="Skip compare; only measure cold calibration + quantize")
    ap.add_argument("--calib-gpu", default="0", help="Single GPU ID for cold calibration & quantize timing (default: 0)")
    ap.add_argument("--compare-gpus", default="0", help="GPU ID(s) for main.py compare, e.g. 0 or 0,1,2,3")
    ap.add_argument("--attention", default="default", help="ComfyUI attention backend for compare")
    ap.add_argument("--work-dir", required=True, help="Temporary working directory for bundles, models, cache")
    ap.add_argument("--json-out", required=True, help="Output JSON summary path")
    ap.add_argument("--keep-models", action="store_true", help="Keep quantized .safetensors checkpoints after compare")
    args = ap.parse_args(argv)

    model_path = Path(args.model).expanduser().resolve()
    if not model_path.is_file():
        raise SystemExit(f"model not found: {model_path}")
    comfy_path = Path(args.comfyui).expanduser().resolve()
    if not comfy_path.is_dir():
        raise SystemExit(f"ComfyUI directory not found: {comfy_path}")

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    for fk in formats:
        if fk not in FORMAT_SPECS:
            raise SystemExit(f"unknown format key {fk!r}; choices: {sorted(FORMAT_SPECS)}")
    recipes = [r.strip() for r in args.recipes.split(",") if r.strip()]
    for rk in recipes:
        if rk not in ALL_RECIPES:
            raise SystemExit(f"unknown recipe key {rk!r}; choices: {sorted(ALL_RECIPES)}")

    res_list = [int(x.strip()) for x in args.resolution.split(",") if x.strip()]
    ratio_list = [x.strip() for x in args.aspect_ratios.split(",") if x.strip()]

    work = Path(args.work_dir).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    cfg_dir = work / "configs"
    bun_root = work / "bundles"
    mod_dir = work / "models"
    met_dir = work / "metrics"
    cmp_cache = work / "cmp_cache"
    for d in (cfg_dir, bun_root, mod_dir, met_dir, cmp_cache):
        d.mkdir(parents=True, exist_ok=True)

    base_env = dict(os.environ)
    base_env["COMFYUI_PATH"] = str(comfy_path)
    base_env["PYTHONUNBUFFERED"] = "1"
    # Keep cold timing pinned to one GPU cleanly
    single_env = dict(base_env)

    gpu_info = _probe_gpu_info()
    report: dict[str, Any] = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": str(model_path),
        "model_size_bytes": model_path.stat().st_size,
        "gpu": gpu_info,
        "resolution": res_list,
        "aspect_ratios": ratio_list,
        "cfg": args.cfg,
        "eval_steps": args.eval_steps,
        "max_samples": args.max_samples,
        "recipes": recipes,
        "calibrations": {},
        "formats": {},
    }

    # Step 1: Collect ONE isolated cold calibration bundle per unique (hessian_block, dtype, prompts, steps).
    # If `nvfp4` is the ONLY format, let nvfp4 piggyback AWQ directly on pass 1; otherwise collect pure Hessian first.
    only_nvfp4 = formats == ["nvfp4"]
    cal_info: dict[str, dict[str, Any]] = {}
    for rk in recipes:
        rec = ALL_RECIPES[rk]
        if rec.algorithm == "rtn":
            continue
        ck = _bundle_key_for_recipe(rec)
        if ck in cal_info:
            continue
        bdir = bun_root / ck
        if bdir.exists():
            shutil.rmtree(bdir)
        bdir.mkdir(parents=True)

        cal_fmt = "nvfp4" if only_nvfp4 else formats[0]
        cal_cfg = _build_cfg_dict(
            cal_fmt,
            rec,
            clip=args.clip,
            clip_type=args.clip_type,
            vae=args.vae,
            prompts=args.prompts,
            resolution=res_list,
            aspect_ratios=ratio_list,
            cfg_scale=args.cfg,
            seed=args.seed,
            max_ram_gb=args.max_ram_gb,
        )
        cal_cfg_path = cfg_dir / f"cal-{ck}.yaml"
        cal_cfg_path.write_text(yaml.safe_dump(cal_cfg, sort_keys=False), encoding="utf-8")

        if only_nvfp4:
            # For nvfp4-only runs, measure genuine cold piggyback inside Step 2 directly
            cal_info[ck] = {"bundle_dir": str(bdir), "deferred_nvfp4": True}
            continue

        cal_argv = [
            sys.executable,
            str(MAIN_PY),
            "quantize",
            str(cal_cfg_path),
            str(model_path),
            "--calibrate-only",
            "--hessian-dir",
            str(bdir),
            "--comfyui",
            str(comfy_path),
            "--gpus",
            str(args.calib_gpu),
        ]
        cal_s, cal_out = _run_cmd(cal_argv, env=single_env, tag=f"cal:{ck}")
        v_alloc, v_res = _parse_peak_vram_gib(cal_out, None)
        hess_b, awq_b = _dir_safetensors_bytes(bdir)
        cal_info[ck] = {
            "bundle_dir": str(bdir),
            "cal_s": round(cal_s, 2),
            "vram_alloc_gib": v_alloc,
            "vram_reserved_gib": v_res,
            "hessian_bytes": hess_b,
            "awq_bytes": awq_b,
        }
        report["calibrations"][ck] = {k: v for k, v in cal_info[ck].items() if k != "bundle_dir"}

    # Step 2: Quantize & (optionally) compare each format across all requested recipes
    for fk in formats:
        fmt_builds: dict[str, dict[str, Any]] = {}
        built_paths: list[tuple[str, Path]] = []

        for rk in recipes:
            rec = ALL_RECIPES[rk]
            # Skip `diag_4p4s_mse` for asym_w4a8_int8 (always scale: none)
            if rk == "diag_4p4s_mse" and fk == "asym_w4a8_int8":
                continue

            cfg_dict = _build_cfg_dict(
                fk,
                rec,
                clip=args.clip,
                clip_type=args.clip_type,
                vae=args.vae,
                prompts=args.prompts,
                resolution=res_list,
                aspect_ratios=ratio_list,
                cfg_scale=args.cfg,
                seed=args.seed,
                max_ram_gb=args.max_ram_gb,
            )
            cfg_path = cfg_dir / f"{fk}-{rk}.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

            out_ckpt = mod_dir / f"{rk}.safetensors"
            if out_ckpt.exists():
                out_ckpt.unlink()
            mjson = met_dir / f"{fk}-{rk}.json"

            q_argv = [
                sys.executable,
                str(MAIN_PY),
                "quantize",
                str(cfg_path),
                str(model_path),
                str(out_ckpt),
                "--comfyui",
                str(comfy_path),
                "--gpus",
                str(args.calib_gpu),
                "--metrics-json",
                str(mjson),
                "--metrics",
                "summary",
            ]

            ck = _bundle_key_for_recipe(rec)
            is_cold_nvfp4 = fk == "nvfp4" and rec.algorithm != "rtn" and only_nvfp4
            if rec.algorithm != "rtn":
                if is_cold_nvfp4:
                    # Dedicated fresh dir per nvfp4 recipe (so diag_awq vs diag_no_awq stay clean)
                    bdir = bun_root / f"nvfp4-{rk}"
                    if bdir.exists():
                        shutil.rmtree(bdir)
                    bdir.mkdir(parents=True)
                else:
                    bdir = Path(cal_info[ck]["bundle_dir"])
                q_argv += ["--hessian-dir", str(bdir)]

            elapsed, out_txt = _run_cmd(q_argv, env=single_env, tag=f"q:{fk}:{rk}")
            v_alloc, v_res = _parse_peak_vram_gib(out_txt, mjson)

            if rec.algorithm == "rtn":
                fmt_builds[rk] = {
                    "bundle_key": "rtn",
                    "cal_s": 0.0,
                    "quant_s": round(elapsed, 2),
                    "cold_total_s": round(elapsed, 2),
                    "phase1_vram_alloc_gib": v_alloc,
                    "phase1_vram_reserved_gib": v_res,
                    "bundle_bytes": 0,
                    "ckpt_bytes": out_ckpt.stat().st_size if out_ckpt.is_file() else 0,
                }
            elif is_cold_nvfp4:
                hess_b, awq_b = _dir_safetensors_bytes(bdir)
                # Also measure cached Phase 1 time by reading timing or running 1 cached pass?
                # Parse calibration vs quantize split from stdout if available, else record full cold total.
                fmt_builds[rk] = {
                    "bundle_key": ck,
                    "cal_s": 0.0,
                    "quant_s": round(elapsed, 2),
                    "cold_total_s": round(elapsed, 2),
                    "phase0_plus_1_vram_alloc_gib": v_alloc,
                    "phase0_plus_1_vram_reserved_gib": v_res,
                    "bundle_bytes": hess_b,
                    "awq_bytes": awq_b,
                    "ckpt_bytes": out_ckpt.stat().st_size if out_ckpt.is_file() else 0,
                }
                report["calibrations"].setdefault(ck, {
                    "cal_s": None,
                    "vram_alloc_gib": v_alloc,
                    "hessian_bytes": hess_b,
                    "awq_bytes": awq_b,
                })
            else:
                ci = cal_info[ck]
                cal_s = float(ci["cal_s"])
                fmt_builds[rk] = {
                    "bundle_key": ck,
                    "cal_s": round(cal_s, 2),
                    "quant_s": round(elapsed, 2),
                    "cold_total_s": round(cal_s + elapsed, 2),
                    "phase0_vram_alloc_gib": ci["vram_alloc_gib"],
                    "phase1_vram_alloc_gib": v_alloc,
                    "phase1_vram_reserved_gib": v_res,
                    "bundle_bytes": ci["hessian_bytes"],
                    "ckpt_bytes": out_ckpt.stat().st_size if out_ckpt.is_file() else 0,
                }

            built_paths.append((rk, out_ckpt))

        fmt_metrics: dict[str, dict[str, Any]] = {}
        if not args.timings_only and built_paths:
            cmp_json = work / f"compare-{fk}.json"
            cmp_argv = [
                sys.executable,
                str(MAIN_PY),
                "compare",
                str(model_path),
                *[str(p) for _, p in built_paths],
                "--input",
                str(REPO / args.sample_spec),
                "--comfyui",
                str(comfy_path),
                "--clip",
                args.clip,
                "--clip-type",
                args.clip_type,
                "--resolution",
                args.resolution,
                "--aspect-ratios",
                args.aspect_ratios,
                "--cfg",
                str(args.cfg),
                "--steps",
                str(args.eval_steps),
                "--seed",
                str(args.seed),
                "--max-samples",
                str(args.max_samples),
                "--cache-dir",
                str(cmp_cache),
                "--gpus",
                str(args.compare_gpus),
                "--attention",
                args.attention,
                "--json",
                str(cmp_json),
                "--force",
            ]
            if args.vae:
                cmp_argv += ["--vae", args.vae, "--pixels", "final"]
            _run_cmd(cmp_argv, env=base_env, tag=f"cmp:{fk}")
            fmt_metrics = _extract_compare_metrics(cmp_json, [rk for rk, _ in built_paths])

        report["formats"][fk] = {
            "builds": fmt_builds,
            "metrics": fmt_metrics,
        }

        if not args.keep_models:
            for _, p in built_paths:
                if p.is_file():
                    p.unlink()

        # Persist incremental progress after every format
        jout = Path(args.json_out).expanduser().resolve()
        jout.parent.mkdir(parents=True, exist_ok=True)
        jout.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + format_markdown_summary(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
