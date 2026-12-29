#!/usr/bin/env python3
"""Tile images of a comparison run into a compact visual review sheet.

Rows are samples, columns are models, so single-prompt failures jump out instead
of being averaged away.

Features:
- `--worst N`: automatically pick only the N worst samples from `results.json`
  (ranked by `lpips`, `patch_lpips`, `dists`, `snr`, or `ms_ssim`) and include
  the reference column side-by-side so you inspect 1 compact sheet instead of
  hundreds of PNGs.
- Metric overlay: stamps each tile's `SNR / LPIPS / DISTS` in its label bar.
- `--diff`: adds an amplified `5x |orig - quant|` residual heatmap panel beside
  each candidate model so subtle color, texture, or facial drift is obvious.
- Parallel PIL decode/resize via ThreadPoolExecutor.
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

LABEL_H = 30
SORT_SPECS = {
    # metric_name -> (source, key, higher_is_worse)
    "lpips": ("pixel", "px_lpips", True),
    "patch_lpips": ("pixel", "px_lpips_patch", True),
    "dists": ("pixel", "px_dists", True),
    "ms_ssim": ("pixel", "px_ms_ssim", False),
    "psnr": ("pixel", "px_psnr", False),
    "snr": ("latent", "snr_db", False),
}


def safe(name: str) -> str:
    """Same filename escaping compare_latents.py uses when it writes the PNGs."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "x"


def resolve_run(args) -> tuple[Path, Path]:
    """Find the results JSON and the images, in either layout this repo writes.

    A manual run leaves `<dir>/results.json` and `<dir>/images/`; the WebUI
    leaves `<prefix>.json` and `<prefix>.images/` beside each other. --json and
    --images win over both.
    """
    if args.json:
        json_path = Path(args.json)
        if args.images:
            return json_path, Path(args.images)
        prefixed = Path(str(json_path.with_suffix("")) + ".images")
        return json_path, prefixed if prefixed.is_dir() else json_path.parent / "images"
    if not args.run:
        raise SystemExit("give --run (a directory or a run prefix), or --json")
    run = Path(args.run)
    if (run / "results.json").is_file():
        return run / "results.json", Path(args.images) if args.images else run / "images"
    prefixed = Path(str(run) + ".json")
    if prefixed.is_file():
        images = Path(args.images) if args.images else Path(str(run) + ".images")
        return prefixed, images
    raise SystemExit(f"{run}: no results.json and no {prefixed.name}")


def _index_metrics(meta: dict, step: int) -> tuple[dict[tuple[str, str], dict], dict[tuple[str, str], dict]]:
    lat_map: dict[tuple[str, str], dict] = {}
    for r in meta.get("final_rows") or []:
        lat_map[(r["model"], r["sample"])] = r
    px_map: dict[tuple[str, str], dict] = {}
    for r in meta.get("pixel_rows") or []:
        key = (r["model"], r["sample"])
        if int(r.get("step", step)) == step or key not in px_map:
            px_map[key] = r
    return lat_map, px_map


def select_worst_samples(
    samples: list[str],
    models: list[str],
    ref: str,
    lat_map: dict[tuple[str, str], dict],
    px_map: dict[tuple[str, str], dict],
    *,
    sort_by: str = "auto",
    limit: int = 6,
) -> tuple[list[str], str]:
    """Rank samples by worst regression across the selected candidate models."""
    candidates = [m for m in models if m != ref]
    if sort_by == "auto":
        if any("px_lpips" in r for r in px_map.values()):
            sort_by = "lpips"
        elif any("snr_db" in r for r in lat_map.values()):
            sort_by = "snr"
        elif any("px_ms_ssim" in r for r in px_map.values()):
            sort_by = "ms_ssim"
        elif any("px_psnr" in r for r in px_map.values()):
            sort_by = "psnr"
        else:
            sort_by = "snr"
    source, key, higher_is_worse = SORT_SPECS[sort_by]
    table = px_map if source == "pixel" else lat_map

    scored: list[tuple[float, str]] = []
    for s in samples:
        vals = [
            float(table[(m, s)][key])
            for m in candidates
            if (m, s) in table and key in table[(m, s)]
        ]
        if not vals:
            continue
        # Use worst score across candidate models so any single-model failure surfaces.
        worst_val = max(vals) if higher_is_worse else min(vals)
        scored.append((worst_val, s))

    scored.sort(key=lambda item: item[0], reverse=higher_is_worse)
    picked = [s for _, s in scored[: max(1, limit)]]
    return (picked or samples[: max(1, limit)]), sort_by


def _tile_label(sample: str, model: str, ref: str, lat: dict | None, px: dict | None) -> str:
    if model == ref:
        return f"{sample} / {model} (ref)"
    parts = [f"{sample} / {model}"]
    nums = []
    if lat and "snr_db" in lat:
        nums.append(f"SNR {float(lat['snr_db']):.1f}")
    if px and "px_lpips" in px:
        nums.append(f"LP {float(px['px_lpips']):.3f}")
    if px and "px_lpips_patch" in px:
        nums.append(f"P {float(px['px_lpips_patch']):.2f}")
    if px and "px_dists" in px:
        nums.append(f"DI {float(px['px_dists']):.3f}")
    if nums:
        parts.append(" | ".join(nums))
    return "\n".join(parts)


def _diff_tile(ref_img: Image.Image, cand_img: Image.Image, gain: float = 5.0) -> Image.Image:
    """Amplified RGB error heatmap (`gain * |ref - cand|`), grayscale-to-heat tinted."""
    a = np.asarray(ref_img, dtype=np.float32)
    b = np.asarray(cand_img, dtype=np.float32)
    err = np.abs(a - b) * gain
    mag = np.clip(err.mean(axis=2), 0.0, 255.0) / 255.0
    # Inferno-like high-contrast ramp: black -> crimson -> orange -> yellow-white
    r = np.clip(mag * 2.5, 0.0, 1.0)
    g = np.clip((mag - 0.35) * 2.2, 0.0, 1.0)
    bl = np.clip((mag - 0.72) * 3.5, 0.0, 1.0)
    rgb = np.stack([r, g, bl], axis=2) * 255.0
    return Image.fromarray(rgb.round().astype(np.uint8))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", help="run directory (results.json + images/) or a run prefix (X.json + X.images/)")
    p.add_argument("--json", help="results JSON, when it is not where --run looks")
    p.add_argument("--images", help="image directory, when it is not where --run looks")
    p.add_argument("--samples", default="", help="comma separated sample names (default: all)")
    p.add_argument("--out", required=True)
    p.add_argument("--step", type=int, default=-1, help="which step to show (default: last)")
    p.add_argument("--width", type=int, default=384, help="per tile width")
    p.add_argument("--with-reference", action="store_true", help="also show the bf16 reference")
    p.add_argument("--no-reference", action="store_true", help="omit reference even with --worst")
    p.add_argument("--models", default="", help="comma separated names or suffixes to keep")
    p.add_argument(
        "--worst",
        type=int,
        default=0,
        metavar="N",
        help="auto-select the N worst samples by --sort-by (implies --with-reference unless --no-reference)",
    )
    p.add_argument(
        "--sort-by",
        choices=("auto", "lpips", "patch_lpips", "dists", "ms_ssim", "psnr", "snr"),
        default="auto",
        help="metric used to rank samples when --worst is set (default: auto -> lpips else snr/psnr)",
    )
    p.add_argument(
        "--diff",
        action="store_true",
        help="add an amplified 5x |orig - quant| residual heatmap column beside each candidate",
    )
    args = p.parse_args(argv)

    json_path, images = resolve_run(args)
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    ref = meta["reference"]
    raw_models = meta.get("models") or []
    models = [m["name"] if isinstance(m, dict) else str(m) for m in raw_models]
    include_ref = (args.with_reference or args.worst > 0) and not args.no_reference
    if include_ref and ref not in models:
        models = [ref] + models
    if not include_ref:
        models = [m for m in models if m != ref]
    if args.models:
        keep = [m.strip() for m in args.models.split(",") if m.strip()]
        models = [
            m for m in models
            if (include_ref and m == ref) or any(m == k or m.endswith(k) for k in keep)
        ]

    raw_samples = meta.get("samples") or []
    sample_names = [s["name"] if isinstance(s, dict) else str(s) for s in raw_samples]
    if args.step >= 0:
        step = args.step
    elif meta.get("final_rows"):
        step = max(int(r.get("step", 0)) for r in meta["final_rows"])
    elif meta.get("pixel_rows"):
        step = max(int(r.get("step", 0)) for r in meta["pixel_rows"])
    elif raw_samples and isinstance(raw_samples[0], dict) and "steps" in raw_samples[0]:
        step = max(int(s["steps"]) for s in raw_samples)
    elif meta.get("steps"):
        step = max(int(st) for st in meta["steps"])
    else:
        step = 0
    lat_map, px_map = _index_metrics(meta, step)

    wanted = [s for s in args.samples.split(",") if s] or sample_names
    if args.worst > 0:
        wanted, used_sort = select_worst_samples(
            wanted, models, ref, lat_map, px_map, sort_by=args.sort_by, limit=args.worst
        )
        print(f"auto-selected worst {len(wanted)} sample(s) by {used_sort}: {', '.join(wanted)}")

    # Build column layout: optionally insert a diff heatmap tile right after each non-ref model.
    columns: list[tuple[str, bool]] = []  # (model_name, is_diff)
    for m in models:
        columns.append((m, False))
        if args.diff and m != ref:
            columns.append((m, True))

    resample = getattr(Image, "Resampling", Image).LANCZOS
    tile_w = args.width

    # Preload & resize needed PNGs in parallel (supports both flat dirs and compare_cache).
    images_root = images
    if not args.images and meta.get("images_dir"):
        cand_root = Path(meta["images_dir"])
        if cand_root.is_dir():
            images_root = cand_root
    meta_images = meta.get("images") if isinstance(meta.get("images"), dict) else {}
    needed_models = set(models) | ({ref} if args.diff else set())
    paths_to_load: list[tuple[str, str, Path]] = []
    for sample in wanted:
        for m in needed_models:
            path = None
            listed = ((meta_images.get(m) or {}).get(sample)) or []
            if isinstance(listed, list) and listed:
                suffixes = (f"s{step:03d}.png", f"s{step:03d}.webp")
                chosen = next((f for f in listed if str(f).lower().endswith(suffixes)), listed[-1])
                cand = images_root / str(chosen)
                if cand.is_file():
                    path = cand
            if path is None:
                for ext in (".png", ".webp"):
                    fallback = images_root / f"{safe(m)}__{safe(sample)}__s{step:03d}{ext}"
                    if fallback.is_file():
                        path = fallback
                        break
            if path is not None:
                paths_to_load.append((m, sample, path))

    def _load_resized(item: tuple[str, str, Path]) -> tuple[str, str, Image.Image]:
        m, s, path = item
        img = Image.open(path).convert("RGB")
        if img.size != (tile_w, tile_w):
            img = img.resize((tile_w, tile_w), resample)
        return m, s, img

    loaded: dict[tuple[str, str], Image.Image] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for m, s, img in pool.map(_load_resized, paths_to_load):
            loaded[(m, s)] = img

    cols, rows = len(columns), len(wanted)
    sheet = Image.new("RGB", (tile_w * cols, (tile_w + LABEL_H) * rows), "white")
    draw = ImageDraw.Draw(sheet)

    for r, sample in enumerate(wanted):
        ref_tile = loaded.get((ref, sample))
        for c, (model, is_diff) in enumerate(columns):
            x, y = c * tile_w, r * (tile_w + LABEL_H)
            if is_diff:
                cand_tile = loaded.get((model, sample))
                if ref_tile is not None and cand_tile is not None:
                    sheet.paste(_diff_tile(ref_tile, cand_tile), (x, y + LABEL_H))
                    draw.text((x + 4, y + 6), f"{sample} / {model} |diff|x5", fill="black")
                continue
            tile = loaded.get((model, sample))
            if tile is None:
                continue
            sheet.paste(tile, (x, y + LABEL_H))
            label = _tile_label(sample, model, ref, lat_map.get((model, sample)), px_map.get((model, sample)))
            draw.text((x + 4, y + 3), label, fill="black")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, compress_level=1)
    print(f"{sheet.size[0]}x{sheet.size[1]} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
