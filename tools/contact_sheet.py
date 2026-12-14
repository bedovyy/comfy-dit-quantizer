#!/usr/bin/env python
"""Tile the last-step images of one run into a single sheet for review.

Rows are samples, columns are models, so a difference that only shows up on one
prompt is visible instead of averaged away. The column order follows the model
list recorded in results.json.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw

LABEL_H = 26


def safe(name: str) -> str:
    """Same filename escaping compare_latents.py uses when it writes the PNGs."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "x"


def resolve_run(args) -> tuple[Path, Path]:
    """Find the results JSON and the images, in either layout this repo writes.

    A manual run leaves `<dir>/results.json` and `<dir>/images/`; the WebUI's T2
    leaves `<prefix>.json` and `<prefix>.images/` beside each other. --json and
    --images win over both.
    """
    if args.json:
        json_path = Path(args.json)
        if args.images:
            return json_path, Path(args.images)
        # <prefix>.images is the WebUI layout; a bare results.json keeps its
        # images in a sibling directory instead.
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


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", help="run directory (results.json + images/) or a run prefix (X.json + X.images/)")
    p.add_argument("--json", help="results JSON, when it is not where --run looks")
    p.add_argument("--images", help="image directory, when it is not where --run looks")
    p.add_argument("--samples", default="", help="comma separated sample names (default: all)")
    p.add_argument("--out", required=True)
    p.add_argument("--step", type=int, default=-1, help="which step to show (default: last)")
    p.add_argument("--width", type=int, default=384, help="per tile width")
    p.add_argument("--with-reference", action="store_true", help="also show the bf16 reference")
    p.add_argument("--models", default="", help="comma separated names or suffixes to keep")
    args = p.parse_args()

    json_path, images = resolve_run(args)
    meta = json.loads(json_path.read_text())
    models = [m["name"] for m in meta["models"]]
    if not args.with_reference:
        models = [m for m in models if m != meta["reference"]]
    if args.models:
        keep = [m.strip() for m in args.models.split(",") if m.strip()]
        models = [m for m in models if any(m == k or m.endswith(k) for k in keep)]
    wanted = [s for s in args.samples.split(",") if s] or [s["name"] for s in meta["samples"]]
    steps = max(int(s["steps"]) for s in meta["samples"])
    step = args.step if args.step >= 0 else steps - 1

    cols, rows = len(models), len(wanted)
    sheet = Image.new("RGB", (args.width * cols, (args.width + LABEL_H) * rows), "white")
    draw = ImageDraw.Draw(sheet)

    for r, sample in enumerate(wanted):
        for c, model in enumerate(models):
            path = images / f"{safe(model)}__{safe(sample)}__s{step:03d}.png"
            if not path.exists():
                continue
            tile = Image.open(path).convert("RGB")
            resample = getattr(Image, "Resampling", Image).LANCZOS
            tile = tile.resize((args.width, args.width), resample)
            x, y = c * args.width, r * (args.width + LABEL_H)
            sheet.paste(tile, (x, y + LABEL_H))
            draw.text((x + 4, y + 6), f"{sample} / {model}", fill="black")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"{sheet.size[0]}x{sheet.size[1]} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
