#!/usr/bin/env python
"""Tile the last-step images of one run into a single sheet for review.

Rows are samples, columns are models, so a difference that only shows up on one
prompt is visible instead of averaged away. The column order follows the model
list recorded in results.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

LABEL_H = 26


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, help="directory holding results.json and images/")
    p.add_argument("--samples", default="", help="comma separated sample names (default: all)")
    p.add_argument("--out", required=True)
    p.add_argument("--step", type=int, default=-1, help="which step to show (default: last)")
    p.add_argument("--width", type=int, default=384, help="per tile width")
    p.add_argument("--with-reference", action="store_true", help="also show the bf16 reference")
    p.add_argument("--models", default="", help="comma separated names or suffixes to keep")
    args = p.parse_args()

    run = Path(args.run)
    meta = json.loads((run / "results.json").read_text())
    models = [m["name"] for m in meta["models"]]
    if not args.with_reference:
        models = [m for m in models if m != meta["reference"]]
    if args.models:
        keep = [m.strip() for m in args.models.split(",") if m.strip()]
        models = [m for m in models if any(m == k or m.endswith(k) for k in keep)]
    wanted = [s for s in args.samples.split(",") if s] or [s["name"] for s in meta["samples"]]
    steps = max(int(s["steps"]) for s in meta["samples"])
    step = args.step if args.step >= 0 else steps - 1

    images = run / "images"
    cols, rows = len(models), len(wanted)
    sheet = Image.new("RGB", (args.width * cols, (args.width + LABEL_H) * rows), "white")
    draw = ImageDraw.Draw(sheet)

    for r, sample in enumerate(wanted):
        for c, model in enumerate(models):
            path = images / f"{model}__{sample}__s{step:03d}.png"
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
