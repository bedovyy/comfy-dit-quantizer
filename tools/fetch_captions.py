#!/usr/bin/env python
"""Build Anima prompt sets from danbooru tag captions, without touching images.

The captions come from CaptionEmporium/anime-caption-danbooru-2021-sfw-5m-hq
through the datasets-server row API, so only the rows we ask for are fetched --
no image is downloaded and nothing is crawled. The output goes wherever --out
points; keep it outside the repo.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ditquant.ptq.progress import Bar  # noqa: E402

API = "https://datasets-server.huggingface.co/rows"
DATASET = "CaptionEmporium/anime-caption-danbooru-2021-sfw-5m-hq"
QUALITY = "masterpiece, best quality, score_7, safe"
# Row order follows the danbooru id, so a spread of offsets samples different
# eras and tagging conventions instead of one artist's neighbourhood.
OFFSETS = (0, 3_000, 9_000, 30_000, 90_000, 300_000, 700_000, 1_200_000)


def fetch(offset: int, length: int = 100) -> list[dict]:
    query = urllib.parse.urlencode(
        {"dataset": DATASET, "config": "default", "split": "train", "offset": offset, "length": length}
    )
    with urllib.request.urlopen(f"{API}?{query}", timeout=90) as r:
        return json.load(r)["rows"]


def tags_of(caption: str) -> list[str]:
    out = []
    for raw in caption.split(","):
        tag = raw.strip()
        if not tag or len(tag) > 40:
            continue
        if tag.startswith("anime style picture of"):  # mldanbooru meta tag
            continue
        out.append(tag)
    return out


def collect(min_tags: int, max_tags: int) -> list[list[str]]:
    seen: set[frozenset] = set()
    keep: list[list[str]] = []
    bar = Bar(len(OFFSETS), desc="offsets")
    try:
        for offset in OFFSETS:
            bar.set_desc(f"offset {offset}")
            for row in fetch(offset):
                tags = tags_of(row["row"].get("mldanbooru_tag_caption") or "")
                if not (min_tags <= len(tags) <= max_tags):
                    continue
                key = frozenset(tags)
                if key in seen:
                    continue
                seen.add(key)
                keep.append(tags)
            bar.step()
    finally:
        bar.close()
    return keep


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, help="directory for the prompt files")
    p.add_argument("--calib", type=int, default=64, help="calibration prompts")
    p.add_argument("--eval", type=int, default=8, help="evaluation prompts")
    p.add_argument("--min-tags", type=int, default=12)
    p.add_argument("--max-tags", type=int, default=40)
    p.add_argument("--seed", type=int, default=39)
    p.add_argument("--clip", default="/ai/data/sd/models/text_encoders/qwen_3_06b_base.safetensors")
    p.add_argument("--vae", default="/ai/data/sd/models/VAE/qwen_image_vae.safetensors")
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--steps", type=int, default=8)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pool = collect(args.min_tags, args.max_tags)
    want = args.calib + args.eval
    if len(pool) < want:
        raise SystemExit(f"only {len(pool)} usable captions, need {want}")
    random.Random(args.seed).shuffle(pool)

    def prompt(tags: list[str]) -> str:
        return f"{QUALITY}, " + ", ".join(tags)

    calib = [prompt(t) for t in pool[: args.calib]]
    evals = [prompt(t) for t in pool[args.calib : want]]

    (out / "anima-calib.txt").write_text("\n".join(calib) + "\n", encoding="utf-8")
    samples = {
        "clip": {"path": args.clip, "type": "qwen_image"},
        "vae": {"path": args.vae},
        "samples": [
            {
                "name": f"danbooru-{i:02d}",
                "prompt": text,
                "seed": 1000 + i,
                "steps": args.steps,
                "width": args.size,
                "height": args.size,
            }
            for i, text in enumerate(evals)
        ],
    }
    (out / "anima-eval.json").write_text(json.dumps(samples, indent=2) + "\n", encoding="utf-8")
    print(f"{len(pool)} captions; wrote {len(calib)} calib and {len(evals)} eval to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
