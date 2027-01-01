#!/usr/bin/env python3
"""Build diverse Danbooru calibration and evaluation prompt sets from real Danbooru tags.

Fetches rows from `isek-ai/danbooru-tags-2016-2023` (`config=safe`, `split=train`)
through the HuggingFace datasets-server row API — no images are downloaded and
nothing is crawled. Posts are filtered to high-score general-audience (`rating=g`)
entries and stratified across 8 visual categories (solo female, solo male,
multi-person/crowd, scenery/architecture, animals/creatures, interior/still-life,
fantasy/action/mecha, and lighting/style compositions) so even a small `--max-samples 12`
slice covers the full distribution.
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
DATASET = "isek-ai/danbooru-tags-2016-2023"
CONFIG = "safe"
SPLIT = "train"

# Spread offsets across eras/IDs so tags span diverse styles and compositions.
OFFSETS = (
    1_000, 15_000, 45_000, 90_000, 150_000, 240_000, 350_000, 480_000,
    620_000, 780_000, 950_000, 1_150_000, 1_350_000, 1_550_000, 1_800_000, 2_100_000,
)

# Tags that usually indicate multi-panel comics, rough sketches, or text dumps
# rather than single-frame full illustrations.
SKIP_TAGS = {
    "comic", "4koma", "2koma", "3koma", "5koma", "6+koma", "manga", "silent comic",
    "speech bubble", "thought bubble", "english text", "japanese text", "chinese text",
    "korean text", "translated", "translation request", "commentary", "commentary request",
    "sketch", "rough sketch", "lineart", "unfinished", "wip", "doodle",
    "character sheet", "reference sheet", "model sheet", "expression chart",
    "multiple views", "turnaround", "split screen", "panel", "border", "white border",
    "photo (medium)", "cosplay", "3d", "pixel art", "oekaki",
}

STRIP_TAGS = {
    "highres", "absurdres", "incredibly absurdres", "huge filesize", "bad id",
    "bad pixiv id", "bad twitter id", "commentary", "commentary typo", "dated",
    "signature", "watermark", "artist name", "twitter username", "web address",
    "patrons", "checkered background", "transparent background",
}

CATEGORIES: list[tuple[str, str]] = [
    ("solo_female", "Solo female portraits & upper/full-body scenes"),
    ("solo_male", "Solo male characters & portraits"),
    ("multi_person", "Two or more people, couples, groups & crowds"),
    ("scenery_bg", "Landscapes, cityscapes, sky, architecture & no-humans scenes"),
    ("animals_creatures", "Animals, pets, birds, dragons & creatures"),
    ("interior_still", "Interiors, cafes, libraries, flowers, food & still life"),
    ("action_fantasy", "Action, weapons, magic, wings, armor, mecha & vehicles"),
    ("lighting_style", "Dramatic lighting, reflections, dynamic angles & artistic media"),
]


def fetch(offset: int, length: int = 100) -> list[dict]:
    query = urllib.parse.urlencode(
        {"dataset": DATASET, "config": CONFIG, "split": SPLIT, "offset": offset, "length": length}
    )
    req = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": "comfy-dit-quantizer/0.2"})
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.load(r).get("rows", [])


def clean_tags(raw: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for part in (raw or "").split(","):
        tag = part.strip()
        if not tag or len(tag) > 42 or tag in STRIP_TAGS or tag in seen:
            continue
        seen.add(tag)
        out.append(tag)
    return out


def classify(tags: list[str]) -> str | None:
    s = set(tags)
    if s & SKIP_TAGS:
        return None
    # Keep monochrome rare so color/material coverage stays rich
    is_mono = bool(s & {"monochrome", "greyscale"})
    if is_mono and not (s & {"traditional media", "ink (medium)", "watercolor (medium)"}):
        return None

    # Priority order from rarer/more specific regimes to common solo_female
    if (s & {"no humans", "scenery", "landscape", "cityscape", "architecture", "ruins", "mountain", "waterfall"}) and not (s & {"1girl", "1boy", "2girls", "2boys"}):
        return "scenery_bg"
    if s & {"cat", "dog", "bird", "dragon", "fox", "wolf", "horse", "butterfly", "fish", "whale", "owl", "rabbit", "deer", "bear", "tiger", "lion", "pokemon (creature)"}:
        return "animals_creatures"
    if s & {"mecha", "robot", "armor", "sword", "katana", "bow (weapon)", "gun", "magic", "fire", "lightning", "explosion", "wings", "angel wings", "dragon wings", "car", "motorcycle", "train", "airplane", "spaceship", "ship"}:
        return "action_fantasy"
    if s & {"2girls", "3girls", "4girls", "5girls", "6+girls", "multiple girls", "2boys", "3boys", "multiple boys", "crowd", "group"} or ("1girl" in s and "1boy" in s):
        return "multi_person"
    if s & {"food", "cake", "coffee", "tea", "cafe", "restaurant", "library", "bookshelf", "classroom", "bedroom", "kitchen", "still life", "bouquet", "vase", "teacup", "table"}:
        return "interior_still"
    if s & {"backlighting", "dramatic lighting", "lens flare", "reflection", "water reflection", "dutch angle", "from above", "from below", "fisheye", "watercolor (medium)", "oil painting (medium)", "traditional media", "stained glass", "sunset", "starry sky", "night sky", "neon lights"}:
        return "lighting_style"
    if "1boy" in s and "1girl" not in s:
        return "solo_male"
    if "1girl" in s:
        return "solo_female"
    if s & {"sky", "cloud", "forest", "ocean", "sea", "beach", "building", "street", "city", "tree", "flower"}:
        return "scenery_bg"
    return None


def collect_stratified(
    per_cat_target: int,
    *,
    min_tags: int,
    max_tags: int,
    min_score: int,
    seed: int,
) -> dict[str, list[list[str]]]:
    buckets: dict[str, list[list[str]]] = {k: [] for k, _ in CATEGORIES}
    seen_sets: set[frozenset[str]] = set()
    rng = random.Random(seed)
    offsets = list(OFFSETS)
    rng.shuffle(offsets)

    bar = Bar(len(offsets), desc="danbooru")
    try:
        for offset in offsets:
            if all(len(v) >= per_cat_target for v in buckets.values()):
                break
            bar.set_desc(f"offset {offset}")
            try:
                rows = fetch(offset, length=100)
            except Exception as exc:
                print(f"warning: offset {offset} failed: {exc}", file=sys.stderr)
                bar.step()
                continue
            for item in rows:
                row = item.get("row") or {}
                if str(row.get("rating") or "").lower() != "g":
                    continue
                try:
                    score = int(row.get("score") or 0)
                except (TypeError, ValueError):
                    score = 0
                if score < min_score:
                    continue
                general = clean_tags(row.get("general") or "")
                if not (min_tags <= len(general) <= max_tags):
                    continue
                cat = classify(general)
                if cat is None or len(buckets[cat]) >= per_cat_target:
                    continue
                key = frozenset(general[:16])
                if key in seen_sets:
                    continue
                seen_sets.add(key)
                buckets[cat].append(general)
            bar.step()
    finally:
        bar.close()

    for cat in buckets:
        rng.shuffle(buckets[cat])
    return buckets


def _interleave(buckets: dict[str, list[list[str]]], start: int, count: int) -> list[tuple[str, list[str]]]:
    """Round-robin across all categories so any prefix slice stays balanced."""
    out: list[tuple[str, list[str]]] = []
    idx = start
    while len(out) < count:
        added = False
        for cat, _ in CATEGORIES:
            items = buckets[cat]
            if idx < len(items):
                out.append((cat, items[idx]))
                added = True
                if len(out) >= count:
                    break
        if not added:
            break
        idx += 1
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-calib", type=Path, default=Path("prompts/anime-danbooru-64.txt"),
                   help="output calibration prompt .txt file")
    p.add_argument("--out-eval", type=Path, default=Path("samples/anime-danbooru-64.json"),
                   help="output Compare sample spec .json file")
    p.add_argument("--calib", type=int, default=64, help="calibration prompt count (default 64)")
    p.add_argument("--eval", type=int, default=64, help="evaluation sample count (default 64)")
    p.add_argument("--min-tags", type=int, default=14)
    p.add_argument("--max-tags", type=int, default=36)
    p.add_argument("--min-score", type=int, default=8)
    p.add_argument("--seed", type=int, default=39)
    p.add_argument("--prefix", default="", help="optional quality prefix for calib lines")
    p.add_argument("--eval-prefix", default="masterpiece, best quality, score_7, safe",
                   help="quality prefix for eval prompts (default Anima style)")
    p.add_argument("--clip", default="qwen_3_06b_base.safetensors")
    p.add_argument("--clip-type", default="qwen_image")
    p.add_argument("--vae", default="qwen_image_vae.safetensors")
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--steps", type=int, default=8)
    args = p.parse_args(argv)

    per_cat = max(4, (args.calib + args.eval + len(CATEGORIES) - 1) // len(CATEGORIES) + 2)
    buckets = collect_stratified(
        per_cat,
        min_tags=args.min_tags,
        max_tags=args.max_tags,
        min_score=args.min_score,
        seed=args.seed,
    )
    counts = {k: len(v) for k, v in buckets.items()}
    total_found = sum(counts.values())
    if total_found < args.calib + args.eval:
        raise SystemExit(f"only {total_found} stratified posts found ({counts}), need {args.calib + args.eval}")

    # Split each bucket cleanly into calibration half vs disjoint evaluation half
    calib_buckets: dict[str, list[list[str]]] = {}
    eval_buckets: dict[str, list[list[str]]] = {}
    per_calib = max(1, args.calib // len(CATEGORIES))
    for cat, items in buckets.items():
        calib_buckets[cat] = items[:per_calib]
        eval_buckets[cat] = items[per_calib:]

    calib_pairs = _interleave(calib_buckets, 0, args.calib)
    eval_pairs = _interleave(eval_buckets, 0, args.eval)

    def fmt(tags: list[str], prefix: str) -> str:
        body = ", ".join(tags)
        return f"{prefix}, {body}" if prefix else body

    # Write calibration .txt grouped by category with comments
    calib_lines = [
        "# Authentic Danbooru tag calibration prompts (64 prompts, 8 categories x 8).",
        f"# Source: HuggingFace `{DATASET}` (config={CONFIG}, rating=g, score>={args.min_score}).",
        "# Pure Danbooru general tags — compatible with Anima, Illustrious, NoobAI, Pony, and anime DiTs.",
        "# Zero overlap with `samples/anime-danbooru-64.json`.",
        "",
    ]
    for cat, desc in CATEGORIES:
        cat_items = [t for c, t in calib_pairs if c == cat]
        if not cat_items:
            continue
        calib_lines.append(f"# {desc}")
        for t in cat_items:
            calib_lines.append(fmt(t, args.prefix))
        calib_lines.append("")

    args.out_calib.parent.mkdir(parents=True, exist_ok=True)
    args.out_calib.write_text("\n".join(calib_lines).rstrip() + "\n", encoding="utf-8")

    # Write evaluation .json interleaved round-robin so `--max-samples 12` covers all 8 categories.
    # Leave clip/vae unset so the preset stays model-agnostic (CLI --clip/--vae or WebUI supplies them).
    samples_obj = {
        "steps": args.steps,
        "width": args.size,
        "height": args.size,
        "cfg": 1.0,
        "sampler": "euler",
        "negative": "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts",
        "samples": [
            {
                "name": f"{cat}-{i:02d}",
                "prompt": fmt(tags, args.eval_prefix),
                "seed": 1000 + i,
            }
            for i, (cat, tags) in enumerate(eval_pairs)
        ],
    }
    args.out_eval.parent.mkdir(parents=True, exist_ok=True)
    args.out_eval.write_text(json.dumps(samples_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"wrote {len(calib_pairs)} calib -> {args.out_calib} and "
        f"{len(eval_pairs)} eval -> {args.out_eval} (buckets: {counts})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
