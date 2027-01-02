"""Sampling overrides shared by the comparison tools.

`--steps` means "sampling steps" in every tool here, so the ones that walk a
trajectory take the flags from one place instead of each declaring a copy.
`compare_images.py` is the exception by nature: it reports *existing* steps, so
it takes `--at` rather than `--steps`.
"""
from __future__ import annotations

import argparse
import math


def add_sampling_overrides(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--steps", type=int, help="override sampling steps for every sample")
    ap.add_argument("--cfg", type=float, help="override the CFG scale")
    ap.add_argument("--sampler", help="override the sampler name, e.g. euler")
    ap.add_argument("--scheduler", help="override the scheduler name, e.g. simple")
    ap.add_argument("--size", type=int, metavar="PX", help="override width and height")
    ap.add_argument("--width", type=int, metavar="PX", help="override width for every sample")
    ap.add_argument("--height", type=int, metavar="PX", help="override height for every sample")
    ap.add_argument(
        "--resolution",
        metavar="PX[,PX]",
        help="override sample resolutions via area-preserving bucket(s), e.g. 1024 or 1024,1536",
    )
    ap.add_argument(
        "--aspect-ratios",
        metavar="R[,R]",
        help="aspect ratio bucket(s) paired with --resolution (or spec size), e.g. 1:1,2:3,3:2",
    )
    ap.add_argument(
        "--resolution-multiple",
        type=int,
        choices=(16, 32, 64),
        default=None,
        metavar="N",
        help="pixel alignment multiple for non-square buckets (16, 32, or 64; default: 64)",
    )
    ap.add_argument(
        "--frames",
        type=int,
        metavar="N",
        help="override video frame count for video/AV models (e.g. 21 for Wan, 22/39 for MiniMax H3)",
    )
    ap.add_argument("--seed", type=int, help="override base seed (also seeds --sample-order random)")
    return ap


def apply_overrides(
    samples: list[dict],
    args,
    *,
    spec_indices: dict[str, int] | None = None,
) -> list[dict]:
    """Command-line sampling settings win over the spec, for every sample.

    Models disagree about what a sane schedule is -- 4 steps at cfg 1 for a
    distilled model, 30 at cfg 4.5 for a base one -- so the spec carries its own
    defaults, and these flags let a run be retuned without editing it.
    """
    raw_res = getattr(args, "resolution", None)
    raw_ratios = getattr(args, "aspect_ratios", None)
    has_buckets = bool((raw_res is not None and str(raw_res).strip()) or (raw_ratios is not None and str(raw_ratios).strip()))
    has_fixed = any(
        getattr(args, k, None) is not None for k in ("size", "width", "height")
    )
    if has_buckets and has_fixed:
        raise SystemExit(
            "error: --resolution/--aspect-ratios cannot be combined with --size/--width/--height"
        )

    explicit_buckets: list[tuple[int, int]] | None = None
    ratios_list: list[str] | None = None
    res_multiple: int | None = None
    if has_buckets:
        from ditquant.safetensors_meta import (
            bucket_for_prompt,
            normalize_resolution_multiple,
            parse_aspect_ratios_arg,
            parse_resolutions_arg,
            resolution_buckets,
        )

        try:
            res_multiple = normalize_resolution_multiple(
                getattr(args, "resolution_multiple", None)
            )
            ratios_list = (
                parse_aspect_ratios_arg(str(raw_ratios))
                if (raw_ratios is not None and str(raw_ratios).strip())
                else None
            )
            if raw_res is not None and str(raw_res).strip():
                res_list = parse_resolutions_arg(str(raw_res))
                explicit_buckets = resolution_buckets(
                    res_list, ratios_list, multiple=res_multiple
                )
        except ValueError as exc:
            raise SystemExit(f"error: {exc}") from exc

    for i, s in enumerate(samples):
        if args.steps is not None:
            s["steps"] = args.steps
        if args.cfg is not None:
            s["cfg"] = args.cfg
        if args.sampler:
            s["sampler"] = args.sampler
        if getattr(args, "scheduler", None):
            s["scheduler"] = args.scheduler
        if has_buckets:
            orig_idx = (
                spec_indices.get(s.get("name", ""), i)
                if spec_indices is not None
                else i
            )
            if explicit_buckets is not None:
                w, h = bucket_for_prompt(explicit_buckets, orig_idx)
            else:
                base_r = max(
                    16,
                    int(round(math.sqrt(max(1, int(s["width"])) * max(1, int(s["height"]))))),
                )
                per_buckets = resolution_buckets(
                    [base_r], ratios_list, multiple=res_multiple
                )
                w, h = bucket_for_prompt(per_buckets, orig_idx)
            s["width"] = w
            s["height"] = h
        else:
            if args.size is not None:
                s["width"] = s["height"] = args.size
            if getattr(args, "width", None) is not None:
                s["width"] = args.width
            if getattr(args, "height", None) is not None:
                s["height"] = args.height
        if getattr(args, "frames", None) is not None:
            from ditquant.safetensors_meta import normalize_frames

            try:
                nf = normalize_frames(args.frames)
            except ValueError as exc:
                raise SystemExit(f"error: {exc}") from exc
            if nf is not None:
                s["frames"] = nf
            else:
                s.pop("frames", None)
        if getattr(args, "seed", None) is not None:
            s["seed"] = args.seed + i
    return samples
