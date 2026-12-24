"""Sampling overrides shared by the comparison tools.

`--steps` means "sampling steps" in every tool here, so the ones that walk a
trajectory take the flags from one place instead of each declaring a copy.
`compare_images.py` is the exception by nature: it reports *existing* steps, so
it takes `--at` rather than `--steps`.
"""
from __future__ import annotations

import argparse


def add_sampling_overrides(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--steps", type=int, help="override sampling steps for every sample")
    ap.add_argument("--cfg", type=float, help="override the CFG scale")
    ap.add_argument("--sampler", help="override the sampler name, e.g. euler")
    ap.add_argument("--scheduler", help="override the scheduler name, e.g. simple")
    ap.add_argument("--size", type=int, metavar="PX", help="override width and height")
    ap.add_argument("--width", type=int, metavar="PX", help="override width for every sample")
    ap.add_argument("--height", type=int, metavar="PX", help="override height for every sample")
    ap.add_argument("--seed", type=int, help="override base seed (also seeds --sample-order random)")
    return ap


def apply_overrides(samples: list[dict], args) -> list[dict]:
    """Command-line sampling settings win over the spec, for every sample.

    Models disagree about what a sane schedule is -- 4 steps at cfg 1 for a
    distilled model, 30 at cfg 4.5 for a base one -- so the spec carries its own
    defaults, and these flags let a run be retuned without editing it.
    """
    for i, s in enumerate(samples):
        if args.steps is not None:
            s["steps"] = args.steps
        if args.cfg is not None:
            s["cfg"] = args.cfg
        if args.sampler:
            s["sampler"] = args.sampler
        if getattr(args, "scheduler", None):
            s["scheduler"] = args.scheduler
        if args.size is not None:
            s["width"] = s["height"] = args.size
        if getattr(args, "width", None) is not None:
            s["width"] = args.width
        if getattr(args, "height", None) is not None:
            s["height"] = args.height
        if getattr(args, "seed", None) is not None:
            s["seed"] = args.seed + i
    return samples
