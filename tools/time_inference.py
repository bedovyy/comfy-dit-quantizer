#!/usr/bin/env python
"""Seconds per image, per checkpoint.

The only honest way to answer "is this format faster". A byte count is not a
speed argument: 4-bit weights only pay off if the runtime reaches a kernel that
reads them, and per-layer dispatch means the answer is the sum of the layers,
not the average of the format names.

Each model is warmed up once and then timed on the same prompt and seed, with a
device synchronisation on both sides of the clock so the number is sampling and
not launch overhead. The prompt is encoded once and the text encoder is
unloaded before timing, so its VRAM does not sit next to the model being timed;
ComfyUI's per-call bar is off and one two-line bar counts runs and steps.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ditquant.cuda_env import configure_cuda_allocator  # noqa: E402

configure_cuda_allocator()

import torch  # noqa: E402

from ditquant import paths as pathsmod  # noqa: E402
from ditquant.ptq import inputs  # noqa: E402
from ditquant.ptq.comfy_env import ComfyEnv  # noqa: E402
from ditquant.ptq.progress import Bars  # noqa: E402
from tools import custom_loaders as cl  # noqa: E402
from tools.compare_latents import inherited_model_facts, load_spec  # noqa: E402
from tools.sampling import add_sampling_overrides, apply_overrides  # noqa: E402


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed_sample(model, positive, negative, s: dict, callback=None) -> float:
    with torch.inference_mode():
        latent = inputs.empty_latent(model, (s["width"], s["height"]))
        _sync()
        started = time.perf_counter()
        inputs.sample(
            model, positive, negative, latent, s["steps"], s["seed"],
            cfg=s["cfg"], sampler=s["sampler"], scheduler=s.get("scheduler", "simple"),
            callback=callback, disable_pbar=True,
        )
        _sync()
        return time.perf_counter() - started


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="+", help="checkpoints to time")
    ap.add_argument("--input", required=True, metavar="FILE", help="sample spec JSON")
    ap.add_argument("--comfyui", default=None, help="ComfyUI checkout to import (default: COMFYUI_PATH)")
    ap.add_argument("--clip", metavar="FILE", help="override CLIP / text encoder filename or path")
    ap.add_argument("--clip-type", metavar="TYPE", help="override ComfyUI CLIP type (e.g. qwen_image, flux2)")
    ap.add_argument("--sample", default=None, help="which sample to time (default: the first)")
    ap.add_argument("--repeat", type=int, default=3, help="timed runs after the warmup (default 3)")
    ap.add_argument("--warmup", type=int, default=1, help="untimed runs first (default 1)")
    add_sampling_overrides(ap)
    cl.add_loader_args(ap)
    ap.add_argument(
        "--attention",
        choices=("default", "sdpa", "flash", "ck", "sage"),
        default="default",
        help="ComfyUI attention backend: default/sdpa (PyTorch SDPA), "
             "ck (--use-ck-attention, comfy_kitchen INT8), "
             "flash (--use-flash-attention), sage (--use-sage-attention)",
    )
    args = ap.parse_args(argv)

    try:
        comfyui_root = pathsmod.comfyui_root(args.comfyui)
    except FileNotFoundError as exc:
        raise SystemExit(f"error: {exc}") from exc

    try:
        loader_registry = cl.registry_from_args(args)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc

    spec, samples = load_spec(args.input)
    samples = apply_overrides(samples, args)
    if args.sample:
        samples = [s for s in samples if s["name"] == args.sample]
        if not samples:
            raise SystemExit(f"--sample {args.sample!r} is not in {args.input}")
    s = samples[0]

    names = [Path(p).stem for p in args.models]
    if len(set(names)) != len(names):
        raise SystemExit("model names collide; rename the files")
    models = [(Path(p).stem, p) for p in args.models]

    inherited_clip, _ = inherited_model_facts(models)
    clip_spec = dict(spec.get("clip") or inherited_clip or {})
    if args.clip:
        clip_spec["path"] = args.clip
    if args.clip_type:
        clip_spec["type"] = args.clip_type

    rows = []
    attn_name: str | None = None
    try:
        env_ctx = ComfyEnv(comfyui_root, attention=args.attention)
        env = env_ctx.__enter__()
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    try:
        attn_name = getattr(env, "attention_backend", None)
        if attn_name:
            if args.attention not in ("default", "sdpa") or attn_name != "pytorch":
                print(
                    f"[attention] non-default ComfyUI attention backend active: {attn_name} "
                    f"(--attention {args.attention})",
                    flush=True,
                )
            else:
                print(f"[comfy] attention backend: {attn_name}", flush=True)
        positive = negative = None
        if clip_spec.get("path"):
            clip = env.load_clip(clip_spec["path"], clip_spec.get("type", "stable_diffusion"))
            print(f"[clip] {clip_spec['path']} ({clip_spec.get('type')})")
            # Encode once, then let the text encoder go: its VRAM would
            # otherwise sit next to the model whose speed is being measured.
            positive = inputs.encode(clip, s["prompt"])
            negative = inputs.encode(clip, s["negative"])
            env.unload_clip(clip)
            clip = None
        # ComfyUI's own per-call bar is off: one bar over runs, one over the
        # steps of the run in flight, both reused in place.
        runs = args.warmup + args.repeat
        bars = Bars(len(models) * runs, s["steps"], desc="runs")
        try:
            for name, path in models:
                bars.set_desc(name)
                model = cl.load_model(env, path, loader_registry, is_ref=False, log=bars.write)
                for _ in range(args.warmup):
                    bars.begin()
                    timed_sample(model, positive, negative, s, bars.callback)
                    bars.end()
                    bars.outer()
                    bars.reset_inner()
                times = []
                for _ in range(args.repeat):
                    bars.begin()
                    times.append(timed_sample(model, positive, negative, s, bars.callback))
                    bars.end()
                    bars.outer()
                    bars.reset_inner()
                rows.append((name, statistics.median(times), min(times), max(times)))
                bars.write(f"  {name}: {rows[-1][1]:.2f}s median of {args.repeat}")
                del model
                env.unload()
        finally:
            bars.close()
    finally:
        env_ctx.__exit__(None, None, None)

    base = rows[0][1]
    print()
    if attn_name and (args.attention not in ("default", "sdpa") or attn_name != "pytorch"):
        print(f"attention: {attn_name} (non-default: --attention {args.attention})")
    print(f"{'model':34s} {'median':>8s} {'min':>8s} {'max':>8s} {'speedup':>8s} {'it/s':>7s}")
    print("-" * 78)
    for name, med, lo, hi in rows:
        print(f"{name:34s} {med:8.2f} {lo:8.2f} {hi:8.2f} {base / med:7.2f}x "
              f"{s['steps'] / med:7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
