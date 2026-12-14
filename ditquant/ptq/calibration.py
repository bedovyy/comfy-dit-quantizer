"""Phase 0: collect H = X^T X with ComfyUI's own model loader, then free VRAM.

This lives outside `ptq/__init__.py` on purpose: the package __init__ runs
before any submodule, so anything it imports comes back to `config` while
`config` is still being built. Keeping the driver in a submodule leaves
`ptq.algo` importable from `config` without a cycle.
"""
from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import torch

from .. import paths
from ..config import Config, ConfigError, calibration_settings
from ..policy import Plan
from ..selection import quantizable
from ..source import Source
from . import inputs
from .comfy_env import ComfyEnv
from .hessian import fingerprint, save_bundle
from .hooks import HessianCollector


def _estimate_bytes(shapes: dict[str, tuple[int, ...]]) -> int:
    """fp16 lower triangle is about K^2 bytes per layer."""
    return sum(shape[-1] * shape[-1] for shape in shapes.values())


def _available_bytes() -> int:
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _split(shapes: dict[str, tuple[int, ...]], n: int) -> list[dict[str, tuple[int, ...]]]:
    """Balance layers across n passes by K^2, largest first."""
    groups: list[dict[str, tuple[int, ...]]] = [dict() for _ in range(n)]
    weight = [0] * n
    for name in sorted(shapes, key=lambda s: -shapes[s][-1]):
        i = weight.index(min(weight))
        groups[i][name] = shapes[name]
        weight[i] += shapes[name][-1] ** 2
    return [g for g in groups if g]


def _passes(shapes, src, requested, log) -> list[dict[str, tuple[int, ...]]]:
    """One pass when the Hessians fit in RAM, otherwise as many as needed.

    Accumulators are dense and live in RAM, so this is the one place where a
    large bundle actually costs memory. Splitting costs one extra sampling run
    per pass and changes nothing else.
    """
    need = _estimate_bytes(shapes)
    if requested and requested > 1:
        groups = _split(shapes, requested)
        log(f"calibration: {len(groups)} passes over {len(shapes)} layers (requested)")
        return groups
    avail = _available_bytes() - Path(src).stat().st_size - (2 << 30)
    n = math.ceil(need / max(avail * 0.8, 512 << 20))
    if n <= 1:
        return [shapes]
    groups = _split(shapes, n)
    log(
        f"calibration: {len(groups)} passes "
        f"({need / 2**30:.1f} GiB of Hessians, {avail / 2**30:.1f} GiB usable)"
    )
    return groups


def _targets(cfg: Config, src: str) -> dict[str, tuple[int, ...]]:
    plan = Plan(cfg)
    out: dict[str, tuple[int, ...]] = {}
    with Source(src) as s:
        for key in s.weights():
            if not key.endswith(".weight"):
                continue
            layer = key[: -len(".weight")]
            qtype, ctx, named = plan.resolve(layer)
            if qtype is None or ctx is None or ctx.algorithm == "rtn":
                continue
            shape = tuple(s.shape(key))
            if quantizable(qtype, ctx, layer, shape, named) is None:
                out[layer] = shape
    return out


def calibrate(
    cfg: Config,
    src: str,
    out_dir: str | None,
    quiet: bool = False,
    dtype: str | None = None,
    groups: int | None = None,
) -> None:
    cal = calibration_settings(cfg)
    try:
        comfyui = paths.comfyui_root()
    except FileNotFoundError as exc:
        raise ConfigError(str(exc)) from exc
    out_dir = out_dir or cal.get("save")
    if not out_dir:
        raise ConfigError("calibration.save (or --hessian-load DIR) is required")

    shapes = _targets(cfg, src)
    if not shapes:
        raise ConfigError("no layer uses a calibrated algorithm")
    log = (lambda m: None) if quiet else (lambda m: print(m, flush=True))
    log(f"calibration: {len(shapes)} layers, source={src}")

    steps = int(cal.get("steps", 8))
    resolution = int(cal.get("resolution", 512))
    max_bytes = int(float(cal.get("max_gb", 8)) * 2**30)
    prompts = inputs.prompts(cal.get("prompts"))
    passes = _passes(shapes, src, groups or cal.get("groups"), log)
    started = time.time()

    H: dict[str, torch.Tensor] = {}
    with ComfyEnv(comfyui, cal.get("folders")) as env:
        model = env.load_diffusion_model(src)
        clip = None
        if cal.get("clip"):
            clip = env.load_clip(cal["clip"]["path"], cal["clip"].get("type", "stable_diffusion"))

        negative = inputs.encode(clip, "") if clip else None
        for i, group in enumerate(passes):
            collector = HessianCollector(group, max_bytes=max_bytes)
            if i == 0:
                log(f"  hessians on {collector.device.type}")
            collector.attach(model)
            for n, prompt in enumerate(prompts):
                latent = inputs.empty_latent(model, resolution)
                positive = inputs.encode(clip, prompt) if clip else None
                inputs.sample(model, positive, negative, latent, steps, seed=n)
                if len(passes) == 1:
                    log(f"  prompt {n + 1}/{len(prompts)}")
            H.update(collector.finish())
            if len(passes) > 1:
                log(f"  pass {i + 1}/{len(passes)}: {len(group)} layers")
        env.unload()
        del model

    meta = {
        "fingerprint": fingerprint(Source(src)),
        "source": str(src),
        "layers": sorted(H),
        "prompts": hashlib.sha256("\n".join(prompts).encode()).hexdigest()[:16],
        "n_prompts": len(prompts),
        "steps": steps,
        "resolution": resolution,
        "damp": float(cal.get("damp", 0.01)),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    save_bundle(out_dir, H, meta, dtype=dtype or cal.get("hessian_dtype", "fp16"))
    log(f"hessians: {len(meta['layers'])} layers -> {out_dir} in {time.time() - started:.1f}s")
