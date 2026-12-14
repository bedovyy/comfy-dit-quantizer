"""Phase 0: collect H = X^T X with ComfyUI's own model loader, then free VRAM.

This lives outside `ptq/__init__.py` on purpose: the package __init__ runs
before any submodule, so anything it imports comes back to `config` while
`config` is still being built. Keeping the driver in a submodule leaves
`ptq.algo` importable from `config` without a cycle.
"""
from __future__ import annotations

import hashlib
import math
import sys
import time
from pathlib import Path

import torch

from .. import __version__, paths, provenance
from ..config import Config, ConfigError, calibration_settings
from ..policy import Plan
from ..selection import quantizable
from ..source import Source
from . import inputs
from .comfy_env import ComfyEnv
from .hessian import file_sha16, load_bundle, save_bundle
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


def _signature(shapes: dict[str, tuple[int, ...]]) -> str:
    blob = "\n".join(
        f"{layer}:{','.join(str(d) for d in dims)}" for layer, dims in sorted(shapes.items())
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def target_signature(cfg: Config, src: str) -> tuple[dict[str, tuple[int, ...]], str]:
    """The layers a calibrated run would fit, and a hash of their names + shapes."""
    shapes = _targets(cfg, src)
    return shapes, _signature(shapes)


def _clip_identity(cfg: Config, comfyui) -> dict | None:
    cal = calibration_settings(cfg)
    path = (cal.get("clip") or {}).get("path")
    if not path:
        return None
    try:
        path = paths.resolve_model(path, comfyui, "clip", cal.get("folders"))
    except FileNotFoundError:
        pass
    return provenance._file(path)


def _differs(a: dict, b: dict) -> bool:
    if a.get("name") != b.get("name"):
        return True
    for key in ("bytes", "sha256_16"):
        if a.get(key) is not None and b.get(key) is not None and a[key] != b[key]:
            return True
    return False


def bundle_identity(cfg: Config, src: str, comfyui=None,
                    shapes: dict[str, tuple[int, ...]] | None = None) -> dict:
    """What this run's Hessians would describe, and the key that names them.

    The key covers exactly the inputs that change the matrices: the checkpoint's
    bytes, the layer selection and shapes, the text encoder, the sampling
    settings, and the prompts. `damp`, `max_gb` and `groups` are not in it --
    they change how the numbers are used or how memory is spent, not the
    numbers -- so tuning them reuses the bundle instead of re-measuring.
    """
    if shapes is None:
        shapes, selection = target_signature(cfg, src)
    else:
        selection = _signature(shapes)
    cal = calibration_settings(cfg)
    clip = _clip_identity(cfg, comfyui)
    prompts_hash = hashlib.sha256(
        "\n".join(inputs.prompts(cal.get("prompts"))).encode()
    ).hexdigest()[:16]
    source = {
        "name": Path(src).name,
        "bytes": Path(src).stat().st_size,
        "sha256_16": file_sha16(src),
    }
    parts = "|".join([
        source["sha256_16"],
        selection,
        (clip or {}).get("sha256_16") or (clip or {}).get("name") or "-",
        str(cal.get("steps")),
        str(cal.get("resolution")),
        prompts_hash,
    ])
    return {
        "key": hashlib.sha256(parts.encode()).hexdigest()[:12],
        "source": source,
        "selection": selection,
        "clip": clip,
        "steps": cal.get("steps"),
        "resolution": cal.get("resolution"),
        "prompts": prompts_hash,
        "shapes": shapes,
    }


def bundle_path(hessian_dir: str | Path, identity: dict) -> Path:
    """<dir>/<model>-<key>.safetensors -- the model half is for human eyes."""
    return Path(hessian_dir) / (
        f"{identity['source']['sha256_16']}-{identity['key']}.safetensors"
    )


def verify_bundle(meta: dict, identity: dict, quiet: bool = False) -> None:
    """Check a bundle against the run before a single matrix is used.

    A Hessian describes one model's activations and nothing else. The wrong one
    produces finite numbers, a successful build and a worse checkpoint, so
    nothing about it looks like an error. The key in the file name already
    proves identity when the cache found it; this is what catches a file that
    was renamed, truncated or hand-edited.
    """
    if not meta:
        return

    wrong: list[str] = []
    odd: list[str] = []

    stored_source = (meta.get("source") or {}).get("sha256_16")
    want_source = identity["source"]["sha256_16"]
    if stored_source and stored_source != want_source:
        wrong.append("the bundle describes a different checkpoint")
    elif not stored_source:
        odd.append("the bundle records no source hash")

    if meta.get("selection") not in (None, identity["selection"]):
        wrong.append("the layer selection or a layer's shape differs")

    stored_layers = meta.get("layers")
    if stored_layers:
        missing = sorted(set(identity["shapes"]) - set(stored_layers))
        if missing:
            wrong.append(
                f"{len(missing)} layer(s) this config quantizes have no Hessian "
                f"(e.g. {missing[0]})"
            )
        extra = sorted(set(stored_layers) - set(identity["shapes"]))
        if extra:
            odd.append(f"{len(extra)} Hessian(s) unused by this config (e.g. {extra[0]})")

    have_clip, want_clip = meta.get("clip"), identity.get("clip")
    if have_clip and want_clip and _differs(want_clip, have_clip):
        wrong.append(
            f"the bundle was measured with {have_clip.get('name')!r}, "
            f"the config names {want_clip.get('name')!r}"
        )

    for key in ("steps", "resolution", "prompts"):
        have, want = meta.get(key), identity.get(key)
        if have is not None and want is not None and have != want:
            odd.append(f"measured with {key}={have}, this run uses {want}")

    if not quiet:
        for note in odd:
            print(f"note: {note}", file=sys.stderr, flush=True)
    if wrong:
        raise ConfigError(
            "this Hessian bundle does not match the run: "
            + "; ".join(wrong)
            + " -- delete it and calibrate again"
        )


def calibrate(
    cfg: Config,
    src: str,
    out_path: str | Path,
    quiet: bool = False,
    dtype: str | None = None,
    groups: int | None = None,
    identity: dict | None = None,
) -> dict:
    """Measure the Hessians and write one bundle file. Returns its identity."""
    cal = calibration_settings(cfg)
    try:
        comfyui = paths.comfyui_root()
    except FileNotFoundError as exc:
        raise ConfigError(str(exc)) from exc

    shapes = _targets(cfg, src)
    if not shapes:
        raise ConfigError("no layer uses a calibrated algorithm")
    if identity is None:
        identity = bundle_identity(cfg, src, comfyui, shapes=shapes)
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
        "version": __version__,
        "mode": "global",
        "source": identity["source"],
        "layers": sorted(H),
        "selection": identity["selection"],
        "clip": identity["clip"],
        "attention": provenance.attention(),
        "prompts": identity["prompts"],
        "n_prompts": len(prompts),
        "steps": identity["steps"],
        "resolution": identity["resolution"],
        "damp": float(cal.get("damp", 0.01)),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    save_bundle(out_path, H, meta, dtype=dtype or cal.get("hessian_dtype", "fp16"))
    log(
        f"hessians: {len(meta['layers'])} layers -> {out_path} "
        f"in {time.time() - started:.1f}s"
    )
    return identity
