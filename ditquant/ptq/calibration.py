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
from ..selection import quantizable, rejected
from ..source import Source
from . import inputs
from .comfy_env import ComfyEnv
from .hessian import file_sha16, load_bundle, save_bundle
from .hooks import HessianCollector, gpu_budget, model_reserve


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


def _passes(shapes, src, requested, log, reserve: int = 0) -> list[dict[str, tuple[int, ...]]]:
    """One pass when the Hessians fit, otherwise as many as needed.

    A pass's fp32 accumulators have to fit the GPU budget (`hooks.gpu_budget`:
    most of free VRAM with DynamicVRAM, half of it minus `reserve` without)
    and the host has to hold the bundle at `finish()`. Splitting costs one
    extra sampling run per pass and changes nothing else.
    """
    if requested and requested > 1:
        groups = _split(shapes, requested)
        log(f"calibration: {len(groups)} passes over {len(shapes)} layers (requested)")
        return groups
    need = _estimate_bytes(shapes)
    budget = gpu_budget(reserve)
    n_gpu = math.ceil(need * 4 / budget) if budget else 1
    avail = _available_bytes() - Path(src).stat().st_size - (2 << 30)
    n_host = math.ceil(need / max(avail * 0.8, 512 << 20))
    n = max(n_gpu, n_host)
    if n <= 1:
        return [shapes]
    groups = _split(shapes, n)
    log(
        f"calibration: {len(groups)} passes "
        f"({need * 4 / 2**30:.1f} GiB of fp32 accumulators, "
        f"{(budget or 0) / 2**30:.1f} GiB GPU budget)"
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


def _base_targets(src: str) -> dict[str, tuple[int, ...]]:
    """The layers any config may ask for without naming a denied one.

    A function of the checkpoint alone: 2-D weights inside an indexed block,
    N >= MIN_OUT, not denylisted (`selection.rejected`).  A base bundle holds
    this set, so every config's default selection is a subset of it and one
    bundle serves them all.  A layer a config names past those defaults (say
    `adaln_modulation`) goes in an overlay of its own (`overlay_identity`).
    """
    out: dict[str, tuple[int, ...]] = {}
    with Source(src) as s:
        for key in s.weights():
            if not key.endswith(".weight"):
                continue
            layer = key[: -len(".weight")]
            shape = tuple(s.shape(key))
            if rejected(layer, shape) is None:
                out[layer] = shape
    return out


def _signature(shapes: dict[str, tuple[int, ...]]) -> str:
    blob = "\n".join(
        f"{layer}:{','.join(str(d) for d in dims)}" for layer, dims in sorted(shapes.items())
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


# Bump when the base-set rules (`selection.rejected`) or the linear filter
# (`hooks.linear_like`) change: the architecture hash feeds the bundle key, so
# a change lands on new files instead of trusting an old bundle's `nonlinear`
# list.
BASE_RULES_VERSION = "rules-1"


def _arch(shapes: dict[str, tuple[int, ...]]) -> str:
    return hashlib.sha256(f"{BASE_RULES_VERSION}\n{_signature(shapes)}".encode()).hexdigest()[:16]


def split_targets(
    cfg: Config, src: str
) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]:
    """(base targets, extras) for this config.

    Base targets are the layers the config quantizes with a calibrated
    algorithm that the base set holds; extras are the ones past it (overlay).
    Both empty means this config has nothing to calibrate, whatever the root
    algorithm says.
    """
    base = _base_targets(src)
    targets = _targets(cfg, src)
    return (
        {k: v for k, v in targets.items() if k in base},
        {k: v for k, v in targets.items() if k not in base},
    )


def _clip_identity(cfg: Config, comfyui) -> dict | None:
    cal = calibration_settings(cfg)
    clip = cal.get("clip") or {}
    path = clip.get("path")
    if not path:
        return None
    try:
        path = paths.resolve_model(path, comfyui, "clip", cal.get("folders"))
    except FileNotFoundError:
        pass
    record = dict(provenance._file(path) or {})
    record["type"] = clip.get("type", "stable_diffusion")
    return record


def _differs(a: dict, b: dict) -> bool:
    if a.get("name") != b.get("name"):
        return True
    for key in ("bytes", "sha256_16", "type"):
        if a.get(key) is not None and b.get(key) is not None and a[key] != b[key]:
            return True
    return False


def _identity(cfg: Config, src: str, comfyui, shapes: dict[str, tuple[int, ...]]) -> dict:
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
    arch = _arch(_base_targets(src))
    sampling = inputs.sampling(cal)
    parts = "|".join([
        source["sha256_16"],
        arch,
        (clip or {}).get("sha256_16") or (clip or {}).get("name") or "-",
        (clip or {}).get("type") or "-",
        str(sampling["steps"]),
        str(sampling["resolution"]),
        str(sampling["cfg"]),
        sampling["sampler"],
        sampling["scheduler"],
        sampling["negative"],
        prompts_hash,
    ])
    return {
        "key": hashlib.sha256(parts.encode()).hexdigest()[:12],
        "source": source,
        "clip": clip,
        **sampling,
        "prompts": prompts_hash,
        "arch": arch,
        "shapes": shapes,
    }


def bundle_identity(cfg: Config, src: str, comfyui=None) -> dict:
    """What this run's base Hessians would describe, and the key that names them.

    The key covers exactly the inputs that change the matrices: the
    checkpoint's bytes, the base layer set and shapes (`arch`, which also
    moves when the default rules in `selection` change), the text encoder
    (file and type), the sampling settings (`steps`, `resolution`, `cfg`,
    `sampler`, `scheduler` and the `negative` prompt), and the prompts.
    `damp`, `max_gb`
    and `groups` are not in it -- they change how the numbers are used or how
    memory is spent, not the numbers -- so tuning them reuses the bundle
    instead of re-measuring.  The rules, the policy and the algorithm are not
    in it either: the base set is a function of the checkpoint and the code,
    and layers a config names past it go in an overlay (`overlay_identity`).
    """
    base_shapes, _ = split_targets(cfg, src)
    return _identity(cfg, src, comfyui, base_shapes)


def overlay_identity(cfg: Config, src: str, comfyui=None, identity: dict | None = None) -> dict | None:
    """The extras a config names past the base set, or None when it names none.

    Pass `identity` (the base bundle's) to reuse its hashes instead of reading
    the checkpoint again.
    """
    _, extras = split_targets(cfg, src)
    if not extras:
        return None
    ident = dict(identity) if identity is not None else _identity(cfg, src, comfyui, extras)
    ident["shapes"] = extras
    ident["extras"] = _signature(extras)
    return ident


def bundle_path(hessian_dir: str | Path, identity: dict) -> Path:
    """<dir>/<model>-<key>.safetensors; an extras overlay adds `-x<hash>`."""
    name = f"{identity['source']['sha256_16']}-{identity['key']}"
    if identity.get("extras"):
        name += f"-x{identity['extras']}"
    return Path(hessian_dir) / f"{name}.safetensors"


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

    if meta.get("arch") not in (None, identity.get("arch")):
        wrong.append("the model's layer set or a layer's shape differs")
    elif not meta.get("arch"):
        odd.append("the bundle records no architecture hash")

    if identity.get("extras"):
        if meta.get("extras") != identity["extras"]:
            wrong.append("the extra-layer set differs")
        elif meta.get("base_key") != identity["key"]:
            wrong.append("the overlay was measured for another base bundle")

    stored_layers = meta.get("layers")
    if stored_layers is not None:
        known = set(stored_layers) | set(meta.get("nonlinear") or [])
        missing = sorted(set(identity["shapes"]) - known)
        if missing:
            wrong.append(
                f"{len(missing)} layer(s) this config quantizes have no Hessian "
                f"(e.g. {missing[0]})"
            )

    have_clip, want_clip = meta.get("clip"), identity.get("clip")
    if have_clip and want_clip and _differs(want_clip, have_clip):
        wrong.append(
            f"the bundle was measured with {have_clip.get('name')!r}, "
            f"the config names {want_clip.get('name')!r}"
        )

    for key in ("steps", "resolution", "cfg", "sampler", "scheduler", "negative", "prompts"):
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


def _measure(
    cfg: Config,
    src: str,
    shapes: dict[str, tuple[int, ...]],
    out_path: str | Path,
    identity: dict,
    quiet: bool = False,
    dtype: str | None = None,
    groups: int | None = None,
    extra: bool = False,
) -> None:
    """Run the sampler over `shapes` and write their Hessians to `out_path`."""
    cal = calibration_settings(cfg)
    try:
        comfyui = paths.comfyui_root()
    except FileNotFoundError as exc:
        raise ConfigError(str(exc)) from exc
    from .progress import Bars, write as _write

    log = (lambda m: None) if quiet else _write

    sampling = inputs.sampling(cal)
    max_bytes = int(float(cal.get("max_gb", 8)) * 2**30)
    prompts = inputs.prompts(cal.get("prompts"))
    started = time.time()
    log(
        f"  sampling: cfg {sampling['cfg']}, {sampling['steps']} step(s), "
        f"{sampling['sampler']}/{sampling['scheduler']} at "
        f"{sampling['resolution']}px, {len(prompts)} prompt(s)"
    )

    H: dict[str, torch.Tensor] = {}
    with ComfyEnv(comfyui, cal.get("folders")) as env:
        model = env.load_diffusion_model(src)
        from .hooks import linear_shapes

        # A 2-D weight in a block can still be an embedding or a table: no
        # GEMM, no meaningful Hessian, and quantizing it fails ComfyUI's load.
        try:
            shapes, nonlinear = linear_shapes(model, shapes)
        except KeyError as exc:
            raise ConfigError(str(exc)) from exc
        if nonlinear:
            log(f"  keep {len(nonlinear)} layer(s): not a linear module (e.g. {nonlinear[0]})")
        # Every target non-linear: nothing to measure, but the bundle is still
        # written with its `nonlinear` record so those layers stay plain.
        if shapes:
            passes = _passes(shapes, src, groups or cal.get("groups"), log,
                             reserve=model_reserve(model))
            clip = None
            if cal.get("clip"):
                clip = env.load_clip(cal["clip"]["path"], cal["clip"].get("type", "stable_diffusion"))

            # Encode every prompt up front, then let the text encoder go: it is
            # several GiB of VRAM (qwen_3_4b is 8) that the Hessian
            # accumulators and the activations can use while sampling. The
            # negative is encoded even at cfg 1: the sampler never evaluates it
            # there, but ComfyUI's guider walks both conds when the patcher is
            # dynamic (`cond_has_hooks`), and None is not iterable.
            negative = inputs.encode(clip, sampling["negative"]) if clip else None
            positives = [inputs.encode(clip, prompt) for prompt in prompts] if clip else None
            if clip is not None:
                env.unload_clip(clip)
                clip = None
            from .progress import Bars

            # ComfyUI's own per-call bar is off: one bar over prompts, one over
            # the steps of the pass that is running, both reused in place.
            bars = Bars(len(passes) * len(prompts), sampling["steps"], desc="prompts")
            try:
                for i, group in enumerate(passes):
                    collector = HessianCollector(group, max_bytes=max_bytes)
                    if i == 0:
                        log(f"  hessians on {collector.device.type}")
                    collector.attach(model)
                    for n in range(len(prompts)):
                        latent = inputs.empty_latent(model, sampling["resolution"])
                        positive = positives[n] if positives is not None else None
                        bars.begin()
                        inputs.sample(
                            model,
                            positive,
                            negative,
                            latent,
                            sampling["steps"],
                            seed=n,
                            cfg=sampling["cfg"],
                            sampler=sampling["sampler"],
                            scheduler=sampling["scheduler"],
                            callback=bars.callback,
                            disable_pbar=True,
                        )
                        bars.end()
                        bars.outer()
                        bars.reset_inner()
                        if not bars.enabled and len(passes) == 1:
                            log(f"  prompt {n + 1}/{len(prompts)}")
                    H.update(collector.finish())
                    if len(passes) > 1:
                        log(f"  pass {i + 1}/{len(passes)}: {len(group)} layers")
            finally:
                bars.close()
        env.unload()
        del model

    meta = {
        "version": __version__,
        "mode": "global",
        "source": identity["source"],
        "layers": sorted(H),
        "arch": identity["arch"],
        "clip": identity["clip"],
        "attention": provenance.attention(),
        "prompts": identity["prompts"],
        "n_prompts": len(prompts),
        "steps": sampling["steps"],
        "resolution": sampling["resolution"],
        "cfg": sampling["cfg"],
        "sampler": sampling["sampler"],
        "scheduler": sampling["scheduler"],
        "negative": sampling["negative"],
        "damp": float(cal.get("damp", 0.01)),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if nonlinear:
        meta["nonlinear"] = nonlinear
    if extra:
        meta["base_key"] = identity["key"]
        meta["extras"] = identity["extras"]
    save_bundle(out_path, H, meta, dtype=dtype or cal.get("hessian_dtype", "fp16"))
    log(
        f"hessians: {len(meta['layers'])} layers -> {out_path} "
        f"in {time.time() - started:.1f}s"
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
    """Measure the base Hessians and write one bundle file. Returns its identity.

    The base set is every layer a config can ask for by default (`_base_targets`)
    -- one bundle serves every config of that model, whatever rules it has.
    """
    shapes = _base_targets(src)
    if not shapes:
        raise ConfigError("no layer in this checkpoint is a quantizable linear")
    if identity is None:
        identity = bundle_identity(cfg, src)
    log = (lambda m: None) if quiet else (lambda m: print(m, flush=True))
    log(f"calibration: {len(shapes)} layers, source={src}")
    _measure(cfg, src, shapes, out_path, identity, quiet=quiet, dtype=dtype, groups=groups)
    return identity


def calibrate_extras(
    cfg: Config,
    src: str,
    out_path: str | Path,
    quiet: bool = False,
    dtype: str | None = None,
    groups: int | None = None,
    identity: dict | None = None,
) -> dict:
    """Measure the layers a config names past the base set; write an overlay."""
    base = _base_targets(src)
    extras = {k: v for k, v in _targets(cfg, src).items() if k not in base}
    if not extras:
        raise ConfigError("no layer outside the base set is a calibration target")
    if identity is None:
        found = overlay_identity(cfg, src)
        if found is None:
            raise ConfigError("no layer outside the base set is a calibration target")
        identity = found
    log = (lambda m: None) if quiet else (lambda m: print(m, flush=True))
    log(f"calibration: {len(extras)} extra layers, source={src}")
    _measure(cfg, src, extras, out_path, identity, quiet=quiet, dtype=dtype, groups=groups,
             extra=True)
    return identity
