"""Quantization pipeline: optional calibration, then one layer at a time."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from .checkpoint import Writer
from .config import Config, ConfigError
from .metrics import compare, storage_bits, summary
from .policy import Plan
from .quant_type import QuantContext, QuantType, UnsupportedError
from .source import Source

QUANT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
PROGRESS_EVERY = 10


def log(msg: str, quiet: bool = False) -> None:
    if not quiet:
        print(msg, flush=True)


def progress(done: int, total: int, layer: str) -> None:
    print(f"PROGRESS {json.dumps({'i': done, 'n': total, 'layer': layer})}", flush=True)


def needs_hessian(cfg: Config) -> bool:
    return cfg.algorithm != "rtn" or any(r.algorithm == "gptq" for r in cfg.rules)


def _downcast(t: torch.Tensor, cfg: Config) -> torch.Tensor:
    if cfg.downcast_fp32 is not None and t.dtype == torch.float32:
        return t.to(cfg.downcast_fp32)
    return t


def _quantize(w, qtype: QuantType, ctx: QuantContext, layer: str, hess: Any, cfg: Config, device, quiet: bool):
    if ctx.algorithm == "rtn":
        return qtype.quantize(w, ctx)
    from .ptq.gptq import gptq

    H = hess.get(layer)
    if H is None:
        raise ConfigError(f"{layer}: no Hessian in bundle (re-run --calibrate-only)")
    H = H.to(device)
    grid = qtype.freeze(w, ctx)
    a = qtype.rotation(w.shape[1], ctx)
    if a is not None:
        a = a.to(w.device)
        w = w @ a.to(w.dtype)
        H = a.T.float() @ H.float() @ a.float()
    damp = float(cfg.calibration.get("damp", 0.01))
    wq = gptq(w, H, qtype, grid, damp=damp, quiet=quiet)
    return qtype.quantize(wq, ctx, scale=grid, prepared=True)


def _count_weights(srcs, requantize: bool) -> int:
    total = 0
    for src in srcs:
        with Source(src) as s:
            if s.conf and not requantize:
                raise ConfigError(f"{src}: already quantized; pass --requantize")
            total += sum(1 for k in s.weights() if k.endswith(".weight"))
    return total


def _block_key(layer: str) -> str:
    """Sort key that keeps transformer blocks in numeric order, tail last."""
    parts = layer.split(".")
    for i, part in enumerate(parts):
        if part == "blocks" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return f"{'.'.join(parts[:i])}.blocks.{int(parts[i + 1]):04d}"
    return "~" + layer


def _finish(cfg, writer, rows, resolved, dst, dump, verify, metrics_mode, fail_under, quiet, started) -> int:
    if verify:
        problems = writer.verify()
        if problems:
            raise ConfigError("output check failed:\n  " + "\n  ".join(problems[:10]))

    writer.save(dst, {"format": "pt"})
    log(f"wrote {dst} in {time.time() - started:.1f}s ({len(writer.tensors)} tensors)", quiet)

    if dump:
        Path(dump).write_text(
            json.dumps({"config": cfg.as_dict(), "layers": resolved}, indent=2), encoding="utf-8"
        )
        log(f"resolved config: {dump}", quiet)

    code = 0
    if rows and metrics_mode == "summary":
        log(summary(rows), quiet)
    if fail_under and rows:
        key, limit = fail_under
        bad = [(n, getattr(m, key)) for n, m in rows if getattr(m, key) < limit]
        if bad:
            log(f"FAIL: {len(bad)} layer(s) below {key}={limit}", quiet)
            for n, v in bad[:10]:
                log(f"  {n}: {key}={v:.3f}", quiet)
            code = 3
    return code


def _run_sequential(
    cfg: Config,
    src: str,
    dst: str,
    plan: Plan,
    *,
    per_block: int,
    metrics_mode: str,
    fail_under,
    dump: str | None,
    verify: bool,
    quiet: bool,
) -> int:
    """Quantize block by block, calibrating each on the blocks already quantized.

    Every group is measured on the model that already holds the earlier groups'
    quantized weights, so its Hessian sees the activations it will really get
    rather than the clean ones. Costs one sampling run per group.
    """
    from .ptq import inputs
    from .ptq.comfy_env import ComfyEnv
    from .ptq.hooks import HessianCollector, resolve_modules

    cal = cfg.calibration or {}
    comfyui = cal.get("comfyui_path")
    if not comfyui:
        raise ConfigError("calibration.comfyui_path is required for sequential calibration")
    prompts = inputs.prompts(cal.get("prompts"))
    steps = int(cal.get("steps", 8))
    resolution = int(cal.get("resolution", 512))
    max_bytes = int(float(cal.get("max_gb", 8)) * 2**30)
    per_block = max(1, int(per_block))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    writer = Writer(cfg.container, cfg.replace_names)
    rows: list = []
    resolved: dict[str, dict] = {}
    groups: dict[str, list] = {}
    skipped = 0

    with Source(src) as s:
        for key in s.weights():
            if not key.endswith(".weight"):
                writer.add_plain(key, _downcast(s.get(key), cfg))
                continue
            layer = key[: -len(".weight")]
            qtype, ctx = plan.resolve(layer)
            w = s.dequantize(layer) if layer in s.conf else s.get(key)
            if qtype is None or w.ndim != 2 or w.dtype not in QUANT_DTYPES:
                if qtype is not None and skipped == 0:
                    log(f"  skip {layer}: shape={tuple(w.shape)} dtype={w.dtype}", quiet)
                skipped += 1 if qtype is not None else 0
                writer.add_plain(key, _downcast(w, cfg))
                continue
            groups.setdefault(_block_key(layer), []).append(
                (layer, key, qtype, ctx, int(w.shape[1]))
            )
            del w

        order = sorted(groups)
        total = sum(len(g) for g in groups.values())
        log(
            f"sequential: {total} layers in {len(order)} groups, "
            f"{per_block} prompt(s) x {steps} step(s) at {resolution}px each",
            quiet,
        )

        started = time.time()
        with ComfyEnv(comfyui) as env:
            model = env.load_diffusion_model(src)
            clip = None
            if cal.get("clip"):
                clip = env.load_clip(
                    cal["clip"]["path"], cal["clip"].get("type", "stable_diffusion")
                )
            negative = inputs.encode(clip, "") if clip else None
            for gi, name in enumerate(order):
                group = groups[name]
                collector = HessianCollector(
                    {layer: k for (layer, _, _, _, k) in group}, max_bytes=max_bytes
                )
                collector.attach(model)
                start = (gi * per_block) % len(prompts)
                for n in range(per_block):
                    prompt = prompts[(start + n) % len(prompts)]
                    latent = inputs.empty_latent(model, resolution)
                    positive = inputs.encode(clip, prompt) if clip else None
                    inputs.sample(model, positive, negative, latent, steps, seed=gi * 7 + n)
                H = collector.finish()
                modules = resolve_modules(model, [layer for (layer, _, _, _, _) in group])
                for layer, key, qtype, ctx, _k in group:
                    w = s.get(key).to(device, non_blocking=True)
                    qt = _quantize(w, qtype, ctx, layer, H, cfg, device, quiet)
                    writer.add_quantized(layer, qt, qtype)
                    resolved[layer] = {
                        "policy": qtype.name,
                        "scale": ctx.scale,
                        "algorithm": ctx.algorithm,
                    }
                    if metrics_mode != "off":
                        m = compare(w, qt.dequantize(), storage_bits(qt, w.numel()))
                        rows.append((layer, m))
                        if metrics_mode == "layer":
                            log(f"  {layer}: {m.row()}", quiet)
                    # The next group calibrates against this weight, so install it.
                    module = modules[layer]
                    module.weight.data.copy_(qt.dequantize().to(module.weight.dtype))
                    del w, qt
                del H
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                log(
                    f"  [{gi + 1}/{len(order)}] {name}: {len(group)} layers, "
                    f"{time.time() - started:.0f}s elapsed",
                    quiet,
                )
            env.unload()
            del model

    return _finish(cfg, writer, rows, resolved, dst, dump, verify, metrics_mode, fail_under, quiet, started)


def run(
    cfg: Config,
    srcs: list[str],
    dst: str,
    *,
    requantize: bool = False,
    hessian_dir: str | None = None,
    hessian_dtype: str | None = None,
    groups: int | None = None,
    calibrate_only: bool = False,
    sequential: bool = False,
    per_block: int = 2,
    metrics_mode: str = "summary",
    fail_under: tuple[str, float] | None = None,
    dump: str | None = None,
    verify: bool = False,
    quiet: bool = False,
) -> int:
    plan = Plan(cfg)
    hess: Any = {}

    # GPTQ needs Hessians, and the only Hessians that describe what a block will
    # really see come from the model that already holds the earlier blocks. So
    # sequential is what you get unless you hand over a bundle on purpose.
    if (
        not sequential
        and not calibrate_only
        and not hessian_dir
        and needs_hessian(cfg)
        and (cfg.calibration or {}).get("comfyui_path")
    ):
        sequential = True
        log("calibrating block by block (pass --hessian-load to reuse a bundle)", quiet)

    if sequential:
        if calibrate_only:
            raise ConfigError("--sequential calibrates as it goes; drop --calibrate-only")
        if hessian_dir:
            raise ConfigError("--sequential builds its own Hessians; drop --hessian-load")
        return _run_sequential(
            cfg,
            srcs[0],
            dst,
            plan,
            per_block=per_block,
            metrics_mode=metrics_mode,
            fail_under=fail_under,
            dump=dump,
            verify=verify,
            quiet=quiet,
        )

    if needs_hessian(cfg):
        from .ptq.hessian import load_bundle

        if hessian_dir:
            hess = load_bundle(hessian_dir)
            log(f"hessians: {len(hess)} layers from {hessian_dir}", quiet)
        if calibrate_only:
            from .ptq import calibrate

            calibrate(
                cfg, srcs[0], hessian_dir, quiet=quiet, dtype=hessian_dtype, groups=groups
            )
            return 0
        if not hess:
            raise ConfigError(
                "algorithm=gptq needs calibration: run with --calibrate-only first, "
                "or pass --hessian-load DIR"
            )
    elif calibrate_only:
        raise ConfigError("--calibrate-only: no rule requests a calibrated algorithm")

    total = _count_weights(srcs, requantize)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"input: {len(srcs)} file(s), {total} weights, container={cfg.container}, device={device}", quiet)

    writer = Writer(cfg.container, cfg.replace_names)
    rows = []
    resolved: dict[str, dict] = {}
    done = 0
    skipped = 0
    started = time.time()

    for src in srcs:
        with Source(src) as s:
            for key in s.weights():
                done += 1
                if not key.endswith(".weight"):
                    writer.add_plain(key, _downcast(s.get(key), cfg))
                    continue
                layer = key[: -len(".weight")]
                qtype, ctx = plan.resolve(layer)
                w = s.dequantize(layer) if layer in s.conf else s.get(key)
                if qtype is None:
                    writer.add_plain(key, _downcast(w, cfg))
                    continue
                if w.ndim != 2 or w.dtype not in QUANT_DTYPES:
                    if skipped == 0:
                        log(f"  skip {layer}: shape={tuple(w.shape)} dtype={w.dtype}", quiet)
                    skipped += 1
                    writer.add_plain(key, _downcast(w, cfg))
                    continue

                w = w.to(device, non_blocking=True)
                qt = _quantize(w, qtype, ctx, layer, hess, cfg, device, quiet)
                writer.add_quantized(layer, qt, qtype)
                resolved[layer] = {
                    "policy": qtype.name,
                    "scale": ctx.scale,
                    "algorithm": ctx.algorithm,
                }
                if metrics_mode != "off":
                    m = compare(w, qt.dequantize(), storage_bits(qt, w.numel()))
                    rows.append((layer, m))
                    if metrics_mode == "layer":
                        log(f"  {layer}: {m.row()}", quiet)
                if done % PROGRESS_EVERY == 0:
                    progress(done, total, layer)
                del w, qt
                if device.type == "cuda" and done % 64 == 0:
                    torch.cuda.empty_cache()

    return _finish(cfg, writer, rows, resolved, dst, dump, verify, metrics_mode, fail_under, quiet, started)


def self_test(cfg: Config, quiet: bool = False) -> int:
    """Quantize a synthetic tensor with every policy in the config."""
    from .quant_type import get as get_type

    w = (torch.randn(256, 512) * 0.02).bfloat16()
    seen = set()
    for rule in cfg.rules:
        if rule.policy in ("keep", "error") or rule.policy in seen:
            continue
        seen.add(rule.policy)
        qtype = get_type(rule.policy)
        ctx = cfg.context(rule)
        qtype.check(ctx)
        qt = qtype.quantize(w, ctx)
        m = compare(w, qt.dequantize(), storage_bits(qt, w.numel()))
        print(f"{qtype.name:20s} {m.row()}")
    return 0
