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
    a = qtype.rotation(w.shape[1], ctx)
    if a is not None:
        a = a.to(w.device)
        w = w @ a.to(w.dtype)
        H = a.T.float() @ H.float() @ a.float()
    scale = qtype.make_scale(w, ctx)
    damp = float(cfg.calibration.get("damp", 0.01))
    wq = gptq(w, H, qtype, scale, damp=damp, quiet=quiet)
    return qtype.quantize(wq, ctx, scale=scale, prepared=True)


def _count_weights(srcs, requantize: bool) -> int:
    total = 0
    for src in srcs:
        with Source(src) as s:
            if s.conf and not requantize:
                raise ConfigError(f"{src}: already quantized; pass --requantize")
            total += sum(1 for k in s.weights() if k.endswith(".weight"))
    return total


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
    metrics_mode: str = "summary",
    fail_under: tuple[str, float] | None = None,
    dump: str | None = None,
    verify: bool = False,
    quiet: bool = False,
) -> int:
    plan = Plan(cfg)
    hess: Any = {}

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

    if verify:
        problems = writer.verify()
        if problems:
            raise ConfigError("output check failed:\n  " + "\n  ".join(problems[:10]))

    writer.save(dst, {"format": "pt"})
    elapsed = time.time() - started
    log(f"wrote {dst} in {elapsed:.1f}s ({len(writer.tensors)} tensors)", quiet)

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
