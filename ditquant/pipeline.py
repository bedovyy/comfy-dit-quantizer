"""Quantization pipeline: optional calibration, then one layer at a time."""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .checkpoint import Writer
from . import provenance
from .config import Config, ConfigError
from .metrics import compare, measure, storage_bits, summary
from .policy import Plan
from .quant_type import QuantContext, QuantType
from .source import Source

QUANT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
PROGRESS_EVERY = 10


def log(msg: str, quiet: bool = False) -> None:
    if not quiet:
        print(msg, flush=True)


def progress(done: int, total: int, layer: str) -> None:
    print(f"PROGRESS {json.dumps({'i': done, 'n': total, 'layer': layer})}", flush=True)


def needs_hessian(cfg: Config) -> bool:
    if cfg.algorithm != "rtn":
        return True
    return any(r.algorithm not in (None, "rtn") for r in cfg.rules)


def _downcast(t: torch.Tensor, cfg: Config) -> torch.Tensor:
    if cfg.downcast_fp32 is not None and t.dtype == torch.float32:
        return t.to(cfg.downcast_fp32)
    return t


def _quantize(
    w,
    qtype: QuantType,
    ctx: QuantContext,
    layer: str,
    hess: Any,
    cfg: Config,
    device,
    quiet: bool,
    extra: dict | None = None,
):
    if ctx.algorithm == "rtn":
        if not bool(cfg.calibration.get("rtn_frozen", False)):
            return qtype.quantize(w, ctx)
        # Round on the same grid the algorithms would use, with no ALS refit, so
        # an rtn-vs-gptq comparison isolates the feedback and nothing else.
        grid = qtype.freeze(w, ctx)
        a = qtype.rotation(w.shape[1], ctx)
        wr = w if a is None else w @ a.to(w.device, w.dtype)
        return qtype.quantize(wr, ctx, scale=grid, prepared=True)
    from .ptq import algo

    H = hess.get(layer)
    if H is None:
        raise ConfigError(f"{layer}: no Hessian in bundle (re-run --calibrate-only)")
    H = H.to(device)
    grid = qtype.freeze(w, ctx)
    if extra and "dXXT" in extra:
        # The cross product follows the weight to the device, and later through
        # the rotation; a format without a rotation still needs the first step.
        extra = {**extra, "dXXT": extra["dXXT"].to(w.device).float()}
    a = qtype.rotation(w.shape[1], ctx)
    if a is not None:
        a = a.to(w.device)
        w = w @ a.to(w.dtype)
        H = a.T.float() @ H.float() @ a.float()
        if extra and "dXXT" in extra:
            # The activations went through the same rotation, so does the pair.
            af = a.float()
            extra = {**extra, "dXXT": af.T @ extra["dXXT"] @ af}
    block = int(cfg.calibration.get("block", 128))
    if qtype.algo_block:
        # A per-group scale was fitted before the loop; keep the feedback inside
        # one group so a pushed column is never re-quantized against a scale
        # that never saw it.
        block = min(block, qtype.algo_block)
    algorithm = algo.get(
        ctx.algorithm,
        damp=float(cfg.calibration.get("damp", 0.01)),
        block=block,
        carry=bool(cfg.calibration.get("carry", True)),
        actorder=bool(cfg.calibration.get("actorder", False)),
        alpha=float(cfg.calibration.get("alpha", 1.0)),
        trust=bool(cfg.calibration.get("trust", True)),
    )
    if extra and "dXXT" in extra:
        # The trust region bounds the correction against the grid it lands on.
        extra = {**extra, "grid_step": qtype.grid_step(grid)}
    state = algorithm.prepare(w, H, extra)
    wq = algorithm.run(w, grid, qtype, state)
    if bool(cfg.calibration.get("refit_channel", False)):
        got = qtype.refit_channel(w, wq, H)
        if got is not None:
            # The stored per-channel scale carries the gain, so the codes that
            # get packed are unchanged — only their dequantisation moves.
            wq, mul = got
            grid = {**grid, "s_channel": grid["s_channel"] * mul.to(grid["s_channel"].dtype)}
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
    """Sort key that keeps transformer blocks in numeric order, tail last.

    Any segment ending in `blocks` counts, not just the literal `blocks`: Flux
    names its two families `double_blocks` and `single_blocks`, and missing them
    turns every linear into its own group, which means one calibration pass per
    linear instead of one per block.
    """
    parts = layer.split(".")
    for i, part in enumerate(parts):
        if part.endswith("blocks") and i + 1 < len(parts) and parts[i + 1].isdigit():
            return f"{'.'.join(parts[:i])}.{part}.{int(parts[i + 1]):04d}"
    return "~" + layer


def _finish(cfg, writer, rows, resolved, dst, dump, verify, metrics_mode, fail_under, quiet, started,
            src=None, metrics_json=None) -> int:
    if verify:
        problems = writer.verify()
        if problems:
            raise ConfigError("output check failed:\n  " + "\n  ".join(problems[:10]))

    writer.save(dst, provenance.build(cfg, src))
    log(f"wrote {dst} in {time.time() - started:.1f}s ({len(writer.tensors)} tensors)", quiet)

    if dump:
        Path(dump).write_text(
            json.dumps({"config": cfg.as_dict(), "layers": resolved}, indent=2), encoding="utf-8"
        )
        log(f"resolved config: {dump}", quiet)

    if metrics_json and rows:
        # The per-layer table is what a keep-list gets derived from, so it has to
        # survive the run in a form another program can read.
        Path(metrics_json).write_text(
            json.dumps([{"layer": n, **asdict(m)} for n, m in rows], indent=2), encoding="utf-8"
        )
        log(f"layer metrics: {metrics_json}", quiet)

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


_STAGE = (
    (".mlp.layer2", 5),
    (".mlp.layer1", 4),
)


def _stage_index(layer: str) -> int:
    """Dependency stage inside a block: qkv, out, qkv, out, mlp1, mlp2.

    gptaq only sees a non-zero input delta once earlier layers of the block are
    already quantized, so a block quantized in one shot reduces it to gptq.
    """
    for suffix, idx in _STAGE:
        if suffix in layer:
            return idx
    if ".cross_attn." in layer:
        return 3 if layer.endswith("output_proj") else 2
    if ".self_attn." in layer:
        return 1 if layer.endswith("output_proj") else 0
    return 0


def _split_stages(group: list) -> list[list]:
    buckets: dict[int, list] = {}
    for item in group:
        buckets.setdefault(_stage_index(item[0]), []).append(item)
    return [buckets[i] for i in sorted(buckets)]


def _quantize_stage(stage, s, H, extra, cfg, device, quiet, writer, resolved, rows, metrics_mode, model):
    from .ptq.hooks import resolve_modules

    modules = resolve_modules(model, [layer for (layer, _, _, _, _) in stage])
    for layer, key, qtype, ctx, _k in stage:
        w = s.get(key).to(device, non_blocking=True)
        # `extra` mirrors `H`: one entry per layer, selected here.
        layer_extra = {"dXXT": extra["dXXT"][layer]} if extra is not None else None
        qt = _quantize(w, qtype, ctx, layer, H, cfg, device, quiet, layer_extra)
        writer.add_quantized(layer, qt, qtype)
        resolved[layer] = {
            "policy": qtype.name,
            "scale": ctx.scale,
            "algorithm": ctx.algorithm,
        }
        if metrics_mode != "off":
            deq = qt.dequantize()
            m = measure(w, deq, storage_bits(qt, w.numel()), H.get(layer) if H else None)
            rows.append((layer, m))
            if metrics_mode == "layer":
                log(f"  {layer}: {m.row()}", quiet)
        # The next stage calibrates against this weight, so install it.
        module = modules[layer]
        module.weight.data.copy_(qt.dequantize().to(module.weight.dtype))
        del w, qt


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
    metrics_json: str | None = None,
) -> int:
    """Quantize block by block, calibrating each on the blocks already quantized.

    Every group is measured on the model that already holds the earlier groups'
    quantized weights, so its Hessian sees the activations it will really get
    rather than the clean ones. Costs one sampling run per group.
    """
    from .ptq import inputs
    from .ptq.comfy_env import ComfyEnv
    from .ptq.hooks import HessianCollector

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
        with ComfyEnv(comfyui, cal.get("folders")) as env:
            model = env.load_diffusion_model(src)
            clip = None
            if cal.get("clip"):
                clip = env.load_clip(
                    cal["clip"]["path"], cal["clip"].get("type", "stable_diffusion")
                )
            negative = inputs.encode(clip, "") if clip else None
            from .ptq import algo as algos
            from .ptq.hooks import NativeCapture

            def sample_block(gi: int) -> None:
                start = (gi * per_block) % len(prompts)
                for n in range(per_block):
                    prompt = prompts[(start + n) % len(prompts)]
                    latent = inputs.empty_latent(model, resolution)
                    positive = inputs.encode(clip, prompt) if clip else None
                    inputs.sample(model, positive, negative, latent, steps, seed=gi * 7 + n)

            for gi, name in enumerate(order):
                group = groups[name]
                shapes = {layer: k for (layer, _, _, _, k) in group}
                needs_delta = any(
                    ctx.algorithm != "rtn" and "delta" in algos.get(ctx.algorithm).needs
                    for (_, _, _, ctx, _) in group
                )
                if not needs_delta:
                    # Block at a time: one pass, one Hessian, ten layers. This is
                    # the path every algorithm but gptaq takes.
                    collector = HessianCollector(shapes, max_bytes=max_bytes)
                    collector.attach(model)
                    sample_block(gi)
                    H = collector.finish()
                    _quantize_stage(
                        group, s, H, None, cfg, device, quiet, writer, resolved, rows, metrics_mode, model
                    )
                    del H, collector
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    log(
                        f"  [{gi + 1}/{len(order)}] {name}: {len(group)} layers, "
                        f"{time.time() - started:.0f}s elapsed",
                        quiet,
                    )
                    continue

                # gptaq needs both the clean input and the input it will really
                # see. The clean pass also supplies the Hessian: measuring it per
                # stage instead produced near-singular Hessians on some blocks
                # and the column loop ran away (block 13: 5.6 dB). The paper's
                # own H is XX^T, the unperturbed one, so this is also the closer
                # reading.
                cap = NativeCapture(shapes)
                hess = HessianCollector(shapes, max_bytes=max_bytes)
                cap.attach(model)
                hess.attach(model)
                sample_block(gi)
                native = cap.finish()
                H = hess.finish()
                hess.detach()

                stages_list = _split_stages(group)
                for stage in stages_list:
                    delta = HessianCollector(
                        {layer: k for (layer, _, _, _, k) in stage},
                        max_bytes=max_bytes,
                        native=native,
                        delta_only=True,
                    )
                    delta.attach(model)
                    sample_block(gi)
                    delta.finish()
                    _quantize_stage(
                        stage,
                        s,
                        H,
                        {"dXXT": delta.dXXT},
                        cfg,
                        device,
                        quiet,
                        writer,
                        resolved,
                        rows,
                        metrics_mode,
                        model,
                    )
                    del delta
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                native = None
                del native, H
                log(
                    f"  [{gi + 1}/{len(order)}] {name}: {len(group)} layers in "
                    f"{len(stages_list)} stage(s), {time.time() - started:.0f}s elapsed",
                    quiet,
                )
            env.unload()
            # Drop the reference so the allocator can have the weights back;
            # `del` here makes pyflakes treat the closure's use as undefined.
            model = None

    return _finish(cfg, writer, rows, resolved, dst, dump, verify, metrics_mode, fail_under, quiet, started,
                   src, metrics_json)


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
    metrics_json: str | None = None,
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
            metrics_json=metrics_json,
        )

    if needs_hessian(cfg):
        from .ptq.hessian import load_bundle

        if hessian_dir:
            hess = load_bundle(hessian_dir)
            log(f"hessians: {len(hess)} layers from {hessian_dir}", quiet)
        if calibrate_only:
            from .ptq.calibration import calibrate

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
                    deq = qt.dequantize()
                    m = measure(w, deq, storage_bits(qt, w.numel()), hess.get(layer))
                    rows.append((layer, m))
                    if metrics_mode == "layer":
                        log(f"  {layer}: {m.row()}", quiet)
                if done % PROGRESS_EVERY == 0:
                    progress(done, total, layer)
                del w, qt
                if device.type == "cuda" and done % 64 == 0:
                    torch.cuda.empty_cache()

    return _finish(cfg, writer, rows, resolved, dst, dump, verify, metrics_mode, fail_under, quiet, started,
                   srcs[0], metrics_json)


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
