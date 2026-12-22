"""Quantization pipeline: optional calibration, then one layer at a time."""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from . import paths, provenance
from .checkpoint import Writer
from .config import Config, ConfigError, Rule, calibration_settings
from .memory import (
    PeakTracker,
    check_memory,
    estimate_memory,
    format_estimate,
    format_peak,
    probe_hardware,
)
from .metrics import compare, measure, storage_bits, summary
from .policy import Plan
from .quant_type import QuantContext, QuantType
from .selection import block_of, quantizable, rejected
from .source import Source

QUANT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
PROGRESS_EVERY = 10


def log(msg: str, quiet: bool = False) -> None:
    if not quiet:
        from .ptq.progress import write

        write(msg)


def progress(done: int, total: int, layer: str) -> None:
    print(f"PROGRESS {json.dumps({'i': done, 'n': total, 'layer': layer})}", flush=True)


def needs_hessian(cfg: Config) -> bool:
    """Cheap pre-check: could any layer need a Hessian?

    Coarse on purpose -- it does not read the checkpoint. A config can still
    resolve to no calibrated layer (`calibration.split_targets` empty, e.g.
    every rule overridden to rtn or kept) and then calibrates nothing.
    """
    if cfg.algorithm != "rtn":
        return True
    return any(r.algorithm not in (None, "rtn") for r in cfg.rules)


def _downcast(t: torch.Tensor, cfg: Config) -> torch.Tensor:
    if cfg.downcast_fp32 is not None and t.dtype == torch.float32:
        return t.to(cfg.downcast_fp32)
    return t


def algorithm_block(cfg: Config, qtype: QuantType, ctx: QuantContext) -> int:
    """Column block for the algorithm: the config's, capped for block-local runs.

    With `carry` on (the default) the cross-block term makes the loop exact
    GPTQ, so the block size is a tiling parameter and the result is
    block-invariant; capping it there only costs BLAS efficiency. With `carry`
    off the block is the whole feedback horizon, and a format whose scale is
    per group must not let it cross a group boundary.
    """
    block = int(cfg.calibration.get("block", 128))
    limit = qtype.block_limit(ctx)
    if limit and not bool(cfg.calibration.get("carry", True)):
        block = min(block, limit)
    return block


def _limited_formats(cfg: Config) -> list[str]:
    """Policies a block-local (carry off) loop has to cap, among the rules in use.

    Only `gptq` and `gptaq` take `block`/`carry`: rtn has no loop and ldlq has
    no block to cap, so `actorder` with `carry: false` is harmless for them.
    """
    from .quant_type import UnsupportedError
    from .quant_type import get as get_type

    rules = list(cfg.rules)
    if cfg.default not in ("keep", "error"):
        rules.append(Rule(("",), cfg.default))
    out = set()
    for rule in rules:
        if rule.policy in ("keep", "error"):
            continue
        ctx = cfg.context(rule)
        if ctx.algorithm not in ("gptq", "gptaq"):
            continue
        try:
            qtype = get_type(rule.policy)
        except UnsupportedError:
            continue
        if qtype.block_limit(ctx) is not None:
            out.add(rule.policy)
    return sorted(out)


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
    *,
    H_preloaded: torch.Tensor | None = None,
):
    compute_dtype = str(cfg.calibration.get("compute_dtype", "auto"))
    with torch.no_grad():
        if compute_dtype == "bf16" and w.dtype == torch.float32:
            w = w.to(torch.bfloat16)
        if ctx.algorithm == "rtn":
            if not bool(cfg.calibration.get("rtn_frozen", False)):
                return qtype.quantize(w, ctx)
            # Round on the same grid the algorithms would use, with no ALS refit, so
            # an rtn-vs-gptq comparison isolates the feedback and nothing else.
            if qtype.freeze_needs_unrotated:
                grid = qtype.freeze(w, ctx)
                wr = qtype.rotate_weight(w, ctx)
            else:
                wr = qtype.rotate_weight(w, ctx)
                grid = qtype.freeze(wr, ctx, rotated=True)
            return qtype.quantize(wr, ctx, scale=grid, prepared=True)
        from .ptq import algo

        H = H_preloaded
        if H is None:
            if hasattr(hess, "get_on_device"):
                H = hess.get_on_device(layer, device)
            else:
                H = hess.get(layer)
        if H is None:
            raise ConfigError(f"{layer}: no Hessian in bundle (re-run --calibrate-only)")
        if H.device != device:
            H = H.to(device, non_blocking=True)
        if extra and "dXXT" in extra:
            # The cross product follows the weight to the device, and later through
            # the rotation; a format without a rotation still needs the first step.
            extra = {**extra, "dXXT": extra["dXXT"].to(w.device, non_blocking=True).float()}
        if qtype.freeze_needs_unrotated:
            grid = qtype.freeze(w, ctx)
            w = qtype.rotate_weight(w, ctx)
        else:
            w = qtype.rotate_weight(w, ctx)
            grid = qtype.freeze(w, ctx, rotated=True)
        if qtype.rotation_block_size(ctx) is not None or qtype.rotation(w.shape[1], ctx) is not None:
            H = qtype.rotate_matrix(H, ctx)
            if extra and "dXXT" in extra:
                # The activations went through the same rotation, so does the pair.
                extra = {**extra, "dXXT": qtype.rotate_matrix(extra["dXXT"], ctx)}
        block = algorithm_block(cfg, qtype, ctx)
        algorithm = algo.get(
            ctx.algorithm,
            damp=float(cfg.calibration.get("damp", 0.01)),
            block=block,
            carry=bool(cfg.calibration.get("carry", True)),
            actorder=bool(cfg.calibration.get("actorder", False)),
            alpha=float(cfg.calibration.get("alpha", 1.0)),
            trust=bool(cfg.calibration.get("trust", True)),
            compute_dtype=compute_dtype,
        )
        algorithm.layer = layer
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
    """Sort key that keeps transformer blocks in numeric order, tail last."""
    return block_of(layer) or "~" + layer


def resolve_per_block(per_block: int | None, prompts: list) -> int:
    """Prompts per block for a sequential run; None means all prompts in the file."""
    return len(prompts) if per_block is None else max(1, int(per_block))


def _stage_hessian(
    stage, model, native, sample, max_bytes: int, device=None, compute_dtype: str = "auto"
):
    """GPTAQ's per-stage pair, measured in one pass on the quantized-side input.

    H = X_q^T X_q and dXXT = (X_ref - X_q)^T X_q, from the same pass and the
    same input X_q (paper Alg. 2, eqs. 9-11). Returns (H, dXXT) on the host;
    the delta is taken before finish() clears it.
    """
    from .ptq.hooks import HessianCollector

    collector = HessianCollector(
        {layer: shape for (layer, _, _, _, shape) in stage},
        max_bytes=max_bytes,
        native=native,
        delta_only=False,
        device=device,
        compute_dtype=compute_dtype,
    )
    collector.attach(model)
    sample()
    dXXT = collector.take_delta()
    H = collector.finish()
    return H, dXXT


def _warn_named_denied(layer: str, shape: tuple[int, ...], quiet: bool) -> None:
    """Say so when a rule names a layer the structural rules would have kept.

    The user asked for this layer, so it is quantized -- but naming a layer is
    not evidence that quantizing it is safe. A broad rule (`match: ["blocks."]`)
    catches the modulation branches by accident, and those amplify error across
    every activation in a block.
    """
    why = rejected(layer, shape)
    if not why or quiet:
        return
    print(f"warning: {layer} is quantized because a rule names it", file=sys.stderr, flush=True)
    print(f"         {why}: quality may suffer", file=sys.stderr, flush=True)


def _gate(qtype, ctx, layer: str, w, named: tuple[str, ...]) -> str | None:
    """Why this layer keeps its precision, or None to go ahead."""
    if w.dtype not in QUANT_DTYPES:
        return f"dtype={w.dtype}"
    return quantizable(qtype, ctx, layer, tuple(w.shape), named)


def _announce_memory(cfg, srcs, plan, hessian_dir, quiet, mode=None, per_block=None):
    """Print the one-line memory estimate and any warnings; return the estimate."""
    try:
        est = estimate_memory(
            cfg, srcs, plan, hessian_dir=hessian_dir, mode=mode, per_block=per_block
        )
    except Exception as exc:  # advisory only: never block a run on the estimate
        log(f"memory estimate unavailable: {exc}", quiet)
        return None
    hw = probe_hardware()
    log(format_estimate(est, hw), quiet)
    for w in check_memory(est, hw):
        print(f"warning: {w}", file=sys.stderr, flush=True)
    return est


def _peak_dict(est, vram, ram_peak) -> dict:
    alloc, reserved = vram
    return {
        "vram_alloc": alloc,
        "vram_reserved": reserved,
        "ram_peak": ram_peak,
        "est_vram": None if est is None else est.vram_est,
        "est_ram": None if est is None else est.ram_est,
    }


def _memory_block(est, peak, phases=None) -> dict:
    return {
        "estimate": est.as_dict() if est is not None else None,
        "peak": peak,
        "phases": phases or {},
    }


def _finish(cfg, writer, rows, resolved, dst, dump, verify, metrics_mode, fail_under, quiet, started,
            src=None, metrics_json=None, cal_override=None, memory=None) -> int:
    if verify:
        problems = writer.verify()
        if problems:
            raise ConfigError("output check failed:\n  " + "\n  ".join(problems[:10]))

    writer.save(dst, provenance.build(cfg, src, calibration=cal_override))
    log(f"wrote {dst} in {time.time() - started:.1f}s ({len(writer.tensors)} tensors)", quiet)
    if memory is not None:
        log(format_peak(memory["peak"]), quiet)

    if dump:
        Path(dump).write_text(
            json.dumps({"config": cfg.as_dict(), "layers": resolved}, indent=2), encoding="utf-8"
        )
        log(f"resolved config: {dump}", quiet)

    if metrics_json and (rows or memory is not None):
        # The per-layer table is what a keep-list gets derived from, so it has to
        # survive the run in a form another program can read; the memory block
        # puts the measured peak next to the estimate it came from.
        payload = {"layers": [{"layer": n, **asdict(m)} for n, m in rows]}
        if memory is not None:
            payload["memory"] = memory
        Path(metrics_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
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


def _delta_algorithms(cfg: Config) -> set[str]:
    """Algorithms a quantizing rule can reach that need a per-stage delta."""
    from .ptq import algo as algos

    names = {cfg.algorithm} if cfg.default not in ("keep", "error") else set()
    for rule in cfg.rules:
        if rule.policy and rule.policy not in ("keep", "error"):
            names.add(rule.algorithm or cfg.algorithm)
    out = set()
    for name in names:
        if name == "rtn":
            continue
        try:
            if "delta" in algos.get(name).needs:
                out.add(name)
        except KeyError:
            continue  # an unknown name is reported where it is used
    return out


def validate_plan(
    cfg: Config, mode: str | None = None, calibrate_only: bool = False, hessian_dir: str | None = None
) -> None:
    """Reject what the pipeline cannot honor before any work starts.

    gptaq corrects against the input the partially quantized model produces, so
    its delta exists only block by block. A global run has no delta at all: it
    used to fail deep inside `prepare()` after the calibration had already been
    paid for, and before that it silently behaved as gptq.

    The mode-key conflicts and the actorder/carry conflict live here rather than
    only in `run()` so `--validate-only` reports them too.
    """
    cal = calibration_settings(cfg)
    mode = mode or str(cal["mode"])
    delta = _delta_algorithms(cfg)
    if delta and mode != "sequential":
        raise ConfigError(
            f"calibration.mode={mode} cannot run {', '.join(sorted(delta))}: the "
            "correction is fitted against the input the partially quantized model "
            "produces, which exists only block by block. Set calibration.mode: "
            "sequential, and drop calibration.global.hessian_dir -- sequential measures "
            "its own Hessians and cannot reuse a bundle."
        )
    if mode == "sequential":
        if calibrate_only:
            raise ConfigError(
                "calibration.mode=sequential calibrates as it goes; drop --calibrate-only"
            )
        if cal.get("hessian_dir") or hessian_dir:
            raise ConfigError(
                "calibration.mode=sequential builds its own Hessians block by "
                "block and never reuses a bundle; drop calibration.global.hessian_dir "
                "or use mode: global"
            )
    if not cal.get("carry", True) and cal.get("actorder", False):
        limited = _limited_formats(cfg)
        if limited:
            raise ConfigError(
                f"calibration.actorder with carry: false on {', '.join(limited)}: the "
                "column permutation mixes scale groups inside one block; set carry: true "
                "(the default) or actorder: false"
            )


def _quantize_stage(stage, s, H, extra, cfg, device, quiet, writer, resolved, rows, metrics_mode, model):
    from .ptq.hooks import resolve_modules

    modules = resolve_modules(model, {layer: shape for (layer, _, _, _, shape) in stage})
    compute_dtype = str(cfg.calibration.get("compute_dtype", "auto"))
    fp32_bf16_count = 0
    with torch.no_grad():
        for layer, key, qtype, ctx, _k in stage:
            w = s.dequantize(layer) if layer in s.conf else s.get(key)
            if compute_dtype == "bf16" and w.dtype == torch.float32:
                fp32_bf16_count += 1
            w = w.to(device, non_blocking=True)
            # `extra` mirrors `H`: one entry per layer, selected here.
            layer_extra = {"dXXT": extra["dXXT"][layer]} if extra is not None else None
            H_gpu = None
            if metrics_mode != "off" and H and layer in H:
                H_gpu = H[layer].to(device, non_blocking=True)
            qt = _quantize(
                w, qtype, ctx, layer, H, cfg, device, quiet, layer_extra, H_preloaded=H_gpu
            )
            writer.add_quantized(layer, qt, qtype)
            resolved[layer] = {
                "policy": qtype.name,
                "scale": ctx.scale,
                "algorithm": ctx.algorithm,
            }
            # Dequantize once: both metrics and the in-place model update read it.
            deq = qt.dequantize()
            if metrics_mode != "off":
                m = measure(w, deq, storage_bits(qt, w.numel()), H_gpu)
                rows.append((layer, m))
                if metrics_mode == "layer":
                    log(f"  {layer}: {m.row()}", quiet)
            # The next stage calibrates against this weight, so install it.
            module = modules[layer]
            module.weight.data.copy_(deq.to(module.weight.dtype))
            del w, qt, deq, H_gpu
    return fp32_bf16_count


def _drop_nonlinear(groups, model, source, writer, cfg, quiet) -> dict[str, list]:
    """Move layers the model does not run as a linear back to plain precision."""
    from .ptq.hooks import ModuleIndex, linear_like

    index = ModuleIndex(model)
    out: dict[str, list] = {}
    for name, items in groups.items():
        kept = []
        for item in items:
            layer, key, _, _, shape = item
            try:
                module = index.resolve(layer, shape)
            except KeyError as exc:
                raise ConfigError(str(exc)) from exc
            if linear_like(module):
                kept.append(item)
            else:
                log(f"  keep {layer}: not a linear module", quiet)
                writer.add_plain(key, _downcast(source.get(key), cfg))
        if kept:
            out[name] = kept
    return out


def _run_sequential(
    cfg: Config,
    src: str,
    dst: str,
    plan: Plan,
    *,
    per_block: int | None,
    metrics_mode: str,
    fail_under,
    dump: str | None,
    verify: bool,
    quiet: bool,
    metrics_json: str | None = None,
    estimate=None,
    tracker=None,
) -> int:
    """Quantize block by block, calibrating each on the blocks already quantized.

    Every group is measured on the model that already holds the earlier groups'
    quantized weights, so its Hessian sees the activations it will really get
    rather than the clean ones. Costs one sampling run per group.
    """
    from .ptq import inputs
    from .ptq.comfy_env import ComfyEnv
    from .ptq.hooks import HessianCollector
    from .ptq.stages import StageProbe, load_arch, split_stages
    from .ptq.algo import gptaq as gptaq_mod

    started = time.time()
    cal = calibration_settings(cfg)
    try:
        comfyui = paths.comfyui_root()
    except FileNotFoundError as exc:
        raise ConfigError(str(exc)) from exc
    prompts = inputs.calibration_prompts(cal)
    sampling = inputs.sampling(cal)
    max_bytes = int(float(cal.get("max_gb", 8)) * 2**30)
    auto = per_block is None
    per_block = resolve_per_block(per_block, prompts)
    if auto:
        log(f"per_block: {per_block} (auto: all prompts in the file)", quiet)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arch, arch_file = load_arch(Path(src).stem)
    if arch_file:
        log(f"architectures: {arch_file}", quiet)
    gptaq_mod.reset_stats()

    writer = Writer(cfg.container, cfg.replace_names)
    rows: list = []
    resolved: dict[str, dict] = {}
    groups: dict[str, list] = {}
    kept: dict[str, int] = {}

    with Source(src) as s:
        for key in s.weights():
            if not key.endswith(".weight"):
                writer.add_plain(key, _downcast(s.get(key), cfg))
                continue
            layer = key[: -len(".weight")]
            qtype, ctx, named = plan.resolve(layer)
            w = s.dequantize(layer) if layer in s.conf else s.get(key)
            why = None if qtype is None else _gate(qtype, ctx, layer, w, named)
            if qtype is None or why:
                if why:
                    kept[why.split("=")[0]] = kept.get(why.split("=")[0], 0) + 1
                writer.add_plain(key, _downcast(w, cfg))
                continue
            if named:
                _warn_named_denied(layer, tuple(w.shape), quiet)
            groups.setdefault(_block_key(layer), []).append(
                (layer, key, qtype, ctx, tuple(w.shape))
            )
            del w

        if kept:
            detail = ", ".join(f"{n} {c}" for n, c in sorted(kept.items()))
            log(f"  keep bf16: {detail}", quiet)
        order = sorted(groups)
        total = sum(len(g) for g in groups.values())
        log(
            f"sequential: {total} layers in {len(order)} groups, "
            f"{per_block} prompt(s) x {sampling['steps']} step(s) at "
            f"{sampling['resolution']}px each, cfg {sampling['cfg']}, "
            f"seed {sampling['seed']}, "
            f"{sampling['sampler']}/{sampling['scheduler']}",
            quiet,
        )

        # DynamicVRAM stays off here: sequential mode installs each quantized
        # block by writing into `module.weight` in place, and under
        # DynamicVRAM the weights are read-only safetensors mmaps
        # (utils.load_safetensors) until loaded into the VBAR -- writing to one
        # segfaults. The per-block Hessians are small, so the extra VRAM
        # DynamicVRAM frees buys nothing here.
        with ComfyEnv(comfyui, cal.get("folders"), dynamic=False) as env:
            compute_dtype = str(cal.get("compute_dtype", "auto"))
            model = env.load_diffusion_model(src, dtype=compute_dtype, quiet=quiet)
            # Only the calibration path has a live model, so only here can a
            # layer be checked for being a GEMM at all: a 2-D weight inside a
            # block can still be an embedding or a table, and quantizing one
            # makes ComfyUI's strict load fail rather than degrade.
            groups = _drop_nonlinear(groups, model, s, writer, cfg, quiet)
            order = sorted(groups)
            clip = None
            if cal.get("clip"):
                clip = env.load_clip(
                    cal["clip"]["path"], cal["clip"].get("type", "stable_diffusion")
                )
            # Encode every unique prompt (and the negative, even at cfg 1: the guider
            # walks both conds when the patcher is dynamic, and None is not
            # iterable), then let the text encoder go: its VRAM is free while
            # blocks are calibrated instead of sitting next to the activations.
            if clip is not None:
                encoded_cache: dict[str, object] = {}

                def _enc(text: str):
                    if text not in encoded_cache:
                        encoded_cache[text] = inputs.encode(clip, text)
                    return encoded_cache[text]

                negative = _enc(sampling["negative"])
                positives = [_enc(prompt) for prompt in prompts]
                env.unload_clip(clip)
                clip = None
            else:
                negative = None
                positives = None
            from .ptq import algo as algos
            from .ptq.hooks import NativeCapture
            from .ptq.progress import Bars

            # ComfyUI's per-call bar is off: one bar over blocks, one over the
            # steps of the block's sampling passes, both reused in place.
            bars = Bars(len(order), sampling["steps"], desc="blocks")
            bars.reset_inner(per_block * sampling["steps"])

            def end_block() -> None:
                bars.outer()
                bars.reset_inner(per_block * sampling["steps"])

            def sample_block(gi: int) -> None:
                start = (gi * per_block) % len(prompts)
                for n in range(per_block):
                    latent = inputs.empty_latent(model, sampling["resolution"])
                    positive = (
                        positives[(start + n) % len(prompts)] if positives is not None else None
                    )
                    bars.begin()
                    inputs.sample(
                        model,
                        positive,
                        negative,
                        latent,
                        sampling["steps"],
                        seed=sampling["seed"],
                        cfg=sampling["cfg"],
                        sampler=sampling["sampler"],
                        scheduler=sampling["scheduler"],
                        callback=bars.callback,
                        disable_pbar=True,
                    )
                    bars.end()

            fp32_bf16_layers = 0
            for gi, name in enumerate(order):
                bars.set_desc(name)
                group = groups[name]
                shapes = {layer: shape for (layer, _, _, _, shape) in group}
                needs_delta = any(
                    ctx.algorithm != "rtn" and "delta" in algos.get(ctx.algorithm).needs
                    for (_, _, _, ctx, _) in group
                )
                if not needs_delta:
                    # Block at a time: one pass, one Hessian, ten layers. This is
                    # the path every algorithm but gptaq takes.
                    collector = HessianCollector(
                        shapes, max_bytes=max_bytes, compute_dtype=compute_dtype
                    )
                    collector.attach(model)
                    sample_block(gi)
                    H = collector.finish()
                    fp32_bf16_layers += _quantize_stage(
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
                    if not bars.enabled:
                        progress(gi + 1, len(order), name)
                    end_block()
                    continue

                # gptaq measures the pair (input to correct from, input the
                # layer will really see) per dependency stage. The block-entry
                # pass captures only the native inputs and the execution order;
                # each stage then accumulates H = X_q^T X_q and
                # dXXT = (X_ref - X_q)^T X_q in one pass, on the same
                # quantized-side input X_q (paper Alg. 2, eqs. 9-11).
                #
                # The reference is this block's entry, not the full-precision
                # input: upstream blocks are already quantized here. The delta
                # therefore covers drift within the block only, which is the
                # documented limitation of this implementation.
                cap = NativeCapture(shapes, max_bytes=max_bytes)
                probe = StageProbe(shapes)
                cap.attach(model)
                probe.attach(model)
                try:
                    sample_block(gi)
                finally:
                    # detach on the error path too (the RAM cap raises inside
                    # the hook): a leaked hook would keep the model alive.
                    cap.detach()
                    probe.detach()
                native = cap.finish()
                # `order` is the block list this loop enumerates; the probe's
                # execution order is a different list (layer names).
                exec_order, inputs_seen = probe.finish()

                stages_list, stage_source = split_stages(
                    group, arch=arch, order=exec_order, inputs=inputs_seen
                )
                if len(stages_list) < 2:
                    log(
                        f"  WARNING: {name}: gptaq sees one stage for {len(group)} layers "
                        f"({stage_source}); the delta is zero and gptaq equals gptq here",
                        quiet,
                    )
                any_delta = False
                for stage in stages_list:
                    H, dXXT = _stage_hessian(
                        stage,
                        model,
                        native,
                        lambda: sample_block(gi),
                        max_bytes,
                        compute_dtype=compute_dtype,
                    )
                    if not any_delta and any(bool(v.abs().any()) for v in dXXT.values()):
                        any_delta = True
                    fp32_bf16_layers += _quantize_stage(
                        stage,
                        s,
                        H,
                        {"dXXT": dXXT},
                        cfg,
                        device,
                        quiet,
                        writer,
                        resolved,
                        rows,
                        metrics_mode,
                        model,
                    )
                    del H, dXXT
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                if len(stages_list) > 1 and not any_delta:
                    log(
                        f"  WARNING: {name}: gptaq delta is zero at every stage "
                        f"({stage_source}); the correction does nothing for this block",
                        quiet,
                    )
                native = None
                del native
                log(
                    f"  [{gi + 1}/{len(order)}] {name}: {len(group)} layers in "
                    f"{len(stages_list)} stage(s) via {stage_source}, "
                    f"{time.time() - started:.0f}s elapsed",
                    quiet,
                )
                if not bars.enabled:
                    progress(gi + 1, len(order), name)
                end_block()
            bars.close()
            # Drop the reference before unloading so the allocator can reclaim
            # the weights immediately; `del` here makes pyflakes treat the
            # closure's use as undefined.
            model = None
            env.unload()

    if fp32_bf16_layers and not quiet:
        print(
            f"warning: {fp32_bf16_layers} FP32 layer(s) quantized with compute_dtype=bf16; "
            "precision loss may occur (use compute_dtype=auto or fp32 to preserve FP32)",
            file=sys.stderr,
            flush=True,
        )

    line = gptaq_mod.stats_line()
    if line:
        log(line, quiet)
    vram = tracker.vram() if tracker is not None else (None, None)
    peak = _peak_dict(estimate, vram, tracker.ram() if tracker is not None else None)
    memory = _memory_block(estimate, peak)
    return _finish(cfg, writer, rows, resolved, dst, dump, verify, metrics_mode, fail_under, quiet, started,
                   src, metrics_json, cal_override={"per_block": per_block}, memory=memory)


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
    mode: str | None = None,
    per_block: int | None = None,
    metrics_mode: str = "summary",
    fail_under: tuple[str, float] | None = None,
    dump: str | None = None,
    verify: bool = False,
    quiet: bool = False,
    metrics_json: str | None = None,
) -> int:
    started = time.time()
    plan = Plan(cfg)
    hess: Any = {}

    cal = calibration_settings(cfg)
    mode = mode or str(cal["mode"])
    per_block = per_block if per_block is not None else cal["per_block"]
    hessian_dir = hessian_dir or cal.get("hessian_dir")
    if mode == "global" and per_block is not None:
        log(
            "  note: calibration.sequential.per_block does not apply to "
            "mode: global; one pass runs every prompt",
            quiet,
        )

    validate_plan(cfg, mode, calibrate_only=calibrate_only, hessian_dir=hessian_dir)
    if mode == "sequential" and bool(cal.get("actorder")) and _delta_algorithms(cfg):
        # The correction is defined on the columns as they are; a permutation
        # would need P permuted with them, and GPTAQ does not take the option.
        log(
            "  note: calibration.actorder does not apply to gptaq; its "
            "correction has no column permutation",
            quiet,
        )

    est = _announce_memory(
        cfg, srcs, plan, hessian_dir if mode == "global" else None, quiet,
        mode=mode, per_block=per_block,
    )
    tracker = PeakTracker()

    if mode == "sequential":
        if len(srcs) > 1:
            raise ConfigError(
                f"calibration.mode=sequential takes one SRC checkpoint, got {len(srcs)}: "
                "merging multiple sources is only supported in mode: global"
            )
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
            estimate=est,
            tracker=tracker,
        )

    nonlinear: set[str] = set()
    if needs_hessian(cfg):
        from .ptq.calibration import (
            bundle_identity,
            bundle_path,
            calibrate,
            calibrate_extras,
            overlay_identity,
            prepare_bundle,
            split_targets,
            verify_bundle,
        )
        from .ptq.hessian import Overlay, load_bundle

        base_shapes, extras = split_targets(cfg, srcs[0])
        if not base_shapes and not extras:
            # Every rule that would calibrate is overridden to rtn or kept:
            # nothing to measure, whatever the root algorithm says.
            if calibrate_only:
                raise ConfigError("--calibrate-only: no rule requests a calibrated algorithm")
        else:
            if calibrate_only and not hessian_dir:
                raise ConfigError(
                    "--calibrate-only writes a bundle: set calibration.global.hessian_dir "
                    "or pass --hessian-dir DIR"
                )
            identity = bundle_identity(cfg, srcs[0]) if base_shapes else None
            extra = overlay_identity(cfg, srcs[0], identity=identity) if extras else None

            import shutil
            import tempfile

            tmp = None
            if hessian_dir:
                base_path = bundle_path(hessian_dir, identity) if identity else None
                extra_path = bundle_path(hessian_dir, extra) if extra is not None else None
            else:
                tmp = tempfile.mkdtemp(prefix="ditquant-h-")
                base_path = Path(tmp) / "bundle.safetensors" if identity else None
                extra_path = Path(tmp) / "extras.safetensors" if extra is not None else None

            try:
                base = None
                if base_path is not None and identity is not None:
                    if hessian_dir:
                        # Reuse what the directory holds: the exact bundle,
                        # or the cumulative one extended with the missing
                        # prompts (calibration.prepare_bundle).
                        base_path = prepare_bundle(
                            cfg, srcs[0], identity, hessian_dir, quiet=quiet,
                            dtype=hessian_dtype, groups=groups,
                        )
                    elif not base_path.is_file():
                        log(f"calibrating -> {base_path}", quiet)
                        calibrate(cfg, srcs[0], base_path, quiet=quiet, dtype=hessian_dtype,
                                  groups=groups, identity=identity)
                    base = load_bundle(base_path)
                    verify_bundle(base.meta, identity, quiet=quiet)
                overlay = None
                if extra_path is not None and extra is not None:
                    if hessian_dir:
                        extra_path = prepare_bundle(
                            cfg, srcs[0], extra, hessian_dir, quiet=quiet,
                            dtype=hessian_dtype, groups=groups, extra=True,
                        )
                    elif not extra_path.is_file():
                        log(f"calibrating extras -> {extra_path}", quiet)
                        calibrate_extras(cfg, srcs[0], extra_path, quiet=quiet,
                                         dtype=hessian_dtype, groups=groups, identity=extra)
                    overlay = load_bundle(extra_path)
                    verify_bundle(overlay.meta, extra, quiet=quiet)
                if calibrate_only:
                    log(format_peak(_peak_dict(est, tracker.vram(), tracker.ram())), quiet)
                    return 0
                if base is not None:
                    hess = Overlay(base, overlay)
                elif overlay is not None:
                    hess = overlay
                else:
                    raise ConfigError(
                        "a calibrated algorithm (gptq, ldlq, gptaq) is in use but no "
                        "Hessian was produced: check the calibration block"
                    )
                if base is not None:
                    nonlinear.update(base.meta.get("nonlinear") or [])
                if overlay is not None:
                    nonlinear.update(overlay.meta.get("nonlinear") or [])
                loaded = [
                    p.name
                    for p, bundle in ((base_path, base), (extra_path, overlay))
                    if p is not None and bundle is not None
                ]
                log(f"hessians: {len(hess)} layers from {' + '.join(loaded)}", quiet)
            finally:
                if tmp:
                    shutil.rmtree(tmp, ignore_errors=True)
    elif calibrate_only:
        raise ConfigError("--calibrate-only: no rule requests a calibrated algorithm")

    cal_peak = tracker.vram() if needs_hessian(cfg) else None
    tracker.reset()

    total = _count_weights(srcs, requantize)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"input: {len(srcs)} file(s), {total} weights, container={cfg.container}, device={device}", quiet)

    writer = Writer(cfg.container, cfg.replace_names)
    rows = []
    resolved: dict[str, dict] = {}
    done = 0
    kept: dict[str, int] = {}

    from .ptq.progress import Bar

    bar = Bar(total, desc="quantize")
    compute_dtype = str(cal.get("compute_dtype", "auto"))
    fp32_bf16_layers = 0
    with torch.inference_mode():
        for src in srcs:
            with Source(src) as s:
                for key in s.weights():
                    if not key.endswith(".weight"):
                        writer.add_plain(key, _downcast(s.get(key), cfg))
                        continue
                    done += 1
                    bar.step()
                    layer = key[: -len(".weight")]
                    qtype, ctx, named = plan.resolve(layer)
                    w = s.dequantize(layer) if layer in s.conf else s.get(key)
                    if layer in nonlinear:
                        # The loaded model runs this 2-D weight as something other
                        # than a linear: no GEMM, so no Hessian and no quantization.
                        kept["not-a-linear"] = kept.get("not-a-linear", 0) + 1
                        writer.add_plain(key, _downcast(w, cfg))
                        continue
                    why = None if qtype is None else _gate(qtype, ctx, layer, w, named)
                    if qtype is None or why:
                        if why:
                            kept[why.split("=")[0]] = kept.get(why.split("=")[0], 0) + 1
                        writer.add_plain(key, _downcast(w, cfg))
                        continue

                    if named:
                        _warn_named_denied(layer, tuple(w.shape), quiet)
                    if compute_dtype == "bf16" and w.dtype == torch.float32:
                        fp32_bf16_layers += 1
                    bar.set_desc(layer)
                    w = w.to(device, non_blocking=True)
                    # When metrics are enabled, load H once onto the device and
                    # reuse it for both `_quantize` and `measure` instead of
                    # unpacking the triangle from disk twice per layer.
                    H_gpu = None
                    if metrics_mode != "off" and hess:
                        if hasattr(hess, "get_on_device"):
                            H_gpu = hess.get_on_device(layer, device)
                        else:
                            H_raw = hess.get(layer)
                            if H_raw is not None:
                                H_gpu = H_raw.to(device, non_blocking=True)
                                del H_raw
                    qt = _quantize(
                        w, qtype, ctx, layer, hess, cfg, device, quiet, H_preloaded=H_gpu
                    )
                    writer.add_quantized(layer, qt, qtype)
                    resolved[layer] = {
                        "policy": qtype.name,
                        "scale": ctx.scale,
                        "algorithm": ctx.algorithm,
                    }
                    if metrics_mode != "off":
                        deq = qt.dequantize()
                        m = measure(w, deq, storage_bits(qt, w.numel()), H_gpu)
                        rows.append((layer, m))
                        if metrics_mode == "layer":
                            log(f"  {layer}: {m.row()}", quiet)
                        del deq
                    if not bar.enabled and done % PROGRESS_EVERY == 0:
                        progress(done, total, layer)
                    del w, qt, H_gpu
                    if device.type == "cuda" and done % 64 == 0:
                        torch.cuda.empty_cache()
    bar.close()

    if fp32_bf16_layers and not quiet:
        print(
            f"warning: {fp32_bf16_layers} FP32 layer(s) quantized with compute_dtype=bf16; "
            "precision loss may occur (use compute_dtype=auto or fp32 to preserve FP32)",
            file=sys.stderr,
            flush=True,
        )

    if kept:
        detail = ", ".join(f"{n} {c}" for n, c in sorted(kept.items()))
        log(f"  keep bf16: {detail}", quiet)

    quant_peak = tracker.vram()
    peak = _peak_dict(est, quant_peak, tracker.ram())
    phases = {}
    if cal_peak is not None:
        phases["calibration"] = {"vram_alloc": cal_peak[0], "vram_reserved": cal_peak[1]}
    if quant_peak[0] is not None:
        phases["quantize"] = {"vram_alloc": quant_peak[0], "vram_reserved": quant_peak[1]}
    if cal_peak is not None and cal_peak[0] is not None and quant_peak[0] is not None:
        # the CUDA peak counters were reset between the phases: take the max
        peak["vram_alloc"] = max(cal_peak[0], quant_peak[0])
        peak["vram_reserved"] = max(cal_peak[1], quant_peak[1])
    memory = _memory_block(est, peak, phases)
    return _finish(cfg, writer, rows, resolved, dst, dump, verify, metrics_mode, fail_under, quiet, started,
                   srcs[0], metrics_json, memory=memory)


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
