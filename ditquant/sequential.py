"""Block-by-block sequential quantization (calibrating each block on quantized prefixes)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

from . import paths
from .checkpoint import Writer
from .config import Config, ConfigError, calibration_settings
from .metrics import measure, storage_bits
from .policy import Plan
from .ptq.comfy_env import ComfyEnv, install_quantized_weight
from .selection import block_of
from .source import Source


def block_key(layer: str) -> str:
    """Sort key that keeps transformer blocks in numeric order, tail last."""
    return block_of(layer) or "~" + layer


def resolve_per_block(per_block: int | None, prompts: list) -> int:
    """Prompts per block for a sequential run; None means all prompts in the file."""
    return len(prompts) if per_block is None else max(1, int(per_block))


def stage_hessian(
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


def _load_stage_h(H, layer: str, device: torch.device) -> torch.Tensor | None:
    if not H or layer not in H:
        return None
    entry = H[layer]
    from .ptq.hessian import PackedTriangle
    from .ptq.kernels import triton_available, unpack_tril_1d_gpu

    if isinstance(entry, PackedTriangle):
        if triton_available(device):
            v = entry.data.to(device, non_blocking=True)
            return unpack_tril_1d_gpu(v, entry.scale)
        return entry.unpack().to(device, non_blocking=True)
    return entry.to(device, non_blocking=True)


def _quantize_stage(
    stage, s, H, extra, cfg, device, quiet, writer, resolved, rows, metrics_mode, model
):
    from .pipeline import _quantize, log
    from .ptq.hooks import resolve_modules

    modules = resolve_modules(model, {layer: shape for (layer, _, _, _, shape) in stage})
    compute_dtype = str(cfg.calibration.get("compute_dtype", "auto"))
    fp32_bf16_count = 0
    with torch.no_grad():
        for layer, key, qtype, ctx, _k in stage:
            if layer in s.conf:
                w = s.dequantize(layer).to(device, non_blocking=True)
            else:
                w = s.get_on_device(key, device)
            if compute_dtype == "bf16" and w.dtype == torch.float32:
                fp32_bf16_count += 1
            # `extra` mirrors `H`: one entry per layer, selected here.
            layer_extra = {"dXXT": extra["dXXT"][layer]} if extra is not None else None
            H_gpu = _load_stage_h(H, layer, device)
            qt = _quantize(
                w, qtype, ctx, layer, H, cfg, device, quiet, layer_extra, H_preloaded=H_gpu
            )
            writer.add_quantized(layer, qt, qtype)
            resolved[layer] = {
                "policy": qtype.name,
                "scale": ctx.scale,
                "algorithm": ctx.algorithm,
            }
            # Dequantize once: both metrics and the live model update read it.
            deq = qt.dequantize()
            if metrics_mode != "off":
                m = measure(w, deq, storage_bits(qt, w.numel()), H_gpu)
                rows.append((layer, m))
                if metrics_mode == "layer":
                    log(f"  {layer}: {m.row()}", quiet)
            # The next stage calibrates against this weight, so install it.
            install_quantized_weight(model, modules[layer], deq)
            del w, qt, deq, H_gpu
    return fp32_bf16_count


def _drop_nonlinear(groups, model, source, writer, cfg, quiet) -> dict[str, list]:
    """Move layers the model does not run as a linear back to plain precision."""
    from .pipeline import _downcast, log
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


def run_sequential(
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
    from .pipeline import (
        _downcast,
        _finish,
        _gate,
        _gate_meta,
        _memory_block,
        _peak_dict,
        _warn_named_denied,
        log,
        progress,
    )
    from .ptq import algo as algos
    from .ptq import inputs
    from .ptq.algo import gptaq as gptaq_mod
    from .ptq.hooks import HessianCollector, NativeCapture
    from .ptq.progress import Bars
    from .ptq.stages import StageProbe, load_arch, split_stages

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

    rows: list = []
    resolved: dict[str, dict] = {}
    groups: dict[str, list] = {}
    kept: dict[str, int] = {}

    with Writer(
        cfg.container,
        cfg.replace_names,
        stream_path=dst,
        expected_tensors=256,
    ) as writer:
        with Source(src) as s:
            for key in s.weights():
                if not key.endswith(".weight"):
                    writer.add_plain(key, _downcast(s.get(key), cfg))
                    continue
                layer = key[: -len(".weight")]
                qtype, ctx, named = plan.resolve(layer)
                if layer in s.conf:
                    w = s.dequantize(layer)
                    why = None if qtype is None else _gate(qtype, ctx, layer, w, named)
                    if qtype is None or why:
                        if why:
                            kept[why.split("=")[0]] = kept.get(why.split("=")[0], 0) + 1
                        writer.add_plain(key, _downcast(w, cfg))
                        del w
                        continue
                    shape = tuple(w.shape)
                    del w
                else:
                    shape = s.shape(key)
                    dt = s.dtype(key)
                    why = None if qtype is None else _gate_meta(qtype, ctx, layer, dt, shape, named)
                    if qtype is None or why:
                        if why:
                            kept[why.split("=")[0]] = kept.get(why.split("=")[0], 0) + 1
                        writer.add_plain(key, _downcast(s.get(key), cfg))
                        continue
                if named:
                    _warn_named_denied(layer, shape, quiet)
                groups.setdefault(block_key(layer), []).append(
                    (layer, key, qtype, ctx, shape)
                )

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

            # DynamicVRAM works safely for standard checkpoints (BF16/FP16/FP32) via
            # `install_quantized_weight`, which replaces `module.weight` instead of
            # writing into read-only safetensors mmaps and invalidates the VBAR cache.
            # `require_weight_update=True` automatically falls back to `dynamic=False`
            # if a future ComfyUI build alters its internal pin-gathering API.
            with ComfyEnv(
                comfyui,
                cal.get("folders"),
                dynamic=not bool(s.conf),
                require_weight_update=True,
            ) as env:
                compute_dtype = str(cal.get("compute_dtype", "auto"))
                model = env.load_diffusion_model(src, dtype=compute_dtype, quiet=quiet)
                groups = _drop_nonlinear(groups, model, s, writer, cfg, quiet)
                order = sorted(groups)
                clip = None
                if cal.get("clip"):
                    clip = env.load_clip(
                        cal["clip"]["path"], cal["clip"].get("type", "stable_diffusion")
                    )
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
                        collector = HessianCollector(
                            shapes, max_bytes=max_bytes, compute_dtype=compute_dtype
                        )
                        collector.attach(model)
                        sample_block(gi)
                        H = collector.finish_packed("fp32")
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

                    cap = NativeCapture(shapes, max_bytes=max_bytes)
                    probe = StageProbe(shapes)
                    cap.attach(model)
                    probe.attach(model)
                    try:
                        sample_block(gi)
                    finally:
                        cap.detach()
                        probe.detach()
                    native = cap.finish()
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
                        H, dXXT = stage_hessian(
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
                model = None
                env.unload()

        # Source(src) is closed before writer.save(dst) so in-place dst==src works on all OSes.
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
        return _finish(
            cfg,
            writer,
            rows,
            resolved,
            dst,
            dump,
            verify,
            metrics_mode,
            fail_under,
            quiet,
            started,
            src,
            metrics_json,
            cal_override={"per_block": per_block},
            memory=memory,
        )
