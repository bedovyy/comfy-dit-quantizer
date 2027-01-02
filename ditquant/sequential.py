"""Block-by-block sequential quantization (calibrating each block on quantized prefixes)."""
from __future__ import annotations

import os
import sys
import time

import torch

from . import paths
from .checkpoint import Writer
from .config import Config, ConfigError, calibration_settings
from .metrics import PendingMetrics, measure, measure_async, resolve_metrics, storage_bits
from .policy import Plan
from .ptq.comfy_env import ComfyEnv, install_quantized_weight
from .selection import block_of
from .source import Source


def block_key(layer: str) -> str:
    """Sort key that keeps transformer blocks in numeric order, tail last."""
    return block_of(layer) or "~" + layer


def _needs_topo_order(order: list[str]) -> bool:
    """Return True when groups span multiple block families or unindexed stem/tail layers."""
    if len(order) <= 1:
        return False
    families: set[str] = set()
    for gname in order:
        if gname.startswith("~"):
            return True
        prefix, sep, idx = gname.rpartition(".")
        if not sep or not idx.isdigit():
            return True
        families.add(prefix)
    return len(families) > 1


def _probe_group_order(
    order: list[str],
    groups: dict[str, list],
    model,
    positive,
    negative,
    latent: torch.Tensor,
    sampling: dict,
) -> list[str]:
    """Order block groups by first forward execution via one lightweight 1-step probe."""
    from .ptq import inputs
    from .ptq.hooks import ModuleIndex, disable_force_forward, enable_force_forward

    index = ModuleIndex(model)
    first_seen: dict[str, int] = {}
    counter = [0]
    handles = []
    forced = []
    try:
        for gname in order:
            for layer, _key, _qt, _ctx, shape in groups[gname]:
                try:
                    mod = index.resolve(layer, shape)
                except KeyError:
                    continue
                if enable_force_forward(mod):
                    forced.append(mod)

                def _make_hook(gn: str):
                    def _hook(_mod, _args):
                        if gn not in first_seen:
                            first_seen[gn] = counter[0]
                            counter[0] += 1

                    return _hook

                handles.append(mod.register_forward_pre_hook(_make_hook(gname)))
        if handles:
            inputs.sample(
                model,
                positive,
                negative,
                latent,
                1,
                seed=sampling["seed"],
                cfg=1.0,
                sampler=sampling["sampler"],
                scheduler=sampling["scheduler"],
                disable_pbar=True,
            )
    except Exception:
        return order
    finally:
        for h in handles:
            h.remove()
        for mod in forced:
            disable_force_forward(mod)

    if not first_seen:
        return order
    default_pos = {gname: i for i, gname in enumerate(order)}
    return sorted(order, key=lambda g: (first_seen.get(g, 1 << 30), default_pos[g]))


def resolve_per_block(per_block: int | None, prompts: list) -> int:
    """Prompts per block for a sequential run; None means all prompts in the file."""
    return len(prompts) if per_block is None else max(1, int(per_block))


def stage_hessian(
    stage,
    model,
    native,
    sample,
    max_bytes: int,
    device=None,
    compute_dtype: str = "auto",
    input_amax_out: dict[str, float] | None = None,
    awq_shapes: dict[str, tuple[int, ...]] | None = None,
    awq_cfg: dict | None = None,
    awq_out: dict | None = None,
    *,
    consume_native: bool = False,
    return_packed: bool = False,
):
    """GPTAQ's per-stage pair, measured in one pass on the quantized-side input.

    H = X_q^T X_q and dXXT = (X_ref - X_q)^T X_q, from the same pass and the
    same input X_q (paper Alg. 2, eqs. 9-11). Returns (H, dXXT) on the host;
    the delta is taken before finish() clears it.
    """
    from .ptq.hooks import AWQCollector, HessianCollector

    collector = HessianCollector(
        {layer: shape for (layer, _, _, _, shape) in stage},
        max_bytes=max_bytes,
        native=native,
        delta_only=False,
        device=device,
        compute_dtype=compute_dtype,
        consume_native=consume_native,
    )
    awq_col = None
    if awq_shapes:
        cfg_awq = awq_cfg or {}
        awq_col = AWQCollector(
            awq_shapes,
            tokens_per_step=int(cfg_awq.get("tokens_per_step", 32)),
            max_calls=int(cfg_awq.get("max_calls", 16)),
        )
    try:
        collector.attach(model)
        if awq_col is not None:
            awq_col.attach(model)
        sample()
    except BaseException:
        collector.detach(clear_ephemeral=True)
        if awq_col is not None:
            awq_col.detach(clear_rewind=True)
        raise
    dXXT = collector.take_delta() if native is not None else None
    H = (
        collector.finish_packed("fp32", allow_unseen=True)
        if return_packed
        else collector.finish(allow_unseen=True)
    )
    if awq_col is not None:
        stats = awq_col.finish(allow_unseen=True)
        if awq_out is not None:
            awq_out.update(stats)
    if input_amax_out is not None:
        input_amax_out.update(collector.input_amax)
    return H, dXXT


def stage_hessian_block_replay(
    stage,
    model,
    block_mod,
    block_cap,
    prior_modules: dict[str, object],
    orig_weights: dict[str, torch.Tensor],
    max_bytes: int,
    device=None,
    compute_dtype: str = "auto",
    input_amax_out: dict[str, float] | None = None,
    awq_shapes: dict[str, tuple[int, ...]] | None = None,
    awq_cfg: dict | None = None,
    awq_out: dict | None = None,
    *,
    fp_cap=None,
    on_call=None,
):
    """Measure `(H, dXXT)` for one GPTAQ stage via isolated single-block streaming dual-forward.

    Replays only `block_mod` over the block-entry calls recorded in `block_cap`
    (quantized stream) and optionally `fp_cap` (true full-precision stream from
    block-to-block dual-stream chaining). When `fp_cap` is distinct from
    `block_cap`, even Stage 0 (`orig_weights` empty) measures true upstream
    asymmetric error `dXXT = (X_fp - X_q)^T X_q`.
    """
    from contextlib import nullcontext

    from .ptq.hooks import (
        AWQCollector,
        HessianCollector,
        SingleCallInputCapture,
        override_linear_weights,
        resolve_modules,
    )

    stage_shapes = {layer: shape for (layer, _, _, _, shape) in stage}
    distinct_fp = (fp_cap is not None) and (fp_cap is not block_cap)
    has_delta = distinct_fp or bool(orig_weights)
    stage_modules = resolve_modules(model, stage_shapes) if has_delta else {}
    collector = HessianCollector(
        stage_shapes,
        max_bytes=max_bytes,
        streaming_native=has_delta,
        delta_only=False,
        device=device,
        compute_dtype=compute_dtype,
    )
    awq_col = None
    if awq_shapes:
        cfg_awq = awq_cfg or {}
        awq_col = AWQCollector(
            awq_shapes,
            tokens_per_step=int(cfg_awq.get("tokens_per_step", 32)),
            max_calls=int(cfg_awq.get("max_calls", 16)),
        )
    n_calls = len(block_cap.calls)
    try:
        collector.attach(model)
        if awq_col is not None:
            awq_col.attach(model)
        with torch.inference_mode():
            for idx in range(n_calls):
                call_q = block_cap.materialize_call(idx)
                if has_delta:
                    call_r = (
                        fp_cap.materialize_call(idx)
                        if distinct_fp
                        else block_cap.clone_call(call_q)
                    )
                    collector.paused = True
                    if awq_col is not None:
                        awq_col.paused = True
                    try:
                        ov_ctx = (
                            override_linear_weights(prior_modules, orig_weights)
                            if orig_weights
                            else nullcontext()
                        )
                        with ov_ctx, SingleCallInputCapture(stage_modules, stage_shapes) as ref_cap:
                            block_mod(*call_r[0], **call_r[1])
                    finally:
                        collector.paused = False
                        if awq_col is not None:
                            awq_col.paused = False
                    del call_r
                    collector.set_step_native(ref_cap.inputs)
                    try:
                        block_mod(*call_q[0], **call_q[1])
                    finally:
                        collector.clear_step_native()
                        ref_cap.clear()
                else:
                    block_mod(*call_q[0], **call_q[1])
                del call_q
                if on_call is not None:
                    on_call(idx + 1, n_calls)
    except BaseException:
        collector.clear_step_native()
        collector.detach(clear_ephemeral=True)
        if awq_col is not None:
            awq_col.detach(clear_rewind=True)
        raise
    dXXT = collector.take_delta() if has_delta else None
    H = collector.finish_packed("fp32", allow_unseen=True)
    if awq_col is not None:
        stats = awq_col.finish(allow_unseen=True)
        if awq_out is not None:
            awq_out.update(stats)
    if input_amax_out is not None:
        input_amax_out.update(collector.input_amax)
    return H, dXXT


def advance_block_calls(
    block_mod,
    block_cap,
    edge,
    *,
    prior_modules: dict[str, object] | None = None,
    orig_weights: dict[str, torch.Tensor] | None = None,
) -> None:
    """Propagate `block_cap.calls` in-place through `block_mod` along `edge`.

    Overwrites each call slot in-place so host RAM stays flat at 1x stream size
    (no 2x peak during transition), reusing all carried conditioning tensors by
    reference. Pass `orig_weights` to propagate the unquantized FP stream.
    """
    from contextlib import nullcontext

    from .ptq.hooks import override_linear_weights

    ov_ctx = (
        override_linear_weights(prior_modules, orig_weights)
        if (orig_weights and prior_modules)
        else nullcontext()
    )
    with torch.inference_mode(), ov_ctx:
        for idx in range(len(block_cap.calls)):
            call_c = block_cap.materialize_call(idx)
            out = block_mod(*call_c[0], **call_c[1])
            block_cap.calls[idx] = edge.apply(block_cap.calls[idx], out)
            del call_c, out


def _verify_block_replay(
    block_mod,
    block_cap,
    model,
    stage_shapes: dict[str, tuple[int, ...]],
) -> bool:
    """Self-test call 0 of isolated block replay before committing to it."""
    if not block_cap.replay_safe or not block_cap.calls:
        return False
    from .ptq.hooks import SingleCallInputCapture, resolve_modules

    try:
        mods = resolve_modules(model, stage_shapes)
        call0 = block_cap.materialize_call(0)
        with torch.inference_mode(), SingleCallInputCapture(mods, stage_shapes) as probe_cap:
            block_mod(*call0[0], **call0[1])
        ok = any(len(v) > 0 for v in probe_cap.inputs.values())
        probe_cap.clear()
        del call0
        return ok
    except Exception:
        return False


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


def _stage_canon_key(H, layer: str, extra: dict | None = None):
    if not H or layer not in H:
        return None
    entry = H[layer]
    from .ptq.hessian import PackedTriangle

    h_key = None
    if isinstance(entry, PackedTriangle):
        h_key = (
            entry.data.data_ptr(),
            entry.data.storage_offset(),
            None if entry.scale is None else entry.scale.data_ptr(),
        )
    elif torch.is_tensor(entry):
        h_key = (entry.data_ptr(), entry.storage_offset())
    if h_key is None:
        return None
    if extra is None:
        return h_key
    dmap = extra.get("dXXT")
    if dmap is None:
        return (h_key, None)
    d = dmap.get(layer) if isinstance(dmap, dict) else None
    if torch.is_tensor(d):
        return (h_key, (d.data_ptr(), d.storage_offset()))
    return (h_key, None)


def _quantize_stage(
    stage,
    s,
    H,
    extra,
    cfg,
    device,
    quiet,
    writer,
    resolved,
    rows,
    metrics_mode,
    model,
    input_amax: dict[str, float] | None = None,
    awq_stats: dict | None = None,
    capture_orig_out: dict[str, torch.Tensor] | None = None,
):
    from .layer_runner import _quantize, log
    from .ptq.hooks import _free_vram, resolve_modules

    cal = calibration_settings(cfg)
    awq_alpha_step = float(cal["awq"]["alpha_step"])
    modules = resolve_modules(model, {layer: shape for (layer, _, _, _, shape) in stage})
    compute_dtype = str(cal.get("compute_dtype", "auto"))
    fp32_bf16_count = 0

    # Group siblings sharing the same in-memory Hessian (and dXXT for GPTAQ)
    # storage so Cholesky factors and GPU-unpacked H are reused.
    ordered_stage = list(stage)
    canon_counts: dict = {}
    if H:
        by_canon: dict = {}
        item_canon: list = []
        for item in ordered_stage:
            ck = _stage_canon_key(H, item[0], extra)
            item_canon.append(ck)
            if ck is not None:
                by_canon.setdefault(ck, []).append(item)
        canon_counts = {c: len(v) for c, v in by_canon.items()}
        if any(n > 1 for n in canon_counts.values()):
            reordered = []
            seen_canons = set()
            for item, ck in zip(ordered_stage, item_canon):
                if ck is not None and canon_counts[ck] > 1:
                    if ck not in seen_canons:
                        reordered.extend(by_canon[ck])
                        seen_canons.add(ck)
                else:
                    reordered.append(item)
            ordered_stage = reordered

    free_vram = _free_vram() if (capture_orig_out is not None and device.type == "cuda") else None
    stage_weight_bytes = 0
    if free_vram is not None:
        from .quant_type.base import load_orig_dtype

        for _layer, _key, _qt, _ctx, _shape in ordered_stage:
            if _layer in s.conf:
                shp = _shape
                itemsize = load_orig_dtype(s.conf[_layer]).itemsize
            else:
                shp = s.shape(_key)
                itemsize = s.dtype(_key).itemsize
            numel = 1
            for d in shp:
                numel *= int(d)
            stage_weight_bytes += numel * itemsize
    keep_orig_on_gpu = (
        capture_orig_out is not None
        and device.type == "cuda"
        and free_vram is not None
        and free_vram > (2 << 30) + stage_weight_bytes
    )
    canon_seen: dict = {}
    state_cache: dict = {}
    h_cache_key = None
    h_cache_val = None
    pending_rows: list[tuple[str, PendingMetrics]] = []
    with torch.no_grad():
        for layer, key, qtype, ctx, _k in ordered_stage:
            if layer in s.conf:
                w = s.dequantize(layer).to(device, non_blocking=True)
            else:
                w = s.get_on_device(key, device)
            if H is not None and layer not in H:
                from .layer_runner import _downcast

                log(f"  keep {layer}: never executed during sequential calibration", quiet)
                writer.add_plain(key, _downcast(w.cpu(), cfg))
                del w
                continue
            if capture_orig_out is not None:
                # Snapshot original weight before quantizing for streaming GPTAQ ref replay.
                capture_orig_out[layer] = (
                    w.detach().clone() if keep_orig_on_gpu else w.detach().cpu().clone()
                )
            if compute_dtype == "bf16" and w.dtype == torch.float32:
                fp32_bf16_count += 1
            # `extra` mirrors `H`: one entry per layer, selected here.
            if extra is None:
                layer_extra = None
            elif extra.get("dXXT") is None:
                layer_extra = {"dXXT": None}
            else:
                layer_extra = {"dXXT": extra["dXXT"].get(layer)}
            ck = _stage_canon_key(H, layer, extra)
            has_more_sibs = False
            if ck is not None:
                canon_seen[ck] = canon_seen.get(ck, 0) + 1
                has_more_sibs = canon_seen[ck] < canon_counts.get(ck, 1)
            if ck is not None and ck == h_cache_key and h_cache_val is not None:
                H_gpu = h_cache_val
            else:
                h_cache_key = None
                h_cache_val = None
                H_gpu = _load_stage_h(H, layer, device)
                if ck is not None and has_more_sibs and H_gpu is not None:
                    h_cache_key = ck
                    h_cache_val = H_gpu
            in_scale_mult = qtype.input_scale_multiplier(ctx)
            pqs_bf16 = None
            layer_awq = (
                awq_stats.get(layer) if (qtype.uses_awq(ctx) and awq_stats) else None
            )
            if layer_awq is not None:
                from .ptq.awq import search_awq_pre_quant_scale

                cand_pqs, best_alpha = search_awq_pre_quant_scale(
                    w,
                    layer_awq,
                    qtype,
                    ctx,
                    alpha_step=awq_alpha_step,
                    input_scale_mult=in_scale_mult,
                )
                if best_alpha > 0.0:
                    pqs_bf16 = cand_pqs
            qt = _quantize(
                w,
                qtype,
                ctx,
                layer,
                H,
                cfg,
                device,
                quiet,
                layer_extra,
                H_preloaded=H_gpu,
                state_cache=state_cache,
                canon_key=ck,
                cache_state=has_more_sibs,
                pre_quant_scale=pqs_bf16,
            )
            extra_tensors: dict[str, torch.Tensor] = {}
            conf_extra: dict | None = None
            if pqs_bf16 is not None:
                extra_tensors["pre_quant_scale"] = pqs_bf16
            if in_scale_mult is not None:
                eff_amax: float | None = None
                if pqs_bf16 is not None and layer_awq is not None:
                    eff_amax = float(
                        (layer_awq.act_amax_ch * pqs_bf16.cpu().float()).amax().item()
                    )
                elif input_amax and layer in input_amax:
                    eff_amax = input_amax[layer]
                if eff_amax is not None:
                    in_s = qtype.make_input_scale(eff_amax * in_scale_mult, ctx)
                    if in_s is not None:
                        extra_tensors["input_scale"] = in_s
                        conf_extra = {
                            "ditquant": {"input_scale": round(float(in_scale_mult), 6)}
                        }
            writer.add_quantized(
                layer,
                qt,
                qtype,
                extra_tensors=extra_tensors or None,
                conf_extra=conf_extra,
            )
            resolved[layer] = {
                "policy": qtype.name,
                "scale": ctx.scale,
                "algorithm": ctx.algorithm,
            }
            # Dequantize once: both metrics and the live model update read it.
            # When AWQ pre_quant_scale is active, the effective linear weight seen
            # at inference is `W_q * pre_quant_scale[None, :]`.
            deq = qt.dequantize()
            if pqs_bf16 is not None:
                deq = (
                    deq.float()
                    * pqs_bf16.to(device=deq.device, dtype=torch.float32)[None, :]
                ).to(w.dtype)
            if metrics_mode == "summary":
                pending_rows.append(
                    (layer, measure_async(w, deq, storage_bits(qt, w.numel()), H_gpu))
                )
            elif metrics_mode == "layer":
                m = measure(w, deq, storage_bits(qt, w.numel()), H_gpu)
                rows.append((layer, m))
                log(f"  {layer}: {m.row()}", quiet)
            # The next stage calibrates against this weight, so install it.
            install_quantized_weight(model, modules[layer], deq)
            del w, qt, deq, H_gpu, pqs_bf16
            if not has_more_sibs and ck is not None:
                if h_cache_key == ck:
                    h_cache_key = None
                    h_cache_val = None
                if state_cache.get("key") is not None and state_cache["key"][0] == ck:
                    state_cache.clear()
        h_cache_key = None
        h_cache_val = None
        state_cache.clear()
    if pending_rows:
        rows.extend(resolve_metrics(pending_rows))
    return fp32_bf16_count


def _drop_nonlinear(groups, model, source, writer, cfg, quiet) -> dict[str, list]:
    """Move layers the model does not run as a linear back to plain precision."""
    from .layer_runner import _downcast, log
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
                w_plain = source.dequantize(layer) if layer in source.conf else source.get(key)
                writer.add_plain(key, _downcast(w_plain, cfg))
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
    save_metadata: bool = True,
    gpus: list[str] | None = None,
) -> int:
    """Quantize block by block, calibrating each on the blocks already quantized.

    Every group is measured on the model that already holds the earlier groups'
    quantized weights, so its Hessian sees the activations it will really get
    rather than the clean ones. Costs one sampling run per group.
    """
    from .layer_runner import (
        _downcast,
        _finish,
        _gate,
        _gate_meta,
        _memory_block,
        _peak_dict,
        _warn_named_denied,
        collect_source_metadata,
        log,
        progress,
    )
    from .ptq import algo as algos
    from .ptq import inputs
    from .ptq.algo import gptaq as gptaq_mod
    from .ptq.algo.base import reset_runtime_fallbacks, runtime_fallback_summary
    from .ptq.hooks import (
        AWQCollector,
        BlockChainProbe,
        BlockInputCapture,
        HessianCollector,
        InputAmaxCollector,
        NativeCapture,
        resolve_block_module,
        resolve_modules,
    )
    from .ptq.progress import Bars
    from .ptq.stages import (
        StageProbe,
        arch_dir,
        detect_model_arch,
        format_arch_path,
        load_arch,
        split_stages,
    )

    started = time.time()
    cal = calibration_settings(cfg)
    try:
        comfyui = paths.comfyui_root()
    except FileNotFoundError as exc:
        raise ConfigError(str(exc)) from exc
    prompts = inputs.calibration_prompts(cal)
    sampling = inputs.sampling(cal)
    max_bytes = int(float(cal.get("max_ram_gb", 8)) * 2**30)
    auto = per_block is None
    per_block = resolve_per_block(per_block, prompts)
    if auto:
        log(f"per_block: {per_block} (auto: all prompts in the file)", quiet)
    if gpus and torch.cuda.is_available():
        from .gpu_env import local_cuda_device_index

        try:
            gid = local_cuda_device_index(gpus[0], torch.cuda.device_count())
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        if gid is not None:
            torch.cuda.set_device(gid)
    device = torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
    gptaq_mod.reset_stats()
    reset_runtime_fallbacks(quiet=quiet)

    rows: list = []
    resolved: dict[str, dict] = {}
    groups: dict[str, list] = {}
    kept: dict[str, int] = {}
    dropped: list[str] = []

    from .safetensors_meta import read_safetensors_header_safe

    hdr = read_safetensors_header_safe(src)
    expected_tensors = max(256, len(hdr) * 4) if hdr else 256
    source_meta, extra_hdr_bytes = collect_source_metadata([src])
    with Writer(
        cfg.container,
        cfg.replace_names,
        stream_path=dst,
        expected_tensors=expected_tensors,
        extra_header_bytes=extra_hdr_bytes,
    ) as writer:
        with Source(src) as s:
            for key in s.weights():
                if plan.is_dropped(key):
                    if key.endswith(".weight"):
                        resolved[key[: -len(".weight")]] = {"policy": "drop"}
                    dropped.append(key)
                    continue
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
            if dropped:
                log(f"  dropped: {len(dropped)} tensor(s)", quiet)
            order = sorted(groups)
            total = sum(len(g) for g in groups.values())
            from .safetensors_meta import (
                bucket_counts,
                bucket_for_prompt,
                format_resolution_display,
                resolution_buckets,
            )

            buckets = resolution_buckets(
                sampling["resolution"],
                sampling.get("aspect_ratios"),
                multiple=sampling.get("resolution_multiple"),
            )
            res_disp = format_resolution_display(
                sampling["resolution"],
                sampling.get("aspect_ratios"),
                multiple=sampling.get("resolution_multiple"),
            )
            log(
                f"sequential: {total} layers in {len(order)} groups, "
                f"{per_block} prompt(s) x {sampling['steps']} step(s) at "
                f"{res_disp} each, cfg {sampling['cfg']}, "
                f"seed {sampling['seed']}, "
                f"{sampling['sampler']}/{sampling['scheduler']}",
                quiet,
            )
            if len(buckets) > 1 or (len(buckets) == 1 and buckets[0][0] != buckets[0][1]):
                b_sum = ", ".join(
                    f"{w}x{h} ({c})" for (w, h), c in bucket_counts(buckets, len(prompts))
                )
                log(f"  buckets ({len(buckets)}): {b_sum}", quiet)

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
                # Encode CLIP BEFORE loading the diffusion model so non-dynamic
                # setups never hold both a large text encoder and the DiT in
                # Host RAM at once.
                negative = None
                positives = None
                if cal.get("clip"):
                    clip = env.load_clip(
                        cal["clip"]["path"], cal["clip"].get("type", "stable_diffusion")
                    )
                    encoded_cache: dict[str, object] = {}

                    def _enc(text: str):
                        if text not in encoded_cache:
                            encoded_cache[text] = inputs.encode(clip, text)
                        return encoded_cache[text]

                    negative = _enc(sampling["negative"])
                    positives = [_enc(prompt) for prompt in prompts]
                    encoded_cache.clear()
                    env.unload_clip(clip)
                    clip = None

                compute_dtype = str(cal.get("compute_dtype", "auto"))
                model = env.load_diffusion_model(src, dtype=compute_dtype, quiet=quiet)
                groups = _drop_nonlinear(groups, model, s, writer, cfg, quiet)
                order = sorted(groups)
                arch: dict | None = None
                any_gptaq = any(
                    ctx.algorithm == "gptaq"
                    for g in groups.values()
                    for (_, _, _, ctx, _) in g
                )
                if any_gptaq:
                    raw_arch, canon_arch = detect_model_arch(model)
                    arch, arch_path = load_arch(canon_arch)
                    if arch_path is not None:
                        log(
                            f"  gptaq stages: {raw_arch} ({canon_arch}) -> "
                            f"{format_arch_path(arch_path)} (manual override)",
                            quiet,
                        )
                    elif raw_arch and canon_arch:
                        override_hint = format_arch_path(arch_dir() / f"{canon_arch}.yaml")
                        log(
                            f"  gptaq stages: {raw_arch} ({canon_arch}) -> auto "
                            f"(StageProbe; override: {override_hint})",
                            quiet,
                        )
                    else:
                        log("  gptaq stages: unknown model arch -> auto (StageProbe)", quiet)

                def _make_stage0_collectors(stage0: list):
                    s0_shapes = {layer: shape for (layer, _, _, _, shape) in stage0}
                    s0_awq_shapes = {
                        layer: shape
                        for (layer, _, qtype, ctx, shape) in stage0
                        if qtype.uses_awq(ctx)
                    }
                    h_col = HessianCollector(
                        s0_shapes, max_bytes=max_bytes, compute_dtype=compute_dtype
                    )
                    awq_col = (
                        AWQCollector(
                            s0_awq_shapes,
                            tokens_per_step=int(cal["awq"]["tokens_per_step"]),
                            max_calls=int(cal["awq"]["max_calls"]),
                        )
                        if s0_awq_shapes
                        else None
                    )
                    return h_col, awq_col

                if _needs_topo_order(order):
                    probe_latent = inputs.empty_latent(
                        model, bucket_for_prompt(buckets, 0), frames=sampling.get("frames")
                    )
                    probe_pos = positives[0] if positives is not None else None
                    topo_order = _probe_group_order(
                        order, groups, model, probe_pos, negative, probe_latent, sampling
                    )
                    if topo_order != order:
                        log(
                            f"  order: forward probe reordered {len(topo_order)} group(s) "
                            f"({order[0]} -> {topo_order[0]})",
                            quiet,
                        )
                        order = topo_order

                bars = Bars(len(order), sampling["steps"], desc="blocks")
                bars.reset_inner(per_block * sampling["steps"])

                def end_block() -> None:
                    bars.outer()
                    bars.reset_inner(per_block * sampling["steps"])

                full_pass_sec = 0.0
                full_pass_rf_prompts = 0.0

                def sample_block(gi: int) -> None:
                    nonlocal full_pass_sec, full_pass_rf_prompts
                    from .timing import resolution_factor

                    start = (gi * per_block) % len(prompts)
                    t_pass0 = time.time()
                    for n in range(per_block):
                        pidx = (start + n) % len(prompts)
                        wh = bucket_for_prompt(buckets, pidx)
                        latent = inputs.empty_latent(model, wh, frames=sampling.get("frames"))
                        positive = positives[pidx] if positives is not None else None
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
                        full_pass_rf_prompts += resolution_factor(
                            wh[0], wh[1], frames=sampling.get("frames")
                        )
                    full_pass_sec += time.time() - t_pass0

                disable_replay = os.environ.get("DITQUANT_DISABLE_BLOCK_REPLAY", "").lower() in (
                    "1",
                    "true",
                    "yes",
                )
                disable_chain = disable_replay or (
                    os.environ.get("DITQUANT_DISABLE_BLOCK_CHAIN", "").lower()
                    in ("1", "true", "yes")
                )
                group_block_infos = [
                    None
                    if disable_replay
                    else resolve_block_module(
                        model, {layer: shape for (layer, _, _, _, shape) in groups[gname]}
                    )
                    for gname in order
                ]

                def _make_chain_probe(start_gi: int):
                    if disable_chain:
                        return None
                    seq_blocks: list[tuple[int, object]] = []
                    for j in range(start_gi, len(order)):
                        bi = group_block_infos[j]
                        if bi is None:
                            break
                        seq_blocks.append((j, bi[1]))
                    return BlockChainProbe(seq_blocks) if len(seq_blocks) >= 2 else None

                def _clear_chain(ch) -> None:
                    if ch is None:
                        return
                    if ch.get("q_cap") is not None:
                        ch["q_cap"].clear()
                    if ch.get("fp_cap") is not None:
                        ch["fp_cap"].clear()

                def _tick_inner(done_i: int, total_i: int) -> None:
                    if total_i > 0:
                        bars._target(max(1, int(round(bars._inner_total * done_i / total_i))))

                chain: dict | None = None
                fp32_bf16_layers = 0
                for gi, name in enumerate(order):
                    bars.set_desc(name)
                    group = groups[name]
                    shapes = {layer: shape for (layer, _, _, _, shape) in group}
                    block_info = group_block_infos[gi]
                    needs_delta = any(
                        ctx.algorithm != "rtn" and "delta" in algos.get(ctx.algorithm).needs
                        for (_, _, _, ctx, _) in group
                    )
                    if chain is not None and (gi > chain["end_gi"] or block_info is None):
                        _clear_chain(chain)
                        chain = None

                    if not needs_delta:
                        if chain is not None and chain["dual"] and chain.get("fp_cap") is not None:
                            chain["fp_cap"].clear()
                            chain["fp_cap"] = None
                            chain["dual"] = False
                        awq_shapes = {
                            layer: shape
                            for (layer, _, qtype, ctx, shape) in group
                            if qtype.uses_awq(ctx)
                        }
                        needs_hess = any(
                            ctx.algorithm != "rtn" for (_, _, _, ctx, _) in group
                        )
                        needs_in = any(
                            qtype.input_scale_multiplier(ctx) is not None
                            for (_, _, qtype, ctx, _) in group
                        )
                        needs_any_cal = needs_hess or bool(awq_shapes) or needs_in
                        collector = (
                            HessianCollector(
                                shapes, max_bytes=max_bytes, compute_dtype=compute_dtype
                            )
                            if needs_hess
                            else None
                        )
                        awq_col = (
                            AWQCollector(
                                awq_shapes,
                                tokens_per_step=int(cal["awq"]["tokens_per_step"]),
                                max_calls=int(cal["awq"]["max_calls"]),
                            )
                            if awq_shapes
                            else None
                        )
                        in_col = (
                            InputAmaxCollector(shapes)
                            if (not needs_hess and needs_in and len(awq_shapes) < len(shapes))
                            else None
                        )
                        used_chain = False
                        if (
                            chain is not None
                            and block_info is not None
                            and _verify_block_replay(block_info[1], chain["q_cap"], model, shapes)
                        ):
                            used_chain = True
                            block_mod = block_info[1]
                            if needs_any_cal:
                                if collector is not None:
                                    collector.attach(model)
                                if awq_col is not None:
                                    awq_col.attach(model)
                                if in_col is not None:
                                    in_col.attach(model)
                                try:
                                    n_calls = len(chain["q_cap"].calls)
                                    with torch.inference_mode():
                                        for idx in range(n_calls):
                                            call_q = chain["q_cap"].materialize_call(idx)
                                            block_mod(*call_q[0], **call_q[1])
                                            del call_q
                                            _tick_inner(idx + 1, n_calls)
                                finally:
                                    if collector is not None:
                                        collector.detach()
                                    if awq_col is not None:
                                        awq_col.detach()
                                    if in_col is not None:
                                        in_col.detach()
                        else:
                            if chain is not None:
                                log(
                                    f"  fallback: {name}: single-stream block chain verification failed -> full-model capture",
                                    quiet,
                                )
                                _clear_chain(chain)
                                chain = None
                            q_cap = None
                            cprobe = None
                            if needs_any_cal and block_info is not None and not disable_chain:
                                cprobe = _make_chain_probe(gi)
                                if cprobe is not None:
                                    q_cap = BlockInputCapture(
                                        block_info[1],
                                        max_bytes=max_bytes,
                                        raise_on_overflow=False,
                                    )
                            if collector is not None:
                                collector.attach(model)
                            if awq_col is not None:
                                awq_col.attach(model)
                            if in_col is not None:
                                in_col.attach(model)
                            if q_cap is not None:
                                q_cap.attach()
                            if cprobe is not None:
                                cprobe.attach()
                            try:
                                if needs_any_cal:
                                    sample_block(gi)
                            finally:
                                if collector is not None:
                                    collector.detach()
                                if awq_col is not None:
                                    awq_col.detach()
                                if in_col is not None:
                                    in_col.detach()
                                if q_cap is not None:
                                    q_cap.detach()
                                if cprobe is not None:
                                    cprobe.detach()
                            if cprobe is not None and q_cap is not None:
                                end_gi, edges = cprobe.finish()
                                if (
                                    end_gi > gi
                                    and edges
                                    and q_cap.replay_safe
                                    and not q_cap.overflow
                                    and q_cap.calls
                                ):
                                    chain = {
                                        "start_gi": gi,
                                        "end_gi": end_gi,
                                        "edges": edges,
                                        "q_cap": q_cap,
                                        "fp_cap": None,
                                        "dual": False,
                                    }
                                    log(
                                        f"  chain: auto-detected {end_gi - gi + 1} sequential block(s) "
                                        f"[{gi + 1}..{end_gi + 1}] (single-stream)",
                                        quiet,
                                    )
                                else:
                                    if q_cap.overflow:
                                        log(
                                            f"  fallback: {name}: single-stream chain capture exceeded max_ram_gb "
                                            f"({max_bytes / 2**30:.1f} GiB) -> full-model per block",
                                            quiet,
                                        )
                                    elif end_gi > gi and edges and not q_cap.replay_safe:
                                        log(
                                            f"  fallback: {name}: single-stream chain inputs not replay-safe -> full-model per block",
                                            quiet,
                                        )
                                    q_cap.clear()
                        H = (
                            collector.finish_packed("fp32", allow_unseen=True)
                            if collector is not None
                            else None
                        )
                        stage_awq = (
                            awq_col.finish(allow_unseen=True) if awq_col is not None else None
                        )
                        stage_amax: dict[str, float] = {}
                        if collector is not None:
                            stage_amax.update(collector.input_amax)
                        if in_col is not None:
                            stage_amax.update(in_col.finish(allow_unseen=True))
                        if awq_col is not None:
                            for lname, val in awq_col.input_amax.items():
                                stage_amax.setdefault(lname, val)
                        fp32_bf16_layers += _quantize_stage(
                            group,
                            s,
                            H,
                            None,
                            cfg,
                            device,
                            quiet,
                            writer,
                            resolved,
                            rows,
                            metrics_mode,
                            model,
                            input_amax=stage_amax,
                            awq_stats=stage_awq,
                        )
                        del H, collector, awq_col, in_col, stage_awq
                        if chain is not None and block_info is not None:
                            if gi < chain["end_gi"]:
                                try:
                                    advance_block_calls(
                                        block_info[1],
                                        chain["q_cap"],
                                        chain["edges"][gi - chain["start_gi"]],
                                    )
                                except Exception as exc:
                                    log(
                                        f"  fallback: {name}: single-stream chain advance failed ({type(exc).__name__}) -> full-model next block",
                                        quiet,
                                    )
                                    _clear_chain(chain)
                                    chain = None
                            else:
                                _clear_chain(chain)
                                chain = None
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        mode_s = " (chain)" if used_chain else ""
                        log(
                            f"  [{gi + 1}/{len(order)}] {name}: {len(group)} layers{mode_s}, "
                            f"{time.time() - started:.0f}s elapsed",
                            quiet,
                        )
                        if not bars.enabled and not bars.json_progress:
                            progress(gi + 1, len(order), name)
                        end_block()
                        continue

                    if chain is not None and not chain["dual"]:
                        _clear_chain(chain)
                        chain = None

                    stages_yaml, yaml_src = split_stages(group, arch=arch)
                    has_yaml = yaml_src == "yaml"
                    used_replay = False
                    used_chain = False
                    stages_list: list[list] = []
                    stage_source = "list"
                    any_delta = False

                    if (
                        chain is not None
                        and chain["dual"]
                        and block_info is not None
                        and _verify_block_replay(
                            block_info[1],
                            chain["q_cap"],
                            model,
                            {layer: shape for (layer, _, _, _, shape) in (stages_yaml[0] if has_yaml else group)},
                        )
                    ):
                        # Dual-stream chained GPTAQ block (gi > start_gi):
                        # zero full-model passes, true upstream FP vs quantized drift on EVERY stage!
                        used_replay = True
                        used_chain = True
                        _block_path, block_mod = block_info
                        if has_yaml:
                            stages_list, stage_source = stages_yaml, yaml_src
                        else:
                            probe = StageProbe(shapes)
                            probe.attach(model)
                            try:
                                call0 = chain["q_cap"].materialize_call(0)
                                with torch.inference_mode():
                                    block_mod(*call0[0], **call0[1])
                                del call0
                            finally:
                                probe.detach()
                            exec_order, inputs_seen = probe.finish()
                            stages_list, stage_source = split_stages(
                                group, arch=arch, order=exec_order, inputs=inputs_seen
                            )
                        block_modules = resolve_modules(model, shapes)
                        orig_weights: dict[str, torch.Tensor] = {}
                        need_advance = gi < chain["end_gi"]
                        n_stages = max(1, len(stages_list))
                        for si, stage in enumerate(stages_list):
                            stage_amax = {}
                            stage_awq = {}
                            stage_awq_shapes = {
                                layer: shape
                                for (layer, _, qtype, ctx, shape) in stage
                                if qtype.uses_awq(ctx)
                            }
                            H, dXXT = stage_hessian_block_replay(
                                stage,
                                model,
                                block_mod,
                                chain["q_cap"],
                                block_modules,
                                orig_weights if si > 0 else {},
                                max_bytes,
                                compute_dtype=compute_dtype,
                                input_amax_out=stage_amax,
                                awq_shapes=stage_awq_shapes or None,
                                awq_cfg=cal["awq"],
                                awq_out=stage_awq,
                                fp_cap=chain["fp_cap"],
                                on_call=lambda ci, cn, _si=si, _ns=n_stages: _tick_inner(
                                    _si * cn + ci, _ns * cn
                                ),
                            )
                            if dXXT and not any_delta and any(
                                bool(v.abs().any()) for v in dXXT.values()
                            ):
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
                                input_amax=stage_amax,
                                awq_stats=stage_awq or None,
                                capture_orig_out=(
                                    orig_weights
                                    if (need_advance or si < len(stages_list) - 1)
                                    else None
                                ),
                            )
                            del H, dXXT, stage_awq
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
                        if need_advance:
                            edge = chain["edges"][gi - chain["start_gi"]]
                            try:
                                advance_block_calls(
                                    block_mod,
                                    chain["fp_cap"],
                                    edge,
                                    prior_modules=block_modules,
                                    orig_weights=orig_weights,
                                )
                                orig_weights.clear()
                                advance_block_calls(block_mod, chain["q_cap"], edge)
                            except Exception as exc:
                                log(
                                    f"  fallback: {name}: dual-stream chain advance failed ({type(exc).__name__}) -> full-model next block",
                                    quiet,
                                )
                                orig_weights.clear()
                                _clear_chain(chain)
                                chain = None
                        else:
                            orig_weights.clear()
                            _clear_chain(chain)
                            chain = None
                        del orig_weights
                    elif block_info is not None:
                        if chain is not None:
                            log(
                                f"  fallback: {name}: dual-stream block chain verification failed -> full-model capture",
                                quiet,
                            )
                            _clear_chain(chain)
                            chain = None
                        _block_path, block_mod = block_info
                        block_cap = BlockInputCapture(
                            block_mod, max_bytes=max_bytes, raise_on_overflow=False
                        )
                        cprobe = _make_chain_probe(gi)
                        probe = None if has_yaml else StageProbe(shapes)
                        stage0_col, stage0_awq_col = (
                            _make_stage0_collectors(stages_yaml[0]) if has_yaml else (None, None)
                        )
                        try:
                            if stage0_col is not None:
                                stage0_col.attach(model)
                            if stage0_awq_col is not None:
                                stage0_awq_col.attach(model)
                            block_cap.attach()
                            if cprobe is not None:
                                cprobe.attach()
                            if probe is not None:
                                probe.attach(model)
                            sample_block(gi)
                        finally:
                            block_cap.detach()
                            if cprobe is not None:
                                cprobe.detach()
                            if probe is not None:
                                probe.detach()
                            if stage0_col is not None:
                                stage0_col.detach()
                            if stage0_awq_col is not None:
                                stage0_awq_col.detach()
                        end_gi, edges = cprobe.finish() if cprobe is not None else (gi, [])
                        if has_yaml:
                            stages_list, stage_source = stages_yaml, yaml_src
                        else:
                            exec_order, inputs_seen = probe.finish()
                            stages_list, stage_source = split_stages(
                                group, arch=arch, order=exec_order, inputs=inputs_seen
                            )
                        can_start_chain = (
                            not disable_chain
                            and end_gi > gi
                            and bool(edges)
                            and block_cap.replay_safe
                            and not block_cap.overflow
                            and bool(block_cap.calls)
                            and (block_cap.bytes * 2 <= max_bytes)
                        )
                        need_replay_passes = can_start_chain or (len(stages_list) >= 2) or (not has_yaml)
                        replay_ok = (not need_replay_passes) or (
                            not block_cap.overflow
                            and _verify_block_replay(
                                block_mod,
                                block_cap,
                                model,
                                {layer: shape for (layer, _, _, _, shape) in stages_list[0]},
                            )
                        )
                        if replay_ok:
                            used_replay = True
                            if len(stages_list) < 2 and not can_start_chain:
                                log(
                                    f"  WARNING: {name}: gptaq sees one stage for {len(group)} layers "
                                    f"({stage_source}); the delta is zero and gptaq equals gptq here",
                                    quiet,
                                )
                            block_modules = resolve_modules(model, shapes)
                            orig_weights = {}
                            fp_cap = block_cap.clone_snapshot() if can_start_chain else None
                            for si, stage in enumerate(stages_list):
                                stage_amax = {}
                                stage_awq = {}
                                stage_awq_shapes = {
                                    layer: shape
                                    for (layer, _, qtype, ctx, shape) in stage
                                    if qtype.uses_awq(ctx)
                                }
                                if si == 0 and stage0_col is not None:
                                    H = stage0_col.finish_packed("fp32", allow_unseen=True)
                                    stage_amax.update(stage0_col.input_amax)
                                    if stage0_awq_col is not None:
                                        stage_awq.update(stage0_awq_col.finish(allow_unseen=True))
                                    dXXT = None
                                    stage0_col = None
                                    stage0_awq_col = None
                                else:
                                    H, dXXT = stage_hessian_block_replay(
                                        stage,
                                        model,
                                        block_mod,
                                        block_cap,
                                        block_modules,
                                        orig_weights if si > 0 else {},
                                        max_bytes,
                                        compute_dtype=compute_dtype,
                                        input_amax_out=stage_amax,
                                        awq_shapes=stage_awq_shapes or None,
                                        awq_cfg=cal["awq"],
                                        awq_out=stage_awq,
                                    )
                                if dXXT and not any_delta and any(
                                    bool(v.abs().any()) for v in dXXT.values()
                                ):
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
                                    input_amax=stage_amax,
                                    awq_stats=stage_awq or None,
                                    capture_orig_out=(
                                        orig_weights
                                        if (can_start_chain or si < len(stages_list) - 1)
                                        else None
                                    ),
                                )
                                del H, dXXT, stage_awq
                                if device.type == "cuda":
                                    torch.cuda.empty_cache()
                            if can_start_chain and fp_cap is not None:
                                try:
                                    advance_block_calls(
                                        block_mod,
                                        fp_cap,
                                        edges[0],
                                        prior_modules=block_modules,
                                        orig_weights=orig_weights,
                                    )
                                    orig_weights.clear()
                                    advance_block_calls(block_mod, block_cap, edges[0])
                                    chain = {
                                        "start_gi": gi,
                                        "end_gi": end_gi,
                                        "edges": edges,
                                        "q_cap": block_cap,
                                        "fp_cap": fp_cap,
                                        "dual": True,
                                    }
                                    log(
                                        f"  chain: auto-detected {end_gi - gi + 1} sequential block(s) "
                                        f"[{gi + 1}..{end_gi + 1}] (dual-stream FP+Q)",
                                        quiet,
                                    )
                                except Exception as exc:
                                    log(
                                        f"  fallback: {name}: dual-stream chain init failed ({type(exc).__name__}) -> single-block replay",
                                        quiet,
                                    )
                                    orig_weights.clear()
                                    fp_cap.clear()
                                    block_cap.clear()
                                    chain = None
                            else:
                                if (
                                    not disable_chain
                                    and end_gi > gi
                                    and edges
                                    and block_cap.replay_safe
                                    and not block_cap.overflow
                                    and bool(block_cap.calls)
                                    and block_cap.bytes * 2 > max_bytes
                                ):
                                    log(
                                        f"  fallback: {name}: dual-stream chain needs {block_cap.bytes * 2 / 2**30:.1f} GiB "
                                        f"(> max_ram_gb {max_bytes / 2**30:.1f} GiB) -> single-block replay",
                                        quiet,
                                    )
                                orig_weights.clear()
                                block_cap.clear()
                                if fp_cap is not None:
                                    fp_cap.clear()
                            del orig_weights
                        else:
                            cap_overflow = block_cap.overflow
                            block_cap.clear()
                            del block_cap, stage0_col, stage0_awq_col
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
                            reason = (
                                f"block capture exceeded max_ram_gb ({max_bytes / 2**30:.1f} GiB)"
                                if cap_overflow
                                else "block-replay unsupported"
                            )
                            log(
                                f"  fallback: {name}: {reason} -> full-model GPTAQ passes",
                                quiet,
                            )

                    if not used_replay:
                        # Stage-1 optimized fallback: merge stage 0 into Pass 0 when YAML
                        # stages are known, skip stage 0 native RAM, and free native per stage.
                        native_shapes = (
                            {
                                layer: shape
                                for stg in stages_yaml[1:]
                                for (layer, _, _, _, shape) in stg
                            }
                            if has_yaml
                            else shapes
                        )
                        cap = NativeCapture(native_shapes, max_bytes=max_bytes) if native_shapes else None
                        probe = None if has_yaml else StageProbe(shapes)
                        stage0_col, stage0_awq_col = (
                            _make_stage0_collectors(stages_yaml[0]) if has_yaml else (None, None)
                        )
                        try:
                            if stage0_col is not None:
                                stage0_col.attach(model)
                            if stage0_awq_col is not None:
                                stage0_awq_col.attach(model)
                            if cap is not None:
                                cap.attach(model)
                            if probe is not None:
                                probe.attach(model)
                            sample_block(gi)
                        finally:
                            if cap is not None:
                                cap.detach()
                            if probe is not None:
                                probe.detach()
                            if stage0_col is not None:
                                stage0_col.detach()
                            if stage0_awq_col is not None:
                                stage0_awq_col.detach()
                        native = cap.finish() if cap is not None else {}
                        if has_yaml:
                            stages_list, stage_source = stages_yaml, yaml_src
                        else:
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
                        for si, stage in enumerate(stages_list):
                            stage_amax = {}
                            stage_awq = {}
                            stage_awq_shapes = {
                                layer: shape
                                for (layer, _, qtype, ctx, shape) in stage
                                if qtype.uses_awq(ctx)
                            }
                            if si == 0 and stage0_col is not None:
                                H = stage0_col.finish_packed("fp32", allow_unseen=True)
                                stage_amax.update(stage0_col.input_amax)
                                if stage0_awq_col is not None:
                                    stage_awq.update(stage0_awq_col.finish(allow_unseen=True))
                                dXXT = None
                                stage0_col = None
                                stage0_awq_col = None
                            else:
                                if si == 0:
                                    for (layer, _, _, _, _) in stage:
                                        native.pop(layer, None)
                                H, dXXT = stage_hessian(
                                    stage,
                                    model,
                                    None if si == 0 else native,
                                    lambda _gi=gi: sample_block(_gi),
                                    max_bytes,
                                    compute_dtype=compute_dtype,
                                    input_amax_out=stage_amax,
                                    awq_shapes=stage_awq_shapes or None,
                                    awq_cfg=cal["awq"],
                                    awq_out=stage_awq,
                                    consume_native=(si > 0),
                                    return_packed=True,
                                )
                                for (layer, _, _, _, _) in stage:
                                    native.pop(layer, None)
                            if dXXT and not any_delta and any(
                                bool(v.abs().any()) for v in dXXT.values()
                            ):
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
                                input_amax=stage_amax,
                                awq_stats=stage_awq or None,
                            )
                            del H, dXXT, stage_awq
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
                        native = None
                        del native

                    if len(stages_list) > 1 and not any_delta:
                        log(
                            f"  WARNING: {name}: gptaq delta is zero at every stage "
                            f"({stage_source}); the correction does nothing for this block",
                            quiet,
                        )
                    mode_tag = (
                        "dual-chain"
                        if used_chain
                        else ("block-replay" if used_replay else "full-model")
                    )
                    log(
                        f"  [{gi + 1}/{len(order)}] {name}: {len(group)} layers in "
                        f"{len(stages_list)} stage(s) via {stage_source} ({mode_tag}), "
                        f"{time.time() - started:.0f}s elapsed",
                        quiet,
                    )
                    if not bars.enabled and not bars.json_progress:
                        progress(gi + 1, len(order), name)
                    end_block()
                _clear_chain(chain)
                bars.close()
                model = None
                env.unload()
                if full_pass_sec >= 5.0 and full_pass_rf_prompts > 0 and estimate is not None:
                    try:
                        from . import provenance
                        from .memory import probe_hardware
                        from .timing import record_forward_step

                        steps_v = max(1, int(cal.get("steps", 8)))
                        cfg_m = 2.0 if float(cal.get("cfg", 5.0)) > 1.0 else 1.0
                        hw_now = probe_hardware()
                        off = bool(
                            hw_now.vram_total
                            and estimate.model_bytes
                            and estimate.model_bytes * 1.08 > hw_now.vram_total * 0.90
                        )
                        # Record only the measured full-model sampling passes
                        # (excluding CLIP encode, block-chain PCIe copies, and
                        # multi-stage GPTAQ replays) so global `phase="calib"`
                        # timing history stays uncontaminated.
                        record_forward_step(
                            model_bytes=estimate.model_bytes,
                            resolution=1024,
                            sec_per_step=full_pass_sec / (full_pass_rf_prompts * steps_v * cfg_m),
                            source_sha=provenance.file_sha16(src),
                            offload=off,
                            phase="calib",
                        )
                    except Exception:
                        pass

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
        fb_line = runtime_fallback_summary()
        if fb_line:
            log(fb_line, quiet)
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
            source_metadata=source_meta,
            save_metadata=save_metadata,
        )
