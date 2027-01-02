"""Shared single-layer quantization, gating, and checkpoint finish helpers.

Lives below both `ditquant.pipeline` (global / RTN orchestration) and
`ditquant.sequential` (block-by-block / GPTAQ orchestration) so neither
orchestrator imports from the other in a cycle.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from . import provenance
from .config import (
    Config,
    ConfigError,
    calibration_settings,
    normalize_actorder,
    normalize_refit_channel,
)
from .memory import format_peak
from .metrics import summary
from .quant_type import QuantContext, QuantType
from .selection import quantizable, rejected

QUANT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
PROGRESS_EVERY = 10


def log(msg: str, quiet: bool = False) -> None:
    if not quiet:
        from .ptq.progress import write

        write(msg)


def log_config_fallbacks(cfg: Config, quiet: bool = False) -> list[dict[str, Any]]:
    """Log predictable config/option overlap fallbacks upfront before work starts."""
    from .catalog import analyze_config_fallbacks

    advisories = analyze_config_fallbacks(cfg.as_dict(), calibration_settings(cfg))
    for adv in advisories:
        log(f"fallback: {adv['message']}", quiet)
    return advisories


def progress(done: int, total: int, layer: str) -> None:
    print(f"PROGRESS {json.dumps({'i': done, 'n': total, 'layer': layer})}", flush=True)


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
    cal = calibration_settings(cfg)
    block = int(cal.get("block", 128))
    limit = qtype.block_limit(ctx)
    if limit and not bool(cal.get("carry", True)):
        block = min(block, limit)
    return block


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
    state_cache: dict | None = None,
    canon_key: Any = None,
    cache_state: bool = False,
    pre_quant_scale: torch.Tensor | None = None,
    orig_dtype: torch.dtype | None = None,
):
    cal = calibration_settings(cfg)
    compute_dtype = str(cal.get("compute_dtype", "auto"))
    with torch.no_grad():
        eff_orig_dtype = w.dtype if orig_dtype is None else orig_dtype
        if compute_dtype == "bf16" and eff_orig_dtype == torch.float32:
            w = w.to(torch.bfloat16)
            eff_orig_dtype = torch.bfloat16
        orig_dtype = eff_orig_dtype
        pqs_f = (
            pre_quant_scale.to(device=w.device, dtype=torch.float32).clamp(min=1e-6)
            if pre_quant_scale is not None
            else None
        )
        w_in = w.float() / pqs_f[None, :] if pqs_f is not None else w
        if ctx.algorithm == "rtn":
            if not bool(cal.get("rtn_frozen", False)):
                return qtype.quantize(w_in, ctx, orig_dtype=orig_dtype)
            # Round on the same grid the algorithms would use, with no ALS refit, so
            # an rtn-vs-gptq comparison isolates the feedback and nothing else.
            if qtype.freeze_needs_unrotated:
                grid = qtype.freeze(w_in, ctx)
                wr = qtype.rotate_weight(w_in, ctx)
            else:
                wr = qtype.rotate_weight(w_in, ctx)
                grid = qtype.freeze(wr, ctx, rotated=True)
            return qtype.quantize(wr, ctx, scale=grid, prepared=True, orig_dtype=orig_dtype)
        from .ptq import algo
        from .ptq.algo.base import use_fp64_factor
        from .ptq.kernels.nvfp4_sweep import extract_diag_blocks

        w_work = qtype.rotate_weight(w_in, ctx)
        # Keep the working weight in FP32 through the algorithm loop and into
        # `qtype.quantize(..., prepared=True)` so BF16 round-trip rounding never
        # flips quantized codes after error feedback.
        if w_work.dtype != torch.float32:
            w_work = w_work.float()

        block = algorithm_block(cfg, qtype, ctx)
        ao_mode = normalize_actorder(cal.get("actorder", False))
        ao_group = qtype.actorder_group_size(ctx) if ao_mode == "group" else None
        algorithm = algo.get(
            ctx.algorithm,
            damp=float(cal.get("damp", 0.01)),
            block=block,
            carry=bool(cal.get("carry", True)),
            actorder=ao_mode,
            actorder_group=ao_group,
            alpha=float(cal.get("alpha", 0.25)),
            trust=bool(cal.get("trust", True)),
            compute_dtype=compute_dtype,
            weight_dtype=orig_dtype,
        )
        algorithm.layer = layer

        refit_mode = normalize_refit_channel(cal.get("refit_channel", False))
        refit = refit_mode is not None
        shrink_spec = cal.get("hessian_shrinkage", 0.0)
        shrink_active = shrink_spec == "auto" or (
            isinstance(shrink_spec, (int, float)) and float(shrink_spec) > 0.0
        )
        shrink_n_prompts: int | None = None
        if shrink_spec == "auto":
            raw_np = (getattr(hess, "meta", None) or {}).get("n_prompts")
            if raw_np is None and cal.get("mode") == "sequential":
                raw_np = cal.get("per_block")
            if raw_np is None:
                raw_np = cal.get("max_prompts")
            shrink_n_prompts = max(1, int(raw_np)) if raw_np else 8
        needs_h_freeze = qtype.freeze_needs_hessian(ctx)
        # Compact Hessian summaries for `freeze(..., H=...)` keep peak VRAM flat:
        # - NVFP4 needs `[K/16, 16, 16]` (~0.5 MiB) for Local-Hessian sweep (or 1-D `d_eff` on `diag`).
        # - Other formats with `scale: mse` under LDLQ/GPTQ use exact 1-D compensated
        #   diagonal weights `D_jj` (`[K]`, ~32 KiB) derived directly from `state`
        #   (except ConvRot-rotated `DiagHessian`, which uses `H_rot.diagonal()` to avoid
        #   Schur-complement `D_jj` collapse over-clipping low-rank rotated blocks).
        cache_diag16_only = needs_h_freeze and qtype.name == "nvfp4"
        use_state_diag_mse = (
            needs_h_freeze
            and ctx.scale == "mse"
            and qtype.name != "nvfp4"
            and ctx.algorithm in ("ldlq", "gptq", "gptaq")
        )
        freeze_h_sig = (
            "diag16"
            if cache_diag16_only
            else ("state_diag" if use_state_diag_mse else ("diag" if needs_h_freeze else "none"))
        )
        dxxt_raw = extra.get("dXXT") if extra else None
        dxxt_key = (
            (dxxt_raw.data_ptr(), dxxt_raw.storage_offset())
            if torch.is_tensor(dxxt_raw)
            else None
        )
        can_cache = (
            state_cache is not None
            and pqs_f is None
            and ctx.algorithm in ("ldlq", "gptq", "gptaq")
            and canon_key is not None
            and (ctx.algorithm == "gptaq" or extra is None)
        )
        cache_key = None
        if can_cache:
            rot_bs = qtype.rotation_block_size(ctx)
            rot_sig = rot_bs if rot_bs is not None else (qtype.name, tuple(sorted(ctx.options.items())))
            cache_key = (
                canon_key,
                dxxt_key,
                ctx.algorithm,
                float(getattr(algorithm, "damp", 0.01)),
                (shrink_spec, shrink_n_prompts),
                (getattr(algorithm, "actorder", False), getattr(algorithm, "actorder_group", None)),
                use_fp64_factor(orig_dtype, compute_dtype),
                rot_sig,
                freeze_h_sig,
            )

        def _state_diag_weights(algo_name: str, st, target_device) -> torch.Tensor | None:
            if algo_name == "ldlq":
                lu, perm = st
                diag = getattr(lu, "_ldlq_diag", None)
                if diag is None:
                    return None
                d = diag.to(device=target_device, dtype=torch.float32).pow(2).clamp_min(1e-12)
            elif algo_name in ("gptq", "gptaq"):
                u, perm = st[0], st[1]
                d = u.diagonal().to(device=target_device, dtype=torch.float32).clamp_min(1e-8).pow(-2)
            else:
                return None
            if perm is not None:
                inv_d = torch.empty_like(d)
                inv_d[perm.to(target_device)] = d
                return inv_d
            return d

        from .ptq.algo.base import DiagFactor
        from .ptq.block_diag import DiagHessian

        H = None
        H_for_freeze = None
        prepare_first = use_state_diag_mse
        cache_hit = (
            cache_key is not None
            and state_cache.get("key") == cache_key
            and (not refit or state_cache.get("H_rot") is not None)
        )
        if cache_hit:
            state = state_cache["state"]
            if refit:
                H = state_cache["H_rot"]
            if cache_diag16_only and isinstance(state[0], DiagFactor):
                H_for_freeze = state[0].d_eff.to(w_work.device)
            elif state_cache.get("use_state_diag"):
                H_for_freeze = _state_diag_weights(ctx.algorithm, state, w_work.device)
            else:
                H_for_freeze = state_cache.get("H_freeze")
            freeze_kw = {"H": H_for_freeze} if H_for_freeze is not None else {}
            if qtype.freeze_needs_unrotated:
                grid = qtype.freeze(w_in, ctx, **freeze_kw)
            else:
                grid = qtype.freeze(w_work, ctx, rotated=True, **freeze_kw)
            if ctx.algorithm == "gptaq" and extra and extra.get("dXXT") is not None:
                # Refresh per-layer grid_step while reusing shared (U, perm, H, dXXT, use_double).
                state = (*state[:5], qtype.grid_step(grid))
        else:
            if state_cache is not None:
                state_cache.clear()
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
            from_diag_hessian = isinstance(H, DiagHessian)
            if extra and extra.get("dXXT") is not None:
                # The cross product follows the weight to the device, and later through
                # the rotation; a format without a rotation still needs the first step.
                extra = {**extra, "dXXT": extra["dXXT"].to(w_work.device, non_blocking=True).float()}
            if pqs_f is not None:
                # AWQ-Lite activation scaling X' = X diag(pqs):
                # H' = diag(pqs) H diag(pqs), dXXT' = diag(pqs) dXXT diag(pqs).
                # Creates fresh tensors so any cached unscaled H stays intact.
                # Correlation shrinkage commutes with positive diagonal scaling `pqs`.
                if hasattr(H, "scale_channels"):
                    H = H.scale_channels(pqs_f)
                else:
                    H = H.float() * pqs_f[:, None] * pqs_f[None, :]
                if extra and extra.get("dXXT") is not None:
                    extra = {
                        **extra,
                        "dXXT": extra["dXXT"].float() * pqs_f[:, None] * pqs_f[None, :],
                    }
            # Dual-scope shrinkage for NVFP4 (NVIDIA ModelOpt Local-Hessian principle):
            # extract the low-dimensional 16x16 local block Hessians BEFORE shrinking
            # the wider B=256 / KxK matrix used for LDLQ/GPTQ error-feedback factorization.
            if cache_diag16_only and not from_diag_hessian:
                H_for_freeze = extract_diag_blocks(H, 16)
            if shrink_active:
                from .ptq.block_diag import shrink_hessian

                H = shrink_hessian(H, shrink_spec, n_prompts=shrink_n_prompts)
            if qtype.rotation_block_size(ctx) is not None or qtype.rotation(w_work.shape[1], ctx) is not None:
                H = qtype.rotate_matrix(H, ctx)
                if extra and extra.get("dXXT") is not None:
                    # The activations went through the same rotation, so does the pair.
                    extra = {**extra, "dXXT": qtype.rotate_matrix(extra["dXXT"], ctx)}
            if ctx.algorithm == "gptaq" and hasattr(H, "to_dense"):
                H = H.to_dense()

            is_unrotated_diag = isinstance(H, DiagHessian)
            is_rotated_diag = from_diag_hessian and not is_unrotated_diag
            eff_use_state_diag = use_state_diag_mse and not is_rotated_diag
            # For unrotated DiagHessian + NVFP4, prepare first (1 us, zero Cholesky)
            # and pass 1-D damped `d_eff` straight into a single 1-D sweep in `freeze()`.
            prepare_first = eff_use_state_diag or (cache_diag16_only and is_unrotated_diag)

            if prepare_first:
                state = algorithm.prepare(w_work, H, extra)
                if cache_diag16_only and isinstance(state[0], DiagFactor):
                    H_for_freeze = state[0].d_eff.to(w_work.device)
                elif eff_use_state_diag:
                    H_for_freeze = _state_diag_weights(ctx.algorithm, state, w_work.device)
                freeze_kw = {"H": H_for_freeze} if H_for_freeze is not None else {}
                if qtype.freeze_needs_unrotated:
                    grid = qtype.freeze(w_in, ctx, **freeze_kw)
                else:
                    grid = qtype.freeze(w_work, ctx, rotated=True, **freeze_kw)
                if ctx.algorithm == "gptaq" and extra and extra.get("dXXT") is not None:
                    state = (*state[:5], qtype.grid_step(grid))
                if cache_key is not None and cache_state:
                    state_cache["key"] = cache_key
                    state_cache["state"] = state
                    state_cache["use_state_diag"] = bool(eff_use_state_diag)
                    if refit:
                        state_cache["H_rot"] = H
            else:
                if H_for_freeze is None and needs_h_freeze:
                    H_for_freeze = H.diagonal().clamp_min(1e-12)
                freeze_kw = {"H": H_for_freeze} if H_for_freeze is not None else {}
                if qtype.freeze_needs_unrotated:
                    grid = qtype.freeze(w_in, ctx, **freeze_kw)
                else:
                    grid = qtype.freeze(w_work, ctx, rotated=True, **freeze_kw)
                if extra and extra.get("dXXT") is not None:
                    # The trust region bounds the correction against the grid it lands on.
                    extra = {**extra, "grid_step": qtype.grid_step(grid)}
                state = algorithm.prepare(w_work, H, extra)
                if cache_key is not None and cache_state:
                    state_cache["key"] = cache_key
                    state_cache["state"] = state
                    state_cache["use_state_diag"] = False
                    if H_for_freeze is not None:
                        state_cache["H_freeze"] = H_for_freeze
                    if refit:
                        state_cache["H_rot"] = H

        wq = algorithm.run(w_work, grid, qtype, state)
        if refit_mode:
            can_refit = (
                (isinstance(grid, dict) and "s_channel" in grid)
                or (torch.is_tensor(grid) and grid.ndim >= 1 and grid.numel() == w_work.shape[0])
            )
            if can_refit:
                dxxt_eff = (
                    state[3]
                    if (ctx.algorithm == "gptaq" and isinstance(state, tuple) and len(state) >= 4)
                    else None
                )
                eff_refit_mode = refit_mode
                if dxxt_eff is not None and eff_refit_mode in ("energy", "unit_gain"):
                    from .ptq.algo.base import report_runtime_fallback

                    report_runtime_fallback(
                        "gptaq_refit_mode",
                        f"ptq.refit_channel={eff_refit_mode} under gptaq -> fallback: ls",
                        layer=layer,
                    )
                    eff_refit_mode = "ls"
                got = qtype.refit_channel(w_work, wq, H, mode=eff_refit_mode, dXXT=dxxt_eff)
                if got is not None:
                    wq_refit, mul = got
                    accept_refit = True
                    if dxxt_eff is not None:
                        from .ptq.algo.gptaq import objective as gptaq_objective

                        accept_refit = gptaq_objective(w_work, wq_refit, H, dxxt_eff) < gptaq_objective(
                            w_work, wq, H, dxxt_eff
                        )
                    if accept_refit:
                        # The stored per-channel scale carries the gain, so the codes that
                        # get packed are unchanged — only their dequantisation moves.
                        wq = wq_refit
                        if isinstance(grid, dict) and "s_channel" in grid:
                            grid = {**grid, "s_channel": grid["s_channel"] * mul.to(grid["s_channel"].dtype)}
                        elif torch.is_tensor(grid) and grid.ndim >= 1 and grid.numel() == mul.numel():
                            grid = grid * mul.reshape(grid.shape).to(grid.dtype)
        return qtype.quantize(wq, ctx, scale=grid, prepared=True, orig_dtype=orig_dtype)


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


def _gate_meta(
    qtype, ctx, layer: str, dtype: torch.dtype, shape: tuple[int, ...], named: tuple[str, ...]
) -> str | None:
    """Why this layer keeps its precision (from dtype + shape metadata only)."""
    if dtype not in QUANT_DTYPES:
        return f"dtype={dtype}"
    return quantizable(qtype, ctx, layer, shape, named)


def _gate(qtype, ctx, layer: str, w, named: tuple[str, ...]) -> str | None:
    """Why this layer keeps its precision, or None to go ahead."""
    return _gate_meta(qtype, ctx, layer, w.dtype, tuple(w.shape), named)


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


#: Header `__metadata__` keys owned by ditquant/safetensors quantization that
#: must be regenerated fresh rather than copied verbatim from a source file.
_SOURCE_META_SKIP = frozenset({"format", "ditquant", "ditquant_config", "_quantization_metadata"})


def collect_source_metadata(srcs: list[str | Path]) -> tuple[dict[str, str], int]:
    """Read and merge custom `__metadata__` keys from source safetensors headers.

    Preserves model-specific metadata (e.g. `vocab_json`, `engram.*`, `mosstard.*`,
    `modelspec.*`) while stripping stale quantization records. Returns
    `(metadata_dict, estimated_json_bytes)` so `StreamingSafetensorsWriter` can
    pre-reserve enough header room for large custom entries without rewriting.
    """
    from .safetensors_meta import read_safetensors_header

    merged: dict[str, str] = {}
    for src in srcs:
        try:
            hdr, _ = read_safetensors_header(src)
        except Exception:
            continue
        raw_meta = hdr.get("__metadata__")
        if not isinstance(raw_meta, dict):
            continue
        for k, v in raw_meta.items():
            ks = str(k)
            if ks in _SOURCE_META_SKIP:
                continue
            if ks not in merged:
                merged[ks] = str(v)
    if not merged:
        return {}, 0
    est_bytes = len(json.dumps(merged, separators=(",", ":")).encode("utf-8")) + 4096
    return merged, est_bytes


def _finish(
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
    src=None,
    metrics_json=None,
    cal_override=None,
    memory=None,
    source_metadata: dict[str, str] | None = None,
    save_metadata: bool = True,
) -> int:
    if verify:
        problems = writer.verify()
        if problems:
            raise ConfigError("output check failed:\n  " + "\n  ".join(problems[:10]))

    t_save = time.monotonic()
    meta: dict[str, str] = {}
    if source_metadata:
        for k, v in source_metadata.items():
            if k not in _SOURCE_META_SKIP:
                meta[str(k)] = str(v)
    if save_metadata:
        meta.update(provenance.build(cfg, src, calibration=cal_override))
    else:
        meta["format"] = "pt"
    writer.save(dst, meta)
    save_s = time.monotonic() - t_save
    try:
        from .timing import record_disk_io

        out_sz = Path(dst).stat().st_size if Path(dst).is_file() else 0
        if out_sz > 0 and save_s > 0.05:
            record_disk_io(out_sz, save_s, kind="write")
    except Exception:
        pass
    log(f"wrote {dst} in {time.time() - started:.1f}s ({writer.tensor_count} tensors)", quiet)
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
        from .safetensors_meta import sanitize_json

        payload = {"layers": [{"layer": n, **asdict(m)} for n, m in rows]}
        if memory is not None:
            payload["memory"] = memory
        Path(metrics_json).write_text(
            json.dumps(sanitize_json(payload), indent=2, allow_nan=False), encoding="utf-8"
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
