"""Quantization pipeline: optional calibration, then one layer at a time."""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from . import provenance
from .checkpoint import Writer
from .config import (
    Config,
    ConfigError,
    Rule,
    SPECIAL_POLICIES,
    calibration_settings,
    normalize_refit_channel,
)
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
from .ptq.comfy_env import install_quantized_weight as _install_quantized_weight  # noqa: F401
from .quant_type import QuantContext, QuantType
from .selection import quantizable, rejected
from .sequential import (
    block_key as _block_key,  # noqa: F401 (re-exported for tests/callers)
    resolve_per_block,  # noqa: F401
    run_sequential as _run_sequential,
    stage_hessian as _stage_hessian,  # noqa: F401
)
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
    cal = calibration_settings(cfg)
    block = int(cal.get("block", 128))
    limit = qtype.block_limit(ctx)
    if limit and not bool(cal.get("carry", True)):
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
    if cfg.default not in SPECIAL_POLICIES:
        rules.append(Rule(("",), cfg.default))
    out = set()
    for rule in rules:
        if rule.policy in SPECIAL_POLICIES:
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


def _group_by_canonical(weights: list[str], hess: Any) -> tuple[list[str], dict[str, int]]:
    """Group `.weight` keys sharing the same canonical Hessian consecutively.

    Keeps the overall checkpoint scan order intact while placing shared-input
    siblings (e.g. `k_proj`, `q_proj`, `v_proj`) back-to-back so a 1-entry
    cache can reuse `H` and the Cholesky factor with zero extra peak VRAM.
    Returns `(ordered_weights, canon_counts)` where `canon_counts[canon]` is
    how many weights share that canonical Hessian key.
    """
    if not hess or not hasattr(hess, "canonical"):
        return weights, {}
    by_canon: dict[str, list[str]] = {}
    key_canon: dict[str, str] = {}
    for key in weights:
        if key.endswith(".weight"):
            layer = key[: -len(".weight")]
            if layer in hess:
                canon = hess.canonical(layer)
                key_canon[key] = canon
                by_canon.setdefault(canon, []).append(key)
    counts = {c: len(ks) for c, ks in by_canon.items()}
    if all(n <= 1 for n in counts.values()):
        return weights, counts
    out: list[str] = []
    emitted: set[str] = set()
    for key in weights:
        if key in emitted:
            continue
        canon = key_canon.get(key)
        if canon is not None and counts[canon] > 1:
            for sib in by_canon[canon]:
                out.append(sib)
                emitted.add(sib)
        else:
            out.append(key)
            emitted.add(key)
    return out, counts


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
):
    cal = calibration_settings(cfg)
    compute_dtype = str(cal.get("compute_dtype", "auto"))
    with torch.no_grad():
        if compute_dtype == "bf16" and w.dtype == torch.float32:
            w = w.to(torch.bfloat16)
        orig_dtype = w.dtype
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
        algorithm = algo.get(
            ctx.algorithm,
            damp=float(cal.get("damp", 0.01)),
            block=block,
            carry=bool(cal.get("carry", True)),
            actorder=bool(cal.get("actorder", False)),
            alpha=float(cal.get("alpha", 0.25)),
            trust=bool(cal.get("trust", True)),
            compute_dtype=compute_dtype,
            weight_dtype=orig_dtype,
        )
        algorithm.layer = layer

        refit_mode = normalize_refit_channel(cal.get("refit_channel", False))
        refit = refit_mode is not None
        needs_h_freeze = qtype.freeze_needs_hessian(ctx)
        # Compact Hessian summaries for `freeze(..., H=...)` keep peak VRAM flat:
        # - NVFP4 needs `[K/16, 16, 16]` (~0.5 MiB) for Local-Hessian sweep (+ its diagonal for mse).
        # - Other formats with `scale: mse` under LDLQ/GPTQ use exact 1-D compensated
        #   diagonal weights `D_jj` (`[K]`, ~32 KiB) derived directly from `state`,
        #   avoiding full `[K, K]` GEMMs and matching post-feedback column errors.
        cache_diag16_only = needs_h_freeze and qtype.name == "nvfp4"
        use_state_diag_mse = (
            needs_h_freeze
            and ctx.scale == "mse"
            and qtype.name != "nvfp4"
            and ctx.algorithm in ("ldlq", "gptq")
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
            and not refit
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
                bool(getattr(algorithm, "actorder", False)),
                use_fp64_factor(orig_dtype, compute_dtype),
                rot_sig,
                bool(cache_diag16_only),
            )

        def _state_diag_weights(algo_name: str, st, target_device) -> torch.Tensor | None:
            if algo_name == "ldlq":
                lu, perm = st
                diag = getattr(lu, "_ldlq_diag", None)
                if diag is None:
                    return None
                d = diag.to(device=target_device, dtype=torch.float32).pow(2).clamp_min(1e-12)
            elif algo_name == "gptq":
                u, perm = st
                d = u.diagonal().to(device=target_device, dtype=torch.float32).clamp_min(1e-8).pow(-2)
            else:
                return None
            if perm is not None:
                inv_d = torch.empty_like(d)
                inv_d[perm.to(target_device)] = d
                return inv_d
            return d

        H = None
        H_for_freeze = None
        cache_hit = cache_key is not None and state_cache.get("key") == cache_key
        if cache_hit:
            state = state_cache["state"]
            H_for_freeze = state_cache.get("H_freeze")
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
            if extra and extra.get("dXXT") is not None:
                # The cross product follows the weight to the device, and later through
                # the rotation; a format without a rotation still needs the first step.
                extra = {**extra, "dXXT": extra["dXXT"].to(w_work.device, non_blocking=True).float()}
            if pqs_f is not None:
                # AWQ-Lite activation scaling X' = X diag(pqs):
                # H' = diag(pqs) H diag(pqs), dXXT' = diag(pqs) dXXT diag(pqs).
                # Creates fresh tensors so any cached unscaled H stays intact.
                H = H.float() * pqs_f[:, None] * pqs_f[None, :]
                if extra and extra.get("dXXT") is not None:
                    extra = {
                        **extra,
                        "dXXT": extra["dXXT"].float() * pqs_f[:, None] * pqs_f[None, :],
                    }
            if qtype.rotation_block_size(ctx) is not None or qtype.rotation(w_work.shape[1], ctx) is not None:
                H = qtype.rotate_matrix(H, ctx)
                if extra and extra.get("dXXT") is not None:
                    # The activations went through the same rotation, so does the pair.
                    extra = {**extra, "dXXT": qtype.rotate_matrix(extra["dXXT"], ctx)}
            if cache_diag16_only:
                H_for_freeze = extract_diag_blocks(H, 16)
            elif needs_h_freeze and not use_state_diag_mse:
                H_for_freeze = H.diagonal().clamp_min(1e-12)

        if use_state_diag_mse:
            if not cache_hit:
                state = algorithm.prepare(w_work, H, extra)
                if cache_key is not None and cache_state:
                    state_cache["key"] = cache_key
                    state_cache["state"] = state
            H_for_freeze = _state_diag_weights(ctx.algorithm, state, w_work.device)
            freeze_kw = {"H": H_for_freeze} if H_for_freeze is not None else {}
            if qtype.freeze_needs_unrotated:
                grid = qtype.freeze(w_in, ctx, **freeze_kw)
            else:
                grid = qtype.freeze(w_work, ctx, rotated=True, **freeze_kw)
        else:
            freeze_kw = {"H": H_for_freeze} if H_for_freeze is not None else {}
            if qtype.freeze_needs_unrotated:
                grid = qtype.freeze(w_in, ctx, **freeze_kw)
            else:
                grid = qtype.freeze(w_work, ctx, rotated=True, **freeze_kw)
            if not cache_hit:
                if extra and extra.get("dXXT") is not None:
                    # The trust region bounds the correction against the grid it lands on.
                    extra = {**extra, "grid_step": qtype.grid_step(grid)}
                state = algorithm.prepare(w_work, H, extra)
                if cache_key is not None and cache_state:
                    state_cache["key"] = cache_key
                    state_cache["state"] = state
                    if cache_diag16_only or (needs_h_freeze and not use_state_diag_mse):
                        state_cache["H_freeze"] = H_for_freeze
            elif ctx.algorithm == "gptaq" and extra and extra.get("dXXT") is not None:
                # Refresh per-layer grid_step while reusing shared (U, perm, H, dXXT, use_double).
                state = (*state[:5], qtype.grid_step(grid))

        wq = algorithm.run(w_work, grid, qtype, state)
        if refit_mode:
            got = qtype.refit_channel(w_work, wq, H, mode=refit_mode)
            if got is not None:
                # The stored per-channel scale carries the gain, so the codes that
                # get packed are unchanged — only their dequantisation moves.
                wq, mul = got
                if isinstance(grid, dict) and "s_channel" in grid:
                    grid = {**grid, "s_channel": grid["s_channel"] * mul.to(grid["s_channel"].dtype)}
                elif torch.is_tensor(grid) and grid.numel() == mul.numel():
                    grid = grid * mul.reshape(grid.shape).to(grid.dtype)
        return qtype.quantize(wq, ctx, scale=grid, prepared=True, orig_dtype=orig_dtype)


def _count_weights(srcs, requantize: bool) -> int:
    total = 0
    for src in srcs:
        with Source(src) as s:
            if s.conf and not requantize:
                raise ConfigError(f"{src}: already quantized; pass --requantize")
            total += sum(1 for k in s.weights() if k.endswith(".weight"))
    return total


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

    names = {cfg.algorithm} if cfg.default not in SPECIAL_POLICIES else set()
    for rule in cfg.rules:
        if rule.policy and rule.policy not in SPECIAL_POLICIES:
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
    # If COMFYUI_PATH (--comfyui or env) is explicitly set and this plan needs ComfyUI,
    # fail fast here before scanning checkpoints or printing "calibrating -> ...".
    import os
    from . import paths as pathsmod

    env_comfy = os.environ.get("COMFYUI_PATH")
    needs_comfy = bool(
        calibrate_only
        or needs_hessian(cfg)
        or any(
            (r.options or {}).get("awq") or (r.options or {}).get("input_scale") not in (None, False)
            for r in cfg.rules
        )
    )
    if env_comfy and needs_comfy:
        try:
            pathsmod.comfyui_root()
        except FileNotFoundError as exc:
            raise ConfigError(str(exc)) from None


def _prepare_global_calibration(
    cfg: Config,
    src: str,
    *,
    hessian_dir: str | None,
    hessian_dtype: str | None,
    groups: int | None,
    calibrate_only: bool,
    quiet: bool,
    awq_targets: dict[str, tuple[int, ...]] | None = None,
    awq_out: dict[str, Any] | None = None,
) -> tuple[Any, set[str], set[str], bool]:
    """Load, verify, or collect global Hessian bundle (+ overlay) for *src*."""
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

    nonlinear: set[str] = set()
    unseen: set[str] = set()
    base_shapes, extras = split_targets(cfg, src)
    if not base_shapes and not extras:
        if calibrate_only:
            raise ConfigError("--calibrate-only: no rule requests a calibrated algorithm")
        return {}, nonlinear, unseen, False
    if calibrate_only and not hessian_dir:
        raise ConfigError(
            "--calibrate-only writes a bundle: set calibration.global.hessian_dir "
            "or pass --hessian-dir DIR"
        )
    identity = bundle_identity(cfg, src) if base_shapes else None
    extra = overlay_identity(cfg, src, identity=identity) if extras else None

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
                base_path = prepare_bundle(
                    cfg, src, identity, hessian_dir, quiet=quiet,
                    dtype=hessian_dtype, groups=groups,
                    awq_shapes=awq_targets, awq_out=awq_out,
                )
            elif not base_path.is_file():
                log(f"calibrating -> {base_path}", quiet)
                calibrate(cfg, src, base_path, quiet=quiet, dtype=hessian_dtype,
                          groups=groups, identity=identity,
                          awq_shapes=awq_targets, awq_out=awq_out)
            base = load_bundle(base_path)
            verify_bundle(base.meta, identity, quiet=quiet)
        overlay = None
        if extra_path is not None and extra is not None:
            if hessian_dir:
                extra_path = prepare_bundle(
                    cfg, src, extra, hessian_dir, quiet=quiet,
                    dtype=hessian_dtype, groups=groups, extra=True,
                )
            elif not extra_path.is_file():
                log(f"calibrating extras -> {extra_path}", quiet)
                calibrate_extras(cfg, src, extra_path, quiet=quiet,
                                 dtype=hessian_dtype, groups=groups, identity=extra)
            overlay = load_bundle(extra_path)
            verify_bundle(overlay.meta, extra, quiet=quiet)
        if calibrate_only:
            return None, nonlinear, unseen, True
        if base is not None:
            hess: Any = Overlay(base, overlay)
        elif overlay is not None:
            hess = overlay
        else:
            raise ConfigError(
                "a calibrated algorithm (gptq, ldlq, gptaq) is in use but no "
                "Hessian was produced: check the calibration block"
            )
        if base is not None:
            nonlinear.update(base.meta.get("nonlinear") or [])
            unseen.update(base.meta.get("unseen") or [])
        if overlay is not None:
            nonlinear.update(overlay.meta.get("nonlinear") or [])
            unseen.update(overlay.meta.get("unseen") or [])
        loaded = [
            p.name
            for p, bundle in ((base_path, base), (extra_path, overlay))
            if p is not None and bundle is not None
        ]
        log(f"hessians: {len(hess)} layers from {' + '.join(loaded)}", quiet)
        return hess, nonlinear, unseen, False
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def _scan_activation_targets(
    src: str,
    plan: Plan,
    nonlinear: set[str] | None = None,
    unseen: set[str] | None = None,
) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]:
    """Scan checkpoint header for layers requesting AWQ-Lite or static `input_scale`."""
    awq_targets: dict[str, tuple[int, ...]] = {}
    in_targets: dict[str, tuple[int, ...]] = {}
    skip_nl = nonlinear or ()
    skip_un = unseen or ()
    with Source(src) as s_scan:
        for key in s_scan.weights():
            if not key.endswith(".weight"):
                continue
            layer = key[: -len(".weight")]
            if layer in skip_nl or layer in skip_un:
                continue
            qtype, ctx, named = plan.resolve(layer)
            if qtype is None or ctx is None:
                continue
            want_awq = qtype.uses_awq(ctx)
            want_in = qtype.input_scale_multiplier(ctx) is not None
            if not want_awq and not want_in:
                continue
            shape = tuple(s_scan.shape(key))
            if quantizable(qtype, ctx, layer, shape, named) is None:
                if want_awq:
                    awq_targets[layer] = shape
                if want_in:
                    in_targets[layer] = shape
    return awq_targets, in_targets


def _calibrate_activation_options(
    cfg: Config,
    src: str,
    plan: Plan,
    cal: dict[str, Any],
    hess: Any,
    nonlinear: set[str],
    unseen: set[str],
    quiet: bool,
    *,
    hessian_dir: str | None = None,
    awq_precollected: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Collect optional AWQ-Lite stats and static `input_scale` activation amax."""
    awq_targets, in_targets = _scan_activation_targets(src, plan, nonlinear, unseen)

    awq_stats: dict[str, Any] = {}
    input_amax_map: dict[str, float] = {}
    if awq_targets:
        if awq_precollected and set(awq_targets) <= (set(awq_precollected) | unseen):
            awq_stats = {
                layer: awq_precollected[layer]
                for layer in awq_targets
                if layer in awq_precollected
            }
            log(
                f"awq: reusing {len(awq_stats)} layer(s) captured during Hessian pass "
                f"(alpha_step={cal['awq']['alpha_step']:g})",
                quiet,
            )
        else:
            from .ptq.calibration import calibrate_awq

            log(
                f"awq: calibrating activation stats for {len(awq_targets)} layer(s) "
                f"(alpha_step={cal['awq']['alpha_step']:g})",
                quiet,
            )
            awq_stats, _ = calibrate_awq(
                cfg, src, awq_targets, hessian_dir=hessian_dir, quiet=quiet
            )
        for layer, st in awq_stats.items():
            if layer in in_targets and st.act_amax_ch.numel():
                input_amax_map[layer] = float(st.act_amax_ch.max().item())

    if in_targets:
        missing_in: dict[str, tuple[int, ...]] = {}
        reused_bundle = 0
        for layer, shape in in_targets.items():
            if layer in input_amax_map:
                continue
            val = hess.input_amax(layer) if (hess and hasattr(hess, "input_amax")) else None
            if val is not None:
                input_amax_map[layer] = val
                reused_bundle += 1
            else:
                missing_in[layer] = shape
        if missing_in:
            from .ptq.calibration import calibrate_input_amax

            log(
                f"input_scale: calibrating activation amax for {len(missing_in)} layer(s)",
                quiet,
            )
            extra_amax, _ = calibrate_input_amax(cfg, src, missing_in, quiet=quiet)
            input_amax_map.update(extra_amax)
        elif reused_bundle:
            log(
                f"input_scale: reusing calibrated activation amax for {reused_bundle} "
                "layer(s) from bundle",
                quiet,
            )
    return awq_stats, input_amax_map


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
    unseen: set[str] = set()
    piggyback_awq: dict[str, Any] = {}
    if needs_hessian(cfg):
        want_awq_targets, _ = _scan_activation_targets(srcs[0], plan)
        hess, nonlinear, unseen, finished = _prepare_global_calibration(
            cfg,
            srcs[0],
            hessian_dir=hessian_dir,
            hessian_dtype=hessian_dtype,
            groups=groups,
            calibrate_only=calibrate_only,
            quiet=quiet,
            awq_targets=want_awq_targets or None,
            awq_out=piggyback_awq,
        )
        if finished:
            log(format_peak(_peak_dict(est, tracker.vram(), tracker.ram())), quiet)
            return 0
    elif calibrate_only:
        raise ConfigError("--calibrate-only: no rule requests a calibrated algorithm")

    awq_stats, input_amax_map = _calibrate_activation_options(
        cfg,
        srcs[0],
        plan,
        cal,
        hess,
        nonlinear,
        unseen,
        quiet,
        hessian_dir=hessian_dir,
        awq_precollected=piggyback_awq or None,
    )
    piggyback_awq.clear()

    ran_cal = bool(needs_hessian(cfg) or awq_stats or input_amax_map)
    cal_peak = tracker.vram() if ran_cal else None
    tracker.reset()

    total = _count_weights(srcs, requantize)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"input: {len(srcs)} file(s), {total} weights, container={cfg.container}, device={device}", quiet)

    rows = []
    resolved: dict[str, dict] = {}
    done = 0
    kept: dict[str, int] = {}
    dropped: list[str] = []

    from .ptq.progress import Bar

    bar = Bar(total, desc="quantize")
    compute_dtype = str(cal.get("compute_dtype", "auto"))
    fp32_bf16_layers = 0
    try:
        with Writer(
            cfg.container,
            cfg.replace_names,
            stream_path=dst,
            expected_tensors=max(64, total * 4),
        ) as writer:
            with torch.inference_mode():
                for idx_src, src in enumerate(srcs):
                    want_sha = idx_src == 0 and not provenance.has_cached_sha16(src)
                    with Source(src, compute_sha=want_sha) as s:
                        ordered_keys, canon_counts = _group_by_canonical(list(s.weights()), hess)
                        canon_seen: dict[str, int] = {}
                        state_cache: dict[str, Any] = {}
                        h_cache_key: str | None = None
                        h_cache_val: torch.Tensor | None = None
                        def _drop_canon(c: str | None) -> None:
                            nonlocal h_cache_key, h_cache_val
                            if c is None:
                                return
                            if h_cache_key == c:
                                h_cache_key = None
                                h_cache_val = None
                            if state_cache.get("key") is not None and state_cache["key"][0] == c:
                                state_cache.clear()

                        for key in ordered_keys:
                            if plan.is_dropped(key):
                                if key.endswith(".weight"):
                                    done += 1
                                    bar.step()
                                    layer = key[: -len(".weight")]
                                    canon = (
                                        hess.canonical(layer)
                                        if (hess and hasattr(hess, "canonical") and layer in hess)
                                        else None
                                    )
                                    if canon is not None:
                                        canon_seen[canon] = canon_seen.get(canon, 0) + 1
                                        if canon_seen[canon] >= canon_counts.get(canon, 1):
                                            _drop_canon(canon)
                                    resolved[layer] = {"policy": "drop"}
                                dropped.append(key)
                                continue
                            if not key.endswith(".weight"):
                                writer.add_plain(key, _downcast(s.get(key), cfg))
                                continue
                            done += 1
                            bar.step()
                            layer = key[: -len(".weight")]
                            canon = (
                                hess.canonical(layer)
                                if (hess and hasattr(hess, "canonical") and layer in hess)
                                else None
                            )
                            has_more_sibs = False
                            if canon is not None:
                                canon_seen[canon] = canon_seen.get(canon, 0) + 1
                                has_more_sibs = canon_seen[canon] < canon_counts.get(canon, 1)
                            qtype, ctx, named = plan.resolve(layer)
                            if layer in nonlinear or layer in unseen:
                                reason = "not-a-linear" if layer in nonlinear else "unseen"
                                kept[reason] = kept.get(reason, 0) + 1
                                w_plain = s.dequantize(layer) if layer in s.conf else s.get(key)
                                writer.add_plain(key, _downcast(w_plain, cfg))
                                del w_plain
                                if not has_more_sibs:
                                    _drop_canon(canon)
                                continue
                            if layer in s.conf:
                                w = s.dequantize(layer)
                                why = None if qtype is None else _gate(qtype, ctx, layer, w, named)
                                if qtype is None or why:
                                    if why:
                                        kept[why.split("=")[0]] = kept.get(why.split("=")[0], 0) + 1
                                    writer.add_plain(key, _downcast(w, cfg))
                                    del w
                                    if not has_more_sibs:
                                        _drop_canon(canon)
                                    continue
                                shape = tuple(w.shape)
                                w_dtype = w.dtype
                                w = w.to(device, non_blocking=True)
                            else:
                                shape = s.shape(key)
                                w_dtype = s.dtype(key)
                                why = (
                                    None
                                    if qtype is None
                                    else _gate_meta(qtype, ctx, layer, w_dtype, shape, named)
                                )
                                if qtype is None or why:
                                    if why:
                                        kept[why.split("=")[0]] = kept.get(why.split("=")[0], 0) + 1
                                    writer.add_plain(key, _downcast(s.get(key), cfg))
                                    if not has_more_sibs:
                                        _drop_canon(canon)
                                    continue
                                w = s.get_on_device(key, device)

                            if named:
                                _warn_named_denied(layer, shape, quiet)
                            if compute_dtype == "bf16" and w_dtype == torch.float32:
                                fp32_bf16_layers += 1
                            bar.set_desc(layer)
                            # Load H once per canonical sibling group onto the device and
                            # reuse it across both `_quantize` (Cholesky) and `measure`.
                            H_gpu = None
                            if metrics_mode != "off" and hess and layer in hess:
                                if canon is not None and canon == h_cache_key and h_cache_val is not None:
                                    H_gpu = h_cache_val
                                else:
                                    h_cache_key = None
                                    h_cache_val = None
                                    if hasattr(hess, "get_on_device"):
                                        H_gpu = hess.get_on_device(layer, device)
                                    else:
                                        H_raw = hess.get(layer)
                                        if H_raw is not None:
                                            H_gpu = H_raw.to(device, non_blocking=True)
                                            del H_raw
                                    if canon is not None and has_more_sibs and H_gpu is not None:
                                        h_cache_key = canon
                                        h_cache_val = H_gpu
                            in_scale_mult = qtype.input_scale_multiplier(ctx)
                            pqs_bf16 = None
                            layer_awq = awq_stats.pop(layer, None) if qtype.uses_awq(ctx) else None
                            if layer_awq is not None:
                                from .ptq.awq import search_awq_pre_quant_scale

                                cand_pqs, best_alpha = search_awq_pre_quant_scale(
                                    w,
                                    layer_awq,
                                    qtype,
                                    ctx,
                                    alpha_step=float(cal["awq"]["alpha_step"]),
                                    input_scale_mult=in_scale_mult,
                                )
                                if best_alpha > 0.0:
                                    pqs_bf16 = cand_pqs
                            qt = _quantize(
                                w,
                                qtype,
                                ctx,
                                layer,
                                hess,
                                cfg,
                                device,
                                quiet,
                                H_preloaded=H_gpu,
                                state_cache=state_cache,
                                canon_key=canon,
                                cache_state=has_more_sibs,
                                pre_quant_scale=pqs_bf16,
                            )
                            extra_tensors: dict[str, torch.Tensor] = {}
                            if pqs_bf16 is not None:
                                extra_tensors["pre_quant_scale"] = pqs_bf16
                            if in_scale_mult is not None:
                                eff_amax: float | None = None
                                if pqs_bf16 is not None and layer_awq is not None:
                                    eff_amax = float(
                                        (layer_awq.act_amax_ch * pqs_bf16.cpu().float()).amax().item()
                                    )
                                elif layer in input_amax_map:
                                    eff_amax = input_amax_map[layer]
                                if eff_amax is not None:
                                    in_s = qtype.make_input_scale(eff_amax * in_scale_mult, ctx)
                                    if in_s is not None:
                                        extra_tensors["input_scale"] = in_s
                            writer.add_quantized(
                                layer, qt, qtype, extra_tensors=extra_tensors or None
                            )
                            resolved[layer] = {
                                "policy": qtype.name,
                                "scale": ctx.scale,
                                "algorithm": ctx.algorithm,
                            }
                            if metrics_mode != "off":
                                deq = qt.dequantize()
                                if pqs_bf16 is not None:
                                    deq = (
                                        deq.float()
                                        * pqs_bf16.to(device=deq.device, dtype=torch.float32)[None, :]
                                    ).to(w.dtype)
                                m = measure(w, deq, storage_bits(qt, w.numel()), H_gpu)
                                rows.append((layer, m))
                                if metrics_mode == "layer":
                                    log(f"  {layer}: {m.row()}", quiet)
                                del deq
                            if not bar.enabled and not bar.json_progress and done % PROGRESS_EVERY == 0:
                                progress(done, total, layer)
                            del w, qt, H_gpu, pqs_bf16, layer_awq
                            if not has_more_sibs and canon is not None:
                                if h_cache_key == canon:
                                    h_cache_key = None
                                    h_cache_val = None
                                if state_cache.get("key") is not None and state_cache["key"][0] == canon:
                                    state_cache.clear()
                            if device.type == "cuda" and done % 64 == 0:
                                torch.cuda.empty_cache()
                        h_cache_key = None
                        h_cache_val = None
                        state_cache.clear()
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
            if dropped:
                log(f"  dropped: {len(dropped)} tensor(s)", quiet)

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
    finally:
        bar.close()
        if hasattr(hess, "close"):
            hess.close()


def self_test(cfg: Config, quiet: bool = False) -> int:
    """Quantize a synthetic tensor with every policy in the config."""
    from .quant_type import get as get_type

    w = (torch.randn(256, 512) * 0.02).bfloat16()
    seen = set()
    for rule in cfg.rules:
        if rule.policy in SPECIAL_POLICIES or rule.policy in seen:
            continue
        seen.add(rule.policy)
        qtype = get_type(rule.policy)
        ctx = cfg.context(rule)
        qtype.check(ctx)
        qt = qtype.quantize(w, ctx)
        m = compare(w, qt.dequantize(), storage_bits(qt, w.numel()))
        print(f"{qtype.name:20s} {m.row()}")
    return 0
