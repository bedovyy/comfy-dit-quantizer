"""Quantization pipeline: optional calibration, then one layer at a time."""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch

from . import provenance
from .checkpoint import Writer
from .config import (
    SPECIAL_POLICIES,
    Config,
    ConfigError,
    Rule,
    calibration_settings,
)
from .layer_runner import (
    PROGRESS_EVERY,  # noqa: F401
    QUANT_DTYPES,  # noqa: F401
    _downcast,
    _finish,
    _gate,  # noqa: F401
    _gate_meta,
    _memory_block,
    _peak_dict,
    _quantize,
    _warn_named_denied,
    algorithm_block,  # noqa: F401
    collect_source_metadata,
    log,
    log_config_fallbacks,
    progress,
)
from .memory import (
    PeakTracker,
    check_memory,
    estimate_memory,
    format_estimate,
    format_peak,
    probe_hardware,
)
from .metrics import PendingMetrics, compare, measure, measure_async, resolve_metrics, storage_bits
from .policy import Plan
from .ptq.comfy_env import install_quantized_weight as _install_quantized_weight  # noqa: F401
from .selection import quantizable
from .sequential import (
    block_key as _block_key,  # noqa: F401 (re-exported for tests/callers)
)
from .sequential import (
    resolve_per_block,  # noqa: F401
)
from .sequential import (
    run_sequential as _run_sequential,
)
from .sequential import (
    stage_hessian as _stage_hessian,  # noqa: F401
)
from .source import Source


def needs_hessian(cfg: Config) -> bool:
    """Cheap pre-check: could any layer need a Hessian?

    Coarse on purpose -- it does not read the checkpoint. A config can still
    resolve to no calibrated layer (`calibration.split_targets` empty, e.g.
    every rule overridden to rtn or kept) and then calibrates nothing.
    """
    if cfg.algorithm != "rtn":
        return True
    return any(r.algorithm not in (None, "rtn") for r in cfg.rules)


def _limited_formats(cfg: Config, *, group_mode: bool = False) -> list[str]:
    """Policies a block-local (carry off) loop has to cap, among the rules in use.

    Only `gptq` and `gptaq` take `block`/`carry`: rtn has no loop and ldlq has
    no block to cap, so `actorder` with `carry: false` is harmless for them.
    When `group_mode=True` (`actorder: "group"`), formats whose
    `actorder_group_size(ctx)` preserves scale groups stay inside one group per
    block and are safe; formats that fall back to global order (`None`) still
    mix scale groups and are flagged.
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
        if qtype.block_limit(ctx) is not None and not (
            group_mode and qtype.actorder_group_size(ctx) is not None
        ):
            out.add(rule.policy)
    return sorted(out)


class _LayerPrefetcher:
    """Bounded 1-slot CPU NVMe prefetcher overlapping next-layer disk reads with GPU solve.

    Reads only into Host RAM (0 extra VRAM): weights via `Source.get()` (disabled
    while pass-through SHA-256 is active so file-order hashing stays intact) and
    compact lower-triangle Hessians via `Bundle.read_raw_host()`. Always closed
    inside `with Source(...)` so file descriptors never close while a read runs.
    """

    def __init__(
        self,
        source: Source,
        hess: Any,
        *,
        enable_weight: bool,
        enable_hess: bool,
    ) -> None:
        self._source = source
        self._hess = hess
        self._enable_w = enable_weight
        self._enable_h = enable_hess and hasattr(hess, "read_raw_host")
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="dq-prefetch")
            if (self._enable_w or self._enable_h)
            else None
        )
        self._pending_key: str | None = None
        self._pending_fut: Future | None = None

    @property
    def enabled(self) -> bool:
        return self._pool is not None

    def _read_job(
        self, key: str, layer: str, read_w: bool, read_h: bool
    ) -> tuple[torch.Tensor | None, Any]:
        w_cpu = self._source.get(key) if read_w else None
        h_raw = self._hess.read_raw_host(layer) if read_h else None
        return w_cpu, h_raw

    def submit(self, key: str, layer: str, *, read_w: bool, read_h: bool) -> None:
        if self._pool is None or self._pending_fut is not None:
            return
        rw = read_w and self._enable_w
        rh = read_h and self._enable_h
        if not rw and not rh:
            return
        self._pending_key = key
        self._pending_fut = self._pool.submit(self._read_job, key, layer, rw, rh)

    def take(self, key: str) -> tuple[torch.Tensor | None, Any]:
        if self._pending_fut is None or self._pending_key != key:
            return None, None
        fut = self._pending_fut
        self._pending_fut = None
        self._pending_key = None
        return fut.result()

    def close(self) -> None:
        fut = self._pending_fut
        self._pending_fut = None
        self._pending_key = None
        if fut is not None:
            try:
                fut.result()
            except Exception:
                pass
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def __enter__(self) -> _LayerPrefetcher:
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False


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


def _count_weights(srcs, requantize: bool) -> int:
    total = 0
    for src in srcs:
        with Source(src) as s:
            if s.conf and not requantize:
                raise ConfigError(f"{src}: already quantized; pass --requantize")
            total += sum(1 for k in s.weights() if k.endswith(".weight"))
    return total


def _announce_memory(cfg, srcs, plan, hessian_dir, quiet, mode=None, per_block=None, calibrate_only=False):
    """Print the one-line memory + time estimates and any warnings; return the memory estimate."""
    try:
        est = estimate_memory(
            cfg, srcs, plan, hessian_dir=hessian_dir, mode=mode, per_block=per_block
        )
    except Exception as exc:  # advisory only: never block a run on the estimate
        log(f"memory estimate unavailable: {exc}", quiet)
        return None
    hw = probe_hardware()
    log(format_estimate(est, hw), quiet)
    try:
        from .memory import estimate_time
        from .timing import format_time_estimate

        t_est = estimate_time(
            cfg,
            srcs,
            plan,
            mem_est=est,
            hw=hw,
            hessian_dir=hessian_dir,
            mode=mode,
            per_block=per_block,
            calibrate_only=calibrate_only,
        )
        log(format_time_estimate(t_est), quiet)
    except Exception:
        pass
    for w in check_memory(est, hw):
        print(f"warning: {w}", file=sys.stderr, flush=True)
    return est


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
        if cal.get("channel_balance"):
            raise ConfigError(
                "calibration.ptq.channel_balance is currently supported with "
                "calibration.mode: global only"
            )
    ao_mode = cal.get("actorder", False)
    if not cal.get("carry", True) and ao_mode:
        limited = _limited_formats(cfg, group_mode=(ao_mode == "group"))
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
            (r.options or {}).get("awq")
            or (
                (r.options or {}).get("input_scale") is not None
                and (r.options or {}).get("input_scale") is not False
            )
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
    gpus: list[str] | None = None,
) -> tuple[Any, set[str], set[str], bool]:
    """Load, verify, or collect global Hessian bundle (+ overlay) for *src*."""
    from .ptq.calibration import (
        bundle_identity,
        bundle_path,
        calibrate,
        calibrate_extras,
        find_projectable_bundle,
        overlay_identity,
        prepare_bundle,
        split_targets,
        verify_bundle,
    )
    from .ptq.hessian import Overlay, ProjectedBundle, load_bundle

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
        overlay = None
        proj_note = ""
        if base_path is not None and identity is not None:
            proj_hit = (
                find_projectable_bundle(
                    cfg, src, identity, hessian_dir, dtype=hessian_dtype, extra=False
                )
                if (hessian_dir and not calibrate_only)
                else None
            )
            if proj_hit is not None:
                sup_path, sup_hb = proj_hit
                base_path = sup_path
                raw_base = load_bundle(sup_path)
                sup_ident = {**identity, "hessian_block": sup_hb}
                verify_bundle(raw_base.meta, sup_ident, quiet=quiet)
                base = ProjectedBundle(raw_base, identity["hessian_block"])
                src_lbl = "full" if sup_hb is None else f"B={sup_hb}"
                dst_lbl = (
                    "diag"
                    if identity["hessian_block"] == "diag"
                    else f"B={identity['hessian_block']}"
                )
                proj_note = f" [projected {src_lbl} -> {dst_lbl}]"
            else:
                if hessian_dir:
                    base_path = prepare_bundle(
                        cfg, src, identity, hessian_dir, quiet=quiet,
                        dtype=hessian_dtype, groups=groups,
                        awq_shapes=awq_targets, awq_out=awq_out,
                        gpus=gpus,
                    )
                elif not base_path.is_file():
                    log(f"calibrating -> {base_path}", quiet)
                    calibrate(cfg, src, base_path, quiet=quiet, dtype=hessian_dtype,
                              groups=groups, identity=identity,
                              awq_shapes=awq_targets, awq_out=awq_out, gpus=gpus)
                base = load_bundle(base_path)
                verify_bundle(base.meta, identity, quiet=quiet)
        overlay = None
        if extra_path is not None and extra is not None:
            ov_proj_hit = (
                find_projectable_bundle(
                    cfg, src, extra, hessian_dir, dtype=hessian_dtype, extra=True
                )
                if (hessian_dir and not calibrate_only)
                else None
            )
            if ov_proj_hit is not None:
                sup_ov_path, sup_ov_hb = ov_proj_hit
                extra_path = sup_ov_path
                raw_ov = load_bundle(sup_ov_path)
                verify_bundle(raw_ov.meta, {**extra, "hessian_block": sup_ov_hb}, quiet=quiet)
                overlay = ProjectedBundle(raw_ov, extra["hessian_block"])
            else:
                if hessian_dir:
                    extra_path = prepare_bundle(
                        cfg, src, extra, hessian_dir, quiet=quiet,
                        dtype=hessian_dtype, groups=groups, extra=True,
                        gpus=gpus,
                    )
                elif not extra_path.is_file():
                    log(f"calibrating extras -> {extra_path}", quiet)
                    calibrate_extras(cfg, src, extra_path, quiet=quiet,
                                     dtype=hessian_dtype, groups=groups, identity=extra, gpus=gpus)
                overlay = load_bundle(extra_path)
                verify_bundle(overlay.meta, extra, quiet=quiet)
        if calibrate_only:
            if base is not None:
                base.close()
            if overlay is not None:
                overlay.close()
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
        log(f"hessians: {len(hess)} layers from {' + '.join(loaded)}{proj_note}", quiet)
        return hess, nonlinear, unseen, False
    except BaseException:
        if base is not None:
            base.close()
        if overlay is not None:
            overlay.close()
        raise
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
) -> tuple[Any, dict[str, float]]:
    """Collect optional AWQ-Lite stats (cold-streaming `AWQBundle` when cached) and static `input_scale` amax."""
    awq_targets, in_targets = _scan_activation_targets(src, plan, nonlinear, unseen)

    awq_stats: Any = {}
    input_amax_map: dict[str, float] = {}
    if awq_targets:
        if awq_precollected and set(awq_targets) <= (set(awq_precollected) | unseen):
            # Prefer cold-streaming from the freshly written AWQ cache so all
            # precollected `x_sub` tensors can be released before Phase 1.
            if hessian_dir:
                try:
                    from .ptq.awq import AWQBundle
                    from .ptq.calibration import awq_cache_path, bundle_identity, verify_awq_cache
                    from .ptq.hessian import read_manifest

                    _ident = bundle_identity(cfg, src)
                    _ap = awq_cache_path(hessian_dir, _ident, cal["awq"])
                    if _ap.is_file() and verify_awq_cache(
                        read_manifest(_ap), _ident, cal["awq"], set(awq_targets)
                    ):
                        awq_stats = AWQBundle(_ap, needed_layers=set(awq_targets))
                except Exception:
                    awq_stats = {}
            if not awq_stats:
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
                cfg,
                src,
                awq_targets,
                hessian_dir=hessian_dir,
                quiet=quiet,
                streaming=bool(hessian_dir),
            )
        if hasattr(awq_stats, "get_amax"):
            for layer in in_targets:
                val = awq_stats.get_amax(layer)
                if val is not None:
                    input_amax_map[layer] = val
        else:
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

        amax_ident: dict | None = None
        cache_sources: list[str] = []
        if missing_in and hessian_dir:
            from .ptq.calibration import lookup_cached_input_amax

            cached_amax, cached_unseen, cache_sources, amax_ident = lookup_cached_input_amax(
                cfg, src, hessian_dir, missing_in
            )
            if cached_amax:
                input_amax_map.update(cached_amax)
                reused_bundle += len(cached_amax)
            for layer in set(cached_amax) | cached_unseen:
                missing_in.pop(layer, None)

        if missing_in:
            from .ptq.calibration import calibrate_input_amax

            log(
                f"input_scale: calibrating activation amax for {len(missing_in)} layer(s)",
                quiet,
            )
            extra_amax, _ = calibrate_input_amax(
                cfg, src, missing_in, hessian_dir=hessian_dir, identity=amax_ident, quiet=quiet
            )
            input_amax_map.update(extra_amax)
        elif reused_bundle:
            src_note = f" ({', '.join(cache_sources)})" if cache_sources else " from bundle"
            log(
                f"input_scale: reusing calibrated activation amax for {reused_bundle} "
                f"layer(s){src_note}",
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
    save_metadata: bool = True,
    gpus: list[str] | None = None,
) -> int:
    started = time.time()
    plan = Plan(cfg)
    hess: Any = {}

    cal = calibration_settings(cfg)
    mode = mode or str(cal["mode"])
    raw_seq = (cfg.calibration or {}).get("sequential") if isinstance(cfg.calibration, dict) else None
    explicit_pb = per_block is not None or (
        isinstance(raw_seq, dict) and raw_seq.get("per_block") is not None
    )
    per_block = per_block if per_block is not None else cal["per_block"]
    hessian_dir = hessian_dir or cal.get("hessian_dir")
    if mode == "global" and explicit_pb:
        log(
            "  note: calibration.sequential.per_block does not apply to "
            "mode: global; one pass runs every prompt",
            quiet,
        )

    validate_plan(cfg, mode, calibrate_only=calibrate_only, hessian_dir=hessian_dir)

    has_act_opt = any(
        (r.options or {}).get("awq")
        or (
            (r.options or {}).get("input_scale") is not None
            and (r.options or {}).get("input_scale") is not False
        )
        for r in cfg.rules
    )
    needs_cal = bool(
        needs_hessian(cfg)
        or (has_act_opt and any(any(_scan_activation_targets(s, plan)) for s in srcs))
    )

    if len(srcs) > 1 and needs_cal:
        raise ConfigError(
            f"calibrated quantization / activation options take one SRC checkpoint, got {len(srcs)}: "
            "merging multiple sharded sources (SRC...) is supported for data-free RTN only"
        )

    if gpus and torch.cuda.is_available():
        from .gpu_env import local_cuda_device_index

        try:
            gid = local_cuda_device_index(gpus[0], torch.cuda.device_count())
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        if gid is not None:
            torch.cuda.set_device(gid)

    est = _announce_memory(
        cfg, srcs, plan, hessian_dir if mode == "global" else None, quiet,
        mode=mode, per_block=per_block, calibrate_only=calibrate_only,
    )
    log_config_fallbacks(cfg, quiet=quiet)
    uses_triton_path = needs_cal or any(
        r.policy == "nvfp4" for r in cfg.rules
    ) or cfg.default == "nvfp4"
    if uses_triton_path:
        from .ptq.kernels import missing_triton_warning

        triton_warn = missing_triton_warning()
        if triton_warn:
            log(triton_warn, quiet)
    from .ptq.algo.base import reset_runtime_fallbacks, runtime_fallback_summary

    reset_runtime_fallbacks(quiet=quiet)
    tracker = PeakTracker()

    if mode == "sequential" and needs_cal:
        if gpus and len(gpus) >= 2:
            log(
                f"  note: --gpus multi-GPU calibration applies to mode: global; "
                f"sequential mode runs on GPU {gpus[0]}",
                quiet,
            )
        if len(srcs) > 1:
            raise ConfigError(
                f"calibration.mode=sequential takes one SRC checkpoint, got {len(srcs)}: "
                "merging multiple sources is only supported in mode: global"
            )
        if not requantize:
            with Source(srcs[0]) as _s:
                if _s.conf:
                    raise ConfigError(f"{srcs[0]}: already quantized; pass --requantize")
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
            save_metadata=save_metadata,
            gpus=gpus,
        )

    if gpus and len(gpus) >= 2 and not needs_hessian(cfg):
        log(
            f"  note: --gpus multi-GPU calibration applies to global Hessian PTQ; "
            f"running on GPU {gpus[0]}",
            quiet,
        )

    nonlinear: set[str] = set()
    unseen: set[str] = set()
    piggyback_awq: dict[str, Any] = {}
    t_cal_start = time.monotonic()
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
            gpus=gpus,
        )
        cal_elapsed = time.monotonic() - t_cal_start
        # Record real forward-step throughput when single-GPU fresh image calibration ran (elapsed >= 10s filters cache hits).
        if cal_elapsed >= 10.0 and est is not None and not (gpus and len(gpus) >= 2) and cal.get("frames") is None:
            try:
                from .ptq import inputs as inputsmod
                from .timing import record_forward_step

                n_p = max(1, len(inputsmod.calibration_prompts(cal)))
                steps_v = max(1, int(cal.get("steps", 8)))
                cfg_m = 2.0 if float(cal.get("cfg", 5.0)) > 1.0 else 1.0
                passes = max(1, int(est.n_passes or 1))
                hw_now = probe_hardware()
                off = bool(hw_now.vram_total and est.model_bytes and est.model_bytes * 1.08 > hw_now.vram_total * 0.90)
                from .safetensors_meta import effective_resolution_stats

                _, mean_res, _ = effective_resolution_stats(
                    cal.get("resolution", 1024), cal.get("aspect_ratios")
                )
                record_forward_step(
                    model_bytes=est.model_bytes,
                    resolution=mean_res,
                    sec_per_step=cal_elapsed / (n_p * steps_v * cfg_m * passes),
                    source_sha=provenance.file_sha16(srcs[0]),
                    offload=off,
                    phase="calib",
                )
            except Exception:
                pass
        if finished:
            log(format_peak(_peak_dict(est, tracker.vram(), tracker.ram())), quiet)
            return 0
    elif calibrate_only:
        raise ConfigError("--calibrate-only: no rule requests a calibrated algorithm")

    t_act_start = time.monotonic()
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
    act_elapsed = time.monotonic() - t_act_start
    if act_elapsed >= 10.0 and est is not None and not piggyback_awq and (awq_stats or input_amax_map) and cal.get("frames") is None:
        try:
            from .ptq import inputs as inputsmod
            from .timing import record_forward_step

            n_p = max(1, len(inputsmod.calibration_prompts(cal)))
            steps_v = max(1, int(cal.get("steps", 8)))
            cfg_m = 2.0 if float(cal.get("cfg", 5.0)) > 1.0 else 1.0
            hw_now = probe_hardware()
            off = bool(hw_now.vram_total and est.model_bytes and est.model_bytes * 1.08 > hw_now.vram_total * 0.90)
            from .safetensors_meta import effective_resolution_stats

            _, mean_res, _ = effective_resolution_stats(
                cal.get("resolution", 1024), cal.get("aspect_ratios")
            )
            record_forward_step(
                model_bytes=est.model_bytes,
                resolution=mean_res,
                sec_per_step=act_elapsed / (n_p * steps_v * cfg_m),
                source_sha=provenance.file_sha16(srcs[0]),
                offload=off,
                phase="awq",
            )
        except Exception:
            pass
    piggyback_awq.clear()

    ran_cal = bool(needs_hessian(cfg) or awq_stats or input_amax_map)
    if ran_cal:
        from .ptq.comfy_env import release_host_memory

        release_host_memory()
    cal_peak = tracker.vram() if ran_cal else None
    tracker.reset()
    t_quant_start = time.monotonic()
    had_awq = bool(awq_stats)

    total = _count_weights(srcs, requantize)
    device = torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
    log(f"input: {len(srcs)} file(s), {total} weights, container={cfg.container}, device={device}", quiet)

    rows = []
    pending_metrics: list[tuple[str, PendingMetrics]] = []
    resolved: dict[str, dict] = {}
    done = 0
    kept: dict[str, int] = {}
    dropped: list[str] = []

    from .ptq.progress import Bar

    bar = Bar(total, desc="quantize")
    compute_dtype = str(cal.get("compute_dtype", "auto"))
    fp32_bf16_layers = 0
    source_meta, extra_hdr_bytes = collect_source_metadata(srcs)
    try:
        with Writer(
            cfg.container,
            cfg.replace_names,
            stream_path=dst,
            expected_tensors=max(64, total * 4),
            extra_header_bytes=extra_hdr_bytes,
        ) as writer:
            with torch.inference_mode():
                for idx_src, src in enumerate(srcs):
                    want_sha = idx_src == 0 and not provenance.has_cached_sha16(src)
                    with Source(src, compute_sha=want_sha) as s:
                        cb_cfg = cal.get("channel_balance")
                        cb_plan = None
                        if cb_cfg and not hess:
                            log(
                                "channel_balance: skipped (requires a calibrated Hessian bundle)",
                                quiet,
                            )
                        elif cb_cfg and hess:
                            from .ptq.channel_balance import (
                                apply_down_weight_scale,
                                apply_up_bias_scale,
                                apply_up_weight_scale,
                                build_channel_balance_plan,
                                scale_hessian_diag_conj,
                            )

                            cb_plan = build_channel_balance_plan(
                                s,
                                plan,
                                hess,
                                alpha=float(cb_cfg["alpha"]),
                                max_scale=float(cb_cfg["max_scale"]),
                                mode=str(cb_cfg["mode"]),
                                nonlinear=nonlinear,
                                unseen=unseen,
                            )
                            st = cb_plan.summary_stats()
                            if st["pairs"]:
                                log(
                                    f"channel_balance: {st['pairs']} gated-MLP pair(s) "
                                    f"(mode={cb_cfg['mode']}, alpha={cb_cfg['alpha']}, "
                                    f"s=[{st['s_min']:.3f}, {st['s_max']:.3f}])",
                                    quiet,
                                )
                            else:
                                sk = ", ".join(f"{k}={v}" for k, v in sorted(cb_plan.skipped.items()))
                                log(
                                    "channel_balance: 0 eligible gated-MLP pairs"
                                    + (f" (skipped: {sk})" if sk else ""),
                                    quiet,
                                )
                        group_source = hess if hess is not None else (
                            awq_stats if hasattr(awq_stats, "canonical") else None
                        )
                        ordered_keys, canon_counts = _group_by_canonical(list(s.weights()), group_source)
                        canon_seen: dict[str, int] = {}
                        state_cache: dict[str, Any] = {}
                        h_cache_key: str | None = None
                        h_cache_val: torch.Tensor | None = None
                        def _drop_canon(c: str | None, _sc: dict[str, Any] = state_cache) -> None:
                            nonlocal h_cache_key, h_cache_val
                            if c is None:
                                return
                            if h_cache_key == c:
                                h_cache_key = None
                                h_cache_val = None
                            if _sc.get("key") is not None and _sc["key"][0] == c:
                                _sc.clear()

                        prefetch_disabled = os.environ.get("DITQUANT_DISABLE_PREFETCH", "").lower() in (
                            "1", "true", "yes"
                        )
                        use_prefetch = device.type == "cuda" and not prefetch_disabled
                        if prefetch_disabled and device.type == "cuda" and idx_src == 0:
                            log(
                                "fallback: CPU prefetch disabled via DITQUANT_DISABLE_PREFETCH -> synchronous layer reads",
                                quiet,
                            )

                        def _schedule_next_prefetch(
                            pf: _LayerPrefetcher,
                            start_idx: int,
                            active_canon: str | None,
                            _s=s,
                            _ordered=ordered_keys,
                        ) -> None:
                            if not pf.enabled:
                                return
                            for j in range(start_idx, len(_ordered)):
                                nk = _ordered[j]
                                if not nk.endswith(".weight") or plan.is_dropped(nk):
                                    continue
                                nlay = nk[: -len(".weight")]
                                if nlay in nonlinear or nlay in unseen:
                                    continue
                                nqt, nctx, nnamed = plan.resolve(nlay)
                                if nqt is None or nctx is None:
                                    continue
                                in_conf = nlay in _s.conf
                                if not in_conf:
                                    if _gate_meta(nqt, nctx, nlay, _s.dtype(nk), _s.shape(nk), nnamed):
                                        continue
                                ncanon = (
                                    hess.canonical(nlay)
                                    if (hess and hasattr(hess, "canonical") and nlay in hess)
                                    else None
                                )
                                need_h_next = bool(
                                    hess
                                    and nlay in hess
                                    and (metrics_mode != "off" or nctx.algorithm != "rtn")
                                    and (ncanon is None or ncanon != active_canon)
                                )
                                pf.submit(nk, nlay, read_w=not in_conf, read_h=need_h_next)
                                return

                        with _LayerPrefetcher(
                            s,
                            hess,
                            enable_weight=use_prefetch and not want_sha,
                            enable_hess=use_prefetch,
                        ) as prefetcher:
                            for key_idx, key in enumerate(ordered_keys):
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
                                    t_plain = s.get(key)
                                    if cb_plan is not None and key.endswith(".bias"):
                                        b_info = cb_plan.up_scales.get(key[: -len(".bias")])
                                        if b_info is not None:
                                            t_plain = apply_up_bias_scale(t_plain, *b_info)
                                    writer.add_plain(key, _downcast(t_plain, cfg))
                                    del t_plain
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
                                prefetched_w, prefetched_h = prefetcher.take(key)
                                cb_up = cb_plan.up_scales.get(layer) if cb_plan is not None else None
                                cb_down = cb_plan.down_scales.get(layer) if cb_plan is not None else None
                                if layer in s.conf:
                                    del prefetched_w
                                    w = s.dequantize(layer)
                                    why = None if qtype is None else _gate(qtype, ctx, layer, w, named)
                                    if qtype is None or why:
                                        if why:
                                            kept[why.split("=")[0]] = kept.get(why.split("=")[0], 0) + 1
                                        if cb_up is not None:
                                            w = apply_up_weight_scale(w, *cb_up).to(w.dtype)
                                        elif cb_down is not None:
                                            w = apply_down_weight_scale(w, cb_down).to(w.dtype)
                                        writer.add_plain(key, _downcast(w, cfg))
                                        del w, prefetched_h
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
                                        w_plain = prefetched_w if prefetched_w is not None else s.get(key)
                                        if cb_up is not None:
                                            w_plain = apply_up_weight_scale(w_plain, *cb_up).to(w_plain.dtype)
                                        elif cb_down is not None:
                                            w_plain = apply_down_weight_scale(w_plain, cb_down).to(w_plain.dtype)
                                        writer.add_plain(key, _downcast(w_plain, cfg))
                                        del w_plain, prefetched_w, prefetched_h
                                        if not has_more_sibs:
                                            _drop_canon(canon)
                                        continue
                                    if prefetched_w is not None:
                                        w = prefetched_w.to(device, non_blocking=True)
                                        del prefetched_w
                                    else:
                                        w = s.get_on_device(key, device)

                                if cb_up is not None:
                                    w = apply_up_weight_scale(w, *cb_up)
                                elif cb_down is not None:
                                    w = apply_down_weight_scale(w, cb_down)

                                if named:
                                    _warn_named_denied(layer, shape, quiet)
                                if compute_dtype == "bf16" and w_dtype == torch.float32:
                                    fp32_bf16_layers += 1
                                bar.set_desc(layer)
                                # Load H once per canonical sibling group onto the device and
                                # reuse it across both `_quantize` (Cholesky) and `measure`.
                                H_gpu = None
                                need_h_now = (
                                    (metrics_mode != "off" or ctx.algorithm != "rtn")
                                    and bool(hess)
                                    and layer in hess
                                )
                                if need_h_now:
                                    if canon is not None and canon == h_cache_key and h_cache_val is not None:
                                        H_gpu = h_cache_val
                                    else:
                                        h_cache_key = None
                                        h_cache_val = None
                                        if prefetched_h is not None and hasattr(hess, "unpack_raw_to_device"):
                                            H_gpu = hess.unpack_raw_to_device(prefetched_h, device)
                                        elif hasattr(hess, "get_on_device"):
                                            H_gpu = hess.get_on_device(layer, device)
                                        else:
                                            H_raw = hess.get(layer)
                                            if H_raw is not None:
                                                H_gpu = H_raw.to(device, non_blocking=True)
                                                del H_raw
                                        if canon is not None and has_more_sibs and H_gpu is not None:
                                            h_cache_key = canon
                                            h_cache_val = H_gpu
                                del prefetched_h

                                # Overlap next layer's NVMe read (Host RAM only) with current GPU solve.
                                _schedule_next_prefetch(
                                    prefetcher,
                                    key_idx + 1,
                                    canon if has_more_sibs else None,
                                )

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
                                H_eff = H_gpu
                                if cb_down is not None and H_eff is not None:
                                    H_eff = scale_hessian_diag_conj(H_eff, 1.0 / cb_down)
                                qt = _quantize(
                                    w,
                                    qtype,
                                    ctx,
                                    layer,
                                    hess,
                                    cfg,
                                    device,
                                    quiet,
                                    H_preloaded=H_eff,
                                    state_cache=state_cache,
                                    canon_key=None if cb_down is not None else canon,
                                    cache_state=False if cb_down is not None else has_more_sibs,
                                    pre_quant_scale=pqs_bf16,
                                    orig_dtype=w_dtype,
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
                                    elif layer in input_amax_map:
                                        eff_amax = input_amax_map[layer]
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
                                if metrics_mode != "off":
                                    deq = qt.dequantize()
                                    if pqs_bf16 is not None:
                                        deq = (
                                            deq.float()
                                            * pqs_bf16.to(device=deq.device, dtype=torch.float32)[None, :]
                                        ).to(w.dtype)
                                    if metrics_mode == "summary":
                                        pending_metrics.append(
                                            (layer, measure_async(w, deq, storage_bits(qt, w.numel()), H_eff))
                                        )
                                    else:
                                        m = measure(w, deq, storage_bits(qt, w.numel()), H_eff)
                                        rows.append((layer, m))
                                        log(f"  {layer}: {m.row()}", quiet)
                                    del deq
                                if not bar.enabled and not bar.json_progress and done % PROGRESS_EVERY == 0:
                                    progress(done, total, layer)
                                del w, qt, H_gpu, H_eff, pqs_bf16, layer_awq
                                if not has_more_sibs and canon is not None:
                                    if h_cache_key == canon:
                                        h_cache_key = None
                                        h_cache_val = None
                                    if state_cache.get("key") is not None and state_cache["key"][0] == canon:
                                        state_cache.clear()
                                if device.type == "cuda" and done % 64 == 0:
                                    from .gpu_env import is_cuda_malloc_async

                                    if not is_cuda_malloc_async():
                                        torch.cuda.empty_cache()
                                    else:
                                        try:
                                            free_b, total_b = torch.cuda.mem_get_info(device)
                                            if free_b < max(1 << 30, int(total_b * 0.10)):
                                                torch.cuda.empty_cache()
                                        except Exception:
                                            pass
                        h_cache_key = None
                        h_cache_val = None
                        state_cache.clear()
            if pending_metrics:
                rows.extend(resolve_metrics(pending_metrics))
                pending_metrics.clear()
            bar.close()
            quant_elapsed = time.monotonic() - t_quant_start
            if quant_elapsed >= 1.0 and resolved:
                try:
                    from .timing import header_shape_stats, record_quant_solver

                    hs = header_shape_stats(srcs)
                    pols = {v.get("policy") for v in resolved.values() if isinstance(v, dict)}
                    algos_r = {v.get("algorithm") for v in resolved.values() if isinstance(v, dict)}
                    eff_a = "ldlq" if "ldlq" in algos_r else ("gptq" if "gptq" in algos_r else "rtn")
                    record_quant_solver(
                        algorithm=eff_a,
                        fmt_family="nvfp4" if "nvfp4" in pols else "other",
                        total_params=hs["total_params"],
                        elapsed_s=quant_elapsed,
                        awq=had_awq,
                    )
                except Exception:
                    pass

            if fp32_bf16_layers and not quiet:
                print(
                    f"warning: {fp32_bf16_layers} FP32 layer(s) quantized with compute_dtype=bf16; "
                    "precision loss may occur (use compute_dtype=auto or fp32 to preserve FP32)",
                    file=sys.stderr,
                    flush=True,
                )

            fb_line = runtime_fallback_summary()
            if fb_line:
                log(fb_line, quiet)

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
                           srcs[0], metrics_json, memory=memory, source_metadata=source_meta,
                           save_metadata=save_metadata)
    finally:
        bar.close()
        if hasattr(awq_stats, "close"):
            awq_stats.close()
        if hasattr(hess, "close"):
            hess.close()


def self_test(cfg: Config, quiet: bool = False) -> int:
    """Quantize a synthetic tensor with every policy in the config."""
    from .quant_type import get as get_type

    w = (torch.randn(256, 512) * 0.02).bfloat16()
    seen = set()
    rules = list(cfg.rules)
    if cfg.default not in SPECIAL_POLICIES:
        rules.append(Rule(("",), cfg.default))
    for rule in rules:
        if rule.policy in SPECIAL_POLICIES or rule.policy in seen:
            continue
        seen.add(rule.policy)
        qtype = get_type(rule.policy)
        ctx = cfg.context(rule)
        qtype.check(ctx)
        qt = qtype.quantize(w, ctx)
        m = compare(w, qt.dequantize(), storage_bits(qt, w.numel()))
        log(f"{qtype.name:20s} {m.row()}", quiet)
    return 0
