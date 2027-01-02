#!/usr/bin/env python3
"""Auto-plan mixed-precision YAML configs via 1-Backward Fisher sensitivity and target-GPU latency.

Measures on the target GPU:
  1. Exact runtime `(M, N, K)` shapes and `comfy.ops.linear_input_act` fused
     activation/residual contracts of every quantizable linear at the requested
     `--resolution`, `--aspect-ratios`, `--cfg`, and real prompt lengths.
  2. Per-shape ComfyUI `MixedPrecisionOps.Linear` (and fused `linear_input_act`)
     latencies across candidate formats (`bf16`, `int8_tensorwise`, and 4-bit
     formats `nvfp4` / `convrot_w4a4`), capturing both fused INT8/W4A8 gains
     and eager BF16/NVFP4 fallback costs.
  3. 1-Backward Hutchinson output sensitivity (`ω_l`) + diagonal input energy (`a_l`)
     using `comfy.model_management.in_training = True` (zero weight `.grad` VRAM,
     automatic block-level activation checkpointing fallback on OOM).

Produces ready-to-run `ditquant` YAML configs for:
  - `quality`: `int8_tensorwise` + `bf16` at INT8-class speed (`--max-slowdown`, default `0.05`)
  - `speed`:   hardware-fastest 4-bit (`nvfp4` on Blackwell, `convrot_w4a4` on INT4 GPUs)
               + `int8_tensorwise` + `bf16` at predicted peak speed (`--max-slowdown`, default `0.05`)
  - `both`:    emits both `-quality.yaml` and `-speed.yaml` from a single measurement pass.

Works for both PTQ (`ldlq`/`gptq`/`gptaq`) and `rtn` target algorithms.
"""
from __future__ import annotations

import argparse
import gc
import heapq
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict, deque
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from ditquant.gpu_env import (  # noqa: E402
    configure_cuda_allocator,
    sigterm_as_interrupt,
    spawn_worker_popen_kwargs,
    terminate_workers,
)

if "torch" not in sys.modules:
    configure_cuda_allocator()

import torch  # noqa: E402
import yaml  # noqa: E402

from ditquant.config import CALIBRATION_DEFAULTS  # noqa: E402
from ditquant.config import parse as parse_config  # noqa: E402
from ditquant.metrics import storage_bits  # noqa: E402
from ditquant.policy import Plan  # noqa: E402
from ditquant.ptq import latents as latmod  # noqa: E402
from ditquant.ptq.comfy_env import (  # noqa: E402
    ComfyEnv,
    normalize_attention,
)
from ditquant.ptq.comfy_env import (  # noqa: E402
    discard_non_dynamic_patcher as _discard_non_dynamic_patcher,
)
from ditquant.ptq.comfy_env import (  # noqa: E402
    release_host_memory as _release_host_memory,
)
from ditquant.ptq.hessian import Bundle  # noqa: E402
from ditquant.ptq.hooks import (  # noqa: E402
    ModuleIndex,
    disable_force_forward,
    enable_force_forward,
    linear_like,
)
from ditquant.ptq.inputs import empty_latent, encode  # noqa: E402
from ditquant.quant_type import QuantContext  # noqa: E402
from ditquant.quant_type import get as get_qt  # noqa: E402
from ditquant.quant_type.base import rotate_weight  # noqa: E402
from ditquant.safetensors_meta import (  # noqa: E402
    DEFAULT_ASPECT_RATIO,
    normalize_resolutions,
    parse_aspect_ratios_arg,
    parse_resolutions_arg,
    resolution_buckets,
)
from ditquant.sample_input import load_prompts  # noqa: E402
from ditquant.selection import rejected  # noqa: E402
from ditquant.source import Source  # noqa: E402
from tools import custom_loaders as cl  # noqa: E402


# ---------------------------------------------------------------------------
# Host-RAM lifecycle, DynamicVRAM backward guard, & isolated CLIP encoding
# ---------------------------------------------------------------------------
def _to_plain_cpu(obj: Any) -> Any:
    """Recursively detach and clone tensors (and NestedTensors) to plain non-inference CPU storage."""
    if latmod.is_nested(obj):
        return latmod.apply_streams(obj, lambda t: t.detach().cpu().clone().contiguous())
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone().contiguous()
    if isinstance(obj, tuple):
        return tuple(_to_plain_cpu(x) for x in obj)
    if isinstance(obj, list):
        return [_to_plain_cpu(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_plain_cpu(v) for k, v in obj.items()}
    return obj


@contextmanager
def _backward_cast_guard(comfy_ops, mm, *, state: dict[str, Any] | None = None):
    """Protect autograd saved weights from VBAR eviction, prefetch unpinning, and malloc_graph.

    Under ComfyUI's `ModelPatcherDynamic`, three inference-only mechanisms break
    autograd backward probing:
      - `comfy.model_prefetch.malloc_graph` records an inference-only CUDA
        allocation graph that raises `aimdo memory compile error` under autograd.
      - `comfy.model_prefetch.make_prefetch_queue` pins/unpins blocks ahead of
        forward and clears VBAR residency before `loss.backward()` runs.
      - `CastBiasWeightContext.__exit__` calls `uncast_weights` -> `vbar_unpin()`
        as soon as each `Linear.forward()` returns, and falls back to a reused
        shared scratch buffer (`STREAM_AIMDO_CAST_BUFFERS`) on VBAR OOM.
        Non-dynamic low-VRAM offload similarly reuses `STREAM_CAST_BUFFERS`.

    This guard:
      1. Temporarily disables ComfyUI's inference `malloc_graph` compiler and
         block prefetch queue during backward probing.
      2. Defers `vbar_unpin()` until the surrounding forward+backward probe exits
         (or, under block-level activation checkpointing, skips deferring/cloning
         during checkpointed forward passes whose saved tensors are discarded, and
         flushes each recomputed block's VBAR pins via `guard.flush_recompute()`
         as soon as that block's backward completes).
      3. Clones weights only when a layer spilled to a shared scratch buffer
         (`offload_state[1] is None` under VBAR or `offload_state[0] is not None`
         under non-dynamic offload), leaving GPU-resident weights untouched.
    """
    deferred: list[Any] = []
    recompute_deferred: list[Any] = []

    class _GuardHandle:
        def __init__(self) -> None:
            self.ckpt_fwd_depth = 0

        def flush_recompute(self, dev: torch.device | None = None) -> None:
            if not recompute_deferred:
                return
            if dev is not None and dev.type == "cuda":
                try:
                    torch.cuda.current_stream(dev).synchronize()
                except Exception:
                    pass
            while recompute_deferred:
                st = recompute_deferred.pop()
                try:
                    orig_uncast(st)
                except Exception:
                    pass

    guard = _GuardHandle()
    orig_cast = getattr(comfy_ops, "cast_bias_weight", None)
    orig_uncast = getattr(mm, "uncast_weights", None)
    if orig_cast is None or orig_uncast is None:
        yield guard
        return

    cli_args_obj = None
    prev_disable_compiler = None
    model_prefetch = None
    orig_make_prefetch = None
    try:
        import comfy.cli_args as _cli_args

        cli_args_obj = getattr(_cli_args, "args", None)
        if cli_args_obj is not None and hasattr(cli_args_obj, "disable_comfy_compiler"):
            prev_disable_compiler = cli_args_obj.disable_comfy_compiler
            cli_args_obj.disable_comfy_compiler = True
    except Exception:
        cli_args_obj = None
    try:
        import comfy.model_prefetch as _mp

        model_prefetch = _mp
        if hasattr(_mp, "cleanup_malloc_graph"):
            _mp.cleanup_malloc_graph()
        if hasattr(_mp, "make_prefetch_queue"):
            orig_make_prefetch = _mp.make_prefetch_queue
            _mp.make_prefetch_queue = lambda *_a, **_kw: None
    except Exception:
        model_prefetch = None

    def _safe_cast(s, *args, **kwargs):
        res = orig_cast(s, *args, **kwargs)
        # During a checkpointed block's initial forward pass (`use_reentrant=False`),
        # PyTorch discards all saved tensors even though `is_grad_enabled()` is True,
        # so cloning spilled weights here wastes gigabytes of VRAM for nothing.
        if not torch.is_grad_enabled() or guard.ckpt_fwd_depth > 0:
            return res
        if isinstance(res, tuple) and len(res) == 3:
            w, b, st = res
            if st is None:
                return res
            if isinstance(st[1], torch.device):
                # Live VBAR pin: `_safe_uncast` keeps it pinned until backward completes.
                return res
            if st[1] is None or st[0] is not None:
                # Spilled to shared VBAR/offload cast buffer (or prefetched VBAR): clone
                # so autograd does not read overwritten scratch during backward.
                w_safe = w.clone() if torch.is_tensor(w) else w
                b_safe = b.clone() if torch.is_tensor(b) else b
                return (w_safe, b_safe, st)
            return res
        if isinstance(res, tuple) and len(res) == 2 and hasattr(s, "_v"):
            w, b = res
            w_param = getattr(s, "weight", None)
            if w_param is not None and torch.is_tensor(w) and w_param.device != w.device:
                w_safe = w.clone()
                b_safe = b.clone() if torch.is_tensor(b) else b
                return (w_safe, b_safe)
        return res

    def _safe_uncast(offload_state):
        if (
            torch.is_grad_enabled()
            and guard.ckpt_fwd_depth == 0
            and offload_state is not None
            and isinstance(offload_state[1], torch.device)
        ):
            if state is not None and state.get("in_backward"):
                recompute_deferred.append(offload_state)
            else:
                deferred.append(offload_state)
            return
        orig_uncast(offload_state)

    comfy_ops.cast_bias_weight = _safe_cast
    mm.uncast_weights = _safe_uncast
    try:
        yield guard
    finally:
        comfy_ops.cast_bias_weight = orig_cast
        mm.uncast_weights = orig_uncast
        if recompute_deferred or deferred:
            cuda_devs = {
                st[1]
                for st in (*recompute_deferred, *deferred)
                if isinstance(st[1], torch.device) and st[1].type == "cuda"
            }
            for cdev in cuda_devs:
                try:
                    torch.cuda.current_stream(cdev).synchronize()
                except Exception:
                    pass
        for st in recompute_deferred:
            try:
                orig_uncast(st)
            except Exception:
                pass
        recompute_deferred.clear()
        for st in deferred:
            try:
                orig_uncast(st)
            except Exception:
                pass
        deferred.clear()
        if model_prefetch is not None and orig_make_prefetch is not None:
            model_prefetch.make_prefetch_queue = orig_make_prefetch
        if cli_args_obj is not None and prev_disable_compiler is not None:
            cli_args_obj.disable_comfy_compiler = prev_disable_compiler


def _should_isolate_clip(env_dynamic: bool) -> bool:
    """Decide whether to isolate CLIP prompt encoding in a short-lived subprocess.

    When DynamicVRAM (`comfy-aimdo`) is inactive (e.g. AMD ROCm, Windows without
    `comfy-aimdo`, or `DITQUANT_DISABLE_DYNAMIC_VRAM=1`), loading a large text
    encoder (8–18 GiB) in-process fragments the host heap before the DiT loads.
    Isolating CLIP in a subprocess guarantees 100% OS-level RAM/VRAM return.
    Override explicitly via `DITQUANT_PLAN_ISOLATE_CLIP=1|0`.
    """
    raw = os.environ.get("DITQUANT_PLAN_ISOLATE_CLIP", "").strip().lower()
    if raw in ("1", "true", "yes"):
        return True
    if raw in ("0", "false", "no"):
        return False
    return not env_dynamic


def _run_clip_encode_worker(spec_path: Path) -> int:
    """Isolated short-lived subprocess that encodes plan prompts and saves a `.pt` payload."""
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    comfyui = str(spec["comfyui"])
    clip_path = str(spec["clip"])
    clip_type = str(spec.get("clip_type") or "stable_diffusion")
    prompts_list = list(spec.get("prompts") or ())
    neg_text = str(spec.get("negative") or "")
    out_path = Path(spec["out_path"])

    with ComfyEnv(comfyui, dynamic=True) as env:
        import comfy.model_management as mm

        clip = env.load_clip(clip_path, clip_type)
        encoded_cache: dict[str, Any] = {}
        conds = []
        for p in prompts_list:
            if p not in encoded_cache:
                encoded_cache[p] = _to_plain_cpu(encode(clip, p))
            conds.append(encoded_cache[p])
        if neg_text not in encoded_cache:
            encoded_cache[neg_text] = _to_plain_cpu(encode(clip, neg_text))
        neg = encoded_cache[neg_text]
        encoded_cache.clear()
        if getattr(clip.patcher, "is_dynamic", lambda: False)():
            env.unload_clip(clip)
        else:
            _discard_non_dynamic_patcher(mm, clip.patcher)
        clip = None

    payload = {"conds": conds, "neg": neg}
    tmp_pt = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp_pt)
        torch.load(tmp_pt, map_location="cpu", weights_only=True)
        os.replace(tmp_pt, out_path)
    except Exception as exc:
        tmp_pt.unlink(missing_ok=True)
        print(
            f"[plan] isolated CLIP save skipped ({type(exc).__name__}: {exc}); "
            f"falling back to in-process CLIP",
            flush=True,
        )
    return 0


def _encode_prompts_subprocess(
    *,
    comfy_path: str | Path,
    clip_path: str,
    clip_type: str,
    prompts_list: list[str],
    neg_text: str,
) -> tuple[list[Any], Any] | None:
    """Encode prompts in a short-lived child process so CLIP host RAM returns to the OS."""
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"ditquant-plan-clip-{os.getpid()}-"))
    spec_path = tmp_dir / "clip_spec.json"
    out_path = tmp_dir / "encoded_conds.pt"
    spec = {
        "comfyui": str(comfy_path),
        "clip": str(clip_path),
        "clip_type": str(clip_type),
        "prompts": list(prompts_list),
        "negative": str(neg_text),
        "out_path": str(out_path),
    }
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    child_env = dict(os.environ)
    child_env["PYTHONUNBUFFERED"] = "1"
    child_env.setdefault("PYTHONUTF8", "1")
    if getattr(sys.flags, "no_user_site", 0):
        child_env.setdefault("PYTHONNOUSERSITE", "1")

    procs: list[subprocess.Popen[str]] = []
    tail: deque[str] = deque(maxlen=40)
    try:
        with sigterm_as_interrupt():
            proc = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--_encode-clip", str(spec_path)],
                **spawn_worker_popen_kwargs(_REPO, child_env),
            )
            procs.append(proc)
            assert proc.stdout is not None
            for raw in proc.stdout:
                tail.append(raw.rstrip("\r\n"))
            rc = proc.wait()
            procs.remove(proc)
        if rc != 0:
            joined = "\n".join(tail)
            raise RuntimeError(f"isolated CLIP encoder exited with code {rc}:\n{joined}")
        if not out_path.is_file():
            return None
        payload = torch.load(out_path, map_location="cpu", weights_only=True)
        return list(payload["conds"]), payload["neg"]
    except BaseException:
        terminate_workers(procs)
        raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Tensor-tree helpers for forward capture & autograd activation probing
# ---------------------------------------------------------------------------
def _clone_to_cpu(obj: Any) -> Any:
    if latmod.is_nested(obj):
        return latmod.apply_streams(obj, lambda t: t.detach().cpu())
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, tuple):
        return tuple(_clone_to_cpu(x) for x in obj)
    if isinstance(obj, list):
        return [_clone_to_cpu(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_to_cpu(v) for k, v in obj.items()}
    return obj


def _move_to_dev_grad_safe(obj: Any, device: torch.device) -> Any:
    """Move tensors (and NestedTensors) to *device* and `.clone()` outside inference_mode for autograd."""
    if latmod.is_nested(obj):
        return latmod.apply_streams(obj, lambda t: t.to(device=device).clone())
    if torch.is_tensor(obj):
        return obj.to(device=device).clone()
    if isinstance(obj, tuple):
        return tuple(_move_to_dev_grad_safe(x, device) for x in obj)
    if isinstance(obj, list):
        return [_move_to_dev_grad_safe(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_to_dev_grad_safe(v, device) for k, v in obj.items()}
    return obj


def _mark_floats_requires_grad(args: Any, kwargs: Any) -> tuple[Any, Any, bool]:
    """Attach `requires_grad_(True)` to every >=2D floating-point input tensor (latent + conditioning).

    Marking both the noisy latent (`x`) and text/pooled conditioning tensors (`context`, `y`)
    ensures cross-attention K/V projections (`k_proj(context)`, `v_proj(context)`) stay attached
    to the autograd graph while all model parameters keep `requires_grad=False` (zero weight grad VRAM).
    """
    marked = 0

    def _mark(obj: Any, min_ndim: int) -> Any:
        nonlocal marked
        if latmod.is_nested(obj):
            return latmod.apply_streams(obj, lambda t: _mark(t, min_ndim))
        if torch.is_tensor(obj) and obj.is_floating_point() and obj.ndim >= min_ndim:
            marked += 1
            return obj.detach().requires_grad_(True)
        if isinstance(obj, tuple):
            return tuple(_mark(x, min_ndim) for x in obj)
        if isinstance(obj, list):
            return [_mark(x, min_ndim) for x in obj]
        if isinstance(obj, dict):
            return {k: _mark(v, min_ndim) for k, v in obj.items()}
        return obj

    new_args = _mark(args, 2)
    new_kwargs = _mark(kwargs, 2)
    if marked == 0:
        new_args = _mark(args, 0)
        new_kwargs = _mark(kwargs, 0)
    return new_args, new_kwargs, marked > 0


def _hutchinson_loss(out: Any, gen: torch.Generator, dev: torch.device) -> torch.Tensor:
    """Rademacher Hutchinson projection loss across one tensor or all streams of a NestedTensor."""
    ot = out[0] if isinstance(out, (tuple, list)) else out
    parts = [t for t in latmod.streams(ot) if torch.is_tensor(t) and t.is_floating_point() and t.numel() > 0]
    if not parts:
        raise RuntimeError(f"diffusion_model returned no floating-point output tensor ({type(out).__name__})")
    terms = []
    for t in parts:
        rms = t.detach().float().pow(2).mean().sqrt().clamp(min=1e-6)
        v = torch.randint(0, 2, t.shape, device=dev, generator=gen, dtype=torch.float32) * 2.0 - 1.0
        terms.append(((t.float() / rms) * v).sum() / math.sqrt(t.numel()))
    return sum(terms) / math.sqrt(len(terms))


def _select_probe_indices(total: int, max_probes: int) -> list[int]:
    """Pick up to *max_probes* evenly spaced indices spanning [0, total - 1]."""
    if total <= 0:
        return []
    if max_probes <= 0 or total <= max_probes:
        return list(range(total))
    if max_probes == 1:
        return [total // 2]
    idxs = [round(i * (total - 1) / (max_probes - 1)) for i in range(max_probes)]
    return sorted(set(idxs))


_DIFF_CK_OPS: tuple[tuple[str, str], ...] = (
    ("apply_rope", "apply_rope"),
    ("apply_rope1", "apply_rope1"),
    ("apply_rope_", "apply_rope"),
    ("apply_rope1_", "apply_rope1"),
    ("apply_rope_split_half", "apply_rope_split_half"),
    ("apply_rope_split_half1", "apply_rope_split_half1"),
    ("apply_rope_split_half_", "apply_rope_split_half"),
    ("apply_rope_split_half1_", "apply_rope_split_half1"),
    ("rms_rope", "rms_rope"),
    ("rms_rope1", "rms_rope1"),
    ("rms_rope_", "rms_rope"),
    ("rms_rope1_", "rms_rope1"),
    ("rms_rope_split_half", "rms_rope_split_half"),
    ("rms_rope_split_half1", "rms_rope_split_half1"),
    ("rms_rope_split_half_", "rms_rope_split_half"),
    ("rms_rope_split_half1_", "rms_rope_split_half1"),
    ("rms_adaln", "rms_adaln"),
    ("rms_gated_residual", "rms_gated_residual"),
)


@contextmanager
def _differentiable_comfy_kitchen():
    """Temporarily route non-differentiable fused `comfy_kitchen` ops to pure-PyTorch eager ops.

    Many ComfyUI DiTs (Cosmos/Anima, Flux, Qwen-Image, Lumina, MOSS, etc.) call
    `comfy_kitchen.rms_rope*` / `rms_adaln` / `rms_gated_residual` custom ops that
    register no autograd formula. Swapping them to `comfy_kitchen.backends.eager`
    strictly during the backward Fisher pass makes every architecture differentiable
    without modifying ComfyUI and restores the fused ops immediately afterward.
    """
    saved: list[tuple[Any, str, Any]] = []
    try:
        import comfy_kitchen as ck
        import comfy_kitchen.backends.eager as ck_eager
    except ImportError:
        yield
        return
    try:
        for attr, eager_attr in _DIFF_CK_OPS:
            fn = getattr(ck_eager, eager_attr, None)
            if fn is not None and hasattr(ck, attr):
                saved.append((ck, attr, getattr(ck, attr)))
                setattr(ck, attr, fn)
        yield
    finally:
        for mod, attr, orig in reversed(saved):
            setattr(mod, attr, orig)


def _find_checkpointable_blocks(dm: torch.nn.Module) -> list[torch.nn.Module]:
    """Find repeated transformer block modules (`ModuleList`/`ModuleDict`) for OOM grad-checkpointing."""
    blocks: list[torch.nn.Module] = []
    for mod in dm.modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) >= 4:
            first = mod[0]
            n_lin = sum(
                1 for sub in first.modules()
                if getattr(sub, "weight", None) is not None
                and torch.is_tensor(sub.weight)
                and sub.weight.ndim == 2
            )
            if n_lin >= 2:
                blocks.extend(list(mod))
        elif isinstance(mod, torch.nn.ModuleDict) and len(mod) >= 4 and all(k.isdigit() for k in mod.keys()):
            first = next(iter(mod.values()))
            n_lin = sum(
                1 for sub in first.modules()
                if getattr(sub, "weight", None) is not None
                and torch.is_tensor(sub.weight)
                and sub.weight.ndim == 2
            )
            if n_lin >= 2:
                blocks.extend(mod[k] for k in sorted(mod.keys(), key=int))
    return blocks


# ---------------------------------------------------------------------------
# Step 1: Real ComfyUI per-shape latency microbenchmark (incl. fused ops)
# ---------------------------------------------------------------------------
_GATED_FUSED_ACTS = frozenset({"situ", "swiglu"})
_KNOWN_FUSED_ACTS = frozenset({"situ", "swiglu", "gelu_tanh", "rms_norm"})

ShapeCallKey = tuple[int, int, int] | tuple[int, int, int, str]


def _make_fused_tag(
    input_act: str | None,
    *,
    has_act_weight: bool = False,
    has_residual: bool = False,
) -> str:
    """Encode a `comfy.ops.linear_input_act` call contract into a canonical sortable tag."""
    parts: list[str] = []
    act = str(input_act) if input_act is not None else None
    if act is not None:
        if act not in _KNOWN_FUSED_ACTS:
            # Unknown activation: cannot safely synthesize its input width (K vs 2K).
            return ""
        parts.append(act)
        if act == "rms_norm" and has_act_weight:
            parts.append("w")
    if has_residual:
        parts.append("res")
    return "+".join(parts)


def _parse_fused_tag(tag: str) -> tuple[str | None, bool, bool]:
    """Decode `_make_fused_tag()` back into `(input_act, has_act_weight, has_residual)`."""
    if not tag:
        return None, False, False
    tokens = tag.split("+")
    has_residual = "res" in tokens
    has_act_weight = "w" in tokens
    input_act = next((t for t in tokens if t in _KNOWN_FUSED_ACTS), None)
    return input_act, bool(input_act == "rms_norm" and has_act_weight), has_residual


def _unpack_shape_key(sh: ShapeCallKey) -> tuple[int, int, int, str]:
    if len(sh) == 4:
        return int(sh[0]), int(sh[1]), int(sh[2]), str(sh[3])
    return int(sh[0]), int(sh[1]), int(sh[2]), ""


def _format_shape_key(sh: ShapeCallKey) -> str:
    m, n, k, fused = _unpack_shape_key(sh)
    return f"{m}x{k}->{n}[{fused}]" if fused else f"{m}x{k}->{n}"


@contextmanager
def _intercept_linear_input_act(comfy_ops, active_map: dict[int, str]):
    """Temporarily record active `comfy.ops.linear_input_act` calls per module id during shape capture."""
    orig = getattr(comfy_ops, "linear_input_act", None)
    if orig is None:
        yield
        return

    def _wrapped(
        linear,
        x,
        input_act,
        act_weight=None,
        act_eps=0.0,
        residual=None,
        residual_scale=None,
    ):
        tag = _make_fused_tag(
            input_act,
            has_act_weight=act_weight is not None,
            has_residual=residual is not None,
        )
        key = id(linear)
        prev = active_map.get(key)
        if tag:
            active_map[key] = tag
        try:
            return orig(
                linear,
                x,
                input_act,
                act_weight=act_weight,
                act_eps=act_eps,
                residual=residual,
                residual_scale=residual_scale,
            )
        finally:
            if prev is None:
                active_map.pop(key, None)
            else:
                active_map[key] = prev

    comfy_ops.linear_input_act = _wrapped
    try:
        yield
    finally:
        comfy_ops.linear_input_act = orig


def _fmt_specs(*, use_nvfp4_input_scale: bool) -> dict[str, tuple[str, dict[str, Any]]]:
    return {
        "bf16": ("bf16", {}),
        "int8_tensorwise": ("int8_tensorwise", {"convrot": True, "convrot_groupsize": 256}),
        "convrot_w4a4": ("convrot_w4a4", {"convrot_groupsize": 256}),
        "nvfp4": ("nvfp4", {"input_scale": 1.25} if use_nvfp4_input_scale else {}),
    }


def _estimate_format_bpw(fmt: str, n: int, k: int, orig_bits: float = 16.0) -> float:
    """Analytical storage bits/weight matching `ditquant.metrics.storage_bits` without quantizing."""
    numel = max(1, int(n) * int(k))
    if fmt == "bf16":
        return float(orig_bits)
    if fmt == "int8_tensorwise":
        total_bytes = int(n) * int(k) + int(n) * 4
        return round(8.0 * total_bytes / numel, 4)
    if fmt == "convrot_w4a4":
        total_bytes = int(n) * (int(k) // 2) + int(n) * 4
        return round(8.0 * total_bytes / numel, 4)
    if fmt == "nvfp4":
        n_pad = ((int(n) + 15) // 16) * 16
        k_pad = ((int(k) + 15) // 16) * 16
        total_bytes = n_pad * (k_pad // 2) + n_pad * (k_pad // 16) + 4
        return round(8.0 * total_bytes / numel, 4)
    return float(orig_bits)


@torch.no_grad()
def _convrot_w4a4_uses_int4_activations(device: torch.device) -> bool:
    """Empirically detect whether `convrot_w4a4` runs true W4A4 (int4 activations) on *device*.

    NVIDIA Ampere/Ada/Turing (SM 7.5–8.x) and AMD RDNA 3/4 (HIP WMMA) quantize
    activations to per-row signed INT4 (`-7..7`), whereas Hopper/Blackwell
    automatically fall back to W4A8 (`linear_dtype='int8'`). Probing the live
    `comfy_kitchen` kernel directly stays accurate across CUDA, ROCm, and
    future backend updates without fragile architecture tables.
    """
    if device.type != "cuda":
        return True
    try:
        import comfy_kitchen.tensor.convrot_w4a4 as ck_w4

        gen = torch.Generator(device="cpu").manual_seed(0)
        w = (torch.randn((64, 256), generator=gen, dtype=torch.float32) * 0.04).to(
            device=device, dtype=torch.bfloat16
        ).contiguous()
        x = (torch.randn((64, 256), generator=gen, dtype=torch.float32) * 0.5).to(
            device=device, dtype=torch.bfloat16
        ).contiguous()
        x[:, :4] *= 10.0
        qt = get_qt("convrot_w4a4")
        q = qt.quantize(
            w,
            QuantContext(scale="amax", algorithm="rtn", options={"convrot_groupsize": 256}),
            orig_dtype=torch.bfloat16,
        )
        qw, ws = ck_w4.TensorCoreConvRotW4A4Layout.get_plain_tensors(q)
        y_w4a16 = x.float() @ q.dequantize().float().T
        y_i4 = ck_w4.convrot_w4a4_linear(
            x, qw, ws, convrot_groupsize=256, linear_dtype="int4"
        ).float()
        y_i8 = ck_w4.convrot_w4a4_linear(
            x, qw, ws, convrot_groupsize=256, linear_dtype="int8"
        ).float()
        err_i4 = float((y_w4a16 - y_i4).pow(2).mean().item())
        err_i8 = float((y_w4a16 - y_i8).pow(2).mean().item())
        max_diff = float((y_i4 - y_i8).abs().max().item())
        return bool(err_i4 > 4.0 * max(err_i8, 1e-12) and max_diff > 1e-4)
    except Exception:
        return False


@torch.no_grad()
def _convrot_w4_act_err(
    x2d: torch.Tensor,
    convrot_groupsize: int = 256,
    *,
    chunk_rows: int = 4096,
) -> torch.Tensor | None:
    """Per-token mean-squared rotated-basis INT4 activation quantization error `[K]` on CPU.

    Matches `convrot_w4a4_linear(..., linear_dtype='int4')`: rotates `x` by the
    symmetric Hadamard block `H_rot`, quantizes each row with a single signed
    INT4 scale `amax(|x_rot|) / 7`, and returns `E_token[(x_rot_q - x_rot)^2]`.
    """
    if x2d.ndim != 2 or x2d.shape[0] <= 0 or x2d.shape[1] <= 0:
        return None
    m, k = x2d.shape
    if k % convrot_groupsize != 0:
        return None
    acc = torch.zeros((k,), dtype=torch.float64, device="cpu")
    for i0 in range(0, m, chunk_rows):
        chunk = x2d[i0 : i0 + chunk_rows]
        x_rot = rotate_weight(chunk, convrot_groupsize)
        s_row = x_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10) / 7.0
        x_q = (x_rot / s_row).round().clamp_(-7.0, 7.0) * s_row
        err = (x_q - x_rot).pow_(2).sum(dim=0, dtype=torch.float64).cpu()
        acc.add_(err)
    return acc / float(m)


@torch.no_grad()
def _nvfp4_act_err(
    x2d: torch.Tensor,
    *,
    scale_mult: float = 1.0,
    chunk_rows: int = 2048,
) -> torch.Tensor | None:
    """Per-token mean-squared NVFP4 E2M1 activation quantization error `[K]` on CPU.

    Matches `TensorCoreNVFP4Layout` runtime activation quantization: per-tensor
    FP32 scale `scale_mult * amax(|x|) / (6 * 448)`, per-16-element FP8 E4M3FN
    block scales, and exact FP4 E2M1 rounding (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`).
    """
    if x2d.ndim != 2 or x2d.shape[0] <= 0 or x2d.shape[1] <= 0 or x2d.shape[1] % 16 != 0:
        return None
    m, k = x2d.shape
    amax = float(x2d.abs().amax().item())
    if not math.isfinite(amax) or amax <= 0.0:
        return torch.zeros((k,), dtype=torch.float64, device="cpu")
    g_scale = max(amax * float(scale_mult), 1e-12) / (6.0 * 448.0)
    acc = torch.zeros((k,), dtype=torch.float64, device="cpu")
    for i0 in range(0, m, chunk_rows):
        xf = x2d[i0 : i0 + chunk_rows].float()
        xg = xf.view(-1, k // 16, 16)
        blk_amax = xg.abs().amax(dim=-1, keepdim=True)
        blk_s_fp8 = (blk_amax / (6.0 * g_scale)).clamp(max=448.0).to(torch.float8_e4m3fn).float()
        eff_s = (blk_s_fp8 * g_scale).clamp(min=1e-30)
        v = (xg / eff_s).clamp(-6.0, 6.0)
        av = v.abs()
        q_abs = torch.where(
            av < 2.0,
            (av * 2.0).round() * 0.5,
            torch.where(
                av < 4.0,
                av.round(),
                torch.where(av < 5.0, torch.full_like(av, 4.0), torch.full_like(av, 6.0)),
            ),
        )
        vq = torch.where(blk_s_fp8 > 0.0, q_abs * v.sign() * eff_s, torch.zeros_like(xg))
        err = (vq - xg).reshape(-1, k).pow_(2).sum(dim=0, dtype=torch.float64).cpu()
        acc.add_(err)
    return acc / float(m)


def _score_layer_format(
    w_fp32: torch.Tensor,
    wq_fp32: torch.Tensor,
    om: torch.Tensor,
    ain: torch.Tensor,
    H: torch.Tensor | None = None,
    *,
    act_err_rot: torch.Tensor | None = None,
    convrot_groupsize: int | None = None,
    act_err_plain: torch.Tensor | None = None,
) -> float:
    """Compute 1-Backward Fisher output perturbation `sum_n om[n] * E_token[Δy_n^2]`.

    Rescales bundle `H` (`sum X^T X`) to per-token scale via `tr(ain) / tr(H)` so
    weight error is commensurable across layers with different token counts and
    with per-token activation quantization noise (`act_err_rot` for rotated W4A4
    or `act_err_plain` for NVFP4 E2M1 activations).
    """
    d = w_fp32 - wq_fp32
    if H is not None:
        tr_h = float(H.diagonal().sum(dtype=torch.float64).item())
        tr_a = float(ain.sum(dtype=torch.float64).item())
        scale_h = (tr_a / tr_h) if (tr_h > 0.0 and tr_a > 0.0) else 1.0
        if hasattr(H, "matmul_right"):
            row_err = ((d * H.matmul_right(d)) * scale_h).sum(dim=1).clamp(min=0.0)
        else:
            H_tok = (H * scale_h) if scale_h != 1.0 else H
            row_err = (d * (d @ H_tok)).sum(dim=1).clamp(min=0.0)
    else:
        row_err = (d.pow(2) * ain[None, :]).sum(dim=1)
    if act_err_rot is not None and convrot_groupsize is not None and wq_fp32.shape[1] % convrot_groupsize == 0:
        wq_rot = rotate_weight(wq_fp32, convrot_groupsize)
        ae = act_err_rot.to(device=wq_rot.device, dtype=torch.float32)
        row_err = row_err + (wq_rot.pow(2) * ae[None, :]).sum(dim=1)
    if act_err_plain is not None and act_err_plain.numel() == wq_fp32.shape[1]:
        ae = act_err_plain.to(device=wq_fp32.device, dtype=torch.float32)
        row_err = row_err + (wq_fp32.pow(2) * ae[None, :]).sum(dim=1)
    return float((om * row_err).sum(dtype=torch.float64).item())


def _build_comfy_linear(
    ops_cls,
    fmt_key: str,
    n: int,
    k: int,
    device: torch.device,
    specs: dict[str, tuple[str, dict[str, Any]]],
):
    pol, opts = specs[fmt_key]
    torch.manual_seed(42)
    w = (torch.randn((n, k), device=device, dtype=torch.bfloat16) * 0.04).contiguous()
    lin = ops_cls.Linear(k, n, bias=False, device="cpu", dtype=torch.bfloat16)
    if pol == "bf16":
        lin.weight = torch.nn.Parameter(w.to(device=device, dtype=torch.bfloat16), requires_grad=False)
        return lin
    qt = get_qt(pol)
    ctx = QuantContext(scale="amax", algorithm="rtn", options=dict(opts))
    qt.check(ctx)
    if not qt.supports_shape(n, k, ctx):
        raise ValueError(f"unsupported shape ({n}, {k}) for {fmt_key}")
    q = qt.quantize(w, ctx, orig_dtype=torch.bfloat16)
    sd = {sk: sv.to(device="cpu") for sk, sv in qt.state_dict(q, "weight").items()}
    if opts.get("input_scale"):
        sd["input_scale"] = torch.tensor(0.05, dtype=torch.float32)
    cq = qt.comfy_conf(q)
    sd["comfy_quant"] = torch.tensor(
        list(json.dumps(cq, separators=(",", ":")).encode("utf-8")),
        dtype=torch.uint8,
    )
    lin.load_state_dict(sd, strict=False)
    lin.to(device=device)
    if hasattr(lin, "weight") and lin.weight is not None and lin.weight.device != device:
        lin.weight = torch.nn.Parameter(lin.weight.to(device), requires_grad=False)
    return lin


@torch.inference_mode()
def _time_linear_ms(
    lin,
    m: int,
    k: int,
    device: torch.device,
    warmup: int = 6,
    iters: int = 25,
    *,
    n: int | None = None,
    fused_tag: str = "",
    comfy_ops=None,
) -> float:
    """Measure pipelined per-call wall-clock latency (ms), capturing GPU compute + dispatch overhead.

    When *fused_tag* is non-empty and *comfy_ops* provides ``linear_input_act``,
    benchmarks the real ComfyUI ``linear_input_act`` dispatch (fused INT8/W4A8
    activation kernels vs eager activation + fallback for NVFP4/BF16).
    """
    use_fused = bool(fused_tag and comfy_ops is not None and hasattr(comfy_ops, "linear_input_act"))
    if use_fused:
        input_act, has_act_weight, has_residual = _parse_fused_tag(fused_tag)
        x_k = (2 * k) if input_act in _GATED_FUSED_ACTS else k
        x = (torch.randn((1, m, x_k), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        act_weight = (
            torch.ones((k,), device=device, dtype=torch.bfloat16)
            if (input_act == "rms_norm" and has_act_weight)
            else None
        )
        act_eps = 1e-6 if input_act == "rms_norm" else 0.0
        out_n = int(n) if n is not None else int(getattr(lin, "out_features", k))
        residual = (
            (torch.randn((1, m, out_n), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
            if has_residual
            else None
        )
        residual_scale = (
            torch.ones((out_n,), device=device, dtype=torch.bfloat16)
            if has_residual
            else None
        )

        def _call():
            return comfy_ops.linear_input_act(
                lin,
                x,
                input_act,
                act_weight=act_weight,
                act_eps=act_eps,
                residual=residual,
                residual_scale=residual_scale,
            )
    else:
        x = (torch.randn((1, m, k), device=device, dtype=torch.bfloat16) * 0.5).contiguous()

        def _call():
            return lin(x)

    out = _call()
    if not torch.isfinite(out).all():
        raise RuntimeError("non-finite output")
    for _ in range(warmup):
        out = _call()
    torch.cuda.synchronize(device)
    n_trials = 5
    per_trial = max(1, (iters + n_trials - 1) // n_trials)
    trials: list[float] = []
    for _ in range(n_trials):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(per_trial):
            out = _call()
        torch.cuda.synchronize(device)
        trials.append((time.perf_counter() - t0) * 1000.0 / per_trial)
    return float(statistics.median(trials))


def benchmark_unique_shapes(
    unique_shapes: set[ShapeCallKey],
    candidate_formats: list[str],
    device: torch.device,
    *,
    specs: dict[str, tuple[str, dict[str, Any]]],
    warmup: int = 6,
    iters: int = 25,
) -> dict[ShapeCallKey, dict[str, float | None]]:
    """Measure median latency (ms) for each unique `(M, N, K[, fused_tag])` across *candidate_formats*."""
    import comfy.ops as comfy_ops

    ops_cls = comfy_ops.mixed_precision_ops()
    out: dict[ShapeCallKey, dict[str, float | None]] = {}
    for sh in sorted(unique_shapes, key=_unpack_shape_key):
        m, n, k, fused_tag = _unpack_shape_key(sh)
        row: dict[str, float | None] = {}
        for fmt in candidate_formats:
            try:
                lin = _build_comfy_linear(ops_cls, fmt, n, k, device, specs)
                row[fmt] = round(
                    _time_linear_ms(
                        lin,
                        m,
                        k,
                        device,
                        warmup=warmup,
                        iters=iters,
                        n=n,
                        fused_tag=fused_tag,
                        comfy_ops=comfy_ops,
                    ),
                    4,
                )
                del lin
            except Exception:
                row[fmt] = None
            torch.cuda.empty_cache()
        out[sh] = row
    return out


# ---------------------------------------------------------------------------
# Step 2: Dual-profile latency + Fisher sensitivity allocator (pure logic)
# ---------------------------------------------------------------------------
def select_fastest_4bit_format(
    rows: list[dict[str, Any]],
    *,
    nvfp4_fast_matmul: bool,
    convrot_w4a4_int4_act: bool = False,
) -> tuple[str | None, str]:
    """Choose the best hardware-accelerated 4-bit format for this GPU and model.

    Returns ``(format_name | None, reason_note)``. A 4-bit format is only eligible
    if it actually beats ``int8_tensorwise`` (and ``bf16``) in measured latency on
    at least one quantizable layer shape (and for ``nvfp4``, ``supports_fast_matmul()``
    is True).
    """
    candidates: list[str] = []
    if nvfp4_fast_matmul:
        candidates.append("nvfp4")
    candidates.append("convrot_w4a4")

    best_fmt: str | None = None
    best_total_ms = float("inf")
    int8_bf16_ms = sum(
        min(v for f, v in r["ms"].items() if f in ("int8_tensorwise", "bf16") and v is not None)
        for r in rows
        if any(r["ms"].get(f) is not None for f in ("int8_tensorwise", "bf16"))
    )

    for fmt in candidates:
        wins = 0
        tot = 0.0
        for r in rows:
            m_f = r["ms"].get(fmt)
            m_i8 = r["ms"].get("int8_tensorwise")
            m_bf = r["ms"].get("bf16")
            avail = [v for v in (m_f, m_i8, m_bf) if v is not None]
            if not avail:
                continue
            tot += min(avail)
            if (
                m_f is not None
                and m_i8 is not None
                and m_f < m_i8 - 1e-3
                and (m_bf is None or m_f < m_bf - 1e-3)
            ):
                wins += 1
        if wins > 0 and tot < best_total_ms - 1e-3:
            best_total_ms = tot
            best_fmt = fmt

    if best_fmt is None:
        return None, (
            "no 4-bit format beat int8_tensorwise on any layer shape on this GPU; "
            "falling back to int8_tensorwise + bf16"
        )
    if best_fmt == "nvfp4":
        return "nvfp4", (
            f"selected nvfp4 (native fast_matmul, peak GEMM {best_total_ms:.1f} ms "
            f"vs int8+bf16 {int8_bf16_ms:.1f} ms)"
        )
    if convrot_w4a4_int4_act:
        return "convrot_w4a4", (
            f"selected convrot_w4a4 (native W4A4 int4 activations, scored with 4-bit activation error; "
            f"peak GEMM {best_total_ms:.1f} ms vs int8+bf16 {int8_bf16_ms:.1f} ms; "
            f"set options.linear_dtype: int8 for W4A8 or use quality profile if artifacts appear)"
        )
    return "convrot_w4a4", (
        f"selected convrot_w4a4 (nvfp4 fast_matmul={nvfp4_fast_matmul}, W4A8 runtime fallback; "
        f"peak GEMM {best_total_ms:.1f} ms vs int8+bf16 {int8_bf16_ms:.1f} ms)"
    )


def allocate_profile(
    rows: list[dict[str, Any]],
    *,
    profile: str,
    max_slowdown: float = 0.05,
    nvfp4_fast_matmul: bool = False,
    convrot_w4a4_int4_act: bool = False,
    target_bpw: float | None = None,
    max_vram_gb: float | None = None,
    non_quant_bytes: int = 0,
    free_eps_ms: float = 1e-3,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Allocate per-layer formats for ``profile`` in ``{'quality', 'speed'}``.

    Each entry in *rows* must contain:
      - ``layer``: str
      - ``numel``: int
      - ``bits``: dict[fmt -> float | None]
      - ``ms``: dict[fmt -> float | None]
      - ``score``: dict[fmt -> float | None]   (lower is better; ``bf16`` == 0.0)
    """
    if profile not in ("quality", "speed"):
        raise ValueError(f"unknown profile {profile!r} (expected 'quality' or 'speed')")
    if max_slowdown < 0.0:
        raise ValueError(f"max_slowdown must be >= 0, got {max_slowdown}")

    low4_note = ""
    if profile == "quality":
        ladder = ["int8_tensorwise", "bf16"]
        low4_fmt = None
    else:
        low4_fmt, low4_note = select_fastest_4bit_format(
            rows,
            nvfp4_fast_matmul=nvfp4_fast_matmul,
            convrot_w4a4_int4_act=convrot_w4a4_int4_act,
        )
        ladder = [low4_fmt, "int8_tensorwise", "bf16"] if low4_fmt else ["int8_tensorwise", "bf16"]

    by_name = {r["layer"]: r for r in rows}
    total_params = sum(int(r["numel"]) for r in rows)

    def _supported(r: dict[str, Any], fmt: str) -> bool:
        return (
            r["ms"].get(fmt) is not None
            and r["bits"].get(fmt) is not None
            and r["score"].get(fmt) is not None
        )

    # Step 1: Free-speed baseline — for each layer, pick the highest-precision format
    # in *ladder* whose measured latency is within *free_eps_ms* of the minimum latency
    # across *ladder* (handles non-monotonic ladders like R9700 cross_kv: w4a4 < int8, bf16 < w4a4).
    idx_map: dict[str, int] = {}
    free_promoted: dict[str, int] = defaultdict(int)
    for r in rows:
        avail = [i for i, f in enumerate(ladder) if _supported(r, f)]
        if not avail:
            idx_map[r["layer"]] = len(ladder) - 1  # bf16 fallback
            continue
        min_ms = min(float(r["ms"][ladder[i]]) for i in avail)
        best_i = max(i for i in avail if float(r["ms"][ladder[i]]) <= min_ms + free_eps_ms)
        idx_map[r["layer"]] = best_i
        if best_i > avail[0]:
            free_promoted[f"{ladder[avail[0]]}->{ladder[best_i]}"] += 1

    def _sum_ms(imap: dict[str, int]) -> float:
        return sum(float(by_name[n]["ms"][ladder[i]]) for n, i in imap.items())

    def _sum_bits(imap: dict[str, int]) -> float:
        return sum(int(by_name[n]["numel"]) * float(by_name[n]["bits"][ladder[i]]) for n, i in imap.items())

    base_fast_ms = _sum_ms(idx_map)
    used_ms = base_fast_ms
    used_bits = _sum_bits(idx_map)

    budget_ms = base_fast_ms * (1.0 + float(max_slowdown))
    budget_bits = float("inf")
    if target_bpw is not None:
        budget_bits = min(budget_bits, float(target_bpw) * float(total_params))
    if max_vram_gb is not None:
        avail_quant_bytes = max(0.0, float(max_vram_gb) * (1024 ** 3) - float(non_quant_bytes))
        budget_bits = min(budget_bits, avail_quant_bytes * 8.0)

    # Feasibility pass: if Step 1's free-speed promotions already exceed an
    # explicit `--target-bpw` / `--max-vram-gb` cap, demote layers with the
    # smallest Fisher loss increase per bit saved until the bit budget holds.
    if used_bits > budget_bits + 1e-6:
        dem_heap: list[tuple[float, str, int]] = []

        def _push_demote(name: str, cur_i: int) -> None:
            r = by_name[name]
            cur_f = ladder[cur_i]
            cur_bits = float(r["bits"][cur_f])
            cur_score = float(r["score"][cur_f])
            best_cand: tuple[float, int] | None = None
            for prev_i in range(cur_i - 1, -1, -1):
                if not _supported(r, ladder[prev_i]):
                    continue
                pf = ladder[prev_i]
                saved_bits = int(r["numel"]) * (cur_bits - float(r["bits"][pf]))
                if saved_bits <= 0.0:
                    continue
                dloss = max(0.0, float(r["score"][pf]) - cur_score)
                cost = dloss / saved_bits
                if best_cand is None or cost < best_cand[0]:
                    best_cand = (cost, prev_i)
            if best_cand is not None:
                heapq.heappush(dem_heap, (best_cand[0], name, best_cand[1]))

        for r in rows:
            _push_demote(r["layer"], idx_map[r["layer"]])

        while used_bits > budget_bits + 1e-6 and dem_heap:
            _, name, prev_i = heapq.heappop(dem_heap)
            cur_i = idx_map[name]
            if prev_i >= cur_i:
                continue
            r = by_name[name]
            f0, f1 = ladder[cur_i], ladder[prev_i]
            used_ms += float(r["ms"][f1]) - float(r["ms"][f0])
            used_bits += int(r["numel"]) * (float(r["bits"][f1]) - float(r["bits"][f0]))
            idx_map[name] = prev_i
            _push_demote(name, prev_i)

        # Recompute free_promoted counts against the feasible baseline and ensure
        # Step 2's latency budget reflects any slowdown incurred by demoting
        # non-monotonic layers (e.g., bf16 faster than 4-bit).
        free_promoted = defaultdict(int)
        for r in rows:
            avail = [i for i, f in enumerate(ladder) if _supported(r, f)]
            if avail and idx_map[r["layer"]] > avail[0]:
                free_promoted[f"{ladder[avail[0]]}->{ladder[idx_map[r['layer']]]}"] += 1
        budget_ms = max(budget_ms, used_ms * (1.0 + float(max_slowdown)))

    # Step 2: Sensitivity-guided promotion within latency (+ optional bit/VRAM) budget.
    # Prioritized by marginal Fisher-error reduction per added millisecond (ΔS / Δms).
    heap: list[tuple[float, str, int]] = []

    def _push_next(name: str, cur_i: int) -> None:
        r = by_name[name]
        f0 = ladder[cur_i]
        s0 = float(r["score"][f0])
        m0 = float(r["ms"][f0])
        for nxt_i in range(cur_i + 1, len(ladder)):
            f1 = ladder[nxt_i]
            if not _supported(r, f1):
                continue
            dgain = s0 - float(r["score"][f1])
            if dgain <= 0.0:
                continue
            dms = max(float(r["ms"][f1]) - m0, 1e-4)
            heapq.heappush(heap, (-(dgain / dms), name, nxt_i))
            return

    for r in rows:
        _push_next(r["layer"], idx_map[r["layer"]])

    sens_promoted: dict[str, int] = defaultdict(int)
    while heap:
        _, name, nxt_i = heapq.heappop(heap)
        cur_i = idx_map[name]
        if nxt_i <= cur_i:
            continue
        r = by_name[name]
        f0, f1 = ladder[cur_i], ladder[nxt_i]
        dms = max(0.0, float(r["ms"][f1]) - float(r["ms"][f0]))
        dbits = int(r["numel"]) * (float(r["bits"][f1]) - float(r["bits"][f0]))
        if used_ms + dms <= budget_ms + 1e-6 and used_bits + dbits <= budget_bits + 1e-6:
            idx_map[name] = nxt_i
            used_ms += dms
            used_bits += dbits
            sens_promoted[f"{f0}->{f1}"] += 1
            _push_next(name, nxt_i)

    alloc = {name: ladder[i] for name, i in idx_map.items()}

    def _uniform_ms(fmt: str) -> float | None:
        if rows and all(r["ms"].get(fmt) is not None for r in rows):
            return round(sum(float(r["ms"][fmt]) for r in rows), 2)
        return None

    bf16_ms = _uniform_ms("bf16")
    int8_ms = _uniform_ms("int8_tensorwise")
    low4_ms = _uniform_ms(low4_fmt) if low4_fmt else None

    hist: dict[str, int] = defaultdict(int)
    for f in alloc.values():
        hist[f] += 1
    quant_bytes = used_bits / 8.0
    est_file_gib = (quant_bytes + non_quant_bytes) / (1024 ** 3)
    achieved_bpw = used_bits / total_params if total_params else 0.0

    summary = {
        "profile": profile,
        "ladder": ladder,
        "low4_format": low4_fmt,
        "low4_note": low4_note,
        "max_slowdown": float(max_slowdown),
        "num_layers": len(rows),
        "total_quant_params": total_params,
        "achieved_quant_bpw": round(achieved_bpw, 3),
        "est_file_gib": round(est_file_gib, 2),
        "histogram": dict(hist),
        "free_promoted": dict(free_promoted),
        "sensitivity_promoted": dict(sens_promoted),
        "pred_gemm_ms": {
            "planned": round(used_ms, 2),
            "peak_free_speed": round(base_fast_ms, 2),
            "bf16": bf16_ms,
            "int8_tensorwise": int8_ms,
            **({low4_fmt: low4_ms} if low4_fmt and low4_ms is not None else {}),
            "speedup_vs_bf16": round(bf16_ms / used_ms, 3) if (bf16_ms and used_ms > 0) else None,
            "slowdown_vs_peak_pct": (
                round(100.0 * (used_ms - base_fast_ms) / base_fast_ms, 2) if base_fast_ms > 0 else 0.0
            ),
            "ratio_vs_int8": round(used_ms / int8_ms, 3) if (int8_ms and int8_ms > 0) else None,
        },
    }
    return alloc, summary


# ---------------------------------------------------------------------------
# Step 3: Compact, validated YAML config emission
# ---------------------------------------------------------------------------
def _role_suffix(layer: str) -> str:
    """Extract architecture-agnostic role suffix after the block index.

    e.g. ``net.blocks.0.self_attn.q_proj`` -> ``self_attn.q_proj``
         ``layers.12.proj.ffn_down`` -> ``proj.ffn_down``
    """
    parts = layer.split(".")
    for i, part in enumerate(parts[:-1]):
        if part.isdigit():
            return ".".join(parts[i + 1 :])
    return parts[-1]


def _block_prefix(layer: str) -> str | None:
    """Extract enclosing indexed block prefix with trailing dot, e.g. ``layers.0.``."""
    parts = layer.split(".")
    for i, part in enumerate(parts[:-1]):
        if part.isdigit():
            return ".".join(parts[: i + 1]) + "."
    return None


def _nat_key(text: str) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", text)]


def _portable_prompts_path(prompts_path: str | None) -> str | None:
    """Normalize a prompt file path to a portable repo-relative POSIX path when possible."""
    if not prompts_path:
        return None
    raw = str(prompts_path).strip()
    if not raw:
        return None
    p = Path(raw)
    try:
        resolved = p.resolve() if p.is_absolute() else (_REPO / p).resolve()
    except OSError:
        resolved = p
    try:
        return resolved.relative_to(_REPO.resolve()).as_posix()
    except ValueError:
        pass
    user_env = os.environ.get("DITQUANT_USER_DIR", "").strip()
    if user_env:
        try:
            u_prompts = Path(user_env).expanduser().resolve() / "prompts"
            rel_u = resolved.relative_to(u_prompts).as_posix()
            return f"user/prompts/{rel_u}"
        except (OSError, ValueError):
            pass
    return raw.replace("\\", "/").removeprefix("./")


def _compact_match_list(
    selected: set[str],
    remaining_layers: set[str],
    *,
    avoid_extra: set[str] | None = None,
) -> list[str]:
    """Collapse full role groups and full blocks into concise patterns; guarantee zero false matches.

    A substring pattern ``p`` is emitted only when it matches zero layers in
    ``(remaining_layers - selected) | avoid_extra``. If even a full layer name is a
    substring of another layer in ``forbidden``, an anchored inline regex ``/...$/``
    is emitted so every layer resolves deterministically.
    """
    forbidden = (remaining_layers - selected) | (avoid_extra or set())
    patterns: list[str] = []
    covered: set[str] = set()

    # 1. Collapse complete role suffixes (e.g. cross_attn.k_proj, proj.ffn_down)
    roles = sorted({_role_suffix(ln) for ln in selected})
    for role in roles:
        if any(role in f for f in forbidden):
            continue
        matched = {ln for ln in selected if role in ln}
        if len(matched) >= 2 and not (matched <= covered):
            patterns.append(role)
            covered |= matched

    # 2. Collapse complete blocks (e.g. layers.0., net.blocks.0.) when >= 2 uncovered layers
    rem_after_roles = selected - covered
    blk_groups: dict[str, set[str]] = defaultdict(set)
    for ln in rem_after_roles:
        bp = _block_prefix(ln)
        if bp:
            blk_groups[bp].add(ln)
    for bp in sorted(blk_groups, key=_nat_key):
        if len(blk_groups[bp]) < 2:
            continue
        if any(bp in f for f in forbidden):
            continue
        patterns.append(bp)
        covered |= blk_groups[bp]

    # 3. Emit remaining individual layers safely (shortening model.diffusion_model. if unambiguous)
    for ln in sorted(selected - covered, key=_nat_key):
        short = ln.removeprefix("model.diffusion_model.")
        cand = short if (short != ln and not any(short in f for f in forbidden)) else ln
        if any(cand in f for f in forbidden):
            patterns.append(f"/{re.escape(ln)}$/")
        else:
            patterns.append(cand)
    return patterns


def _resolve_plan_prompts(
    prompts_arg: str | None,
    *,
    frames: int | None = None,
    clip_type: str | None = None,
) -> str | None:
    """Auto-select a built-in video prompt preset when probing video models without explicit --prompts."""
    if prompts_arg:
        return prompts_arg
    if frames is None or int(frames) < 2:
        return None
    ct = (clip_type or "").strip().lower()
    candidates = (
        ("prompts/minimax-h3-default-32.txt", "prompts/video-default-32.txt")
        if ct == "minimax"
        else ("prompts/video-default-32.txt",)
    )
    for rel in candidates:
        if (_REPO / rel).is_file():
            return rel
    return None


def recommend_calibration_recipe(
    *,
    profile: str,
    alloc: dict[str, str],
    model_bytes: int,
    layer_shapes: dict[str, tuple[int, int]],
    vram_total_bytes: int | None,
    dynamic_vram: bool = True,
    triton_gpu: bool = True,
    steps: int = 8,
    cfg_scale: float = 1.0,
    convrot_w4a4_int4_act: bool = False,
    step_sec: float | None = None,
    bundle_meta: dict[str, Any] | None = None,
    n_buckets: int = 1,
    frames: int | None = None,
    resolutions: list[int] | None = None,
) -> dict[str, Any]:
    """Select a concrete Pareto-optimal PTQ calibration recipe from hardware and model facts.

    Grounded in the 3-GPU empirical Pareto frontiers (`spec_docs/ptq-efficiency-guide.md`)
    and video calibration sweeps (`spec_docs/video-benchmarks.md`):
      - Reuses an explicit `--hessian` bundle layout/dtype when supplied.
      - Uses 0-SYRK 1-D `diag` (`4p×4s`, `<5 MiB`) when tight VRAM + large model would
        otherwise heavily thrash offload or multi-pass budgets (never on unrotated `nvfp4`,
        where 1-D diag without LDLQ off-diagonal feedback regresses below RTN on outlier models).
      - Uses `B=256 + corr16 + OAS auto` across 8–32+ GiB GPUs (single pass even up to 20B),
        sizing `(max_prompts, calib_steps, calib_frames)` to the empirical Pareto knee for the
        allocated formats, VRAM headroom, and workload cost.
      - For video workloads (`frames >= 2`), caps calibration length at the empirically proven
        `39f` temporal knee (`5f`/`22f` under-calibrate temporal correlations; `73f` saturates),
        caps calibration resolution at `<= 640px` (`r1024` costs `+71%` time and hurts NVFP4),
        keeps `calib_steps = min(steps, 8)` under `B=256` to cover high-shift low-noise steps,
        and switches NVFP4 to dynamic activation scaling (`input_scale: false`, `awq: false`).
    """
    from ditquant.ptq.block_diag import block_tril_len, diag_bytes
    from ditquant.ptq.dedup import estimate_hessian_gpu_bytes, sibling_units

    gib = float(1 << 30)
    mib = float(1 << 20)
    fmts = set(alloc.values())
    uses_nvfp4 = "nvfp4" in fmts
    uses_w4a4 = "convrot_w4a4" in fmts
    uses_w4a4_i4 = uses_w4a4 and bool(convrot_w4a4_int4_act)
    uses_w4a4_i8 = uses_w4a4 and not bool(convrot_w4a4_int4_act)
    uses_4bit = uses_nvfp4 or uses_w4a4 or ("asym_w4a8_int8" in fmts)
    actorder: str | bool = "group" if (uses_nvfp4 or "asym_w4a8_int8" in fmts) else True
    workload_steps = max(1, int(steps))
    is_video = frames is not None and int(frames) >= 2
    video_calib_frames: int | None = min(int(frames), 39) if is_video else None
    video_calib_resolutions: list[int] | None = None
    if is_video:
        src_res = [int(r) for r in resolutions] if resolutions else [int(CALIBRATION_DEFAULTS["resolution"])]
        if any(r > 640 for r in src_res):
            video_calib_resolutions = sorted({min(r, 640) for r in src_res})

    def _footprint(hb: int | str | None, hdtype: str) -> tuple[float, float]:
        if not layer_shapes:
            return 0.0, 0.0
        acc_b = estimate_hessian_gpu_bytes(
            layer_shapes, packed=bool(triton_gpu), dedup=True, hessian_block=hb
        )
        units = sibling_units(layer_shapes)
        if hb == "diag":
            disk_b = sum(diag_bytes(layer_shapes[u[0]][-1]) for u in units)
        elif isinstance(hb, int):
            if hdtype == "corr16":
                disk_b = sum(
                    block_tril_len(layer_shapes[u[0]][-1], hb) * 2 + layer_shapes[u[0]][-1] * 4
                    for u in units
                )
            else:
                disk_b = sum(block_tril_len(layer_shapes[u[0]][-1], hb) * 4 for u in units)
        else:
            if hdtype == "corr16":
                disk_b = sum(
                    (layer_shapes[u[0]][-1] * (layer_shapes[u[0]][-1] + 1) // 2) * 2
                    + layer_shapes[u[0]][-1] * 4
                    for u in units
                )
            else:
                disk_b = sum(
                    (layer_shapes[u[0]][-1] * (layer_shapes[u[0]][-1] + 1) // 2) * 4
                    for u in units
                )
        return round(acc_b / gib, 3), round(disk_b / mib, 1)

    def _format_summary(
        hb: int | str | None,
        hdtype: str,
        shrink: str | float,
        n_p: int,
        n_s: int,
        n_f: int | None = None,
        calib_res: list[int] | None = None,
    ) -> str:
        hb_s = "diag" if hb == "diag" else (f"B={hb}" if isinstance(hb, int) else "full")
        dt_s = f"({hdtype})" if hb != "diag" else "(fp32)"
        sh_s = f" · OAS {shrink}" if shrink not in (None, 0, 0.0) else ""
        fr_s = f" · {n_f}f" if n_f is not None else ""
        res_s = f" · ≤{max(calib_res)}px" if calib_res else ""
        return f"ldlq · {hb_s} {dt_s}{sh_s} · {n_p}p×{n_s}s{fr_s}{res_s}"

    # 1. Explicit cached Hessian bundle provided: inherit its exact structure for instant cache reuse.
    if isinstance(bundle_meta, dict) and bundle_meta:
        layout = str(bundle_meta.get("layout") or "")
        raw_hb = bundle_meta.get("hessian_block")
        hb: int | str | None
        if layout == "diag" or raw_hb == "diag":
            hb = "diag"
        elif isinstance(raw_hb, int) and raw_hb >= 32:
            hb = int(raw_hb)
        else:
            hb = None
        raw_dt = str(bundle_meta.get("dtype") or ("fp32" if hb == "diag" else "corr16")).lower()
        hdtype = "fp32" if hb == "diag" else ("corr16" if raw_dt in ("fp16", "corr16") else "fp32")
        shrink: str | float = "auto" if isinstance(hb, int) else 0.0
        n_p = max(1, int(bundle_meta.get("n_prompts") or 8))
        n_s = max(1, int(bundle_meta.get("steps") or workload_steps))
        raw_bf = bundle_meta.get("frames")
        n_f = int(raw_bf) if (isinstance(raw_bf, int) and raw_bf >= 2) else video_calib_frames
        bun_is_video = n_f is not None and n_f >= 2
        acc_g, disk_m = _footprint(hb, hdtype)
        return {
            "algorithm": "ldlq",
            "hessian_block": hb,
            "hessian_dtype": hdtype,
            "hessian_shrinkage": shrink,
            "max_prompts": n_p,
            "calib_steps": n_s,
            "calib_frames": n_f,
            "calib_resolutions": None,
            "actorder": actorder,
            "scale_override": "amax" if (hb == "diag" and not uses_4bit) else None,
            "nvfp4_awq": bool(uses_nvfp4 and hb != "diag" and not bun_is_video),
            "nvfp4_input_scale": False if bun_is_video else 1.25,
            "est_acc_gib": acc_g,
            "est_disk_mib": disk_m,
            "tier": "bundle_reuse",
            "summary": _format_summary(hb, hdtype, shrink, n_p, n_s, n_f),
            "reason": "matched provided cached Hessian bundle",
        }

    vram_gib = (float(vram_total_bytes) / gib) if (vram_total_bytes and vram_total_bytes > 0) else 16.0
    model_gib = float(model_bytes) / gib if model_bytes > 0 else 4.0
    is_offload = (model_gib + 2.5) > (vram_gib * 0.92)
    is_slow_workload = (
        float(cfg_scale) > 1.5
        or workload_steps >= 16
        or (step_sec is not None and float(step_sec) >= 0.45)
    )

    # 2. Ultra-tight VRAM + mid/large model -> 0-SYRK 1-D diag knee (4p x <=4s)
    # Never route unrotated NVFP4 to 1-D diag: without LDLQ off-diagonal feedback,
    # diagonal-only D_jj weighting overfits outlier channels and can regress below RTN
    # (MiniMax H3: -0.45 dB vs RTN), whereas B=256 only needs ~0.3-0.7 GiB VRAM.
    use_diag = (not uses_nvfp4) and (
        (vram_gib <= 9.0 and model_gib >= 6.0)
        or (vram_gib <= 12.5 and model_gib >= 14.0)
        or (not dynamic_vram and is_offload and model_gib >= 9.0)
    )
    if use_diag:
        hb = "diag"
        hdtype = "fp32"
        shrink = 0.0
        n_p = 8 if is_video else 4
        n_s = min(workload_steps, 4)
        acc_g, disk_m = _footprint(hb, hdtype)
        return {
            "algorithm": "ldlq",
            "hessian_block": hb,
            "hessian_dtype": hdtype,
            "hessian_shrinkage": shrink,
            "max_prompts": n_p,
            "calib_steps": n_s,
            "calib_frames": video_calib_frames,
            "calib_resolutions": video_calib_resolutions,
            "actorder": actorder,
            # Post-345933b & H3 sweep: scale: mse wins strongly on 4-bit convrot_w4a4 under diag;
            # amax is faster with tighter tails (+1.1 dB on H3 INT8) on pure INT8.
            "scale_override": "amax" if not uses_4bit else None,
            "nvfp4_awq": False,
            "nvfp4_input_scale": False if is_video else 1.25,
            "est_acc_gib": acc_g,
            "est_disk_mib": disk_m,
            "tier": "ultra_fast_diag",
            "summary": _format_summary(hb, hdtype, shrink, n_p, n_s, video_calib_frames, video_calib_resolutions),
            "reason": (
                f"0-SYRK diag video knee ({video_calib_frames}f, {model_gib:.1f} GiB on {vram_gib:.0f} GiB GPU)"
                if is_video
                else f"0-SYRK diag knee for {model_gib:.1f} GiB model on {vram_gib:.0f} GiB GPU"
            ),
        }

    # 3. Consumer & workstation Pareto sweet spot: B=256 + corr16 + per-block OAS auto shrinkage
    hb = 256
    hdtype = "corr16"
    shrink = "auto"
    acc_g, disk_m = _footprint(hb, hdtype)

    if uses_w4a4_i4:
        # Native INT4 W4A4 saturates completely by B=256 8p×4s (INT4 act noise floor)
        n_p, n_s = 8, min(workload_steps, 4)
        tier = "sweet_spot_b256_fast"
        reason = "native W4A4 saturates at B=256 8p×4s (OAS auto)"
    elif is_video and vram_gib > 13.0:
        # Video temporal/high-shift knee (empirically verified on MiniMax H3 120f/20s):
        # capping frames at <=39f saves ~3x wall time while keeping calib_steps=min(steps, 8)
        # avoids the severe high-shift 4-step under-sampling (-0.93 dB on NVFP4).
        n_p, n_s = 8, min(workload_steps, 8)
        tier = "sweet_spot_b256_video"
        reason = f"B=256 + OAS auto video knee ({video_calib_frames}f × {n_s}s, {acc_g:.2f} GiB acc)"
    elif vram_gib <= 13.0 or is_offload or (is_slow_workload and profile == "speed"):
        n_p, n_s = 8, min(workload_steps, 4)
        tier = "sweet_spot_b256_fast"
        why = (
            f"1-pass {acc_g:.2f} GiB acc on {vram_gib:.0f} GiB GPU"
            if (vram_gib <= 13.0 or is_offload)
            else "fast 4-step budget for high-step/CFG speed profile"
        )
        reason = f"B=256 + OAS auto fast knee ({why})"
    elif vram_gib >= 22.0 and not is_slow_workload and uses_w4a4_i8:
        # W4A8 convrot_w4a4 reaches 92%/94% capture at 16p×8s, beating Full 32p
        n_p, n_s = 16, min(workload_steps, 8)
        tier = "high_quality_b256"
        reason = f"B=256 + OAS auto 16p×8s knee (beats Full 32p on 4-bit W4A8, {vram_gib:.0f} GiB GPU)"
    else:
        # Standard sweet spot across 16–32+ GiB GPUs (INT8 quality, NVFP4 speed, and CFG capped <=8s)
        n_p, n_s = 8, min(workload_steps, 8)
        tier = "sweet_spot_b256"
        reason = f"B=256 + OAS auto standard knee ({acc_g:.2f} GiB acc, {disk_m:.0f} MiB disk)"

    # Multi-bucket prompt floor: when calib_steps <= 4 (or video with >13 GiB VRAM) across >=4
    # resolution/AR buckets, keep >=2 prompts/bucket (capped at 16) so per-bucket statistics are
    # not under-sampled (e.g. Anima Aes +0.51 dB; H3 multi-AR coverage).
    eff_buckets = max(1, int(n_buckets))
    if (
        (n_s <= 4 or (is_video and vram_gib > 13.0))
        and eff_buckets >= 4
        and not uses_w4a4_i4
        and (uses_nvfp4 or is_video or (vram_gib > 13.0 and not is_offload))
    ):
        min_p = min(16, 2 * eff_buckets)
        if min_p > n_p:
            n_p = min_p
            reason = f"{reason}; >=2 prompts/bucket floor ({eff_buckets} buckets)"

    return {
        "algorithm": "ldlq",
        "hessian_block": hb,
        "hessian_dtype": hdtype,
        "hessian_shrinkage": shrink,
        "max_prompts": n_p,
        "calib_steps": n_s,
        "calib_frames": video_calib_frames,
        "calib_resolutions": video_calib_resolutions,
        "actorder": actorder,
        "scale_override": None,
        # Video models (long sequences S >= 10k, large cross-step activation swings) lose
        # quality under static input_scale & AWQ while paying ~1.4% for dynamic input_scale.
        "nvfp4_awq": bool(uses_nvfp4 and not is_video),
        "nvfp4_input_scale": False if is_video else 1.25,
        "est_acc_gib": acc_g,
        "est_disk_mib": disk_m,
        "tier": tier,
        "summary": _format_summary(hb, hdtype, shrink, n_p, n_s, video_calib_frames, video_calib_resolutions),
        "reason": reason,
    }


def build_yaml_config(
    alloc: dict[str, str],
    summary: dict[str, Any],
    *,
    algorithm: str,
    avoid_layers: set[str] | None = None,
    clip_path: str | None = None,
    clip_type: str | None = None,
    vae_path: str | None = None,
    resolutions: list[int] | None = None,
    aspect_ratios: list[str] | None = None,
    resolution_multiple: int = 64,
    frames: int | None = None,
    cfg_scale: float = 1.0,
    steps: int = 8,
    sampler: str = "euler",
    scheduler: str = "simple",
    negative: str | None = None,
    prompts_path: str | None = None,
    gpu_name: str = "",
    model_name: str = "",
    calibration_recipe: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Build a compact, `ditquant.config.parse` + `Plan.resolve`-verified YAML config."""
    eff_algo = str(calibration_recipe["algorithm"]) if calibration_recipe else str(algorithm)
    all_layers = set(alloc.keys())
    counts: dict[str, int] = defaultdict(int)
    for fmt in alloc.values():
        counts[fmt] += 1

    quant_fmts = [f for f in ("nvfp4", "convrot_w4a4", "int8_tensorwise") if counts.get(f, 0) > 0]
    catch_all = max(quant_fmts, key=lambda f: counts[f]) if quant_fmts else "bf16"
    uses_nvfp4 = counts.get("nvfp4", 0) > 0

    # Top-level scale: `mse` benefits INT8 & W4A4; NVFP4 uses `amax`
    if calibration_recipe and calibration_recipe.get("scale_override"):
        top_scale = str(calibration_recipe["scale_override"])
    else:
        top_scale = (
            "mse"
            if (not uses_nvfp4 or counts.get("int8_tensorwise", 0) > 0 or counts.get("convrot_w4a4", 0) > 0)
            else "amax"
        )

    def _rule_entry(match_list: list[str], fmt: str) -> dict[str, Any]:
        if fmt == "bf16":
            return {"match": match_list, "policy": "keep"}
        if fmt == "nvfp4":
            entry: dict[str, Any] = {"match": match_list, "policy": "nvfp4"}
            if top_scale != "amax":
                entry["scale"] = "amax"
            if eff_algo != "rtn":
                is_vid = frames is not None and int(frames) >= 2
                nv_in_scale = (
                    calibration_recipe.get("nvfp4_input_scale", False if is_vid else 1.25)
                    if calibration_recipe
                    else (False if is_vid else 1.25)
                )
                opts: dict[str, Any] = {}
                if nv_in_scale:
                    opts["input_scale"] = nv_in_scale
                if calibration_recipe and calibration_recipe.get("nvfp4_awq"):
                    opts["awq"] = True
                if opts:
                    entry["options"] = opts
            return entry
        return {"match": match_list, "policy": fmt}

    rules: list[dict[str, Any]] = []
    remaining_layers = set(all_layers)
    extra_avoid = set(avoid_layers or ())

    for fmt in ("bf16", "int8_tensorwise", "convrot_w4a4", "nvfp4"):
        if fmt == catch_all or counts.get(fmt, 0) == 0:
            continue
        sel = {ln for ln, f in alloc.items() if f == fmt}
        # Only avoid non-block rejected layers on non-keep rules so keep stays extra concise
        pats = _compact_match_list(
            sel,
            remaining_layers,
            avoid_extra=extra_avoid if fmt != "bf16" else set(),
        )
        if pats:
            rules.append(_rule_entry(pats, fmt))
            remaining_layers -= sel

    rules.append(_rule_entry([""], catch_all))

    raw: dict[str, Any] = {
        "scale": top_scale,
        "rules": rules,
    }
    if eff_algo != "rtn":
        raw["algorithm"] = eff_algo
        cal: dict[str, Any] = {}
        if clip_path:
            cal["clip"] = {"path": clip_path}
            if clip_type:
                cal["clip"]["type"] = clip_type
        if vae_path:
            cal["vae"] = {"path": vae_path}
        eff_steps = int(calibration_recipe["calib_steps"]) if calibration_recipe else int(steps)
        if calibration_recipe:
            cal["max_prompts"] = int(calibration_recipe["max_prompts"])
            cal["steps"] = eff_steps
        elif eff_steps != int(CALIBRATION_DEFAULTS["steps"]):
            cal["steps"] = eff_steps
        if abs(float(cfg_scale) - float(CALIBRATION_DEFAULTS["cfg"])) > 1e-6:
            cal["cfg"] = float(cfg_scale)
        if sampler and sampler != CALIBRATION_DEFAULTS["sampler"]:
            cal["sampler"] = sampler
        if scheduler and scheduler != CALIBRATION_DEFAULTS["scheduler"]:
            cal["scheduler"] = scheduler
        if negative is not None and float(cfg_scale) > 1.0 and negative != CALIBRATION_DEFAULTS["negative"]:
            cal["negative"] = negative
        eff_resolutions = (
            list(calibration_recipe["calib_resolutions"])
            if (calibration_recipe and calibration_recipe.get("calib_resolutions"))
            else resolutions
        )
        if eff_resolutions:
            res_val: int | list[int] = eff_resolutions[0] if len(eff_resolutions) == 1 else list(eff_resolutions)
            if res_val != CALIBRATION_DEFAULTS["resolution"]:
                cal["resolution"] = res_val
        if aspect_ratios and list(aspect_ratios) != [DEFAULT_ASPECT_RATIO]:
            cal["aspect_ratios"] = list(aspect_ratios)
        if int(resolution_multiple or 64) != 64:
            cal["resolution_multiple"] = int(resolution_multiple)
        eff_frames = (
            calibration_recipe.get("calib_frames")
            if (calibration_recipe and calibration_recipe.get("calib_frames") is not None)
            else frames
        )
        if eff_frames is not None and int(eff_frames) >= 2:
            cal["frames"] = int(eff_frames)
        portable_prompts = _portable_prompts_path(prompts_path)
        if portable_prompts and portable_prompts != "prompts/default-64.txt":
            cal["prompts"] = portable_prompts
        cal["max_ram_gb"] = 16
        if calibration_recipe:
            g_blk: dict[str, Any] = {"hessian_dtype": str(calibration_recipe["hessian_dtype"])}
            if calibration_recipe.get("hessian_block") is not None:
                g_blk["hessian_block"] = calibration_recipe["hessian_block"]
            cal["global"] = g_blk
            ptq_blk: dict[str, Any] = {"actorder": calibration_recipe["actorder"]}
            sh_val = calibration_recipe.get("hessian_shrinkage", 0.0)
            if sh_val not in (None, 0, 0.0):
                ptq_blk["hessian_shrinkage"] = sh_val
            cal["ptq"] = ptq_blk
        else:
            cal["ptq"] = {"actorder": "group" if uses_nvfp4 else True}
        raw["calibration"] = cal

    # Validate syntax/options AND prove every allocated layer resolves to its exact planned policy!
    parsed = parse_config(raw)
    plan = Plan(parsed)
    for ln, want_fmt in alloc.items():
        qt, _ctx, _named = plan.resolve(ln)
        got_fmt = "bf16" if qt is None else qt.name
        if got_fmt != want_fmt:
            raise RuntimeError(
                f"internal config mismatch for {ln!r}: planned {want_fmt!r} but emitted YAML resolves to {got_fmt!r}"
            )

    pm = summary["pred_gemm_ms"]
    sp_txt = f"{pm['speedup_vs_bf16']:.2f}x vs bf16" if pm.get("speedup_vs_bf16") else "n/a"
    i8_txt = f", {pm['ratio_vs_int8']:.2f}x int8 time" if pm.get("ratio_vs_int8") else ""
    hist_txt = ", ".join(f"{k}={v}" for k, v in summary["histogram"].items())
    rat_txt = f", ratios={aspect_ratios}" if (aspect_ratios and list(aspect_ratios) != [DEFAULT_ASPECT_RATIO]) else ""
    fr_txt = f", frames={frames}" if (frames is not None and int(frames) >= 2) else ""
    algo_hdr = f"auto -> {eff_algo}" if calibration_recipe else eff_algo
    hdr_lines = [
        f"# Auto-planned by `main.py plan --profile {summary['profile']}`",
        f"# Model: {model_name or 'unknown'} | Target GPU: {gpu_name or 'unknown'}",
        f"# Workload: res={resolutions or [1024]}{rat_txt}{fr_txt}, cfg={cfg_scale}, steps={steps}, algo={algo_hdr}",
        f"# Allocation ({summary['num_layers']} layers): {hist_txt}",
        f"# Predicted GEMM: {pm['planned']:.1f} ms/step ({sp_txt}{i8_txt}; peak={pm['peak_free_speed']:.1f} ms, max_slowdown={summary['max_slowdown']:.2f})",
        f"# Estimated size: ~{summary['est_file_gib']:.2f} GiB (quantized layers avg {summary['achieved_quant_bpw']:.2f} bpw)",
    ]
    if calibration_recipe:
        hdr_lines.append(
            f"# Auto-calibration: {calibration_recipe['summary']} ({calibration_recipe['reason']})"
        )
    if summary.get("low4_note"):
        hdr_lines.append(f"# Note: {summary['low4_note']}")
    body = yaml.safe_dump(raw, sort_keys=False, allow_unicode=True, default_flow_style=False)
    return raw, "\n".join(hdr_lines) + "\n" + body


# ---------------------------------------------------------------------------
# End-to-end measurement pipeline (ComfyUI + Fisher + Latency)
# ---------------------------------------------------------------------------
@contextmanager
def _override_triton_backend(enabled: bool):
    """Temporarily set ComfyUI's `enable_triton_backend` and restore it on exit."""
    if not enabled:
        yield
        return
    import comfy.cli_args

    had = hasattr(comfy.cli_args.args, "enable_triton_backend")
    prev = getattr(comfy.cli_args.args, "enable_triton_backend", None)
    comfy.cli_args.args.enable_triton_backend = True
    try:
        yield
    finally:
        if had:
            comfy.cli_args.args.enable_triton_backend = prev
        else:
            try:
                delattr(comfy.cli_args.args, "enable_triton_backend")
            except AttributeError:
                pass


def _plan_format_scale(fmt: str) -> str:
    """Match `build_yaml_config`: `mse` for INT8/W4A4, `amax` for NVFP4."""
    return "amax" if fmt == "nvfp4" else "mse"


def _build_plan_layer_cfg(
    fmt: str,
    policy: str,
    options: dict[str, Any],
    *,
    algorithm: str,
):
    """Build a minimal single-rule Config matching `build_yaml_config` for `layer_runner._quantize`."""
    rule: dict[str, Any] = {"match": [""], "policy": policy}
    if options:
        rule["options"] = dict(options)
    doc: dict[str, Any] = {
        "scale": _plan_format_scale(fmt),
        "algorithm": algorithm,
        "rules": [rule],
    }
    if algorithm != "rtn":
        doc["calibration"] = {"ptq": {"actorder": "group" if fmt == "nvfp4" else True}}
    return parse_config(doc)


def _quantize_for_plan(
    w_fp32: torch.Tensor,
    orig_dt: torch.dtype,
    qt,
    ctx: QuantContext,
    H: torch.Tensor | None,
    *,
    fmt: str,
    algorithm: str,
    layer: str = "plan_layer",
    layer_cfg=None,
):
    """Quantize one layer via `layer_runner._quantize` so rotation, scale, and PTQ match production."""
    from ditquant.layer_runner import _quantize as _run_layer_quantize

    use_ptq = H is not None and algorithm in ("ldlq", "gptq")
    eff_algo = algorithm if use_ptq else "rtn"
    eff_ctx = ctx if ctx.algorithm == eff_algo else QuantContext(
        scale=ctx.scale, algorithm=eff_algo, options=dict(ctx.options)
    )
    cfg = layer_cfg
    if cfg is None or cfg.algorithm != eff_algo:
        cfg = _build_plan_layer_cfg(fmt, qt.name, dict(eff_ctx.options), algorithm=eff_algo)

    w_in = (
        w_fp32.to(orig_dt)
        if (orig_dt != torch.float32 or fmt != "nvfp4" or eff_ctx.opt("scale_sweep", True))
        else w_fp32.to(torch.bfloat16)
    )
    if use_ptq:
        try:
            return _run_layer_quantize(
                w_in,
                qt,
                eff_ctx,
                layer,
                {},
                cfg,
                w_fp32.device,
                quiet=True,
                H_preloaded=H,
            )
        except RuntimeError:
            # Dead / singular Hessian layer falls back to RTN just like production.
            rtn_ctx = QuantContext(scale=eff_ctx.scale, algorithm="rtn", options=dict(eff_ctx.options))
            rtn_cfg = _build_plan_layer_cfg(fmt, qt.name, dict(rtn_ctx.options), algorithm="rtn")
            return _run_layer_quantize(
                w_in, qt, rtn_ctx, layer, {}, rtn_cfg, w_fp32.device, quiet=True
            )
    return _run_layer_quantize(w_in, qt, eff_ctx, layer, {}, cfg, w_fp32.device, quiet=True)


def _emit_progress(i: int, n: int, label: str, *, t0: float | None = None) -> None:
    if os.environ.get("DITQUANT_PROGRESS_JSON", "").strip() != "1":
        return
    payload: dict[str, Any] = {"phase": "plan", "i": int(i), "n": int(n), "label": str(label)}
    if t0 is not None:
        payload["elapsed_s"] = round(max(0.0, time.perf_counter() - t0), 2)
    print("PROGRESS " + json.dumps(payload, separators=(",", ":")), flush=True)


def _run_plan(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    model_path = Path(args.model).expanduser().resolve()
    if not model_path.is_file():
        raise SystemExit(f"error: model checkpoint not found: {model_path}")
    comfy_path = Path(args.comfyui).expanduser().resolve() if args.comfyui else None
    if comfy_path is None or not comfy_path.is_dir():
        raise SystemExit("error: --comfyui PATH or COMFYUI_PATH is required for `main.py plan`")

    from ditquant.safetensors_meta import normalize_frames, normalize_resolution_multiple

    res_list = normalize_resolutions(parse_resolutions_arg(args.resolution))
    ratio_list = parse_aspect_ratios_arg(args.aspect_ratios)
    try:
        res_multiple = normalize_resolution_multiple(getattr(args, "resolution_multiple", None))
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    buckets = resolution_buckets(res_list, ratio_list, multiple=res_multiple)

    try:
        frames = normalize_frames(getattr(args, "frames", None))
        raw_pf = getattr(args, "probe_frames", None)
        probe_frames = (
            normalize_frames(raw_pf)
            if raw_pf is not None
            else (min(frames, 21) if frames is not None else None)
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    eff_prompts_path = _resolve_plan_prompts(args.prompts, frames=frames, clip_type=args.clip_type)
    prompt_lines = load_prompts(eff_prompts_path)
    sel_prompts = prompt_lines[: max(1, int(args.num_prompts))]
    probe_res = int(args.probe_resolution)
    probe_steps = max(1, int(args.probe_steps))
    steps = max(1, int(args.steps))
    cfg_scale = float(args.cfg)
    max_slowdown = float(args.max_slowdown)
    if max_slowdown < 0.0:
        raise SystemExit(f"error: --max-slowdown must be >= 0 (e.g. 0.05), got {max_slowdown}")
    # When max_slowdown == 0 with no BPW/VRAM cap, allocate_profile is determined
    # purely by Step 1 free-speed latencies (Step 2 and feasibility demotion never
    # fire), so trajectory probing, 1-Backward Fisher, and weight scoring can be
    # skipped for an exact fast path.
    skip_sensitivity = (
        max_slowdown == 0.0
        and args.target_bpw is None
        and args.max_vram_gb is None
    )
    total_steps = 5 if skip_sensitivity else 7

    # Note: GPU selection uses CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES (same as other CLI tools).

    # Header-only scan of checkpoint weights: reject already-quantized files, collect candidates + byte counts
    src = Source(model_path)
    total_ckpt_bytes = 0
    quant_layer_bytes = 0
    ckpt_candidates: dict[str, tuple[int, int]] = {}
    ckpt_wkey: dict[str, str] = {}
    ckpt_orig_bits: dict[str, float] = {}
    ckpt_orig_dtype: dict[str, torch.dtype] = {}
    rejected_non_deny_2d: set[str] = set()
    if src.conf:
        src.close()
        raise SystemExit(
            f"error: {model_path.name} is already quantized; `main.py plan` requires an unquantized "
            f"BF16/FP16/FP32 source checkpoint"
        )
    for k in src.weights():
        sh = tuple(src.shape(k))
        numel = math.prod(sh)
        dt = src.dtype(k)
        bpe = 4 if dt == torch.float32 else (
            1 if dt in (torch.int8, torch.uint8, torch.float8_e4m3fn, torch.float8_e5m2) else 2
        )
        total_ckpt_bytes += numel * bpe
        lname = k[:-7] if k.endswith(".weight") else k
        why = rejected(lname, sh)
        if why is None:
            if dt not in (torch.bfloat16, torch.float16, torch.float32):
                src.close()
                raise SystemExit(
                    f"error: {model_path.name} has non-float weight {k} ({dt}); `main.py plan` requires "
                    f"an unquantized BF16/FP16/FP32 source checkpoint"
                )
            quant_layer_bytes += numel * bpe
            ckpt_candidates[lname] = (int(sh[0]), int(sh[1]))
            ckpt_wkey[lname] = k
            ckpt_orig_bits[lname] = float(bpe * 8)
            ckpt_orig_dtype[lname] = dt
        elif len(sh) == 2 and why != "denylist":
            rejected_non_deny_2d.add(lname)
    non_quant_bytes = max(0, total_ckpt_bytes - quant_layer_bytes)
    src.close()
    if not ckpt_candidates:
        raise SystemExit(f"error: no quantizable 2D linear weights found in {model_path.name}")

    bundle: Bundle | None = None
    if args.hessian:
        hp = Path(args.hessian).expanduser().resolve()
        if not hp.is_file():
            raise SystemExit(f"error: Hessian bundle not found: {hp}")
        bundle = Bundle(hp)

    attn_backend = normalize_attention(args.attention)
    loaders = cl.registry_from_args(args)
    is_video_workload = frames is not None and int(frames) >= 2
    use_static_nvfp4_scale = (args.algorithm != "rtn") and not is_video_workload
    specs = _fmt_specs(use_nvfp4_input_scale=use_static_nvfp4_scale)

    # Phase A: ComfyUI load, target-resolution shape capture, and 1-Backward Fisher
    omega_cpu: dict[str, torch.Tensor] = {}
    in_cpu: dict[str, torch.Tensor] = {}
    act_err_w4_cpu: dict[str, torch.Tensor] = {}
    act_err_nvfp4_cpu: dict[str, torch.Tensor] = {}
    nvfp4_act_mult = 1.25 if use_static_nvfp4_scale else 1.0
    track_nvfp4_act = False
    # layer -> list over A1 runs of list of (M, N, K) calls observed during 1 denoising step
    step_calls_by_layer: dict[str, list[list[ShapeCallKey]]] = defaultdict(list)
    layer_shapes: dict[str, tuple[int, int]] = {}
    gpu_name = ""
    vram_total_bytes: int | None = None
    env_dynamic = False
    triton_gpu = False
    step_sec: float | None = None
    nvfp4_fast_matmul = False
    convrot_w4a4_int4_act = False
    used_checkpointing = False
    t_bwd = 0.0
    peak_vram_gib = 0.0

    with ComfyEnv(comfy_path, dynamic=True, attention=attn_backend) as env, _override_triton_backend(bool(args.triton)):
        import comfy.model_management as mm
        import comfy.ops as comfy_ops
        import comfy.quant_ops as qo
        import comfy.sample as cs

        dev = env.device()
        env_dynamic = bool(getattr(env, "_dynamic", False))
        gpu_name = torch.cuda.get_device_name(dev) if torch.cuda.is_available() else "CPU"
        if torch.cuda.is_available():
            try:
                vram_total_bytes = int(torch.cuda.get_device_properties(dev).total_memory)
            except Exception:
                vram_total_bytes = None
        try:
            from ditquant.ptq.kernels import triton_available

            triton_gpu = bool(triton_available(dev))
        except Exception:
            triton_gpu = False
        nvfp4_fast_matmul = bool(
            hasattr(qo.TensorCoreNVFP4Layout, "supports_fast_matmul")
            and qo.TensorCoreNVFP4Layout.supports_fast_matmul()
        )

        t0 = time.perf_counter()
        if not args.clip:
            raise SystemExit("error: --clip is required to run real forward/backward probing")
        _emit_progress(0, total_steps, f"Encoding {len(sel_prompts)} prompt(s) with CLIP…", t0=t_start)
        clip_type = args.clip_type or "stable_diffusion"
        neg_text = args.negative if args.negative is not None else str(CALIBRATION_DEFAULTS["negative"])
        effective_neg = neg_text if cfg_scale > 1.0 else ""

        conds: list[Any] | None = None
        neg: Any = None
        enc_mode = "dynamic" if env_dynamic else "in-process"
        if _should_isolate_clip(env_dynamic):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            sub_res = _encode_prompts_subprocess(
                comfy_path=comfy_path,
                clip_path=args.clip,
                clip_type=clip_type,
                prompts_list=sel_prompts,
                neg_text=effective_neg,
            )
            if sub_res is not None:
                conds, neg = sub_res
                enc_mode = "isolated"
        if conds is None:
            clip = env.load_clip(args.clip, clip_type)
            encoded_cache: dict[str, Any] = {}
            conds = []
            for p in sel_prompts:
                if p not in encoded_cache:
                    encoded_cache[p] = _to_plain_cpu(encode(clip, p))
                conds.append(encoded_cache[p])
            if effective_neg not in encoded_cache:
                encoded_cache[effective_neg] = _to_plain_cpu(encode(clip, effective_neg))
            neg = encoded_cache[effective_neg]
            encoded_cache.clear()
            if getattr(clip.patcher, "is_dynamic", lambda: False)():
                env.unload_clip(clip)
            else:
                _discard_non_dynamic_patcher(mm, clip.patcher)
            clip = None
            _release_host_memory()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        n_prompts = len(conds)

        convrot_w4a4_int4_act = (
            _convrot_w4a4_uses_int4_activations(dev)
            if args.profile in ("speed", "both")
            else False
        )
        track_nvfp4_act = bool(nvfp4_fast_matmul and args.profile in ("speed", "both"))
        w4_tag = f" | convrot_w4a4_int4_act={convrot_w4a4_int4_act}" if args.profile in ("speed", "both") else ""
        print(
            f"[plan] GPU: {gpu_name} | dynamic_vram={env_dynamic} | "
            f"nvfp4_fast_matmul={nvfp4_fast_matmul}{w4_tag}",
            flush=True,
        )
        print(f"[plan] encoded {n_prompts} prompt(s) ({enc_mode}) in {time.perf_counter() - t0:.1f}s", flush=True)

        t0 = time.perf_counter()
        _emit_progress(1, total_steps, f"Loading {model_path.name}…", t0=t_start)
        model = cl.load_model(env, model_path, loaders)
        dm = model.model.diffusion_model
        print(f"[plan] loaded {model_path.name} in {time.perf_counter() - t0:.1f}s", flush=True)

        # Map exact checkpoint layer names -> live ComfyUI linear modules via ModuleIndex
        mod_index = ModuleIndex(model)
        target_mods: dict[str, torch.nn.Module] = {}
        skipped_unresolved = 0
        for lname, sh in ckpt_candidates.items():
            try:
                mod = mod_index.resolve(lname, sh)
            except KeyError:
                skipped_unresolved += 1
                continue
            if not linear_like(mod):
                continue
            target_mods[lname] = mod
            layer_shapes[lname] = sh
        if not target_mods:
            raise SystemExit("error: no checkpoint layers resolved to live linear modules in diffusion_model")
        print(
            f"[plan] mapped {len(target_mods)} quantizable layers "
            f"(skipped {skipped_unresolved} non-active)",
            flush=True,
        )

        # Ensure ComfyUI CombinedLinear / linear_input_act execute forward() so hooks fire
        forced_mods = [mod for mod in target_mods.values() if enable_force_forward(mod)]
        captured_calls: list[tuple[Any, Any]] = []
        try:
            # A1. Capture exact runtime (M, N, K, fused_tag) call lists across target buckets & prompts
            t0 = time.perf_counter()
            n_a1_runs = max(len(buckets), len(conds))
            a1_run_stats: list[tuple[float, int]] = []
            _emit_progress(
                2, total_steps, f"Capturing runtime shapes ({len(buckets)} bucket(s), cfg={cfg_scale})…", t0=t_start
            )
            for run_i in range(n_a1_runs):
                wh = buckets[run_i % len(buckets)]
                pos = conds[run_i % len(conds)]
                run_calls: dict[str, list[ShapeCallKey]] = defaultdict(list)
                active_fused: dict[int, str] = {}
                sh_handles = []

                def _mk_sh(
                    name: str,
                    shape_nk: tuple[int, int],
                    af: dict[int, str] = active_fused,
                    rc: dict[str, list[ShapeCallKey]] = run_calls,
                ):
                    n_l, k_l = shape_nk

                    def _fn(hook_mod, inp, _out):
                        if inp and torch.is_tensor(inp[0]):
                            x = inp[0]
                            m_tok = int(x.numel() // x.shape[-1])
                            if m_tok > 0:
                                fused_tag = af.get(id(hook_mod), "")
                                rc[name].append((m_tok, n_l, k_l, fused_tag))

                    return _fn

                for lname, mod in target_mods.items():
                    sh_handles.append(mod.register_forward_hook(_mk_sh(lname, layer_shapes[lname])))
                t_r0 = time.perf_counter()
                try:
                    with _intercept_linear_input_act(comfy_ops, active_fused), torch.no_grad():
                        lat = empty_latent(model, wh, frames=frames)
                        run_seed = int(args.seed) + run_i
                        noise = cs.prepare_noise(lat, run_seed)
                        cs.sample(
                            model, noise, 1, cfg_scale, args.sampler, args.scheduler,
                            pos, neg, lat, denoise=1.0, disable_pbar=True, seed=run_seed,
                        )
                finally:
                    for h in sh_handles:
                        h.remove()
                    from ditquant.ptq.inputs import cleanup_aimdo_sampling

                    cleanup_aimdo_sampling()
                a1_run_stats.append((time.perf_counter() - t_r0, max(1, int(wh[0]) * int(wh[1]))))
                for lname, calls in run_calls.items():
                    step_calls_by_layer[lname].append(calls)

            unique_shapes = {
                sh
                for runs in step_calls_by_layer.values()
                for call_list in runs
                for sh in call_list
            }
            n_fused_shapes = sum(1 for sh in unique_shapes if _unpack_shape_key(sh)[3])
            fused_note = f" ({n_fused_shapes} fused linear_input_act)" if n_fused_shapes else ""
            print(
                f"[plan] captured {len(unique_shapes)} unique (M,N,K) shapes{fused_note} across "
                f"{len(buckets)} bucket(s) {buckets}, cfg={cfg_scale} in {time.perf_counter() - t0:.2f}s",
                flush=True,
            )

            if skip_sensitivity:
                conds = []
                neg = None
                # Estimate 512px-equivalent per-step latency from steady-state A1 runs
                # (run 0 includes cold model load / warmup when multiple runs exist).
                steady = a1_run_stats[1:] if len(a1_run_stats) >= 2 else a1_run_stats
                if steady:
                    probe_area = float(probe_res * probe_res)
                    scaled = [sec * (probe_area / float(area)) for sec, area in steady]
                    step_sec = sum(scaled) / len(scaled)
                print(
                    "[plan] max_slowdown=0 (no BPW/VRAM cap): skipping probe trajectory, "
                    "Fisher backward, and weight scoring",
                    flush=True,
                )
            else:
                # A2. Capture forward inputs across the actual `--steps` schedule at `probe_res`
                t0 = time.perf_counter()
                _emit_progress(
                    3, total_steps, f"Capturing denoising trajectory ({steps} steps @ {probe_res}px)…", t0=t_start
                )
                for p_idx, pos in enumerate(conds):
                    prompt_calls: list[tuple[Any, Any]] = []
                    h_cap = dm.register_forward_pre_hook(
                        lambda _m, a, kw, buf=prompt_calls: buf.append((_clone_to_cpu(a), _clone_to_cpu(kw))),
                        with_kwargs=True,
                    )
                    try:
                        with torch.no_grad():
                            lat = empty_latent(model, probe_res, frames=probe_frames)
                            p_seed = int(args.seed) + p_idx
                            noise = cs.prepare_noise(lat, p_seed)
                            cs.sample(
                                model, noise, steps, cfg_scale, args.sampler, args.scheduler,
                                pos, neg, lat, denoise=1.0, disable_pbar=True, seed=p_seed,
                            )
                    finally:
                        h_cap.remove()
                        from ditquant.ptq.inputs import cleanup_aimdo_sampling

                        cleanup_aimdo_sampling()
                    keep_idxs = _select_probe_indices(len(prompt_calls), probe_steps)
                    for ki in keep_idxs:
                        captured_calls.append(prompt_calls[ki])
                    prompt_calls.clear()
                conds = []
                neg = None
                t_a2 = time.perf_counter() - t0
                step_sec = t_a2 / max(1, n_prompts * steps)
                print(
                    f"[plan] captured {len(captured_calls)} probe states ({n_prompts}p x "
                    f"<={probe_steps}/{steps} steps @ {probe_res}px) in {t_a2:.2f}s",
                    flush=True,
                )

                # A3. 1-Backward Hutchinson output sensitivity (auto block checkpointing fallback on OOM)
                _emit_progress(
                    4,
                    total_steps,
                    f"Measuring 1-Backward Fisher sensitivity ({len(captured_calls)} probes)…",
                    t0=t_start,
                )
                mm.load_models_gpu([model])
                for p in dm.parameters():
                    if p.is_inference():
                        p.data = p.data.clone()
                    p.requires_grad_(False)
                for b in dm.buffers():
                    if b.is_inference():
                        b.data = b.data.clone()

                def _run_backward_probes(
                    dm_mod: torch.nn.Module,
                    mods_map: dict[str, torch.nn.Module],
                    calls_list: list[tuple[Any, Any]],
                    *,
                    use_ckpt: bool,
                ) -> tuple[
                    dict[str, torch.Tensor],
                    dict[str, torch.Tensor],
                    dict[str, torch.Tensor],
                    dict[str, torch.Tensor],
                    float,
                    float,
                ]:
                    om_acc: dict[str, torch.Tensor] = {}
                    ia_acc: dict[str, torch.Tensor] = {}
                    ae_acc: dict[str, torch.Tensor] = {}
                    nv_ae_acc: dict[str, torch.Tensor] = {}
                    fwd_calls: dict[str, int] = defaultdict(int)
                    ae_calls: dict[str, int] = defaultdict(int)
                    nv_ae_calls: dict[str, int] = defaultdict(int)
                    handles = []
                    state = {"in_backward": False}

                    def _mk_fwd(name: str):
                        def _fn(_m, inp, _out):
                            # Ignore activation-checkpoint recomputation passes during backward
                            if state["in_backward"]:
                                return
                            if not inp or not torch.is_tensor(inp[0]):
                                return
                            x = inp[0].detach()
                            x2 = x.reshape(-1, x.shape[-1])
                            e = (
                                torch.linalg.vector_norm(x2, ord=2, dim=0, dtype=torch.float32)
                                .double()
                                .square()
                                .cpu()
                                / max(1, x2.shape[0])
                            )
                            ia_acc[name] = ia_acc[name].add_(e) if name in ia_acc else e
                            fwd_calls[name] += 1
                            if convrot_w4a4_int4_act:
                                ae = _convrot_w4_act_err(x2, 256)
                                if ae is not None:
                                    ae_acc[name] = ae_acc[name].add_(ae) if name in ae_acc else ae
                                    ae_calls[name] += 1
                            if track_nvfp4_act:
                                nae = _nvfp4_act_err(x2, scale_mult=nvfp4_act_mult)
                                if nae is not None:
                                    nv_ae_acc[name] = (
                                        nv_ae_acc[name].add_(nae) if name in nv_ae_acc else nae
                                    )
                                    nv_ae_calls[name] += 1

                        return _fn

                    def _mk_bwd(name: str):
                        def _fn(_m, _gi, go):
                            if not go or not torch.is_tensor(go[0]):
                                return
                            g = go[0].detach()
                            g2 = g.reshape(-1, g.shape[-1])
                            e = (
                                torch.linalg.vector_norm(g2, ord=2, dim=0, dtype=torch.float32)
                                .double()
                                .square()
                                .cpu()
                            )
                            om_acc[name] = om_acc[name].add_(e) if name in om_acc else e

                        return _fn

                    for lname, mod in mods_map.items():
                        handles.append(mod.register_forward_hook(_mk_fwd(lname)))
                        handles.append(mod.register_full_backward_hook(_mk_bwd(lname)))

                    orig_forwards: list[tuple[torch.nn.Module, Any]] = []
                    active_guard: list[Any] = [None]
                    if use_ckpt:
                        from torch.utils.checkpoint import checkpoint as _ckpt

                        def _on_blk_bwd(_m, _gi, _go):
                            g = active_guard[0]
                            if g is not None:
                                g.flush_recompute(dev)

                        for blk in _find_checkpointable_blocks(dm_mod):
                            orig_fwd = blk.forward
                            orig_forwards.append((blk, orig_fwd))
                            handles.append(blk.register_full_backward_hook(_on_blk_bwd))

                            def _wrap(fn):
                                def _inner(*a, **kw):
                                    g = active_guard[0]
                                    is_fwd = not state["in_backward"]
                                    if g is not None and is_fwd:
                                        g.ckpt_fwd_depth += 1
                                    try:
                                        return fn(*a, **kw)
                                    finally:
                                        if g is not None and is_fwd:
                                            g.ckpt_fwd_depth -= 1

                                def _wrapped(*a, **kw):
                                    if torch.is_grad_enabled() and any(
                                        torch.is_tensor(t) and t.requires_grad
                                        for t in (*a, *kw.values())
                                    ):
                                        return _ckpt(_inner, *a, use_reentrant=False, **kw)
                                    return fn(*a, **kw)

                                return _wrapped

                            blk.forward = _wrap(orig_fwd)  # type: ignore[method-assign]

                    prev_tr = getattr(mm, "in_training", False)
                    mm.in_training = True
                    gen = torch.Generator(device=dev).manual_seed(1234)
                    torch.cuda.reset_peak_memory_stats(dev)
                    t_b0 = time.perf_counter()
                    n_done = 0
                    try:
                        ckpt_early_stop_ctx: Any = nullcontext()
                        if use_ckpt:
                            import torch.utils.checkpoint as _torch_ckpt

                            if hasattr(_torch_ckpt, "set_checkpoint_early_stop"):
                                # Disable `_StopRecomputationError` early-stop unwind inside
                                # recompute_fn: under `comfy_aimdo`'s C pluggable allocator,
                                # destroying temporary CUDA tensors while that sentinel Python
                                # exception is active invokes `_native_log` via ctypes and
                                # clobbers PyErr into `SystemError: error return without exception set`.
                                ckpt_early_stop_ctx = _torch_ckpt.set_checkpoint_early_stop(False)
                        with _differentiable_comfy_kitchen(), ckpt_early_stop_ctx, torch.enable_grad():
                            for c_args, c_kwargs in calls_list:
                                with _backward_cast_guard(comfy_ops, mm, state=state) as guard:
                                    active_guard[0] = guard
                                    try:
                                        ma = _move_to_dev_grad_safe(c_args, dev)
                                        mkw = _move_to_dev_grad_safe(c_kwargs, dev)
                                        ma, mkw, ok = _mark_floats_requires_grad(ma, mkw)
                                        if not ok:
                                            raise RuntimeError("no floating-point input tensor found for diffusion_model")
                                        state["in_backward"] = False
                                        out = dm_mod(*ma, **mkw)
                                        loss = _hutchinson_loss(out, gen, dev)
                                        state["in_backward"] = True
                                        loss.backward()
                                        state["in_backward"] = False
                                        n_done += 1
                                        del ma, mkw, out, loss
                                    finally:
                                        active_guard[0] = None
                        torch.cuda.synchronize(dev)
                        elapsed = time.perf_counter() - t_b0
                        peak = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
                    finally:
                        state["in_backward"] = False
                        mm.in_training = prev_tr
                        for blk, ofn in orig_forwards:
                            blk.forward = ofn  # type: ignore[method-assign]
                        for h in handles:
                            h.remove()
                    om_norm = {k: (val / max(1, n_done)).float() for k, val in om_acc.items()}
                    ia_norm = {k: (val / max(1, fwd_calls[k])).float() for k, val in ia_acc.items()}
                    ae_norm = {k: (val / max(1, ae_calls[k])).float() for k, val in ae_acc.items()}
                    nv_ae_norm = {k: (val / max(1, nv_ae_calls[k])).float() for k, val in nv_ae_acc.items()}
                    return om_norm, ia_norm, ae_norm, nv_ae_norm, elapsed, peak

                # Large models (>60% of total GPU VRAM) cannot hold both all pinned weights
                # and full activation graphs simultaneously — start directly with block
                # checkpointing to avoid a guaranteed OOM and comfy_aimdo native-log unwind issues.
                prefer_ckpt = bool(
                    vram_total_bytes
                    and total_ckpt_bytes > 0.60 * float(vram_total_bytes)
                    and _find_checkpointable_blocks(dm)
                )
                if prefer_ckpt:
                    used_checkpointing = True
                    omega_cpu, in_cpu, act_err_w4_cpu, act_err_nvfp4_cpu, t_bwd, peak_vram_gib = _run_backward_probes(
                        dm, target_mods, captured_calls, use_ckpt=True
                    )
                else:
                    oom = False
                    try:
                        omega_cpu, in_cpu, act_err_w4_cpu, act_err_nvfp4_cpu, t_bwd, peak_vram_gib = _run_backward_probes(
                            dm, target_mods, captured_calls, use_ckpt=False
                        )
                    except (torch.OutOfMemoryError, SystemError) as exc:
                        # comfy_aimdo's ctypes _native_log callback can turn a C++ CUDA OOM
                        # during tensor unwind into SystemError("error return without exception set").
                        if isinstance(exc, SystemError) and "exception" not in str(exc).lower():
                            raise
                        oom = True
                    if oom:
                        # Exit the `except` block first so the failed frame's autograd graph is released.
                        gc.collect()
                        if hasattr(mm, "soft_empty_cache"):
                            mm.soft_empty_cache()
                        torch.cuda.empty_cache()
                        print(
                            "[plan] OOM during backward probe; retrying with block-level activation checkpointing...",
                            flush=True,
                        )
                        used_checkpointing = True
                        omega_cpu, in_cpu, act_err_w4_cpu, act_err_nvfp4_cpu, t_bwd, peak_vram_gib = _run_backward_probes(
                            dm, target_mods, captured_calls, use_ckpt=True
                        )

                print(
                    f"[plan] Fisher backward ({len(captured_calls)} probes, ckpt={used_checkpointing}): "
                    f"{t_bwd:.2f}s | peak VRAM {peak_vram_gib:.2f} GiB | layers={len(omega_cpu)}/{len(target_mods)}",
                    flush=True,
                )
        finally:
            for mod in forced_mods:
                disable_force_forward(mod)

        # Snapshot layer names and release the diffusion model & probe tensors before
        # Phase B/C so neither VRAM nor host RAM retains the full model.
        target_layer_names = sorted(target_mods)
        if not getattr(model, "is_dynamic", lambda: False)():
            _discard_non_dynamic_patcher(mm, model)
        captured_calls.clear()
        forced_mods.clear()
        target_mods.clear()
        mod_index = None
        dm = None
        model = None
        env.unload()
        _release_host_memory()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Phase B: Target-GPU microbenchmark on the exact unique (M, N, K) shapes
        cand_fmts = ["bf16", "int8_tensorwise"]
        if args.profile in ("speed", "both"):
            if nvfp4_fast_matmul:
                cand_fmts.append("nvfp4")
            cand_fmts.append("convrot_w4a4")
        t0 = time.perf_counter()
        _emit_progress(
            3 if skip_sensitivity else 5,
            total_steps,
            f"Benchmarking {len(unique_shapes)} shape(s) on {gpu_name}…",
            t0=t_start,
        )
        shape_timings = benchmark_unique_shapes(
            unique_shapes,
            cand_fmts,
            dev,
            specs=specs,
            warmup=6,
            iters=int(args.bench_iters),
        )
        t_bench = time.perf_counter() - t0
        print(
            f"[plan] benchmarked {len(unique_shapes)} unique shapes x {len(cand_fmts)} formats in {t_bench:.2f}s",
            flush=True,
        )
        for sh_key, tmap in sorted(shape_timings.items(), key=lambda kv: _unpack_shape_key(kv[0])):
            m_s, n_s, k_s, f_s = _unpack_shape_key(sh_key)
            tag_disp = f" [fused:{f_s}]" if f_s else ""
            parts = " | ".join(f"{f}={v:.3f}ms" if v is not None else f"{f}=n/a" for f, v in tmap.items())
            print(f"  shape ({m_s:5d}x{k_s:4d}->{n_s:5d}){tag_disp}: {parts}", flush=True)

    # Phase C: Score every layer across candidate formats with 1-Backward Fisher
    # (or assemble latency/size rows analytically on the max_slowdown=0 fast path).
    t0 = time.perf_counter()
    _emit_progress(
        4 if skip_sensitivity else 6,
        total_steps,
        (
            f"Allocating profiles for {len(target_layer_names)} layers (fast-path)…"
            if skip_sensitivity
            else f"Scoring {len(target_layer_names)} layers & allocating profiles…"
        ),
        t0=t_start,
    )
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    src = None if skip_sensitivity else Source(model_path)
    bun_keys = set(bundle.keys()) if (bundle is not None and not skip_sensitivity) else set()

    qts = {}
    fmt_cfgs = {}
    scored_algo: str | None = (
        None
        if skip_sensitivity
        else (
            ("ldlq" if args.algorithm == "auto" else args.algorithm)
            if (bundle is not None and args.algorithm in ("auto", "ldlq", "gptq"))
            else "rtn"
        )
    )
    ctx_algo = scored_algo or "rtn"
    for fmt in cand_fmts:
        if fmt == "bf16":
            qts[fmt] = (None, None)
        else:
            pol, opts = specs[fmt]
            qts[fmt] = (
                get_qt(pol),
                QuantContext(scale=_plan_format_scale(fmt), algorithm=ctx_algo, options=dict(opts)),
            )
            if not skip_sensitivity:
                fmt_cfgs[fmt] = _build_plan_layer_cfg(fmt, pol, dict(opts), algorithm=ctx_algo)

    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for lname in target_layer_names:
            runs_calls = step_calls_by_layer.get(lname) or []
            if skip_sensitivity:
                if not runs_calls:
                    continue
                n, k = layer_shapes[lname]
            else:
                if lname not in omega_cpu or lname not in in_cpu:
                    continue
            orig_bits = float(ckpt_orig_bits.get(lname, 16.0))

            # Expected latency per denoising step: mean across A1 runs of sum(call latencies in step)
            ms_map: dict[str, float | None] = {}
            for fmt in cand_fmts:
                run_totals: list[float] = []
                ok_all = bool(runs_calls)
                for call_list in runs_calls:
                    tot_step = 0.0
                    for sh in call_list:
                        val = shape_timings.get(sh, {}).get(fmt)
                        if val is None:
                            ok_all = False
                            break
                        tot_step += float(val)
                    if not ok_all:
                        break
                    run_totals.append(tot_step)
                ms_map[fmt] = round(sum(run_totals) / len(run_totals), 4) if ok_all and run_totals else None

            bits_map: dict[str, float | None] = {}
            score_map: dict[str, float | None] = {}
            if skip_sensitivity:
                for fmt in cand_fmts:
                    if fmt == "bf16":
                        bits_map[fmt] = orig_bits
                        score_map[fmt] = 0.0
                        continue
                    qt, ctx = qts[fmt]
                    if not qt.supports_shape(n, k, ctx):
                        bits_map[fmt] = None
                        score_map[fmt] = None
                        continue
                    bits_map[fmt] = _estimate_format_bpw(fmt, n, k, orig_bits)
                    score_map[fmt] = 0.0
            else:
                wkey = ckpt_wkey[lname]
                orig_dt = ckpt_orig_dtype.get(lname, torch.bfloat16)
                assert src is not None
                w = src.get_on_device(wkey, dev).float()
                n, k = w.shape
                om = omega_cpu[lname].to(dev)
                ain = in_cpu[lname].to(dev)
                H = None
                if bundle is not None:
                    hkey = lname if lname in bun_keys else lname.removeprefix("model.diffusion_model.")
                    if hkey in bun_keys:
                        H = bundle.get_on_device(hkey, device=dev).float()
                        H = H.symmetrize() if hasattr(H, "symmetrize") else 0.5 * (H + H.T)
                for fmt in cand_fmts:
                    if fmt == "bf16":
                        bits_map[fmt] = orig_bits
                        score_map[fmt] = 0.0
                        continue
                    qt, ctx = qts[fmt]
                    if not qt.supports_shape(n, k, ctx):
                        bits_map[fmt] = None
                        score_map[fmt] = None
                        continue
                    q = _quantize_for_plan(
                        w, orig_dt, qt, ctx, H, fmt=fmt, algorithm=ctx_algo,
                        layer=lname, layer_cfg=fmt_cfgs.get(fmt),
                    )
                    wq_f = q.dequantize().float()
                    score_map[fmt] = _score_layer_format(
                        w,
                        wq_f,
                        om,
                        ain,
                        H,
                        act_err_rot=(
                            act_err_w4_cpu.get(lname)
                            if (fmt == "convrot_w4a4" and convrot_w4a4_int4_act)
                            else None
                        ),
                        convrot_groupsize=(
                            int(ctx.opt("convrot_groupsize", 256))
                            if fmt == "convrot_w4a4"
                            else None
                        ),
                        act_err_plain=(
                            act_err_nvfp4_cpu.get(lname)
                            if (fmt == "nvfp4" and track_nvfp4_act)
                            else None
                        ),
                    )
                    bits_map[fmt] = round(storage_bits(q, n * k), 4)
                    del q, wq_f
                del w, H

            rows.append({
                "layer": lname,
                "N": n,
                "K": k,
                "numel": int(n * k),
                "ms": ms_map,
                "bits": bits_map,
                "score": score_map,
            })

    if src is not None:
        src.close()
    bundle_meta_snap = dict(bundle.meta) if (bundle is not None and isinstance(bundle.meta, dict)) else None
    if bundle is not None:
        bundle.close()
    if skip_sensitivity:
        print(f"[plan] assembled {len(rows)} latency-only layers in {time.perf_counter() - t0:.2f}s", flush=True)
    else:
        print(f"[plan] scored {len(rows)} layers in {time.perf_counter() - t0:.2f}s", flush=True)

    # Phase D: Allocate requested profile(s) and emit validated YAML(s)
    profiles_to_run = ["quality", "speed"] if args.profile == "both" else [args.profile]
    reports: dict[str, Any] = {
        "model": model_path.name,
        "gpu": gpu_name,
        "vram_total_gib": round(vram_total_bytes / (1 << 30), 2) if vram_total_bytes else None,
        "nvfp4_fast_matmul": nvfp4_fast_matmul,
        "convrot_w4a4_int4_act": convrot_w4a4_int4_act,
        "resolutions": res_list,
        "aspect_ratios": ratio_list,
        "resolution_multiple": res_multiple,
        "frames": frames,
        "buckets": [list(b) for b in buckets],
        "cfg": cfg_scale,
        "steps": steps,
        "algorithm": args.algorithm,
        "scored_algorithm": scored_algo,
        "skipped_sensitivity": skip_sensitivity,
        "used_hessian_bundle": bundle is not None and not skip_sensitivity,
        "used_checkpointing": used_checkpointing,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "peak_vram_gib": None if skip_sensitivity else round(peak_vram_gib, 2),
        "shape_timings_ms": {
            _format_shape_key(k): v
            for k, v in sorted(shape_timings.items(), key=lambda kv: _unpack_shape_key(kv[0]))
        },
        "profiles": {},
    }

    for prof in profiles_to_run:
        alloc, summary = allocate_profile(
            rows,
            profile=prof,
            max_slowdown=max_slowdown,
            nvfp4_fast_matmul=nvfp4_fast_matmul,
            convrot_w4a4_int4_act=convrot_w4a4_int4_act,
            target_bpw=args.target_bpw,
            max_vram_gb=args.max_vram_gb,
            non_quant_bytes=non_quant_bytes,
        )
        cal_rec: dict[str, Any] | None = None
        if args.algorithm == "auto":
            cal_rec = recommend_calibration_recipe(
                profile=prof,
                alloc=alloc,
                model_bytes=total_ckpt_bytes,
                layer_shapes=layer_shapes,
                vram_total_bytes=vram_total_bytes,
                dynamic_vram=env_dynamic,
                triton_gpu=triton_gpu,
                steps=steps,
                cfg_scale=cfg_scale,
                convrot_w4a4_int4_act=convrot_w4a4_int4_act,
                step_sec=step_sec,
                bundle_meta=bundle_meta_snap,
                n_buckets=len(buckets),
                frames=frames,
                resolutions=res_list,
            )
            summary["calibration_recipe"] = cal_rec
        _, yaml_text = build_yaml_config(
            alloc,
            summary,
            algorithm=args.algorithm,
            avoid_layers=rejected_non_deny_2d,
            clip_path=args.clip,
            clip_type=args.clip_type,
            vae_path=args.vae,
            resolutions=res_list,
            aspect_ratios=ratio_list,
            resolution_multiple=res_multiple,
            frames=frames,
            cfg_scale=cfg_scale,
            steps=steps,
            sampler=args.sampler,
            scheduler=args.scheduler,
            negative=args.negative,
            prompts_path=eff_prompts_path,
            gpu_name=gpu_name,
            model_name=model_path.name,
            calibration_recipe=cal_rec,
        )

        pm = summary["pred_gemm_ms"]
        print(
            f"\n=== PROFILE: {prof} ===\n"
            f"  histogram  : {summary['histogram']}\n"
            f"  free_speed : {summary['free_promoted']} | fisher_upcast: {summary['sensitivity_promoted']}\n"
            f"  pred GEMM  : {pm['planned']:.2f} ms/step (peak {pm['peak_free_speed']:.2f} ms, "
            f"+{pm['slowdown_vs_peak_pct']:.1f}%, {pm['speedup_vs_bf16']}x vs bf16, "
            f"{pm['ratio_vs_int8']}x int8 time)\n"
            f"  est size   : ~{summary['est_file_gib']:.2f} GiB (quant {summary['achieved_quant_bpw']:.2f} bpw)",
            flush=True,
        )
        if cal_rec:
            print(f"  auto calib : {cal_rec['summary']} ({cal_rec['reason']})", flush=True)
        if summary.get("low4_note"):
            print(f"  note       : {summary['low4_note']}", flush=True)

        out_path: Path | None = None
        if args.out:
            base = Path(args.out)
            if args.profile == "both":
                stem = base.stem
                suf = base.suffix or ".yaml"
                out_path = base.with_name(f"{stem}-{prof}{suf}")
            else:
                out_path = base
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(yaml_text, encoding="utf-8")
            print(f"  wrote      : {out_path}", flush=True)
        else:
            print("\n" + yaml_text, flush=True)

        reports["profiles"][prof] = {
            "summary": summary,
            "out_yaml": str(out_path) if out_path else None,
            "yaml": yaml_text,
            "alloc": alloc,
        }

    reports["elapsed_seconds"] = round(time.perf_counter() - t_start, 2)
    if args.json:
        jp = Path(args.json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(f"\n[plan] wrote report: {jp}", flush=True)

    _emit_progress(total_steps, total_steps, "Auto-plan complete", t0=t_start)
    print(f"[plan] total elapsed: {time.perf_counter() - t_start:.1f}s", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="main.py plan",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("model", help="Source BF16/FP16/FP32 safetensors diffusion model")
    ap.add_argument(
        "--profile",
        choices=("quality", "speed", "both"),
        default="both",
        help="Target profile: quality (int8+bf16), speed (4bit+int8+bf16), or both (default: both)",
    )
    ap.add_argument(
        "--algorithm",
        choices=("auto", "ldlq", "gptq", "gptaq", "rtn"),
        default="ldlq",
        help="Target quantization algorithm written to emitted YAML (default: ldlq; 'auto' picks Pareto-optimal PTQ settings from GPU VRAM & model size)",
    )
    ap.add_argument(
        "--max-slowdown",
        type=float,
        default=0.05,
        help="Allowed fractional GEMM slowdown above free-speed baseline (e.g. 0.05 = 5%%, 0 = raw peak speed)",
    )
    ap.add_argument("--target-bpw", type=float, default=None, help="Optional quantized-layer average bpw cap")
    ap.add_argument("--max-vram-gb", type=float, default=None, help="Optional estimated checkpoint size/VRAM cap (GiB)")
    ap.add_argument(
        "--comfyui",
        default=os.environ.get("COMFYUI_PATH", ""),
        help="ComfyUI checkout path (default: $COMFYUI_PATH)",
    )
    ap.add_argument("--clip", required=True, help="CLIP / text encoder filename or path for probing")
    ap.add_argument("--clip-type", default="", help="ComfyUI CLIP type (e.g. qwen_image, moss_image, flux2)")
    ap.add_argument("--vae", default="", help="Optional VAE filename to record in emitted calibration YAML")
    ap.add_argument(
        "--prompts",
        default=None,
        help="Prompt file for probing (default: prompts/default-64.txt; auto-selects prompts/minimax-h3-default-32.txt or prompts/video-default-32.txt when --frames >= 2)",
    )
    ap.add_argument("--num-prompts", type=int, default=2, help="Number of prompts for Fisher probing (default: 2)")
    ap.add_argument("--negative", default=None, help="Negative prompt for CFG > 1 probing (default: calibration default)")
    ap.add_argument("--resolution", default="1024", help="Target resolution(s) for latency profiling, e.g. 1024 or 1024,1536")
    ap.add_argument("--aspect-ratios", default="1:1", help="Target aspect ratio(s), e.g. 1:1 or 1:1,2:3,3:2 (default: 1:1)")
    ap.add_argument(
        "--resolution-multiple",
        type=int,
        choices=(16, 32, 64),
        default=64,
        help="Pixel alignment multiple for non-square buckets (16, 32, or 64; default: 64)",
    )
    ap.add_argument("--frames", type=int, default=None, help="Video frame count for video/AV models (e.g. 21 for Wan, 22/39 for MiniMax H3; omit for images)")
    ap.add_argument("--probe-resolution", type=int, default=512, help="Spatial resolution for backward Fisher probe (default: 512)")
    ap.add_argument("--probe-frames", type=int, default=None, help="Video frame count for backward Fisher probe (default: min(frames, 21) when --frames is set)")
    ap.add_argument("--steps", type=int, default=8, help="Denoising step schedule for probing (default: 8)")
    ap.add_argument("--probe-steps", type=int, default=4, help="Evenly spaced timesteps per prompt to backprop (default: 4)")
    ap.add_argument("--cfg", type=float, default=1.0, help="CFG scale for shape & trajectory probing (default: 1.0)")
    ap.add_argument("--sampler", default="euler", help="Sampler name (default: euler)")
    ap.add_argument("--scheduler", default="simple", help="Scheduler name (default: simple)")
    ap.add_argument("--seed", type=int, default=39, help="Base seed (default: 39)")
    ap.add_argument("--hessian", default=None, help="Optional cached Hessian bundle .safetensors to refine Fisher scoring")
    ap.add_argument("--bench-iters", type=int, default=25, help="Microbenchmark iterations per unique shape (default: 25)")
    ap.add_argument("--attention", default="default", help="ComfyUI attention backend (default|sdpa|flash|ck|sage)")
    cl.add_loader_args(ap)
    ap.add_argument("--triton", action="store_true", help="Enable comfy_kitchen Triton backend during shape benchmark")
    ap.add_argument("-o", "--out", default="", help="Output YAML path (with --profile both, writes <stem>-quality.yaml and <stem>-speed.yaml)")
    ap.add_argument("--json", default="", help="Optional JSON report path with full timings & per-layer scores")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return _run_plan(args)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--_encode-clip":
        raise SystemExit(_run_clip_encode_worker(Path(sys.argv[2])))
    raise SystemExit(main())
