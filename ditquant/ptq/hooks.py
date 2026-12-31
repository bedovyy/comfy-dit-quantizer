"""Forward pre-hooks that accumulate H = X^T X per linear layer."""
from __future__ import annotations

import random
import sys
import weakref
from collections import OrderedDict
from contextlib import contextmanager, nullcontext

import torch

from .dedup import (
    SharedInputTracker,
    _input_sig,
    _sig_matches,
    _tensor_probe,
    estimate_hessian_gpu_bytes,
)
from .kernels import (
    MIN_PACKED_K,
    SYRK_TILE,
    awq_col_abs_stats_accum,
    packed_tile_count,
    syrk_packed_tiles,
    tiles_to_dense,
    tiles_to_tril_1d,
    triton_available,
)

_FORCE_FORWARD_STATE: weakref.WeakKeyDictionary[object, list] = weakref.WeakKeyDictionary()


def enable_force_forward(module) -> bool:
    """Force ComfyUI `MixedPrecisionOp`/`CombinedLinear` to execute `forward()` so hooks fire.

    ComfyUI's `CombinedLinear` and `linear_input_act()` bypass `linear.__call__()`
    (skipping PyTorch forward pre-hooks!) unless `module.comfy_force_forward` is
    truthy. Ref-counted so overlapping hooks (e.g. `NativeCapture` + `StageProbe`)
    restore the original attribute state cleanly on detach.
    """
    entry = _FORCE_FORWARD_STATE.get(module)
    if entry is not None:
        entry[0] += 1
        return True
    had = hasattr(module, "comfy_force_forward")
    prev = getattr(module, "comfy_force_forward", None)
    try:
        module.comfy_force_forward = True
    except (AttributeError, TypeError):
        return False
    _FORCE_FORWARD_STATE[module] = [1, had, prev]
    return True


def disable_force_forward(module) -> None:
    """Release one `enable_force_forward(module)` reference and restore on 0."""
    entry = _FORCE_FORWARD_STATE.get(module)
    if entry is None:
        return
    entry[0] -= 1
    if entry[0] > 0:
        return
    _FORCE_FORWARD_STATE.pop(module, None)
    _, had, prev = entry
    try:
        if had:
            module.comfy_force_forward = prev
        elif hasattr(module, "comfy_force_forward"):
            delattr(module, "comfy_force_forward")
    except (AttributeError, TypeError):
        pass


def linear_like(module) -> bool:
    """Whether ComfyUI would run this module through a quantized linear.

    `isinstance(module, torch.nn.Linear)` is not enough. ComfyUI's quantized
    linear is `class Linear(torch.nn.Module, MixedPrecisionOp)`, so a model
    loaded from an already-quantized checkpoint would fail that test, and a
    custom block may hold a Linear-shaped module that does not subclass it
    either. Embeddings are the case that actually matters: they carry a 2-D
    weight but are a lookup, not a GEMM, and ComfyUI never quantizes them.
    """
    if isinstance(module, torch.nn.Embedding):
        return False
    return isinstance(module, torch.nn.Linear) or (
        hasattr(module, "in_features")
        and hasattr(module, "out_features")
        and getattr(module, "weight", None) is not None
    )


class ModuleIndex:
    """Checkpoint layer name -> live module, matched by suffix and shape.

    ComfyUI renames the root when it loads a checkpoint: `net.` and a bare name
    both end up under `diffusion_model.`. Hardcoding those renames is a table
    that has to grow with every architecture, so instead the name is shortened
    from the left until what remains is a suffix of a live module name.

    Two live modules can share a suffix -- Anima has `blocks.0.cross_attn.q_proj`
    under both `diffusion_model.` and `diffusion_model.llm_adapter.` -- so the
    weight shape decides, and the shallower module breaks any remaining tie
    (the checkpoint's root maps to the model's root, so the trunk is shorter).
    A tie that survives both is an error: guessing here would silently collect
    a Hessian from the wrong layer.
    """

    def __init__(self, model):
        self._modules: dict[str, object] = {}
        self._shape: dict[str, tuple[int, ...] | None] = {}
        self._suffix: dict[str, list[str]] = {}
        for name, module in model.model.named_modules():
            if not name:
                continue
            weight = getattr(module, "weight", None)
            self._modules[name] = module
            self._shape[name] = (
                tuple(weight.shape) if weight is not None and weight.ndim == 2 else None
            )
            parts = name.split(".")
            for i in range(len(parts)):
                self._suffix.setdefault(".".join(parts[i:]), []).append(name)

    def resolve_name(self, layer: str, shape: tuple[int, ...]) -> str:
        parts = layer.split(".")
        for i in range(len(parts)):
            hits = self._suffix.get(".".join(parts[i:]))
            if not hits:
                continue
            want = tuple(shape)
            exact = [n for n in hits if self._shape[n] == want]
            if not exact:
                # A module with no 2-D weight cannot be checked; accept it only
                # when the name alone is unambiguous.
                if len(hits) == 1 and self._shape[hits[0]] is None:
                    return hits[0]
                known = next((self._shape[n] for n in hits if self._shape[n] is not None), None)
                raise KeyError(
                    f"layer {layer!r}: the model has {hits[0]!r} with weight "
                    f"{known}, not {want}"
                )
            exact.sort(key=lambda n: n.count("."))
            if len(exact) > 1 and exact[0].count(".") == exact[1].count("."):
                raise KeyError(f"layer {layer!r} matches several modules: {exact[:4]}")
            return exact[0]
        raise KeyError(f"layer {layer!r} is not a module in the loaded model")

    def resolve(self, layer: str, shape: tuple[int, ...]):
        return self._modules[self.resolve_name(layer, shape)]


def resolve_modules(model, shapes: dict[str, tuple[int, ...]]) -> dict[str, object]:
    """Layer name -> module, for the layers that are about to be calibrated."""
    index = ModuleIndex(model)
    return {layer: index.resolve(layer, shape) for layer, shape in shapes.items()}


def resolve_block_module(
    model, shapes: dict[str, tuple[int, ...]]
) -> tuple[str, object] | None:
    """Resolve the enclosing indexed transformer block module for a sequential group.

    Returns `(module_path, module)` when every layer in `shapes` sits strictly
    under one common indexed block submodule (e.g. `diffusion_model.blocks.0`),
    or `None` for tail / top-level layers that cannot be replayed in isolation.
    """
    if not shapes:
        return None
    index = ModuleIndex(model)
    try:
        full_names = [index.resolve_name(layer, shape) for layer, shape in shapes.items()]
    except KeyError:
        return None
    split_parts = [n.split(".") for n in full_names]
    common: list[str] = []
    for segs in zip(*split_parts):
        if len(set(segs)) == 1:
            common.append(segs[0])
        else:
            break
    # Walk up to the enclosing indexed block module (ending at a numeric index
    # like `blocks.0` or `layers.1`, never a sub-container like `layers.1.proj`
    # `nn.ModuleDict` or an internal `self_attn` submodule that doesn't chain
    # across consecutive blocks) and skip non-callable containers whose
    # `forward` is still `nn.Module.forward`.
    while common:
        prefix = ".".join(common)
        if (
            common[-1].isdigit()
            and prefix in index._modules
            and all(n.startswith(prefix + ".") for n in full_names)
        ):
            mod = index._modules[prefix]
            if type(mod).forward is not torch.nn.Module.forward:
                return prefix, mod
        common.pop()
    return None


def linear_shapes(model, shapes: dict[str, tuple[int, ...]]) -> tuple[dict[str, tuple[int, ...]], list[str]]:
    """Split `shapes` into the layers the model runs as a linear and the rest.

    `resolve_modules` matches by name and weight shape only; a 2-D weight can
    still be an embedding or a table (`linear_like`). Those are not GEMMs: a
    Hessian of them is meaningless and quantizing one makes ComfyUI's strict
    load fail, so they are returned separately and stay at plain precision.
    """
    resolved = resolve_modules(model, shapes)
    nonlinear = sorted(layer for layer, module in resolved.items() if not linear_like(module))
    drop = set(nonlinear)
    return {layer: shape for layer, shape in shapes.items() if layer not in drop}, nonlinear


def _flatten(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(-1, x.shape[-1]) if x.dim() > 2 else x


def _abs_amax(x: torch.Tensor) -> torch.Tensor:
    """Single-pass max(|x|) without allocating an intermediate `x.abs()` tensor."""
    return torch.linalg.vector_norm(x, ord=float("inf")).float()


# Room the sampling pass needs for its activations on top of the accumulators.
ACCUMULATOR_RESERVE = 2 << 30


def _dynamic_vram() -> bool:
    """Whether ComfyUI's DynamicVRAM (comfy-aimdo) is managing the weights."""
    try:
        import comfy.memory_management as mm
    except Exception:  # ComfyUI is not imported (unit tests, plain tools)
        return False
    return bool(getattr(mm, "aimdo_enabled", False))


def _free_vram() -> int | None:
    if not torch.cuda.is_available():
        return None
    try:
        free, _ = torch.cuda.mem_get_info()
    except RuntimeError:  # no current device
        return None
    # Count PyTorch's cached-but-inactive blocks (immediately reusable).
    try:
        stats = torch.cuda.memory_stats()
        free += max(
            0,
            int(stats.get("reserved_bytes.all.current", 0))
            - int(stats.get("active_bytes.all.current", 0)),
        )
    except Exception:
        pass
    # Under DynamicVRAM, resident VBAR pages are evictable on demand; count them
    # as available just like ComfyUI's `ModelPatcherDynamic.get_free_memory()`.
    # Without this, pass 2..N of a multi-pass calibration sees VRAM occupied by
    # pass 1's VBAR pages and silently falls back to CPU.
    if _dynamic_vram():
        try:
            import comfy_aimdo.model_vbar as mv

            free += int(mv.vbars_analyze(torch.cuda.current_device()))
        except Exception:
            pass
    return free


_NULL_CTX = nullcontext()


def _pause_malloc_graph():
    """Pause ComfyUI's aimdo malloc_graph while a calibration hook allocates.

    Newer ComfyUI architectures (Krea2, Flux3, Qwen-Image-2.1, etc.) run
    `forward()` inside `comfy.model_prefetch.malloc_graph_scope()`. Under
    `backend:cudaMallocAsync`, `comfy-aimdo` intercepts `cuMemAllocAsync` in
    that scope and returns graph-scoped virtual addresses. Persistent tensors
    allocated inside a hook (lazy Hessian buffers, dedup probes, SYRK scratch)
    outlive the scope and would abort `cuMemFreeAsync` with
    `CUDA_ERROR_INVALID_VALUE` unless the graph is paused.
    """
    mp = sys.modules.get("comfy.model_prefetch")
    if mp is None:
        return _NULL_CTX
    pause = getattr(mp, "pause_malloc_graph", None)
    return pause() if callable(pause) else _NULL_CTX


def gpu_budget(reserve: int = 0, *, dynamic: bool | None = None) -> int | None:
    """Bytes of Hessian accumulators one pass may keep on the GPU, or None.

    Without DynamicVRAM the weights are pinned in VRAM and are loaded when
    sampling starts, so the budget is half of what is left once `reserve`
    bytes of them are in place: the sampling pass allocates its own
    activations and a collector sized to the last free byte would OOM partway
    through the run. With DynamicVRAM the weights are evictable VBAR pages, so
    the accumulators can take everything but a reserve for the activations.
    """
    free = _free_vram()
    if free is None:
        return None
    use_dynamic = _dynamic_vram() if dynamic is None else bool(dynamic)
    if use_dynamic:
        return max(0, free - ACCUMULATOR_RESERVE)
    return max(0, int((free - reserve) * 0.5))


def model_reserve(model) -> int:
    """Weight bytes that will take VRAM on top of the free VRAM during sampling.

    With DynamicVRAM the weights are evictable pages and cost nothing here;
    without it they are loaded when sampling starts, after the accumulators
    were already sized.
    """
    if _dynamic_vram():
        return 0
    try:
        return int(model.model_size())
    except Exception:
        return 0


def _fits_vram(need: int) -> bool:
    """Whether `need` bytes of accumulators fit one GPU pass (`gpu_budget`)."""
    budget = gpu_budget()
    return budget is not None and need <= budget


@contextmanager
def _tf32(device: torch.device):
    """TF32 for the Hessian matmuls on the GPU, restored on the way out.

    PyTorch leaves fp32 matmuls on the SIMT path: 46.9 TFLOPS on a 5090
    against 86.4 with TF32, and these k x k products are most of a calibration
    step. TF32 keeps 10-bit mantissas (2.5e-5 relative error on the Hessians),
    below the fp16 the bundle stores them in. The flag is global, so it is
    scoped to the matmul and put back afterwards.
    """
    if device.type != "cuda":
        yield
        return
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


class BlockInputCapture:
    """Capture a single transformer block's entry `(args, kwargs)` on CPU.

    Stores only the block-entry tensors (typically 1x `D` hidden state plus
    deduplicated conditioning tensors like RoPE / cross-attn embeddings) rather
    than every internal linear layer's input (which includes 4x `D` MLP
    activations). Allows GPTAQ stages 1..S-1 to replay only this single block
    in isolation with streaming on-GPU `X_ref` instead of re-running the full
    diffusion model and hoarding multi-GB internal activations in host RAM.
    """

    def __init__(
        self,
        block_module,
        max_bytes: int | None = None,
        *,
        raise_on_overflow: bool = True,
    ):
        self.block_module = block_module
        self.max_bytes = max_bytes
        self.raise_on_overflow = bool(raise_on_overflow)
        self.bytes = 0
        self.calls: list[tuple[tuple, dict]] = []
        self.replay_safe = True
        self.overflow = False
        self._handle = None
        # Live-tensor weakref dedup across calls for read-only conditioning
        # tensors (e.g. RoPE embeddings, cross-attention context, masks).
        self._dedup: OrderedDict[
            int, tuple[weakref.ref, tuple, torch.Tensor | None, tuple[torch.Tensor, torch.device]]
        ] = OrderedDict()

    def _snapshot_tensor(self, t: torch.Tensor) -> tuple[str, torch.Tensor, torch.device]:
        raw = t.detach()
        sig = _input_sig(raw)
        flat = _flatten(raw) if raw.ndim >= 2 and raw.numel() > 0 else raw.reshape(-1)
        for rid, (cref, csig, cprobe, cached) in list(reversed(self._dedup.items())):
            if cref() is None:
                self._dedup.pop(rid, None)
                continue
            if sig == csig and (
                cprobe is None or (flat.ndim >= 2 and _sig_matches(flat, sig, csig, cprobe))
            ):
                return ("__dq_tensor__", cached[0], cached[1])

        need = raw.numel() * raw.element_size()
        if self.max_bytes is not None and (self.bytes + need) > self.max_bytes:
            self.overflow = True
            self.replay_safe = False
            if self.raise_on_overflow:
                from ..config import ConfigError

                raise ConfigError(
                    f"gptaq's block-input capture passed its host-RAM cap "
                    f"({self.max_bytes / 2**30:.1f} GiB): lower "
                    f"calibration.sequential.per_block or raise calibration.max_ram_gb."
                )
            raise _CaptureOverflow()

        cpu_t = raw.to("cpu", copy=True)
        self.bytes += need
        orig_dev = raw.device
        try:
            ref = weakref.ref(t)
        except TypeError:
            ref = None
        if ref is not None:
            probe = (
                _tensor_probe(flat)
                if (sig[4] is None and flat.ndim == 2 and flat.shape[0] > 0 and flat.shape[1] > 0)
                else None
            )
            self._dedup[id(t)] = (ref, sig, probe, (cpu_t, orig_dev))
            self._dedup.move_to_end(id(t))
            while len(self._dedup) > 32:
                self._dedup.popitem(last=False)
        return ("__dq_tensor__", cpu_t, orig_dev)

    def _snapshot_val(self, val):
        if isinstance(val, torch.Tensor):
            return self._snapshot_tensor(val)
        if isinstance(val, tuple):
            return tuple(self._snapshot_val(v) for v in val)
        if isinstance(val, list):
            return [self._snapshot_val(v) for v in val]
        if isinstance(val, dict):
            return {k: self._snapshot_val(v) for k, v in val.items()}
        return val

    def attach(self) -> None:
        def hook(_module, args, kwargs):
            if self.overflow:
                return
            with _pause_malloc_graph():
                for k, v in (kwargs or {}).items():
                    if k.endswith("_out") and isinstance(v, torch.Tensor):
                        self.replay_safe = False
                try:
                    snap_args = self._snapshot_val(args)
                    snap_kwargs = self._snapshot_val(kwargs or {})
                except _CaptureOverflow:
                    self.calls.clear()
                    self._dedup.clear()
                    self.bytes = 0
                    return
                self.calls.append((snap_args, snap_kwargs))

        self._handle = self.block_module.register_forward_pre_hook(hook, with_kwargs=True)

    def clone_snapshot(self) -> BlockInputCapture:
        """Shallow-clone `calls` list (sharing read-only carry tensors) for dual-stream divergence."""
        dup = BlockInputCapture(
            self.block_module,
            max_bytes=self.max_bytes,
            raise_on_overflow=self.raise_on_overflow,
        )
        dup.calls = list(self.calls)
        dup.bytes = self.bytes
        dup.replay_safe = self.replay_safe
        dup.overflow = self.overflow
        return dup

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._dedup.clear()

    def materialize_call(self, idx: int) -> tuple[tuple, dict]:
        """Restore captured call `idx` back onto each tensor's original device."""
        memo: dict[int, torch.Tensor] = {}

        def _restore(val):
            if (
                isinstance(val, tuple)
                and len(val) == 3
                and val[0] == "__dq_tensor__"
                and isinstance(val[1], torch.Tensor)
            ):
                cpu_t, orig_dev = val[1], val[2]
                key = id(cpu_t)
                got = memo.get(key)
                if got is None:
                    got = cpu_t.to(orig_dev) if orig_dev.type != "cpu" else cpu_t.clone()
                    memo[key] = got
                return got
            if isinstance(val, tuple):
                return tuple(_restore(v) for v in val)
            if isinstance(val, list):
                return [_restore(v) for v in val]
            if isinstance(val, dict):
                return {k: _restore(v) for k, v in val.items()}
            return val

        args, kwargs = self.calls[idx]
        return _restore(args), _restore(kwargs)

    @staticmethod
    def clone_call(call: tuple[tuple, dict]) -> tuple[tuple, dict]:
        """Clone tensor values in a materialized call to guard against in-place block ops."""
        memo: dict[int, torch.Tensor] = {}

        def _clone(val):
            if isinstance(val, torch.Tensor):
                key = id(val)
                got = memo.get(key)
                if got is None:
                    got = val.clone()
                    memo[key] = got
                return got
            if isinstance(val, tuple):
                return tuple(_clone(v) for v in val)
            if isinstance(val, list):
                return [_clone(v) for v in val]
            if isinstance(val, dict):
                return {k: _clone(v) for k, v in val.items()}
            return val

        return _clone(call[0]), _clone(call[1])

    def clear(self) -> None:
        self.detach()
        self.calls.clear()
        self.bytes = 0


class _CaptureOverflow(Exception):
    """Internal signal when non-raising BlockInputCapture crosses its host-RAM budget."""


_SCALAR_TYPES = (int, float, str, bool, type(None))


def _lookup_path(call: tuple[tuple, dict], path: tuple):
    """Resolve a `(root, key/idx, ...)` path inside a snapshotted `(args, kwargs)` call."""
    cur = call[0] if path[0] == "arg" else call[1]
    for step in path[1:]:
        cur = cur[step]
    return cur


class ChainEdge:
    """Compiled wiring from block `j`'s `(call, output)` to block `j+1`'s input call.

    Reuses every carried conditioning tensor (`rope`, `crossattn`, `mod`, `pe`,
    `mask`, step `sigmas`) by reference with zero CPU copy, and snapshots only
    block `j`'s output tensor(s) to CPU.
    """

    def __init__(self, args_plan, kwargs_plan):
        self.args_plan = args_plan
        self.kwargs_plan = kwargs_plan

    def apply(self, prev_call: tuple[tuple, dict], out) -> tuple[tuple, dict]:
        if isinstance(out, torch.Tensor):
            out_tensors = (out,)
        elif isinstance(out, (tuple, list)):
            out_tensors = tuple(out)
        else:
            raise TypeError(f"unsupported block output type for chain advance: {type(out)}")

        out_snaps: dict[int, tuple[str, torch.Tensor, torch.device]] = {}

        def _snap_out(k: int):
            got = out_snaps.get(k)
            if got is None:
                raw = out_tensors[k].detach()
                got = ("__dq_tensor__", raw.to("cpu", copy=True), raw.device)
                out_snaps[k] = got
            return got

        def _eval(node):
            kind = node[0]
            if kind == "out":
                return _snap_out(node[1])
            if kind == "carry":
                return _lookup_path(prev_call, node[1])
            if kind == "const":
                return node[1]
            if kind == "tuple":
                return tuple(_eval(c) for c in node[1])
            if kind == "list":
                return [_eval(c) for c in node[1]]
            if kind == "dict":
                return {k: _eval(v) for k, v in node[1].items()}
            raise ValueError(f"unknown ChainEdge node: {kind!r}")

        return _eval(self.args_plan), _eval(self.kwargs_plan)


class BlockChainProbe:
    """Runtime topology probe proving which consecutive transformer blocks form a pure chain.

    Attached during Pass 0 at the start of a chain (zero extra forwards).
    Inspects call 0's input/output tensor object identities and verifies call
    counts across the pass so Flux `double_blocks -> cat -> single_blocks`,
    skipped keep-blocks, or U-Net skips break chains automatically without
    any architecture-specific hardcoding.
    """

    def __init__(self, indexed_blocks: list[tuple[int, object]]):
        self.indexed_blocks = list(indexed_blocks)
        self._records: dict[int, dict] = {}
        # Per-block call-0 tensor refs kept only until the immediately following
        # block captures its call-0 inputs so no graph-scoped GPU activation
        # outlives `forward()` / `malloc_graph_scope()`.
        self._keep_by_gi: dict[int, list] = {}
        self._handles: list = []

    def _record_value(
        self,
        val,
        path: tuple,
        tensor_paths: dict,
        obj_paths: dict,
        scalar_paths: dict,
        keep_bucket: list | None,
    ):
        if isinstance(val, torch.Tensor):
            tid = id(val)
            tensor_paths.setdefault(tid, path)
            if keep_bucket is not None:
                keep_bucket.append(val)
            return ("tensor", tid)
        if isinstance(val, _SCALAR_TYPES):
            scalar_paths[path] = val
            return ("scalar", path, val)
        if isinstance(val, tuple):
            return (
                "tuple",
                tuple(
                    self._record_value(
                        v, path + (i,), tensor_paths, obj_paths, scalar_paths, keep_bucket
                    )
                    for i, v in enumerate(val)
                ),
            )
        if isinstance(val, list):
            lid = id(val)
            obj_paths.setdefault(lid, path)
            return (
                "list",
                path,
                lid,
                [
                    self._record_value(
                        v, path + (i,), tensor_paths, obj_paths, scalar_paths, keep_bucket
                    )
                    for i, v in enumerate(val)
                ],
            )
        if isinstance(val, dict):
            did = id(val)
            obj_paths.setdefault(did, path)
            # Snapshot dict entries immediately (dicts like transformer_options
            # are mutated in-place between consecutive blocks).
            items = {
                k: self._record_value(
                    v, path + (k,), tensor_paths, obj_paths, scalar_paths, keep_bucket
                )
                for k, v in val.items()
            }
            return ("dict", path, did, items)
        oid = id(val)
        obj_paths.setdefault(oid, path)
        if keep_bucket is not None:
            keep_bucket.append(val)
        return ("obj", oid)

    def attach(self) -> None:
        prev_gi_of: dict[int, int] = {}
        has_next: set[int] = set()
        for idx in range(len(self.indexed_blocks) - 1):
            gi_cur = self.indexed_blocks[idx][0]
            gi_nxt = self.indexed_blocks[idx + 1][0]
            if gi_nxt == gi_cur + 1:
                prev_gi_of[gi_nxt] = gi_cur
                has_next.add(gi_cur)

        for gi, mod in self.indexed_blocks:
            rec = {
                "gi": gi,
                "calls": 0,
                "has_out_kwarg": False,
                "captured_in": False,
                "captured_out": False,
                "args_struct": None,
                "kwargs_struct": None,
                "tensor_paths": {},
                "obj_paths": {},
                "scalar_paths": {},
                "out_ids": None,
            }
            self._records[gi] = rec
            need_keep = gi in has_next
            prev_gi = prev_gi_of.get(gi)

            def _make_pre(r, keep_self: bool, p_gi: int | None):
                def _pre(_m, args, kwargs):
                    r["calls"] += 1
                    # Never retain call-0 tensors across steps (especially under malloc_graph).
                    if r["calls"] == 2 and self._keep_by_gi:
                        self._keep_by_gi.clear()
                    for k, v in (kwargs or {}).items():
                        if k.endswith("_out") and isinstance(v, torch.Tensor):
                            r["has_out_kwarg"] = True
                    if r["captured_in"]:
                        return
                    r["captured_in"] = True
                    bucket = self._keep_by_gi.setdefault(r["gi"], []) if keep_self else None
                    r["args_struct"] = self._record_value(
                        args, ("arg",), r["tensor_paths"], r["obj_paths"], r["scalar_paths"], bucket
                    )
                    r["kwargs_struct"] = self._record_value(
                        kwargs or {},
                        ("kw",),
                        r["tensor_paths"],
                        r["obj_paths"],
                        r["scalar_paths"],
                        bucket,
                    )
                    # Once this block recorded its call-0 input IDs, the preceding
                    # block's call-0 tensors no longer need to stay pinned.
                    if p_gi is not None and self._records[p_gi]["captured_out"]:
                        self._keep_by_gi.pop(p_gi, None)

                return _pre

            def _make_post(r, keep_self: bool):
                def _post(_m, _args, out):
                    if r["captured_out"]:
                        return
                    r["captured_out"] = True
                    next_done = keep_self and self._records[r["gi"] + 1]["captured_in"]
                    if isinstance(out, torch.Tensor):
                        r["out_ids"] = {id(out): 0}
                        if keep_self and not next_done:
                            self._keep_by_gi.setdefault(r["gi"], []).append(out)
                    elif (
                        isinstance(out, (tuple, list))
                        and len(out) > 0
                        and all(isinstance(t, torch.Tensor) for t in out)
                    ):
                        r["out_ids"] = {id(t): k for k, t in enumerate(out)}
                        if keep_self and not next_done:
                            self._keep_by_gi.setdefault(r["gi"], []).append(out)
                    else:
                        r["out_ids"] = None
                    if keep_self and next_done:
                        self._keep_by_gi.pop(r["gi"], None)

                return _post

            self._handles.append(
                mod.register_forward_pre_hook(_make_pre(rec, need_keep, prev_gi), with_kwargs=True)
            )
            self._handles.append(mod.register_forward_hook(_make_post(rec, need_keep)))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @staticmethod
    def _compile_edge(rec_prev: dict, rec_next: dict) -> ChainEdge | None:
        if (
            not rec_prev["captured_in"]
            or not rec_prev["captured_out"]
            or not rec_next["captured_in"]
            or rec_prev["out_ids"] is None
            or rec_prev["calls"] <= 0
            or rec_prev["calls"] != rec_next["calls"]
            or rec_prev["has_out_kwarg"]
            or rec_next["has_out_kwarg"]
        ):
            return None

        out_ids = rec_prev["out_ids"]
        prev_tensors = rec_prev["tensor_paths"]
        prev_objs = rec_prev["obj_paths"]
        prev_scalars = rec_prev["scalar_paths"]
        uses_out = False

        def _compile(node):
            nonlocal uses_out
            kind = node[0]
            if kind == "tensor":
                tid = node[1]
                if tid in out_ids:
                    uses_out = True
                    return ("out", out_ids[tid])
                if tid in prev_tensors:
                    return ("carry", prev_tensors[tid])
                return None
            if kind == "scalar":
                path, val = node[1], node[2]
                if path in prev_scalars and prev_scalars[path] == val and type(prev_scalars[path]) is type(val):
                    return ("carry", path)
                return ("const", val)
            if kind == "tuple":
                children = []
                for c in node[1]:
                    compiled = _compile(c)
                    if compiled is None:
                        return None
                    children.append(compiled)
                return ("tuple", tuple(children))
            if kind == "list":
                path, lid, items = node[1], node[2], node[3]
                if (
                    lid in prev_objs
                    and all(c[0] == "scalar" for c in items)
                ):
                    return ("carry", prev_objs[lid])
                children = []
                for c in items:
                    compiled = _compile(c)
                    if compiled is None:
                        return None
                    children.append(compiled)
                return ("list", children)
            if kind == "dict":
                _path, _did, items = node[1], node[2], node[3]
                compiled_items = {}
                for k, v in items.items():
                    cv = _compile(v)
                    if cv is None:
                        return None
                    compiled_items[k] = cv
                return ("dict", compiled_items)
            if kind == "obj":
                oid = node[1]
                if oid in prev_objs:
                    return ("carry", prev_objs[oid])
                return None
            return None

        args_plan = _compile(rec_next["args_struct"])
        kwargs_plan = _compile(rec_next["kwargs_struct"])
        if args_plan is None or kwargs_plan is None or not uses_out:
            return None
        return ChainEdge(args_plan, kwargs_plan)

    def finish(self) -> tuple[int, list[ChainEdge]]:
        """Detach hooks, release temp refs, and return `(chain_end_gi, edges)`."""
        self.detach()
        try:
            if not self.indexed_blocks:
                return -1, []
            start_gi = self.indexed_blocks[0][0]
            end_gi = start_gi
            edges: list[ChainEdge] = []
            for idx in range(len(self.indexed_blocks) - 1):
                gi_cur = self.indexed_blocks[idx][0]
                gi_nxt = self.indexed_blocks[idx + 1][0]
                if gi_nxt != gi_cur + 1:
                    break
                edge = self._compile_edge(self._records[gi_cur], self._records[gi_nxt])
                if edge is None:
                    break
                edges.append(edge)
                end_gi = gi_nxt
            return end_gi, edges
        finally:
            self._keep_by_gi.clear()
            self._records.clear()


class SingleCallInputCapture:
    """Capture one single block call's linear inputs directly on GPU (zero host RAM)."""

    def __init__(self, modules: dict[str, object], shapes: dict[str, tuple[int, ...]]):
        self.modules = modules
        self.k = {n: s[-1] for n, s in shapes.items()}
        self.inputs: dict[str, list[torch.Tensor]] = {n: [] for n in self.k}
        self._handles: list = []
        self._forced: list = []

    def __enter__(self) -> SingleCallInputCapture:
        for name, mod in self.modules.items():
            if enable_force_forward(mod):
                self._forced.append(mod)
            want = self.k[name]

            def _make_hook(lname: str, w: int):
                def _hook(_m, args):
                    raw_x = args[0]
                    if isinstance(raw_x, torch.Tensor) and raw_x.shape[-1] == w:
                        self.inputs[lname].append(raw_x.detach())

                return _hook

            self._handles.append(mod.register_forward_pre_hook(_make_hook(name, want)))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        for mod in self._forced:
            disable_force_forward(mod)
        self._forced.clear()

    def clear(self) -> None:
        for lst in self.inputs.values():
            lst.clear()


@contextmanager
def override_linear_weights(
    modules: dict[str, object], orig_weights: dict[str, torch.Tensor]
):
    """Temporarily run `modules` with unquantized `orig_weights` without touching VBAR/pins.

    Uses the same `comfy_force_forward` + `module.forward` override pattern as
    ComfyUI's own bypass adapter, avoiding DynamicVRAM `_v_signature` / `_pins`
    invalidation during streaming dual-forward GPTAQ stage replay.
    """
    saved: list[tuple[object, object, bool, bool]] = []
    try:
        for name, w_ref in orig_weights.items():
            mod = modules.get(name)
            if mod is None:
                continue
            forced = enable_force_forward(mod)
            had_inst_fwd = "forward" in getattr(mod, "__dict__", {})
            prev_fwd = mod.__dict__.get("forward") if had_inst_fwd else None

            def _make_fwd(m, w_src):
                def _ref_forward(x, *_args, **_kwargs):
                    w = w_src if (w_src.device == x.device and w_src.dtype == x.dtype) else w_src.to(
                        device=x.device, dtype=x.dtype, non_blocking=True
                    )
                    b = getattr(m, "bias", None)
                    if b is not None and (b.device != x.device or b.dtype != x.dtype):
                        b = b.to(device=x.device, dtype=x.dtype, non_blocking=True)
                    return torch.nn.functional.linear(x, w, b)

                return _ref_forward

            mod.forward = _make_fwd(mod, w_ref)
            saved.append((mod, prev_fwd, had_inst_fwd, forced))
        yield
    finally:
        for mod, prev_fwd, had_inst_fwd, forced in reversed(saved):
            if had_inst_fwd:
                mod.forward = prev_fwd
            else:
                getattr(mod, "__dict__", {}).pop("forward", None)
            if forced:
                disable_force_forward(mod)


class NativeCapture:
    """Record each layer's input before that block's own stages are quantized.

    GPTAQ needs the pair (input to correct from, input the layer will really
    see). The second is what `HessianCollector` sees once the block's earlier
    stages are quantized; this captures the first, keyed by hook call so the two
    passes pair up in order.

    It runs after the upstream blocks are quantized, so this is **not** the input
    a full-precision model would have produced: the delta it yields covers drift
    inside the block, not the error the block inherited. Keeping a whole model's
    inputs to do better is not affordable -- 280 layers at 4k tokens and k=2048
    is tens of GB -- so the limitation is written down rather than worked around.

    Kept on the host in the activation's native dtype (bf16/fp16 stays 2 B/elem,
    fp32 stays 4 B/elem; `HessianCollector` casts to fp32 on the GPU when
    forming `dXXT`, which is bit-exact with eager fp32 capture and cuts host RAM
    and PCIe transfer in half). Layers that share the exact same live input
    tensor (Q/K/V, gate/up) also share one host copy via weakref matching.
    """

    def __init__(self, shapes: dict[str, tuple[int, ...]], max_bytes: int | None = None):
        self.shapes = dict(shapes)
        self.k = {n: s[-1] for n, s in shapes.items()}
        self.out: dict[str, list[torch.Tensor]] = {n: [] for n in self.k}
        self._handles = []
        self._forced_modules = []
        self.unseen_layers: list[str] = []
        # Host-RAM guard: counts unique host bytes actually allocated. Fail on
        # the hook that crosses the cap instead of letting the OS OOM-kill it.
        self.max_bytes = max_bytes
        self.bytes = 0
        # Bounded weakref ring of recently copied live inputs for Q/K/V & gate/up dedup:
        # id(raw_x) -> (weakref(raw_x), sig, probe_or_None, cpu_tensor)
        self._recent: OrderedDict[
            int, tuple[weakref.ref, tuple, torch.Tensor | None, torch.Tensor]
        ] = OrderedDict()

    def attach(self, model) -> None:
        for name, module in resolve_modules(model, self.shapes).items():
            if enable_force_forward(module):
                self._forced_modules.append(module)
            self._handles.append(module.register_forward_pre_hook(self._hook(name)))

    def _hook(self, name: str):
        want = self.k[name]

        def hook(_module, args):
            raw_x = args[0]
            if not isinstance(raw_x, torch.Tensor) or raw_x.shape[-1] != want:
                return
            with _pause_malloc_graph():
                x = _flatten(raw_x.detach())
                sig = _input_sig(raw_x)

                # Reuse host copy if an earlier layer in this step saw the exact same live input.
                for rid, (cref, csig, cprobe, cached_cpu) in list(reversed(self._recent.items())):
                    if cref() is None:
                        self._recent.pop(rid, None)
                        continue
                    if _sig_matches(x, sig, csig, cprobe):
                        self.out[name].append(cached_cpu)
                        return

                # Keep native bf16/fp16/fp32 dtype (upcast to fp32 happens on GPU during dXXT).
                # `copy=True` guarantees CPU activations aren't aliased if mutated in-place.
                if x.dtype in (torch.bfloat16, torch.float16, torch.float32):
                    t = x.to("cpu", copy=True)
                else:
                    t = x.to("cpu", torch.float32, copy=True)
                self.bytes += t.numel() * t.element_size()
                if self.max_bytes is not None and self.bytes > self.max_bytes:
                    from ..config import ConfigError

                    raise ConfigError(
                        f"gptaq's native capture passed its host-RAM cap "
                        f"({self.max_bytes / 2**30:.1f} GiB): it holds per_block x steps "
                        f"inputs for every unique activation in the block. Lower "
                        f"calibration.sequential.per_block (1 is the measured setting) "
                        f"or raise calibration.max_ram_gb."
                    )
                self.out[name].append(t)
                try:
                    ref = weakref.ref(raw_x)
                except TypeError:
                    ref = None
                if ref is not None:
                    probe = _tensor_probe(x) if sig[4] is None else None
                    self._recent[id(raw_x)] = (ref, sig, probe, t)
                    self._recent.move_to_end(id(raw_x))
                    while len(self._recent) > 4:
                        self._recent.popitem(last=False)

        return hook

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for module in self._forced_modules:
            disable_force_forward(module)
        self._forced_modules.clear()
        self._recent.clear()

    def finish(self) -> dict[str, list[torch.Tensor]]:
        self.detach()
        return self.out


class _DeltaSharedTracker:
    """Copy-on-Divergence dedup for GPTAQ stages where siblings share both `X_q` and `X_ref`."""

    def __init__(self, layers: list[str] | dict[str, int]):
        self.alias_of: dict[str, str | None] = {n: None for n in layers}
        self._aliases: dict[str, set[str]] = {}
        # owner -> (x_wref, x_sig, x_probe, ref_wref_or_None, ref_sig_or_None, ref_probe_or_None, n_toks)
        self._discover: OrderedDict[str, tuple] = OrderedDict()
        # owner -> (raw_x, x_flat, x_sig, x_probe, ref_raw_or_None, ref_flat_or_None, ref_sig_or_None, ref_probe_or_None, n_toks)
        self._rewind: dict[str, tuple] = {}
        self.hits = 0

    @staticmethod
    def _ref_sig(ref_raw: torch.Tensor | None):
        if ref_raw is None:
            return None, None
        rf = _flatten(ref_raw.detach())
        rsig = _input_sig(ref_raw)
        return rf, rsig

    @staticmethod
    def _ref_matches(
        ref_raw: torch.Tensor | None,
        rf: torch.Tensor | None,
        rsig: tuple | None,
        saved_ref_obj: torch.Tensor | None,
        saved_rsig: tuple | None,
        saved_rprobe: torch.Tensor | None,
    ) -> bool:
        if ref_raw is None and saved_rsig is None:
            return True
        if ref_raw is None or saved_rsig is None:
            return False
        if saved_ref_obj is not None and ref_raw is saved_ref_obj:
            return True
        assert rf is not None and rsig is not None
        return _sig_matches(rf, rsig, saved_rsig, saved_rprobe)

    def _maybe_release_rewind(self, owner: str, tokens: dict[str, int]) -> None:
        if owner not in self._rewind:
            return
        group = self._aliases.get(owner)
        if not group or all(tokens[a] == tokens[owner] for a in group):
            self._rewind.pop(owner, None)

    def materialize(
        self,
        alias_name: str,
        owner: str,
        H: dict[str, torch.Tensor],
        dXXT: dict[str, torch.Tensor],
        tokens: dict[str, int],
        accum_h_fn,
        accum_d_fn,
        *,
        on_materialize=None,
    ) -> None:
        H[alias_name] = H[owner].clone()
        dXXT[alias_name] = dXXT[owner].clone()
        rec = self._rewind.get(owner)
        behind = rec is not None and rec[8] > 0 and tokens[alias_name] + rec[8] == tokens[owner]
        if behind:
            assert rec is not None
            accum_h_fn(alias_name, rec[1], -1.0)
            if rec[5] is not None:
                accum_d_fn(alias_name, rec[1], rec[5], -1.0)
        if on_materialize is not None:
            on_materialize(alias_name, owner, behind)
        self.alias_of[alias_name] = None
        group = self._aliases.get(owner)
        if group is not None:
            group.discard(alias_name)
            if not group:
                self._aliases.pop(owner, None)
        self._maybe_release_rewind(owner, tokens)

    def flush_lagging(
        self,
        owner: str,
        H: dict[str, torch.Tensor],
        dXXT: dict[str, torch.Tensor],
        tokens: dict[str, int],
        accum_h_fn,
        accum_d_fn,
        *,
        on_materialize=None,
    ) -> None:
        group = self._aliases.get(owner)
        if not group:
            self._rewind.pop(owner, None)
            return
        owner_toks = tokens[owner]
        for alias_name in [a for a in list(group) if tokens[a] < owner_toks]:
            self.materialize(
                alias_name,
                owner,
                H,
                dXXT,
                tokens,
                accum_h_fn,
                accum_d_fn,
                on_materialize=on_materialize,
            )
        self._maybe_release_rewind(owner, tokens)

    def flush_all(
        self,
        H: dict[str, torch.Tensor],
        dXXT: dict[str, torch.Tensor],
        tokens: dict[str, int],
        accum_h_fn,
        accum_d_fn,
        *,
        on_materialize=None,
    ) -> None:
        for owner in list(self._aliases):
            self.flush_lagging(
                owner, H, dXXT, tokens, accum_h_fn, accum_d_fn, on_materialize=on_materialize
            )

    def try_dedup(
        self,
        name: str,
        raw_x: torch.Tensor,
        x: torch.Tensor,
        ref_raw: torch.Tensor | None,
        H: dict[str, torch.Tensor],
        dXXT: dict[str, torch.Tensor],
        tokens: dict[str, int],
        accum_h_fn,
        accum_d_fn,
        *,
        on_materialize=None,
    ) -> tuple[bool, tuple, torch.Tensor | None, tuple | None]:
        xsig = _input_sig(raw_x)
        rf, rsig = self._ref_sig(ref_raw)
        n_toks = x.shape[0]
        owner = self.alias_of[name]
        if owner is not None:
            rec = self._rewind.get(owner)
            if (
                rec is not None
                and tokens[name] + n_toks == tokens[owner]
                and _sig_matches(x, xsig, rec[2], rec[3])
                and self._ref_matches(ref_raw, rf, rsig, rec[4], rec[6], rec[7])
            ):
                tokens[name] += n_toks
                self.hits += 1
                self._maybe_release_rewind(owner, tokens)
                return True, xsig, rf, rsig
            self.materialize(
                name,
                owner,
                H,
                dXXT,
                tokens,
                accum_h_fn,
                accum_d_fn,
                on_materialize=on_materialize,
            )

        if name in self._aliases:
            self.flush_lagging(
                name, H, dXXT, tokens, accum_h_fn, accum_d_fn, on_materialize=on_materialize
            )

        if tokens[name] == 0:
            for cand_owner, drec in reversed(self._discover.items()):
                xref, cxsig, cxprobe, rref, crsig, crprobe, _cn = drec
                if xref() is None:
                    continue
                saved_ref = rref() if rref is not None else None
                if (
                    tokens[cand_owner] == n_toks
                    and _sig_matches(x, xsig, cxsig, cxprobe)
                    and self._ref_matches(ref_raw, rf, rsig, saved_ref, crsig, crprobe)
                ):
                    self.alias_of[name] = cand_owner
                    self._aliases.setdefault(cand_owner, set()).add(name)
                    tokens[name] = n_toks
                    self.hits += 1
                    return True, xsig, rf, rsig

        return False, xsig, rf, rsig

    def record_owner(
        self,
        owner: str,
        raw_x: torch.Tensor,
        x: torch.Tensor,
        xsig: tuple,
        ref_raw: torch.Tensor | None,
        rf: torch.Tensor | None,
        rsig: tuple | None,
        n_toks: int,
        owner_total_tokens: int,
    ) -> None:
        is_first = owner_total_tokens == n_toks
        has_aliases = owner in self._aliases
        dxprobe = _tensor_probe(x) if (xsig[4] is None and is_first) else None
        drprobe = (
            _tensor_probe(rf)
            if (is_first and rsig is not None and rsig[4] is None and rf is not None)
            else None
        )
        if has_aliases:
            rxprobe = (
                (dxprobe if is_first else _tensor_probe(x))
                if (xsig[4] is None and not x.is_cuda)
                else None
            )
            rrprobe = (
                (drprobe if is_first else _tensor_probe(rf))
                if (rsig is not None and rsig[4] is None and rf is not None and not rf.is_cuda)
                else None
            )
            self._rewind[owner] = (
                raw_x,
                x,
                xsig,
                rxprobe,
                ref_raw,
                rf,
                rsig,
                rrprobe,
                n_toks,
            )
        if is_first:
            try:
                xref = weakref.ref(raw_x)
            except TypeError:
                xref = None
            rref = None
            if ref_raw is not None:
                try:
                    rref = weakref.ref(ref_raw)
                except TypeError:
                    rref = None
            if xref is not None:
                self._discover[owner] = (xref, xsig, dxprobe, rref, rsig, drprobe, n_toks)
                self._discover.move_to_end(owner)
                for k_old in list(self._discover):
                    if self._discover[k_old][0]() is None:
                        self._discover.pop(k_old, None)
                while len(self._discover) > 8:
                    self._discover.popitem(last=False)

    def clear_ephemeral(self) -> None:
        self._discover.clear()
        self._rewind.clear()

    def clear_all(self) -> None:
        self.clear_ephemeral()
        self._aliases.clear()


class HessianCollector:
    """H = X^T X per layer, kept wherever the arithmetic happens.

    The accumulators used to live on the host, so every layer copied a k x k
    block across PCIe on every forward pass and blocked on it. At 254 layers
    that is 254 synchronous transfers per pass, and it dominated calibration:
    24.4s per forward against 1.2s once the same accumulators stay on the GPU.
    Nothing about the arithmetic changes -- the same matmul feeds the same
    in-order add -- so the Hessians agree to fp32 rounding.

    The GPU is used only when the accumulators fit one pass of `gpu_budget`;
    otherwise this falls back to the host, where `max_bytes` applies as before.

    The matmul is fused into `addmm_` and fed fp32 chunks of `chunk_bytes`
    rows: the product is k x k whatever the chunking, so splitting only adds
    k x k writes, and a full fp32 copy of the activations is what the chunk
    bounds. On the GPU the product runs in TF32 (`_tf32`).
    """

    def __init__(
        self,
        shapes: dict[str, tuple[int, ...]],
        max_bytes: int = 8 << 30,
        chunk_bytes: int = 256 << 20,
        native: dict[str, list[torch.Tensor]] | None = None,
        delta_only: bool = False,
        device: str | None = None,
        compute_dtype: str = "auto",
        dedup: bool = True,
        streaming_native: bool = False,
        consume_native: bool = False,
        hessian_block: int | str | None = None,
    ):
        self.compute_dtype = compute_dtype
        self._warned_fp32_bf16 = False
        self.shapes = dict(shapes)
        self.k = {n: s[-1] for n, s in shapes.items()}
        self.delta_only = delta_only
        self.native = native
        self.streaming_native = bool(streaming_native)
        self.consume_native = bool(consume_native)
        self._step_native: dict[str, list[torch.Tensor]] | None = None
        self._step_calls: dict[str, int] = {}
        self.paused = False
        has_delta = (native is not None) or self.streaming_native
        if has_delta or hessian_block is None:
            self.hessian_block: int | str | None = None
        elif hessian_block == "diag":
            self.hessian_block = "diag"
        elif isinstance(hessian_block, int) and hessian_block > 0:
            self.hessian_block = int(hessian_block)
        else:
            self.hessian_block = None

        # Packed lower-triangle Triton SYRK cuts GPU accumulator VRAM in half
        # (~2*K^2 vs 4*K^2) and eliminates the temporary fp32 activation cast.
        # Block-diagonal mode shrinks VRAM another 8x–32x; `diag` uses 1-D [K] only.
        can_triton_cuda = (not delta_only) and triton_available("cuda")
        gpu_total = estimate_hessian_gpu_bytes(
            self.shapes,
            packed=can_triton_cuda,
            dedup=bool(dedup and not delta_only and len(self.k) > 1),
            hessian_block=self.hessian_block,
        )
        if self.hessian_block == "diag":
            from .block_diag import diag_bytes

            host_total = sum(diag_bytes(k) for k in self.k.values())
        elif isinstance(self.hessian_block, int):
            from .block_diag import block_diag_dense_bytes

            host_total = sum(block_diag_dense_bytes(k, self.hessian_block) for k in self.k.values())
        else:
            host_total = sum(k * k * 4 for k in self.k.values())
        factor = 2 if has_delta else 1
        if device is None:
            device = "cuda" if _fits_vram(gpu_total * factor) else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cpu" and host_total * factor > max_bytes:
            raise RuntimeError(
                f"hessians need {host_total * factor / 2**30:.1f} GiB > limit "
                f"{max_bytes / 2**30:.1f} GiB; raise calibration.max_ram_gb or set "
                "calibration.global.groups to split the passes"
            )

        self._use_packed = (
            self.device.type == "cuda"
            and not delta_only
            and self.hessian_block != "diag"
            and triton_available(self.device)
        )
        if self.hessian_block == "diag":
            self._is_packed: dict[str, bool] = {n: False for n in self.k}
        elif isinstance(self.hessian_block, int):
            self._is_packed = {n: bool(self._use_packed) for n in self.k}
        else:
            self._is_packed = {
                n: bool(self._use_packed and k >= MIN_PACKED_K) for n, k in self.k.items()
            }
        # Shared-input deduplication via Copy-on-Divergence (dedup.py).
        self._tracker: SharedInputTracker | None = (
            SharedInputTracker(self.k)
            if (dedup and not has_delta and not delta_only and len(self.k) > 1)
            else None
        )
        self._delta_tracker: _DeltaSharedTracker | None = (
            _DeltaSharedTracker(self.k)
            if (dedup and has_delta and not delta_only and len(self.k) > 1)
            else None
        )

        if self._tracker is not None or self._delta_tracker is not None:
            self.H: dict[str, torch.Tensor] = {}
        else:
            self.H = {n: self._alloc_h(n) for n in self.k}
        self.tokens = {n: 0 for n in self.k}
        self.chunk_bytes = chunk_bytes
        if has_delta:
            if self._delta_tracker is not None:
                self.dXXT: dict[str, torch.Tensor] | None = {}
            else:
                self.dXXT = {
                    n: torch.zeros(k, k, dtype=torch.float32, device=self.device)
                    for n, k in self.k.items()
                }
        else:
            self.dXXT = None
        self._calls = {n: 0 for n in self.k}
        self._dxxt_dropped = {n: 0 for n in self.k}
        self._handles = []
        self._forced_modules = []
        self.unseen_layers: list[str] = []
        # Per-layer activation amax kept on the activation's device (no CPU sync
        # during forward); converted to Python floats once inside finish*().
        self._amax_tensors: dict[str, torch.Tensor] = {}
        self._prev_owner_amax: dict[str, torch.Tensor | None] = {}
        self.input_amax: dict[str, float] = {}

    def set_step_native(self, refs: dict[str, list[torch.Tensor]]) -> None:
        """Supply on-device reference inputs for the current streaming block call."""
        self._step_native = refs
        self._step_calls = {n: 0 for n in self.k}

    def clear_step_native(self) -> None:
        self._step_native = None
        self._step_calls.clear()

    def _alloc_h(self, name: str) -> torch.Tensor:
        k = self.k[name]
        if self.hessian_block == "diag":
            return torch.zeros((k,), dtype=torch.float32, device=self.device)
        if isinstance(self.hessian_block, int):
            B = self.hessian_block
            if self._is_packed[name]:
                from .block_diag import block_diag_tile_count, block_diag_tile_size

                nt = block_diag_tile_count(k, B)
                tile = block_diag_tile_size(B)
                return torch.zeros((nt, tile, tile), dtype=torch.float32, device=self.device)
            n_blocks = (k + B - 1) // B
            return torch.zeros((n_blocks, B, B), dtype=torch.float32, device=self.device)
        if self._is_packed[name]:
            nt = packed_tile_count(k, SYRK_TILE)
            return torch.zeros((nt, SYRK_TILE, SYRK_TILE), dtype=torch.float32, device=self.device)
        return torch.zeros((k, k), dtype=torch.float32, device=self.device)

    def _alloc_d(self, name: str) -> torch.Tensor:
        k = self.k[name]
        return torch.zeros((k, k), dtype=torch.float32, device=self.device)

    def _use_tf32(self, x_dtype: torch.dtype, host: bool) -> bool:
        return (
            (not host)
            and self.compute_dtype != "fp32"
            and (x_dtype != torch.float32 or self.compute_dtype == "bf16")
        )

    def _accum_dxxt(
        self, name: str, x: torch.Tensor, ref: torch.Tensor, alpha: float = 1.0
    ) -> None:
        assert self.dXXT is not None
        D = self.dXXT[name]
        want = self.k[name]
        host = self.device.type == "cpu"
        step = max(1, self.chunk_bytes // (4 * want))
        use_tf32 = self._use_tf32(x.dtype, host)
        ctx = _tf32(self.device) if use_tf32 else _tf32(torch.device("cpu"))
        ref_flat = _flatten(ref) if ref.ndim > 2 else ref
        if ref_flat.shape != x.shape:
            self._dxxt_dropped[name] = self._dxxt_dropped.get(name, 0) + 1
            return
        with ctx:
            for a in range(0, x.shape[0], step):
                part = x[a : a + step].float()
                ref_part = ref_flat[a : a + step]
                if ref_part.device != x.device or ref_part.dtype != torch.float32:
                    ref_part = ref_part.to(device=x.device, dtype=torch.float32)
                diff = ref_part - part
                if host:
                    D.add_((diff.T @ part).cpu(), alpha=alpha)
                else:
                    D.addmm_(diff.T, part, alpha=alpha)

    @property
    def aliased_layers(self) -> int:
        if self._tracker is not None:
            return self._tracker.aliased_layers
        if self._delta_tracker is not None:
            return sum(1 for v in self._delta_tracker.alias_of.values() if v is not None)
        return 0

    @property
    def dedup_hits(self) -> int:
        if self._tracker is not None:
            return self._tracker.hits
        if self._delta_tracker is not None:
            return self._delta_tracker.hits
        return 0

    @property
    def pending_rewinds(self) -> int:
        return 0 if self._tracker is None else self._tracker.pending_rewinds

    def _warn_fp32_to_bf16(self) -> None:
        if not self._warned_fp32_bf16:
            self._warned_fp32_bf16 = True
            print(
                "warning: FP32 activations cast to bf16 during Hessian SYRK "
                "(compute_dtype=bf16); precision loss may occur",
                file=sys.stderr,
                flush=True,
            )

    def _accum_h(self, name: str, x: torch.Tensor, alpha: float = 1.0) -> None:
        buf = self.H[name]
        want = self.k[name]
        if self.hessian_block == "diag":
            host = self.device.type == "cpu"
            # Cap temporary FP32 reduction workspace at ~64 MiB while staying 1 call
            # on normal 1024px layers (4096 x 2048 = 32 MiB).
            step = max(1, min(self.chunk_bytes, 64 << 20) // (4 * want))
            for a in range(0, x.shape[0], step):
                part = x[a : a + step]
                if part.dtype == torch.float32 and self.compute_dtype == "bf16":
                    self._warn_fp32_to_bf16()
                    part = part.to(torch.bfloat16)
                sq = torch.linalg.vector_norm(part, ord=2, dim=0, dtype=torch.float32).square_()
                buf.add_(sq.cpu() if host else sq, alpha=alpha)
            return
        if isinstance(self.hessian_block, int):
            B = self.hessian_block
            if self._is_packed[name]:
                from .kernels import syrk_block_diag_tiles

                xin = x
                if xin.dtype == torch.float32 and self.compute_dtype == "bf16":
                    self._warn_fp32_to_bf16()
                    xin = xin.to(torch.bfloat16)
                elif xin.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                    xin = xin.float()
                ieee_fp32 = self.compute_dtype != "bf16"
                syrk_block_diag_tiles(xin, buf, block_size=B, alpha=alpha, ieee_fp32=ieee_fp32)
                return

            host = self.device.type == "cpu"
            step = max(1, self.chunk_bytes // (4 * want))
            use_tf32 = self._use_tf32(x.dtype, host)
            ctx = _tf32(self.device) if use_tf32 else _tf32(torch.device("cpu"))
            n_full, rem = divmod(want, B)
            with ctx:
                for a in range(0, x.shape[0], step):
                    part = x[a : a + step]
                    if part.dtype == torch.float32 and self.compute_dtype == "bf16":
                        self._warn_fp32_to_bf16()
                        part = part.to(torch.bfloat16).float()
                    else:
                        part = part.float()
                    m_c = part.shape[0]
                    if n_full > 0:
                        xb = part[:, : n_full * B].reshape(m_c, n_full, B)
                        xb_t = xb.permute(1, 2, 0)
                        xb_r = xb.permute(1, 0, 2)
                        if host:
                            buf[:n_full].add_(torch.bmm(xb_t, xb_r).cpu(), alpha=alpha)
                        else:
                            buf[:n_full].baddbmm_(xb_t, xb_r, alpha=alpha)
                    if rem > 0:
                        xt = part[:, n_full * B :]
                        if host:
                            buf[n_full, :rem, :rem].add_((xt.T @ xt).cpu(), alpha=alpha)
                        else:
                            buf[n_full, :rem, :rem].addmm_(xt.T, xt, alpha=alpha)
            return

        if self._is_packed[name]:
            xin = x
            if xin.dtype == torch.float32 and self.compute_dtype == "bf16":
                self._warn_fp32_to_bf16()
                xin = xin.to(torch.bfloat16)
            elif xin.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                xin = xin.float()
            ieee_fp32 = self.compute_dtype != "bf16"
            syrk_packed_tiles(xin, buf, alpha=alpha, tile=SYRK_TILE, ieee_fp32=ieee_fp32)
            return

        host = self.device.type == "cpu"
        step = max(1, self.chunk_bytes // (4 * want))
        use_tf32 = self._use_tf32(x.dtype, host)
        ctx = _tf32(self.device) if use_tf32 else _tf32(torch.device("cpu"))
        with ctx:
            for a in range(0, x.shape[0], step):
                part = x[a : a + step]
                if part.dtype == torch.float32 and self.compute_dtype == "bf16":
                    self._warn_fp32_to_bf16()
                    part = part.to(torch.bfloat16).float()
                else:
                    part = part.float()
                if host:
                    buf.add_((part.T @ part).cpu(), alpha=alpha)
                else:
                    buf.addmm_(part.T, part, alpha=alpha)

    def attach(self, model) -> None:
        resolved = resolve_modules(model, self.shapes)
        for name, module in resolved.items():
            if enable_force_forward(module):
                self._forced_modules.append(module)
            self._handles.append(module.register_forward_pre_hook(self._hook(name)))

    def _update_amax(self, name: str, val: torch.Tensor, *, save_prev: bool = False) -> None:
        cur = self._amax_tensors.get(name)
        if save_prev:
            self._prev_owner_amax[name] = cur
        if cur is None:
            self._amax_tensors[name] = val
        else:
            if cur.device != val.device:
                val = val.to(cur.device)
            self._amax_tensors[name] = torch.maximum(cur, val)

    def _on_materialize_amax(self, alias_name: str, owner: str, behind: bool) -> None:
        src_t = self._prev_owner_amax.get(owner) if behind else self._amax_tensors.get(owner)
        if src_t is not None:
            self._amax_tensors[alias_name] = src_t

    def _finalize_input_amax(self, active_layers) -> None:
        out: dict[str, float] = {}
        for name in active_layers:
            t = self._amax_tensors.get(name)
            if t is not None:
                out[name] = float(t.item())
        alias_map = (
            self._tracker.alias_of
            if self._tracker is not None
            else (self._delta_tracker.alias_of if self._delta_tracker is not None else None)
        )
        if alias_map is not None:
            for name, owner in alias_map.items():
                if name in active_layers and name not in out and owner in out:
                    out[name] = out[owner]
        self.input_amax = out
        self._amax_tensors.clear()
        self._prev_owner_amax.clear()

    def _next_native_ref(self, name: str, want_shape: tuple[int, ...]) -> torch.Tensor | None:
        if self.streaming_native:
            if not self._step_native:
                return None
            lst = self._step_native.get(name) or []
            idx = self._step_calls.get(name, 0)
            self._step_calls[name] = idx + 1
            if idx < len(lst):
                ref = lst[idx]
                rf = _flatten(ref) if ref.ndim > 2 else ref
                if rf.shape == want_shape:
                    return ref
            return None
        if self.native is None:
            return None
        captured = self.native.get(name) or []
        idx = self._calls[name]
        self._calls[name] = idx + 1
        if idx < len(captured):
            ref = captured[idx]
            if self.consume_native:
                captured[idx] = None
            if ref is not None:
                rf = _flatten(ref) if ref.ndim > 2 else ref
                if rf.shape == want_shape:
                    return ref
        return None

    def _hook(self, name: str):
        want = self.k[name]
        has_delta = self.dXXT is not None

        def hook(_module, args):
            if self.paused:
                return
            raw_x = args[0]
            if not isinstance(raw_x, torch.Tensor) or raw_x.shape[-1] != want:
                return
            with _pause_malloc_graph():
                x = _flatten(raw_x.detach())

                # Fast path: shared-input dedup + packed-tile SYRK (when no native delta)
                if not has_delta and not self.delta_only:
                    tracker = self._tracker
                    if tracker is not None:
                        deduped, sig = tracker.try_dedup(
                            name,
                            raw_x,
                            x,
                            self.H,
                            self.tokens,
                            self._accum_h,
                            on_materialize=self._on_materialize_amax,
                        )
                        if deduped:
                            return
                        if x.numel() > 0:
                            self._update_amax(
                                name,
                                _abs_amax(x),
                                save_prev=(name in tracker._aliases),
                            )
                        if name not in self.H:
                            self.H[name] = self._alloc_h(name)
                        self._accum_h(name, x, alpha=1.0)
                        self.tokens[name] += x.shape[0]
                        tracker.record_owner(name, raw_x, x, sig, x.shape[0], self.tokens[name])
                        return

                    if x.numel() > 0:
                        self._update_amax(name, _abs_amax(x))
                    self._accum_h(name, x, alpha=1.0)
                    self.tokens[name] += x.shape[0]
                    return

                # GPTAQ path (streaming GPU or legacy CPU reference inputs for dXXT)
                ref_raw = self._next_native_ref(name, tuple(x.shape)) if has_delta else None
                if has_delta and ref_raw is None:
                    self._dxxt_dropped[name] = self._dxxt_dropped.get(name, 0) + 1
                dtracker = self._delta_tracker
                if dtracker is not None and not self.delta_only:
                    assert self.dXXT is not None
                    deduped, xsig, rf, rsig = dtracker.try_dedup(
                        name,
                        raw_x,
                        x,
                        ref_raw,
                        self.H,
                        self.dXXT,
                        self.tokens,
                        self._accum_h,
                        self._accum_dxxt,
                        on_materialize=self._on_materialize_amax,
                    )
                    if deduped:
                        return
                    if x.numel() > 0:
                        self._update_amax(
                            name,
                            _abs_amax(x),
                            save_prev=(name in dtracker._aliases),
                        )
                    if name not in self.H:
                        self.H[name] = self._alloc_h(name)
                    if name not in self.dXXT:
                        self.dXXT[name] = self._alloc_d(name)
                    self._accum_h(name, x, alpha=1.0)
                    if ref_raw is not None:
                        self._accum_dxxt(name, x, ref_raw, alpha=1.0)
                    self.tokens[name] += x.shape[0]
                    dtracker.record_owner(
                        name, raw_x, x, xsig, ref_raw, rf, rsig, x.shape[0], self.tokens[name]
                    )
                    return

                if x.numel() > 0:
                    self._update_amax(name, _abs_amax(x))
                if not self.delta_only:
                    self._accum_h(name, x, alpha=1.0)
                if ref_raw is not None and self.dXXT is not None:
                    self._accum_dxxt(name, x, ref_raw, alpha=1.0)
                self.tokens[name] += x.shape[0]

        return hook

    def detach(self, *, clear_ephemeral: bool = False) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for module in self._forced_modules:
            disable_force_forward(module)
        self._forced_modules.clear()
        if clear_ephemeral:
            if self._tracker is not None:
                self._tracker.clear_ephemeral()
            if self._delta_tracker is not None:
                self._delta_tracker.clear_ephemeral()

    def take_delta(self) -> dict[str, torch.Tensor]:
        """The `(X - X~)ᵀX~` cross product, on the host, released on read.

        `finish()` drops the accumulators -- they only describe the pass that
        filled them -- so a caller that needs the delta takes it first.
        """
        if not self.dXXT:
            return {}
        if self._delta_tracker is not None:
            self._delta_tracker.flush_all(
                self.H,
                self.dXXT,
                self.tokens,
                self._accum_h,
                self._accum_dxxt,
                on_materialize=self._on_materialize_amax,
            )
        out = {n: t.cpu() for n, t in self.dXXT.items()}
        if self._delta_tracker is not None:
            for name, owner in self._delta_tracker.alias_of.items():
                if owner is not None and owner in out:
                    out[name] = out[owner]
        dropped_layers: list[str] = []
        for name in list(out):
            owner = self._delta_tracker.alias_of.get(name) if self._delta_tracker is not None else None
            if self._dxxt_dropped.get(name, 0) > 0 or (
                owner is not None and self._dxxt_dropped.get(owner, 0) > 0
            ):
                out.pop(name, None)
                dropped_layers.append(name)
        if dropped_layers:
            sample = ", ".join(sorted(dropped_layers)[:3])
            print(
                f"warning: GPTAQ dXXT dropped reference call(s) for {len(dropped_layers)} layer(s) "
                f"(e.g. {sample}) -> falling back to GPTQ for those layers",
                file=sys.stderr,
                flush=True,
            )
        self.dXXT = None
        return out

    def _validate_captured(self, *, allow_unseen: bool = False) -> list[str]:
        empty = sorted(n for n, t in self.tokens.items() if t == 0)
        if not empty:
            self.unseen_layers = []
            return []
        if not allow_unseen or len(empty) == len(self.tokens):
            raise RuntimeError(
                f"no activations captured for {len(empty)} layer(s): {empty[:5]} "
                "-- the sampler never ran them; they cannot be calibrated"
            )
        # Partial unexercised branches (e.g. dormant conditioning layers): drop
        # from accumulators so the pipeline keeps them at original precision
        # instead of aborting calibration or writing zero Hessians.
        for name in empty:
            self.H.pop(name, None)
            if self.dXXT is not None:
                self.dXXT.pop(name, None)
            if self._tracker is not None:
                self._tracker.alias_of.pop(name, None)
            if self._delta_tracker is not None:
                self._delta_tracker.alias_of.pop(name, None)
        self.unseen_layers = empty
        return empty

    def finish(self, *, allow_unseen: bool = False) -> dict[str, torch.Tensor]:
        """Return dense CPU FP32 Hessians `[K, K]` and release GPU buffers."""
        if self._tracker is not None:
            self._tracker.flush_all(self.H, self.tokens, self._accum_h, on_materialize=self._on_materialize_amax)
        if self._delta_tracker is not None and self.dXXT is not None:
            self._delta_tracker.flush_all(
                self.H,
                self.dXXT,
                self.tokens,
                self._accum_h,
                self._accum_dxxt,
                on_materialize=self._on_materialize_amax,
            )
        self.detach(clear_ephemeral=True)
        self._validate_captured(allow_unseen=allow_unseen)
        out: dict[str, torch.Tensor] = {}
        # Convert owner layers smallest-K first so GPU memory shrinks before
        # large layers allocate their dense temporary.
        for name in sorted(self.H, key=lambda n: self.k[n]):
            buf = self.H.pop(name)
            if self.hessian_block == "diag":
                out[name] = torch.diag(buf.float().cpu())
            elif isinstance(self.hessian_block, int):
                from .block_diag import pack_padded_blocks_tril_1d, unpack_block_tril_1d
                from .kernels import block_tiles_to_tril_1d

                B = self.hessian_block
                k = self.k[name]
                if self._is_packed[name]:
                    v = block_tiles_to_tril_1d(buf, k, B)
                else:
                    v = pack_padded_blocks_tril_1d(buf, k, B)
                out[name] = unpack_block_tril_1d(v, B).to_dense().cpu()
                del v
            elif self._is_packed[name]:
                out[name] = tiles_to_dense(buf, self.k[name], SYRK_TILE).cpu()
            else:
                out[name] = buf.cpu()
            del buf
        if self._tracker is not None:
            for name, owner in self._tracker.alias_of.items():
                if owner is not None and owner in out:
                    out[name] = out[owner].clone()
            self._finalize_input_amax(out)
            self._tracker.clear_all()
        elif self._delta_tracker is not None:
            for name, owner in self._delta_tracker.alias_of.items():
                if owner is not None and owner in out:
                    out[name] = out[owner]
            self._finalize_input_amax(out)
            self._delta_tracker.clear_all()
        else:
            self._finalize_input_amax(out)
        self.H = {}
        self.dXXT = None
        return out

    def finish_packed(self, dtype: str = "fp32", *, allow_unseen: bool = False):
        """Return 1-D packed lower triangles (`PackedTriangle`) directly on CPU.

        Converts each GPU layer straight to a compact 1-D lower triangle
        (`~1*K^2` bytes for fp16, `~2*K^2` for fp32) without ever materializing
        a dense `K x K` matrix or the int64 `_lower_index` cache on the host.
        """
        from .hessian import PackedTriangle, pack

        if self._tracker is not None:
            self._tracker.flush_all(self.H, self.tokens, self._accum_h, on_materialize=self._on_materialize_amax)
        if self._delta_tracker is not None and self.dXXT is not None:
            self._delta_tracker.flush_all(
                self.H,
                self.dXXT,
                self.tokens,
                self._accum_h,
                self._accum_dxxt,
                on_materialize=self._on_materialize_amax,
            )
        self.detach(clear_ephemeral=True)
        self._validate_captured(allow_unseen=allow_unseen)
        from .hessian import pack_corr16_tril_1d
        from .kernels import pack_corr16_tril_1d_gpu

        half = dtype == "fp16"
        corr16 = dtype == "corr16"
        B = self.hessian_block
        out: dict[str, PackedTriangle] = {}
        for name in sorted(self.H, key=lambda n: self.k[n]):
            buf = self.H.pop(name)
            k = self.k[name]
            if B == "diag":
                out[name] = PackedTriangle(
                    data=buf.float().cpu(), scale=None, k=k, block_size="diag"
                )
                del buf
                continue
            if isinstance(B, int):
                from .block_diag import pack_corr16_block_tril_1d, pack_padded_blocks_tril_1d
                from .kernels import block_tiles_to_tril_1d

                if self._is_packed[name]:
                    v = block_tiles_to_tril_1d(buf, k, B)
                else:
                    v = pack_padded_blocks_tril_1d(buf, k, B)
                del buf
                if corr16:
                    c_i16, diag_f32 = pack_corr16_block_tril_1d(v, B, k)
                    out[name] = PackedTriangle(
                        data=c_i16.cpu(),
                        diag=diag_f32.cpu(),
                        k=k,
                        block_size=B,
                    )
                elif half:
                    scale = v.abs().max()
                    if float(scale) > 0:
                        v.div_(scale)
                    out[name] = PackedTriangle(
                        data=v.to(torch.float16).cpu(),
                        scale=scale.float().reshape(1).cpu(),
                        k=k,
                        block_size=B,
                    )
                else:
                    out[name] = PackedTriangle(
                        data=v.float().cpu(), scale=None, k=k, block_size=B
                    )
                del v
                continue
            if self._is_packed[name]:
                v = tiles_to_tril_1d(buf, k, SYRK_TILE)
                del buf
            else:
                v = pack(buf.cpu())
                del buf
            if corr16:
                if v.is_cuda and triton_available(v.device):
                    c_i16, diag_f32 = pack_corr16_tril_1d_gpu(v, k)
                    out[name] = PackedTriangle(
                        data=c_i16.cpu(),
                        diag=diag_f32.cpu(),
                        k=k,
                    )
                else:
                    c_i16, diag_f32 = pack_corr16_tril_1d(v.cpu(), k)
                    out[name] = PackedTriangle(data=c_i16, diag=diag_f32, k=k)
            elif half:
                scale = v.abs().max()
                if float(scale) > 0:
                    v.div_(scale)
                out[name] = PackedTriangle(
                    data=v.to(torch.float16).cpu(),
                    scale=scale.float().reshape(1).cpu(),
                    k=k,
                )
            else:
                out[name] = PackedTriangle(data=v.float().cpu(), scale=None, k=k)
            del v
        if self._tracker is not None:
            for name, owner in self._tracker.alias_of.items():
                if owner is not None and owner in out:
                    ref = out[owner]
                    out[name] = PackedTriangle(
                        data=ref.data, scale=ref.scale, k=ref.k, diag=ref.diag, block_size=ref.block_size
                    )
            self._finalize_input_amax(out)
            self._tracker.clear_all()
        elif self._delta_tracker is not None:
            for name, owner in self._delta_tracker.alias_of.items():
                if owner is not None and owner in out:
                    ref = out[owner]
                    out[name] = PackedTriangle(
                        data=ref.data, scale=ref.scale, k=ref.k, diag=ref.diag, block_size=ref.block_size
                    )
            self._finalize_input_amax(out)
            self._delta_tracker.clear_all()
        else:
            self._finalize_input_amax(out)
        self.H = {}
        self.dXXT = None
        return out

    def stream_packed_to(
        self,
        writer,
        *,
        dtype: str = "fp32",
        base_bundles: list | None = None,
        aliases_out: dict[str, str] | None = None,
        layers_out: set[str] | None = None,
        allow_unseen: bool = False,
    ) -> set[str]:
        """Stream 1-D packed lower triangles directly from GPU into *writer*, one layer at a time.

        Optionally folds each layer with on-disk `base_bundles` in FP32 on the fly
        before writing in `dtype` (`fp32`, `corr16`, or `fp16`), keeping Host RAM
        bounded to a single layer (~160 MiB even for K=9216) instead of holding
        1x–2x full bundles in RAM. Returns the set of layers written in this pass.
        """
        from .hessian import pack, write_tril_fp32

        if self._tracker is not None:
            self._tracker.flush_all(
                self.H, self.tokens, self._accum_h, on_materialize=self._on_materialize_amax
            )
        if self._delta_tracker is not None and self.dXXT is not None:
            self._delta_tracker.flush_all(
                self.H,
                self.dXXT,
                self.tokens,
                self._accum_h,
                self._accum_dxxt,
                on_materialize=self._on_materialize_amax,
            )
        self.detach(clear_ephemeral=True)
        self._validate_captured(allow_unseen=allow_unseen)

        alias_map = (
            self._tracker.alias_of
            if self._tracker is not None
            else (self._delta_tracker.alias_of if self._delta_tracker is not None else {})
        )
        members_by_owner: dict[str, list[str]] = {owner: [owner] for owner in self.H}
        for alias, owner in alias_map.items():
            if owner is not None and owner in members_by_owner:
                members_by_owner[owner].append(alias)

        B = self.hessian_block
        use_gpu_corr16 = dtype == "corr16" and triton_available("cuda")
        pass_layers: set[str] = set()
        merge_list = list(base_bundles) if base_bundles else []

        for owner in sorted(self.H, key=lambda n: self.k[n]):
            buf = self.H.pop(owner)
            k = self.k[owner]
            if B == "diag":
                v = buf.float()
                del buf
            elif isinstance(B, int):
                from .block_diag import pack_padded_blocks_tril_1d
                from .kernels import block_tiles_to_tril_1d

                if self._is_packed[owner]:
                    v = block_tiles_to_tril_1d(buf, k, B)
                else:
                    v = pack_padded_blocks_tril_1d(buf, k, B)
                del buf
            elif self._is_packed[owner]:
                v = tiles_to_tril_1d(buf, k, SYRK_TILE)
                del buf
            else:
                v = pack(buf.cpu())
                del buf

            members = sorted(members_by_owner[owner])
            if not merge_list:
                canon_out = members[0]
                write_tril_fp32(
                    writer,
                    canon_out,
                    v.float(),
                    dtype=dtype,
                    k=k,
                    use_gpu_corr16=use_gpu_corr16,
                    block_size=B,
                )
                del v
                pass_layers.update(members)
                if layers_out is not None:
                    layers_out.update(members)
                if aliases_out is not None:
                    for other in members[1:]:
                        aliases_out[other] = canon_out
            else:
                v_cpu = v.float().cpu()
                del v
                by_sig: dict[tuple[str | None, ...], list[str]] = {}
                for m in members:
                    sig = tuple(b.canonical(m) if m in b else None for b in merge_list)
                    by_sig.setdefault(sig, []).append(m)
                sig_items = sorted(by_sig.items(), key=lambda kv: kv[1][0])
                for idx_sig, (sig, grp) in enumerate(sig_items):
                    acc = v_cpu if idx_sig == len(sig_items) - 1 else v_cpu.clone()
                    for b, b_canon in zip(merge_list, sig):
                        if b_canon is not None:
                            vb = b.get_tril_fp32(b_canon)
                            acc.add_(vb)
                            del vb
                    sub_owner = grp[0]
                    write_tril_fp32(
                        writer,
                        sub_owner,
                        acc,
                        dtype=dtype,
                        k=k,
                        use_gpu_corr16=use_gpu_corr16,
                        block_size=B,
                    )
                    del acc
                    pass_layers.update(grp)
                    if layers_out is not None:
                        layers_out.update(grp)
                    if aliases_out is not None:
                        for other in grp[1:]:
                            aliases_out[other] = sub_owner
                del v_cpu

        self._finalize_input_amax(pass_layers)
        if self._tracker is not None:
            self._tracker.clear_all()
        elif self._delta_tracker is not None:
            self._delta_tracker.clear_all()
        self.H = {}
        self.dXXT = None
        return pass_layers


class InputAmaxCollector:
    """Lightweight activation amax tracker (0 Hessian VRAM) for static `input_scale`.

    Used when `rules[].options.input_scale` is enabled on an `rtn` run or when
    reusing a legacy Hessian bundle whose manifest predates `input_amax`.
    """

    def __init__(self, shapes: dict[str, tuple[int, ...]]):
        self.shapes = dict(shapes)
        self.k = {n: s[-1] for n, s in shapes.items()}
        self.tokens = {n: 0 for n in self.k}
        self._amax_tensors: dict[str, torch.Tensor] = {}
        self._handles = []
        self._forced_modules = []
        self.unseen_layers: list[str] = []
        self.paused = False

    def attach(self, model) -> None:
        for name, module in resolve_modules(model, self.shapes).items():
            if enable_force_forward(module):
                self._forced_modules.append(module)
            self._handles.append(module.register_forward_pre_hook(self._hook(name)))

    def _hook(self, name: str):
        want = self.k[name]

        def hook(_module, args):
            if self.paused:
                return
            raw_x = args[0]
            if not isinstance(raw_x, torch.Tensor) or raw_x.shape[-1] != want or raw_x.numel() == 0:
                return
            with _pause_malloc_graph():
                val = _abs_amax(raw_x.detach())
                cur = self._amax_tensors.get(name)
                if cur is None:
                    self._amax_tensors[name] = val
                else:
                    if cur.device != val.device:
                        val = val.to(cur.device)
                    self._amax_tensors[name] = torch.maximum(cur, val)
                self.tokens[name] += raw_x.numel() // want

        return hook

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for module in self._forced_modules:
            disable_force_forward(module)
        self._forced_modules.clear()

    def finish(self, *, allow_unseen: bool = True) -> dict[str, float]:
        self.detach()
        empty = sorted(n for n, t in self.tokens.items() if t == 0)
        if empty and (not allow_unseen or len(empty) == len(self.tokens)):
            raise RuntimeError(
                f"no activations captured for {len(empty)} layer(s): {empty[:5]} "
                "-- the sampler never ran them; input_scale cannot be calibrated"
            )
        self.unseen_layers = empty
        out = {
            name: float(t.item())
            for name, t in self._amax_tensors.items()
            if self.tokens.get(name, 0) > 0
        }
        self._amax_tensors.clear()
        return out


class AWQCollector:
    """Lightweight per-channel activation collector for NVFP4 AWQ-Lite (0 Hessian VRAM).

    Captures exact per-channel `mean(|X|)` (`act_scale`) and `max(|X|)`
    (`act_amax_ch`) over every calibration token and call, plus a bounded
    strided token subsample (`<= max_calls * tokens_per_step` rows in BF16 on
    CPU, using deterministic reservoir sampling across calls so all prompts and
    denoising timesteps are represented evenly).

    Optimizations:
    - Copy-on-Divergence shared-input deduplication across sibling projections
      (e.g. `q/k/v/gate`, `mlp.gate/up`), cutting hook work and host RAM ~2x.
    - Single-pass fused Triton column reduction (`awq_col_abs_stats_accum`)
      with zero `[M, K]` `x.abs()` temporaries and zero steady-state allocations.
    - Asynchronous D2H staging through a bounded pinned host slab (64 MiB)
      flushed in batches instead of per-layer synchronous GPU->CPU stalls.
    """

    _STAGE_ELEMS = 32 * 1024 * 1024  # 64 MiB of BF16 elements

    def __init__(
        self,
        shapes: dict[str, tuple[int, ...]],
        *,
        tokens_per_step: int = 32,
        max_calls: int = 16,
        dedup: bool = True,
    ):
        self.shapes = dict(shapes)
        self.k = {n: s[-1] for n, s in shapes.items()}
        self.tokens_per_step = max(1, int(tokens_per_step))
        self.max_calls = max(1, int(max_calls))
        self._dedup = bool(dedup and len(self.k) > 1)
        self._act_sum: dict[str, torch.Tensor] = {}
        self._act_amax: dict[str, torch.Tensor] = {}
        self._calls: dict[str, int] = {n: 0 for n in self.k}
        self._tokens: dict[str, int] = {n: 0 for n in self.k}
        self._x_subs: dict[str, list[torch.Tensor | None]] = {n: [] for n in self.k}
        self._rngs: dict[str, random.Random] = {n: random.Random(0) for n in self.k}
        # Shared-input Copy-on-Divergence tracking
        self._alias_of: dict[str, str | None] = {n: None for n in self.k}
        self._aliases: dict[str, set[str]] = {}
        self._discover: OrderedDict[str, tuple[weakref.ref, tuple, torch.Tensor | None]] = OrderedDict()
        # owner -> (raw_x, sig, cpu_probe_or_None, prev_rng_state, mod_slot, prev_sub, prev_tokens)
        self._rewind: dict[str, tuple] = {}
        self._rewind_sum: dict[str, torch.Tensor] = {}
        self._rewind_amax: dict[str, torch.Tensor] = {}
        # Asynchronous pinned staging slab for CUDA -> CPU x_sub transfers
        self._stage_buf: torch.Tensor | None = None
        self._stage_pos: int = 0
        self._stage_entries: list[tuple[str, int, int, int, tuple[int, int]]] = []
        self._pin_failed: bool = False
        self._handles = []
        self._forced_modules = []
        self.unseen_layers: list[str] = []
        self.input_amax: dict[str, float] = {}
        self.paused = False

    @property
    def aliased_layers(self) -> int:
        return sum(1 for v in self._alias_of.values() if v is not None)

    def attach(self, model) -> None:
        for name, module in resolve_modules(model, self.shapes).items():
            if enable_force_forward(module):
                self._forced_modules.append(module)
            self._handles.append(module.register_forward_pre_hook(self._hook(name)))

    def flush_staged(self) -> None:
        """Complete any pending async D2H `x_sub` copies and move them to pageable CPU RAM."""
        if not self._stage_entries:
            return
        if torch.cuda.is_available():
            torch.cuda.current_stream().synchronize()
        buf = self._stage_buf
        assert buf is not None
        for name, slot, off, nelem, sh in self._stage_entries:
            self._x_subs[name][slot] = buf[off : off + nelem].view(sh).clone()
        self._stage_entries.clear()
        self._stage_pos = 0

    def _maybe_release_rewind(self, owner: str) -> None:
        if owner not in self._rewind:
            return
        group = self._aliases.get(owner)
        if not group or all(self._calls[a] == self._calls[owner] for a in group):
            self._rewind.pop(owner, None)

    def _materialize(self, alias_name: str, owner: str) -> None:
        """Split `alias_name` out of `owner` with exact accumulated stats and reservoir state."""
        self.flush_staged()
        rec = self._rewind.get(owner)
        behind = rec is not None and (self._calls[alias_name] + 1 == self._calls[owner])
        with _pause_malloc_graph():
            if behind:
                self._act_sum[alias_name] = self._rewind_sum[owner].clone()
                self._act_amax[alias_name] = self._rewind_amax[owner].clone()
            else:
                self._act_sum[alias_name] = self._act_sum[owner].clone()
                self._act_amax[alias_name] = self._act_amax[owner].clone()

        subs = list(self._x_subs[owner])
        if behind:
            assert rec is not None
            _, _, _, prev_rng, mod_slot, prev_sub, prev_tokens = rec
            if mod_slot == -1:
                if subs:
                    subs.pop()
            elif mod_slot is not None and mod_slot < len(subs):
                subs[mod_slot] = prev_sub
            self._rngs[alias_name].setstate(prev_rng)
            self._tokens[alias_name] = prev_tokens
        else:
            self._rngs[alias_name].setstate(self._rngs[owner].getstate())
            self._tokens[alias_name] = self._tokens[owner]
        self._x_subs[alias_name] = subs

        self._alias_of[alias_name] = None
        group = self._aliases.get(owner)
        if group is not None:
            group.discard(alias_name)
            if not group:
                self._aliases.pop(owner, None)
                self._rewind.pop(owner, None)
                self._rewind_sum.pop(owner, None)
                self._rewind_amax.pop(owner, None)
                return
        self._maybe_release_rewind(owner)

    def _flush_lagging(self, owner: str) -> None:
        group = self._aliases.get(owner)
        if not group:
            self._rewind.pop(owner, None)
            return
        owner_calls = self._calls[owner]
        for alias_name in [a for a in list(group) if self._calls[a] < owner_calls]:
            self._materialize(alias_name, owner)
        self._maybe_release_rewind(owner)

    def _rewind_matches(self, raw_x: torch.Tensor, x: torch.Tensor, sig: tuple, rec: tuple) -> bool:
        _ref_raw, rec_sig, rec_probe = rec[0], rec[1], rec[2]
        if sig != rec_sig:
            return False
        if rec_sig[4] is not None:
            return True
        if rec_probe is not None:
            return bool(torch.equal(_tensor_probe(x), rec_probe))
        # `_ref_raw` stays alive in `rec` until all aliases finish, preventing
        # CUDA `data_ptr()` ABA reuse, and call-0 discovery already probed content.
        return True

    def _stage_x_sub(
        self, name: str, x: torch.Tensor, slot: int, tok_cap: int, want: int, call_idx: int = 0
    ) -> None:
        subs = self._x_subs[name]
        m_tok = x.shape[0]
        if m_tok > tok_cap:
            stride = max(1, m_tok // tok_cap)
            # Prime-stepped phase offset breaks spatial column-0 aliasing when stride
            # divides the 2-D patch width (e.g. 64x64 latent -> stride=128 at tok_cap=32).
            offset = (int(call_idx) * 17) % stride
        else:
            stride = 1
            offset = 0
        if not x.is_cuda or self._pin_failed:
            if m_tok <= tok_cap:
                sub = x.to(device="cpu", dtype=torch.bfloat16, copy=True)
            else:
                sub = x[offset::stride][:tok_cap].to(device="cpu", dtype=torch.bfloat16, copy=True)
            if slot == -1:
                subs.append(sub)
            else:
                subs[slot] = sub
            return

        with _pause_malloc_graph():
            if m_tok <= tok_cap:
                src_gpu = x.to(dtype=torch.bfloat16).contiguous()
            else:
                src_gpu = x[offset::stride][:tok_cap].to(dtype=torch.bfloat16).contiguous()
            n_rows = src_gpu.shape[0]
            need = n_rows * want

            if self._stage_buf is None or self._stage_buf.numel() < need:
                self.flush_staged()
                cap = max(self._STAGE_ELEMS, need * 2)
                try:
                    self._stage_buf = torch.empty(cap, dtype=torch.bfloat16, pin_memory=True)
                except RuntimeError:
                    self._pin_failed = True
                    self._stage_buf = None
                    sub = src_gpu.to(device="cpu", copy=True)
                    if slot == -1:
                        subs.append(sub)
                    else:
                        subs[slot] = sub
                    return
                self._stage_pos = 0

            if self._stage_pos + need > self._stage_buf.numel():
                self.flush_staged()

            dst_view = self._stage_buf[self._stage_pos : self._stage_pos + need].view(n_rows, want)
            dst_view.copy_(src_gpu, non_blocking=True)
            if slot == -1:
                subs.append(None)
                target_slot = len(subs) - 1
            else:
                target_slot = slot
            self._stage_entries.append((name, target_slot, self._stage_pos, need, (n_rows, want)))
            self._stage_pos += need

    def _hook(self, name: str):
        want = self.k[name]
        tok_cap = self.tokens_per_step
        call_cap = self.max_calls

        def hook(_module, args):
            if self.paused:
                return
            raw_x = args[0]
            if not isinstance(raw_x, torch.Tensor) or raw_x.shape[-1] != want or raw_x.numel() == 0:
                return
            x = _flatten(raw_x.detach())

            sig = None
            if self._dedup:
                sig = _input_sig(raw_x)
                owner = self._alias_of[name]
                if owner is not None:
                    rec = self._rewind.get(owner)
                    if (
                        rec is not None
                        and self._calls[name] + 1 == self._calls[owner]
                        and self._rewind_matches(raw_x, x, sig, rec)
                    ):
                        self._calls[name] += 1
                        self._tokens[name] += int(x.shape[0])
                        self._maybe_release_rewind(owner)
                        return
                    self._materialize(name, owner)

                if name in self._aliases:
                    self._flush_lagging(name)

                if self._calls[name] == 0:
                    for cand_owner, (cref, csig, cprobe) in reversed(self._discover.items()):
                        if cref() is None:
                            continue
                        if self._calls[cand_owner] == 1 and sig == csig:
                            with _pause_malloc_graph():
                                matched = _sig_matches(x, sig, csig, cprobe)
                            if not matched:
                                continue
                            self._alias_of[name] = cand_owner
                            self._aliases.setdefault(cand_owner, set()).add(name)
                            self._calls[name] = 1
                            self._tokens[name] = self._tokens[cand_owner]
                            if cand_owner not in self._rewind_sum:
                                with _pause_malloc_graph():
                                    self._rewind_sum[cand_owner] = torch.empty_like(
                                        self._act_sum[cand_owner]
                                    )
                                    self._rewind_amax[cand_owner] = torch.empty_like(
                                        self._act_amax[cand_owner]
                                    )
                            return

            has_aliases = self._dedup and (name in self._aliases)
            prev_rng = None
            prev_sub = None
            prev_tokens = self._tokens[name]
            is_first = name not in self._act_sum
            with _pause_malloc_graph():
                if is_first:
                    self._act_sum[name] = torch.empty(want, dtype=torch.float64, device=x.device)
                    self._act_amax[name] = torch.empty(want, dtype=torch.float32, device=x.device)
                elif has_aliases:
                    self._rewind_sum[name].copy_(self._act_sum[name])
                    self._rewind_amax[name].copy_(self._act_amax[name])
                    prev_rng = self._rngs[name].getstate()

                awq_col_abs_stats_accum(
                    x, self._act_sum[name], self._act_amax[name], is_first=is_first
                )

            call_idx = self._calls[name]
            self._calls[name] = call_idx + 1
            self._tokens[name] = prev_tokens + int(x.shape[0])

            # Deterministic reservoir sampling over forward calls so early and
            # late timesteps/prompts share equal representation within bounded RAM.
            subs = self._x_subs[name]
            slot: int | None
            if len(subs) < call_cap:
                slot = -1
            else:
                j = self._rngs[name].randrange(call_idx + 1)
                slot = j if j < call_cap else None

            if has_aliases and slot is not None and slot >= 0:
                if subs[slot] is None or any(
                    en == name and es == slot for en, es, *_ in self._stage_entries
                ):
                    self.flush_staged()
                prev_sub = subs[slot]

            if slot is not None:
                self._stage_x_sub(name, x, slot, tok_cap, want, call_idx)

            if self._dedup:
                assert sig is not None
                if has_aliases:
                    cpu_probe = _tensor_probe(x) if (sig[4] is None and not x.is_cuda) else None
                    self._rewind[name] = (
                        raw_x,
                        sig,
                        cpu_probe,
                        prev_rng,
                        slot,
                        prev_sub,
                        prev_tokens,
                    )
                if call_idx == 0:
                    try:
                        ref = weakref.ref(raw_x)
                    except TypeError:
                        ref = None
                    if ref is not None:
                        if sig[4] is None:
                            with _pause_malloc_graph():
                                probe = _tensor_probe(x)
                        else:
                            probe = None
                        self._discover[name] = (ref, sig, probe)
                        self._discover.move_to_end(name)
                        for k_old in list(self._discover):
                            if self._discover[k_old][0]() is None:
                                self._discover.pop(k_old, None)
                        while len(self._discover) > 8:
                            self._discover.popitem(last=False)

        return hook

    def detach(self, *, clear_rewind: bool = False) -> None:
        self.flush_staged()
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for module in self._forced_modules:
            disable_force_forward(module)
        self._forced_modules.clear()
        self._discover.clear()
        if clear_rewind:
            self._rewind.clear()
            self._rewind_sum.clear()
            self._rewind_amax.clear()
        self._stage_buf = None
        self._stage_pos = 0

    def finish(self, *, allow_unseen: bool = True):
        from .awq import AWQStats

        self.flush_staged()
        if self._dedup:
            for owner in list(self._aliases):
                self._flush_lagging(owner)
        self.detach(clear_rewind=True)
        empty = sorted(n for n, c in self._calls.items() if c == 0)
        if empty and (not allow_unseen or len(empty) == len(self._calls)):
            raise RuntimeError(
                f"no activations captured for {len(empty)} layer(s): {empty[:5]} "
                "-- the sampler never ran them; AWQ cannot be calibrated"
            )
        self.unseen_layers = empty
        out: dict[str, AWQStats] = {}
        in_amax: dict[str, float] = {}
        for name in self.k:
            if self._alias_of.get(name) is not None:
                continue
            tok = self._tokens[name]
            if tok <= 0:
                continue
            sc = (self._act_sum[name] / float(tok)).to(torch.float32).cpu()
            am = self._act_amax[name].cpu()
            subs = [t for t in self._x_subs[name] if t is not None]
            x_cat = (
                torch.cat(subs, dim=0)
                if subs
                else torch.empty((0, self.k[name]), dtype=torch.bfloat16)
            )
            out[name] = AWQStats(act_scale=sc, act_amax_ch=am, x_sub=x_cat)
            in_amax[name] = float(am.max().item()) if am.numel() else 0.0
        for name, owner in self._alias_of.items():
            if owner is not None and owner in out:
                out[name] = out[owner]
                in_amax[name] = in_amax[owner]
        self.input_amax = in_amax
        self._act_sum.clear()
        self._act_amax.clear()
        self._x_subs.clear()
        self._aliases.clear()
        return out
