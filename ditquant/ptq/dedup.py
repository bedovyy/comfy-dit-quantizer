"""Copy-on-Divergence (CoD) shared-input deduplication for Hessian collection.

Linear projections that receive the exact same activation tensor in a block
(e.g. `q_proj`/`k_proj`/`v_proj` or `gate_proj`/`up_proj`) share a single
Hessian accumulator and skip redundant SYRK launches.

Safety invariants:
- Step-1 discovery holds only a `weakref.ref` to the live input tensor, pinning
  zero extra activation VRAM and preventing CUDA `data_ptr()` ABA aliasing.
- Rewind tensors for multi-step divergence/skip handling are held only while an
  owner has lagging aliases, and are dropped immediately once all aliases catch
  up (zero steady-state activation VRAM overhead).
- In-place tensor mutations are detected via `_version` for regular tensors and
  a 16-element content probe inside `torch.inference_mode()`.
"""
from __future__ import annotations

import weakref
from collections import OrderedDict
from collections.abc import Callable

import torch


def _tensor_version(x: torch.Tensor) -> int | None:
    """Return tensor version counter, or None for inference-mode tensors."""
    if x.is_inference():
        return None
    return int(x._version)


def _tensor_probe(x: torch.Tensor) -> torch.Tensor:
    """Tiny 16-element strided snapshot spanning the whole tensor to guard against in-place edits."""
    flat = x.reshape(-1)
    n = flat.numel()
    if n <= 16:
        return flat.clone()
    step = max(1, (n - 1) // 15)
    head = flat[::step][:15]
    return torch.cat((head, flat[-1:])).clone()


def _input_sig(x: torch.Tensor) -> tuple:
    return (
        x.data_ptr(),
        tuple(x.shape),
        tuple(x.stride()),
        x.dtype,
        _tensor_version(x),
    )


def _sig_matches(
    x: torch.Tensor, sig: tuple, saved_sig: tuple, saved_probe: torch.Tensor | None
) -> bool:
    if sig != saved_sig:
        return False
    if saved_probe is None:
        return True
    return bool(torch.equal(_tensor_probe(x), saved_probe))


class SharedInputTracker:
    """Tracks shared-input aliases and Copy-on-Divergence splits across layers."""

    def __init__(self, layers: list[str] | dict[str, int]):
        self.alias_of: dict[str, str | None] = {n: None for n in layers}
        self._aliases: dict[str, set[str]] = {}
        self._discover: OrderedDict[
            str, tuple[weakref.ref, tuple, int, torch.Tensor | None]
        ] = OrderedDict()
        # owner -> (raw_x, flat_x, sig, n_toks, probe_or_None)
        # Holding `raw_x` prevents CUDA/HIP `data_ptr()` ABA reuse while aliases lag.
        self._rewind: dict[
            str, tuple[torch.Tensor, torch.Tensor, tuple, int, torch.Tensor | None]
        ] = {}
        self.hits = 0

    @property
    def aliased_layers(self) -> int:
        return sum(1 for v in self.alias_of.values() if v is not None)

    @property
    def pending_rewinds(self) -> int:
        return len(self._rewind)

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
        tokens: dict[str, int],
        accum_fn: Callable[[str, torch.Tensor, float], None],
        *,
        on_materialize: Callable[[str, str, bool], None] | None = None,
    ) -> None:
        """Split `alias_name` out of `owner` with exact accumulated state."""
        H[alias_name] = H[owner].clone()
        rec = self._rewind.get(owner)
        behind = rec is not None and rec[3] > 0 and tokens[alias_name] + rec[3] == tokens[owner]
        if behind:
            assert rec is not None
            accum_fn(alias_name, rec[1], -1.0)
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
        tokens: dict[str, int],
        accum_fn: Callable[[str, torch.Tensor, float], None],
        *,
        on_materialize: Callable[[str, str, bool], None] | None = None,
    ) -> None:
        group = self._aliases.get(owner)
        if not group:
            self._rewind.pop(owner, None)
            return
        owner_toks = tokens[owner]
        for alias_name in [a for a in list(group) if tokens[a] < owner_toks]:
            self.materialize(
                alias_name, owner, H, tokens, accum_fn, on_materialize=on_materialize
            )
        self._maybe_release_rewind(owner, tokens)

    def flush_all(
        self,
        H: dict[str, torch.Tensor],
        tokens: dict[str, int],
        accum_fn: Callable[[str, torch.Tensor, float], None],
        *,
        on_materialize: Callable[[str, str, bool], None] | None = None,
    ) -> None:
        for owner in list(self._aliases):
            self.flush_lagging(owner, H, tokens, accum_fn, on_materialize=on_materialize)

    def try_dedup(
        self,
        name: str,
        raw_x: torch.Tensor,
        x: torch.Tensor,
        H: dict[str, torch.Tensor],
        tokens: dict[str, int],
        accum_fn: Callable[[str, torch.Tensor, float], None],
        *,
        on_materialize: Callable[[str, str, bool], None] | None = None,
    ) -> tuple[bool, tuple]:
        """Attempt to satisfy `name` via an existing owner; return `(deduped, sig)`."""
        sig = _input_sig(raw_x)
        n_toks = x.shape[0]
        owner = self.alias_of[name]
        if owner is not None:
            rec = self._rewind.get(owner)
            if (
                rec is not None
                and tokens[name] + n_toks == tokens[owner]
                and _sig_matches(x, sig, rec[2], rec[4])
            ):
                tokens[name] += n_toks
                self.hits += 1
                self._maybe_release_rewind(owner, tokens)
                return True, sig
            self.materialize(
                name, owner, H, tokens, accum_fn, on_materialize=on_materialize
            )

        # Owner about to advance: split any alias that skipped the previous step.
        if name in self._aliases:
            self.flush_lagging(name, H, tokens, accum_fn, on_materialize=on_materialize)

        # First call for this layer: check if a live owner just saw `raw_x`.
        if tokens[name] == 0:
            for cand_owner, (cref, csig, _cn, cprobe) in reversed(self._discover.items()):
                if cref() is None:
                    continue
                if tokens[cand_owner] == n_toks and _sig_matches(x, sig, csig, cprobe):
                    self.alias_of[name] = cand_owner
                    self._aliases.setdefault(cand_owner, set()).add(name)
                    tokens[name] = n_toks
                    self.hits += 1
                    return True, sig

        return False, sig

    def record_owner(
        self,
        owner: str,
        raw_x: torch.Tensor,
        x: torch.Tensor,
        sig: tuple,
        n_toks: int,
        owner_total_tokens: int,
    ) -> None:
        is_first = owner_total_tokens == n_toks
        has_aliases = owner in self._aliases
        discover_probe = _tensor_probe(x) if (sig[4] is None and is_first) else None
        if has_aliases:
            # On CUDA/HIP inside `torch.inference_mode()`, keeping `raw_x` alive
            # prevents allocator `data_ptr()` ABA reuse, and call-0 discovery
            # already verified content identity — skip per-step GPU->CPU sync probes.
            rewind_probe = (
                (discover_probe if is_first else _tensor_probe(x))
                if (sig[4] is None and not x.is_cuda)
                else None
            )
            self._rewind[owner] = (raw_x, x, sig, n_toks, rewind_probe)
        if is_first:
            try:
                ref = weakref.ref(raw_x)
            except TypeError:
                ref = None
            if ref is not None:
                self._discover[owner] = (ref, sig, n_toks, discover_probe)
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


# Known sibling projection leaf names that share an identical input activation
# tensor when they sit under the same parent module with matching input width K.
_QKV_LEAVES = frozenset(
    {"q", "k", "v", "wq", "wk", "wv", "q_proj", "k_proj", "v_proj", "to_q", "to_k", "to_v"}
)
_QKV_EXTRA_GATE = frozenset({"gate", "gate_proj"})
_MLP_PAIR_LEAVES = frozenset({"gate", "up", "gate_proj", "up_proj", "w1", "w3"})


def sibling_units(shapes: dict[str, tuple[int, ...]]) -> list[list[str]]:
    """Partition `shapes` into atomic sibling units for pass splitting and dedup sizing.

    Known shared-input sibling projections under the same non-empty parent module
    and identical input width `K` (e.g. `blocks.0.attn.{wq,wk,wv,gate}`,
    `blocks.0.self_attn.{q_proj,k_proj,v_proj}`, `blocks.0.mlp.{gate,up}`) stay
    in one unit so multi-pass splitting never breaks shared-input deduplication.
    Every other layer remains its own singleton unit.
    """
    by_parent_k: dict[tuple[str, int], list[tuple[str, str]]] = {}
    units: list[list[str]] = []
    for name in sorted(shapes):
        if "." not in name:
            units.append([name])
            continue
        parent, leaf = name.rsplit(".", 1)
        by_parent_k.setdefault((parent, int(shapes[name][-1])), []).append((name, leaf))

    for (_parent, _k), items in by_parent_k.items():
        if len(items) == 1:
            units.append([items[0][0]])
            continue
        qkv = [name for name, leaf in items if leaf in _QKV_LEAVES]
        claimed: set[str] = set()
        if len(qkv) >= 2:
            # Architectures like Krea2 run `attn.gate` on the exact same pre-norm
            # input as `attn.{wq,wk,wv}`.
            qkv_ext = qkv + [name for name, leaf in items if leaf in _QKV_EXTRA_GATE]
            units.append(sorted(qkv_ext))
            claimed.update(qkv_ext)
        mlp = [
            name
            for name, leaf in items
            if name not in claimed and leaf in _MLP_PAIR_LEAVES
        ]
        if len(mlp) >= 2:
            units.append(sorted(mlp))
            claimed.update(mlp)
        for name, _leaf in items:
            if name not in claimed:
                units.append([name])

    return units


def estimate_hessian_gpu_bytes(
    shapes: dict[str, tuple[int, ...]],
    *,
    packed: bool,
    dedup: bool = True,
    safety: float = 1.05,
    hessian_block: int | str | None = None,
) -> int:
    """Estimate FP32 Hessian accumulator bytes on GPU, accounting for sibling dedup.

    Each `sibling_units()` group shares one accumulator at runtime. When dedup
    reduces the predicted layer count, a small `safety` headroom (default 5%,
    clamped at the raw undeduped total) guards against unexpected divergence.
    """
    if not shapes:
        return 0
    if hessian_block == "diag":
        from .block_diag import diag_bytes

        def _layer_bytes(k: int) -> int:
            return diag_bytes(k)
    elif isinstance(hessian_block, int) and hessian_block > 0:
        from .block_diag import block_diag_dense_bytes, block_diag_tile_bytes

        def _layer_bytes(k: int) -> int:
            return (
                block_diag_tile_bytes(k, hessian_block)
                if packed
                else block_diag_dense_bytes(k, hessian_block)
            )
    else:
        from .kernels import packed_tile_bytes

        def _layer_bytes(k: int) -> int:
            return packed_tile_bytes(k) if packed else k * k * 4

    raw_total = sum(_layer_bytes(int(s[-1])) for s in shapes.values())
    if not dedup or len(shapes) <= 1:
        return raw_total

    units = sibling_units(shapes)
    if len(units) >= len(shapes):
        return raw_total
    dedup_total = sum(_layer_bytes(int(shapes[u[0]][-1])) for u in units)
    return min(raw_total, int(dedup_total * safety))
