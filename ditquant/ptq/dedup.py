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

from collections import OrderedDict
from collections.abc import Callable
import weakref

import torch


def _tensor_version(x: torch.Tensor) -> int | None:
    """Return tensor version counter, or None for inference-mode tensors."""
    if x.is_inference():
        return None
    return int(x._version)


def _tensor_probe(x: torch.Tensor) -> torch.Tensor:
    """Tiny 16-element content snapshot to guard inference tensors against in-place edits."""
    k = x.shape[1]
    w = min(8, k)
    return torch.cat((x[0, :w], x[-1, k - w :])).clone()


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
        self._rewind: dict[str, tuple[torch.Tensor, tuple, int, torch.Tensor | None]] = {}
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
    ) -> None:
        """Split `alias_name` out of `owner` with exact accumulated state."""
        H[alias_name] = H[owner].clone()
        rec = self._rewind.get(owner)
        if rec is not None and tokens[alias_name] + rec[2] == tokens[owner]:
            accum_fn(alias_name, rec[0], -1.0)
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
    ) -> None:
        group = self._aliases.get(owner)
        if not group:
            self._rewind.pop(owner, None)
            return
        owner_toks = tokens[owner]
        for alias_name in [a for a in list(group) if tokens[a] < owner_toks]:
            self.materialize(alias_name, owner, H, tokens, accum_fn)
        self._maybe_release_rewind(owner, tokens)

    def flush_all(
        self,
        H: dict[str, torch.Tensor],
        tokens: dict[str, int],
        accum_fn: Callable[[str, torch.Tensor, float], None],
    ) -> None:
        for owner in list(self._aliases):
            self.flush_lagging(owner, H, tokens, accum_fn)

    def try_dedup(
        self,
        name: str,
        raw_x: torch.Tensor,
        x: torch.Tensor,
        H: dict[str, torch.Tensor],
        tokens: dict[str, int],
        accum_fn: Callable[[str, torch.Tensor, float], None],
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
                and _sig_matches(x, sig, rec[1], rec[3])
            ):
                tokens[name] += n_toks
                self.hits += 1
                self._maybe_release_rewind(owner, tokens)
                return True, sig
            self.materialize(name, owner, H, tokens, accum_fn)

        # Owner about to advance: split any alias that skipped the previous step.
        if name in self._aliases:
            self.flush_lagging(name, H, tokens, accum_fn)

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
        probe = _tensor_probe(x) if sig[4] is None else None
        if owner in self._aliases:
            self._rewind[owner] = (x, sig, n_toks, probe)
        if owner_total_tokens == n_toks:
            try:
                ref = weakref.ref(raw_x)
            except TypeError:
                ref = None
            if ref is not None:
                self._discover[owner] = (ref, sig, n_toks, probe)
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
