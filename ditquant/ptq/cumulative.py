"""Cumulative calibration bundles: one growing file per settings.

H = sum over prompts of X^T X, so a calibration for `old + new` prompts only
has to measure the new ones. A cumulative bundle records the per-prompt hashes
it covers (`prompt_hashes` in its manifest) and lives under a prompt-free name
(`settings_key` + `-cum`), so extending it rewrites the same file and never
touches the prompt-keyed bundles. Existing prompt-keyed bundles are left alone
and serve as seeds for the first extension.

The manifest keeps the shape of an ordinary bundle; only a cumulative one adds
`prompt_hashes`, and its `prompts` field hashes that list instead of the prompt
texts (the texts of earlier prompts are not at hand when it is extended).
"""
from __future__ import annotations

from pathlib import Path

import torch

from ..safetensors_meta import (
    covered_prompt_hashes as covered,
)
from ..safetensors_meta import (
    hashes_hash16 as hashes_hash,
)
from ..safetensors_meta import (
    missing_prompt_indices as missing_indices,
)
from ..safetensors_meta import (
    prompt_hash16 as prompt_hash,
)
from ..safetensors_meta import (
    prompts_hash16 as prompts_hash,
)

__all__ = [
    "covered",
    "cumulative_path",
    "hashes_hash",
    "merge",
    "missing_indices",
    "prompt_hash",
    "prompts_hash",
]


def cumulative_path(hessian_dir: str | Path, identity: dict) -> Path:
    """<dir>/<model>-<settings_key>[-x<extras>]-cum.safetensors."""
    name = f"{identity['source']['sha256_16']}-{identity['settings_key']}"
    if identity.get("extras"):
        name += f"-x{identity['extras']}"
    return Path(hessian_dir) / f"{name}-cum.safetensors"


def _as_fp32_tril(val) -> tuple[torch.Tensor, int, int | str | None]:
    from .block_diag import block_tril_k_from_len
    from .hessian import PackedTriangle, _tril_size_from_len, pack

    if isinstance(val, PackedTriangle):
        v = val.to_fp32_tril()
        bs = val.block_size
        if val.k:
            k = int(val.k)
        elif bs == "diag":
            k = int(v.numel())
        elif isinstance(bs, int):
            k = block_tril_k_from_len(v.numel(), bs)
        else:
            k = _tril_size_from_len(v.numel())
        return v, k, bs
    if val.ndim == 1:
        v = val.float()
        return v, _tril_size_from_len(v.numel()), None
    return pack(val).float(), int(val.shape[0]), None


def merge(base: dict, new: dict) -> dict:
    """H_base + H_new in fp32, in place on `base`.

    Supports both dense 2-D tensors (legacy callers/tests) and 1-D
    `PackedTriangle` entries (full, block-diagonal, or 1-D diag) while
    preserving `block_size` and shared-input alias storage whenever both `base`
    and `new` share the exact same underlying tensors for a pair of layers.
    """
    from .hessian import PackedTriangle

    # Snapshot original (base_ptr, new_ptr) pairs AND total refcounts across ALL
    # entries in `base` (including layers absent from `new`) before any in-place
    # mutation, so an alias not present in `new` is never silently overwritten.
    base_refcount: dict[int, int] = {}
    for cur in base.values():
        cur_t = cur.data if isinstance(cur, PackedTriangle) else cur
        ptr = cur_t.data_ptr()
        base_refcount[ptr] = base_refcount.get(ptr, 0) + 1

    pair_sigs: dict[str, tuple[int, int]] = {}
    ptr_pairs: dict[int, set[tuple[int, int]]] = {}
    ptr_updates: dict[int, int] = {}
    for layer, h in new.items():
        if layer in base:
            cur = base[layer]
            cur_t = cur.data if isinstance(cur, PackedTriangle) else cur
            new_t = h.data if isinstance(h, PackedTriangle) else h
            psig = (cur_t.data_ptr(), new_t.data_ptr())
            pair_sigs[layer] = psig
            ptr_pairs.setdefault(psig[0], set()).add(psig)
            ptr_updates[psig[0]] = ptr_updates.get(psig[0], 0) + 1

    merged_pairs: dict[tuple[int, int], PackedTriangle | torch.Tensor] = {}
    for layer, h in new.items():
        if layer not in base:
            base[layer] = h
            continue
        cur = base[layer]
        psig = pair_sigs[layer]
        can_inplace = (
            len(ptr_pairs[psig[0]]) == 1
            and ptr_updates[psig[0]] == base_refcount[psig[0]]
        )
        if isinstance(cur, PackedTriangle) or isinstance(h, PackedTriangle) or cur.ndim == 1 or h.ndim == 1:
            if psig in merged_pairs:
                base[layer] = merged_pairs[psig]
                continue
            v_cur, k, bs_cur = _as_fp32_tril(cur)
            v_new, _k_new, bs_new = _as_fp32_tril(h)
            if bs_cur != bs_new:
                raise ValueError(
                    f"cannot merge Hessians with different hessian_block layouts for {layer}: "
                    f"{bs_cur!r} vs {bs_new!r}"
                )
            if (not can_inplace) and v_cur.data_ptr() == psig[0]:
                v_cur = v_cur.clone()
            v_cur = v_cur.add_(v_new)
            pt = PackedTriangle(data=v_cur, scale=None, k=k, block_size=bs_cur)
            base[layer] = pt
            merged_pairs[psig] = pt
        else:
            if psig in merged_pairs:
                base[layer] = merged_pairs[psig]
                continue
            dst = cur if (can_inplace and cur.dtype == torch.float32) else cur.float()
            dst.add_(h.float())
            base[layer] = dst
            merged_pairs[psig] = dst
    return base
