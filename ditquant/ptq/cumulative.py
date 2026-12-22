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

import hashlib
from collections import Counter
from pathlib import Path

import torch


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()[:16]


def prompts_hash(prompts: list[str]) -> str:
    """The hash of a prompt list, as the bundle key has always used it."""
    return hashlib.sha256("\n".join(prompts).encode()).hexdigest()[:16]


def hashes_hash(hashes: list[str]) -> str:
    """The hash of a per-prompt hash list: a cumulative bundle's `prompts`."""
    return hashlib.sha256("\n".join(hashes).encode()).hexdigest()[:16]


def covered(meta: dict) -> list[str] | None:
    """The prompt hashes a cumulative manifest records, or None otherwise.

    A manifest that carries `prompt_hashes` but whose `prompts` does not hash
    that list is not treated as cumulative: the field is then only a copy of
    an identity record, and the ordinary `prompts` check applies.
    """
    hashes = meta.get("prompt_hashes")
    if isinstance(hashes, list) and all(isinstance(h, str) for h in hashes):
        if meta.get("prompts") == hashes_hash(hashes):
            return hashes
    return None


def missing_indices(covered_hashes: list[str], wanted: list[str]) -> list[int] | None:
    """Indices of `wanted` not covered, or None when `covered` is not a subset.

    Multiset semantics: a prompt repeated twice in the run needs two covered
    copies. None means the bundle covers prompts this run does not ask for, so
    its H carries terms the run cannot use -- there is no way to subtract one
    prompt's contribution back out of a sum.
    """
    left = Counter(covered_hashes)
    missing: list[int] = []
    for i, h in enumerate(wanted):
        if left[h] > 0:
            left[h] -= 1
        else:
            missing.append(i)
    if any(left.values()):
        return None
    return missing


def cumulative_path(hessian_dir: str | Path, identity: dict) -> Path:
    """<dir>/<model>-<settings_key>[-x<extras>]-cum.safetensors."""
    name = f"{identity['source']['sha256_16']}-{identity['settings_key']}"
    if identity.get("extras"):
        name += f"-x{identity['extras']}"
    return Path(hessian_dir) / f"{name}-cum.safetensors"


def _as_fp32_tril(val) -> tuple[torch.Tensor, int]:
    from .hessian import PackedTriangle, pack

    if isinstance(val, PackedTriangle):
        v = val.to_fp32_tril()
        k = val.k or (int((8 * v.numel() + 1) ** 0.5) - 1) // 2
        return v, k
    if val.ndim == 1:
        v = val.float()
        k = (int((8 * v.numel() + 1) ** 0.5) - 1) // 2
        return v, k
    return pack(val).float(), val.shape[0]


def merge(base: dict, new: dict) -> dict:
    """H_base + H_new in fp32, in place on `base`.

    Supports both dense 2-D tensors (legacy callers/tests) and 1-D
    `PackedTriangle` entries (staying in 1-D packed form to cut host RAM in
    half and avoid `unpack`/`pack` overhead). Preserves shared-input alias
    storage whenever both `base` and `new` share the exact same underlying
    tensors for a pair of layers.
    """
    from .hessian import PackedTriangle

    # Snapshot original (base_ptr, new_ptr) pairs before any in-place mutation.
    pair_sigs: dict[str, tuple[int, int]] = {}
    ptr_pairs: dict[int, set[tuple[int, int]]] = {}
    for layer, h in new.items():
        if layer in base:
            cur = base[layer]
            cur_t = cur.data if isinstance(cur, PackedTriangle) else cur
            new_t = h.data if isinstance(h, PackedTriangle) else h
            psig = (cur_t.data_ptr(), new_t.data_ptr())
            pair_sigs[layer] = psig
            ptr_pairs.setdefault(psig[0], set()).add(psig)

    merged_pairs: dict[tuple[int, int], PackedTriangle] = {}
    for layer, h in new.items():
        if layer not in base:
            base[layer] = h
            continue
        cur = base[layer]
        if isinstance(cur, PackedTriangle) or isinstance(h, PackedTriangle) or cur.ndim == 1 or h.ndim == 1:
            psig = pair_sigs[layer]
            if psig in merged_pairs:
                base[layer] = merged_pairs[psig]
                continue
            v_cur, k = _as_fp32_tril(cur)
            v_new, _ = _as_fp32_tril(h)
            # Only mutate `v_cur` in-place when no other distinct update reads
            # from the same underlying `base` storage.
            if len(ptr_pairs[psig[0]]) > 1 and v_cur.data_ptr() == psig[0]:
                v_cur = v_cur.clone()
            v_cur = v_cur.add_(v_new)
            pt = PackedTriangle(data=v_cur, scale=None, k=k)
            base[layer] = pt
            merged_pairs[psig] = pt
        else:
            cur.add_(h.to(cur.dtype))
    return base
