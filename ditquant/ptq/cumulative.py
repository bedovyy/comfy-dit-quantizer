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


def merge(base: dict[str, torch.Tensor], new: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """H_base + H_new in fp32, in place on `base`.

    The base matrices come from a bundle (dense fp32 after unpack/scale) and
    the new ones from the collector (fp32), so the sum is exact up to fp32
    addition order.
    """
    for layer, h in new.items():
        if layer in base:
            base[layer].add_(h.to(base[layer].dtype))
        else:
            base[layer] = h
    return base
