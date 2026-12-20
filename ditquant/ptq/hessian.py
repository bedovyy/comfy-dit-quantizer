"""Calibration bundles: H matrices + the record that says what they describe.

A bundle is one safetensors file. The triangles are tensors in it, the manifest
is a JSON string in `__metadata__["ditquant"]` -- the same place a quantized
checkpoint keeps its own record. One file is easier to copy, and it cannot end
up paired with a manifest from a different run.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

MANIFEST_KEY = "ditquant"
SUFFIX = ".safetensors"


@lru_cache(maxsize=4)
def _lower_index(k: int) -> torch.Tensor:
    """Flat row-major indices of the lower triangle, int64 (k(k+1)/2 entries).

    Built from `tril_indices` instead of a bool mask: on torch 2.15 indexing an
    (8192, 8192) tensor with a bool mask intermittently raised an out-of-bounds
    index error (garbage index values) in both `H[mask]` and `out[mask] = v`.
    The integer-index path does not go through the mask-to-index conversion.
    One flat int64 vector, not the (2, n) pair: 256 MB instead of 512 MB for
    k=8192 (2048 -> 16 MB, 1024 -> 4 MB); the cache holds four sizes at most.
    """
    rows, cols = torch.tril_indices(k, k)
    return rows * k + cols


def pack(H: torch.Tensor) -> torch.Tensor:
    """Lower triangle only: H is symmetric, the rest is redundant.

    A BLAS covariance is symmetric only to float noise, so unpack() reuses the
    lower half for the upper half. GPTQ damps H anyway; the difference is far
    below the quantization step.
    """
    k = H.shape[0]
    return H.reshape(-1)[_lower_index(k)].contiguous()


def unpack(v: torch.Tensor) -> torch.Tensor:
    n = v.numel()
    k = (math.isqrt(8 * n + 1) - 1) // 2
    if k * (k + 1) // 2 != n:
        raise ValueError(f"packed triangle of {n} elements has no integer size")
    out = torch.zeros(k * k, dtype=v.dtype)
    out[_lower_index(k)] = v
    out = out.view(k, k)
    out = out + out.t()
    out.diagonal().mul_(0.5)
    return out


def save_bundle(path: str | Path, H: dict[str, torch.Tensor], meta: dict,
                dtype: str = "fp16") -> None:
    """Write the triangles and the manifest as one file, atomically.

    The tensors go to a temporary name first: a 3 GB write that dies halfway
    would otherwise leave a file whose header promises data that is not there.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    half = dtype == "fp16"

    packed: dict[str, torch.Tensor] = {}
    for layer in list(H):
        m = H.pop(layer)
        if half:
            scale = m.abs().max()
            # pack() copies first: bundles load as read-only mmap views.
            v = pack(m)
            if float(scale) > 0:
                v = v / scale
            packed[f"{layer}.H_scale"] = scale.float().reshape(1)
            packed[f"{layer}.H"] = v.to(torch.float16)
        else:
            packed[f"{layer}.H"] = pack(m)
        del m

    record = json.dumps({**meta, "layout": "triangle", "dtype": dtype},
                        separators=(",", ":"))
    try:
        save_file(packed, str(tmp), metadata={MANIFEST_KEY: record})
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)


def read_manifest(path: str | Path) -> dict:
    """The record inside a bundle, read with the stdlib only.

    Torch-free so the inspection tool runs anywhere the file is.
    """
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        with p.open("rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(length))
    except (OSError, struct.error, ValueError):
        return {}
    raw = (header.get("__metadata__") or {}).get(MANIFEST_KEY)
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except ValueError:
        return {}


class Bundle:
    """Lazy view of a bundle file: one matrix is decoded at a time.

    Decoding allocates, so an eager dict of unpacked matrices would hold the
    whole K x K set in RAM (13GB for a 6.6GB triangle bundle).
    """

    def __init__(self, path: str | Path):
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"{p} missing; run --calibrate-only first")
        self.path = p
        self._file = safe_open(str(p), framework="pt", device="cpu")
        raw = (self._file.metadata() or {}).get(MANIFEST_KEY)
        self.meta = json.loads(raw) if raw else {}
        self._triangle = self.meta.get("layout") == "triangle"
        self._scaled = self.meta.get("dtype") == "fp16"
        self._layers = {k[: -len(".H")] for k in self._file.keys() if k.endswith(".H")}

    def __contains__(self, layer: str) -> bool:
        return layer in self._layers

    def __len__(self) -> int:
        return len(self._layers)

    def __getitem__(self, layer: str) -> torch.Tensor:
        if layer not in self._layers:
            raise KeyError(layer)
        t = self._file.get_tensor(f"{layer}.H")
        if self._triangle:
            t = unpack(t)
        if self._scaled:
            t = t * self._file.get_tensor(f"{layer}.H_scale")
        return t

    def get(self, layer: str) -> torch.Tensor | None:
        return self[layer] if layer in self._layers else None

    def keys(self) -> list[str]:
        return sorted(self._layers)


def load_bundle(path: str | Path) -> Bundle:
    return Bundle(path)


class Overlay:
    """Two bundles read as one: a config's extras first, then the base set."""

    def __init__(self, base: Bundle, extra: Bundle | None = None):
        self.base = base
        self.extra = extra

    @property
    def meta(self) -> dict:
        return self.base.meta

    def __contains__(self, layer: str) -> bool:
        return (self.extra is not None and layer in self.extra) or layer in self.base

    def __len__(self) -> int:
        return len(self.base) + (len(self.extra) if self.extra is not None else 0)

    def get(self, layer: str) -> torch.Tensor | None:
        if self.extra is not None:
            hit = self.extra.get(layer)
            if hit is not None:
                return hit
        return self.base.get(layer)

    def keys(self) -> list[str]:
        out = set(self.base.keys())
        if self.extra is not None:
            out.update(self.extra.keys())
        return sorted(out)


def file_sha16(path: str | Path) -> str:
    """Content identity of a checkpoint: a name can be changed, its bytes cannot."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]
