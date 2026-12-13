"""Calibration bundles: H matrices + the metadata needed to trust them."""
from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

MANIFEST = "manifest.json"
TENSORS = "h.safetensors"


@lru_cache(maxsize=4)
def _lower_mask(k: int) -> torch.Tensor:
    return torch.tril(torch.ones(k, k, dtype=torch.bool))


def pack(H: torch.Tensor) -> torch.Tensor:
    """Lower triangle only: H is symmetric, the rest is redundant.

    A BLAS covariance is symmetric only to float noise, so unpack() reuses the
    lower half for the upper half. GPTQ damps H anyway; the difference is far
    below the quantization step.
    """
    return H[_lower_mask(H.shape[0])].contiguous()


def unpack(v: torch.Tensor) -> torch.Tensor:
    n = v.numel()
    k = (math.isqrt(8 * n + 1) - 1) // 2
    if k * (k + 1) // 2 != n:
        raise ValueError(f"packed triangle of {n} elements has no integer size")
    out = torch.zeros(k, k, dtype=v.dtype)
    out[_lower_mask(k)] = v
    out = out + out.t()
    out.diagonal().mul_(0.5)
    return out


def fingerprint(src) -> str:
    """Cheap identity of a checkpoint: key list + three sampled tensors."""
    h = hashlib.sha256()
    h.update("\n".join(src.keys).encode())
    picks = {0, len(src.keys) // 2, len(src.keys) - 1}
    for idx in sorted(picks):
        t = src.get(src.keys[idx]).contiguous()
        h.update(f"{t.dtype}{tuple(t.shape)}".encode())
        h.update(t.view(torch.uint8).numpy().tobytes()[: 1 << 20])
    return h.hexdigest()[:16]


def save_bundle(
    out_dir: str | Path, H: dict[str, torch.Tensor], meta: dict, dtype: str = "fp16"
) -> None:
    """Write lower triangles, freeing each matrix as it is packed.

    fp16 halves the file again. Each layer carries its own scale so the largest
    entry maps to 1.0 and never overflows.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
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
    save_file(packed, str(out / TENSORS))
    (out / MANIFEST).write_text(
        json.dumps({**meta, "layout": "triangle", "dtype": dtype}, indent=2),
        encoding="utf-8",
    )


def read_manifest(in_dir: str | Path) -> dict:
    path = Path(in_dir) / MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


class Bundle:
    """Lazy view of h.safetensors: one matrix is decoded at a time.

    Decoding allocates, so an eager dict of unpacked matrices would hold the
    whole K x K set in RAM (13GB for a 6.6GB triangle bundle).
    """

    def __init__(self, in_dir: str | Path):
        path = Path(in_dir) / TENSORS
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing; run --calibrate-only first")
        self.dir = Path(in_dir)
        self.meta = read_manifest(in_dir)
        self._triangle = self.meta.get("layout") == "triangle"
        self._scaled = self.meta.get("dtype") == "fp16"
        self._file = safe_open(str(path), framework="pt", device="cpu")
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


def load_bundle(in_dir: str | Path) -> Bundle:
    return Bundle(in_dir)
