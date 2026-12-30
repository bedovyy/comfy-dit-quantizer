"""Calibration bundles: H matrices + the record that says what they describe.

A bundle is one safetensors file. The triangles are tensors in it, the manifest
is a JSON string in `__metadata__["ditquant"]` -- the same place a quantized
checkpoint keeps its own record. One file is easier to copy, and it cannot end
up paired with a manifest from a different run.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from ..provenance import file_sha16  # noqa: F401 (re-exported for callers)
from ..streaming import ColdSafetensorsReader, StreamingSafetensorsWriter
from .kernels import pack_corr16_tril_1d_gpu, triton_available, unpack_tril_1d_gpu

MANIFEST_KEY = "ditquant"
SUFFIX = ".safetensors"
CORR16_MAX = 32767.0
INV_CORR16_MAX = 1.0 / CORR16_MAX
_CORR16_ROW_CHUNK_ELEMS = 2_000_000


def _tril_size_from_len(n: int) -> int:
    k = (math.isqrt(8 * n + 1) - 1) // 2
    if k * (k + 1) // 2 != n:
        raise ValueError(f"packed triangle of {n} elements has no integer size")
    return k


def _iter_tril_row_chunks(k: int, target_elems: int = _CORR16_ROW_CHUNK_ELEMS):
    """Yield `(r0, r1)` row ranges whose lower-triangle slice fits in ~`target_elems`."""
    r0 = 0
    while r0 < k:
        lo_elems = r0 * (r0 + 1) // 2
        hi_target = lo_elems + target_elems
        r1 = (math.isqrt(8 * hi_target + 1) - 1) // 2
        r1 = max(r0 + 1, min(k, r1))
        yield r0, r1
        r0 = r1


def pack_corr16_tril_1d(v: torch.Tensor, k: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack 1-D FP32 lower triangle into `(corr_int16, diag_fp32)` without dense KxK alloc.

    Stores the exact IEEE FP32 diagonal `d = diag(H)` separately and quantizes
    unit-bounded correlations `C_ij = H_ij / sqrt(d_i d_j) in [-1, 1]` to int16
    with round-half-away-from-zero (matching `pack_corr16_tril_1d_gpu` bit-for-bit).
    """
    n = v.numel()
    if k is None:
        k = _tril_size_from_len(n)
    elif k * (k + 1) // 2 != n:
        raise ValueError(f"packed triangle of {n} elements does not match k={k}")
    dev = v.device
    if k == 0:
        return (
            torch.empty((0,), dtype=torch.int16, device=dev),
            torch.empty((0,), dtype=torch.float32, device=dev),
        )
    vf = v if v.dtype == torch.float32 else v.float()
    idx_d = torch.arange(k, device=dev, dtype=torch.int64)
    diag = vf[(idx_d * (idx_d + 3)) // 2].contiguous()
    sd = diag.clamp_min(0.0).sqrt()
    inv_sd = torch.where(sd > 0.0, 1.0 / sd.clamp_min(1e-38), torch.zeros_like(sd))
    out = torch.empty((n,), dtype=torch.int16, device=dev)

    for r0, r1 in _iter_tril_row_chunks(k):
        start = r0 * (r0 + 1) // 2
        end = r1 * (r1 + 1) // 2
        counts = torch.arange(r0 + 1, r1 + 1, device=dev, dtype=torch.int64)
        rows = torch.repeat_interleave(
            torch.arange(r0, r1, device=dev, dtype=torch.int64), counts
        )
        cols = torch.arange(start, end, device=dev, dtype=torch.int64) - (rows * (rows + 1)) // 2
        chunk = vf[start:end]
        corr = chunk * (inv_sd[rows] * inv_sd[cols])
        corr = torch.where(torch.isfinite(corr), corr, torch.zeros_like(corr)).clamp_(-1.0, 1.0)
        scaled = corr.mul_(CORR16_MAX)
        q = torch.where(scaled >= 0.0, torch.floor(scaled + 0.5), torch.ceil(scaled - 0.5))
        out[start:end] = q.to(torch.int16)

    diag_q = torch.where(
        diag > 0.0,
        torch.tensor(32767, dtype=torch.int16, device=dev),
        torch.tensor(0, dtype=torch.int16, device=dev),
    )
    out[(idx_d * (idx_d + 3)) // 2] = diag_q
    return out, diag


def unpack_corr16_tril_1d(corr: torch.Tensor, diag: torch.Tensor) -> torch.Tensor:
    """Decode 1-D `(corr_int16, diag_fp32)` into 1-D FP32 lower triangle (0 dense KxK alloc)."""
    n = corr.numel()
    k = _tril_size_from_len(n)
    dev = corr.device
    if k == 0:
        return torch.empty((0,), dtype=torch.float32, device=dev)
    df = diag.to(device=dev, dtype=torch.float32)
    if df.numel() != k:
        raise ValueError(f"corr16 diag length {df.numel()} does not match k={k}")
    sd = df.clamp_min(0.0).sqrt()
    out = torch.empty((n,), dtype=torch.float32, device=dev)

    for r0, r1 in _iter_tril_row_chunks(k):
        start = r0 * (r0 + 1) // 2
        end = r1 * (r1 + 1) // 2
        counts = torch.arange(r0 + 1, r1 + 1, device=dev, dtype=torch.int64)
        rows = torch.repeat_interleave(
            torch.arange(r0, r1, device=dev, dtype=torch.int64), counts
        )
        cols = torch.arange(start, end, device=dev, dtype=torch.int64) - (rows * (rows + 1)) // 2
        val = corr[start:end].float()
        val.mul_(INV_CORR16_MAX)
        val.mul_(sd[rows] * sd[cols])
        out[start:end] = val

    idx_d = torch.arange(k, device=dev, dtype=torch.int64)
    out[(idx_d * (idx_d + 3)) // 2] = df
    return out


def unpack_corr16_dense(corr: torch.Tensor, diag: torch.Tensor) -> torch.Tensor:
    """Decode 1-D `(corr_int16, diag_fp32)` into symmetric dense FP32 `[k, k]`."""
    n = corr.numel()
    k = _tril_size_from_len(n)
    if k == 0:
        return torch.empty((0, 0), dtype=torch.float32, device=corr.device)
    df = diag.to(device=corr.device, dtype=torch.float32)
    if df.numel() != k:
        raise ValueError(f"corr16 diag length {df.numel()} does not match k={k}")
    t = unpack(corr.float())
    sd = df.clamp_min(0.0).sqrt()
    t.mul_(INV_CORR16_MAX)
    t.mul_(sd[:, None])
    t.mul_(sd[None, :])
    t.diagonal().copy_(df)
    return t


@dataclass
class PackedTriangle:
    """1-D packed lower triangle (`k*(k+1)//2` elements), fp32, corr16+diag, or fp16+scale.

    Lets `HessianCollector.finish_packed()`, `_sum_bundles()`, `cumulative.merge()`
    and `save_bundle()` pass lower triangles end-to-end without materializing
    dense `K x K` matrices or the 256 MB+ int64 `_lower_index` table on host RAM.
    """

    data: torch.Tensor
    scale: torch.Tensor | None = None
    k: int = 0
    diag: torch.Tensor | None = None

    def to_fp32_tril(self) -> torch.Tensor:
        if self.diag is not None:
            return unpack_corr16_tril_1d(self.data, self.diag)
        v = self.data.float()
        if self.scale is not None:
            v = v * self.scale.float()
        return v

    def unpack(self) -> torch.Tensor:
        if self.diag is not None:
            return unpack_corr16_dense(self.data, self.diag)
        return unpack(self.to_fp32_tril())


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
                dtype: str = "fp32") -> None:
    """Write the triangles and the manifest as one file, atomically.

    Streams each unique layer straight to disk and frees it immediately so
    saving a large bundle never holds two copies in Host RAM. Shared-input
    `PackedTriangle` aliases (identical underlying tensor storage) are stored
    once under their canonical owner and recorded in `meta["aliases"]`, cutting
    bundle disk size by ~30% and letting Phase 1 reuse Cholesky factors.
    """
    if dtype not in ("fp32", "corr16", "fp16"):
        raise ValueError(f"unsupported bundle dtype {dtype!r}; expected fp32 or corr16")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    half = dtype == "fp16"
    corr16 = dtype == "corr16"

    # Detect shared-storage PackedTriangle aliases while all tensors are alive
    # (preventing any allocator address reuse).
    aliases: dict[str, str] = {}
    seen_ptrs: dict[tuple, str] = {}
    ordered = sorted(H)
    for layer in ordered:
        m = H[layer]
        if isinstance(m, PackedTriangle) and m.data.numel() > 0:
            sig = (
                m.data.data_ptr(),
                m.data.storage_offset(),
                tuple(m.data.shape),
                m.data.dtype,
                None if m.scale is None else (m.scale.data_ptr(), m.scale.storage_offset()),
                None if m.diag is None else (m.diag.data_ptr(), m.diag.storage_offset()),
            )
            owner = seen_ptrs.get(sig)
            if owner is not None:
                aliases[layer] = owner
            else:
                seen_ptrs[sig] = layer

    meta_out = {k: v for k, v in meta.items() if k != "aliases"}
    if aliases:
        meta_out["aliases"] = aliases
    # Serialize metadata first so invalid metadata fails before touching disk.
    record = json.dumps({**meta_out, "layout": "triangle", "dtype": dtype}, separators=(",", ":"))
    unique_count = len(ordered) - len(aliases)
    expected = max(16, unique_count * (2 if (half or corr16) else 1))

    use_gpu_corr16 = corr16 and triton_available("cuda")

    def _write_tril_fp32(
        writer: StreamingSafetensorsWriter, layer_name: str, v: torch.Tensor, k: int | None = None
    ) -> None:
        if corr16:
            if use_gpu_corr16 and v.numel() >= 32768:
                try:
                    c_gpu, d_gpu = pack_corr16_tril_1d_gpu(v.to("cuda"), k)
                    c_i16, diag_f32 = c_gpu.cpu(), d_gpu.cpu()
                except RuntimeError:
                    c_i16, diag_f32 = pack_corr16_tril_1d(v, k)
            else:
                c_i16, diag_f32 = pack_corr16_tril_1d(v, k)
            writer.write_tensor(f"{layer_name}.H_diag", diag_f32)
            writer.write_tensor(f"{layer_name}.H", c_i16)
        elif half:
            scale = v.abs().max()
            if float(scale) > 0:
                v = v / scale
            writer.write_tensor(f"{layer_name}.H_scale", scale.float().reshape(1))
            writer.write_tensor(f"{layer_name}.H", v.to(torch.float16))
        else:
            writer.write_tensor(f"{layer_name}.H", v)

    with StreamingSafetensorsWriter(out, expected_tensors=expected, async_write=True) as writer:
        for layer in ordered:
            m = H.pop(layer)
            if layer in aliases:
                del m
                continue
            if isinstance(m, PackedTriangle):
                if corr16 and m.data.dtype == torch.int16 and m.diag is not None:
                    writer.write_tensor(f"{layer}.H_diag", m.diag.float())
                    writer.write_tensor(f"{layer}.H", m.data)
                elif half and m.data.dtype == torch.float16 and m.scale is not None:
                    writer.write_tensor(f"{layer}.H_scale", m.scale.float().reshape(1))
                    writer.write_tensor(f"{layer}.H", m.data)
                else:
                    _write_tril_fp32(writer, layer, m.to_fp32_tril(), m.k or None)
            elif m.ndim == 1:
                _write_tril_fp32(writer, layer, m.float())
            elif half:
                scale = m.abs().max()
                v = pack(m)
                if float(scale) > 0:
                    v.div_(scale)
                writer.write_tensor(f"{layer}.H_scale", scale.float().reshape(1))
                writer.write_tensor(f"{layer}.H", v.to(torch.float16))
            elif corr16:
                _write_tril_fp32(writer, layer, pack(m).float(), int(m.shape[0]))
            else:
                writer.write_tensor(f"{layer}.H", pack(m))
            del m
        writer.finalize(out, metadata={MANIFEST_KEY: record})


def read_manifest(path: str | Path) -> dict:
    """The record inside a bundle, read with the stdlib only.

    Torch-free so the inspection tool runs anywhere the file is.
    """
    p = Path(path)
    if not p.is_file():
        return {}
    from ..safetensors_meta import read_safetensors_header_safe

    header = read_safetensors_header_safe(p)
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

    def __init__(self, path: str | Path, *, evict: bool = True):
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"{p} missing; run --calibrate-only first")
        self.path = p
        self._reader = ColdSafetensorsReader(p, evict=evict)
        raw = self._reader.meta.get(MANIFEST_KEY)
        self.meta = json.loads(raw) if raw else {}
        self._triangle = self.meta.get("layout") == "triangle"
        self._scaled = self.meta.get("dtype") == "fp16"
        self._corr16 = self.meta.get("dtype") == "corr16"
        self._stored = {k[: -len(".H")] for k in self._reader.keys if k.endswith(".H")}
        raw_aliases = self.meta.get("aliases") or {}
        self._aliases: dict[str, str] = {}
        if isinstance(raw_aliases, dict):
            for alias, owner in raw_aliases.items():
                if isinstance(alias, str) and isinstance(owner, str) and owner in self._stored:
                    self._aliases[alias] = owner
        self._layers = self._stored | set(self._aliases)

    def canonical(self, layer: str) -> str:
        """Canonical owner key for `layer` (itself if not aliased)."""
        return self._aliases.get(layer, layer)

    def close(self) -> None:
        self._reader.close()

    def __enter__(self) -> Bundle:
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    def __contains__(self, layer: str) -> bool:
        return layer in self._layers

    def __len__(self) -> int:
        return len(self._layers)

    def __getitem__(self, layer: str) -> torch.Tensor:
        if layer not in self._layers:
            raise KeyError(layer)
        target = self.canonical(layer)
        t = self._reader.get_tensor(f"{target}.H")
        if self._corr16:
            diag = self._reader.get_tensor(f"{target}.H_diag")
            return unpack_corr16_dense(t, diag)
        if self._triangle:
            t = unpack(t)
        if self._scaled:
            t = t * self._reader.get_tensor(f"{target}.H_scale")
        return t

    def get(self, layer: str) -> torch.Tensor | None:
        return self[layer] if layer in self._layers else None

    def get_tril_fp32(self, layer: str) -> torch.Tensor:
        """1-D FP32 lower triangle directly from disk (no dense unpack / index cache)."""
        if layer not in self._layers:
            raise KeyError(layer)
        target = self.canonical(layer)
        t = self._reader.get_tensor(f"{target}.H")
        if self._corr16:
            diag = self._reader.get_tensor(f"{target}.H_diag")
            return unpack_corr16_tril_1d(t, diag)
        if self._triangle:
            v = t.float()
            if self._scaled:
                v.mul_(self._reader.get_tensor(f"{target}.H_scale").float())
            return v
        return pack(t).float()

    def read_raw_host(self, layer: str) -> tuple[torch.Tensor, torch.Tensor | None, bool] | None:
        """Read compact raw Hessian tensor(s) from disk into Host RAM (0 VRAM, thread-safe)."""
        if layer not in self._layers:
            return None
        target = self.canonical(layer)
        v = self._reader.get_tensor(f"{target}.H")
        if self._corr16:
            aux = self._reader.get_tensor(f"{target}.H_diag")
        elif self._scaled:
            aux = self._reader.get_tensor(f"{target}.H_scale")
        else:
            aux = None
        return (v, aux, self._triangle)

    @staticmethod
    def unpack_raw_to_device(
        raw: tuple[torch.Tensor, torch.Tensor | None, bool], device: torch.device | str
    ) -> torch.Tensor:
        """Move prefetched Host raw Hessian tensor(s) to *device* and unpack on GPU when available."""
        v_cpu, aux_cpu, is_triangle = raw
        dev = torch.device(device)
        is_corr16 = v_cpu.dtype == torch.int16 and aux_cpu is not None
        if is_triangle:
            if triton_available(dev):
                v_dev = v_cpu.to(dev, non_blocking=True)
                if is_corr16:
                    diag_dev = aux_cpu.to(dev, non_blocking=True)
                    return unpack_tril_1d_gpu(v_dev, diag=diag_dev)
                return unpack_tril_1d_gpu(v_dev, aux_cpu)
            if is_corr16:
                return unpack_corr16_dense(v_cpu, aux_cpu).to(dev, non_blocking=True)
            t = unpack(v_cpu)
            if aux_cpu is not None:
                t = t * aux_cpu
            return t.to(dev, non_blocking=True)
        t = v_cpu * aux_cpu if aux_cpu is not None else v_cpu
        return t.to(dev, non_blocking=True)

    def get_on_device(self, layer: str, device: torch.device | str) -> torch.Tensor | None:
        """Load dense FP32 `H` directly on `device`.

        On CUDA with Triton, streams the compact 1-D triangle straight from disk
        to GPU via pinned DMA / `comfy_aimdo` (`mark_cold=True`, zero mmap RSS)
        and unpacks + mirrors it on the GPU without CPU `_lower_index(k)`.
        """
        if layer not in self._layers:
            return None
        target = self.canonical(layer)
        dev = torch.device(device)
        if self._triangle and triton_available(dev):
            v = self._reader.get_tensor_on_device(f"{target}.H", dev)
            if self._corr16:
                diag = self._reader.get_tensor_on_device(f"{target}.H_diag", dev)
                return unpack_tril_1d_gpu(v, diag=diag)
            scale = self._reader.get_tensor(f"{target}.H_scale") if self._scaled else None
            return unpack_tril_1d_gpu(v, scale)
        return self[layer].to(dev, non_blocking=True)

    def keys(self) -> list[str]:
        return sorted(self._layers)

    def input_amax(self, layer: str) -> float | None:
        raw = self.meta.get("input_amax")
        if isinstance(raw, dict) and layer in raw:
            return float(raw[layer])
        return None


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
        if self.extra is None:
            return len(self.base)
        return len(set(self.base._layers) | set(self.extra._layers))

    def get(self, layer: str) -> torch.Tensor | None:
        if self.extra is not None:
            hit = self.extra.get(layer)
            if hit is not None:
                return hit
        return self.base.get(layer)

    def read_raw_host(self, layer: str) -> tuple[torch.Tensor, torch.Tensor | None, bool] | None:
        if self.extra is not None:
            hit = self.extra.read_raw_host(layer)
            if hit is not None:
                return hit
        return self.base.read_raw_host(layer)

    @staticmethod
    def unpack_raw_to_device(
        raw: tuple[torch.Tensor, torch.Tensor | None, bool], device: torch.device | str
    ) -> torch.Tensor:
        return Bundle.unpack_raw_to_device(raw, device)

    def get_on_device(self, layer: str, device: torch.device | str) -> torch.Tensor | None:
        if self.extra is not None:
            hit = self.extra.get_on_device(layer, device)
            if hit is not None:
                return hit
        return self.base.get_on_device(layer, device)

    def canonical(self, layer: str) -> str:
        if self.extra is not None and layer in self.extra:
            return f"extra:{self.extra.canonical(layer)}"
        return f"base:{self.base.canonical(layer)}"

    def keys(self) -> list[str]:
        out = set(self.base.keys())
        if self.extra is not None:
            out.update(self.extra.keys())
        return sorted(out)

    def input_amax(self, layer: str) -> float | None:
        if self.extra is not None:
            hit = self.extra.input_amax(layer)
            if hit is not None:
                return hit
        return self.base.input_amax(layer)

    def close(self) -> None:
        self.base.close()
        if self.extra is not None:
            self.extra.close()
