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
from .block_diag import (
    BlockDiagHessian,
    DiagHessian,
    block_tril_k_from_len,
    pack_corr16_block_tril_1d,
    unpack_block_tril_1d,
    unpack_corr16_block_tril_1d,
)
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
    block_size: int | str | None = None

    def to_fp32_tril(self) -> torch.Tensor:
        if self.block_size == "diag":
            return self.data.float()
        if isinstance(self.block_size, int):
            if self.diag is not None:
                return unpack_corr16_block_tril_1d(self.data, self.diag, self.block_size)
            v = self.data.float()
            if self.scale is not None:
                v = v * self.scale.float()
            return v
        if self.diag is not None:
            return unpack_corr16_tril_1d(self.data, self.diag)
        v = self.data.float()
        if self.scale is not None:
            v = v * self.scale.float()
        return v

    def unpack(self) -> torch.Tensor:
        if self.block_size == "diag":
            return torch.diag(self.data.float())
        if isinstance(self.block_size, int):
            return unpack_block_tril_1d(
                self.data, self.block_size, diag=self.diag, scale=self.scale
            ).to_dense()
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


def write_tril_fp32(
    writer: StreamingSafetensorsWriter,
    layer_name: str,
    v: torch.Tensor,
    *,
    dtype: str = "fp32",
    k: int | None = None,
    use_gpu_corr16: bool | None = None,
    block_size: int | str | None = None,
) -> None:
    """Write a single 1-D FP32 packed lower triangle (full, block-diagonal, or 1-D diag) to *writer*."""
    if block_size == "diag":
        writer.write_tensor(f"{layer_name}.H", (v.cpu() if v.is_cuda else v).float())
        return
    if isinstance(block_size, int):
        if dtype == "corr16":
            if use_gpu_corr16 is None:
                use_gpu_corr16 = triton_available("cuda")
            if use_gpu_corr16 and not v.is_cuda and v.numel() >= 32768 and torch.cuda.is_available():
                try:
                    c_gpu, d_gpu = pack_corr16_block_tril_1d(v.to("cuda"), block_size, k)
                    c_i16, diag_f32 = c_gpu.cpu(), d_gpu.cpu()
                    del c_gpu, d_gpu
                except RuntimeError:
                    c_i16, diag_f32 = pack_corr16_block_tril_1d(v, block_size, k)
            else:
                c_i16, diag_f32 = pack_corr16_block_tril_1d(v, block_size, k)
                c_i16, diag_f32 = c_i16.cpu(), diag_f32.cpu()
            writer.write_tensor(f"{layer_name}.H_diag", diag_f32)
            writer.write_tensor(f"{layer_name}.H", c_i16)
        elif dtype == "fp16":
            vf = v.cpu() if v.is_cuda else v
            scale = vf.abs().max()
            s_val = float(scale)
            if not math.isfinite(s_val):
                raise ValueError(
                    f"{layer_name}: non-finite Hessian value (max_abs={s_val}) cannot be stored as fp16"
                )
            if s_val > 0:
                vf = vf / scale
            writer.write_tensor(f"{layer_name}.H_scale", scale.float().reshape(1))
            writer.write_tensor(f"{layer_name}.H", vf.to(torch.float16))
        else:
            writer.write_tensor(f"{layer_name}.H", v.cpu() if v.is_cuda else v)
        return
    if dtype == "corr16":
        if use_gpu_corr16 is None:
            use_gpu_corr16 = triton_available("cuda")
        if use_gpu_corr16 and v.numel() >= 32768:
            try:
                v_dev = v if v.is_cuda else v.to("cuda")
                c_gpu, d_gpu = pack_corr16_tril_1d_gpu(v_dev, k)
                c_i16, diag_f32 = c_gpu.cpu(), d_gpu.cpu()
                del c_gpu, d_gpu
            except RuntimeError:
                c_i16, diag_f32 = pack_corr16_tril_1d(v.cpu(), k)
        else:
            c_i16, diag_f32 = pack_corr16_tril_1d(v.cpu(), k)
        writer.write_tensor(f"{layer_name}.H_diag", diag_f32)
        writer.write_tensor(f"{layer_name}.H", c_i16)
    elif dtype == "fp16":
        vf = v.cpu() if v.is_cuda else v
        scale = vf.abs().max()
        s_val = float(scale)
        if not math.isfinite(s_val):
            raise ValueError(
                f"{layer_name}: non-finite Hessian value (max_abs={s_val}) cannot be stored as fp16"
            )
        if s_val > 0:
            vf = vf / scale
        writer.write_tensor(f"{layer_name}.H_scale", scale.float().reshape(1))
        writer.write_tensor(f"{layer_name}.H", vf.to(torch.float16))
    else:
        writer.write_tensor(f"{layer_name}.H", v.cpu() if v.is_cuda else v)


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
    block_size: int | str | None = meta_out.get("hessian_block")
    if block_size is None:
        for layer in ordered:
            m0 = H[layer]
            if isinstance(m0, PackedTriangle) and m0.block_size is not None:
                block_size = m0.block_size
                break
    if block_size == "diag":
        meta_out["hessian_block"] = "diag"
        layout = "diag"
        eff_dtype = "fp32"
        half = False
        corr16 = False
    elif block_size is not None:
        block_size = int(block_size)
        meta_out["hessian_block"] = block_size
        layout = "block_triangle"
        eff_dtype = dtype
    else:
        layout = "triangle"
        eff_dtype = dtype
    # Serialize metadata first so invalid metadata fails before touching disk.
    record = json.dumps({**meta_out, "layout": layout, "dtype": eff_dtype}, separators=(",", ":"))
    unique_count = len(ordered) - len(aliases)
    expected = max(16, unique_count * (2 if (half or corr16) else 1))

    use_gpu_corr16 = corr16 and triton_available("cuda")

    with StreamingSafetensorsWriter(
        out, expected_tensors=expected, extra_header_bytes=len(record) + 4096, async_write=True
    ) as writer:
        for layer in ordered:
            m = H.pop(layer)
            if layer in aliases:
                del m
                continue
            if isinstance(m, PackedTriangle):
                if block_size == "diag" or m.block_size == "diag":
                    write_tril_fp32(writer, layer, m.to_fp32_tril(), dtype="fp32", block_size="diag")
                elif corr16 and m.data.dtype == torch.int16 and m.diag is not None:
                    writer.write_tensor(f"{layer}.H_diag", m.diag.float())
                    writer.write_tensor(f"{layer}.H", m.data)
                elif half and m.data.dtype == torch.float16 and m.scale is not None:
                    writer.write_tensor(f"{layer}.H_scale", m.scale.float().reshape(1))
                    writer.write_tensor(f"{layer}.H", m.data)
                else:
                    write_tril_fp32(
                        writer,
                        layer,
                        m.to_fp32_tril(),
                        dtype=eff_dtype,
                        k=m.k or None,
                        use_gpu_corr16=use_gpu_corr16,
                        block_size=m.block_size if m.block_size is not None else block_size,
                    )
            elif m.ndim == 1:
                write_tril_fp32(
                    writer,
                    layer,
                    m.float(),
                    dtype=eff_dtype,
                    use_gpu_corr16=use_gpu_corr16,
                    block_size=block_size,
                )
            elif block_size == "diag":
                write_tril_fp32(
                    writer,
                    layer,
                    m.diagonal().float().contiguous(),
                    dtype="fp32",
                    block_size="diag",
                )
            elif isinstance(block_size, int):
                from .block_diag import from_dense as _bd_from_dense
                from .block_diag import pack_block_tril_1d

                bd = _bd_from_dense(m, block_size)
                v_bd = pack_block_tril_1d(bd.blocks, bd.tail, bd.k, block_size)
                write_tril_fp32(
                    writer,
                    layer,
                    v_bd,
                    dtype=dtype,
                    k=bd.k,
                    use_gpu_corr16=use_gpu_corr16,
                    block_size=block_size,
                )
            elif half:
                scale = m.abs().max()
                v = pack(m)
                if float(scale) > 0:
                    v.div_(scale)
                writer.write_tensor(f"{layer}.H_scale", scale.float().reshape(1))
                writer.write_tensor(f"{layer}.H", v.to(torch.float16))
            elif corr16:
                write_tril_fp32(
                    writer,
                    layer,
                    pack(m).float(),
                    dtype="corr16",
                    k=int(m.shape[0]),
                    use_gpu_corr16=use_gpu_corr16,
                )
            else:
                writer.write_tensor(f"{layer}.H", pack(m))
            del m
        writer.finalize(out, metadata={MANIFEST_KEY: record})


def fold_bundle_into(
    target: dict[str, PackedTriangle],
    bundle_path: str | Path,
    *,
    alias_history: dict[str, list[str | None]] | None = None,
    step_idx: int = 0,
) -> dict[str, PackedTriangle]:
    """Fold one on-disk bundle into *target* in-place, reading one canonical layer at a time.

    Avoids loading a second full bundle into Host RAM (`2x -> 1x` RAM during
    multi-bundle accumulation) while preserving shared-input alias storage when
    layers share identical canonical histories across all folded bundles.
    """
    with load_bundle(bundle_path) as bundle:
        keys = sorted(bundle.keys())
        # Group this bundle's layers by (prior_ptr_or_None, canon_in_this_bundle).
        groups: dict[tuple[int | None, str], list[str]] = {}
        orig_ptrs: dict[str, int] = {}
        refcounts: dict[int, int] = {}
        for l_name, cur in target.items():
            ptr = cur.data.data_ptr()
            orig_ptrs[l_name] = ptr
            refcounts[ptr] = refcounts.get(ptr, 0) + 1

        by_canon: dict[str, list[str]] = {}
        for layer in keys:
            canon = bundle.canonical(layer)
            by_canon.setdefault(canon, []).append(layer)
            if alias_history is not None:
                hist = alias_history.setdefault(layer, [None] * step_idx)
                while len(hist) < step_idx:
                    hist.append(None)
                hist.append(canon)
            groups.setdefault((orig_ptrs.get(layer), canon), []).append(layer)

        ptr_groups: dict[int, int] = {}
        ptr_hits: dict[int, int] = {}
        for (ptr, _canon), grp in groups.items():
            if ptr is not None:
                ptr_groups[ptr] = ptr_groups.get(ptr, 0) + 1
                ptr_hits[ptr] = ptr_hits.get(ptr, 0) + len(grp)

        bs = bundle._block_size

        def _k_for(n_elems: int) -> int:
            if bs == "diag":
                return int(n_elems)
            return block_tril_k_from_len(n_elems, bs) if isinstance(bs, int) else _tril_size_from_len(n_elems)

        for canon, members in by_canon.items():
            v = bundle.get_tril_fp32(canon)
            sub_groups: dict[int | None, list[str]] = {}
            for layer in members:
                sub_groups.setdefault(orig_ptrs.get(layer), []).append(layer)
            for ptr, grp in sub_groups.items():
                first = grp[0]
                if ptr is not None and first in target:
                    cur = target[first]
                    can_inplace = (
                        cur.data.dtype == torch.float32
                        and cur.scale is None
                        and cur.diag is None
                        and cur.block_size == bs
                        and ptr_groups.get(ptr, 0) == 1
                        and ptr_hits.get(ptr, 0) == refcounts.get(ptr, 0)
                    )
                    if can_inplace:
                        data = cur.data.add_(v)
                    else:
                        data = cur.to_fp32_tril()
                        if data.data_ptr() == ptr:
                            data = data.clone()
                        data.add_(v)
                    pt = PackedTriangle(
                        data=data,
                        scale=None,
                        k=cur.k or _k_for(data.numel()),
                        block_size=bs,
                    )
                else:
                    data = v.clone() if len(sub_groups) > 1 else v
                    pt = PackedTriangle(
                        data=data,
                        scale=None,
                        k=_k_for(data.numel()),
                        block_size=bs,
                    )
                for layer in grp:
                    target[layer] = pt
            del v
    return target


def stream_merge_bundles(
    paths: list[str | Path],
    out_path: str | Path,
    meta: dict,
    *,
    dtype: str = "fp32",
) -> None:
    """Sum multiple on-disk bundles directly to *out_path* one canonical layer at a time.

    Peak Host RAM is bounded by a single layer's FP32 lower triangle (~160 MiB
    even for K=9216) instead of `N * bundle_size`. Closes every input bundle
    before atomic rename so in-place cumulative extension (`out_path in paths`)
    works cleanly on both Linux and Windows.
    """
    if dtype not in ("fp32", "corr16", "fp16"):
        raise ValueError(f"unsupported bundle dtype {dtype!r}; expected fp32 or corr16")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bundles = [load_bundle(p) for p in paths]
    try:
        bs_set = {b._block_size for b in bundles}
        if len(bs_set) > 1:
            ordered_bs = sorted(
                bs_set,
                key=lambda x: (0, 0) if x is None else ((1, 0) if x == "diag" else (2, int(x))),
            )
            raise ValueError(f"cannot merge bundles with different hessian_block layouts: {ordered_bs}")
        block_size = next(iter(bs_set), None)
        all_layers = sorted({layer for b in bundles for layer in b.keys()})
        by_sig: dict[tuple[str | None, ...], list[str]] = {}
        for layer in all_layers:
            sig = tuple(b.canonical(layer) if layer in b else None for b in bundles)
            by_sig.setdefault(sig, []).append(layer)

        aliases: dict[str, str] = {}
        owner_sigs: list[tuple[str, tuple[str | None, ...]]] = []
        for sig, grp in sorted(by_sig.items(), key=lambda kv: kv[1][0]):
            owner = grp[0]
            owner_sigs.append((owner, sig))
            for other in grp[1:]:
                aliases[other] = owner

        meta_out = {k: v for k, v in meta.items() if k not in ("aliases", "layers")}
        meta_out["layers"] = all_layers
        if aliases:
            meta_out["aliases"] = aliases
        if block_size == "diag":
            meta_out["hessian_block"] = "diag"
            layout = "diag"
            eff_dtype = "fp32"
        elif block_size is not None:
            meta_out["hessian_block"] = block_size
            layout = "block_triangle"
            eff_dtype = dtype
        else:
            layout = "triangle"
            eff_dtype = dtype
        record = json.dumps({**meta_out, "layout": layout, "dtype": eff_dtype}, separators=(",", ":"))
        expected = max(16, len(owner_sigs) * (2 if eff_dtype in ("fp16", "corr16") else 1))
        use_gpu_corr16 = eff_dtype == "corr16" and triton_available("cuda")

        with StreamingSafetensorsWriter(
            out, expected_tensors=expected, extra_header_bytes=len(record) + 4096, async_write=True
        ) as writer:
            for owner, sig in owner_sigs:
                acc: torch.Tensor | None = None
                for b, canon in zip(bundles, sig):
                    if canon is None:
                        continue
                    v = b.get_tril_fp32(canon)
                    if acc is None:
                        acc = v
                    else:
                        acc.add_(v)
                        del v
                assert acc is not None
                k = (
                    int(acc.numel())
                    if block_size == "diag"
                    else (
                        block_tril_k_from_len(acc.numel(), block_size)
                        if isinstance(block_size, int)
                        else _tril_size_from_len(acc.numel())
                    )
                )
                write_tril_fp32(
                    writer,
                    owner,
                    acc,
                    dtype=eff_dtype,
                    k=k,
                    use_gpu_corr16=use_gpu_corr16,
                    block_size=block_size,
                )
                del acc
            # Close all input readers before atomic os.replace() (required on Windows
            # when extending a cumulative bundle in place).
            for b in bundles:
                b.close()
            bundles.clear()
            writer.finalize(out, metadata={MANIFEST_KEY: record})
    finally:
        for b in bundles:
            b.close()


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
        self._diag_only = self.meta.get("layout") == "diag"
        self._block_size: int | str | None = (
            "diag"
            if self._diag_only
            else (
                int(self.meta["hessian_block"])
                if (self.meta.get("layout") == "block_triangle" and self.meta.get("hessian_block"))
                else None
            )
        )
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
        if self._diag_only:
            return torch.diag(t.float())
        if isinstance(self._block_size, int):
            diag = self._reader.get_tensor(f"{target}.H_diag") if self._corr16 else None
            scale = self._reader.get_tensor(f"{target}.H_scale") if self._scaled else None
            return unpack_block_tril_1d(t, self._block_size, diag=diag, scale=scale).to_dense()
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
        """1-D FP32 lower triangle (full, block-diagonal, or 1-D diag) directly from disk."""
        if layer not in self._layers:
            raise KeyError(layer)
        target = self.canonical(layer)
        t = self._reader.get_tensor(f"{target}.H")
        if self._diag_only:
            return t.float()
        if isinstance(self._block_size, int):
            if self._corr16:
                diag = self._reader.get_tensor(f"{target}.H_diag")
                return unpack_corr16_block_tril_1d(t, diag, self._block_size)
            v = t.float()
            if self._scaled:
                v.mul_(self._reader.get_tensor(f"{target}.H_scale").float())
            return v
        if self._corr16:
            diag = self._reader.get_tensor(f"{target}.H_diag")
            return unpack_corr16_tril_1d(t, diag)
        if self._triangle:
            v = t.float()
            if self._scaled:
                v.mul_(self._reader.get_tensor(f"{target}.H_scale").float())
            return v
        return pack(t).float()

    def read_raw_host(
        self, layer: str
    ) -> tuple[torch.Tensor, torch.Tensor | None, bool, int | str | None] | None:
        """Read compact raw Hessian tensor(s) from disk into Host RAM (0 VRAM, thread-safe)."""
        if layer not in self._layers:
            return None
        target = self.canonical(layer)
        v = self._reader.get_tensor(f"{target}.H")
        if self._diag_only:
            return (v, None, False, "diag")
        if self._corr16:
            aux = self._reader.get_tensor(f"{target}.H_diag")
        elif self._scaled:
            aux = self._reader.get_tensor(f"{target}.H_scale")
        else:
            aux = None
        return (v, aux, self._triangle, self._block_size)

    @staticmethod
    def unpack_raw_to_device(
        raw: tuple, device: torch.device | str
    ) -> torch.Tensor | BlockDiagHessian | DiagHessian:
        """Move prefetched Host raw Hessian tensor(s) to *device* and unpack on GPU when available."""
        proj_target: int | str | None = None
        if len(raw) == 5:
            v_cpu, aux_cpu, is_triangle, block_size, proj_target = raw
        elif len(raw) == 4:
            v_cpu, aux_cpu, is_triangle, block_size = raw
        else:
            v_cpu, aux_cpu, is_triangle = raw
            block_size = None
        dev = torch.device(device)
        if block_size == "diag":
            return DiagHessian(v_cpu.to(dev, non_blocking=True).float())
        is_corr16 = v_cpu.dtype == torch.int16 and aux_cpu is not None
        if isinstance(block_size, int):
            v_dev = v_cpu.to(dev, non_blocking=True)
            if is_corr16:
                diag_dev = aux_cpu.to(dev, non_blocking=True)
                out: torch.Tensor | BlockDiagHessian | DiagHessian = unpack_block_tril_1d(
                    v_dev, block_size, diag=diag_dev
                )
            else:
                scale_dev = aux_cpu.to(dev, non_blocking=True) if aux_cpu is not None else None
                out = unpack_block_tril_1d(v_dev, block_size, scale=scale_dev)
        elif is_triangle:
            if triton_available(dev):
                v_dev = v_cpu.to(dev, non_blocking=True)
                if is_corr16:
                    diag_dev = aux_cpu.to(dev, non_blocking=True)
                    out = unpack_tril_1d_gpu(v_dev, diag=diag_dev)
                else:
                    out = unpack_tril_1d_gpu(v_dev, aux_cpu)
            elif is_corr16:
                out = unpack_corr16_dense(v_cpu, aux_cpu).to(dev, non_blocking=True)
            else:
                t = unpack(v_cpu)
                if aux_cpu is not None:
                    t = t * aux_cpu
                out = t.to(dev, non_blocking=True)
        else:
            t = v_cpu * aux_cpu if aux_cpu is not None else v_cpu
            out = t.to(dev, non_blocking=True)
        if proj_target is not None:
            from .block_diag import project_hessian

            return project_hessian(out, proj_target)
        return out

    def get_on_device(
        self, layer: str, device: torch.device | str
    ) -> torch.Tensor | BlockDiagHessian | DiagHessian | None:
        """Load FP32 `H` (dense, `BlockDiagHessian`, or `DiagHessian`) directly on `device`."""
        if layer not in self._layers:
            return None
        target = self.canonical(layer)
        dev = torch.device(device)
        if self._diag_only:
            return DiagHessian(self._reader.get_tensor_on_device(f"{target}.H", dev).float())
        if isinstance(self._block_size, int):
            v = self._reader.get_tensor_on_device(f"{target}.H", dev)
            if self._corr16:
                diag = self._reader.get_tensor_on_device(f"{target}.H_diag", dev)
                return unpack_block_tril_1d(v, self._block_size, diag=diag)
            scale = (
                self._reader.get_tensor_on_device(f"{target}.H_scale", dev)
                if self._scaled
                else None
            )
            return unpack_block_tril_1d(v, self._block_size, scale=scale)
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


class ProjectedBundle:
    """Zero-copy view projecting a superior cached `Bundle` (`Full` or wider `B`) to `target_block`.

    Mathematically bit-identical to collecting `target_block` (`B=256` or `'diag'`)
    directly on the same prompts and sampling settings, without touching disk or
    re-running ComfyUI. When projecting a `corr16` bundle to `'diag'`, reads only
    the stored FP32 `H_diag` vector (~100x less I/O).
    """

    def __init__(self, inner: Bundle, target_block: int | str):
        self._inner = inner
        self.target_block = target_block
        self.source_block = inner.meta.get("hessian_block")
        self.meta = dict(inner.meta)
        self.meta["hessian_block"] = target_block
        self.meta["projected_from"] = (
            "full" if self.source_block is None else str(self.source_block)
        )
        self._layers = inner._layers

    def __contains__(self, layer: str) -> bool:
        return layer in self._inner

    def __len__(self) -> int:
        return len(self._inner)

    def canonical(self, layer: str) -> str:
        return self._inner.canonical(layer)

    def keys(self) -> list[str]:
        return self._inner.keys()

    def input_amax(self, layer: str) -> float | None:
        return self._inner.input_amax(layer)

    def get(self, layer: str) -> BlockDiagHessian | DiagHessian | None:
        if layer not in self._inner:
            return None
        if self.target_block == "diag" and self._inner._corr16:
            target = self._inner.canonical(layer)
            return DiagHessian(self._inner._reader.get_tensor(f"{target}.H_diag").float())
        from .block_diag import project_hessian

        h = self._inner.get(layer)
        return project_hessian(h, self.target_block) if h is not None else None

    def read_raw_host(self, layer: str) -> tuple | None:
        if layer not in self._inner:
            return None
        if self.target_block == "diag" and self._inner._corr16:
            target = self._inner.canonical(layer)
            diag_cpu = self._inner._reader.get_tensor(f"{target}.H_diag")
            return (diag_cpu, None, False, "diag")
        raw = self._inner.read_raw_host(layer)
        if raw is None:
            return None
        if len(raw) == 4:
            return (*raw, self.target_block)
        return (*raw, None, self.target_block)

    @staticmethod
    def unpack_raw_to_device(
        raw: tuple, device: torch.device | str
    ) -> torch.Tensor | BlockDiagHessian | DiagHessian:
        return Bundle.unpack_raw_to_device(raw, device)

    def get_on_device(
        self, layer: str, device: torch.device | str
    ) -> BlockDiagHessian | DiagHessian | None:
        if layer not in self._inner:
            return None
        dev = torch.device(device)
        if self.target_block == "diag" and self._inner._corr16:
            target = self._inner.canonical(layer)
            return DiagHessian(
                self._inner._reader.get_tensor_on_device(f"{target}.H_diag", dev).float()
            )
        from .block_diag import project_hessian

        h = self._inner.get_on_device(layer, dev)
        return project_hessian(h, self.target_block) if h is not None else None

    def close(self) -> None:
        self._inner.close()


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
