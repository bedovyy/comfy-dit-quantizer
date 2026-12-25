"""Triton GPU kernels for PTQ acceleration.

Organized into two focused submodules:
- `syrk`: packed lower-triangle Hessian SYRK and GPU triangle pack/unpack.
- `ptq_block`: fused block-level GPTQ / LDLQ / GPTAQ quantization kernels.

All entry points fall back to PyTorch when CUDA or Triton is unavailable, or
when `DITQUANT_DISABLE_TRITON=1` is set.
"""
from __future__ import annotations

import os

import torch

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def triton_available(device: torch.device | str | None = None) -> bool:
    if not HAS_TRITON:
        return False
    if os.environ.get("DITQUANT_DISABLE_TRITON", "").lower() in ("1", "true", "yes"):
        return False
    if device is not None:
        dev = torch.device(device)
        if dev.type != "cuda":
            return False
    return torch.cuda.is_available()


from .awq_stats import awq_col_abs_stats_accum  # noqa: E402
from .ptq_block import launch_ptq_block, perm_to_int32, prepare_triton_format  # noqa: E402
from .syrk import (  # noqa: E402
    MIN_PACKED_K,
    SYRK_TILE,
    packed_tile_bytes,
    packed_tile_count,
    syrk_packed_tiles,
    tiles_to_dense,
    tiles_to_tril_1d,
    unpack_tril_1d_gpu,
)

__all__ = [
    "HAS_TRITON",
    "MIN_PACKED_K",
    "SYRK_TILE",
    "awq_col_abs_stats_accum",
    "launch_ptq_block",
    "packed_tile_bytes",
    "packed_tile_count",
    "perm_to_int32",
    "prepare_triton_format",
    "syrk_packed_tiles",
    "tiles_to_dense",
    "tiles_to_tril_1d",
    "triton_available",
    "unpack_tril_1d_gpu",
]
