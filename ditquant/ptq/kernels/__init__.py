"""Triton GPU kernels for PTQ acceleration.

Organized into focused submodules:
- `syrk`: packed lower-triangle Hessian SYRK and GPU triangle pack/unpack.
- `ptq_block`: fused block-level GPTQ / LDLQ / GPTAQ quantization kernels.
- `w4a8_fit`: fused per-group FP8 `s_rel` search for W3A8–W6A8 on-the-fly PTQ.
- `nvfp4_sweep`: fused 126-candidate FP8 block-scale sweep for NVFP4 (MSE / Hessian / diag).
- `awq_stats`: fused per-channel activation mean/amax stats for AWQ-Lite.

All entry points fall back to PyTorch when CUDA or Triton is unavailable,
when a kernel requires native FP8 PTX/GCN support absent on the target GPU,
or when `DITQUANT_DISABLE_TRITON=1` is set.
"""
from __future__ import annotations

import os
import sys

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


_FAILED_TRITON_KERNELS: set[str] = set()


def triton_install_hint() -> str:
    """OS-appropriate pip install command for Triton."""
    pkg = "triton-windows" if sys.platform == "win32" else "triton"
    return f"pip install {pkg}"


def missing_triton_warning(device: torch.device | str | None = None) -> str | None:
    """Return a one-line warning when running on CUDA without Triton installed, else None."""
    if HAS_TRITON:
        return None
    if os.environ.get("DITQUANT_DISABLE_TRITON", "").lower() in ("1", "true", "yes"):
        return None
    if device is not None:
        if torch.device(device).type != "cuda":
            return None
    elif not torch.cuda.is_available():
        return None
    return (
        "warning: triton is not installed — using slower PyTorch fallback and 2x Hessian VRAM "
        f"(install with `{triton_install_hint()}` for lower VRAM and faster PTQ)"
    )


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


def triton_fp8_supported(device: torch.device | str | None = None) -> bool:
    """True when Triton can emit native OCP FP8 (`tl.float8e4nv` / `tl.float8e5`) on *device*.

    - NVIDIA CUDA: Ada / Hopper / Blackwell (`SM >= 8.9`); Ampere (`SM 8.0/8.6`)
      lacks native FP8 conversion instructions and fails PTX compilation.
    - AMD ROCm: RDNA4 (`gfx12*`) supports native OCP E4M3FN/E5M2; RDNA3 (`gfx11*`)
      and older architectures fall back cleanly to PyTorch.
    """
    if not triton_available(device):
        return False
    try:
        dev = (
            torch.device(device)
            if device is not None
            else torch.device("cuda", torch.cuda.current_device())
        )
        if getattr(torch.version, "hip", None) is not None:
            props = torch.cuda.get_device_properties(dev)
            gcn = str(getattr(props, "gcnArchName", "") or "").lower()
            if gcn:
                return gcn.startswith("gfx12")
            return int(getattr(props, "major", 0)) >= 12
        return tuple(torch.cuda.get_device_capability(dev)) >= (8, 9)
    except Exception:
        return False


def is_triton_compile_error(exc: BaseException) -> bool:
    """True for Triton compiler / codegen / PTXAS / resource failures."""
    mod = type(exc).__module__ or ""
    if mod.startswith("triton."):
        return True
    name = type(exc).__name__
    return name in ("CompilationError", "PTXASError", "OutOfResources")


def mark_triton_kernel_failed(key: str) -> None:
    _FAILED_TRITON_KERNELS.add(key)


def triton_kernel_failed(key: str) -> bool:
    return key in _FAILED_TRITON_KERNELS


def reset_failed_triton_kernels() -> None:
    _FAILED_TRITON_KERNELS.clear()


from .awq_stats import awq_col_abs_stats_accum  # noqa: E402
from .ptq_block import launch_ptq_block, perm_to_int32, prepare_triton_format  # noqa: E402
from .syrk import (  # noqa: E402
    MIN_PACKED_K,
    SYRK_TILE,
    block_tiles_to_tril_1d,
    pack_corr16_tril_1d_gpu,
    packed_tile_bytes,
    packed_tile_count,
    syrk_block_diag_tiles,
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
    "block_tiles_to_tril_1d",
    "is_triton_compile_error",
    "launch_ptq_block",
    "mark_triton_kernel_failed",
    "missing_triton_warning",
    "pack_corr16_tril_1d_gpu",
    "packed_tile_bytes",
    "packed_tile_count",
    "perm_to_int32",
    "prepare_triton_format",
    "reset_failed_triton_kernels",
    "syrk_block_diag_tiles",
    "syrk_packed_tiles",
    "tiles_to_dense",
    "tiles_to_tril_1d",
    "triton_available",
    "triton_fp8_supported",
    "triton_install_hint",
    "triton_kernel_failed",
    "unpack_tril_1d_gpu",
]
