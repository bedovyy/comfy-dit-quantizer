"""Video, audio-video, and multi-stream (`NestedTensor`) latent abstractions.

Keeps 3D temporal latent grid rules and ComfyUI `NestedTensor` stream handling
isolated from the shared image/video sampling pipeline (`inputs.py`,
`calibration.py`, `sequential.py`, `tools/compare_*.py`, `tools/plan_mixed.py`).

Pure PyTorch at import time (no ComfyUI imports until `build_video_latent` runs),
so tools and cache readers can handle multi-stream latents even without ComfyUI
loaded.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import torch

_STEP_STREAM_RE = re.compile(r"^s(\d+)(?:__s(\d+))?$")
DEFAULT_COMPARE_FRAMES = 8
DEFAULT_COMPARE_FRAMES_LONG = 16
MAX_AUTO_COMPARE_FRAMES = 24


def auto_compare_frame_count(num_frames: int) -> int:
    """Adaptive extracted lossless-PNG frame count for video comparison.

    - Short previews (`T <= 32`, e.g. 21f–22f): 8 frames (~every 2–3 frames)
    - Standard clips (`33 <= T <= 160`, e.g. 81f, 96f, 120f): 16 frames (~every 5–7 frames)
    - Long clips (`T > 160`): 24 frames (capped to bound storage & metric compute)

    Note: 16-frame indices are an exact mathematical superset of 8-frame and
    4-frame indices for every clip length `T`, so upgrading preserves legacy refs.
    """
    t = max(1, int(num_frames))
    if t <= 1:
        return 1
    if t <= 32:
        return DEFAULT_COMPARE_FRAMES
    if t <= 160:
        return DEFAULT_COMPARE_FRAMES_LONG
    return MAX_AUTO_COMPARE_FRAMES


class NestedLatent:
    """Lightweight ComfyUI-free container matching `comfy.nested_tensor.NestedTensor`.

    Used when reloading multi-stream latents from `compare_cache` without
    requiring ComfyUI to be imported.
    """

    is_nested = True

    def __init__(self, tensors: list[torch.Tensor] | tuple[torch.Tensor, ...]):
        self.tensors = list(tensors)

    @property
    def shape(self) -> torch.Size:
        return self.tensors[0].shape

    @property
    def ndim(self) -> int:
        return max((t.ndim for t in self.tensors), default=0)

    @property
    def device(self) -> torch.device:
        return self.tensors[0].device

    @property
    def dtype(self) -> torch.dtype:
        return self.tensors[0].dtype

    def to(self, *args, **kwargs) -> NestedLatent:
        return NestedLatent([t.to(*args, **kwargs) for t in self.tensors])

    def cpu(self) -> NestedLatent:
        return self.to(device="cpu")

    def float(self) -> NestedLatent:
        return self.to(dtype=torch.float32)

    def unbind(self) -> list[torch.Tensor]:
        return self.tensors


# ---------------------------------------------------------------------------
# Generic plain / NestedTensor operations
# ---------------------------------------------------------------------------
def is_nested(x: Any) -> bool:
    """True for ComfyUI `NestedTensor` or `NestedLatent` multi-stream containers."""
    return bool(getattr(x, "is_nested", False) and hasattr(x, "tensors"))


def streams(x: Any) -> list[torch.Tensor]:
    """Return component tensors for a plain tensor (`[x]`) or nested latent (`list(x.tensors)`)."""
    if is_nested(x):
        return list(x.tensors)
    return [x]


def primary(x: Any) -> torch.Tensor:
    """Return the primary (image / video) stream of a plain or multi-stream latent."""
    return x.tensors[0] if is_nested(x) else x


def apply_streams(x: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    """Map *fn* across every tensor stream, preserving the container class when nested."""
    if is_nested(x):
        return type(x)([fn(t) for t in x.tensors])
    return fn(x)


def detach_clone(x: Any) -> Any:
    """`detach().clone()` that works identically for plain tensors and `NestedTensor`s."""
    return apply_streams(x, lambda t: t.detach().clone())


def to_cpu_fp32(x: Any) -> Any:
    """Move a plain or multi-stream latent to CPU float32."""
    return apply_streams(x, lambda t: t.detach().to("cpu", dtype=torch.float32))


# ---------------------------------------------------------------------------
# Safetensors packing / unpacking for compare_cache (backward-compatible)
# ---------------------------------------------------------------------------
def pack_step_tensors(step: int, latent: Any, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Serialize one step's plain or multi-stream latent into safetensors dict entries.

    Plain tensors (images & single-stream videos) write only `s{step:03d}` for
    100% backward compatibility with existing caches. Multi-stream `NestedTensor`s
    write stream 0 under `s{step:03d}` and streams 1..N-1 under `s{step:03d}__s{i}`.
    """
    prefix = f"s{int(step):03d}"
    comp = streams(latent)
    out: dict[str, torch.Tensor] = {}
    for idx, t in enumerate(comp):
        key = prefix if idx == 0 else f"{prefix}__s{idx}"
        out[key] = t.detach().to("cpu", dtype=dtype).contiguous()
    return out


def unpack_step_tensors(raw: dict[str, torch.Tensor]) -> dict[int, Any]:
    """Reconstruct `{step: tensor_or_nested}` in CPU float32 from safetensors entries."""
    grouped: dict[int, dict[int, torch.Tensor]] = {}
    for key, tensor in raw.items():
        m = _STEP_STREAM_RE.match(key)
        if not m:
            continue
        step = int(m.group(1))
        sidx = int(m.group(2)) if m.group(2) is not None else 0
        grouped.setdefault(step, {})[sidx] = tensor.to(dtype=torch.float32)

    out: dict[int, Any] = {}
    for step, by_idx in grouped.items():
        if len(by_idx) == 1 and 0 in by_idx:
            out[step] = by_idx[0]
        else:
            ordered = [by_idx[i] for i in sorted(by_idx)]
            out[step] = NestedLatent(ordered)
    return out


def step_key_number(key: str) -> int | None:
    """Extract the step number from a cached latent tensor key (`s008` or `s008__s1`)."""
    m = _STEP_STREAM_RE.match(key)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# 3D Video / Audio-Video empty latent construction
# ---------------------------------------------------------------------------
def video_latent_t(latent_format: Any, frames: int) -> int:
    """Compute temporal latent token count `T` for a ComfyUI 3D `LatentFormat`."""
    lf_name = type(latent_format).__name__
    if lf_name in ("MiniMaxH3AV", "MiniMaxH3Video"):
        # MiniMax H3 24 fps frame grid: 17*k + 5 (5 -> 2, 22 -> 7, 39 -> 12, 124 -> 37)
        fc = max(5, int(frames))
        while fc % 17 != 5:
            fc += 1
        return 2 if fc <= 5 else ((fc - 5) // 17) * 5 + 2
    tmp = max(1, int(getattr(latent_format, "temporal_downscale_ratio", 4) or 4))
    return max(1, ((int(frames) - 1) // tmp) + 1)


def build_video_latent(
    model: Any,
    latent_format: Any,
    width: int,
    height: int,
    frames: int,
    *,
    batch: int = 1,
) -> Any:
    """Build an empty 5D video or multi-stream AV latent at *model*'s native scale.

    Calls `comfy.sample.fix_empty_latent_channels(model, x)` without a spatial
    override so `latent_format.fix_empty_latent(x)` still runs (producing a
    joint `(video, audio)` `NestedTensor` for models like `MiniMaxH3AV`).
    """
    import comfy.sample

    sp = max(1, int(getattr(latent_format, "spacial_downscale_ratio", 8) or 8))
    ch = max(1, int(getattr(latent_format, "latent_channels", 16) or 16))
    latent_t = video_latent_t(latent_format, int(frames))
    lh = max(1, int(height) // sp)
    lw = max(1, int(width) // sp)
    x = torch.zeros([batch, ch, latent_t, lh, lw])
    return comfy.sample.fix_empty_latent_channels(model, x)


# ---------------------------------------------------------------------------
# Multi-frame video selection & decoded frame extraction (skipping frame 0)
# ---------------------------------------------------------------------------
def select_video_frame_indices(
    num_frames: int,
    max_frames: int | None = None,
    *,
    skip_first: bool = True,
) -> list[int]:
    """Select up to *max_frames* evenly spaced frame indices from a decoded clip.

    When `max_frames is None` (default), uses `auto_compare_frame_count(num_frames)`
    (8 frames for `T <= 32`, 16 for `33 <= T <= 160`, 24 for `T > 160`).
    When `skip_first=True` (default) and `num_frames >= 2`, frame 0 is omitted
    because I2V / Ref2V models pin frame 0 directly to the input reference image.
    Indices partition `(0, T - 1]` uniformly (e.g. `T=21, k=4 -> [5, 10, 15, 20]`,
    `T=22, k=8 -> [3, 5, 8, 10, 13, 16, 18, 21]`, `T=120, k=16` -> 16 frames every ~7.5f),
    always including the final frame where temporal drift is largest.
    """
    t = max(1, int(num_frames))
    k = auto_compare_frame_count(t) if max_frames is None else max(1, int(max_frames))
    if t <= 1:
        return [0]
    if skip_first:
        avail = t - 1
        if avail <= k:
            return list(range(1, t))
        if k == 1:
            # Representative middle generated frame (never frame 0)
            return [max(1, t // 2)]
        raw = [max(1, min(t - 1, round((i + 1) * (t - 1) / k))) for i in range(k)]
        return list(dict.fromkeys(raw))
    if t <= k:
        return list(range(t))
    if k == 1:
        return [t // 2]
    raw = [max(0, min(t - 1, round(i * (t - 1) / (k - 1)))) for i in range(k)]
    return list(dict.fromkeys(raw))


def extract_decoded_frames(
    pixels: torch.Tensor,
    max_frames: int | None = None,
    *,
    skip_first: bool = True,
) -> tuple[torch.Tensor, list[int]]:
    """Normalize raw ComfyUI VAE output to `[K, 3, H, W]` plus selected frame indices.

    Returns `(tensor_nchw, frame_indices)`:
    - Single-frame images (`[1, H, W, C]`, `[H, W, C]`, or 5D with `T == 1`)
      return `([1, 3, H, W], [])` so image caches keep legacy single-file names.
    - Multi-frame videos (`[B, T, H, W, C]` or flattened `[T, H, W, C]` with
      `T >= 2`) select `select_video_frame_indices(T, max_frames, skip_first=skip_first)`
      and return `([K, 3, H, W], indices)`.
    """
    t = pixels
    frame_indices: list[int] = []
    if t.ndim == 5:
        # [B, T, H, W, C] (standard ComfyUI 3D VAE output)
        t = t[0]  # -> [T, H, W, C]
        if t.shape[0] >= 2:
            frame_indices = select_video_frame_indices(
                int(t.shape[0]), max_frames=max_frames, skip_first=skip_first
            )
            t = t[frame_indices]
    elif t.ndim == 4 and t.shape[0] >= 2:
        # Flattened [T, H, W, C] video batch from custom 3D VAEs
        frame_indices = select_video_frame_indices(
            int(t.shape[0]), max_frames=max_frames, skip_first=skip_first
        )
        t = t[frame_indices]
    elif t.ndim == 3:
        t = t[None]

    if t.shape[-1] in (3, 4) and t.shape[1] not in (3, 4):
        t = t[..., :3].permute(0, 3, 1, 2)
    return t, frame_indices
