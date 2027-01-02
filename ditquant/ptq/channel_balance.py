"""Offline Static-Dynamic Channel Balancing for gated linear MLPs (SwiGLU / GeGLU).

Implements the offline weight-absorbing half of ViDiT-Q's Static-Dynamic Channel
Balancing (ICLR 2025): for any gated MLP whose `up` branch is purely linear before
elementwise multiplication with the gate,

    y = W_down @ (act(W_gate @ x) * (W_up @ x + b_up)) + b_down,

introducing any positive per-channel scale vector `s > 0` of length `F`:

    W_up'   = diag(s)^{-1} W_up,    b_up' = b_up / s   (linear `up` half only)
    W_down' = W_down diag(s)
    H_down' = diag(s)^{-1} H_down diag(s)^{-1}

is algebraically exact (`y' == y` bit-for-bit in exact arithmetic) and requires
**zero runtime sidecars or custom kernels** (100% pure `comfy_kitchen` checkpoints).

When paired with `ConvRot-256` (e.g. `int8_tensorwise`, `w6a8_int8`), `diag(s)`
attenuates static per-channel SwiGLU outliers before the block-orthogonal rotation
`Q`, reducing both rotated activation variance across 256-blocks and weight
quantization error (`w_err`). On unrotated micro-block formats (`nvfp4`, `mxfp8`),
`diag(s)` narrows per-16/32-channel dynamic range directly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .block_diag import BlockDiagHessian, DiagHessian

CHANNEL_BALANCE_MODES = ("rms", "amax", "act_only")

# Fused [gate | up] -> down naming conventions in ComfyUI DiTs where `chunk(2, -1)`
# places the linear `up` branch in the SECOND half `[F : 2*F]` (verified against
# `comfy.ops.linear_input_act(..., "swiglu")` and ComfyUI `comfy/ldm/*`).
_FUSED_SECOND_HALF_PAIRS: tuple[tuple[str, str], ...] = (
    (".fc1", ".fc2"),  # MiniMax H3 (`blocks.*.mlp.fc1` / `.fc2`)
    (".gate_up_proj", ".down_proj"),  # MiniMax Music AR, Llama-style fused SwiGLU
    (".gate_up_proj", ".down"),  # Wan VSR
    (".gate_up", ".out"),  # Qwen Image 2.1
    (".w13", ".w2"),  # Fibo2
)

# Unfused (gate, up, down) conventions where `up` is a standalone linear `[F, H]`.
# Note: MossYume `ffn_up`/`ffn_down` (`situ`) applies non-linear `25*tanh(x/25)` to
# `ffn_up` and is intentionally excluded.
_UNFUSED_TRIPLETS: tuple[tuple[str, str, str], ...] = (
    (".up_proj", ".gate_proj", ".down_proj"),  # Flux, Qwen, SenseNova, Llama-style
)


@dataclass(frozen=True)
class GatedMLPPair:
    """One verified linear-`up` / `down` pair eligible for offline channel balancing."""

    up_layer: str
    down_layer: str
    up_start: int
    up_end: int
    hidden_dim: int


@dataclass
class ChannelBalancePlan:
    """Precomputed per-layer channel-balance transforms for one checkpoint source."""

    pairs: list[GatedMLPPair]
    # `up_layer` -> `(scale_fp32_cpu [F], up_start, up_end)` (divide rows & bias slice by `scale`)
    up_scales: dict[str, tuple[torch.Tensor, int, int]]
    # `down_layer` -> `scale_fp32_cpu [F]` (multiply columns by `scale`, conjugate H by `1/scale`)
    down_scales: dict[str, torch.Tensor]
    skipped: dict[str, int]

    def summary_stats(self) -> dict[str, float | int]:
        if not self.down_scales:
            return {"pairs": 0}
        mins = [float(s.min().item()) for s in self.down_scales.values()]
        maxs = [float(s.max().item()) for s in self.down_scales.values()]
        return {
            "pairs": len(self.pairs),
            "s_min": min(mins),
            "s_max": max(maxs),
        }


def detect_gated_mlp_pairs(weight_shapes: dict[str, tuple[int, ...]]) -> list[GatedMLPPair]:
    """Identify verified gated-MLP `(up_layer, down_layer)` pairs from checkpoint shapes.

    `weight_shapes` maps layer name (without `.weight`) to its 2-D `(out, in)` shape.
    Strict shape checks prevent matching standard non-gated MLPs (e.g. GELU `fc1`
    with shape `[F, H]` instead of `[2*F, H]`).
    """
    pairs: list[GatedMLPPair] = []
    used_up: set[str] = set()
    used_down: set[str] = set()

    for layer in sorted(weight_shapes):
        shape = weight_shapes[layer]
        if len(shape) != 2:
            continue
        out_f, in_f = int(shape[0]), int(shape[1])

        matched = False
        for up_sfx, down_sfx in _FUSED_SECOND_HALF_PAIRS:
            if not layer.endswith(up_sfx):
                continue
            prefix = layer[: -len(up_sfx)]
            down_layer = prefix + down_sfx
            down_shape = weight_shapes.get(down_layer)
            if down_shape is None or len(down_shape) != 2:
                continue
            down_out, down_in = int(down_shape[0]), int(down_shape[1])
            # Fused SwiGLU requires `fc1` output width == 2 * `fc2` input width,
            # and matching residual hidden dimension (`fc1.in == fc2.out`).
            if out_f != 2 * down_in or in_f != down_out or down_in <= 0:
                continue
            if layer in used_up or down_layer in used_down:
                continue
            pairs.append(
                GatedMLPPair(
                    up_layer=layer,
                    down_layer=down_layer,
                    up_start=down_in,
                    up_end=2 * down_in,
                    hidden_dim=down_in,
                )
            )
            used_up.add(layer)
            used_down.add(down_layer)
            matched = True
            break
        if matched:
            continue

        for up_sfx, gate_sfx, down_sfx in _UNFUSED_TRIPLETS:
            if not layer.endswith(up_sfx):
                continue
            prefix = layer[: -len(up_sfx)]
            gate_layer = prefix + gate_sfx
            down_layer = prefix + down_sfx
            gate_shape = weight_shapes.get(gate_layer)
            down_shape = weight_shapes.get(down_layer)
            if gate_shape is None or down_shape is None:
                continue
            if len(gate_shape) != 2 or len(down_shape) != 2:
                continue
            if tuple(gate_shape) != (out_f, in_f):
                continue
            down_out, down_in = int(down_shape[0]), int(down_shape[1])
            if out_f != down_in or in_f != down_out or down_in <= 0:
                continue
            if layer in used_up or down_layer in used_down:
                continue
            pairs.append(
                GatedMLPPair(
                    up_layer=layer,
                    down_layer=down_layer,
                    up_start=0,
                    up_end=down_in,
                    hidden_dim=down_in,
                )
            )
            used_up.add(layer)
            used_down.add(down_layer)
            break

    return pairs


def _up_policy_scale_guard(qtype: Any, ctx: Any) -> str:
    """Return how safely `up_layer` absorbs per-row division by `s_j`.

    - `"rowwise"`: independent per-row FP32/E8M0 weight scale (or BF16 `keep`);
      dividing rows by `s_j` introduces zero quantization error on `up_layer`.
    - `"nvfp4"`: per-16-block E4M3 scales share a tensor `global_scale`; safe only
      when `min(s_j)` is guarded so `max(|W_up / s|)` does not blow up `global_scale`.
    - `"incompatible"`: per-tensor scalar scale (e.g. tensorwise FP8/INT8); skip.
    """
    if qtype is None:
        return "rowwise"
    name = getattr(qtype, "name", "")
    if name == "int8_tensorwise":
        return "rowwise" if bool(ctx.opt("per_channel", True)) else "incompatible"
    if name in (
        "w6a8_int8",
        "w5a8_int8",
        "asym_w4a8_int8",
        "w3a8_int8",
        "convrot_w4a4",
        "mxfp8",
        "mxfp4",
        "awq_w4a16",
        "svdquant_w4a4",
    ):
        return "rowwise"
    if name == "nvfp4":
        return "nvfp4"
    return "incompatible"


def read_hessian_diag(hess: Any, layer: str) -> torch.Tensor | None:
    """Read 1-D FP32 Hessian diagonal `diag(H)` for *layer* without unpacking full blocks."""
    if hess is None or layer not in hess:
        return None
    # Overlay wrapper
    extra = getattr(hess, "extra", None)
    base = getattr(hess, "base", None)
    if base is not None:
        if extra is not None and layer in extra:
            return read_hessian_diag(extra, layer)
        return read_hessian_diag(base, layer)
    # ProjectedBundle wrapper
    inner = getattr(hess, "_inner", None)
    if inner is not None:
        return read_hessian_diag(inner, layer)
    # Bundle fast paths (reads only 1-D `H_diag` or `H`, ~56 KiB instead of full blocks)
    reader = getattr(hess, "_reader", None)
    if reader is not None and hasattr(hess, "canonical"):
        target = hess.canonical(layer)
        if getattr(hess, "_diag_only", False):
            return reader.get_tensor(f"{target}.H").float()
        if getattr(hess, "_corr16", False):
            return reader.get_tensor(f"{target}.H_diag").float()
    # Generic fallback (fp32/fp16 Bundle, dict[str, Tensor], BlockDiagHessian, DiagHessian)
    h = hess.get(layer)
    if h is None:
        return None
    if isinstance(h, (BlockDiagHessian, DiagHessian)):
        return h.diagonal().detach().cpu().float()
    if torch.is_tensor(h):
        if h.ndim == 1:
            return h.detach().cpu().float()
        return h.diagonal().detach().cpu().float()
    return None


def compute_channel_balance_scale(
    h_diag: torch.Tensor,
    w_down: torch.Tensor,
    *,
    alpha: float = 0.5,
    max_scale: float = 16.0,
    mode: str = "rms",
    min_scale_floor: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute positive per-channel balance scale `s [F]` for `W_down [N, F]`.

    Uses `a_j = sqrt(H_diag[j])` (calibration input RMS) and column magnitude `w_j`
    of `W_down`:
    - `mode="rms"` (default, optimal under ConvRot & L2 distortion):
      `w_j = sqrt(mean_i W_down[i, j]^2)`, `raw_s = a_j^alpha / w_j^(1 - alpha)`.
    - `mode="amax"` (classic SmoothQuant):
      `w_j = max_i |W_down[i, j]|`, `raw_s = a_j^alpha / w_j^(1 - alpha)`.
    - `mode="act_only"`:
      `raw_s = a_j^alpha` (pure activation damping, ignores `W_down`).

    Normalized by geometric mean across active channels and clamped to
    `[min_s, max_scale]` where `min_s = max(1/max_scale, min_scale_floor or 0)`.
    Dead channels (`H_diag <= 0` or zero column norm) receive `s = 1.0`.
    """
    if mode not in CHANNEL_BALANCE_MODES:
        raise ValueError(f"channel_balance.mode must be one of {CHANNEL_BALANCE_MODES}, got {mode!r}")
    hd = h_diag.detach().float().reshape(-1)
    wf = w_down.detach().float()
    if wf.ndim != 2 or wf.shape[1] != hd.shape[0]:
        raise ValueError(
            f"channel_balance shape mismatch: w_down={tuple(wf.shape)} vs h_diag={tuple(hd.shape)}"
        )
    a = hd.clamp_min(0.0).sqrt()
    if mode == "rms":
        w_stat = wf.pow(2).mean(dim=0).sqrt()
    elif mode == "amax":
        w_stat = wf.abs().amax(dim=0)
    else:
        w_stat = torch.ones_like(a)

    # Guard against dead / numerical-zero channels.
    a_pos = a[a > 0.0]
    w_pos = w_stat[w_stat > 0.0]
    if a_pos.numel() == 0 or w_pos.numel() == 0:
        return torch.ones_like(a, dtype=torch.float32)

    a_eps = max(float(a_pos.median().item()) * 1e-4, 1e-12)
    w_eps = max(float(w_pos.median().item()) * 1e-4, 1e-12)
    active = (a > a_eps) & (w_stat > w_eps)
    if not bool(active.any()):
        return torch.ones_like(a, dtype=torch.float32)

    a_safe = a.clamp_min(a_eps)
    w_safe = w_stat.clamp_min(w_eps)
    alpha_f = float(alpha)
    if mode == "act_only":
        log_raw = alpha_f * a_safe.log()
    else:
        log_raw = alpha_f * a_safe.log() - (1.0 - alpha_f) * w_safe.log()

    gm_log = log_raw[active].mean()
    s = (log_raw - gm_log).exp()
    hi = float(max_scale)
    lo = 1.0 / hi
    if min_scale_floor is not None:
        if torch.is_tensor(min_scale_floor):
            lo_vec = min_scale_floor.detach().to(device=s.device, dtype=torch.float32).clamp(min=lo, max=hi)
            s = torch.maximum(s, lo_vec).clamp(max=hi)
        else:
            s = s.clamp(min=max(lo, float(min_scale_floor)), max=hi)
    else:
        s = s.clamp(min=lo, max=hi)
    s = torch.where(active, s, torch.ones_like(s))
    return s.to(dtype=torch.float32)


def scale_hessian_diag_conj(
    H: torch.Tensor | BlockDiagHessian | DiagHessian,
    inv_s: torch.Tensor,
) -> torch.Tensor | BlockDiagHessian | DiagHessian:
    """Compute exact `diag(inv_s) H diag(inv_s)` without mutating *H*."""
    if isinstance(H, (BlockDiagHessian, DiagHessian)):
        return H.scale_channels(inv_s)
    inv_f = inv_s.to(device=H.device, dtype=torch.float32)
    return H.float() * inv_f[:, None] * inv_f[None, :]


def apply_up_weight_scale(
    w_up: torch.Tensor,
    scale: torch.Tensor,
    up_start: int,
    up_end: int,
) -> torch.Tensor:
    """Return FP32 copy of `w_up` with rows `[up_start:up_end]` divided by `scale`."""
    out = w_up.float().clone()
    inv_s = (1.0 / scale.to(device=out.device, dtype=torch.float32))[:, None]
    out[up_start:up_end].mul_(inv_s)
    return out


def apply_up_bias_scale(
    b_up: torch.Tensor,
    scale: torch.Tensor,
    up_start: int,
    up_end: int,
) -> torch.Tensor:
    """Return copy of `b_up` (same dtype) with entries `[up_start:up_end]` divided by `scale`."""
    out = b_up.float().clone()
    out[up_start:up_end].div_(scale.to(device=out.device, dtype=torch.float32))
    return out.to(dtype=b_up.dtype)


def apply_down_weight_scale(w_down: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Return FP32 copy of `w_down` with columns multiplied by `scale`."""
    return w_down.float() * scale.to(device=w_down.device, dtype=torch.float32)[None, :]


def build_channel_balance_plan(
    source: Any,
    plan: Any,
    hess: Any,
    *,
    alpha: float = 0.5,
    max_scale: float = 16.0,
    mode: str = "rms",
    nonlinear: set[str] | None = None,
    unseen: set[str] | None = None,
) -> ChannelBalancePlan:
    """Discover eligible gated-MLP pairs in *source* and precompute per-channel scales.

    Runs once before the streaming quantization pass so layer iteration order
    (`fc1` before `fc2` or vice versa) never affects correctness. Memory footprint
    is ~2–3 MiB for a 50-block 20B DiT (one `[F]` FP32 vector per pair).
    """
    nonlinear_s = nonlinear or set()
    unseen_s = unseen or set()
    skipped: dict[str, int] = {}

    weight_shapes: dict[str, tuple[int, ...]] = {}
    for key in source.weights():
        if not key.endswith(".weight"):
            continue
        if plan.is_dropped(key):
            continue
        layer = key[: -len(".weight")]
        try:
            weight_shapes[layer] = tuple(source.shape(key))
        except Exception:
            continue

    candidates = detect_gated_mlp_pairs(weight_shapes)
    pairs: list[GatedMLPPair] = []
    up_scales: dict[str, tuple[torch.Tensor, int, int]] = {}
    down_scales: dict[str, torch.Tensor] = {}

    for pair in candidates:
        if pair.up_layer in nonlinear_s or pair.down_layer in nonlinear_s:
            skipped["nonlinear"] = skipped.get("nonlinear", 0) + 1
            continue
        if pair.up_layer in unseen_s or pair.down_layer in unseen_s:
            skipped["unseen"] = skipped.get("unseen", 0) + 1
            continue

        down_qt, down_ctx, down_named = plan.resolve(pair.down_layer)
        if down_qt is None or down_ctx is None:
            skipped["down-kept"] = skipped.get("down-kept", 0) + 1
            continue
        down_key = f"{pair.down_layer}.weight"
        if pair.down_layer not in getattr(source, "conf", {}):
            from ..layer_runner import _gate_meta

            if _gate_meta(
                down_qt,
                down_ctx,
                pair.down_layer,
                source.dtype(down_key),
                source.shape(down_key),
                down_named,
            ):
                skipped["down-gated"] = skipped.get("down-gated", 0) + 1
                continue
        if down_qt.uses_awq(down_ctx):
            skipped["down-awq"] = skipped.get("down-awq", 0) + 1
            continue
        if down_qt.input_scale_multiplier(down_ctx) is not None:
            skipped["down-static-input-scale"] = skipped.get("down-static-input-scale", 0) + 1
            continue

        up_qt, up_ctx, _ = plan.resolve(pair.up_layer)
        up_guard = _up_policy_scale_guard(up_qt, up_ctx)
        if up_guard == "incompatible":
            skipped["up-per-tensor"] = skipped.get("up-per-tensor", 0) + 1
            continue

        h_diag = read_hessian_diag(hess, pair.down_layer)
        if h_diag is None or h_diag.numel() != pair.hidden_dim:
            skipped["no-hessian"] = skipped.get("no-hessian", 0) + 1
            continue

        w_down = (
            source.dequantize(pair.down_layer)
            if pair.down_layer in getattr(source, "conf", {})
            else source.get(f"{pair.down_layer}.weight")
        )
        # For NVFP4 `up_layer`, compute exact per-channel lower bound
        # `s_min[j] = max_k |W_up[j, k]| / max(|W_fc1|)` so dividing rows of
        # `W_up` by `s` never increases `up_layer`'s shared `global_scale` while
        # preserving bidirectional balancing on quiet channels (`s < 1`).
        min_floor: float | torch.Tensor | None = None
        if up_guard == "nvfp4":
            w_up_full = (
                source.dequantize(pair.up_layer)
                if pair.up_layer in getattr(source, "conf", {})
                else source.get(f"{pair.up_layer}.weight")
            )
            w_up_f = w_up_full.detach().float()
            m_up = float(w_up_f.abs().amax().item())
            if m_up > 0.0:
                r_up = w_up_f[pair.up_start : pair.up_end].abs().amax(dim=1)
                min_floor = (r_up / m_up).clamp(min=1.0 / float(max_scale), max=1.0)
            else:
                min_floor = 1.0
            del w_up_full, w_up_f
        s = compute_channel_balance_scale(
            h_diag,
            w_down,
            alpha=alpha,
            max_scale=max_scale,
            mode=mode,
            min_scale_floor=min_floor,
        )
        del w_down
        pairs.append(pair)
        up_scales[pair.up_layer] = (s, pair.up_start, pair.up_end)
        down_scales[pair.down_layer] = s

    return ChannelBalancePlan(
        pairs=pairs,
        up_scales=up_scales,
        down_scales=down_scales,
        skipped=skipped,
    )
