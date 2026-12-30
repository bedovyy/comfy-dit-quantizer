"""AWQ-Lite (`pre_quant_scale`) channel smoothing for NVFP4 (W4A4).

Implements ModelOpt's AWQ-Lite search over exponent `alpha in [0, 1]`:
    s_j(alpha) = act_scale_j^alpha / (w_scale_j^(1 - alpha) + eps)
    s_j        = s_j / sqrt(max(s) * min(s))
    pre_quant_scale = (1 / s).to(bfloat16)

At inference, ComfyUI's stock `TensorCoreNVFP4Layout` / `MixedPrecisionOp`
multiplies activations by `pre_quant_scale` before NVFP4 activation quantization
(`x' = x * pre_quant_scale`), while the stored weight was quantized from
`W' = W / pre_quant_scale[None, :]`. Because we invert the exact BF16
`pre_quant_scale` tensor stored in the checkpoint, `(x * pqs) @ (W / pqs)^T`
matches `x @ W^T` algebraically with zero runtime dtype cast or ComfyUI changes.

Compatible with both RTN (0 Hessian VRAM) and Hessian PTQ (`ldlq`/`gptq`/`gptaq`,
transforming `H' = diag(pqs) @ H @ diag(pqs)` and `dXXT' = diag(pqs) @ dXXT @ diag(pqs)`).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ..streaming import ColdSafetensorsReader, StreamingSafetensorsWriter

NVFP4_DIV = 448.0 * 6.0  # F8_E4M3_MAX * F4_E2M1_MAX = 2688.0
AWQ_MANIFEST_KEY = "ditquant"


@dataclass
class AWQStats:
    """Per-layer activation summary collected in one lightweight calibration pass."""

    act_scale: torch.Tensor    # [K] float32 CPU: mean(|X|) per input channel
    act_amax_ch: torch.Tensor  # [K] float32 CPU: max(|X|) per input channel
    x_sub: torch.Tensor        # [M_sub, K] bfloat16 CPU: strided token subsample


def alpha_grid(alpha_step: float = 0.1) -> list[float]:
    """Build `[0.0, alpha_step, ..., 1.0]`, always including both endpoints."""
    step = float(alpha_step)
    if step <= 0.0 or step > 1.0:
        raise ValueError(f"alpha_step must be in (0, 1], got {alpha_step!r}")
    out = [0.0]
    k = 1
    while True:
        a = round(k * step, 6)
        if a >= 1.0 - 1e-6:
            break
        out.append(a)
        k += 1
    out.append(1.0)
    return out


def _get_weight_scale(w: torch.Tensor, block_size: int = 16) -> torch.Tensor:
    """Mean per-channel weight magnitude relative to each 16-wide block's amax."""
    orig_k = w.shape[1]
    pad = (-orig_k) % block_size
    wp = F.pad(w.float(), (0, pad)) if pad else w.float()
    wb = wp.reshape(-1, block_size).abs()
    wb_amax = wb.amax(dim=1, keepdim=True)
    rel = wb / (wb_amax + torch.finfo(torch.float32).tiny)
    rel = rel.reshape(w.shape[0], -1)[:, :orig_k]
    return rel.mean(dim=0)


def _candidate_scale(
    act_scale: torch.Tensor, w_scale: torch.Tensor, alpha: float
) -> torch.Tensor:
    """AWQ-Lite scale `s = act^alpha / w^(1 - alpha)`, balanced around geometric mean."""
    eps = torch.finfo(torch.float32).tiny
    s = act_scale.float().pow(alpha) / (w_scale.float().pow(1.0 - alpha) + eps)
    s = s.clamp(min=1e-4, max=1e4)
    norm = (s.max() * s.min()).sqrt().clamp(min=1e-12)
    return s / norm


def _nvfp4_w4a4_linear(
    x_s: torch.Tensor,
    in_sc: torch.Tensor,
    qt_w,
    m_orig: int,
    n_orig: int,
) -> torch.Tensor:
    """Evaluate W4A4 NVFP4 linear output via Blackwell `scaled_mm_nvfp4` or dequant fallback."""
    import comfy_kitchen as ck

    pad_x = (m_orig % 16 != 0) or (x_s.shape[1] % 16 != 0)
    is_rocm = x_s.is_cuda and getattr(torch.version, "hip", None) is not None
    if is_rocm and hasattr(ck, "use_backend"):
        # Avoid comfy_kitchen Triton NVFP4 inline PTX on AMD RDNA4 (cap=(12, 0)).
        with ck.use_backend("eager"):
            x_qdata, bs_x = ck.quantize_nvfp4(x_s, in_sc, pad_16x=pad_x)
    else:
        x_qdata, bs_x = ck.quantize_nvfp4(x_s, in_sc, pad_16x=pad_x)
    if x_s.is_cuda and not is_rocm:
        try:
            y_q = ck.scaled_mm_nvfp4(
                x_qdata,
                qt_w._qdata,
                tensor_scale_a=in_sc,
                tensor_scale_b=qt_w._params.scale,
                block_scale_a=bs_x,
                block_scale_b=qt_w._params.block_scale,
                out_dtype=torch.bfloat16,
            )
            return y_q[:m_orig, :n_orig]
        except (NotImplementedError, RuntimeError):
            pass
    # CPU or pre-Blackwell GPU fallback: identical algebraic W4A4 result.
    x_deq = ck.dequantize_nvfp4(x_qdata, in_sc, bs_x, torch.bfloat16)[:m_orig, : x_s.shape[1]]
    w_deq = qt_w.dequantize().to(dtype=torch.bfloat16)
    return F.linear(x_deq, w_deq)


def _pick_min_loss(indices: list[int], losses_by_i: dict[int, torch.Tensor]) -> int | None:
    """Return the index in `indices` with minimum finite loss (ties -> earliest), or None."""
    stacked = torch.stack([losses_by_i[i] for i in indices])
    safe = torch.where(torch.isfinite(stacked), stacked, torch.full_like(stacked, float("inf")))
    best_val, best_pos = safe.min(dim=0)
    pair = torch.stack([best_val, best_pos.to(best_val.dtype)]).tolist()
    if math.isfinite(pair[0]):
        return indices[int(pair[1])]
    return None


@torch.no_grad()
def search_awq_pre_quant_scale(
    w: torch.Tensor,
    stats: AWQStats,
    qtype,
    ctx,
    *,
    alpha_step: float = 0.1,
    input_scale_mult: float | None = None,
    max_rows: int = 1024,
    two_stage: bool = True,
) -> tuple[torch.Tensor, float]:
    """Find best BF16 `pre_quant_scale` (`[K]`) minimizing true W4A4 NVFP4 output MSE.

    Returns `(pqs_bf16, best_alpha)`. When `best_alpha == 0.0`, smoothing did
    not improve output MSE over baseline (`pqs_bf16` is all-ones) and callers
    should omit `.pre_quant_scale` from the checkpoint.

    When `max_rows > 0` and `w.shape[0] > max_rows`, evaluates candidate output
    MSE on `max_rows` evenly strided output channels while still computing the
    per-channel weight scale `w_sc` and global tensor scale `s_global` from the
    full weight matrix (exact `O(K)` column-amax reduction). When `two_stage`
    is enabled and `len(alphas) >= 7`, evaluates a stride-2 coarse grid plus
    both endpoints first, then refines the two immediate neighbors around the
    coarse optimum (7-8 evaluations instead of 11 at `alpha_step=0.1`).
    """
    device = w.device
    n_orig, k = w.shape
    ones = torch.ones(k, device=device, dtype=torch.bfloat16)
    if stats.x_sub.numel() == 0 or float(stats.act_amax_ch.max()) <= 0.0:
        return ones, 0.0

    x_dev = stats.x_sub.to(device=device, dtype=torch.bfloat16)
    m_orig = x_dev.shape[0]
    w_bf16 = w.to(torch.bfloat16)

    # Full-matrix channel stats so candidate scales and global NVFP4 tensor
    # scale match the un-subsampled weight exactly.
    w_sc = _get_weight_scale(w_bf16, block_size=16)
    subsampled = max_rows > 0 and n_orig > max_rows
    if subsampled:
        w_col_amax = w.abs().amax(dim=0).float()
        row_idx = torch.linspace(0, n_orig - 1, steps=max_rows, device=device).round().long()
        w_eval_bf16 = w_bf16.index_select(0, row_idx)
        w_eval_f32 = w.index_select(0, row_idx).float()
    else:
        w_col_amax = None
        w_eval_bf16 = w_bf16
        w_eval_f32 = w.float()
    n_eval = w_eval_f32.shape[0]
    y_ref = F.linear(x_dev, w_eval_bf16).float()

    a_sc = stats.act_scale.to(device=device, dtype=torch.float32)
    a_am = stats.act_amax_ch.to(device=device, dtype=torch.float32)
    use_global_scale = subsampled and hasattr(qtype, "make_scale")

    alphas = alpha_grid(alpha_step)
    cands_by_i: dict[int, torch.Tensor] = {}
    losses_by_i: dict[int, torch.Tensor] = {}

    def _eval_index(idx: int) -> None:
        if idx in cands_by_i:
            return
        alpha = alphas[idx]
        if alpha == 0.0:
            pqs_bf16 = ones
            w_scaled = w_eval_f32
            s_global = (
                qtype.make_scale(w_col_amax.unsqueeze(0), ctx)
                if use_global_scale and w_col_amax is not None
                else None
            )
        else:
            s = _candidate_scale(a_sc, w_sc, alpha)
            pqs_bf16 = (1.0 / s).to(torch.bfloat16)
            pqs_safe = pqs_bf16.float().clamp(min=1e-6)
            w_scaled = w_eval_f32 / pqs_safe[None, :]
            s_global = (
                qtype.make_scale((w_col_amax / pqs_safe).unsqueeze(0), ctx)
                if use_global_scale and w_col_amax is not None
                else None
            )

        qt_w = qtype.quantize(w_scaled, ctx, scale=s_global, orig_dtype=torch.bfloat16)
        x_s = (x_dev * pqs_bf16[None, :]).contiguous()
        if input_scale_mult is not None:
            in_amax = (a_am * pqs_bf16.float()).amax() * float(input_scale_mult)
        else:
            in_amax = torch.linalg.vector_norm(x_s, ord=float("inf")).float()
        in_sc = (in_amax / NVFP4_DIV).clamp(min=1e-12).reshape(1)

        y_q = _nvfp4_w4a4_linear(x_s, in_sc, qt_w, m_orig, n_eval)
        cands_by_i[idx] = pqs_bf16
        losses_by_i[idx] = (y_q.float() - y_ref).pow(2).mean()

    if two_stage and len(alphas) >= 7:
        coarse = sorted(set(range(0, len(alphas), 2)) | {len(alphas) - 1})
        for idx in coarse:
            _eval_index(idx)
        best_coarse = _pick_min_loss(coarse, losses_by_i)
        if best_coarse is not None:
            for nb in (best_coarse - 1, best_coarse + 1):
                if 0 <= nb < len(alphas):
                    _eval_index(nb)
        else:
            for idx in range(len(alphas)):
                _eval_index(idx)
    else:
        for idx in range(len(alphas)):
            _eval_index(idx)

    ordered = sorted(losses_by_i)
    best_i = _pick_min_loss(ordered, losses_by_i)
    if best_i is not None:
        return cands_by_i[best_i], alphas[best_i]
    return ones, 0.0


def save_awq_cache(
    path: str | Path,
    stats: dict[str, AWQStats],
    meta: dict,
) -> None:
    """Persist `AWQStats` to one safetensors file with shared-input alias dedup.

    Mirrors `hessian.save_bundle`: stores each canonical owner's `act_scale`,
    `act_amax_ch`, and `x_sub` once and records shared-input aliases in
    `__metadata__["ditquant"]["aliases"]`. Does not mutate `stats` so callers
    can reuse the in-memory dict immediately.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ordered = sorted(stats)
    aliases: dict[str, str] = {}
    seen_ptrs: dict[tuple, str] = {}
    for layer in ordered:
        st = stats[layer]
        sig = (
            st.act_scale.data_ptr(),
            st.act_scale.storage_offset(),
            tuple(st.act_scale.shape),
            st.act_amax_ch.data_ptr(),
            st.act_amax_ch.storage_offset(),
            st.x_sub.data_ptr(),
            st.x_sub.storage_offset(),
            tuple(st.x_sub.shape),
        )
        owner = seen_ptrs.get(sig)
        if owner is not None:
            aliases[layer] = owner
        else:
            seen_ptrs[sig] = layer

    meta_out = {k: v for k, v in meta.items() if k not in ("aliases", "layers", "kind", "dtype")}
    meta_out["kind"] = "awq"
    meta_out["dtype"] = "awq"
    meta_out["layers"] = ordered
    if aliases:
        meta_out["aliases"] = aliases
    record = json.dumps(meta_out, separators=(",", ":"))

    unique_count = len(ordered) - len(aliases)
    expected = max(16, unique_count * 3)
    with StreamingSafetensorsWriter(out, expected_tensors=expected, async_write=False) as writer:
        for layer in ordered:
            if layer in aliases:
                continue
            st = stats[layer]
            writer.write_tensor(f"{layer}.act_scale", st.act_scale.float().contiguous())
            writer.write_tensor(f"{layer}.act_amax_ch", st.act_amax_ch.float().contiguous())
            writer.write_tensor(f"{layer}.x_sub", st.x_sub.to(torch.bfloat16).contiguous())
        writer.finalize(out, metadata={AWQ_MANIFEST_KEY: record})


def load_awq_cache(
    path: str | Path,
    needed_layers: set[str] | None = None,
) -> tuple[dict[str, AWQStats], dict]:
    """Load cached `AWQStats` (streaming cold read), preserving shared-input aliases."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"AWQ cache missing: {p}")
    with ColdSafetensorsReader(p, evict=True) as reader:
        raw = reader.meta.get(AWQ_MANIFEST_KEY)
        meta = json.loads(raw) if raw else {}
        if meta.get("kind") != "awq":
            raise ValueError(f"{p.name}: not an AWQ cache file (kind={meta.get('kind')!r})")

        stored = {k[: -len(".act_scale")] for k in reader.keys if k.endswith(".act_scale")}
        raw_aliases = meta.get("aliases") or {}
        aliases: dict[str, str] = {}
        if isinstance(raw_aliases, dict):
            for alias, owner in raw_aliases.items():
                if isinstance(alias, str) and isinstance(owner, str) and owner in stored:
                    aliases[alias] = owner

        all_layers = stored | set(aliases)
        want = (all_layers & needed_layers) if needed_layers is not None else all_layers

        owners_needed = sorted({aliases.get(layer, layer) for layer in want})
        owner_stats: dict[str, AWQStats] = {}
        for owner in owners_needed:
            owner_stats[owner] = AWQStats(
                act_scale=reader.get_tensor(f"{owner}.act_scale").float(),
                act_amax_ch=reader.get_tensor(f"{owner}.act_amax_ch").float(),
                x_sub=reader.get_tensor(f"{owner}.x_sub").to(torch.bfloat16),
            )

    stats: dict[str, AWQStats] = {}
    for layer in sorted(want):
        owner = aliases.get(layer, layer)
        if owner in owner_stats:
            stats[layer] = owner_stats[owner]
    return stats, meta


def merge_awq_stats(
    shards: list[tuple[dict[str, AWQStats], int]],
    *,
    max_rows: int = 2048,
) -> dict[str, AWQStats]:
    """Merge per-shard `AWQStats` dictionaries weighted by each shard's prompt count."""
    non_empty = [(st_map, max(1, int(w))) for st_map, w in shards if st_map]
    if not non_empty:
        return {}
    if len(non_empty) == 1:
        return dict(non_empty[0][0])

    all_layers = sorted({layer for st_map, _ in non_empty for layer in st_map})
    merged: dict[str, AWQStats] = {}
    cap = max(1, int(max_rows))
    for layer in all_layers:
        parts = [(st_map[layer], w) for st_map, w in non_empty if layer in st_map]
        if not parts:
            continue
        if len(parts) == 1:
            merged[layer] = parts[0][0]
            continue
        total_w = float(sum(w for _, w in parts))
        act_scale = sum(st.act_scale.float() * (w / total_w) for st, w in parts)
        act_amax = parts[0][0].act_amax_ch.float().clone()
        for st, _ in parts[1:]:
            torch.maximum(act_amax, st.act_amax_ch.float(), out=act_amax)
        subs = [st.x_sub.to(torch.bfloat16) for st, _ in parts if st.x_sub.numel() > 0]
        if subs:
            cat = torch.cat(subs, dim=0)
            if cat.shape[0] > cap:
                idx = torch.linspace(0, cat.shape[0] - 1, steps=cap).round().long()
                cat = cat.index_select(0, idx)
            x_sub = cat.contiguous()
        else:
            x_sub = parts[0][0].x_sub
        merged[layer] = AWQStats(
            act_scale=act_scale.contiguous(),
            act_amax_ch=act_amax.contiguous(),
            x_sub=x_sub,
        )
    return merged

