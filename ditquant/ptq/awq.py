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
AWQ_INT8_MAX = 127.0
AWQ_FP8_MAX = 448.0
AWQ_DEFAULT_MIN_REL_GAIN = 0.03  # require >=3% RTN W4A4 MSE drop to accept alpha > 0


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
    min_rel_gain: float = AWQ_DEFAULT_MIN_REL_GAIN,
) -> tuple[torch.Tensor, float]:
    """Find best BF16 `pre_quant_scale` (`[K]`) minimizing true W4A4 NVFP4 output MSE.

    Returns `(pqs_bf16, best_alpha)`. When `best_alpha == 0.0`, smoothing did
    not improve output MSE over baseline by at least `min_rel_gain` (default
    3%, pruning marginal RTN-only gains that can conflict with downstream LDLQ
    on fused QKV/MLP projections) so `pqs_bf16` is all-ones and callers omit
    `.pre_quant_scale` from the checkpoint.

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
        if best_i != 0 and float(min_rel_gain) > 0.0 and 0 in losses_by_i:
            l0, lb = torch.stack([losses_by_i[0], losses_by_i[best_i]]).tolist()
            if math.isfinite(l0) and l0 > 0.0 and (l0 - lb) / l0 < float(min_rel_gain):
                return ones, 0.0
        return cands_by_i[best_i], alphas[best_i]
    return ones, 0.0


def _encode_x_sub(x_sub: torch.Tensor, act_amax_ch: torch.Tensor, x_sub_dtype: str) -> torch.Tensor:
    """Pack `x_sub` to compact on-disk representation reusing existing `act_amax_ch` (0 extra scale bytes)."""
    mode = str(x_sub_dtype or "int8").lower()
    if mode == "bf16":
        return x_sub.to(torch.bfloat16).contiguous()
    if x_sub.numel() == 0:
        dt = torch.float8_e4m3fn if mode == "fp8" else torch.int8
        return torch.empty(x_sub.shape, dtype=dt)
    amax = act_amax_ch.float()
    valid = torch.isfinite(amax) & (amax > 0.0)
    safe_amax = torch.where(valid, amax, torch.ones_like(amax))
    if mode == "fp8":
        inv = torch.where(valid, AWQ_FP8_MAX / safe_amax, torch.zeros_like(amax))
        return (x_sub.float() * inv[None, :]).clamp(-AWQ_FP8_MAX, AWQ_FP8_MAX).to(torch.float8_e4m3fn).contiguous()
    if mode == "int8":
        inv = torch.where(valid, AWQ_INT8_MAX / safe_amax, torch.zeros_like(amax))
        return (x_sub.float() * inv[None, :]).round().clamp(-AWQ_INT8_MAX, AWQ_INT8_MAX).to(torch.int8).contiguous()
    raise ValueError(f"unsupported AWQ x_sub_dtype {x_sub_dtype!r} (expected 'int8', 'fp8', or 'bf16')")


def _decode_x_sub(raw_x: torch.Tensor, act_amax_ch: torch.Tensor) -> torch.Tensor:
    """Restore BF16 `x_sub` from `int8`, `float8_e4m3fn`, or legacy `bfloat16` cache tensors."""
    if raw_x.numel() == 0:
        return torch.empty(raw_x.shape, dtype=torch.bfloat16)
    if raw_x.dtype == torch.int8:
        scale = act_amax_ch.float() / AWQ_INT8_MAX
        return (raw_x.float() * scale[None, :]).to(torch.bfloat16).contiguous()
    if raw_x.dtype == torch.float8_e4m3fn:
        scale = act_amax_ch.float() / AWQ_FP8_MAX
        return (raw_x.float() * scale[None, :]).to(torch.bfloat16).contiguous()
    return raw_x.to(torch.bfloat16).contiguous()


def save_awq_cache(
    path: str | Path,
    stats: dict[str, AWQStats],
    meta: dict,
    *,
    x_sub_dtype: str = "int8",
) -> None:
    """Persist `AWQStats` to one safetensors file with shared-input alias dedup.

    Mirrors `hessian.save_bundle`: stores each canonical owner's `act_scale`,
    `act_amax_ch`, and channel-normalized `x_sub` (1-byte `int8` by default,
    reusing `act_amax_ch` with zero extra scale tensors) once and records
    shared-input aliases in `__metadata__["ditquant"]["aliases"]`. Does not
    mutate `stats` so callers can reuse the in-memory dict immediately.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mode = str(x_sub_dtype or "int8").lower()
    if mode not in ("int8", "fp8", "bf16"):
        raise ValueError(f"unsupported AWQ x_sub_dtype {x_sub_dtype!r}")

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
    meta_out["dtype"] = "awq" if mode == "bf16" else f"awq_{mode}"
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
            amax_f32 = st.act_amax_ch.float().contiguous()
            writer.write_tensor(f"{layer}.act_scale", st.act_scale.float().contiguous())
            writer.write_tensor(f"{layer}.act_amax_ch", amax_f32)
            writer.write_tensor(f"{layer}.x_sub", _encode_x_sub(st.x_sub, amax_f32, mode))
        writer.finalize(out, metadata={AWQ_MANIFEST_KEY: record})


class AWQBundle:
    """Cold-streaming reader for `*-awq.safetensors` holding at most one canonical owner in RAM.

    Pairs with `pipeline._group_by_canonical` so shared-input siblings (`q/k/v`,
    `gate/up`) reuse the cached owner's `AWQStats` back-to-back and drop `x_sub`
    immediately when moving to the next canonical unit. Supports `awq_int8`,
    `awq_fp8`, and legacy `bfloat16` caches seamlessly.
    """

    def __init__(self, path: str | Path, needed_layers: set[str] | None = None):
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"AWQ cache missing: {p}")
        self.path = p
        self._reader = ColdSafetensorsReader(p, evict=True)
        try:
            raw = self._reader.meta.get(AWQ_MANIFEST_KEY)
            meta = json.loads(raw) if raw else {}
            if meta.get("kind") != "awq":
                raise ValueError(f"{p.name}: not an AWQ cache file (kind={meta.get('kind')!r})")
            self.meta: dict = meta
            stored = {k[: -len(".act_scale")] for k in self._reader.keys if k.endswith(".act_scale")}
            raw_aliases = meta.get("aliases") or {}
            aliases: dict[str, str] = {}
            if isinstance(raw_aliases, dict):
                for alias, owner in raw_aliases.items():
                    if isinstance(alias, str) and isinstance(owner, str) and owner in stored:
                        aliases[alias] = owner
            all_layers = stored | set(aliases)
            self._layers: set[str] = (all_layers & needed_layers) if needed_layers is not None else all_layers
            self._aliases = aliases
            self._cached_owner: str | None = None
            self._cached_stats: AWQStats | None = None
            self._amax_cache: dict[str, float] = {}
        except BaseException:
            self._reader.close()
            raise

    def close(self) -> None:
        self._cached_owner = None
        self._cached_stats = None
        self._reader.close()

    def __enter__(self) -> AWQBundle:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __contains__(self, layer: object) -> bool:
        return isinstance(layer, str) and layer in self._layers

    def __len__(self) -> int:
        return len(self._layers)

    def __bool__(self) -> bool:
        return bool(self._layers)

    def keys(self) -> set[str]:
        return set(self._layers)

    def canonical(self, layer: str) -> str:
        """Canonical owner key for `pipeline._group_by_canonical`."""
        return self._aliases.get(layer, layer)

    def get_amax(self, layer: str) -> float | None:
        """Return max(|act_amax_ch|) for *layer* without reading `x_sub`."""
        if layer not in self._layers:
            return None
        owner = self._aliases.get(layer, layer)
        if owner in self._amax_cache:
            return self._amax_cache[owner]
        if self._cached_owner == owner and self._cached_stats is not None:
            amax_t = self._cached_stats.act_amax_ch
        else:
            amax_t = self._reader.get_tensor(f"{owner}.act_amax_ch").float()
        if amax_t.numel() == 0:
            return None
        val = float(amax_t.max().item())
        self._amax_cache[owner] = val
        return val

    def get(self, layer: str, default=None) -> AWQStats | None:
        """Stream one canonical owner's `AWQStats` on demand (1-owner LRU cache)."""
        if layer not in self._layers:
            return default
        owner = self._aliases.get(layer, layer)
        if self._cached_owner == owner and self._cached_stats is not None:
            return self._cached_stats
        # Drop previous owner's `x_sub` before allocating the next one.
        self._cached_owner = None
        self._cached_stats = None
        act_scale = self._reader.get_tensor(f"{owner}.act_scale").float()
        act_amax_ch = self._reader.get_tensor(f"{owner}.act_amax_ch").float()
        raw_x = self._reader.get_tensor(f"{owner}.x_sub")
        x_sub = _decode_x_sub(raw_x, act_amax_ch)
        del raw_x
        st = AWQStats(act_scale=act_scale, act_amax_ch=act_amax_ch, x_sub=x_sub)
        self._cached_owner = owner
        self._cached_stats = st
        if act_amax_ch.numel() > 0:
            self._amax_cache[owner] = float(act_amax_ch.max().item())
        return st

    def pop(self, layer: str, default=None) -> AWQStats | None:
        return self.get(layer, default)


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
            act_scale = reader.get_tensor(f"{owner}.act_scale").float()
            act_amax_ch = reader.get_tensor(f"{owner}.act_amax_ch").float()
            raw_x = reader.get_tensor(f"{owner}.x_sub")
            owner_stats[owner] = AWQStats(
                act_scale=act_scale,
                act_amax_ch=act_amax_ch,
                x_sub=_decode_x_sub(raw_x, act_amax_ch),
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
    max_rows: int = 512,
) -> dict[str, AWQStats]:
    """Merge per-shard `AWQStats` dictionaries weighted by each shard's prompt count."""
    non_empty = [(st_map, max(1, int(w))) for st_map, w in shards if st_map]
    if not non_empty:
        return {}
    if len(non_empty) == 1:
        return dict(non_empty[0][0])

    all_layers = sorted({layer for st_map, _ in non_empty for layer in st_map})
    merged: dict[str, AWQStats] = {}
    seen_parts: dict[tuple[tuple[int, int], ...], AWQStats] = {}
    cap = max(1, int(max_rows))
    for layer in all_layers:
        parts = [(st_map[layer], w) for st_map, w in non_empty if layer in st_map]
        if not parts:
            continue
        if len(parts) == 1:
            merged[layer] = parts[0][0]
            continue
        parts_sig = tuple((id(st), w) for st, w in parts)
        prev = seen_parts.get(parts_sig)
        if prev is not None:
            merged[layer] = prev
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
        out_st = AWQStats(
            act_scale=act_scale.contiguous(),
            act_amax_ch=act_amax.contiguous(),
            x_sub=x_sub,
        )
        seen_parts[parts_sig] = out_st
        merged[layer] = out_st
    return merged

