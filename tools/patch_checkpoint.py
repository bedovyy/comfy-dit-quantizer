#!/usr/bin/env python3
"""Zero-requantization checkpoint patcher & modifiability inspector.

Inspects a ComfyUI safetensors checkpoint to classify what can and cannot be
changed without re-quantizing (including AWQ-Lite `pre_quant_scale` locks and
ComfyUI `.comfy_quant` runtime flags), previews dry-run diffs, and streams
patched checkpoints directly from disk to disk with bounded RAM.

Usage:
  python main.py patch SRC --inspect [--replace-from DONOR] [--bundle CACHE] [--json]
  python main.py patch SRC [DST] [options...] [--dry-run]
  python main.py patch SRC DST --spec patch.yaml [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ditquant.timing import (  # noqa: E402
    estimate_patch_time,
    record_disk_io,
    record_downcast,
)
from tools.inspect_models import (  # noqa: E402
    SIDECAR_SUFFIXES,
    _decode_conf_bytes,
    _infer_format,
    _is_gguf_file,
    _logical_shape,
    _read_tensor_bytes,
    align_wrapper_prefixes,
    read_header,
)

# Formats whose ComfyUI layout actively consumes `input_scale` at runtime.
# Note: ComfyUI's QUANT_ALGOS lists `input_scale` on `mxfp8` too, but
# `TensorCoreMXFP8Layout.quantize` ignores `scale` (blockwise E8M0 derives scales
# dynamically), so `mxfp8` is intentionally excluded here.
INPUT_SCALE_DIVISORS: dict[str, float] = {
    "nvfp4": 448.0 * 6.0,       # F8_E4M3_MAX * F4_E2M1_MAX = 2688.0
    "float8_e4m3fn": 448.0,     # F8_E4M3_MAX
    "float8_e5m2": 57344.0,     # F8_E5M2_MAX
}

# ComfyUI `.comfy_quant` keys verified against comfy/ops.py & comfy/quant_ops.py.
COMFY_QUANT_RUNTIME_FLAGS: dict[str, dict[str, Any]] = {
    "full_precision_matrix_mult": {
        "type": "bool",
        "default": False,
        "formats": None,  # None => all quantized formats
        "description": "Keep quantized weights in VRAM but dequantize to BF16/FP16 for matmul (W4A16/W8A16).",
    },
    "linear_dtype": {
        "type": "enum",
        "choices": ["int4", "int8"],
        "default": "int4",
        "formats": ("convrot_w4a4",),
        "description": "Runtime activation GEMM dtype on convrot_w4a4 weights: int4 (W4A4) or int8 (W4A8).",
    },
}

LOCKED_COMFY_QUANT_KEYS: dict[str, str] = {
    "format": "Weight storage format and bit-packing are baked into the weight tensor; requires re-quantization.",
    "convrot": "Weights were Hadamard-rotated at quantization time; requires re-quantization.",
    "convrot_groupsize": "Weights were Hadamard-rotated with this group size; requires re-quantization.",
    "group_size": "Block scale shapes and packing depend on exact group_size; requires re-quantization.",
    "num_experts": "Structural MoE expert count matching 3D weight shape.",
}

LOCKED_SIDECARS: dict[str, str] = {
    "pre_quant_scale": "AWQ-Lite smoothing baked into weights (W / pre_quant_scale); modifying requires re-quantization.",
    "weight_scale": "Weight quantization scale baked with quantized codes; requires re-quantization.",
    "scale_weight": "Weight quantization scale baked with quantized codes; requires re-quantization.",
    "weight_scale_2": "NVFP4 tensor scale baked with block scales and codes; requires re-quantization.",
    "weight_s_rel": "Grouped INT8 relative block scale baked with codes; requires re-quantization.",
    "weight_s_channel": "Grouped INT8 per-channel scale baked with codes; requires re-quantization.",
    "weight_codebook": "LUT codebook baked with quantized indices; requires re-quantization.",
    "weight_zeros": "Asymmetric zero-points baked with quantized codes; requires re-quantization.",
    "weight_correction": "Correction tensor baked with quantized weights; requires re-quantization.",
}

_PROTECTED_FP32_SUFFIXES = frozenset(SIDECAR_SUFFIXES) | {"comfy_quant"}
_COPY_CHUNK = 16 << 20  # 16 MiB streaming copy chunk
_PAGE_SIZE = 4096
_HAS_FADVISE = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")


def _fadvise_dontneed(fd: int, offset: int, length: int) -> None:
    if not _HAS_FADVISE or fd < 0:
        return
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Pattern matching (same substring + `/regex/` syntax as ditquant.config)
# ---------------------------------------------------------------------------
def _split_pattern(pattern: str) -> tuple[bool, str]:
    if len(pattern) >= 3 and pattern.startswith("/") and pattern.endswith("/"):
        return True, pattern[1:-1]
    return False, pattern


def _compile_patterns(raw: Any) -> list[tuple[bool, Any]]:
    if raw is None or raw == "":
        return []
    items = [raw] if isinstance(raw, str) else list(raw)
    out: list[tuple[bool, Any]] = []
    for item in items:
        pat = str(item)
        if not pat:
            continue
        is_re, body = _split_pattern(pat)
        if is_re:
            try:
                out.append((True, re.compile(body)))
            except re.error as exc:
                raise ValueError(f"invalid regex {pat!r}: {exc}") from exc
        else:
            out.append((False, body))
    return out


def _matches(name: str, compiled: list[tuple[bool, Any]]) -> bool:
    if not compiled:
        return True
    for is_re, needle in compiled:
        if is_re:
            if needle.search(name):
                return True
        elif needle in name:
            return True
    return False


# ---------------------------------------------------------------------------
# Zero-torch scalar / 1D float helpers
# ---------------------------------------------------------------------------
def _decode_scalar_float(raw: bytes, dtype: str) -> float | None:
    if dtype == "F32" and len(raw) >= 4:
        return float(struct.unpack_from("<f", raw, 0)[0])
    if dtype == "F64" and len(raw) >= 8:
        return float(struct.unpack_from("<d", raw, 0)[0])
    if dtype == "F16" and len(raw) >= 2:
        return float(struct.unpack_from("<e", raw, 0)[0])
    if dtype == "BF16" and len(raw) >= 2:
        (u16,) = struct.unpack_from("<H", raw, 0)
        return float(struct.unpack("<f", struct.pack("<I", u16 << 16))[0])
    return None


def _decode_1d_floats(raw: bytes, dtype: str) -> list[float]:
    if dtype == "F32":
        n = len(raw) // 4
        return list(struct.unpack(f"<{n}f", raw[: n * 4]))
    if dtype == "F16":
        n = len(raw) // 2
        return list(struct.unpack(f"<{n}e", raw[: n * 2]))
    if dtype == "BF16":
        n = len(raw) // 2
        u16s = struct.unpack(f"<{n}H", raw[: n * 2])
        packed = struct.pack(f"<{n}I", *(u << 16 for u in u16s))
        return list(struct.unpack(f"<{n}f", packed))
    if dtype == "F64":
        n = len(raw) // 8
        return list(struct.unpack(f"<{n}d", raw[: n * 8]))
    raise ValueError(f"unsupported float tensor dtype {dtype!r}")


def _convert_f32_bytes(raw: bytes, target: str) -> bytes:
    """Convert contiguous little-endian F32 bytes to BF16 or F16 bytes."""
    if target not in ("bf16", "fp16"):
        raise ValueError(f"downcast_fp32 dtype must be 'bf16' or 'fp16', got {target!r}")
    if not raw:
        return b""
    try:
        import torch

        t = torch.frombuffer(bytearray(raw), dtype=torch.float32)
        out_dt = torch.bfloat16 if target == "bf16" else torch.float16
        return bytes(t.to(out_dt).contiguous().view(torch.uint8).numpy().tobytes())
    except Exception:
        pass
    # Stdlib fallback (round-to-nearest-even for BF16, IEEE-754 F16 via struct).
    n = len(raw) // 4
    if target == "fp16":
        vals = struct.unpack(f"<{n}f", raw[: n * 4])
        clamped = [max(-65504.0, min(65504.0, v)) if math.isfinite(v) else v for v in vals]
        return struct.pack(f"<{n}e", *clamped)
    u32s = struct.unpack(f"<{n}I", raw[: n * 4])
    out_u16: list[int] = []
    for u in u32s:
        if (u & 0x7FFFFFFF) > 0x7F800000:  # NaN
            out_u16.append(((u >> 16) | 0x0040) & 0xFFFF)
        else:
            lsb = (u >> 16) & 1
            rounded = (u + 0x7FFF + lsb) & 0xFFFFFFFF
            out_u16.append((rounded >> 16) & 0xFFFF)
    return struct.pack(f"<{n}H", *out_u16)


def _encode_comfy_quant_bytes(conf: dict[str, Any]) -> bytes:
    return json.dumps(conf, separators=(",", ":")).encode("utf-8")


def _read_dq_input_scale_mult(conf: dict[str, Any] | None) -> float | None:
    """Read optional `comfy_quant.ditquant.input_scale` multiplier (float > 0)."""
    if not isinstance(conf, dict):
        return None
    dq = conf.get("ditquant")
    val = dq.get("input_scale") if isinstance(dq, dict) else None
    if val is None:
        val = conf.get("ditquant.input_scale")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) > 0:
        return round(float(val), 6)
    return None


def _with_dq_input_scale_mult(conf: dict[str, Any], mult: float | None) -> dict[str, Any]:
    """Return a copy of *conf* with `ditquant.input_scale` updated or removed cleanly."""
    new_conf = dict(conf)
    new_conf.pop("ditquant.input_scale", None)
    dq = dict(new_conf["ditquant"]) if isinstance(new_conf.get("ditquant"), dict) else {}
    if mult is None:
        dq.pop("input_scale", None)
    else:
        dq["input_scale"] = round(float(mult), 6)
    if dq:
        new_conf["ditquant"] = dq
    else:
        new_conf.pop("ditquant", None)
    return new_conf


# ---------------------------------------------------------------------------
# Checkpoint & calibration-cache header loaders (zero-torch)
# ---------------------------------------------------------------------------
@dataclass
class _CheckpointHeader:
    path: Path
    data_start: int
    metadata: dict[str, str]
    tensors: dict[str, dict[str, Any]]
    meta_layers: dict[str, dict[str, Any]]
    has_meta_container: bool
    has_cq_tensors: bool
    layers: dict[str, dict[str, Any]]
    layer_tensor_keys: dict[str, list[str]]
    bare_tensors: list[str]


def _load_checkpoint_header(path: str | Path) -> _CheckpointHeader:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"checkpoint not found: {p}")
    if p.suffix.lower() == ".gguf" or _is_gguf_file(p):
        raise ValueError(f"{p.name}: GGUF checkpoints cannot be patched; patch supports safetensors checkpoints")

    header, data_start = read_header(p)
    raw_meta = header.get("__metadata__")
    metadata: dict[str, str] = (
        {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, dict) else {}
    )

    meta_layers: dict[str, dict[str, Any]] = {}
    has_meta_container = False
    raw_qm = metadata.get("_quantization_metadata")
    if isinstance(raw_qm, str):
        try:
            qm = json.loads(raw_qm)
        except ValueError:
            qm = None
        if isinstance(qm, dict) and isinstance(qm.get("layers"), dict):
            has_meta_container = True
            meta_layers = {
                str(k): dict(v) for k, v in qm["layers"].items() if isinstance(v, dict)
            }

    tensors = {k: v for k, v in header.items() if k != "__metadata__" and isinstance(v, dict)}
    weights: dict[str, str] = {}
    cq_keys: dict[str, str] = {}
    sidecars: dict[str, dict[str, str]] = {}
    biases: dict[str, str] = {}
    owned_keys: set[str] = set()

    for key in tensors:
        if key.endswith(".weight"):
            layer = key[: -len(".weight")]
            weights[layer] = key
            owned_keys.add(key)

    for key in tensors:
        if key in owned_keys:
            continue
        if key.endswith(".comfy_quant"):
            layer = key[: -len(".comfy_quant")]
            if layer in weights:
                cq_keys[layer] = key
                owned_keys.add(key)
                continue
        if key.endswith(".bias"):
            layer = key[: -len(".bias")]
            if layer in weights:
                biases[layer] = key
                owned_keys.add(key)
                continue
        for suf in SIDECAR_SUFFIXES:
            dot_suf = "." + suf
            if key.endswith(dot_suf):
                layer = key[: -len(dot_suf)]
                if layer in weights:
                    sidecars.setdefault(layer, {})[suf] = key
                    owned_keys.add(key)
                break

    layers: dict[str, dict[str, Any]] = {}
    layer_tensor_keys: dict[str, list[str]] = {}
    with p.open("rb") as fh:
        for layer in sorted(weights):
            wkey = weights[layer]
            winfo = tensors[wkey]
            dtype = str(winfo.get("dtype") or "")
            raw_shape = [int(d) for d in (winfo.get("shape") or ())]
            sc_map = sidecars.get(layer, {})

            cq_key = cq_keys.get(layer)
            conf: dict[str, Any] | None = None
            container = "plain"
            if cq_key is not None:
                raw_cq, _ = _read_tensor_bytes(p, data_start, tensors[cq_key], 64 * 1024, fh=fh)
                conf = _decode_conf_bytes(raw_cq)
                if conf is not None:
                    container = "comfy_quant"
            if conf is None and layer in meta_layers:
                conf = dict(meta_layers[layer])
                container = "metadata"

            fmt = str(conf.get("format") or "").strip() if conf is not None else ""
            if not fmt:
                fmt = _infer_format(dtype, set(sc_map)) if conf is None else "unknown"

            in_key_suf = "input_scale" if "input_scale" in sc_map else ("scale_input" if "scale_input" in sc_map else None)
            in_val: float | None = None
            in_shape: list[int] | None = None
            if in_key_suf is not None:
                in_info = tensors[sc_map[in_key_suf]]
                in_shape = [int(d) for d in (in_info.get("shape") or ())]
                raw_in, _ = _read_tensor_bytes(p, data_start, in_info, 16, fh=fh)
                in_val = _decode_scalar_float(raw_in, str(in_info.get("dtype") or ""))

            has_pqs = "pre_quant_scale" in sc_map
            params_conf = conf.get("params") if isinstance(conf, dict) and isinstance(conf.get("params"), dict) else {}
            fp_mm = bool(conf.get("full_precision_matrix_mult", False)) if isinstance(conf, dict) else False
            lin_dt = None
            if fmt == "convrot_w4a4" and isinstance(conf, dict):
                lin_dt = str(conf.get("linear_dtype", params_conf.get("linear_dtype", "int4")))

            layers[layer] = {
                "name": layer,
                "weight_key": wkey,
                "bias_key": biases.get(layer),
                "cq_key": cq_key,
                "sidecar_keys": dict(sc_map),
                "format": fmt,
                "container": container,
                "dtype": dtype,
                "raw_shape": raw_shape,
                "logical_shape": _logical_shape(raw_shape, fmt, dtype, conf),
                "comfy_quant": dict(conf) if isinstance(conf, dict) else None,
                "has_input_scale": in_key_suf is not None,
                "input_scale_suffix": in_key_suf,
                "input_scale_value": in_val,
                "input_scale_mult": _read_dq_input_scale_mult(conf),
                "input_scale_shape": in_shape,
                "has_pre_quant_scale": has_pqs,
                "full_precision_matrix_mult": fp_mm,
                "linear_dtype": lin_dt,
                "sidecars": sorted(sc_map.keys()),
            }
            keys_for_layer = [wkey]
            if biases.get(layer):
                keys_for_layer.append(biases[layer])
            if cq_key:
                keys_for_layer.append(cq_key)
            keys_for_layer.extend(sorted(sc_map.values()))
            layer_tensor_keys[layer] = keys_for_layer

    bare_tensors = sorted(k for k in tensors if k not in owned_keys)
    return _CheckpointHeader(
        path=p,
        data_start=data_start,
        metadata=metadata,
        tensors=tensors,
        meta_layers=meta_layers,
        has_meta_container=has_meta_container,
        has_cq_tensors=bool(cq_keys),
        layers=layers,
        layer_tensor_keys=layer_tensor_keys,
        bare_tensors=bare_tensors,
    )


@dataclass
class _BundleInfo:
    path: Path
    kind: str  # "awq" | "hessian" | "unknown"
    data_start: int
    tensors: dict[str, dict[str, Any]]
    meta: dict[str, Any]
    input_amax: dict[str, float]
    awq_owners: dict[str, str]  # layer -> canonical owner with `.act_amax_ch`
    layers: set[str]


def _load_bundle_info(path: str | Path) -> _BundleInfo:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"calibration bundle not found: {p}")
    header, data_start = read_header(p)
    raw_meta = (header.get("__metadata__") or {}).get("ditquant") if isinstance(header.get("__metadata__"), dict) else None
    meta: dict[str, Any] = {}
    if isinstance(raw_meta, str):
        try:
            parsed = json.loads(raw_meta)
            if isinstance(parsed, dict):
                meta = parsed
        except ValueError:
            pass
    tensors = {k: v for k, v in header.items() if k != "__metadata__" and isinstance(v, dict)}

    stored_awq = {k[: -len(".act_amax_ch")] for k in tensors if k.endswith(".act_amax_ch")}
    is_awq = meta.get("kind") == "awq" or bool(stored_awq)
    if is_awq:
        awq_owners: dict[str, str] = {layer: layer for layer in stored_awq}
        raw_aliases = meta.get("aliases") or {}
        if isinstance(raw_aliases, dict):
            for alias, owner in raw_aliases.items():
                if isinstance(alias, str) and isinstance(owner, str) and owner in stored_awq:
                    awq_owners[alias] = owner
        return _BundleInfo(
            path=p,
            kind="awq",
            data_start=data_start,
            tensors=tensors,
            meta=meta,
            input_amax={},
            awq_owners=awq_owners,
            layers=set(awq_owners.keys()),
        )

    raw_amax = meta.get("input_amax")
    input_amax: dict[str, float] = {}
    if isinstance(raw_amax, dict):
        for k, v in raw_amax.items():
            try:
                fv = float(v)
                if math.isfinite(fv) and fv > 0.0:
                    input_amax[str(k)] = fv
            except (TypeError, ValueError):
                continue
    kind = "hessian" if (input_amax or meta.get("layout") == "triangle" or any(k.endswith(".H") for k in tensors)) else "unknown"
    return _BundleInfo(
        path=p,
        kind=kind,
        data_start=data_start,
        tensors=tensors,
        meta=meta,
        input_amax=input_amax,
        awq_owners={},
        layers=set(input_amax.keys()),
    )


def _align_layer_map(src_layers: set[str], other_layers: set[str]) -> tuple[dict[str, str], str, str]:
    """Return `(src_layer -> other_layer, src_prefix, other_prefix)` using wrapper-prefix alignment."""
    if not src_layers or not other_layers:
        return {}, "", ""
    p_src, p_other = align_wrapper_prefixes([src_layers, other_layers])
    other_by_norm: dict[str, str] = {}
    for k in other_layers:
        nk = k[len(p_other):] if (p_other and k.startswith(p_other)) else k
        other_by_norm.setdefault(nk, k)
    mapping: dict[str, str] = {}
    for s in src_layers:
        ns = s[len(p_src):] if (p_src and s.startswith(p_src)) else s
        if ns in other_by_norm:
            mapping[s] = other_by_norm[ns]
    return mapping, p_src, p_other


def _compute_bundle_amax(
    bundle: _BundleInfo,
    bundle_layer: str,
    *,
    has_pqs: bool = False,
    pqs_tensor: _TensorPlan | None = None,
    awq_cache_vec: dict[str, list[float]] | None = None,
) -> tuple[float | None, str | None]:
    """Compute effective activation amax for one layer from *bundle*.

    Returns `(amax, error_reason)`. Enforces the AWQ-Lite `pre_quant_scale`
    guard: a layer with `pre_quant_scale` cannot use a plain Hessian bundle's
    pre-smoothing `input_amax`, and must use an AWQ cache (`*-awq.safetensors`).
    """
    if bundle.kind == "awq":
        owner = bundle.awq_owners.get(bundle_layer)
        if owner is None:
            return None, f"layer {bundle_layer!r} not present in AWQ cache"
        tkey = f"{owner}.act_amax_ch"
        if awq_cache_vec is not None and owner in awq_cache_vec:
            amax_vec = awq_cache_vec[owner]
        else:
            tinfo = bundle.tensors[tkey]
            nbytes = int(tinfo["data_offsets"][1]) - int(tinfo["data_offsets"][0])
            raw, _ = _read_tensor_bytes(bundle.path, bundle.data_start, tinfo, nbytes)
            amax_vec = _decode_1d_floats(raw, str(tinfo["dtype"]))
            if awq_cache_vec is not None:
                awq_cache_vec[owner] = amax_vec
        if not amax_vec:
            return None, "empty act_amax_ch in AWQ cache"
        if has_pqs:
            if pqs_tensor is None or (pqs_tensor.src_path is None and pqs_tensor.raw_bytes is None):
                return None, "missing pre_quant_scale tensor payload"
            if pqs_tensor.raw_bytes is not None:
                raw_pqs = pqs_tensor.raw_bytes
            else:
                assert pqs_tensor.src_path is not None
                with pqs_tensor.src_path.open("rb") as fh:
                    fh.seek(pqs_tensor.data_offset)
                    raw_pqs = fh.read(pqs_tensor.nbytes)
            pqs_vec = _decode_1d_floats(raw_pqs, pqs_tensor.dtype)
            if len(pqs_vec) != len(amax_vec):
                return None, (
                    f"AWQ channel mismatch: pre_quant_scale has {len(pqs_vec)} channels, "
                    f"AWQ cache act_amax_ch has {len(amax_vec)}"
                )
            eff = max(abs(a * p) for a, p in zip(amax_vec, pqs_vec))
        else:
            eff = max(abs(a) for a in amax_vec)
        if not math.isfinite(eff) or eff <= 0.0:
            return None, "computed activation amax is zero or non-finite"
        return float(eff), None

    if bundle.kind == "hessian":
        if has_pqs:
            return None, (
                "AWQ-Lite layer has baked pre_quant_scale; plain Hessian bundle only stores "
                "pre-smoothing input_amax. Use an AWQ cache (*-awq.safetensors) instead."
            )
        if not bundle.input_amax:
            return None, "Hessian bundle has no input_amax metadata (re-calibrate or use an AWQ cache)"
        val = bundle.input_amax.get(bundle_layer)
        if val is None:
            return None, f"layer {bundle_layer!r} not present in Hessian bundle input_amax"
        return float(val), None

    return None, f"unrecognized calibration bundle format ({bundle.path.name})"


# ---------------------------------------------------------------------------
# Modifiability classification (shared by CLI --inspect and WebUI)
# ---------------------------------------------------------------------------
def _layer_capabilities(
    layer: dict[str, Any],
    *,
    donor_entry: dict[str, Any] | None = None,
    donor_loaded: bool = False,
    bundle: _BundleInfo | None = None,
    bundle_layer: str | None = None,
) -> dict[str, Any]:
    fmt = layer["format"]
    container = layer["container"]
    has_is = layer["has_input_scale"]
    has_pqs = layer["has_pre_quant_scale"]
    is_quantized = fmt not in ("keep", "plain", "tensor") and container in ("comfy_quant", "metadata")
    supports_is = fmt in INPUT_SCALE_DIVISORS

    # 1. input_scale operations
    if has_is:
        is_mult = {"ok": True, "reason": "Scales existing input_scale scalar in place (safe even with AWQ pre_quant_scale)."}
        is_drop = {"ok": True, "reason": "Removes static input_scale so ComfyUI uses dynamic activation quantization."}
    elif supports_is:
        is_mult = {"ok": False, "reason": "Layer has no input_scale tensor yet (use inject or set instead)."}
        is_drop = {"ok": False, "reason": "Layer has no input_scale tensor."}
    else:
        why = (
            "mxfp8 derives per-32 E8M0 scales dynamically (ComfyUI ignores input_scale)."
            if fmt == "mxfp8"
            else f"Format {fmt!r} does not use input_scale in ComfyUI."
        )
        is_mult = {"ok": False, "reason": why}
        is_drop = {"ok": False, "reason": why}

    if supports_is:
        is_set: dict[str, Any] = {
            "ok": True,
            "reason": f"Sets scalar input_scale directly (divisor={INPUT_SCALE_DIVISORS[fmt]:g}).",
        }
        if has_pqs:
            is_set["warning"] = "AWQ-Lite layer (has pre_quant_scale): explicit value applies in post-smoothing space."
    else:
        why = (
            "mxfp8 ignores input_scale at runtime (dynamic E8M0 block scaling)."
            if fmt == "mxfp8"
            else f"Format {fmt!r} does not use input_scale in ComfyUI."
        )
        is_set = {"ok": False, "reason": why}

    if not supports_is:
        is_inject: dict[str, Any] = {
            "ok": False,
            "source_needed": None,
            "reason": is_set["reason"],
        }
    elif has_pqs:
        if bundle is None:
            is_inject = {
                "ok": True,
                "source_needed": "awq_only",
                "reason": "Requires an AWQ cache (*-awq.safetensors); plain Hessian bundles are blocked because pre_quant_scale is baked in.",
            }
        elif bundle.kind == "awq":
            if bundle_layer is not None:
                is_inject = {
                    "ok": True,
                    "source_needed": "awq_only",
                    "reason": "Ready: AWQ cache can compute post-pre_quant_scale input_scale.",
                }
            else:
                is_inject = {
                    "ok": False,
                    "source_needed": "awq_only",
                    "reason": "Layer not found in selected AWQ cache.",
                }
        else:
            is_inject = {
                "ok": False,
                "source_needed": "awq_only",
                "reason": "Blocked on plain Hessian bundle: AWQ-Lite pre_quant_scale changes post-smoothing activation amax. Select an AWQ cache (*-awq.safetensors).",
            }
    else:
        if bundle is None:
            is_inject = {
                "ok": True,
                "source_needed": "hessian_or_awq",
                "reason": "Accepts either a Hessian bundle (with input_amax) or an AWQ cache.",
            }
        elif bundle.kind == "awq":
            if bundle_layer is not None:
                is_inject = {"ok": True, "source_needed": "hessian_or_awq", "reason": "Ready from selected AWQ cache."}
            else:
                is_inject = {"ok": False, "source_needed": "hessian_or_awq", "reason": "Layer not found in selected AWQ cache."}
        elif bundle.kind == "hessian":
            if not bundle.input_amax:
                is_inject = {
                    "ok": False,
                    "source_needed": "hessian_or_awq",
                    "reason": "Selected Hessian bundle does not contain input_amax metadata.",
                }
            elif bundle_layer is not None:
                is_inject = {"ok": True, "source_needed": "hessian_or_awq", "reason": "Ready from selected Hessian bundle."}
            else:
                is_inject = {"ok": False, "source_needed": "hessian_or_awq", "reason": "Layer not found in Hessian bundle input_amax."}
        else:
            is_inject = {"ok": False, "source_needed": "hessian_or_awq", "reason": "Selected file is not a valid Hessian or AWQ cache."}

    # 2. comfy_quant runtime flags
    cq_flags: dict[str, dict[str, Any]] = {}
    for flag_key, spec in COMFY_QUANT_RUNTIME_FLAGS.items():
        allowed_fmts = spec["formats"]
        if not is_quantized:
            cq_flags[flag_key] = {
                "ok": False,
                "current": None,
                "reason": "Unquantized layer has no comfy_quant runtime config.",
            }
        elif allowed_fmts is not None and fmt not in allowed_fmts:
            cq_flags[flag_key] = {
                "ok": False,
                "current": None,
                "reason": f"Only applies to {', '.join(allowed_fmts)} (layer is {fmt}).",
            }
        else:
            cur = layer["full_precision_matrix_mult"] if flag_key == "full_precision_matrix_mult" else layer["linear_dtype"]
            cq_flags[flag_key] = {
                "ok": True,
                "current": cur,
                "default": spec["default"],
                "type": spec["type"],
                **({"choices": spec["choices"]} if "choices" in spec else {}),
                "reason": spec["description"],
            }

    # 3. Locked items (explicitly surfaced so users see WHY re-quant is required)
    locked: list[dict[str, str]] = []
    if has_pqs:
        locked.append({"key": "pre_quant_scale", "kind": "sidecar", "reason": LOCKED_SIDECARS["pre_quant_scale"]})
    if isinstance(layer["comfy_quant"], dict):
        for k, reason in LOCKED_COMFY_QUANT_KEYS.items():
            if k in layer["comfy_quant"]:
                locked.append({"key": f"comfy_quant.{k}", "kind": "comfy_quant", "reason": reason})
    for sc in layer["sidecars"]:
        if sc in LOCKED_SIDECARS and sc != "pre_quant_scale":
            locked.append({"key": sc, "kind": "sidecar", "reason": LOCKED_SIDECARS[sc]})

    # 4. Replace from donor
    if not donor_loaded:
        rep = {"ok": False, "reason": "No donor checkpoint selected."}
    elif donor_entry is None:
        rep = {"ok": False, "reason": "Matching layer not found in donor checkpoint."}
    elif donor_entry["logical_shape"] != layer["logical_shape"]:
        rep = {
            "ok": False,
            "reason": (
                f"Logical shape mismatch: source {layer['logical_shape']} vs donor {donor_entry['logical_shape']}."
            ),
            "donor_format": donor_entry["format"],
        }
    else:
        rep = {
            "ok": True,
            "reason": f"Can replace with donor ({donor_entry['format']}, shape {donor_entry['logical_shape']}).",
            "donor_format": donor_entry["format"],
            "donor_layer": donor_entry["name"],
        }

    return {
        "input_scale_mult": is_mult,
        "input_scale_set": is_set,
        "input_scale_drop": is_drop,
        "input_scale_inject": is_inject,
        "comfy_quant_flags": cq_flags,
        "locked": locked,
        "replace_from_donor": rep,
        "drop": {"ok": True, "reason": "Removes layer weight, bias, and sidecar tensors from output checkpoint."},
    }


def inspect_patchable(
    src_path: str | Path,
    *,
    donor_path: str | Path | None = None,
    bundle_path: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect a safetensors checkpoint for zero-requantization modifiability (zero-torch)."""
    src = _load_checkpoint_header(src_path)
    donor = _load_checkpoint_header(donor_path) if donor_path else None
    bundle = _load_bundle_info(bundle_path) if bundle_path else None

    donor_map: dict[str, str] = {}
    donor_align: tuple[str, str] = ("", "")
    if donor is not None:
        donor_map, p_s, p_d = _align_layer_map(set(src.layers), set(donor.layers))
        donor_align = (p_s, p_d)

    bundle_map: dict[str, str] = {}
    if bundle is not None:
        bundle_map, _, _ = _align_layer_map(set(src.layers), bundle.layers)

    format_counts: Counter[str] = Counter()
    awq_count = 0
    is_count = 0
    is_capable_count = 0
    fp_mm_count = 0
    convrot_w4a4_count = 0
    quantized_count = 0

    layers_out: list[dict[str, Any]] = []
    for name in sorted(src.layers):
        L = src.layers[name]
        fmt = L["format"]
        format_counts[fmt] += 1
        if L["container"] in ("comfy_quant", "metadata") and fmt not in ("keep", "plain"):
            quantized_count += 1
        if L["has_pre_quant_scale"]:
            awq_count += 1
        if L["has_input_scale"]:
            is_count += 1
        if fmt in INPUT_SCALE_DIVISORS:
            is_capable_count += 1
        if L["full_precision_matrix_mult"]:
            fp_mm_count += 1
        if fmt == "convrot_w4a4":
            convrot_w4a4_count += 1

        d_name = donor_map.get(name)
        d_entry = donor.layers[d_name] if (donor is not None and d_name is not None) else None
        b_name = bundle_map.get(name)

        caps = _layer_capabilities(
            L,
            donor_entry=d_entry,
            donor_loaded=donor is not None,
            bundle=bundle,
            bundle_layer=b_name,
        )
        layers_out.append({
            "name": name,
            "format": fmt,
            "container": L["container"],
            "dtype": L["dtype"],
            "raw_shape": L["raw_shape"],
            "logical_shape": L["logical_shape"],
            "has_bias": L["bias_key"] is not None,
            "has_input_scale": L["has_input_scale"],
            "input_scale_value": L["input_scale_value"],
            "input_scale_mult": L["input_scale_mult"],
            "has_pre_quant_scale": L["has_pre_quant_scale"],
            "full_precision_matrix_mult": L["full_precision_matrix_mult"],
            "linear_dtype": L["linear_dtype"],
            "comfy_quant": L["comfy_quant"],
            "sidecars": L["sidecars"],
            "capabilities": caps,
        })

    fp32_plain_count = sum(
        1
        for k, info in src.tensors.items()
        if str(info.get("dtype") or "") == "F32"
        and (k.rsplit(".", 1)[-1] if "." in k else k) not in _PROTECTED_FP32_SUFFIXES
    )

    ditquant_meta = None
    if "ditquant" in src.metadata:
        try:
            parsed = json.loads(src.metadata["ditquant"])
            if isinstance(parsed, dict):
                ditquant_meta = parsed
        except ValueError:
            pass

    return {
        "ok": True,
        "path": str(src.path),
        "name": src.path.name,
        "size_bytes": int(src.path.stat().st_size),
        "container": (
            "metadata"
            if (src.has_meta_container and not src.has_cq_tensors)
            else ("comfy_quant" if src.has_cq_tensors else "plain")
        ),
        "ditquant_meta": ditquant_meta,
        "summary": {
            "total_tensors": len(src.tensors),
            "total_layers": len(src.layers),
            "bare_tensors": len(src.bare_tensors),
            "quantized_layers": quantized_count,
            "awq_layers": awq_count,
            "with_input_scale": is_count,
            "input_scale_capable": is_capable_count,
            "full_precision_mm_layers": fp_mm_count,
            "convrot_w4a4_layers": convrot_w4a4_count,
            "fp32_plain_tensors": fp32_plain_count,
            "format_counts": dict(format_counts.most_common()),
        },
        "donor": (
            {
                "path": str(donor.path),
                "name": donor.path.name,
                "total_layers": len(donor.layers),
                "matched_layers": len(donor_map),
                "aligned_prefixes": {"src": donor_align[0], "donor": donor_align[1]},
            }
            if donor is not None
            else None
        ),
        "bundle": (
            {
                "path": str(bundle.path),
                "name": bundle.path.name,
                "kind": bundle.kind,
                "layers": len(bundle.layers),
                "matched_layers": len(bundle_map),
                "has_input_amax": bool(bundle.input_amax) if bundle.kind == "hessian" else bool(bundle.awq_owners),
            }
            if bundle is not None
            else None
        ),
        "comfy_quant_schema": {
            "editable": COMFY_QUANT_RUNTIME_FLAGS,
            "locked": LOCKED_COMFY_QUANT_KEYS,
            "locked_sidecars": LOCKED_SIDECARS,
        },
        "layers": layers_out,
        "bare_tensors": src.bare_tensors,
    }


# ---------------------------------------------------------------------------
# Virtual patch state & dry-run planner (zero disk write, zero torch)
# ---------------------------------------------------------------------------
@dataclass
class _TensorPlan:
    source: str  # "src" | "donor" | "bytes" | "downcast_f32"
    src_key: str
    dtype: str
    shape: list[int]
    nbytes: int
    src_path: Path | None = None
    data_offset: int = 0
    raw_bytes: bytes | None = None
    downcast_target: str | None = None  # "bf16" | "fp16"


@dataclass
class _LayerWork:
    name: str
    format: str
    container: str
    dtype: str
    raw_shape: list[int]
    logical_shape: list[int]
    weight_key: str
    bias_key: str | None
    cq_key: str | None
    sidecar_keys: dict[str, str]
    comfy_quant: dict[str, Any] | None
    has_pre_quant_scale: bool
    input_scale_suffix: str | None
    input_scale_value: float | None
    input_scale_mult: float | None
    input_scale_shape: list[int] | None
    dropped: bool = False
    replaced: bool = False
    modified: bool = False
    changes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)


def _normalize_op(raw_op: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw_op, dict):
        raise ValueError(f"patch op must be an object, got {type(raw_op).__name__}")
    op = str(raw_op.get("op") or "").strip().lower()
    if op == "full_precision_mm":
        return {
            "op": "set_comfy_quant",
            "match": raw_op.get("match"),
            "key": "full_precision_matrix_mult",
            "value": _parse_bool(raw_op.get("value")),
        }
    if op == "linear_dtype":
        return {
            "op": "set_comfy_quant",
            "match": raw_op.get("match"),
            "key": "linear_dtype",
            "value": str(raw_op.get("value") or "").strip().lower(),
        }
    return dict(raw_op, op=op)


def _parse_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("true", "1", "yes", "on"):
        return True
    if s in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"expected boolean value, got {v!r}")


def _make_f32_scalar_plan(key: str, val: float, shape: list[int] | None) -> _TensorPlan:
    out_shape = list(shape) if shape in ([], [1]) else [1]
    return _TensorPlan(
        source="bytes",
        src_key=key,
        dtype="F32",
        shape=out_shape,
        nbytes=4,
        raw_bytes=struct.pack("<f", float(val)),
    )


def _make_cq_plan(key: str, conf: dict[str, Any]) -> _TensorPlan:
    raw = _encode_comfy_quant_bytes(conf)
    return _TensorPlan(
        source="bytes",
        src_key=key,
        dtype="U8",
        shape=[len(raw)],
        nbytes=len(raw),
        raw_bytes=raw,
    )


@dataclass
class _PlanContext:
    """Mutable virtual checkpoint state threaded through ordered patch operation handlers."""

    src: _CheckpointHeader
    prefer_metadata_container: bool
    default_donor: str | Path | None
    default_bundle: str | Path | None
    tensors: dict[str, _TensorPlan]
    meta_layers: dict[str, dict[str, Any]]
    work: dict[str, _LayerWork]
    before_snap: dict[str, dict[str, Any]]
    donor_cache: dict[Path, _CheckpointHeader] = field(default_factory=dict)
    bundle_cache: dict[Path, _BundleInfo] = field(default_factory=dict)
    awq_vec_cache: dict[Path, dict[str, list[float]]] = field(default_factory=dict)
    global_warnings: list[str] = field(default_factory=list)
    global_changes: list[str] = field(default_factory=list)
    dropped_bare: list[str] = field(default_factory=list)
    downcast_keys: list[str] = field(default_factory=list)
    prefix_renames: list[tuple[str, str]] = field(default_factory=list)

    def get_donor(self, path: str | Path | None) -> _CheckpointHeader | None:
        eff = path or self.default_donor
        if not eff:
            return None
        rp = Path(eff).resolve()
        if rp not in self.donor_cache:
            self.donor_cache[rp] = _load_checkpoint_header(rp)
        return self.donor_cache[rp]

    def get_bundle(self, path: str | Path | None) -> _BundleInfo | None:
        eff = path or self.default_bundle
        if not eff:
            return None
        rp = Path(eff).resolve()
        if rp not in self.bundle_cache:
            self.bundle_cache[rp] = _load_bundle_info(rp)
        return self.bundle_cache[rp]

    def sync_layer_conf(self, lw: _LayerWork, new_conf: dict[str, Any]) -> None:
        lw.comfy_quant = new_conf
        if lw.container == "metadata":
            self.meta_layers[lw.name] = dict(new_conf)
        else:
            cq_key = lw.cq_key or f"{lw.name}.comfy_quant"
            lw.cq_key = cq_key
            lw.container = "comfy_quant"
            self.tensors[cq_key] = _make_cq_plan(cq_key, new_conf)


def _unsupported_input_scale_reason(fmt: str) -> str:
    if fmt == "mxfp8":
        return "mxfp8 ignores input_scale at runtime (dynamic E8M0)"
    return f"format {fmt!r} does not use input_scale"


def _donor_tensor_plan(donor: _CheckpointHeader, src_key: str) -> _TensorPlan:
    info = donor.tensors[src_key]
    b0, b1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
    return _TensorPlan(
        source="donor",
        src_key=src_key,
        dtype=str(info["dtype"]),
        shape=[int(d) for d in (info.get("shape") or ())],
        nbytes=max(0, b1 - b0),
        src_path=donor.path,
        data_offset=donor.data_start + b0,
    )


def _op_input_scale_mult(ctx: _PlanContext, idx: int, op_obj: dict[str, Any], rep: dict[str, Any]) -> None:
    factor = float(op_obj.get("factor", 0.0))
    if not math.isfinite(factor) or factor <= 0.0:
        raise ValueError(f"op[{idx}] input_scale_mult: factor must be finite and > 0, got {op_obj.get('factor')!r}")
    pats = _compile_patterns(op_obj.get("match"))
    for name, lw in ctx.work.items():
        if lw.dropped or not _matches(name, pats):
            continue
        rep["matched"] += 1
        if not lw.input_scale_suffix or lw.input_scale_value is None:
            rep["skipped"] += 1
            continue
        old_v = lw.input_scale_value
        new_v = max(old_v * factor, 1e-12)
        key = lw.sidecar_keys[lw.input_scale_suffix]
        ctx.tensors[key] = _make_f32_scalar_plan(key, new_v, lw.input_scale_shape)
        lw.input_scale_value = new_v
        if lw.input_scale_mult is not None and lw.comfy_quant is not None:
            new_m = round(lw.input_scale_mult * factor, 6)
            lw.input_scale_mult = new_m
            ctx.sync_layer_conf(lw, _with_dq_input_scale_mult(lw.comfy_quant, new_m))
        lw.modified = True
        lw.changes.append(f"input_scale: {old_v:.6g} -> {new_v:.6g} (x{factor:g})")
        rep["applied"] += 1


def _op_input_scale_set(ctx: _PlanContext, idx: int, op_obj: dict[str, Any], rep: dict[str, Any]) -> None:
    val = float(op_obj.get("value", 0.0))
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"op[{idx}] input_scale_set: value must be finite and > 0, got {op_obj.get('value')!r}")
    pats = _compile_patterns(op_obj.get("match"))
    for name, lw in ctx.work.items():
        if lw.dropped or not _matches(name, pats):
            continue
        rep["matched"] += 1
        if lw.format not in INPUT_SCALE_DIVISORS:
            reason = _unsupported_input_scale_reason(lw.format)
            rep["blocked"].append({"layer": name, "reason": reason})
            lw.blocked.append(f"input_scale_set: {reason}")
            continue
        suf = lw.input_scale_suffix or "input_scale"
        key = lw.sidecar_keys.get(suf) or f"{name}.{suf}"
        old_v = lw.input_scale_value
        ctx.tensors[key] = _make_f32_scalar_plan(key, val, lw.input_scale_shape)
        lw.sidecar_keys[suf] = key
        lw.input_scale_suffix = suf
        lw.input_scale_value = val
        if lw.input_scale_mult is not None and lw.comfy_quant is not None:
            lw.input_scale_mult = None
            ctx.sync_layer_conf(lw, _with_dq_input_scale_mult(lw.comfy_quant, None))
        lw.modified = True
        old_s = f"{old_v:.6g}" if old_v is not None else "dynamic"
        lw.changes.append(f"input_scale: {old_s} -> {val:.6g}")
        if lw.has_pre_quant_scale:
            msg = "AWQ-Lite layer (has pre_quant_scale): explicit input_scale applies in post-smoothing space"
            lw.warnings.append(msg)
            if msg not in rep["warnings"]:
                rep["warnings"].append(msg)
        rep["applied"] += 1


def _op_input_scale_drop(ctx: _PlanContext, idx: int, op_obj: dict[str, Any], rep: dict[str, Any]) -> None:
    pats = _compile_patterns(op_obj.get("match"))
    for name, lw in ctx.work.items():
        if lw.dropped or not _matches(name, pats):
            continue
        rep["matched"] += 1
        removed_any = False
        for suf in ("input_scale", "scale_input"):
            key = lw.sidecar_keys.pop(suf, None)
            if key is not None:
                ctx.tensors.pop(key, None)
                removed_any = True
        if not removed_any:
            rep["skipped"] += 1
            continue
        old_v = lw.input_scale_value
        lw.input_scale_suffix = None
        lw.input_scale_value = None
        lw.input_scale_shape = None
        if lw.input_scale_mult is not None and lw.comfy_quant is not None:
            lw.input_scale_mult = None
            ctx.sync_layer_conf(lw, _with_dq_input_scale_mult(lw.comfy_quant, None))
        lw.modified = True
        old_s = f"{old_v:.6g}" if old_v is not None else "static"
        lw.changes.append(f"input_scale: {old_s} -> dynamic (dropped)")
        rep["applied"] += 1


def _op_input_scale_inject(ctx: _PlanContext, idx: int, op_obj: dict[str, Any], rep: dict[str, Any]) -> None:
    mult = float(op_obj.get("mult", 1.0))
    if not math.isfinite(mult) or mult <= 0.0:
        raise ValueError(f"op[{idx}] input_scale_inject: mult must be finite and > 0, got {op_obj.get('mult')!r}")
    bundle = ctx.get_bundle(op_obj.get("bundle"))
    if bundle is None:
        raise ValueError(f"op[{idx}] input_scale_inject requires --bundle / bundle_path")
    bmap, _, _ = _align_layer_map({n for n, lw in ctx.work.items() if not lw.dropped}, bundle.layers)
    vec_cache = ctx.awq_vec_cache.setdefault(bundle.path, {})
    pats = _compile_patterns(op_obj.get("match"))
    for name, lw in ctx.work.items():
        if lw.dropped or not _matches(name, pats):
            continue
        rep["matched"] += 1
        div = INPUT_SCALE_DIVISORS.get(lw.format)
        if div is None:
            reason = _unsupported_input_scale_reason(lw.format)
            rep["blocked"].append({"layer": name, "reason": reason})
            lw.blocked.append(f"input_scale_inject: {reason}")
            continue
        blayer = bmap.get(name)
        if blayer is None:
            if lw.has_pre_quant_scale and bundle.kind == "hessian":
                reason = (
                    "AWQ-Lite layer has baked pre_quant_scale; plain Hessian bundle only stores "
                    "pre-smoothing input_amax. Use an AWQ cache (*-awq.safetensors) instead."
                )
            elif bundle.kind == "hessian" and not bundle.input_amax:
                reason = "Hessian bundle has no input_amax metadata"
            else:
                reason = f"layer not present in calibration cache ({bundle.path.name})"
            rep["blocked"].append({"layer": name, "reason": reason})
            lw.blocked.append(f"input_scale_inject: {reason}")
            continue
        pqs_key = lw.sidecar_keys.get("pre_quant_scale")
        pqs_plan = ctx.tensors.get(pqs_key) if pqs_key else None
        eff_amax, err = _compute_bundle_amax(
            bundle,
            blayer,
            has_pqs=lw.has_pre_quant_scale,
            pqs_tensor=pqs_plan,
            awq_cache_vec=vec_cache,
        )
        if err is not None or eff_amax is None:
            reason = err or "failed to compute activation amax"
            rep["blocked"].append({"layer": name, "reason": reason})
            lw.blocked.append(f"input_scale_inject: {reason}")
            continue
        new_v = max((eff_amax * mult) / div, 1e-12)
        suf = lw.input_scale_suffix or "input_scale"
        key = lw.sidecar_keys.get(suf) or f"{name}.{suf}"
        old_v = lw.input_scale_value
        ctx.tensors[key] = _make_f32_scalar_plan(key, new_v, lw.input_scale_shape)
        lw.sidecar_keys[suf] = key
        lw.input_scale_suffix = suf
        lw.input_scale_value = new_v
        if lw.comfy_quant is not None:
            lw.input_scale_mult = round(mult, 6)
            ctx.sync_layer_conf(lw, _with_dq_input_scale_mult(lw.comfy_quant, lw.input_scale_mult))
        lw.modified = True
        old_s = f"{old_v:.6g}" if old_v is not None else "dynamic"
        tag = "AWQ-smoothed" if (lw.has_pre_quant_scale and bundle.kind == "awq") else bundle.kind
        lw.changes.append(f"input_scale: {old_s} -> {new_v:.6g} ({tag} x{mult:g})")
        rep["applied"] += 1


def _op_set_comfy_quant(ctx: _PlanContext, idx: int, op_obj: dict[str, Any], rep: dict[str, Any]) -> None:
    cq_field = str(op_obj.get("key") or "").strip()
    if cq_field in LOCKED_COMFY_QUANT_KEYS:
        raise ValueError(f"op[{idx}] comfy_quant.{cq_field} is locked: {LOCKED_COMFY_QUANT_KEYS[cq_field]}")
    if cq_field not in COMFY_QUANT_RUNTIME_FLAGS:
        allowed = ", ".join(sorted(COMFY_QUANT_RUNTIME_FLAGS))
        raise ValueError(f"op[{idx}] unsupported comfy_quant key {cq_field!r} (editable: {allowed})")
    spec = COMFY_QUANT_RUNTIME_FLAGS[cq_field]
    raw_val = op_obj.get("value")
    if spec["type"] == "bool":
        val: Any = _parse_bool(raw_val)
    else:
        val = str(raw_val or "").strip().lower()
        if val not in spec["choices"]:
            raise ValueError(f"op[{idx}] {cq_field} must be one of {spec['choices']}, got {raw_val!r}")
    pats = _compile_patterns(op_obj.get("match"))
    for name, lw in ctx.work.items():
        if lw.dropped or not _matches(name, pats):
            continue
        rep["matched"] += 1
        if lw.comfy_quant is None or lw.format in ("keep", "plain"):
            reason = "unquantized layer has no comfy_quant config"
            rep["blocked"].append({"layer": name, "reason": reason})
            lw.blocked.append(f"{cq_field}: {reason}")
            continue
        allowed_fmts = spec["formats"]
        if allowed_fmts is not None and lw.format not in allowed_fmts:
            reason = f"{cq_field} only applies to {', '.join(allowed_fmts)} (layer is {lw.format})"
            rep["blocked"].append({"layer": name, "reason": reason})
            lw.blocked.append(f"{cq_field}: {reason}")
            continue

        new_conf = dict(lw.comfy_quant)
        params_sub = dict(new_conf["params"]) if isinstance(new_conf.get("params"), dict) else None
        if cq_field == "full_precision_matrix_mult":
            old_val: Any = bool(new_conf.get("full_precision_matrix_mult", False))
            if old_val == val:
                rep["skipped"] += 1
                continue
            if val:
                new_conf["full_precision_matrix_mult"] = True
            else:
                new_conf.pop("full_precision_matrix_mult", None)
        elif cq_field == "linear_dtype":
            old_val = str(new_conf.get("linear_dtype", (params_sub or {}).get("linear_dtype", "int4")))
            if old_val == val:
                rep["skipped"] += 1
                continue
            if params_sub is not None and "linear_dtype" in params_sub:
                params_sub.pop("linear_dtype", None)
                if params_sub:
                    new_conf["params"] = params_sub
                else:
                    new_conf.pop("params", None)
            if val == "int4":
                new_conf.pop("linear_dtype", None)
            else:
                new_conf["linear_dtype"] = val
        else:
            old_val = new_conf.get(cq_field)
            new_conf[cq_field] = val

        ctx.sync_layer_conf(lw, new_conf)
        lw.modified = True
        lw.changes.append(f"{cq_field}: {old_val} -> {val}")
        rep["applied"] += 1


def _op_replace(ctx: _PlanContext, idx: int, op_obj: dict[str, Any], rep: dict[str, Any]) -> None:
    donor = ctx.get_donor(op_obj.get("donor"))
    if donor is None:
        raise ValueError(f"op[{idx}] replace requires --replace-from / donor_path")
    dmap, _, _ = _align_layer_map({n for n, lw in ctx.work.items() if not lw.dropped}, set(donor.layers))
    pats = _compile_patterns(op_obj.get("match"))
    for name, lw in ctx.work.items():
        if lw.dropped or not _matches(name, pats):
            continue
        rep["matched"] += 1
        dname = dmap.get(name)
        if dname is None:
            reason = f"layer not found in donor ({donor.path.name})"
            rep["blocked"].append({"layer": name, "reason": reason})
            lw.blocked.append(f"replace: {reason}")
            continue
        dl = donor.layers[dname]
        if dl["logical_shape"] != lw.logical_shape:
            reason = f"logical shape mismatch: source {lw.logical_shape} vs donor {dl['logical_shape']}"
            rep["blocked"].append({"layer": name, "reason": reason})
            lw.blocked.append(f"replace: {reason}")
            continue

        # 1. Remove ALL stale target weight/sidecar/comfy_quant/metadata entries (preserve bias unless donor supplies one).
        ctx.tensors.pop(lw.weight_key, None)
        if lw.cq_key:
            ctx.tensors.pop(lw.cq_key, None)
        for skey in lw.sidecar_keys.values():
            ctx.tensors.pop(skey, None)
        ctx.meta_layers.pop(name, None)

        # 2. Copy donor weight tensor under target's key name.
        ctx.tensors[lw.weight_key] = _donor_tensor_plan(donor, dl["weight_key"])

        # 3. Copy donor bias if donor has one (keep target bias if donor has none).
        if dl["bias_key"] is not None:
            tb_key = lw.bias_key or f"{name}.bias"
            ctx.tensors[tb_key] = _donor_tensor_plan(donor, dl["bias_key"])
            lw.bias_key = tb_key

        # 4. Copy ALL donor sidecars under target's layer prefix.
        new_sc: dict[str, str] = {}
        for suf, d_skey in dl["sidecar_keys"].items():
            t_skey = f"{name}.{suf}"
            ctx.tensors[t_skey] = _donor_tensor_plan(donor, d_skey)
            new_sc[suf] = t_skey

        # 5. Copy donor comfy_quant / metadata marker respecting target container style.
        old_fmt = lw.format
        lw.format = dl["format"]
        lw.dtype = dl["dtype"]
        lw.raw_shape = list(dl["raw_shape"])
        lw.sidecar_keys = new_sc
        lw.has_pre_quant_scale = bool(dl["has_pre_quant_scale"])
        lw.input_scale_suffix = dl["input_scale_suffix"]
        lw.input_scale_value = dl["input_scale_value"]
        lw.input_scale_mult = dl["input_scale_mult"]
        lw.input_scale_shape = list(dl["input_scale_shape"]) if dl["input_scale_shape"] is not None else None
        lw.cq_key = None
        lw.comfy_quant = dict(dl["comfy_quant"]) if isinstance(dl["comfy_quant"], dict) else None
        if lw.comfy_quant is not None:
            if ctx.prefer_metadata_container:
                lw.container = "metadata"
                ctx.meta_layers[name] = dict(lw.comfy_quant)
            else:
                lw.container = "comfy_quant"
                cq_key = f"{name}.comfy_quant"
                lw.cq_key = cq_key
                ctx.tensors[cq_key] = _make_cq_plan(cq_key, lw.comfy_quant)
        else:
            lw.container = "plain"

        lw.replaced = True
        lw.modified = True
        lw.changes.append(f"replaced from {donor.path.name}: {old_fmt} -> {lw.format}")
        rep["applied"] += 1


def _op_drop(ctx: _PlanContext, idx: int, op_obj: dict[str, Any], rep: dict[str, Any]) -> None:
    pats = _compile_patterns(op_obj.get("match"))
    if not pats:
        raise ValueError(f"op[{idx}] drop requires a non-empty match pattern (refusing to drop entire model)")
    for name, lw in ctx.work.items():
        if lw.dropped:
            continue
        if _matches(name, pats) or _matches(lw.weight_key, pats):
            rep["matched"] += 1
            ctx.tensors.pop(lw.weight_key, None)
            if lw.bias_key:
                ctx.tensors.pop(lw.bias_key, None)
            if lw.cq_key:
                ctx.tensors.pop(lw.cq_key, None)
            for skey in lw.sidecar_keys.values():
                ctx.tensors.pop(skey, None)
            ctx.meta_layers.pop(name, None)
            lw.dropped = True
            lw.modified = True
            lw.changes.append("dropped layer")
            rep["applied"] += 1
    for bkey in list(ctx.src.bare_tensors):
        if bkey in ctx.tensors and _matches(bkey, pats):
            rep["matched"] += 1
            ctx.tensors.pop(bkey, None)
            ctx.dropped_bare.append(bkey)
            rep["applied"] += 1


def _op_downcast_fp32(ctx: _PlanContext, idx: int, op_obj: dict[str, Any], rep: dict[str, Any]) -> None:
    target_dt = str(op_obj.get("dtype") or "").strip().lower()
    if target_dt not in ("bf16", "fp16"):
        raise ValueError(f"op[{idx}] downcast_fp32 dtype must be 'bf16' or 'fp16', got {target_dt!r}")
    out_tag = "BF16" if target_dt == "bf16" else "F16"
    pats = _compile_patterns(op_obj.get("match"))
    for key, tp in list(ctx.tensors.items()):
        if tp.dtype != "F32":
            continue
        suf = key.rsplit(".", 1)[-1] if "." in key else key
        if suf in _PROTECTED_FP32_SUFFIXES or not _matches(key, pats):
            continue
        rep["matched"] += 1
        if tp.source == "bytes" and tp.raw_bytes is not None:
            conv = _convert_f32_bytes(tp.raw_bytes, target_dt)
            ctx.tensors[key] = _TensorPlan(
                source="bytes",
                src_key=key,
                dtype=out_tag,
                shape=list(tp.shape),
                nbytes=len(conv),
                raw_bytes=conv,
            )
        else:
            ctx.tensors[key] = _TensorPlan(
                source="downcast_f32",
                src_key=tp.src_key,
                dtype=out_tag,
                shape=list(tp.shape),
                nbytes=tp.nbytes // 2,
                src_path=tp.src_path,
                data_offset=tp.data_offset,
                downcast_target=target_dt,
            )
        ctx.downcast_keys.append(key)
        if key.endswith(".weight"):
            lname = key[: -len(".weight")]
            if lname in ctx.work and not ctx.work[lname].dropped:
                ctx.work[lname].dtype = out_tag
                ctx.work[lname].modified = True
                ctx.work[lname].changes.append(f"downcast: F32 -> {out_tag}")
        rep["applied"] += 1
    if rep["applied"]:
        ctx.global_changes.append(f"downcast_fp32 -> {target_dt}: {rep['applied']} tensor(s)")


def _op_rename_prefix(ctx: _PlanContext, idx: int, op_obj: dict[str, Any], rep: dict[str, Any]) -> None:
    old_p = str(op_obj.get("old") or "")
    new_p = str(op_obj.get("new") or "")
    if not old_p:
        raise ValueError(f"op[{idx}] rename_prefix requires non-empty 'old' prefix")
    if old_p == new_p:
        rep["skipped"] += 1
        return
    new_tensors: dict[str, _TensorPlan] = {}
    renamed_cnt = 0
    for k, tp in ctx.tensors.items():
        if k.startswith(old_p):
            nk = new_p + k[len(old_p):]
            if nk in new_tensors:
                raise ValueError(f"op[{idx}] rename_prefix collision on key {nk!r}")
            new_tensors[nk] = tp
            renamed_cnt += 1
        else:
            if k in new_tensors:
                raise ValueError(f"op[{idx}] rename_prefix collision on key {k!r}")
            new_tensors[k] = tp
    ctx.tensors = new_tensors
    if ctx.meta_layers:
        ctx.meta_layers = {
            (new_p + k[len(old_p):] if k.startswith(old_p) else k): v
            for k, v in ctx.meta_layers.items()
        }

    def _rn(s: str, _old: str = old_p, _new: str = new_p) -> str:
        return (_new + s[len(_old):]) if s.startswith(_old) else s

    new_work: dict[str, _LayerWork] = {}
    new_before: dict[str, dict[str, Any]] = {}
    for wname, lw in ctx.work.items():
        nwname = _rn(wname)
        lw.name = nwname
        lw.weight_key = _rn(lw.weight_key)
        if lw.bias_key:
            lw.bias_key = _rn(lw.bias_key)
        if lw.cq_key:
            lw.cq_key = _rn(lw.cq_key)
        lw.sidecar_keys = {suf: _rn(skey) for suf, skey in lw.sidecar_keys.items()}
        new_work[nwname] = lw
        new_before[nwname] = ctx.before_snap[wname]
    ctx.work = new_work
    ctx.before_snap = new_before
    ctx.prefix_renames.append((old_p, new_p))
    rep["matched"] = renamed_cnt
    rep["applied"] = renamed_cnt
    if renamed_cnt:
        ctx.global_changes.append(f"rename_prefix {old_p!r} -> {new_p!r}: {renamed_cnt} tensor(s)")


_PLAN_OP_HANDLERS: dict[str, Callable[[_PlanContext, int, dict[str, Any], dict[str, Any]], None]] = {
    "input_scale_mult": _op_input_scale_mult,
    "input_scale_set": _op_input_scale_set,
    "input_scale_drop": _op_input_scale_drop,
    "input_scale_inject": _op_input_scale_inject,
    "set_comfy_quant": _op_set_comfy_quant,
    "replace": _op_replace,
    "drop": _op_drop,
    "downcast_fp32": _op_downcast_fp32,
    "rename_prefix": _op_rename_prefix,
}


def _plan_internal(
    src_path: str | Path,
    ops: list[dict[str, Any]],
    *,
    donor_path: str | Path | None = None,
    bundle_path: str | Path | None = None,
    history_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, _TensorPlan], dict[str, str], _CheckpointHeader]:
    src = _load_checkpoint_header(src_path)

    # Build initial virtual tensor map & layer table.
    tensors: dict[str, _TensorPlan] = {}
    for k, info in src.tensors.items():
        b0, b1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        tensors[k] = _TensorPlan(
            source="src",
            src_key=k,
            dtype=str(info["dtype"]),
            shape=[int(d) for d in (info.get("shape") or ())],
            nbytes=max(0, b1 - b0),
            src_path=src.path,
            data_offset=src.data_start + b0,
        )
    work: dict[str, _LayerWork] = {}
    before_snap: dict[str, dict[str, Any]] = {}
    for name, L in src.layers.items():
        work[name] = _LayerWork(
            name=name,
            format=L["format"],
            container=L["container"],
            dtype=L["dtype"],
            raw_shape=list(L["raw_shape"]),
            logical_shape=list(L["logical_shape"]),
            weight_key=L["weight_key"],
            bias_key=L["bias_key"],
            cq_key=L["cq_key"],
            sidecar_keys=dict(L["sidecar_keys"]),
            comfy_quant=dict(L["comfy_quant"]) if isinstance(L["comfy_quant"], dict) else None,
            has_pre_quant_scale=bool(L["has_pre_quant_scale"]),
            input_scale_suffix=L["input_scale_suffix"],
            input_scale_value=L["input_scale_value"],
            input_scale_mult=L["input_scale_mult"],
            input_scale_shape=list(L["input_scale_shape"]) if L["input_scale_shape"] is not None else None,
        )
        before_snap[name] = {
            "format": L["format"],
            "input_scale": L["input_scale_value"],
            "input_scale_mult": L["input_scale_mult"],
            "has_input_scale": L["has_input_scale"],
            "has_pre_quant_scale": L["has_pre_quant_scale"],
            "full_precision_matrix_mult": L["full_precision_matrix_mult"],
            "linear_dtype": L["linear_dtype"],
        }

    ctx = _PlanContext(
        src=src,
        prefer_metadata_container=src.has_meta_container and not src.has_cq_tensors,
        default_donor=donor_path,
        default_bundle=bundle_path,
        tensors=tensors,
        meta_layers={k: dict(v) for k, v in src.meta_layers.items()},
        work=work,
        before_snap=before_snap,
    )

    op_reports: list[dict[str, Any]] = []
    for idx, raw_op in enumerate(ops):
        op_obj = _normalize_op(raw_op)
        kind = op_obj["op"]
        handler = _PLAN_OP_HANDLERS.get(kind)
        if handler is None:
            raise ValueError(f"op[{idx}] unknown patch op {kind!r}")
        rep: dict[str, Any] = {
            "index": idx,
            "op": kind,
            "matched": 0,
            "applied": 0,
            "skipped": 0,
            "blocked": [],
            "warnings": [],
        }
        handler(ctx, idx, op_obj, rep)
        op_reports.append(rep)

    # Assemble output metadata.
    out_meta = dict(src.metadata)
    if src.has_meta_container or ctx.meta_layers:
        if ctx.meta_layers:
            out_meta["_quantization_metadata"] = json.dumps(
                {"format_version": "1.0", "layers": ctx.meta_layers}, separators=(",", ":")
            )
        else:
            out_meta.pop("_quantization_metadata", None)

    # Build clean per-layer diff summary.
    layer_diffs: list[dict[str, Any]] = []
    counts = Counter()
    for name in sorted(ctx.work):
        lw = ctx.work[name]
        if lw.dropped:
            status = "dropped"
        elif lw.replaced:
            status = "replaced"
        elif lw.modified:
            status = "modified"
        elif lw.blocked:
            status = "blocked"
        else:
            status = "unchanged"
        counts[status] += 1
        if status != "unchanged" or lw.warnings or lw.blocked:
            after = None if lw.dropped else {
                "format": lw.format,
                "input_scale": lw.input_scale_value,
                "input_scale_mult": lw.input_scale_mult,
                "has_input_scale": lw.input_scale_suffix is not None,
                "has_pre_quant_scale": lw.has_pre_quant_scale,
                "full_precision_matrix_mult": bool((lw.comfy_quant or {}).get("full_precision_matrix_mult", False)),
                "linear_dtype": (
                    str((lw.comfy_quant or {}).get("linear_dtype", "int4"))
                    if lw.format == "convrot_w4a4"
                    else None
                ),
            }
            layer_diffs.append({
                "layer": name,
                "status": status,
                "before": ctx.before_snap[name],
                "after": after,
                "changes": lw.changes,
                "warnings": lw.warnings,
                "blocked": lw.blocked,
            })

    src_keys = set(src.tensors)
    dst_keys = set(ctx.tensors)
    added_tensors = len(dst_keys - src_keys)
    removed_tensors = len(src_keys - dst_keys)
    modified_tensors = sum(
        1 for k in (src_keys & dst_keys) if ctx.tensors[k].source != "src" or ctx.tensors[k].src_key != k
    )
    out_payload_bytes = sum(tp.nbytes for tp in ctx.tensors.values())
    donor_read_bytes = sum(tp.nbytes for tp in ctx.tensors.values() if tp.source == "donor")
    downcast_f32_bytes = sum(tp.nbytes * 2 for tp in ctx.tensors.values() if tp.source == "downcast_f32")
    awq_inject_layers = sum(r["applied"] for r in op_reports if r["op"] == "input_scale_inject")
    total_blocked = sum(len(r["blocked"]) for r in op_reports)
    has_changes = bool(
        counts["modified"]
        or counts["replaced"]
        or counts["dropped"]
        or ctx.dropped_bare
        or ctx.downcast_keys
        or ctx.prefix_renames
    )
    time_est = estimate_patch_time(
        est_output_bytes=out_payload_bytes,
        donor_read_bytes=donor_read_bytes,
        downcast_f32_bytes=downcast_f32_bytes,
        awq_inject_layers=awq_inject_layers,
        has_changes=has_changes,
        history_path=history_path,
    )

    # Record patch provenance inside __metadata__["ditquant"].
    patch_record = {
        "source": src.path.name,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ops": [
            {k: v for k, v in _normalize_op(o).items() if k not in ("donor", "bundle") or v}
            for o in ops
        ],
        "summary": {
            "modified_layers": counts["modified"],
            "replaced_layers": counts["replaced"],
            "dropped_layers": counts["dropped"],
            "downcast_tensors": len(ctx.downcast_keys),
        },
    }
    dq_meta: dict[str, Any] = {}
    if "ditquant" in out_meta:
        try:
            parsed = json.loads(out_meta["ditquant"])
            if isinstance(parsed, dict):
                dq_meta = parsed
        except ValueError:
            pass
    patches_hist = list(dq_meta.get("patches") or [])
    patches_hist.append(patch_record)
    dq_meta["patches"] = patches_hist
    out_meta["ditquant"] = json.dumps(dq_meta, separators=(",", ":"))

    plan = {
        "ok": True,
        "src": str(src.path),
        "ops": op_reports,
        "summary": {
            "total_layers": len(ctx.work),
            "modified_layers": counts["modified"],
            "replaced_layers": counts["replaced"],
            "dropped_layers": counts["dropped"],
            "blocked_layers": counts["blocked"],
            "blocked_ops": total_blocked,
            "unchanged_layers": counts["unchanged"],
            "dropped_bare_tensors": len(ctx.dropped_bare),
            "downcast_tensors": len(ctx.downcast_keys),
            "src_tensors": len(src.tensors),
            "dst_tensors": len(ctx.tensors),
            "added_tensors": added_tensors,
            "removed_tensors": removed_tensors,
            "modified_tensors": modified_tensors,
            "est_output_bytes": out_payload_bytes,
            "donor_read_bytes": donor_read_bytes,
            "downcast_f32_bytes": downcast_f32_bytes,
            "has_changes": has_changes,
        },
        "timing": time_est.as_dict(),
        "global_changes": ctx.global_changes,
        "global_warnings": ctx.global_warnings,
        "dropped_bare_tensors": ctx.dropped_bare,
        "layer_diffs": layer_diffs,
    }
    return plan, ctx.tensors, out_meta, src


def plan_patch(
    src_path: str | Path,
    ops: list[dict[str, Any]],
    *,
    donor_path: str | Path | None = None,
    bundle_path: str | Path | None = None,
    history_path: str | Path | None = None,
) -> dict[str, Any]:
    """Dry-run a list of patch operations without writing to disk (zero-torch)."""
    plan, _, _, _ = _plan_internal(
        src_path, ops, donor_path=donor_path, bundle_path=bundle_path, history_path=history_path
    )
    return plan


# ---------------------------------------------------------------------------
# Streaming atomic safetensors writer (single-pass, cold page eviction)
# ---------------------------------------------------------------------------
def apply_patch(
    src_path: str | Path,
    dst_path: str | Path,
    ops: list[dict[str, Any]],
    *,
    donor_path: str | Path | None = None,
    bundle_path: str | Path | None = None,
    force: bool = False,
    progress_cb: Callable[[int, int, str, float, float | None], None] | None = None,
) -> dict[str, Any]:
    """Execute *ops* and stream the patched safetensors checkpoint atomically to *dst_path*."""
    src_p = Path(src_path).resolve()
    dst_p = Path(dst_path).resolve()
    if src_p == dst_p and not force:
        raise ValueError("refusing to overwrite source checkpoint in place (pass --force to allow)")

    plan, tensors, out_meta, _src_hdr = _plan_internal(
        src_p, ops, donor_path=donor_path, bundle_path=bundle_path
    )

    # Order output tensors so reads from each source file are sequential by byte offset.
    def _sort_key(item: tuple[str, _TensorPlan]) -> tuple[int, str, int, str]:
        k, tp = item
        if tp.source == "bytes":
            return (2, "", 0, k)
        rank = 0 if tp.source == "src" else 1
        return (rank, str(tp.src_path or ""), tp.data_offset, k)

    ordered = sorted(tensors.items(), key=_sort_key)

    header: dict[str, Any] = {}
    if out_meta:
        header["__metadata__"] = {str(k): str(v) for k, v in out_meta.items()}
    offset = 0
    for key, tp in ordered:
        end = offset + tp.nbytes
        header[key] = {
            "dtype": tp.dtype,
            "shape": tp.shape,
            "data_offsets": [offset, end],
        }
        offset = end

    raw_hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(raw_hdr)) % 8
    padded_hdr = raw_hdr + b" " * pad

    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dst_p.with_name(f"{dst_p.name}.tmp.{os.getpid()}.{threading.get_ident()}")

    open_inputs: dict[Path, Any] = {}
    total_bytes = max(1, offset)
    written_bytes = 0
    t0 = time.monotonic()
    last_emit = 0.0
    n_tensors = len(ordered)
    downcast_s = 0.0
    downcast_bytes_done = 0

    def _get_in(p: Path):
        fh = open_inputs.get(p)
        if fh is None:
            fh = open(p, "rb", buffering=0)
            if _HAS_FADVISE and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
                try:
                    os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
                except OSError:
                    pass
            open_inputs[p] = fh
        return fh

    buf = bytearray(_COPY_CHUNK)
    mv = memoryview(buf)
    try:
        with open(tmp_p, "wb", buffering=0) as out_f:
            out_f.write(struct.pack("<Q", len(padded_hdr)))
            out_f.write(padded_hdr)

            for i, (key, tp) in enumerate(ordered, 1):
                if tp.source == "bytes":
                    data = tp.raw_bytes or b""
                    if data:
                        out_f.write(data)
                    written_bytes += len(data)
                elif tp.source == "downcast_f32":
                    assert tp.src_path is not None and tp.downcast_target is not None
                    in_f = _get_in(tp.src_path)
                    f32_nbytes = tp.nbytes * 2
                    in_f.seek(tp.data_offset)
                    raw_f32 = in_f.read(f32_nbytes)
                    if len(raw_f32) != f32_nbytes:
                        raise EOFError(f"unexpected EOF reading {tp.src_key} from {tp.src_path.name}")
                    _fadvise_dontneed(in_f.fileno(), tp.data_offset & ~(_PAGE_SIZE - 1), f32_nbytes)
                    t_dc = time.monotonic()
                    conv = _convert_f32_bytes(raw_f32, tp.downcast_target)
                    downcast_s += time.monotonic() - t_dc
                    downcast_bytes_done += f32_nbytes
                    if len(conv) != tp.nbytes:
                        raise RuntimeError(f"downcast byte size mismatch on {key}: {len(conv)} != {tp.nbytes}")
                    out_f.write(conv)
                    written_bytes += len(conv)
                else:
                    assert tp.src_path is not None
                    in_f = _get_in(tp.src_path)
                    in_f.seek(tp.data_offset)
                    rem = tp.nbytes
                    while rem > 0:
                        want = min(_COPY_CHUNK, rem)
                        n = in_f.readinto(mv[:want])
                        if not n:
                            raise EOFError(f"unexpected EOF reading {tp.src_key} from {tp.src_path.name}")
                        out_f.write(mv[:n])
                        rem -= n
                        written_bytes += n
                    ev_start = tp.data_offset & ~(_PAGE_SIZE - 1)
                    ev_end = (tp.data_offset + tp.nbytes) & ~(_PAGE_SIZE - 1)
                    if ev_end > ev_start:
                        _fadvise_dontneed(in_f.fileno(), ev_start, ev_end - ev_start)

                if progress_cb is not None:
                    now = time.monotonic()
                    if i == n_tensors or (now - last_emit) >= 0.15:
                        elapsed = max(0.0, now - t0)
                        rate = written_bytes / elapsed if elapsed > 0.05 else 0.0
                        eta = (total_bytes - written_bytes) / rate if rate > 0 else None
                        progress_cb(i, n_tensors, key, elapsed, eta)
                        last_emit = now

            out_f.flush()
            _fadvise_dontneed(out_f.fileno(), 0, 0)

        for fh in open_inputs.values():
            _fadvise_dontneed(fh.fileno(), 0, 0)
            fh.close()
        open_inputs.clear()
        os.replace(tmp_p, dst_p)
    except BaseException:
        for fh in open_inputs.values():
            try:
                fh.close()
            except Exception:
                pass
        open_inputs.clear()
        tmp_p.unlink(missing_ok=True)
        raise

    elapsed_total = time.monotonic() - t0
    plan["dst"] = str(dst_p)
    plan["output_bytes"] = int(dst_p.stat().st_size)
    plan["elapsed_s"] = round(elapsed_total, 3)
    try:
        copy_only_s = max(0.05, elapsed_total - downcast_s)
        record_disk_io(plan["output_bytes"], copy_only_s, kind="copy")
        if downcast_bytes_done > 0 and downcast_s > 0.02:
            record_downcast(downcast_bytes_done, downcast_s)
    except Exception:
        pass
    return plan


# ---------------------------------------------------------------------------
# Spec file & CLI flag parser
# ---------------------------------------------------------------------------
def load_patch_spec(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        import yaml

        data = yaml.safe_load(text)
    if isinstance(data, list):
        return {"ops": data}
    if not isinstance(data, dict):
        raise ValueError(f"{p.name}: patch spec must be a mapping or list of ops")
    return data


def _ops_from_args(args: argparse.Namespace) -> list[dict[str, Any]]:
    ops: list[dict[str, Any]] = []
    match = list(args.match or [])

    if args.spec:
        spec = load_patch_spec(args.spec)
        if spec.get("donor") and not args.replace_from:
            args.replace_from = spec["donor"]
        if spec.get("bundle") and not args.bundle:
            args.bundle = spec["bundle"]
        for item in spec.get("ops") or []:
            ops.append(item)

    if args.replace_from and not args.spec:
        ops.append({"op": "replace", "match": match, "donor": args.replace_from})
    elif args.replace_from and args.replace_layers:
        ops.append({"op": "replace", "match": match, "donor": args.replace_from})

    if args.drop:
        ops.append({"op": "drop", "match": match})
    if args.drop_input_scale:
        ops.append({"op": "input_scale_drop", "match": match})
    if args.inject_input_scale is not None:
        ops.append({
            "op": "input_scale_inject",
            "match": match,
            "mult": float(args.inject_input_scale),
            "bundle": args.bundle,
        })
    if args.input_scale_set is not None:
        ops.append({"op": "input_scale_set", "match": match, "value": float(args.input_scale_set)})
    if args.input_scale_mult is not None:
        ops.append({"op": "input_scale_mult", "match": match, "factor": float(args.input_scale_mult)})
    if args.full_precision_mm is not None:
        ops.append({
            "op": "set_comfy_quant",
            "match": match,
            "key": "full_precision_matrix_mult",
            "value": _parse_bool(args.full_precision_mm),
        })
    if args.linear_dtype is not None:
        ops.append({
            "op": "set_comfy_quant",
            "match": match,
            "key": "linear_dtype",
            "value": args.linear_dtype,
        })
    if args.downcast_fp32 is not None:
        ops.append({"op": "downcast_fp32", "dtype": args.downcast_fp32, "match": match})
    for pair in args.rename_prefix or []:
        if "=" not in pair:
            raise ValueError(f"--rename-prefix expects OLD=NEW, got {pair!r}")
        old_p, new_p = pair.split("=", 1)
        ops.append({"op": "rename_prefix", "old": old_p, "new": new_p})
    return ops


def _fmt_bytes(n: int) -> str:
    if n >= 1024**3:
        return f"{n / (1024**3):.2f} GiB"
    if n >= 1024**2:
        return f"{n / (1024**2):.1f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def _print_inspect(info: dict[str, Any], *, verbose: bool = False) -> None:
    s = info["summary"]
    fmts = ", ".join(f"{k}={v}" for k, v in s["format_counts"].items())
    print(f"checkpoint: {info['name']} ({_fmt_bytes(info['size_bytes'])}, container={info['container']})")
    print(
        f"layers: {s['total_layers']} total ({s['quantized_layers']} quantized: {fmts}) | "
        f"input_scale={s['with_input_scale']}/{s['input_scale_capable']} | "
        f"awq_locked={s['awq_layers']} | fp_mm={s['full_precision_mm_layers']} | "
        f"fp32_plain={s['fp32_plain_tensors']}"
    )
    if info.get("donor"):
        d = info["donor"]
        print(f"donor:  {d['name']} ({d['matched_layers']}/{s['total_layers']} layers aligned)")
    if info.get("bundle"):
        b = info["bundle"]
        print(f"bundle: {b['name']} (kind={b['kind']}, {b['matched_layers']}/{s['total_layers']} layers matched)")

    print("\neditable without re-quantization:")
    print(f"  - comfy_quant.full_precision_matrix_mult : {s['quantized_layers']} quantized layer(s) (safe even with AWQ)")
    print(f"  - comfy_quant.linear_dtype (int4|int8)   : {s['convrot_w4a4_layers']} convrot_w4a4 layer(s)")
    print(f"  - input_scale mult/drop                  : {s['with_input_scale']} layer(s) currently have input_scale")
    print(f"  - input_scale inject/set                 : {s['input_scale_capable']} layer(s) (nvfp4/fp8)")
    if s["awq_layers"]:
        print(
            f"  ! AWQ-Lite lock                          : {s['awq_layers']} layer(s) have pre_quant_scale "
            "(locked; input_scale inject requires an AWQ cache *-awq.safetensors, not a plain Hessian bundle)"
        )
    if verbose:
        print("\nlayers:")
        for L in info["layers"]:
            tags: list[str] = [L["format"]]
            if L["has_input_scale"]:
                v = L["input_scale_value"]
                tags.append(f"in_scale={v:.4g}" if v is not None else "in_scale")
            if L["has_pre_quant_scale"]:
                tags.append("AWQ-locked")
            if L["full_precision_matrix_mult"]:
                tags.append("fp_mm=true")
            if L["linear_dtype"] and L["linear_dtype"] != "int4":
                tags.append(f"linear_dtype={L['linear_dtype']}")
            print(f"  {L['name']}  [{', '.join(tags)}]")


def _print_plan(plan: dict[str, Any], *, applied: bool = False) -> None:
    s = plan["summary"]
    verb = "patched" if applied else "dry-run"
    print(
        f"{verb}: modified={s['modified_layers']} replaced={s['replaced_layers']} "
        f"dropped={s['dropped_layers']} blocked={s['blocked_ops']} unchanged={s['unchanged_layers']} "
        f"| tensors {s['src_tensors']} -> {s['dst_tensors']} "
        f"(+{s['added_tensors']} -{s['removed_tensors']} ~{s['modified_tensors']})"
    )
    for g in plan.get("global_changes") or []:
        print(f"  * {g}")
    for rep in plan.get("ops") or []:
        if rep["blocked"]:
            print(f"  ! op[{rep['index']}] {rep['op']}: {len(rep['blocked'])} blocked (first: {rep['blocked'][0]['layer']}: {rep['blocked'][0]['reason']})")
        for w in rep.get("warnings") or []:
            print(f"  note: op[{rep['index']}] {rep['op']}: {w}")
    if applied and plan.get("dst"):
        print(f"wrote {plan['dst']} ({_fmt_bytes(plan.get('output_bytes', 0))}) in {plan.get('elapsed_s', 0):.2f}s")
    elif not applied and isinstance(plan.get("timing"), dict):
        t = plan["timing"]
        tag = " [slow]" if t.get("slow") else ""
        print(f"time est: {t.get('display', '–')} ({t.get('confidence', 'rough')}: {t.get('source', '')}){tag}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="main.py patch",
        description="Inspect modifiability and apply zero-requantization patches to a safetensors checkpoint.",
    )
    ap.add_argument("src", help="source safetensors checkpoint")
    ap.add_argument("dst", nargs="?", default=None, help="destination safetensors checkpoint (omit for --inspect / --dry-run)")
    ap.add_argument("--inspect", action="store_true", help="inspect modifiability & AWQ/comfy_quant locks without writing")
    ap.add_argument("--dry-run", action="store_true", help="preview all changes and blocked layers without writing")
    ap.add_argument("--spec", default=None, help="YAML/JSON file listing ordered patch operations")
    ap.add_argument(
        "--match",
        action="append",
        default=[],
        help="layer filter (substring or /regex/, repeatable; default matches all layers)",
    )
    ap.add_argument("--input-scale-mult", type=float, default=None, help="multiply existing input_scale by FACTOR")
    ap.add_argument("--input-scale-set", type=float, default=None, help="set explicit F32 input_scale value")
    ap.add_argument("--drop-input-scale", action="store_true", help="remove input_scale (switch to dynamic activation quant)")
    ap.add_argument(
        "--inject-input-scale",
        type=float,
        nargs="?",
        const=1.0,
        default=None,
        metavar="MULT",
        help="inject input_scale from --bundle with optional multiplier (default 1.0)",
    )
    ap.add_argument("--bundle", default=None, help="calibration cache (Hessian bundle or *-awq.safetensors) for --inject-input-scale / --inspect")
    ap.add_argument(
        "--full-precision-mm",
        choices=("true", "false"),
        default=None,
        help="set comfy_quant.full_precision_matrix_mult (all quantized formats)",
    )
    ap.add_argument(
        "--linear-dtype",
        choices=("int4", "int8"),
        default=None,
        help="set comfy_quant.linear_dtype on convrot_w4a4 layers (int4=W4A4, int8=W4A8)",
    )
    ap.add_argument("--replace-from", default=None, help="donor safetensors checkpoint for layer replacement / --inspect")
    ap.add_argument("--replace-layers", action="store_true", help="when combined with --spec and --replace-from, also append a replace op")
    ap.add_argument("--drop", action="store_true", help="drop matched layers/tensors (requires --match)")
    ap.add_argument("--downcast-fp32", choices=("bf16", "fp16"), default=None, help="downcast unquantized FP32 tensors")
    ap.add_argument("--rename-prefix", action="append", default=[], metavar="OLD=NEW", help="rewrite tensor key prefix (repeatable)")
    ap.add_argument("--force", action="store_true", help="allow overwriting SRC in place")
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON output")
    ap.add_argument("--json-progress", action="store_true", help="emit PROGRESS JSON lines for WebUI streaming")
    ap.add_argument("-v", "--verbose", action="store_true", help="print per-layer breakdown")
    args = ap.parse_args(argv)

    want_progress = bool(args.json_progress or os.environ.get("DITQUANT_PROGRESS_JSON") == "1")

    try:
        if args.inspect:
            info = inspect_patchable(args.src, donor_path=args.replace_from, bundle_path=args.bundle)
            if args.json:
                print(json.dumps(info, indent=2))
            else:
                _print_inspect(info, verbose=args.verbose)
            return 0

        ops = _ops_from_args(args)
        if not ops:
            print("error: specify --inspect or at least one patch operation (--spec or flags)", file=sys.stderr)
            return 2

        if args.dry_run or not args.dst:
            if not args.dry_run and not args.dst:
                print("error: DST output path required unless --inspect or --dry-run is set", file=sys.stderr)
                return 2
            plan = plan_patch(args.src, ops, donor_path=args.replace_from, bundle_path=args.bundle)
            if args.json:
                print(json.dumps(plan, indent=2))
            else:
                _print_plan(plan, applied=False)
                if args.verbose:
                    for d in plan["layer_diffs"]:
                        notes = "; ".join(d["changes"] + [f"BLOCKED: {b}" for b in d["blocked"]])
                        print(f"  [{d['status']}] {d['layer']}: {notes}")
            return 0

        def _emit_progress(i: int, n: int, label: str, elapsed: float, eta: float | None) -> None:
            if not want_progress:
                return
            payload = {
                "phase": "patch",
                "i": i,
                "n": n,
                "label": label,
                "elapsed_s": round(elapsed, 2),
                "eta_s": round(eta, 2) if eta is not None else None,
            }
            print("PROGRESS " + json.dumps(payload, separators=(",", ":")), flush=True)

        res = apply_patch(
            args.src,
            args.dst,
            ops,
            donor_path=args.replace_from,
            bundle_path=args.bundle,
            force=args.force,
            progress_cb=_emit_progress if want_progress else None,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            _print_plan(res, applied=True)
        return 0
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
