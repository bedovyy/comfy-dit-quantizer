#!/usr/bin/env python3
"""Zero-torch checkpoint layer inspector & multi-model quantization comparer.

Reads only the safetensors JSON header and small sidecar tensors (comfy_quant
JSON markers and scale tensors up to a byte cap) -- never a weight matrix, and
never imports torch -- so a whole model, or several models side by side, can be
classified and diffed in milliseconds.

usage: python main.py inspect-models [--ref ORIG.safetensors] CKPT [CKPT...]
       [--diff-only] [--anomalies-only] [--filter PATTERN] [--all-tensors] [--json OUT.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ditquant import selection  # noqa: E402  (stdlib-only module: re)
from ditquant.safetensors_meta import (  # noqa: E402
    QUANT_SIDECAR_SUFFIXES,
    read_safetensors_header,
)

SCALE_READ_CAP = 2 * 1024 * 1024  # bytes read from any single sidecar tensor

#: Auxiliary tensors that describe a quantized layer (longest suffix first).
SIDECAR_SUFFIXES = tuple(
    sorted((s for s in QUANT_SIDECAR_SUFFIXES if s != "comfy_quant"), key=len, reverse=True)
)
#: Which sidecar is the weight grid scale (granularity is read from its shape).
_WEIGHT_SCALE_PRIORITY = ("weight_scale", "scale_weight", "weight_s_rel", "weight_s_channel")
#: Sidecars that represent multiplicative scales (zero entries indicate degenerate scales).
_SCALE_ANOMALY_SUFFIXES = frozenset({
    "weight_scale",
    "scale_weight",
    "weight_scale_2",
    "weight_s_rel",
    "weight_s_channel",
    "input_scale",
    "scale_input",
    "pre_quant_scale",
})
_QUANT_DTYPES = frozenset({"F8_E4M3", "F8_E5M2", "I8", "U8"})
_FP_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})
#: Formats whose logical weight shape and scale layout are known precisely.
_KNOWN_FORMATS = frozenset({
    "keep",
    "unknown",
    "fp8_legacy",
    "int8_legacy",
    "float8_e4m3fn",
    "float8_e5m2",
    "int8_tensorwise",
    "mxfp8",
    "nvfp4",
    "mxfp4",
    "convrot_w4a4",
    "asym_w4a8_int8",
    "w3a8_int8",
    "w5a8_int8",
    "w6a8_int8",
    "fitq",
})
#: FITQ 1.0 stream words per 16x16 tile (`streams.shape == [N/16, K/16 * W]`, dtype I32).
_FITQ_CODE_WORDS: dict[str, int] = {
    "t2": 16,
    "t2p5": 20,
    "t3": 24,
    "t3p5": 28,
    "t4": 32,
    "t5": 40,
    "t6": 48,
}

# GGML quantization type IDs from the GGUF v2/v3 spec (zero-dependency stdlib map).
_GGML_TYPES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
}
_GGML_BLOCK_SIZE: dict[str, int] = {
    "Q4_0": 32, "Q4_1": 32, "Q5_0": 32, "Q5_1": 32, "Q8_0": 32, "Q8_1": 32,
    "IQ4_NL": 32, "MXFP4": 32,
    "Q2_K": 256, "Q3_K": 256, "Q4_K": 256, "Q5_K": 256, "Q6_K": 256, "Q8_K": 256,
    "IQ2_XXS": 256, "IQ2_XS": 256, "IQ3_XXS": 256, "IQ1_S": 256, "IQ3_S": 256,
    "IQ2_S": 256, "IQ4_XS": 256, "IQ1_M": 256, "TQ1_0": 256, "TQ2_0": 256,
}
# GGUF scalar value type -> (struct format, byte width); 8=STRING, 9=ARRAY.
_GGUF_SCALAR: dict[int, tuple[str, int]] = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}
_GGUF_KEEP_META_KEYS = frozenset({
    "general.architecture", "general.name", "general.file_type", "general.quantization_version",
})
#: Group size a blockwise scale tensor implies when its shape cannot tell.
_FORMAT_GROUP_SIZE = {
    "nvfp4": 16,
    "mxfp8": 32,
    "w3a8_int8": 16,
    "asym_w4a8_int8": 16,
    "w5a8_int8": 16,
    "w6a8_int8": 16,
}
#: Bit width of packed integer weight tensors (row width in bytes -> logical K).
_PACKED_BITS = {
    "nvfp4": 4,
    "w3a8_int8": 3,
    "asym_w4a8_int8": 4,
    "w5a8_int8": 5,
    "w6a8_int8": 6,
    "convrot_w4a4": 4,
    "mxfp4": 4,
    "svdquant_w4a4": 4,
    "awq_w4a16": 4,
}


def _e4m3_lut() -> tuple[float, ...]:
    """float8_e4m3fn decode table (bias 7, NaN at exponent all-ones + mantissa all-ones)."""
    out = []
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0xF and mant == 0x7:
            out.append(math.nan)
        elif exp == 0:
            out.append(sign * (mant / 8.0) * 2.0 ** (-6))
        else:
            out.append(sign * (1.0 + mant / 8.0) * 2.0 ** (exp - 7))
    return tuple(out)


def _e5m2_lut() -> tuple[float, ...]:
    """float8_e5m2 decode table (bias 15, inf/NaN at exponent all-ones)."""
    out = []
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        exp = (code >> 2) & 0x1F
        mant = code & 0x3
        if exp == 0x1F:
            out.append(math.nan if mant else sign * math.inf)
        elif exp == 0:
            out.append(sign * (mant / 4.0) * 2.0 ** (-14))
        else:
            out.append(sign * (1.0 + mant / 4.0) * 2.0 ** (exp - 15))
    return tuple(out)


def _e8m0_lut() -> tuple[float, ...]:
    """float8_e8m0fnu decode table (MXFP8 block scales: 2^(b - 127), 0xFF = NaN)."""
    return tuple(math.nan if b == 0xFF else 2.0 ** (b - 127) for b in range(256))


_E4M3_LUT = _e4m3_lut()
_E5M2_LUT = _e5m2_lut()
_E8M0_LUT = _e8m0_lut()
_I8_LUT = tuple(float(b - 256 if b >= 128 else b) for b in range(256))
_U8_LUT = tuple(float(b) for b in range(256))


def _build_u8_table(lut: tuple[float, ...]):
    nan_codes = tuple(b for b, v in enumerate(lut) if math.isnan(v))
    inf_codes = tuple(b for b, v in enumerate(lut) if math.isinf(v))
    zero_codes = tuple(b for b, v in enumerate(lut) if math.isfinite(v) and v == 0.0)
    finite_sorted = tuple(sorted(((b, v) for b, v in enumerate(lut) if math.isfinite(v)), key=lambda kv: kv[1]))
    return lut, nan_codes, inf_codes, zero_codes, finite_sorted


_U8_TABLES = {
    "F8_E4M3": _build_u8_table(_E4M3_LUT),
    "F8_E5M2": _build_u8_table(_E5M2_LUT),
    "F8_E8M0": _build_u8_table(_E8M0_LUT),
    "I8": _build_u8_table(_I8_LUT),
    "U8": _build_u8_table(_U8_LUT),
}

_NP_CACHE: list = []


def _get_np():
    if not _NP_CACHE:
        try:
            import numpy as np
        except Exception:
            np = None
        _NP_CACHE.append(np)
    return _NP_CACHE[0]


# ---------------------------------------------------------------------------
# safetensors header + targeted sidecar reads (stdlib only)
# ---------------------------------------------------------------------------


def read_header(path: str | Path) -> tuple[dict, int]:
    """Parse the safetensors JSON header; returns (header, data_start_offset)."""
    return read_safetensors_header(path)


def _is_gguf_file(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def _gguf_read_exact(f, n: int, path: Path) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise ValueError(f"{path}: truncated GGUF header")
    return buf


def _gguf_read_str(f, path: Path) -> str:
    (slen,) = struct.unpack("<Q", _gguf_read_exact(f, 8, path))
    if slen > 64 * 1024 * 1024:
        raise ValueError(f"{path}: unreasonable GGUF string length {slen}")
    return _gguf_read_exact(f, slen, path).decode("utf-8", errors="replace")


def _gguf_skip_or_read_value(f, vtype: int, keep: bool, path: Path):
    if vtype == 8:  # STRING
        (slen,) = struct.unpack("<Q", _gguf_read_exact(f, 8, path))
        if slen > 64 * 1024 * 1024:
            raise ValueError(f"{path}: unreasonable GGUF string length {slen}")
        if keep:
            return _gguf_read_exact(f, slen, path).decode("utf-8", errors="replace")
        f.seek(slen, 1)
        return None
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", _gguf_read_exact(f, 12, path))
        if count > 10_000_000:
            raise ValueError(f"{path}: unreasonable GGUF array length {count}")
        if elem_type in _GGUF_SCALAR:
            fmt, width = _GGUF_SCALAR[elem_type]
            if keep and count <= 64:
                raw = _gguf_read_exact(f, width * count, path)
                return [struct.unpack_from(fmt, raw, i * width)[0] for i in range(count)]
            f.seek(width * count, 1)
            return None
        if elem_type == 8:
            if keep and count <= 64:
                return [_gguf_read_str(f, path) for _ in range(count)]
            for _ in range(count):
                (slen,) = struct.unpack("<Q", _gguf_read_exact(f, 8, path))
                f.seek(slen, 1)
            return None
        for _ in range(count):
            _gguf_skip_or_read_value(f, elem_type, False, path)
        return None
    if vtype in _GGUF_SCALAR:
        fmt, width = _GGUF_SCALAR[vtype]
        if keep:
            return struct.unpack(fmt, _gguf_read_exact(f, width, path))[0]
        f.seek(width, 1)
        return None
    raise ValueError(f"{path}: unknown GGUF value type {vtype}")


def read_gguf_header(path: str | Path) -> tuple[dict[str, dict], dict]:
    """Parse GGUF v2/v3 header with stdlib only; returns `(tensors, meta)`."""
    p = Path(path)
    with p.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{p}: not a GGUF file")
        (version,) = struct.unpack("<I", _gguf_read_exact(f, 4, p))
        if version not in (2, 3):
            raise ValueError(f"{p}: unsupported GGUF version {version} (expected 2 or 3)")
        tensor_count, kv_count = struct.unpack("<QQ", _gguf_read_exact(f, 16, p))
        meta: dict = {}
        orig_shapes: dict[str, list[int]] = {}
        for _ in range(kv_count):
            key = _gguf_read_str(f, p)
            (vtype,) = struct.unpack("<I", _gguf_read_exact(f, 4, p))
            is_orig = key.startswith("comfy.gguf.orig_shape.")
            keep = is_orig or key in _GGUF_KEEP_META_KEYS
            val = _gguf_skip_or_read_value(f, vtype, keep, p)
            if is_orig and isinstance(val, list):
                orig_shapes[key[len("comfy.gguf.orig_shape."):]] = [int(v) for v in val]
            elif keep and val is not None:
                meta[key] = val

        tensors: dict[str, dict] = {}
        for _ in range(tensor_count):
            name = _gguf_read_str(f, p)
            (n_dims,) = struct.unpack("<I", _gguf_read_exact(f, 4, p))
            if n_dims > 16:
                raise ValueError(f"{p}: invalid GGUF tensor rank {n_dims} on {name!r}")
            dims = struct.unpack(f"<{n_dims}Q", _gguf_read_exact(f, 8 * n_dims, p)) if n_dims else ()
            ggml_type_id, offset = struct.unpack("<IQ", _gguf_read_exact(f, 12, p))
            # GGUF stores dimensions in GGML order (innermost first); reverse for PyTorch order.
            shape = orig_shapes.get(name) or [int(d) for d in reversed(dims)]
            dtype = _GGML_TYPES.get(ggml_type_id, f"GGML_{ggml_type_id}")
            tensors[name] = {"dtype": dtype, "shape": shape, "offset": int(offset)}
    return tensors, meta


def _read_tensor_bytes(
    path: str | Path, data_start: int, info: dict, cap: int, *, fh=None
) -> tuple[bytes, int]:
    """Read at most *cap* bytes of one tensor; returns (bytes, total_tensor_bytes)."""
    begin, end = info.get("data_offsets") or (0, 0)
    nbytes = max(0, int(end) - int(begin))
    read_len = min(nbytes, cap)
    if fh is not None:
        fh.seek(data_start + int(begin))
        raw = fh.read(read_len)
        return raw, nbytes
    with Path(path).open("rb") as f:
        f.seek(data_start + int(begin))
        raw = f.read(read_len)
    return raw, nbytes


def _stats_from_u8(raw: bytes, dtype: str, numel: int, nbytes: int) -> dict:
    """Exact O(N) 256-bin histogram stats for 8-bit sidecar tensors (no sorting)."""
    lut, nan_codes, inf_codes, zero_codes, finite_sorted = _U8_TABLES[dtype]
    np = _get_np()
    if np is not None:
        counts = np.bincount(np.frombuffer(raw, dtype="uint8"), minlength=256).tolist()
    else:
        c = Counter(raw)
        counts = [c.get(i, 0) for i in range(256)]
    n = len(raw)
    nan = sum(counts[b] for b in nan_codes)
    inf = sum(counts[b] for b in inf_codes)
    zero = sum(counts[b] for b in zero_codes)
    m = n - nan - inf
    out: dict = {"numel": numel, "nan_count": nan, "inf_count": inf, "zero_count": zero}
    if m > 0:
        lo_val = None
        hi_val = None
        for b, v in finite_sorted:
            if counts[b]:
                lo_val = v
                break
        for b, v in reversed(finite_sorted):
            if counts[b]:
                hi_val = v
                break
        lo_idx = (m - 1) // 2
        hi_idx = m // 2
        acc = 0
        med_lo = med_hi = 0.0
        got_lo = False
        for b, v in finite_sorted:
            cnt = counts[b]
            if not cnt:
                continue
            acc += cnt
            if not got_lo and acc > lo_idx:
                med_lo = v
                got_lo = True
            if acc > hi_idx:
                med_hi = v
                break
        out["min"] = lo_val
        out["max"] = hi_val
        out["median"] = med_lo if lo_idx == hi_idx else 0.5 * (med_lo + med_hi)
    if numel == 1 and n == 1:
        v0 = lut[raw[0]]
        if math.isfinite(v0):
            out["value"] = v0
    if n < nbytes:
        out["partial"] = True
        out["sampled"] = n
    return out


def _stats_from_float_np(raw: bytes, dtype: str, numel: int, nbytes: int, np) -> dict | None:
    """Vectorized C-speed stats for F32/F16/BF16 sidecar tensors via NumPy."""
    if dtype == "F32":
        n = len(raw) // 4
        arr = np.frombuffer(raw, dtype="<f4", count=n)
    elif dtype == "F16":
        n = len(raw) // 2
        arr = np.frombuffer(raw, dtype="<f2", count=n).astype("float32")
    elif dtype == "BF16":
        n = len(raw) // 2
        arr = (np.frombuffer(raw, dtype="<u2", count=n).astype("uint32") << 16).view("float32")
    else:
        return None
    nan = int(np.isnan(arr).sum())
    inf = int(np.isinf(arr).sum())
    finite = arr if (nan == 0 and inf == 0) else arr[np.isfinite(arr)]
    zero = int(np.count_nonzero(finite == 0.0))
    out: dict = {"numel": numel, "nan_count": nan, "inf_count": inf, "zero_count": zero}
    if finite.size > 0:
        out["min"] = float(finite.min())
        out["max"] = float(finite.max())
        out["median"] = float(np.median(finite))
    if numel == 1 and n == 1 and nan == 0 and inf == 0:
        out["value"] = float(arr[0])
    if len(raw) < nbytes:
        out["partial"] = True
        out["sampled"] = int(n)
    return out


def _decode_values(raw: bytes, dtype: str) -> list[float] | None:
    """Pure-Python fallback decoder when NumPy is unavailable."""
    if dtype == "F32":
        n = len(raw) // 4
        return list(struct.unpack(f"<{n}f", raw[: n * 4]))
    if dtype == "F16":
        n = len(raw) // 2
        return list(struct.unpack(f"<{n}e", raw[: n * 2]))
    if dtype == "BF16":
        n = len(raw) // 2
        u = struct.unpack(f"<{n}H", raw[: n * 2])
        return list(struct.unpack(f"<{n}f", struct.pack(f"<{n}I", *[x << 16 for x in u])))
    if dtype in _U8_TABLES:
        lut = _U8_TABLES[dtype][0]
        return [lut[b] for b in raw]
    return None


def _tensor_stats(
    path: str | Path, data_start: int, info: dict, cap: int = SCALE_READ_CAP, *, fh=None
) -> dict | None:
    """Compact summary stats for a small sidecar tensor (no torch)."""
    dtype = str(info.get("dtype") or "")
    shape = [int(v) for v in (info.get("shape") or ())]
    numel = 1
    for d in shape:
        numel *= d
    try:
        raw, nbytes = _read_tensor_bytes(path, data_start, info, cap, fh=fh)
    except OSError:
        return None
    if dtype in _U8_TABLES:
        return _stats_from_u8(raw, dtype, numel, nbytes)
    np = _get_np()
    if np is not None and dtype in ("F32", "F16", "BF16"):
        return _stats_from_float_np(raw, dtype, numel, nbytes, np)
    vals = _decode_values(raw, dtype)
    if vals is None:
        return None
    nan = sum(1 for v in vals if math.isnan(v))
    inf = sum(1 for v in vals if math.isinf(v))
    finite = sorted(v for v in vals if math.isfinite(v))
    zero = sum(1 for v in finite if v == 0.0)
    out: dict = {"numel": numel, "nan_count": nan, "inf_count": inf, "zero_count": zero}
    if finite:
        out["min"] = finite[0]
        out["max"] = finite[-1]
        m = len(finite)
        out["median"] = finite[m // 2] if m % 2 else 0.5 * (finite[m // 2 - 1] + finite[m // 2])
    if numel == 1 and len(vals) == 1 and math.isfinite(vals[0]):
        out["value"] = vals[0]
    if len(raw) < nbytes:
        out["partial"] = True
        out["sampled"] = len(vals)
    return out


def _decode_conf_bytes(raw: bytes) -> dict | None:
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


# ---------------------------------------------------------------------------
# Per-layer classification
# ---------------------------------------------------------------------------


def _infer_format(dtype: str, has: set[str]) -> str:
    if "weight_scale_2" in has:
        return "nvfp4"
    if ("weight_scale" in has or "scale_weight" in has) and dtype in ("F8_E4M3", "F8_E5M2"):
        return "fp8_legacy"
    if ("weight_scale" in has or "scale_weight" in has) and dtype in ("I8", "U8"):
        return "int8_legacy"
    if not has and dtype in _FP_DTYPES:
        return "keep"
    return "unknown"


def _logical_k(shape: list[int], fmt: str, dtype: str) -> int:
    """In-features K of a weight tensor; packed int weights store 8/bits per byte."""
    if not shape:
        return 0
    k = shape[-1]
    bits = _PACKED_BITS.get(fmt)
    if bits and dtype in ("U8", "I8") and (k * 8) % bits == 0:
        return k * 8 // bits
    return k


def _valid_2d_shape(val) -> list[int] | None:
    if (
        isinstance(val, (list, tuple))
        and len(val) == 2
        and all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in val)
    ):
        return [int(val[0]), int(val[1])]
    return None


def _logical_shape(
    shape: list[int], fmt: str, dtype: str, conf: dict | None = None
) -> list[int]:
    """Layer shape with packed weights expanded and padded `orig_shape` restored."""
    if isinstance(conf, dict):
        dq = conf.get("ditquant")
        if isinstance(dq, dict):
            orig = _valid_2d_shape(dq.get("orig_shape"))
            if orig is not None:
                return orig
        orig_top = _valid_2d_shape(conf.get("orig_shape"))
        if orig_top is not None:
            return orig_top
    if fmt == "fitq" and dtype == "I32" and len(shape) == 2 and isinstance(conf, dict):
        w_words = _FITQ_CODE_WORDS.get(str(conf.get("code") or ""))
        if w_words and shape[0] > 0 and shape[1] > 0 and shape[1] % w_words == 0:
            return [shape[0] * 16, (shape[1] // w_words) * 16]
    if len(shape) == 2:
        k = _logical_k(shape, fmt, dtype)
        if k != shape[-1]:
            return [shape[0], k]
    return list(shape)


def _granularity(
    shape: list[int],
    sshape: list[int],
    fmt: str,
    conf: dict | None,
    dtype: str = "",
    logical_shape: list[int] | None = None,
) -> tuple[str | None, int | None]:
    """(granularity, group_size) from the weight-scale shape vs the logical weight shape."""
    if not sshape:
        return "per-tensor", None
    if sshape == [1]:
        return "per-tensor", None
    eff = logical_shape if logical_shape else shape
    out = eff[0] if eff else 0
    if len(sshape) == 1:
        return ("per-channel", None) if sshape[0] == out else ("blockwise", None)
    if len(sshape) == 2 and sshape[1] == 1 and sshape[0] == out:
        return "per-channel", None
    group = None
    if conf:
        cand = conf.get("group_size")
        if cand is None and isinstance(conf.get("params"), dict):
            cand = conf["params"].get("group_size")
        if isinstance(cand, (int, float)) and int(cand) > 0:
            group = int(cand)
    k = eff[-1] if (logical_shape and len(logical_shape) == 2) else _logical_k(shape, fmt, dtype)
    cols = sshape[-1]
    if group is None and cols > 0 and k and k % cols == 0 and 1 < cols <= k:
        group = k // cols
    if group is None:
        group = _FORMAT_GROUP_SIZE.get(fmt)
    return "blockwise", group


def _shape_numel(shape: list[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _classify_layer(
    layer: str,
    wkey: str,
    tensors: dict,
    suffixes: list[str],
    cq_key: str | None,
    conf_layers: dict,
    path: str | Path,
    data_start: int,
    *,
    fh=None,
) -> dict:
    winfo = tensors[wkey]
    dtype = str(winfo.get("dtype") or "")
    shape = [int(v) for v in (winfo.get("shape") or ())]

    conf = None
    format_source = "inferred"
    if cq_key is not None:
        try:
            raw, _ = _read_tensor_bytes(path, data_start, tensors[cq_key], SCALE_READ_CAP, fh=fh)
            conf = _decode_conf_bytes(raw)
        except OSError:
            conf = None
        if conf is not None:
            format_source = "comfy_quant"
    if conf is None and isinstance(conf_layers.get(layer), dict):
        conf = dict(conf_layers[layer])
        format_source = "metadata"

    scales: dict[str, dict] = {}
    for suf in suffixes:
        info = tensors.get(f"{layer}.{suf}")
        if info is None:
            continue
        item: dict = {
            "shape": [int(v) for v in (info.get("shape") or ())],
            "dtype": str(info.get("dtype") or ""),
        }
        stats = _tensor_stats(path, data_start, info, fh=fh)
        if stats is not None:
            item["stats"] = stats
        scales[suf] = item
    has = set(scales)

    fmt = str(conf.get("format") or "").strip() if conf is not None else ""
    if not fmt:
        fmt = _infer_format(dtype, has) if conf is None else "unknown"

    lshape = _logical_shape(shape, fmt, dtype, conf)
    lshape_t = tuple(lshape)

    granularity = None
    group_size = None
    wscale = next((n for n in _WEIGHT_SCALE_PRIORITY if n in has), None)
    if wscale is not None:
        granularity, group_size = _granularity(
            shape, scales[wscale]["shape"], fmt, conf, dtype, logical_shape=lshape
        )

    in_scale_key = "input_scale" if "input_scale" in has else ("scale_input" if "scale_input" in has else None)
    vector_input_scale = False
    if in_scale_key is not None:
        in_numel = _shape_numel(scales[in_scale_key]["shape"])
        if in_numel <= 1:
            act_quant = "static"
        else:
            act_quant = "per-channel"
            vector_input_scale = True
    elif fmt == "keep":
        act_quant = "none"
    else:
        act_quant = "dynamic"

    rej = selection.rejected(layer, lshape_t)
    flags: dict = {"structural_reject": rej}
    if "pre_quant_scale" in has:
        flags["awq_lite"] = True
    if vector_input_scale:
        flags["vector_input_scale"] = True
    if (
        format_source in ("comfy_quant", "metadata")
        and fmt not in _KNOWN_FORMATS
        and dtype not in _FP_DTYPES
        and lshape == shape
    ):
        # Unknown external packed format without orig_shape: avoid spurious shape_mismatch flags.
        flags["packed_shape_unverified"] = True
    if isinstance(conf, dict):
        if conf.get("full_precision_matrix_mult"):
            flags["full_precision_mm"] = True
        if fmt == "convrot_w4a4":
            pconf = conf.get("params") if isinstance(conf.get("params"), dict) else {}
            ldt = str(conf.get("linear_dtype", pconf.get("linear_dtype", "int4")))
            if ldt != "int4":
                flags["linear_dtype"] = ldt
        if fmt == "fitq":
            code = str(conf.get("code") or "").strip()
            if code:
                flags["fitq_code"] = code
            rot_in = conf.get("rot_in")
            if isinstance(rot_in, (int, float)) and not isinstance(rot_in, bool) and int(rot_in) > 1:
                flags["rot_in"] = int(rot_in)
            rot_out = conf.get("rot_out")
            if isinstance(rot_out, (int, float)) and not isinstance(rot_out, bool) and int(rot_out) > 1:
                flags["rot_out"] = int(rot_out)
        dq_sub = conf.get("ditquant") if isinstance(conf.get("ditquant"), dict) else {}
        raw_ism = dq_sub.get("input_scale")
        if raw_ism is None:
            raw_ism = conf.get("ditquant.input_scale")
        if isinstance(raw_ism, (int, float)) and not isinstance(raw_ism, bool) and float(raw_ism) > 0:
            flags["input_scale_mult"] = round(float(raw_ism), 6)
    if "weight_zeros" in has:
        flags["has_zeros"] = True
    if "weight_correction" in has:
        flags["has_correction"] = True

    anomalies: list[str] = []
    if any(
        (s.get("stats") or {}).get("nan_count", 0) + (s.get("stats") or {}).get("inf_count", 0) > 0
        for s in scales.values()
    ):
        anomalies.append("nan_or_inf_scale")
    zero_scale = False
    for suf, s in scales.items():
        if suf not in _SCALE_ANOMALY_SUFFIXES:
            continue
        st = s.get("stats") or {}
        shp = s.get("shape") or []
        if suf in ("input_scale", "scale_input") and _shape_numel(shp) > 1:
            # Per-channel pre-scale / transform vectors are not scalar activation scales.
            continue
        # A zero block scale in a 2-D blockwise tensor can be a legitimate zero /
        # padding block; the scalar and per-channel scales have no such excuse.
        is_vector = len(shp) <= 1 or (len(shp) == 2 and shp[1] == 1)
        if not is_vector:
            continue
        if st.get("numel") == 1 and st.get("value") == 0.0:
            zero_scale = True
        elif st.get("zero_count", 0) > 0:
            zero_scale = True
    if zero_scale:
        anomalies.append("zero_scale")
    has_scales = bool(has & {"weight_scale", "scale_weight", "weight_scale_2"})
    if format_source == "inferred" and dtype in _QUANT_DTYPES and has_scales:
        anomalies.append("missing_comfy_quant")
    if fmt not in ("keep", "unknown") and rej in ("denylist", "not-2d"):
        anomalies.append("unexpected_quantized_non_linear")

    return {
        "present": True,
        "is_weight": True,
        "dtype": dtype,
        "shape": shape,
        "logical_shape": lshape,
        "format": fmt,
        "format_source": format_source,
        "granularity": granularity,
        "group_size": group_size,
        "act_quant": act_quant,
        "comfy_quant": conf,
        "flags": flags,
        "scales": scales,
        "anomalies": anomalies,
    }


def _inspect_gguf_model(
    p: Path, *, all_tensors: bool = False, model_id: int = 0, is_ref: bool = False
) -> tuple[dict, dict[str, dict]]:
    """Classify every layer of a GGUF checkpoint from its binary header (zero torch)."""
    tensors, gguf_meta = read_gguf_header(p)
    entries: dict[str, dict] = {}
    weight_count = 0

    for key, info in tensors.items():
        dtype = str(info.get("dtype") or "")
        shape = [int(v) for v in (info.get("shape") or ())]
        if key.endswith(".weight"):
            weight_count += 1
            layer = key[: -len(".weight")]
            is_fp = dtype in _FP_DTYPES
            fmt = "keep" if is_fp else f"gguf_{dtype.lower()}"
            gsize = None if is_fp else _GGML_BLOCK_SIZE.get(dtype)
            gran = None if is_fp else ("blockwise" if gsize is not None else "unknown")
            rej = selection.rejected(layer, tuple(shape))
            anomalies: list[str] = []
            if not is_fp and rej in ("denylist", "not-2d"):
                anomalies.append("unexpected_quantized_non_linear")
            entries[layer] = {
                "present": True,
                "is_weight": True,
                "dtype": dtype,
                "shape": shape,
                "logical_shape": list(shape),
                "format": fmt,
                "format_source": "gguf",
                "granularity": gran,
                "group_size": gsize,
                "act_quant": "none",
                "comfy_quant": None,
                "flags": {"structural_reject": rej},
                "scales": {},
                "anomalies": anomalies,
            }
        elif all_tensors:
            entries[key] = {
                "present": True,
                "is_weight": False,
                "dtype": dtype,
                "shape": shape,
                "logical_shape": list(shape),
                "format": "tensor",
                "format_source": "gguf",
                "granularity": None,
                "group_size": None,
                "act_quant": "none",
                "comfy_quant": None,
                "flags": {"structural_reject": None},
                "scales": {},
                "anomalies": [],
            }

    format_counts: dict[str, dict] = {}
    total_params = 0
    weight_entries = [e for e in entries.values() if e.get("is_weight", True)]
    for e in weight_entries:
        n = 1
        for d in e.get("logical_shape") or e["shape"]:
            n *= d
        total_params += n
        c = format_counts.setdefault(e["format"], {"layers": 0, "params": 0})
        c["layers"] += 1
        c["params"] += n
    for c in format_counts.values():
        c["pct"] = round(100.0 * c["params"] / total_params, 2) if total_params else 0.0
    kept = sum(1 for e in weight_entries if e["format"] == "keep")
    summary: dict = {
        "id": model_id,
        "name": p.name,
        "path": str(p),
        "size_bytes": int(p.stat().st_size) if p.is_file() else 0,
        "is_ref": bool(is_ref),
        "total_tensors": len(tensors),
        "weight_count": weight_count,
        "ditquant_meta": None,
        "ditquant_config": None,
        "format_counts": dict(sorted(format_counts.items(), key=lambda kv: -kv[1]["params"])),
        "kept_count": kept,
        "quantized_count": len(weight_entries) - kept,
        "anomaly_count": sum(1 for e in entries.values() if e["anomalies"]),
        "patchable": False,
    }
    if gguf_meta:
        summary["gguf_meta"] = gguf_meta
    return summary, entries


def _plugin_cache_sig(user_dir: str | Path | None) -> tuple[tuple[str, int], ...]:
    try:
        from tools.custom_loaders import user_loaders_signature

        return user_loaders_signature(user_dir)
    except Exception:
        return ()


@lru_cache(maxsize=32)
def _inspect_model_cached(
    realpath: str,
    size: int,
    mtime_ns: int,
    all_tensors: bool,
    comfyui_key: str,
    user_dir_key: str,
    plugin_sig: tuple[tuple[str, int], ...],
) -> tuple[dict, dict[str, dict]]:
    del plugin_sig  # participates in LRU cache key
    p = Path(realpath)
    if p.suffix.lower() == ".gguf" or _is_gguf_file(p):
        return _inspect_gguf_model(p, all_tensors=all_tensors, model_id=0, is_ref=False)
    return _inspect_safetensors_model(
        p,
        all_tensors=all_tensors,
        comfyui_path=comfyui_key or None,
        user_dir=user_dir_key or None,
    )


def inspect_model(
    path: str | Path,
    *,
    all_tensors: bool = False,
    model_id: int = 0,
    is_ref: bool = False,
    comfyui_path: str | Path | None = None,
    user_dir: str | Path | None = None,
) -> tuple[dict, dict[str, dict]]:
    """Classify every layer of one checkpoint from its header; returns (summary, entries)."""
    p = Path(path)
    comfy_key = str(Path(comfyui_path).expanduser().resolve()) if comfyui_path else ""
    udir_key = str(Path(user_dir).expanduser().resolve()) if user_dir else ""
    psig = _plugin_cache_sig(user_dir)
    try:
        st = p.stat()
        base_summary, base_entries = _inspect_model_cached(
            os.path.realpath(p), st.st_size, st.st_mtime_ns, bool(all_tensors),
            comfy_key, udir_key, psig,
        )
    except OSError:
        if p.suffix.lower() == ".gguf" or _is_gguf_file(p):
            return _inspect_gguf_model(p, all_tensors=all_tensors, model_id=model_id, is_ref=is_ref)
        base_summary, base_entries = _inspect_safetensors_model(
            p, all_tensors=all_tensors, comfyui_path=comfyui_path, user_dir=user_dir
        )
    summary = {**base_summary, "id": model_id, "name": p.name, "path": str(p), "is_ref": bool(is_ref)}
    entries = {k: {**v, "anomalies": list(v["anomalies"]), "flags": dict(v.get("flags") or {})} for k, v in base_entries.items()}
    return summary, entries


def _apply_plugin_layer_hint(
    layer: str,
    entry: dict,
    plugin_hint: dict,
) -> dict:
    """Apply generic Phase 1 overrides returned by a `user/loaders/*.py` `inspect_header` hook."""
    suppress = set(plugin_hint.get("suppress_anomalies") or ())
    override = None
    clf = plugin_hint.get("classify_layer")
    if callable(clf):
        try:
            override = clf(layer, entry)
        except Exception:
            override = None
    elif isinstance(plugin_hint.get("layer_overrides"), dict):
        override = plugin_hint["layer_overrides"].get(layer)

    if isinstance(override, dict):
        out = {**entry, "flags": dict(entry.get("flags") or {}), "anomalies": list(entry.get("anomalies") or ())}
        for key in ("format", "format_source", "granularity", "group_size", "act_quant", "logical_shape"):
            if key in override and override[key] is not None:
                out[key] = override[key]
        if isinstance(override.get("flags"), dict):
            out["flags"].update(override["flags"])
        extra_sup = set(override.get("suppress_anomalies") or ()) | suppress
        if extra_sup:
            out["anomalies"] = [a for a in out["anomalies"] if a not in extra_sup]
        return out

    if entry.get("format") != "keep":
        out = {**entry, "flags": dict(entry.get("flags") or {}), "anomalies": list(entry.get("anomalies") or ())}
        fmt_lbl = plugin_hint.get("format_label")
        if isinstance(fmt_lbl, str) and fmt_lbl.strip():
            out["format"] = fmt_lbl.strip()
        src_lbl = plugin_hint.get("source_label") or (
            f"plugin:{plugin_hint['plugin_name']}" if plugin_hint.get("plugin_name") else "plugin"
        )
        if out.get("format_source") == "inferred":
            out["format_source"] = str(src_lbl)
        if suppress:
            out["anomalies"] = [a for a in out["anomalies"] if a not in suppress]
        return out
    return entry


def _inspect_safetensors_model(
    p: Path,
    *,
    all_tensors: bool = False,
    comfyui_path: str | Path | None = None,
    user_dir: str | Path | None = None,
) -> tuple[dict, dict[str, dict]]:
    """Classify every layer of a safetensors checkpoint from its header."""
    header, data_start = read_header(p)
    meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}

    plugin_hint = None
    try:
        from tools.custom_loaders import inspect_header_via_user_plugins

        plugin_hint = inspect_header_via_user_plugins(
            p, header, meta, comfyui_path=comfyui_path, user_dir=user_dir
        )
    except Exception:
        plugin_hint = None

    conf_layers: dict = {}
    raw_qm = meta.get("_quantization_metadata")
    if isinstance(raw_qm, str):
        try:
            qm = json.loads(raw_qm)
        except ValueError:
            qm = None
        if isinstance(qm, dict) and isinstance(qm.get("layers"), dict):
            conf_layers = qm["layers"]

    ditquant_meta = None
    raw_dq = meta.get("ditquant")
    if isinstance(raw_dq, str):
        try:
            parsed = json.loads(raw_dq)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            ditquant_meta = parsed

    raw_dq_cfg = meta.get("ditquant_config")
    ditquant_config = raw_dq_cfg if isinstance(raw_dq_cfg, str) and raw_dq_cfg.strip() else None

    tensors = {k: v for k, v in header.items() if k != "__metadata__" and isinstance(v, dict)}
    weights: dict[str, str] = {}
    sidecars: dict[str, list[str]] = {}
    cq_tensors: dict[str, str] = {}
    for key in tensors:
        if key.endswith(".weight"):
            weights[key[: -len(".weight")]] = key
            continue
        if key.endswith(".comfy_quant"):
            cq_tensors[key[: -len(".comfy_quant")]] = key
            continue
        for suf in SIDECAR_SUFFIXES:
            if key.endswith("." + suf):
                sidecars.setdefault(key[: -(len(suf) + 1)], []).append(suf)
                break

    entries: dict[str, dict] = {}
    opaque_container = bool(plugin_hint and plugin_hint.get("opaque_container"))
    with p.open("rb") as fh:
        for layer, wkey in weights.items():
            entry = _classify_layer(
                layer, wkey, tensors, sidecars.get(layer, []), cq_tensors.get(layer),
                conf_layers, p, data_start, fh=fh,
            )
            if isinstance(plugin_hint, dict):
                entry = _apply_plugin_layer_hint(layer, entry, plugin_hint)
            entries[layer] = entry

    if all_tensors:
        for key in tensors:
            if key.endswith(".weight") or key in entries:
                continue
            info = tensors[key]
            entries[key] = {
                "present": True,
                "is_weight": False,
                "dtype": str(info.get("dtype") or ""),
                "shape": [int(v) for v in (info.get("shape") or ())],
                "logical_shape": [int(v) for v in (info.get("shape") or ())],
                "format": "tensor",
                "format_source": "inferred",
                "granularity": None,
                "group_size": None,
                "act_quant": "none",
                "comfy_quant": None,
                "flags": {"structural_reject": None},
                "scales": {},
                "anomalies": [],
            }

    format_counts: dict[str, dict] = {}
    total_params = 0
    weight_entries = [e for e in entries.values() if e.get("is_weight", True)]
    for e in weight_entries:
        n = 1
        for d in e.get("logical_shape") or e["shape"]:
            n *= d
        total_params += n
        c = format_counts.setdefault(e["format"], {"layers": 0, "params": 0})
        c["layers"] += 1
        c["params"] += n
    for c in format_counts.values():
        c["pct"] = round(100.0 * c["params"] / total_params, 2) if total_params else 0.0
    kept = sum(1 for e in weight_entries if e["format"] == "keep")

    container_note = None
    if isinstance(plugin_hint, dict) and isinstance(plugin_hint.get("note"), str) and plugin_hint["note"].strip():
        container_note = plugin_hint["note"].strip()
    elif len(tensors) > 0 and len(weights) == 0:
        opaque_container = True
        container_note = (
            f"No .weight tensors found ({len(tensors)} non-weight tensor(s)) — "
            "packed/opaque external checkpoint format."
        )

    patchable = not opaque_container
    if isinstance(plugin_hint, dict):
        if "patchable" in plugin_hint:
            patchable = bool(plugin_hint["patchable"])
        else:
            patchable = False
    elif any(fmt == "fitq" or fmt.startswith("gguf_") for fmt in format_counts):
        patchable = False

    summary: dict = {
        "id": 0,
        "name": p.name,
        "path": str(p),
        "size_bytes": int(p.stat().st_size) if p.is_file() else 0,
        "is_ref": False,
        "total_tensors": len(tensors),
        "weight_count": len(weights),
        "ditquant_meta": ditquant_meta,
        "ditquant_config": ditquant_config,
        "format_counts": dict(sorted(format_counts.items(), key=lambda kv: -kv[1]["params"])),
        "kept_count": kept,
        "quantized_count": len(weight_entries) - kept,
        "anomaly_count": sum(1 for e in entries.values() if e["anomalies"]),
        "patchable": patchable,
    }
    if opaque_container:
        summary["opaque_container"] = True
    if container_note:
        summary["container_note"] = container_note
    if isinstance(plugin_hint, dict):
        if plugin_hint.get("external_format"):
            summary["external_format"] = str(plugin_hint["external_format"])
        if plugin_hint.get("weight_compare_supported") is False:
            summary["weight_compare_supported"] = False
            if plugin_hint.get("weight_compare_reason"):
                summary["weight_compare_reason"] = str(plugin_hint["weight_compare_reason"])
    return summary, entries


_WRAPPER_PREFIXES = (
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "model.",
    "net.",
)


def _strip_prefix_set(keys: set[str], prefix: str) -> set[str]:
    if not prefix:
        return keys
    n = len(prefix)
    return {k[n:] if k.startswith(prefix) else k for k in keys}


def align_wrapper_prefixes(key_sets: list[set[str]]) -> list[str]:
    """Choose a wrapper prefix per model to strip so cross-model layers align.

    Only strips prefixes when doing so strictly improves cross-model key overlap
    (e.g. `blocks.0...` vs `model.diffusion_model.blocks.0...`, or `net.blocks.0...`
    vs `model.diffusion_model.blocks.0...`). When all models already share the
    same prefix, returns `[""] * N` so original layer names stay untouched.
    """
    n = len(key_sets)
    if n < 2:
        return [""] * n

    raw_sets = [set(ks) for ks in key_sets]
    cands = [
        [""] + [p for p in _WRAPPER_PREFIXES if any(k.startswith(p) for k in ks)]
        for ks in raw_sets
    ]

    raw_total = sum(len(raw_sets[0] & raw_sets[i]) for i in range(1, n))
    best_total = raw_total
    best_prefixes = [""] * n

    for p0 in cands[0]:
        s0 = _strip_prefix_set(raw_sets[0], p0)
        chosen = [p0]
        total = 0
        for i in range(1, n):
            best_pi = ""
            best_ov = len(s0 & raw_sets[i])
            for pi in cands[i]:
                if not pi:
                    continue
                ov = len(s0 & _strip_prefix_set(raw_sets[i], pi))
                if ov > best_ov:
                    best_ov = ov
                    best_pi = pi
            chosen.append(best_pi)
            total += best_ov
        if total > best_total:
            best_total = total
            best_prefixes = chosen

    min_sz = min((len(s) for s in raw_sets if s), default=0)
    min_req = min(4, max(1, (min_sz + 1) // 2))
    if best_total <= raw_total or best_total < min_req:
        return [""] * n
    if len(set(best_prefixes)) == 1:
        return [""] * n
    return best_prefixes


def compare_checkpoints(
    ref_path: str | None,
    ckpt_paths: list[str],
    *,
    all_tensors: bool = False,
    comfyui_path: str | Path | None = None,
    user_dir: str | Path | None = None,
) -> dict:
    """Inspect + diff one reference (optional) and one or more candidate checkpoints."""
    specs: list[tuple[str, bool]] = []
    if ref_path:
        specs.append((str(ref_path), True))
    specs.extend((str(p), False) for p in ckpt_paths)

    models: list[dict] = []
    per_model: list[dict[str, dict]] = []
    for i, (path, is_ref) in enumerate(specs):
        summary, entries = inspect_model(
            path,
            all_tensors=all_tensors,
            model_id=i,
            is_ref=is_ref,
            comfyui_path=comfyui_path,
            user_dir=user_dir,
        )
        models.append(summary)
        per_model.append(entries)

    # Align mismatched container wrapper prefixes (e.g. `blocks.*` vs
    # `model.diffusion_model.blocks.*` or `net.blocks.*`) when overlap improves.
    weight_key_sets = [
        {k for k, v in e.items() if v.get("is_weight", True)} for e in per_model
    ]
    prefixes = align_wrapper_prefixes(weight_key_sets)
    if any(prefixes):
        aligned_models: list[dict[str, dict]] = []
        for i, (entries, pref) in enumerate(zip(per_model, prefixes)):
            if not pref:
                aligned_models.append(entries)
                continue
            models[i]["stripped_prefix"] = pref
            plen = len(pref)
            remapped: dict[str, dict] = {}
            for k, v in entries.items():
                nk = k[plen:] if k.startswith(pref) else k
                if nk in remapped:
                    remapped[k] = v
                elif nk != k:
                    remapped[nk] = {**v, "raw_name": k}
                else:
                    remapped[k] = v
            aligned_models.append(remapped)
        per_model = aligned_models

    names = sorted({n for e in per_model for n in e})
    layers: list[dict] = []
    diff_count = 0
    anomaly_count = 0
    has_ref = bool(specs) and specs[0][1]

    def _sig(e: dict) -> tuple:
        f = e.get("flags") or {}
        return (
            e["dtype"], tuple(e.get("logical_shape") or e["shape"]), e["format"], e.get("granularity"),
            e.get("group_size"), e.get("act_quant"),
            bool(f.get("awq_lite")), bool(f.get("full_precision_mm")), f.get("linear_dtype"),
            f.get("fitq_code"), f.get("rot_in"), f.get("rot_out"),
            f.get("input_scale_mult"), bool(f.get("vector_input_scale")),
            bool(f.get("has_zeros")), bool(f.get("has_correction")), f.get("structural_reject"),
        )

    for name in names:
        row = [e.get(name) for e in per_model]
        present = [e for e in row if e is not None]
        first = present[0]
        shape = list(first.get("logical_shape") or first["shape"])
        ref_shape = (
            (row[0].get("logical_shape") or row[0]["shape"]) if (has_ref and row[0] is not None) else None
        )
        fixed: list[dict | None] = []
        for e in row:
            if e is None:
                fixed.append(None)
            elif (
                ref_shape is not None
                and (e.get("logical_shape") or e["shape"]) != ref_shape
                and not (e.get("flags") or {}).get("packed_shape_unverified")
                and "shape_mismatch" not in e["anomalies"]
            ):
                fixed.append({**e, "anomalies": [*e["anomalies"], "shape_mismatch"]})
            else:
                fixed.append(e)
        if any(e is None for e in fixed):
            diff = True
        else:
            base = _sig(fixed[0])
            diff = any(_sig(e) != base for e in fixed[1:])
        has_anom = any(e is not None and e["anomalies"] for e in fixed)
        if diff:
            diff_count += 1
        if has_anom:
            anomaly_count += 1
        layers.append({
            "name": name,
            "shape": shape,
            "is_2d_linear": bool(first.get("is_weight", True)) and len(shape) == 2,
            "structural_reject": (first.get("flags") or {}).get("structural_reject"),
            "diff": diff,
            "has_anomaly": has_anom,
            "per_model": [e if e is not None else {"present": False} for e in fixed],
        })

    for i, m in enumerate(models):
        m["anomaly_count"] = sum(1 for row in layers if row["per_model"][i].get("anomalies"))

    return {
        "ok": True,
        "models": models,
        "layers": layers,
        "summary": {"layers": len(layers), "diff": diff_count, "anomalies": anomaly_count},
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _fmt_bytes(n: float) -> str:
    n = float(n or 0)
    if n >= 1024 ** 3:
        return f"{n / 1024 ** 3:.2f} GiB"
    if n >= 1024 ** 2:
        return f"{n / 1024 ** 2:.1f} MiB"
    return f"{n / 1024:.1f} KiB"


def _entry_label(e: dict) -> str:
    if not e.get("present", True):
        return "—"
    fmt = str(e.get("format") or "?")
    flags = e.get("flags") or {}
    if fmt == "fitq" and flags.get("fitq_code"):
        parts = [f"fitq({flags['fitq_code']})"]
    else:
        parts = [fmt]
    g = e.get("granularity")
    if g:
        if g == "blockwise" and e.get("group_size"):
            parts.append(f"blk{e['group_size']}")
        else:
            parts.append({"per-tensor": "tensor", "per-channel": "chan", "blockwise": "blk"}.get(g, g))
    act = e.get("act_quant")
    if act == "static":
        parts.append("static")
    elif act == "dynamic":
        parts.append("dyn")
    elif act == "per-channel":
        parts.append("ch-scale")
    if fmt == "keep" and e.get("dtype"):
        parts.append(str(e["dtype"]).lower())
    if flags.get("rot_in"):
        parts.append(f"rot{flags['rot_in']}")
    if flags.get("awq_lite"):
        parts.append("awq")
    if flags.get("has_zeros"):
        parts.append("zeros")
    if flags.get("has_correction"):
        parts.append("corr")
    label = "·".join(parts)
    if e.get("anomalies"):
        label += " !"
    return label


def _matches(layer: dict, pattern: str | None) -> bool:
    if not pattern:
        return True
    q = pattern.strip().lower()
    if not q:
        return True
    if q in layer["name"].lower():
        return True
    for e in layer["per_model"]:
        if e.get("present", True) and q in str(e.get("format") or "").lower():
            return True
    return False


def _print_report(result: dict, *, diff_only: bool, anomalies_only: bool, pattern: str | None) -> None:
    models = result["models"]
    layers = result["layers"]
    n_models = len(models)
    print("Models")
    header = f"  {'#':>2}  {'name':<32} {'size':>9} {'tensors':>7} {'weights':>7} {'quant':>6} {'kept':>5} {'anom':>4}  formats"
    print(header)
    for m in models:
        fmt_str = " ".join(f"{k} {v['pct']:.1f}%" for k, v in m["format_counts"].items())
        ref_mark = " (ref)" if m["is_ref"] else ""
        print(
            f"  {m['id']:>2}  {m['name'][:32]:<32} {_fmt_bytes(m['size_bytes']):>9} "
            f"{m['total_tensors']:>7} {m['weight_count']:>7} {m['quantized_count']:>6} "
            f"{m['kept_count']:>5} {m['anomaly_count']:>4}  {fmt_str}{ref_mark}"
        )
        if m.get("container_note"):
            print(f"      note: {m['container_note']}")
    aligned_notes = [
        f"{'ref' if m['is_ref'] else '#' + str(m['id'])} stripped '{m['stripped_prefix']}'"
        for m in models if m.get("stripped_prefix")
    ]
    if aligned_notes:
        print("Prefix alignment: " + ", ".join(aligned_notes))

    diff_layers = [L for L in layers if L["diff"]]
    print(
        f"\nLayers: {len(layers)} total, {len(diff_layers)} differ, "
        f"{result['summary']['anomalies']} with anomalies"
    )
    shown_diff = [L for L in diff_layers if _matches(L, pattern)]
    if shown_diff and n_models > 1:
        groups: dict[str, list[str]] = {}
        for L in shown_diff:
            sig = " -> ".join(
                (str(e.get("format")) if e.get("present", True) else "absent") for e in L["per_model"]
            )
            groups.setdefault(sig, []).append(L["name"])
        for sig, names in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            print(f"  {sig}: {len(names)}  (e.g. {names[0]})")

    shown = []
    for L in layers:
        if diff_only and not L["diff"]:
            continue
        if anomalies_only and not L["has_anomaly"]:
            continue
        if not _matches(L, pattern):
            continue
        shown.append(L)
    if not shown:
        print("\nNo layers match the filters.")
        return

    labels = [[_entry_label(e) for e in L["per_model"]] for L in shown]
    name_w = max(len(L["name"]) for L in shown)
    shape_w = max(len("x".join(str(d) for d in L["shape"])) for L in shown)
    col_w = [max(len(m["name"][:24]), max((len(lbl[i]) for lbl in labels), default=0)) for i, m in enumerate(models)]
    print(f"\n{'layer':<{name_w}}  {'shape':<{shape_w}}  " + "  ".join(f"{m['name'][:24]:<{col_w[i]}}" for i, m in enumerate(models)))
    for L, lbls in zip(shown, labels):
        shape_s = "x".join(str(d) for d in L["shape"])
        cells = "  ".join(f"{lbl:<{col_w[i]}}" for i, lbl in enumerate(lbls))
        print(f"{L['name']:<{name_w}}  {shape_s:<{shape_w}}  {cells}")

    anom_rows = [(L, i, e) for L in shown for i, e in enumerate(L["per_model"]) if e.get("anomalies")]
    if anom_rows:
        print("\nAnomalies")
        for L, i, e in anom_rows:
            print(f"  {L['name']} [{models[i]['name']}]: {', '.join(e['anomalies'])}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", metavar="ORIG.safetensors", help="reference (original precision) checkpoint")
    ap.add_argument("ckpts", nargs="+", help="checkpoint(s) to inspect")
    ap.add_argument("--diff-only", action="store_true", help="show only layers that differ across models")
    ap.add_argument("--anomalies-only", action="store_true", help="show only layers with anomalies")
    ap.add_argument("--filter", metavar="PATTERN", help="substring filter on layer name or format")
    ap.add_argument("--all-tensors", action="store_true", help="also list non-weight tensors")
    ap.add_argument("--json", metavar="OUT.json", help="write the structured comparison JSON here")
    args = ap.parse_args(argv)

    try:
        result = compare_checkpoints(args.ref, args.ckpts, all_tensors=args.all_tensors)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    _print_report(result, diff_only=args.diff_only, anomalies_only=args.anomalies_only, pattern=args.filter)
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
