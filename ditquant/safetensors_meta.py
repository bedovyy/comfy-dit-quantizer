"""Zero-torch safetensors metadata, quantization sidecar constants, and SHA-256 index.

Pure standard library (no torch, no internal `ditquant` imports) so every layer
of `ditquant/`, `tools/`, and `webui/` can share a single canonical header
reader, sidecar suffix table, and `(realpath, size, mtime_ns) -> sha16` disk
cache without breaking zero-torch startup or `import-linter` contracts.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import threading
from collections import Counter
from pathlib import Path
from typing import Any


def sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (`NaN`, `±inf`) with `None` for strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [sanitize_json(v) for v in obj]
    return obj

MAX_HEADER_BYTES = 256 * 1024 * 1024  # 256 MiB sanity cap
_HAS_FADVISE = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
BASE_RULES_VERSION = "rules-1"

#: Canonical bare suffix names of quantization metadata & scale sidecar tensors.
QUANT_SIDECAR_SUFFIXES: tuple[str, ...] = (
    "weight_scale",
    "weight_scale_2",
    "weight_s_rel",
    "weight_s_channel",
    "weight_codebook",
    "weight_correction",
    "weight_zeros",
    "weight_sign_in",
    "weight_sign_out",
    "input_scale",
    "pre_quant_scale",
    "comfy_quant",
    # Legacy / third-party checkpoints without comfy_quant metadata
    "scale_weight",
    "scale_input",
)

#: Dotted form (`".weight_scale"`, ...) for `str.endswith(...)` key filtering.
QUANT_SIDECAR_DOT_SUFFIXES: tuple[str, ...] = tuple(f".{s}" for s in QUANT_SIDECAR_SUFFIXES)

_SHA_INDEX_NAME = "_sha_index.json"
_SHA16_RE = re.compile(r"^[0-9a-f]{16}$")
_SHA_IO_LOCK = threading.Lock()
_BG_HASH_LOCK = threading.Lock()
_BG_HASH_INFLIGHT: set[tuple[str, int, int]] = set()
_SYNC_HASH_MAX_BYTES = 64 * 1024 * 1024  # 64 MiB: instant (<5ms) sync hash; larger files hash in background


# ---------------------------------------------------------------------------
# Safetensors JSON header parsing
# ---------------------------------------------------------------------------
def read_safetensors_header(
    path: str | Path,
    *,
    max_bytes: int = MAX_HEADER_BYTES,
) -> tuple[dict[str, Any], int]:
    """Parse a `.safetensors` JSON header; returns `(header_dict, data_start_offset)`."""
    p = Path(path)
    with p.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{p}: not a safetensors file (short header)")
        (length,) = struct.unpack("<Q", raw)
        if length <= 0 or length > max_bytes:
            raise ValueError(f"{p}: invalid safetensors header length {length}")
        raw_hdr = f.read(length)
        if len(raw_hdr) != length:
            raise ValueError(f"{p}: truncated safetensors header")
        header = json.loads(raw_hdr.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{p}: invalid safetensors header")
    return header, 8 + length


def read_safetensors_header_safe(
    path: str | Path,
    *,
    max_bytes: int = MAX_HEADER_BYTES,
) -> dict[str, Any]:
    """Best-effort header read; returns `{}` if missing, unreadable, or malformed."""
    try:
        hdr, _ = read_safetensors_header(path, max_bytes=max_bytes)
        return hdr
    except (OSError, struct.error, ValueError):
        return {}


# ---------------------------------------------------------------------------
# Shared `(realpath, size, mtime_ns) -> sha16` disk index & singleflight hasher
# ---------------------------------------------------------------------------
def file_stat_sig(path: str | Path) -> tuple[str, int, int] | None:
    try:
        real = os.path.realpath(path)
        st = os.stat(real)
        return (real, int(st.st_size), int(st.st_mtime_ns))
    except OSError:
        return None


def read_sha_index(index_dir: str | Path) -> dict[str, dict[str, Any]]:
    p = Path(index_dir) / _SHA_INDEX_NAME
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_sha_index(index_dir: str | Path, index: dict[str, dict[str, Any]]) -> None:
    base = Path(index_dir)
    base.mkdir(parents=True, exist_ok=True)
    if len(index) > 512:
        index = {k: v for k, v in index.items() if os.path.isfile(k)}
    p = base / _SHA_INDEX_NAME
    tmp = base / f".{_SHA_INDEX_NAME}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        tmp.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def lookup_sha_index(index: dict[str, dict[str, Any]], sig: tuple[str, int, int]) -> str | None:
    real, size, mtime_ns = sig
    rec = index.get(real)
    if not isinstance(rec, dict):
        return None
    if rec.get("size") == size and rec.get("mtime_ns") == mtime_ns:
        sha = str(rec.get("sha16") or "")
        if _SHA16_RE.match(sha):
            return sha
    return None


def record_sha_index(index_dir: str | Path, sig: tuple[str, int, int], sha16: str) -> None:
    if not _SHA16_RE.match(sha16):
        return
    real, size, mtime_ns = sig
    with _SHA_IO_LOCK:
        index = read_sha_index(index_dir)
        index[real] = {"size": size, "mtime_ns": mtime_ns, "sha16": sha16}
        write_sha_index(index_dir, index)


def default_sha_index_dir() -> Path | None:
    """Resolve the shared `_sha_index.json` directory.

    Order:
    1. `DITQUANT_COMPARE_CACHE_DIR` (explicit override / set by WebUI subprocesses)
    2. `<DITQUANT_WORK_DIR>/compare_cache`
    3. `<repo_root>/output/compare_cache` (skipped under pytest so tests stay isolated;
       reads return `{}` without creating the directory until a digest is recorded)
    """
    env_cc = os.environ.get("DITQUANT_COMPARE_CACHE_DIR", "").strip()
    if env_cc:
        return Path(env_cc).expanduser()
    env_work = os.environ.get("DITQUANT_WORK_DIR", "").strip()
    if env_work:
        return Path(env_work).expanduser() / "compare_cache"
    if "PYTEST_CURRENT_TEST" not in os.environ:
        return Path(__file__).resolve().parent.parent / "output" / "compare_cache"
    return None


def compute_file_sha16(real_path: str | Path) -> str:
    """Compute first 16 hex chars of SHA-256 in 4 MiB chunks with cold page-cache eviction."""
    h = hashlib.sha256()
    with open(real_path, "rb") as f:
        fd = f.fileno()
        if _HAS_FADVISE and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
            except OSError:
                pass
        read_off = 0
        evict_off = 0
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
            read_off += len(chunk)
            if _HAS_FADVISE and read_off - evict_off >= (64 << 20):
                try:
                    os.posix_fadvise(fd, evict_off, read_off - evict_off, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
                evict_off = read_off
        if _HAS_FADVISE:
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
    return h.hexdigest()[:16]


_compute_file_sha16 = compute_file_sha16


def sha16_cached_or_background(
    path: str | Path,
    index_dir: str | Path,
    *,
    sync_max_bytes: int = _SYNC_HASH_MAX_BYTES,
) -> tuple[str | None, bool]:
    """Look up a file's SHA-16 in `_sha_index.json` without stalling HTTP threads.

    Returns `(sha16, is_hashing)`:
    - Cache hit -> `(sha16, False)` in <1 ms.
    - Cache miss and file size <= *sync_max_bytes* -> computes synchronously,
      stores in `_sha_index.json`, and returns `(sha16, False)`.
    - Cache miss and file size > *sync_max_bytes* -> spawns at most one
      background daemon thread per `(realpath, size, mtime_ns)` (singleflight)
      and immediately returns `(None, True)`.
    """
    sig = file_stat_sig(path)
    if sig is None:
        return None, False
    hit = lookup_sha_index(read_sha_index(index_dir), sig)
    if hit is not None:
        return hit, False
    real, size, _ = sig
    if size <= sync_max_bytes:
        try:
            sha = _compute_file_sha16(real)
        except OSError:
            return None, False
        record_sha_index(index_dir, sig, sha)
        return sha, False

    idx_path = Path(index_dir)
    with _BG_HASH_LOCK:
        if sig in _BG_HASH_INFLIGHT:
            return None, True
        _BG_HASH_INFLIGHT.add(sig)

    def _worker() -> None:
        try:
            sha = _compute_file_sha16(real)
            record_sha_index(idx_path, sig, sha)
        except OSError:
            pass
        finally:
            with _BG_HASH_LOCK:
                _BG_HASH_INFLIGHT.discard(sig)

    t = threading.Thread(target=_worker, name="dq-bg-sha", daemon=True)
    t.start()
    return None, True


# ---------------------------------------------------------------------------
# Shared Torch-free Hessian bundle key & prompt-coverage helpers
# ---------------------------------------------------------------------------
def prompt_hash16(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()[:16]


def prompt_hashes_for_buckets(
    prompts: list[str],
    buckets: list[tuple[int, int]] | None = None,
) -> list[str]:
    """Per-prompt cache hashes, binding `(w, h)` when multi-bucket sampling is active.

    Single-bucket runs keep plain `prompt_hash16(p)` for 100% compatibility with
    existing bundles. Multi-bucket runs include each prompt's assigned `(w, h)` so
    reordering/inserting prompts cannot silently reuse Hessians from another size.
    """
    if not buckets or len(buckets) <= 1:
        return [prompt_hash16(p) for p in prompts]
    out: list[str] = []
    for idx, p in enumerate(prompts):
        w, h = bucket_for_prompt(buckets, idx)
        out.append(prompt_hash16(f"{w}x{h}\n{p}"))
    return out


def prompts_hash16(prompts: list[str]) -> str:
    """Hash of a prompt list, as the exact Hessian bundle key uses it."""
    return hashlib.sha256("\n".join(prompts).encode()).hexdigest()[:16]


def hashes_hash16(hashes: list[str]) -> str:
    """Hash of a per-prompt hash list: a cumulative bundle's `prompts` field."""
    return hashlib.sha256("\n".join(hashes).encode()).hexdigest()[:16]


def covered_prompt_hashes(meta: dict[str, Any]) -> list[str] | None:
    """Return the per-prompt hash list recorded by a cumulative manifest, or None."""
    hashes = meta.get("prompt_hashes")
    if isinstance(hashes, list) and all(isinstance(h, str) for h in hashes):
        if meta.get("prompts") == hashes_hash16(hashes):
            return hashes
    return None


def missing_prompt_indices(covered_hashes: list[str], wanted: list[str]) -> list[int] | None:
    """Indices of *wanted* not covered by *covered_hashes*, or None if not a subset."""
    left = Counter(covered_hashes)
    missing: list[int] = []
    for i, h in enumerate(wanted):
        if left[h] > 0:
            left[h] -= 1
        else:
            missing.append(i)
    if any(left.values()):
        return None
    return missing


def shapes_signature16(shapes: dict[str, tuple[int, ...]]) -> str:
    blob = "\n".join(
        f"{layer}:{','.join(str(d) for d in dims)}" for layer, dims in sorted(shapes.items())
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def arch_hash16(
    base_shapes: dict[str, tuple[int, ...]],
    rules_version: str = BASE_RULES_VERSION,
) -> str:
    return hashlib.sha256(f"{rules_version}\n{shapes_signature16(base_shapes)}".encode()).hexdigest()[:16]


DEFAULT_ASPECT_RATIO = "1:1"
STANDARD_ASPECT_RATIOS = ("1:1", "2:3", "3:2", "4:3", "3:4", "16:9", "9:16")
_RATIO_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\s*$")


def _fmt_ratio_num(v: float) -> str:
    return str(int(v)) if v == int(v) else f"{v:g}"


def normalize_resolutions(value: Any) -> list[int]:
    """Normalize `calibration.resolution` (int >= 16 or list of ints >= 16) to a deduplicated list."""
    if isinstance(value, int) and not isinstance(value, bool):
        if value < 16:
            raise ValueError(f"calibration.resolution: expected an integer >= 16, got {value!r}")
        return [int(value)]
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("calibration.resolution: expected a non-empty list of integers >= 16")
        out: list[int] = []
        seen: set[int] = set()
        for item in value:
            if not isinstance(item, int) or isinstance(item, bool) or item < 16:
                raise ValueError(
                    f"calibration.resolution: expected integers >= 16, got {item!r} in {value!r}"
                )
            v = int(item)
            if v not in seen:
                seen.add(v)
                out.append(v)
        return out
    raise ValueError(
        f"calibration.resolution: expected an integer >= 16 or list of integers, got {value!r}"
    )


def parse_resolutions_arg(text: str) -> int | list[int]:
    """Parse CLI/UI resolution text (`'1024'` or `'1024,1536'`) into int or list[int]."""
    parts = [p.strip() for p in str(text or "").split(",") if p.strip()]
    if not parts:
        raise ValueError(f"calibration.resolution: expected an integer >= 16, got {text!r}")
    vals: list[int] = []
    for p in parts:
        try:
            v = int(p)
        except ValueError as exc:
            raise ValueError(
                f"calibration.resolution: expected integer(s) >= 16, got {text!r}"
            ) from exc
        vals.append(v)
    norm = normalize_resolutions(vals)
    return norm[0] if len(norm) == 1 else norm


def normalize_aspect_ratios(value: Any) -> list[str]:
    """Normalize `calibration.aspect_ratios` (None, string, or list of 'W:H') to canonical strings."""
    if value is None:
        return [DEFAULT_ASPECT_RATIO]
    items: list[Any]
    if isinstance(value, str):
        items = [p.strip() for p in value.split(",") if p.strip()]
        if not items:
            return [DEFAULT_ASPECT_RATIO]
    elif isinstance(value, (list, tuple)):
        if not value:
            return [DEFAULT_ASPECT_RATIO]
        items = list(value)
    else:
        raise ValueError(
            f"calibration.aspect_ratios: expected a list of 'W:H' strings (e.g. ['1:1', '2:3']), got {value!r}"
        )
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        if not isinstance(raw, str):
            raise ValueError(
                f"calibration.aspect_ratios: expected 'W:H' string, got {raw!r}"
            )
        m = _RATIO_RE.match(raw)
        if not m:
            raise ValueError(
                f"calibration.aspect_ratios: invalid ratio {raw!r} (expected 'W:H' like '1:1', '2:3', '3:2')"
            )
        a, b = float(m.group(1)), float(m.group(2))
        if not (math.isfinite(a) and math.isfinite(b) and a > 0.0 and b > 0.0):
            raise ValueError(f"calibration.aspect_ratios: ratio values must be > 0, got {raw!r}")
        canon = DEFAULT_ASPECT_RATIO if a == b else f"{_fmt_ratio_num(a)}:{_fmt_ratio_num(b)}"
        if canon not in seen:
            seen.add(canon)
            out.append(canon)
    return out or [DEFAULT_ASPECT_RATIO]


def parse_aspect_ratios_arg(text: str) -> list[str]:
    """Parse CLI/UI aspect ratio text (`'1:1,2:3,3:2'`) into canonical list[str]."""
    return normalize_aspect_ratios(str(text or ""))


DEFAULT_RESOLUTION_MULTIPLE = 64
VALID_RESOLUTION_MULTIPLES: tuple[int, ...] = (16, 32, 64)


def normalize_resolution_multiple(value: Any) -> int:
    """Validate and normalize pixel alignment multiple for resolution buckets (`16`, `32`, or `64`)."""
    if value is None or value == "":
        return DEFAULT_RESOLUTION_MULTIPLE
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return DEFAULT_RESOLUTION_MULTIPLE
        try:
            value = int(s)
        except ValueError:
            raise ValueError(
                f"resolution_multiple: expected one of {VALID_RESOLUTION_MULTIPLES}, got {value!r}"
            ) from None
    if isinstance(value, bool) or not isinstance(value, int) or value not in VALID_RESOLUTION_MULTIPLES:
        raise ValueError(
            f"resolution_multiple: expected one of {VALID_RESOLUTION_MULTIPLES}, got {value!r}"
        )
    return int(value)


def resolution_buckets(
    resolution: Any,
    aspect_ratios: Any = None,
    *,
    multiple: int | None = None,
) -> list[tuple[int, int]]:
    """Expand `(resolution, aspect_ratios)` into deduplicated `(width, height)` pixel buckets.

    Square `1:1` preserves exact `(R, R)`. Non-square ratios preserve area `R^2`
    rounded to *multiple* px alignment (default 64px; 16px for synthetic resolutions < 128).
    """
    res_list = normalize_resolutions(resolution)
    rat_list = normalize_aspect_ratios(aspect_ratios)
    mult = normalize_resolution_multiple(multiple)
    buckets: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for r in res_list:
        step = mult if r >= 128 else min(mult, 16)
        for ratio in rat_list:
            m = _RATIO_RE.match(ratio)
            assert m is not None
            a, b = float(m.group(1)), float(m.group(2))
            if a == b:
                wh = (r, r)
            else:
                scale = math.sqrt(a / b)
                w = max(step, int(round((r * scale) / step)) * step)
                h = max(step, int(round((r / scale) / step)) * step)
                wh = (w, h)
            if wh not in seen:
                seen.add(wh)
                buckets.append(wh)
    return buckets


def bucket_for_prompt(buckets: list[tuple[int, int]], index: int) -> tuple[int, int]:
    """Deterministic prefix-invariant bucket assignment for prompt `index`.

    Uses rotated round-robin `(index + index // B) % B` so every prefix
    (8 / 16 / 32 / 64) is evenly balanced across buckets, cumulative cache
    extensions preserve earlier prompt sizes, and 8-category prompt presets
    never lock onto a subset of buckets.
    """
    b = len(buckets)
    if b <= 1:
        return buckets[0]
    return buckets[(index + (index // b)) % b]


def bucket_counts(
    buckets: list[tuple[int, int]],
    n_prompts: int,
    *,
    indices: list[int] | None = None,
) -> list[tuple[tuple[int, int], int]]:
    """Count how many prompts land in each `(w, h)` bucket (preserving bucket order)."""
    counts: dict[tuple[int, int], int] = {wh: 0 for wh in buckets}
    idxs = indices if indices is not None else list(range(max(0, int(n_prompts))))
    for idx in idxs:
        wh = bucket_for_prompt(buckets, idx)
        counts[wh] = counts.get(wh, 0) + 1
    return [(wh, counts[wh]) for wh in buckets if counts[wh] > 0]


def canonical_resolution_key(
    resolution: Any,
    aspect_ratios: Any = None,
    *,
    multiple: int | None = None,
) -> str:
    """Stable cache-key token for `(resolution, aspect_ratios[, multiple])`.

    Single square resolution (`1024`, `['1:1']`) returns `'1024'` for 100%
    backward compatibility with existing Hessian / AWQ / input_amax caches.
    Non-default `multiple` (`16` or `32`) is encoded only when non-square ratios
    are active (since `1:1` buckets are unaffected by alignment).
    """
    res_list = normalize_resolutions(resolution)
    rat_list = normalize_aspect_ratios(aspect_ratios)
    mult = normalize_resolution_multiple(multiple)
    if len(res_list) == 1 and rat_list == [DEFAULT_ASPECT_RATIO]:
        return str(res_list[0])
    res_s = ",".join(str(r) for r in res_list)
    rat_s = ",".join(rat_list)
    has_non_square = any(r != DEFAULT_ASPECT_RATIO for r in rat_list)
    suffix = f"%{mult}" if (has_non_square and mult != DEFAULT_RESOLUTION_MULTIPLE) else ""
    return f"{res_s}@{rat_s}{suffix}"


def format_resolution_display(
    resolution: Any,
    aspect_ratios: Any = None,
    *,
    multiple: int | None = None,
) -> str:
    """Human-readable summary string for logs and UI."""
    res_list = normalize_resolutions(resolution)
    rat_list = normalize_aspect_ratios(aspect_ratios)
    mult = normalize_resolution_multiple(multiple)
    res_s = ",".join(str(r) for r in res_list)
    if rat_list == [DEFAULT_ASPECT_RATIO]:
        return f"{res_s}px"
    m_tag = f", ×{mult}" if mult != DEFAULT_RESOLUTION_MULTIPLE else ""
    return f"{res_s}px ({', '.join(rat_list)}{m_tag})"


def effective_resolution_stats(
    resolution: Any,
    aspect_ratios: Any = None,
    *,
    multiple: int | None = None,
) -> tuple[int, int, list[tuple[int, int]]]:
    """Return `(max_eff_res, mean_eff_res, buckets)` for memory and timing estimators."""
    buckets = resolution_buckets(resolution, aspect_ratios, multiple=multiple)
    areas = [w * h for w, h in buckets]
    max_eff = max(16, int(round(math.sqrt(max(areas)))))
    mean_eff = max(16, int(round(math.sqrt(sum(areas) / len(areas)))))
    return max_eff, mean_eff, buckets


def normalize_frames(value: Any) -> int | None:
    """Validate and normalize optional video frame count (`None` for images, int >= 2 for video)."""
    if value is None or value is False:
        return None
    if isinstance(value, str):
        s = value.strip().lower()
        if not s or s in ("none", "null", "0", "1", "image", "off"):
            return None
        try:
            value = int(s)
        except ValueError:
            raise ValueError(
                f"calibration.frames: expected an integer >= 2 (or null for images), got {value!r}"
            ) from None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"calibration.frames: expected an integer >= 2 (or null for images), got {value!r}"
        )
    if value in (0, 1):
        return None
    if value < 0:
        raise ValueError(f"calibration.frames: expected an integer >= 2 (or null for images), got {value!r}")
    return int(value)


def normalize_hessian_block(value: Any) -> int | str | None:
    """Validate and normalize `calibration.global.hessian_block`.

    Accepts:
    - `None`, `False`, `0`, `""`, or `"full"` for exact full KxK Hessians (`None`).
    - `"diag"`, `"1d"`, or `1` for SYRK-free 1-D diagonal Hessians (`"diag"`).
    - A positive integer multiple of 32 >= 32 (e.g. 64, 128, 256, 512) for
      block-diagonal Hessians (`int`).
    """
    if value is None or value is False:
        return None
    if isinstance(value, str):
        s = value.strip().lower()
        if not s or s in ("full", "none", "null", "0", "off", "false"):
            return None
        if s in ("diag", "1d", "1"):
            return "diag"
        try:
            value = int(s)
        except ValueError:
            raise ValueError(
                f"calibration.global.hessian_block: expected null/'full', 'diag', or a multiple of 32 >= 32 "
                f"(e.g. 256, 128, 512), got {value!r}"
            ) from None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"calibration.global.hessian_block: expected null, 'diag', or an integer multiple of 32 >= 32, "
            f"got {value!r}"
        )
    if value == 0:
        return None
    if value == 1:
        return "diag"
    if value < 32 or value % 32 != 0:
        raise ValueError(
            f"calibration.global.hessian_block: expected null, 'diag', or a multiple of 32 >= 32 "
            f"(e.g. 256, 128, 512), got {value!r}"
        )
    return int(value)


def hessian_settings_parts(
    source_sha: str,
    arch: str,
    clip_rec: dict[str, Any] | None,
    steps: int,
    resolution: int | list[int] | str,
    cfg_val: float,
    seed: int,
    sampler: str,
    scheduler: str,
    negative: str,
    compute_dtype: str = "auto",
    aspect_ratios: list[str] | str | None = None,
    hessian_block: int | None = None,
    frames: int | None = None,
    resolution_multiple: int | None = None,
) -> list[str]:
    """Canonical prompt-free Hessian settings tuple shared by core PTQ and WebUI."""
    clip = clip_rec or {}
    res_key = (
        resolution
        if isinstance(resolution, str) and "@" in resolution
        else canonical_resolution_key(
            parse_resolutions_arg(resolution) if isinstance(resolution, str) else resolution,
            aspect_ratios,
            multiple=resolution_multiple,
        )
    )
    parts = [
        str(source_sha),
        str(arch),
        str(clip.get("sha256_16") or clip.get("name") or "-"),
        str(clip.get("type") or "-"),
        str(int(steps)),
        res_key,
        str(float(cfg_val)),
        str(int(seed)),
        str(sampler),
        str(scheduler),
        str(negative or ""),
    ]
    if compute_dtype and compute_dtype != "auto":
        parts.append(f"compute={compute_dtype}")
    hb = normalize_hessian_block(hessian_block)
    if hb is not None:
        parts.append(f"hblock={hb}")
    nf = normalize_frames(frames)
    if nf is not None:
        parts.append(f"frames={nf}")
    return parts


def hessian_settings_parts_from_dict(record: dict[str, Any]) -> list[str]:
    """Build canonical settings parts from a bundle identity or manifest dict."""
    src = record["source"]
    src_sha = src["sha256_16"] if isinstance(src, dict) else str(src)
    if not src_sha:
        raise KeyError("source.sha256_16")
    clip = record.get("clip")
    return hessian_settings_parts(
        src_sha,
        record["arch"],
        clip if isinstance(clip, dict) else None,
        int(record["steps"]),
        record["resolution"],
        float(record["cfg"]),
        int(record["seed"]),
        str(record["sampler"]),
        str(record["scheduler"]),
        str(record.get("negative", "") or ""),
        str(record.get("compute_dtype") or "auto"),
        aspect_ratios=record.get("aspect_ratios"),
        hessian_block=record.get("hessian_block"),
        frames=record.get("frames"),
        resolution_multiple=record.get("resolution_multiple"),
    )


def hessian_settings_key(parts: list[str]) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]


def hessian_exact_key(parts: list[str], prompts_hash: str) -> str:
    return hashlib.sha256("|".join(parts + [prompts_hash]).encode()).hexdigest()[:12]


def hessian_settings_key_from_manifest(meta: dict[str, Any]) -> str | None:
    """Return the prompt-free settings key implied by a bundle manifest, or None."""
    try:
        parts = hessian_settings_parts_from_dict(meta)
    except (KeyError, TypeError, ValueError):
        return None
    return hessian_settings_key(parts)


def cover_prompt_bundles(
    candidates: list[tuple[Any, list[str]]],
    run_hashes: list[str],
) -> tuple[list[tuple[Any, list[int]]], list[int]]:
    """Greedily pick disjoint bundles covering as many of *run_hashes* as possible."""
    remaining = Counter(run_hashes)
    uncovered = list(range(len(run_hashes)))
    pool = []
    for path, hashes in candidates:
        need = Counter(hashes)
        if all(need[h] <= remaining[h] for h in need):
            pool.append((path, hashes, need))
    picked: list[tuple[Any, list[int]]] = []
    while pool:
        best = None
        for i, (_path, hashes, need) in enumerate(pool):
            if all(need[h] <= remaining[h] for h in need):
                if best is None or len(hashes) > len(pool[best][1]):
                    best = i
        if best is None:
            break
        path, hashes, need = pool.pop(best)
        available = list(uncovered)
        idxs = []
        for h in hashes:
            j = next(k for k, u in enumerate(available) if run_hashes[u] == h)
            idxs.append(available.pop(j))
        picked.append((path, sorted(idxs)))
        for h, c in need.items():
            remaining[h] -= c
        uncovered = available
    return picked, sorted(uncovered)
