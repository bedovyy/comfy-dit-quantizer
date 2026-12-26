"""Zero-torch safetensors metadata, quantization sidecar constants, and SHA-256 index.

Pure standard library (no torch, no internal `ditquant` imports) so every layer
of `ditquant/`, `tools/`, and `webui/` can share a single canonical header
reader, sidecar suffix table, and `(realpath, size, mtime_ns) -> sha16` disk
cache without breaking zero-torch startup or `import-linter` contracts.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import threading
from collections import Counter
from pathlib import Path
from typing import Any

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
    """Resolve the shared `_sha_index.json` directory without creating unwanted paths.

    Order:
    1. `DITQUANT_COMPARE_CACHE_DIR` (explicit override / set by WebUI subprocesses)
    2. `<DITQUANT_WORK_DIR>/compare_cache`
    3. `<repo_root>/output/compare_cache` if it already exists (skipped under pytest)
    """
    env_cc = os.environ.get("DITQUANT_COMPARE_CACHE_DIR", "").strip()
    if env_cc:
        return Path(env_cc).expanduser()
    env_work = os.environ.get("DITQUANT_WORK_DIR", "").strip()
    if env_work:
        return Path(env_work).expanduser() / "compare_cache"
    if "PYTEST_CURRENT_TEST" not in os.environ:
        cand = Path(__file__).resolve().parent.parent / "output" / "compare_cache"
        if cand.is_dir():
            return cand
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


def hessian_settings_parts(
    source_sha: str,
    arch: str,
    clip_rec: dict[str, Any] | None,
    steps: int,
    resolution: int,
    cfg_val: float,
    seed: int,
    sampler: str,
    scheduler: str,
    negative: str,
    compute_dtype: str = "auto",
) -> list[str]:
    """Canonical prompt-free Hessian settings tuple shared by core PTQ and WebUI."""
    clip = clip_rec or {}
    parts = [
        str(source_sha),
        str(arch),
        str(clip.get("sha256_16") or clip.get("name") or "-"),
        str(clip.get("type") or "-"),
        str(int(steps)),
        str(int(resolution)),
        str(float(cfg_val)),
        str(int(seed)),
        str(sampler),
        str(scheduler),
        str(negative or ""),
    ]
    if compute_dtype and compute_dtype != "auto":
        parts.append(f"compute={compute_dtype}")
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
        int(record["resolution"]),
        float(record["cfg"]),
        int(record["seed"]),
        str(record["sampler"]),
        str(record["scheduler"]),
        str(record.get("negative", "") or ""),
        str(record.get("compute_dtype") or "auto"),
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
