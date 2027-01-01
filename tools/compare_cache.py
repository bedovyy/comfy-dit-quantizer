"""Content-addressed shared cache & logical refcount GC for `compare_latents.py`.

Layout under `<cache_dir>` (WebUI default: `output/compare_cache`):

    <cache_dir>/
    └── <model_sha16>/
        ├── meta.json                             # {sha16, name, size_bytes, last_seen, samples: {key: {...}}}
        ├── latents/
        │   └── <sample_key>.safetensors          # final step in fp32 (all steps when requested)
        └── images/
            └── <vae_id>__<sample_key>__sNNN.{png,webp}  # decoded image shared across runs

Design goals:
- Zero torch imports at module load time so `webui/bridge.py` and `webui/server.py`
  can inspect cache state, compute refcounts, and prune unused files instantly.
- Content-addressed keys (`file_sha16` for checkpoints, canonical SHA-256 for
  sample prompt+params+CLIP, separate `vae_id` on images) eliminate stale hits
  while letting VAE changes still reuse cached latents.
- Logical reference counting scans `results/*.json` (`cache_refs` and
  `images_storage == "cache"`) so deleting a run never breaks images used by
  other saved runs, while orphan cache files can be optionally deleted together
  or pruned later from the Cache Manager.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import statistics
import struct
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any

try:
    import fcntl as _fcntl
except ImportError:  # Windows
    _fcntl = None

from ditquant.safetensors_meta import (
    file_stat_sig as _file_stat_sig,
)
from ditquant.safetensors_meta import (
    lookup_sha_index as _lookup_sha_index,
)
from ditquant.safetensors_meta import (
    read_sha_index as _read_sha_index,
)
from ditquant.safetensors_meta import (
    write_sha_index as _write_sha_index,
)

_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.Lock] = {}


@contextmanager
def _advisory_file_lock(lock_path: Path):
    """Serialize read-modify-write cache mutations across threads and (POSIX) processes."""
    key = str(lock_path.resolve())
    with _PATH_LOCKS_GUARD:
        tlock = _PATH_LOCKS.get(key)
        if tlock is None:
            tlock = threading.Lock()
            _PATH_LOCKS[key] = tlock
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with tlock:
        if _fcntl is None:
            yield
            return
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX)
            try:
                yield
            finally:
                _fcntl.flock(fd, _fcntl.LOCK_UN)
        finally:
            os.close(fd)

_STEP_KEY_RE = re.compile(r"^s(\d+)$")
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._-]{4,64}$")
_SHA16_RE = re.compile(r"^[0-9a-f]{16}$")
_SHA_INDEX_NAME = "_sha_index.json"

WEBP_ENV = "DITQUANT_COMPARE_WEBP"
IMAGE_EXTS: tuple[str, ...] = (".png", ".webp")
VIDEO_EXTS: tuple[str, ...] = (".mp4",)
MEDIA_EXTS: tuple[str, ...] = IMAGE_EXTS + VIDEO_EXTS


def use_webp_images() -> bool:
    """Return True when `DITQUANT_COMPARE_WEBP` opts into lossless WebP output (default: PNG)."""
    return os.environ.get(WEBP_ENV, "").strip().lower() in ("1", "true", "yes")


def compare_image_ext() -> str:
    """Preferred extension for newly saved comparison images (`'.webp'` or `'.png'`)."""
    return ".webp" if use_webp_images() else ".png"


# ---------------------------------------------------------------------------
# Content-addressed cache keys & persistent stat-keyed SHA index (stdlib only)
# ---------------------------------------------------------------------------
def _mix_loader_id(base_sha16: str, loader: str | None) -> str:
    if not loader:
        return base_sha16
    return hashlib.sha256(f"{base_sha16}|loader={loader}".encode()).hexdigest()[:16]


def model_cache_id(
    path: str | Path,
    *,
    loader: str | None = None,
    cache_dir: Path | None = None,
) -> str:
    """Content identity of a checkpoint (16-hex SHA-256 via `ditquant.provenance`).

    When *cache_dir* is provided, consults `<cache_dir>/_sha_index.json` keyed
    by `(realpath, size, mtime_ns)` so repeat subprocess runs avoid re-hashing
    multi-gigabyte checkpoints while returning the exact same SHA-16.

    When a custom *loader* is active, mixes its canonical ID into the digest so
    the same file loaded with different loaders or overrides never collides;
    when *loader* is None/empty, returns the plain file SHA-16 for 100%
    backward compatibility with existing cache entries.
    """
    sig = _file_stat_sig(path) if cache_dir is not None else None
    index: dict[str, dict[str, Any]] | None = None
    if cache_dir is not None and sig is not None:
        index = _read_sha_index(cache_dir)
        hit = _lookup_sha_index(index, sig)
        if hit is not None:
            return _mix_loader_id(hit, loader)

    from ditquant.provenance import file_sha16

    base = file_sha16(path)
    if cache_dir is not None and sig is not None and index is not None:
        real, size, mtime_ns = sig
        index[real] = {"size": size, "mtime_ns": mtime_ns, "sha16": base}
        _write_sha_index(cache_dir, index)
    return _mix_loader_id(base, loader)


def resolve_model_cache_ids(
    cache_dir: Path,
    models: list[tuple[str, str]],
    *,
    loader_ids: dict[str, str] | None = None,
    log=None,
) -> dict[str, str]:
    """Batch-resolve model cache IDs using `<cache_dir>/_sha_index.json` + parallel cold hashing."""
    index = _read_sha_index(cache_dir)
    base_by_real: dict[str, str] = {}
    sigs_by_name: dict[str, tuple[str, int, int] | None] = {}
    misses: dict[str, tuple[str, int, int]] = {}  # real -> (path, size, mtime_ns)

    for name, path in models:
        sig = _file_stat_sig(path)
        sigs_by_name[name] = sig
        if sig is None:
            continue
        real, size, mtime_ns = sig
        if real in base_by_real or real in misses:
            continue
        hit = _lookup_sha_index(index, sig)
        if hit is not None:
            base_by_real[real] = hit
        else:
            misses[real] = (path, size, mtime_ns)

    if misses:
        from ditquant.provenance import file_sha16

        total_gb = sum(sz for _, sz, _ in misses.values()) / (1024 ** 3)
        sample_names = [Path(p).name for p, _, _ in list(misses.values())[:3]]
        tail = " ..." if len(misses) > 3 else ""
        if log is not None:
            log(f"[cache] hashing {len(misses)} checkpoint(s) ({total_gb:.1f} GiB): {', '.join(sample_names)}{tail}")
        t0 = time.perf_counter()
        if len(misses) == 1:
            real, (p, sz, mt) = next(iter(misses.items()))
            sha = file_sha16(p)
            base_by_real[real] = sha
            index[real] = {"size": sz, "mtime_ns": mt, "sha16": sha}
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(misses))) as pool:
                futs = {pool.submit(file_sha16, p): (real, sz, mt) for real, (p, sz, mt) in misses.items()}
                for fut, (real, sz, mt) in futs.items():
                    sha = fut.result()
                    base_by_real[real] = sha
                    index[real] = {"size": sz, "mtime_ns": mt, "sha16": sha}
        _write_sha_index(cache_dir, index)
        dt = time.perf_counter() - t0
        if log is not None and dt >= 0.5:
            log(f"[cache] hashed {len(misses)} checkpoint(s) in {dt:.1f}s")

    out: dict[str, str] = {}
    lmap = loader_ids or {}
    for name, path in models:
        sig = sigs_by_name.get(name)
        if sig is not None and sig[0] in base_by_real:
            base = base_by_real[sig[0]]
        else:
            from ditquant.provenance import file_sha16

            base = file_sha16(path)
        out[name] = _mix_loader_id(base, lmap.get(name))
    return out


def legacy_model_cache_id(name: str, path: str | None = None) -> str:
    """Deterministic fallback ID for migrated runs whose checkpoint was deleted."""
    payload = f"{name}|{path or ''}".encode()
    return "legacy-" + hashlib.sha256(payload).hexdigest()[:10]


def disambiguate_model_names(
    paths: Iterable[str | Path],
    *,
    reserved: Iterable[str] = (),
) -> list[str]:
    """Derive unique display names from checkpoint paths.

    Uses `Path(p).stem` when unique and not in `reserved`. Colliding stems
    progressively prepend parent directory names (`<parent>/<stem>`,
    `<grandparent>/<parent>/<stem>`, ...), falling back to `<name> #2` only
    when entries resolve to identical parent chains (e.g. comparing the same
    checkpoint under two different loaders).
    """
    path_list = [Path(p) for p in paths]
    if not path_list:
        return []
    reserved_set = set(reserved)
    stems: list[str] = []
    parents_of: list[tuple[str, ...]] = []
    for p in path_list:
        stems.append(p.stem)
        try:
            rp = p.resolve()
        except OSError:
            rp = p
        p_parts = tuple(
            part
            for part in reversed(rp.parent.parts)
            if part and part not in ("/", "\\") and not part.endswith(":\\") and not part.endswith(":")
        )
        parents_of.append(p_parts)

    depths = [0] * len(path_list)

    def _label(i: int) -> str:
        d = depths[i]
        if d <= 0:
            return stems[i]
        prefix = "/".join(reversed(parents_of[i][:d]))
        return f"{prefix}/{stems[i]}" if prefix else stems[i]

    while True:
        by_name: dict[str, list[int]] = {}
        for i in range(len(path_list)):
            by_name.setdefault(_label(i), []).append(i)
        changed = False
        for nm, idxs in by_name.items():
            in_reserved = nm in reserved_set
            if len(idxs) <= 1 and not in_reserved:
                continue
            # If every entry in a colliding group shares the exact same parent chain
            # (identical resolved path) and doesn't clash with `reserved`, prepending
            # parents cannot separate them; keep them short and let the #2 pass finish.
            if not in_reserved and len({parents_of[i] for i in idxs}) == 1:
                continue
            for i in idxs:
                if depths[i] < len(parents_of[i]):
                    depths[i] += 1
                    changed = True
        if not changed:
            break

    out: list[str] = []
    seen: set[str] = set(reserved_set)
    for i in range(len(path_list)):
        base = _label(i)
        cand = base
        n = 2
        while cand in seen:
            cand = f"{base} #{n}"
            n += 1
        seen.add(cand)
        out.append(cand)
    return out


def clip_cache_identity(clip_spec: dict | None) -> tuple[str, str]:
    """Return normalized `(clip_filename, clip_type)` for cache keying."""
    if not isinstance(clip_spec, dict):
        return "", ""
    raw_path = str(clip_spec.get("path") or "").strip()
    clip_name = Path(raw_path).name if raw_path else ""
    clip_type = str(clip_spec.get("type") or ("stable_diffusion" if clip_name else "")).strip()
    return clip_name, clip_type


def normalize_attention_key(attention: str | None) -> str | None:
    """Normalize an attention option for cache keying (`None` for default/SDPA)."""
    if not attention:
        return None
    val = str(attention).strip().lower()
    if val in ("default", "sdpa", "pytorch"):
        return None
    if val in ("ck", "ck_int8", "comfy_kitchen_int8"):
        return "ck"
    return val


def sample_cache_key(
    sample: dict,
    clip_spec: dict | None = None,
    *,
    attention: str | None = None,
) -> str:
    """12-hex-char SHA-256 of sampling parameters + prompt + CLIP + attention identity.

    Intentionally excludes `sample["name"]`: renaming a prompt entry without
    changing its text, seed, steps, cfg, sampler, resolution, CLIP, or attention still hits.
    """
    clip_name, clip_type = clip_cache_identity(clip_spec)
    sched = str(sample.get("scheduler") or "simple")
    canonical = {
        "prompt": str(sample.get("prompt") or ""),
        "negative": str(sample.get("negative") or ""),
        "seed": int(sample.get("seed", 0)),
        "steps": int(sample.get("steps", 8)),
        "cfg": round(float(sample.get("cfg", 1.0)), 6),
        "sampler": str(sample.get("sampler") or "euler"),
        "width": int(sample.get("width", 512)),
        "height": int(sample.get("height", 512)),
        "clip": clip_name,
        "clip_type": clip_type,
    }
    # Omit default "simple", default SDPA attention, and image frames<=1 to keep 100% cache compatibility.
    if sched and sched != "simple":
        canonical["scheduler"] = sched
    raw_frames = sample.get("frames")
    if raw_frames is not None:
        try:
            nf = int(raw_frames)
        except (TypeError, ValueError):
            nf = 0
        if nf >= 2:
            canonical["frames"] = nf
    attn_key = normalize_attention_key(attention)
    if attn_key:
        canonical["attention"] = attn_key
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def vae_cache_id(vae_spec: dict | None) -> str:
    """8-hex-char ID of the VAE filename (or `'novae'`)."""
    raw_path = str((vae_spec or {}).get("path") or "").strip() if isinstance(vae_spec, dict) else ""
    if not raw_path:
        return "novae"
    vae_name = Path(raw_path).name
    return hashlib.sha256(vae_name.encode("utf-8")).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Relative paths & containment
# ---------------------------------------------------------------------------
def normalize_cache_rel(rel: str) -> str | None:
    """Validate and normalize a cache-relative POSIX path, rejecting escapes."""
    s = str(rel or "").strip().replace("\\", "/")
    if not s or "\x00" in s or s.startswith("/") or len(s) > 1024:
        return None
    parts = PurePosixPath(s).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        return None
    return "/".join(parts)


def safe_cache_path(cache_dir: Path, rel: str) -> Path | None:
    """Resolve *rel* strictly inside *cache_dir*, or return None on escape."""
    norm = normalize_cache_rel(rel)
    if norm is None:
        return None
    try:
        base = cache_dir.resolve()
        target = (base / norm).resolve()
        target.relative_to(base)
        return target
    except (OSError, ValueError):
        return None


def latent_rel_path(model_id: str, sample_key: str) -> str:
    return f"{model_id}/latents/{sample_key}.safetensors"


def image_rel_path(
    model_id: str,
    vae_id: str,
    sample_key: str,
    step: int,
    *,
    frame_idx: int | None = None,
    ext: str | None = None,
) -> str:
    suffix = ext if ext is not None else compare_image_ext()
    if not suffix.startswith("."):
        suffix = "." + suffix
    ftag = f"__f{int(frame_idx):03d}" if frame_idx is not None else ""
    return f"{model_id}/images/{vae_id}__{sample_key}__s{int(step):03d}{ftag}{suffix}"


def find_cached_image_rel(
    cache_dir: Path,
    model_id: str,
    vae_id: str,
    sample_key: str,
    step: int,
    *,
    frame_idx: int | None = None,
) -> tuple[str | None, Path | None]:
    """Return `(rel, path)` for an existing valid cached image (`.webp` or `.png`), checking preferred format first."""
    pref = compare_image_ext()
    order = (pref, *(e for e in IMAGE_EXTS if e != pref))
    base = Path(cache_dir)
    for ext in order:
        rel = image_rel_path(model_id, vae_id, sample_key, step, frame_idx=frame_idx, ext=ext)
        cand = base / rel
        if is_valid_image_file(cand):
            return rel, cand
    return None, None


def video_rel_path(
    model_id: str,
    vae_id: str,
    sample_key: str,
    step: int,
    *,
    ext: str = ".mp4",
) -> str:
    suffix = ext if ext.startswith(".") else f".{ext}"
    return f"{model_id}/images/{vae_id}__{sample_key}__s{int(step):03d}{suffix}"


def is_valid_mp4_file(path: Path) -> bool:
    """Fast header check verifying an MP4 file exists and begins with an ISO BMFF `ftyp` box."""
    try:
        if not path.is_file() or path.stat().st_size < 64:
            return False
        with path.open("rb") as f:
            head = f.read(16)
        return len(head) >= 12 and head[4:8] == b"ftyp"
    except OSError:
        return False


def find_cached_video_rel(
    cache_dir: Path,
    model_id: str,
    vae_id: str,
    sample_key: str,
    step: int,
) -> tuple[str | None, Path | None]:
    """Return `(rel, path)` for an existing valid cached `.mp4` clip."""
    base = Path(cache_dir)
    for ext in VIDEO_EXTS:
        rel = video_rel_path(model_id, vae_id, sample_key, step, ext=ext)
        cand = base / rel
        if is_valid_mp4_file(cand):
            return rel, cand
    return None, None


def find_cached_image_frames(
    cache_dir: Path,
    model_id: str,
    vae_id: str,
    sample_key: str,
    step: int,
) -> list[tuple[int, str, Path]]:
    """Return sorted `[(frame_idx, rel, path), ...]` for cached multi-frame video images of one step."""
    img_dir = Path(cache_dir) / model_id / "images"
    if not img_dir.is_dir():
        return []
    prefix = f"{vae_id}__{sample_key}__s{int(step):03d}__f"
    pref = compare_image_ext()
    by_frame: dict[int, tuple[str, Path, bool]] = {}
    for cand in img_dir.iterdir():
        name = cand.name
        if not name.startswith(prefix):
            continue
        ext = cand.suffix.lower()
        if ext not in IMAGE_EXTS:
            continue
        idx_str = name[len(prefix) : -len(ext)]
        if not idx_str.isdigit():
            continue
        if not is_valid_image_file(cand):
            continue
        fidx = int(idx_str)
        is_pref = ext == pref
        prev = by_frame.get(fidx)
        if prev is None or (is_pref and not prev[2]):
            by_frame[fidx] = (f"{model_id}/images/{name}", cand, is_pref)
    return [(fidx, rel, path) for fidx, (rel, path, _) in sorted(by_frame.items())]


def meta_file_path(cache_dir: Path, model_id: str) -> Path:
    return Path(cache_dir) / model_id / "meta.json"


# ---------------------------------------------------------------------------
# Per-model metadata & timing restoration
# ---------------------------------------------------------------------------
def read_model_meta(cache_dir: Path, model_id: str) -> dict[str, Any]:
    p = meta_file_path(cache_dir, model_id)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def update_model_meta(
    cache_dir: Path,
    model_id: str,
    *,
    name: str | None = None,
    size_bytes: int | None = None,
    loader: str | None = None,
    sample_timings: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Atomically merge and write `<cache_dir>/<model_id>/meta.json`."""
    p = meta_file_path(cache_dir, model_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    with _advisory_file_lock(p.with_name(".meta.json.lock")):
        meta = read_model_meta(cache_dir, model_id)
        meta["sha16"] = model_id
        if name:
            meta["name"] = str(name)
        if size_bytes is not None:
            meta["size_bytes"] = int(size_bytes)
        if loader:
            meta["loader"] = str(loader)
        meta["last_seen"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        samples = meta.get("samples")
        if not isinstance(samples, dict):
            samples = {}
        if sample_timings:
            for skey, info in sample_timings.items():
                if isinstance(info, dict):
                    samples[str(skey)] = dict(info)
        meta["samples"] = samples
        tmp = p.with_name(f".meta.json.tmp.{os.getpid()}.{threading.get_ident()}")
        try:
            tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, p)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    return meta


def build_timing_summary(
    records: list[tuple[str, float, int, bool]],
    *,
    cached: bool = False,
) -> tuple[dict[str, Any] | None, float | None]:
    """Build the standard `timing[model]` dict from `(sample_name, sec, steps, is_warmup)` rows."""
    valid = [(sn, float(sec), int(st), bool(wu)) for sn, sec, st, wu in records if sec is not None and sec > 0]
    if not valid:
        return None, None
    per_sample = {sn: round(sec, 3) for sn, sec, _, _ in valid}
    all_times = [sec for _, sec, _, _ in valid]
    non_wu = [(sn, sec, st) for sn, sec, st, wu in valid if not wu]
    wu_entries = [(sn, sec) for sn, sec, _, wu in valid if wu]
    if non_wu:
        steady_times = [sec for _, sec, _ in non_wu]
        steady_steps = sum(st for _, _, st in non_wu)
    elif len(valid) >= 2:
        steady_times = [sec for _, sec, _, _ in valid[1:]]
        steady_steps = sum(st for _, _, st, _ in valid[1:])
    else:
        steady_times = all_times
        steady_steps = sum(st for _, _, st, _ in valid)
    steady_total = sum(steady_times)
    steady_mean = steady_total / max(1, len(steady_times))
    steady_med = statistics.median(steady_times) if steady_times else 0.0
    it_per_sec = (steady_steps / steady_total) if steady_total > 0 else 0.0
    warmup_sec = round(wu_entries[0][1], 3) if wu_entries else (round(all_times[0], 3) if all_times else None)
    warmup_sample = wu_entries[0][0] if wu_entries else (valid[0][0] if valid else None)
    summary: dict[str, Any] = {
        "mean_sec": round(sum(all_times) / max(1, len(all_times)), 3),
        "steady_mean_sec": round(steady_mean, 3),
        "steady_median_sec": round(steady_med, 3),
        "warmup_sec": warmup_sec,
        "warmup_sample": warmup_sample,
        "steady_it_per_sec": round(it_per_sec, 2),
        "n_samples": len(valid),
        "per_sample": per_sample,
    }
    if cached:
        summary["cached"] = True
    return summary, round(steady_mean, 3)


def lookup_cached_timing_records(
    meta: dict[str, Any],
    samples_with_keys: list[tuple[dict[str, Any], str]],
) -> list[tuple[str, float, int, bool]]:
    """Extract cached `(sample_name, sec, steps, warmup)` records from *meta*."""
    stored = meta.get("samples") if isinstance(meta.get("samples"), dict) else {}
    out: list[tuple[str, float, int, bool]] = []
    for s, skey in samples_with_keys:
        entry = stored.get(skey)
        if not isinstance(entry, dict):
            continue
        sec = entry.get("sec")
        if sec is None:
            continue
        try:
            sec_f = float(sec)
        except (TypeError, ValueError):
            continue
        if sec_f <= 0:
            continue
        steps = int(entry.get("steps") or s.get("steps") or 1)
        out.append((str(s["name"]), sec_f, steps, bool(entry.get("warmup", False))))
    return out


# ---------------------------------------------------------------------------
# Latent & image tensor I/O (lazy torch / safetensors / PIL imports)
# ---------------------------------------------------------------------------
def load_cached_latents(
    cache_dir: Path,
    model_id: str,
    sample_key: str,
    *,
    need_all_steps: bool = False,
    expected_steps: int | None = None,
) -> dict[int, Any] | None:
    """Load cached latent tensor(s) as `{step: cpu_fp32_tensor_or_nested}`, or None on miss."""
    rel = latent_rel_path(model_id, sample_key)
    p = safe_cache_path(cache_dir, rel)
    if p is None or not p.is_file():
        return None
    try:
        from safetensors.torch import load_file

        from ditquant.ptq.latents import unpack_step_tensors

        raw = load_file(str(p), device="cpu")
        out = unpack_step_tensors(raw)
    except Exception:
        return None
    if not out:
        return None
    if need_all_steps and expected_steps and len(out) < int(expected_steps):
        return None
    return out


def save_cached_latents(
    cache_dir: Path,
    model_id: str,
    sample_key: str,
    steps_dict: dict[int, Any],
    *,
    keep_all_steps: bool = False,
) -> tuple[str, Path]:
    """Atomically save sample latent(s) to `<cache_dir>/<model_id>/latents/<sample_key>.safetensors`.

    Always writes the final step in `fp32` (~1 MiB at 1024px) for exact latent
    metric fidelity; earlier steps are stored in `fp16` only when
    `keep_all_steps=True` (or preserved if an existing file already held them).
    Multi-stream `NestedTensor` latents serialize their streams cleanly via
    `ditquant.ptq.latents.pack_step_tensors`.
    """
    import torch
    from safetensors.torch import load_file, save_file

    from ditquant.ptq.latents import pack_step_tensors, step_key_number

    rel = latent_rel_path(model_id, sample_key)
    dest = Path(cache_dir) / rel
    dest.parent.mkdir(parents=True, exist_ok=True)

    last_step = max(steps_dict)
    with _advisory_file_lock(dest.with_name(f".{dest.name}.lock")):
        tensors: dict[str, Any] = {}
        if keep_all_steps:
            for st in sorted(steps_dict):
                dt = torch.float32 if st == last_step else torch.float16
                tensors.update(pack_step_tensors(st, steps_dict[st], dt))
        else:
            # Preserve any previously cached intermediate steps instead of downgrading.
            if dest.is_file():
                try:
                    existing = load_file(str(dest), device="cpu")
                    for k, v in existing.items():
                        st_num = step_key_number(k)
                        if st_num is not None and st_num != last_step:
                            tensors[k] = v.contiguous()
                except Exception:
                    tensors.clear()
            tensors.update(pack_step_tensors(last_step, steps_dict[last_step], torch.float32))

        tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        try:
            save_file(tensors, str(tmp))
            os.replace(tmp, dest)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    return rel, dest


_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_PNG_IEND = b"IEND\xae\x42\x60\x82"
_WEBP_CHUNKS = (b"VP8 ", b"VP8L", b"VP8X")


def is_valid_image_file(path: Path) -> bool:
    """Fast structural PNG/WebP check without decoding pixels.

    Catches 0-byte or mid-write truncated files left behind by interrupted runs
    in a few microseconds while keeping this module stdlib-only.
    """
    ext = path.suffix.lower()
    if ext not in IMAGE_EXTS:
        return False
    try:
        st = path.stat()
        if not path.is_file():
            return False
        if ext == ".png":
            if st.st_size < 33:
                return False
            with path.open("rb") as f:
                if f.read(8) != _PNG_SIG:
                    return False
                tail_len = min(st.st_size, 64)
                f.seek(-tail_len, os.SEEK_END)
                return _PNG_IEND in f.read(tail_len)
        # WebP: RIFF header (12 bytes) + chunk FourCC (4 bytes) + chunk size (4 bytes)
        if st.st_size < 20:
            return False
        with path.open("rb") as f:
            head = f.read(16)
        if len(head) < 16 or head[:4] != b"RIFF" or head[8:12] != b"WEBP" or head[12:16] not in _WEBP_CHUNKS:
            return False
        riff_size = struct.unpack("<I", head[4:8])[0]
        return riff_size >= 12 and (riff_size + 8 == st.st_size)
    except OSError:
        return False


# Backward-compatible alias for callers/tests importing the original name.
is_valid_png_file = is_valid_image_file


def load_image_tensor(path: Path, device) -> Any:
    """Load a cached RGB image (PNG or WebP) to `[1, 3, H, W]` `float32` in `[0, 1]` on *device*."""
    import numpy as np
    import torch
    from PIL import Image

    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    t = torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0)
    return t.to(device=device, dtype=torch.float32, non_blocking=True).div_(255.0)


def load_image_stack(paths: list[Path], device) -> Any:
    """Load one or more cached RGB frames into a batched `[K, 3, H, W]` `float32` tensor on *device*."""
    import torch

    if len(paths) == 1:
        return load_image_tensor(paths[0], device)
    return torch.cat([load_image_tensor(p, device) for p in paths], dim=0)


load_png_tensor = load_image_tensor


# ---------------------------------------------------------------------------
# Logical reference counting & cache inspection / GC (stdlib only)
# ---------------------------------------------------------------------------
def extract_result_cache_refs(obj: dict[str, Any]) -> set[str]:
    """Return all cache-relative file paths referenced by one saved result JSON."""
    refs: set[str] = set()
    raw_refs = obj.get("cache_refs")
    if isinstance(raw_refs, list):
        for item in raw_refs:
            norm = normalize_cache_rel(str(item))
            if norm:
                refs.add(norm)
    if obj.get("images_storage") == "cache" and isinstance(obj.get("images"), dict):
        for by_sample in obj["images"].values():
            if not isinstance(by_sample, dict):
                continue
            for files in by_sample.values():
                if not isinstance(files, list):
                    continue
                for fn in files:
                    norm = normalize_cache_rel(str(fn))
                    if norm:
                        refs.add(norm)
    if obj.get("images_storage") == "cache" and isinstance(obj.get("videos"), dict):
        for by_sample in obj["videos"].values():
            if not isinstance(by_sample, dict):
                continue
            for meta in by_sample.values():
                fn = meta.get("file") if isinstance(meta, dict) else meta
                if isinstance(fn, str):
                    norm = normalize_cache_rel(fn)
                    if norm:
                        refs.add(norm)
    return refs


def iter_result_files(results_dir: Path) -> list[tuple[str, Path]]:
    """Return `(run_name, json_path)` for all saved compare results."""
    base = Path(results_dir)
    if not base.is_dir():
        return []
    entries: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for f in sorted(base.glob("*.json"), key=lambda q: q.name, reverse=True):
        entries.append((f.stem, f))
        seen.add(f.stem)
    for d in sorted(base.iterdir(), key=lambda q: q.name, reverse=True):
        if d.is_dir() and d.name not in seen and (d / "results.json").is_file():
            entries.append((d.name, d / "results.json"))
    return entries


def collect_results_refs(
    results_dir: Path,
    *,
    exclude_runs: Iterable[str] = (),
) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, set[str]]]:
    """Scan saved results and return `(run_to_refs, file_to_runs, model_to_runs)`.

    *file_to_runs* and *model_to_runs* exclude any run names in *exclude_runs*.
    """
    excluded = {str(r).strip() for r in exclude_runs if str(r).strip()}
    run_to_refs: dict[str, set[str]] = {}
    file_to_runs: dict[str, set[str]] = {}
    model_to_runs: dict[str, set[str]] = {}
    for run_name, path in iter_result_files(results_dir):
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(obj, dict):
            continue
        refs = extract_result_cache_refs(obj)
        run_to_refs[run_name] = refs
        if run_name in excluded:
            continue
        for rel in refs:
            file_to_runs.setdefault(rel, set()).add(run_name)
            model_id = rel.split("/", 1)[0]
            model_to_runs.setdefault(model_id, set()).add(run_name)
    return run_to_refs, file_to_runs, model_to_runs


def preview_delete_orphans(
    results_dir: Path,
    cache_dir: Path,
    run_names: Iterable[str],
) -> dict[str, Any]:
    """Compute cache files that drop to `refcount == 0` if *run_names* are deleted."""
    targets = {str(n).strip() for n in run_names if str(n).strip()}
    run_to_refs, remaining_files, remaining_models = collect_results_refs(
        results_dir, exclude_runs=targets
    )
    target_refs: set[str] = set()
    for name in targets:
        target_refs |= run_to_refs.get(name, set())

    orphan_candidates = sorted(target_refs - set(remaining_files.keys()))
    orphan_existing: list[str] = []
    total_bytes = 0
    latent_count = 0
    image_count = 0
    touched_models: set[str] = set()

    base = Path(cache_dir)
    for rel in orphan_candidates:
        p = safe_cache_path(base, rel)
        if p is None or not p.is_file():
            continue
        try:
            sz = int(p.stat().st_size)
        except OSError:
            continue
        orphan_existing.append(rel)
        total_bytes += sz
        parts = rel.split("/")
        if len(parts) >= 2:
            touched_models.add(parts[0])
            if parts[1] == "latents":
                latent_count += 1
            elif parts[1] == "images":
                image_count += 1

    orphan_models = sorted(m for m in touched_models if m not in remaining_models)
    return {
        "orphan_files": orphan_existing,
        "orphan_count": len(orphan_existing),
        "orphan_bytes": total_bytes,
        "latent_count": latent_count,
        "image_count": image_count,
        "orphan_models": orphan_models,
    }


def list_compare_cache(results_dir: Path, cache_dir: Path) -> dict[str, Any]:
    """Inspect `<cache_dir>` and report per-model sizes and reference counts."""
    base = Path(cache_dir)
    _, file_to_runs, model_to_runs = collect_results_refs(results_dir)
    models: list[dict[str, Any]] = []
    total_bytes = 0
    total_files = 0
    unused_bytes = 0
    unused_files = 0

    if base.is_dir():
        for entry in sorted(base.iterdir(), key=lambda p: p.name):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            model_id = entry.name
            meta = read_model_meta(base, model_id)
            lat_dir = entry / "latents"
            img_dir = entry / "images"

            lat_count = lat_bytes = 0
            img_count = img_bytes = 0
            mod_unused_files = mod_unused_bytes = 0
            latest_mtime = 0.0
            try:
                latest_mtime = float(entry.stat().st_mtime)
            except OSError:
                pass

            if lat_dir.is_dir():
                for f in lat_dir.glob("*.safetensors"):
                    if not f.is_file():
                        continue
                    try:
                        st = f.stat()
                    except OSError:
                        continue
                    sz = int(st.st_size)
                    lat_count += 1
                    lat_bytes += sz
                    latest_mtime = max(latest_mtime, float(st.st_mtime))
                    rel = f"{model_id}/latents/{f.name}"
                    if rel not in file_to_runs:
                        mod_unused_files += 1
                        mod_unused_bytes += sz

            if img_dir.is_dir():
                for f in img_dir.iterdir():
                    if not f.is_file() or f.suffix.lower() not in MEDIA_EXTS:
                        continue
                    try:
                        st = f.stat()
                    except OSError:
                        continue
                    sz = int(st.st_size)
                    img_count += 1
                    img_bytes += sz
                    latest_mtime = max(latest_mtime, float(st.st_mtime))
                    rel = f"{model_id}/images/{f.name}"
                    if rel not in file_to_runs:
                        mod_unused_files += 1
                        mod_unused_bytes += sz

            if lat_count == 0 and img_count == 0:
                continue

            mod_total = lat_bytes + img_bytes
            total_bytes += mod_total
            total_files += lat_count + img_count
            unused_bytes += mod_unused_bytes
            unused_files += mod_unused_files
            ref_runs = sorted(model_to_runs.get(model_id, set()))
            models.append({
                "sha16": model_id,
                "name": str(meta.get("name") or model_id),
                "size_bytes": meta.get("size_bytes"),
                "latent_count": lat_count,
                "latent_bytes": lat_bytes,
                "image_count": img_count,
                "image_bytes": img_bytes,
                "total_bytes": mod_total,
                "unused_files": mod_unused_files,
                "unused_bytes": mod_unused_bytes,
                "ref_count": len(ref_runs),
                "ref_runs": ref_runs,
                "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(latest_mtime)) if latest_mtime else "",
                "mtime_ts": latest_mtime,
            })

    models.sort(key=lambda m: m["mtime_ts"], reverse=True)
    for m in models:
        m.pop("mtime_ts", None)

    return {
        "dir": str(base),
        "count": len(models),
        "total_bytes": total_bytes,
        "total_files": total_files,
        "unused_bytes": unused_bytes,
        "unused_files": unused_files,
        "models": models,
    }


def _cleanup_empty_model_dir(model_dir: Path) -> bool:
    """Remove empty `latents/` / `images/` dirs, and remove `<model_id>/` if no cached files remain."""
    if not model_dir.is_dir():
        return False
    for sub_name in ("latents", "images"):
        sub = model_dir / sub_name
        if sub.is_dir():
            non_lock = [p for p in sub.iterdir() if not p.name.endswith(".lock")]
            if not non_lock:
                for leftover in list(sub.glob(".*.lock")):
                    try:
                        leftover.unlink(missing_ok=True)
                    except OSError:
                        pass
            try:
                if not any(sub.iterdir()):
                    sub.rmdir()
            except OSError:
                pass
    has_latents = (model_dir / "latents").is_dir() and any((model_dir / "latents").iterdir())
    has_images = (model_dir / "images").is_dir() and any((model_dir / "images").iterdir())
    if not has_latents and not has_images:
        try:
            shutil.rmtree(model_dir)
            return True
        except OSError:
            return False
    return False


def delete_compare_cache(
    results_dir: Path,
    cache_dir: Path,
    *,
    shas: Iterable[str] | None = None,
    rel_paths: Iterable[str] | None = None,
    prune_unused: bool = False,
    min_age_sec: float = 0.0,
) -> dict[str, Any]:
    """Delete selected models, specific orphan files, or all unreferenced cache files."""
    base = Path(cache_dir)
    deleted_files = 0
    deleted_models: list[str] = []
    freed_bytes = 0
    errors: list[str] = []
    touched_dirs: set[Path] = set()

    if rel_paths:
        for rel in rel_paths:
            p = safe_cache_path(base, str(rel))
            if p is None:
                errors.append(f"invalid cache path: {rel!r}")
                continue
            if not p.is_file():
                continue
            try:
                sz = int(p.stat().st_size)
                p.unlink()
                deleted_files += 1
                freed_bytes += sz
                parts = normalize_cache_rel(str(rel))
                if parts:
                    touched_dirs.add(base / parts.split("/", 1)[0])
            except OSError as exc:
                errors.append(f"{rel}: {exc}")

    if prune_unused and base.is_dir():
        _, file_to_runs, _ = collect_results_refs(results_dir)
        now = time.time()
        stale_cutoff = now - 3600.0
        min_mtime = (now - float(min_age_sec)) if min_age_sec > 0.0 else None
        for entry in sorted(base.iterdir(), key=lambda p: p.name):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            model_id = entry.name
            for sub_name, exts in (("latents", (".safetensors",)), ("images", MEDIA_EXTS)):
                sub = entry / sub_name
                if not sub.is_dir():
                    continue
                for f in sub.iterdir():
                    if not f.is_file() or f.suffix.lower() not in exts:
                        continue
                    rel = f"{model_id}/{sub_name}/{f.name}"
                    if rel in file_to_runs:
                        continue
                    try:
                        st = f.stat()
                        if min_mtime is not None and st.st_mtime > min_mtime:
                            continue
                        sz = int(st.st_size)
                        f.unlink()
                        deleted_files += 1
                        freed_bytes += sz
                        touched_dirs.add(entry)
                    except OSError as exc:
                        errors.append(f"{rel}: {exc}")
                # Sweep stale interrupted temp files (> 1h old) so empty dirs can clean up.
                for tmpf in sub.glob(".*.tmp.*"):
                    try:
                        st = tmpf.stat()
                        if tmpf.is_file() and st.st_mtime < stale_cutoff:
                            tmpf.unlink()
                            freed_bytes += int(st.st_size)
                    except OSError:
                        pass
            for tmpf in entry.glob(".*.tmp.*"):
                try:
                    st = tmpf.stat()
                    if tmpf.is_file() and st.st_mtime < stale_cutoff:
                        tmpf.unlink()
                        freed_bytes += int(st.st_size)
                except OSError:
                    pass
            # Also sweep stale empty model dirs with leftover meta.json
            touched_dirs.add(entry)

    if shas:
        for raw_sha in shas:
            model_id = str(raw_sha or "").strip()
            if not _MODEL_ID_RE.match(model_id):
                errors.append(f"invalid model cache id: {raw_sha!r}")
                continue
            target = safe_cache_path(base, model_id)
            if target is None or not target.is_dir() or target == base.resolve():
                errors.append(f"{model_id}: not found")
                continue
            dir_bytes = 0
            dir_files = 0
            for f in target.rglob("*"):
                if f.is_file():
                    try:
                        dir_bytes += int(f.stat().st_size)
                        if f.suffix.lower() in (".safetensors", *IMAGE_EXTS):
                            dir_files += 1
                    except OSError:
                        pass
            try:
                shutil.rmtree(target)
                deleted_models.append(model_id)
                deleted_files += dir_files
                freed_bytes += dir_bytes
                touched_dirs.discard(target)
            except OSError as exc:
                errors.append(f"{model_id}: {exc}")

    for mdir in sorted(touched_dirs):
        if _cleanup_empty_model_dir(mdir):
            if mdir.name not in deleted_models:
                deleted_models.append(mdir.name)

    return {
        "ok": len(errors) == 0,
        "deleted_files": deleted_files,
        "deleted_models": deleted_models,
        "freed_bytes": freed_bytes,
        "errors": errors,
    }
