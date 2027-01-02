"""Two-tier runtime estimation and self-calibrating local timing history.

Tier 1 (cold start): analytical estimates from checkpoint header sizes,
algorithm/mode complexity, cache-hit state, and GPU/VRAM offload profile.
Reported honestly as a range (confidence="rough").

Tier 2 (self-calibrating): records actual measured throughput (disk copy MB/s,
FP32 downcast MB/s, per-forward-step speed by model SHA / size class, PTQ
solver speed, and compare s/img) into `<work-dir>/timing_history.json` so
subsequent runs on the same machine narrow to tight calibrated estimates.

Stdlib-only at module load time (zero torch imports) so CLI `--help`,
`patch --dry-run`, and WebUI live previews stay sub-10 ms.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GIB = 1 << 30
MIB = 1 << 20

#: Threshold above which an operation is flagged as time-consuming in CLI/UI.
SLOW_MID_S = 30.0
SLOW_HIGH_S = 45.0
PATCH_CONFIRM_MID_S = 10.0
PATCH_CONFIRM_BYTES = 2 * GIB

_HISTORY_VERSION = 1
_EMA_ALPHA = 0.35


@dataclass(frozen=True)
class TimeStage:
    name: str
    label: str
    low_s: float
    mid_s: float
    high_s: float
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "low_s": round(self.low_s, 1),
            "mid_s": round(self.mid_s, 1),
            "high_s": round(self.high_s, 1),
            "display": format_range(self.low_s, self.high_s, self.mid_s),
            "detail": self.detail,
        }


@dataclass
class TimeEstimate:
    low_s: float
    mid_s: float
    high_s: float
    confidence: str = "rough"  # "calibrated" | "partial" | "rough"
    slow: bool = False
    confirm_save: bool = False
    source: str = "static heuristic"
    stages: list[TimeStage] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "low_s": round(self.low_s, 1),
            "mid_s": round(self.mid_s, 1),
            "high_s": round(self.high_s, 1),
            "display": format_range(self.low_s, self.high_s, self.mid_s, self.confidence),
            "confidence": self.confidence,
            "slow": bool(self.slow),
            "confirm_save": bool(self.confirm_save),
            "source": self.source,
            "stages": [s.as_dict() for s in self.stages],
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def format_duration(sec: float | None) -> str:
    """Compact human duration (e.g. '< 1s', '18s', '2m 10s', '1h 15m')."""
    if sec is None or not math.isfinite(sec) or sec < 0:
        return "–"
    if sec < 1.0:
        return "< 1s"
    s = int(round(sec))
    if s < 60:
        return f"{s}s"
    m, r = divmod(s, 60)
    if m < 60:
        return f"{m}m" if (m >= 10 or r == 0) else f"{m}m {r:02d}s"
    h, rm = divmod(m, 60)
    return f"{h}h" if rm == 0 else f"{h}h {rm:02d}m"


def format_range(
    low_s: float,
    high_s: float,
    mid_s: float | None = None,
    confidence: str = "rough",
) -> str:
    """Format an estimate range cleanly (tight single '~X' or honest '~A–B')."""
    lo = max(0.0, float(low_s))
    hi = max(lo, float(high_s))
    mid = float(mid_s) if mid_s is not None else 0.5 * (lo + hi)
    if hi < 1.5:
        return "< 1s"
    if confidence == "calibrated" and lo > 0 and (hi / lo) <= 1.55:
        return f"~{format_duration(mid)}"
    lo_s = format_duration(lo)
    hi_s = format_duration(hi)
    if lo_s == hi_s:
        return f"~{lo_s}"
    return f"~{lo_s}–{hi_s}"


def format_time_estimate(est: TimeEstimate) -> str:
    """One-line CLI summary mirroring `memory.format_estimate()`."""
    disp = format_range(est.low_s, est.high_s, est.mid_s, est.confidence)
    parts = [f"{s.name} {format_range(s.low_s, s.high_s, s.mid_s, est.confidence)}" for s in est.stages if s.mid_s >= 0.5]
    tail = f" ({', '.join(parts)})" if parts else ""
    tag = "" if est.confidence == "calibrated" else f" [{est.confidence}]"
    return f"time est: {disp}{tail}{tag}"


# ---------------------------------------------------------------------------
# Local timing history store (`<work-dir>/timing_history.json`)
# ---------------------------------------------------------------------------
def default_history_path(work_dir: str | Path | None = None) -> Path:
    """Resolve the persistent local timing history file (always Git-ignored)."""
    if work_dir is not None:
        return Path(work_dir).expanduser().resolve() / "timing_history.json"
    env_file = os.environ.get("DITQUANT_TIMING_FILE", "").strip()
    if env_file:
        return Path(env_file).expanduser().resolve()
    env_work = os.environ.get("DITQUANT_WORK_DIR", "").strip()
    if env_work:
        return Path(env_work).expanduser().resolve() / "timing_history.json"
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / "output" / "timing_history.json"


def _empty_history() -> dict[str, Any]:
    return {
        "version": _HISTORY_VERSION,
        "disk_io": {},
        "downcast_fp32": {},
        "forward_by_sha": {},
        "forward_by_bucket": {},
        "quant_solver": {},
        "compare_models": {},
    }


def load_history(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else default_history_path()
    if not p.is_file():
        return _empty_history()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return _empty_history()
    except (OSError, ValueError):
        return _empty_history()
    base = _empty_history()
    for k in base:
        if k == "version":
            continue
        val = raw.get(k)
        if isinstance(val, dict):
            base[k] = val
    return base


def _save_history(hist: dict[str, Any], path: str | Path | None = None) -> None:
    p = Path(path) if path is not None else default_history_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        # Cap dictionaries so the history file never grows unbounded.
        for sec in ("forward_by_sha", "compare_models"):
            d = hist.get(sec)
            if isinstance(d, dict) and len(d) > 128:
                keep = sorted(d.items(), key=lambda kv: float((kv[1] or {}).get("updated", 0)), reverse=True)[:96]
                hist[sec] = dict(keep)
        tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(hist, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        pass


def _ema_update(rec: dict[str, Any] | None, field_name: str, value: float) -> dict[str, Any]:
    out = dict(rec or {})
    n = int(out.get("count", 0))
    prev = out.get(field_name)
    if prev is None or n <= 0 or not math.isfinite(float(prev)):
        ema = float(value)
    else:
        alpha = min(0.5, max(_EMA_ALPHA, 1.0 / (n + 1)))
        ema = (1.0 - alpha) * float(prev) + alpha * float(value)
    out[field_name] = round(ema, 6)
    out["count"] = n + 1
    out["updated"] = int(time.time())
    return out


def _size_bucket(model_bytes: int) -> str:
    gb = max(0.0, float(model_bytes) / GIB)
    if gb < 3.0:
        return "xs_<3g"
    if gb < 7.0:
        return "sm_3_7g"
    if gb < 14.0:
        return "md_7_14g"
    if gb < 26.0:
        return "lg_14_26g"
    return "xl_26g+"


def video_latent_frames_approx(frames: int | None) -> float:
    """Approximate temporal latent frame count `T` for video DiT cost scaling (`1.0` for images)."""
    if frames is None:
        return 1.0
    try:
        nf = int(frames)
    except (TypeError, ValueError):
        return 1.0
    if nf < 2:
        return 1.0
    # Tracks both Wan/standard 4x (`(nf-1)/4 + 1`) and MiniMax H3 17k+5 (`~3.4x`) grids closely.
    return max(1.0, 1.0 + float(nf - 1) / 3.5)


def resolution_factor(
    resolution: int | float,
    height: int | float | None = None,
    *,
    frames: int | None = None,
) -> float:
    """Relative DiT step cost vs 1024x1024 1-frame image (linear token work + quadratic attention)."""
    w = max(64.0, float(resolution))
    h = max(64.0, float(height if height is not None else resolution))
    t_lat = video_latent_frames_approx(frames)
    tok_ratio = ((w * h) / (1024.0 * 1024.0)) * t_lat
    if t_lat > 1.0:
        # Video DiTs spend ~95% in O(T*H*W) GEMMs at baseline and ~5% in Flash/SDPA O((T*H*W)^2),
        # matching RTX 5090 MiniMax H3 480p*22f -> 1024px*120f (~31x measured ratio).
        return max(0.15, tok_ratio * (0.95 + 0.05 * tok_ratio))
    return max(0.15, tok_ratio * (0.65 + 0.35 * tok_ratio))


def record_disk_io(
    total_bytes: int,
    elapsed_s: float,
    *,
    kind: str = "copy",
    history_path: str | Path | None = None,
) -> None:
    """Record measured disk streaming speed (MB/s) for copies >= 32 MiB."""
    if total_bytes < 32 * MIB or elapsed_s <= 0.05:
        return
    mb_s = (float(total_bytes) / MIB) / float(elapsed_s)
    if not (10.0 <= mb_s <= 20000.0):
        return
    hist = load_history(history_path)
    hist["disk_io"][kind] = _ema_update(hist["disk_io"].get(kind), "mb_s", mb_s)
    _save_history(hist, history_path)


def record_downcast(
    f32_bytes: int,
    elapsed_s: float,
    *,
    history_path: str | Path | None = None,
) -> None:
    if f32_bytes < 8 * MIB or elapsed_s <= 0.02:
        return
    mb_s = (float(f32_bytes) / MIB) / float(elapsed_s)
    if not (5.0 <= mb_s <= 50000.0):
        return
    hist = load_history(history_path)
    hist["downcast_fp32"] = _ema_update(hist.get("downcast_fp32"), "mb_s", mb_s)
    _save_history(hist, history_path)


def record_forward_step(
    *,
    model_bytes: int,
    resolution: int,
    sec_per_step: float,
    source_sha: str | None = None,
    offload: bool = False,
    height: int | None = None,
    frames: int | None = None,
    phase: str = "calib",
    history_path: str | Path | None = None,
) -> None:
    """Record normalized 1024x1024 cfg=1 forward-step time (sec) for future calibration/compare."""
    if not math.isfinite(sec_per_step) or sec_per_step <= 0.005 or sec_per_step > 600.0:
        return
    rf = resolution_factor(resolution, height, frames=frames)
    norm_s = sec_per_step / rf
    hist = load_history(history_path)
    off_tag = "offload" if offload else "vram"
    if source_sha:
        key = f"{source_sha}:{phase}:{off_tag}"
        rec = _ema_update(hist["forward_by_sha"].get(key), "sec_per_step_1024", norm_s)
        rec["model_bytes"] = int(model_bytes)
        rec["frames_norm"] = True
        hist["forward_by_sha"][key] = rec
    bkey = f"{_size_bucket(model_bytes)}:{phase}:{off_tag}"
    rec_b = _ema_update(hist["forward_by_bucket"].get(bkey), "sec_per_step_1024", norm_s)
    rec_b["frames_norm"] = True
    hist["forward_by_bucket"][bkey] = rec_b
    _save_history(hist, history_path)


def record_quant_solver(
    *,
    algorithm: str,
    fmt_family: str,
    total_params: int,
    elapsed_s: float,
    awq: bool = False,
    history_path: str | Path | None = None,
) -> None:
    """Record Phase-1 weight-quantization speed (seconds per billion parameters)."""
    if total_params < 10_000_000 or elapsed_s <= 0.1:
        return
    gparams = float(total_params) / 1e9
    sec_per_gp = float(elapsed_s) / gparams
    if not (0.01 <= sec_per_gp <= 3600.0):
        return
    hist = load_history(history_path)
    key = f"{algorithm}:{fmt_family}{':awq' if awq else ''}"
    hist["quant_solver"][key] = _ema_update(hist["quant_solver"].get(key), "sec_per_gparam", sec_per_gp)
    _save_history(hist, history_path)


def record_compare_model(
    *,
    model_name: str,
    model_bytes: int,
    steady_sec_per_img: float,
    steps: int,
    width: int = 1024,
    height: int = 1024,
    frames: int | None = None,
    cfg: float = 1.0,
    model_sha: str | None = None,
    load_s: float | None = None,
    vae_sec_per_img: float | None = None,
    offload: bool = False,
    history_path: str | Path | None = None,
) -> None:
    """Record per-model inference throughput from `compare` (also feeds `forward_by_sha`!)."""
    if not math.isfinite(steady_sec_per_img) or steady_sec_per_img <= 0.05 or steps <= 0:
        return
    cfg_mult = 2.0 if float(cfg) > 1.0 else 1.0
    sec_per_step = float(steady_sec_per_img) / (float(steps) * cfg_mult)
    rf = resolution_factor(width, height, frames=frames)
    norm_s = sec_per_step / rf

    hist = load_history(history_path)
    key = model_sha or model_name
    prev_rec = hist["compare_models"].get(key)
    if isinstance(prev_rec, dict) and not prev_rec.get("frames_norm"):
        prev_rec = None
    rec = _ema_update(prev_rec, "sec_per_step_1024", norm_s)
    rec["name"] = model_name
    rec["model_bytes"] = int(model_bytes)
    rec["frames_norm"] = True
    if load_s is not None and math.isfinite(load_s) and load_s > 0.1:
        rec = _ema_update(rec, "load_s", float(load_s))
    if vae_sec_per_img is not None and math.isfinite(vae_sec_per_img) and vae_sec_per_img > 0.02:
        rec = _ema_update(rec, "vae_sec_per_img", float(vae_sec_per_img))
    hist["compare_models"][key] = rec

    # Cross-pollinate inference speed into forward_by_sha/bucket (`infer` phase).
    off_tag = "offload" if offload else "vram"
    if model_sha:
        fkey = f"{model_sha}:infer:{off_tag}"
        prev_f = hist["forward_by_sha"].get(fkey)
        if isinstance(prev_f, dict) and not prev_f.get("frames_norm"):
            prev_f = None
        frec = _ema_update(prev_f, "sec_per_step_1024", norm_s)
        frec["model_bytes"] = int(model_bytes)
        frec["frames_norm"] = True
        hist["forward_by_sha"][fkey] = frec
    bkey = f"{_size_bucket(model_bytes)}:infer:{off_tag}"
    prev_b = hist["forward_by_bucket"].get(bkey)
    if isinstance(prev_b, dict) and not prev_b.get("frames_norm"):
        prev_b = None
    rec_b = _ema_update(prev_b, "sec_per_step_1024", norm_s)
    rec_b["frames_norm"] = True
    hist["forward_by_bucket"][bkey] = rec_b
    _save_history(hist, history_path)


# ---------------------------------------------------------------------------
# Tier 1 GPU speed heuristic (zero-torch string match)
# ---------------------------------------------------------------------------
def gpu_speed_factor(gpu_name: str | None = None, vram_total_bytes: int | None = None) -> float:
    """Relative compute time multiplier vs an RTX 4090 / 5080 reference (1.0; lower = faster)."""
    name = str(gpu_name or "").lower()
    if not name and vram_total_bytes is None:
        return 1.2
    if any(k in name for k in ("5090", "b200", "b100", "h200", "h100")):
        return 0.60
    if any(k in name for k in ("4090", "5080", "a100", "l40", "rtx pro 6000", "6000 ada")):
        return 1.0
    if any(k in name for k in ("5070 ti", "4080", "3090", "a6000")):
        return 1.35
    if any(k in name for k in ("5070", "4070 ti", "3080 ti", "3080")):
        return 1.75
    if any(k in name for k in ("4070", "5060", "4060 ti", "3070")):
        return 2.3
    if any(k in name for k in ("4060", "3060", "2080", "2070")):
        return 3.0
    if "cpu" in name:
        return 18.0
    if vram_total_bytes is not None:
        gb = vram_total_bytes / GIB
        if gb >= 30:
            return 0.70
        if gb >= 22:
            return 1.05
        if gb >= 15:
            return 1.6
        if gb >= 10:
            return 2.2
        return 3.0
    return 1.2


def _lookup_forward_speed(
    hist: dict[str, Any],
    *,
    source_sha: str | None,
    model_bytes: int,
    offload: bool,
    phase: str,
    gpu_factor: float,
    require_frames_norm: bool = False,
) -> tuple[float, float, float, str]:
    """Return `(low_s, mid_s, high_s, source_label)` for one 1024x1024 cfg=1 forward step."""
    off_tag = "offload" if offload else "vram"
    # Phase multipliers relative to plain inference (`infer`):
    # Hessian collection hooks add ~1.55x overhead over plain inference.
    phase_mult = 1.55 if phase == "calib" else (1.25 if phase == "awq" else 1.0)

    def _valid_rec(r: Any) -> bool:
        if not isinstance(r, dict) or not r.get("sec_per_step_1024"):
            return False
        if require_frames_norm and not r.get("frames_norm"):
            return False
        return True

    by_sha = hist.get("forward_by_sha") or {}
    if source_sha:
        # 1. Exact SHA + exact phase + exact offload state
        exact = by_sha.get(f"{source_sha}:{phase}:{off_tag}")
        if _valid_rec(exact):
            mid = float(exact["sec_per_step_1024"])
            cnt = int(exact.get("count", 1))
            spread = 1.22 if cnt >= 2 else 1.35
            return mid / spread, mid, mid * spread, f"model history ({cnt} run{'s' if cnt != 1 else ''})"
        # 2. Exact SHA from another phase (e.g. compare `infer` -> `calib`)
        for other_phase, other_mult in (("infer", 1.0), ("calib", 1.55), ("awq", 1.25)):
            alt = by_sha.get(f"{source_sha}:{other_phase}:{off_tag}")
            if _valid_rec(alt):
                mid = float(alt["sec_per_step_1024"]) * (phase_mult / other_mult)
                return mid * 0.70, mid, mid * 1.45, f"model {other_phase} history"

    # 3. Same size-bucket + offload state
    by_bkt = hist.get("forward_by_bucket") or {}
    bkt = _size_bucket(model_bytes)
    rec_b = by_bkt.get(f"{bkt}:{phase}:{off_tag}")
    if _valid_rec(rec_b):
        mid = float(rec_b["sec_per_step_1024"])
        return mid * 0.65, mid, mid * 1.60, f"size-class history ({bkt})"
    rec_bi = by_bkt.get(f"{bkt}:infer:{off_tag}")
    if _valid_rec(rec_bi):
        mid = float(rec_bi["sec_per_step_1024"]) * phase_mult
        return mid * 0.60, mid, mid * 1.75, f"size-class infer history ({bkt})"

    # 4. Tier 1 static analytical baseline
    model_gb = max(0.5, float(model_bytes) / GIB)
    offload_mult = 2.4 if offload else 1.0
    mid = model_gb * 0.082 * gpu_factor * offload_mult * phase_mult
    return mid * 0.55, mid, mid * 1.90, "static GPU heuristic"


def _disk_copy_speed(hist: dict[str, Any], kind: str = "copy") -> tuple[float, float, float, bool]:
    """Return `(slow_mb_s, mid_mb_s, fast_mb_s, calibrated)`."""
    rec = (hist.get("disk_io") or {}).get(kind) or (hist.get("disk_io") or {}).get("copy")
    if rec and rec.get("mb_s"):
        mid = float(rec["mb_s"])
        spread = 1.25 if int(rec.get("count", 1)) >= 2 else 1.40
        return mid / spread, mid, mid * spread, True
    # Conservative cold-start SSD/NVMe assumption: 450 MB/s mid, [220, 950] MB/s band.
    return 220.0, 450.0, 950.0, False


# ---------------------------------------------------------------------------
# 1. Patch time estimator
# ---------------------------------------------------------------------------
def estimate_patch_time(
    *,
    est_output_bytes: int,
    donor_read_bytes: int = 0,
    downcast_f32_bytes: int = 0,
    awq_inject_layers: int = 0,
    has_changes: bool = True,
    history_path: str | Path | None = None,
) -> TimeEstimate:
    """Estimate runtime for `main.py patch` (streaming I/O + FP32 downcast + AWQ vector read)."""
    if not has_changes and est_output_bytes <= 0:
        return TimeEstimate(0.0, 0.0, 0.0, confidence="calibrated", source="no-op")

    hist = load_history(history_path)
    slow_mb, mid_mb, fast_mb, io_cal = _disk_copy_speed(hist, "copy")

    stages: list[TimeStage] = []
    notes: list[str] = []

    # Streaming copy touches output bytes (read from src/donor + write to dst).
    # Note: disk_io.copy_mb_s already measures end-to-end (read+write) throughput per output byte.
    out_mb = max(0.0, float(est_output_bytes) / MIB)
    donor_extra_mb = max(0.0, float(donor_read_bytes) / MIB) * 0.25  # extra seek/second-file overhead
    eff_mb = out_mb + donor_extra_mb
    if eff_mb > 0:
        io_lo = eff_mb / fast_mb
        io_mid = eff_mb / mid_mb
        io_hi = eff_mb / slow_mb
        stages.append(
            TimeStage(
                name="io",
                label="Streaming disk I/O",
                low_s=io_lo,
                mid_s=io_mid,
                high_s=io_hi,
                detail=f"{est_output_bytes / GIB:.2f} GiB @ ~{mid_mb:.0f} MB/s",
            )
        )

    if downcast_f32_bytes > 0:
        dc_rec = hist.get("downcast_fp32") or {}
        if dc_rec.get("mb_s"):
            dc_mid_mb = float(dc_rec["mb_s"])
            dc_lo_mb, dc_hi_mb = dc_mid_mb * 1.35, dc_mid_mb / 1.35
        else:
            dc_mid_mb, dc_lo_mb, dc_hi_mb = 450.0, 900.0, 180.0
        dc_mb = float(downcast_f32_bytes) / MIB
        stages.append(
            TimeStage(
                name="downcast",
                label="FP32 downcast",
                low_s=dc_mb / dc_lo_mb,
                mid_s=dc_mb / dc_mid_mb,
                high_s=dc_mb / dc_hi_mb,
                detail=f"{downcast_f32_bytes / MIB:.1f} MiB F32 -> BF16/FP16",
            )
        )

    if awq_inject_layers > 0:
        # Reading per-channel act_amax_ch + pre_quant_scale vectors across layers.
        awq_mid = 0.25 + awq_inject_layers * 0.004
        stages.append(
            TimeStage(
                name="awq_inject",
                label="AWQ input_scale compute",
                low_s=awq_mid * 0.5,
                mid_s=awq_mid,
                high_s=awq_mid * 2.0,
                detail=f"{awq_inject_layers} layer(s) post-pre_quant_scale",
            )
        )

    base_overhead = 0.35
    low_s = base_overhead + sum(s.low_s for s in stages)
    mid_s = base_overhead + sum(s.mid_s for s in stages)
    high_s = base_overhead + sum(s.high_s for s in stages)

    slow = mid_s >= SLOW_MID_S or high_s >= SLOW_HIGH_S
    confirm_save = (
        mid_s >= PATCH_CONFIRM_MID_S
        or high_s >= 18.0
        or est_output_bytes >= PATCH_CONFIRM_BYTES
        or downcast_f32_bytes >= 64 * MIB
        or awq_inject_layers > 0
    )
    if slow:
        notes.append(f"Large streaming write ({est_output_bytes / GIB:.1f} GiB) — may take a while depending on disk speed.")
    if not io_cal:
        notes.append("Disk speed will auto-calibrate after your first patch or quantize run.")

    return TimeEstimate(
        low_s=low_s,
        mid_s=mid_s,
        high_s=high_s,
        confidence="calibrated" if io_cal else "rough",
        slow=slow,
        confirm_save=confirm_save,
        source="disk I/O history" if io_cal else "static disk heuristic (~450 MB/s)",
        stages=stages,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# 2. Quantize time estimator
# ---------------------------------------------------------------------------
def estimate_quantize_time(
    *,
    mode: str,
    algorithm: str,
    model_bytes: int,
    total_params: int = 0,
    sum_k3: float = 0.0,
    n_passes: int = 1,
    n_blocks: int = 1,
    n_prompts: int = 64,
    per_block: int | None = None,
    steps: int = 8,
    cfg_val: float = 5.0,
    resolution: int = 1024,
    resolution_buckets: list[tuple[int, int]] | None = None,
    frames: int | None = None,
    clip_bytes: int = 0,
    hessian_cached: bool = False,
    awq_cached: bool = False,
    in_amax_cached: bool = False,
    uses_awq: bool = False,
    uses_input_scale: bool = False,
    calibrate_only: bool = False,
    needs_hessian: bool = False,
    hessian_block: int | str | None = None,
    has_nvfp4: bool = False,
    actorder: bool = False,
    scale: str = "amax",
    awq_alpha_steps: int = 11,
    has_fp32_cal: bool = False,
    gptaq_overflow: bool = False,
    source_sha: str | None = None,
    gpu_name: str | None = None,
    vram_free_bytes: int | None = None,
    vram_total_bytes: int | None = None,
    history_path: str | Path | None = None,
) -> TimeEstimate:
    """Estimate end-to-end runtime for `quantize` (calibration + AWQ + solver + I/O)."""
    hist = load_history(history_path)
    gfac = gpu_speed_factor(gpu_name, vram_total_bytes)
    if resolution_buckets:
        rf = sum(resolution_factor(w, h, frames=frames) for w, h in resolution_buckets) / len(resolution_buckets)
    else:
        rf = resolution_factor(resolution, frames=frames)
    cfg_mult = 2.0 if float(cfg_val) > 1.0 else 1.0
    if total_params <= 0 and model_bytes > 0:
        total_params = max(1, model_bytes // 2)

    # Detect likely ComfyUI dynamic VRAM offloading during forward passes.
    vram_budget = vram_free_bytes if (vram_free_bytes and vram_free_bytes > 0) else (
        int(vram_total_bytes * 0.90) if vram_total_bytes else None
    )
    offload = bool(vram_budget is not None and model_bytes > 0 and model_bytes * 1.08 > vram_budget)

    stages: list[TimeStage] = []
    notes: list[str] = []
    sources: list[str] = []
    cal_hits = 0
    cal_total = 0

    if offload and (needs_hessian or uses_awq or uses_input_scale):
        notes.append("Model exceeds free VRAM: ComfyUI dynamic offloading expected (~2.4× slower per step).")

    # --- A. Calibration / forward passes -----------------------------------
    eff_mode = "rtn" if (not needs_hessian and not uses_awq and not uses_input_scale) else mode

    if eff_mode == "global":
        need_hess_run = needs_hessian and not hessian_cached
        need_awq_sep = uses_awq and not awq_cached and not need_hess_run
        need_in_sep = uses_input_scale and not uses_awq and not in_amax_cached and not need_hess_run
        awq_piggyback = uses_awq and not awq_cached and need_hess_run

        if need_hess_run:
            cal_total += 1
            lo1, mid1, hi1, src_lbl = _lookup_forward_speed(
                hist, source_sha=source_sha, model_bytes=model_bytes, offload=offload, phase="calib", gpu_factor=gfac
            )
            sources.append(src_lbl)
            if "history" in src_lbl:
                cal_hits += 1
            total_steps = max(1, n_prompts) * max(1, steps) * cfg_mult * max(1, n_passes)
            # `diag` skips 2-D SYRK completely (~38% faster per step); block-diagonal
            # (`B=256`) cuts SYRK tiles ~16x (~28% faster per step).
            hb_cal_mult = (
                0.62 if hessian_block == "diag"
                else (0.72 if isinstance(hessian_block, int) else 1.0)
            )
            piggy_mult = 1.0 + (0.12 / max(1, n_passes)) if awq_piggyback else 1.0
            clip_oh = (float(clip_bytes) / (1500 * MIB)) + 0.08 * n_prompts if clip_bytes else 2.0
            load_oh = max(2.0, float(model_bytes) / (1200 * MIB))
            hb_note = f" · block={hessian_block}" if hessian_block is not None else ""
            stages.append(
                TimeStage(
                    name="calibration",
                    label="Global Hessian calibration",
                    low_s=lo1 * rf * total_steps * hb_cal_mult * piggy_mult + clip_oh + load_oh * 0.7,
                    mid_s=mid1 * rf * total_steps * hb_cal_mult * piggy_mult + clip_oh + load_oh,
                    high_s=hi1 * rf * total_steps * hb_cal_mult * piggy_mult + clip_oh + load_oh * 1.5,
                    detail=(
                        f"{n_prompts}p × {steps}s × cfg{'2' if cfg_mult > 1 else '1'} × {max(1, n_passes)} pass(es)"
                        + hb_note
                        + (" + AWQ pass-1 piggyback" if awq_piggyback else "")
                    ),
                )
            )
        elif needs_hessian and hessian_cached:
            notes.append("Hessian cache hit: calibration forward pass skipped.")

        if need_awq_sep or need_in_sep:
            cal_total += 1
            kind = "awq" if need_awq_sep else "input_scale"
            lo1, mid1, hi1, src_lbl = _lookup_forward_speed(
                hist, source_sha=source_sha, model_bytes=model_bytes, offload=offload, phase="awq", gpu_factor=gfac
            )
            sources.append(src_lbl)
            if "history" in src_lbl:
                cal_hits += 1
            total_steps = max(1, n_prompts) * max(1, steps) * cfg_mult
            load_oh = max(2.0, float(model_bytes) / (1200 * MIB))
            stages.append(
                TimeStage(
                    name=f"{kind}_pass",
                    label=f"{'AWQ' if need_awq_sep else 'input_scale'} activation pass",
                    low_s=lo1 * rf * total_steps + load_oh * 0.7,
                    mid_s=mid1 * rf * total_steps + load_oh,
                    high_s=hi1 * rf * total_steps + load_oh * 1.5,
                    detail=f"{n_prompts}p × {steps}s × cfg{'2' if cfg_mult > 1 else '1'} (cache miss)",
                )
            )
        elif uses_awq and awq_cached:
            notes.append("AWQ stats cache hit: activation pass skipped.")

    elif eff_mode == "sequential":
        cal_total += 1
        eff_pb = max(1, int(per_block) if per_block else int(n_prompts))
        lo1, mid1, hi1, src_lbl = _lookup_forward_speed(
            hist, source_sha=source_sha, model_bytes=model_bytes, offload=offload, phase="calib", gpu_factor=gfac
        )
        sources.append(src_lbl)
        if "history" in src_lbl:
            cal_hits += 1
        base_steps = eff_pb * max(1, steps) * cfg_mult
        if algorithm == "gptaq":
            if gptaq_overflow:
                # Full-model fallback: each block group re-runs full model passes!
                seq_mult = max(2.5, float(max(1, n_blocks)) * 1.25)
                notes.append(
                    "GPTAQ capture exceeds max_ram_gb: likely falls back to full-model passes (very slow — raise max_ram_gb or lower per_block)."
                )
                detail = f"GPTAQ full-model fallback ({n_blocks} blocks × {eff_pb}p × {steps}s)"
            else:
                # BlockChainProbe dual-stream FP+Q replay: ~2.1× of 1 full-model pass.
                seq_mult = 2.15 + (0.2 if uses_awq else 0.0)
                detail = f"GPTAQ dual-stream replay ({n_blocks} blocks, {eff_pb}p × {steps}s)"
        else:
            # Single-stream BlockChainProbe replay: ~1.35× of 1 full-model pass.
            seq_mult = 1.35 + (0.15 if uses_awq else 0.0)
            detail = f"Sequential replay ({n_blocks} blocks, {eff_pb}p × {steps}s)"
        load_oh = max(2.0, float(model_bytes) / (1200 * MIB))
        stages.append(
            TimeStage(
                name="sequential_cal",
                label="Sequential calibration",
                low_s=lo1 * rf * base_steps * seq_mult + load_oh * 0.7,
                mid_s=mid1 * rf * base_steps * seq_mult + load_oh,
                high_s=hi1 * rf * base_steps * seq_mult * 1.15 + load_oh * 1.5,
                detail=detail,
            )
        )

    # --- B. Weight quantization solver + AWQ search + disk write -----------
    if not calibrate_only:
        gparams = max(0.05, float(total_params) / 1e9)
        fmt_family = "nvfp4" if has_nvfp4 else "other"
        solver_key = f"{algorithm}:{fmt_family}{':awq' if uses_awq else ''}"
        srec = (hist.get("quant_solver") or {}).get(solver_key)
        if srec and srec.get("sec_per_gparam"):
            cal_hits += 1
            cal_total += 1
            q_mid = float(srec["sec_per_gparam"]) * gparams
            q_lo, q_hi = q_mid * 0.72, q_mid * 1.38
            sources.append("solver history")
        else:
            cal_total += 1
            if algorithm == "rtn":
                per_gp = 0.55 if (has_nvfp4 or scale == "mse") else 0.22
                q_mid = gparams * per_gp * gfac
            else:
                per_gp = 2.4 if has_nvfp4 else 1.5
                if hessian_block == "diag":
                    # Zero-Cholesky RTN-speed path on unrotated NVFP4; compact B=256 on ConvRot.
                    per_gp = 0.65 if has_nvfp4 else 0.95
                elif isinstance(hessian_block, int):
                    per_gp *= 0.72
                if actorder and hessian_block != "diag":
                    per_gp *= 1.25
                if has_fp32_cal:
                    per_gp *= 2.0
                if hessian_block == "diag":
                    chol_s = 0.0
                elif isinstance(hessian_block, int):
                    chol_s = (float(sum_k3) * 1.2e-12 * gfac) * 0.05 if sum_k3 > 0 else 0.0
                else:
                    chol_s = (float(sum_k3) * 1.2e-12 * gfac) if sum_k3 > 0 else 0.0
                q_mid = gparams * per_gp * gfac + chol_s
            if uses_awq:
                q_mid += gparams * max(2, awq_alpha_steps) * 0.28 * gfac
            q_lo, q_hi = q_mid * 0.55, q_mid * 1.95
        stages.append(
            TimeStage(
                name="quantize",
                label="Weight quantization" + (" + AWQ search" if uses_awq else ""),
                low_s=max(0.5, q_lo),
                mid_s=max(1.0, q_mid),
                high_s=max(1.5, q_hi),
                detail=f"{algorithm} · {gparams:.1f}B params" + (" · AWQ-Lite" if uses_awq else ""),
            )
        )

        # Output write & source read I/O
        slow_mb, mid_mb, fast_mb, io_cal = _disk_copy_speed(hist, "write")
        # Quantized output is ~0.35-0.65× of BF16 source; total read+write ~1.1× model_bytes.
        io_mb = max(0.0, (float(model_bytes) * 1.05) / MIB)
        if io_mb > 0:
            stages.append(
                TimeStage(
                    name="io",
                    label="Checkpoint I/O",
                    low_s=io_mb / fast_mb,
                    mid_s=io_mb / mid_mb,
                    high_s=io_mb / slow_mb,
                    detail=f"{model_bytes / GIB:.1f} GiB streaming",
                )
            )
            if io_cal:
                cal_hits += 1
            cal_total += 1

    low_s = sum(s.low_s for s in stages)
    mid_s = sum(s.mid_s for s in stages)
    high_s = sum(s.high_s for s in stages)

    if cal_total > 0 and cal_hits == cal_total:
        conf = "calibrated"
    elif cal_hits > 0:
        conf = "partial"
    else:
        conf = "rough"

    src_summary = ", ".join(dict.fromkeys(sources)) if sources else "static heuristic"
    return TimeEstimate(
        low_s=low_s,
        mid_s=mid_s,
        high_s=high_s,
        confidence=conf,
        slow=mid_s >= SLOW_MID_S or high_s >= SLOW_HIGH_S,
        confirm_save=False,
        source=src_summary,
        stages=stages,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# 3. Compare time estimator (cache-aware + results/*.json fallback)
# ---------------------------------------------------------------------------
def _scan_results_timing_fallback(results_dir: Path | None) -> dict[str, dict[str, Any]]:
    """Best-effort map of `sha16` / `model_name` -> `{sec_per_step_1024, samples}` from recent saved runs."""
    if results_dir is None or not results_dir.is_dir():
        return {}
    out: dict[str, dict[str, Any]] = {}
    try:
        jsons = sorted(results_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:12]
    except OSError:
        return {}
    for jp in jsons:
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        timing = data.get("timing")
        if not isinstance(timing, dict):
            continue
        samps = data.get("samples") or []
        if not samps or not isinstance(samps[0], dict):
            continue
        steps = max(1, int(samps[0].get("steps") or 8))
        w = int(samps[0].get("width") or 1024)
        h = int(samps[0].get("height") or 1024)
        fr = samps[0].get("frames")
        cfg = float(samps[0].get("cfg") if samps[0].get("cfg") is not None else 1.0)
        cfg_mult = 2.0 if cfg > 1.0 else 1.0
        rf = resolution_factor(w, h, frames=fr)
        models_meta = {str(m.get("name") or ""): m for m in (data.get("models") or []) if isinstance(m, dict)}
        sec_fallback = data.get("sampling_sec_per_img") if isinstance(data.get("sampling_sec_per_img"), dict) else {}
        for mname, trec in timing.items():
            if not isinstance(trec, dict):
                continue
            sp = (
                trec.get("steady_mean_sec")
                or trec.get("steady_sec_per_img")
                or trec.get("mean_sec")
                or trec.get("mean_sec_per_img")
                or sec_fallback.get(mname)
            )
            if not sp or not math.isfinite(float(sp)) or float(sp) <= 0.05:
                continue
            norm_s = float(sp) / (steps * cfg_mult * rf)
            mmeta = models_meta.get(mname) or {}
            sha = str(mmeta.get("sha16") or "")
            entry = {"sec_per_step_1024": norm_s, "name": mname}
            if sha and sha not in out:
                out[sha] = entry
            if mname and mname not in out:
                out[mname] = entry
    return out


def estimate_compare_time(
    *,
    models: list[dict[str, Any]],
    pixels_mode: str = "final",
    save_images: bool = True,
    gpu_name: str | None = None,
    vram_free_bytes: int | None = None,
    vram_total_bytes: int | None = None,
    results_dir: Path | None = None,
    history_path: str | Path | None = None,
) -> TimeEstimate:
    """Estimate runtime for `compare` accounting for per-model cache hits & measured s/img.

    Each item in *models* has:
      `name`, `size_bytes`, `sha16` (optional), `uncached_samples`, `cached_samples`,
      `steps`, `width`, `height`, `cfg`, `images_to_decode` (optional).
    """
    hist = load_history(history_path)
    cmp_hist = hist.get("compare_models") or {}
    res_fallback = _scan_results_timing_fallback(results_dir)
    gfac = gpu_speed_factor(gpu_name, vram_total_bytes)

    vram_budget = vram_free_bytes if (vram_free_bytes and vram_free_bytes > 0) else (
        int(vram_total_bytes * 0.90) if vram_total_bytes else None
    )

    samp_lo = samp_mid = samp_hi = 0.0
    load_lo = load_mid = load_hi = 0.0
    total_uncached = 0
    total_cached = 0
    total_pairs = 0
    total_imgs_decode = 0
    vae_frame_mult = 1.0
    max_vid_frames = 0
    cal_models = 0
    active_models = 0
    notes: list[str] = []

    for m in models:
        unc = max(0, int(m.get("uncached_samples") or 0))
        cac = max(0, int(m.get("cached_samples") or 0))
        m_frames = m.get("frames")
        if m_frames is not None and int(m_frames) > max_vid_frames:
            max_vid_frames = int(m_frames)
        t_lat = video_latent_frames_approx(m_frames)
        if t_lat > vae_frame_mult:
            vae_frame_mult = t_lat
        total_uncached += unc
        total_cached += cac
        total_pairs += unc + cac
        if save_images or pixels_mode != "none":
            total_imgs_decode += max(0, int(m.get("images_to_decode", unc)))
        if unc == 0:
            continue
        active_models += 1
        sz = int(m.get("size_bytes") or 0)
        sha = str(m.get("sha16") or "")
        name = str(m.get("name") or "")
        steps = max(1, int(m.get("steps") or 8))
        w = max(64, int(m.get("width") or 1024))
        h = max(64, int(m.get("height") or 1024))
        cfg = float(m.get("cfg") if m.get("cfg") is not None else 1.0)
        cfg_mult = 2.0 if cfg > 1.0 else 1.0
        rf = resolution_factor(w, h, frames=m_frames)
        offload = bool(vram_budget is not None and sz > 0 and sz * 1.08 > vram_budget)

        is_vid_m = t_lat > 1.0
        raw_hist_rec = (cmp_hist.get(sha) if sha else None) or cmp_hist.get(name)
        if is_vid_m and isinstance(raw_hist_rec, dict) and not raw_hist_rec.get("frames_norm"):
            # Ignore pre-video history entries recorded without temporal frame normalization
            # so they don't double-multiply against `resolution_factor(..., frames=...)`.
            raw_hist_rec = None
        rec = raw_hist_rec or (res_fallback.get(sha) if sha else None) or res_fallback.get(name)

        if rec and rec.get("sec_per_step_1024"):
            cal_models += 1
            step_mid = float(rec["sec_per_step_1024"]) * rf
            step_lo, step_hi = step_mid * 0.80, step_mid * 1.25
            ld = float(rec.get("load_s") or max(2.0, sz / (1100 * MIB)))
        else:
            step_lo, step_mid, step_hi, src_lbl = _lookup_forward_speed(
                hist,
                source_sha=sha or None,
                model_bytes=sz,
                offload=offload,
                phase="infer",
                gpu_factor=gfac,
                require_frames_norm=is_vid_m,
            )
            step_lo *= rf
            step_mid *= rf
            step_hi *= rf
            if "history" in src_lbl:
                cal_models += 1
            ld = max(2.5, sz / (1000 * MIB))

        load_lo += ld * 0.7
        load_mid += ld
        load_hi += ld * 1.5

        img_steps = unc * steps * cfg_mult
        samp_lo += step_lo * img_steps
        samp_mid += step_mid * img_steps
        samp_hi += step_hi * img_steps

    stages: list[TimeStage] = []
    if total_uncached > 0:
        stages.append(
            TimeStage(
                name="sampling",
                label="Diffusion sampling",
                low_s=samp_lo + load_lo,
                mid_s=samp_mid + load_mid,
                high_s=samp_hi + load_hi,
                detail=f"{total_uncached}/{total_pairs} uncached ({total_cached} cache hits)",
            )
        )
    elif total_pairs > 0:
        notes.append(f"All {total_cached}/{total_pairs} model×sample latents hit cache!")

    # VAE decode + pixel metrics
    if (pixels_mode != "none" or save_images) and (total_imgs_decode > 0 or total_pairs > 0):
        n_vae = total_imgs_decode
        n_pix_pairs = max(0, total_pairs - (total_pairs // max(1, len(models)))) if pixels_mode != "none" else 0
        vae_s = n_vae * 0.45 * vae_frame_mult * gfac
        # Matches latents.auto_compare_frame_count (8 frames <= 32f, 16 frames <= 160f, 24 > 160f).
        _pix_cap = 24.0 if max_vid_frames > 160 else (16.0 if max_vid_frames > 32 else 8.0)
        pix_frame_mult = min(_pix_cap, vae_frame_mult) if vae_frame_mult > 1.0 else 1.0
        pix_s = n_pix_pairs * 0.18 * pix_frame_mult * gfac + (2.0 if n_pix_pairs > 0 else 0.0)
        p_mid = vae_s + pix_s
        if p_mid >= 0.4:
            stages.append(
                TimeStage(
                    name="pixels",
                    label="VAE decode & pixel metrics",
                    low_s=p_mid * 0.6,
                    mid_s=p_mid,
                    high_s=p_mid * 1.8,
                    detail=f"{n_vae} decode · {n_pix_pairs} metric pairs",
                )
            )

    low_s = sum(s.low_s for s in stages)
    mid_s = sum(s.mid_s for s in stages)
    high_s = sum(s.high_s for s in stages)
    if active_models == 0:
        conf = "calibrated"
        src_lbl = "all latents cached"
    elif cal_models == active_models:
        conf = "calibrated"
        src_lbl = "model timing history"
    elif cal_models > 0:
        conf = "partial"
        src_lbl = f"{cal_models}/{active_models} models calibrated"
    else:
        conf = "rough"
        src_lbl = "static GPU heuristic"

    return TimeEstimate(
        low_s=low_s,
        mid_s=mid_s,
        high_s=high_s,
        confidence=conf,
        slow=mid_s >= SLOW_MID_S or high_s >= SLOW_HIGH_S,
        confirm_save=False,
        source=src_lbl,
        stages=stages,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Helper: extract timing-relevant summary from a safetensors header (zero-torch)
# ---------------------------------------------------------------------------
def _block_id_of(weight_key: str) -> str | None:
    """Architecture-agnostic indexed block id matching `selection.block_of` (e.g. `blocks.0`, `layers.12`)."""
    layer = weight_key[: -len(".weight")] if weight_key.endswith(".weight") else weight_key
    parts = layer.split(".")
    for i, part in enumerate(parts[:-1]):
        if part.isdigit():
            return ".".join(parts[: i + 1])
    return None


def header_shape_stats(src_paths: list[str | Path]) -> dict[str, Any]:
    """Quick header scan returning `{model_bytes, total_params, sum_k3, n_blocks, has_fp32}`."""
    from .safetensors_meta import read_safetensors_header_safe

    model_bytes = 0
    total_params = 0
    sum_k3 = 0.0
    blocks: set[str] = set()
    has_fp32 = False
    for raw in src_paths:
        p = Path(raw)
        if not p.is_file():
            continue
        try:
            model_bytes += int(p.stat().st_size)
        except OSError:
            continue
        hdr = read_safetensors_header_safe(p)
        if not hdr:
            continue
        for k, info in hdr.items():
            if k == "__metadata__" or not isinstance(info, dict) or not k.endswith(".weight"):
                continue
            shp = info.get("shape") or ()
            if len(shp) == 2:
                n, kdim = int(shp[0]), int(shp[1])
                total_params += n * kdim
                sum_k3 += float(kdim) ** 3
                if str(info.get("dtype") or "") == "F32":
                    has_fp32 = True
                bid = _block_id_of(k)
                if bid is not None:
                    blocks.add(bid)
    return {
        "model_bytes": model_bytes,
        "total_params": total_params,
        "sum_k3": sum_k3,
        "n_blocks": max(1, len(blocks)),
        "has_fp32": has_fp32,
    }
