"""Per-model remembered CLIP / CLIP type / VAE store with read-only history backfill.

Stores user-verified `(clip, clip_type, vae)` mappings in
`<user_dir>/model_assets.json` whenever Quantize, Auto-Plan, or Compare
succeeds, and supplements them (read-only) with historical records already
present in `results/*.json` and `output/hessians/*.safetensors`.

Pure stdlib (zero torch) so WebUI startup and `/api/env` stay instant.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from .env import BridgeConfig, effective_hessians_dir, effective_user_dir
from .inspect import _read_hessian_manifest

_LOCK = threading.Lock()
_STORE_NAME = "model_assets.json"

_MODEL_EXT_RE = re.compile(r"\.(safetensors|sft|gguf|ckpt|pt|pth|bin)$", re.IGNORECASE)
_QUANT_TAIL_RE = re.compile(
    r"[-_.](?:"
    r"int[48]|nvfp4|mxfp8|fp[48]|fp16|fp32|bf16|e4m3(?:fn)?|e5m2|"
    r"w[3456]a[48](?:_int8)?|asym_w4a8(?:_int8)?|convrot(?:_w4a4)?|"
    r"ldlq\w*|gptq\w*|gptaq\w*|rtn\w*|mixed\w*|mse|amax|awq|"
    r"q[2-8]_[0k]\w*|iq[1-4]_\w+"
    r")(?:[-_.].*)?$",
    re.IGNORECASE,
)
_VERSION_TAIL_RE = re.compile(r"[-_.](?:v\d+(?:\.\d+)*[a-z]?|\d+\.\d+[a-z]?|r\d+|beta\d*|alpha\d*|rc\d*)$", re.IGNORECASE)
_GENERIC_FAMILIES = frozenset({
    "model", "models", "unet", "dit", "base", "test", "final", "quant", "quantized",
    "flux", "sd", "sdxl", "lora", "clip", "vae", "image", "video",
})


def _clean_asset_name(val: Any) -> str:
    """Normalize a CLIP or VAE filename while preserving relative subfolders."""
    s = str(val or "").strip().replace("\\", "/")
    if not s:
        return ""
    if s.startswith("/") or re.match(r"^[A-Za-z]:/", s):
        return Path(s).name
    return s.lstrip("./")


def _model_key(model_val: Any) -> str:
    """Normalize any checkpoint path or relative display name to its basename."""
    s = str(model_val or "").strip().replace("\\", "/")
    if not s:
        return ""
    return Path(s).name


def model_family_keys(filename: str) -> list[str]:
    """Return ordered family keys (specific -> broader) for sibling checkpoint matching."""
    base = _model_key(filename)
    if not base:
        return []
    stem = _MODEL_EXT_RE.sub("", base).strip().lower()
    if not stem:
        return []

    # Strip trailing quantization/precision and version suffixes iteratively.
    cleaned = stem
    for _ in range(4):
        nxt = _QUANT_TAIL_RE.sub("", cleaned).strip("-_. ")
        nxt = _VERSION_TAIL_RE.sub("", nxt).strip("-_. ")
        if nxt == cleaned or not nxt:
            break
        cleaned = nxt

    keys: list[str] = []

    def _add(k: str) -> None:
        k = k.strip("-_. ")
        if len(k) >= 3 and k not in _GENERIC_FAMILIES and k not in keys:
            keys.append(k)

    _add(cleaned)

    # Also strip one trailing qualifier token (e.g. `anima-turbo` -> `anima`,
    # `flux-2-klein-4b` -> `flux-2-klein`, `z_image_turbo` -> `z_image`).
    sep_parts = re.split(r"([-_])", cleaned)
    if len(sep_parts) >= 3:
        broader = "".join(sep_parts[:-2])
        _add(broader)
    return keys


def _store_path(cfg: BridgeConfig) -> Path:
    return effective_user_dir(cfg) / _STORE_NAME


def _read_store(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    models = raw.get("models") if isinstance(raw, dict) else None
    if not isinstance(models, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for k, v in models.items():
        mk = _model_key(k)
        if not mk or not isinstance(v, dict):
            continue
        clip = _clean_asset_name(v.get("clip"))
        clip_type = str(v.get("clip_type") or "").strip()
        vae = _clean_asset_name(v.get("vae"))
        if not (clip or clip_type or vae):
            continue
        try:
            ts = float(v.get("updated_at") or 0.0)
        except (TypeError, ValueError):
            ts = 0.0
        out[mk] = {
            "clip": clip,
            "clip_type": clip_type,
            "vae": vae,
            "source": str(v.get("source") or "saved"),
            "updated_at": ts,
        }
    return out


def _write_store_atomic(path: Path, models: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {"version": 1, "models": models},
        indent=2,
        ensure_ascii=False,
        sort_keys=True,
    ) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".model_assets.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def record_model_assets(
    cfg: BridgeConfig,
    model_name: str,
    *,
    clip: str | None = None,
    clip_type: str | None = None,
    vae: str | None = None,
    source: str = "manual",
) -> bool:
    """Persist `(clip, clip_type, vae)` for *model_name* under `<user_dir>/model_assets.json`.

    Preserves previously recorded non-empty fields when a run only specifies a
    subset (e.g. a calibrated Quantize run without `vae` preserves the `vae`
    previously remembered from Compare).
    """
    mk = _model_key(model_name)
    if not mk:
        return False
    c = _clean_asset_name(clip)
    ct = str(clip_type or "").strip()
    v = _clean_asset_name(vae)
    if not (c or ct or v):
        return False

    path = _store_path(cfg)
    with _LOCK:
        models = _read_store(path)
        prev = dict(models.get(mk) or {})
        entry = {
            "clip": str(prev.get("clip") or ""),
            "clip_type": str(prev.get("clip_type") or ""),
            "vae": str(prev.get("vae") or ""),
            "source": str(source or prev.get("source") or "manual"),
            "updated_at": round(time.time(), 1),
        }
        if c:
            if c != entry["clip"]:
                entry["clip"] = c
                entry["clip_type"] = ct
            elif ct:
                entry["clip_type"] = ct
        elif ct:
            entry["clip_type"] = ct
        if v:
            entry["vae"] = v
        models[mk] = entry
        _write_store_atomic(path, models)
    return True


@lru_cache(maxsize=256)
def _read_compare_result_assets_cached(
    realpath: str, size: int, mtime_ns: int
) -> tuple[str, str, str, str] | None:
    """Extract `(ref_model_key, clip, clip_type, vae)` from one compare result JSON."""
    if size > 16 * 1024 * 1024:
        return None
    try:
        obj = json.loads(Path(realpath).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(obj, dict):
        return None
    raw_models = obj.get("models")
    ref_raw = ""
    if isinstance(raw_models, list) and raw_models:
        m0 = raw_models[0]
        if isinstance(m0, dict):
            ref_raw = str(m0.get("path") or m0.get("name") or "")
        elif isinstance(m0, str):
            ref_raw = m0
    if not ref_raw:
        ref_raw = str(obj.get("reference") or "")
    mk = _model_key(ref_raw)
    if not mk:
        return None
    clip_obj = obj.get("clip")
    clip = ""
    clip_type = str(obj.get("clip_type") or "").strip()
    if isinstance(clip_obj, dict):
        clip = _clean_asset_name(clip_obj.get("path") or clip_obj.get("name"))
        if not clip_type:
            clip_type = str(clip_obj.get("type") or "").strip()
    elif isinstance(clip_obj, str):
        clip = _clean_asset_name(clip_obj)
    vae_obj = obj.get("vae")
    vae = ""
    if isinstance(vae_obj, dict):
        vae = _clean_asset_name(vae_obj.get("path") or vae_obj.get("name"))
    elif isinstance(vae_obj, str):
        vae = _clean_asset_name(vae_obj)
    if not (clip or clip_type or vae):
        return None
    return mk, clip, clip_type, vae


def _backfill_from_results(cfg: BridgeConfig) -> list[tuple[float, str, dict[str, Any]]]:
    base = cfg.results_dir
    if not base.is_dir():
        return []
    files: list[Path] = list(base.glob("*.json"))
    for d in base.iterdir():
        if d.is_dir() and (d / "results.json").is_file():
            files.append(d / "results.json")
    rows: list[tuple[float, str, dict[str, Any]]] = []
    for f in files:
        try:
            st = f.stat()
        except OSError:
            continue
        parsed = _read_compare_result_assets_cached(os.path.realpath(f), st.st_size, st.st_mtime_ns)
        if parsed is None:
            continue
        mk, clip, clip_type, vae = parsed
        rows.append((
            float(st.st_mtime),
            mk,
            {
                "clip": clip,
                "clip_type": clip_type,
                "vae": vae,
                "source": "history:compare",
                "updated_at": round(float(st.st_mtime), 1),
            },
        ))
    rows.sort(key=lambda r: r[0], reverse=True)
    return rows


def _backfill_from_hessians(cfg: BridgeConfig) -> list[tuple[float, str, dict[str, Any]]]:
    base = effective_hessians_dir(cfg)
    if not base.is_dir():
        return []
    rows: list[tuple[float, str, dict[str, Any]]] = []
    for f in base.glob("*.safetensors"):
        try:
            st = f.stat()
        except OSError:
            continue
        m = _read_hessian_manifest(f)
        if not m:
            continue
        src = m.get("source") if isinstance(m.get("source"), dict) else {}
        mk = _model_key(src.get("name"))
        clip_obj = m.get("clip") if isinstance(m.get("clip"), dict) else {}
        clip = _clean_asset_name(clip_obj.get("name") or clip_obj.get("path"))
        clip_type = str(clip_obj.get("type") or "").strip()
        if not mk or not clip:
            continue
        rows.append((
            float(st.st_mtime),
            mk,
            {
                "clip": clip,
                "clip_type": clip_type,
                "vae": "",
                "source": "history:hessian",
                "updated_at": round(float(st.st_mtime), 1),
            },
        ))
    rows.sort(key=lambda r: r[0], reverse=True)
    return rows


def _merge_missing(target: dict[str, Any], donor: dict[str, Any]) -> None:
    """Fill missing clip/clip_type/vae fields in *target* from *donor* without overwriting."""
    if not target.get("clip") and donor.get("clip"):
        target["clip"] = donor["clip"]
        if not target.get("clip_type") and donor.get("clip_type"):
            target["clip_type"] = donor["clip_type"]
    elif not target.get("clip_type") and donor.get("clip_type"):
        if not donor.get("clip") or donor.get("clip") == target.get("clip"):
            target["clip_type"] = donor["clip_type"]
    if not target.get("vae") and donor.get("vae"):
        target["vae"] = donor["vae"]


def list_model_assets(cfg: BridgeConfig) -> dict[str, Any]:
    """Return merged `{exact: {filename: entry}, families: {family_key: entry}}`.

    Precedence:
      1. `<user_dir>/model_assets.json` (saved from successful runs)
      2. `results/*.json` (Compare history, read-only)
      3. `output/hessians/*.safetensors` (Hessian manifests, read-only)
    """
    with _LOCK:
        saved = _read_store(_store_path(cfg))

    exact: dict[str, dict[str, Any]] = {}
    ordered_models: list[tuple[int, float, str]] = []

    for mk, entry in sorted(saved.items(), key=lambda kv: float(kv[1].get("updated_at") or 0.0), reverse=True):
        exact[mk] = dict(entry)
        ordered_models.append((0, float(entry.get("updated_at") or 0.0), mk))

    for prio, rows in ((1, _backfill_from_results(cfg)), (2, _backfill_from_hessians(cfg))):
        for ts, mk, entry in rows:
            if mk not in exact:
                exact[mk] = dict(entry)
                ordered_models.append((prio, ts, mk))
            else:
                _merge_missing(exact[mk], entry)

    # Build family fallback index (highest priority & newest first, filling missing VAE from siblings).
    ordered_models.sort(key=lambda r: (r[0], -r[1], r[2]))
    families: dict[str, dict[str, Any]] = {}
    for _, _, mk in ordered_models:
        entry = exact[mk]
        if not entry.get("clip"):
            continue
        for fk in model_family_keys(mk):
            if fk not in families:
                families[fk] = {
                    "clip": entry.get("clip") or "",
                    "clip_type": entry.get("clip_type") or "",
                    "vae": entry.get("vae") or "",
                    "from_model": mk,
                    "source": entry.get("source") or "saved",
                }
            else:
                _merge_missing(families[fk], entry)

    return {
        "exact": exact,
        "families": families,
    }


# ---------------------------------------------------------------------------
# Job-completion asset recorders (keeps webui/server.py pure HTTP transport)
# ---------------------------------------------------------------------------
def extract_quantize_assets(
    cfg: BridgeConfig, payload: dict[str, Any], config_override_path: Path | None = None
) -> list[tuple[str, str, str, str]]:
    """Extract `(model, clip, clip_type, vae)` tuples from a Quantize payload."""
    from .config_cli import _parse_yaml_or_json
    from .env import resolve_config

    f = payload.get("flags") or payload.get("overrides") or {}
    if f.get("test"):
        return []
    srcs = payload.get("src") or []
    if isinstance(srcs, str):
        srcs = [srcs]
    srcs = [str(s).strip() for s in srcs if str(s).strip()]
    if not srcs:
        return []
    clip = str(f.get("clip") or "").strip()
    clip_type = str(f.get("clip_type") or "").strip()
    vae = str(f.get("vae") or "").strip()
    if not (clip and clip_type and vae):
        text = payload.get("config_text") if isinstance(payload.get("config_text"), str) else None
        cfg_name = str(payload.get("config") or "")
        suffix = Path(cfg_name or "config.yaml").suffix or ".yaml"
        if text is None:
            cp = config_override_path if config_override_path is not None else resolve_config(cfg, cfg_name)
            if cp is not None and cp.is_file():
                try:
                    text = cp.read_text(encoding="utf-8")
                    suffix = cp.suffix or suffix
                except OSError:
                    text = None
        if text:
            raw, err = _parse_yaml_or_json(text, suffix)
            if err is None and isinstance(raw, dict):
                cal = raw.get("calibration") if isinstance(raw.get("calibration"), dict) else {}
                c_blk = cal.get("clip") if isinstance(cal.get("clip"), dict) else {}
                v_blk = cal.get("vae") if isinstance(cal.get("vae"), dict) else {}
                if not clip:
                    clip = str(c_blk.get("path") or "").strip()
                if not clip_type:
                    clip_type = str(c_blk.get("type") or "").strip()
                if not vae:
                    vae = str(v_blk.get("path") or "").strip()
    if not (clip or clip_type or vae):
        return []
    return [(s, clip, clip_type, vae) for s in srcs]


def make_quantize_asset_recorder(
    cfg: BridgeConfig, payload: dict[str, Any], config_override_path: Path | None = None
):
    """Build a `JobManager.on_complete` callback that saves Quantize CLIP/VAE on success."""
    items = extract_quantize_assets(cfg, payload, config_override_path)
    if not items:
        return None

    def _on_done(job: Any) -> None:
        if getattr(job, "status", None) != "done":
            return
        for m_name, clip, clip_type, vae in items:
            record_model_assets(
                cfg, m_name, clip=clip, clip_type=clip_type, vae=vae, source="quantize"
            )

    return _on_done


def make_plan_asset_recorder(cfg: BridgeConfig, payload: dict[str, Any]):
    """Build a `JobManager.on_complete` callback that saves Auto-Plan CLIP/VAE on success."""
    model = str(payload.get("model") or "").strip()
    clip = str(payload.get("clip") or "").strip()
    clip_type = str(payload.get("clip_type") or "").strip()
    vae = str(payload.get("vae") or "").strip()
    if not model or not (clip or vae):
        return None

    def _on_done(job: Any) -> None:
        if getattr(job, "status", None) == "done":
            record_model_assets(
                cfg, model, clip=clip, clip_type=clip_type, vae=vae, source="plan"
            )

    return _on_done


def make_compare_asset_recorder(
    cfg: BridgeConfig, payload: dict[str, Any], run_name: str | None
):
    """Build a `JobManager.on_complete` callback that saves Compare CLIP/VAE on success."""
    from .runs import load_compare_result

    models = payload.get("models") or []
    ref = str(models[0]).strip() if isinstance(models, list) and models else ""
    if not ref:
        return None
    clip = str(payload.get("clip") or "").strip()
    clip_type = str(payload.get("clip_type") or "").strip()
    vae = str(payload.get("vae") or "").strip()

    def _on_done(job: Any) -> None:
        if getattr(job, "status", None) != "done":
            return
        c, ct, v = clip, clip_type, vae
        if (not c or not v) and run_name:
            res_obj, _ = load_compare_result(cfg, run_name)
            if isinstance(res_obj, dict):
                c_obj = res_obj.get("clip")
                if isinstance(c_obj, dict):
                    c = c or str(c_obj.get("path") or c_obj.get("name") or "").strip()
                    ct = ct or str(c_obj.get("type") or "").strip()
                v_obj = res_obj.get("vae")
                if isinstance(v_obj, dict):
                    v = v or str(v_obj.get("path") or v_obj.get("name") or "").strip()
        if c or ct or v:
            record_model_assets(cfg, ref, clip=c, clip_type=ct, vae=v, source="compare")

    return _on_done

