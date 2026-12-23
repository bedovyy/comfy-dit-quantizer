"""Single connection boundary between the WebUI and the ditquant/tools CLIs.

All CLI knowledge lives here so the HTTP transport (`webui/server.py`) and
frontend (`webui/static/*`) never drift from `main.py` (`quantize` / `compare`):
- Dynamic schema discovery from `ditquant.catalog` and `ditquant/config.py`
  constants (works even without torch installed).
- Single-source argv assembly for preview, validate, quantize run, and compare run.
- Path containment, ComfyUI folder lookup, config/sample/Hessian inspection, and
  comparison result/image loading.
- Uniform `PROGRESS` event normalization across calibration, sequential,
  quantization, sampling, and pixel evaluation phases.
"""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

MODEL_DIRS_DEFAULT = ("diffusion_models", "unet")
CLIP_DIRS_DEFAULT = ("text_encoders", "clip")
VAE_DIRS_DEFAULT = ("vae", "VAE")
CONFIG_EXTS = (".json", ".yaml", ".yml")

# Fallback calibration defaults used only if `ditquant/config.py` cannot be read.
_FALLBACK_CAL_DEFAULTS: dict[str, Any] = {
    "mode": "global",
    "per_block": None,
    "cfg": 5.0,
    "steps": 30,
    "resolution": 1024,
    "sampler": "euler",
    "scheduler": "simple",
    "negative": "worst quality, blurry, jittery, artifacts, distorted",
    "seed": 39,
    "max_prompts": None,
    "max_gb": 8,
    "damp": 0.01,
    "actorder": False,
    "block": 128,
    "carry": True,
    "alpha": 1.0,
    "refit_channel": False,
    "trust": True,
    "rtn_frozen": False,
    "hessian_dtype": "fp16",
    "compute_dtype": "auto",
}
_FALLBACK_AWQ_DEFAULTS: dict[str, Any] = {
    "alpha_step": 0.1,
    "tokens_per_step": 128,
    "max_calls": 16,
}


@dataclass
class BridgeConfig:
    repo_root: Path
    models_dir: Path
    results_dir: Path
    comfyui: Path | None = None
    comfyui_source: str | None = None
    models_dir_source: str = "default"
    save_dir: Path | None = None
    work_dir: Path | None = None
    hessians_dir: Path | None = None
    compare_cache_dir: Path | None = None
    model_dirs: tuple[str, ...] = MODEL_DIRS_DEFAULT
    clip_dirs: tuple[str, ...] = CLIP_DIRS_DEFAULT
    vae_dirs: tuple[str, ...] = VAE_DIRS_DEFAULT
    gpu: str | None = None
    _index_cache: dict[str, dict] = field(default_factory=dict)
    _index_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


def effective_save_dir(cfg: BridgeConfig) -> Path:
    """Base directory for relative quantization output paths."""
    return (cfg.save_dir or cfg.models_dir).resolve()


def effective_hessians_dir(cfg: BridgeConfig) -> Path:
    """Base directory for WebUI-managed calibration Hessian bundles."""
    if cfg.hessians_dir is not None:
        return cfg.hessians_dir.resolve()
    return ((cfg.work_dir or (cfg.repo_root / "output")) / "hessians").resolve()


def effective_compare_cache_dir(cfg: BridgeConfig) -> Path:
    """Base directory for WebUI-managed shared comparison latents & PNGs."""
    if cfg.compare_cache_dir is not None:
        return cfg.compare_cache_dir.resolve()
    return ((cfg.work_dir or (cfg.repo_root / "output")) / "compare_cache").resolve()


def _compare_cache_mod(cfg: BridgeConfig):
    root_str = str(cfg.repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from tools import compare_cache as cc

    return cc


def resolve_save_dir(
    models_dir: Path,
    comfyui: Path | None,
    cli_models_dir: Path | None,
    repo_root: Path,
) -> Path:
    """Default base directory for relative quantization outputs.

    When `--comfyui` is active and `--models-dir` is not explicitly overridden,
    point at the active ComfyUI diffusion directory so `quantized/<name>.safetensors`
    is immediately discovered by both ComfyUI and WebUI Compare.
    """
    if cli_models_dir is not None:
        return cli_models_dir.expanduser().resolve()
    if comfyui is not None:
        root_str = str(repo_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        try:
            from ditquant import paths as pathsmod

            existing: list[Path] = []
            for d in pathsmod.model_dirs(comfyui, "diffusion"):
                if not d.is_dir():
                    continue
                rd = d.resolve()
                existing.append(rd)
                if next(rd.rglob("*.safetensors"), None) is not None:
                    return rd
            if existing:
                return existing[0]
        except Exception:
            pass
    return models_dir.resolve()


def validate_comfyui_checkout(path: str | Path) -> tuple[Path | None, str | None]:
    """Verify *path* exists and looks like a real ComfyUI checkout."""
    p = Path(str(path)).expanduser()
    if not p.is_dir():
        return None, f"ComfyUI checkout directory not found: {p}"
    resolved = p.resolve()
    if not ((resolved / "comfy").is_dir() and (resolved / "folder_paths.py").is_file()):
        return None, (
            f"Not a valid ComfyUI checkout: {resolved} "
            "(expected 'comfy/' directory and 'folder_paths.py')"
        )
    return resolved, None


def resolve_comfyui_arg(
    cli_comfyui: str | Path | None,
) -> tuple[Path | None, str | None, str | None, str | None]:
    """Resolve ComfyUI path from `--comfyui` (priority) or `COMFYUI_PATH` env var.

    Returns `(path, source, override_notice, error)`.
    """
    env_raw = os.environ.get("COMFYUI_PATH") or None
    notice: str | None = None
    if cli_comfyui:
        raw = str(cli_comfyui)
        source = "cli"
        if env_raw:
            try:
                p_cli = Path(raw).expanduser().resolve()
                p_env = Path(env_raw).expanduser().resolve()
                if p_cli != p_env:
                    notice = f"--comfyui ({p_cli}) overrides COMFYUI_PATH ({p_env})"
            except OSError:
                notice = f"--comfyui ({raw}) overrides COMFYUI_PATH ({env_raw})"
    elif env_raw:
        raw = env_raw
        source = "env"
    else:
        return None, None, None, None

    resolved, err = validate_comfyui_checkout(raw)
    if err is not None:
        return None, source, notice, err
    return resolved, source, notice, None


def resolve_models_dir(
    repo_root: Path,
    comfyui: Path | None,
    cli_models_dir: Path | None,
) -> tuple[Path, str]:
    """Resolve the default models root: `--models-dir` > ComfyUI models > `<repo>/models`."""
    if cli_models_dir is not None:
        return cli_models_dir.expanduser().resolve(), "cli"
    if comfyui is not None:
        root_str = str(repo_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        try:
            from ditquant import paths as pathsmod

            existing_parents: list[Path] = []
            for d in pathsmod.model_dirs(comfyui, "diffusion"):
                if not d.is_dir():
                    continue
                parent = d.parent.resolve()
                if parent.is_dir():
                    existing_parents.append(parent)
                    # Prefer the first diffusion dir that actually holds safetensors
                    # (e.g. an extra_model_paths.yaml root over an empty checkout models/).
                    if next(d.rglob("*.safetensors"), None) is not None:
                        return parent, "comfyui"
            if existing_parents:
                return existing_parents[0], "comfyui"
        except Exception:
            pass
        comfy_models = (comfyui / "models").resolve()
        if comfy_models.is_dir():
            return comfy_models, "comfyui"
    return (repo_root / "models").resolve(), "default"


# ---------------------------------------------------------------------------
# Environment & dynamic CLI schema discovery
# ---------------------------------------------------------------------------
def detect_gpu() -> str | None:
    """Best-effort GPU name for the env banner; None if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            names = [ln.strip() for ln in out.stdout.strip().splitlines() if ln.strip()]
            return " | ".join(names) if names else None
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def catalog_names(repo_root: Path) -> dict[str, Any] | None:
    """Read CLI vocabulary and format option schemas from torch-free `ditquant.catalog`."""
    try:
        root = str(repo_root)
        if root not in sys.path:
            sys.path.insert(0, root)
        from ditquant.catalog import (
            ALGORITHMS,
            DTYPES,
            FORMAT_OPTION_SPECS,
            POLICIES,
            SCALES,
        )

        return {
            "policies": list(POLICIES),
            "algorithms": list(ALGORITHMS),
            "scales": list(SCALES),
            "dtypes": list(DTYPES),
            "format_options": {k: list(v) for k, v in FORMAT_OPTION_SPECS.items()},
        }
    except Exception:
        return None


def _read_config_literals(repo_root: Path) -> dict[str, Any]:
    """Read literal schema constants from `ditquant/config.py` without importing torch."""
    want = {
        "TOP_KEYS",
        "RULE_KEYS",
        "DEFAULT",
        "CALIBRATION_KEYS",
        "CALIBRATION_DEFAULTS",
        "CALIBRATION_MODES",
        "COMPUTE_DTYPES",
        "SUBBLOCK_KEYS",
        "AWQ_KEYS",
        "AWQ_DEFAULTS",
        "REFIT_CHANNEL_MODES",
    }
    found: dict[str, Any] = {}
    cfg_py = repo_root / "ditquant" / "config.py"
    try:
        tree = ast.parse(cfg_py.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in want:
                    try:
                        found[name] = ast.literal_eval(node.value)
                    except (ValueError, SyntaxError):
                        pass
    except OSError:
        pass
    return found


_CLIP_TYPES_FALLBACK = [
    "qwen_image",
    "flux",
    "flux2",
    "sdxl",
    "sd3",
    "stable_diffusion",
    "chroma",
    "wan",
    "ltxv",
    "hunyuan_video",
    "cosmos",
    "lumina2",
]

_MODEL_CLIP_VAE_GUIDE = (
    "Common DiT CLIP / VAE pairings:\n"
    "• Anima: clip=qwen_3_06b_base (type: qwen_image) · vae=qwen_image_vae\n"
    "• Qwen-Image: clip=qwen_2.5_vl_7b (type: qwen_image) · vae=qwen_image_vae\n"
    "• Flux 2 / Klein: clip=qwen_3_4b / mistral3 (type: flux2) · vae=flux2-vae\n"
    "• Z-Image: clip=qwen_3_4b (type: lumina2) · vae=ae\n"
    "• Flux 1 / Chroma: clip=t5xxl / clip_l (type: flux / chroma) · vae=ae\n"
    "• SD3.5: clip=t5xxl / clip_g / clip_l (type: sd3) · vae=sd3_vae\n"
    "• Wan 2.1/2.2: clip=umt5_xxl (type: wan) · vae=wan_2.1_vae\n"
    "• LTX-2: clip=t5xxl (type: ltxv) · vae=ltx_vae"
)


def discover_comfyui_clip_info(comfyui: Path | None) -> tuple[list[str], str]:
    """Read ComfyUI's live `CLIPType` enum and `CLIPLoader.DESCRIPTION` via AST (zero torch import)."""
    types: list[str] = []
    comfy_desc = ""
    if comfyui is not None:
        sd_py = comfyui / "comfy" / "sd.py"
        if sd_py.is_file():
            try:
                tree = ast.parse(sd_py.read_text(encoding="utf-8"))
                for node in tree.body:
                    if isinstance(node, ast.ClassDef) and node.name == "CLIPType":
                        for item in node.body:
                            if isinstance(item, ast.Assign):
                                for tgt in item.targets:
                                    if isinstance(tgt, ast.Name) and not tgt.id.startswith("_"):
                                        types.append(tgt.id.lower())
                        break
            except (OSError, SyntaxError):
                pass
        nodes_py = comfyui / "nodes.py"
        if nodes_py.is_file():
            try:
                tree = ast.parse(nodes_py.read_text(encoding="utf-8"))
                for node in tree.body:
                    if isinstance(node, ast.ClassDef) and node.name == "CLIPLoader":
                        for item in node.body:
                            if (
                                isinstance(item, ast.Assign)
                                and len(item.targets) == 1
                                and isinstance(item.targets[0], ast.Name)
                                and item.targets[0].id == "DESCRIPTION"
                            ):
                                val = ast.literal_eval(item.value)
                                if isinstance(val, str):
                                    comfy_desc = val.strip()
                        break
            except (OSError, SyntaxError, ValueError):
                pass
    if not types:
        types = list(_CLIP_TYPES_FALLBACK)
    # Also include `sdxl` if DualCLIPLoader supports it
    if "sdxl" not in types:
        types.append("sdxl")
    recipes = _MODEL_CLIP_VAE_GUIDE
    if comfy_desc:
        recipes = f"{_MODEL_CLIP_VAE_GUIDE}\n\nComfyUI CLIPLoader:\n{comfy_desc}"
    return types, recipes


def read_model_hints(cfg: BridgeConfig, model_values: list[str]) -> dict[str, Any]:
    """Read embedded `ditquant` calibration CLIP/VAE hints from checkpoint safetensors headers."""
    root_str = str(cfg.repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    try:
        from ditquant.memory import safetensors_metadata
    except Exception:
        return {}
    for val in model_values:
        p = resolve_model_path(cfg, str(val))
        if p is None or not p.is_file():
            continue
        try:
            raw = safetensors_metadata(p).get("ditquant")
            if not raw:
                continue
            meta = json.loads(raw)
        except Exception:
            continue
        cal = meta.get("calibration") or {}
        clip = cal.get("clip") or {}
        vae = cal.get("vae") or {}
        out: dict[str, Any] = {}
        if clip.get("name"):
            out["clip"] = {
                "path": str(clip["name"]),
                "type": str(cal.get("clip_type") or ""),
            }
        if vae.get("name"):
            out["vae"] = {"path": str(vae["name"])}
        if out:
            out["source"] = p.name
            return out
    return {}


def get_schema(repo_root: Path, comfyui: Path | None = None) -> dict[str, Any]:
    """Return the CLI-owned schema used by the frontend for dropdowns, defaults, and visibility."""
    cat = catalog_names(repo_root) or {
        "policies": [],
        "algorithms": ["rtn", "gptq", "ldlq", "gptaq"],
        "scales": ["amax", "mse", "percentile", "none"],
        "dtypes": ["bf16", "fp16"],
        "format_options": {},
    }
    fmt_opts_map = cat.get("format_options") or {}
    cat_public = {k: cat[k] for k in ("policies", "algorithms", "scales", "dtypes")}
    lits = _read_config_literals(repo_root)
    cal_defaults = dict(_FALLBACK_CAL_DEFAULTS)
    if isinstance(lits.get("CALIBRATION_DEFAULTS"), dict):
        cal_defaults.update(lits["CALIBRATION_DEFAULTS"])
    awq_defaults = dict(_FALLBACK_AWQ_DEFAULTS)
    if isinstance(lits.get("AWQ_DEFAULTS"), dict):
        awq_defaults.update(lits["AWQ_DEFAULTS"])
    cal_defaults["awq"] = awq_defaults

    clip_types, clip_recipes = discover_comfyui_clip_info(comfyui)
    algos = list(cat_public["algorithms"])
    return {
        "catalog": cat_public,
        "containers": ["comfy_quant", "metadata"],
        "defaults": list(lits.get("DEFAULT") or ("keep", "error")),
        "format_options": {p: list(fmt_opts_map.get(p, [])) for p in cat_public.get("policies", [])},
        "clip_types": clip_types,
        "clip_recipes": clip_recipes,
        "calibrated_algorithms": [a for a in algos if a != "rtn"],
        "sequential_only_algorithms": ["gptaq"] if "gptaq" in algos else [],
        "calibration_modes": list(lits.get("CALIBRATION_MODES") or ("global", "sequential")),
        "compute_dtypes": list(lits.get("COMPUTE_DTYPES") or ("auto", "fp32", "bf16")),
        "hessian_dtypes": ["fp16", "fp32"],
        "metrics_modes": ["summary", "layer", "off"],
        "refit_channel_modes": list(lits.get("REFIT_CHANNEL_MODES") or ("ls", "energy", "unit_gain")),
        "subblock_keys": {
            k: list(v) for k, v in (lits.get("SUBBLOCK_KEYS") or {
                "global": ["hessian_dir", "hessian_dtype", "groups"],
                "sequential": ["per_block"],
                "ptq": ["damp", "actorder", "block", "carry", "refit_channel", "rtn_frozen"],
                "gptaq": ["alpha", "trust"],
            }).items()
        },
        "calibration_defaults": cal_defaults,
        "compare": {
            "pixels_choices": ["final", "none", "all"],
            "images_steps_choices": ["auto", "final", "all"],
        },
    }


# ---------------------------------------------------------------------------
# Path containment & file discovery
# ---------------------------------------------------------------------------
def slug(text: str) -> str:
    """Keep a model name usable inside a file name."""
    keep = "-_."
    return "".join(c if c.isalnum() or c in keep else "-" for c in text)


def resolve_under(root: Path, rel: str) -> Path | None:
    """Resolve *rel* under *root* (relative or absolute), rejecting escapes."""
    s = str(rel or "")
    if not s or "\x00" in s or len(s) > 4096:
        return None
    candidate = Path(s) if os.path.isabs(s) else (root / s)
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    try:
        resolved.relative_to(root.resolve())
    except ValueError:
        return None
    return resolved


def iter_matching(base: Path, patterns: tuple[str, ...]) -> list[str]:
    """Relative paths of files under *base* matching any glob pattern."""
    if not base.is_dir():
        return []
    found: set[str] = set()
    for pat in patterns:
        for p in base.rglob(pat):
            if p.is_file():
                found.add(str(p.relative_to(base)))
    return sorted(found)


def resolve_config(cfg: BridgeConfig, rel: str) -> Path | None:
    p = resolve_under(cfg.repo_root / "configs", rel)
    return p if (p is not None and p.is_file()) else None


def resolve_sample_spec(cfg: BridgeConfig, rel: str) -> Path | None:
    """Accept a bare name under `samples/` or a relative repo path."""
    s = str(rel or "").strip()
    if not s:
        return None
    p = resolve_under(cfg.repo_root / "samples", s)
    if p is not None and p.is_file():
        return p
    p2 = resolve_under(cfg.repo_root, s)
    return p2 if (p2 is not None and p2.is_file()) else None


def resolve_prompt_file(cfg: BridgeConfig, rel: str) -> Path | None:
    """Resolve a calibration prompt preset under `prompts/`."""
    s = str(rel or "").strip()
    if not s:
        return None
    if s.startswith("prompts/"):
        s = s[len("prompts/"):]
    p = resolve_under(cfg.repo_root / "prompts", s)
    return p if (p is not None and p.is_file()) else None


def _config_folders(cfg: BridgeConfig, config: str | None) -> dict | None:
    """Read optional `calibration.folders` from *config* without importing torch."""
    if not config:
        return None
    p = resolve_config(cfg, config)
    if p is None:
        return None
    try:
        raw, err = _parse_yaml_or_json(p.read_text(encoding="utf-8"), p.suffix)
    except OSError:
        return None
    if err is not None or not isinstance(raw, dict):
        return None
    cal = raw.get("calibration")
    folders = cal.get("folders") if isinstance(cal, dict) else None
    return folders if isinstance(folders, dict) and folders else None


def comfyui_index(cfg: BridgeConfig, config: str | None = None) -> dict | None:
    """Discover ComfyUI models in-process via torch-free `ditquant.paths.model_dirs`.

    Cached by `calibration.folders` signature (empty string for default folders),
    so switching or saving ordinary configs hits cache in 0 ms and Refresh rescans
    in ~5 ms instead of spawning a 3-second Python/torch subprocess.
    """
    if not cfg.comfyui:
        return None
    folders = _config_folders(cfg, config)
    key = json.dumps(folders, sort_keys=True) if folders else ""
    with cfg._index_lock:
        if key not in cfg._index_cache:
            root_str = str(cfg.repo_root)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            try:
                from ditquant import paths as pathsmod

                models_map: dict[str, list[dict[str, str]]] = {}
                roots: set[str] = set()
                ext_map = {
                    "diffusion": ("*.safetensors", "*.sft"),
                    "clip": ("*.safetensors", "*.sft", "*.pt", "*.bin", "*.ckpt"),
                    "vae": ("*.safetensors", "*.sft", "*.pt", "*.bin", "*.ckpt"),
                }
                for kind in ("diffusion", "clip", "vae"):
                    seen: dict[str, str] = {}
                    for d in pathsmod.model_dirs(cfg.comfyui, kind, folders):
                        if not d.is_dir():
                            continue
                        rd = d.resolve()
                        roots.add(str(rd))
                        for rel in iter_matching(rd, ext_map[kind]):
                            seen.setdefault(rel, str((rd / rel).resolve()))
                    models_map[kind] = [{"name": n, "path": p} for n, p in sorted(seen.items())]
                cfg._index_cache[key] = {
                    "comfyui": str(cfg.comfyui),
                    "roots": sorted(roots),
                    "models": models_map,
                }
            except Exception:
                cfg._index_cache[key] = {}
        cached = cfg._index_cache[key]
    return cached or None


def clear_path_cache(cfg: BridgeConfig) -> None:
    with cfg._index_lock:
        cfg._index_cache.clear()


def model_roots(cfg: BridgeConfig, config: str | None = None) -> list[Path]:
    roots: list[Path] = []
    for base in (effective_save_dir(cfg), cfg.models_dir):
        if base not in roots:
            roots.append(base)
    indexes = (
        [comfyui_index(cfg, config) or {}]
        if config
        else list(cfg._index_cache.values()) + [comfyui_index(cfg) or {}]
    )
    for index in indexes:
        for root in index.get("roots", []):
            p = Path(root)
            if p not in roots:
                roots.append(p)
    return roots


def resolve_model_path(cfg: BridgeConfig, value: str, config: str | None = None) -> Path | None:
    for root in model_roots(cfg, config):
        found = resolve_under(root, value)
        if found is not None:
            return found
    return None


def list_configs(cfg: BridgeConfig) -> list[str]:
    return iter_matching(cfg.repo_root / "configs", tuple("*" + e for e in CONFIG_EXTS))


def list_samples(cfg: BridgeConfig) -> list[str]:
    return iter_matching(cfg.repo_root / "samples", ("*.json",))


def list_prompts(cfg: BridgeConfig) -> list[dict[str, Any]]:
    """List calibration prompt presets under `prompts/*.txt` with prompt counts."""
    base = cfg.repo_root / "prompts"
    items: list[dict[str, Any]] = []
    for name in iter_matching(base, ("*.txt",)):
        p = base / name
        n = count_prompts(cfg.repo_root, str(p))
        items.append({"name": name, "path": f"prompts/{name}", "count": n or 0})
    return items


def count_prompts(
    repo_root: Path,
    prompts_path: str | None = None,
    *,
    config_path: Path | None = None,
    max_prompts: int | None = None,
) -> int | None:
    """Count non-empty, non-comment prompts in the resolved prompt file."""
    target: Path | None = None
    if prompts_path:
        p = Path(str(prompts_path)).expanduser()
        if p.is_file():
            target = p
        elif not p.is_absolute():
            if config_path is not None and (config_path.parent / p).is_file():
                target = config_path.parent / p
            elif (repo_root / p).is_file():
                target = repo_root / p
            elif (repo_root / "prompts" / p).is_file():
                target = repo_root / "prompts" / p
    else:
        default_p = repo_root / "prompts" / "default-64.txt"
        if default_p.is_file():
            target = default_p
    if target is None:
        return None
    try:
        n = sum(
            1
            for ln in target.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        )
    except OSError:
        return None
    if max_prompts is not None and isinstance(max_prompts, int) and max_prompts > 0:
        n = min(n, max_prompts)
    return n


def list_model_items(cfg: BridgeConfig, kind: str, config: str | None = None) -> list[dict[str, str]]:
    """Names to display and absolute paths to pass back to the CLI.

    For `diffusion`, merges ComfyUI's indexed models with `save_dir/quantized`
    and `models_dir` (deduplicated by realpath) so newly quantized models and
    `--models-dir` folders always appear in both Quantize and Compare.
    """
    index = comfyui_index(cfg, config)
    listed = (index or {}).get("models", {}).get(kind) or []
    if kind != "diffusion":
        if listed:
            return listed
        dirs = cfg.vae_dirs if kind == "vae" else cfg.clip_dirs
        items: list[dict[str, str]] = []
        seen_real: set[str] = set()
        for sub in dirs:
            for name in iter_matching(cfg.models_dir / sub, ("*.safetensors",)):
                full = str((cfg.models_dir / sub / name).resolve())
                real = os.path.realpath(full)
                if real not in seen_real:
                    seen_real.add(real)
                    items.append({"name": name, "path": full})
        return sorted(items, key=lambda i: i["name"])

    items = []
    seen_real = set()
    for it in listed:
        full = str(it.get("path") or "")
        if not full:
            continue
        real = os.path.realpath(full)
        if real not in seen_real:
            seen_real.add(real)
            items.append({"name": str(it.get("name") or Path(full).name), "path": full})

    # Also include quantized outputs and explicit --models-dir contents
    extra_scans: list[tuple[Path, str]] = [
        (effective_save_dir(cfg) / "quantized", "quantized/"),
        (cfg.models_dir / "quantized", "quantized/"),
    ]
    if not listed or cfg.models_dir_source == "cli":
        for sub in cfg.model_dirs:
            extra_scans.append((cfg.models_dir / sub, ""))
        if cfg.models_dir_source == "cli":
            extra_scans.append((cfg.models_dir, ""))

    for base_dir, prefix in extra_scans:
        if not base_dir.is_dir():
            continue
        for rel in iter_matching(base_dir, ("*.safetensors",)):
            full = str((base_dir / rel).resolve())
            real = os.path.realpath(full)
            if real in seen_real:
                continue
            seen_real.add(real)
            disp = f"{prefix}{rel}" if prefix and not rel.startswith(prefix) else rel
            items.append({"name": disp, "path": full})

    return sorted(items, key=lambda i: i["name"])


# ---------------------------------------------------------------------------
# Lightweight config inspection (read-only UI hints; CLI stays authoritative)
# ---------------------------------------------------------------------------
def _parse_yaml_or_json(text: str, suffix: str = ".yaml") -> tuple[dict | None, str | None]:
    if suffix.lower() == ".json":
        try:
            data = json.loads(text)
            return (data if isinstance(data, dict) else {}), None
        except json.JSONDecodeError as exc:
            return None, f"JSON parse error: {exc}"
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        if data is None:
            return {}, None
        if not isinstance(data, dict):
            return None, "Config root must be a YAML mapping"
        return data, None
    except ImportError:
        try:
            data = json.loads(text)
            return (data if isinstance(data, dict) else {}), None
        except json.JSONDecodeError:
            return None, "PyYAML unavailable for live inspection (CLI Validate still works)"
    except Exception as exc:
        return None, f"YAML parse error: {exc}"


def dump_config_text(raw: dict, fmt: str = "yaml") -> str:
    """Serialize a structured config dict back to clean YAML or JSON."""
    if str(fmt).lower() == "json":
        return json.dumps(raw, indent=2, ensure_ascii=False) + "\n"
    try:
        import yaml  # type: ignore

        return yaml.safe_dump(raw, sort_keys=False, allow_unicode=True, default_flow_style=False)
    except ImportError:
        return json.dumps(raw, indent=2, ensure_ascii=False) + "\n"


def inspect_config_text(
    repo_root: Path, text: str, suffix: str = ".yaml", *, config_path: Path | None = None
) -> dict[str, Any]:
    """Extract effective config metadata, defaults & fast schema warnings for UI."""
    schema = get_schema(repo_root)
    lits = _read_config_literals(repo_root)
    defaults = schema["calibration_defaults"]
    raw, err = _parse_yaml_or_json(text, suffix)
    if err is not None or raw is None:
        return {"ok": False, "parse_error": err or "unable to parse config", "schema_errors": []}

    schema_errors: list[str] = []
    top_allowed = set(lits.get("TOP_KEYS") or ())
    if top_allowed:
        extra_top = sorted(set(raw.keys()) - top_allowed)
        if extra_top:
            schema_errors.append(f"config: unknown key(s) {extra_top}")

    cal_allowed = set(lits.get("CALIBRATION_KEYS") or ())
    subblocks = lits.get("SUBBLOCK_KEYS") or {}
    awq_allowed = set(lits.get("AWQ_KEYS") or ())
    rule_allowed = set(lits.get("RULE_KEYS") or ())
    known_policies = set(schema["catalog"].get("policies") or ()) | set(lits.get("DEFAULT") or ("keep", "error"))

    algo = str(raw.get("algorithm") or "rtn")
    scale = str(raw.get("scale") or "amax")
    rules = raw.get("rules") if isinstance(raw.get("rules"), list) else []

    policies: list[str] = []
    rule_algos: set[str] = {algo}
    rule_only_algos: set[str] = set()
    uses_awq = False
    uses_input_scale = False
    for idx, r in enumerate(rules):
        if not isinstance(r, dict):
            schema_errors.append(f"rules[{idx}]: expected a mapping")
            continue
        if rule_allowed:
            extra_r = sorted(set(r.keys()) - rule_allowed)
            if extra_r:
                schema_errors.append(f"rules[{idx}]: unknown key(s) {extra_r}")
        r_regex = bool(r.get("regex", raw.get("regex", False)))
        raw_match = r.get("match")
        if isinstance(raw_match, list):
            for pat in raw_match:
                if not isinstance(pat, str):
                    continue
                is_slash = len(pat) >= 3 and pat.startswith("/") and pat.endswith("/")
                if r_regex or is_slash:
                    body = pat if r_regex else pat[1:-1]
                    try:
                        re.compile(body)
                    except re.error as exc:
                        schema_errors.append(f"rules[{idx}].match: bad regex {pat!r}: {exc}")
        pol = r.get("policy")
        if isinstance(pol, str):
            if known_policies and pol not in known_policies:
                schema_errors.append(f"rules[{idx}]: unknown policy {pol!r}")
            if pol not in ("keep", "error") and pol not in policies:
                policies.append(pol)
        if isinstance(r.get("algorithm"), str) and r["algorithm"]:
            rule_algos.add(r["algorithm"])
            rule_only_algos.add(r["algorithm"])
        opts = r.get("options")
        if isinstance(opts, dict):
            if opts.get("awq"):
                uses_awq = True
            if opts.get("input_scale") not in (None, False):
                uses_input_scale = True

    cal_raw = raw.get("calibration") if isinstance(raw.get("calibration"), dict) else {}
    if cal_allowed:
        extra_cal = sorted(set(cal_raw.keys()) - cal_allowed)
        if extra_cal:
            schema_errors.append(f"calibration: unknown key(s) {extra_cal} (move mode/ptq keys under sub-blocks)")
    for sb_name, sb_keys in subblocks.items():
        sb_val = cal_raw.get(sb_name)
        if isinstance(sb_val, dict):
            extra_sb = sorted(set(sb_val.keys()) - set(sb_keys))
            if extra_sb:
                schema_errors.append(f"calibration.{sb_name}: unknown key(s) {extra_sb}")
    if isinstance(cal_raw.get("awq"), dict) and awq_allowed:
        extra_awq = sorted(set(cal_raw["awq"].keys()) - awq_allowed)
        if extra_awq:
            schema_errors.append(f"calibration.awq: unknown key(s) {extra_awq}")

    glob = cal_raw.get("global") if isinstance(cal_raw.get("global"), dict) else {}
    seq = cal_raw.get("sequential") if isinstance(cal_raw.get("sequential"), dict) else {}
    ptq = cal_raw.get("ptq") if isinstance(cal_raw.get("ptq"), dict) else {}
    gptaq = cal_raw.get("gptaq") if isinstance(cal_raw.get("gptaq"), dict) else {}
    awq = cal_raw.get("awq") if isinstance(cal_raw.get("awq"), dict) else {}

    eff = dict(defaults)
    for k, v in cal_raw.items():
        if k not in ("global", "sequential", "ptq", "gptaq", "awq"):
            eff[k] = v
    for block in (glob, seq, ptq, gptaq):
        for k, v in block.items():
            eff[k] = v
    eff["awq"] = {**(defaults.get("awq") or {}), **awq}
    eff.setdefault("hessian_dir", None)
    eff.setdefault("groups", None)
    eff.setdefault("prompts", None)

    clip_block = cal_raw.get("clip") if isinstance(cal_raw.get("clip"), dict) else None
    needs_hessian = any(a != "rtn" for a in rule_algos)
    max_p = eff.get("max_prompts") if isinstance(eff.get("max_prompts"), int) else None
    p_count = count_prompts(repo_root, eff.get("prompts"), config_path=config_path, max_prompts=max_p)
    return {
        "ok": True,
        "parse_error": None,
        "schema_errors": schema_errors,
        "format": "json" if suffix.lower() == ".json" else "yaml",
        "raw": raw,
        "algorithm": algo,
        "scale": scale,
        "default": str(raw.get("default") or "keep"),
        "downcast_fp32": raw.get("downcast_fp32"),
        "rules_count": len(rules),
        "policies": policies,
        "rule_algorithms": sorted(rule_algos),
        "needs_hessian": needs_hessian,
        "rule_only_needs_hessian": any(a != "rtn" for a in rule_only_algos),
        "uses_awq": uses_awq,
        "uses_input_scale": uses_input_scale,
        "needs_comfyui": bool(needs_hessian or uses_awq or uses_input_scale),
        "has_clip": bool(clip_block and clip_block.get("path")),
        "clip": clip_block,
        "prompt_count": p_count,
        "calibration_effective": eff,
    }


# ---------------------------------------------------------------------------
# Single-source CLI argv builders (shared by preview, validate, and run)
# ---------------------------------------------------------------------------
def build_flag_args(flags: dict | None) -> list[str]:
    """Map UI flag dict onto `quantize.py` CLI flags.

    Never emits `--policy` (the WebUI always passes a CONFIG file).
    Scoped mode flags are only emitted when consistent with the chosen mode.
    """
    argv: list[str] = []
    f = flags or {}

    mode = str(f.get("mode") or "")
    simple = (
        ("scale", "--scale"),
        ("algorithm", "--algorithm"),
        ("mode", "--mode"),
        ("compute_dtype", "--compute-dtype"),
        ("prompts", "--prompts"),
        ("calib_steps", "--calib-steps"),
        ("calib_resolution", "--calib-resolution"),
        ("metrics", "--metrics"),
    )
    for key, opt in simple:
        val = f.get(key)
        if val not in (None, "", False):
            argv += [opt, str(val)]

    # Mode-scoped flags
    if mode != "sequential":
        for key, opt in (
            ("hessian_dir", "--hessian-dir"),
            ("hessian_dtype", "--hessian-dtype"),
            ("calibration_groups", "--calibration-groups"),
        ):
            val = f.get(key)
            if val not in (None, "", False):
                argv += [opt, str(val)]
    if mode != "global":
        pb = f.get("per_block")
        if pb not in (None, "", False):
            argv += ["--per-block", str(pb)]

    # Tri-state boolean override for --actorder / --no-actorder
    ao = f.get("actorder")
    if ao is True or ao == "true":
        argv.append("--actorder")
    elif ao is False or ao == "false":
        argv.append("--no-actorder")

    fu = f.get("fail_under")
    if fu not in (None, "", False):
        fu_s = str(fu).strip()
        if fu_s:
            if "=" not in fu_s:
                fu_s = "sqnr=" + fu_s
            argv += ["--fail-under", fu_s]

    d = f.get("downcast")
    if d in ("bf16", "fp16"):
        argv += ["-d", d]

    if f.get("calibrate_only"):
        argv.append("--calibrate-only")
    if f.get("requantize"):
        argv.append("--requantize")
    if f.get("verify"):
        argv.append("--verify")
    if f.get("quiet"):
        argv.append("-q")
    if f.get("test"):
        argv.append("-t")
    if f.get("verbose"):
        argv.append("-v")
    return argv


def normalize_dst(dst_raw: str) -> str:
    """Ensure a non-empty destination path ends with `.safetensors`."""
    s = str(dst_raw or "").strip()
    if not s:
        return ""
    if not s.lower().endswith(".safetensors"):
        s += ".safetensors"
    return s


def check_dst_status(cfg: BridgeConfig, dst_raw: str) -> dict[str, Any]:
    """Check whether a quantization output path is valid and whether it already exists."""
    norm = normalize_dst(dst_raw)
    if not norm:
        return {"valid": False, "normalized": "", "exists": False, "error": "output path is empty"}
    base = effective_save_dir(cfg)
    p = resolve_under(base, norm)
    if p is None and base != cfg.models_dir.resolve():
        p = resolve_under(cfg.models_dir, norm)
    if p is None:
        return {
            "valid": False,
            "normalized": norm,
            "exists": False,
            "error": f"output path must stay under save_dir ({base})",
        }
    if p.exists():
        try:
            st = p.stat()
            return {
                "valid": True,
                "normalized": norm,
                "path": str(p),
                "exists": True,
                "size_bytes": int(st.st_size),
                "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
            }
        except OSError:
            return {"valid": True, "normalized": norm, "path": str(p), "exists": True}
    return {"valid": True, "normalized": norm, "path": str(p), "exists": False}


def _config_calibration_hint(
    cfg: BridgeConfig,
    config_name: str,
    *,
    config_path: Path | None = None,
    config_text: str | None = None,
) -> tuple[bool, str, str | None]:
    """Return `(needs_hessian, eff_mode, cfg_hessian_dir)` for lightweight default wiring."""
    text = config_text
    suffix = Path(config_name or "config.yaml").suffix or ".yaml"
    if text is None:
        p = config_path if config_path is not None else resolve_config(cfg, config_name)
        if p is not None and p.is_file():
            try:
                text = p.read_text(encoding="utf-8")
                suffix = p.suffix or suffix
            except OSError:
                text = None
    if not text:
        return False, "global", None
    raw, err = _parse_yaml_or_json(text, suffix)
    if err is not None or not isinstance(raw, dict):
        return False, "global", None
    algo = str(raw.get("algorithm") or "rtn")
    algos = {algo}
    for r in raw.get("rules") or []:
        if isinstance(r, dict) and isinstance(r.get("algorithm"), str) and r["algorithm"]:
            algos.add(r["algorithm"])
    needs_hessian = any(a != "rtn" for a in algos)
    cal = raw.get("calibration") if isinstance(raw.get("calibration"), dict) else {}
    mode = str(cal.get("mode") or "global")
    glob = cal.get("global") if isinstance(cal.get("global"), dict) else {}
    hdir = glob.get("hessian_dir")
    return needs_hessian, mode, (str(hdir).strip() if hdir else None)


def _effective_quantize_flags(
    cfg: BridgeConfig,
    payload: dict,
    *,
    config_path: Path | None = None,
    prompt_override_path: Path | None = None,
) -> dict[str, Any]:
    """Merge UI flags with WebUI's default `--hessian-dir` and optional unsaved prompt path."""
    f = dict(payload.get("flags") or payload.get("overrides") or {})
    if prompt_override_path is not None:
        f["prompts"] = str(prompt_override_path)

    if cfg.hessians_dir is not None and not f.get("hessian_dir"):
        cfg_name = str(payload.get("config") or "")
        cfg_text = payload.get("config_text") if isinstance(payload.get("config_text"), str) else None
        needs_h, cfg_mode, cfg_hdir = _config_calibration_hint(
            cfg, cfg_name, config_path=config_path, config_text=cfg_text
        )
        eff_algo = str(f.get("algorithm") or "")
        if eff_algo and eff_algo != "rtn":
            needs_h = True
        eff_mode = str(f.get("mode") or cfg_mode or "global")
        if (needs_h or f.get("calibrate_only")) and eff_mode != "sequential" and not cfg_hdir:
            f["hessian_dir"] = str(effective_hessians_dir(cfg))
    return f


def _assemble_quantize_argv(
    cfg: BridgeConfig,
    config_arg: str,
    src_args: list[str],
    dst_arg: str | None,
    flags: dict[str, Any],
    *,
    validate_only: bool = False,
) -> list[str]:
    """Single shared CLI assembler for quantize preview, validate, and execution."""
    argv = [sys.executable, str(cfg.repo_root / "main.py"), "quantize"]
    if cfg.comfyui:
        argv += ["--comfyui", str(cfg.comfyui)]
    argv.append(config_arg)
    if validate_only:
        argv += src_args
        return argv + ["--validate-only"] + build_flag_args(flags)
    if flags.get("test"):
        return argv + build_flag_args(flags)
    argv += src_args
    if not flags.get("calibrate_only") and dst_arg is not None:
        argv.append(dst_arg)
    return argv + build_flag_args(flags)


def preview_quantize_argv(cfg: BridgeConfig, payload: dict) -> list[str]:
    """Build preview argv using the exact same assembler as `build_quantize_argv`."""
    f = _effective_quantize_flags(cfg, payload)
    srcs = payload.get("src") or []
    if isinstance(srcs, str):
        srcs = [srcs]
    src_args = [str(s) for s in srcs] or ["<src>"]
    dst = normalize_dst(str(payload.get("dst") or "")) or "<dst.safetensors>"
    return _assemble_quantize_argv(
        cfg,
        str(payload.get("config") or "<config>"),
        src_args,
        dst,
        f,
    )


def build_quantize_argv(
    cfg: BridgeConfig,
    payload: dict,
    *,
    config_override_path: Path | None = None,
    prompt_override_path: Path | None = None,
) -> tuple[list[str] | None, dict | None]:
    config_name = str(payload.get("config") or "")
    config = config_override_path if config_override_path is not None else resolve_config(cfg, config_name)
    if config is None:
        return None, {"error": "config not found or outside configs dir"}
    f = _effective_quantize_flags(
        cfg, payload, config_path=config, prompt_override_path=prompt_override_path
    )

    if f.get("test"):
        return _assemble_quantize_argv(cfg, str(config), [], None, f), None

    srcs_raw = payload.get("src") or []
    if isinstance(srcs_raw, str):
        srcs_raw = [srcs_raw]
    srcs: list[str] = []
    for s in srcs_raw:
        p = resolve_model_path(cfg, str(s), config_name)
        if p is None or not p.is_file():
            return None, {"error": f"invalid src path: {s}"}
        srcs.append(str(p))
    if not srcs:
        return None, {"error": "select at least one source model"}

    if f.get("calibrate_only"):
        if len(srcs) != 1:
            return None, {"error": "--calibrate-only accepts exactly one source model"}
        return _assemble_quantize_argv(cfg, str(config), srcs, None, f), None

    dst_raw = normalize_dst(str(payload.get("dst") or ""))
    base = effective_save_dir(cfg)
    dst = resolve_under(base, dst_raw)
    if dst is None and base != cfg.models_dir.resolve():
        dst = resolve_under(cfg.models_dir, dst_raw)
    if dst is None:
        return None, {"error": f"invalid output path (must stay under {base})"}
    return _assemble_quantize_argv(cfg, str(config), srcs, str(dst), f), None


def build_validate_argv(
    cfg: BridgeConfig,
    payload: dict,
    *,
    config_override_path: Path | None = None,
    prompt_override_path: Path | None = None,
) -> tuple[list[str] | None, dict | None]:
    config_name = str(payload.get("config") or "")
    config = config_override_path if config_override_path is not None else resolve_config(cfg, config_name)
    if config is None:
        return None, {"ok": False, "errors": ["config not found"], "exit_code": 2}
    srcs_raw = payload.get("src") or []
    if isinstance(srcs_raw, str):
        srcs_raw = [srcs_raw]
    srcs: list[str] = []
    for s in srcs_raw:
        p = resolve_model_path(cfg, str(s), config_name)
        if p is not None and p.is_file():
            srcs.append(str(p))
    f = _effective_quantize_flags(
        cfg, payload, config_path=config, prompt_override_path=prompt_override_path
    )
    return _assemble_quantize_argv(cfg, str(config), srcs, None, f, validate_only=True), None


def extract_validate_json(proc: subprocess.CompletedProcess) -> dict:
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
                obj.setdefault("ok", False)
                obj["exit_code"] = proc.returncode
                return obj
            except json.JSONDecodeError:
                continue
    detail = (proc.stderr or proc.stdout or "").strip().splitlines()
    return {
        "ok": False,
        "errors": ["CLI did not emit validate JSON"] + detail[-10:],
        "exit_code": proc.returncode,
    }


def _compare_option_args(cfg: BridgeConfig, payload: dict, dest: Path | None) -> list[str]:
    argv: list[str] = []
    cache_dir = effective_compare_cache_dir(cfg)
    argv += ["--cache-dir", str(cache_dir)]
    if payload.get("no_cache"):
        argv.append("--no-cache")
    pixels = str(payload.get("pixels") or "final")
    if pixels in ("none", "final", "all"):
        argv += ["--pixels", pixels]
    if payload.get("images", True):
        argv += ["--images", "cache"]
        img_steps = str(payload.get("images_steps") or "auto")
        if img_steps in ("final", "all"):
            argv += ["--images-steps", img_steps]
    selected_samples = payload.get("samples_selected")
    if isinstance(selected_samples, list) and selected_samples:
        clean_sel = [str(s).strip() for s in selected_samples if str(s).strip()]
        if clean_sel:
            argv += ["--samples", ",".join(clean_sel)]
    for key, opt in (
        ("clip", "--clip"),
        ("clip_type", "--clip-type"),
        ("vae", "--vae"),
        ("max_samples", "--max-samples"),
        ("sample_order", "--sample-order"),
        ("steps", "--steps"),
        ("width", "--width"),
        ("height", "--height"),
        ("cfg", "--cfg"),
        ("seed", "--seed"),
    ):
        if isinstance(selected_samples, list) and selected_samples and key in ("max_samples", "sample_order"):
            continue
        val = payload.get(key)
        if val not in (None, "", False):
            if key == "sample_order" and str(val) in ("sequential", "custom"):
                continue
            argv += [opt, str(val)]
    if payload.get("force"):
        argv.append("--force")
    return argv


def _assemble_compare_argv(
    cfg: BridgeConfig,
    model_args: list[str],
    spec_arg: str,
    dest: Path,
    payload: dict,
) -> list[str]:
    """Single shared CLI assembler for compare preview and execution."""
    argv = [
        sys.executable,
        str(cfg.repo_root / "main.py"),
        "compare",
        *model_args,
        "--input",
        spec_arg,
        "--comfyui",
        str(cfg.comfyui or "<COMFYUI_PATH>"),
        "--json",
        str(dest),
    ]
    return argv + _compare_option_args(cfg, payload, dest)


def preview_compare_argv(cfg: BridgeConfig, payload: dict) -> list[str]:
    models = payload.get("models") or []
    if not isinstance(models, list):
        models = []
    pos = [str(m) for m in models if m]
    if not pos:
        pos = ["<ref.safetensors>", "<cand.safetensors>"]
    elif len(pos) == 1:
        pos.append("<cand.safetensors>")
    spec = str(payload.get("input") or "<sample_spec.json>")
    run_name = str(payload.get("run") or "<auto-run>")
    dest = cfg.results_dir / f"{run_name}.json"
    return _assemble_compare_argv(cfg, pos, spec, dest, payload)


def build_compare_argv(
    cfg: BridgeConfig,
    payload: dict,
    *,
    spec_override_path: Path | None = None,
) -> tuple[list[str] | None, str | None, dict | None]:
    if not cfg.comfyui:
        return None, None, {"error": "start the server with --comfyui to run model comparison"}
    models = payload.get("models") or []
    if not isinstance(models, list) or len(models) < 2:
        return None, None, {"error": "select a reference model and at least one candidate model"}
    paths: list[str] = []
    for m in models:
        p = resolve_model_path(cfg, str(m))
        if p is None or not p.is_file():
            return None, None, {"error": f"invalid model path: {m}"}
        paths.append(str(p))
    spec = spec_override_path if spec_override_path is not None else resolve_sample_spec(cfg, str(payload.get("input") or ""))
    if spec is None:
        return None, None, {"error": "invalid sample spec path"}
    if payload.get("run"):
        run = str(payload["run"]).strip()
        if len(run) > 180:
            return None, None, {"error": "run name is too long (max 180 characters)"}
    else:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        ref_part = slug(Path(paths[0]).stem)[:36].strip("-_.") or "ref"
        sig = hashlib.sha256("|".join(paths).encode("utf-8")).hexdigest()[:4]
        run = f"{stamp}-{ref_part}-{len(paths)}m-{sig}"
    dest = resolve_under(cfg.results_dir, f"{run}.json")
    if dest is None:
        return None, None, {"error": "invalid run name"}
    return _assemble_compare_argv(cfg, paths, str(spec), dest, payload), run, None


# ---------------------------------------------------------------------------
# Progress normalization
# ---------------------------------------------------------------------------
def normalize_progress(raw: dict) -> dict[str, Any]:
    """Normalize any CLI `PROGRESS` JSON payload into one consistent UI schema."""
    if "phase" in raw:
        i = int(raw.get("i", 0))
        n = int(raw.get("n", 0))
        step = raw.get("step")
        steps = raw.get("steps")
        if n > 0:
            in_frac = (min(1.0, float(step) / max(1, int(steps))) if (step is not None and steps and i < n) else 0.0)
            pct = round(min(100.0, 100.0 * (i + in_frac) / n), 1)
        else:
            pct = 0.0
        return {
            "phase": str(raw.get("phase") or "running"),
            "i": i,
            "n": n,
            "pct": pct,
            "step": int(step) if step is not None else None,
            "steps": int(steps) if steps is not None else None,
            "label": str(raw.get("label") or ""),
            "elapsed_s": raw.get("elapsed_s"),
            "eta_s": raw.get("eta_s"),
        }
    # Legacy compare_latents format: {done, total, model, sample, seconds}
    if "done" in raw and "total" in raw:
        done = int(raw.get("done", 0))
        total = int(raw.get("total", 0))
        pct = round(min(100.0, 100.0 * done / total), 1) if total > 0 else 0.0
        label = f"{raw.get('model', '')}/{raw.get('sample', '')}".strip("/")
        return {
            "phase": "samples",
            "i": done,
            "n": total,
            "pct": pct,
            "step": None,
            "steps": None,
            "label": label,
            "seconds": raw.get("seconds"),
            "elapsed_s": None,
            "eta_s": None,
        }
    # Legacy quantize format: {i, n, layer}
    i = int(raw.get("i", 0))
    n = int(raw.get("n", 0))
    pct = round(min(100.0, 100.0 * i / n), 1) if n > 0 else 0.0
    return {
        "phase": "quantize",
        "i": i,
        "n": n,
        "pct": pct,
        "step": None,
        "steps": None,
        "label": str(raw.get("layer") or ""),
        "elapsed_s": None,
        "eta_s": None,
    }


def subprocess_env() -> dict[str, str]:
    """Environment for CLI subprocesses: unbuffered output + structured JSON progress."""
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["DITQUANT_PROGRESS_JSON"] = "1"
    return env


# ---------------------------------------------------------------------------
# Compare runs / results / images (supports flat `<run>.json` + `<run>.images/`
# and nested `<run>/results.json` + `<run>/images/`)
# ---------------------------------------------------------------------------
def _find_compare_json(cfg: BridgeConfig, name: str) -> Path | None:
    if not name:
        return None
    flat = resolve_under(cfg.results_dir, f"{name}.json")
    if flat is not None and flat.is_file():
        return flat
    nested = resolve_under(cfg.results_dir, f"{name}/results.json")
    if nested is not None and nested.is_file():
        return nested
    return None


_AUTO_RUN_RE = re.compile(r"^\d{8}-\d{6}-")


def _short_cand_label(cand_name: str, ref_stem: str) -> str:
    """Trim redundant `<ref_stem>-` prefix from quantized candidate labels."""
    if not ref_stem or cand_name == ref_stem:
        return cand_name
    for sep in ("-", "_", "."):
        pref = ref_stem + sep
        if cand_name.startswith(pref) and len(cand_name) > len(pref) + 1:
            return cand_name[len(pref):]
    return cand_name


def list_compare_runs(cfg: BridgeConfig) -> list[dict[str, Any]]:
    base = cfg.results_dir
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

    runs: list[dict[str, Any]] = []
    for run_name, f in entries:
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        imgs = obj.get("images") or {}
        img_count = sum(
            len(files)
            for by_sample in imgs.values()
            if isinstance(by_sample, dict)
            for files in by_sample.values()
            if isinstance(files, list)
        )
        raw_models = obj.get("models") or []
        models = [m.get("name") if isinstance(m, dict) else str(m) for m in raw_models]
        ref_obj = raw_models[0] if raw_models and isinstance(raw_models[0], dict) else {}
        ref_stem = (
            Path(str(ref_obj.get("path") or "")).stem
            if ref_obj.get("path")
            else str(obj.get("reference") or (models[0] if models else ""))
        )
        cand_raw = models[1:] if len(models) > 1 else []
        cand_labels = [_short_cand_label(c, ref_stem) for c in cand_raw]
        is_auto = bool(_AUTO_RUN_RE.match(run_name))
        if is_auto and ref_stem:
            display_title = f"{ref_stem} · {len(cand_raw)} cand" if cand_raw else ref_stem
        else:
            display_title = run_name
        runs.append({
            "name": run_name,
            "display_title": display_title,
            "ref_label": ref_stem,
            "cand_labels": cand_labels,
            "created": obj.get("created"),
            "reference": obj.get("reference"),
            "models": models,
            "sample_count": len(obj.get("samples") or []),
            "summary": obj.get("summary") or [],
            "pixel_summary": obj.get("pixel_summary") or [],
            "has_images": bool(img_count),
            "image_count": img_count,
            "sampling_sec_per_img": obj.get("sampling_sec_per_img") or {},
        })
    return runs


def load_compare_result(cfg: BridgeConfig, name: str) -> tuple[dict | None, str | None]:
    p = _find_compare_json(cfg, name)
    if p is None:
        return None, "result not found"
    try:
        return json.loads(p.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"unreadable result: {exc}"


def resolve_compare_image(cfg: BridgeConfig, run: str, file: str) -> Path | None:
    if not file:
        return None
    cache_p = resolve_under(effective_compare_cache_dir(cfg), file)
    if cache_p is not None and cache_p.suffix.lower() == ".png" and cache_p.is_file():
        return cache_p
    if not run:
        return None
    for rel in (f"{run}.images/{file}", f"{run}/images/{file}"):
        p = resolve_under(cfg.results_dir, rel)
        if p is not None and p.suffix.lower() == ".png" and p.is_file():
            return p
    return None


def preview_delete_compare_runs(cfg: BridgeConfig, names: list[str]) -> dict[str, Any]:
    """Compute cache files that will drop to refcount 0 if *names* are deleted."""
    cc = _compare_cache_mod(cfg)
    clean = [str(n or "").strip() for n in names if str(n or "").strip()]
    return cc.preview_delete_orphans(cfg.results_dir, effective_compare_cache_dir(cfg), clean)


def delete_compare_runs(
    cfg: BridgeConfig,
    names: list[str],
    *,
    delete_orphans: bool = False,
) -> dict[str, Any]:
    """Safely delete one or more saved comparison runs (+ optional newly orphaned cache files)."""
    cc = _compare_cache_mod(cfg)
    cache_dir = effective_compare_cache_dir(cfg)
    clean_names: list[str] = []
    deleted: list[str] = []
    errors: list[str] = []
    for raw_name in names:
        name = str(raw_name or "").strip()
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            errors.append(f"invalid run name: {raw_name!r}")
            continue
        clean_names.append(name)

    candidate_refs: set[str] = set()
    if delete_orphans and clean_names:
        run_to_refs, _, _ = cc.collect_results_refs(cfg.results_dir)
        for name in clean_names:
            candidate_refs |= run_to_refs.get(name, set())

    for name in clean_names:
        removed = False
        flat_json = resolve_under(cfg.results_dir, f"{name}.json")
        flat_imgs = resolve_under(cfg.results_dir, f"{name}.images")
        nested_dir = resolve_under(cfg.results_dir, name)
        try:
            if flat_json is not None and flat_json.is_file():
                flat_json.unlink()
                removed = True
            if flat_imgs is not None and flat_imgs.is_dir():
                shutil.rmtree(flat_imgs)
                removed = True
            if (
                nested_dir is not None
                and nested_dir.is_dir()
                and nested_dir != cfg.results_dir.resolve()
                and (nested_dir / "results.json").is_file()
            ):
                shutil.rmtree(nested_dir)
                removed = True
        except OSError as exc:
            errors.append(f"{name}: {exc}")
            continue
        if removed:
            deleted.append(name)
        else:
            errors.append(f"{name}: run not found")

    cache_deleted_files = 0
    cache_freed_bytes = 0
    if delete_orphans and deleted and candidate_refs:
        # Re-check remaining results on disk so only true refcount==0 files are removed.
        _, remaining_files, _ = cc.collect_results_refs(cfg.results_dir)
        orphan_rels = sorted(candidate_refs - set(remaining_files.keys()))
        if orphan_rels:
            cres = cc.delete_compare_cache(cfg.results_dir, cache_dir, rel_paths=orphan_rels)
            cache_deleted_files = int(cres.get("deleted_files") or 0)
            cache_freed_bytes = int(cres.get("freed_bytes") or 0)
            if cres.get("errors"):
                errors.extend(cres["errors"])

    return {
        "ok": len(errors) == 0,
        "deleted": deleted,
        "errors": errors,
        "cache_deleted_files": cache_deleted_files,
        "cache_freed_bytes": cache_freed_bytes,
    }


def list_compare_cache(cfg: BridgeConfig) -> dict[str, Any]:
    """List cached models in `effective_compare_cache_dir(cfg)` with live run refcounts."""
    cc = _compare_cache_mod(cfg)
    return cc.list_compare_cache(cfg.results_dir, effective_compare_cache_dir(cfg))


def delete_compare_cache(
    cfg: BridgeConfig,
    *,
    shas: list[str] | None = None,
    prune_unused: bool = False,
) -> dict[str, Any]:
    """Delete selected models or prune all unreferenced compare cache files."""
    cc = _compare_cache_mod(cfg)
    return cc.delete_compare_cache(
        cfg.results_dir,
        effective_compare_cache_dir(cfg),
        shas=shas,
        prune_unused=prune_unused,
    )


# ---------------------------------------------------------------------------
# Hessian cache inspection & cleanup (`--hessians-dir`, default `output/hessians`)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Safetensors header inspection (Layer Tree) & torch-free Hessian Cache Check
# ---------------------------------------------------------------------------
@lru_cache(maxsize=64)
def _read_safetensors_header_cached(realpath: str, size: int, mtime_ns: int) -> dict[str, Any]:
    """Read only the JSON header of a `.safetensors` file (stdlib-only, zero torch)."""
    try:
        with open(realpath, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return {}
            (length,) = struct.unpack("<Q", raw_len)
            if length <= 0 or length > 128 * 1024 * 1024:
                return {}
            header = json.loads(f.read(length))
        return header if isinstance(header, dict) else {}
    except (OSError, struct.error, ValueError):
        return {}


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    try:
        st = path.stat()
        return _read_safetensors_header_cached(os.path.realpath(path), st.st_size, st.st_mtime_ns)
    except OSError:
        return {}


def inspect_model_layers(cfg: BridgeConfig, model_val: str, config: str | None = None) -> dict[str, Any]:
    """Return every `.weight` tensor's name, shape, dtype & structural reject info (<5ms, zero torch)."""
    p = resolve_model_path(cfg, str(model_val or ""), config)
    if p is None or not p.is_file():
        return {"ok": False, "error": "model file not found"}
    header = _read_safetensors_header(p)
    if not header:
        return {"ok": False, "error": f"could not read safetensors header: {p.name}"}
    root_str = str(cfg.repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from ditquant import selection

    meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    already_quantized = bool(meta.get("_quantization_metadata") or meta.get("ditquant"))
    layers: list[dict[str, Any]] = []
    total_tensors = 0
    base_count = 0
    for key, info in header.items():
        if key == "__metadata__" or not isinstance(info, dict):
            continue
        total_tensors += 1
        if key.endswith(".comfy_quant") or key.endswith(".weight_scale"):
            already_quantized = True
        if not key.endswith(".weight"):
            continue
        layer = key[: -len(".weight")]
        shape = tuple(int(d) for d in (info.get("shape") or ()))
        dtype = str(info.get("dtype") or "")
        rej = selection.rejected(layer, shape)
        if rej is None:
            base_count += 1
        entry: dict[str, Any] = {"n": layer, "s": list(shape), "d": dtype}
        if rej is not None:
            entry["r"] = rej
            if rej == "denylist":
                entry["t"] = sorted(selection.deny_tokens(layer))
        layers.append(entry)
    layers.sort(key=lambda x: x["n"])
    try:
        size_bytes = int(p.stat().st_size)
    except OSError:
        size_bytes = 0
    return {
        "ok": True,
        "name": p.name,
        "path": str(p),
        "size_bytes": size_bytes,
        "total_tensors": total_tensors,
        "weight_count": len(layers),
        "base_quantizable": base_count,
        "already_quantized": already_quantized,
        "layers": layers,
    }


def _read_hessian_manifest(path: Path) -> dict[str, Any]:
    """Read the `ditquant` JSON manifest inside a Hessian bundle (stdlib-only, zero torch)."""
    header = _read_safetensors_header(path)
    raw_meta = (header.get("__metadata__") or {}).get("ditquant") if isinstance(header, dict) else None
    if not raw_meta:
        return {}
    try:
        out = json.loads(raw_meta)
        return out if isinstance(out, dict) else {}
    except ValueError:
        return {}


def _prompt_hash16(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _load_prompt_lines(
    repo_root: Path,
    prompts_path: str | None = None,
    *,
    prompt_text: str | None = None,
    config_path: Path | None = None,
    max_prompts: int | None = None,
) -> list[str]:
    """Resolve and parse calibration prompt lines identically to `ditquant.sample_input`."""
    if prompt_text is not None:
        raw_text = prompt_text
    else:
        target: Path | None = None
        if prompts_path:
            p = Path(str(prompts_path)).expanduser()
            if p.is_file():
                target = p
            elif not p.is_absolute():
                for cand in (
                    (config_path.parent / p) if config_path is not None else None,
                    repo_root / p,
                    repo_root / "prompts" / p,
                    repo_root / "prompts" / f"{p}.txt",
                ):
                    if cand is not None and cand.is_file():
                        target = cand
                        break
        else:
            for cand in (
                repo_root / "prompts" / "default-64.txt",
                repo_root / "ditquant" / "data" / "prompts.txt",
            ):
                if cand.is_file():
                    target = cand
                    break
        if target is None:
            return []
        try:
            raw_text = target.read_text(encoding="utf-8")
        except OSError:
            return []
    lines = [
        ln.strip()
        for ln in raw_text.splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if max_prompts is not None and isinstance(max_prompts, int) and max_prompts > 0:
        lines = lines[:max_prompts]
    return lines


def _known_prompt_presets_by_hashes(cfg: BridgeConfig) -> list[tuple[str, list[str]]]:
    """Map every `prompts/*.txt` preset to its per-line prompt hashes for friendly display."""
    base = cfg.repo_root / "prompts"
    out: list[tuple[str, list[str]]] = []
    for name in iter_matching(base, ("*.txt",)):
        lines = _load_prompt_lines(cfg.repo_root, str(base / name))
        if lines:
            out.append((name, [_prompt_hash16(p) for p in lines]))
    return out


def _identify_prompt_preset(
    prompt_hashes: list[str] | None, known: list[tuple[str, list[str]]]
) -> str:
    if not prompt_hashes:
        return ""
    want = Counter(prompt_hashes)
    n = len(prompt_hashes)
    for name, phs in known:
        if len(phs) == n and Counter(phs) == want:
            return name
        if len(phs) > n and phs[:n] == prompt_hashes:
            return f"{name}[:{n}]"
    return ""


def _hessian_settings_parts(
    source_sha: str,
    arch: str,
    clip_rec: dict | None,
    steps: int,
    resolution: int,
    cfg_val: float,
    seed: int,
    sampler: str,
    scheduler: str,
    negative: str,
    compute_dtype: str,
) -> list[str]:
    clip = clip_rec or {}
    parts = [
        source_sha,
        arch,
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


def _settings_key_from_manifest(meta: dict[str, Any]) -> str | None:
    try:
        src_sha = (meta.get("source") or {}).get("sha256_16")
        arch = meta.get("arch")
        if not src_sha or not arch:
            return None
        parts = _hessian_settings_parts(
            src_sha,
            arch,
            meta.get("clip") if isinstance(meta.get("clip"), dict) else None,
            int(meta["steps"]),
            int(meta["resolution"]),
            float(meta["cfg"]),
            int(meta["seed"]),
            str(meta["sampler"]),
            str(meta["scheduler"]),
            str(meta.get("negative", "") or ""),
            str(meta.get("compute_dtype", "auto")),
        )
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]
    except (KeyError, TypeError, ValueError):
        return None


def _covered_hashes_from_manifest(meta: dict[str, Any]) -> list[str] | None:
    hashes = meta.get("prompt_hashes")
    if isinstance(hashes, list) and all(isinstance(h, str) for h in hashes):
        hhash = hashlib.sha256("\n".join(hashes).encode()).hexdigest()[:16]
        if meta.get("prompts") == hhash:
            return hashes
    return None


def check_hessian_cache(cfg: BridgeConfig, payload: dict) -> dict[str, Any]:
    """Predict whether the current Quantize config + checkpoint will hit `hessians_dir` (zero torch)."""
    root_str = str(cfg.repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from ditquant import paths as pathsmod
    from ditquant import provenance, selection

    config_name = str(payload.get("config") or "")
    cfg_path = resolve_config(cfg, config_name) if config_name else None
    cfg_text = payload.get("config_text") if isinstance(payload.get("config_text"), str) else None
    suffix = Path(config_name or "config.yaml").suffix or ".yaml"
    if cfg_text is None and cfg_path is not None:
        try:
            cfg_text = cfg_path.read_text(encoding="utf-8")
            suffix = cfg_path.suffix or suffix
        except OSError:
            cfg_text = None
    if not cfg_text:
        return {"status": "none", "reason": "no config loaded"}

    info = inspect_config_text(cfg.repo_root, cfg_text, suffix, config_path=cfg_path)
    if not info.get("ok"):
        return {"status": "none", "reason": "config has parse errors"}

    flags = dict(payload.get("flags") or {})
    eff_algo = str(flags.get("algorithm") or info.get("algorithm") or "rtn")
    eff_cal = dict(info.get("calibration_effective") or {})
    eff_mode = str(flags.get("mode") or eff_cal.get("mode") or "global")
    needs_hessian = bool(info.get("needs_hessian")) or (eff_algo != "rtn") or bool(flags.get("calibrate_only"))
    if not needs_hessian:
        return {"status": "none", "reason": "RTN does not use Hessian bundles"}
    if eff_mode == "sequential":
        return {"status": "none", "reason": "sequential mode computes Hessians per-block on the fly"}

    srcs = payload.get("src") or []
    if isinstance(srcs, str):
        srcs = [srcs]
    src_path = resolve_model_path(cfg, str(srcs[0]), config_name) if srcs else None
    if src_path is None or not src_path.is_file():
        return {"status": "none", "reason": "select a source model to check Hessian cache"}

    hdir_raw = str(flags.get("hessian_dir") or eff_cal.get("hessian_dir") or "").strip()
    hdir = Path(hdir_raw).expanduser().resolve() if hdir_raw else effective_hessians_dir(cfg)

    header = _read_safetensors_header(src_path)
    base_targets: dict[str, tuple[int, ...]] = {}
    for key, tinfo in header.items():
        if key == "__metadata__" or not isinstance(tinfo, dict) or not key.endswith(".weight"):
            continue
        layer = key[: -len(".weight")]
        shape = tuple(int(d) for d in (tinfo.get("shape") or ()))
        if selection.rejected(layer, shape) is None:
            base_targets[layer] = shape
    blob = "\n".join(f"{layer}:{','.join(str(d) for d in dims)}" for layer, dims in sorted(base_targets.items()))
    sig16 = hashlib.sha256(blob.encode()).hexdigest()[:16]
    arch = hashlib.sha256(f"rules-1\n{sig16}".encode()).hexdigest()[:16]
    source_sha = provenance.file_sha16(src_path)

    # Resolve CLIP identity identically to `calibration._clip_identity`
    clip_cfg = eff_cal.get("clip") if isinstance(eff_cal.get("clip"), dict) else {}
    clip_rec: dict[str, Any] | None = None
    if clip_cfg.get("path"):
        cpath: str | Path = str(clip_cfg["path"])
        try:
            cpath = pathsmod.resolve_model(cpath, cfg.comfyui, "clip", eff_cal.get("folders"))
        except FileNotFoundError:
            pass
        clip_rec = dict(provenance._file(cpath) or {})
        clip_rec["type"] = str(clip_cfg.get("type") or "stable_diffusion")

    steps = int(flags.get("calib_steps") or eff_cal.get("steps") or 30)
    resolution = int(flags.get("calib_resolution") or eff_cal.get("resolution") or 1024)
    cfg_val = float(eff_cal.get("cfg") if eff_cal.get("cfg") is not None else 5.0)
    seed = int(eff_cal.get("seed") if eff_cal.get("seed") is not None else 39)
    sampler = str(eff_cal.get("sampler") or "euler")
    scheduler = str(eff_cal.get("scheduler") or "simple")
    negative = str(eff_cal.get("negative") or "")
    compute_dtype = str(flags.get("compute_dtype") or eff_cal.get("compute_dtype") or "auto")

    prompt_text = payload.get("prompt_text") if isinstance(payload.get("prompt_text"), str) else None
    prompts_arg = flags.get("prompts") or eff_cal.get("prompts")
    max_p = eff_cal.get("max_prompts") if isinstance(eff_cal.get("max_prompts"), int) else None
    prompts = _load_prompt_lines(
        cfg.repo_root,
        str(prompts_arg) if prompts_arg else None,
        prompt_text=prompt_text,
        config_path=cfg_path,
        max_prompts=max_p,
    )
    run_hashes = [_prompt_hash16(p) for p in prompts]
    prompts_hash = hashlib.sha256("\n".join(prompts).encode()).hexdigest()[:16]

    parts = _hessian_settings_parts(
        source_sha, arch, clip_rec, steps, resolution, cfg_val, seed, sampler, scheduler, negative, compute_dtype
    )
    settings_key = hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]
    exact_key = hashlib.sha256("|".join(parts + [prompts_hash]).encode()).hexdigest()[:12]

    exact_file = hdir / f"{source_sha}-{exact_key}.safetensors"
    cum_file = hdir / f"{source_sha}-{settings_key}-cum.safetensors"
    base_layer_count = len(base_targets)

    # 1. Exact bundle check
    if exact_file.is_file():
        m = _read_hessian_manifest(exact_file)
        blayers = len(m.get("layers") or ())
        return {
            "status": "exact",
            "matched_file": exact_file.name,
            "covered_prompts": len(run_hashes),
            "total_prompts": len(run_hashes),
            "missing_prompts": 0,
            "bundle_layers": blayers,
            "base_layers": base_layer_count,
            "partial_layers": bool(blayers and blayers < base_layer_count),
            "settings_key": settings_key,
            "exact_key": exact_key,
            "hessian_dir": str(hdir),
        }

    # 2. Cumulative bundle check
    if cum_file.is_file():
        m = _read_hessian_manifest(cum_file)
        cov = _covered_hashes_from_manifest(m)
        blayers = len(m.get("layers") or ())
        if cov is not None:
            left = Counter(cov)
            missing_cnt = 0
            for h in run_hashes:
                if left[h] > 0:
                    left[h] -= 1
                else:
                    missing_cnt += 1
            if not any(left.values()):
                covered_cnt = len(run_hashes) - missing_cnt
                return {
                    "status": "cumulative" if missing_cnt == 0 else "partial",
                    "matched_file": cum_file.name,
                    "covered_prompts": covered_cnt,
                    "total_prompts": len(run_hashes),
                    "missing_prompts": missing_cnt,
                    "bundle_layers": blayers,
                    "base_layers": base_layer_count,
                    "partial_layers": bool(blayers and blayers < base_layer_count),
                    "settings_key": settings_key,
                    "exact_key": exact_key,
                    "hessian_dir": str(hdir),
                }

    # 3. Miss — inspect existing bundles for the same source checkpoint to explain why!
    same_model_bundles: list[tuple[int, dict[str, Any]]] = []
    if hdir.is_dir():
        want_set = Counter(run_hashes)
        for p in sorted(hdir.glob(f"{source_sha}-*.safetensors")):
            m = _read_hessian_manifest(p)
            if not m or m.get("extras"):
                continue
            diffs: list[str] = []
            if m.get("steps") is not None and int(m["steps"]) != steps:
                diffs.append(f"steps: cache {m['steps']} vs {steps}")
            if m.get("cfg") is not None and float(m["cfg"]) != cfg_val:
                diffs.append(f"cfg: cache {m['cfg']} vs {cfg_val}")
            if m.get("resolution") is not None and int(m["resolution"]) != resolution:
                diffs.append(f"res: cache {m['resolution']} vs {resolution}")
            if m.get("sampler") and str(m["sampler"]) != sampler:
                diffs.append(f"sampler: cache {m['sampler']} vs {sampler}")
            if m.get("scheduler") and str(m["scheduler"]) != scheduler:
                diffs.append(f"scheduler: cache {m['scheduler']} vs {scheduler}")
            if m.get("seed") is not None and int(m["seed"]) != seed:
                diffs.append(f"seed: cache {m['seed']} vs {seed}")
            if str(m.get("negative") or "") != negative:
                diffs.append("negative prompt differs")
            m_clip = m.get("clip") if isinstance(m.get("clip"), dict) else {}
            if clip_rec and (m_clip.get("name") != clip_rec.get("name") or m_clip.get("type") != clip_rec.get("type")):
                diffs.append(f"clip: cache {m_clip.get('name')} vs {clip_rec.get('name')}")
            m_cd = str(m.get("compute_dtype") or "auto")
            if m_cd != compute_dtype:
                diffs.append(f"compute_dtype: cache {m_cd} vs {compute_dtype}")
            cov = _covered_hashes_from_manifest(m) or (m.get("prompt_hashes") if isinstance(m.get("prompt_hashes"), list) else [])
            overlap = sum((Counter(cov) & want_set).values()) if cov else 0
            if not diffs and len(cov) != len(run_hashes) or (cov and overlap < len(run_hashes)):
                diffs.append(f"prompts: {overlap}/{len(run_hashes)} overlap (cache has {m.get('n_prompts', len(cov))})")
            if not diffs:
                diffs.append("different prompt set or arch")
            score = len(diffs) * 100 - overlap
            same_model_bundles.append((
                score,
                {
                    "file": p.name,
                    "n_prompts": m.get("n_prompts"),
                    "layers": len(m.get("layers") or ()),
                    "diffs": diffs[:4],
                },
            ))
    same_model_bundles.sort(key=lambda x: x[0])
    return {
        "status": "miss",
        "matched_file": None,
        "covered_prompts": 0,
        "total_prompts": len(run_hashes),
        "missing_prompts": len(run_hashes),
        "bundle_layers": 0,
        "base_layers": base_layer_count,
        "settings_key": settings_key,
        "exact_key": exact_key,
        "hessian_dir": str(hdir),
        "same_model_count": len(same_model_bundles),
        "closest": same_model_bundles[0][1] if same_model_bundles else None,
    }


def list_hessian_bundles(cfg: BridgeConfig) -> dict[str, Any]:
    """List cached Hessian `.safetensors` bundles under `effective_hessians_dir(cfg)`."""
    base = effective_hessians_dir(cfg)
    known_presets = _known_prompt_presets_by_hashes(cfg)
    files: list[dict[str, Any]] = []
    total_bytes = 0
    if base.is_dir():
        for rel in iter_matching(base, ("*.safetensors",)):
            p = base / rel
            try:
                st = p.stat()
            except OSError:
                continue
            size = int(st.st_size)
            total_bytes += size
            m = _read_hessian_manifest(p)
            src = m.get("source") if isinstance(m.get("source"), dict) else {}
            layers = m.get("layers") if isinstance(m.get("layers"), list) else []
            phs = m.get("prompt_hashes") if isinstance(m.get("prompt_hashes"), list) else None
            preset = _identify_prompt_preset(phs, known_presets)
            files.append({
                "name": rel,
                "size_bytes": size,
                "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime)),
                "mtime_ts": float(st.st_mtime),
                "model": str(src.get("name") or ""),
                "n_prompts": m.get("n_prompts"),
                "steps": m.get("steps"),
                "cfg": m.get("cfg"),
                "resolution": m.get("resolution"),
                "sampler": str(m.get("sampler") or ""),
                "dtype": str(m.get("dtype") or ""),
                "layers": len(layers) if layers else None,
                "is_cumulative": rel.endswith("-cum.safetensors"),
                "prompt_preset": preset,
            })
    files.sort(key=lambda it: it["mtime_ts"], reverse=True)
    for it in files:
        it.pop("mtime_ts", None)
    return {
        "dir": str(base),
        "count": len(files),
        "total_bytes": total_bytes,
        "files": files,
    }


def delete_hessian_bundles(
    cfg: BridgeConfig,
    names: list[str] | None = None,
    *,
    delete_all: bool = False,
) -> dict[str, Any]:
    """Safely delete selected or all Hessian bundles under `effective_hessians_dir(cfg)`."""
    base = effective_hessians_dir(cfg)
    targets = iter_matching(base, ("*.safetensors",)) if delete_all else [str(n or "").strip() for n in (names or [])]
    deleted: list[str] = []
    errors: list[str] = []
    freed_bytes = 0
    for rel in targets:
        if not rel or not rel.lower().endswith(".safetensors"):
            errors.append(f"invalid hessian bundle name: {rel!r}")
            continue
        p = resolve_under(base, rel)
        if p is None or not p.is_file():
            errors.append(f"{rel}: not found")
            continue
        try:
            sz = int(p.stat().st_size)
            p.unlink()
            deleted.append(rel)
            freed_bytes += sz
        except OSError as exc:
            errors.append(f"{rel}: {exc}")
    return {
        "ok": len(errors) == 0,
        "deleted": deleted,
        "freed_bytes": freed_bytes,
        "errors": errors,
    }
