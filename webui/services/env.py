"""Environment discovery, ComfyUI folder resolution, and dynamic CLI schema."""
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
    "max_ram_gb": 8,
    "damp": 0.01,
    "actorder": False,
    "block": 128,
    "carry": True,
    "alpha": 0.25,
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
        from .config_cli import _parse_yaml_or_json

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

