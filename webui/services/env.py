"""Environment discovery, ComfyUI folder resolution, and dynamic CLI schema."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MODEL_DIRS_DEFAULT = ("diffusion_models", "unet")
CLIP_DIRS_DEFAULT = ("text_encoders", "clip")
VAE_DIRS_DEFAULT = ("vae", "VAE")
CONFIG_EXTS = (".json", ".yaml", ".yml")

# Fallback calibration defaults used only if `ditquant/config.py` cannot be read.
_FALLBACK_CAL_DEFAULTS: dict[str, Any] = {
    "mode": "global",
    "per_block": 4,
    "cfg": 5.0,
    "steps": 8,
    "resolution": 1024,
    "aspect_ratios": ["1:1"],
    "sampler": "euler",
    "scheduler": "simple",
    "negative": "worst quality, blurry, jittery, artifacts, distorted",
    "seed": 39,
    "max_prompts": None,
    "max_ram_gb": 8,
    "damp": 0.01,
    "hessian_shrinkage": 0.0,
    "actorder": False,
    "block": 128,
    "carry": True,
    "alpha": 0.25,
    "refit_channel": False,
    "trust": True,
    "rtn_frozen": False,
    "hessian_dtype": "fp32",
    "hessian_block": None,
    "compute_dtype": "auto",
}
_FALLBACK_AWQ_DEFAULTS: dict[str, Any] = {
    "alpha_step": 0.1,
    "tokens_per_step": 32,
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
    user_dir: Path | None = None
    hessians_dir: Path | None = None
    compare_cache_dir: Path | None = None
    model_dirs: tuple[str, ...] = MODEL_DIRS_DEFAULT
    clip_dirs: tuple[str, ...] = CLIP_DIRS_DEFAULT
    vae_dirs: tuple[str, ...] = VAE_DIRS_DEFAULT
    gpu: str | None = None
    gpu_ids: tuple[str, ...] = ()
    _index_cache: dict[str, dict] = field(default_factory=dict)
    _index_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


def effective_save_dir(cfg: BridgeConfig) -> Path:
    """Base directory for relative quantization output paths."""
    return (cfg.save_dir or cfg.models_dir).resolve()


def effective_user_dir(cfg: BridgeConfig) -> Path:
    """Base directory for user-owned configs/, prompts/, and samples/."""
    if cfg.user_dir is not None:
        return cfg.user_dir.resolve()
    env = os.environ.get("DITQUANT_USER_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (cfg.repo_root / "user").resolve()


_ASSET_EXTS: dict[str, tuple[str, ...]] = {
    "configs": CONFIG_EXTS,
    "prompts": (".txt",),
    "samples": (".json",),
}


def normalize_asset_kind(kind: str) -> str | None:
    k = str(kind or "").strip().lower()
    if k in ("config", "configs"):
        return "configs"
    if k in ("prompt", "prompts"):
        return "prompts"
    if k in ("sample", "samples"):
        return "samples"
    return None


def strip_asset_prefix(name: str, kind: str) -> tuple[bool, str]:
    """Return `(is_user, relative_name)` for a config/prompt/sample selector value."""
    s = str(name or "").strip().replace("\\", "/")
    if s.startswith(f"user/{kind}/"):
        return True, s[len(f"user/{kind}/"):].lstrip("/")
    if s.startswith("user/"):
        return True, s[len("user/"):].lstrip("/")
    if s.startswith(f"{kind}/"):
        return False, s[len(f"{kind}/"):].lstrip("/")
    return False, s.lstrip("/")


def user_asset_dir(cfg: BridgeConfig, kind: str) -> Path:
    return (effective_user_dir(cfg) / kind).resolve()


def preset_asset_dir(cfg: BridgeConfig, kind: str) -> Path:
    return (cfg.repo_root / kind).resolve()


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


def effective_inspect_cache_dir(cfg: BridgeConfig) -> Path:
    """Base directory for WebUI-managed Phase 2 `compare-weights` JSON results."""
    return ((cfg.work_dir or (cfg.repo_root / "output")) / "inspect_cache").resolve()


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
def _visible_gpu_env_ids() -> list[str] | None:
    try:
        root = str(Path(__file__).resolve().parents[2])
        if root not in sys.path:
            sys.path.insert(0, root)
        from ditquant.gpu_env import _env_visible_gpu_ids

        return _env_visible_gpu_ids()
    except Exception:
        return None


def _select_visible_gpu_labels(
    entries: list[tuple[str, str]], env_ids: list[str] | None
) -> str | None:
    if not entries:
        return None
    if env_ids is None:
        return " | ".join(label for _, label in entries)
    if not env_ids:
        return None
    dedup = list(dict.fromkeys(env_ids))
    by_id = {gid: label for gid, label in entries}
    selected = [by_id[tok] for tok in dedup if tok in by_id]
    if selected:
        return " | ".join(selected)
    return " | ".join(label for _, label in entries[: len(dedup)])


def detect_gpu_ids() -> tuple[str, ...]:
    """Best-effort visible GPU IDs (respecting CUDA/HIP/ROCR_VISIBLE_DEVICES), zero-torch."""
    try:
        root = str(Path(__file__).resolve().parents[2])
        if root not in sys.path:
            sys.path.insert(0, root)
        from ditquant.gpu_env import visible_gpu_ids

        return tuple(visible_gpu_ids())
    except Exception:
        return ()


def detect_gpu() -> str | None:
    """Best-effort visible GPU names for the env banner (NVIDIA or AMD ROCm); None if unavailable."""
    env_ids = _visible_gpu_env_ids()
    if env_ids is not None and not env_ids:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            names = [ln.strip() for ln in out.stdout.strip().splitlines() if ln.strip()]
            if names:
                return _select_visible_gpu_labels(
                    [(str(i), nm) for i, nm in enumerate(names)], env_ids
                )
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        out = subprocess.run(
            ["amd-smi", "static", "--asic", "--vram", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            data = json.loads(out.stdout)
            entries = data.get("gpu_data") if isinstance(data, dict) else data
            if isinstance(entries, list):
                labeled: list[tuple[str, str]] = []
                for idx, item in enumerate(entries):
                    if not isinstance(item, dict):
                        continue
                    asic = item.get("asic") or {}
                    vram = item.get("vram") or {}
                    size = vram.get("size") if isinstance(vram, dict) else None
                    name = str(asic.get("market_name") or "").strip()
                    if not name:
                        continue
                    gid = str(item.get("gpu") if item.get("gpu") is not None else idx)
                    if isinstance(size, dict) and size.get("value") not in (None, "N/A"):
                        unit = str(size.get("unit") or "MB").strip()
                        labeled.append((gid, f"{name}, {size['value']} {unit}"))
                    else:
                        labeled.append((gid, name))
                if labeled:
                    return _select_visible_gpu_labels(labeled, env_ids)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    try:
        out = subprocess.run(
            ["rocm-smi", "--showproductname", "--csv"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            lines = [ln.strip() for ln in out.stdout.strip().splitlines() if ln.strip()]
            labeled = []
            for idx, ln in enumerate(lines[1:]):
                parts = [p.strip() for p in ln.split(",") if p.strip()]
                if len(parts) >= 2:
                    labeled.append((str(idx), parts[1]))
            if labeled:
                return _select_visible_gpu_labels(labeled, env_ids)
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
            FORMAT_CAPABILITIES,
            FORMAT_OPTION_SPECS,
            FORMAT_SHAPE_RULES,
            POLICIES,
            SCALES,
        )

        return {
            "policies": list(POLICIES),
            "algorithms": list(ALGORITHMS),
            "scales": list(SCALES),
            "dtypes": list(DTYPES),
            "format_options": {k: list(v) for k, v in FORMAT_OPTION_SPECS.items()},
            "format_shape_rules": {k: dict(v) for k, v in FORMAT_SHAPE_RULES.items()},
            "format_capabilities": {k: dict(v) for k, v in FORMAT_CAPABILITIES.items()},
        }
    except Exception:
        return None


def _read_config_literals(repo_root: Path) -> dict[str, Any]:
    """Read literal schema constants from `ditquant/config.py` without importing torch."""
    want = {
        "TOP_KEYS",
        "RULE_KEYS",
        "DEFAULT",
        "SPECIAL_POLICIES",
        "CALIBRATION_KEYS",
        "CALIBRATION_DEFAULTS",
        "CALIBRATION_MODES",
        "COMPUTE_DTYPES",
        "HESSIAN_DTYPES",
        "HESSIAN_BLOCKS",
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
    types = sorted(set(types))
    recipes = _MODEL_CLIP_VAE_GUIDE
    if comfy_desc:
        recipes = f"{_MODEL_CLIP_VAE_GUIDE}\n\nComfyUI CLIPLoader:\n{comfy_desc}"
    return types, recipes


def _ast_eval_str_list(node: ast.AST, env: dict[str, list[str]]) -> list[str] | None:
    """Evaluate simple AST expressions for ComfyUI sampler/scheduler string lists (zero import)."""
    if isinstance(node, (ast.List, ast.Tuple)):
        out: list[str] = []
        for el in node.elts:
            if isinstance(el, ast.Starred):
                sub = _ast_eval_str_list(el.value, env)
                if sub is None:
                    return None
                out.extend(sub)
            elif isinstance(el, ast.Constant) and isinstance(el.value, str):
                out.append(el.value)
        return out
    if isinstance(node, ast.Dict):
        keys = [k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)]
        return keys if keys else None
    if isinstance(node, ast.Name):
        val = env.get(node.id)
        return list(val) if val is not None else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _ast_eval_str_list(node.left, env)
        right = _ast_eval_str_list(node.right, env)
        if left is not None and right is not None:
            return left + right
        return None
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in ("list", "tuple") and len(node.args) == 1:
            return _ast_eval_str_list(node.args[0], env)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "keys" and not node.args:
            return _ast_eval_str_list(node.func.value, env)
    return None


def _dedup_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def discover_comfyui_samplers(comfyui: Path | None) -> tuple[list[str], list[str]]:
    """Read ComfyUI's live `KSampler.SAMPLERS` & `KSampler.SCHEDULERS` via AST (zero torch import)."""
    if comfyui is None:
        return [], []
    samplers_py = comfyui / "comfy" / "samplers.py"
    if not samplers_py.is_file():
        return [], []
    try:
        tree = ast.parse(samplers_py.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return [], []

    env: dict[str, list[str]] = {}
    cls_env: dict[str, list[str]] = {}

    def _collect(
        stmts: list[ast.stmt],
        target_env: dict[str, list[str]],
        lookup_env: dict[str, list[str]],
    ) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                val = _ast_eval_str_list(stmt.value, lookup_env)
                if val is not None:
                    target_env[stmt.targets[0].id] = val
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                val = _ast_eval_str_list(stmt.value, lookup_env)
                if val is not None:
                    target_env[stmt.target.id] = val
            elif (
                isinstance(stmt, ast.AugAssign)
                and isinstance(stmt.op, ast.Add)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id in target_env
            ):
                extra = _ast_eval_str_list(stmt.value, lookup_env)
                if extra is not None:
                    target_env[stmt.target.id] = target_env[stmt.target.id] + extra

    _collect(tree.body, env, env)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "KSampler":
            merged = dict(env)
            _collect(node.body, cls_env, merged)
            break

    samplers = (
        cls_env.get("SAMPLERS")
        or env.get("SAMPLER_NAMES")
        or env.get("KSAMPLER_NAMES")
        or []
    )
    schedulers = (
        cls_env.get("SCHEDULERS")
        or env.get("SCHEDULER_NAMES")
        or env.get("SCHEDULER_HANDLERS")
        or []
    )
    return _dedup_preserve_order(samplers), _dedup_preserve_order(schedulers)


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
        sampling: dict[str, Any] = {}
        if cal.get("steps") is not None:
            try:
                sampling["steps"] = int(cal["steps"])
            except (TypeError, ValueError):
                pass
        if cal.get("cfg") is not None:
            try:
                sampling["cfg"] = float(cal["cfg"])
            except (TypeError, ValueError):
                pass
        res_list: list[int] = []
        if cal.get("resolution") is not None:
            try:
                raw_r = cal["resolution"]
                res_list = [int(x) for x in raw_r] if isinstance(raw_r, list) else [int(raw_r)]
                res_list = [x for x in res_list if x >= 16]
                if res_list:
                    sampling["width"] = res_list[0]
                    sampling["height"] = res_list[0]
            except (TypeError, ValueError):
                res_list = []
        ar_list: list[str] = []
        if cal.get("aspect_ratios") is not None:
            raw_ar = cal["aspect_ratios"]
            if isinstance(raw_ar, list):
                ar_list = [str(x).strip() for x in raw_ar if str(x).strip()]
            elif isinstance(raw_ar, str):
                ar_list = [x.strip() for x in raw_ar.split(",") if x.strip()]
        has_non_square = any(r != "1:1" for r in ar_list)
        if len(res_list) > 1 or has_non_square:
            if res_list:
                sampling["resolution"] = res_list
            if ar_list:
                sampling["aspect_ratios"] = ar_list
        if cal.get("resolution_multiple") is not None:
            try:
                from ditquant.safetensors_meta import normalize_resolution_multiple

                rm = normalize_resolution_multiple(cal["resolution_multiple"])
                if rm is not None:
                    sampling["resolution_multiple"] = rm
            except (TypeError, ValueError):
                pass
        if cal.get("frames") is not None:
            try:
                from ditquant.safetensors_meta import normalize_frames

                nf = normalize_frames(cal["frames"])
                if nf is not None:
                    sampling["frames"] = nf
            except (TypeError, ValueError):
                pass
        if cal.get("sampler"):
            sampling["sampler"] = str(cal["sampler"])
        if cal.get("scheduler"):
            sampling["scheduler"] = str(cal["scheduler"])
        if sampling:
            out["sampling"] = sampling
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
    fmt_shape_map = cat.get("format_shape_rules") or {}
    fmt_cap_map = cat.get("format_capabilities") or {}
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
    samplers, schedulers = discover_comfyui_samplers(comfyui)
    algos = list(cat_public["algorithms"])
    base_defaults = list(lits.get("DEFAULT") or ("keep", "error"))
    all_defaults = list(base_defaults)
    for pol in cat_public.get("policies", []):
        if pol not in all_defaults:
            all_defaults.append(pol)
    return {
        "catalog": cat_public,
        "containers": ["comfy_quant", "metadata"],
        "defaults": all_defaults,
        "special_policies": list(lits.get("SPECIAL_POLICIES") or ("keep", "drop", "error")),
        "format_options": {p: list(fmt_opts_map.get(p, [])) for p in cat_public.get("policies", [])},
        "format_shape_rules": {p: dict(fmt_shape_map.get(p, {})) for p in cat_public.get("policies", [])},
        "format_capabilities": {p: dict(fmt_cap_map.get(p, {})) for p in cat_public.get("policies", [])},
        "clip_types": clip_types,
        "clip_recipes": clip_recipes,
        "samplers": samplers,
        "schedulers": schedulers,
        "calibrated_algorithms": [a for a in algos if a != "rtn"],
        "sequential_only_algorithms": ["gptaq"] if "gptaq" in algos else [],
        "calibration_modes": list(lits.get("CALIBRATION_MODES") or ("global", "sequential")),
        "aspect_ratio_presets": ["1:1", "2:3", "3:2", "4:3", "3:4", "16:9", "9:16"],
        "compute_dtypes": list(lits.get("COMPUTE_DTYPES") or ("auto", "fp32", "bf16")),
        "hessian_dtypes": list(lits.get("HESSIAN_DTYPES") or ("fp32", "corr16")),
        "hessian_blocks": list(lits.get("HESSIAN_BLOCKS") or (256, "diag", 128, 512)),
        "metrics_modes": ["summary", "layer", "off"],
        "refit_channel_modes": list(lits.get("REFIT_CHANNEL_MODES") or ("ls", "energy", "unit_gain")),
        "subblock_keys": {
            k: list(v) for k, v in (lits.get("SUBBLOCK_KEYS") or {
                "global": ["hessian_dir", "hessian_dtype", "hessian_block", "groups"],
                "sequential": ["per_block"],
                "ptq": ["damp", "hessian_shrinkage", "actorder", "block", "carry", "refit_channel", "rtn_frozen"],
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
    is_user, clean = strip_asset_prefix(rel, "configs")
    if not clean:
        return None
    base = user_asset_dir(cfg, "configs") if is_user else preset_asset_dir(cfg, "configs")
    p = resolve_under(base, clean)
    return p if (p is not None and p.is_file()) else None


def resolve_sample_spec(cfg: BridgeConfig, rel: str) -> Path | None:
    """Accept `user/<name>`, bare preset name under `samples/`, or a relative repo path."""
    s = str(rel or "").strip()
    if not s:
        return None
    is_user, clean = strip_asset_prefix(s, "samples")
    if not clean:
        return None
    if is_user:
        p = resolve_under(user_asset_dir(cfg, "samples"), clean)
        return p if (p is not None and p.is_file()) else None
    p = resolve_under(preset_asset_dir(cfg, "samples"), clean)
    if p is not None and p.is_file():
        return p
    p2 = resolve_under(cfg.repo_root, s)
    return p2 if (p2 is not None and p2.is_file()) else None


def resolve_prompt_file(cfg: BridgeConfig, rel: str) -> Path | None:
    """Resolve a calibration prompt preset under `user/prompts/` or `prompts/`."""
    s = str(rel or "").strip()
    if not s:
        return None
    is_user, clean = strip_asset_prefix(s, "prompts")
    if not clean:
        return None
    base = user_asset_dir(cfg, "prompts") if is_user else preset_asset_dir(cfg, "prompts")
    p = resolve_under(base, clean)
    return p if (p is not None and p.is_file()) else None


def save_user_asset(
    cfg: BridgeConfig, kind: str, name: str, text: str
) -> tuple[dict[str, Any] | None, tuple[dict[str, str], int] | None]:
    """Copy-on-Write save: always writes under `<user_dir>/<kind>/`, never mutates built-in presets."""
    k = normalize_asset_kind(kind)
    if k is None:
        return None, ({"error": f"invalid asset kind: {kind}"}, 400)
    if not isinstance(text, str):
        return None, ({"error": "text must be a string"}, 400)
    _, clean = strip_asset_prefix(name, k)
    exts = _ASSET_EXTS[k]
    if not clean or Path(clean).suffix.lower() not in exts:
        return None, ({"error": f"{k[:-1]} name must end in {'/'.join(exts)}"}, 400)
    if k == "samples":
        try:
            obj = json.loads(text)
            if not isinstance(obj, dict) or not isinstance(obj.get("samples"), list):
                return None, ({"error": "sample spec must be a JSON object with a 'samples' list"}, 400)
        except json.JSONDecodeError as exc:
            return None, ({"error": f"invalid JSON: {exc}"}, 400)

    base = user_asset_dir(cfg, k)
    path = resolve_under(base, clean)
    if path is None or path.suffix.lower() not in exts:
        return None, ({"error": f"invalid {k[:-1]} name"}, 400)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    rel = str(path.relative_to(base)).replace("\\", "/")
    canonical = f"user/{rel}"
    try:
        rel_repo = str(path.relative_to(cfg.repo_root)).replace("\\", "/")
    except ValueError:
        rel_repo = str(path)
    out: dict[str, Any] = {
        "ok": True,
        "name": canonical,
        "path": f"user/{k}/{rel}" if k == "prompts" else rel_repo,
        "disk_path": str(path),
        "scope": "user",
    }
    if k == "prompts":
        out["count"] = count_prompts(cfg.repo_root, str(path), user_dir=effective_user_dir(cfg)) or 0
    return out, None


def rename_user_asset(
    cfg: BridgeConfig, kind: str, old_name: str, new_name: str
) -> tuple[dict[str, Any] | None, tuple[dict[str, str], int] | None]:
    """Rename a user-owned file under `<user_dir>/<kind>/` (built-in presets are read-only)."""
    k = normalize_asset_kind(kind)
    if k is None:
        return None, ({"error": f"invalid asset kind: {kind}"}, 400)
    is_user, old_clean = strip_asset_prefix(old_name, k)
    if not is_user or not old_clean:
        return None, ({"error": "only user files under user/ can be renamed (built-in presets are read-only)"}, 400)
    base = user_asset_dir(cfg, k)
    src = resolve_under(base, old_clean)
    if src is None or not src.is_file():
        return None, ({"error": "source user file not found"}, 404)

    _, new_clean = strip_asset_prefix(new_name, k)
    exts = _ASSET_EXTS[k]
    if new_clean and Path(new_clean).suffix.lower() not in exts:
        new_clean = f"{new_clean}{src.suffix}"
    if not new_clean or Path(new_clean).suffix.lower() not in exts:
        return None, ({"error": f"new name must end in {'/'.join(exts)}"}, 400)
    dst = resolve_under(base, new_clean)
    if dst is None or dst.suffix.lower() not in exts:
        return None, ({"error": "invalid target name"}, 400)
    if dst == src:
        return None, ({"error": "new name is identical to the current name"}, 400)
    if dst.exists():
        return None, ({"error": f"target already exists: user/{dst.relative_to(base)}"}, 409)

    dst.parent.mkdir(parents=True, exist_ok=True)
    src.rename(dst)
    parent = src.parent
    while parent != base and parent.is_dir():
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent

    old_rel = str(src.relative_to(base)).replace("\\", "/")
    new_rel = str(dst.relative_to(base)).replace("\\", "/")
    return {
        "ok": True,
        "old_name": f"user/{old_rel}",
        "name": f"user/{new_rel}",
        "path": f"user/{k}/{new_rel}",
        "scope": "user",
    }, None


def delete_user_asset(
    cfg: BridgeConfig, kind: str, name: str
) -> tuple[dict[str, Any] | None, tuple[dict[str, str], int] | None]:
    """Delete a user-owned file under `<user_dir>/<kind>/` (built-in presets are read-only)."""
    k = normalize_asset_kind(kind)
    if k is None:
        return None, ({"error": f"invalid asset kind: {kind}"}, 400)
    is_user, clean = strip_asset_prefix(name, k)
    if not is_user or not clean:
        return None, ({"error": "only user files under user/ can be deleted (built-in presets are read-only)"}, 400)
    base = user_asset_dir(cfg, k)
    target = resolve_under(base, clean)
    if target is None or not target.is_file():
        return None, ({"error": "user file not found"}, 404)
    rel = str(target.relative_to(base)).replace("\\", "/")
    target.unlink()
    parent = target.parent
    while parent != base and parent.is_dir():
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent
    return {"ok": True, "deleted": f"user/{rel}"}, None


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
                    "diffusion": ("*.safetensors", "*.sft", "*.gguf"),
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
    pats = tuple("*" + e for e in CONFIG_EXTS)
    user_items = [f"user/{n}" for n in iter_matching(user_asset_dir(cfg, "configs"), pats)]
    preset_items = iter_matching(preset_asset_dir(cfg, "configs"), pats)
    return user_items + preset_items


def list_samples(cfg: BridgeConfig) -> list[str]:
    user_items = [f"user/{n}" for n in iter_matching(user_asset_dir(cfg, "samples"), ("*.json",))]
    preset_items = iter_matching(preset_asset_dir(cfg, "samples"), ("*.json",))
    return user_items + preset_items


def list_prompts(cfg: BridgeConfig) -> list[dict[str, Any]]:
    """List calibration prompt presets from `user/prompts/*.txt` and `prompts/*.txt`."""
    udir = effective_user_dir(cfg)
    items: list[dict[str, Any]] = []
    ubase = user_asset_dir(cfg, "prompts")
    for name in iter_matching(ubase, ("*.txt",)):
        p = ubase / name
        n = count_prompts(cfg.repo_root, str(p), user_dir=udir)
        items.append({"name": f"user/{name}", "path": f"user/prompts/{name}", "count": n or 0, "scope": "user"})
    pbase = preset_asset_dir(cfg, "prompts")
    for name in iter_matching(pbase, ("*.txt",)):
        p = pbase / name
        n = count_prompts(cfg.repo_root, str(p), user_dir=udir)
        items.append({"name": name, "path": f"prompts/{name}", "count": n or 0, "scope": "preset"})
    return items


def count_prompts(
    repo_root: Path,
    prompts_path: str | None = None,
    *,
    config_path: Path | None = None,
    max_prompts: int | None = None,
    user_dir: Path | None = None,
) -> int | None:
    """Count non-empty, non-comment prompts in the resolved prompt file."""
    root_str = str(repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from ditquant.sample_input import resolve_prompts_path

    target = resolve_prompts_path(
        prompts_path,
        config_path=config_path,
        repo_root=repo_root,
        user_root=user_dir,
    )
    if not target.is_file():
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
            item: dict[str, Any] = {"name": str(it.get("name") or Path(full).name), "path": full}
            if full.lower().endswith(".gguf"):
                item["quantizable"] = False
            items.append(item)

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
        for rel in iter_matching(base_dir, ("*.safetensors", "*.sft", "*.gguf")):
            full = str((base_dir / rel).resolve())
            real = os.path.realpath(full)
            if real in seen_real:
                continue
            seen_real.add(real)
            disp = f"{prefix}{rel}" if prefix and not rel.startswith(prefix) else rel
            item = {"name": disp, "path": full}
            if full.lower().endswith(".gguf"):
                item["quantizable"] = False
            items.append(item)

    return sorted(items, key=lambda i: i["name"])

