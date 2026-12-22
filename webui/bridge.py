"""Single connection boundary between the WebUI and the ditquant/tools CLIs.

All CLI knowledge lives here so the HTTP transport (`webui/server.py`) and
frontend (`webui/static/*`) never drift from `quantize.py` or `tools/`:
- Dynamic schema discovery from `ditquant.catalog` and `ditquant/config.py`
  constants (works even without torch installed).
- Single-source argv assembly for preview, validate, quantize run, and T2 run.
- Path containment, ComfyUI folder lookup, config/sample inspection, and T2
  result/image loading.
- Uniform `PROGRESS` event normalization across calibration, sequential,
  quantization, sampling, and pixel evaluation phases.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

MODEL_DIRS_DEFAULT = ("diffusion_models", "unet")
CLIP_DIRS_DEFAULT = ("text_encoders", "clip")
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
    model_dirs: tuple[str, ...] = MODEL_DIRS_DEFAULT
    clip_dirs: tuple[str, ...] = CLIP_DIRS_DEFAULT
    gpu: str | None = None
    _index_cache: dict[str, dict] = field(default_factory=dict)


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


def catalog_names(repo_root: Path) -> dict[str, list[str]] | None:
    """Read CLI vocabulary from torch-free `ditquant.catalog`."""
    try:
        root = str(repo_root)
        if root not in sys.path:
            sys.path.insert(0, root)
        from ditquant.catalog import ALGORITHMS, DTYPES, POLICIES, SCALES

        return {
            "policies": list(POLICIES),
            "algorithms": list(ALGORITHMS),
            "scales": list(SCALES),
            "dtypes": list(DTYPES),
        }
    except Exception:
        return None


def _read_config_literals(repo_root: Path) -> dict[str, Any]:
    """Read literal schema constants from `ditquant/config.py` without importing torch."""
    want = {
        "CALIBRATION_DEFAULTS",
        "CALIBRATION_MODES",
        "COMPUTE_DTYPES",
        "SUBBLOCK_KEYS",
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


def get_schema(repo_root: Path) -> dict[str, Any]:
    """Return the CLI-owned schema used by the frontend for dropdowns, defaults, and visibility."""
    cat = catalog_names(repo_root) or {
        "policies": [],
        "algorithms": ["rtn", "gptq", "ldlq", "gptaq"],
        "scales": ["amax", "mse", "percentile", "none"],
        "dtypes": ["bf16", "fp16"],
    }
    lits = _read_config_literals(repo_root)
    cal_defaults = dict(_FALLBACK_CAL_DEFAULTS)
    if isinstance(lits.get("CALIBRATION_DEFAULTS"), dict):
        cal_defaults.update(lits["CALIBRATION_DEFAULTS"])
    awq_defaults = dict(_FALLBACK_AWQ_DEFAULTS)
    if isinstance(lits.get("AWQ_DEFAULTS"), dict):
        awq_defaults.update(lits["AWQ_DEFAULTS"])
    cal_defaults["awq"] = awq_defaults

    algos = list(cat["algorithms"])
    return {
        "catalog": cat,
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
        "t2": {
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
    """Accept either a bare name under `webui/samples/` or a relative repo path."""
    s = str(rel or "").strip()
    if not s:
        return None
    p = resolve_under(cfg.repo_root / "webui" / "samples", s)
    if p is not None and p.is_file():
        return p
    p2 = resolve_under(cfg.repo_root, s)
    return p2 if (p2 is not None and p2.is_file()) else None


def comfyui_index(cfg: BridgeConfig, config: str | None = None) -> dict | None:
    """Ask `quantize.py --dump-paths` which models ComfyUI resolves, cached per config."""
    key = config or ""
    if key not in cfg._index_cache:
        cfg._index_cache[key] = {}
        if cfg.comfyui:
            argv = [
                sys.executable,
                str(cfg.repo_root / "quantize.py"),
                "--dump-paths",
                "--comfyui",
                str(cfg.comfyui),
            ]
            path = resolve_config(cfg, config) if config else None
            if path is not None:
                argv.append(str(path))
            try:
                done = subprocess.run(argv, capture_output=True, text=True, timeout=300)
                if done.returncode == 0:
                    cfg._index_cache[key] = json.loads(done.stdout)
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
    return cfg._index_cache[key] or None


def clear_path_cache(cfg: BridgeConfig) -> None:
    cfg._index_cache.clear()


def model_roots(cfg: BridgeConfig, config: str | None = None) -> list[Path]:
    roots = [cfg.models_dir]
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
    return iter_matching(cfg.repo_root / "webui" / "samples", ("*.json",))


def list_model_items(cfg: BridgeConfig, kind: str, config: str | None = None) -> list[dict[str, str]]:
    """Names to display and absolute paths to pass back to the CLI."""
    index = comfyui_index(cfg, config)
    listed = (index or {}).get("models", {}).get(kind) or []
    if listed:
        return listed
    dirs = cfg.model_dirs if kind == "diffusion" else cfg.clip_dirs
    items: list[dict[str, str]] = []
    for sub in dirs:
        for name in iter_matching(cfg.models_dir / sub, ("*.safetensors",)):
            items.append({
                "name": name,
                "path": str((cfg.models_dir / sub / name).resolve()),
            })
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


def inspect_config_text(repo_root: Path, text: str, suffix: str = ".yaml") -> dict[str, Any]:
    """Extract effective config metadata & defaults so the UI shows contextual fields."""
    schema = get_schema(repo_root)
    defaults = schema["calibration_defaults"]
    raw, err = _parse_yaml_or_json(text, suffix)
    if err is not None or raw is None:
        return {"ok": False, "parse_error": err or "unable to parse config"}

    algo = str(raw.get("algorithm") or "rtn")
    scale = str(raw.get("scale") or "amax")
    rules = raw.get("rules") if isinstance(raw.get("rules"), list) else []

    policies: list[str] = []
    rule_algos: set[str] = {algo}
    rule_only_algos: set[str] = set()
    uses_awq = False
    uses_input_scale = False
    for r in rules:
        if not isinstance(r, dict):
            continue
        pol = r.get("policy")
        if isinstance(pol, str) and pol not in ("keep", "error") and pol not in policies:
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
    return {
        "ok": True,
        "parse_error": None,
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


def preview_quantize_argv(cfg: BridgeConfig, payload: dict) -> list[str]:
    """Build preview argv using the exact same flag mapping as `build_quantize_argv`."""
    f = payload.get("flags") or {}
    argv = [sys.executable, str(cfg.repo_root / "quantize.py")]
    if cfg.comfyui:
        argv += ["--comfyui", str(cfg.comfyui)]
    argv.append(str(payload.get("config") or "<config>"))
    srcs = payload.get("src") or []
    if isinstance(srcs, str):
        srcs = [srcs]
    if not f.get("test"):
        argv += [str(s) for s in srcs] or ["<src>"]
        if not f.get("calibrate_only"):
            argv.append(str(payload.get("dst") or "<dst.safetensors>"))
    return argv + build_flag_args(f)


def build_quantize_argv(cfg: BridgeConfig, payload: dict) -> tuple[list[str] | None, dict | None]:
    f = payload.get("flags") or {}
    config_name = str(payload.get("config") or "")
    config = resolve_config(cfg, config_name)
    if config is None:
        return None, {"error": "config not found or outside configs dir"}

    argv = [sys.executable, str(cfg.repo_root / "quantize.py")]
    if cfg.comfyui:
        argv += ["--comfyui", str(cfg.comfyui)]
    argv.append(str(config))

    if f.get("test"):
        return argv + build_flag_args(f), None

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
        return argv + srcs + build_flag_args(f), None

    dst_raw = str(payload.get("dst") or "").strip()
    dst = resolve_under(cfg.models_dir, dst_raw)
    if dst is None:
        return None, {"error": "invalid output path (must stay under models_dir)"}
    return argv + srcs + [str(dst)] + build_flag_args(f), None


def build_validate_argv(cfg: BridgeConfig, payload: dict) -> tuple[list[str] | None, dict | None]:
    config_name = str(payload.get("config") or "")
    config = resolve_config(cfg, config_name)
    if config is None:
        return None, {"ok": False, "errors": ["config not found"], "exit_code": 2}
    argv = [sys.executable, str(cfg.repo_root / "quantize.py")]
    if cfg.comfyui:
        argv += ["--comfyui", str(cfg.comfyui)]
    argv.append(str(config))
    # Pass resolved src checkpoints when selected so --validate-only returns CLI memory estimates!
    srcs_raw = payload.get("src") or []
    if isinstance(srcs_raw, str):
        srcs_raw = [srcs_raw]
    for s in srcs_raw:
        p = resolve_model_path(cfg, str(s), config_name)
        if p is not None and p.is_file():
            argv.append(str(p))
    argv += ["--validate-only"] + build_flag_args(payload.get("overrides") or payload.get("flags") or {})
    return argv, None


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


def _t2_option_args(payload: dict, dest: Path | None) -> list[str]:
    argv: list[str] = []
    pixels = str(payload.get("pixels") or "final")
    if pixels in ("none", "final", "all"):
        argv += ["--pixels", pixels]
    if payload.get("images", True):
        img_dir = (
            str(dest.parent / f"{dest.stem}.images")
            if dest is not None
            else "<results>/<run>.images"
        )
        argv += ["--images", img_dir]
        img_steps = str(payload.get("images_steps") or "auto")
        if img_steps in ("final", "all"):
            argv += ["--images-steps", img_steps]
    for key, opt in (
        ("steps", "--steps"),
        ("width", "--width"),
        ("height", "--height"),
        ("cfg", "--cfg"),
        ("seed", "--seed"),
    ):
        val = payload.get(key)
        if val not in (None, "", False):
            argv += [opt, str(val)]
    if payload.get("force"):
        argv.append("--force")
    return argv


def preview_t2_argv(cfg: BridgeConfig, payload: dict) -> list[str]:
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
    argv = [
        sys.executable,
        str(cfg.repo_root / "tools" / "compare_latents.py"),
        *pos,
        "--input",
        spec,
        "--comfyui",
        str(cfg.comfyui or "<COMFYUI_PATH>"),
        "--json",
        str(dest),
    ]
    return argv + _t2_option_args(payload, dest)


def build_t2_argv(cfg: BridgeConfig, payload: dict) -> tuple[list[str] | None, str | None, dict | None]:
    if not cfg.comfyui:
        return None, None, {"error": "start the server with --comfyui to run T2 comparison"}
    models = payload.get("models") or []
    if not isinstance(models, list) or len(models) < 2:
        return None, None, {"error": "select a reference model and at least one candidate model"}
    paths: list[str] = []
    for m in models:
        p = resolve_model_path(cfg, str(m))
        if p is None or not p.is_file():
            return None, None, {"error": f"invalid model path: {m}"}
        paths.append(str(p))
    spec = resolve_sample_spec(cfg, str(payload.get("input") or ""))
    if spec is None:
        return None, None, {"error": "invalid sample spec path"}
    if payload.get("run"):
        run = str(payload["run"]).strip()
    else:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run = f"{stamp}-" + "-".join(slug(Path(p).stem) for p in paths)
    dest = resolve_under(cfg.results_dir, f"{run}.json")
    if dest is None:
        return None, None, {"error": "invalid run name"}
    argv = [
        sys.executable,
        str(cfg.repo_root / "tools" / "compare_latents.py"),
        paths[0],
        *paths[1:],
        "--input",
        str(spec),
        "--comfyui",
        str(cfg.comfyui),
        "--json",
        str(dest),
    ]
    argv += _t2_option_args(payload, dest)
    return argv, run, None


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
# T2 runs / results / images (supports flat `<run>.json` + `<run>.images/`
# and nested `<run>/results.json` + `<run>/images/`)
# ---------------------------------------------------------------------------
def _find_t2_json(cfg: BridgeConfig, name: str) -> Path | None:
    if not name:
        return None
    flat = resolve_under(cfg.results_dir, f"{name}.json")
    if flat is not None and flat.is_file():
        return flat
    nested = resolve_under(cfg.results_dir, f"{name}/results.json")
    if nested is not None and nested.is_file():
        return nested
    return None


def list_t2_runs(cfg: BridgeConfig) -> list[dict[str, Any]]:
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
        runs.append({
            "name": run_name,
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


def load_t2_result(cfg: BridgeConfig, name: str) -> tuple[dict | None, str | None]:
    p = _find_t2_json(cfg, name)
    if p is None:
        return None, "result not found"
    try:
        return json.loads(p.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"unreadable result: {exc}"


def resolve_t2_image(cfg: BridgeConfig, run: str, file: str) -> Path | None:
    if not run or not file:
        return None
    for rel in (f"{run}.images/{file}", f"{run}/images/{file}"):
        p = resolve_under(cfg.results_dir, rel)
        if p is not None and p.suffix.lower() == ".png" and p.is_file():
            return p
    return None
