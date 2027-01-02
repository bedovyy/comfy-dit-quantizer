"""Config inspection, single-source CLI argv builders, and progress normalization."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .env import (
    BridgeConfig,
    _read_config_literals,
    count_prompts,
    effective_compare_cache_dir,
    effective_hessians_dir,
    effective_save_dir,
    effective_user_dir,
    get_schema,
    resolve_config,
    resolve_model_path,
    resolve_prompt_file,
    resolve_sample_spec,
    resolve_under,
    slug,
)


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
    repo_root: Path,
    text: str,
    suffix: str = ".yaml",
    *,
    config_path: Path | None = None,
    user_dir: Path | None = None,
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
    special_policies = set(lits.get("SPECIAL_POLICIES") or ("keep", "drop", "error"))
    known_policies = set(schema["catalog"].get("policies") or ()) | special_policies

    algo = str(raw.get("algorithm") or "rtn")
    scale = str(raw.get("scale") or "amax")
    raw_scope = raw.get("scope")
    if isinstance(raw_scope, str):
        scope_pats = [raw_scope]
    elif isinstance(raw_scope, list):
        scope_pats = [p for p in raw_scope if isinstance(p, str)]
    else:
        scope_pats = []
    for pat in scope_pats:
        if len(pat) >= 3 and pat.startswith("/") and pat.endswith("/"):
            try:
                re.compile(pat[1:-1])
            except re.error as exc:
                schema_errors.append(f"scope: bad regex {pat!r}: {exc}")
    rules = raw.get("rules") if isinstance(raw.get("rules"), list) else []

    policies: list[str] = []
    rule_algos: set[str] = {algo}
    rule_only_algos: set[str] = set()
    uses_awq = False
    uses_input_scale = False
    has_drop = False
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
            if pol == "drop":
                has_drop = True
            if pol in special_policies and (r.get("scale") or r.get("algorithm") or r.get("options")):
                schema_errors.append(f"rules[{idx}]: policy {pol!r} takes no scale/algorithm/options")
            if pol not in special_policies and pol not in policies:
                policies.append(pol)
        if isinstance(r.get("algorithm"), str) and r["algorithm"]:
            rule_algos.add(r["algorithm"])
            rule_only_algos.add(r["algorithm"])
        opts = r.get("options")
        if isinstance(opts, dict):
            if opts.get("awq"):
                uses_awq = True
            ins = opts.get("input_scale")
            if ins is not None and ins is not False:
                uses_input_scale = True
            if isinstance(pol, str) and pol in schema.get("format_options", {}):
                opt_specs = {
                    str(sp["key"]): sp
                    for sp in schema["format_options"].get(pol, ())
                    if isinstance(sp, dict) and sp.get("key")
                }
                for ok, ov in opts.items():
                    sp = opt_specs.get(str(ok))
                    if sp and sp.get("type") == "enum":
                        choices = sp.get("choices") or []
                        if not isinstance(ov, str) or ov not in choices:
                            schema_errors.append(
                                f"rules[{idx}].options.{ok}: expected one of {list(choices)}, got {ov!r}"
                            )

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
    if "resolution" in cal_raw:
        from ditquant.safetensors_meta import normalize_resolutions

        try:
            normalize_resolutions(cal_raw["resolution"])
        except ValueError as exc:
            schema_errors.append(str(exc))
    if "aspect_ratios" in cal_raw:
        from ditquant.safetensors_meta import normalize_aspect_ratios

        try:
            normalize_aspect_ratios(cal_raw["aspect_ratios"])
        except ValueError as exc:
            schema_errors.append(str(exc))
    if "resolution_multiple" in cal_raw:
        from ditquant.safetensors_meta import normalize_resolution_multiple

        try:
            normalize_resolution_multiple(cal_raw["resolution_multiple"])
        except ValueError as exc:
            schema_errors.append(str(exc))
    if "frames" in cal_raw:
        from ditquant.safetensors_meta import normalize_frames

        try:
            normalize_frames(cal_raw["frames"])
        except ValueError as exc:
            schema_errors.append(str(exc))
    if "hessian_block" in glob:
        from ditquant.safetensors_meta import normalize_hessian_block

        try:
            normalize_hessian_block(glob["hessian_block"])
        except ValueError as exc:
            schema_errors.append(str(exc))
    if "actorder" in ptq:
        ao_val = ptq["actorder"]
        if not (isinstance(ao_val, bool) or ao_val == "group"):
            schema_errors.append(
                f"calibration.ptq.actorder: expected false, true, or 'group', got {ao_val!r}"
            )
    if "hessian_shrinkage" in ptq:
        sh_val = ptq["hessian_shrinkage"]
        ok_auto = isinstance(sh_val, str) and sh_val.strip().lower() in ("auto", "off", "none", "null", "false", "")
        ok_num = (
            not isinstance(sh_val, bool)
            and isinstance(sh_val, (int, float))
            and math.isfinite(float(sh_val))
            and (0.0 <= float(sh_val) <= 1.0)
        )
        if not (sh_val is None or sh_val is False or ok_auto or ok_num):
            schema_errors.append(
                f"calibration.ptq.hessian_shrinkage: expected a number in [0, 1] or 'auto', got {sh_val!r}"
            )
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
    p_count = count_prompts(
        repo_root,
        eff.get("prompts"),
        config_path=config_path,
        max_prompts=max_p,
        user_dir=user_dir,
    )
    from ditquant.catalog import analyze_config_fallbacks

    fallbacks = analyze_config_fallbacks(raw, eff)
    return {
        "ok": True,
        "parse_error": None,
        "schema_errors": schema_errors,
        "fallbacks": fallbacks,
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
        "has_drop": has_drop,
        "needs_comfyui": bool(needs_hessian or uses_awq or uses_input_scale),
        "has_clip": bool(clip_block and clip_block.get("path")),
        "clip": clip_block,
        "prompt_count": p_count,
        "calibration_effective": eff,
    }


# ---------------------------------------------------------------------------
# Single-source CLI argv builders (shared by preview, validate, and run)
# ---------------------------------------------------------------------------
def _is_set(v: Any) -> bool:
    """Return True when a CLI/WebUI flag value is explicitly populated (preserving numeric 0)."""
    return v is not None and v != "" and v is not False


def build_flag_args(flags: dict | None) -> list[str]:
    """Map UI flag dict onto `main.py quantize` CLI flags.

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
        ("hessian_shrinkage", "--hessian-shrinkage"),
        ("prompts", "--prompts"),
        ("clip", "--clip"),
        ("clip_type", "--clip-type"),
        ("vae", "--vae"),
        ("calib_steps", "--calib-steps"),
        ("calib_resolution", "--calib-resolution"),
        ("calib_ratios", "--calib-ratios"),
        ("calib_multiple", "--calib-multiple"),
        ("calib_frames", "--calib-frames"),
        ("gpus", "--gpus"),
        ("metrics", "--metrics"),
    )
    for key, opt in simple:
        val = f.get(key)
        if _is_set(val):
            argv += [opt, str(val)]

    # Mode-scoped flags
    if mode != "sequential":
        for key, opt in (
            ("hessian_dir", "--hessian-dir"),
            ("hessian_dtype", "--hessian-dtype"),
            ("hessian_block", "--hessian-block"),
            ("calibration_groups", "--calibration-groups"),
        ):
            val = f.get(key)
            if _is_set(val):
                argv += [opt, str(val)]
    if mode != "global":
        pb = f.get("per_block")
        if _is_set(pb):
            argv += ["--per-block", str(pb)]

    # Tri-state/mode override for --actorder / --no-actorder / --actorder-group
    ao = f.get("actorder")
    if ao == "group":
        argv.append("--actorder-group")
    elif ao is True or ao == "true":
        argv.append("--actorder")
    elif ao is False or ao == "false":
        argv.append("--no-actorder")

    fu = f.get("fail_under")
    if _is_set(fu):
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
    if f.get("no_metadata"):
        argv.append("--no-metadata")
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


def _next_available_dst(norm: str, p: Path) -> tuple[str, Path, str]:
    """Return `(rename_normalized, rename_path, suffix)` avoiding existing `_<n>` collisions."""
    m = re.match(r"^(.*)_(\d+)$", p.stem)
    if m:
        base_stem = m.group(1)
        n = int(m.group(2)) + 1
    else:
        base_stem = p.stem
        n = 1
    suffix = p.suffix or ".safetensors"
    for _ in range(10000):
        cand_name = f"{base_stem}_{n}{suffix}"
        cand_path = p.parent / cand_name
        if not cand_path.exists():
            norm_path = Path(norm)
            cand_norm = str(norm_path.with_name(cand_name))
            return cand_norm, cand_path, f"_{n}"
        n += 1
    cand_name = f"{base_stem}_{n}{suffix}"
    return str(Path(norm).with_name(cand_name)), p.parent / cand_name, f"_{n}"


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
        ren_norm, ren_path, ren_suffix = _next_available_dst(norm, p)
        info: dict[str, Any] = {
            "valid": True,
            "normalized": norm,
            "path": str(p),
            "exists": True,
            "rename_normalized": ren_norm,
            "rename_path": str(ren_path),
            "rename_suffix": ren_suffix,
        }
        try:
            st = p.stat()
            info["size_bytes"] = int(st.st_size)
            info["mtime"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))
        except OSError:
            pass
        return info
    return {"valid": True, "normalized": norm, "path": str(p), "exists": False}


def _config_calibration_details(
    cfg: BridgeConfig,
    config_name: str,
    *,
    config_path: Path | None = None,
    config_text: str | None = None,
) -> tuple[str, set[str], bool, str, str | None]:
    """Return `(top_algo, rule_algos, uses_act_cal, eff_mode, cfg_hessian_dir)`."""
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
        return "rtn", set(), False, "global", None
    raw, err = _parse_yaml_or_json(text, suffix)
    if err is not None or not isinstance(raw, dict):
        return "rtn", set(), False, "global", None
    top_algo = str(raw.get("algorithm") or "rtn")
    rule_algos: set[str] = set()
    uses_act_cal = False
    for r in raw.get("rules") or []:
        if not isinstance(r, dict):
            continue
        if isinstance(r.get("algorithm"), str) and r["algorithm"]:
            rule_algos.add(r["algorithm"])
        opts = r.get("options") if isinstance(r.get("options"), dict) else {}
        ins = opts.get("input_scale")
        if opts.get("awq") or (ins is not None and ins is not False):
            uses_act_cal = True
    cal = raw.get("calibration") if isinstance(raw.get("calibration"), dict) else {}
    mode = str(cal.get("mode") or "global")
    glob = cal.get("global") if isinstance(cal.get("global"), dict) else {}
    hdir = glob.get("hessian_dir")
    return top_algo, rule_algos, uses_act_cal, mode, (str(hdir).strip() if hdir else None)


def _config_calibration_hint(
    cfg: BridgeConfig,
    config_name: str,
    *,
    config_path: Path | None = None,
    config_text: str | None = None,
) -> tuple[bool, str, str | None]:
    """Return `(needs_cal_cache_dir, eff_mode, cfg_hessian_dir)` for lightweight default wiring."""
    top_algo, rule_algos, uses_act_cal, mode, hdir = _config_calibration_details(
        cfg, config_name, config_path=config_path, config_text=config_text
    )
    needs_cal_cache_dir = any(a != "rtn" for a in ({top_algo} | rule_algos)) or uses_act_cal
    return needs_cal_cache_dir, mode, hdir


def _effective_quantize_flags(
    cfg: BridgeConfig,
    payload: dict,
    *,
    config_path: Path | None = None,
    prompt_override_path: Path | None = None,
) -> dict[str, Any]:
    """Merge UI flags with WebUI's default `--hessian-dir`, auto `--gpus`, and unsaved prompt path."""
    f = dict(payload.get("flags") or payload.get("overrides") or {})
    if prompt_override_path is not None:
        f["prompts"] = str(prompt_override_path)

    want_hdir = cfg.hessians_dir is not None and not f.get("hessian_dir")
    want_gpus = len(cfg.gpu_ids) >= 2 and not f.get("gpus") and not f.get("test")
    if want_hdir or want_gpus:
        cfg_name = str(payload.get("config") or "")
        cfg_text = payload.get("config_text") if isinstance(payload.get("config_text"), str) else None
        top_algo, rule_algos, uses_act_cal, cfg_mode, cfg_hdir = _config_calibration_details(
            cfg, cfg_name, config_path=config_path, config_text=cfg_text
        )
        eff_top = str(f.get("algorithm") or top_algo or "rtn")
        eff_algos = {eff_top} | rule_algos
        needs_cal_dir = any(a != "rtn" for a in eff_algos) or uses_act_cal
        eff_mode = str(f.get("mode") or cfg_mode or "global")
        if want_hdir and (needs_cal_dir or f.get("calibrate_only")) and eff_mode != "sequential" and not cfg_hdir:
            f["hessian_dir"] = str(effective_hessians_dir(cfg))
        if want_gpus and eff_mode != "sequential":
            has_global_hess = any(a not in ("rtn", "gptaq") for a in eff_algos)
            only_gptaq = eff_algos == {"gptaq"}
            if has_global_hess or (f.get("calibrate_only") and not only_gptaq):
                f["gpus"] = ",".join(cfg.gpu_ids)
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
    raw_res = payload.get("resolution")
    if isinstance(raw_res, (list, tuple)):
        res_str = ",".join(str(x).strip() for x in raw_res if str(x).strip())
    else:
        res_str = str(raw_res).strip() if _is_set(raw_res) else ""
    raw_ar = payload.get("aspect_ratios")
    if isinstance(raw_ar, (list, tuple)):
        ar_items = [str(x).strip() for x in raw_ar if str(x).strip()]
    elif _is_set(raw_ar):
        ar_items = [x.strip() for x in str(raw_ar).split(",") if x.strip()]
    else:
        ar_items = []
    ar_str = ",".join(ar_items)
    has_buckets = bool(res_str or ar_str)
    for key, opt in (
        ("clip", "--clip"),
        ("clip_type", "--clip-type"),
        ("vae", "--vae"),
        ("audio_vae", "--audio-vae"),
        ("max_samples", "--max-samples"),
        ("sample_order", "--sample-order"),
        ("steps", "--steps"),
        ("width", "--width"),
        ("height", "--height"),
        ("frames", "--frames"),
        ("cfg", "--cfg"),
        ("sampler", "--sampler"),
        ("scheduler", "--scheduler"),
        ("seed", "--seed"),
    ):
        if isinstance(selected_samples, list) and selected_samples and key in ("max_samples", "sample_order"):
            continue
        if has_buckets and key in ("width", "height"):
            continue
        val = payload.get(key)
        if _is_set(val):
            if key == "sample_order" and str(val) in ("sequential", "custom"):
                continue
            argv += [opt, str(val)]
    if res_str:
        argv += ["--resolution", res_str]
    if ar_str and not (res_str and ar_items == ["1:1"]):
        argv += ["--aspect-ratios", ar_str]
    if has_buckets:
        rm_raw = payload.get("resolution_multiple")
        if _is_set(rm_raw) and str(rm_raw).strip() in ("16", "32", "64") and str(rm_raw).strip() != "64":
            argv += ["--resolution-multiple", str(rm_raw).strip()]
    attn = str(payload.get("attention") or "").strip().lower()
    if attn in ("sdpa", "flash", "ck", "sage"):
        argv += ["--attention", attn]
    _append_loader_args(
        cfg,
        argv,
        payload.get("loader_mode"),
        payload.get("loaders"),
        auto_loader_needed=bool(payload.get("auto_loader_needed", True)),
    )
    gpus_val = payload.get("gpus")
    if _is_set(gpus_val):
        argv += ["--gpus", str(gpus_val)]
    elif len(cfg.gpu_ids) >= 2:
        argv += ["--gpus", ",".join(cfg.gpu_ids)]
    if payload.get("force"):
        argv.append("--force")
    return argv


def _payload_compare_inputs(payload: dict) -> list[str]:
    """Extract ordered sample spec path(s) from `inputs` (list) or legacy `input` (str)."""
    raw_list = payload.get("inputs")
    if isinstance(raw_list, list):
        out = [str(x).strip() for x in raw_list if str(x).strip()]
        if out:
            return out
    single = str(payload.get("input") or "").strip()
    return [single] if single else []


def _assemble_compare_argv(
    cfg: BridgeConfig,
    model_args: list[str],
    spec_args: list[str] | str,
    dest: Path,
    payload: dict,
) -> list[str]:
    """Single shared CLI assembler for compare preview and execution."""
    specs = [spec_args] if isinstance(spec_args, str) else [str(s) for s in spec_args if str(s)]
    input_flags: list[str] = []
    for sp in specs:
        input_flags += ["--input", sp]
    argv = [
        sys.executable,
        str(cfg.repo_root / "main.py"),
        "compare",
        *model_args,
        *input_flags,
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
    specs = _payload_compare_inputs(payload) or ["<sample_spec.json>"]
    run_name = str(payload.get("run") or "<auto-run>")
    dest = cfg.results_dir / f"{run_name}.json"
    return _assemble_compare_argv(cfg, pos, specs, dest, payload)


def build_compare_argv(
    cfg: BridgeConfig,
    payload: dict,
    *,
    spec_override_path: Path | None = None,
    spec_override_map: dict[str, Path] | None = None,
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

    raw_inputs = _payload_compare_inputs(payload)
    ovr_map = dict(spec_override_map or {})
    if spec_override_path is not None:
        ovr_key = str(payload.get("sample_text_for") or "").strip()
        if ovr_key:
            ovr_map[ovr_key] = spec_override_path
        elif raw_inputs:
            ovr_map[raw_inputs[0]] = spec_override_path
        else:
            raw_inputs = [str(spec_override_path)]
            ovr_map[raw_inputs[0]] = spec_override_path

    if not raw_inputs:
        return None, None, {"error": "invalid sample spec path"}
    spec_paths: list[str] = []
    for raw_in in raw_inputs:
        if raw_in in ovr_map:
            spec_paths.append(str(ovr_map[raw_in]))
            continue
        sp = resolve_sample_spec(cfg, raw_in)
        if sp is None:
            return None, None, {"error": f"invalid sample spec path: {raw_in}"}
        spec_paths.append(str(sp))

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
    return _assemble_compare_argv(cfg, paths, spec_paths, dest, payload), run, None


def _append_loader_args(
    cfg: BridgeConfig,
    argv: list[str],
    loader_mode_raw: Any,
    raw_loaders: Any,
    *,
    auto_loader_needed: bool = True,
) -> bool:
    """Append `--loader` flags to *argv*; returns True if any loader flag was added."""
    loader_mode = str(loader_mode_raw or "").strip().lower()
    if loader_mode == "native":
        return False
    if loader_mode == "auto":
        if auto_loader_needed:
            argv += ["--loader", "auto"]
            return True
        return False
    if raw_loaders:
        root_str = str(cfg.repo_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        from tools.custom_loaders import split_loader_specs

        specs: list[str] = []
        if isinstance(raw_loaders, list):
            for item in raw_loaders:
                specs.extend(split_loader_specs(str(item)))
        elif isinstance(raw_loaders, str):
            specs.extend(split_loader_specs(raw_loaders))
        for spec in specs:
            argv += ["--loader", spec]
        return bool(specs)
    return False


def build_weight_compare_argv(
    cfg: BridgeConfig,
    orig: str,
    ckpts: list[str],
    *,
    bundle: str | None = None,
    json_out: Path,
    loader_mode: str | None = None,
    loaders: Any = None,
    auto_loader_needed: bool = False,
) -> list[str]:
    """CLI argv for `compare-weights --orig ORIG [--bundle BUNDLE] --ckpts ... --json OUT`."""
    argv = [
        sys.executable,
        str(cfg.repo_root / "main.py"),
        "compare-weights",
        "--orig",
        str(orig),
    ]
    if bundle:
        argv += ["--bundle", str(bundle)]
    argv += ["--ckpts", *[str(c) for c in ckpts], "--json", str(json_out)]
    loader_argv: list[str] = []
    used_loader = _append_loader_args(
        cfg,
        loader_argv,
        loader_mode,
        loaders,
        auto_loader_needed=auto_loader_needed,
    )
    if used_loader:
        if cfg.comfyui is not None:
            argv += ["--comfyui", str(cfg.comfyui)]
        argv += loader_argv
    return argv


_PLAN_PROFILES = ("quality", "speed", "both")
_PLAN_ALGORITHMS = ("auto", "ldlq", "gptq", "gptaq", "rtn")
_PLAN_ATTENTIONS = ("default", "sdpa", "flash", "ck", "sage")


def build_plan_argv(
    cfg: BridgeConfig,
    payload: dict[str, Any],
    *,
    json_out: Path,
    prompt_override_path: Path | None = None,
) -> tuple[list[str] | None, dict[str, Any] | None]:
    """Validate WebUI `/api/plan` payload and build `main.py plan` CLI argv."""
    if cfg.comfyui is None or not cfg.comfyui.is_dir():
        return None, {"error": "ComfyUI path is not configured (required for Auto-Plan)"}

    model_raw = str(payload.get("model") or "").strip()
    if not model_raw:
        return None, {"error": "select a source model checkpoint"}
    model_path = resolve_model_path(cfg, model_raw)
    if model_path is None or not model_path.is_file():
        return None, {"error": f"model checkpoint not found: {model_raw}"}
    if model_path.suffix.lower() != ".safetensors":
        return None, {"error": f"Auto-Plan requires a .safetensors diffusion checkpoint: {model_path.name}"}
    from ditquant.safetensors_meta import read_safetensors_header_safe

    hdr = read_safetensors_header_safe(model_path)
    meta_hdr = hdr.get("__metadata__") if isinstance(hdr, dict) else None
    if (isinstance(meta_hdr, dict) and "_quantization_metadata" in meta_hdr) or any(
        isinstance(k, str) and k.endswith(".comfy_quant") for k in (hdr or {})
    ):
        return None, {
            "error": (
                f"{model_path.name} is already quantized — select an unquantized "
                "BF16/FP16/FP32 source checkpoint for Auto-Plan"
            )
        }

    clip_raw = str(payload.get("clip") or "").strip()
    if not clip_raw:
        return None, {"error": "select a CLIP / text encoder for Auto-Plan probing"}

    profile = str(payload.get("profile") or "both").strip().lower()
    if profile not in _PLAN_PROFILES:
        return None, {"error": f"invalid profile {profile!r} (expected quality|speed|both)"}

    algorithm = str(payload.get("algorithm") or "ldlq").strip().lower()
    if algorithm not in _PLAN_ALGORITHMS:
        return None, {"error": f"invalid algorithm {algorithm!r}"}

    attention = str(payload.get("attention") or "default").strip().lower()
    if attention not in _PLAN_ATTENTIONS:
        return None, {"error": f"invalid attention backend {attention!r}"}

    try:
        max_slowdown = float(payload.get("max_slowdown", 0.05))
    except (TypeError, ValueError):
        return None, {"error": "max_slowdown must be a number >= 0"}
    if not math.isfinite(max_slowdown) or max_slowdown < 0.0:
        return None, {"error": "max_slowdown must be >= 0"}

    try:
        cfg_scale = float(payload.get("cfg", 1.0))
        steps = int(payload.get("steps", 8))
        num_prompts = int(payload.get("num_prompts", 2))
        probe_res = int(payload.get("probe_resolution", 512))
        probe_steps = int(payload.get("probe_steps", 4))
    except (TypeError, ValueError):
        return None, {"error": "invalid numeric workload setting (cfg/steps/prompts/probe)"}
    if cfg_scale < 0.0 or steps < 1 or num_prompts < 1 or probe_res < 64 or probe_steps < 1:
        return None, {"error": "workload numbers out of valid range"}

    res_raw = payload.get("resolution", "1024")
    if isinstance(res_raw, (list, tuple)):
        res_str = ",".join(str(x).strip() for x in res_raw if str(x).strip()) or "1024"
    else:
        res_str = str(res_raw or "1024").strip() or "1024"
    ratios_raw = payload.get("aspect_ratios", "1:1")
    if isinstance(ratios_raw, (list, tuple)):
        ratios_str = ",".join(str(x).strip() for x in ratios_raw if str(x).strip()) or "1:1"
    else:
        ratios_str = str(ratios_raw or "1:1").strip() or "1:1"

    argv = [
        sys.executable,
        str(cfg.repo_root / "main.py"),
        "plan",
        str(model_path),
        "--comfyui",
        str(cfg.comfyui),
        "--clip",
        clip_raw,
        "--profile",
        profile,
        "--algorithm",
        algorithm,
        "--max-slowdown",
        str(max_slowdown),
        "--resolution",
        res_str,
        "--aspect-ratios",
        ratios_str,
        "--cfg",
        str(cfg_scale),
        "--steps",
        str(steps),
        "--num-prompts",
        str(num_prompts),
        "--probe-resolution",
        str(probe_res),
        "--probe-steps",
        str(probe_steps),
        "--attention",
        attention,
        "--json",
        str(json_out),
    ]

    clip_type = str(payload.get("clip_type") or "").strip()
    if clip_type:
        argv += ["--clip-type", clip_type]
    vae_raw = str(payload.get("vae") or "").strip()
    if vae_raw:
        argv += ["--vae", vae_raw]
    sampler = str(payload.get("sampler") or "").strip()
    if sampler:
        argv += ["--sampler", sampler]
    scheduler = str(payload.get("scheduler") or "").strip()
    if scheduler:
        argv += ["--scheduler", scheduler]
    if payload.get("negative") is not None and str(payload.get("negative")) != "":
        argv += ["--negative", str(payload.get("negative"))]
    if payload.get("seed") is not None and str(payload.get("seed")).strip() != "":
        try:
            argv += ["--seed", str(int(payload["seed"]))]
        except (TypeError, ValueError):
            return None, {"error": "seed must be an integer"}

    from ditquant.safetensors_meta import normalize_frames, normalize_resolution_multiple

    raw_rm = payload.get("resolution_multiple")
    if raw_rm is not None and str(raw_rm).strip() != "":
        try:
            rm_val = normalize_resolution_multiple(raw_rm)
        except ValueError as exc:
            return None, {"error": str(exc)}
        if rm_val != 64:
            argv += ["--resolution-multiple", str(rm_val)]

    for f_key, f_flag in (("frames", "--frames"), ("probe_frames", "--probe-frames")):
        raw_fv = payload.get(f_key)
        if raw_fv is not None and str(raw_fv).strip() != "":
            try:
                nf = normalize_frames(raw_fv)
            except ValueError as exc:
                return None, {"error": str(exc)}
            if nf is not None:
                argv += [f_flag, str(nf)]

    for opt_key, flag in (("target_bpw", "--target-bpw"), ("max_vram_gb", "--max-vram-gb")):
        raw_v = payload.get(opt_key)
        if raw_v is not None and str(raw_v).strip() != "":
            try:
                fv = float(raw_v)
            except (TypeError, ValueError):
                return None, {"error": f"{opt_key} must be a positive number"}
            if not math.isfinite(fv) or fv <= 0.0:
                return None, {"error": f"{opt_key} must be > 0"}
            argv += [flag, str(fv)]

    if prompt_override_path is not None:
        argv += ["--prompts", str(prompt_override_path)]
    else:
        prompts_raw = str(payload.get("prompts") or "").strip()
        if prompts_raw:
            pp = resolve_prompt_file(cfg, prompts_raw)
            if pp is None or not pp.is_file():
                return None, {"error": f"prompt preset not found: {prompts_raw}"}
            try:
                p_arg = pp.resolve().relative_to(cfg.repo_root.resolve()).as_posix()
            except ValueError:
                p_arg = str(pp)
            argv += ["--prompts", p_arg]

    hess_raw = str(payload.get("hessian") or "").strip()
    if hess_raw:
        hp = resolve_under(effective_hessians_dir(cfg), hess_raw)
        if hp is None or not hp.is_file():
            return None, {"error": f"hessian bundle not found: {hess_raw}"}
        argv += ["--hessian", str(hp)]

    return argv, None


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


def subprocess_env(cfg: BridgeConfig | None = None) -> dict[str, str]:
    """Environment for CLI subprocesses: unbuffered UTF-8 output + JSON progress."""
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTHONUTF8", "1")
    if getattr(sys.flags, "no_user_site", 0):
        env.setdefault("PYTHONNOUSERSITE", "1")
    env["DITQUANT_PROGRESS_JSON"] = "1"
    if cfg is not None:
        env["DITQUANT_USER_DIR"] = str(effective_user_dir(cfg))
        work = cfg.work_dir or (cfg.repo_root / "output")
        env["DITQUANT_WORK_DIR"] = str(work.resolve())
        env["DITQUANT_COMPARE_CACHE_DIR"] = str(effective_compare_cache_dir(cfg))
    return env



