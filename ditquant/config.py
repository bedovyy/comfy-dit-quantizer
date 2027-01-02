"""YAML/JSON config: load, validate, resolve. Validation happens before any
tensor is touched, so impossible format/scale/algorithm pairs fail fast."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
import yaml

from .ptq.algo import names as algorithm_names
from .quant_type import QuantContext
from .quant_type import get as get_type
from .quant_type import names as type_names
from .quant_type.base import normalize_input_scale  # noqa: F401 (re-exported)

CONTAINERS = ("comfy_quant", "metadata")
DEFAULT = ("keep", "error")
SPECIAL_POLICIES = ("keep", "drop", "error")
TOP_KEYS = {
    "container",
    "downcast_fp32",
    "scope",
    "regex",
    "default",
    "scale",
    "algorithm",
    "rules",
    "calibration",
    "replace_names",
}
RULE_KEYS = {"match", "policy", "regex", "scale", "algorithm", "options"}
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}

# The calibration block is a mapping of its own, so a typo there would otherwise
# be read as "unset" and silently ignored -- the one place a config could lie
# without an error.
CALIBRATION_KEYS = {
    "mode",
    "global",
    "sequential",
    "ptq",
    "gptaq",
    "awq",
    "cfg",
    "steps",
    "resolution",
    "aspect_ratios",
    "resolution_multiple",
    "frames",
    "sampler",
    "scheduler",
    "negative",
    "seed",
    "prompts",
    "max_prompts",
    "clip",
    "vae",
    "folders",
    "max_ram_gb",
    "compute_dtype",
}
CALIBRATION_MODES = ("global", "sequential")
COMPUTE_DTYPES = ("auto", "fp32", "bf16")
HESSIAN_DTYPES = ("fp32", "corr16")
HESSIAN_BLOCKS = (256, "diag", 128, 512)


def normalize_hessian_dtype(value: str) -> str:
    """Map legacy `fp16` Hessian storage requests to `corr16`."""
    return "corr16" if value == "fp16" else value


def normalize_hessian_block(value) -> int | str | None:
    """Validate and normalize `calibration.global.hessian_block`."""
    from .safetensors_meta import normalize_hessian_block as _norm

    try:
        return _norm(value)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None


def normalize_hessian_shrinkage(value) -> float | str:
    """Validate and normalize `calibration.ptq.hessian_shrinkage` (`0.0..1.0` or `'auto'`)."""
    if value is None or value is False:
        return 0.0
    if isinstance(value, str):
        s = value.strip().lower()
        if not s or s in ("off", "none", "null", "false"):
            return 0.0
        if s == "auto":
            return "auto"
        raise ConfigError(
            f"calibration.ptq.hessian_shrinkage: expected a number in [0, 1] or 'auto', got {value!r}"
        )
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not (0.0 <= float(value) <= 1.0)
    ):
        raise ConfigError(
            f"calibration.ptq.hessian_shrinkage: expected a number in [0, 1] or 'auto', got {value!r}"
        )
    return float(value)
REFIT_CHANNEL_MODES = ("ls", "energy", "unit_gain")
ACTORDER_MODES = ("group",)


def normalize_actorder(value) -> bool | str:
    """Resolve `calibration.ptq.actorder` to `False`, `True`, or `'group'`."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value in ACTORDER_MODES:
        return value
    raise ConfigError(
        f"calibration.ptq.actorder: expected false, true, or 'group', got {value!r}"
    )


def normalize_refit_channel(value) -> str | None:
    """Resolve `calibration.ptq.refit_channel` (bool or mode string) to `'ls'|'energy'|'unit_gain'|None`."""
    if value is None or value is False:
        return None
    if value is True:
        return "ls"
    if isinstance(value, str) and value in REFIT_CHANNEL_MODES:
        return value
    raise ConfigError(
        f"calibration.ptq.refit_channel: expected true, false, or one of {list(REFIT_CHANNEL_MODES)}, got {value!r}"
    )


CHANNEL_BALANCE_MODES = ("rms", "amax", "act_only")
CHANNEL_BALANCE_KEYS = ("enabled", "alpha", "max_scale", "mode")


def normalize_channel_balance(value) -> dict | None:
    """Resolve `calibration.ptq.channel_balance` to `None` or `{alpha, max_scale, mode}`."""
    if value is None or value is False:
        return None
    if value is True:
        return {"alpha": 0.5, "max_scale": 16.0, "mode": "rms"}
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        a = float(value)
        if not math.isfinite(a) or not (0.0 < a <= 1.0):
            raise ConfigError(
                f"calibration.ptq.channel_balance: alpha must be in (0, 1], got {value!r}"
            )
        return {"alpha": a, "max_scale": 16.0, "mode": "rms"}
    if isinstance(value, dict):
        _unknown("calibration.ptq.channel_balance", value, CHANNEL_BALANCE_KEYS)
        enabled = value.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ConfigError(
                f"calibration.ptq.channel_balance.enabled: expected true or false, got {enabled!r}"
            )
        if not enabled:
            return None
        alpha = value.get("alpha", 0.5)
        if (
            isinstance(alpha, bool)
            or not isinstance(alpha, (int, float))
            or not math.isfinite(float(alpha))
            or not (0.0 < float(alpha) <= 1.0)
        ):
            raise ConfigError(
                f"calibration.ptq.channel_balance.alpha: expected a number in (0, 1], got {alpha!r}"
            )
        max_scale = value.get("max_scale", 16.0)
        if (
            isinstance(max_scale, bool)
            or not isinstance(max_scale, (int, float))
            or not math.isfinite(float(max_scale))
            or float(max_scale) < 1.0
        ):
            raise ConfigError(
                f"calibration.ptq.channel_balance.max_scale: expected a number >= 1, got {max_scale!r}"
            )
        mode = value.get("mode", "rms")
        if not isinstance(mode, str) or mode not in CHANNEL_BALANCE_MODES:
            raise ConfigError(
                f"calibration.ptq.channel_balance.mode: expected one of {list(CHANNEL_BALANCE_MODES)}, got {mode!r}"
            )
        return {"alpha": float(alpha), "max_scale": float(max_scale), "mode": mode}
    raise ConfigError(
        "calibration.ptq.channel_balance: expected false, true, alpha in (0, 1], or mapping "
        f"{list(CHANNEL_BALANCE_KEYS)}, got {value!r}"
    )


# Keys scoped to a specific mode or algorithm family live strictly under their
# own sub-block so a config file shows at a glance which phase reads each knob.
SUBBLOCK_KEYS = {
    "global": ("hessian_dir", "hessian_dtype", "hessian_block", "groups"),
    "sequential": ("per_block",),
    "ptq": (
        "damp",
        "hessian_shrinkage",
        "actorder",
        "block",
        "carry",
        "refit_channel",
        "rtn_frozen",
        "channel_balance",
    ),
    "gptaq": ("alpha", "trust"),
}
AWQ_KEYS = ("alpha_step", "tokens_per_step", "max_calls")
AWQ_DEFAULTS = {
    "alpha_step": 0.1,
    "tokens_per_step": 32,
    "max_calls": 16,
}

CALIBRATION_DEFAULTS = {
    "mode": "global",
    "per_block": 4,
    # The sampling settings are the run's own: a Hessian is only worth what the
    # activations it measured are worth. cfg above 1 costs a second model
    # evaluation per step (the unconditional pass), so a distilled checkpoint
    # that always runs at cfg 1 should say so here. 8 steps matches turbo
    # models natively and captures ~80% of 30-step gain at ~3x lower cost on
    # non-distilled CFG models.
    "cfg": 5.0,
    "steps": 8,
    "frames": None,
    "resolution": 1024,
    "aspect_ratios": ["1:1"],
    "resolution_multiple": 64,
    "sampler": "euler",
    "scheduler": "simple",
    "negative": "worst quality, blurry, jittery, artifacts, distorted",
    # One seed for every prompt of the run.  Position in the prompt list does
    # not change the noise, so a prompt measured alone, appended or summed
    # from another bundle gets the same H as one run over the whole list.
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
    "channel_balance": False,
    "hessian_dtype": "fp32",
    "hessian_block": None,
    "compute_dtype": "auto",
}


class ConfigError(ValueError):
    pass


def is_slash_regex(pattern: str) -> bool:
    """Return True when *pattern* uses inline `/regex/` syntax (case-sensitive)."""
    return len(pattern) >= 3 and pattern.startswith("/") and pattern.endswith("/")


def split_rule_pattern(pattern: str, force_regex: bool = False) -> tuple[bool, str]:
    """Return `(is_regex, body)` for one `rules[].match` entry."""
    if force_regex:
        return True, pattern
    if is_slash_regex(pattern):
        return True, pattern[1:-1]
    return False, pattern


@dataclass(frozen=True)
class Rule:
    match: tuple[str, ...]
    policy: str
    regex: bool = False
    scale: str | None = None
    algorithm: str | None = None
    options: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Config:
    container: str = "comfy_quant"
    downcast_fp32: torch.dtype | None = None
    scope: tuple[str, ...] = ()
    regex: bool = False
    default: str = "keep"
    scale: str = "amax"
    algorithm: str = "rtn"
    rules: tuple[Rule, ...] = ()
    calibration: dict = field(default_factory=dict)
    replace_names: dict = field(default_factory=dict)
    source: str = "<inline>"

    def context(self, rule: Rule) -> QuantContext:
        return QuantContext(
            scale=rule.scale or self.scale,
            algorithm=rule.algorithm or self.algorithm,
            options=rule.options,
        )

    def as_dict(self) -> dict:
        return {
            "container": self.container,
            "downcast_fp32": next(
                (k for k, v in DTYPES.items() if v is self.downcast_fp32), None
            ),
            "scope": list(self.scope),
            "regex": self.regex,
            "default": self.default,
            "scale": self.scale,
            "algorithm": self.algorithm,
            "rules": [
                {
                    "match": list(r.match),
                    "policy": r.policy,
                    **({"regex": True} if r.regex else {}),
                    **({"scale": r.scale} if r.scale else {}),
                    **({"algorithm": r.algorithm} if r.algorithm else {}),
                    **({"options": r.options} if r.options else {}),
                }
                for r in self.rules
            ],
            "calibration": self.calibration,
            "replace_names": dict(self.replace_names),
        }


def _unknown(where: str, keys, allowed) -> None:
    extra = sorted(set(keys) - set(allowed))
    if extra:
        raise ConfigError(f"{where}: unknown key(s) {extra} (allowed: {sorted(allowed)})")


def _str_list(value, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"{where}: expected a list of strings")
    return tuple(value)


def _check_policy(name: str, where: str, *, allow_drop: bool = False) -> None:
    allowed_special = SPECIAL_POLICIES if allow_drop else DEFAULT
    if name in allowed_special:
        return
    if name not in type_names():
        raise ConfigError(f"{where}: unknown policy {name!r} (known: {type_names()})")


def _normalize_cal_dict(cal: dict) -> dict:
    """Return a shallow copy of *cal* with legacy `global.hessian_dtype: fp16` mapped to `corr16`."""
    glob = cal.get("global")
    if isinstance(glob, dict) and glob.get("hessian_dtype") == "fp16":
        out = dict(cal)
        out["global"] = {**glob, "hessian_dtype": "corr16"}
        return out
    return cal


def _check_calibration(cal) -> None:
    if cal is None:
        return
    if not isinstance(cal, dict):
        raise ConfigError("calibration: expected a mapping")
    _unknown("calibration", cal, CALIBRATION_KEYS)
    mode = cal.get("mode", CALIBRATION_DEFAULTS["mode"])
    if mode not in CALIBRATION_MODES:
        raise ConfigError(
            f"calibration.mode: {mode!r} not in {list(CALIBRATION_MODES)}"
        )
    blocks: dict[str, dict] = {}
    for name, keys in SUBBLOCK_KEYS.items():
        block = cal.get(name)
        if block is None:
            blocks[name] = {}
            continue
        if not isinstance(block, dict):
            raise ConfigError(
                f"calibration.{name}: expected a mapping of {list(keys)}"
            )
        _unknown(f"calibration.{name}", block, keys)
        blocks[name] = block

    awq = cal.get("awq")
    if awq is not None:
        if not isinstance(awq, dict):
            raise ConfigError(
                f"calibration.awq: expected a mapping of {list(AWQ_KEYS)}"
            )
        _unknown("calibration.awq", awq, AWQ_KEYS)
        if "alpha_step" in awq:
            val = awq["alpha_step"]
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or not (0.0 < float(val) <= 1.0)
            ):
                raise ConfigError(
                    f"calibration.awq.alpha_step: expected a number in (0, 1], got {val!r}"
                )
        for k_int in ("tokens_per_step", "max_calls"):
            if k_int in awq:
                val = awq[k_int]
                if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                    raise ConfigError(
                        f"calibration.awq.{k_int}: expected an integer >= 1, got {val!r}"
                    )

    glob = blocks["global"]
    seq = blocks["sequential"]
    ptq = blocks["ptq"]
    gptaq = blocks["gptaq"]

    per_block = seq.get("per_block")
    if per_block is not None and (
        not isinstance(per_block, int) or isinstance(per_block, bool) or per_block < 1
    ):
        raise ConfigError(
            "calibration.sequential.per_block: expected an integer >= 1, or null for all "
            "prompts in the file (auto)"
        )
    groups = glob.get("groups")
    if groups is not None and (
        not isinstance(groups, int) or isinstance(groups, bool) or groups < 1
    ):
        raise ConfigError(
            f"calibration.global.groups: expected an integer >= 1 or null, got {groups!r}"
        )
    max_prompts = cal.get("max_prompts")
    if max_prompts is not None and (
        not isinstance(max_prompts, int) or isinstance(max_prompts, bool) or max_prompts < 1
    ):
        raise ConfigError(
            "calibration.max_prompts: expected an integer >= 1, or null for the whole file"
        )
    prompts_val = cal.get("prompts")
    if prompts_val is not None and (
        not isinstance(prompts_val, str) or not prompts_val.strip()
    ):
        raise ConfigError(
            f"calibration.prompts: expected a non-empty file path string or null, got {prompts_val!r}"
        )
    hessian_dir = glob.get("hessian_dir")
    if hessian_dir is not None and (
        not isinstance(hessian_dir, str) or not hessian_dir.strip()
    ):
        raise ConfigError(
            f"calibration.global.hessian_dir: expected a non-empty directory path string or null, got {hessian_dir!r}"
        )
    max_ram_gb = cal.get("max_ram_gb", CALIBRATION_DEFAULTS["max_ram_gb"])
    if (
        isinstance(max_ram_gb, bool)
        or not isinstance(max_ram_gb, (int, float))
        or not math.isfinite(float(max_ram_gb))
        or float(max_ram_gb) <= 0.0
    ):
        raise ConfigError(
            f"calibration.max_ram_gb: expected a positive number, got {max_ram_gb!r}"
        )
    steps = cal.get("steps", CALIBRATION_DEFAULTS["steps"])
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ConfigError(f"calibration.steps: expected an integer >= 1, got {steps!r}")
    from .safetensors_meta import (
        normalize_aspect_ratios,
        normalize_frames,
        normalize_resolution_multiple,
        normalize_resolutions,
    )

    resolution = cal.get("resolution", CALIBRATION_DEFAULTS["resolution"])
    try:
        normalize_resolutions(resolution)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    aspect_ratios = cal.get("aspect_ratios", CALIBRATION_DEFAULTS["aspect_ratios"])
    try:
        normalize_aspect_ratios(aspect_ratios)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    if "resolution_multiple" in cal:
        try:
            normalize_resolution_multiple(cal.get("resolution_multiple"))
        except ValueError as exc:
            raise ConfigError(str(exc)) from None
    if "frames" in cal:
        try:
            normalize_frames(cal.get("frames"))
        except ValueError as exc:
            raise ConfigError(str(exc)) from None
    guidance = cal.get("cfg", CALIBRATION_DEFAULTS["cfg"])
    if isinstance(guidance, bool) or not isinstance(guidance, (int, float)) or guidance < 0:
        raise ConfigError(f"calibration.cfg: expected a number >= 0, got {guidance!r}")
    for key in ("sampler", "scheduler"):
        value = cal.get(key, CALIBRATION_DEFAULTS[key])
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(
                f"calibration.{key}: expected a ComfyUI sampler name as a string, "
                f"got {value!r}"
            )
    negative = cal.get("negative", CALIBRATION_DEFAULTS["negative"])
    if not isinstance(negative, str):
        raise ConfigError(f"calibration.negative: expected a string, got {negative!r}")
    seed = cal.get("seed", CALIBRATION_DEFAULTS["seed"])
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ConfigError(f"calibration.seed: expected an integer >= 0, got {seed!r}")
    dtype = glob.get("hessian_dtype", CALIBRATION_DEFAULTS["hessian_dtype"])
    if dtype not in (*HESSIAN_DTYPES, "fp16"):
        raise ConfigError(
            f"calibration.global.hessian_dtype: {dtype!r} not in {list(HESSIAN_DTYPES)}"
        )
    if "hessian_block" in glob:
        normalize_hessian_block(glob.get("hessian_block"))
    compute_dtype = cal.get("compute_dtype", CALIBRATION_DEFAULTS["compute_dtype"])
    if compute_dtype not in COMPUTE_DTYPES:
        raise ConfigError(
            f"calibration.compute_dtype: {compute_dtype!r} not in {list(COMPUTE_DTYPES)}"
        )
    damp = ptq.get("damp", CALIBRATION_DEFAULTS["damp"])
    if (
        isinstance(damp, bool)
        or not isinstance(damp, (int, float))
        or not math.isfinite(float(damp))
        or float(damp) < 0.0
    ):
        raise ConfigError(f"calibration.ptq.damp: expected a number >= 0, got {damp!r}")
    normalize_hessian_shrinkage(
        ptq.get("hessian_shrinkage", CALIBRATION_DEFAULTS["hessian_shrinkage"])
    )
    block_sz = ptq.get("block", CALIBRATION_DEFAULTS["block"])
    if not isinstance(block_sz, int) or isinstance(block_sz, bool) or block_sz < 1:
        raise ConfigError(
            f"calibration.ptq.block: expected an integer >= 1, got {block_sz!r}"
        )
    for key in ("rtn_frozen", "carry"):
        val = ptq.get(key, CALIBRATION_DEFAULTS[key])
        if not isinstance(val, bool):
            raise ConfigError(f"calibration.ptq.{key}: expected true or false")
    normalize_actorder(ptq.get("actorder", CALIBRATION_DEFAULTS["actorder"]))
    normalize_refit_channel(ptq.get("refit_channel", CALIBRATION_DEFAULTS["refit_channel"]))
    normalize_channel_balance(
        ptq.get("channel_balance", CALIBRATION_DEFAULTS["channel_balance"])
    )
    alpha = gptaq.get("alpha", CALIBRATION_DEFAULTS["alpha"])
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(float(alpha))
        or float(alpha) < 0.0
    ):
        raise ConfigError(f"calibration.gptaq.alpha: expected a number >= 0, got {alpha!r}")
    trust = gptaq.get("trust", CALIBRATION_DEFAULTS["trust"])
    if not isinstance(trust, bool):
        raise ConfigError("calibration.gptaq.trust: expected true or false")
    clip = cal.get("clip")
    if clip is not None:
        if not isinstance(clip, dict):
            raise ConfigError("calibration.clip: expected a mapping with path/type")
        _unknown("calibration.clip", clip, {"path", "type"})
        if clip and not isinstance(clip.get("path"), str):
            raise ConfigError("calibration.clip.path: expected a file name")
        if "type" in clip and not isinstance(clip["type"], str):
            raise ConfigError("calibration.clip.type: expected a CLIP type name")
    vae = cal.get("vae")
    if vae is not None:
        if not isinstance(vae, dict):
            raise ConfigError("calibration.vae: expected a mapping with path")
        _unknown("calibration.vae", vae, {"path"})
        if vae and not isinstance(vae.get("path"), str):
            raise ConfigError("calibration.vae.path: expected a file name")
    folders = cal.get("folders")
    if folders is not None:
        if not isinstance(folders, dict):
            raise ConfigError(
                "calibration.folders: expected a mapping of kind -> folder name(s)"
            )
        from . import paths as pathsmod

        for kind, names in folders.items():
            if kind not in pathsmod.DEFAULT_FOLDERS:
                raise ConfigError(
                    f"calibration.folders: unknown kind {kind!r} "
                    f"(known: {sorted(pathsmod.DEFAULT_FOLDERS)})"
                )
            ok = isinstance(names, str) or (
                isinstance(names, list) and all(isinstance(v, str) for v in names)
            )
            if not ok:
                raise ConfigError(
                    f"calibration.folders.{kind}: expected a folder name or a list of names"
                )


def calibration_settings(cfg: Config) -> dict:
    """The calibration block with every documented default filled in.

    Sub-blocks (`global`, `sequential`, `ptq`, `gptaq`) are flattened so the
    pipeline reads `cal["per_block"]`, `cal["hessian_dir"]`, `cal["damp"]`,
    `cal["alpha"]`, etc. `cal["awq"]` is always a dict with `AWQ_DEFAULTS`.
    """
    cal = dict(CALIBRATION_DEFAULTS)
    raw = dict(cfg.calibration or {})
    awq_raw = raw.pop("awq", None) or {}
    sub_vals = {}
    for name, keys in SUBBLOCK_KEYS.items():
        block = raw.pop(name, None) or {}
        for key in keys:
            if key in block:
                sub_vals[key] = block[key]
    cal.update(raw)
    cal.update(sub_vals)
    from .safetensors_meta import normalize_frames

    cal["hessian_dtype"] = normalize_hessian_dtype(
        str(cal.get("hessian_dtype", CALIBRATION_DEFAULTS["hessian_dtype"]))
    )
    cal["hessian_block"] = normalize_hessian_block(cal.get("hessian_block"))
    cal["hessian_shrinkage"] = normalize_hessian_shrinkage(cal.get("hessian_shrinkage"))
    cal["channel_balance"] = normalize_channel_balance(cal.get("channel_balance"))
    cal["frames"] = normalize_frames(cal.get("frames"))
    cal["awq"] = {**AWQ_DEFAULTS, **awq_raw}
    return cal


def _parse_rule(raw: dict, idx: int, base: Config) -> Rule:
    where = f"rules[{idx}]"
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: expected a mapping")
    _unknown(where, raw, RULE_KEYS)
    if "policy" not in raw:
        raise ConfigError(f"{where}: missing 'policy'")
    match = _str_list(raw.get("match"), f"{where}.match")
    if not match:
        raise ConfigError(f"{where}.match: empty rule would never apply")
    policy = raw["policy"]
    _check_policy(policy, where, allow_drop=True)
    regex = bool(raw.get("regex", base.regex))
    import re

    for pat in match:
        is_re, body = split_rule_pattern(pat, force_regex=regex)
        if is_re:
            try:
                re.compile(body)
            except re.error as exc:
                raise ConfigError(f"{where}.match: bad regex {pat!r}: {exc}") from None
    scale = raw.get("scale")
    algorithm = raw.get("algorithm")
    options = raw.get("options") or {}
    if not isinstance(options, dict):
        raise ConfigError(f"{where}.options: expected a mapping")
    rule = Rule(match, policy, regex, scale, algorithm, options)
    if policy in SPECIAL_POLICIES:
        if scale or algorithm or options:
            raise ConfigError(f"{where}: policy {policy!r} takes no scale/algorithm/options")
        return rule
    get_type(policy).check(base.context(rule))
    return rule


def parse(raw: dict, source: str = "<inline>") -> Config:
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a mapping")
    _unknown("config", raw, TOP_KEYS)
    _check_calibration(raw.get("calibration"))

    container = raw.get("container", "comfy_quant")
    if container not in CONTAINERS:
        raise ConfigError(f"container: {container!r} not in {CONTAINERS}")

    down = raw.get("downcast_fp32")
    if down is not None and down not in DTYPES:
        raise ConfigError(f"downcast_fp32: {down!r} not in {sorted(DTYPES)}")

    default = raw.get("default", "keep")
    _check_policy(default, "default")

    scope = _str_list(raw.get("scope"), "scope")
    if scope:
        import re

        for pat in scope:
            if is_slash_regex(pat):
                try:
                    re.compile(pat[1:-1])
                except re.error as exc:
                    raise ConfigError(f"scope: bad regex {pat!r}: {exc}") from None

    base = Config(
        container=container,
        downcast_fp32=DTYPES[down] if down else None,
        scope=scope,
        regex=bool(raw.get("regex", False)),
        default=default,
        scale=raw.get("scale", "amax"),
        algorithm=raw.get("algorithm", "rtn"),
        calibration=_normalize_cal_dict(raw.get("calibration") or {}),
        source=source,
    )
    if base.scale not in ("amax", "mse", "percentile", "none"):
        raise ConfigError(f"scale: {base.scale!r} unknown")
    # Ask the registry, not a copy of it: adding an algorithm should not need a
    # second list kept in sync here.
    if base.algorithm != "rtn" and base.algorithm not in algorithm_names():
        raise ConfigError(
            f"algorithm: {base.algorithm!r} unknown (known: rtn, {', '.join(algorithm_names())})"
        )
    if default not in SPECIAL_POLICIES:
        get_type(default).check(base.context(Rule(("",), default)))

    rules = raw.get("rules") or []
    if not isinstance(rules, list):
        raise ConfigError("rules: expected a list")
    replace = raw.get("replace_names") or {}
    if not isinstance(replace, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in replace.items()
    ):
        raise ConfigError("replace_names: expected a mapping of prefix -> prefix")
    return Config(
        **{
            **base.__dict__,
            "rules": tuple(_parse_rule(r, i, base) for i, r in enumerate(rules)),
            "replace_names": replace,
        }
    )


def load(path: str | Path) -> Config:
    from .sample_input import resolve_config_path, resolve_prompts_path

    path = resolve_config_path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        # A missing or unreadable config is a config error, not a traceback.
        raise ConfigError(f"{path}: {exc.strerror or exc}") from None
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            raw = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigError(f"{path}: {exc}") from None
    elif path.suffix.lower() == ".json":
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{path}: {exc}") from None
    else:
        raise ConfigError(f"{path}: expected .yaml/.yml/.json")
    raw = {} if raw is None else raw
    # Resolve relative calibration.prompts next to the config first, then
    # `user/prompts/` (or `$DITQUANT_USER_DIR/prompts/`), then repo `prompts/`.
    if isinstance(raw, dict):
        cal = raw.get("calibration") or {}
        if isinstance(cal, dict):
            prompts = cal.get("prompts")
            if isinstance(prompts, str) and prompts.strip() and not Path(prompts).expanduser().is_absolute():
                resolved = resolve_prompts_path(prompts, config_path=path)
                if resolved.is_file():
                    cal["prompts"] = str(resolved)
                    raw["calibration"] = cal
    return parse(raw, source=str(path))


def single_policy(policy: str, scale: str = "amax", algorithm: str = "rtn") -> Config:
    """Config-free path: quantize everything with one policy."""
    _check_policy(policy, "--policy")
    if policy in SPECIAL_POLICIES:
        raise ConfigError(f"--policy {policy!r} is not a quantization format")
    if scale not in ("amax", "mse", "percentile", "none"):
        raise ConfigError(f"scale: {scale!r} unknown")
    if algorithm != "rtn" and algorithm not in algorithm_names():
        raise ConfigError(
            f"algorithm: {algorithm!r} unknown (known: rtn, {', '.join(algorithm_names())})"
        )
    cfg = Config(scale=scale, algorithm=algorithm, source="<cli>")
    rule = Rule(("",), policy, False, None, None, {})
    get_type(policy).check(cfg.context(rule))
    return Config(**{**cfg.__dict__, "rules": (rule,)})
