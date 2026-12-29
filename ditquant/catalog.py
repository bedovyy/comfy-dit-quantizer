"""Names the command line needs before any tensor library is loaded.

`main.py quantize --help` used to import torch through `config`, so on a machine
without it the help text was an ImportError traceback. The parser only needs the
*names* of the formats, algorithms, scales and dtypes, so they live here in a
module that imports nothing.

`tests/test_catalog.py` holds these equal to the registries that own the real
implementations, so a new format that forgets this file fails the suite rather
than quietly disappearing from the help.
"""

#: Formats this tool can actually write.
POLICIES = (
    "asym_w4a8_int8",
    "convrot_w4a4",
    "float8_e4m3fn",
    "float8_e5m2",
    "int8_tensorwise",
    "mxfp8",
    "nvfp4",
    "w3a8_int8",
    "w5a8_int8",
    "w6a8_int8",
)

#: Registered so a config that names one fails with a reason instead of quietly
#: leaving the layer alone. They are names, not implementations.
RESERVED = ("awq_w4a16", "mxfp4", "svdquant_w4a4")

#: `rtn` is not in the algorithm registry: it is the absence of one.
ALGORITHMS = ("rtn", "gptq", "ldlq", "gptaq")

SCALES = ("amax", "mse", "percentile", "none")

DTYPES = ("bf16", "fp16")

#: Per-policy rule option schemas (`rules[].options`), kept equal to
#: `QuantType.option_schema()` by `tests/test_catalog.py` so both CLI tools and
#: the WebUI share a single torch-free source of truth.
FORMAT_OPTION_SPECS: dict[str, list[dict[str, object]]] = {
    "int8_tensorwise": [
        {"key": "per_channel", "type": "bool", "default": True},
        {"key": "convrot", "type": "bool", "default": True},
        {"key": "convrot_groupsize", "type": "int", "default": 256},
    ],
    "nvfp4": [
        {"key": "scale_sweep", "type": "bool", "default": True},
        {"key": "four_over_six", "type": "bool", "default": True},
        {"key": "input_scale", "type": "input_scale", "default": False},
        {"key": "awq", "type": "bool", "default": False},
    ],
    "float8_e4m3fn": [
        {"key": "input_scale", "type": "input_scale", "default": False},
    ],
    "float8_e5m2": [
        {"key": "input_scale", "type": "input_scale", "default": False},
    ],
    "convrot_w4a4": [
        {"key": "convrot_groupsize", "type": "int", "default": 256},
        {"key": "linear_dtype", "type": "enum", "default": "int4", "choices": ["int4", "int8"]},
    ],
    "w3a8_int8": [
        {"key": "group_size", "type": "int", "default": 16},
        {"key": "convrot_groupsize", "type": "int", "default": 256},
    ],
    "asym_w4a8_int8": [
        {"key": "group_size", "type": "int", "default": 16},
        {"key": "convrot_groupsize", "type": "int", "default": 256},
    ],
    "w5a8_int8": [
        {"key": "group_size", "type": "int", "default": 16},
        {"key": "convrot_groupsize", "type": "int", "default": 256},
    ],
    "w6a8_int8": [
        {"key": "group_size", "type": "int", "default": 16},
        {"key": "convrot_groupsize", "type": "int", "default": 256},
    ],
    "mxfp8": [],
}

#: Per-policy kernel input-dimension (`k = in_features`) alignment rules.
#: Single torch-free source of truth shared by `QuantType.supports_shape()`,
#: WebUI Hessian cache target checks, and the frontend Layer Tree via `/api/schema`.
FORMAT_SHAPE_RULES: dict[str, dict[str, object]] = {
    "float8_e4m3fn": {},
    "float8_e5m2": {},
    "nvfp4": {},
    "mxfp8": {"k_div": [32]},
    "int8_tensorwise": {
        "k_opt_div": [
            {"key": "convrot_groupsize", "default": 256, "when": "convrot", "when_default": True},
        ],
    },
    "convrot_w4a4": {
        "k_opt_div": [{"key": "convrot_groupsize", "default": 256}],
    },
    "w3a8_int8": {
        "k_div": [16],
        "k_opt_div": [
            {"key": "group_size", "default": 16},
            {"key": "convrot_groupsize", "default": 256},
        ],
    },
    "asym_w4a8_int8": {
        "k_div": [16],
        "k_opt_div": [
            {"key": "group_size", "default": 16},
            {"key": "convrot_groupsize", "default": 256},
        ],
    },
    "w5a8_int8": {
        "k_div": [16],
        "k_opt_div": [
            {"key": "group_size", "default": 16},
            {"key": "convrot_groupsize", "default": 256},
        ],
    },
    "w6a8_int8": {
        "k_div": [16],
        "k_opt_div": [
            {"key": "group_size", "default": 16},
            {"key": "convrot_groupsize", "default": 256},
        ],
    },
}


def supports_policy_shape(
    policy: str,
    shape: tuple[int, ...],
    opts: dict[str, object] | None = None,
) -> bool:
    """Return True when a 2-D weight of *shape* satisfies *policy*'s kernel alignment."""
    if len(shape) != 2:
        return False
    k = int(shape[1])
    if k <= 0:
        return False
    rule = FORMAT_SHAPE_RULES.get(policy)
    if not rule:
        return True
    k_divs = rule.get("k_div")
    if isinstance(k_divs, (list, tuple)):
        for d in k_divs:
            if isinstance(d, int) and d > 0 and k % d != 0:
                return False
    o = opts or {}
    opt_divs = rule.get("k_opt_div")
    if isinstance(opt_divs, (list, tuple)):
        for entry in opt_divs:
            if not isinstance(entry, dict):
                continue
            when = entry.get("when")
            if isinstance(when, str):
                active = bool(o[when]) if when in o else bool(entry.get("when_default", True))
                if not active:
                    continue
            default_d = int(entry["default"])
            raw = o.get(str(entry["key"]))
            try:
                d = int(raw) if raw not in (None, "") else default_d
            except (TypeError, ValueError):
                d = default_d
            if d <= 0:
                d = default_d
            if k % d != 0:
                return False
    return True


#: Per-policy PTQ capability metadata (torch-free single source of truth).
#: Verified equal to live `QuantType` methods by `tests/test_catalog.py` and
#: exported to the WebUI via `/api/schema` so CLI and GUI stay in lockstep.
#:
#: Keys per policy:
#:   - `scales`: list[str] of supported scale methods (`QuantType.scales`)
#:   - `fit_group`: None | {"size": int, "when": opt_key, "when_default": bool} | {"opt": opt_key, "default": int}
#:   - `refit_channel`: bool | {"when": opt_key, "when_default": bool}
#:   - `block_limit`: None | int | {"opt": opt_key, "default": int}
FORMAT_CAPABILITIES: dict[str, dict[str, object]] = {
    "float8_e4m3fn": {
        "scales": ["amax", "mse", "percentile"],
        "fit_group": None,
        "refit_channel": False,
        "block_limit": None,
    },
    "float8_e5m2": {
        "scales": ["amax", "mse", "percentile"],
        "fit_group": None,
        "refit_channel": False,
        "block_limit": None,
    },
    "int8_tensorwise": {
        "scales": ["amax", "mse", "percentile"],
        "fit_group": None,
        "refit_channel": {"when": "per_channel", "when_default": True},
        "block_limit": None,
    },
    "convrot_w4a4": {
        "scales": ["amax", "mse", "percentile", "none"],
        "fit_group": None,
        "refit_channel": True,
        "block_limit": None,
    },
    "mxfp8": {
        "scales": ["amax", "none"],
        "fit_group": None,
        "refit_channel": False,
        "block_limit": 32,
    },
    "nvfp4": {
        "scales": ["amax", "none"],
        "fit_group": {"size": 16, "when": "scale_sweep", "when_default": True},
        "refit_channel": False,
        "block_limit": 16,
    },
    "w3a8_int8": {
        "scales": ["amax", "none"],
        "fit_group": {"opt": "group_size", "default": 16},
        "refit_channel": True,
        "block_limit": {"opt": "group_size", "default": 16},
    },
    "asym_w4a8_int8": {
        "scales": ["amax", "none"],
        "fit_group": {"opt": "group_size", "default": 16},
        "refit_channel": True,
        "block_limit": {"opt": "group_size", "default": 16},
    },
    "w5a8_int8": {
        "scales": ["amax", "none"],
        "fit_group": {"opt": "group_size", "default": 16},
        "refit_channel": True,
        "block_limit": {"opt": "group_size", "default": 16},
    },
    "w6a8_int8": {
        "scales": ["amax", "none"],
        "fit_group": {"opt": "group_size", "default": 16},
        "refit_channel": True,
        "block_limit": {"opt": "group_size", "default": 16},
    },
}

_SPECIAL_POLICIES = frozenset({"keep", "drop", "error"})


def _opt_int(opts: dict[str, object], key: str, default: int) -> int:
    raw = opts.get(key)
    try:
        val = int(raw) if raw not in (None, "") else default
    except (TypeError, ValueError):
        return default
    return val if val > 0 else default


def policy_fit_group_size(policy: str, opts: dict[str, object] | None = None) -> int | None:
    """Return active on-the-fly `fit_group` width for *policy*/*opts*, or None."""
    cap = FORMAT_CAPABILITIES.get(policy)
    if not cap:
        return None
    spec = cap.get("fit_group")
    if not isinstance(spec, dict):
        return None
    o = opts or {}
    when = spec.get("when")
    if isinstance(when, str):
        active = bool(o[when]) if when in o else bool(spec.get("when_default", True))
        if not active:
            return None
        return int(spec["size"])
    if isinstance(spec.get("opt"), str):
        return _opt_int(o, str(spec["opt"]), int(spec["default"]))
    return None


def policy_supports_refit_channel(policy: str, opts: dict[str, object] | None = None) -> bool:
    """Return True when *policy*/*opts* stores a per-channel scale usable by `refit_channel`."""
    cap = FORMAT_CAPABILITIES.get(policy)
    if not cap:
        return False
    spec = cap.get("refit_channel")
    if isinstance(spec, bool):
        return spec
    if isinstance(spec, dict) and isinstance(spec.get("when"), str):
        o = opts or {}
        key = str(spec["when"])
        return bool(o[key]) if key in o else bool(spec.get("when_default", True))
    return False


def policy_block_limit(policy: str, opts: dict[str, object] | None = None) -> int | None:
    """Return block-local (`carry: false`) column limit for *policy*/*opts*, or None."""
    cap = FORMAT_CAPABILITIES.get(policy)
    if not cap:
        return None
    spec = cap.get("block_limit")
    if isinstance(spec, int):
        return spec
    if isinstance(spec, dict) and isinstance(spec.get("opt"), str):
        return _opt_int(opts or {}, str(spec["opt"]), int(spec["default"]))
    return None


def _unique_ordered(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def analyze_config_fallbacks(
    raw_cfg: dict[str, object] | None,
    eff_cal: dict[str, object] | None = None,
) -> list[dict[str, object]]:
    """Detect predictable config/option overlaps that fall back or no-op at runtime.

    Pure Python (zero torch): shared by CLI upfront logs, `--validate-only`,
    and WebUI `/api/config/inspect` so every interface reports identical notes.
    """
    if not isinstance(raw_cfg, dict):
        return []
    base_algo = str(raw_cfg.get("algorithm") or "rtn")
    default_pol = str(raw_cfg.get("default") or "keep")
    rules_raw = raw_cfg.get("rules") if isinstance(raw_cfg.get("rules"), list) else []

    entries: list[dict[str, object]] = []
    for idx, r in enumerate(rules_raw):
        if not isinstance(r, dict):
            continue
        pol = str(r.get("policy") or "")
        if not pol or pol in _SPECIAL_POLICIES or pol not in FORMAT_CAPABILITIES:
            continue
        algo = str(r.get("algorithm") or base_algo)
        opts = r.get("options") if isinstance(r.get("options"), dict) else {}
        entries.append({"idx": idx, "policy": pol, "algorithm": algo, "options": opts})
    if default_pol not in _SPECIAL_POLICIES and default_pol in FORMAT_CAPABILITIES:
        entries.append({"idx": None, "policy": default_pol, "algorithm": base_algo, "options": {}})

    advisories: list[dict[str, object]] = []
    if not entries:
        return advisories

    # 1. Per-rule option overlap: int8_tensorwise convrot=false ignores convrot_groupsize
    ignored_gs_rules: list[int] = []
    for e in entries:
        if e["policy"] != "int8_tensorwise" or e["idx"] is None:
            continue
        opts = e["options"]
        assert isinstance(opts, dict)
        if opts.get("convrot") is False and "convrot_groupsize" in opts:
            ignored_gs_rules.append(int(e["idx"]))
    if ignored_gs_rules:
        lbl = ", ".join(f"#{i + 1}" for i in ignored_gs_rules)
        advisories.append({
            "code": "convrot_groupsize_ignored",
            "field": "rule_opt",
            "rule_indices": ignored_gs_rules,
            "scope": "all" if len(ignored_gs_rules) == len(entries) else "partial",
            "fallback": "ignored (convrot: false)",
            "policies": ["int8_tensorwise"],
            "message": f"rule {lbl} (int8_tensorwise): convrot_groupsize is ignored while convrot=false",
        })

    # 1b. Per-rule option overlap: nvfp4 four_over_six=true requires scale_sweep=true
    ignored_46_rules: list[int] = []
    for e in entries:
        if e["policy"] != "nvfp4" or e["idx"] is None:
            continue
        opts = e["options"]
        assert isinstance(opts, dict)
        if opts.get("scale_sweep") is False and opts.get("four_over_six") is True:
            ignored_46_rules.append(int(e["idx"]))
    if ignored_46_rules:
        lbl = ", ".join(f"#{i + 1}" for i in ignored_46_rules)
        advisories.append({
            "code": "nvfp4_four_over_six_requires_sweep",
            "field": "rule_opt",
            "rule_indices": ignored_46_rules,
            "scope": "all" if len(ignored_46_rules) == len(entries) else "partial",
            "fallback": "fallback: four_over_six=false (448)",
            "policies": ["nvfp4"],
            "message": (
                f"rule {lbl} (nvfp4): four_over_six=true requires scale_sweep=true "
                "-> fallback: four_over_six=false (448)"
            ),
        })

    cal = eff_cal if isinstance(eff_cal, dict) else {}
    ptq_entries = [e for e in entries if e["algorithm"] != "rtn"]
    rtn_entries = [e for e in entries if e["algorithm"] == "rtn"]

    if bool(cal.get("rtn_frozen", False)) and not rtn_entries:
        advisories.append({
            "code": "rtn_frozen_ignored",
            "field": "rtn_frozen",
            "scope": "all",
            "fallback": "ignored (non-RTN)",
            "policies": _unique_ordered([str(e["policy"]) for e in ptq_entries]),
            "message": "ptq.rtn_frozen=true only applies to algorithm=rtn (ignored for PTQ rules)",
        })

    if not ptq_entries:
        return advisories

    # 2. actorder vs on-the-fly fit_group
    ao = cal.get("actorder", False)
    with_fg = [
        e for e in ptq_entries
        if policy_fit_group_size(str(e["policy"]), e["options"]) is not None  # type: ignore[arg-type]
    ]
    without_fg = [
        e for e in ptq_entries
        if policy_fit_group_size(str(e["policy"]), e["options"]) is None  # type: ignore[arg-type]
    ]
    if ao == "group" and without_fg:
        fb_pols = _unique_ordered([str(e["policy"]) for e in without_fg])
        kept_pols = _unique_ordered([str(e["policy"]) for e in with_fg])
        if not kept_pols:
            advisories.append({
                "code": "actorder_group_fallback",
                "field": "actorder",
                "scope": "all",
                "fallback": "fallback: true",
                "policies": fb_pols,
                "message": (
                    f"ptq.actorder='group' -> fallback: true (global) on {', '.join(fb_pols)} "
                    "(no active on-the-fly fit_group)"
                ),
            })
        else:
            advisories.append({
                "code": "actorder_group_fallback",
                "field": "actorder",
                "scope": "partial",
                "fallback": "partial fallback: true",
                "policies": fb_pols,
                "message": (
                    f"ptq.actorder='group' -> group-preserving on {', '.join(kept_pols)}; "
                    f"fallback: true (global) on {', '.join(fb_pols)}"
                ),
            })
    elif ao is True and with_fg:
        fg_pols = _unique_ordered([str(e["policy"]) for e in with_fg])
        advisories.append({
            "code": "actorder_disables_fit_group",
            "field": "actorder",
            "scope": "all" if not without_fg else "partial",
            "fallback": "fit_group: off",
            "policies": fg_pols,
            "message": (
                f"ptq.actorder=true disables on-the-fly fit_group on {', '.join(fg_pols)} "
                "(use actorder: 'group' / --actorder-group to keep fit_group active)"
            ),
        })

    # 3. refit_channel on formats without per-channel scale
    refit = cal.get("refit_channel", False)
    if refit is not False and refit not in (None, "", "false"):
        refit_lbl = "ls" if refit is True else str(refit)
        sup = [
            e for e in ptq_entries
            if policy_supports_refit_channel(str(e["policy"]), e["options"])  # type: ignore[arg-type]
        ]
        unsup = [
            e for e in ptq_entries
            if not policy_supports_refit_channel(str(e["policy"]), e["options"])  # type: ignore[arg-type]
        ]
        if unsup:
            unsup_pols = _unique_ordered([str(e["policy"]) for e in unsup])
            sup_pols = _unique_ordered([str(e["policy"]) for e in sup])
            if not sup_pols:
                advisories.append({
                    "code": "refit_channel_unsupported",
                    "field": "refit_channel",
                    "scope": "all",
                    "fallback": "fallback: off",
                    "policies": unsup_pols,
                    "message": (
                        f"ptq.refit_channel={refit_lbl} -> fallback: off "
                        f"(ignored on {', '.join(unsup_pols)}: no per-channel scale)"
                    ),
                })
            else:
                advisories.append({
                    "code": "refit_channel_unsupported",
                    "field": "refit_channel",
                    "scope": "partial",
                    "fallback": "partial fallback: off",
                    "policies": unsup_pols,
                    "message": (
                        f"ptq.refit_channel={refit_lbl} -> applied on {', '.join(sup_pols)}; "
                        f"fallback: off on {', '.join(unsup_pols)}"
                    ),
                })
        gptaq_refit = [e for e in sup if e["algorithm"] == "gptaq"]
        if gptaq_refit and refit_lbl in ("energy", "unit_gain"):
            g_pols = _unique_ordered([str(e["policy"]) for e in gptaq_refit])
            advisories.append({
                "code": "gptaq_refit_mode",
                "field": "refit_channel",
                "scope": "all" if len(gptaq_refit) == len(sup) else "partial",
                "fallback": "fallback: ls (gptaq)",
                "policies": g_pols,
                "message": (
                    f"ptq.refit_channel={refit_lbl} under gptaq needs X^T X -> "
                    "fallback: ls (asymmetric least-squares refit)"
                ),
            })

    # 4. block / carry overlaps
    try:
        block = int(cal.get("block", 128) or 128)
    except (TypeError, ValueError):
        block = 128
    carry = bool(cal.get("carry", True))

    ldlq_entries = [e for e in ptq_entries if e["algorithm"] == "ldlq"]
    gptq_entries = [e for e in ptq_entries if e["algorithm"] in ("gptq", "gptaq")]

    if not carry and ldlq_entries:
        ldlq_pols = _unique_ordered([str(e["policy"]) for e in ldlq_entries])
        advisories.append({
            "code": "carry_ignored_ldlq",
            "field": "carry",
            "scope": "all" if not gptq_entries else "partial",
            "fallback": "fallback: carry=true (ldlq)",
            "policies": ldlq_pols,
            "message": "ptq.carry=false is ignored by ldlq (LDLQ always propagates error globally)",
        })

    if not carry and gptq_entries:
        capped_pairs: list[tuple[str, int]] = []
        for e in gptq_entries:
            lim = policy_block_limit(str(e["policy"]), e["options"])  # type: ignore[arg-type]
            if lim is not None and block > lim:
                capped_pairs.append((str(e["policy"]), lim))
        if capped_pairs:
            cap_pols = _unique_ordered([p for p, _ in capped_pairs])
            min_lim = min(lim for _, lim in capped_pairs)
            lims_str = "/".join(str(x) for x in sorted({lim for _, lim in capped_pairs}))
            advisories.append({
                "code": "block_capped",
                "field": "block",
                "scope": "all" if len(capped_pairs) == len(gptq_entries) else "partial",
                "fallback": f"fallback: block={min_lim}",
                "policies": cap_pols,
                "message": (
                    f"ptq.block={block} -> capped to {lims_str} on {', '.join(cap_pols)} "
                    "(carry=false stays inside one scale group)"
                ),
            })

    # 5. Triton PTQ block kernel limit (>128 falls back to PyTorch loop)
    triton_fb_pols: list[str] = []
    triton_reason = ""
    for e in ptq_entries:
        pol = str(e["policy"])
        opts = e["options"]
        assert isinstance(opts, dict)
        fg = None if ao is True else policy_fit_group_size(pol, opts)
        if fg is not None:
            if fg > 128:
                triton_fb_pols.append(pol)
                if not triton_reason:
                    triton_reason = f"group_size={fg} > 128"
        else:
            lim = policy_block_limit(pol, opts)
            eff_b = min(block, lim) if (not carry and e["algorithm"] in ("gptq", "gptaq") and lim) else block
            if eff_b > 128:
                triton_fb_pols.append(pol)
                if not triton_reason:
                    triton_reason = f"ptq.block={eff_b} > 128"
    if triton_fb_pols:
        triton_fb_pols = _unique_ordered(triton_fb_pols)
        advisories.append({
            "code": "block_triton_fallback",
            "field": "block",
            "scope": "all" if len(triton_fb_pols) == len(ptq_entries) else "partial",
            "fallback": "fallback: PyTorch loop",
            "policies": triton_fb_pols,
            "message": (
                f"{triton_reason} exceeds fused Triton kernel limit (<=128) on {', '.join(triton_fb_pols)} "
                "-> fallback: PyTorch column loop (slower)"
            ),
        })

    # 6. GPTAQ alpha == 0 falls back to plain GPTQ
    gptaq_entries = [e for e in ptq_entries if e["algorithm"] == "gptaq"]
    if gptaq_entries:
        try:
            alpha = float(cal.get("alpha", 0.25) if cal.get("alpha") is not None else 0.25)
        except (TypeError, ValueError):
            alpha = 0.25
        if alpha == 0.0:
            advisories.append({
                "code": "gptaq_alpha_zero",
                "field": "gptaq",
                "scope": "all" if len(gptaq_entries) == len(ptq_entries) else "partial",
                "fallback": "fallback: gptq",
                "policies": _unique_ordered([str(e["policy"]) for e in gptaq_entries]),
                "message": "gptaq.alpha=0.0 skips asymmetric target shift -> fallback: plain GPTQ",
            })

    return advisories
