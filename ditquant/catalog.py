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
        {"key": "four_over_six", "type": "bool", "default": True},
        {"key": "scale_sweep", "type": "bool", "default": True},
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
