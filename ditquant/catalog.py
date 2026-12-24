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
