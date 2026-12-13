"""Names the command line needs before any tensor library is loaded.

`quantize.py --help` used to import torch through `config`, so on a machine
without it the help text was an ImportError traceback. The parser only needs the
*names* of the formats, algorithms, scales and dtypes, so they live here in a
module that imports nothing.

`tests/test_catalog.py` holds these equal to the registries that own the real
implementations, so a new format that forgets this file fails the suite rather
than quietly disappearing from the help.
"""

#: Formats this tool can actually write.
POLICIES = (
    "convrot_w4a4",
    "float8_e4m3fn",
    "float8_e5m2",
    "int8_convrot",
    "int8_rowwise",
    "int8_tensorwise",
    "mxfp8",
    "nvfp4",
    "w3a8",
    "w4a8",
    "w5a8",
    "w6a8",
)

#: Registered so a config that names one fails with a reason instead of quietly
#: leaving the layer alone. They are names, not implementations.
RESERVED = ("awq_w4a16", "mxfp4", "svdquant_w4a4")

#: `rtn` is not in the algorithm registry: it is the absence of one.
ALGORITHMS = ("rtn", "gptq", "ldlq", "gptaq")

SCALES = ("amax", "mse", "percentile", "none")

DTYPES = ("bf16", "fp16")
