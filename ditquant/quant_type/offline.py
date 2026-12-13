"""Names for formats this tool cannot write.

They are registered so that a config naming one fails with a reason instead of
silently leaving the layer in bf16, and so `--validate-only` can report it before
a build starts. `check()` always raises: nothing here quantizes.

Two different reasons sit behind the three names.

`awq_w4a16` and `svdquant_w4a4` do have kernels: comfy_kitchen ships
`TensorCoreAWQW4A16Layout` and `TensorCoreSVDQuantW4A4Layout`, both with
`dequantize` and forward handlers. What is missing is the tensors. AWQ needs
per-group scales *and* zero points from an activation-aware search; SVDQuant
needs a smoothing factor plus a low-rank branch (`proj_down`, `proj_up`). Those
are calibration features, not a packing change, so the names stay unproducible
here. ComfyUI also has no `QUANT_ALGOS` entry for either, which is a separate and
much smaller gap on its side.

`mxfp4` has neither: comfy_kitchen has no MXFP4 layout at all (only MXFP8), so
there is no kernel to write into.
"""
from __future__ import annotations

from .base import QuantType, UnsupportedError, register


class _Offline(QuantType):
    offline = True
    reason = ""

    def check(self, ctx):
        raise UnsupportedError(f"{self.name}: {self.reason}")


@register
class AWQW4A16(_Offline):
    name = "awq_w4a16"
    comfy_format = "awq_w4a16"
    reason = (
        "needs an activation-aware search for per-group scales and zero points; "
        "comfy_kitchen has the kernel, this tool has no AWQ calibration"
    )


@register
class SVDQuantW4A4(_Offline):
    name = "svdquant_w4a4"
    comfy_format = "svdquant_w4a4"
    reason = (
        "needs a smoothing factor and a low-rank branch from an SVD factorization; "
        "comfy_kitchen has the kernel, this tool has no SVDQuant calibration"
    )


@register
class MXFP4(_Offline):
    name = "mxfp4"
    comfy_format = "mxfp4"
    reason = "comfy_kitchen has no MXFP4 layout at all, only MXFP8"
