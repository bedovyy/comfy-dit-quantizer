"""Formats ComfyUI can load but we cannot produce here. Registered so config
validation fails with a reason instead of silently keeping the layer."""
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
    reason = "requires offline AWQ calibration (activation-aware scales)"


@register
class SVDQuantW4A4(_Offline):
    name = "svdquant_w4a4"
    comfy_format = "svdquant_w4a4"
    reason = "requires offline SVDQuant factorization (smooth factor, low-rank branch)"


@register
class MXFP4(_Offline):
    name = "mxfp4"
    comfy_format = "mxfp4"
    reason = "comfy_kitchen has no MXFP4 kernel yet"
