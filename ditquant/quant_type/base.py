"""QuantType contract: one file per comfy_kitchen storage format."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch
from comfy_kitchen.tensor import QuantizedTensor

SCALES = ("amax", "mse", "percentile", "none")
ALGORITHMS = ("rtn", "gptq")


class UnsupportedError(ValueError):
    """The requested format / scale / algorithm combination cannot be honored."""


@dataclass(frozen=True)
class QuantContext:
    scale: str = "amax"
    algorithm: str = "rtn"
    options: dict[str, Any] = field(default_factory=dict)

    def opt(self, key: str, default: Any = None) -> Any:
        return self.options.get(key, default)


class QuantType:
    name: str = ""
    comfy_format: str = ""
    scales: frozenset[str] = frozenset({"amax", "mse", "percentile"})
    algorithms: frozenset[str] = frozenset({"rtn"})
    offline: bool = False

    # -- config time -------------------------------------------------------
    def check(self, ctx: QuantContext) -> None:
        if ctx.scale not in self.scales:
            raise UnsupportedError(
                f"{self.name}: scale={ctx.scale!r} unavailable (supported: {sorted(self.scales)})"
            )
        if ctx.algorithm not in self.algorithms:
            raise UnsupportedError(
                f"{self.name}: algorithm={ctx.algorithm!r} unavailable "
                f"(supported: {sorted(self.algorithms)})"
            )

    # -- runtime -----------------------------------------------------------
    def make_scale(self, w: torch.Tensor, ctx: QuantContext) -> torch.Tensor:
        raise NotImplementedError

    def quantize(
        self,
        w: torch.Tensor,
        ctx: QuantContext,
        *,
        scale: torch.Tensor | None = None,
        prepared: bool = False,
    ) -> QuantizedTensor:
        raise NotImplementedError

    def quantize_block(self, w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Fixed-scale quantize+dequantize of one [N] column (GPTQ inner loop)."""
        raise UnsupportedError(f"{self.name} cannot quantize with a fixed block scale")

    def rotation(self, k: int, ctx: QuantContext) -> torch.Tensor | None:
        """K x K orthogonal matrix applied to the input dim, or None."""
        return None

    # -- output ------------------------------------------------------------
    def comfy_conf(self, qt: QuantizedTensor) -> dict:
        return {"format": self.comfy_format}

    def state_dict(self, qt: QuantizedTensor, prefix: str = "") -> dict[str, torch.Tensor]:
        return qt.state_dict(prefix)

    # -- reading an already quantized checkpoint ---------------------------
    @classmethod
    def load(cls, prefix: str, get: Callable[[str], torch.Tensor], conf: dict) -> torch.Tensor:
        raise UnsupportedError(f"{cls.__name__} cannot read a quantized checkpoint")


_REGISTRY: dict[str, QuantType] = {}
_BY_FORMAT: dict[str, QuantType] = {}


def register(cls: type[QuantType]) -> type[QuantType]:
    inst = cls()
    if not inst.name:
        raise ValueError(f"{cls.__name__} must define name")
    if inst.name in _REGISTRY:
        raise ValueError(f"duplicate quant type {inst.name!r}")
    _REGISTRY[inst.name] = inst
    if inst.comfy_format:
        _BY_FORMAT.setdefault(inst.comfy_format, inst)
    return cls


def get(name: str) -> QuantType:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise UnsupportedError(f"unknown policy {name!r} (known: {sorted(_REGISTRY)})") from None


def by_format(fmt: str) -> QuantType:
    try:
        return _BY_FORMAT[fmt]
    except KeyError:
        raise UnsupportedError(f"unknown comfy_quant format {fmt!r}") from None


def names() -> list[str]:
    return sorted(_REGISTRY)
