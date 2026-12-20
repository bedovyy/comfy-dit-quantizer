"""QuantType contract: one file per comfy_kitchen storage format."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import torch
from comfy_kitchen.tensor import QuantizedTensor

SCALES = ("amax", "mse", "percentile", "none")

#: Algorithm name -> the capability a format must have. Everything that drives
#: `quantize_block` shares the "gptq" family, so a format declares the family
#: once instead of listing every algorithm that happens to use the same hook.
ALGORITHM_FAMILY = {"rtn": "rtn", "gptq": "gptq", "ldlq": "gptq", "gptaq": "gptq"}


def algorithm_family(name: str) -> str:
    return ALGORITHM_FAMILY.get(name, name)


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
    #: Policy option names (`rules[].options`) and the type each accepts. An
    #: option outside this table is a config error, not a silent default.
    option_types: dict[str, type] = {}

    # -- config time -------------------------------------------------------
    def check(self, ctx: QuantContext) -> None:
        self.check_options(ctx)
        if ctx.scale not in self.scales:
            raise UnsupportedError(
                f"{self.name}: scale={ctx.scale!r} unavailable (supported: {sorted(self.scales)})"
            )
        if ctx.algorithm not in self.algorithms and algorithm_family(ctx.algorithm) not in self.algorithms:
            raise UnsupportedError(
                f"{self.name}: algorithm={ctx.algorithm!r} unavailable "
                f"(supported: {sorted(self.algorithms)})"
            )

    def check_options(self, ctx: QuantContext) -> None:
        unknown = sorted(set(ctx.options) - set(self.option_types))
        if unknown:
            raise UnsupportedError(
                f"{self.name}: unknown option(s) {unknown} (allowed: {sorted(self.option_types)})"
            )
        for key, value in ctx.options.items():
            kind = self.option_types[key]
            ok = isinstance(value, bool) if kind is bool else (
                isinstance(value, kind) and not isinstance(value, bool)
            )
            if not ok:
                raise UnsupportedError(
                    f"{self.name}: option {key!r} expects {kind.__name__}, got {value!r}"
                )

    def supports_shape(self, n: int, k: int, ctx: QuantContext) -> bool:
        """Whether this format's kernel can take an (n, k) weight at all.

        The physical half of the selection rules: a rotation needs k to be a
        whole number of blocks, and no configuration can make that untrue.
        Formats that pad instead of rejecting override nothing.
        """
        return True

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

    def quantize_block(self, w: torch.Tensor, grid: Any, col: int | None = None) -> torch.Tensor:
        """Quantize+dequantize one [N] column onto a fixed grid (GPTQ inner loop)."""
        raise UnsupportedError(f"{self.name} cannot quantize with a fixed block scale")

    def freeze(self, w: torch.Tensor, ctx: QuantContext) -> Any:
        """Decide the quantization grid up front so GPTQ can stay on it.

        Called on the original weight, before the pipeline rotates: the grid has
        to describe the space GPTQ works in, so the rotation happens here for
        formats whose quantizer does not rotate on its own.
        """
        a = self.rotation(w.shape[1], ctx)
        if a is not None:
            w = w @ a.to(device=w.device, dtype=w.dtype)
        return self.make_scale(w, ctx)

    def rotation(self, k: int, ctx: QuantContext) -> torch.Tensor | None:
        """K x K orthogonal matrix applied to the input dim, or None."""
        return None

    def grid_step(self, grid) -> float | None:
        """A representative quantization step, for callers that need a scale.

        Algorithms that bound a correction against the grid need to know how far
        one step moves a weight. Most formats hand back a scale tensor; the
        packed ones hand back a dict, so the format answers for itself.
        """
        if torch.is_tensor(grid):
            return float(grid.float().abs().mean())
        return None

    #: Column block the algorithms should use for block-local (`carry: false`)
    #: runs. None means "whatever the config says". A format whose scale is per
    #: group must not let a block-local loop cross a group boundary: the pushed
    #: column would be re-quantized against a scale fitted before the push,
    #: which is how a 4-bit codebook saturates. With `carry` on the loop is exact
    #: GPTQ and the block is only a tiling parameter, so the cap does not apply
    #: (`pipeline.algorithm_block`).
    algo_block: int | None = None

    def block_limit(self, ctx: QuantContext) -> int | None:
        """The block for this context; formats with a configurable group override."""
        return self.algo_block

    def refit_channel(self, w, wq, H):
        """Absorb a per-output-row gain into the stored channel scale.

        `wq` is the quantized weight in the algorithm's space and `H` the
        matching Gram. Returns `(wq, mul)` where `mul` must also be applied to
        the stored per-channel scale, or None when the format has no such scale.
        """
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


@lru_cache(maxsize=64)
def _convrot(k: int, group_size: int) -> torch.Tensor:
    from comfy_kitchen.registry import registry

    eye = torch.eye(k, dtype=torch.float32)
    fn = registry.get_implementation(
        "rotate_int8_convrot_weight",
        backend="eager",
        kwargs={"weight": eye, "group_size": group_size},
    )
    return fn(eye, group_size)


def convrot_matrix(k: int, group_size: int = 256) -> torch.Tensor:
    """The ConvRot matrix, obtained by rotating an identity.

    It is symmetric and its own inverse, which is why the same call both
    rotates a weight into the quantized basis and back out of it. Bounded
    cache: one matrix per (k, group_size), 64 entries at most.
    """
    return _convrot(k, group_size)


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
