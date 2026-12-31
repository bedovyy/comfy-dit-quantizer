"""QuantType contract: one file per comfy_kitchen storage format."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import torch
from comfy_kitchen.tensor import QuantizedTensor

SCALES = ("amax", "mse", "percentile", "none")

_DTYPE_TO_NAME: dict[torch.dtype, str] = {
    torch.float32: "fp32",
    torch.float16: "fp16",
    torch.bfloat16: "bf16",
}
_NAME_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_NAME.items()}


def load_orig_dtype(conf: dict | None) -> torch.dtype:
    """Recover original weight dtype from `comfy_quant['ditquant']['orig_dtype']`, defaulting to bf16."""
    dq = conf.get("ditquant") if isinstance(conf, dict) else None
    if isinstance(dq, dict):
        dt = _NAME_TO_DTYPE.get(str(dq.get("orig_dtype") or "").lower())
        if dt is not None:
            return dt
    return torch.bfloat16


def load_orig_shape(conf: dict | None, fallback: tuple[int, int]) -> tuple[int, int]:
    """Recover unpadded `(N, K)` shape from `comfy_quant['ditquant']['orig_shape']` when valid."""
    dq = conf.get("ditquant") if isinstance(conf, dict) else None
    if isinstance(dq, dict):
        raw = dq.get("orig_shape")
        if (
            isinstance(raw, (list, tuple))
            and len(raw) == 2
            and all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in raw)
            and raw[0] <= fallback[0]
            and raw[1] <= fallback[1]
        ):
            return (int(raw[0]), int(raw[1]))
    return fallback

#: Algorithm name -> the capability a format must have. Everything that drives
#: `quantize_block` shares the "gptq" family, so a format declares the family
#: once instead of listing every algorithm that happens to use the same hook.
ALGORITHM_FAMILY = {"rtn": "rtn", "gptq": "gptq", "ldlq": "gptq", "gptaq": "gptq"}


def algorithm_family(name: str) -> str:
    return ALGORITHM_FAMILY.get(name, name)


class UnsupportedError(ValueError):
    """The requested format / scale / algorithm combination cannot be honored."""


def normalize_input_scale(value: Any, where: str = "options.input_scale") -> float | None:
    """Resolve `rules[].options.input_scale` to a positive amax multiplier or None.

    Accepts:
      - `false` / `null` -> `None` (dynamic per-step activation amax at inference)
      - `true` / `"max"` -> `1.0` (exact calibrated max activation amax)
      - positive float/int (e.g. `1.25`) -> headroom multiplier on calibrated max amax
    """
    if value is None or value is False:
        return None
    if value is True or value == "max":
        return 1.0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        f = float(value)
        if math.isfinite(f) and f > 0.0:
            return f
    raise UnsupportedError(
        f"{where}: expected false, true, 'max', or a positive number (e.g. 1.25), got {value!r}"
    )


def validate_positive_int(value: Any, where: str = "option") -> int:
    """Validate that *value* is a positive integer (rejects bool, 0, negative)."""
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise UnsupportedError(f"{where}: expected a positive integer, got {value!r}")
    return value


validate_positive_int.schema_type = "int"  # type: ignore[attr-defined]


def validate_convrot_groupsize(value: Any, where: str = "options.convrot_groupsize") -> int:
    """Validate that *value* is a power of 4 >= 4 (4, 16, 64, 256, ...)."""
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 4
        or (value & (value - 1)) != 0
        or (value.bit_length() % 2) != 1
    ):
        raise UnsupportedError(
            f"{where}: expected a power of 4 >= 4 (e.g. 4, 16, 64, 256), got {value!r}"
        )
    return value


validate_convrot_groupsize.schema_type = "int"  # type: ignore[attr-defined]


CONVROT_LINEAR_DTYPES = ("int4", "int8")


def validate_linear_dtype(value: Any, where: str = "options.linear_dtype") -> str:
    """Validate `convrot_w4a4` runtime GEMM activation dtype: `'int4'` (W4A4) or `'int8'` (W4A8)."""
    if not isinstance(value, str) or value not in CONVROT_LINEAR_DTYPES:
        raise UnsupportedError(
            f"{where}: expected one of {list(CONVROT_LINEAR_DTYPES)}, got {value!r}"
        )
    return value


validate_linear_dtype.schema_type = "enum"  # type: ignore[attr-defined]
validate_linear_dtype.schema_choices = list(CONVROT_LINEAR_DTYPES)  # type: ignore[attr-defined]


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
    supports_input_scale: bool = False
    supports_awq: bool = False
    #: Policy option names (`rules[].options`) and the type or validator each accepts.
    #: An option outside this table is a config error, not a silent default.
    option_types: dict[str, Any] = {}
    #: Default values for user-configurable policy options (used to derive UI/catalog schemas).
    option_defaults: dict[str, Any] = {}
    #: Option keys accepted by the parser for validation/error messages but fixed (not UI-editable).
    option_hidden: frozenset[str] = frozenset()

    @classmethod
    def option_schema(cls) -> list[dict[str, Any]]:
        """Machine-readable schema for this format's user-configurable rule options."""
        out: list[dict[str, Any]] = []
        for key, kind in cls.option_types.items():
            if key in cls.option_hidden:
                continue
            if kind is bool:
                type_name = "bool"
            elif kind is int:
                type_name = "int"
            elif kind is float:
                type_name = "float"
            elif kind is normalize_input_scale:
                type_name = "input_scale"
            elif getattr(kind, "schema_type", None):
                type_name = str(kind.schema_type)
            else:
                type_name = "str"
            entry: dict[str, Any] = {
                "key": key,
                "type": type_name,
                "default": cls.option_defaults.get(key),
            }
            choices = getattr(kind, "schema_choices", None)
            if choices:
                entry["choices"] = list(choices)
            out.append(entry)
        return out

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
            if isinstance(kind, type):
                ok = isinstance(value, bool) if kind is bool else (
                    isinstance(value, kind) and not isinstance(value, bool)
                )
                if not ok:
                    raise UnsupportedError(
                        f"{self.name}: option {key!r} expects {kind.__name__}, got {value!r}"
                    )
            elif callable(kind):
                kind(value, f"{self.name}: option {key!r}")

    def input_scale_multiplier(self, ctx: QuantContext) -> float | None:
        """Resolved activation amax headroom multiplier from `rules[].options.input_scale`, or None."""
        if not self.supports_input_scale:
            return None
        return normalize_input_scale(
            ctx.opt("input_scale", False), f"{self.name}: option 'input_scale'"
        )

    def uses_awq(self, ctx: QuantContext) -> bool:
        """Whether this rule requests AWQ-Lite (`pre_quant_scale`) smoothing."""
        return bool(self.supports_awq and ctx.opt("awq", False))

    def actorder_group_size(self, ctx: QuantContext) -> int | None:
        """Scale-group width preserved under `actorder: group`, or None to fall back to global order.

        Only formats with on-the-fly `fit_group` override this (NVFP4 with
        `scale_sweep`, W3A8-W6A8). Formats without `fit_group` (including MXFP8)
        return None so `actorder: "group"` retains unconstrained global ordering.
        """
        return None

    def supports_shape(self, n: int, k: int, ctx: QuantContext) -> bool:
        """Whether this format's kernel can take an (n, k) weight at all.

        The physical half of the selection rules: driven by the single torch-free
        table `ditquant.catalog.FORMAT_SHAPE_RULES` so core PTQ, WebUI Hessian
        checks, and the frontend Layer Tree always agree.
        """
        from ..catalog import supports_policy_shape

        return supports_policy_shape(self.name, (n, k), ctx.options)

    # -- runtime -----------------------------------------------------------
    def make_input_scale(self, amax: float, ctx: QuantContext) -> torch.Tensor | None:
        """Convert calibrated activation `amax` to a static `input_scale` tensor, or None."""
        return None

    def make_scale(
        self, w: torch.Tensor, ctx: QuantContext, H: torch.Tensor | None = None
    ) -> torch.Tensor:
        raise NotImplementedError

    def quantize(
        self,
        w: torch.Tensor,
        ctx: QuantContext,
        *,
        scale: torch.Tensor | None = None,
        prepared: bool = False,
        orig_dtype: torch.dtype | None = None,
    ) -> QuantizedTensor:
        raise NotImplementedError

    def quantize_block(self, w: torch.Tensor, grid: Any, col: int | None = None) -> torch.Tensor:
        """Quantize+dequantize one [N] column onto a fixed grid (GPTQ inner loop)."""
        raise UnsupportedError(f"{self.name} cannot quantize with a fixed block scale")

    def quantize_all(self, w: torch.Tensor, grid: Any) -> torch.Tensor:
        """Quantize+dequantize all columns of `[N, K]` tensor `w` onto a fixed grid (zero-feedback fast path)."""
        return torch.stack([self.quantize_block(w[:, j], grid, j) for j in range(w.shape[1])], dim=1)

    def on_the_fly_group_size(self, grid: Any) -> int | None:
        """Group width when this format refits per-group scales on-the-fly during PTQ, or None."""
        return None

    def fit_group(
        self,
        w_group: torch.Tensor,
        grid: Any,
        g: int,
        col_weight: torch.Tensor | None = None,
    ) -> None:
        """Refit group `g`'s scale in `grid` from shifted `[N, group_size]` weights and optional `D_jj` weights."""
        return None

    def freeze_needs_hessian(self, ctx: QuantContext) -> bool:
        """True when `freeze(..., H=H)` can use the layer Hessian to select better scales."""
        return ctx.scale == "mse"

    def freeze(
        self,
        w: torch.Tensor,
        ctx: QuantContext,
        *,
        rotated: bool = False,
        H: torch.Tensor | None = None,
    ) -> Any:
        """Decide the quantization grid up front so GPTQ can stay on it.

        When `rotated=False` (default), rotates `w` into the format's quantized
        basis first so callers handing in an original weight get the right grid.
        The pipeline can rotate once and pass `rotated=True` to avoid repeating
        the rotation.
        """
        if not rotated:
            w = self.rotate_weight(w, ctx)
        if H is not None and ctx.scale == "mse":
            return self.make_scale(w, ctx, H=H)
        return self.make_scale(w, ctx)

    #: True when `freeze()` delegates to an external quantizer that rotates
    #: internally and therefore requires the unrotated weight (e.g. w4a8).
    freeze_needs_unrotated: bool = False

    def rotation_block_size(self, ctx: QuantContext) -> int | None:
        """Block size of a block-diagonal ConvRot rotation, or None."""
        return None

    def rotation(self, k: int, ctx: QuantContext) -> torch.Tensor | None:
        """K x K orthogonal matrix applied to the input dim, or None."""
        return None

    def rotate_weight(self, w: torch.Tensor, ctx: QuantContext) -> torch.Tensor:
        """Apply this format's input rotation to weight `w` in FP32, or return `w`."""
        gs = self.rotation_block_size(ctx)
        if gs is not None:
            k = w.shape[1]
            if k % gs:
                raise UnsupportedError(f"{self.name}: in_features {k} must be divisible by {gs}")
            return rotate_weight(w, gs)
        a = self.rotation(w.shape[1], ctx)
        if a is None:
            return w
        return w.float() @ a.to(device=w.device, dtype=torch.float32)

    def rotate_matrix(self, m: torch.Tensor, ctx: QuantContext) -> torch.Tensor:
        """Conjugate a K x K matrix (`Aᵀ M A`) into the format's rotated basis."""
        gs = self.rotation_block_size(ctx)
        if gs is not None:
            k = m.shape[0]
            if k % gs:
                raise UnsupportedError(f"{self.name}: in_features {k} must be divisible by {gs}")
            if hasattr(m, "rotate_convrot"):
                return m.rotate_convrot(gs)
            return rotate_matrix(m, gs)
        a = self.rotation(m.shape[0], ctx)
        if a is None:
            return m.float()
        af = a.to(device=m.device, dtype=torch.float32)
        md = m.to_dense().float() if hasattr(m, "to_dense") else m.float()
        return af.T @ md @ af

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

    def refit_channel(self, w, wq, H, *, mode: str = "ls", dXXT: torch.Tensor | None = None):
        """Absorb a per-output-row gain into the stored channel scale.

        `wq` is the quantized weight in the algorithm's space and `H` the
        matching Gram. `mode` selects the post-PTQ gain rule:
        - `"ls"`: least-squares `<q, w>_H / <q, q>_H` (minimizes layer MSE)
        - `"energy"`: Hessian energy matching `sqrt(<w, w>_H / <q, q>_H)`
          (preserves layer output variance without least-squares shrinkage)
        - `"unit_gain"`: `<w, w>_H / <q, w>_H` (preserves signal projection on `w`)
        Returns `(wq, mul)` where `mul` must also be applied to the stored
        per-channel scale, or None when the format has no such scale.
        """
        return None

    # -- output ------------------------------------------------------------
    def _attach_ditquant_meta(
        self,
        conf: dict[str, Any],
        qt: QuantizedTensor,
        *,
        padded_shape: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Attach optional `ditquant` metadata for non-default `orig_dtype` or padded `orig_shape`.

        Omitted entirely for standard aligned BF16 layers so `comfy_quant` stays
        minimal and 100% identical to stock ComfyUI checkpoints.
        """
        p = getattr(qt, "_params", None)
        dq: dict[str, Any] = {}
        odt = getattr(p, "orig_dtype", None)
        if odt in (torch.float32, torch.float16):
            dq["orig_dtype"] = _DTYPE_TO_NAME[odt]
        osh = getattr(p, "orig_shape", None)
        if (
            padded_shape is not None
            and isinstance(osh, (list, tuple))
            and len(osh) == 2
            and tuple(int(d) for d in osh) != tuple(padded_shape)
        ):
            dq["orig_shape"] = [int(osh[0]), int(osh[1])]
        if dq:
            existing = conf.get("ditquant")
            conf["ditquant"] = {**existing, **dq} if isinstance(existing, dict) else dq
        return conf

    def comfy_conf(self, qt: QuantizedTensor) -> dict:
        return self._attach_ditquant_meta({"format": self.comfy_format}, qt)

    def state_dict(self, qt: QuantizedTensor, prefix: str = "") -> dict[str, torch.Tensor]:
        return qt.state_dict(prefix)

    # -- reading an already quantized checkpoint ---------------------------
    @classmethod
    def load(cls, prefix: str, get: Callable[[str], torch.Tensor], conf: dict) -> torch.Tensor:
        raise UnsupportedError(f"{cls.__name__} cannot read a quantized checkpoint")


_REGISTRY: dict[str, QuantType] = {}
_BY_FORMAT: dict[str, QuantType] = {}


@lru_cache(maxsize=16)
def _convrot_block_cpu(group_size: int) -> torch.Tensor:
    from comfy_kitchen.registry import registry

    eye = torch.eye(group_size, dtype=torch.float32)
    fn = registry.get_implementation(
        "rotate_int8_convrot_weight",
        backend="eager",
        kwargs={"weight": eye, "group_size": group_size},
    )
    return fn(eye, group_size).contiguous()


@lru_cache(maxsize=32)
def _convrot_block_cached(group_size: int, device_str: str, dtype: torch.dtype) -> torch.Tensor:
    return _convrot_block_cpu(group_size).to(device=device_str, dtype=dtype).contiguous()


def convrot_block(
    group_size: int = 256,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """The single `group_size x group_size` ConvRot block (256 KB at g=256).

    ConvRot is block-diagonal (`I_G ⊗ B`), so applying `B` across reshaped
    groups is mathematically identical to multiplying by the dense `K x K`
    matrix while reducing work from O(K³) to O(K² g) and memory from O(K²)
    to O(g²).
    """
    dev = "cpu" if device is None else str(torch.device(device))
    return _convrot_block_cached(group_size, dev, dtype)


def rotate_weight(w: torch.Tensor, group_size: int = 256) -> torch.Tensor:
    """Apply block-diagonal ConvRot to `[N, K]` weight `w` in FP32 without a dense K x K matrix.

    Rotating BF16 weights in BF16 injects 7-bit-mantissa rounding noise on the
    same order as INT8 quantization before PTQ even starts; computing the
    rotation in FP32 preserves the exact rotated target for scale fitting and
    column-wise error feedback.
    """
    n, k = w.shape
    blk = convrot_block(group_size, device=w.device, dtype=torch.float32)
    return (w.float().reshape(n, k // group_size, group_size) @ blk).reshape(n, k)


def rotate_matrix(m: torch.Tensor, group_size: int = 256) -> torch.Tensor:
    """Compute `Aᵀ M A` for block-diagonal ConvRot `A = I_G ⊗ B` in O(K² g) with IEEE FP32."""
    from ..ptq.algo.base import no_tf32

    k = m.shape[0]
    g = group_size
    groups = k // g
    blk = convrot_block(g, device=m.device, dtype=torch.float32)
    with no_tf32(m.device):
        tmp = (m.float().reshape(k, groups, g) @ blk).reshape(groups, g, k)
        return (blk.T @ tmp).reshape(k, k)


@lru_cache(maxsize=64)
def _convrot(k: int, group_size: int) -> torch.Tensor:
    blk = _convrot_block_cpu(group_size)
    if k == group_size:
        return blk
    if k % group_size:
        raise UnsupportedError(f"in_features {k} must be divisible by {group_size}")
    return torch.block_diag(*([blk] * (k // group_size)))


def convrot_matrix(k: int, group_size: int = 256) -> torch.Tensor:
    """The dense K x K ConvRot matrix, kept for callers/tests that inspect it directly.

    Prefer `rotate_weight` / `rotate_matrix` for runtime math: they apply the
    exact same block-diagonal transform in O(K² g) without allocating a K x K
    matrix.
    """
    return _convrot(k, group_size)


def compute_channel_refit(
    w: torch.Tensor,
    wq: torch.Tensor,
    H: torch.Tensor,
    *,
    mode: str = "ls",
    clamp_lo: float = 0.5,
    clamp_hi: float = 2.0,
    dXXT: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compute per-output-row post-PTQ rescaling under Gram matrix `H`.

    Supports `"ls"` (`<q,w>_H / <q,q>_H`, or asymmetric
    `(<q,w>_H + <q, w @ dXXT>) / <q,q>_H` when `dXXT = (X - X~)^T X~` is
    provided for GPTAQ), `"energy"` (`sqrt(<w,w>_H / <q,q>_H)`), and
    `"unit_gain"` (`<w,w>_H / <q,w>_H`). Rows with zero/non-positive
    denominators stay at multiplier 1.0.
    """
    if not isinstance(wq, torch.Tensor) or wq.shape != w.shape or H is None:
        return None
    wf = w.float()
    qf = wq.float()
    Hf = H.to(device=wf.device, dtype=torch.float32)
    is_bd = hasattr(Hf, "matmul_right")
    qH = Hf.matmul_right(qf) if is_bd else (Hf @ qf.T).T
    qq = (qf * qH).sum(1)
    if mode == "ls":
        qw = (wf * qH).sum(1)
        if dXXT is not None:
            Df = dXXT.to(device=wf.device, dtype=torch.float32)
            qw = qw + (qf * (wf @ Df)).sum(1)
        valid = torch.isfinite(qq) & torch.isfinite(qw) & (qq > 0) & (qw > 0)
        mul = torch.where(valid, qw / qq.clamp_min(1e-30), torch.ones_like(qq))
    elif mode == "energy":
        wH = Hf.matmul_right(wf) if is_bd else (Hf @ wf.T).T
        ww = (wf * wH).sum(1)
        valid = torch.isfinite(qq) & torch.isfinite(ww) & (qq > 0) & (ww > 0)
        mul = torch.where(valid, (ww.clamp_min(0.0) / qq.clamp_min(1e-30)).sqrt(), torch.ones_like(qq))
    elif mode == "unit_gain":
        wH = Hf.matmul_right(wf) if is_bd else (Hf @ wf.T).T
        ww = (wf * wH).sum(1)
        qw = (wf * qH).sum(1)
        valid = torch.isfinite(qw) & torch.isfinite(ww) & (qw > 0) & (ww > 0)
        mul = torch.where(valid, ww / qw.clamp_min(1e-30), torch.ones_like(qw))
    else:
        raise ValueError(f"unknown refit_channel mode {mode!r} (expected 'ls', 'energy', or 'unit_gain')")
    mul = mul.clamp(clamp_lo, clamp_hi)
    mul = torch.where(torch.isfinite(mul), mul, torch.ones_like(mul))
    return wq * mul.unsqueeze(1).to(wq.dtype), mul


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
