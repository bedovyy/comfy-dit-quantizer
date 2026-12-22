"""MXFP8: 8-bit codes with E8M0 per-32 block scales chosen by the kernel."""
from __future__ import annotations

import torch
from comfy_kitchen.tensor import QuantizedTensor, TensorCoreMXFP8Layout

from .base import QuantType, UnsupportedError, register

E8M0 = getattr(torch, "float8_e8m0fnu", None)
BLOCK = 32
MAXV = 448.0  # largest E4M3 value


def _exponents(amax: torch.Tensor) -> torch.Tensor:
    """E8M0 exponents covering amax, mirroring comfy_kitchen's eager kernel."""
    needed = (amax.float() / MAXV).clamp(min=2.0**-127)
    exp = torch.ceil(torch.log2(needed)).to(torch.int32) + 127
    exp = exp.clamp(0, 254)
    return torch.where(amax == 0, torch.zeros_like(exp), exp).to(torch.uint8)


def _scale_of(exp: torch.Tensor) -> torch.Tensor:
    return torch.pow(2.0, (exp.to(torch.int32) - 127).float())


def _inv_scale_of(exp: torch.Tensor) -> torch.Tensor:
    # Exact in IEEE-754 float32 for every exponent in 0..254 (2^127 is finite).
    return torch.pow(2.0, (127 - exp.to(torch.int32)).float())


@register
class MXFP8(QuantType):
    name = "mxfp8"
    comfy_format = "mxfp8"
    # The kernel derives the block scale; "amax" is what it does internally.
    scales = frozenset({"amax", "none"})
    algorithms = frozenset({"rtn", "gptq"})
    # One E8M0 scale per 32 columns; the feedback must stay inside a block or a
    # pushed column meets a scale that never saw it.
    algo_block = BLOCK

    def freeze(self, w, ctx, *, rotated: bool = False, H: torch.Tensor | None = None):
        """Block scales from the untouched weight, precomputing float scale and reciprocal."""
        k = w.shape[1]
        if k % BLOCK:
            raise UnsupportedError(f"mxfp8: in_features {k} not divisible by {BLOCK}")
        amax = w.reshape(w.shape[0], k // BLOCK, BLOCK).abs().amax(-1)
        exp = _exponents(amax)
        return {"exp": exp, "scale": _scale_of(exp), "inv": _inv_scale_of(exp)}

    def supports_shape(self, n, k, ctx):
        return k % BLOCK == 0

    def grid_step(self, grid):
        # The grid carries precomputed float scales (or raw uint8 exponents).
        if isinstance(grid, dict) and "scale" in grid:
            return float(grid["scale"].abs().mean())
        if not torch.is_tensor(grid):
            return None
        return float(_scale_of(grid).abs().mean())

    def quantize_block(self, w, grid, col=None):
        if col is None:
            raise UnsupportedError("mxfp8: GPTQ needs the column index for its block")
        b = col // BLOCK
        if isinstance(grid, dict):
            s = grid["scale"][:, b]
            inv = grid["inv"][:, b]
            return (w.float() * inv).clamp_(-MAXV, MAXV).to(torch.float8_e4m3fn).float() * s
        s = _scale_of(grid[:, b])
        return (w.float() / s).clamp_(-MAXV, MAXV).to(torch.float8_e4m3fn).float() * s

    def quantize(self, w, ctx, *, scale=None, prepared=False, orig_dtype=None):
        # Re-quantizing the GPTQ result with ck is exact: its values already sit on
        # the frozen block grid, so the kernel lands on the same scales and codes.
        # comfy_kitchen's CUDA MXFP8 kernel only accepts fp16/bf16; bf16's 7-bit
        # mantissa exceeds E4M3's 3-bit mantissa without overflowing fp32 range.
        if w.dtype == torch.float32:
            w = w.to(orig_dtype if orig_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16)
        q, params = TensorCoreMXFP8Layout.quantize(w)
        if orig_dtype is not None and params.orig_dtype != orig_dtype:
            from dataclasses import replace

            params = replace(params, orig_dtype=orig_dtype)
        return QuantizedTensor(q, "TensorCoreMXFP8Layout", params)

    def state_dict(self, qt, prefix=""):
        sd = qt.state_dict(prefix)
        key = f"{prefix}_scale"
        if E8M0 is not None and sd[key].dtype == E8M0:
            sd[key] = sd[key].view(torch.uint8)
        return sd

    @classmethod
    def load(cls, prefix, get, conf):
        q = get(prefix)
        block_scale = get(f"{prefix}_scale")
        if E8M0 is not None and block_scale.dtype != E8M0:
            block_scale = block_scale.view(E8M0)
        params = TensorCoreMXFP8Layout.Params(
            scale=block_scale, orig_dtype=torch.bfloat16, orig_shape=tuple(q.shape)
        )
        return QuantizedTensor(q, "TensorCoreMXFP8Layout", params).dequantize()
