"""MXFP8: 8-bit E4M3 codes with per-32 E8M0 (power-of-2) block scales."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from comfy_kitchen.float_utils import roundup, to_blocked
from comfy_kitchen.tensor import QuantizedTensor, TensorCoreMXFP8Layout

from .base import QuantType, UnsupportedError, load_orig_dtype, load_orig_shape, register

E8M0 = getattr(torch, "float8_e8m0fnu", None)
BLOCK = 32
MAXV = 448.0  # largest E4M3 value


def _exponents(amax: torch.Tensor) -> torch.Tensor:
    """E8M0 exponents covering amax (RCEIL), mirroring comfy_kitchen's kernel."""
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

    def quantize_all(self, w, grid):
        n, k = w.shape
        m = k // BLOCK
        if isinstance(grid, dict):
            s = grid["scale"].to(device=w.device, dtype=torch.float32).unsqueeze(-1)
            inv = grid["inv"].to(device=w.device, dtype=torch.float32).unsqueeze(-1)
        else:
            s = _scale_of(grid).to(device=w.device, dtype=torch.float32).unsqueeze(-1)
            inv = _inv_scale_of(grid).to(device=w.device, dtype=torch.float32).unsqueeze(-1)
        x = w.float().reshape(n, m, BLOCK)
        q = (x * inv).clamp_(-MAXV, MAXV).to(torch.float8_e4m3fn).float() * s
        return q.reshape(n, k)

    def _pack(self, w: torch.Tensor, exp: torch.Tensor, orig_dtype=None) -> QuantizedTensor:
        """Pack FP32/BF16/FP16 weights directly onto E8M0 block exponents without dtype round-trip."""
        n, k = w.shape
        n_pad, k_pad = roundup(n, BLOCK), roundup(k, BLOCK)
        if (n_pad, k_pad) != (n, k):
            wp = F.pad(w.float(), (0, k_pad - k, 0, n_pad - n))
        else:
            wp = w.float()
        exp_u8 = exp.to(device=w.device, dtype=torch.uint8)
        nb = k_pad // BLOCK
        if exp_u8.shape != (n_pad, nb):
            exp_pad = torch.zeros((n_pad, nb), device=w.device, dtype=torch.uint8)
            exp_pad[: exp_u8.shape[0], : exp_u8.shape[1]] = exp_u8
        else:
            exp_pad = exp_u8
        inv = _inv_scale_of(exp_pad)
        scaled = (wp.reshape(n_pad, nb, BLOCK) * inv.unsqueeze(-1)).clamp_(-MAXV, MAXV)
        qdata = scaled.reshape(n_pad, k_pad).to(torch.float8_e4m3fn).contiguous()
        block_scale = to_blocked(exp_pad, flatten=False)
        if E8M0 is not None:
            block_scale = block_scale.view(E8M0)
        params = TensorCoreMXFP8Layout.Params(
            scale=block_scale,
            orig_dtype=w.dtype if orig_dtype is None else orig_dtype,
            orig_shape=(n, k),
        )
        return QuantizedTensor(qdata, "TensorCoreMXFP8Layout", params)

    def quantize(self, w, ctx, *, scale=None, prepared=False, orig_dtype=None):
        odt = w.dtype if orig_dtype is None else orig_dtype
        if prepared:
            if isinstance(scale, dict) and "exp" in scale:
                return self._pack(w, scale["exp"], orig_dtype=odt)
            if torch.is_tensor(scale):
                return self._pack(w, scale, orig_dtype=odt)
            raise UnsupportedError("mxfp8: prepared=True expects the grid from freeze()")
        # Pack directly on FP32 weights so we never lose precision through an
        # intermediate BF16/FP16 cast (and avoid FP16 exponent underflow).
        if w.dtype == torch.float32:
            k_pad = roundup(w.shape[1], BLOCK)
            wp = F.pad(w, (0, k_pad - w.shape[1])) if k_pad != w.shape[1] else w
            amax = wp.reshape(w.shape[0], k_pad // BLOCK, BLOCK).abs().amax(-1)
            return self._pack(w, _exponents(amax), orig_dtype=odt)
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

    def comfy_conf(self, qt):
        qdata = getattr(qt, "_qdata", None)
        padded = (int(qdata.shape[0]), int(qdata.shape[1])) if (qdata is not None and qdata.ndim == 2) else None
        return self._attach_ditquant_meta({"format": self.comfy_format}, qt, padded_shape=padded)

    @classmethod
    def load(cls, prefix, get, conf):
        q = get(prefix)
        block_scale = get(f"{prefix}_scale")
        if E8M0 is not None and block_scale.dtype != E8M0:
            block_scale = block_scale.view(E8M0)
        padded = (int(q.shape[0]), int(q.shape[1]))
        orig_shape = load_orig_shape(conf, padded)
        orig_dtype = load_orig_dtype(conf)
        params = TensorCoreMXFP8Layout.Params(
            scale=block_scale, orig_dtype=orig_dtype, orig_shape=orig_shape
        )
        out = QuantizedTensor(q, "TensorCoreMXFP8Layout", params).dequantize()
        if tuple(out.shape) != orig_shape:
            out = out[: orig_shape[0], : orig_shape[1]].contiguous()
        return out
