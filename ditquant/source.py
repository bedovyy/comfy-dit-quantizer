"""Streaming checkpoint reader; also undoes quantization for --requantize."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

from .quant_type import by_format

SIDECARS = (
    ".weight_scale",
    ".weight_scale_2",
    ".weight_s_rel",
    ".weight_s_channel",
    ".weight_codebook",
    ".weight_correction",
    ".weight_zeros",
    ".comfy_quant",
)


class Source:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._f = safe_open(str(path), framework="pt", device="cpu")
        self.meta = self._f.metadata() or {}
        self.keys = list(self._f.keys())
        self.conf = self._collect_conf()

    def _collect_conf(self) -> dict:
        out: dict = {}
        raw = self.meta.get("_quantization_metadata")
        if raw:
            out.update(json.loads(raw).get("layers", {}))
        for key in self.keys:
            if key.endswith(".comfy_quant"):
                layer = key[: -len(".comfy_quant")]
                out[layer] = json.loads(bytes(self._f.get_tensor(key).tolist()))
        return out

    def get(self, key: str) -> torch.Tensor:
        return self._f.get_tensor(key)

    def shape(self, key: str) -> tuple[int, ...]:
        return tuple(self._f.get_slice(key).get_shape())

    def weights(self):
        for key in self.keys:
            if key.endswith(SIDECARS):
                continue
            yield key

    def dequantize(self, layer: str) -> torch.Tensor:
        conf = self.conf[layer]
        return by_format(conf.get("format")).load(f"{layer}.weight", self.get, conf)

    def close(self) -> None:
        self._f.__exit__(None, None, None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
