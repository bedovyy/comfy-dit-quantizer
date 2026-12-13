"""Checkpoint writer: per-layer comfy_quant markers or legacy metadata."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from comfy_kitchen.tensor import QuantizedTensor
from safetensors.torch import save_file

from .quant_type import QuantType


def encode_conf(conf: dict) -> torch.Tensor:
    raw = json.dumps(conf, separators=(",", ":")).encode()
    return torch.tensor(list(raw), dtype=torch.uint8)


def _clean(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to("cpu").contiguous()


class Writer:
    def __init__(self, container: str = "comfy_quant", rename: dict | None = None):
        self.container = container
        self.rename = dict(rename or {})
        self.tensors: dict[str, torch.Tensor] = {}
        self.layers: dict[str, dict] = {}

    def _renamed(self, key: str) -> str:
        for old, new in self.rename.items():
            if key.startswith(old):
                return new + key[len(old) :]
        return key

    def add_plain(self, key: str, tensor: torch.Tensor) -> None:
        self.tensors[self._renamed(key)] = _clean(tensor)

    def add_quantized(self, layer: str, qt: QuantizedTensor, qtype: QuantType) -> None:
        for key, tensor in qtype.state_dict(qt, f"{layer}.weight").items():
            self.tensors[self._renamed(key)] = _clean(tensor)
        conf = qtype.comfy_conf(qt)
        if self.container == "metadata":
            self.layers[self._renamed(layer)] = conf
        else:
            self.tensors[f"{self._renamed(layer)}.comfy_quant"] = encode_conf(conf)

    def save(self, path: str | Path, metadata: dict | None = None) -> None:
        meta = dict(metadata or {})
        if self.container == "metadata" and self.layers:
            meta["_quantization_metadata"] = json.dumps(
                {"format_version": "1.0", "layers": self.layers}, separators=(",", ":")
            )
        save_file(self.tensors, str(path), metadata=meta)

    def verify(self) -> list[str]:
        """Structural check of the output before it is written."""
        problems = []
        for layer, conf in self.layers.items():
            if not any(k.startswith(f"{layer}.weight") for k in self.tensors):
                problems.append(f"{layer}: metadata entry without weights")
        for key in self.tensors:
            if key.endswith(".comfy_quant"):
                layer = key[: -len(".comfy_quant")]
                if f"{layer}.weight" not in self.tensors:
                    problems.append(f"{layer}: comfy_quant without weight")
        return problems
