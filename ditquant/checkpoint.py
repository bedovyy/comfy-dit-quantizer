"""Checkpoint writer: per-layer comfy_quant markers or legacy metadata.

Supports two modes:
- Streaming (`stream_path` provided): writes each tensor straight to disk via
  `StreamingSafetensorsWriter` and drops it immediately, keeping output-model
  Host RAM near zero on 32 GB RAM machines.
- In-memory (`stream_path=None`): keeps tensors in `self.tensors` and saves via
  `safetensors.torch.save_file` (default for unit tests and small callers).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from comfy_kitchen.tensor import QuantizedTensor
from safetensors.torch import save_file

from .quant_type import QuantType
from .streaming import StreamingSafetensorsWriter


def encode_conf(conf: dict) -> torch.Tensor:
    raw = json.dumps(conf, separators=(",", ":")).encode()
    return torch.tensor(list(raw), dtype=torch.uint8)


def _clean(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to("cpu").contiguous()


class Writer:
    def __init__(
        self,
        container: str = "comfy_quant",
        rename: dict | None = None,
        *,
        stream_path: str | Path | None = None,
        expected_tensors: int = 256,
        extra_header_bytes: int = 0,
        async_write: bool = True,
    ):
        self.container = container
        self.rename = dict(rename or {})
        self.tensors: dict[str, torch.Tensor] = {}
        self.layers: dict[str, dict] = {}
        self._keys: set[str] = set()
        self._stream: StreamingSafetensorsWriter | None = (
            StreamingSafetensorsWriter(
                stream_path,
                expected_tensors=expected_tensors,
                extra_header_bytes=extra_header_bytes,
                async_write=async_write,
            )
            if stream_path is not None
            else None
        )

    @property
    def tensor_count(self) -> int:
        return len(self._keys) if self._stream is not None else len(self.tensors)

    def _renamed(self, key: str) -> str:
        for old, new in self.rename.items():
            if key.startswith(old):
                return new + key[len(old) :]
        return key

    def _put(self, key: str, tensor: torch.Tensor) -> None:
        rkey = self._renamed(key)
        if self._stream is not None:
            self._stream.write_tensor(rkey, tensor)
            self._keys.add(rkey)
        else:
            self.tensors[rkey] = _clean(tensor)

    def add_plain(self, key: str, tensor: torch.Tensor) -> None:
        self._put(key, tensor)

    def add_quantized(
        self,
        layer: str,
        qt: QuantizedTensor,
        qtype: QuantType,
        *,
        extra_tensors: dict[str, torch.Tensor] | None = None,
        conf_extra: dict | None = None,
    ) -> None:
        for key, tensor in qtype.state_dict(qt, f"{layer}.weight").items():
            self._put(key, tensor)
        if extra_tensors:
            for suffix, tensor in extra_tensors.items():
                self._put(f"{layer}.{suffix}", tensor)
        conf = dict(qtype.comfy_conf(qt))
        if conf_extra:
            for ck, cv in conf_extra.items():
                if ck == "ditquant" and isinstance(cv, dict) and isinstance(conf.get("ditquant"), dict):
                    conf["ditquant"] = {**conf["ditquant"], **cv}
                else:
                    conf[ck] = cv
        if self.container == "metadata":
            self.layers[self._renamed(layer)] = conf
        else:
            self._put(f"{layer}.comfy_quant", encode_conf(conf))

    def save(self, path: str | Path, metadata: dict | None = None) -> None:
        meta = dict(metadata or {})
        if self.container == "metadata" and self.layers:
            meta["_quantization_metadata"] = json.dumps(
                {"format_version": "1.0", "layers": self.layers}, separators=(",", ":")
            )
        if self._stream is not None:
            self._stream.finalize(path, metadata=meta)
        else:
            save_file(self.tensors, str(path), metadata=meta)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.abort()

    def __enter__(self) -> Writer:
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    def verify(self) -> list[str]:
        """Structural check of the output before it is written."""
        keys = self._keys if self._stream is not None else self.tensors
        problems = []
        for layer in self.layers:
            if not any(k.startswith(f"{layer}.weight") for k in keys):
                problems.append(f"{layer}: metadata entry without weights")
        for key in keys:
            if key.endswith(".comfy_quant"):
                layer = key[: -len(".comfy_quant")]
                if f"{layer}.weight" not in keys:
                    problems.append(f"{layer}: comfy_quant without weight")
        return problems
