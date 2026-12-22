"""Streaming checkpoint reader; also undoes quantization for --requantize.

Reads tensors directly via `ColdSafetensorsReader` (offset reads + `POSIX_FADV_DONTNEED`,
and `comfy_aimdo` direct Disk->GPU DMA when available) so scanning a 24 GB model
does not pin the checkpoint into mmap RSS or Linux page cache.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .quant_type import by_format
from .streaming import ColdSafetensorsReader

SIDECARS = (
    ".weight_scale",
    ".weight_scale_2",
    ".weight_s_rel",
    ".weight_s_channel",
    ".weight_codebook",
    ".weight_correction",
    ".weight_zeros",
    ".input_scale",
    ".pre_quant_scale",
    ".comfy_quant",
)


class Source:
    def __init__(self, path: str | Path, *, evict: bool = True, compute_sha: bool = False):
        self.path = Path(path)
        self._reader = ColdSafetensorsReader(self.path, evict=evict, compute_sha=compute_sha)
        self.meta = self._reader.meta
        self.keys = list(self._reader.keys)
        self.conf = self._collect_conf()

    def _collect_conf(self) -> dict:
        out: dict = {}
        raw = self.meta.get("_quantization_metadata")
        if raw:
            out.update(json.loads(raw).get("layers", {}))
        for key in self.keys:
            if key.endswith(".comfy_quant"):
                layer = key[: -len(".comfy_quant")]
                out[layer] = json.loads(bytes(self._reader.get_tensor(key, evict=False).tolist()))
        return out

    def get(self, key: str) -> torch.Tensor:
        return self._reader.get_tensor(key)

    def get_on_device(self, key: str, device: torch.device | str) -> torch.Tensor:
        return self._reader.get_tensor_on_device(key, device)

    def shape(self, key: str) -> tuple[int, ...]:
        return self._reader.shape(key)

    def dtype(self, key: str) -> torch.dtype:
        return self._reader.dtype(key)

    def weights(self):
        for key in self._reader.keys_in_file_order():
            if key.endswith(SIDECARS):
                continue
            yield key

    def dequantize(self, layer: str, *, device: torch.device | str | None = None) -> torch.Tensor:
        conf = self.conf[layer]
        getter = (lambda k: self.get_on_device(k, device)) if device is not None else self.get
        w = by_format(conf.get("format")).load(f"{layer}.weight", getter, conf)
        pqs_key = f"{layer}.pre_quant_scale"
        if pqs_key in self._reader.keys:
            pqs = getter(pqs_key).to(device=w.device, dtype=torch.float32)
            w = (w.float() * pqs.reshape(1, -1)).to(w.dtype)
        return w

    def close(self) -> None:
        self._reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
