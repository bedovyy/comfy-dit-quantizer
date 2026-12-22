"""Dependency stages inside a transformer block, for gptaq's per-stage delta.

gptaq quantizes a block one stage at a time so each layer's input delta is
measured against the input it will really see: the input it gets after the
block's earlier stages are already quantized.  A layer that only reads the
block's input can share the first stage; a layer that reads another layer's
output needs a later one.

Which layers share a stage is a property of the block's dataflow, and there
are two ways to learn it without writing code per architecture:

1. `ditquant/architectures/<family>.yaml` -- an explicit stage list (regular
   expressions over the layer name).  Loaded by the source name prefix:
   `anima-turbo` -> `anima.yaml`, `z_image_turbo_bf16` -> `z_image.yaml`.
   An explicit file wins over the probe.
2. The execution order of the block's linear layers, recorded during the
   block-entry native/probe pass (`StageProbe`) -- GPTAQ's pass; GPTQ and LDLQ
   do not use stages.  A layer whose input is the same tensor object
   as an earlier layer's input does not depend on it and joins its stage;
   every other layer opens a new stage.  Call order is always a valid
   topological order, so this never under-separates -- it can only
   over-separate, which costs one forward per extra stage.

With neither, the layers fall back to one stage per layer in listed order.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import torch
import yaml

_ARCH_DIR = Path(__file__).resolve().parent.parent / "architectures"


def load_arch(stem: str | None) -> tuple[dict | None, str | None]:
    """Find `ditquant/architectures/<family>.yaml` for a source name.

    The family is the longest prefix of the stem (split on `-`, `_`, `.`) that
    names an existing file, tried both `_`-joined and concatenated: the real
    file `flux-2-klein-4b.safetensors` splits into ["flux", "2", "klein", "4b"]
    and must still find `flux2.yaml`.
    """
    if not stem:
        return None, None
    parts = [p for p in re.split(r"[-_.]+", stem.lower()) if p]
    for n in range(len(parts), 0, -1):
        for name in dict.fromkeys(("_".join(parts[:n]), "".join(parts[:n]))):
            path = _ARCH_DIR / (name + ".yaml")
            if path.exists():
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                return data, path.name
    return None, None


def _stages_from_yaml(group: list, arch: dict | None) -> list[list] | None:
    patterns = (arch or {}).get("stages") or []
    if not patterns:
        return None
    buckets: list[list] = [[] for _ in patterns]
    for item in group:
        for i, pats in enumerate(patterns):
            if any(re.search(p, item[0]) for p in pats):
                buckets[i].append(item)
                break
        else:
            # A layer the file does not place cannot be put in a stage by
            # guesswork: fall back to the probe for the whole block.
            return None
    out = [b for b in buckets if b]
    return out or None


def _stages_from_order(group: list, order: list[str], inputs: dict[str, int]) -> list[list]:
    by_name = {item[0]: item for item in group}
    seen: dict[int, int] = {}
    stage_of: dict[str, int] = {}
    nxt = 0
    for layer in order:
        if layer not in by_name or layer in stage_of:
            continue
        tid = inputs.get(layer)
        if tid is not None and tid in seen:
            stage_of[layer] = seen[tid]
        else:
            stage_of[layer] = nxt
            if tid is not None:
                seen[tid] = nxt
            nxt += 1
    buckets: dict[int, list] = {}
    rest: list = []
    for item in group:
        if item[0] in stage_of:
            buckets.setdefault(stage_of[item[0]], []).append(item)
        else:
            # Never called in the probe pass: its delta cannot be measured,
            # so keep it at the end where it gets a zero delta.
            rest.append(item)
    stages = [buckets[k] for k in sorted(buckets)]
    if rest:
        stages.append(rest)
    return stages


def split_stages(
    group: list,
    *,
    arch: dict | None = None,
    order: list[str] | None = None,
    inputs: dict[str, int] | None = None,
) -> tuple[list[list], str]:
    """Split `group` into stages.  Returns `(stages, source)`."""
    from_yaml = _stages_from_yaml(group, arch)
    if from_yaml is not None:
        return from_yaml, "yaml"
    if order:
        stages = _stages_from_order(group, order, inputs or {})
        if stages:
            return stages, "order"
    return [[item] for item in group], "list"


class StageProbe:
    """Record the order in which a block's linear layers run, and the tensor
    each one received.  Attach before the block-entry native pass (GPTAQ's
    probe pass) and finish() after it: no extra forward is needed.

    The input tensors are kept alive until finish() so `id()` cannot be
    reused by a later allocation during the same pass.
    """

    def __init__(self, shapes: Mapping[str, tuple[int, ...]]):
        self.shapes = dict(shapes)
        self.k = {n: s[-1] for n, s in shapes.items()}
        self.order: list[str] = []
        self.inputs: dict[str, int] = {}
        self._keep: list = []
        self._handles: list = []
        self._forced_modules: list = []

    def attach(self, model) -> None:
        from .hooks import enable_force_forward, resolve_modules

        for name, module in resolve_modules(model, self.shapes).items():
            if enable_force_forward(module):
                self._forced_modules.append(module)
            self._handles.append(module.register_forward_pre_hook(self._hook(name)))

    def _hook(self, name: str):
        want = self.k[name]

        def hook(_module, args):
            if name in self.inputs:
                return
            x = args[0]
            if not isinstance(x, torch.Tensor) or x.shape[-1] != want:
                return
            self.inputs[name] = id(x)
            self._keep.append(x)
            self.order.append(name)

        return hook

    def detach(self) -> None:
        from .hooks import disable_force_forward

        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for module in self._forced_modules:
            disable_force_forward(module)
        self._forced_modules.clear()

    def finish(self) -> tuple[list[str], dict[str, int]]:
        self.detach()
        order, inputs = list(self.order), dict(self.inputs)
        self._keep.clear()
        return order, inputs
