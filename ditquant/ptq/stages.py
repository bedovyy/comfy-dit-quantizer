"""Dependency stages inside a transformer block, for gptaq's per-stage delta.

gptaq quantizes a block one stage at a time so each layer's input delta is
measured against the input it will really see: the input it gets after the
block's earlier stages are already quantized.  A layer that only reads the
block's input can share the first stage; a layer that reads another layer's
output needs a later one.

Which layers share a stage is a property of the block's dataflow, decided in
priority order without hardcoding model families into `ditquant/`:

1. `user/architectures/<model_arch>.yaml` (or `$DITQUANT_USER_DIR/architectures/`)
   -- an optional manual stage list (regular expressions over the layer name),
   matched strictly by ComfyUI's detected `model_config` class name converted
   to lowercase with underscores (`Anima` -> `anima.yaml`, `ZImage` ->
   `z_image.yaml`, `MOSSImage` -> `moss_image.yaml`).  Checkpoint filenames
   are never used for matching.
2. Runtime execution-order probe (`StageProbe`, default) -- attached during
   GPTAQ's block-entry pass at zero extra full-model forward cost.  Records
   execution order and an input-tensor identity + lightweight value
   fingerprint `(id, data_ptr, shape, stride, value summary)` so parallel
   projections reading the exact same untouched tensor join one stage while
   in-place mutations (`x += ...`) safely open a new stage even under
   `torch.inference_mode()`.
3. Fallback -- one stage per layer in listed order when neither a YAML override
   nor a probe pass is available.
"""
from __future__ import annotations

import re
from collections.abc import Hashable, Mapping
from pathlib import Path

import torch
import yaml

from ..sample_input import REPO_ROOT, user_dir

_ARCH_FILE_RE = re.compile(r"^[a-z0-9_]+$")


def arch_dir() -> Path:
    """User directory for optional GPTAQ stage-order overrides (`<user_dir>/architectures`)."""
    return user_dir() / "architectures"


def format_arch_path(path: Path) -> str:
    """Format *path* relative to the repo root when inside it, else absolute."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def normalize_arch_name(name: str | None) -> str | None:
    """Normalize a ComfyUI `model_config` class name to canonical `lowercase_with_underscores`.

    Examples:
        `Anima` -> `anima`
        `Flux2` -> `flux2`
        `ZImage` -> `z_image`
        `MOSSImage` -> `moss_image`
        `QwenImage21` -> `qwen_image21`
        `WAN21_T2V` -> `wan21_t2v`
        `SDXLRefiner` -> `sdxl_refiner`
    """
    if not name:
        return None
    s = str(name).strip()
    if not s:
        return None
    s = re.sub(r"([A-Z0-9]+)([A-Z][a-z])", r"\1_\2", s)
    s = re.sub(r"([a-z])([A-Z])", r"\1_\2", s)
    s = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    return s or None


def detect_model_arch(model) -> tuple[str | None, str | None]:
    """Extract `(raw_class_name, canonical_name)` from a loaded ComfyUI ModelPatcher."""
    inner = getattr(model, "model", model)
    cfg = getattr(inner, "model_config", None)
    if cfg is None:
        return None, None
    raw = type(cfg).__name__
    if not raw or raw in ("object", "dict", "NoneType"):
        return None, None
    return raw, normalize_arch_name(raw)


def load_arch(
    arch_name: str | None,
    *,
    base_dir: Path | None = None,
) -> tuple[dict | None, Path | None]:
    """Load `<user_dir>/architectures/<canonical_arch_name>.yaml` if present.

    Matches strictly by the canonical lowercase+`_` ComfyUI model architecture
    name (never by checkpoint filename prefix).
    """
    canon = normalize_arch_name(arch_name)
    if not canon or not _ARCH_FILE_RE.fullmatch(canon):
        return None, None
    root = Path(base_dir) if base_dir is not None else arch_dir()
    path = root / f"{canon}.yaml"
    if not path.is_file():
        return None, None
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None, None
    return data, path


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


def _stages_from_order(
    group: list,
    order: list[str],
    inputs: Mapping[str, Hashable],
) -> list[list]:
    by_name = {item[0]: item for item in group}
    seen: dict[Hashable, int] = {}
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
    inputs: Mapping[str, Hashable] | None = None,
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


def _tensor_fingerprint(x: torch.Tensor) -> tuple:
    """Identity + compact value summary so in-place mutations open a new stage.

    Works under `torch.inference_mode()` where PyTorch disables `x._version`.
    Parallel layers reading the exact same untouched tensor produce identical
    fingerprints and share a stage; any in-place op (`add_`, `mul_`, `copy_`)
    mutates the summary and splits the subsequent layer into a later stage.
    """
    flat = x.detach().reshape(-1)
    n = flat.numel()
    if n == 0:
        return (id(x), x.data_ptr(), tuple(x.shape), tuple(x.stride()), 0.0, 0.0, 0.0)
    # Strided sample (<= 4096 elements) catches mean-preserving in-place mutations
    # (e.g. zero-mean residual add or channel scale) with < 16 KiB temporary memory.
    step = max(1, n // 4096)
    sub = flat[::step].to(torch.float32)
    s1, s2, first = torch.stack(
        (flat.sum(dtype=torch.float32), (sub * sub).sum(), sub[0])
    ).tolist()
    return (id(x), x.data_ptr(), tuple(x.shape), tuple(x.stride()), float(s1), float(s2), float(first))


class StageProbe:
    """Record the order in which a block's linear layers run, and a fingerprint
    of the input tensor each one received.  Attach before the block-entry pass
    (GPTAQ's probe pass) and finish() after it: no extra full-model forward is
    needed.

    Input tensors are kept alive until finish() so `id()` / `data_ptr()` cannot
    be reused by a later allocation during the same pass, while the value
    summary separates layers when an earlier tensor is mutated in place.
    """

    def __init__(self, shapes: Mapping[str, tuple[int, ...]]):
        self.shapes = dict(shapes)
        self.k = {n: s[-1] for n, s in shapes.items()}
        self.order: list[str] = []
        self.inputs: dict[str, tuple] = {}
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
            self.inputs[name] = _tensor_fingerprint(x)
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

    def finish(self) -> tuple[list[str], dict[str, tuple]]:
        self.detach()
        order, inputs = list(self.order), dict(self.inputs)
        self._keep.clear()
        return order, inputs
