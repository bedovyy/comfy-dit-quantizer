"""Forward pre-hooks that accumulate H = X^T X per linear layer."""
from __future__ import annotations

import torch

# Checkpoint roots that ComfyUI renames on load. `anima-base-v1.0` ships its
# tensors under `net.` while the loaded model exposes `diffusion_model.`;
# `flux-2-klein-base-4b` ships them under no root at all. Both end up under
# `diffusion_model.`, and the suffix match below can only strip, never add, so
# the missing prefix has to be an explicit alias.
_ROOT_ALIASES = (("net.", "diffusion_model."), ("", "diffusion_model."))


def resolve_modules(model, names) -> dict[str, object]:
    """Layer name -> module, matching the longest suffix ComfyUI kept.

    The checkpoint prefixes layers with `model.diffusion_model.` and the live
    model drops some of that, so a name is matched from the left until it fits.
    Checkpoints in the wild also come with a bare `net.` root (`anima-base-v1.0`
    does), which ComfyUI loads under `diffusion_model.`; that rename is not a
    suffix, so it needs an explicit alias.
    """
    modules = dict(model.model.named_modules())
    out: dict[str, object] = {}
    missing = []
    for name in names:
        candidates = [name]
        for old, new in _ROOT_ALIASES:
            if name.startswith(old):
                candidates.append(new + name[len(old) :])
        hit = None
        for cand in candidates:
            parts = cand.split(".")
            for i in range(len(parts)):
                suffix = ".".join(parts[i:])
                if suffix in modules:
                    hit = suffix
                    break
            if hit:
                break
        if hit:
            out[name] = modules[hit]
        else:
            missing.append(name)
    if missing:
        raise KeyError(f"layers not found in the model: {missing[:5]}")
    return out


def _flatten(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(-1, x.shape[-1]) if x.dim() > 2 else x


def _fits_vram(need: int) -> bool:
    """Whether `need` bytes can sit on the GPU next to the model and activations.

    Half of the free VRAM, not all of it: the sampling pass that fills these
    accumulators allocates its own activations, and a collector sized to the
    last free byte would OOM partway through the run rather than at the start.
    """
    if not torch.cuda.is_available():
        return False
    try:
        free, _ = torch.cuda.mem_get_info()
    except RuntimeError:  # no current device
        return False
    return need <= free * 0.5


class NativeCapture:
    """Record each layer's input while the block is still full precision.

    GPTAQ needs the pair (input the layer was trained to see, input it will
    really see). The second one is what `HessianCollector` sees once earlier
    stages are quantized; this captures the first, keyed by hook call so the two
    passes pair up in order. Kept on the host in fp16 — a block's worth is a few
    hundred MB, and it is only alive while that block is being quantized.
    """

    def __init__(self, shapes: dict[str, int]):
        self.k = dict(shapes)
        self.out: dict[str, list[torch.Tensor]] = {n: [] for n in self.k}
        self._handles = []

    def attach(self, model) -> None:
        for name, module in resolve_modules(model, self.k).items():
            self._handles.append(module.register_forward_pre_hook(self._hook(name)))

    def _hook(self, name: str):
        want = self.k[name]

        def hook(_module, args):
            x = args[0]
            if not isinstance(x, torch.Tensor) or x.shape[-1] != want:
                return
            self.out[name].append(_flatten(x.detach()).to("cpu", torch.float16))

        return hook

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def finish(self) -> dict[str, list[torch.Tensor]]:
        self.detach()
        return self.out


class HessianCollector:
    """H = X^T X per layer, kept wherever the arithmetic happens.

    The accumulators used to live on the host, so every layer copied a k x k
    block across PCIe on every forward pass and blocked on it. At 254 layers
    that is 254 synchronous transfers per pass, and it dominated calibration:
    24.4s per forward against 1.2s once the same accumulators stay on the GPU.
    Nothing about the arithmetic changes -- the same matmul feeds the same
    in-order add -- so the Hessians agree to fp32 rounding.

    The GPU is used only when the accumulators fit in half of the free VRAM at
    construction time; otherwise this falls back to the host, where `max_bytes`
    applies as before.
    """

    def __init__(
        self,
        shapes: dict[str, int],
        max_bytes: int = 8 << 30,
        chunk: int = 2048,
        native: dict[str, list[torch.Tensor]] | None = None,
        delta_only: bool = False,
        device: str | None = None,
    ):
        total = sum(k * k * 4 for k in shapes.values())
        # dXXT is a second k x k accumulator for every layer that needs one.
        factor = 2 if native else 1
        need = total * factor
        if device is None:
            device = "cuda" if _fits_vram(need) else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cpu" and need > max_bytes:
            raise RuntimeError(
                f"hessians need {need / 2**30:.1f} GiB > limit {max_bytes / 2**30:.1f} GiB; "
                "narrow the calibrated rules or raise calibration.max_gb"
            )
        self.k = dict(shapes)
        self.delta_only = delta_only
        self.H = {
            n: torch.zeros(k, k, dtype=torch.float32, device=self.device)
            for n, k in self.k.items()
        }
        self.tokens = {n: 0 for n in self.k}
        self.chunk = chunk
        self.native = native
        self.dXXT = (
            {
                n: torch.zeros(k, k, dtype=torch.float32, device=self.device)
                for n, k in self.k.items()
            }
            if native is not None
            else None
        )
        self._calls = {n: 0 for n in self.k}
        self._handles = []

    def attach(self, model) -> None:
        resolved = resolve_modules(model, self.k)
        for name, module in resolved.items():
            self._handles.append(module.register_forward_pre_hook(self._hook(name)))

    def _hook(self, name: str):
        want = self.k[name]
        H = self.H[name]
        D = self.dXXT[name] if self.dXXT is not None else None

        def hook(_module, args):
            x = args[0]
            if not isinstance(x, torch.Tensor) or x.shape[-1] != want:
                return
            x = _flatten(x.detach()).float()
            nat = None
            if D is not None:
                captured = self.native.get(name) or []
                idx = self._calls[name]
                self._calls[name] = idx + 1
                if idx < len(captured):
                    nat = captured[idx].to(x.device, torch.float32)
                    if nat.shape != x.shape:
                        nat = None  # token counts differ; skip the correction
            host = self.device.type == "cpu"
            for n, part in enumerate(x.split(self.chunk)):
                if not self.delta_only:
                    prod = part.T @ part
                    H.add_(prod.cpu() if host else prod)
                if nat is not None and D is not None:
                    ref = nat[n * self.chunk : (n + 1) * self.chunk]
                    if ref.shape[0] == part.shape[0]:
                        prod = (ref - part).T @ part
                        D.add_(prod.cpu() if host else prod)
            self.tokens[name] += x.shape[0]

        return hook

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def finish(self) -> dict[str, torch.Tensor]:
        self.detach()
        empty = [n for n, t in self.tokens.items() if t == 0]
        if empty:
            raise RuntimeError(f"no activations captured for {len(empty)} layers: {empty[:5]}")
        # The caller works on the host, and holding the GPU copies past this
        # point would keep a whole pass's accumulators resident for nothing.
        out = {n: t.cpu() for n, t in self.H.items()}
        self.H = {}
        self.dXXT = None
        return out
