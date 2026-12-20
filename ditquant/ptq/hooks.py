"""Forward pre-hooks that accumulate H = X^T X per linear layer."""
from __future__ import annotations

from contextlib import contextmanager

import torch


def linear_like(module) -> bool:
    """Whether ComfyUI would run this module through a quantized linear.

    `isinstance(module, torch.nn.Linear)` is not enough. ComfyUI's quantized
    linear is `class Linear(torch.nn.Module, MixedPrecisionOp)`, so a model
    loaded from an already-quantized checkpoint would fail that test, and a
    custom block may hold a Linear-shaped module that does not subclass it
    either. Embeddings are the case that actually matters: they carry a 2-D
    weight but are a lookup, not a GEMM, and ComfyUI never quantizes them.
    """
    if isinstance(module, torch.nn.Embedding):
        return False
    return isinstance(module, torch.nn.Linear) or (
        hasattr(module, "in_features")
        and hasattr(module, "out_features")
        and getattr(module, "weight", None) is not None
    )


class ModuleIndex:
    """Checkpoint layer name -> live module, matched by suffix and shape.

    ComfyUI renames the root when it loads a checkpoint: `net.` and a bare name
    both end up under `diffusion_model.`. Hardcoding those renames is a table
    that has to grow with every architecture, so instead the name is shortened
    from the left until what remains is a suffix of a live module name.

    Two live modules can share a suffix -- Anima has `blocks.0.cross_attn.q_proj`
    under both `diffusion_model.` and `diffusion_model.llm_adapter.` -- so the
    weight shape decides, and the shallower module breaks any remaining tie
    (the checkpoint's root maps to the model's root, so the trunk is shorter).
    A tie that survives both is an error: guessing here would silently collect
    a Hessian from the wrong layer.
    """

    def __init__(self, model):
        self._modules: dict[str, object] = {}
        self._shape: dict[str, tuple[int, ...] | None] = {}
        self._suffix: dict[str, list[str]] = {}
        for name, module in model.model.named_modules():
            if not name:
                continue
            weight = getattr(module, "weight", None)
            self._modules[name] = module
            self._shape[name] = (
                tuple(weight.shape) if weight is not None and weight.ndim == 2 else None
            )
            parts = name.split(".")
            for i in range(len(parts)):
                self._suffix.setdefault(".".join(parts[i:]), []).append(name)

    def resolve(self, layer: str, shape: tuple[int, ...]):
        parts = layer.split(".")
        for i in range(len(parts)):
            hits = self._suffix.get(".".join(parts[i:]))
            if not hits:
                continue
            want = tuple(shape)
            exact = [n for n in hits if self._shape[n] == want]
            if not exact:
                # A module with no 2-D weight cannot be checked; accept it only
                # when the name alone is unambiguous.
                if len(hits) == 1 and self._shape[hits[0]] is None:
                    return self._modules[hits[0]]
                known = next((self._shape[n] for n in hits if self._shape[n] is not None), None)
                raise KeyError(
                    f"layer {layer!r}: the model has {hits[0]!r} with weight "
                    f"{known}, not {want}"
                )
            exact.sort(key=lambda n: n.count("."))
            if len(exact) > 1 and exact[0].count(".") == exact[1].count("."):
                raise KeyError(f"layer {layer!r} matches several modules: {exact[:4]}")
            return self._modules[exact[0]]
        raise KeyError(f"layer {layer!r} is not a module in the loaded model")


def resolve_modules(model, shapes: dict[str, tuple[int, ...]]) -> dict[str, object]:
    """Layer name -> module, for the layers that are about to be calibrated."""
    index = ModuleIndex(model)
    return {layer: index.resolve(layer, shape) for layer, shape in shapes.items()}


def linear_shapes(model, shapes: dict[str, tuple[int, ...]]) -> tuple[dict[str, tuple[int, ...]], list[str]]:
    """Split `shapes` into the layers the model runs as a linear and the rest.

    `resolve_modules` matches by name and weight shape only; a 2-D weight can
    still be an embedding or a table (`linear_like`). Those are not GEMMs: a
    Hessian of them is meaningless and quantizing one makes ComfyUI's strict
    load fail, so they are returned separately and stay at plain precision.
    """
    resolved = resolve_modules(model, shapes)
    nonlinear = sorted(layer for layer, module in resolved.items() if not linear_like(module))
    drop = set(nonlinear)
    return {layer: shape for layer, shape in shapes.items() if layer not in drop}, nonlinear


def _flatten(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(-1, x.shape[-1]) if x.dim() > 2 else x


# Room the sampling pass needs for its activations on top of the accumulators.
ACCUMULATOR_RESERVE = 2 << 30


def _dynamic_vram() -> bool:
    """Whether ComfyUI's DynamicVRAM (comfy-aimdo) is managing the weights."""
    try:
        import comfy.memory_management as mm
    except Exception:  # ComfyUI is not imported (unit tests, plain tools)
        return False
    return bool(getattr(mm, "aimdo_enabled", False))


def _free_vram() -> int | None:
    if not torch.cuda.is_available():
        return None
    try:
        free, _ = torch.cuda.mem_get_info()
    except RuntimeError:  # no current device
        return None
    return free


def gpu_budget(reserve: int = 0) -> int | None:
    """Bytes of Hessian accumulators one pass may keep on the GPU, or None.

    Without DynamicVRAM the weights are pinned in VRAM and are loaded when
    sampling starts, so the budget is half of what is left once `reserve`
    bytes of them are in place: the sampling pass allocates its own
    activations and a collector sized to the last free byte would OOM partway
    through the run. With DynamicVRAM the weights are evictable VBAR pages, so
    the accumulators can take everything but a reserve for the activations.
    """
    free = _free_vram()
    if free is None:
        return None
    if _dynamic_vram():
        return max(0, free - ACCUMULATOR_RESERVE)
    return max(0, int((free - reserve) * 0.5))


def model_reserve(model) -> int:
    """Weight bytes that will take VRAM on top of the free VRAM during sampling.

    With DynamicVRAM the weights are evictable pages and cost nothing here;
    without it they are loaded when sampling starts, after the accumulators
    were already sized.
    """
    if _dynamic_vram():
        return 0
    try:
        return int(model.model_size())
    except Exception:
        return 0


def _fits_vram(need: int) -> bool:
    """Whether `need` bytes of accumulators fit one GPU pass (`gpu_budget`)."""
    budget = gpu_budget()
    return budget is not None and need <= budget


@contextmanager
def _tf32(device: torch.device):
    """TF32 for the Hessian matmuls on the GPU, restored on the way out.

    PyTorch leaves fp32 matmuls on the SIMT path: 46.9 TFLOPS on a 5090
    against 86.4 with TF32, and these k x k products are most of a calibration
    step. TF32 keeps 10-bit mantissas (2.5e-5 relative error on the Hessians),
    below the fp16 the bundle stores them in. The flag is global, so it is
    scoped to the matmul and put back afterwards.
    """
    if device.type != "cuda":
        yield
        return
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


class NativeCapture:
    """Record each layer's input before that block's own stages are quantized.

    GPTAQ needs the pair (input to correct from, input the layer will really
    see). The second is what `HessianCollector` sees once the block's earlier
    stages are quantized; this captures the first, keyed by hook call so the two
    passes pair up in order.

    It runs after the upstream blocks are quantized, so this is **not** the input
    a full-precision model would have produced: the delta it yields covers drift
    inside the block, not the error the block inherited. Keeping a whole model's
    inputs to do better is not affordable -- 280 layers at 4k tokens and k=2048
    is tens of GB -- so the limitation is written down rather than worked around.

    Kept on the host in fp32: a block's worth is a few hundred MB and it is only
    alive while that block is quantized. It used to be fp16, which overflows to
    inf on large activations (z_image's gated MLP input at 10240 dim reaches
    past 65504) and turns the delta into NaN -- the guard then rejects every
    layer that sees it.
    """

    def __init__(self, shapes: dict[str, tuple[int, ...]], max_bytes: int | None = None):
        self.shapes = dict(shapes)
        self.k = {n: s[-1] for n, s in shapes.items()}
        self.out: dict[str, list[torch.Tensor]] = {n: [] for n in self.k}
        self._handles = []
        # Host-RAM guard: the buffer is per_block x steps fp32 inputs per layer,
        # which is hundreds of GB at the default all-prompts per_block. Fail on
        # the hook that crosses the cap instead of letting the OS OOM-kill it.
        self.max_bytes = max_bytes
        self.bytes = 0

    def attach(self, model) -> None:
        for name, module in resolve_modules(model, self.shapes).items():
            self._handles.append(module.register_forward_pre_hook(self._hook(name)))

    def _hook(self, name: str):
        want = self.k[name]

        def hook(_module, args):
            x = args[0]
            if not isinstance(x, torch.Tensor) or x.shape[-1] != want:
                return
            t = _flatten(x.detach()).to("cpu", torch.float32)
            self.bytes += t.numel() * 4
            if self.max_bytes is not None and self.bytes > self.max_bytes:
                from ..config import ConfigError

                raise ConfigError(
                    f"gptaq's native capture passed its host-RAM cap "
                    f"({self.max_bytes / 2**30:.1f} GiB): it holds per_block x steps "
                    f"fp32 inputs for every layer in the block. Lower "
                    f"calibration.sequential.per_block (1 is the measured setting) "
                    f"or raise calibration.max_gb."
                )
            self.out[name].append(t)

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

    The GPU is used only when the accumulators fit one pass of `gpu_budget`;
    otherwise this falls back to the host, where `max_bytes` applies as before.

    The matmul is fused into `addmm_` and fed fp32 chunks of `chunk_bytes`
    rows: the product is k x k whatever the chunking, so splitting only adds
    k x k writes, and a full fp32 copy of the activations is what the chunk
    bounds. On the GPU the product runs in TF32 (`_tf32`).
    """

    def __init__(
        self,
        shapes: dict[str, tuple[int, ...]],
        max_bytes: int = 8 << 30,
        chunk_bytes: int = 256 << 20,
        native: dict[str, list[torch.Tensor]] | None = None,
        delta_only: bool = False,
        device: str | None = None,
    ):
        total = sum(s[-1] * s[-1] * 4 for s in shapes.values())
        # dXXT is a second k x k accumulator for every layer that needs one.
        factor = 2 if native else 1
        need = total * factor
        if device is None:
            device = "cuda" if _fits_vram(need) else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cpu" and need > max_bytes:
            raise RuntimeError(
                f"hessians need {need / 2**30:.1f} GiB > limit {max_bytes / 2**30:.1f} GiB; "
                "raise calibration.max_gb or set calibration.groups to split the passes"
            )
        self.shapes = dict(shapes)
        self.k = {n: s[-1] for n, s in shapes.items()}
        self.delta_only = delta_only
        self.H = {
            n: torch.zeros(k, k, dtype=torch.float32, device=self.device)
            for n, k in self.k.items()
        }
        self.tokens = {n: 0 for n in self.k}
        self.chunk_bytes = chunk_bytes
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
        resolved = resolve_modules(model, self.shapes)
        for name, module in resolved.items():
            self._handles.append(module.register_forward_pre_hook(self._hook(name)))

    def _hook(self, name: str):
        want = self.k[name]
        H = self.H[name]
        D = self.dXXT[name] if self.dXXT is not None else None
        host = self.device.type == "cpu"
        # Rows per fp32 cast; a k x k product does not shrink with the chunk.
        step = max(1, self.chunk_bytes // (4 * want))

        def hook(_module, args):
            x = args[0]
            if not isinstance(x, torch.Tensor) or x.shape[-1] != want:
                return
            x = _flatten(x.detach())
            nat = None
            if D is not None:
                captured = self.native.get(name) or []
                idx = self._calls[name]
                self._calls[name] = idx + 1
                if idx < len(captured):
                    nat = captured[idx].to(x.device, torch.float32)
                    if nat.shape != x.shape:
                        nat = None  # token counts differ; skip the correction
            with _tf32(self.device):
                for a in range(0, x.shape[0], step):
                    part = x[a : a + step].float()
                    if not self.delta_only:
                        if host:
                            H.add_((part.T @ part).cpu())
                        else:
                            H.addmm_(part.T, part)
                    if nat is not None and D is not None:
                        ref = nat[a : a + step]
                        if ref.shape[0] == part.shape[0]:
                            diff = ref - part
                            if host:
                                D.add_((diff.T @ part).cpu())
                            else:
                                D.addmm_(diff.T, part)
            self.tokens[name] += x.shape[0]

        return hook

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def take_delta(self) -> dict[str, torch.Tensor]:
        """The `(X - X~)ᵀX~` cross product, on the host, released on read.

        `finish()` drops the accumulators -- they only describe the pass that
        filled them -- so a caller that needs the delta takes it first.
        """
        if not self.dXXT:
            return {}
        out = {n: t.cpu() for n, t in self.dXXT.items()}
        self.dXXT = None
        return out

    def finish(self) -> dict[str, torch.Tensor]:
        self.detach()
        empty = [n for n, t in self.tokens.items() if t == 0]
        if empty:
            raise RuntimeError(
                f"no activations captured for {len(empty)} layer(s): {empty[:5]} "
                "-- the sampler never ran them; they cannot be calibrated"
            )
        # The caller works on the host, and holding the GPU copies past this
        # point would keep a whole pass's accumulators resident for nothing.
        out = {n: t.cpu() for n, t in self.H.items()}
        self.H = {}
        self.dXXT = None
        return out
