"""Forward pre-hooks that accumulate H = X^T X per linear layer."""
from __future__ import annotations

import torch


class HessianCollector:
    def __init__(self, shapes: dict[str, int], max_bytes: int = 8 << 30, chunk: int = 2048):
        total = sum(k * k * 4 for k in shapes.values())
        if total > max_bytes:
            raise RuntimeError(
                f"hessians need {total / 2**30:.1f} GiB > limit {max_bytes / 2**30:.1f} GiB; "
                "narrow the calibrated rules or raise --hessian-max-gb"
            )
        self.k = dict(shapes)
        self.H = {n: torch.zeros(k, k, dtype=torch.float32) for n, k in self.k.items()}
        self.tokens = {n: 0 for n in self.k}
        self.chunk = chunk
        self._handles = []

    def attach(self, model) -> None:
        modules = dict(model.model.named_modules())
        resolved: dict[str, object] = {}
        missing = []
        for name in self.k:
            parts = name.split(".")
            for i in range(len(parts)):
                candidate = ".".join(parts[i:])
                if candidate in modules:
                    resolved[name] = modules[candidate]
                    break
            else:
                missing.append(name)
        if missing:
            raise KeyError(f"layers not found in the model: {missing[:5]}")
        for name, module in resolved.items():
            self._handles.append(module.register_forward_pre_hook(self._hook(name)))

    def _hook(self, name: str):
        want = self.k[name]
        H = self.H[name]

        def hook(_module, args):
            x = args[0]
            if not isinstance(x, torch.Tensor) or x.shape[-1] != want:
                return
            x = x.detach()
            if x.dim() > 2:
                x = x.reshape(-1, x.shape[-1])
            x = x.float()
            for part in x.split(self.chunk):
                H.add_((part.T @ part).cpu())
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
        return self.H
