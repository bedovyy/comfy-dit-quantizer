"""Shared fixtures for the test suite.

The repo root goes on `sys.path` so `import ditquant` and `import tools.*`
work wherever pytest is started from; the synthetic problem and the dummy
checkpoint writer are shared by the tests that need them.
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def make_case():
    """Synthetic (w, H, dXXT): bf16 weights, correlated activations, a delta."""

    def _make(n=48, k=256, tokens=256, seed=0, noise=0.05):
        g = torch.Generator(device="cpu").manual_seed(seed)
        w = (torch.randn(n, k, generator=g) * 0.05).to(torch.bfloat16)
        x = torch.randn(tokens, k, generator=g)
        xt = x + torch.randn(tokens, k, generator=g) * noise
        return w, xt.T @ xt, (x - xt).T @ xt

    return _make


@pytest.fixture
def write_checkpoint(tmp_path):
    """Write a dict of tensors to a safetensors file and return its path."""
    from safetensors.torch import save_file

    def _write(tensors, name="model.safetensors", metadata=None):
        path = tmp_path / name
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(path),
                  metadata=metadata or {})
        return path

    return _write
