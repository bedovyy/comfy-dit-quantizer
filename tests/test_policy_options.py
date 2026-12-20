"""Experimental policy options change the stored config and the frozen grid.

The defaults are the measured configuration; these tests pin the option
plumbing so a knob that silently does nothing fails here.
"""
from __future__ import annotations

import pytest
import torch

from ditquant.quant_type import get
from ditquant.quant_type.base import QuantContext

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs cuda for comfy_kitchen"),
]

W = (48, 512)


def _w(seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(*W, generator=g) * 0.05).to(torch.bfloat16).cuda()


def test_int8_defaults_are_rowwise_convrot():
    t = get("int8_tensorwise")
    ctx = QuantContext()
    qt = t.quantize(_w(), ctx)
    assert t.comfy_conf(qt) == {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
    assert qt._params.convrot is True
    assert tuple(qt._params.scale.shape) == (W[0], 1)
    assert t.rotation(W[1], ctx) is not None
    assert t.supports_shape(*W, ctx) and not t.supports_shape(48, 300, ctx)


def test_int8_options():
    t = get("int8_tensorwise")
    ctx = QuantContext(options={"convrot": False})
    qt = t.quantize(_w(), ctx)
    assert t.comfy_conf(qt) == {"format": "int8_tensorwise"}
    assert t.rotation(W[1], ctx) is None and t.supports_shape(48, 300, ctx)

    ctx = QuantContext(options={"per_channel": False, "convrot": False})
    qt = t.quantize(_w(), ctx)
    assert qt._params.scale.numel() == 1

    ctx = QuantContext(options={"convrot_groupsize": 64})
    qt = t.quantize(_w(), ctx)
    assert t.comfy_conf(qt) == {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 64}


@pytest.mark.parametrize("name", ["w3a8_int8", "asym_w4a8_int8", "w5a8_int8", "w6a8_int8"])
def test_w4a8_family_options(name):
    t = get(name)
    default = t.quantize(_w(), QuantContext())
    assert t.comfy_conf(default) == {"format": name, "group_size": 16, "convrot_groupsize": 256}

    ctx = QuantContext(options={"group_size": 32, "convrot_groupsize": 64})
    qt = t.quantize(_w(), ctx)
    assert t.comfy_conf(qt) == {"format": name, "group_size": 32, "convrot_groupsize": 64}
    assert qt._params.group_size == 32 and qt._params.convrot_groupsize == 64
    assert t.block_limit(ctx) == 32

    grid = t.freeze(_w(), ctx)
    assert grid["group_size"] == 32
    assert t.quantize_block(_w()[:, 32], grid, 32).shape == (W[0],)


def test_convrot_w4a4_groupsize_option():
    t = get("convrot_w4a4")
    ctx = QuantContext(options={"convrot_groupsize": 64})
    qt = t.quantize(_w(), ctx)
    assert t.comfy_conf(qt) == {"format": "convrot_w4a4", "convrot_groupsize": 64}
