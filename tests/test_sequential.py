"""Sequential calibration: block grouping and layer resolution."""
import torch

from ditquant.pipeline import _block_key
from ditquant.ptq.hooks import resolve_modules


def test_block_key_orders_blocks_numerically():
    names = [
        "model.diffusion_model.blocks.10.self_attn.q_proj",
        "model.diffusion_model.blocks.2.self_attn.q_proj",
        "model.diffusion_model.blocks.1.self_attn.q_proj",
    ]
    assert sorted(names, key=_block_key) == [
        "model.diffusion_model.blocks.1.self_attn.q_proj",
        "model.diffusion_model.blocks.2.self_attn.q_proj",
        "model.diffusion_model.blocks.10.self_attn.q_proj",
    ]


def test_block_key_keeps_one_key_per_block():
    keys = {
        _block_key("model.diffusion_model.blocks.7.self_attn.q_proj"),
        _block_key("model.diffusion_model.blocks.7.mlp.0"),
        _block_key("model.diffusion_model.blocks.8.mlp.0"),
    }
    assert len(keys) == 2


def test_block_key_sorts_tail_last():
    keys = ["~" + "final_layer.linear", "model.diffusion_model.blocks.3.mlp.0"]
    assert sorted(keys, key=_block_key)[0].endswith("blocks.3.mlp.0")


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
        self.model.final_layer = torch.nn.Module()
        self.model.final_layer.linear = torch.nn.Linear(4, 4)


def test_resolve_modules_matches_the_suffix_comfyui_kept():
    model = _Tiny()
    found = resolve_modules(
        model,
        [
            "model.diffusion_model.blocks.0",
            "model.diffusion_model.final_layer.linear",
        ],
    )
    assert found["model.diffusion_model.blocks.0"] is model.model.blocks[0]
    assert found["model.diffusion_model.final_layer.linear"] is model.model.final_layer.linear


def test_resolve_modules_maps_a_bare_net_root():
    """anima-base-v1.0 stores tensors under `net.` but loads under diffusion_model."""
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.diffusion_model = torch.nn.Module()
    model.model.diffusion_model.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
    found = resolve_modules(model, ["net.blocks.0"])
    assert found["net.blocks.0"] is model.model.diffusion_model.blocks[0]


def test_resolve_modules_maps_a_bare_root() -> None:
    """flux-2-klein ships `double_blocks.` with no root at all."""
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.diffusion_model = torch.nn.Module()
    model.model.diffusion_model.double_blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
    found = resolve_modules(model, ["double_blocks.0"])
    assert found["double_blocks.0"] is model.model.diffusion_model.double_blocks[0]


def test_resolve_modules_reports_a_missing_layer():
    try:
        resolve_modules(_Tiny(), ["model.diffusion_model.blocks.9"])
    except KeyError as exc:
        assert "blocks.9" in str(exc)
    else:
        raise AssertionError("expected a KeyError")
