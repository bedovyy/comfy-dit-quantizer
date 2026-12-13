"""Block grouping: one calibration pass per block, whatever the family is called."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ditquant.pipeline import _block_key


def test_anima_blocks_group_by_number():
    a = _block_key("diffusion_model.blocks.3.self_attn.q_proj")
    b = _block_key("diffusion_model.blocks.3.mlp.layer1")
    assert a == b


def test_flux_double_and_single_blocks_are_their_own_groups():
    assert _block_key("double_blocks.0.img_attn.qkv") == _block_key("double_blocks.0.img_mlp.0")
    assert _block_key("single_blocks.0.linear1") == _block_key("single_blocks.0.linear2")
    assert _block_key("double_blocks.0.img_attn.qkv") != _block_key("single_blocks.0.linear1")


def test_blocks_sort_numerically_not_lexically():
    keys = [_block_key(f"double_blocks.{i}.img_attn.qkv") for i in (2, 10, 1)]
    assert sorted(keys) == [_block_key("double_blocks.1.img_attn.qkv"),
                            _block_key("double_blocks.2.img_attn.qkv"),
                            _block_key("double_blocks.10.img_attn.qkv")]


def test_anything_outside_a_block_sorts_last():
    assert _block_key("final_layer.linear").startswith("~")
    assert _block_key("double_blocks.0.img_attn.qkv") < _block_key("final_layer.linear")
