"""Selection rules: what is worth quantizing, decided without the model."""
import pytest

from ditquant.selection import block_of, deny_tokens, quantizable, rejected


@pytest.mark.parametrize(
    "layer, key",
    [
        ("net.blocks.0.self_attn.q_proj", "net.blocks.0000"),
        ("model.diffusion_model.blocks.27.mlp.layer2", "model.diffusion_model.blocks.0027"),
        ("double_blocks.12.img_attn.qkv", "double_blocks.0012"),
        ("layers.41.proj.ffn_down", "layers.0041"),
        ("blocks.3", None),  # an index with nothing after it
        ("tmlp.0", None),  # a Sequential index, not a block
        ("img_emb.proj.1", None),
        ("final_linear_video", None),
    ],
)
def test_block_of_needs_no_architecture_table(layer, key):
    """An integer segment with structure after it is a block; a trailing one is not."""
    assert block_of(layer) == key


def test_block_of_pads_so_groups_sort_numerically():
    names = ["blocks.10.mlp.0", "blocks.2.mlp.0"]
    assert sorted(names, key=lambda n: block_of(n) or "") == [
        "blocks.2.mlp.0",
        "blocks.10.mlp.0",
    ]


@pytest.mark.parametrize(
    "layer, shape, why",
    [
        ("blocks.0.mlp.layer1", (3072, 2048), None),
        ("blocks.0.mlp.layer1", (2048,), "not-2d"),
        ("blocks.0.mlp.layer1", (4, 2048), "small-N"),
        ("net.embedder.proj", (3072, 64), "not-in-indexed-block"),
        ("shared_block_modulation", (6144, 2048), "not-in-indexed-block"),
        ("blocks.0.adaln_modulation_self_attn.1", (6144, 2048), "denylist"),
        ("blocks.0.norm1", (2048, 2048), "denylist"),
        ("blocks.0.attn.q_norm", (128, 128), "denylist"),
        ("blocks.0.adaLN_modulation.1", (6144, 2048), "denylist"),
        ("blocks.0.attn.rel_pos_bias", (64, 64), "denylist"),
        ("blocks.0.embed_tokens", (32000, 2048), "denylist"),
        ("blocks.0.word_embeddings", (32000, 2048), "denylist"),
        ("blocks.0.token_embedding", (32000, 2048), "denylist"),
        ("blocks.0.embed", (32000, 2048), "denylist"),
        ("time_embedder.mlp.0", (2048, 2048), "not-in-indexed-block"),
        ("final_layer.linear", (64, 2048), "not-in-indexed-block"),
        ("llm_adapter.blocks.0.cross_attn.q_proj", (2048, 2048), "denylist"),
        ("token_refiner.blocks.0.self_attn_qkv", (2048, 2048), "denylist"),
    ],
)
def test_rejected(layer, shape, why):
    assert rejected(layer, shape) == why


class _K16:
    """A format whose kernel needs K divisible by 16."""

    name = "k16"

    def supports_shape(self, n, k, ctx):
        return k % 16 == 0


def test_quantizable_applies_the_physical_rule_even_to_named_layers():
    assert quantizable(_K16(), None, "blocks.0.mlp.0", (64, 100), ("mlp",)) == "shape"


def test_quantizable_lets_a_named_layer_skip_the_taste_rules():
    """A rule that names `final_layer` is a deliberate choice, not an accident."""
    assert quantizable(_K16(), None, "final_layer.linear", (64, 128), ("final_layer",)) is None
    assert quantizable(_K16(), None, "final_layer.linear", (64, 128)) == (
        "not-in-indexed-block"
    )


DENIED = "blocks.0.adaln_modulation_self_attn.1"


@pytest.mark.parametrize(
    "patterns, allowed",
    [
        (("blocks.",), False),  # a container pattern says nothing about adaln
        (("self_attn",), False),
        (("adaln_modulation",), True),  # naming the branch is a decision
        (("modulation",), True),
        (("adaln",), True),
        (("blocks.", "adaln"), True),  # one pattern may carry the word
    ],
)
def test_the_denylist_needs_the_rule_to_name_the_word(patterns, allowed):
    """`match: ["blocks."]` means "every GEMM in the blocks", not "everything"."""
    assert (quantizable(_K16(), None, DENIED, (6144, 2048), patterns) is None) is allowed


def test_deny_tokens_reports_every_word_that_fired():
    assert deny_tokens(DENIED) == {"adaln", "modulation"}
    assert deny_tokens("blocks.0.attn.q_norm") == {"norm"}
    # `text_embedder` must match `embedder`, not `t_emb` inside `tex[t_emb]edder`.
    assert deny_tokens("text_embedder.proj") == {"embedder"}
    assert deny_tokens("video_embedder.proj") == {"embedder"}
    assert deny_tokens("video_head_modulation.1") == {"head", "modulation"}


@pytest.mark.parametrize(
    "layer, patterns, expected",
    [
        ("text_embedder.proj", ("o",), "denylist"),
        ("video_embedder.proj", ("o",), "denylist"),
        ("video_head_modulation.1", ("o",), "denylist"),
        ("text_embedder.proj", ("embedder",), None),
        ("video_head_modulation.1", ("modulation",), None),
    ],
)
def test_top_level_denied_layers_require_naming_the_deny_token(layer, patterns, expected):
    assert quantizable(_K16(), None, layer, (1024, 1024), patterns) == expected


def test_a_named_denied_layer_is_warned_about(capsys):
    """The user asked for this layer, so it is quantized -- but say what it is."""
    from ditquant.pipeline import _warn_named_denied

    _warn_named_denied("blocks.0.adaln_modulation_self_attn.1", (6144, 2048), quiet=False)
    err = capsys.readouterr().err
    assert "because a rule names it" in err
    assert "denylist" in err


def test_a_named_layer_that_is_fine_says_nothing(capsys):
    from ditquant.pipeline import _warn_named_denied

    _warn_named_denied("blocks.0.mlp.layer1", (3072, 2048), quiet=False)
    assert capsys.readouterr().err == ""


def test_small_n_denied_layer_still_requires_overrides_deny():
    """A layer with shape[0] < MIN_OUT AND a DENY token must not bypass the denylist."""
    assert quantizable(_K16(), None, DENIED, (4, 256), ("blocks.",)) == "denylist"
    assert quantizable(_K16(), None, DENIED, (4, 256), ("adaln",)) is None


@pytest.mark.parametrize(
    "layer, expected_tokens, allow_pat, block_pat",
    [
        ("blocks.0.norm1", {"norm"}, "blocks.0.norm1", "blocks."),
        ("blocks.0.time_proj", {"time"}, "blocks.0.time_proj", "blocks."),
        ("blocks.0.head", {"head"}, "blocks.0.head", "blocks."),
        ("model.diffusion_model.final_layer", {"final"}, "final_layer", "diffusion_model"),
        ("net.time_embed.0", {"time", "embed"}, "time_embed", "net."),
        ("blocks.0.temb", {"temb"}, "temb", "blocks."),
    ],
)
def test_dot_segment_deny_tokens_and_overrides(layer, expected_tokens, allow_pat, block_pat):
    """Segment-anchored DENY patterns must emit tokens and allow explicit rule overrides."""
    assert deny_tokens(layer) == expected_tokens
    assert quantizable(_K16(), None, layer, (64, 128), (block_pat,)) == "denylist"
    assert quantizable(_K16(), None, layer, (64, 128), (allow_pat,)) is None


