"""Layer name -> (QuantType, QuantContext): first matching rule wins."""
import pytest

from ditquant.config import ConfigError, parse
from ditquant.policy import Plan


def plan(**raw) -> Plan:
    return Plan(parse(raw, "t"))


def name(p: Plan, layer: str) -> str | None:
    qt, _, _ = p.resolve(layer)
    return None if qt is None else qt.name


def test_first_match_wins():
    p = plan(rules=[
        {"match": ["blocks.0."], "policy": "keep"},
        {"match": ["blocks."], "policy": "nvfp4"},
    ])
    assert p.resolve("model.blocks.0.mlp.layer1")[0] is None
    assert name(p, "model.blocks.1.mlp.layer1") == "nvfp4"


def test_embeddings_are_kept_by_selection_defaults_on_catch_all():
    from ditquant.selection import quantizable

    p = plan(rules=[{"match": [""], "policy": "nvfp4"}])
    qt, ctx, named = p.resolve("blocks.0.embed_tokens")
    assert qt is not None and named == ()
    assert quantizable(qt, ctx, "blocks.0.embed_tokens", (32000, 2048), named) == "denylist"
    qt2, ctx2, named2 = p.resolve("llm_adapter.embed")
    assert quantizable(qt2, ctx2, "llm_adapter.embed", (32000, 2048), named2) == "not-in-indexed-block"


def test_scope_limits():
    # Plain prefixes match from the top-level segment only (never mid-path substrings like `layerwise_blocks`).
    p = plan(scope=["blocks."], rules=[{"match": [""], "policy": "nvfp4"}])
    assert p.resolve("t_embedder.mlp")[0] is None
    assert p.resolve("txtfusion.layerwise_blocks.0.attn.wq")[0] is None
    assert p.resolve("blocks_extra.0.mlp")[0] is None
    assert name(p, "blocks.1.mlp") == "nvfp4"

    # Without trailing dot, matches exact segment or segment + "." (e.g. `blocks`, `last`).
    p_seg = plan(scope=["blocks", "last"], rules=[{"match": [""], "policy": "nvfp4"}])
    assert name(p_seg, "blocks.0.attn.wq") == "nvfp4"
    assert name(p_seg, "last") == "nvfp4"
    assert name(p_seg, "last.down") == "nvfp4"
    assert p_seg.resolve("last_norm")[0] is None
    assert p_seg.resolve("blocks_extra.0.attn")[0] is None
    assert p_seg.resolve("txtfusion.layerwise_blocks.0.attn.wq")[0] is None

    # Inline /regex/ patterns work in `scope` alongside plain prefixes.
    p_re = plan(
        scope=["last", r"/^(model\.diffusion_model\.)?blocks\./"],
        rules=[{"match": [""], "policy": "nvfp4"}],
    )
    assert name(p_re, "blocks.0.attn.wq") == "nvfp4"
    assert name(p_re, "model.diffusion_model.blocks.0.attn.wq") == "nvfp4"
    assert name(p_re, "last.down") == "nvfp4"
    assert p_re.resolve("txtfusion.layerwise_blocks.0.attn.wq")[0] is None
    assert p_re.resolve("model.diffusion_model.txtfusion.layerwise_blocks.0.attn.wq")[0] is None


def test_regex_rule():
    p = plan(rules=[
        {"match": [r"blocks\.\d+\.attn$"], "regex": True, "policy": "nvfp4"},
    ])
    assert name(p, "blocks.7.attn") == "nvfp4"
    assert p.resolve("blocks.7.mlp")[0] is None


def test_default_policy():
    assert plan(default="float8_e4m3fn").resolve("blocks.1.mlp")[0].name == "float8_e4m3fn"


def test_default_error_raises():
    with pytest.raises(ConfigError):
        plan(default="error").resolve("blocks.1.mlp")


def test_a_catch_all_rule_is_not_a_deliberate_choice():
    """`match: [""]` means "everything", which is what `default` means too."""
    p = plan(rules=[{"match": [""], "policy": "nvfp4"}])
    qt, _, named = p.resolve("blocks.0.adaln_modulation.1")
    assert qt.name == "nvfp4"
    assert named == ()


def test_a_named_rule_is_a_deliberate_choice():
    p = plan(rules=[{"match": ["q_proj"], "policy": "nvfp4"}])
    _, _, named = p.resolve("blocks.0.self_attn.q_proj")
    assert named == ("q_proj",)


def test_rule_overrides_global():
    p = plan(
        scale="amax",
        algorithm="rtn",
        rules=[{"match": [""], "policy": "int8_tensorwise", "scale": "mse", "algorithm": "gptq"}],
    )
    _, ctx, _ = p.resolve("blocks.1.mlp")
    assert (ctx.scale, ctx.algorithm) == ("mse", "gptq")


def test_drop_policy_named_scope_and_ordering():
    # Named drop rule strips out-of-scope dead layers (e.g. krea2 last.down / last.up)
    p = plan(
        scope=["blocks."],
        rules=[
            {"match": ["last.linear"], "policy": "keep"},
            {"match": ["last.down", "last.up"], "policy": "drop"},
            {"match": [""], "policy": "nvfp4"},
        ],
    )
    assert p.is_dropped("last.down.weight") is True
    assert p.is_dropped("last.down.bias") is True
    assert p.is_dropped("last.up.weight") is True
    assert p.is_dropped("last.linear.weight") is False
    assert p.is_dropped("blocks.0.mlp.weight") is False
    assert name(p, "blocks.0.mlp") == "nvfp4"

    # Full tensor key with `.weight` drops only the weight and also skips calibration/quantization
    p_key = plan(
        rules=[
            {"match": ["blocks.0.dead.weight", "last.up.weight"], "policy": "drop"},
            {"match": [""], "policy": "nvfp4"},
        ],
    )
    assert p_key.is_dropped("blocks.0.dead.weight") is True
    assert p_key.is_dropped("blocks.0.dead.bias") is False
    assert p_key.resolve("blocks.0.dead")[0] is None
    assert p_key.is_dropped("last.up.weight") is True
    assert name(p_key, "blocks.0.alive") == "nvfp4"

    # First-match-wins: earlier named `keep` shadows later `drop`
    p_order = plan(
        rules=[
            {"match": ["last.linear"], "policy": "keep"},
            {"match": ["last."], "policy": "drop"},
        ],
    )
    assert p_order.is_dropped("last.linear.weight") is False
    assert p_order.is_dropped("last.linear.bias") is False
    assert p_order.is_dropped("last.down.weight") is True
    assert p_order.is_dropped("last.norm.scale") is True

    # Catch-all `""` drop respects `scope`
    p_scoped_catchall = plan(
        scope=["blocks."],
        rules=[
            {"match": ["blocks.0"], "policy": "keep"},
            {"match": [""], "policy": "drop"},
        ],
    )
    assert p_scoped_catchall.is_dropped("blocks.0.mlp.weight") is False
    assert p_scoped_catchall.is_dropped("blocks.1.mlp.weight") is True
    assert p_scoped_catchall.is_dropped("first.weight") is False

