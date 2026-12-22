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
    p = plan(scope=["blocks."], rules=[{"match": [""], "policy": "nvfp4"}])
    assert p.resolve("t_embedder.mlp")[0] is None
    assert name(p, "blocks.1.mlp") == "nvfp4"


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
