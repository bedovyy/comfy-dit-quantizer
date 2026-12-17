import unittest

from ditquant.config import ConfigError, parse
from ditquant.policy import Plan


def plan(**raw) -> Plan:
    return Plan(parse(raw, "t"))


def name(p: Plan, layer: str) -> str | None:
    qt, _, _ = p.resolve(layer)
    return None if qt is None else qt.name


class ResolveTest(unittest.TestCase):
    def test_first_match_wins(self):
        p = plan(rules=[
            {"match": ["blocks.0."], "policy": "keep"},
            {"match": ["blocks."], "policy": "nvfp4"},
        ])
        self.assertIsNone(p.resolve("model.blocks.0.mlp.layer1")[0])
        self.assertEqual(name(p, "model.blocks.1.mlp.layer1"), "nvfp4")

    def test_skip_beats_rules(self):
        p = plan(rules=[{"match": [""], "policy": "nvfp4"}])
        self.assertIsNone(p.resolve("llm_adapter.embed.weight")[0])

    def test_scope_limits(self):
        p = plan(scope=["blocks."], rules=[{"match": [""], "policy": "nvfp4"}])
        self.assertIsNone(p.resolve("t_embedder.mlp")[0])
        self.assertEqual(name(p, "blocks.1.mlp"), "nvfp4")

    def test_regex_rule(self):
        p = plan(rules=[
            {"match": [r"blocks\.\d+\.attn$"], "regex": True, "policy": "nvfp4"},
        ])
        self.assertEqual(name(p, "blocks.7.attn"), "nvfp4")
        self.assertIsNone(p.resolve("blocks.7.mlp")[0])

    def test_default_policy(self):
        self.assertEqual(plan(default="float8_e4m3fn").resolve("blocks.1.mlp")[0].name,
                         "float8_e4m3fn")

    def test_default_error_raises(self):
        with self.assertRaises(ConfigError):
            plan(default="error").resolve("blocks.1.mlp")

    def test_a_catch_all_rule_is_not_a_deliberate_choice(self):
        """`match: [""]` means "everything", which is what `default` means too."""
        p = plan(rules=[{"match": [""], "policy": "nvfp4"}])
        qt, _, named = p.resolve("blocks.0.adaln_modulation.1")
        self.assertEqual(qt.name, "nvfp4")
        self.assertEqual(named, ())

    def test_a_named_rule_is_a_deliberate_choice(self):
        p = plan(rules=[{"match": ["q_proj"], "policy": "nvfp4"}])
        _, _, named = p.resolve("blocks.0.self_attn.q_proj")
        self.assertEqual(named, ("q_proj",))

    def test_rule_overrides_global(self):
        p = plan(
            scale="amax",
            algorithm="rtn",
            rules=[{"match": [""], "policy": "int8_tensorwise", "scale": "mse", "algorithm": "gptq"}],
        )
        _, ctx, _ = p.resolve("blocks.1.mlp")
        self.assertEqual((ctx.scale, ctx.algorithm), ("mse", "gptq"))


if __name__ == "__main__":
    unittest.main()
