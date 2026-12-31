"""Layer -> quant type resolution. Rules apply top to bottom, first match wins."""
from __future__ import annotations

import re

from .config import Config, ConfigError, Rule, is_slash_regex, split_rule_pattern
from .quant_type import QuantContext, QuantType
from .quant_type import get as get_type


def _prefix_matches(layer: str, prefix: str) -> bool:
    """Top-level dot-segment prefix match (`blocks` and `blocks.` both match `blocks.*`)."""
    if not prefix:
        return True
    if prefix.endswith("."):
        return layer.startswith(prefix)
    return layer == prefix or layer.startswith(prefix + ".")


class Plan:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._scope_match = self._compile_scope(cfg.scope)
        self._rules = [(self._matcher(r), r) for r in cfg.rules]

    @staticmethod
    def _compile_scope(scope: tuple[str, ...]):
        if not scope or "" in scope:
            return lambda _layer: True
        compiled: list[re.Pattern] = []
        prefixes: list[str] = []
        for pat in scope:
            if is_slash_regex(pat):
                compiled.append(re.compile(pat[1:-1]))
            else:
                prefixes.append(pat)
        if compiled and prefixes:
            return lambda layer: any(_prefix_matches(layer, s) for s in prefixes) or any(
                p.search(layer) for p in compiled
            )
        if compiled:
            return lambda layer: any(p.search(layer) for p in compiled)
        return lambda layer: any(_prefix_matches(layer, s) for s in prefixes)

    def _matcher(self, rule: Rule):
        compiled: list[re.Pattern] = []
        substrings: list[str] = []
        for pat in rule.match:
            is_re, body = split_rule_pattern(pat, force_regex=rule.regex)
            if is_re:
                compiled.append(re.compile(body))
            else:
                substrings.append(body)
        if compiled and substrings:
            return lambda layer: any(s in layer for s in substrings) or any(p.search(layer) for p in compiled)
        if compiled:
            return lambda layer: any(p.search(layer) for p in compiled)
        return lambda layer: any(s in layer for s in substrings)

    @staticmethod
    def _named(rule: Rule) -> tuple[str, ...]:
        """The patterns of a rule that names something, or () for a catch-all.

        `all-nvfp4.yaml` says "quantize everything" with a single empty pattern.
        That is the same intent as `default:`, so it must not count as naming a
        layer -- otherwise writing the catch-all as a rule rather than as
        `default` would silently disable the structural rules.
        """
        return () if "" in rule.match else tuple(rule.match)

    def in_scope(self, layer: str) -> bool:
        return bool(self._scope_match(layer))

    def is_dropped(self, key: str) -> bool:
        """Return True if tensor *key* is excluded from the output by a `policy: drop` rule.

        Rules are evaluated top to bottom (first match wins), matching against
        the layer name (stripping `.weight` / `.bias`) as well as the full
        tensor key so both `last.down` and `last.down.weight` work. A named
        `policy: drop` rule applies even outside `scope` because `scope` limits
        which blocks get quantized, whereas dead/unused tensors often live
        outside the block prefix (e.g. `last.down.weight` with `scope: ["blocks."]`).
        """
        if key.endswith(".weight"):
            layer = key[: -len(".weight")]
        elif key.endswith(".bias"):
            layer = key[: -len(".bias")]
        else:
            layer = key
        in_sc = self.in_scope(layer) or (key != layer and self.in_scope(key))
        for match, rule in self._rules:
            if not (match(layer) or (key != layer and match(key))):
                continue
            if rule.policy == "drop":
                if self._named(rule) or in_sc:
                    return True
                continue
            if in_sc or (rule.policy == "keep" and self._named(rule)):
                return False
        return False

    def resolve(self, layer: str) -> tuple[QuantType | None, QuantContext | None, tuple[str, ...]]:
        """Layer -> (format, context, patterns of the rule that named it).

        The third value is empty when `default` or a catch-all rule chose the
        layer. Structural defaults (see `selection.rejected`) only override the
        latter, and the denylist needs the pattern to contain the word that
        fired: naming a layer is a deliberate choice, "everything" is not.
        """
        if not self.in_scope(layer):
            return None, None, ()
        wkey = f"{layer}.weight"
        for match, rule in self._rules:
            if not (match(layer) or (rule.policy == "drop" and match(wkey))):
                continue
            if rule.policy in ("keep", "drop"):
                return None, None, self._named(rule)
            if rule.policy == "error":
                raise ConfigError(f"layer {layer!r} matched a policy: error rule")
            return get_type(rule.policy), self.cfg.context(rule), self._named(rule)

        if self.cfg.default == "error":
            raise ConfigError(f"layer {layer!r} matched no rule and default is error")
        if self.cfg.default == "keep":
            return None, None, ()
        return get_type(self.cfg.default), self.cfg.context(
            Rule(("",), self.cfg.default)
        ), ()
