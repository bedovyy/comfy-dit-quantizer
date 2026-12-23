"""Layer -> quant type resolution. Rules apply top to bottom, first match wins."""
from __future__ import annotations

import re

from .config import Config, ConfigError, Rule, split_rule_pattern
from .quant_type import QuantContext, QuantType
from .quant_type import get as get_type


class Plan:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._rules = [(self._matcher(r), r) for r in cfg.rules]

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
        return not self.cfg.scope or any(s in layer for s in self.cfg.scope)

    def resolve(self, layer: str) -> tuple[QuantType | None, QuantContext | None, tuple[str, ...]]:
        """Layer -> (format, context, patterns of the rule that named it).

        The third value is empty when `default` or a catch-all rule chose the
        layer. Structural defaults (see `selection.rejected`) only override the
        latter, and the denylist needs the pattern to contain the word that
        fired: naming a layer is a deliberate choice, "everything" is not.
        """
        if not self.in_scope(layer):
            return None, None, ()
        for match, rule in self._rules:
            if not match(layer):
                continue
            if rule.policy == "keep":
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
